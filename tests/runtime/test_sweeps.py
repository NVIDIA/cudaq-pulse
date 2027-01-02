# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sweeps: ``simulate`` given arrays for float parameters.

Each member of a sweep is what ``simulate`` gives for its values alone, to
the integrator's own error: the members that evolve together (stacked, one
RK4 step for all) against a loop of single simulations, on one qudit and
two, with final expectations, through a measurement, with shots, on a grid,
for a ``list[float]`` parameter and for swept waits (Ramsey, T1, echo), whose
members share each pulse they can; the same for members simulated one by
one (an earlier expectation, a readout model, steps adapted to each state,
a coupling line, trajectories) and for members that run together on the
GPU, each driving its own envelopes. Which arguments sweep, the
broadcasting of several and its errors, and the readers' shapes. A call
without a swept argument loads nothing of the sweep."""

from __future__ import annotations

import copy
import gc
import math
import pickle
import re
import subprocess
import sys
import warnings
import weakref
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.controller import CouplingLine
from cudaq_pulse.ops import expectation
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
from cudaq_pulse.runtime import _propagate
from cudaq_pulse.runtime import simulate as simulate_module
from cudaq_pulse.runtime._trajectories import _TrajectoryOscillatorModel, _TrajectoryResult

from tests.test_coupling_lines_control_system import _box
from tests.test_coupling_lines_control_system import _system as _tunable_pair

# What a member may differ by from its simulation alone: rounding, where the
# two take the same steps.
_ROUNDING = 1e-12


@pulse.kernel
def rabi(qudit, amplitude: float):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    flip = gaussian(duration=32 * pulse.ns, amplitude=amplitude, sigma=8 * pulse.ns)
    drive(drive_line, flip)
    sync(drive_line, readout_line)
    return readout(readout_line, square(300 * pulse.ns, 0.05))


@pulse.kernel
def chevron(qudit, amplitude: float, detuning_hz: float):
    drive_line = get_drive_line(qudit)
    shift_frequency(drive_line.tone, detuning_hz)
    drive(drive_line, square(40 * pulse.ns, amplitude))


@pulse.kernel
def train(qudit, amplitudes: list[float]):
    drive_line = get_drive_line(qudit)
    for amplitude in amplitudes:
        drive(drive_line, gaussian(16 * pulse.ns, amplitude, 4 * pulse.ns))


@pulse.kernel
def flip_on_one(qudit, amplitude: float):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    drive(drive_line, gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))
    sync(drive_line, readout_line)
    if readout(readout_line, square(100 * pulse.ns, 0.05)):
        sync(drive_line, readout_line)
        drive(drive_line, gaussian(32 * pulse.ns, 0.16, 8 * pulse.ns))


@pulse.kernel
def pair_drive(a, b, amplitude: float):
    da, db = get_drive_line(a), get_drive_line(b)
    drive(da, gaussian(24 * pulse.ns, amplitude, 6 * pulse.ns))
    drive(db, gaussian(24 * pulse.ns, 0.5 * amplitude, 6 * pulse.ns))


@pulse.kernel
def decay(qudit, wait_ns: float):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    drive(drive_line, gaussian(32 * pulse.ns, 0.16, 8 * pulse.ns))
    wait(drive_line, wait_ns * pulse.ns)
    sync(drive_line, readout_line)
    return readout(readout_line, square(100 * pulse.ns, 0.05))


@pulse.kernel
def ramsey(qudit, wait_ns: float, amplitude: float):
    drive_line = get_drive_line(qudit)
    half = gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns)
    drive(drive_line, half)
    wait(drive_line, wait_ns * pulse.ns)
    drive(drive_line, half)


@pulse.kernel
def ramsey_pair(a, b, wait_ns: float):
    da, db = get_drive_line(a), get_drive_line(b)
    half = gaussian(32 * pulse.ns, 0.08, 8 * pulse.ns)
    drive(da, half)
    drive(db, half)
    wait(da, wait_ns * pulse.ns)
    wait(db, wait_ns * pulse.ns)
    drive(da, half)
    drive(db, half)


@pulse.kernel
def echo(qudit, before_ns: float, after_ns: float):
    drive_line = get_drive_line(qudit)
    half = gaussian(32 * pulse.ns, 0.08, 8 * pulse.ns)
    drive(drive_line, half)
    wait(drive_line, before_ns * pulse.ns)
    drive(drive_line, gaussian(32 * pulse.ns, 0.16, 8 * pulse.ns))
    wait(drive_line, after_ns * pulse.ns)
    drive(drive_line, half)


@pulse.kernel
def pulse_of_length(qudit, length_ns: float):
    drive(get_drive_line(qudit), gaussian(length_ns * pulse.ns, 0.1, 8 * pulse.ns))


def _system():
    return pulse.quantum_system("transmon_surface17")


def _qubit():
    return _system().qudits[0]


def test_scalar_sweep_level_population_has_zero_axes():
    state = np.diag(np.array([0.75, 0.25], dtype=np.complex128))
    result = pulse.SimulationResult(state, (2,), (7,), [], [])
    sweep = pulse.SweepResult([result], ())

    population = sweep.level_population(1, qudit=7)
    assert population.shape == ()
    np.testing.assert_equal(population, np.array(0.25))


def _together(monkeypatch):
    """The member counts of each stacked evolution, as they come; one that is
    refused, as a program that holds a coupling line is, is not counted."""
    counts: list[int] = []
    evolve = simulate_module._evolve_members

    def counted(programs, *rest):
        evolved = evolve(programs, *rest)
        counts.append(sum(len(program.members) for program in programs))
        return evolved

    monkeypatch.setattr(simulate_module, "_evolve_members", counted)
    return counts


def _pulses(monkeypatch):
    """How many members each stretch of a shaped pulse is stepped for at
    once, as they come: 1 for one state, which members may share."""
    sizes: list[int] = []
    alone, stacked = simulate_module._Stepper._stretch, simulate_module._rk4_members

    def one(stepper, rho, values):
        sizes.append(1)
        return alone(stepper, rho, values)

    def several(stepper, rho, *rest):
        sizes.append(len(rho))
        return stacked(stepper, rho, *rest)

    monkeypatch.setattr(simulate_module._Stepper, "_stretch", one)
    monkeypatch.setattr(simulate_module, "_rk4_members", several)
    return sizes


def _assert_members(sweep, alone, tolerance=_ROUNDING):
    assert sweep.size == len(alone)
    for member, single in zip(np.asarray(sweep._members).reshape(-1), alone, strict=True):
        assert isinstance(member, pulse.SimulationResult)
        assert member.dims == single.dims and member.qudits == single.qudits
        assert member.times_ns == single.times_ns
        assert np.abs(member.density_matrix - single.density_matrix).max() <= tolerance
        assert [b.levels for b in member.branches] == [b.levels for b in single.branches]
        assert [b.probability for b in member.branches] == pytest.approx(
            [b.probability for b in single.branches], abs=tolerance
        )


def _assert_refused(sweep, refusals):
    """Each index of *refusals* is refused with its error, whose message has
    its text."""
    for index, error, message in refusals:
        with pytest.raises(error, match=re.escape(message)):
            sweep[index]


def test_an_amplitude_sweep_is_a_loop_of_simulations(monkeypatch):
    q = _qubit()
    amplitudes = np.linspace(0, 0.4, 41)
    # Compare the same sweep contract for a readout, a final expectation
    # on one qudit and final expectations on a pair.
    counts = _together(monkeypatch)
    _assert_rabi_sweep(q, amplitudes)
    _assert_single_expectation_sweep(q, amplitudes[::10])
    _assert_pair_expectation_sweep(monkeypatch)
    assert counts == [41, 5, 4]


def _assert_rabi_sweep(q, amplitudes):
    sweep = pulse.simulate(rabi, q, amplitudes)
    assert isinstance(sweep, pulse.SweepResult)
    assert sweep.shape == (41,) and len(sweep) == 41 and sweep.ndim == 1
    alone = [pulse.simulate(rabi, q, a) for a in amplitudes]
    _assert_members(sweep, alone)
    population = sweep.level_population(1)
    assert population.shape == (41,)
    assert population == pytest.approx([r.level_population(1) for r in alone], abs=_ROUNDING)
    assert sweep.level_populations().shape == (41, 3)
    assert sweep.density_matrix.shape == (41, 3, 3)
    assert isinstance(sweep[16], pulse.SimulationResult)
    assert sweep[16].level_population(1) == pytest.approx(alone[16].level_population(1))
    assert sweep[:3].shape == (3,) and isinstance(sweep[:3], pulse.SweepResult)
    assert [m.level_population(1) for m in sweep] == pytest.approx(list(population))
    assert sweep.qudits == (0,) and sweep.dims == (3,)
    assert repr(sweep) == "<SweepResult of 41 members, shape (41,), qudits (0,), dims (3,)>"
    past, wrong = pulse.IndexOutOfRangeError, pulse.InvalidTypeError
    assert issubclass(past, IndexError)
    members = "the sweep has 41 members, indexed 0 to 40 (or -41 to -1)"
    _assert_refused(
        sweep,
        [
            (41, past, f"sweep index 41 is out of range: {members}"),
            (np.int64(-42), past, f"sweep index -42 is out of range: {members}"),
            ([0, 50], past, f"sweep index 50 is out of range: {members}"),
            ((1, 0), past, "the sweep has shape (41,): it takes 1 index, got 2"),
            ([True, False], past, "the sweep has shape (41,): boolean index did not match"),
            ("amplitude", wrong, "got str: its members, of shape (41,), are in the order of"),
            (1.0, wrong, "got float: its members, of shape (41,)"),
        ],
    )
    _assert_refused(sweep[:0], [(0, past, "index 0 is out of range: the sweep has no members")])


def test_a_missing_reader_names_the_sweep():
    sweep = pulse.simulate(rabi, _qubit(), [0.05, 0.16], shots_count=10, seed=11)
    with pytest.raises(AttributeError, match="SweepResult") as caught:
        sweep.level_populaton(1)
    assert caught.value.name == "level_populaton"
    assert caught.value.obj is sweep
    assert not hasattr(sweep, "nope")
    assert isinstance(sweep.counts, np.ndarray)
    assert sweep.returned.shape == (2, 10)


def _stack(sweep, read):
    """What *read* gives each member of *sweep*, stacked over its shape."""
    values = [np.asarray(read(sweep[k])) for k in np.ndindex(sweep.shape)]
    return np.stack(values).reshape((*sweep.shape, *values[0].shape))


def _keeps_level_0(branch):
    return branch.levels[0] == 0


@pytest.mark.parametrize(
    "amplitudes", [[0.05, 0.1, 0.16], [[0.05, 0.1], [0.16, 0.2]]], ids=["line", "grid"]
)
def test_each_reader_is_the_stack_of_its_members_readers(amplitudes):
    sweep = pulse.simulate(rabi, _qubit(), np.array(amplitudes), shots_count=10, seed=11, iq=True)
    shape = sweep.shape
    numbers = {
        "records": (sweep.records, lambda m: m.records, np.int64, (10, 1)),
        "true_records": (sweep.true_records, lambda m: m.true_records, np.int64, (10, 1)),
        "times_ns": (sweep.times_ns, lambda m: m.times_ns, np.float64, (2,)),
        "acceptance": (sweep.acceptance, lambda m: m.acceptance, np.float64, ()),
        "returned": (sweep.returned, lambda m: m.returned, np.int64, (10,)),
        "iq": (sweep.iq, lambda m: m.iq, np.complex128, (10, 1)),
        "iq_trace": (sweep.iq_trace(0), lambda m: m.iq_trace(0), np.complex64, None),
    }
    for name, (read, of_member, dtype, own) in numbers.items():
        expected = _stack(sweep, of_member)
        assert isinstance(read, np.ndarray) and read.dtype == dtype, name
        assert read.shape == expected.shape and read.shape[: len(shape)] == shape, name
        assert own is None or read.shape[len(shape) :] == own, name
        assert np.array_equal(read, expected), name
    # What does not stack as numbers is an array of each member's own value.
    states = sweep.code_state()
    for read in (sweep.measurements, sweep.branches, sweep.errors, sweep.counts, states):
        assert isinstance(read, np.ndarray) and read.dtype == object and read.shape == shape
    kept = sweep.postselect(_keeps_level_0)
    assert isinstance(kept, pulse.SweepResult) and kept.shape == shape
    for k in np.ndindex(shape):
        member = sweep[k]
        assert sweep.measurements[k] == member.measurements
        assert sweep.branches[k] == member.branches
        assert sweep.errors[k] is None and sweep.counts[k] is None
        alone = member.code_state()
        assert np.array_equal(states[k].density_matrix, alone.density_matrix)
        assert states[k].leakage == alone.leakage
        selected = member.postselect(_keeps_level_0)
        assert kept[k].acceptance == selected.acceptance
        assert np.array_equal(kept[k].density_matrix, selected.density_matrix)
        assert np.array_equal(kept[k].records, selected.records)
    assert np.array_equal(
        kept.acceptance, _stack(sweep, lambda m: m.postselect(_keeps_level_0).acceptance)
    )


def test_a_sweep_holds_every_reader_of_a_member_itself():
    from cudaq_pulse.runtime import _returned  # noqa: F401  (gives a result its late readers)

    readers = {name for name in dir(pulse.SimulationResult) if not name.startswith("_")}
    assert {"records", "returned", "counts", "postselect", "iq_trace"} <= readers
    assert readers <= set(vars(pulse.SweepResult))
    assert "__getattr__" not in vars(pulse.SweepResult)
    sweep = pulse.simulate(rabi, _qubit(), [0.05, 0.16])
    assert readers <= set(dir(sweep))
    # Without shots the members hold no records, and no IQ points.
    for read in (sweep.records, sweep.true_records, sweep.returned):
        assert read.dtype == object and read.shape == (2,) and read[0] is None
    with pytest.raises(pulse.InvalidValueError, match="IQ points are drawn per shot"):
        _ = sweep.iq


def test_members_that_keep_different_shots_read_as_an_array_of_objects():
    sweep = pulse.simulate(rabi, _qubit(), [0.05, 0.1, 0.16], shots_count=10, seed=1, iq=True)
    kept = sweep.postselect(_keeps_level_0)
    shots = [len(member.records) for member in kept]
    assert len(set(shots)) > 1
    for read in (kept.records, kept.true_records, kept.returned, kept.iq, kept.iq_trace(0)):
        assert read.dtype == object and read.shape == (3,)
        assert [len(each) for each in read] == shots
    assert np.array_equal(kept.records[0], kept[0].records)
    assert kept.acceptance.dtype == np.float64 and (kept.acceptance < 1).all()


def test_a_selection_of_no_members_reads_as_arrays_of_no_entries():
    sweep = pulse.simulate(rabi, _qubit(), [0.05, 0.16], shots_count=10, seed=11)
    masked = sweep[sweep.level_population(1) > 1]
    for none in (masked, sweep[2:], sweep[[]], masked[:1], pickle.loads(pickle.dumps(masked))):
        assert none.shape == (0,) and len(none) == 0 and list(none) == []
        assert repr(none) == "<SweepResult of 0 members, shape (0,), qudits (0,), dims (3,)>"
        assert none.qudits == (0,) and none.dims == (3,)
        assert none.level_population(1).shape == (0,)
        assert none.level_populations().shape == (0, 3)
        assert none.density_matrix.shape == (0, 3, 3)
        assert none.returned.shape == (0, 10)
        assert none.records.shape == (0, 10, 1) and none.records.dtype == np.int64
        assert none.times_ns.shape == (0, 2) and none.acceptance.shape == (0,)
        assert none.branches.shape == (0,) and none.code_state().shape == (0,)
        nothing = none.postselect(_keeps_level_0)
        assert isinstance(nothing, pulse.SweepResult) and nothing.shape == (0,)
        with pytest.raises(pulse.InvalidValueError, match="got level 7"):
            none.level_population(7)
        with pytest.raises(AttributeError, match="SweepResult"):
            none.level_populaton(1)
    assert masked.leakage().shape == (0,)
    grid = pulse.simulate(chevron, _qubit(), np.array([[0.05], [0.1]]), np.array([0.0, 1e6, 2e6]))
    assert grid[:0].shape == (0, 3)
    assert grid[:0].level_populations().shape == (0, 3, 3)
    assert grid[:, :0].level_population(1).shape == (2, 0)


def test_shots_are_drawn_from_each_member_s_own_seed():
    q = _qubit()
    amplitudes = [0.05, 0.16, 0.3]
    sweep = pulse.simulate(rabi, q, amplitudes, shots_count=200, seed=11)
    for member, amplitude in zip(sweep, amplitudes, strict=True):
        alone = pulse.simulate(rabi, q, amplitude, shots_count=200, seed=11)
        assert (member.records == alone.records).all()
    assert sweep.records.shape == (3, 200, 1)
    assert sweep.returned.shape == (3, 200)


def test_a_measured_branch_goes_on_member_by_member_from_the_stacked_state(monkeypatch):
    q = _qubit()
    amplitudes = np.linspace(0.05, 0.3, 6)
    counts = _together(monkeypatch)
    sweep = pulse.simulate(flip_on_one, q, amplitudes)
    assert counts == [6]
    _assert_members(sweep, [pulse.simulate(flip_on_one, q, a) for a in amplitudes])


def test_a_grid_of_two_parameters_broadcasts_as_numpy_does(monkeypatch):
    q = _qubit()
    amplitudes = np.linspace(0.02, 0.08, 3)
    detunings = np.linspace(-20e6, 20e6, 4)
    a, d = np.meshgrid(amplitudes, detunings, indexing="ij")
    counts = _together(monkeypatch)
    grid = pulse.simulate(chevron, q, a, d)
    assert counts == [12]
    assert grid.shape == (3, 4)
    assert grid.level_population(1).shape == (3, 4)
    alone = [pulse.simulate(chevron, q, x, y) for x in amplitudes for y in detunings]
    _assert_members(grid, alone)
    assert grid[1, 2].level_population(1) == pytest.approx(alone[6].level_population(1))
    # An axis against another is the same grid, and a scalar stays fixed.
    crossed = pulse.simulate(chevron, q, amplitudes[:, None], detunings)
    assert np.abs(crossed.level_population(1) - grid.level_population(1)).max() <= _ROUNDING
    row = pulse.simulate(chevron, q, 0.05, detunings)
    assert row.shape == (4,)
    past, wrong = pulse.IndexOutOfRangeError, pulse.InvalidTypeError
    shape = "the sweep has shape (3, 4)"
    _assert_refused(
        grid,
        [
            (
                3,
                past,
                f"sweep index 3 is out of range on axis 0: {shape}, that axis indexed 0 to 2",
            ),
            ((0, -5), past, f"on axis 1: {shape}, that axis indexed 0 to 3 (or -4 to -1)"),
            ((..., 4), past, f"sweep index 4 is out of range on axis 1: {shape}"),
            ((0, 1, 2), past, f"{shape}: it takes 2 indices, got 3"),
            ((0, "detuning"), wrong, "got str: its members, of shape (3, 4), are in the order of"),
            (["amplitude"], wrong, "got str: its members, of shape (3, 4)"),
        ],
    )


def test_a_sweep_is_indexed_as_an_array_of_its_members():
    line = pulse.simulate(rabi, _qubit(), [0.0, 0.1, 0.2])
    grid = pulse.simulate(rabi, _qubit(), np.array([[0.0, 0.1, 0.2], [0.3, 0.2, 0.1]]))
    for sweep in (line, grid):
        members = np.empty(sweep.shape, dtype=object)
        for k in np.ndindex(sweep.shape):
            members[k] = sweep[k]
            assert isinstance(sweep[k], pulse.SimulationResult)
        for index in (0, -1, np.int64(1), slice(1, None), slice(None, None, -1), [1, 0], ..., None):
            taken, expected = sweep[index], members[index]
            if isinstance(expected, np.ndarray):
                assert isinstance(taken, pulse.SweepResult) and taken.shape == expected.shape
                assert all(taken[k] is expected[k] for k in np.ndindex(expected.shape))
            else:
                assert taken is expected


def test_a_square_pulse_sweep_takes_each_member_s_exact_propagator():
    q = _qubit()
    amplitudes = np.linspace(0, 0.1, 5)
    sweep = pulse.simulate(chevron, q, amplitudes, 0.0, initial_state=[0.6, 0.8, 0])
    alone = [pulse.simulate(chevron, q, a, 0.0, initial_state=[0.6, 0.8, 0]) for a in amplitudes]
    _assert_members(sweep, alone)


def test_two_qudits_step_together_as_matrices(monkeypatch):
    system = _system()
    a, b = system.qudits[0], system.qudits[1]
    amplitudes = np.linspace(0.02, 0.2, 4)
    counts = _together(monkeypatch)
    # On a given step a member is its simulation to rounding.
    sweep = pulse.simulate(pair_drive, a, b, amplitudes, dt_ns=0.05)
    _assert_members(sweep, [pulse.simulate(pair_drive, a, b, x, dt_ns=0.05) for x in amplitudes])
    assert counts == [4]
    # Without a dt_ns, a register of more than 4 levels adapts its steps to
    # each member's own state: the members run alone, as their simulations.
    adaptive = pulse.simulate(pair_drive, a, b, amplitudes)
    _assert_members(adaptive, [pulse.simulate(pair_drive, a, b, x) for x in amplitudes])
    assert counts == [4]


def test_a_t1_sweep_evolves_its_pulse_once(monkeypatch):
    q = _qubit()
    waits = [0.0, 200.0, 1000.0, 5000.0, 20000.0]
    sizes = _pulses(monkeypatch)
    sweep = pulse.simulate(decay, q, waits, shots_count=200, seed=7)
    assert sizes == [1]
    # Each member measures at a time of its own.
    alone = [pulse.simulate(decay, q, w, shots_count=200, seed=7) for w in waits]
    _assert_members(sweep, alone)
    assert all((m.records == a.records).all() for m, a in zip(sweep, alone, strict=True))


def test_a_ramsey_sweep_of_two_qudits_steps_together_after_its_waits(monkeypatch):
    system = _system()
    a, b = system.qudits[0], system.qudits[1]
    waits = [0.0, 20.0, 150.0, 1000.0]
    sizes = _pulses(monkeypatch)
    sweep = pulse.simulate(ramsey_pair, a, b, waits, dt_ns=0.05)
    # Without a wait the pulses are one stretch, of a length of its own. The
    # other three members share their first pulses and stack the last ones.
    assert sizes == [1, 1, 3]
    _assert_members(sweep, [pulse.simulate(ramsey_pair, a, b, w, dt_ns=0.05) for w in waits])


def test_an_echo_sweep_steps_together_after_each_of_its_waits(monkeypatch):
    q = _qubit()
    before, after = np.linspace(20, 1000, 5), np.linspace(1000, 40, 5)
    # More levels than a register's pulses are mapped at.
    options = {"levels": 5, "dt_ns": 0.04}
    sizes = _pulses(monkeypatch)
    sweep = pulse.simulate(echo, q, before, after, **options)
    assert sizes == [1, 5, 5]
    alone = [pulse.simulate(echo, q, *w, **options) for w in zip(before, after, strict=True)]
    _assert_members(sweep, alone)


def test_a_wait_sweep_on_a_small_register_takes_its_pulses_by_their_kept_maps(monkeypatch):
    q = _qubit()
    waits = np.linspace(20, 1000, 5)
    alone = [pulse.simulate(ramsey, q, w, 0.08) for w in waits]
    built: list[int] = []
    build = _propagate.rk4_map

    def counted(*args):
        built.append(1)
        return build(*args)

    monkeypatch.setattr(_propagate, "rk4_map", counted)
    sizes = _pulses(monkeypatch)
    _propagate.clear_cache()
    sweep = pulse.simulate(ramsey, q, waits, 0.08)
    _assert_members(sweep, alone)
    # No member steps through a pulse: the first pulse is one map for all of
    # them, and the second one map for each.
    assert sizes == [1] * 6
    assert 1 <= len(built) <= 6
    # A second sweep finds the maps.
    built.clear()
    pulse.simulate(ramsey, q, waits, 0.08)
    assert not built


def test_a_grid_of_waits_and_amplitudes_steps_together(monkeypatch):
    q = _qubit()
    waits, amplitudes = np.array([20.0, 150.0, 1000.0]), np.linspace(0.04, 0.16, 4)
    sizes = _pulses(monkeypatch)
    grid = pulse.simulate(ramsey, q, waits[:, None], amplitudes)
    # The first pulse once per amplitude, the second once per member.
    assert sizes == [4, 12]
    assert grid.shape == (3, 4)
    _assert_members(grid, [pulse.simulate(ramsey, q, w, a) for w in waits for a in amplitudes])


@pytest.mark.parametrize(
    "options",
    [
        # Ends within the second pulse of some members, before it for others.
        {"t_end": 90.0},
        # Divides no member's length: each takes steps of its own.
        {"dt_ns": 0.07},
        {"initial_state": [0.6, 0.8, 0.0]},
        {"levels": 2},
        {"levels": 5, "dt_ns": 0.04},
    ],
    ids=["t_end", "own-steps", "initial_state", "levels-2", "levels-5"],
)
def test_a_wait_sweep_takes_the_options_of_its_calls(options):
    q = _qubit()
    waits = [0.0, 16.0, 40.0, 52.0, 300.0]
    sweep = pulse.simulate(ramsey, q, waits, 0.08, **options)
    _assert_members(sweep, [pulse.simulate(ramsey, q, w, 0.08, **options) for w in waits])


def test_a_wait_sweep_of_coupled_qudits_steps_each_member_by_its_engine():
    # The coupling turns at the qudits' detuning all along, waits included.
    system = pulse.quantum_system(
        name="turning",
        qudits={i: PhysicalQudit(i, 5e9 + 1.3e8 * i, 20.0, 15.0) for i in range(2)},
        couplings=[Coupling((0, 1), 3e6)],
    )
    a, b = system.qudits[0], system.qudits[1]
    waits = [0.0, 20.0, 45.0]
    options = {"levels": 2, "dt_ns": 0.05}
    sweep = pulse.simulate(ramsey_pair, a, b, waits, **options)
    _assert_members(sweep, [pulse.simulate(ramsey_pair, a, b, w, **options) for w in waits])


def test_a_swept_pulse_length_stacks_the_members_of_one_length(monkeypatch):
    q = _qubit()
    lengths = [24.0, 32.0, 24.0, 40.0]
    sizes = _pulses(monkeypatch)
    sweep = pulse.simulate(pulse_of_length, q, lengths)
    assert sizes == [1, 1, 1]
    _assert_members(sweep, [pulse.simulate(pulse_of_length, q, x) for x in lengths])


def test_members_whose_coefficients_take_too_many_bytes_step_in_batches(monkeypatch):
    q = _qubit()
    waits = np.linspace(40, 1000, 9)
    options = {"levels": 5, "dt_ns": 0.04}
    alone = [pulse.simulate(echo, q, w, w, **options) for w in waits]
    # Room for 4 members: the 802 steps a 32 ns pulse reaches into, each of
    # 24 bytes for each of the drive's two quadratures.
    monkeypatch.setattr(simulate_module, "_SWEEP_BYTES", 4 * 802 * 24 * 2)
    sizes = _pulses(monkeypatch)
    sweep = pulse.simulate(echo, q, waits, waits, **options)
    assert sizes == [1, 4, 4, 1, 4, 4, 1, 1, 1]
    _assert_members(sweep, alone)


def test_a_list_parameter_takes_a_list_as_one_value_and_sweeps_an_array_of_lists():
    q = _qubit()
    one = pulse.simulate(train, q, [0.05, 0.1])
    assert isinstance(one, pulse.SimulationResult)
    lists = np.array([[0.05, 0.1], [0.1, 0.05], [0.0, 0.2]])
    sweep = pulse.simulate(train, q, lists)
    assert sweep.shape == (3,)
    _assert_members(sweep, [pulse.simulate(train, q, list(row)) for row in lists])


def test_arguments_by_name_simulate_as_by_position():
    """A keyword that names a kernel parameter goes to it, as kernel.lower takes
    it, and an array given by name sweeps as one given by position."""
    qubit = _qubit()
    by_position = pulse.simulate(chevron, qubit, 0.1, 2e6)
    for by_name in (
        pulse.simulate(chevron, qubit, 0.1, detuning_hz=2e6),
        pulse.simulate(chevron, qudit=qubit, amplitude=0.1, detuning_hz=2e6),
    ):
        assert np.abs(by_name.density_matrix - by_position.density_matrix).max() <= _ROUNDING
    amplitudes = np.linspace(0.0, 0.32, 3)
    sweep = pulse.simulate(chevron, qubit, amplitude=amplitudes, detuning_hz=2e6)
    _assert_members(sweep, [pulse.simulate(chevron, qubit, a, 2e6) for a in amplitudes])


def test_a_keyword_that_is_neither_an_option_nor_a_parameter_is_refused():
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"simulate\(\) has no option 'shots' and rabi\(\) no parameter 'shots'; "
        r"did you mean shots_count=\?",
    ):
        pulse.simulate(rabi, _qubit(), 0.16, shots=100)


@pulse.kernel
def seeded(qudit, seed: float):
    drive(get_drive_line(qudit), gaussian(32 * pulse.ns, seed, 8 * pulse.ns))


def test_a_parameter_named_like_an_option_is_given_by_position():
    """seed= is simulate's option even when the kernel has a parameter named
    seed; the kernel's own seed is reached by position."""
    qubit = _qubit()
    plain = pulse.simulate(seeded, qubit, 0.16)
    with_option = pulse.simulate(seeded, qubit, 0.16, seed=3, shots_count=4)
    assert np.abs(with_option.density_matrix - plain.density_matrix).max() <= _ROUNDING
    with pytest.raises(TypeError, match="seed"):
        pulse.simulate(seeded, qubit, seed=3)


def test_which_arguments_sweep():
    q = _qubit()
    # A list or a tuple of numbers for a float parameter sweeps it.
    assert pulse.simulate(rabi, q, [0.1, 0.2]).shape == (2,)
    assert pulse.simulate(rabi, q, (0.1, 0.2, 0.3)).shape == (3,)
    # An array of no dimensions is one value.
    assert isinstance(pulse.simulate(rabi, q, np.float64(0.1)), pulse.SimulationResult)
    assert isinstance(pulse.simulate(rabi, q, np.array(0.1)), pulse.SimulationResult)
    # A tuple or a 1-D array for a list[float] parameter is its one list
    # (simulate._may_sweep names the kind the kernel gives one).
    from cudaq_pulse.kernel import _kernel

    assert simulate_module._LIST_KIND == _kernel._VECTOR
    for one in ((0.05, 0.1), np.array([0.05, 0.1])):
        assert isinstance(pulse.simulate(train, q, one), pulse.SimulationResult)
    # A module's float parameters sweep too.
    generic = rabi.lower(q, 0.1).generic
    assert pulse.simulate(generic, np.array([0.1, 0.2])).shape == (2,)


def test_an_array_for_an_int_parameter_is_refused_before_tracing():
    @pulse.kernel
    def ramsey(qudit, idle_cycles: int, amplitude: float):
        drive_line = get_drive_line(qudit)
        drive(drive_line, gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))
        wait(drive_line, idle_cycles)
        drive(drive_line, gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))

    q = _qubit()
    for waits in (np.array([40, 80]), [40, 80], (40, 80)):
        with pytest.raises(
            pulse.InvalidTypeError, match="'idle_cycles' is an int parameter.*sweep"
        ):
            pulse.simulate(ramsey, q, waits, 0.08)
    # Also refused alongside a swept float parameter and via pulse.compile().
    with pytest.raises(pulse.InvalidTypeError, match="'idle_cycles' is an int parameter"):
        pulse.simulate(ramsey, q, [40, 80], np.array([0.04, 0.08]))
    with pytest.raises(pulse.InvalidTypeError, match="'idle_cycles' is an int parameter"):
        pulse.simulate(pulse.compile(ramsey), q, np.array([40, 80]), 0.08)
    # A single int still runs.
    assert isinstance(pulse.simulate(ramsey, q, 40, 0.08), pulse.SimulationResult)


def test_shapes_that_do_not_broadcast_are_refused():
    q = _qubit()
    with pytest.raises(pulse.InvalidValueError, match="do not broadcast together: amplitude"):
        pulse.simulate(chevron, q, np.zeros(3), np.zeros(4))
    with pytest.raises(pulse.InvalidValueError, match="the sweep has no members"):
        pulse.simulate(rabi, q, np.array([]))
    with pytest.raises(pulse.InvalidTypeError, match="takes real numbers"):
        pulse.simulate(rabi, q, np.array([0.1 + 1j]))
    with pytest.raises(pulse.InvalidTypeError, match="takes real numbers"):
        pulse.simulate(rabi, q, ["a", "b"])
    with pytest.raises(pulse.InvalidValueError, match="do not broadcast together"):
        pulse.simulate(chevron, q, np.zeros((2, 3)), np.zeros(2))


def test_a_sweep_refuses_numpy_complex_numbers_in_an_object_array():
    q = _qubit()
    values = np.array([0.1, np.complex128(0.2 + 1j)], dtype=object)
    with pytest.raises(pulse.InvalidTypeError, match="'amplitude'.*takes real numbers"):
        pulse.simulate(rabi, q, values)
    with pytest.raises(pulse.InvalidTypeError, match="'amplitudes'.*takes real numbers"):
        pulse.simulate(train, q, values[None, :])


def test_values_a_float_argument_refuses_are_refused_in_a_sweep():
    q = _qubit()
    # A bool, as a bool argument is, and None, by name, not as nan.
    for given in (np.array([True, False]), [0.1, True], [np.True_]):
        with pytest.raises(pulse.InvalidTypeError, match="'amplitude'.*holds a bool"):
            pulse.simulate(rabi, q, given)
    with pytest.raises(pulse.InvalidTypeError, match="'amplitude'.*holds None"):
        pulse.simulate(rabi, q, [0.1, None])
    # A masked array would simulate its masked values.
    with pytest.raises(pulse.InvalidTypeError, match="not a masked one"):
        pulse.simulate(rabi, q, np.ma.array([0.1, 0.16], mask=[0, 1]))
    # A list of lists for a list[float] parameter says how to sweep it.
    with pytest.raises(pulse.InvalidTypeError, match="list\\[float\\] parameter.*np.array"):
        pulse.simulate(train, q, [[0.05, 0.1], [0.1, 0.05]])


@pytest.mark.parametrize(
    "bad, shape, index",
    [
        (math.nan, (4,), (2,)),
        (math.inf, (4,), (2,)),
        (-math.inf, (4,), (2,)),
        (math.nan, (2, 2), (1, 0)),
        (math.inf, (2, 2), (1, 0)),
        (-math.inf, (2, 2), (1, 0)),
    ],
)
def test_a_nonfinite_sweep_value_names_its_kernel_and_index(bad, shape, index):
    amplitudes = np.full(shape, 0.1)
    amplitudes[index] = bad
    with pytest.raises(pulse.InvalidValueError) as error:
        pulse.simulate(rabi, _qubit(), amplitudes)
    assert str(error.value) == (
        f"rabi(): the sweep of 'amplitude' holds {bad!r} at index {index}; "
        "a float argument must be a finite number"
    )


@pytest.mark.parametrize("bad", [math.inf, -math.inf])
def test_a_scalar_infinity_names_its_kernel(bad):
    with pytest.raises(pulse.InvalidValueError) as error:
        pulse.simulate(rabi, _qubit(), bad)
    assert str(error.value) == (
        f"rabi(): argument 'amplitude' is {bad!r}; a float argument must be a finite number"
    )


def test_times_sweep_a_float_parameter_in_nanoseconds():
    q = _qubit()
    times = pulse.simulate(wait_then_flip, q, [1 * pulse.us, 2 * pulse.us])
    numbers = pulse.simulate(wait_then_flip, q, [1000.0, 2000.0])
    assert [m.times_ns for m in times] == [m.times_ns for m in numbers]
    assert np.array_equal(times.density_matrix, numbers.density_matrix)
    in_array = pulse.simulate(wait_then_flip, q, np.array([1 * pulse.us, 2 * pulse.us]))
    assert [m.times_ns for m in in_array] == [m.times_ns for m in numbers]
    # A single time is refused, as without a sweep.
    with pytest.raises(pulse.InvalidTypeError, match="is a time"):
        pulse.simulate(wait_then_flip, q, 1 * pulse.us)


@pytest.mark.filterwarnings("ignore:pulse kernel excite_both")
def test_a_member_on_more_qudits_is_simulated_with_their_interaction():
    # The first member drives one atom. The others drive its neighbour too,
    # which the interaction of the two keeps in its ground level.
    system = pulse.quantum_system("atom_array:2")
    atom, neighbour = system.qudits[0], system.qudits[1]

    @pulse.kernel
    def excite_both(atom, length_ns: float):
        line = get_drive_line(atom)
        drive(line, square(250 * pulse.ns, 1.0))
        if length_ns > 0:
            other = get_drive_line(neighbour)
            sync(line, other)
            drive(other, square(length_ns * pulse.ns, 1.0))

    lengths = [0.0, 125.0, 250.0]
    sweep = pulse.simulate(excite_both, atom, lengths)
    assert [member.qudits for member in sweep] == [(0,), (0, 1), (0, 1)]
    _assert_members(sweep, [pulse.simulate(excite_both, atom, x) for x in lengths])
    assert sweep[2].level_population(1, neighbour) < 0.05


def test_members_a_readout_model_simulates_one_by_one(monkeypatch):
    q = _qubit()
    amplitudes = [0.1, 0.16]
    counts = _together(monkeypatch)
    sweep = pulse.simulate(rabi, q, amplitudes, readout="model", shots_count=50, seed=3)
    assert counts == []
    for member, amplitude in zip(sweep, amplitudes, strict=True):
        alone = pulse.simulate(rabi, q, amplitude, readout="model", shots_count=50, seed=3)
        assert (member.records == alone.records).all()
        assert np.abs(member.density_matrix - alone.density_matrix).max() <= _ROUNDING


def test_members_whose_values_set_a_length_run_together(monkeypatch):
    q = _qubit()
    waits = [0.0, 100.0, 300.0]
    counts = _together(monkeypatch)
    sweep = pulse.simulate(wait_then_flip, q, waits)
    assert counts == [3]
    _assert_members(sweep, [pulse.simulate(wait_then_flip, q, w) for w in waits])
    assert len({member.times_ns for member in sweep}) == 3


@pytest.mark.parametrize("dt_ns", [None, 0.025], ids=["adapted-steps", "dt_ns"])
def test_members_of_5_levels_run_together_only_with_dt_ns(monkeypatch, dt_ns):
    q = _qubit()
    amplitudes = np.linspace(0.0, 0.32, 3)
    options = {"levels": 5} if dt_ns is None else {"levels": 5, "dt_ns": dt_ns}
    counts = _together(monkeypatch)
    sweep = pulse.simulate(rabi, q, amplitudes, **options)
    assert counts == ([] if dt_ns is None else [3])
    assert sweep.dims == (5,)
    _assert_members(sweep, [pulse.simulate(rabi, q, a, **options) for a in amplitudes])


@pulse.kernel
def drive_beside_a_coupling_pulse(a, b, amplitude: float):
    drive(get_coupling_line(a), square(60, 0.31))
    drive(get_drive_line(b), gaussian(40, amplitude, 10.0))


def test_members_that_hold_a_coupling_line_are_simulated_one_by_one(monkeypatch):
    # Two levels each: a register of 4 is not one whose steps adapt.
    qudits = _tunable_pair(_box(CouplingLine(0))).qudits
    amplitudes = [0.0, 0.05, 0.1]
    counts = _together(monkeypatch)
    sweep = pulse.simulate(drive_beside_a_coupling_pulse, *qudits, amplitudes, levels=2)
    assert counts == []
    alone = [
        pulse.simulate(drive_beside_a_coupling_pulse, *qudits, a, levels=2) for a in amplitudes
    ]
    _assert_members(sweep, alone)


@pulse.kernel
def flip_and_decay(qudit, amplitude: float):
    drive_line = get_drive_line(qudit)
    drive(drive_line, gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))
    wait(drive_line, 500 * pulse.ns)


def test_members_a_model_simulates_by_trajectories_are_simulated_one_by_one(monkeypatch):
    # A register of 3 levels, past the size the model simulates densely, whose
    # decay makes the trajectories differ by the seed.
    system = pulse.quantum_system(
        name="traced",
        qudits={0: PhysicalQudit(0, 5e9, 1.0, 0.8, anharmonicity_hz=-2e8)},
        model=_TrajectoryOscillatorModel(levels={0: 3}, dense_up_to=2),
    )
    q = system.qudits[0]
    amplitudes = [0.05, 0.1, 0.16]
    counts = _together(monkeypatch)
    sweep = pulse.simulate(flip_and_decay, q, amplitudes, shots_count=1000, seed=3)
    assert counts == []
    assert all(type(member) is _TrajectoryResult for member in sweep)
    alone = [pulse.simulate(flip_and_decay, q, a, shots_count=1000, seed=3) for a in amplitudes]
    _assert_members(sweep, alone)
    other = pulse.simulate(flip_and_decay, q, amplitudes[-1], shots_count=1000, seed=4)
    assert np.abs(other.density_matrix - alone[-1].density_matrix).max() > _ROUNDING


def test_the_process_readers_read_each_member():
    q = _qubit()
    amplitudes = np.array([0.15, 0.16])
    sweep = pulse.simulate(rabi, q, amplitudes)
    errors = sweep.gate_error(pulse.gates.X)
    assert errors.shape == (2,)
    for k, amplitude in enumerate(amplitudes):
        alone = pulse.simulate(rabi, q, amplitude)
        assert errors[k] == pytest.approx(alone.gate_error(pulse.gates.X), abs=1e-12)
    assert sweep.leakage().shape == (2,)
    pauli = sweep.pauli_error(pulse.gates.X)
    assert set(pauli) == {"X", "Y", "Z"} and pauli["X"].shape == (2,)


def _number(a):
    return a.conj().T @ a


@pulse.kernel
def drive_then_expect(qudit, amplitude: float):
    drive(get_drive_line(qudit), gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))
    return expectation(qudit, _number)


@pulse.classical(max_latency_ns=100)
def _first_bit(outcome: pulse.Bits) -> bool:
    return bool(outcome[0])


@pulse.kernel
def flip_on_a_call(qudit, amplitude: float):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    drive(drive_line, gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))
    sync(drive_line, readout_line)
    answer = _first_bit.submit([readout(readout_line, square(200 * pulse.ns, 0.05))])
    if answer.result():
        drive(drive_line, gaussian(32 * pulse.ns, 0.16, 8 * pulse.ns))


def _assert_single_expectation_sweep(q, amplitudes):
    # A trace within the accepted tolerance still needs dividing out.
    start = np.diag([0.0, 1.0 - 5e-10, 0.0])
    sweep = pulse.simulate(drive_then_expect, q, amplitudes, initial_state=start)
    alone = [pulse.simulate(drive_then_expect, q, a, initial_state=start) for a in amplitudes]
    _assert_members(sweep, alone)
    returned = sweep.returned
    assert returned.shape == (5,)
    assert returned == pytest.approx([r.returned for r in alone], abs=_ROUNDING)


@pulse.kernel
def drive_then_expect_both(qudit, amplitude: float):
    drive(get_drive_line(qudit), gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))
    return {"number": expectation(qudit, _number), "again": expectation(qudit, _number)}


def test_the_readers_of_expectations_are_shaped_as_the_kernel_returns():
    q = _qubit()
    amplitudes = np.linspace(0.04, 0.32, 3)
    one = pulse.simulate(drive_then_expect, q, amplitudes)
    for read, of_member in (
        (one.returned, lambda m: m.returned),
        (one.errors, lambda m: m.errors),
        (one.counts, lambda m: m.counts),
    ):
        assert isinstance(read, np.ndarray) and read.dtype == np.float64 and read.shape == (3,)
        assert np.array_equal(read, _stack(one, of_member))
    both = pulse.simulate(drive_then_expect_both, q, amplitudes)
    for read, of_member in (
        (both.returned, lambda m: m.returned),
        (both.errors, lambda m: m.errors),
        (both.counts, lambda m: m.counts),
    ):
        assert isinstance(read, dict) and list(read) == ["number", "again"]
        for key, values in read.items():
            assert values.dtype == np.float64 and values.shape == (3,)
            expected = [of_member(both[k])[key] for k in range(3)]
            assert np.array_equal(values, expected)


def _number_and_lowering(a, b):
    return _number(a) + b


def _assert_pair_expectation_sweep(monkeypatch):
    from cudaq_pulse.runtime import _expectations

    @pulse.kernel
    def pair(a, b, amplitude: float):
        pair_drive(a, b, amplitude)
        return (
            expectation(a, _number),
            expectation((a, b), _number_and_lowering),
            expectation((b, a), _number_and_lowering),
        )

    sizes = _pulses(monkeypatch)
    traces = []
    reduced = _expectations._reduced

    def counted(states, *rest):
        if states.ndim == 3:
            traces.append(len(states))
        return reduced(states, *rest)

    monkeypatch.setattr(_expectations, "_reduced", counted)
    a, b = _system().qudits[:2]
    amplitudes = [0.11, 0.04, 0.2, 0.07]
    options = {"dt_ns": 0.05, "shots_count": 5, "seed": 7}
    sweep = pulse.simulate(pair, a, b, amplitudes, **options)
    assert sizes == [4]
    assert traces == [4, 4, 4]
    alone = [pulse.simulate(pair, a, b, x, **options) for x in amplitudes]
    _assert_members(sweep, alone)
    returned = sweep.returned
    assert returned.shape == (4, 3)
    assert not np.allclose(returned[:, 1], returned[:, 2])
    np.testing.assert_allclose(returned, [r.returned for r in alone], atol=_ROUNDING, rtol=0)
    for member, single in zip(sweep, alone, strict=True):
        assert member.branches[0].values == pytest.approx(single.branches[0].values, abs=_ROUNDING)
        assert member.errors == single.errors
        assert member.counts == single.counts
        np.testing.assert_array_equal(member.records, single.records)


def test_each_expectation_keeps_its_operator_when_the_next_reuses_the_array():
    buffer = np.empty((2, 2), dtype=complex)

    def first(op):
        buffer[:] = np.eye(2)
        return buffer

    def second(op):
        buffer[:] = 2j * np.eye(2)
        return buffer

    @pulse.kernel
    def pair(q, amplitude: float):
        drive(get_drive_line(q), square(4 * pulse.ns, amplitude))
        return expectation(q, first), expectation(q, second)

    q = _qubit()
    for amplitude in (0.1, 0.2):
        assert pulse.simulate(pair, q, amplitude, levels=2).returned == pytest.approx((1, 2j))
    sweep = pulse.simulate(pair, q, [0.1, 0.2], levels=2)
    np.testing.assert_allclose(sweep.returned, [(1, 2j)] * 2, atol=_ROUNDING, rtol=0)


def test_a_returned_expectation_can_precede_the_end_of_another_drive(monkeypatch):
    @pulse.kernel(schedule="asap")
    def unequal(a, b, amplitude: float):
        drive(get_drive_line(a), square(16 * pulse.ns, amplitude))
        drive(get_drive_line(b), square(48 * pulse.ns, 0.05))
        return expectation(a, _number)

    a, b = _system().qudits[:2]
    amplitudes = [0.05, 0.1]
    counts = _together(monkeypatch)
    sweep = pulse.simulate(unequal, a, b, amplitudes, levels=2)
    assert counts == []
    alone = [pulse.simulate(unequal, a, b, x, levels=2) for x in amplitudes]
    _assert_members(sweep, alone)
    assert sweep.returned == pytest.approx([r.returned for r in alone], abs=_ROUNDING)
    # The first qudit decays while the second drive finishes.
    assert np.any(sweep.returned > sweep.level_population(1, qudit=a) + _ROUNDING)


def test_members_that_call_a_classical_function_simulate_one_by_one(monkeypatch):
    q = _qubit()
    amplitudes = np.linspace(0, 0.32, 5)
    counts = _together(monkeypatch)
    sweep = pulse.simulate(flip_on_a_call, q, amplitudes)
    assert counts == []
    _assert_members(sweep, [pulse.simulate(flip_on_a_call, q, float(a)) for a in amplitudes])


def test_members_stopped_by_t_end_during_a_called_readout_simulate_one_by_one(monkeypatch):
    # The readout runs from 32 ns to 232 ns: t_end stops every member in it,
    # before the classical function has its outcome.
    q = _qubit()
    amplitudes = np.linspace(0, 0.32, 5)
    counts = _together(monkeypatch)
    sweep = pulse.simulate(flip_on_a_call, q, amplitudes, t_end=100.0)
    assert counts == []
    alone = [pulse.simulate(flip_on_a_call, q, float(a), t_end=100.0) for a in amplitudes]
    _assert_members(sweep, alone)
    assert all(member.times_ns == (0.0, 100.0) for member in sweep)


@pulse.kernel
def wait_then_flip(qudit, wait_ns: float):
    drive_line = get_drive_line(qudit)
    wait(drive_line, wait_ns * pulse.ns)
    drive(drive_line, drive_line.get_calibration(pulse.gates.X))


def test_kept_results_keep_no_module_each():
    from cudaq_pulse.compiler import ScheduledKernel

    q = _qubit()
    pulse.simulate(wait_then_flip, q, 1.0)
    gc.collect()
    before = sum(isinstance(o, ScheduledKernel) for o in gc.get_objects())
    # Each wait sets a length: each call is scheduled again, on a module of
    # its own, which a result must not keep.
    kept = [pulse.simulate(wait_then_flip, q, float(w)) for w in range(2, 302)]
    gc.collect()
    after = sum(isinstance(o, ScheduledKernel) for o in gc.get_objects())
    assert after - before < 30, after - before
    # What a result keeps is the program the calls share, and its values.
    assert kept[0]._origin[0] is kept[-1]._origin[0]
    assert kept[-1]._origin[1] == (301.0,)
    # From which the readers simulate the same call again.
    alone = pulse.simulate(wait_then_flip.lower(q, 301.0))
    assert kept[-1].gate_error(pulse.gates.X) == pytest.approx(
        alone.gate_error(pulse.gates.X), abs=1e-12
    )


@pytest.mark.parametrize("kind", ["expectation", "classical"])
def test_a_sweep_kept_until_exit_releases_its_module(kind):
    run = subprocess.run(
        [sys.executable, "-m", "tests.runtime.test_sweeps", kind],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "nanobind: leaked" not in run.stderr, run.stderr


@pytest.mark.parametrize(
    ("kernel", "values"),
    [
        (rabi, 0.16),
        (rabi, [0.12, 0.16]),
        (drive_then_expect, [0.12, 0.16]),
        (flip_on_a_call, [0.12, 0.16]),
    ],
    ids=["one", "sweep", "expectation", "classical"],
)
def test_a_result_frees_its_program_once_read_or_dropped(kernel, values):
    # A result holds the program its calls share only until a reader has
    # read the map, and in no reference cycle: dropping the result frees
    # the program at once, without the garbage collector.
    def kept(read):
        compiled = pulse.compile(kernel)
        result = pulse.simulate(compiled, _qubit(), values)
        member = result[0] if isinstance(result, pulse.SweepResult) else result
        program = weakref.ref(member._origin[0])
        del compiled, member
        if read:
            result.leakage()
            return program, result
        return program, None

    gc.collect()
    gc.disable()
    try:
        program, result = kept(read=False)
        assert program() is None
        program, result = kept(read=True)
        assert program() is None
        assert result is not None
    finally:
        gc.enable()


def test_a_copy_keeps_the_map_read_but_not_the_program():
    result = pulse.simulate(rabi, _qubit(), 0.16)
    # A shallow copy shares what the result holds; a deep copy and a pickle
    # keep no program.
    assert copy.copy(result)._origin is result._origin
    for unread in (copy.deepcopy(result), pickle.loads(pickle.dumps(result))):
        with pytest.raises(pulse.UnsupportedError, match="holds no program"):
            unread.leakage()
    error = result.gate_error(pulse.gates.X)
    for again in (copy.copy(result), copy.deepcopy(result), pickle.loads(pickle.dumps(result))):
        assert again.gate_error(pulse.gates.X) == error


def test_a_sweep_pickles():
    sweep = pulse.simulate(rabi, _qubit(), [0.1, 0.2])
    again = pickle.loads(pickle.dumps(sweep))
    assert again.shape == (2,)
    assert np.abs(again.density_matrix - sweep.density_matrix).max() == 0.0


def test_a_call_without_a_sweep_loads_nothing_of_it():
    code = (
        "import sys, cudaq_pulse as pulse\n"
        "@pulse.kernel\n"
        "def k(q, a: float):\n"
        "    drive(get_drive_line(q), square(8, a))\n"
        "r = pulse.simulate(k, pulse.quantum_system('transmon_surface17').qudits[0], 0.1)\n"
        "assert type(r) is pulse.SimulationResult\n"
        "assert 'cudaq_pulse.runtime._sweep' not in sys.modules\n"
        "@pulse.kernel\n"
        "def train(q, amplitudes: list[float]):\n"
        "    for a in amplitudes:\n"
        "        drive(get_drive_line(q), square(8, a))\n"
        "r = pulse.simulate(train, pulse.quantum_system('transmon_surface17').qudits[0], "
        "[0.1, 0.2])\n"
        "assert type(r) is pulse.SimulationResult\n"
        "assert 'cudaq_pulse.runtime._sweep' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.gpu
def test_a_sweep_on_the_gpu_is_its_members_simulations():
    q = _qubit()
    amplitudes = np.linspace(0.05, 0.3, 3)
    sweep = pulse.simulate(chevron, q, amplitudes, 0.0, backend="gpu")
    alone = [pulse.simulate(chevron, q, a, 0.0, backend="gpu") for a in amplitudes]
    _assert_members(sweep, alone, 1e-9)


@pulse.kernel
def pair_chevron(a, b, amplitude: float, detuning_hz: float):
    da, db = get_drive_line(a), get_drive_line(b)
    shift_frequency(da.tone, detuning_hz)
    drive(da, square(40 * pulse.ns, amplitude))
    drive(db, gaussian(40 * pulse.ns, 0.5 * amplitude, 10 * pulse.ns))


@pytest.mark.gpu
@pytest.mark.parametrize("pair", [False, True])
def test_a_gpu_sweep_runs_as_one_batch_of_its_members(pair, monkeypatch):
    batches = []
    execute = simulate_module._GpuBackend._execute

    def counted(self, text, states, mixed, envelopes=None):
        if envelopes is not None:
            batches.append(len(states))
        return execute(self, text, states, mixed, envelopes)

    monkeypatch.setattr(simulate_module._GpuBackend, "_execute", counted)
    if pair:
        qudits = _system().qudits[0:2]
        amplitudes = np.linspace(0.05, 0.3, 3)[:, None]
        detunings = np.array([-5e6, 0.0, 5e6])[None, :]
        sweep = pulse.simulate(pair_chevron, *qudits, amplitudes, detunings, backend="gpu")
        assert batches == [9]
        alone = [
            pulse.simulate(pair_chevron, *qudits, float(a), float(d), backend="gpu")
            for a, d in zip(
                *(g.reshape(-1) for g in np.broadcast_arrays(amplitudes, detunings)), strict=True
            )
        ]
    else:
        q = _qubit()
        amplitudes = np.linspace(0.05, 0.3, 7)
        sweep = pulse.simulate(chevron, q, amplitudes, 0.0, backend="gpu")
        assert batches == [7]
        alone = [pulse.simulate(chevron, q, a, 0.0, backend="gpu") for a in amplitudes]
    assert batches == [len(alone)]
    _assert_members(sweep, alone, 1e-9)


def test_a_custom_system_sweeps_as_a_named_one():
    system = pulse.quantum_system(
        name="sweep",
        qudits={
            0: PhysicalQudit(
                index=0, frequency_hz=5e9, anharmonicity_hz=-2e8, t1_us=20.0, t2_star_us=15.0
            )
        },
    )
    q = system.qudits[0]
    amplitudes = np.linspace(0, math.pi / 20, 4)
    sweep = pulse.simulate(chevron, q, amplitudes, 1e6, levels=2)
    _assert_members(sweep, [pulse.simulate(chevron, q, a, 1e6, levels=2) for a in amplitudes])


def test_the_stretches_of_a_range_are_found_from_its_flat_steps():
    # _segments against the step-by-step search it replaces.
    def stepwise(flat, same):
        count, found, j, pending = len(flat), [], 0, 0
        while j < count:
            k = j + 1
            if flat[j]:
                while k < count and same[k]:
                    k += 1
            if flat[j] and k - j >= 2:
                if pending < j:
                    found.append((pending, j, False))
                found.append((j, k, True))
                pending = k
            j = k
        if pending < count:
            found.append((pending, count, False))
        return tuple(found)

    rng = np.random.default_rng(7)
    for count in (1, 2, 3, 8, 40):
        for _ in range(50):
            flat = rng.random(count) < 0.6
            same = np.zeros(count, dtype=bool)
            same[1:] = flat[1:] & flat[:-1] & (rng.random(count - 1) < 0.7)
            assert simulate_module._segments(flat, same) == stepwise(flat, same)


# np.matrix warns that it is not the recommended class.
@pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")
def test_array_subclasses_are_taken_as_their_arrays(tmp_path):
    q = _qubit()
    one = np.memmap(tmp_path / "one.dat", dtype=float, mode="w+", shape=(2,))
    one[:] = [0.05, 0.1]
    rows = np.memmap(tmp_path / "rows.dat", dtype=float, mode="w+", shape=(2, 2))
    rows[:] = [[0.05, 0.1], [0.1, 0.05]]
    # For a list[float] parameter a 1-D memmap is one list, and a 2-D one
    # sweeps, as plain arrays do.
    assert isinstance(pulse.simulate(train, q, one), pulse.SimulationResult)
    _assert_members(
        pulse.simulate(train, q, rows), [pulse.simulate(train, q, list(r)) for r in rows]
    )
    assert pulse.simulate(rabi, q, one).shape == (2,)
    # A matrix and a masked array go to the kernel, which names what it takes.
    with pytest.raises(pulse.InvalidTypeError, match="must be a list of real numbers, not matrix"):
        pulse.simulate(train, q, np.matrix([0.05, 0.1]))
    with pytest.raises(pulse.InvalidValueError, match="is nan"):
        pulse.simulate(train, q, np.ma.array([0.05, 0.1], mask=[0, 1]))
    # An array of no dimensions is one value, masked or not.
    assert isinstance(pulse.simulate(rabi, q, np.ma.masked_array(0.1)), pulse.SimulationResult)


def test_a_sweep_refuses_a_matrix_that_is_not_hermitian_as_one_simulation_does():
    q = _qubit()
    start = np.zeros((5, 5), dtype=complex)
    start[0, 0], start[0, 1] = 1.0, 0.3
    options = {"levels": 5, "dt_ns": 0.04, "initial_state": start}
    with pytest.raises(pulse.InvalidValueError, match="not Hermitian"):
        pulse.simulate(chevron, q, 0.05, 0.0, **options)
    with pytest.raises(pulse.InvalidValueError, match="not Hermitian"):
        pulse.simulate(chevron, q, [0.05, 0.1], 0.0, **options)


@pytest.mark.parametrize(
    ("kernel", "start", "levels", "dt_ns"),
    [("pair_drive", 9, 3, 0.125), ("train", 3, 3, 0.25)],
)
def test_a_coarse_step_result_is_taken_back_as_a_start(kernel, start, levels, dt_ns):
    # Fixed-step RK4 at a coarse dt_ns returns density matrices with
    # slightly negative eigenvalues (-8.9e-9 and -1.2e-4 here, with no
    # warning): a later simulation takes them as they are.
    q0, q1 = _system().qudits[:2]

    def run(state):
        options = {"levels": levels, "dt_ns": dt_ns, "initial_state": state}
        if kernel == "pair_drive":
            return pulse.simulate(pair_drive, q0, q1, 0.7, **options)
        return pulse.simulate(train, q0, [0.3, 0.7, 1.1, 0.4], **options)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho = run(np.eye(start)[0]).density_matrix
        if kernel == "train":
            assert np.linalg.eigvalsh(rho).min() < -1e-5
        chained = run(rho).density_matrix
    assert np.trace(chained).real == pytest.approx(1.0, abs=1e-6)


def test_simulate_names_itself_when_a_module_gets_the_wrong_number_of_values():
    generic = rabi.lower(_qubit(), 0.1).generic
    a = np.linspace(0, 0.2, 3)
    with pytest.raises(
        pulse.InvalidTypeError,
        match=r"^simulate\(\) got 2 values for 1 float parameter \(amplitude\); "
        r"1 more than it has parameters$",
    ):
        pulse.simulate(generic, a, a)
    with pytest.raises(
        pulse.InvalidValueError, match=r"pass their values, as in simulate\(program, 0\.5\)"
    ):
        pulse.simulate(generic)
    # bind() itself keeps its name, and counts one parameter in the singular.
    with pytest.raises(
        pulse.InvalidTypeError, match=r"^bind\(\) got 2 values for 1 float parameter "
    ):
        generic.bind([0.1, 0.2])


if __name__ == "__main__":
    # Keep the sweep in the same globals as its callback until interpreter shutdown.
    if sys.argv[1] == "expectation":
        sweep = pulse.simulate(drive_then_expect, _qubit(), np.linspace(0, 0.4, 3))
        print(sweep.returned.round(3))
    else:
        sweep = pulse.simulate(flip_on_a_call, _qubit(), np.linspace(0, 0.32, 5))
        print(sweep.level_population(1).round(3))
