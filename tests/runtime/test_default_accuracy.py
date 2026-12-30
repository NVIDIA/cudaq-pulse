# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``simulate``'s ``accuracy``: a step chosen to a stated accuracy.

Without it, ``simulate`` keeps the schedule step, ``_default_step`` (0.05
ns, or 20 per period of the fastest frequency), exactly as before. Given,
on the CPU a shaped stretch may take a longer step, and each entry of the
density matrix stays within it of a run at a quarter of that schedule step.
It is refused with ``dt_ns``, a constant stretch stays exact, and a
recurring stretch reuses the step it kept.
"""

from __future__ import annotations

import math
import os
import runpy
import shutil
from importlib.util import find_spec
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit
from cudaq_pulse.runtime import _propagate, _sweep
from cudaq_pulse.runtime._sweep import SweepResult
from cudaq_pulse.runtime.simulate import (
    _coarsest_step,
    _default_step,
    _reset_stretch_account,
)

from tests._handles import Q
from tests._sources import whole_tree
from tests.physics._sim import quantum_system as physics_system
from tests.runtime._lowering import on
from tests.runtime.test_simulate import (
    _rabi,
    _shaped,
    _short_shaped,
    _target,
    conditional_flip,
    measure,
)
from tests.test_examples import _OPTIONAL_TOOLS, _prepare_optional_example

pytestmark = pytest.mark.level2

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
# Same slow and GPU-only scripts the example runner sets aside. Each still
# calls ``simulate``; the mechanism tests below cover that call.
_SKIP_EXAMPLES = {
    "21_calibration_protocol.py",
    "24_pipelined_calibration.py",
    "25_precompiled_branches.py",
    "26_drift_following.py",
    "stabilized_cat.py",
    "transmon_surface17_flux_cz.py",
    "transmon_surface17_evolve_gpu.py",
    "27_realtime_decoding.py",
}
# A build tree stages the package in build/<dir>/python and cudaq-pulse-opt in
# build/<dir>/bin; an installation puts the tool on PATH itself.
_BUILD_BIN = Path(pulse.__file__).parent.parent.parent / "bin"
# The accuracy these tests ask for.
ACC = 1e-8


def _issue_program(levels: int):
    qs = pulse.quantum_system("transmon_surface17")

    @pulse.kernel
    def x_pulse(qudit):
        drive(get_drive_line(qudit), gaussian(40 * pulse.ns, 0.1, 10 * pulse.ns))

    lowered = x_pulse.lower(qs.qudits[0])
    return lowered, levels


def _long_program(levels: int):
    # Long enough on one qudit to be worth estimating (_WORTH_ESTIMATING):
    # the 40 ns pulse keeps the schedule step there, where the runs would
    # cost about what they save.
    qs = pulse.quantum_system("transmon_surface17")

    @pulse.kernel
    def slow_x_pulse(qudit):
        drive(get_drive_line(qudit), gaussian(200 * pulse.ns, 0.02, 50 * pulse.ns))

    lowered = slow_x_pulse.lower(qs.qudits[0])
    return lowered, levels


def _lower(kernel, n=1, system=None):
    dev = system if system is not None else _target(n)
    return on(dev, kernel, *[Q[i] for i in range(n)])


def _assert_accurate(lowered, levels, **options) -> float:
    """The default result against a quarter of the schedule step.

    It stays within ``ACC``. Where the schedule step itself is
    already farther than that (the step is never made finer), the default is
    no farther than that schedule step."""
    schedule = _default_step(lowered, levels=levels)
    default = pulse.simulate(lowered, levels=levels, accuracy=ACC, **options).density_matrix
    reference = pulse.simulate(lowered, levels=levels, dt_ns=schedule / 4, **options).density_matrix
    got = float(np.abs(default - reference).max())
    if got <= ACC:
        return got
    today = pulse.simulate(lowered, levels=levels, dt_ns=schedule, **options).density_matrix
    today_err = float(np.abs(today - reference).max())
    assert got <= today_err * (1 + 1e-6) + 1e-15, (
        f"default {got:.3e} is past both {ACC:.0e} and the schedule step's {today_err:.3e}"
    )
    return got


def _schedule_steps(lowered, levels) -> tuple[float, int]:
    schedule = _default_step(lowered, levels=levels)
    result = pulse.simulate(lowered, levels=levels)
    t0, t1 = result.times_ns
    steps = max(1, math.ceil((t1 - t0) / schedule - 1e-9))
    return schedule, steps


def test_a_long_gaussian_is_within_tolerance_in_fewer_steps_than_today():
    lowered, levels = _long_program(2)
    schedule = _default_step(lowered, levels=levels)
    account = _reset_stretch_account()
    default = pulse.simulate(lowered, levels=levels, accuracy=ACC)
    t0, t1 = default.times_ns
    schedule_steps = max(1, math.ceil((t1 - t0) / schedule - 1e-9))
    assert account.applied_steps < schedule_steps
    assert account.applied_steps > 0
    assert account.step is not None and math.isfinite(account.step)
    assert account.step >= schedule * (1 - 1e-9)
    ceiling = _coarsest_step(
        lowered.quantum_system._description,
        lowered.qudits,
        levels,
        lowered.quantum_system.clock_ghz,
        schedule,
    )
    assert account.step <= ceiling * (1 + 1e-6)
    cycle = 1.0 / lowered.quantum_system.clock_ghz
    per_cycle = cycle / account.step
    assert per_cycle == pytest.approx(round(per_cycle), abs=1e-6)
    reference = pulse.simulate(lowered, levels=levels, dt_ns=schedule / 4).density_matrix
    assert np.abs(default.density_matrix - reference).max() <= ACC


def _within_reference(lowered, levels, divisor=8) -> float:
    """The default result's largest entry off a run at 1/*divisor* of the
    schedule step, where it is past ``ACC`` and past the
    schedule step's own; 0 otherwise."""
    schedule = _default_step(lowered, levels=levels)
    default = pulse.simulate(lowered, levels=levels, accuracy=ACC).density_matrix
    reference = pulse.simulate(lowered, levels=levels, dt_ns=schedule / divisor).density_matrix
    today = pulse.simulate(lowered, levels=levels, dt_ns=schedule).density_matrix
    got = float(np.abs(default - reference).max())
    today_err = float(np.abs(today - reference).max())
    return got if got > ACC and got > today_err * 1.01 else 0.0


@pytest.mark.parametrize("amplitude", [0.02, 0.1, 0.3])
@pytest.mark.parametrize("offset_ghz", [0.05, 0.25, 0.5, 1.0, 2.0, 4.0])
def test_a_tone_moved_off_its_qudit_is_resolved(offset_ghz, amplitude):
    # The tone's offset turns the drive's coefficients, which the frequency
    # bound does not hold: a longer step's runs would sample that turn too
    # rarely to see it and agree with each other. The envelope's own rate
    # keeps such steps out.
    qs = pulse.quantum_system("transmon_surface17")

    @pulse.kernel
    def moved(qudit, offset: float, amp: float):
        d = get_drive_line(qudit)
        shift_frequency(d.tone, offset)
        drive(d, gaussian(200 * pulse.ns, amp, 50 * pulse.ns))

    lowered = moved.lower(qs.qudits[0], offset_ghz * 1e9, amplitude / 5)
    assert _within_reference(lowered, 2) == 0.0


def test_the_stated_accuracy_holds_for_the_whole_program():
    # Fifty pulses with gaps between them: each stretch is held to its share
    # of the accuracy, by its length, so their errors add to no more than it.
    qs = pulse.quantum_system("transmon_lattice:3")

    @pulse.kernel
    def rounds(qudit, count: int, amp: float):
        d = get_drive_line(qudit)
        for _ in range(count):
            drive(d, gaussian(200 * pulse.ns, amp, 50 * pulse.ns))
            wait(d, 7)

    for amp in (0.004, 0.01, 0.016):
        lowered = rounds.lower(qs.qudits[0], 50, amp)
        assert _within_reference(lowered, 2, divisor=4) == 0.0


def test_a_short_pulse_on_one_qudit_keeps_the_schedule_step():
    # 800 schedule steps of a 4 x 4 map: estimating would cost about what a
    # longer step saves, and more than 1% where it then keeps the schedule.
    lowered, levels = _issue_program(2)
    account = _reset_stretch_account()
    pulse.simulate(lowered, levels=levels, accuracy=ACC)
    assert account.estimates == 0
    assert account.step == pytest.approx(_default_step(lowered, levels=levels))


def test_a_stretch_whose_longest_step_is_short_keeps_the_schedule_step():
    # Three levels: 20 steps per period of the anharmonicity allow at most
    # 0.125 ns, under _ESTIMATE_FROM schedule steps, where estimating would
    # cost more than the longer step saves. Nothing is estimated.
    lowered, _ = _issue_program(3)
    schedule = _default_step(lowered, levels=3)
    account = _reset_stretch_account()
    pulse.simulate(lowered, levels=3, accuracy=ACC)
    assert account.estimates == 0
    assert account.step == pytest.approx(schedule)


def test_a_coherence_is_not_given_a_step_the_ground_state_allowed():
    # Levels 0 and 2 of this pulse already disagree with a quarter of the
    # schedule step by about 2e-6 at 0.05 ns, so the step stays there.
    lowered, _ = _issue_program(3)
    psi = np.zeros(3, dtype=complex)
    psi[0] = psi[2] = 1.0 / math.sqrt(2.0)
    rho = np.outer(psi, psi.conj())
    account = _reset_stretch_account()
    pulse.simulate(lowered, levels=3, initial_state=rho, accuracy=ACC)
    schedule = _default_step(lowered, levels=3)
    assert account.step == pytest.approx(schedule)
    _assert_accurate(lowered, 3, initial_state=rho)


def test_a_stretch_reuses_its_maps_from_another_state():
    # The maps are kept by the stretch's coefficients and step, not by the
    # state: a run from another state compares the kept maps on it and
    # builds none.
    lowered, _ = _long_program(2)
    _propagate.clear_cache()
    account = _reset_stretch_account()
    pulse.simulate(lowered, levels=2, accuracy=ACC)
    assert account.estimates > 0
    excited = np.diag([0.0, 1.0]).astype(complex)
    account = _reset_stretch_account()
    pulse.simulate(lowered, levels=2, initial_state=excited, accuracy=ACC)
    assert account.estimates == 0
    _assert_accurate(lowered, 2, initial_state=excited)


def test_a_constant_stretch_is_exact_and_not_stepped():
    lowered = _lower(_rabi(math.pi / 20))
    schedule = _default_step(lowered, levels=2)
    account = _reset_stretch_account()
    default = pulse.simulate(lowered, levels=2, accuracy=ACC).density_matrix
    assert account.applied_steps == 0
    assert account.estimates == 0
    reference = pulse.simulate(lowered, levels=2, dt_ns=schedule / 4).density_matrix
    assert np.abs(default - reference).max() <= 1e-9


def test_the_chosen_step_is_reused():
    lowered, _ = _long_program(2)
    _propagate.clear_cache()
    account = _reset_stretch_account()
    first = pulse.simulate(lowered, levels=2, accuracy=ACC).density_matrix
    assert account.estimates > 0
    taken = account.applied_steps
    account = _reset_stretch_account()
    second = pulse.simulate(lowered, levels=2, accuracy=ACC).density_matrix
    assert account.estimates == 0
    assert account.applied_steps == taken
    np.testing.assert_array_equal(first, second)


def test_maps_only_estimated_with_are_kept_apart():
    # The runs that estimate a stretch's step go to their own cache, so a
    # session's estimates never push the maps it applies out of the cache.
    lowered, _ = _long_program(2)
    _propagate.clear_cache()
    pulse.simulate(lowered, levels=2, accuracy=ACC)
    estimated, applied = set(_propagate._estimates), set(_propagate._cache)
    # At least the coarse run's map was only estimated with: it is not in
    # the cache of applied maps.
    assert estimated - applied
    _propagate.clear_cache()
    assert not _propagate._estimates and not _propagate._choices


def test_programs_from_the_simulate_suite_stay_within_the_stated_accuracy():
    cases = [
        (_lower(_shaped), 2),
        (_lower(_shaped), 3),
        (_lower(_shaped), 4),
        (_lower(_short_shaped), 2),
        (_lower(_short_shaped), 3),
        (_lower(_short_shaped), 6),
        (_lower(_rabi(math.pi / 40)), 2),
        (_lower(conditional_flip, n=2), 2),
        (_lower(measure), 2),
        (_lower(measure), 3),
    ]
    for lowered, levels in cases:
        _assert_accurate(lowered, levels)


def test_programs_from_the_physics_suite_stay_within_the_stated_accuracy():
    one = physics_system([5.0e9], [-200.0e6])
    lossy = physics_system([5.0e9], [-200.0e6], t1_us=20.0, t2_us=10.0)
    pair = physics_system([5.0e9, 7.1e9], [-180.0e6, -220.0e6], couplings=[(0, 1, 5.0e6)])

    @pulse.kernel
    def shaped(q):
        drive(get_drive_line(q), gaussian(40, 0.05, 10))

    @pulse.kernel
    def dragged(q):
        drive(get_drive_line(q), drag(40, 0.08, 10, -0.3))

    @pulse.kernel
    def square_pair(q0, q1):
        drive(get_drive_line(q0), square(20, 0.02))
        drive(get_drive_line(q1), square(20, 0.02))

    cases = [
        (_lower(shaped, system=one), 2),
        (_lower(shaped, system=one), 3),
        (_lower(dragged, system=one), 3),
        (_lower(shaped, system=lossy), 2),
        (on(pair, square_pair, Q[0], Q[1]), 2),
        (_oscillator_drive(), 4),
        (_one_atom(), 2),
    ]
    for lowered, levels in cases:
        _assert_accurate(lowered, levels)


def _oscillator_drive():
    dev = pulse.quantum_system(
        name="oscillator",
        qudits={
            0: PhysicalQudit(
                0,
                5.0e9,
                0.0,
                0.0,
                anharmonicity_hz=0.0,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
        },
    )

    @pulse.kernel
    def displace(q):
        drive(get_drive_line(q), gaussian(30, 0.04, 8))

    return on(dev, displace, Q[0])


def _one_atom():
    from tests.physics.test_neutral_atom_model import _atoms

    dev = _atoms([(0.0, 0.0)])

    @pulse.kernel
    def pulse_atom(q):
        drive(get_drive_line(q), gaussian(40, 0.2, 10))

    return on(dev, pulse_atom, Q[0])


@pulse.kernel
def _pair(first, second, amplitude: float):
    drive(get_drive_line(first), gaussian(24 * pulse.ns, amplitude, 6 * pulse.ns))
    drive(get_drive_line(second), gaussian(24 * pulse.ns, 0.5 * amplitude, 6 * pulse.ns))


def test_a_sweep_keeps_the_schedule_step():
    # Two qubits of 2 levels: dimension 4, where a single call may take a
    # longer step. The members of a sweep keep the schedule step, as a sweep
    # with that step passed does, and each is within the stated accuracy of
    # its single call.
    qs = pulse.quantum_system("transmon_surface17").qudits
    amplitudes = np.linspace(0.05, 0.4, 5)
    account = _reset_stretch_account()
    swept = pulse.simulate(_pair, qs[0], qs[1], amplitudes, levels=2, accuracy=ACC)
    assert account.estimates == 0
    schedule = _default_step(_pair.lower(qs[0], qs[1], 0.1), levels=2)
    fixed = pulse.simulate(_pair, qs[0], qs[1], amplitudes, levels=2, dt_ns=schedule)
    assert np.abs(swept.density_matrix - fixed.density_matrix).max() <= 1e-14
    longer = False
    for k, amplitude in enumerate(amplitudes):
        account = _reset_stretch_account()
        single = pulse.simulate(_pair, qs[0], qs[1], amplitude, levels=2, accuracy=ACC)
        longer = longer or account.step > schedule * (1 + 1e-9)
        assert np.abs(swept[k].density_matrix - single.density_matrix).max() <= ACC
    # A single call did take a longer step: the comparison is not empty.
    assert longer


def test_no_program_above_takes_more_steps_than_the_schedule():
    lowered = _lower(_shaped)
    for levels in (2, 3, 4):
        account = _reset_stretch_account()
        schedule, steps = _schedule_steps(lowered, levels)
        # _schedule_steps itself simulated; count a fresh run.
        account = _reset_stretch_account()
        pulse.simulate(lowered, levels=levels, accuracy=ACC)
        assert account.applied_steps <= steps


@pytest.mark.skipif(not whole_tree(), reason="needs the complete source-tree example suite")
def test_shipped_examples_that_simulate_stay_within_the_stated_accuracy(monkeypatch, tmp_path):
    checked = []
    real = pulse.simulate

    def wrapped(program, *args, **kwargs):
        if kwargs.get("dt_ns") is None and kwargs.get("backend", "cpu") == "cpu":
            kwargs = {**kwargs, "accuracy": ACC}
        result = real(program, *args, **kwargs)
        if isinstance(result, SweepResult):
            found = _sweep.swept(program, args)
            # A sweep: its first, middle and last members, each against a
            # finer step, as a single call of the member's values is.
            members = np.asarray(result._members).reshape(-1)
            for k in sorted({0, len(members) // 2, len(members) - 1}):
                _check(program, found.members[k], kwargs, members[k])
            return result
        _check(program, args, kwargs, result)
        return result

    def _check(program, args, kwargs, result):
        kwargs = {k: v for k, v in kwargs.items() if k != "accuracy"}
        # Above 4 levels in all the default step is the adaptive
        # Dormand-Prince one, held to its own tolerance, not this one.
        small = np.shape(result.density_matrix)[0] <= _propagate.MAX_MAPPED_DIM
        if small and kwargs.get("dt_ns") is None and kwargs.get("backend", "cpu") == "cpu":
            lowered = _lowered_call(program, args)
            if lowered is not None:
                schedule = _default_step(lowered, levels=kwargs.get("levels"))
                reference = real(program, *args, dt_ns=schedule / 4, **kwargs)
                diff = float(np.abs(result.density_matrix - reference.density_matrix).max())
                checked.append(diff)
                if diff > ACC:
                    today = real(program, *args, dt_ns=schedule, **kwargs)
                    today_err = float(np.abs(today.density_matrix - reference.density_matrix).max())
                    assert diff <= today_err * (1 + 1e-6) + 1e-15, (
                        f"diff={diff:.3e} schedule={today_err:.3e}"
                    )

    monkeypatch.setattr(pulse, "simulate", wrapped)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.delenv("CUDAQ_PULSE_QUANTUM_SYSTEM", raising=False)
    if (_BUILD_BIN / "cudaq-pulse-opt").exists():
        monkeypatch.setenv("PATH", f"{_BUILD_BIN}{os.pathsep}{os.environ.get('PATH', '')}")
    tool = shutil.which("cudaq-pulse-opt") is not None
    scripts = sorted(
        p
        for p in _EXAMPLES.rglob("*.py")
        if p.name not in _SKIP_EXAMPLES
        and (p.name not in _OPTIONAL_TOOLS or find_spec(_OPTIONAL_TOOLS[p.name]) is not None)
        and "simulate" in p.read_text()
        # An example that runs cudaq-pulse-opt exits when the tool is not
        # there; the example runner covers it where it is.
        and (tool or "cudaq-pulse-opt" not in p.read_text())
    )
    assert scripts
    for path in scripts:
        with monkeypatch.context() as environment:
            _prepare_optional_example(path, environment, tmp_path)
            environment.syspath_prepend(str(path.parent))
            runpy.run_path(str(path), run_name="__main__")
    assert checked, "no example simulated at the default step"


def _lowered_call(program, args):
    from cudaq_pulse.compiler import ScheduledKernel

    if isinstance(program, ScheduledKernel):
        if args:
            raise AssertionError("a scheduled program was simulated with arguments")
        return program
    return program.lower(*args)
