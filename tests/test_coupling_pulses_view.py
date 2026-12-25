# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a backend reads of a program that holds coupling lines:
``backends._coupling_pulses``, each pulse on a coupling line with no tone,
sampled, with the call of a calibration definition it came from, read in
one pass, and each pulse at a coupling line's tone (a pump) with that
tone's frequency and phase; and ``backends._drive_tones`` of such a program, read in one pass
too, with no fall back to the whole tree.

Every pulse the one-pass read gives is the tree's: its line, start,
samples, rounds and branch arms, for the flux CZ of
``test_load_coupling_definitions`` on each control system and policy, a
program of many CZs, loops and nested loops, and a call run as a copy the
schedule made under a drive limit or for a coupler's timestep.
"""

from __future__ import annotations

import threading

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import backends
from cudaq_pulse.backends import IncompatibleBackendError
from cudaq_pulse.controller import sample_waveform
from cudaq_pulse.ops import (
    custom_samples,
    drive,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    shift_frequency,
    shift_phase,
    square,
    sync,
    wf_scale,
)

from tests import test_load_coupling_definitions as cz
from tests.test_load_schedule import POLICIES


class FluxBackend:
    """A backend that plays coupling lines on outputs of their own."""

    name = "flux"
    coupling_lines = True


class DriveBackend:
    """A backend that plays drive and readout lines only."""

    name = "drives"


def tree_pulses(program) -> list:
    """The pulses on coupling lines with no tone, as the tree gives them:
    (line, start, samples, trips, arms)."""
    lines, nodes, _ = backends._program_tree(FluxBackend(), program)
    out: list = []

    def walk(nodes, trips, arms):
        for node in nodes:
            if node[0] == "drive" and node[3] == -1 and lines[node[2]][0] == "coupling":
                samples = np.real(sample_waveform(node[8], node[5]))
                out.append((node[2], node[4], samples, trips, arms))
            elif node[0] == "for":
                walk(node[2], (*trips, node[1]), arms)
            elif node[0] == "if":
                walk(node[1], trips, (*arms, True))
                walk(node[2], trips, (*arms, False))

    walk(nodes, (), ())
    return out


def tree_drive_tones(program) -> tuple:
    """``_drive_tones`` as the fall back to the tree gave it, each node cut
    to the fields of a drive (no waveform or amplitude)."""
    lines, nodes, definitions = backends._program_tree(FluxBackend(), program)
    drives = backends._off_line(nodes, definitions, (), (), None)
    return lines, [(tuple(node[:8]), trips, arms) for node, trips, arms in drives]


def same_as_tree(program) -> list:
    """The one-pass reads of *program*, checked against the tree's; the
    pulses."""
    lines, pulses = backends._coupling_pulses(FluxBackend(), program)
    assert lines == program.lines
    walked = tree_pulses(program)
    assert [p[:2] + p[3:5] for p in pulses] == [w[:2] + w[3:] for w in walked]
    for (_, _, samples, *_), (_, _, expected, _, _) in zip(pulses, walked, strict=True):
        np.testing.assert_array_equal(samples, expected)
    found_lines, drives = backends._drive_tones(FluxBackend(), program)
    tree_lines, tree_drives = tree_drive_tones(program)
    assert list(found_lines) == list(tree_lines)
    assert [(tuple(n), tuple(t), tuple(a)) for n, t, a in drives] == [
        (n, tuple(t), tuple(a)) for n, t, a in tree_drives
    ]
    return pulses


# ── The flux CZ ─────────────────────────────────────────────────────────────


def test_a_backend_reads_the_pulses_of_a_called_flux_cz_with_its_call():
    program = cz.loaded(cz.control_system(coupler_ns=1.5), "asap")
    lines, pulses = backends._coupling_pulses(FluxBackend(), program)
    assert [
        (line, start, len(s), float(s[0]), trips, arms, call)
        for line, start, s, trips, arms, call, _ in pulses
    ] == [
        (2, 19, 24, 0.3, (), (), ("cz", 0)),
        (3, 16, 24, -0.2, (), (), ("cz", 0)),
    ]
    assert lines[2].role == "coupling" and lines[2].qudits == (0, 1)
    assert lines[3].qudits == (0,)
    for _, _, samples, *_ in pulses:
        assert samples.dtype == np.float64 and not samples.flags.writeable


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["asap-all_delayed"])
@pytest.mark.parametrize("machine", cz.MACHINES)
@pytest.mark.parametrize("policy", POLICIES)
def test_the_pulses_of_a_flux_cz_are_the_trees(policy, machine):
    program = cz.loaded(cz.control_system(**cz.MACHINES[machine]), policy)
    pulses = same_as_tree(program)
    assert [p[5] for p in pulses] == [("cz", 0), ("cz", 0)]


def test_a_flux_cz_as_written_names_its_call():
    program = cz.loaded(cz.control_system(coupler_ns=1.5), None, text=cz.calling(starts=True))
    pulses = same_as_tree(program)
    assert [(p[0], p[1], p[5]) for p in pulses] == [(2, 19, ("cz", 0)), (3, 16, ("cz", 0))]


def test_rebinding_the_flux_values_gives_the_new_samples():
    program = cz.loaded(cz.control_system(), "asap")
    rebound = program.rebind({"coupler": 0.25, "tuning": -0.15})
    _, pulses = backends._coupling_pulses(FluxBackend(), rebound)
    assert [float(p[2][0]) for p in pulses] == [0.25, -0.15]
    assert [p[5] for p in pulses] == [("cz", 0), ("cz", 0)]


def chain(n: int) -> str:
    """x then cz on (0, 1), *n* times, by name."""
    text = cz.calling()
    head = text.split("    %d2, %t2 = pulse.call @x", 1)[0]
    d0, t0, d1, t1, cab, ca = "%d0", "%t0", "%d1", "%t1", "%cab", "%ca"
    calls = []
    for k in range(n):
        calls.append(
            f"    %xa{k}, %xt{k} = pulse.call @x(%amp, {d0}, {t0}) : (f64, {cz.DT}) -> ({cz.DT})\n"
            f"    %a{k}, %b{k}, %c{k}, %e{k}, %f{k}, %g{k} = pulse.call @cz(%coupler, %tuning, "
            f"%rz_a, %rz_b,\n        %xa{k}, %xt{k}, {d1}, {t1}, {cab}, {ca})\n"
            f"        : (f64, f64, f64, f64, {cz.DT}, {cz.DT}, {cz.CL}, {cz.CL}) -> "
            f"({cz.DT}, {cz.DT}, {cz.CL}, {cz.CL})\n"
        )
        d0, t0, d1, t1, cab, ca = (f"%{c}{k}" for c in "abcefg")
    return head + "".join(calls) + "    return\n  }\n}"


@pytest.mark.parametrize("policy", POLICIES)
def test_each_call_of_a_definition_is_counted_in_program_order(policy):
    program = cz.loaded(cz.control_system(coupler_ns=1.5, tuning_ns=1.0), policy, text=chain(5))
    pulses = same_as_tree(program)
    assert [p[5] for p in pulses] == [("cz", k) for k in range(5) for _ in range(2)]
    # Equal waveforms share one array.
    assert len({id(p[2]) for p in pulses}) == 2


_NAMES = ", ".join(f'"{n}"' for n in cz.NAMES)
_ARGS = ", ".join(f"%{n}: f64" for n in cz.NAMES)
_TAKEN = f"(f64, f64, f64, f64, {cz.DT}, {cz.DT}, {cz.CL}, {cz.CL})"
_GIVEN = f"({cz.DT}, {cz.DT}, {cz.CL}, {cz.CL})"
LOOPED_MAIN = f"""module attributes {{pulse.coupling_lines, pulse.param_names = [{_NAMES}]}} {{
  func.func @main({_ARGS}, %q0: !pulse.qudit, %q1: !pulse.qudit) {{
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({cz.DT})
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({cz.DT})
    %cab = pulse.get_coupling_line %q0, %q1 : (!pulse.qudit, !pulse.qudit) -> {cz.CL}
    %ca = pulse.get_coupling_line %q0 : (!pulse.qudit) -> {cz.CL}
    %lo = arith.constant 0 : index
    %hi = arith.constant 3 : index
    %one = arith.constant 1 : index
    %r:6 = scf.for %i = %lo to %hi step %one iter_args(%a = %d0, %b = %t0, %c = %d1, %e = %t1,
        %f = %cab, %g = %ca) -> {_GIVEN} {{
      %y:6 = pulse.call @cz(%coupler, %tuning, %rz_a, %rz_b, %a, %b, %c, %e, %f, %g)
          : {_TAKEN} -> {_GIVEN}
      scf.yield %y#0, %y#1, %y#2, %y#3, %y#4, %y#5 : {cz.DT}, {cz.DT}, {cz.CL}, {cz.CL}
    }}
    return
  }}
}}"""


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_in_a_loop_is_listed_once_with_the_loops_rounds(policy):
    program = cz.loaded(cz.control_system(coupler_ns=1.5), policy, text=LOOPED_MAIN)
    pulses = same_as_tree(program)
    assert [(p[0], p[3], p[5]) for p in pulses] == [
        (2, (3,), ("cz", 0)),
        (3, (3,), ("cz", 0)),
    ]


def _without_the_call(text: str) -> str:
    """*text* cut before its call of the CZ, its function then ended."""
    return text.split("    %d2, %t2 = pulse.call @x", 1)[0] + "    return\n  }\n}"


def test_a_mark_written_in_the_loaded_text_names_no_call():
    """Only a call the loader writes out names one: a pulse the program
    writes with a pulse.from_call of its own is the program's."""
    marked = '<{duration_cycles = 8 : i64, start_cycles = 0 : i64}> {pulse.from_call = ["cz", 0]}'
    own = (
        "    %w0 = pulse.square %n0, %coupler, %z0 : i64, f64, f64 -> !pulse.waveform\n"
        f"    %cab0 = pulse.drive_baseband %cab, %w0 {marked}\n"
        f"        : {cz.CL}, !pulse.waveform -> {cz.CL}\n"
    )
    text = cz.calling(starts=True)
    text = text.replace(
        "    %ca = pulse.get_coupling_line",
        "    %n0 = arith.constant 8 : i64\n    %z0 = arith.constant 0.0 : f64\n"
        + own
        + "    %ca = pulse.get_coupling_line",
        1,
    )
    text = text.replace("%d2, %t2, %d1, %t1, %cab, %ca)", "%d2, %t2, %d1, %t1, %cab0, %ca)")
    program = cz.loaded(cz.control_system(), None, text=text)
    pulses = same_as_tree(program)
    assert [(p[0], p[1], p[5]) for p in pulses] == [
        (2, 0, None),
        (2, 16, ("cz", 0)),
        (3, 16, ("cz", 0)),
    ]
    # Without a call in the program, too.
    alone = _without_the_call(text)
    program = cz.loaded(cz.control_system(), None, text=alone)
    assert [p[5] for p in backends._coupling_pulses(FluxBackend(), program)[1]] == [None]


# ── Copies of a definition the schedule made ────────────────────────────────


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
def test_a_call_run_as_its_copy_under_a_limit_names_its_definition(policy):
    import dataclasses

    control = dataclasses.replace(cz.control_system(), max_concurrent_drives=1)
    system = cz.quantum_system(control, {"czd": cz.CZD})
    program = pulse.load(
        cz.CZD_MAIN,
        entry="main",
        qudits=list(system.qudits),
        control_system=control,
        schedule=policy,
        values={"amp": 0.1},
    )
    pulses = same_as_tree(program)
    assert [(p[0], p[1], p[5]) for p in pulses] == [(2, 0, ("czd", 0))]


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_run_as_its_copy_for_a_coupler_timestep_names_its_definition(policy):
    control = cz._stepped_coupler()
    system = cz.quantum_system(control, {"x": cz._x_of(8), "g": cz._STEPPED_G})
    program = pulse.load(
        cz._X_THEN_G,
        entry="main",
        qudits=list(system.qudits),
        control_system=control,
        schedule=policy,
        values={"a": 0.1, "b": 0.2},
    )
    pulses = same_as_tree(program)
    assert pulses and all(p[5] == ("g", 0) and p[1] % 8 == 0 for p in pulses)


# ── Kernels: no call; loops stay rolled ─────────────────────────────────────


@pulse.kernel
def looped(a, b):
    cab = get_coupling_line(a, b)
    da = get_drive_line(a)
    for _ in range(3):
        drive(da, square(16, 0.1))
        sync(da, cab)
        drive(cab, wf_scale(custom_samples([0.0, 0.5, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0]), 0.4))


@pulse.kernel
def nested(a, b):
    cab = get_coupling_line(a, b)
    ca = get_coupling_line(a)
    for _ in range(2):
        drive(ca, square(8, -0.1))
        for _ in range(4):
            sync(ca, cab)
            drive(cab, square(8, 0.2))


def compiled(kernel, policy="asap", **lines):
    control = cz.control_system(**lines)
    system = cz.quantum_system(control)
    return pulse.compile(
        kernel, quantum_system=system, control_system=control, schedule=policy
    ).lower(*system.qudits)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_loop_of_a_kernel_stays_rolled(policy):
    program = compiled(looped, policy)
    pulses = same_as_tree(program)
    # Three rounds: one pulse of three rounds, or a first round the
    # schedule peeled off and one of two.
    assert sum(int(np.prod(p[3])) for p in pulses) == 3 and len(pulses) <= 2
    for line, _, samples, _, arms, call, _ in pulses:
        assert (program.lines[line].qudits, arms, call) == ((0, 1), (), None)
        np.testing.assert_allclose(samples, [0.0, 0.2, 0.4, 0.4, 0.2, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("policy", POLICIES)
def test_nested_loops_of_a_kernel_give_each_pulse_its_rounds(policy):
    program = compiled(nested, policy, coupler_ns=1.5)
    pulses = same_as_tree(program)
    rounds: dict = {}
    for line, _, _, trips, _, call, _ in pulses:
        assert call is None
        qudits = program.lines[line].qudits
        rounds[qudits] = rounds.get(qudits, 0) + int(np.prod(trips))
    assert rounds == {(0,): 2, (0, 1): 8}


def test_the_kernel_with_the_cz_in_place_is_the_loaded_one_but_for_the_call():
    control = cz.control_system(coupler_ns=1.5)
    loaded = backends._coupling_pulses(FluxBackend(), cz.loaded(control, "asap"))[1]
    in_place = backends._coupling_pulses(FluxBackend(), cz.compiled(control, "asap"))[1]
    assert [p[:2] for p in loaded] == [p[:2] for p in in_place]
    assert [p[5] for p in in_place] == [None, None]


def test_volts_are_the_samples_over_the_lines_amplitude_per_volt():
    from cudaq_pulse import Controller, ControlSystem
    from cudaq_pulse.controller import CouplingLine

    control = ControlSystem(
        controllers=[
            Controller(drive_lines=[0, 1], readout_lines=[0, 1]).with_coupling_lines(
                [
                    CouplingLine((0, 1), amplitude_per_volt=0.8, max_volts=1.0),
                    CouplingLine(0),
                    CouplingLine(1),
                ]
            )
        ]
    )
    system = cz.quantum_system(control)
    program = pulse.compile(
        looped, quantum_system=system, control_system=control, schedule="asap"
    ).lower(*system.qudits)
    lines, [(line, _, samples, *_)] = backends._coupling_pulses(FluxBackend(), program)
    np.testing.assert_allclose(
        samples / lines[line].amplitude_per_volt, [0, 0.25, 0.5, 0.5, 0.25, 0, 0, 0]
    )


# ── Refusals, programs without coupling lines, threads ──────────────────────


def test_a_backend_that_does_not_play_coupling_lines_is_refused_by_both_reads():
    program = cz.loaded(cz.control_system(), "asap")
    for read in (backends._coupling_pulses, backends._drive_tones, backends._program_tree):
        with pytest.raises(IncompatibleBackendError, match="does not play coupling lines"):
            read(DriveBackend(), program)


def test_a_program_without_coupling_lines_has_no_coupling_pulse():
    @pulse.kernel
    def plain(a):
        drive(get_drive_line(a), square(16, 0.1))

    control = cz.control_system()
    system = cz.quantum_system(control)
    program = pulse.compile(plain, quantum_system=system, control_system=control).lower(
        system.qudits[0]
    )
    lines, pulses = backends._coupling_pulses(DriveBackend(), program)
    assert pulses == [] and lines == program.lines


def test_threads_read_one_program_alike():
    program = cz.loaded(cz.control_system(coupler_ns=1.5), "asap", text=chain(20))
    expected = backends._coupling_pulses(FluxBackend(), program)[1]
    tones = backends._drive_tones(FluxBackend(), program)
    failures: list = []

    def read() -> None:
        try:
            for _ in range(20):
                found = backends._coupling_pulses(FluxBackend(), program)[1]
                assert [p[:2] + p[3:] for p in found] == [p[:2] + p[3:] for p in expected]
                assert all(np.array_equal(a[2], b[2]) for a, b in zip(found, expected, strict=True))
                assert backends._drive_tones(FluxBackend(), program) == tones
        except BaseException as error:  # noqa: BLE001 - reported below
            failures.append(error)

    threads = [threading.Thread(target=read) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures, failures[0]


# ── Pulses at a coupling line's tone (a pump) ───────────────────────────────

CAT = pulse.quantum_system("cat_chain:2")


@pulse.kernel
def pumped(storage, buffer, amplitude: float):
    pump = get_coupling_line(storage, buffer)
    held = get_drive_line(buffer)
    camera = get_readout_line(buffer)
    drive(pump, square(40, 0.02))
    drive(pump, square(60, amplitude), tone=pump.tone)
    sync(pump, held, camera)
    m = readout(camera, square(100, 0.05))
    sync(pump, camera)
    if m:
        drive(pump, square(50, 0.04), tone=pump.tone)
    else:
        drive(pump, square(30, 0.01))
    drive(held, square(200, 0.1))


@pulse.kernel
def pumped_in_rounds(storage, buffer, rounds: int):
    pump = get_coupling_line(storage, buffer)
    held = get_drive_line(buffer)
    sync(pump, held)
    shift_phase(pump.tone, 0.5)
    for _ in range(rounds):
        drive(pump, square(20, 0.05))
        drive(pump, square(20, 0.06), tone=pump.tone)
        shift_phase(pump.tone, 0.25)
    drive(held, square(100, 0.1))


@pulse.kernel
def pumped_at_rising_frequencies(storage, buffer, rounds: int):
    pump = get_coupling_line(storage, buffer)
    for _ in range(rounds):
        drive(pump, square(20, 0.06), tone=pump.tone)
        shift_frequency(pump.tone, 1.0e6)


def test_a_pump_is_listed_in_program_order_with_its_tone_and_phase():
    program = pulse.compile(pumped).lower(CAT.qudit("C0"), CAT.qudit("B0"), 0.03)
    lines, pulses = backends._coupling_pulses(FluxBackend(), program)
    assert lines == program.lines and {lines[p[0]].role for p in pulses} == {"coupling"}
    # Its pulses with no tone and at its tone, in the order of the program:
    # (start, length, kind of samples, arms, call, tone).
    assert [(p[1], len(p[2]), p[2].dtype.kind, p[4], p[5], p[6]) for p in pulses] == [
        (0, 40, "f", (), None, None),
        (40, 60, "c", (), None, (1.0e9, 0.0, [])),
        (250, 50, "c", (True,), None, (1.0e9, 0.0, [])),
        (270, 30, "f", (False,), None, None),
    ]
    # A pump's samples are its complex envelope, read-only.
    np.testing.assert_array_equal(pulses[1][2], np.full(60, 0.03 + 0.0j))
    assert not pulses[1][2].flags.writeable
    # The rest of the program holds none of them: the readout and the
    # buffer's drive.
    rest = backends._without_coupling_lines(program).export_to_controller(version=2)
    assert sorted({e["kind"] for e in rest["events"]} - {"sync"}) == ["play", "readout"]


def _pump_events(program) -> list:
    """(start, frequency, phase) of each pump the walk of every execution
    gives, in time order."""
    from cudaq_pulse.controller import _AMPLITUDES, _PARAMETERS

    _, events = program._concrete().coupled_controller_events(_PARAMETERS, _AMPLITUDES)
    return sorted(
        (e["start_cycles"], e["frequency_hz"], e["phase_rad"])
        for e in events
        if e["kind"] == "drive" and e["line"] == 0 and e.get("frequency_hz") is not None
    )


def test_a_pump_in_a_rolled_loop_gives_how_a_round_changes_its_tone():
    found = []
    for rounds, unroll in ((3, {}), (1000, {"unroll_threshold": 0})):
        program = pulse.compile(pumped_in_rounds, **unroll).lower(
            CAT.qudit("C0"), CAT.qudit("B0"), rounds
        )
        _, pulses = backends._coupling_pulses(FluxBackend(), program)
        (plain, pump) = pulses
        assert plain[3] == pump[3] == (rounds,)
        assert plain[6] is None and plain[2].dtype.kind == "f"
        found.append(pump[6])
    # Each round's pump as the walk of every execution of the program of
    # three rounds gives it: its first round, and a round's change.
    walked = _pump_events(
        pulse.compile(pumped_in_rounds).lower(CAT.qudit("C0"), CAT.qudit("B0"), 3)
    )
    (_, f0, p0), (_, f1, p1), (_, f2, p2) = walked
    assert (f0, p0) == (1.0e9, 0.5) and f0 == f1 == f2
    assert (p1 - p0, p2 - p1) == pytest.approx((0.25, 0.25))
    for frequency, phase, (step,) in found:
        assert (frequency, phase) == (f0, p0)
        assert step == pytest.approx((0.0, 0.25))


def test_a_pump_whose_rounds_change_its_frequency_is_listed_round_by_round():
    # A loop that changes a tone's frequency is written out round by round,
    # each pump with the frequency and phase the walk of every execution
    # gives it: its phase moves by more each round.
    program = pulse.compile(pumped_at_rising_frequencies, unroll_threshold=0).lower(
        CAT.qudit("C0"), CAT.qudit("B0"), 3
    )
    walked = _pump_events(program)
    (_, _, p0), (_, _, p1), (_, _, p2) = walked
    assert p2 - p1 != pytest.approx(p1 - p0)
    _, pulses = backends._coupling_pulses(FluxBackend(), program)
    assert [(p[1], p[6][0], p[6][1]) for p in pulses] == walked
    assert all(p[3] == () and p[6][2] == [] for p in pulses)


def test_a_program_without_a_pump_lists_no_tone():
    program = cz.compiled(cz.control_system(coupler_ns=1.5), "asap")
    _, pulses = backends._coupling_pulses(FluxBackend(), program)
    assert pulses and all(len(p) == 7 and p[6] is None for p in pulses)


def test_a_pump_that_follows_a_change_of_a_qudits_tone_is_refused_by_name():
    @pulse.kernel
    def turned(storage, buffer):
        pump = get_coupling_line(storage, buffer)
        held, stored = get_drive_line(buffer), get_drive_line(storage)
        sync(pump, held, stored)
        shift_phase(stored.tone, 0.1)
        drive(pump, square(100, 0.05), tone=pump.tone)
        drive(held, square(100, 0.1))

    program = pulse.compile(turned).lower(CAT.qudit("C0"), CAT.qudit("B0"))
    with pytest.raises(pulse.UnsupportedError, match=r"which the tone of a coupling line follows"):
        backends._coupling_pulses(FluxBackend(), program)

    # A change of the drive tone of a qudit no pump's coupling moves is read.
    @pulse.kernel
    def elsewhere(storage, buffer, other):
        pump = get_coupling_line(storage, buffer)
        line = get_drive_line(other)
        sync(pump, line)
        shift_phase(line.tone, 0.1)
        drive(line, square(100, 0.05))
        drive(pump, square(100, 0.05), tone=pump.tone)

    program = pulse.compile(elsewhere).lower(CAT.qudit("C1"), CAT.qudit("B1"), CAT.qudit("C0"))
    _, pulses = backends._coupling_pulses(FluxBackend(), program)
    assert [p[6] for p in pulses] == [(1.2e9, 0.0, [])]


@pulse.kernel
def pumped_after_outcomes(storage, buffer, rounds: int):
    pump = get_coupling_line(storage, buffer)
    camera = get_readout_line(buffer)
    # The amplitude in the first arm differs from round to round, so the
    # loop is written out.
    for i in range(rounds):
        sync(pump, camera)
        m = readout(camera, square(100, 0.05))
        sync(pump, camera)
        if m:
            shift_phase(pump.tone, 0.7)
            drive(pump, square(50, 0.04 + 0.01 * i), tone=pump.tone)
        else:
            drive(pump, square(50, 0.09), tone=pump.tone)


def test_the_pumps_in_arms_of_a_written_out_loop_have_the_tones_the_walk_gives():
    # The entries give each pump the tone the walk of every execution of
    # the compiled program gives it.
    program = pulse.compile(pumped_after_outcomes).lower(CAT.qudit("C0"), CAT.qudit("B0"), 3)
    _, pulses = backends._coupling_pulses(FluxBackend(), program)
    assert [p[4] for p in pulses] == [(True,), (False,)] * 3
    walked = sorted(_pump_events(program))
    assert sorted((p[1], p[6][0], p[6][1]) for p in pulses) == walked


@pulse.kernel
def pumped_around_a_change(storage, buffer):
    pump = get_coupling_line(storage, buffer)
    camera = get_readout_line(buffer)
    drive(pump, square(20, 0.05), tone=pump.tone)
    sync(pump, camera)
    m = readout(camera, square(100, 0.05))
    sync(pump, camera)
    if m:
        shift_frequency(pump.tone, 1.0e5)
        shift_phase(pump.tone, 0.3)
        drive(pump, square(20, 0.04), tone=pump.tone)
    drive(pump, square(20, 0.03), tone=pump.tone)


def test_a_pump_before_in_and_after_an_arm_that_changes_its_tone():
    # Before the branch and in the arm that changes it, its tone is known;
    # after the branch it depends on the outcome.
    program = pulse.compile(pumped_around_a_change).lower(CAT.qudit("C0"), CAT.qudit("B0"))
    _, pulses = backends._coupling_pulses(FluxBackend(), program)
    assert [(p[1], p[4], p[6]) for p in pulses] == [
        (0, (), (1.0e9, 0.0, [])),
        (120, (True,), (1.0e9 + 1.0e5, 0.3, [])),
        (140, (), (None, None, [])),
    ]


def test_a_pump_keeps_its_tone_when_another_qudit_shifts_its_own_in_an_arm():
    system = pulse.quantum_system("cat_chain:3")

    @pulse.kernel
    def elsewhere(storage, buffer, other):
        pump = get_coupling_line(storage, buffer)
        line, camera = get_drive_line(other), get_readout_line(other)
        drive(pump, square(20, 0.05), tone=pump.tone)
        sync(pump, line, camera)
        m = readout(camera, square(100, 0.05))
        sync(line, camera)
        if m:
            shift_phase(line.tone, 0.3)
            drive(line, square(16, 0.1))

    program = pulse.compile(elsewhere).lower(
        system.qudit("C0"), system.qudit("B0"), system.qudit("B1")
    )
    assert program._concrete().tones_on_branches()
    _, pulses = backends._coupling_pulses(FluxBackend(), program)
    assert [(p[1], p[6]) for p in pulses] == [(0, (1.0e9, 0.0, []))]


@pytest.mark.parametrize("policy", POLICIES)
def test_the_pumps_of_a_measured_if_compiled_and_loaded(policy):
    from tests import test_load_coupling_lines as loads

    control, _ = loads.machines("undelayed")
    compiled = loads.compiled_on(loads.measured_if, control, policy)
    text, qudits = loads.as_written(compiled)
    loaded = pulse.load(
        loads.unscheduled(text),
        entry="main",
        qudits=qudits,
        control_system=control,
        schedule=policy,
    )
    for program in (compiled, loaded):
        _, pulses = backends._coupling_pulses(FluxBackend(), program)
        assert [(p[4], p[6]) for p in pulses] == [
            ((), (2.0e9, 0.0, [])),
            ((True,), (2.0e9 + 1.0e5, 0.0, [])),
        ]
