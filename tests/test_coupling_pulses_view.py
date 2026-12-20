# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a backend reads of a program that holds coupling lines:
``backends._coupling_pulses``, each pulse on a coupling line with no tone,
sampled, with the call of a calibration definition it came from, read in
one pass; and ``backends._drive_tones`` of such a program, read in one pass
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
    for (*_, samples, _, _, _), (_, _, expected, _, _) in zip(pulses, walked, strict=True):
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
        for line, start, s, trips, arms, call in pulses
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
    for line, _, samples, _, arms, call in pulses:
        assert (program.lines[line].qudits, arms, call) == ((0, 1), (), None)
        np.testing.assert_allclose(samples, [0.0, 0.2, 0.4, 0.4, 0.2, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("policy", POLICIES)
def test_nested_loops_of_a_kernel_give_each_pulse_its_rounds(policy):
    program = compiled(nested, policy, coupler_ns=1.5)
    pulses = same_as_tree(program)
    rounds: dict = {}
    for line, _, _, trips, _, call in pulses:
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
