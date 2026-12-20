# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every reader of a program's drive starts gives the same start under each
policy, after a rolled nest too: the module's ``start_cycles`` (the program
tree of ``backends._program_tree``, ``ScheduledKernel.schedule`` and the
module's ``events()``), the module a call's values are put into
(``_concrete()``, which the controller export and the GPU simulation read),
and ``export_to_controller()`` itself, in formats /1 and /2.

A call whose float values set no length keeps its module's schedule
(``rescheduled`` is False). One with a float parameter that reaches nothing
was scheduled again when its values were put in: a copy whose branches and
loops lose the results nothing reads, which rcp and alap_rcp can place
otherwise. On delayed lines under alap_rcp, ``k144`` (a generated kernel
that ends in a measured branch) then took the forward schedule in its
export only, while the module, which is what the kernel as written compiles
to and what the CPU simulation plays, had the backward one.

A program compiled again for other line delays keeps a call's schedule too,
so it is scheduled from the module before scheduling, as a fresh compile
is: scheduled a second time, a module put a tone change elsewhere, and its
export gave other phases (``after_branches``); and a call of it that is
scheduled again was folded without the pattern passes the program ran
(``k12``).

``after_nest`` is the kernel the drive-tones read found the mismatch with
(line 1's drive after the nest, then at 288 under rcp and 352 under
alap_rcp in the module, 272 in the export), already right before this fix:
it stays as a guard, with the other generated kernels of that read's consistency fuzz
whose export had a drive start the module did not, each on the control
system it failed on.
"""

from __future__ import annotations

import collections
import itertools
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import backends, controller
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_frequency,
    square,
    sync,
    wait,
)

from tests._handles import with_line_delays

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
SYSTEM = pulse.quantum_system("transmon_lattice:3")


@pulse.kernel
def after_nest(a, b, c, x: float):
    d = [get_drive_line(a), get_drive_line(b), get_drive_line(c)]
    e0 = d[0].tones[(1, 2)]
    e1 = d[1].tones[(0, 2)]
    for _ in range(3):
        shift_frequency(e0, x)
        for _ in range(2):
            drive(d[0], square(16, 0.06), tone=d[1].tone)
            drive(d[2], square(32, 0.07))
            drive(d[0], square(48, 0.08), tone=e0)
    drive(d[1], square(32, 0.08), tone=e1)


@pulse.kernel
def after_nest_unused(a, b, c, x: float, w: float):
    d = [get_drive_line(a), get_drive_line(b), get_drive_line(c)]
    e0 = d[0].tones[(1, 2)]
    e1 = d[1].tones[(0, 2)]
    for _ in range(3):
        shift_frequency(e0, x)
        for _ in range(2):
            drive(d[0], square(16, 0.06), tone=d[1].tone)
            drive(d[2], square(32, 0.07))
            drive(d[0], square(48, 0.08), tone=e0)
    drive(d[1], square(32, 0.08), tone=e1)


# after_nest with its loops written out. Each drive has an amplitude of its
# own, so that no two of them fuse into one pulse, as two drives of
# different iterations of the rolled loops cannot.
@pulse.kernel
def written_out(a, b, c, x: float):
    d = [get_drive_line(a), get_drive_line(b), get_drive_line(c)]
    e0 = d[0].tones[(1, 2)]
    e1 = d[1].tones[(0, 2)]
    shift_frequency(e0, x)
    drive(d[0], square(16, 0.0600), tone=d[1].tone)
    drive(d[2], square(32, 0.0700))
    drive(d[0], square(48, 0.0800), tone=e0)
    drive(d[0], square(16, 0.0601), tone=d[1].tone)
    drive(d[2], square(32, 0.0701))
    drive(d[0], square(48, 0.0801), tone=e0)
    shift_frequency(e0, x)
    drive(d[0], square(16, 0.0602), tone=d[1].tone)
    drive(d[2], square(32, 0.0702))
    drive(d[0], square(48, 0.0802), tone=e0)
    drive(d[0], square(16, 0.0603), tone=d[1].tone)
    drive(d[2], square(32, 0.0703))
    drive(d[0], square(48, 0.0803), tone=e0)
    shift_frequency(e0, x)
    drive(d[0], square(16, 0.0604), tone=d[1].tone)
    drive(d[2], square(32, 0.0704))
    drive(d[0], square(48, 0.0804), tone=e0)
    drive(d[0], square(16, 0.0605), tone=d[1].tone)
    drive(d[2], square(32, 0.0705))
    drive(d[0], square(48, 0.0805), tone=e0)
    drive(d[1], square(32, 0.08), tone=e1)


# A tone change after measured branches, on delayed lines: compiled for one
# set of delays and then another, it was scheduled a second time and its
# last shift_frequency landed elsewhere than a fresh compile puts it.
@pulse.kernel
def after_branches(a, b, c, x: float):
    d = [get_drive_line(a), get_drive_line(b), get_drive_line(c)]
    r = get_readout_line(a)
    e0 = d[1].tones[(0, 2)]
    sync(d[0], d[1], d[2], r)
    if readout(r, square(64, 0.2)):
        shift_frequency(e0, -x)
        sync(d[0], d[1], d[2], r)
        if readout(r, square(64, 0.2)):
            for _ in range(3):
                wait(d[2], 37)
            drive(d[2], square(32, 0.08), tone=e0)
            drive(d[2], square(32, 0.08), tone=e0)
            for _ in range(3):
                shift_frequency(e0, -x)
                drive(d[2], square(16, 0.08), tone=e0)
                drive(d[1], square(32, 0.06), tone=d[1].tones[(0, 1)])
        else:
            drive(d[1], square(48, 0.08), tone=e0)
            shift_frequency(e0, 2.0e6)
            for _ in range(3):
                drive(d[1], square(48, 0.07), tone=d[2].tones[(0, 1)])
            drive(d[2], square(48, 0.08), tone=e0)
    drive(d[1], square(16, 0.05), tone=d[0].tone)
    shift_frequency(d[2].tone, -x)
    drive(d[0], square(48, 0.06), tone=d[1].tone)


@pulse.kernel
def sub_waits(dl, v: float):
    wait(dl, v)
    drive(dl, square(16, 0.05))


# A call that is scheduled again (its float sets a wait length) of a program
# compiled again for other line delays: it was folded without the pattern
# passes the program ran, and its adjacent drives were not fused.
@pulse.kernel
def k12(a, b, c, x: float, n: int, w: float, u: float):
    d = [get_drive_line(a), get_drive_line(b), get_drive_line(c)]
    r = get_readout_line(a)  # noqa: F841 - its readout line numbers the lines
    e0 = d[2].tones[(1, 2)]
    for _ in range(2):
        drive(d[1], square(48, 0.06))
        sub_waits(d[0], w)
        drive(d[1], square(16, 0.05), tone=d[0].tones[(0, 1)])
        for _ in range(n):
            for _ in range(n):
                shift_frequency(e0, x)
            drive(d[1], square(16, 0.06))


# The consistency fuzz's kernels (generated, kept as generated).
@pulse.kernel
def k144(a, b, c, x: float, n: int, w: float):
    d = [get_drive_line(a), get_drive_line(b), get_drive_line(c)]
    r = get_readout_line(a)
    e0 = d[0].tones[(0, 2)]
    e1 = d[0].tones[(1, 2)]
    drive(d[1], square(32, 0.06), tone=d[1].tone)
    drive(d[0], square(32, 0.05))
    drive(d[2], square(32, 0.07))
    sync(d[0], d[1], d[2], r)
    bit46 = readout(r, square(64, 0.2))
    sync(d[0], d[1], d[2], r)
    if bit46:
        for _ in range(n):
            drive(d[0], square(48, 0.08), tone=e1)
            for _ in range(3):
                drive(d[0], square(48, 0.05), tone=d[0].tones[(0, 1)])
                drive(d[1], square(32, 0.08), tone=e1)
                drive(d[2], square(32, 0.07))
            drive(d[1], square(16, 0.06), tone=d[1].tone)
        drive(d[2], square(32, 0.08), tone=e0)
        drive(d[1], square(16, 0.06))
        drive(d[2], square(48, 0.07), tone=d[2].tones[(0, 1)])
    else:
        for _ in range(n):
            drive(d[1], square(16, 0.08), tone=e1)


# k144 without the float parameters, which reach nothing: a call puts no
# value into it.
@pulse.kernel
def k144_without_floats(a, b, c, n: int):
    d = [get_drive_line(a), get_drive_line(b), get_drive_line(c)]
    r = get_readout_line(a)
    e0 = d[0].tones[(0, 2)]
    e1 = d[0].tones[(1, 2)]
    drive(d[1], square(32, 0.06), tone=d[1].tone)
    drive(d[0], square(32, 0.05))
    drive(d[2], square(32, 0.07))
    sync(d[0], d[1], d[2], r)
    bit46 = readout(r, square(64, 0.2))
    sync(d[0], d[1], d[2], r)
    if bit46:
        for _ in range(n):
            drive(d[0], square(48, 0.08), tone=e1)
            for _ in range(3):
                drive(d[0], square(48, 0.05), tone=d[0].tones[(0, 1)])
                drive(d[1], square(32, 0.08), tone=e1)
                drive(d[2], square(32, 0.07))
            drive(d[1], square(16, 0.06), tone=d[1].tone)
        drive(d[2], square(32, 0.08), tone=e0)
        drive(d[1], square(16, 0.06))
        drive(d[2], square(48, 0.07), tone=d[2].tones[(0, 1)])
    else:
        for _ in range(n):
            drive(d[1], square(16, 0.08), tone=e1)


@pulse.kernel
def k604(a, b, c, x: float, n: int, w: float):
    d = [get_drive_line(a), get_drive_line(b), get_drive_line(c)]
    r = get_readout_line(a)
    e0 = d[0].tones[(0, 2)]
    for _ in range(n):
        for _ in range(3):
            for _ in range(2):
                shift_frequency(d[1].tone, -x)
            for _ in range(n):
                drive(d[2], square(16, 0.08), tone=e0)
                drive(d[1], square(16, 0.07), tone=d[2].tones[(0, 1)])
                drive(d[0], square(48, 0.05))
            drive(d[0], square(32, 0.08), tone=e0)
        for _ in range(3):
            drive(d[1], square(32, 0.07), tone=d[2].tones[(0, 1)])
            drive(d[2], square(32, 0.08), tone=e0)
        drive(d[0], square(48, 0.08), tone=e0)
    drive(d[2], square(16, 0.05), tone=d[0].tones[(0, 1)])
    sync(d[0], d[1], d[2], r)
    bit509 = readout(r, square(64, 0.2))
    sync(d[0], d[1], d[2], r)
    if bit509:
        drive(d[1], square(32, 0.06))
        drive(d[2], square(16, 0.07))
        drive(d[1], square(48, 0.08), tone=e0)
    else:
        drive(d[2], square(32, 0.08), tone=e0)
        drive(d[0], square(48, 0.08), tone=e0)


@pulse.kernel
def k1030(a, b, c, x: float, n: int, w: float):
    d = [get_drive_line(a), get_drive_line(b), get_drive_line(c)]
    r = get_readout_line(a)
    e0 = d[1].tones[(1, 2)]
    sync(d[0], d[1], d[2], r)
    bit463 = readout(r, square(64, 0.2))
    sync(d[0], d[1], d[2], r)
    if bit463:
        for _ in range(3):
            for _ in range(2):
                drive(d[1], square(32, 0.06), tone=d[1].tones[(0, 1)])
                drive(d[1], square(32, 0.08), tone=e0)
            drive(d[0], square(16, 0.07), tone=d[2].tones[(0, 1)])
        drive(d[1], square(16, 0.08), tone=e0)
        for _ in range(2):
            drive(d[1], square(16, 0.08), tone=e0)
            drive(d[1], square(16, 0.07), tone=d[2].tones[(0, 1)])
            drive(d[2], square(48, 0.06), tone=d[1].tone)
            shift_frequency(e0, x)
        drive(d[0], square(32, 0.08), tone=e0)
    wait(d[2], 37)


@pulse.kernel
def k1158(a, b, c, x: float, n: int, w: float):
    d = [get_drive_line(a), get_drive_line(b), get_drive_line(c)]
    r = get_readout_line(a)
    e0 = d[0].tones[(1, 2)]
    e1 = d[1].tones[(0, 2)]
    sync(d[0], d[1], d[2], r)
    bit508 = readout(r, square(64, 0.2))
    sync(d[0], d[1], d[2], r)
    if bit508:
        wait(d[1], 16)
        sync(d[0], d[1], d[2], r)
        bit637 = readout(r, square(64, 0.2))
        sync(d[0], d[1], d[2], r)
        if bit637:
            sync(d[0], d[1], d[2], r)
            bit445 = readout(r, square(64, 0.2))
            sync(d[0], d[1], d[2], r)
            if bit445:
                drive(d[0], square(32, 0.05))
                drive(d[1], square(32, 0.08), tone=e0)
            sync(d[0], d[1], d[2], r)
            bit706 = readout(r, square(64, 0.2))
            sync(d[0], d[1], d[2], r)
            if bit706:
                drive(d[2], square(48, 0.05), tone=d[0].tone)
                drive(d[2], square(32, 0.07))
                drive(d[1], square(32, 0.06))
                sync(d[0], d[1], d[2], r)
            for _ in range(2):
                drive(d[1], square(48, 0.07), tone=d[2].tones[(0, 1)])
                drive(d[1], square(48, 0.08), tone=e1)
        else:
            sync(d[0], d[1], d[2], r)
            bit492 = readout(r, square(64, 0.2))
            sync(d[0], d[1], d[2], r)
            if bit492:
                drive(d[1], square(32, 0.08), tone=e0)
            else:
                drive(d[0], square(48, 0.06), tone=d[1].tone)
                sync(d[0], d[1], d[2], r)
                shift_frequency(e0, 2.0e6)
            for _ in range(3):
                drive(d[1], square(32, 0.05), tone=d[0].tone)
        drive(d[0], square(48, 0.05), tone=d[0].tone)
    else:
        for _ in range(n):
            for _ in range(2):
                shift_frequency(e0, 2.0e6)
                shift_frequency(e0, 2.0e6)
                drive(d[2], square(48, 0.07))
            drive(d[0], square(48, 0.06), tone=d[1].tone)
            sync(d[0], d[1], d[2], r)
        sync(d[0], d[1], d[2], r)
        bit367 = readout(r, square(64, 0.2))
        sync(d[0], d[1], d[2], r)
        if bit367:
            for _ in range(2):
                drive(d[2], square(16, 0.06), tone=d[1].tones[(0, 1)])
        drive(d[1], square(32, 0.08), tone=e1)
    sync(d[0], d[1], d[2], r)
    bit966 = readout(r, square(64, 0.2))
    sync(d[0], d[1], d[2], r)
    if bit966:
        for _ in range(3):
            shift_frequency(e0, x)
            for _ in range(2):
                drive(d[0], square(16, 0.06), tone=d[1].tones[(0, 1)])
                drive(d[2], square(32, 0.07), tone=d[2].tone)
                drive(d[0], square(48, 0.08), tone=e0)
    else:
        sync(d[0], d[1], d[2], r)
        shift_frequency(e1, 2.0e6)
        wait(d[0], 37)
        drive(d[0], square(48, 0.06), tone=d[1].tones[(0, 1)])
    drive(d[1], square(32, 0.08), tone=e1)


@pulse.kernel
def k1894(a, b, c, x: float, n: int, w: float):
    d = [get_drive_line(a), get_drive_line(b), get_drive_line(c)]
    r = get_readout_line(a)  # noqa: F841 - its readout line numbers the lines
    e0 = d[1].tones[(1, 2)]
    drive(d[0], square(32, 0.08), tone=e0)
    for _ in range(3):
        for _ in range(3):
            for _ in range(3):
                drive(d[0], square(16, 0.08), tone=e0)
                shift_frequency(d[1].tone, x)
                drive(d[1], square(32, 0.05), tone=d[0].tone)


def _control_system(name: str) -> pulse.ControlSystem | None:
    """The control systems of the fuzz: none, two controllers, and one
    controller with delayed lines; and one with other delays."""
    if name == "one":
        return None
    if name == "two_controllers":
        return pulse.ControlSystem(
            controllers=[
                pulse.Controller(
                    drive_lines=[0, 1],
                    readout_lines=[0],
                    max_amplitude=1.0,
                    feedback_latency_cycles=20,
                    peer_latency_cycles=40,
                ),
                pulse.Controller(
                    drive_lines=[2], readout_lines=[1, 2], max_amplitude=1.0, peer_latency_cycles=40
                ),
            ],
            reference_clock_ghz=0.1,
        )
    base = [pulse.Controller(drive_lines=[0, 1, 2], readout_lines=[0, 1, 2], max_amplitude=1.0)]
    delays = {
        "delays": {("drive", 0): 3.0, ("drive", 2): 11.0, ("readout", 0): 7.0},
        "other_delays": {("drive", 0): 5.0, ("drive", 1): 2.0, ("readout", 0): 13.0},
    }[name]
    return pulse.ControlSystem(controllers=with_line_delays(base, delays))


def _lowered(kernel: Any, policy: str, system: str, *values: Any) -> Any:
    options: dict[str, Any] = {"quantum_system": SYSTEM, "schedule": policy}
    machine = _control_system(system)
    if machine is not None:
        options["control_system"] = machine
    return pulse.compile(kernel, **options).lower(*SYSTEM.qudits[:3], *values)


def _tree_starts(lowered: Any) -> collections.Counter[tuple[int, int]]:
    """(line, start) of each drive of the program tree, once per iteration
    of the loops around it, in both arms of a branch."""
    found: collections.Counter[tuple[int, int]] = collections.Counter()

    def walk(nodes: Any, trips: tuple[int, ...]) -> None:
        for node in nodes:
            if node[0] == "for":
                walk(node[2], (*trips, node[1]))
            elif node[0] == "if":
                walk(node[1], trips)
                walk(node[2], trips)
            elif node[0] == "drive":
                for ks in itertools.product(*(range(t) for t in trips)):
                    found[
                        (node[2], node[4] + sum(k * s for k, s in zip(ks, node[6], strict=True)))
                    ] += 1

    walk(backends._program_tree(None, lowered)[1], ())
    return found


def _event_starts(events: Any) -> collections.Counter[tuple[int, int]]:
    return collections.Counter(
        (event["line"], event["start_cycles"]) for event in events if event["kind"] == "drive"
    )


def _module_starts(module: Any) -> collections.Counter[tuple[int, int]]:
    return collections.Counter((e[1], e[3]) for e in module.events() if e[0] == "drive")


def _readers(lowered: Any) -> dict[str, collections.Counter[tuple[int, int]]]:
    """The drive starts each reader gives."""
    found = {
        "tree": _tree_starts(lowered),
        "schedule": collections.Counter(
            (e.line, e.start_cycles) for e in lowered.schedule if e.kind == "drive"
        ),
        "module": _module_starts(lowered._module),
        "values put in": _module_starts(lowered._concrete()),
        "export": _event_starts(lowered.export_to_controller()["events"]),
    }
    # Format /2 is written for one controller on the program clock: no
    # delayed lines.
    if lowered.options.machine._system is None:
        structured = controller.unroll(lowered.export_to_controller(version=2))
        found["export /2"] = _event_starts(structured["events"])
    return found


def _assert_agree(lowered: Any) -> collections.Counter[tuple[int, int]]:
    assert not lowered.rescheduled
    found = _readers(lowered)
    tree = found["tree"]
    for name, starts in found.items():
        assert starts == tree, (name, sorted(starts - tree), sorted(tree - starts))
    return tree


# Line 1's drive after the nest, by policy: under rcp at 0 as under asap,
# since it takes a lane free when it is ready (the lane freed last of
# those), not the one freed first.
_AFTER_NEST = {"asap": 0, "alap": 352, "rcp": 0, "alap_rcp": 352}


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "kernel", [after_nest, after_nest_unused], ids=["used", "unused_parameter"]
)
def test_the_drive_after_a_rolled_nest_starts_where_every_reader_says(kernel, policy):
    values = (1e6,) if kernel is after_nest else (1e6, 40e-9)
    tree = _assert_agree(_lowered(kernel, policy, "one", *values))
    assert [start for line, start in tree if line == 1] == [_AFTER_NEST[policy]]


@pytest.mark.parametrize("policy", POLICIES)
def test_a_rolled_nest_starts_its_drives_where_the_nest_written_out_does(policy):
    rolled = _lowered(after_nest, policy, "one", 1e6)
    flat = _lowered(written_out, policy, "one", 1e6)
    assert _tree_starts(rolled) == _tree_starts(flat)
    assert _event_starts(rolled.export_to_controller()["events"]) == _event_starts(
        flat.export_to_controller()["events"]
    )


# (kernel, control system, x, n) of the fuzz's cases, at the values each
# failed with.
_FUZZ = [
    (k144, "delays", 1e6, 3),
    (k604, "one", 1e6, 3),
    (k1030, "one", 1e6, 1),
    (k1030, "delays", 1e6, 1),
    (k1158, "one", -3e8, 1),
    (k1158, "one", 1e6, 3),
    (k1158, "delays", 1e6, 3),
    (k1894, "one", -3e8, 3),
    (k1894, "two_controllers", 1e6, 3),
]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("kernel", "system", "x", "n"),
    _FUZZ,
    ids=[f"{kernel.__name__}-{system}-{x:g}-{n}" for kernel, system, x, n in _FUZZ],
)
def test_a_generated_kernel_starts_each_drive_where_every_reader_says(kernel, system, x, n, policy):
    _assert_agree(_lowered(kernel, policy, system, x, n, 40e-9))


@pytest.mark.parametrize("policy", POLICIES)
def test_parameters_that_reach_nothing_move_no_drive(policy):
    # Under alap_rcp on delayed lines, k144's call was scheduled again from a
    # copy whose last branch yields nothing; the backward pass then needed
    # time before zero and the forward schedule stood, in its export only.
    called = _lowered(k144, policy, "delays", 1e6, 3, 40e-9)
    without = _lowered(k144_without_floats, policy, "delays", 3)
    assert _tree_starts(called) == _tree_starts(without)
    assert _event_starts(called.export_to_controller()["events"]) == _event_starts(
        without.export_to_controller()["events"]
    )


def _fresh(kernel: Any) -> Any:
    """The same kernel, without the traces *kernel* keeps."""
    return pulse.kernel(schedule=kernel.schedule, unroll_threshold=kernel.unroll_threshold)(
        kernel.__pulse_kernel_fn__
    )


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["k12-asap"])
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("kernel", "values"),
    [(k144, (1e6, 3, 40e-9)), (after_branches, (1e6,)), (k12, (1e6, 1, 40e-9, 0.0))],
    ids=["k144", "after_branches", "k12"],
)
def test_a_program_compiled_again_for_other_delays_is_what_a_fresh_compile_is(
    kernel, values, policy
):
    # Traced for other delays first: the compile for "delays" schedules that
    # trace again (rescheduled_for_line_delays).
    kernel = _fresh(kernel)
    _lowered(kernel, policy, "other_delays", *values)
    again = _lowered(kernel, policy, "delays", *values)
    fresh = _lowered(_fresh(kernel), policy, "delays", *values)
    assert again.rescheduled_for_line_delays
    assert not fresh.rescheduled_for_line_delays
    assert again.rescheduled == fresh.rescheduled
    assert _readers(again) == _readers(fresh)
    assert again.export_to_controller() == fresh.export_to_controller()
