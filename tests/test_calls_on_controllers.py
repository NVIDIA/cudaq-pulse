# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``pulse.load(..., schedule=)`` places the calls of a function on a control
system of several controllers whose clocks differ (1.0, 2.0 and 2.4 GHz on a
12 GHz program clock: a timestep of 12, 6 and 5 program cycles): each call
starts on the grids of its lines, a definition whose own schedule does not
fit them runs a copy scheduled again for them, and an outcome read on one
controller reaches another before a call there plays on it.
"""

from __future__ import annotations

import itertools
import re

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import controller
from cudaq_pulse.quantum_systems import PhysicalQudit

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
D, T, R = "!pulse.drive_line", "!pulse.tone", "!pulse.readout_line"
DRIVE = f"{D}, !pulse.waveform, {T} -> {D}, {T}"
MEASURED = f"({R}, {T}, !pulse.measurement)"
TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"


def _controller(qudits, **options):
    return pulse.Controller(drive_lines=qudits, readout_lines=qudits, max_amplitude=1.0, **options)


def three_controllers() -> pulse.ControlSystem:
    """Qudits 0 and 3 on a 1.0 GHz controller, qudit 1 on a 2.0 GHz one and
    qudit 2 on a 2.4 GHz one that starts an operation every second cycle of
    its own, with a shared reference clock."""
    return pulse.ControlSystem(
        controllers=[
            _controller([0, 3], clock_ghz=1.0, feedback_latency_cycles=4, peer_latency_cycles=8),
            _controller([1], clock_ghz=2.0, peer_latency_cycles=12),
            _controller([2], clock_ghz=2.4, cycles_per_timestep=2, peer_latency_cycles=12),
        ],
        reference_clock_ghz=0.2,
    )


def two_controllers() -> pulse.ControlSystem:
    """Qudits 0, 2 and 3 on a 2.4 GHz controller, qudit 1 on a 2.0 GHz
    one."""
    return pulse.ControlSystem(
        controllers=[
            _controller(
                [0, 2, 3], clock_ghz=2.4, feedback_latency_cycles=6, peer_latency_cycles=10
            ),
            _controller([1], clock_ghz=2.0, peer_latency_cycles=10),
        ],
        reference_clock_ghz=0.2,
    )


# The program cycles between the instants each qudit's lines can start an
# operation, by machine; and a qudit on another controller than qudit 0's.
GRIDS = {three_controllers: (12, 6, 10, 12), two_controllers: (5, 6, 5, 5)}
APART = {three_controllers: 2, two_controllers: 1}
MACHINES = tuple(GRIDS)


def system_of(machine) -> pulse.QuantumSystem:
    qudits = {
        i: PhysicalQudit(i, 4.6e9 + 7.0e7 * i, 40.0, 20.0, anharmonicity_hz=-2.1e8)
        for i in range(4)
    }
    return pulse.quantum_system(name="four", qudits=qudits, clock_ghz=12.0, control_system=machine)


def _square(name: str, cycles: int, amplitude: float) -> str:
    return (
        f"    %n{name} = arith.constant {cycles} : i64\n"
        f"    %a{name} = arith.constant {amplitude} : f64\n"
        f"    %z{name} = arith.constant 0.0 : f64\n"
        f"    %w{name} = pulse.square %n{name}, %a{name}, %z{name}"
        " : i64, f64, f64 -> !pulse.waveform\n"
    )


def _at(start: int, cycles: int) -> str:
    return f"<{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"


# A gate whose writer left 7 cycles between its two drives, written for a
# line that starts operations on every cycle: it fits none of these lines,
# and each call runs its copy for the grid of its line.
GAP = (
    f"  func.func private @gap(%d: {D}, %t: {T}) -> ({D}, {T}) attributes"
    f" {{pulse.length_cycles = 127 : i64, {TIMED}}} {{\n"
    + _square("", 60, 0.2)
    + f"    %d1, %t1 = pulse.drive %d, %w, %t {_at(0, 60)} : {DRIVE}\n"
    f"    %d2, %t2 = pulse.drive %d1, %w, %t1 {_at(67, 60)} : {DRIVE}\n"
    f"    return %d2, %t2 : {D}, {T}\n  }}\n"
)
# A gate on two qudits: the second is driven for 18 cycles between two syncs
# of both lines. On a line of a 12-cycle grid and one of a 6-cycle grid the
# syncs meet on their common grid, so the gate hands both lines on at 24
# (at 30 on grids of 5 and 6).
CZ = (
    f"  func.func private @cz(%c: {D}, %ct: {T}, %u: {D}, %ut: {T}) -> ({D}, {T}, {D}, {T})"
    f" attributes {{pulse.length_cycles = 18 : i64, {TIMED}}} {{\n"
    + _square("", 18, 0.15)
    + f"    %s:2 = pulse.sync %c, %u : {D}, {D} -> {D}, {D}\n"
    f"    %u1, %ut1 = pulse.drive %s#1, %w, %ut {_at(0, 18)} : {DRIVE}\n"
    f"    %e:2 = pulse.sync %s#0, %u1 : {D}, {D} -> {D}, {D}\n"
    f"    return %e#0, %ct, %e#1, %ut1 : {D}, {T}, {D}, {T}\n  }}\n"
)
X = (
    f"  func.func private @x(%d: {D}, %t: {T}) -> ({D}, {T}) attributes"
    f" {{pulse.length_cycles = 60 : i64, {TIMED}}} {{\n"
    + _square("", 60, 0.25)
    + f"    %d1, %t1 = pulse.drive %d, %w, %t {_at(0, 60)} : {DRIVE}\n"
    f"    return %d1, %t1 : {D}, {T}\n  }}\n"
)


def shot(calls: bool) -> str:
    """A shot of three qudits: @gap on each, @cz on qudits 0 and 1, then @x
    on qudits 1 and 2; as calls, or with each gate's operations written
    where it is applied (with nothing to keep @gap's writer's 6 cycles)."""
    lines = [
        f"    %l{q}, %t{q} = pulse.get_drive_line %q{q} : (!pulse.qudit) -> ({D}, {T})"
        for q in range(3)
    ]
    lines += [_square("60", 60, 0.2) + _square("18", 18, 0.15) + _square("x", 60, 0.25)]
    state = {q: (f"%l{q}", f"%t{q}") for q in range(3)}
    count = 0

    def drive(q: int, waveform: str) -> None:
        nonlocal count
        count += 1
        line, tone = state[q]
        lines.append(
            f"    %d{count}, %u{count} = pulse.drive {line}, %w{waveform}, {tone}"
            f" : {D}, !pulse.waveform, {T} -> {D}, {T}"
        )
        state[q] = (f"%d{count}", f"%u{count}")

    def sync(a: int, b: int) -> None:
        nonlocal count
        count += 1
        lines.append(
            f"    %s{count}:2 = pulse.sync {state[a][0]}, {state[b][0]} : {D}, {D} -> {D}, {D}"
        )
        state[a] = (f"%s{count}#0", state[a][1])
        state[b] = (f"%s{count}#1", state[b][1])

    def call(name: str, on: tuple[int, ...]) -> None:
        nonlocal count
        count += 1
        operands = ", ".join(v for q in on for v in state[q])
        types = ", ".join([f"{D}, {T}"] * len(on))
        lines.append(
            f"    %g{count}:{2 * len(on)} = pulse.call @{name}({operands}) : ({types}) -> ({types})"
        )
        for k, q in enumerate(on):
            state[q] = (f"%g{count}#{2 * k}", f"%g{count}#{2 * k + 1}")

    for q in range(3):
        if calls:
            call("gap", (q,))
        else:
            drive(q, "60")
            drive(q, "60")
    if calls:
        call("cz", (0, 1))
    else:
        sync(0, 1)
        drive(1, "18")
        sync(0, 1)
    for q in (1, 2):
        if calls:
            call("x", (q,))
        else:
            drive(q, "x")
    head = "module {\n" + (GAP + CZ + X if calls else "")
    return (
        head
        + "  func.func @shot(%q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit) {\n"
        + "\n".join(lines)
        + "\n    return\n  }\n}\n"
    )


def load(text: str, machine, policy: str):
    system = system_of(machine())
    return pulse.load(
        text,
        entry="shot",
        qudits=system.qudits[:3],
        control_system=system.control_system,
        schedule=policy,
    )


def on_grids(program, machine) -> bool:
    return all(e.start_cycles % GRIDS[machine][e.qudit] == 0 for e in program.schedule)


def per_line(program) -> list:
    """The pulses of each qudit's lines in their order: kind and cycles."""
    ordered = sorted(program.schedule, key=lambda e: (e.qudit, e.start_cycles))
    return [(e.qudit, e.kind, e.duration_cycles) for e in ordered]


def events(program) -> list:
    return sorted((e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in program.schedule)


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("machine", MACHINES, ids=lambda m: m.__name__)
def test_calls_on_controllers_with_different_clocks_are_placed_on_their_grids(machine, policy):
    kept = load(shot(calls=True), machine, policy)
    in_place = load(shot(calls=False), machine, policy)
    assert on_grids(kept, machine) and on_grids(in_place, machine)
    assert list(controller.check(kept)) == []
    # Each line plays the same pulses in the same order.
    assert per_line(kept) == per_line(in_place)
    if policy == "asap":
        assert events(kept) == events(in_place)


READ = (
    f"  func.func private @read(%r: {R}, %t: {T}) -> ({R}, {T}, !pulse.measurement) attributes"
    f" {{pulse.length_cycles = 120 : i64, {TIMED}}} {{\n"
    + _square("", 120, 0.05)
    + f"    %r1, %t1, %m = pulse.readout %r, %w, %t, iq {_at(0, 120)} : {R}, !pulse.waveform, {T}"
    f" -> {R}, {T}, !pulse.measurement\n"
    f"    return %r1, %t1, %m : {R}, {T}, !pulse.measurement\n  }}\n"
)


def branch(calls: bool, apart: int, read_call: bool = False) -> str:
    """Qudit 0 read out, and @x on qudit *apart* where its outcome is set:
    as a call, or written in place. With *read_call* the readout is a call
    of @read, which returns its record."""
    readout = (
        f"    %r1, %rt1, %m = pulse.call @read(%r, %rt) : ({R}, {T}) -> {MEASURED}\n"
        if read_call
        else _square("r", 120, 0.05)
        + f"    %r1, %rt1, %m = pulse.readout %r, %wr, %rt, iq : {R}, !pulse.waveform, {T}"
        f" -> {R}, {T}, !pulse.measurement\n"
    )
    arm = (
        f"      %o:2 = pulse.call @x(%d, %dt) : ({D}, {T}) -> ({D}, {T})\n"
        if calls
        else _square("x", 60, 0.25).replace("    ", "      ")
        + f"      %o:2 = pulse.drive %d, %wx, %dt : {D}, !pulse.waveform, {T} -> {D}, {T}\n"
    )
    return (
        "module {\n"
        + (X if calls else "")
        + (READ if read_call else "")
        + "  func.func @shot(%q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit) {\n"
        f"    %r, %rt = pulse.get_readout_line %q0 : (!pulse.qudit) -> ({R}, {T})\n"
        f"    %d, %dt = pulse.get_drive_line %q{apart} : (!pulse.qudit) -> ({D}, {T})\n"
        + readout
        + "    %bit = pulse.is_set %m : !pulse.measurement -> i1\n"
        f"    %b:2 = scf.if %bit -> ({D}, {T}) {{\n"
        + arm
        + f"      scf.yield %o#0, %o#1 : {D}, {T}\n"
        f"    }} else {{\n      scf.yield %d, %dt : {D}, {T}\n    }}\n"
        "    return\n  }\n}\n"
    )


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("machine", MACHINES, ids=lambda m: m.__name__)
def test_a_call_in_a_branch_waits_for_the_outcome_to_reach_its_controller(machine, policy):
    """A readout on qudit 0's controller, and a call on another controller
    where its outcome is set: the call plays once the outcome reaches its
    controller (feedback and peer latency, in program cycles), on its grid,
    as the same drive written in place does."""
    kept = load(branch(calls=True, apart=APART[machine]), machine, policy)
    in_place = load(branch(calls=False, apart=APART[machine]), machine, policy)
    assert events(kept) == events(in_place)
    assert on_grids(kept, machine)
    read = next(e for e in kept.schedule if e.kind == "readout")
    driven = next(e for e in kept.schedule if e.kind == "drive")
    # On the reader alone the outcome is usable 4 or 6 of its own cycles
    # after the readout ends (48 or 30 program cycles); another controller
    # learns of it later still.
    assert driven.start_cycles > read.end + {three_controllers: 48, two_controllers: 30}[machine]
    assert list(controller.check(kept)) == []


@pytest.mark.parametrize("policy", POLICIES)
def test_a_readout_gate_on_one_controller_feeds_a_call_on_another(policy):
    """The readout as a call that returns its record: the same program as
    with the readout written in place, the call on the other controller
    waiting for the record to reach it."""
    machine = three_controllers
    kept = load(branch(calls=True, apart=2, read_call=True), machine, policy)
    assert events(kept) == events(load(branch(calls=False, apart=2), machine, policy))
    assert on_grids(kept, machine)
    read = next(e for e in kept.schedule if e.kind == "readout")
    driven = next(e for e in kept.schedule if e.kind == "drive")
    assert driven.start_cycles > read.end + 48


def unclocked() -> pulse.ControlSystem:
    """``two_controllers`` without a shared reference clock, one drive at a
    time: each controller's starts are known only to a cycle of its own."""
    return pulse.ControlSystem(
        controllers=[
            _controller([0, 2, 3], clock_ghz=2.4, peer_latency_cycles=10),
            _controller([1], clock_ghz=2.0, peer_latency_cycles=10),
        ],
        max_concurrent_drives=1,
    )


GRIDS[unclocked] = GRIDS[two_controllers]


def turns(calls: bool) -> str:
    """@x on qudit 0, qudit 1 and qudit 0 again, as calls or written in
    place: under one drive at a time the lane passes between the two
    controllers twice."""
    body = "".join(
        f"    %d{q}, %t{q} = pulse.get_drive_line %q{q} : (!pulse.qudit) -> ({D}, {T})\n"
        for q in range(2)
    ) + ("" if calls else _square("x", 60, 0.25))
    state = {0: ("%d0", "%t0"), 1: ("%d1", "%t1")}
    for k, q in enumerate((0, 1, 0)):
        line, tone = state[q]
        body += (
            f"    %o{k}:2 = pulse.call @x({line}, {tone}) : ({D}, {T}) -> ({D}, {T})\n"
            if calls
            else f"    %o{k}:2 = pulse.drive {line}, %wx, {tone} : {DRIVE}\n"
        )
        state[q] = (f"%o{k}#0", f"%o{k}#1")
    return (
        "module {\n"
        + (X if calls else "")
        + "  func.func @shot(%q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit) {\n"
        + body
        + "    return\n  }\n}\n"
    )


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
def test_without_a_shared_clock_each_pulse_of_a_call_keeps_its_lane_gap(policy):
    """Controllers without a shared reference clock: a drive of a call takes
    the lane the other controller's drive held last only as long after it
    as their starts may be apart, on its grid, as the drive written in place
    does."""
    kept = load(turns(calls=True), unclocked, policy)
    assert events(kept) == events(load(turns(calls=False), unclocked, policy))
    assert on_grids(kept, unclocked)
    drives = sorted(kept.schedule, key=lambda e: e.start_cycles)
    for before, after in itertools.pairwise(drives):
        assert after.start_cycles > before.end
    assert list(controller.check(kept)) == []


def _as_written(program, machine):
    """*program*'s module, its calls written out and placed, loaded again as
    it is written."""
    text = program.mlir()
    allocated = re.findall(r"(%\w+) = pulse\.qudit_alloc \{qudit = (\d+) : i64\}", text)
    text = re.sub(r"^ *%\w+ = pulse\.qudit_alloc .*\n", "", text, flags=re.M)
    arguments = ", ".join(f"{name}: !pulse.qudit" for name, _ in allocated)
    text = text.replace("func.func @main()", f"func.func @main({arguments})")
    system = system_of(machine())
    return pulse.load(
        text,
        entry="main",
        qudits=[system.qudits[int(q)] for _, q in allocated],
        control_system=system.control_system,
    )


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("machine", MACHINES, ids=lambda m: m.__name__)
def test_a_kept_program_simulates_as_its_calls_written_out(machine, policy):
    """The loaded program is its calls placed and written out: loaded again
    as written it has the same events and simulates the same; with each gate
    written in place, scheduled as soon as possible, it is the same
    program."""
    kept = load(shot(calls=True), machine, policy)
    written = _as_written(kept, machine)
    assert events(written) == events(kept)
    rho = pulse.simulate(kept, levels=2).density_matrix
    assert np.abs(rho - pulse.simulate(written, levels=2).density_matrix).max() <= 1e-12
    if policy == "asap":
        in_place = load(shot(calls=False), machine, policy)
        assert np.abs(rho - pulse.simulate(in_place, levels=2).density_matrix).max() <= 1e-12


def slow_other_controller() -> pulse.ControlSystem:
    """Qudits 0 and 1 on a 2.0 GHz controller that learns an outcome 2 of
    its cycles after a readout, qudits 2 and 3 on a 2.4 GHz one that takes
    20: the reader is not the slowest controller."""
    return pulse.ControlSystem(
        controllers=[
            _controller([0, 1], clock_ghz=2.0, feedback_latency_cycles=2, peer_latency_cycles=4),
            _controller([2, 3], clock_ghz=2.4, feedback_latency_cycles=20, peer_latency_cycles=4),
        ],
        reference_clock_ghz=0.2,
    )


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("apart", (1, 2), ids=("same_controller", "other_controller"))
def test_a_readout_gate_waits_for_its_own_controller_not_the_slowest(apart, policy):
    """A readout gate on the faster controller, and a gate where its outcome
    is set, on that controller or the other: the outcome is usable after the
    reader's feedback latency, and on the other controller after the
    reader's peer latency too, as for the readout written in place; not
    after the slowest controller's latency."""
    machine = slow_other_controller
    kept = load(branch(calls=True, apart=apart, read_call=True), machine, policy)
    in_place = load(branch(calls=False, apart=apart), machine, policy)
    assert events(kept) == events(in_place)
    read = next(e for e in kept.schedule if e.kind == "readout")
    driven = next(e for e in kept.schedule if e.kind == "drive")
    # 2 cycles of the reader (12 program cycles); on the other controller
    # its 4 cycles of peer latency too (24), on that controller's grid of 5.
    assert driven.start_cycles == {1: read.end + 12, 2: 160}[apart]
    assert list(controller.check(kept)) == []


# On three controllers: qudit 0 on controller 2 (a grid of 2, learns its own
# outcome at once, 45 cycles to reach the others), qudit 1 on controller 0
# (a grid of 4, the slowest: 60 cycles) and qudit 2 on controller 1.
SPREAD = (
    "pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = ["
    + ", ".join(
        f"#pulse.line<{kind}, qudits = [{q}], controller = {c}>"
        for q, c in ((0, 2), (1, 0), (2, 1))
        for kind in ("drive", "readout")
    )
    + "], controllers = [#pulse.controller<grid_cycles = 4, feedback_latency_cycles = 60,"
    " peer_latency_cycles = 20>, #pulse.controller<grid_cycles = 2, peer_latency_cycles = 20>,"
    " #pulse.controller<grid_cycles = 2, peer_latency_cycles = 45>]>"
)

_HEAD = """
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
    %d2, %t2 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
    %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
    %n40 = arith.constant 40 : i64
    %n100 = arith.constant 100 : i64
    %ax = arith.constant 0.25 : f64
    %ar = arith.constant 0.05 : f64
    %z = arith.constant 0.0 : f64
    %wx = pulse.square %n40, %ax, %z : i64, f64, f64 -> !w
    %wr = pulse.square %n100, %ar, %z : i64, f64, f64 -> !w
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
"""

# Readouts and branches written in place on qudits 0 and 2.
_BRANCHES = {
    # a branch on qudit 0's outcome drives qudits 2 and 0; qudit 0 again
    # after it, on the line the branch yields
    "yielded_line": """
    %ra, %rta, %m = pulse.readout %r0, %wr, %rt0, iq : !r, !w, !t -> !r, !t, !m
    %bit = pulse.is_set %m : !m -> i1
    %o:4 = scf.if %bit -> (!d, !t, !d, !t) {
      %a, %at = pulse.drive %d2, %wx, %t2 : !d, !w, !t -> !d, !t
      %b, %bt = pulse.drive %d0, %wx, %t0 : !d, !w, !t -> !d, !t
      scf.yield %a, %at, %b, %bt : !d, !t, !d, !t
    } else {
      scf.yield %d2, %t2, %d0, %t0 : !d, !t, !d, !t
    }
    %e, %et = pulse.drive %o#2, %wx, %o#3 : !d, !w, !t -> !d, !t
""",
    # qudit 0's outcome carried to the next round, where a branch on it
    # drives qudit 0
    "carried": """
    %ra, %rta, %m = pulse.readout %r0, %wr, %rt0, iq : !r, !w, !t -> !r, !t, !m
    %l:5 = scf.for %i = %c0 to %c3 step %c1
        iter_args(%ld = %d0, %lt = %t0, %lr = %ra, %lrt = %rta, %lm = %m)
        -> (!d, !t, !r, !t, !m) {
      %bit = pulse.is_set %lm : !m -> i1
      %o:2 = scf.if %bit -> (!d, !t) {
        %a, %at = pulse.drive %ld, %wx, %lt : !d, !w, !t -> !d, !t
        scf.yield %a, %at : !d, !t
      } else {
        scf.yield %ld, %lt : !d, !t
      }
      %rb, %rtb, %mb = pulse.readout %lr, %wr, %lrt, iq : !r, !w, !t -> !r, !t, !m
      scf.yield %o#0, %o#1, %rb, %rtb, %mb : !d, !t, !r, !t, !m
    }
""",
    # a measurement a branch yields, and a branch on it that drives qudit 0
    "yielded_measurement": """
    %ra, %rta, %m = pulse.readout %r0, %wr, %rt0, iq : !r, !w, !t -> !r, !t, !m
    %bit = pulse.is_set %m : !m -> i1
    %y:3 = scf.if %bit -> (!r, !t, !m) {
      %rb, %rtb, %mb = pulse.readout %ra, %wr, %rta, iq : !r, !w, !t -> !r, !t, !m
      scf.yield %rb, %rtb, %mb : !r, !t, !m
    } else {
      %rc, %rtc, %mc = pulse.readout %ra, %wr, %rta, iq : !r, !w, !t -> !r, !t, !m
      scf.yield %rc, %rtc, %mc : !r, !t, !m
    }
    %bit2 = pulse.is_set %y#2 : !m -> i1
    %o:2 = scf.if %bit2 -> (!d, !t) {
      %a, %at = pulse.drive %d0, %wx, %t0 : !d, !w, !t -> !d, !t
      scf.yield %a, %at : !d, !t
    } else {
      scf.yield %d0, %t0 : !d, !t
    }
""",
}

_X = f"""
  func.func private @x(%l: !d, %t: !t) -> (!d, !t)
      attributes {{pulse.length_cycles = 40 : i64, {TIMED}}} {{
    %n = arith.constant 40 : i64
    %a = arith.constant 0.25 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !w
    %l1, %t1 = pulse.drive %l, %w, %t
        <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}> : !d, !w, !t -> !d, !t
    return %l1, %t1 : !d, !t
  }}
"""


def _spread_module(body: str, unrelated_call: bool) -> str:
    """*body* in a kernel on SPREAD, after one call of @x on qudit 1 with
    *unrelated_call*."""
    call = "    %u:2 = pulse.call @x(%d1, %t1) : (!d, !t) -> (!d, !t)\n" if unrelated_call else ""
    return (
        "!d = !pulse.drive_line\n!r = !pulse.readout_line\n!t = !pulse.tone\n"
        "!m = !pulse.measurement\n!w = !pulse.waveform\n"
        f"module attributes {{{SPREAD}}} {{\n"
        + (_X if unrelated_call else "")
        + "  func.func @kernel() {"
        + _HEAD
        + call
        + body
        + "    return\n  }\n}\n"
    )


def _native_events(text: str, policy: str) -> list:
    from cudaq_pulse._native import _cudaq_pulse_native as native

    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, **({"max_drives": 2, "max_readouts": 1} if "rcp" in policy else {}))
    module.run_passes(["pulse-verify"])
    written = native.MLIRPipeline().parse_to_module(module.print())
    written.run_passes(["pulse-expand-calls"])
    events = written.events()
    return sorted((kind, qudit, start, cycles) for kind, _, qudit, start, cycles in events)


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("case", sorted(_BRANCHES))
def test_a_call_elsewhere_leaves_branches_waiting_line_by_line(case, policy):
    """One call, on a qudit no branch touches, does not make what a branch
    yields wait for every controller, nor a measurement carried by a loop or
    yielded by a branch count as read by any controller: qudit 0's drives
    wait for its own controller (at once), as with no call at all, not 45
    cycles more."""
    alone = _native_events(_spread_module(_BRANCHES[case], unrelated_call=False), policy)
    with_call = _native_events(_spread_module(_BRANCHES[case], unrelated_call=True), policy)
    assert [e for e in with_call if e[1] != 1] == alone
    if policy == "asap":
        drives = [e[2] for e in alone if e[0] == "drive" and e[1] == 0]
        expected = {
            "yielded_line": [100, 140],
            "carried": [100, 200, 300],
            "yielded_measurement": [200],
        }
        assert drives == expected[case]


# Qudits 0 and 1 on controller 0, which learns its own outcome at once;
# qudit 2 on controller 1. Each passes an outcome on 45 cycles later.
TWO = (
    "pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = ["
    + ", ".join(
        f"#pulse.line<{kind}, qudits = [{q}], controller = {c}>"
        for q, c in ((0, 0), (1, 0), (2, 1))
        for kind in ("drive", "readout")
    )
    + "], controllers = [#pulse.controller<peer_latency_cycles = 45>,"
    " #pulse.controller<peer_latency_cycles = 45>]>"
)

# Gates on qudits 1 and 2 that take both their tones, none of which plays a
# pulse on qudit 1's tone on qudit 2's line: the function a call runs, and
# the same operations written in place on the lines and tones {d1}, {t1},
# {d2}, {t2}, with the names they leave for them.
_TWO_GATES = {
    # syncs both lines and drives qudit 2 with its own tone: qudit 1's tone
    # is given and never driven
    "cx": (
        """
    %s:2 = pulse.sync %l1, %l2 : !d, !d -> !d, !d
    %b, %bt = pulse.drive %s#1, %w, %u2 <{duration_cycles = 30 : i64, start_cycles = 0 : i64}>
        : !d, !w, !t -> !d, !t
    %e:2 = pulse.sync %s#0, %b : !d, !d -> !d, !d
    return %e#0, %u1, %e#1, %bt : !d, !t, !d, !t""",
        """
    %s{k}:2 = pulse.sync {d1}, {d2} : !d, !d -> !d, !d
    %b{k}, %bt{k} = pulse.drive %s{k}#1, %w30, {t2} : !d, !w, !t -> !d, !t
    %e{k}:2 = pulse.sync %s{k}#0, %b{k} : !d, !d -> !d, !d
""",
        ("%e{k}#0", "{t1}", "%e{k}#1", "%bt{k}"),
    ),
    # drives qudit 1's line with qudit 2's tone: qudit 1's own tone is given
    # and never driven
    "crossed": (
        """
    %a, %at = pulse.drive %l1, %w, %u2 <{duration_cycles = 30 : i64, start_cycles = 0 : i64}>
        : !d, !w, !t -> !d, !t
    return %a, %u1, %l2, %at : !d, !t, !d, !t""",
        """
    %a{k}, %at{k} = pulse.drive {d1}, %w30, {t2} : !d, !w, !t -> !d, !t
""",
        ("%a{k}", "{t1}", "{d2}", "%at{k}"),
    ),
    # waits on both lines between two syncs: no tone is driven at all
    "idle": (
        """
    %f = pulse.duration_from_int %n30w : (i64) -> !pulse.duration
    %s:2 = pulse.sync %l1, %l2 : !d, !d -> !d, !d
    %a = pulse.wait %s#0, %f <{duration_cycles = 30 : i64, start_cycles = 0 : i64}>
        : (!d, !pulse.duration) -> !d
    %b = pulse.wait %s#1, %f <{duration_cycles = 30 : i64, start_cycles = 0 : i64}>
        : (!d, !pulse.duration) -> !d
    %e:2 = pulse.sync %a, %b : !d, !d -> !d, !d
    return %e#0, %u1, %e#1, %u2 : !d, !t, !d, !t""",
        """
    %f{k} = pulse.duration_from_int %n30 : (i64) -> !pulse.duration
    %s{k}:2 = pulse.sync {d1}, {d2} : !d, !d -> !d, !d
    %a{k} = pulse.wait %s{k}#0, %f{k} : (!d, !pulse.duration) -> !d
    %b{k} = pulse.wait %s{k}#1, %f{k} : (!d, !pulse.duration) -> !d
    %e{k}:2 = pulse.sync %a{k}, %b{k} : !d, !d -> !d, !d
""",
        ("%e{k}#0", "{t1}", "%e{k}#1", "{t2}"),
    ),
}

_TWO_TAIL = """
    %ra, %rta, %m = pulse.readout %r0, %wr, %rt0, iq : !r, !w, !t -> !r, !t, !m
    %bit = pulse.is_set %m : !m -> i1
    %o:2 = scf.if %bit -> (!d, !t) {{
      %x1, %xt1 = pulse.drive {d1}, %wx, {t1} : !d, !w, !t -> !d, !t
      scf.yield %x1, %xt1 : !d, !t
    }} else {{
      scf.yield {d1}, {t1} : !d, !t
    }}
    %y1, %yt1 = pulse.drive %o#0, %wx, %o#1 : !d, !w, !t -> !d, !t
"""


def _two_module(gate: str, kept: bool, where: str) -> str:
    """Qudit 0 read out, and qudit 1 driven where it is set and again after
    it; the two-qudit *gate* on qudits 1 and 2 before the readout, after the
    branch, or in a loop before it; as a call or written in place."""
    body, in_place, leaves = _TWO_GATES[gate]

    def apply(k: str, d1: str, t1: str, d2: str, t2: str) -> tuple[str, tuple[str, ...]]:
        names = {"k": k, "d1": d1, "t1": t1, "d2": d2, "t2": t2}
        if kept:
            text = (
                f"    %c{k}:4 = pulse.call @two({d1}, {t1}, {d2}, {t2})"
                " : (!d, !t, !d, !t) -> (!d, !t, !d, !t)\n"
            )
            return text, tuple(f"%c{k}#{i}" for i in range(4))
        return in_place.format(**names), tuple(n.format(**names) for n in leaves)

    if where == "before":
        text, (d1, t1, _, _) = apply("g", "%d1", "%t1", "%d2", "%t2")
        middle = text + _TWO_TAIL.format(d1=d1, t1=t1)
    elif where == "after":
        text, _ = apply("g", "%y1", "%yt1", "%d2", "%t2")
        middle = _TWO_TAIL.format(d1="%d1", t1="%t1") + text
    else:
        text, left = apply("g", "%ld1", "%lt1", "%ld2", "%lt2")
        middle = (
            "    %lp:4 = scf.for %i = %c0 to %c3 step %c1 iter_args(%ld1 = %d1, %lt1 = %t1,"
            " %ld2 = %d2, %lt2 = %t2) -> (!d, !t, !d, !t) {\n"
            + text
            + f"      scf.yield {', '.join(left)} : !d, !t, !d, !t\n    }}\n"
            + _TWO_TAIL.format(d1="%lp#0", t1="%lp#1")
        )
    function = (
        "  func.func private @two(%l1: !d, %u1: !t, %l2: !d, %u2: !t) -> (!d, !t, !d, !t)\n"
        f"      attributes {{pulse.length_cycles = 30 : i64, {TIMED}}} {{\n"
        "    %n30w = arith.constant 30 : i64\n    %a30 = arith.constant 0.2 : f64\n"
        "    %z30 = arith.constant 0.0 : f64\n"
        "    %w = pulse.square %n30w, %a30, %z30 : i64, f64, f64 -> !w" + body + "\n  }\n"
    )
    return (
        "!d = !pulse.drive_line\n!r = !pulse.readout_line\n!t = !pulse.tone\n"
        "!m = !pulse.measurement\n!w = !pulse.waveform\n"
        f"module attributes {{{TWO}}} {{\n"
        + (function if kept else "")
        + "  func.func @kernel() {"
        + _HEAD
        + "    %n30 = arith.constant 30 : i64\n    %a30 = arith.constant 0.2 : f64\n"
        "    %w30 = pulse.square %n30, %a30, %z : i64, f64, f64 -> !w\n"
        + middle
        + "    return\n  }\n}\n"
    )


@pytest.mark.pairwise
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("where", ("before", "after", "loop"))
@pytest.mark.parametrize("gate", sorted(_TWO_GATES))
def test_a_tone_a_call_does_not_play_on_another_controller_waits_for_its_own(gate, where, policy):
    """A call on qudits 1 and 2 (two controllers) is given qudit 1's tone
    and plays no pulse on it on qudit 2's line. What a branch on qudit 0's
    outcome yields of qudit 1's tone waits only for qudit 1's controller,
    which reads it at once, as with the gate written in place: qudit 1 is
    driven at 100 and 140, not 45 cycles later."""
    kept = _native_events(_two_module(gate, kept=True, where=where), policy)
    in_place = _native_events(_two_module(gate, kept=False, where=where), policy)
    assert kept == in_place
    if policy == "asap":
        drives = [e[2] for e in kept if e[0] == "drive" and e[1] == 1]
        assert {100, 140} <= set(drives)


# Qudit 1's drive line on a controller of grid 3, qudit 2's readout line on
# one of grid 8; an outcome takes 45 cycles to reach the other controller.
GRIDS_3_AND_8 = (
    "pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = ["
    "#pulse.line<drive, qudits = [1], controller = 1>, #pulse.line<readout, qudits = [2],"
    " controller = 0>], controllers = [#pulse.controller<grid_cycles = 8,"
    " peer_latency_cycles = 45>, #pulse.controller<grid_cycles = 3, peer_latency_cycles = 45>]>"
)


def _arm_on_another_grid(rounds: int, written_out: bool) -> str:
    """Each round drives qudit 1 for 100 cycles, reads qudit 2 out for 200
    and, in the arm on its outcome, drives qudit 1 for 24: in a loop of
    *rounds* rounds, or with the rounds *written_out* one after another."""
    round_ = (
        "{i}%e_{k}, %et_{k} = pulse.drive %d_{k}, %w100, %dt_{k} : " + DRIVE + "\n"
        "{i}%r_{n}, %rt_{n}, %m_{k} = pulse.readout %r_{k}, %w200, %rt_{k}, iq"
        f" : {R}, !pulse.waveform, {T} -> {R}, {T}, !pulse.measurement\n"
        "{i}%bit_{k} = pulse.is_set %m_{k} : !pulse.measurement -> i1\n"
        f"{{i}}%d_{{n}}, %dt_{{n}} = scf.if %bit_{{k}} -> ({D}, {T}) {{{{\n"
        "{i}  %f_{k}, %ft_{k} = pulse.drive %e_{k}, %w24, %et_{k} : " + DRIVE + "\n"
        f"{{i}}  scf.yield %f_{{k}}, %ft_{{k}} : {D}, {T}\n"
        "{i}}} else {{\n"
        f"{{i}}  scf.yield %e_{{k}}, %et_{{k}} : {D}, {T}\n"
        "{i}}}\n"
    )
    if written_out:
        body = "".join(round_.format(i="    ", k=k, n=k + 1) for k in range(rounds))
    else:
        body = (
            "    %c0 = arith.constant 0 : index\n    %c1 = arith.constant 1 : index\n"
            f"    %cn = arith.constant {rounds} : index\n"
            "    %o:4 = scf.for %i = %c0 to %cn step %c1 iter_args(%d_in = %d_0, %dt_in = %dt_0,"
            f" %r_in = %r_0, %rt_in = %rt_0) -> ({D}, {T}, {R}, {T}) {{\n"
            + round_.format(i="      ", k="in", n="out")
            + f"      scf.yield %d_out, %dt_out, %r_out, %rt_out : {D}, {T}, {R}, {T}\n    }}\n"
        )
    waves = "".join(
        f"    %n{c} = arith.constant {c} : i64\n"
        f"    %w{c} = pulse.square %n{c}, %a, %z : i64, f64, f64 -> !pulse.waveform\n"
        for c in (24, 100, 200)
    )
    return (
        f"module attributes {{{GRIDS_3_AND_8}}} {{\n  func.func @kernel() {{\n"
        "    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit\n"
        "    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit\n"
        f"    %d_0, %dt_0 = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({D}, {T})\n"
        f"    %r_0, %rt_0 = pulse.get_readout_line %q2 : (!pulse.qudit) -> ({R}, {T})\n"
        "    %a = arith.constant 0.3 : f64\n    %z = arith.constant 0.0 : f64\n"
        + waves
        + body
        + "    return\n  }\n}\n"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_loop_whose_arm_waits_for_an_outcome_on_another_grid_is_scheduled_as_written_out(
    policy,
):
    """The readouts move 200 cycles a round, whole steps of their grid of 8
    but not of qudit 1's of 3; the drive in the arm starts where the outcome
    reaches qudit 1's controller, rounded up to its grid, so qudit 1's line
    moves 201, 201 and 198 cycles in turn. Two rounds that move it alike do
    not make the loop steady: its rounds start where the same rounds written
    out start (the arm's drive of the sixth round at 1245, not 1248)."""
    rolled = _native_events(_arm_on_another_grid(60, written_out=False), policy)
    assert rolled == _native_events(_arm_on_another_grid(60, written_out=True), policy)
    if policy == "asap":
        arm = [e[2] for e in rolled if e[0] == "drive" and e[3] == 24]
        assert arm[:7] == [246, 447, 645, 846, 1047, 1245, 1446]


def _drive(line: str, tone: str, out: str, start: int, cycles: int = 8, extra: str = "") -> str:
    return (
        f"    %{out}, %{out}t = pulse.drive %{line}, %w, %{tone}"
        f" <{{duration_cycles = {cycles} : i64,{extra} start_cycles = {start} : i64}}>\n"
        f"        : {DRIVE}\n"
    )


def _wait(line: str, out: str, start: int, cycles: int) -> str:
    return (
        f"    %{out}n = arith.constant {cycles} : i64\n"
        f"    %{out}l = pulse.duration_from_int %{out}n : (i64) -> !pulse.duration\n"
        f"    %{out} = pulse.wait %{line}, %{out}l"
        f" <{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"
        f" : ({D}, !pulse.duration) -> {D}\n"
    )


def _gate(length: int, second_line: str, returned: str, first_start: int = 0) -> str:
    """@g on two drive lines: an 8-cycle drive at *first_start* on the first, then
    *second_line* (the ops of the second line, ending in the line *returned*
    and its tone), called at cycle 8 in the shot after a drive on the
    first."""
    first = _drive("d0", "t0", "a1", first_start)
    return f"""
module {{
  func.func private @g(%d0: {D}, %t0: {T}, %d1: {D}, %t1: {T}) -> ({D}, {T}, {D}, {T})
      attributes {{pulse.length_cycles = {length} : i64, {TIMED}}} {{
    %n = arith.constant 8 : i64
    %amp = arith.constant 0.2 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
{first}{second_line}    return %a1, %a1t, {returned} : {D}, {T}, {D}, {T}
  }}
  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit) {{
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({D}, {T})
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> ({D}, {T})
    %n = arith.constant 8 : i64
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %a0, %at0 = pulse.drive %a, %w, %at : {DRIVE}
    %a2, %at2, %b2, %bt2 = pulse.call @g(%a0, %at0, %b, %bt)
        : ({D}, {T}, {D}, {T}) -> ({D}, {T}, {D}, {T})
    return
  }}
}}
"""


# The second line's first drive 4 cycles in: with nothing before it and
# after a wait of 4.
OFFSET_GATE = _gate(12, _drive("d1", "t1", "b1", 4), "%b1, %b1t")
WAITED_GATE = _gate(12, _wait("d1", "v", 0, 4) + _drive("v", "t1", "b1", 4), "%b1, %b1t")
# The first line's first drive 3 cycles in, the second's 4 cycles in.
BOTH_OFFSET_GATE = _gate(12, _drive("d1", "t1", "b1", 4), "%b1, %b1t", first_start=3)
# A first drive 1 cycle in on the second line, unstated and after a wait of 1.
GAP_GATE = _gate(9, _drive("d1", "t1", "b1", 1), "%b1, %b1t")
WAIT_ONE_GATE = _gate(9, _wait("d1", "v", 0, 1) + _drive("v", "t1", "b1", 1), "%b1, %b1t")


def _in_place(waited: int) -> str:
    """The second line's ops written in place, untimed: a wait of *waited*
    cycles, then a drive."""
    return f"""
module {{
  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit) {{
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> ({D}, {T})
    %n = arith.constant 8 : i64
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %c = arith.constant {waited} : i64
    %l = pulse.duration_from_int %c : (i64) -> !pulse.duration
    %v = pulse.wait %b, %l : ({D}, !pulse.duration) -> {D}
    %b1, %bt1 = pulse.drive %v, %w, %bt : {DRIVE}
    return
  }}
}}
"""


def _offset_machine(step: int) -> pulse.ControlSystem:
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[controller.DriveLine(0)], readout_lines=[controller.ReadoutLine(0)]
            ),
            pulse.Controller(
                drive_lines=[controller.DriveLine(1)],
                readout_lines=[controller.ReadoutLine(1)],
                cycles_per_timestep=step,
            ),
        ]
    )


def _drives_of(text: str, step: int, policy: str) -> list[tuple[int, int]]:
    system = pulse.quantum_system("transmon_surface17")
    program = pulse.load(
        text,
        entry="shot",
        qudits=system.qudits[:2],
        control_system=_offset_machine(step),
        schedule=policy,
    )
    return sorted((e.qudit, e.start_cycles) for e in program.schedule if e.kind == "drive")


@pytest.mark.parametrize("policy", ("asap", "alap"))
@pytest.mark.parametrize(("step", "start"), [(1, 12), (2, 12), (4, 12), (8, 16)])
@pytest.mark.parametrize("gate", ["offset", "waited"])
def test_a_copy_for_a_coarser_grid_keeps_a_first_pulse_offset(gate, step, start, policy):
    """@g's first pulse on its second line starts 4 cycles in, with nothing
    before it or after a wait; the call starts at 8. On a grid of 8 the
    definition is scheduled again, and the copy starts that line no earlier
    than its first operation is written, rounded up to the grid: at 16, not
    at the call's start."""
    text = {"offset": OFFSET_GATE, "waited": WAITED_GATE}[gate]
    drives = _drives_of(text, step, policy)
    assert drives[:2] == [(0, 0), (0, 8)]
    assert drives[2] == (1, start)


@pytest.mark.parametrize("policy", ("asap", "alap"))
@pytest.mark.parametrize("step", [1, 2, 4, 8])
def test_a_first_gap_left_unstated_and_one_waited_give_the_same_drives(step, policy):
    """A first drive 1 cycle into a line, left unstated or after a wait of
    1, starts at the same cycle in a copy for a coarser grid: the wait lasts
    a whole timestep, the unstated gap rounds up to one."""
    drives = _drives_of(GAP_GATE, step, policy)
    assert drives == _drives_of(WAIT_ONE_GATE, step, policy)
    (second,) = [start for qudit, start in drives if qudit == 1]
    assert second >= 9
    assert second % step == 0


@pytest.mark.parametrize("policy", ("asap", "alap"))
def test_a_wait_of_one_cycle_on_a_grid_of_two_loads_in_place(policy):
    """A wait of 1 written in place on a line whose controller starts
    operations every 2 cycles lasts 2, as in a copy of a definition: the
    drive after it starts at 2. A wait of 9 lasts 10, where the copy of @g
    called at 8 starts its first drive 1 cycle in."""
    assert _drives_of(_in_place(1), 2, policy) == [(1, 2)]
    assert _drives_of(_in_place(2), 2, policy) == [(1, 2)]
    assert _drives_of(_in_place(9), 2, "asap") == [(1, 10)]
    copied = [d for d in _drives_of(WAIT_ONE_GATE, 2, "asap") if d[0] == 1]
    assert copied == [(1, 10)]


def test_a_line_on_the_finer_grid_keeps_its_own_first_offset():
    """@g's first line (grid 1) first drives 3 cycles in, its second (grid
    8) 4 cycles in; the call starts at 8. The copy holds each line on its
    own grid: the first line's drive at 8 + 3 = 11, as a wait of 3 written
    out puts it, the second's at 16."""
    drives = _drives_of(BOTH_OFFSET_GATE, 8, "asap")
    assert drives == [(0, 0), (0, 11), (1, 16)]
