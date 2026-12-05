# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kernels called with their own schedule= are scheduled alone, then placed whole.

A called kernel without schedule= is inlined and scheduled with its caller,
as before. compile(schedule=...) sets only the compiled kernel's policy, and
compile(flatten_schedules=True) ignores every called kernel's policy.
"""

from __future__ import annotations

import importlib.util
import sys

import cudaq_pulse as pulse
import pytest

from tests._handles import Q
from tests._sources import source_file


def _timeline(compiled):
    return [(e.kind, e.line, e.start_cycles, e.duration_cycles) for e in compiled.schedule]


def _starts(compiled):
    return [e.start_cycles for e in compiled.schedule]


def _qudits(n):
    return [Q[i] for i in range(n)]


@pulse.kernel(schedule="asap")
def asap_pair(db, tb, dc, tc):
    drive(db, square(100, 0.1), tone=tb)
    drive(dc, square(40, 0.1), tone=tc)


@pulse.kernel(schedule="alap")
def alap_pair(db, tb, dc, tc):
    drive(db, square(100, 0.1), tone=tb)
    drive(dc, square(40, 0.1), tone=tc)


@pulse.kernel
def plain_pair(db, tb, dc, tc):
    drive(db, square(100, 0.1), tone=tb)
    drive(dc, square(40, 0.1), tone=tc)


def _after_long_drive(pair):
    """Line a runs 200 while `pair` drives lines b and c."""

    @pulse.kernel
    def top(qa, qb, qc):
        da = get_drive_line(qa)
        db = get_drive_line(qb)
        dc = get_drive_line(qc)
        drive(da, square(200, 0.1))
        pair(db, db.tone, dc, dc.tone)

    return top


# ── Declaring a policy ───────────────────────────────────────────────


def test_bare_and_called_decorator_forms_agree():
    @pulse.kernel()
    def called(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.1))

    @pulse.kernel
    def bare(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.1))

    q = Q[0]
    assert _timeline(called.lower(q)) == _timeline(bare.lower(q))


def test_unknown_schedule_is_rejected_where_the_kernel_is_declared():
    with pytest.raises(ValueError, match="Unknown kernel schedule 'fastest'"):
        pulse.kernel(schedule="fastest")


@pytest.mark.parametrize(
    ("given", "hint"),
    [
        ("ASAP", r"Did you mean 'asap'\? Choose from: alap, asap,"),
        ("Alap", r"Did you mean 'alap'\? Choose from"),
        ("RCP", r"Did you mean 'rcp'\? It applies to a whole program; pass it to cudaq_pulse"),
    ],
)
def test_a_kernel_schedule_in_the_wrong_case_says_what_was_meant(given, hint):
    with pytest.raises(pulse.InvalidValueError, match=rf"^Unknown kernel schedule '{given}'\. "):
        pulse.kernel(schedule=given)
    with pytest.raises(pulse.InvalidValueError, match=hint):
        pulse.kernel(schedule=given)


@pytest.mark.parametrize("policy", ["rcp", "alap_rcp"])
def test_resource_constrained_schedules_are_for_whole_programs(policy):
    with pytest.raises(ValueError, match=r"pass it to cudaq_pulse.compile"):
        pulse.kernel(schedule=policy)


# ── Placement ────────────────────────────────────────────────────────


def test_asap_block_keeps_its_shape_in_an_alap_program():
    top = _after_long_drive(asap_pair)
    blocked = top.lower(*_qudits(3))
    flat = pulse.compile(top, flatten_schedules=True).lower(*_qudits(3))
    # The block ends with line a; inside it, both lines start together.
    assert _timeline(blocked) == [
        ("drive", 0, 0, 200),
        ("drive", 1, 100, 100),
        ("drive", 2, 100, 40),
    ]
    # Flat ALAP moves the short pulse to the end.
    assert _timeline(flat)[2] == ("drive", 2, 160, 40)


def test_compile_schedule_sets_only_the_compiled_kernels_policy():
    top = _after_long_drive(alap_pair)
    compiled = pulse.compile(top, schedule="asap").lower(*_qudits(3))
    # The ALAP block right-aligns line c inside it even in an ASAP program.
    assert _timeline(compiled) == [
        ("drive", 0, 0, 200),
        ("drive", 1, 0, 100),
        ("drive", 2, 60, 40),
    ]


def test_compiled_kernel_defaults_to_its_own_schedule():
    @pulse.kernel(schedule="asap")
    def top(qa, qb):
        da = get_drive_line(qa)
        db = get_drive_line(qb)
        drive(da, square(200, 0.1))
        drive(db, square(40, 0.1))

    qudits = _qudits(2)
    assert _starts(top.lower(*qudits)) == [0, 0]
    assert _starts(pulse.compile(top, schedule="alap").lower(*qudits)) == [0, 160]


def test_kernel_without_schedule_is_scheduled_with_its_caller():
    def helper(db, tb, dc, tc):
        drive(db, square(100, 0.1), tone=tb)
        drive(dc, square(40, 0.1), tone=tc)

    qudits = _qudits(3)
    as_kernel = _after_long_drive(plain_pair).lower(*qudits)
    as_helper = _after_long_drive(helper).lower(*qudits)
    assert as_kernel.mlir() == as_helper.mlir()
    assert "schedule_block" not in as_kernel.mlir()


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_flatten_schedules_ignores_called_kernels_policies(policy):
    qudits = _qudits(3)
    for pair in (asap_pair, alap_pair):
        flat = pulse.compile(
            _after_long_drive(pair), schedule=policy, flatten_schedules=True
        ).lower(*qudits)
        plain = pulse.compile(_after_long_drive(plain_pair), schedule=policy).lower(*qudits)
        assert _timeline(flat) == _timeline(plain)


def test_three_levels_of_blocks_compose():
    @pulse.kernel(schedule="asap")
    def inner(x, tx, y, ty):
        drive(x, square(40, 0.1), tone=tx)
        drive(y, square(20, 0.1), tone=ty)

    @pulse.kernel(schedule="alap")
    def middle(x, tx, y, ty):
        drive(x, square(100, 0.1), tone=tx)
        inner(x, tx, y, ty)

    @pulse.kernel(schedule="asap")
    def outer(x, tx, y, ty):
        drive(y, square(60, 0.1), tone=ty)
        middle(x, tx, y, ty)

    @pulse.kernel
    def top(qx, qy, qz):
        x = get_drive_line(qx)
        y = get_drive_line(qy)
        z = get_drive_line(qz)
        drive(z, square(300, 0.1))
        outer(x, x.tone, y, y.tone)

    compiled = top.lower(*_qudits(3))
    # Same placement as the three_levels lit test.
    assert sorted((e.line, e.start_cycles, e.duration_cycles) for e in compiled.schedule) == [
        (0, 160, 100),
        (0, 260, 40),
        (1, 160, 60),
        (1, 260, 20),
        (2, 0, 300),
    ]


def test_block_in_a_rolled_loop_keeps_the_loop():
    @pulse.kernel(schedule="asap")
    def echo(d):
        drive(d, square(40, 0.1))
        wait(d, 60)

    @pulse.kernel
    def top(q):
        d = get_drive_line(q)
        for _ in range(8):
            echo(d)

    compiled = pulse.compile(top, schedule="asap", unroll_threshold=0).lower(Q[0])
    assert "scf.for" in compiled.mlir()
    assert [(e.kind, e.start_cycles) for e in compiled.schedule][:4] == [
        ("drive", 0),
        ("wait", 40),
        ("drive", 100),
        ("wait", 140),
    ]


def test_measurement_from_a_block_controls_the_caller():
    @pulse.kernel(schedule="alap")
    def measure(d, t, r, rt):
        sync(d, r)
        m = readout(r, square(400, 0.05), tone=rt)
        if m:
            drive(d, square(40, 0.1), tone=t)
        return m

    @pulse.kernel
    def top(qa, qb):
        da = get_drive_line(qa)
        r = get_readout_line(qa)
        db = get_drive_line(qb)
        drive(da, square(100, 0.1))
        m = measure(da, da.tone, r, r.tone)
        if m:
            drive(db, square(40, 0.1))

    events = top.lower(*_qudits(2)).schedule
    readout_event = next(e for e in events if e.kind == "readout")
    feedback = events[-1]
    assert readout_event.start_cycles == 100
    assert feedback.line == 2 and feedback.start_cycles == 500


def test_tone_threaded_into_a_block_waits_for_its_pulse():
    @pulse.kernel(schedule="asap")
    def on_target(db):
        drive(db, square(40, 0.1))

    @pulse.kernel
    def top(qa, qb):
        da = get_drive_line(qa)
        db = get_drive_line(qb)
        drive(da, square(300, 0.1), tone=db.tone)  # cross-resonance at qubit b's tone
        on_target(db)

    assert _starts(top.lower(*_qudits(2))) == [0, 300]


# ── Parametric kernels and resource limits ───────────────────────────


def test_a_float_parameter_does_not_change_a_blocks_schedule():
    @pulse.kernel(schedule="asap")
    def pulse_pair(db, dc, amp: float):
        drive(db, square(100, amp))
        drive(dc, square(40, amp))

    @pulse.kernel
    def top(qa, qb, qc, amp: float):
        da = get_drive_line(qa)
        db = get_drive_line(qb)
        dc = get_drive_line(qc)
        drive(da, square(200, 0.1))
        pulse_pair(db, dc, amp)

    qudits = _qudits(3)
    compiled = pulse.compile(top)
    first = compiled.lower(*qudits, 0.2)
    # The module is scheduled, blocks placed and inlined, with amp symbolic.
    assert "%arg0: f64" in first.generic.mlir()
    assert "schedule_block" not in first.generic.mlir()
    assert _starts(first) == [0, 100, 100]
    assert _timeline(compiled.lower(*qudits, 0.5)) == _timeline(first)
    assert compiled.cache_info().compiled == 1


@pytest.mark.parametrize("policy", ["rcp", "alap_rcp"])
def test_resource_constrained_programs_reject_blocks(policy):
    top = _after_long_drive(asap_pair)
    with pytest.raises(pulse.CompilationError, match="flatten_schedules=True") as raised:
        pulse.compile(top, schedule=policy).lower(*_qudits(3))
    assert raised.value.code is pulse.ErrorCode.SCHEDULE_BLOCK
    assert raised.value.fix == (
        "remove schedule= from the called kernels, or compile with flatten_schedules=True"
    )
    assert str(raised.value) == (
        f"schedule={policy!r} does not support kernels called with their own schedule= yet; "
        "remove schedule= from the called kernels, or compile with flatten_schedules=True"
    )
    flat = pulse.compile(top, schedule=policy, flatten_schedules=True).lower(*_qudits(3))
    assert len(flat.schedule) == 3


def test_a_tool_can_flatten_on_the_code_alone():
    def lower(kernel, **options):
        try:
            return pulse.compile(kernel, schedule="rcp", **options).lower(*_qudits(3))
        except pulse.CompilationError as error:
            if error.code != "schedule_block" or options.get("flatten_schedules"):
                raise
        return lower(kernel, **options, flatten_schedules=True)

    top = _after_long_drive(asap_pair)
    assert lower(top).schedule == (
        pulse.compile(top, schedule="rcp", flatten_schedules=True).lower(*_qudits(3)).schedule
    )


def test_native_scheduler_rejects_resource_limits_with_blocks():
    from cudaq_pulse.compiler import PulseModuleBuilder
    from cudaq_pulse.kernel.bytecode_bridge import _trace_kernel_with_builder
    from cudaq_pulse.kernel.packed_ir_builder import PackedIRBuilder

    builder = PackedIRBuilder()
    _trace_kernel_with_builder(_after_long_drive(asap_pair).__wrapped__, builder, _qudits(3))
    module = PulseModuleBuilder().build_from_packed(
        builder.get_buffer(), 2.0, builder.qudit_count, builder.get_freq_array()
    )
    assert "pulse.schedule_block" in module.print()
    with pytest.raises(RuntimeError, match="does not support kernels with their own schedule"):
        module.schedule("rcp")


# ── Programs without blocks ──────────────────────────────────────────


def _compile_time_workloads():
    spec = importlib.util.spec_from_file_location(
        "compile_time", source_file("benchmarks/compiler/compile_time.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module.WORKLOADS


@pytest.mark.parametrize("policy", ["asap", "alap", "rcp"])
def test_programs_without_blocks_schedule_as_before(policy):
    for _name, kernel_fn, qudit_count, _freq in _compile_time_workloads():
        args = _qudits(qudit_count)
        default = pulse.compile(kernel_fn, schedule=policy).lower(*args)
        flat = pulse.compile(kernel_fn, schedule=policy, flatten_schedules=True).lower(*args)
        assert "schedule_block" not in default.mlir()
        assert default.mlir() == flat.mlir()


# ── Blocks in rolled loops ───────────────────────────────────────────


@pulse.kernel(schedule="asap")
def asap_layer(d0, d1):
    drive(d0, square(40, 0.1))
    drive(d1, square(16, 0.1))


def test_a_block_in_a_rolled_loop_keeps_its_timing_each_iteration():
    @pulse.kernel(unroll_threshold=0)
    def repeated(q0, q1, n: int):
        d0 = get_drive_line(q0)
        d1 = get_drive_line(q1)
        for _ in range(n):
            asap_layer(d0, d1)

    @pulse.kernel
    def once(q0, q1):
        d0 = get_drive_line(q0)
        d1 = get_drive_line(q1)
        asap_layer(d0, d1)

    qudits = _qudits(2)
    single = _timeline(once.lower(*qudits))
    for n in (2, 8):
        lowered = repeated.lower(*qudits, n)
        assert lowered.mlir().count("scf.for") == 1
        timeline = _timeline(lowered)
        assert len(timeline) == 2 * n
        period = 40
        for k in range(n):
            assert [
                (kind, line, start - k * period, dur)
                for kind, line, start, dur in timeline[2 * k : 2 * k + 2]
            ] == single


def test_a_callee_that_acquires_its_lines_in_a_rolled_loop_stays_rolled():
    @pulse.kernel(schedule="asap")
    def layer(q0, q1):
        d0 = get_drive_line(q0)
        d1 = get_drive_line(q1)
        drive(d0, square(40, 0.1))
        drive(d1, square(16, 0.1))

    @pulse.kernel(unroll_threshold=0)
    def repeated(q0, q1, n: int):
        for _ in range(n):
            layer(q0, q1)

    lowered = repeated.lower(*_qudits(2), 4)
    assert lowered.mlir().count("scf.for") == 1
    starts = sorted(e.start_cycles for e in lowered.schedule if e.line == 0)
    assert starts == [0, 40, 80, 120]


def test_kernel_schedules_are_checked_where_kernels_are_declared():
    with pytest.raises(ValueError, match="applies to a whole program"):
        pulse.kernel(schedule="rcp")(lambda q: None)
    assert pulse.kernel(schedule="asap")(lambda q: None).schedule == "asap"


def test_a_block_with_a_float_length_wait_keeps_its_shape_when_called():
    @pulse.kernel(schedule="asap")
    def delayed(da, db, tau: float):
        wait(da, tau, bounds=(0, 400))
        drive(da, square(40, 0.1))
        drive(db, square(10, 0.1))

    @pulse.kernel
    def top(qa, qb, qc, tau: float):
        da = get_drive_line(qa)
        db = get_drive_line(qb)
        dc = get_drive_line(qc)
        drive(dc, square(1000, 0.1))
        delayed(da, db, tau)

    events = top.lower(*_qudits(3), 37.0).schedule
    # Placed whole at the end of the ALAP program, the ASAP block still
    # starts both of its lines together.
    assert [(e.kind, e.line, e.start_cycles) for e in events] == [
        ("drive", 2, 0),
        ("wait", 0, 923),
        ("drive", 0, 960),
        ("drive", 1, 923),
    ]


# ── A measured bit and a block ───────────────────────────────────────


def _after_readouts(compiled):
    """Each drive's start and the end of the readout before it."""
    readouts = sorted(
        e.start_cycles + e.duration_cycles for e in compiled.schedule if e.kind == "readout"
    )
    drives = sorted(e.start_cycles for e in compiled.schedule if e.kind == "drive")
    return readouts, drives


def _phase_on_bit(policy):
    @pulse.kernel(schedule=policy)
    def phase_on_bit(q, m):
        d = get_drive_line(q)
        if m:
            shift_phase(d.tone, 3.14)
        drive(d, square(40, 0.3))

    return phase_on_bit


def _phase_then_branch(policy):
    @pulse.kernel(schedule=policy)
    def phase_then_branch(q, q2, m):
        d = get_drive_line(q)
        d2 = get_drive_line(q2)
        if m:
            shift_phase(d.tone, 3.14)
        drive(d, square(40, 0.3))
        wait(d2, 504)
        if m:
            drive(d2, square(40, 0.3))

    return phase_then_branch


@pytest.mark.parametrize("flatten", [False, True])
@pytest.mark.parametrize("caller", ["asap", "alap", None])
@pytest.mark.parametrize("callee", ["asap", "alap"])
def test_a_tone_changed_on_a_bit_passed_in_waits_for_the_readout(callee, caller, flatten):
    block = _phase_on_bit(callee)

    @pulse.kernel
    def top(qs):
        m = readout(get_readout_line(qs[0]), square(400, 0.05))
        block(qs[1], m)

    options = {"schedule": caller} if caller else {}
    compiled = pulse.compile(top, flatten_schedules=flatten, **options).lower(Q[0:2])
    # The drive plays the phase the bit chose: the readout must have ended.
    assert _after_readouts(compiled) == ([400], [400])


# Only an asap block plays the changed tone at its start: an alap block
# moves that drive next to the later branch, so it cannot show the bug.
@pytest.mark.parametrize("flatten", [False, True])
@pytest.mark.parametrize("caller", ["asap", "alap", None])
@pytest.mark.parametrize("callee", ["asap"])
def test_a_bit_passed_in_and_branched_on_later_bounds_its_first_use(callee, caller, flatten):
    block = _phase_then_branch(callee)

    @pulse.kernel
    def top(qs):
        m = readout(get_readout_line(qs[0]), square(400, 0.05))
        block(qs[1], qs[0], m)

    options = {"schedule": caller} if caller else {}
    compiled = pulse.compile(top, flatten_schedules=flatten, **options).lower(Q[0:2])
    (end,), drives = _after_readouts(compiled)
    # Before, the drive on the phase-changed tone kept its place at the
    # block's start, ahead of the readout, because the later branch was
    # taken as the bit's first use.
    assert min(drives) >= end


@pytest.mark.parametrize("flatten", [False, True])
@pytest.mark.parametrize("caller", ["asap", "alap", None])
@pytest.mark.parametrize("callee", ["asap", "alap"])
def test_a_tone_a_block_changes_on_its_own_readout_is_handed_out_after_it(callee, caller, flatten):
    @pulse.kernel(schedule=callee)
    def flip_phase_on_bit(q):
        d = get_drive_line(q)
        m = readout(get_readout_line(q), square(400, 0.05))
        if m:
            shift_phase(d.tone, 3.14)

    @pulse.kernel
    def top(qs):
        flip_phase_on_bit(qs[0])
        drive(get_drive_line(qs[0]), square(40, 0.3))

    @pulse.kernel(unroll_threshold=0)
    def rounds(qs):
        for _ in range(20):
            flip_phase_on_bit(qs[0])
            drive(get_drive_line(qs[0]), square(40, 0.3))

    options = {"schedule": caller} if caller else {}
    assert _after_readouts(
        pulse.compile(top, flatten_schedules=flatten, **options).lower(Q[0:1])
    ) == ([400], [400])
    ends, drives = _after_readouts(
        pulse.compile(rounds, flatten_schedules=flatten, **options).lower(Q[0:1])
    )
    assert len(ends) == len(drives) == 20
    assert all(start >= end for end, start in zip(ends, drives, strict=True))


@pytest.mark.parametrize("caller", ["asap", "alap"])
def test_a_block_that_waits_for_a_bit_counts_toward_the_budget(caller):
    # Placed after the readout, the block ends at 440: a budget of 420 that
    # the early placement met is now exceeded.
    block = _phase_on_bit("asap")

    def program(budget: int):
        @pulse.kernel(max_duration_cycles=budget)
        def top(qs):
            m = readout(get_readout_line(qs[0]), square(400, 0.05))
            block(qs[1], m)

        return pulse.compile(top, schedule=caller)

    assert _after_readouts(program(440).lower(Q[0:2])) == ([400], [400])
    with pytest.raises(RuntimeError, match=r"kernel 'top' takes 440 cycles, more than"):
        program(420).lower(Q[0:2])


def _carried(policy, depth):
    """A loop that branches on the readout made `depth` trips before."""

    @pulse.kernel(schedule=policy, unroll_threshold=0)
    def two_deep(q, q2):
        d = get_drive_line(q2)
        r = get_readout_line(q)
        a = readout(r, square(40, 0.05))
        b = readout(r, square(40, 0.05))
        for _ in range(8):
            if a:
                shift_phase(d.tone, 3.14)
            a = b
            b = readout(r, square(400, 0.05))

    @pulse.kernel(schedule=policy, unroll_threshold=0)
    def three_deep(q, q2):
        d = get_drive_line(q2)
        r = get_readout_line(q)
        a = readout(r, square(40, 0.05))
        b = readout(r, square(40, 0.05))
        c = readout(r, square(40, 0.05))
        for _ in range(8):
            if a:
                shift_phase(d.tone, 3.14)
            a = b
            b = c
            c = readout(r, square(400, 0.05))

    return two_deep if depth == 2 else three_deep


@pytest.mark.parametrize("caller", ["asap", "alap", None])
@pytest.mark.parametrize("callee", ["asap", "alap"])
@pytest.mark.parametrize("depth", [2, 3])
def test_a_measurement_carried_trips_deep_in_a_block_is_waited_for(depth, callee, caller):
    block = _carried(callee, depth)

    @pulse.kernel
    def top(qs):
        block(qs[0], qs[1])
        drive(get_drive_line(qs[1]), square(40, 0.3))

    options = {"schedule": caller} if caller else {}
    ends, (drive_start,) = _after_readouts(pulse.compile(top, **options).lower(Q[0:2]))
    flat_ends, (flat_start,) = _after_readouts(
        pulse.compile(top, flatten_schedules=True, **options).lower(Q[0:2])
    )
    # The last trip branches on the readout of trip 7 - depth, the eighth
    # readout (after the depth before the loop); the drive after the block
    # plays the phase it chose. Before, the block took that condition from
    # the first trips and the drive started at 480 or 120 (asap).
    assert flat_start >= flat_ends[7]
    assert drive_start >= ends[7]


@pytest.mark.parametrize("schedule", [["asap"], 3, b"asap"], ids=["list", "int", "bytes"])
def test_a_kernel_schedule_that_is_not_a_str_is_a_type_error(schedule):
    with pytest.raises(
        pulse.InvalidTypeError, match=r"kernel\(schedule=\) takes a policy name as a str"
    ):
        pulse.kernel(schedule=schedule)
