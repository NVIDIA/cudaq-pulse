# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop that is left while the program runs: ``break`` in one arm of an
``if`` on a value known only then, directly in ``for _ in range(budget)``.

The trace keeps a loop over the unroll threshold as one loop and writes
``pulse.leave_if`` at the ``if``: the flag, and each value the loop carries
as it is there. The IR it traces to (in memory and the module the packed
program builds) is checked by the lit tests test/Python/loop_exit_*.py; here
what is refused and how, what runs once and what loads. A loop under the
threshold is refused.
"""

from __future__ import annotations

import subprocess
import sys

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._native import MLIRPipeline, PulseModuleBuilder
from cudaq_pulse.classical import Link
from cudaq_pulse.compiler import Leave, Pulse
from cudaq_pulse.controller import ControllerLimitError
from cudaq_pulse.kernel.bytecode_bridge import _trace_kernel_with_builder
from cudaq_pulse.kernel.ir_builder import UNDEFINED_VID, CompilationError
from cudaq_pulse.kernel.packed_ir_builder import PackedIRBuilder
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
)

from tests._ir import python_ir

QS = pulse.quantum_system("transmon_surface17")
Q0 = QS.qudits[0]
CS = pulse.ControlSystem(links={"controller": Link(fixed_ns=4, feedback_ns=8, slots=4)})
# A control system that cannot leave a counted loop early.
NO_EXIT = pulse.ControlSystem(
    controllers=[
        pulse.Controller(
            drive_lines=[0],
            readout_lines=[0],
            supports=[c for c in pulse.Capability if c != "loop_exit"],
        )
    ]
)


@pulse.classical(max_latency_ns=200, link="controller")
def stop(syndrome: pulse.Bits) -> bool:
    return bool(syndrome[0])


@pulse.classical(max_latency_ns=200, link="controller")
def released() -> bool:
    return False


@pulse.kernel
def reset_until_zero(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)


def module_text(kernel, *args, unroll_threshold=None) -> str:
    """The module *kernel* traces to, before any pass: what ``compile``
    builds from the packed program."""
    fn = kernel.__wrapped__
    builder = PackedIRBuilder(name=fn.__name__, clock_ghz=QS.clock_ghz)
    if unroll_threshold is not None:
        builder.unroll_threshold = unroll_threshold
    builder.line_tones = QS._line_tones
    builder.machine = CS._machine
    # compile() refuses such a loop where its trace meets it, unless it is
    # told what to do with one; this builder says it keeps the op.
    builder.keeps_left_loops = True
    _trace_kernel_with_builder(fn, builder, args)
    _, freq, readout_freqs = QS._frequency_tables(builder.qudit_count)
    module = PulseModuleBuilder().build_from_packed(
        builder.get_buffer(),
        QS.clock_ghz,
        builder.qudit_count,
        freq,
        name=fn.__name__,
        readout_freqs=readout_freqs,
    )
    text = module.print()
    # The module is valid: parsing it runs every op's verifier.
    MLIRPipeline().parse_to_module(text)
    return text


def rolled(budget: int) -> int | None:
    """The unroll threshold to trace a loop of *budget* rounds with: 0,
    which keeps every loop one loop, for a loop short enough to be written
    out."""
    return 0 if budget < 16 else None


def ops_of(ir) -> list:
    """The ops of a traced kernel, without the loops of no iterations that
    the in-memory program holds where a result that a loop's round rebinds
    is held elsewhere too (kernel/_loop_entries.py): they are not loops of
    the kernel."""
    kept, skipping = [], 0
    for op in ir.ops:
        if skipping:
            skipping += (op.kind == "scf.for") - (op.kind == "scf.for_end")
        elif op.kind == "scf.for" and op.attrs.get("ub") == 0:
            skipping = 1
        else:
            kept.append(op)
    return kept


def the_loop(ir):
    """(ops of the one loop's round, its end) of a traced kernel."""
    ops = ops_of(ir)
    names = [op.kind for op in ops]
    assert names.count("scf.for") == 1
    start, end = names.index("scf.for"), names.index("scf.for_end")
    return ops[start + 1 : end], ops[end]


@pulse.kernel
def bound_after_the_break(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if m:
            break
        again = readout(r, square(64, 0.05))  # noqa: F841
        sync(d, r)
    if m:
        drive(d, square(16, 0.1))


def test_a_name_bound_after_the_break_enters_the_op_as_it_entered_the_round():
    ir = python_ir(bound_after_the_break, Q0, 4)
    round_ops, end = the_loop(ir)
    leave = next(op for op in round_ops if op.kind == "pulse.leave_if")
    carried = dict(zip(end.attrs["iter_args"], leave.operands[1:], strict=True))
    assert carried["again"].vid == UNDEFINED_VID
    first = next(op for op in round_ops if op.kind == "pulse.readout")
    assert carried["m"] is first.results[2]
    # A value read before the break is the loop's result after it.
    branch = next(op for op in ops_of(ir) if op.kind == "scf.if")
    assert branch.operands[0] is end.results[end.attrs["iter_args"].index("m")]
    module_text(bound_after_the_break, Q0, 4)


@pulse.kernel(unroll_threshold=100_000)
def bound_after_the_break_written(qudit, tries: int, left: int):
    """bound_after_the_break left in round *left* (*tries*: run out)."""
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for i in range(min(left + 1, tries)):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if i < left:
            readout(r, square(64, 0.05))
            sync(d, r)
    if m:
        drive(d, square(16, 0.1))


def _the_drive(lowered) -> Pulse:
    (found,) = (e for e in lowered.detail().events if isinstance(e, Pulse) and e.kind == "drive")
    return found


def test_the_outcome_a_loop_is_left_on_can_be_tested_after_it():
    lowered = pulse.compile(bound_after_the_break, quantum_system=QS).lower(Q0, 4)
    drive_ = _the_drive(lowered)
    (first, *_) = leaves = [e for e in lowered.detail().events if isinstance(e, Leave)]
    assert len(leaves) == 4
    # The condition names the readout of the round the loop is left in.
    assert drive_.conditions[0]["readouts"] == list(first.readouts)
    # It waits for the loop alone: later by each round, and by its own cycles
    # where the loop runs out.
    loop = (first.index,)
    assert set(drive_.later_by_way_out) == {((), loop), (loop, ())}
    assert drive_.later_by_way_out[(), loop] == 0
    ends = []
    for left in range(5):
        written = pulse.compile(bound_after_the_break_written, quantum_system=QS).lower(Q0, 4, left)
        moved = left * first.round_cycles if left < 4 else drive_.later_by_way_out[loop, ()]
        assert drive_.start_cycles + moved == _the_drive(written).start_cycles
        ends.append(written.timing.latest_end_cycles)
    assert lowered.timing.latest_end_cycles == max(ends)


def test_a_loop_run_out_keeps_the_outcome_it_was_left_on():
    ran = pulse.compile(bound_after_the_break, quantum_system=QS, loop_exit="run_out")
    written = pulse.compile(bound_after_the_break_written, quantum_system=QS)
    # Its whole budget, whichever round it is left in, then the drive.
    assert (
        ran.lower(Q0, 4).timing.latest_end_cycles
        == written.lower(Q0, 4, 4).timing.latest_end_cycles
    )


# ── What is refused, by name ─────────────────────────────────────────


def _kernel(body: str):
    scope = dict(vars(pulse))
    scope.update(stop=stop, released=released)
    source = (
        "def k(qudit, tries: int):\n"
        "    d = get_drive_line(qudit)\n"
        "    r = get_readout_line(qudit)\n" + "".join(f"    {line}\n" for line in body.splitlines())
    )
    exec(compile(source, "<kernel>", "exec"), scope)
    return pulse.kernel(scope["k"])


REFUSED = {
    "the arm that leaves does more": (
        """\
for _ in range(tries):
    m = readout(r, square(64, 0.05))
    sync(d, r)
    if m:
        drive(d, square(16, 0.1))
        break
drive(d, square(16, 0.1))""",
        r"the arm of the if at line 7 that leaves the loop also runs other statements "
        r"\(line 8\); an arm that leaves a loop when the program runs may hold only `break`",
        "runtime_value",
    ),
    "a return that skips code": (
        """\
for _ in range(tries):
    m = readout(r, square(64, 0.05))
    sync(d, r)
    if not m:
        return
    drive(d, square(16, 0.1))
    sync(d, r)
drive(d, square(16, 0.1))""",
        r"this return skips the rest of the kernel \(line 11\) only when the program runs; "
        "leave the loop with `break` and branch after the loop",
        "runtime_value",
    ),
    "for else": (
        """\
for _ in range(tries):
    m = readout(r, square(64, 0.05))
    if m:
        break
else:
    drive(d, square(16, 0.1))
wait(d, 8)""",
        r"`for ... else` on a loop that is left when the program runs is not supported: the "
        r"break of line 6 would skip the else block only then; test the condition again",
        "unsupported_construct",
    ),
    "the loop variable read in the round": (
        """\
for i in range(tries):
    m = readout(r, square(64, 0.05))
    sync(d, r)
    if m:
        break
    wait(d, 8 * (i + 1))""",
        r"this loop is left when the program runs \(line 7\), so it must stay one loop, and it "
        r"cannot: .* its body reads the loop variable 'i'",
        "runtime_value",
    ),
    "the loop variable read after the loop": (
        """\
for i in range(tries):
    m = readout(r, square(64, 0.05))
    sync(d, r)
    if m:
        break
wait(d, 8 * (i + 1))""",
        r"the loop variable 'i' is read after a loop that is left when the program runs "
        r"\(line 7\): how many rounds ran is known only then",
        "unassigned_name",
    ),
    "a name first assigned after the break, read after the loop": (
        """\
for _ in range(tries):
    m = readout(r, square(64, 0.05))
    sync(d, r)
    if m:
        break
    again = readout(r, square(64, 0.05))
    sync(d, r)
if again:
    drive(d, square(16, 0.1))""",
        r"'again' is first assigned after the if that leaves the loop \(line 7\), so it has no "
        "value after the loop when the loop is left in its first round",
        "unassigned_name",
    ),
    "two breaks": (
        """\
for _ in range(tries):
    a = readout(r, square(64, 0.05))
    if a:
        break
    b = readout(r, square(64, 0.05))
    if b:
        break
    drive(d, square(16, 0.1))
    sync(d, r)""",
        r"this loop is left when the program runs at two places \(lines 6 and 9\); a loop is "
        "left at one place",
        "runtime_value",
    ),
    "a round that changes a Python value": (
        """\
count = 0
for _ in range(tries):
    m = readout(r, square(64, 0.05))
    if m:
        break
    count = count + 1
    wait(d, 8 * count)""",
        r"this loop is left when the program runs \(line 7\), so it must stay one loop, and it "
        "cannot: .*a round changes a Python value the next round reads",
        "runtime_value",
    ),
    "a loop over a list": (
        """\
for length in [8, 16, 24]:
    m = readout(r, square(64, 0.05))
    if m:
        break
    wait(d, length)""",
        r"this loop is left when the program runs \(line 6\), so it must stay one loop, and it "
        "cannot: it does not run over a range",
        "runtime_value",
    ),
}


# Read off the instructions' layout, which each Python version writes its
# own way: at level 0, so every version's leg runs them.
_BY_LAYOUT = ("the arm that leaves does more", "a return that skips code", "for else")


@pytest.mark.parametrize(
    "case",
    [pytest.param(c, marks=pytest.mark.level0) if c in _BY_LAYOUT else c for c in REFUSED],
    ids=list(REFUSED),
)
def test_refused(case):
    body, message, code = REFUSED[case]
    with pytest.raises(CompilationError, match=message) as refused:
        python_ir(_kernel(body), Q0, 12)
    assert refused.value.code == code
    with pytest.raises(CompilationError, match=message):
        module_text(_kernel(body), Q0, 12)


# ── Kernels without such a loop ──────────────────────────────────────


def test_a_kernel_without_such_a_loop_does_not_load_the_module():
    script = """
import sys
import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync

@pulse.kernel
def k(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if m:
            drive(d, square(16, 0.1))
        sync(d, r)

q = pulse.quantum_system("transmon_surface17").qudits[0]
pulse.compile(k).lower(q, 16)
pulse.compile(k).lower(q, 2)
assert "cudaq_pulse.kernel._loop_exit" not in sys.modules, "loaded"
print("not loaded")
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.strip() == "not loaded", done.stderr


def test_compiling_is_refused_on_a_controller_that_cannot_leave_a_loop():
    # A controller that states no capabilities can: the loop is left there.
    assert pulse.compile(reset_until_zero, control_system=CS).lower(Q0, 16).timing.breaks
    with pytest.raises(
        ControllerLimitError,
        match=r"controllers\[0\]: the loop left at run time \(a break on a readout\) needs "
        r"'loop_exit', which the controller does not support: it cannot leave a counted loop "
        r"early; say what to do instead with loop_exit=\.\.\.",
    ):
        pulse.compile(reset_until_zero, control_system=NO_EXIT).lower(Q0, 16)
    # What the trace refuses is refused as it is.
    body, message, _ = REFUSED["the arm that leaves does more"]
    with pytest.raises(CompilationError, match=message):
        pulse.compile(_kernel(body)).lower(Q0, 12)


# ── A kernel is traced once ──────────────────────────────────────────

_ONCE = """\
{before}
for _ in range(tries):
    m = readout(r, square(64, 0.05))
    sync(d, r)
    if not m:
        {leave}
    drive(d, square(16, 0.1))
    sync(d, r)"""


def _once(before: str, leave: str, scope: dict):
    source = (
        "def k(qudit, tries: int):\n"
        "    d = get_drive_line(qudit)\n"
        "    r = get_readout_line(qudit)\n"
        + "".join(f"    {line}\n" for line in _ONCE.format(before=before, leave=leave).splitlines())
    )
    scope = dict(vars(pulse)) | scope
    exec(compile(source, "<once>", "exec"), scope)
    return pulse.kernel(scope["k"])


def _amplitudes(ir) -> list[float]:
    return [op.attrs["amplitude"] for op in ir.ops if op.kind == "pulse.square"]


@pytest.mark.parametrize("budget", [1, pytest.param(2, marks=pytest.mark.level0), 16])
@pytest.mark.parametrize("leave", ["break", "continue"])
def test_host_code_before_the_loop_runs_once(budget, leave):
    """An iterator read before the loop gives the trace its first value and
    stands at its second afterwards, with a break as with a continue."""
    amps = iter([0.11, 0.22, 0.33, 0.44])
    calls: list[int] = []

    def host() -> int:
        calls.append(1)
        return 8

    kernel = _once(
        "drive(d, square(40, next(AMPS)))\nwait(d, host())", leave, {"AMPS": amps, "host": host}
    )
    ir = python_ir(kernel, Q0, budget, unroll_threshold=rolled(budget))
    assert _amplitudes(ir)[0] == 0.11
    assert next(amps) == 0.22
    assert calls == [1]


def test_many_loops_that_are_left_trace_in_the_time_of_plain_ones():
    """128 textually separate loops: within 4 times the same loops with a
    continue (one more trace of each round, never of the kernel)."""
    import time

    def many(leave: str):
        body = "\n".join(
            f"for _ in range(tries):\n    m = readout(r, square(64, 0.05))\n    sync(d, r)\n"
            f"    if not m:\n        {leave}\n    drive(d, square(16, 0.1))\n    sync(d, r)"
            for _ in range(128)
        )
        return _kernel(body)

    def seconds(kernel) -> float:
        python_ir(kernel, Q0, 16)
        best = 1e9
        for _ in range(3):
            start = time.perf_counter()
            python_ir(kernel, Q0, 16)
            best = min(best, time.perf_counter() - start)
        return best

    left, plain = seconds(many("break")), seconds(many("continue"))
    assert left < 4 * plain, (left, plain)


def test_unit_warnings_before_the_loop_are_issued_once():
    kernel = _once("wait(d, 40)", "break", {})
    with pytest.warns(pulse.UnitWarning) as issued:
        pulse.compile(kernel, unit_warnings=True).lower(Q0, 16)
    # The wait before the loop (the kernel's fourth line) warns once.
    assert sum(1 for warning in issued if warning.lineno == 4) == 1, [
        (warning.lineno, str(warning.message)) for warning in issued
    ]


@pytest.mark.parametrize(
    "condition, op, negated",
    [
        ("if a and b:", "andi", ()),
        ("if a or b:", "ori", ()),
        ("if a and not b:", "andi", (1,)),
        ("if not a or not b:", "ori", (0, 1)),
        ("if a:\n        if b:", "andi", ()),
    ],
)
def test_two_measurements_leave_at_one_point(condition, op, negated):
    kernel = _kernel(f"""\
for _ in range(tries):
    a = readout(r, square(64, 0.05))
    b = readout(r, square(64, 0.05))
    {condition} break
    drive(d, square(16, 0.1))
    sync(d, r)""")
    body, _ = the_loop(python_ir(kernel, Q0, 12))
    (leave,) = [item for item in body if item.kind == "pulse.leave_if"]
    (combine,) = [item for item in body if item.kind == f"arith.{op}"]
    inverted = [item.results[0] for item in body if item.kind == "arith.xori"]
    assert inverted == [combine.operands[i] for i in negated]
    assert leave.operands[0] is combine.results[0]
    module_text(kernel, Q0, 12)
    pulse.compile(kernel, loop_exit="run_out").lower(Q0, 12)


# ── A break is what it does, whatever jump the interpreter wrote ──────


def _indented(text: str) -> str:
    return "".join(f"    {line}\n" for line in text.splitlines())


_READ = "m = readout(r, ro)\nsync(d, r)\n"
_KEEP = _READ + "c = not m\n"
_OLD_REFUSAL = "break, continue or return in only one branch is not supported"
# By shape: the body, and what its refusal says.
REFUSED_SHAPES = {
    "the loop over a list is the one left": (
        "for amp in [0.1, 0.2, 0.3]:\n    m = readout(r, ro)\n    sync(d, r)\n    if not m:\n"
        "        break\n    drive(d, square(16, amp))\n    sync(d, r)",
        "so it must stay one loop, and it cannot: it does not run over a range",
    ),
    "a break past the loop's else block": (
        "for _ in range(tries):\n    m = readout(r, ro)\n    sync(d, r)\n    if not m:\n"
        "        break\nelse:\n    drive(d, flip)\ndrive(d, flip)\nsync(d, r)",
        r"`for ... else` on a loop that is left when the program runs is not supported",
    ),
    "statements before the break, last in the round": (
        "for _ in range(rounds):\n    drive(d, flip)\n    sync(d, r)\n"
        "    for _ in range(tries):\n        m = readout(r, ro)\n        sync(d, r)\n"
        "        if not m:\n            drive(d, flip)\n            break\n        sync(d, r)",
        "that leaves the loop also runs other statements",
    ),
    "in the else arm of another if on a result": (
        "for _ in range(tries):\n    m = readout(r, ro)\n    sync(d, r)\n    a = readout(r, ro)\n"
        "    sync(d, r)\n    if a:\n        drive(d, flip)\n    else:\n        if not m:\n"
        "            break\n    sync(d, r)",
        "on a condition of several values",
    ),
    # The tracer writes such a loop out round by round, left or not.
    "a kept condition bound again in the round": (
        _KEEP + "for _ in range(tries):\n    if c:\n        break\n    drive(d, flip)\n"
        "    sync(d, r)\n    m = readout(r, ro)\n    sync(d, r)\n    c = not m",
        r"binds again a name that holds a condition on results as the loop begins \(`c = not m`\)",
    ),
    "a second readout guarded by the first": (
        "for _ in range(tries):\n    m = readout(r, ro)\n    sync(d, r)\n    if m:\n"
        "        a = readout(r, ro)\n        if not a:\n            break\n    sync(d, r)",
        "on a condition of several values",
    ),
}


def _shape(body: str):
    source = (
        "def k(qudit, rounds: int, tries: int):\n"
        "    d = get_drive_line(qudit)\n"
        "    r = get_readout_line(qudit)\n"
        "    flip = square(16, 0.1)\n"
        "    ro = square(64, 0.05)\n" + _indented(body)
    )
    scope = dict(vars(pulse))
    exec(compile(source, "<shape>", "exec"), scope)
    return pulse.kernel(scope["k"])


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(shape, marks=pytest.mark.level0) if i < 2 else shape
        for i, shape in enumerate(REFUSED_SHAPES)
    ],
)
def test_a_break_that_is_not_taken_is_refused_for_what_it_is(shape):
    body, message = REFUSED_SHAPES[shape]
    with pytest.raises(CompilationError, match=message) as refused:
        python_ir(_shape(body), Q0, 100, 16)
    assert _OLD_REFUSAL not in str(refused.value)


@pulse.kernel
def break_past_an_else_that_ends_the_kernel(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            break
    else:
        drive(d, square(16, 0.1))


@pulse.kernel
def return_past_the_code_after_the_loop(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            return
    drive(d, square(16, 0.1))


@pytest.mark.level0
def test_a_break_past_an_else_and_a_return_are_the_same_instructions_told_apart_by_the_source():
    """With nothing after the else block, the break is a copy of the
    function's last return, as a ``return`` in the loop is: the line says
    which was written."""
    with pytest.raises(CompilationError, match=r"`for ... else` on a loop that is left"):
        python_ir(break_past_an_else_that_ends_the_kernel, Q0, 16)
    with pytest.raises(CompilationError, match="this return skips the rest of the kernel"):
        python_ir(return_past_the_code_after_the_loop, Q0, 16)


# ── What a kernel without such a loop runs ───────────────────────────


def test_a_break_on_a_python_value_does_not_load_the_module():
    """Decoding and tracing a loop with a ``break`` on a Python value, taken
    or not, short or long, asks nothing of this feature."""
    script = """
import sys
import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, square, wait

@pulse.kernel
def k(qudit, tries: int, early: bool):
    d = get_drive_line(qudit)
    for _ in range(tries):
        if early:
            break
        drive(d, square(16, 0.1))
        wait(d, 8)
        early and wait(d, 8)

q = pulse.quantum_system("transmon_surface17").qudits[0]
for tries in (2, 16):
    for early in (False, True):
        pulse.compile(k).lower(q, tries, early)
assert "cudaq_pulse.kernel._loop_exit" not in sys.modules, "loaded"
print("not loaded")
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.strip() == "not loaded", done.stderr


def _left_loop(q, n):
    for _ in range(n):
        if q:
            break
    return n


def test_the_decoded_loop_is_as_any_other():
    from cudaq_pulse.kernel import _bytecode_normalize as bc

    decoded = bc.decode(_left_loop.__code__)
    (header,) = [arg for op, arg in decoded.instrs if op == bc.FOR_ITER]
    assert header[1] is False


# ── A loop that is written out ───────────────────────────────────────


@pulse.kernel
def one_call_a_round(qudit, tries: int):
    r = get_readout_line(qudit)
    pulse_ = square(64, 0.05)
    for _ in range(tries):
        m = readout(r, pulse_)
        if not m:
            break


@pytest.mark.level0
@pytest.mark.parametrize("budget", [1, 2, 8])
def test_a_loop_under_the_unroll_threshold_is_kept_one_loop(budget):
    """A short loop whose round has a break is tried as one loop first: one
    left on a readout is kept one loop, left there."""
    program = pulse.compile(one_call_a_round, control_system=CS).lower(Q0, budget)
    assert [loop.trips for loop in program.timing.loops] == [budget]
    assert [left.cause for left in program.timing.breaks] == ["loop_exit"]


def test_what_ran_before_a_short_loop_left_at_run_time_ran_once():
    amps = iter([0.11, 0.22])
    kernel = _once("drive(d, square(40, next(AMPS)))", "break", {"AMPS": amps})
    ir = python_ir(kernel, Q0, 1)
    assert 0.11 in _amplitudes(ir) and 0.22 not in _amplitudes(ir)
    assert next(amps) == 0.22


def test_host_code_in_the_round_that_changes_state_runs_once_and_is_refused():
    """The tracer stops its attempt at the loop as one loop before code that
    changes state, writes the loop out, and the first round comes to the if:
    the loop cannot stay one loop."""
    amps = iter([0.11, 0.22, 0.33])
    scope = dict(vars(pulse)) | {"AMPS": amps}
    exec(
        "def k(qudit, tries: int):\n"
        "    d = get_drive_line(qudit)\n"
        "    r = get_readout_line(qudit)\n"
        "    for _ in range(tries):\n"
        "        drive(d, square(40, next(AMPS)))\n"
        "        m = readout(r, square(64, 0.05))\n"
        "        sync(d, r)\n"
        "        if not m:\n"
        "            break\n",
        scope,
    )
    with pytest.raises(CompilationError, match="so it must stay one loop, and it cannot"):
        python_ir(pulse.kernel(scope["k"]), Q0, 16)
    assert next(amps) == 0.22
