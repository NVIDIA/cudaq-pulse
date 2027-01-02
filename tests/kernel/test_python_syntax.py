# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python syntax inside kernels: what traces, and how the rest is rejected."""

from __future__ import annotations

import builtins
import types

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import CompilationError

from tests._handles import Q
from tests._ir import python_ir


def _kinds(kernel, *args) -> list[str]:
    return [op.kind for op in python_ir(kernel, *args).ops]


def _compiles(kernel, *args) -> None:
    """Lowers through the MLIR verifier, which checks linear use of lines."""
    pulse.compile(kernel).lower(*args)


def test_f_string_converts_the_value_before_formatting_it():
    def label(q):
        x = 3.14159
        name = "π"
        return f"{x!s:.3} {name!r:>8} {name!a:^9}"

    assert pulse.kernel(label)(Q[0]) == label(Q[0])


# ── Star-argument and ** calls ───────────────────────────────────────


def test_sync_star_lines_from_the_friction_log():
    @pulse.kernel
    def k(qudits):
        lines = []
        for q in qudits:
            d = get_drive_line(q)
            lines.append(d)
        sync(*lines)
        for d in lines:
            wait(d, 8)

    ops = python_ir(k, Q[0:3]).ops
    (sync_op,) = [op for op in ops if op.kind == "pulse.sync"]
    assert len(sync_op.operands) == 3
    # Each wait consumes the synced line, not the one sync consumed.
    waits = [op for op in ops if op.kind == "pulse.wait"]
    assert [w.operands[0] for w in waits] == list(sync_op.results)
    _compiles(k, Q[0:3])


def test_star_arguments_mix_with_positional_and_keyword_arguments():
    def helper(d, t, n, amp=0.1):
        drive(d, square(n, amp), tone=t)

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        args = (d, d.tone)
        opts = {"amp": 0.3}
        helper(*args, 16, **opts)
        helper(d, d.tone, *[8], **{"amp": 0.2})
        drive(d, gaussian(*(40, 0.1), **{"sigma": 10.0}))

    ops = python_ir(k, Q[0]).ops
    squares = [
        (op.attrs["duration"], op.attrs["amplitude"]) for op in ops if op.kind == "pulse.square"
    ]
    assert squares == [(16, 0.3), (8, 0.2)]
    _compiles(k, Q[0])


def test_star_calls_to_python_functions_run_at_trace_time():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        widths = [8, 24, 16]
        drive(d, square(max(*widths), 0.1))

    (sq,) = [op for op in python_ir(k, Q[0]).ops if op.kind == "pulse.square"]
    assert sq.attrs["duration"] == 24


def test_tuple_displays_with_a_star_and_unary_plus():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        widths = (*[8, 16], 24)
        drive(d, square(widths[-1], +0.25))

    (sq,) = [op for op in python_ir(k, Q[0]).ops if op.kind == "pulse.square"]
    assert (sq.attrs["duration"], sq.attrs["amplitude"]) == (24, 0.25)


def test_star_unpacking_a_line_is_rejected():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        sync(*d)

    with pytest.raises(CompilationError, match="cannot unpack a pulse drive_line value with"):
        python_ir(k, Q[0])


def test_double_star_needs_a_mapping_and_distinct_keys():
    @pulse.kernel
    def not_a_mapping(q):
        d = get_drive_line(q)
        drive(d, square(**[1, 2]))

    @pulse.kernel
    def repeated(q):
        d = get_drive_line(q)
        drive(d, square(duration=8, **{"duration": 8, "amplitude": 0.1}))

    with pytest.raises(CompilationError, match="argument after \\*\\* must be a mapping, not list"):
        python_ir(not_a_mapping, Q[0])
    with pytest.raises(CompilationError, match="multiple values for keyword argument 'duration'"):
        python_ir(repeated, Q[0])


# ── Helper signatures, decorated helpers and methods ─────────────────


def _pulse_star(*lines, width=16):
    sync(*lines)


def _pulse_kwonly(d, t, *, n=20):
    drive(d, square(n, 0.1), tone=t)


def _pulse_kwargs(d, t, **opts):
    drive(d, square(opts["n"], opts.get("amp", 0.1)), tone=t)


def test_helpers_take_star_args_keyword_only_and_double_star_parameters():
    @pulse.kernel
    def k(q0, q1):
        d0 = get_drive_line(q0)
        d1 = get_drive_line(q1)
        _pulse_kwonly(d0, d0.tone, n=14)
        _pulse_kwonly(d1, d1.tone)
        _pulse_star(d0, d1, width=8)
        _pulse_kwargs(d0, d0.tone, n=12, amp=0.3)
        # The lines the helpers advanced are the caller's current lines.
        wait(d0, 4)
        wait(d1, 4)

    ops = python_ir(k, Q[0], Q[1]).ops
    squares = [
        (op.attrs["duration"], op.attrs["amplitude"]) for op in ops if op.kind == "pulse.square"
    ]
    assert squares == [(14, 0.1), (20, 0.1), (12, 0.3)]
    (sync_op,) = [op for op in ops if op.kind == "pulse.sync"]
    waits = [op for op in ops if op.kind == "pulse.wait"]
    assert waits[1].operands[0] is sync_op.results[1]
    _compiles(k, Q[0], Q[1])


def test_a_traced_helper_with_defaults_can_be_collected():
    import gc
    import weakref

    @pulse.kernel
    def k(q, helper):
        helper(get_drive_line(q))

    def gate(line, width=16):
        drive(line, square(width, 0.1))

    ref = weakref.ref(gate)
    k.lower(Q[0], gate)
    del gate
    k.cache_clear()
    gc.collect()
    assert ref() is None


def test_helper_binding_errors_name_the_helper():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        _pulse_kwonly(d, d.tone, 14)

    with pytest.raises(CompilationError, match="_pulse_kwonly: too many positional arguments"):
        python_ir(k, Q[0])


def _passthrough(f):
    import functools

    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        return f(*args, **kwargs)

    return wrapper


@_passthrough
def _decorated_x(d, n):
    drive(d, square(n, 0.1))


@_passthrough
def _decorated_wave(n):
    return square(n, 0.2)


def test_decorated_helpers_from_the_friction_log_are_inlined():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        _decorated_x(d, 14)
        drive(d, _decorated_wave(10))

    _compiles(k, Q[0])


class _Pulses:
    amplitude = 0.25

    def make(self, duration):
        return square(duration, self.amplitude)

    def play(self, d, t):
        drive(d, self.make(8), tone=t)

    def scaled(self, x):
        return self.amplitude * x


PULSES = _Pulses()


def test_methods_that_use_pulse_ops_are_inlined():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, PULSES.make(40))
        PULSES.play(d, d.tone)
        drive(d, square(4, PULSES.scaled(2.0)))

    ops = python_ir(k, Q[0]).ops
    squares = [
        (op.attrs["duration"], op.attrs["amplitude"]) for op in ops if op.kind == "pulse.square"
    ]
    assert squares == [(40, 0.25), (8, 0.25), (4, 0.5)]
    _compiles(k, Q[0])


def _make(duration, amplitude):
    return square(duration, amplitude)


def test_partials_of_pulse_helpers_are_inlined():
    import functools

    wave = functools.partial(_make, amplitude=0.1)

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, wave(8))

    (sq,) = [op for op in python_ir(k, Q[0]).ops if op.kind == "pulse.square"]
    assert (sq.attrs["duration"], sq.attrs["amplitude"]) == (8, 0.1)


def test_a_pulse_op_in_code_run_as_python_is_a_compilation_error():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        waves = list(map(_make, [8], [0.1]))
        drive(d, waves[0])

    with pytest.raises(CompilationError, match=r"list\(\) calls the pulse op square\(\) but ran"):
        python_ir(k, Q[0])


AMPLITUDE = 0.3


@pytest.mark.parametrize(
    "read",
    [
        lambda q: globals().get("AMPLITUDE", 0.1),
        lambda q: builtins.globals()["AMPLITUDE"],
        lambda q: locals(),
        lambda q: vars(),
        lambda q: dir(),
        lambda q: eval("AMPLITUDE"),
        lambda q: eval("AMPLITUDE", None),
        lambda q: exec("AMPLITUDE"),
    ],
    ids=["globals", "builtins.globals", "locals", "vars", "dir", "eval", "eval None", "exec"],
)
def test_builtins_that_read_the_names_of_their_caller_are_refused(read):
    @pulse.kernel
    def calls_it(q):
        read(q)

    for k in (pulse.kernel(read), calls_it):
        with pytest.raises(CompilationError, match="cannot read the names of a kernel") as e:
            python_ir(k, Q[0])
        assert e.value.code == "unsupported_construct"


def test_vars_dir_eval_and_exec_of_what_they_are_given_run_at_trace_time():
    config = types.SimpleNamespace(amplitude=0.2)

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        made = {}
        exec("a = 0.5", made)
        drive(d, square(8, vars(config)["amplitude"]))
        drive(d, square(8, eval("2 * a", {"a": AMPLITUDE})))
        drive(d, square(8, made["a"] if "amplitude" in dir(config) else 0.0))

    squares = [op for op in python_ir(k, Q[0]).ops if op.kind == "pulse.square"]
    assert [op.attrs["amplitude"] for op in squares] == [0.2, 0.6, 0.5]


# ── Lines and tones held in containers ───────────────────────────────


def test_lines_in_a_list_from_the_friction_log():
    @pulse.kernel
    def k(q0, q1):
        lines = []
        for q in (q0, q1):
            lines.append(get_drive_line(q))
        drive(lines[0], gaussian(40, 0.1, 10.0))
        drive(lines[0], gaussian(40, 0.1, 10.0))
        d = lines[0]
        drive(d, gaussian(40, 0.1, 10.0))
        d = lines[0]
        drive(d, gaussian(40, 0.1, 10.0))

    drives = [op for op in python_ir(k, Q[0], Q[1]).ops if op.kind == "pulse.drive"]
    # Each drive consumes the line and tone the one before it produced.
    for before, after in zip(drives, drives[1:], strict=False):
        assert after.operands[0] is before.results[0]
        assert after.operands[2] is before.results[1]
    _compiles(k, Q[0], Q[1])


def test_lines_in_dicts_and_nested_lists_stay_current():
    @pulse.kernel
    def k(qudits):
        by_name = {}
        nested = []
        for i, q in enumerate(qudits):
            by_name[f"q{i}"] = get_drive_line(q)
            nested.append([get_drive_line(q)])
        for _ in range(3):
            d = by_name["q0"]
            drive(d, square(8, 0.1))
            drive(nested[1][0], square(8, 0.1))

    # Rolled: d enters the loop with the line of the dict entry.
    _compiles(k, Q[0:2])


def test_a_rolled_loop_carries_a_line_read_from_a_list():
    @pulse.kernel
    def k(q):
        lines = [get_drive_line(q)]
        for _ in range(20):
            drive(lines[0], square(8, 0.1))
        drive(lines[0], square(8, 0.2))

    _compiles(k, Q[0])


def _rolls_as_unrolled(kernel, *args) -> None:
    """*kernel* compiles to a rolled loop whose schedule is its unrolled one's."""
    schedules = []
    for threshold, rolled in ((0, True), (10**6, False)):
        lowered = pulse.compile(kernel, unroll_threshold=threshold).lower(*args)
        assert ("scf.for" in lowered.mlir()) is rolled
        schedules.append([(e.kind, e.qudit, e.start, e.duration_cycles) for e in lowered.schedule])
    assert schedules[0] == schedules[1]


def test_a_rolled_loop_syncs_lines_from_two_lists():
    @pulse.kernel
    def k(qs):
        drives = [get_drive_line(q) for q in qs]
        probes = [get_readout_line(q) for q in qs]
        for _ in range(20):
            for d in drives:
                drive(d, gaussian(16, 0.4, 4.0))
            sync(*drives, *probes)
            for r in probes:
                readout(r, square(40, 0.05))
            sync(*drives, *probes)
        drive(drives[0], square(8, 0.1))
        readout(probes[1], square(24, 0.05))

    _rolls_as_unrolled(k, Q[0:2])


def test_a_rolled_loop_syncs_lines_from_one_list():
    @pulse.kernel
    def k(qs):
        lines = [get_drive_line(qs[0]), get_drive_line(qs[1]), get_readout_line(qs[0])]
        for _ in range(20):
            drive(lines[0], gaussian(16, 0.4, 4.0))
            drive(lines[1], square(24, 0.1))
            sync(*lines)
            readout(lines[2], square(40, 0.05))
            sync(*lines)
        drive(lines[1], square(8, 0.1))

    _rolls_as_unrolled(k, Q[0:2])


def test_a_rolled_loop_syncs_lines_from_a_list_that_also_holds_a_qudit():
    @pulse.kernel
    def k(qs):
        held = [qs[0], get_drive_line(qs[0]), get_readout_line(qs[1])]
        others = [get_drive_line(qs[1])]
        for _ in range(20):
            drive(held[1], gaussian(16, 0.4, 4.0))
            readout(held[2], square(40, 0.05))
            drive(others[0], square(24, 0.1))
            sync(*held[1:], *others)
        drive(held[1], square(8, 0.1))
        drive(others[0], square(8, 0.1))

    _rolls_as_unrolled(k, Q[0:2])


def test_pop_insert_extend_and_del_on_lists_of_lines_from_the_friction_log():
    @pulse.kernel
    def popped(q0, q1):
        ds, ts = [], []
        for q in (q0, q1):
            d = get_drive_line(q)
            t = d.tone
            ds.append(d)
            ts.append(t)
        d = ds.pop()
        t = ts.pop()
        drive(d, square(10, 0.1), tone=t)
        drive(ds[0], square(10, 0.1), tone=ts[0])

    @pulse.kernel
    def reshaped(q0, q1, q2):
        ds, ts = [], []
        for q in (q0, q1):
            d = get_drive_line(q)
            t = d.tone
            ds.append(d)
            ts.append(t)
        d2 = get_drive_line(q2)
        ds.insert(0, d2)
        ts.insert(0, d2.tone)
        for d, t in zip(ds, ts, strict=True):
            drive(d, square(10, 0.1), tone=t)
        ds.extend([ds.pop(0)])
        ts.extend([ts.pop(0)])
        del ds[0]
        del ts[0]
        for d, t in zip(ds, ts, strict=True):
            drive(d, square(10, 0.1), tone=t)

    _compiles(popped, Q[0], Q[1])
    _compiles(reshaped, Q[0], Q[1], Q[2])


def test_del_errors_are_compilation_errors():
    @pulse.kernel
    def k(q):
        xs = [1]
        del xs[3]

    with pytest.raises(CompilationError, match="del failed: list\\[3\\]"):
        python_ir(k, Q[0])


# ── Comprehensions and set displays ──────────────────────────────────

ALL = (0, 1, 2)
AMPS = (0.1, 0.2, 0.3)


def test_comprehensions_from_the_friction_log():
    @pulse.kernel
    def probe(qudits):
        lines = [get_drive_line(qudits[i]) for i in ALL]
        sync(*[line for line in lines])
        amps = [0.1 * i for i in range(3)]
        total = sum([a for a in AMPS])
        widths = {i: 8 * (i + 1) for i in ALL}
        for i, line in enumerate(lines):
            drive(line, square(widths[i], amps[i] + total))

    ops = python_ir(probe, Q[0:3]).ops
    (sync_op,) = [op for op in ops if op.kind == "pulse.sync"]
    assert len(sync_op.operands) == 3
    drives = [op for op in ops if op.kind == "pulse.drive"]
    assert [d.operands[0] for d in drives] == list(sync_op.results)
    squares = [op.attrs for op in ops if op.kind == "pulse.square"]
    assert [s["duration"] for s in squares] == [8, 16, 24]
    assert [round(s["amplitude"], 9) for s in squares] == [0.6, 0.7, 0.8]
    _compiles(probe, Q[0:3])


def test_a_comprehension_collects_measurements():
    @pulse.kernel
    def rounds(q):
        r = get_readout_line(q)
        ms = [readout(r, square(100, 0.05)) for _ in range(12)]
        assert len(ms) == 12

    _compiles(rounds, Q[0])


def test_a_comprehension_restores_its_variable():
    @pulse.kernel
    def keeps(q):
        d = get_drive_line(q)
        x = 8
        ys = [x for x in (16, 24)]
        drive(d, square(x + len(ys), 0.1))

    (sq,) = [op for op in python_ir(keeps, Q[0]).ops if op.kind == "pulse.square"]
    assert sq.attrs["duration"] == 10


def test_comprehension_inside_a_rolled_loop_and_over_range():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        for _ in range(20):
            ws = [8 for j in range(2)]
            drive(d, square(ws[0], 0.1))

    _compiles(k, Q[0])


def test_generator_expressions_from_the_friction_log():
    @pulse.kernel
    def probe(qudits):
        scale = 2
        lines = list(get_drive_line(q) for q in qudits)
        sync(*(line for line in lines))
        total = sum(a * scale for a in AMPS if a > 0.1)
        longest = max(8 * (i + 1) for i in range(3))
        for line in lines:
            drive(line, square(longest, total))

    ops = python_ir(probe, Q[0:3]).ops
    (sync_op,) = [op for op in ops if op.kind == "pulse.sync"]
    assert len(sync_op.operands) == 3
    squares = [op.attrs for op in ops if op.kind == "pulse.square"]
    assert [s["duration"] for s in squares] == [24, 24, 24]
    assert [round(s["amplitude"], 9) for s in squares] == [1.0, 1.0, 1.0]
    _compiles(probe, Q[0:3])


def test_generator_expressions_in_any_all_tuple_and_nested():
    @pulse.kernel
    def k(q, flip):
        d = get_drive_line(q)
        widths = tuple(8 * n for n in (1, 2))
        nested = sum(sum(x for x in range(n)) for n in (2, 3))
        if all(w > 4 for w in widths) and not any(w > 100 for w in widths):
            drive(d, square(widths[1] + nested, 0.1))
        stored = (w + 1 for w in (flip and widths or (40,)))
        for w in stored:
            drive(d, square(w, 0.1))

    def durations(*args):
        return [op.attrs["duration"] for op in python_ir(k, *args).ops if op.kind == "pulse.square"]

    assert durations(Q[0], True) == [20, 9, 17]
    assert durations(Q[0], False) == [20, 41]


def test_generator_expressions_emit_pulses_in_order_and_collect_readouts():
    @pulse.kernel
    def rounds(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        ms = tuple(readout(r, square(100, 0.05)) for _ in range(3))
        assert len(ms) == 3
        for _ in range(20):
            drive(d, square(sum(8 for _ in range(2)), 0.1))

    _compiles(rounds, Q[0])


@pytest.mark.parametrize("inlined", [False, True])
@pytest.mark.parametrize(
    "body",
    [
        "n = 5; sum((n := i) for i in (1, 2)); return n",
        "sum((n := i) for i in (1, 2)); return n",
        "n = 5; sum((n := i) for i in ()); return n",
        "n = 1; t = sum((n := n + i) for i in (1, 2, 3)); return n + t",
        "return n if any((n := i) > 1 for i in (1, 2, 5)) else 9",
        "any((n := i) > 9 for i in (1, 2, 5)); return n",
        "all((n := i) < 2 for i in (1, 2, 5)); return n",
        "list(i for i in (1, 5, 2, 1) if (n := i) > 1); return n",
        "sum(sum((n := i * j) for i in (1, 2)) for j in (3, 4)); return n",
        "n = 1; t = sum(sum((n := i) for i in (1, 2)) + n for j in (3, 4)); return n + t",
        "g = ((n := i) for i in (1, 2)); n = 5; t = n; sum(g); return 4 * t + n",
        "i = 7; sum((n := i) for i in (1, 2)); return i",
        "i = 7; sum(sum((n := i) for j in (1, 2)) for i in (1, 2)); return i + n",
        "g = ((n := i) for i in (1, 2, 5)); t = next(g) + next(g); return 10 * t + n",
    ],
)
def test_a_walrus_in_a_generator_expression_assigns_the_kernels_name(body, inlined):
    namespace: dict = {}
    exec(
        f"def width(d):\n    {body}\n"
        "def inlines(q):\n    d = get_drive_line(q)\n    drive(d, square(width(d), 0.1))\n"
        f"def k(q):\n    d = None\n    {body.replace('return', 'width =')}\n"
        "    drive(get_drive_line(q), square(width, 0.1))\n",
        namespace,
    )
    kernel = pulse.kernel(namespace["inlines" if inlined else "k"])
    (played,) = kernel.lower(Q[0]).schedule
    assert played.duration_cycles == namespace["width"](None)


@pytest.mark.parametrize(
    "width",
    [
        "next(w for w in widths if w > 8)",
        "next((w for w in widths if w > 99), 40)",
        "next(g) + 10 * next(g) + sum(g)",
        "g.__next__() + len(list(zip(g, widths)))",
    ],
)
def test_next_reads_a_generator_expression(width):
    source = f"widths = (8, 16, 24)\n    g = (w for w in widths)\n    width = {width}\n"
    namespace: dict = {}
    exec(
        f"def k(q):\n    {source}    drive(get_drive_line(q), square(width, 0.1))\n"
        f"def python():\n    {source}    return width\n",
        namespace,
    )
    (driven,) = pulse.kernel(namespace["k"]).lower(Q[0]).schedule
    assert driven.duration_cycles == namespace["python"]()


def test_each_round_of_a_loop_reads_the_next_item_of_a_generator_expression():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        widths = (8 * n for n in range(1, 100))
        for _ in range(20):
            drive(d, square(next(widths), 0.1))
            wait(d, 8)

    driven = k.lower(Q[0]).schedule
    widths = [p.duration_cycles for p in driven if p.kind == "drive"]
    assert widths == [8 * n for n in range(1, 21)]


@pytest.mark.parametrize("items", ["iter([])", "(w for w in (8, 16) if w > 99)"])
def test_next_of_an_iterator_without_items_is_an_error_at_its_line(items):
    k = _kernel(f"width = next({items})")
    with pytest.raises(CompilationError, match=r"next\(\) of an iterator with no item left") as e:
        k.lower(Q[0])
    assert e.value.fix == "give it a default, as in next(items, None)"


def test_a_loop_kept_rolled_carries_what_a_generator_expression_assigns():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        n = 5
        for _ in range(20):
            wait(d, 8 * n)
            sum((n := i) for i in (1, 2))
        drive(d, square(8, 0.1))

    played = k.lower(Q[0]).schedule[-1]
    assert played.start_cycles == 8 * 5 + 19 * 8 * 2


def test_an_arm_assigns_a_name_in_a_generator_expression():
    @pulse.kernel
    def around(q):
        d = get_drive_line(q)
        m = readout(get_readout_line(q), square(100, 0.05))
        n = 5
        if m:
            sum((n := i) for i in (1, 2))
        drive(d, square(8, 0.1 * n))

    @pulse.kernel
    def inside(q):
        d = get_drive_line(q)
        m = readout(get_readout_line(q), square(100, 0.05))
        n = 5
        list((n := i) if m else 0 for i in (1, 2))
        drive(d, square(8, 0.1 * n))

    for k in (around, inside):
        ops = python_ir(k, Q[0]).ops
        drives = [op.attrs["amplitude"] for op in ops if op.attrs.get("duration") == 8]
        assert drives == [0.2, 0.5]
        _compiles(k, Q[0])


@pytest.mark.parametrize("settled", ["pass", "if m: drive(d, square(4, 0.1))"])
def test_a_loop_sees_a_result_assigned_in_a_generator_expression_as_any_other(settled):
    def ops(assignment):
        namespace: dict = {}
        exec(
            "def k(q):\n    d = get_drive_line(q)\n    r = get_readout_line(q)\n"
            "    w = square(100, 0.05)\n    first = m = readout(r, w)\n"
            f"    if m:\n        {settled}\n"
            "    for _ in range(20):\n        if first: drive(d, square(8, 0.1))\n"
            f"        if m: drive(d, square(16, 0.1))\n        {assignment}\n",
            namespace,
        )
        ir = python_ir(pulse.kernel(namespace["k"]), Q[0])
        return [(op.kind, [v.vid for v in op.operands], op.attrs) for op in ir.ops]

    assert ops("list((m := readout(r, w)) for _ in (0,))") == ops("m = readout(r, w)")


def test_lambdas_and_nested_functions_say_what_to_write_instead():
    @pulse.kernel
    def lam(q):
        d = get_drive_line(q)
        scale = lambda a: a * 2  # noqa: E731
        drive(d, square(8, scale(0.1)))

    @pulse.kernel
    def nested(q):
        def inner():
            return 8

        _d = get_drive_line(q)

    with pytest.raises(CompilationError, match="lambdas are not supported.*module level"):
        python_ir(lam, Q[0])
    with pytest.raises(CompilationError, match="nested functions are not supported.*module level"):
        python_ir(nested, Q[0])


def test_try_is_still_rejected_next_to_a_comprehension():
    @pulse.kernel
    def k(q):
        xs = [i for i in range(2)]
        try:
            xs.append(get_drive_line(q))
        except ValueError:
            pass

    with pytest.raises(CompilationError, match="try and with statements"):
        python_ir(k, Q[0])


# ── A with statement is refused before its expression runs ──────────


class _Recorder:
    """A context manager that records that its constructor ran."""

    built: list[str] = []

    def __init__(self, tag="recorder"):
        _Recorder.built.append(tag)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def built():
    _Recorder.built.clear()
    return _Recorder.built


def _kernel(body: str):
    namespace: dict = {"_Recorder": _Recorder, "AMPS": AMPS}
    source = f"def k(q):\n    d = get_drive_line(q)\n    {body}\n"
    exec(source, namespace)
    return pulse.kernel(namespace["k"])


def test_with_open_is_refused_before_the_file_is_opened():
    k = _kernel("with open('/no/such/dir/settings.txt') as f:\n        wait(d, 4)")
    with pytest.raises(CompilationError, match="try and with statements") as e:
        python_ir(k, Q[0])
    assert e.value.code == "unsupported_construct"


_WITH_BODIES = {
    "a call": "with _Recorder('a'):\n        wait(d, 4)",
    "several items": "with _Recorder('a'), _Recorder('b') as b:\n        wait(d, 4)",
    "nested": "with _Recorder('a'):\n        with _Recorder('b'):\n            wait(d, 4)",
    "a conditional expression": (
        "flag = True\n    with (_Recorder('a') if flag else _Recorder('b')):\n        wait(d, 4)"
    ),
    "an expression over several lines": (
        "with _Recorder(\n        'a',\n    ) as r:\n        wait(d, 4)"
    ),
    "a comprehension in the expression": (
        "with _Recorder([_Recorder('b') for _ in range(2)]):\n        wait(d, 4)"
    ),
    "after a for loop": (
        "for _ in range(2):\n        wait(d, 4)\n    with _Recorder('a'):\n        wait(d, 4)"
    ),
    "after a runtime if and else": (
        "m = readout(get_readout_line(q), square(64, 0.05))\n"
        "    if m:\n        wait(d, 4)\n    else:\n        wait(d, 8)\n"
        "    with _Recorder('a'):\n        wait(d, 4)"
    ),
    "in an arm of a runtime if": (
        "m = readout(get_readout_line(q), square(64, 0.05))\n"
        "    if m:\n        with _Recorder('a'):\n            wait(d, 4)\n"
        "    else:\n        wait(d, 8)"
    ),
    "in an arm the trace takes": (
        "if len(AMPS) > 1:\n        with _Recorder('a'):\n            wait(d, 4)"
    ),
}


@pytest.mark.parametrize("body", _WITH_BODIES.values(), ids=_WITH_BODIES)
def test_with_is_refused_before_its_expression_runs(body, built):
    with pytest.raises(CompilationError, match="try and with statements") as e:
        python_ir(_kernel(body), Q[0])
    assert e.value.code == "unsupported_construct"
    assert built == []


def test_with_in_an_arm_the_trace_does_not_take_is_still_not_an_error(built):
    untaken = _kernel(
        "if len(AMPS) > 5:\n        with _Recorder('a'):\n            wait(d, 4)\n    wait(d, 8)"
    )
    without = _kernel("wait(d, 8)")
    # The same program as one without the arm, and nothing in it ran.
    assert _kinds(untaken, Q[0]) == _kinds(without, Q[0])
    assert built == []


# ── Starred assignment ───────────────────────────────────────────────


def test_starred_assignment_from_the_friction_log():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        first, *rest = AMPS
        a, *middle, z = (8, 16, 24, 32)
        *init, last = [8]
        drive(d, square(a + len(middle) + last, first + sum(rest)))
        assert middle == [16, 24] and init == [] and z == 32

    (sq,) = [op for op in python_ir(k, Q[0]).ops if op.kind == "pulse.square"]
    assert sq.attrs["duration"] == 18
    assert round(sq.attrs["amplitude"], 9) == 0.6


def test_starred_assignment_of_lines_keeps_them_current():
    @pulse.kernel
    def k(qudits):
        d, *others = [get_drive_line(q) for q in qudits]
        drive(d, square(8, 0.1))
        for line in others:
            drive(line, square(8, 0.1))
            drive(line, square(8, 0.1))
        drive(d, square(8, 0.1))

    _compiles(k, Q[0:3])


def test_unpacking_iterables_known_while_tracing():
    @pulse.kernel
    def k(qudits):
        i, j = range(2)
        lengths, amps = zip((8, 0.1), (16, 0.2), strict=True)
        a, b = (get_drive_line(q) for q in qudits)
        drive(a, square(lengths[i], amps[i]))
        drive(b, square(lengths[j], amps[j]))

    squares = [op.attrs for op in python_ir(k, Q[:2]).ops if op.kind == "pulse.square"]
    assert [(s["duration"], s["amplitude"]) for s in squares] == [(8, 0.1), (16, 0.2)]
    _compiles(k, Q[:2])


def test_unpacking_an_iterator_checks_just_one_extra_value():
    @pulse.kernel
    def k(items):
        a, b = items

    items = iter(range(5))
    with pytest.raises(CompilationError, match="too many values to unpack"):
        python_ir(k, items)
    assert next(items) == 3
    with pytest.raises(CompilationError, match="expected 2, got 1"):
        python_ir(k, iter([1]))


def test_starred_assignment_errors():
    @pulse.kernel
    def short(q):
        _a, _b, *_rest = (1,)

    @pulse.kernel
    def line(q):
        d = get_drive_line(q)
        _a, *_rest = d

    with pytest.raises(CompilationError, match="expected at least 2, got 1"):
        python_ir(short, Q[0])
    with pytest.raises(CompilationError, match="cannot unpack a pulse drive_line value"):
        python_ir(line, Q[0])


def test_assigning_into_a_tuple_is_a_compilation_error():
    @pulse.kernel
    def k(q):
        xs = (1, 2)
        xs[0] = 3

    with pytest.raises(CompilationError, match=r"assignment failed: tuple\[0\]"):
        python_ir(k, Q[0])
