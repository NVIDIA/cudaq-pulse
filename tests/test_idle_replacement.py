# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idle replacement: the pass member, its rule, the option that carries it,
and what a compilation without it pays (nothing)."""

from __future__ import annotations

import dataclasses
import os
import re
import subprocess
import sys
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.compiler import DEFAULT_PASSES, CompileOptions

from tests._handles import Q
from tests._sources import source_file

_ROOT = str(Path(pulse.__file__).parent.parent)


@pulse.kernel
def echo(qudit, window):
    line = get_drive_line(qudit)
    lead = (window - 40) // 2
    wait(line, lead)
    drive(line, square(40, 0.1))
    wait(line, window - 40 - lead)


@pulse.kernel
def two_lines(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, square(40, 0.1))
    drive(db, square(400, 0.1))
    sync(da, db)
    drive(da, square(40, 0.1))


@pulse.kernel
def ramsey(q, amp: float, tau: float):
    d = get_drive_line(q)
    drive(d, square(40, amp))
    wait(d, tau)
    drive(d, square(40, amp))


def _rule(**settings):
    return pulse.IdleReplacement(echo, **({"threshold": 100 * pulse.ns} | settings))


# -- The method --------------------------------------------------------------


def test_replace_idle_takes_only_a_rule():
    with pytest.raises(pulse.InvalidTypeError, match=r"takes a pulse\.IdleReplacement, got "):
        pulse.compile(two_lines).replace_idle(echo)


def test_replace_idle_leaves_the_compiled_kernel_as_it_is():
    compiled = pulse.compile(two_lines)
    idled = compiled.replace_idle(_rule())
    assert idled is not compiled and isinstance(idled, type(compiled))
    assert compiled.lower(Q[0], Q[1]).idle_windows is None
    assert idled.lower(Q[0], Q[1]).idle_windows is not None
    with pytest.raises(pulse.InvalidValueError, match="replaced already"):
        idled.replace_idle(_rule())


def test_there_is_no_pass_member_or_keyword_for_it():
    assert "idle_replacement" not in {p.value for p in pulse.Pass}
    with pytest.raises(TypeError, match="unexpected keyword argument 'idle_replacement'"):
        pulse.compile(two_lines, **{"idle_replacement": _rule()})


# -- The rule -----------------------------------------------------------------


def test_a_rule_holds_what_it_was_given():
    data = Q[0:2]
    rule = pulse.IdleReplacement(
        echo, threshold=200, qudits=data, leading=True, trailing=True, align="end"
    )
    assert rule.fill is echo
    assert rule.threshold == 200 and type(rule.threshold) is int
    assert rule.qudits == (Q[0], Q[1])
    assert (rule.leading, rule.trailing, rule.align) == (True, True, "end")
    plain = _rule()
    assert plain.threshold == 100 * pulse.ns and isinstance(plain.threshold, pulse.Time)
    assert (plain.qudits, plain.leading, plain.trailing, plain.align) == (
        None,
        False,
        False,
        "center",
    )
    assert pulse.IdleReplacement(None, threshold=0).fill is None


def test_a_rule_is_immutable():
    rule = _rule()
    with pytest.raises(AttributeError, match="immutable"):
        rule.threshold = 5
    with pytest.raises(AttributeError, match="immutable"):
        del rule.fill


def test_rules_compare_by_kernel_and_settings():
    assert _rule() == _rule() and hash(_rule()) == hash(_rule())
    assert _rule() != _rule(threshold=200)
    assert _rule() != _rule(leading=True)
    assert _rule() != _rule(align="start")
    assert _rule() != _rule(qudits=[Q[0]])
    assert _rule() != pulse.IdleReplacement(None, threshold=100 * pulse.ns)
    # A time and a count of cycles are different thresholds on every clock.
    assert _rule(threshold=200) != _rule(threshold=200 * pulse.ns)
    assert _rule() != "rule"


def test_a_rule_prints_its_kernel_by_name_and_only_what_was_set():
    assert repr(_rule(threshold=200)) == f"IdleReplacement({__name__}.echo, threshold=200)"
    shown = repr(_rule(qudits=Q[0:2], trailing=True, align="start"))
    assert shown == (
        f"IdleReplacement({__name__}.echo, threshold={100 * pulse.ns!r}, qudits=(0, 1), "
        "trailing=True, align='start')"
    )


@pytest.mark.parametrize(
    ("threshold", "error", "text"),
    [
        (100.0, pulse.InvalidTypeError, "threshold is a float (100.0)"),
        (True, pulse.InvalidTypeError, "not True"),
        ("100", pulse.InvalidTypeError, "not '100'"),
        (-1, pulse.InvalidValueError, "threshold is -1; it cannot be negative"),
        (-1 * pulse.ns, pulse.InvalidValueError, "it cannot be negative"),
    ],
)
def test_a_threshold_is_cycles_or_a_time(threshold, error, text):
    with pytest.raises(error) as raised:
        pulse.IdleReplacement(echo, threshold=threshold)
    assert text in str(raised.value)


def test_a_float_threshold_shows_both_spellings():
    with pytest.raises(pulse.InvalidTypeError) as raised:
        pulse.IdleReplacement(echo, threshold=100.0)
    assert "    threshold=100\n    threshold=100 * pulse.ns" in str(raised.value)


def test_a_threshold_is_required_by_keyword():
    with pytest.raises(TypeError):
        pulse.IdleReplacement(echo)
    with pytest.raises(TypeError):
        pulse.IdleReplacement(echo, 200)


def test_a_fill_is_a_kernel_of_a_qudit_and_a_window():
    def plain(qudit, window):
        return None

    with pytest.raises(pulse.InvalidTypeError, match=r"fill is a @pulse\.kernel"):
        pulse.IdleReplacement(plain, threshold=200)

    @pulse.kernel
    def one(qudit):
        wait(get_drive_line(qudit), 10)

    @pulse.kernel
    def three(qudit, window, start):
        wait(get_drive_line(qudit), window)

    @pulse.kernel
    def with_float(qudit, window: float):
        wait(get_drive_line(qudit), window)

    @pulse.kernel
    def with_runtime_qudit(qudit: pulse.Qudit, window):
        wait(get_drive_line(qudit), window)

    for fill in (one, three, with_float, with_runtime_qudit):
        with pytest.raises(pulse.InvalidTypeError) as raised:
            pulse.IdleReplacement(fill, threshold=200)
        assert f"fill {fill.__name__}(" in str(raised.value)
        assert "does not take (qudit, window)" in str(raised.value)


def test_align_and_qudits_are_checked():
    with pytest.raises(
        pulse.InvalidValueError, match="unknown align 'centre'. Did you mean 'center'"
    ):
        _rule(align="centre")
    with pytest.raises(pulse.InvalidTypeError, match="qudits are qudit handles"):
        _rule(qudits=[0, 1])
    with pytest.raises(pulse.InvalidValueError, match="qudits is empty"):
        _rule(qudits=[])
    assert _rule(qudits=Q[3]).qudits == (Q[3],)


@pytest.mark.parametrize("name", ["leading", "trailing"])
@pytest.mark.parametrize("flag", ["no", 1, None])
def test_leading_and_trailing_are_true_or_false(name, flag):
    with pytest.raises(pulse.InvalidTypeError) as info:
        _rule(**{name: flag})
    assert str(info.value) == f"IdleReplacement(): {name} is True or False, not {flag!r}"
    assert getattr(_rule(**{name: True}), name) is True
    assert getattr(_rule(**{name: False}), name) is False


# -- The options of a kernel whose idle windows are replaced ------------------


def _options(compiled):
    return compiled._dispatch.options


def test_options_with_a_rule_are_apart_from_those_without():
    plain = CompileOptions.make()
    with_rule = _options(pulse.compile(two_lines).replace_idle(_rule()))
    assert type(plain) is CompileOptions
    assert with_rule != plain and with_rule.passes == plain.passes
    assert with_rule == _options(pulse.compile(two_lines).replace_idle(_rule()))
    assert with_rule != _options(pulse.compile(two_lines).replace_idle(_rule(threshold=7)))
    assert with_rule.without_rule() == plain and type(with_rule.without_rule()) is CompileOptions
    assert repr(with_rule) == f"{plain!r} + {_rule()!r}"


def test_a_copy_of_the_options_keeps_the_rule_and_the_unit_warnings():
    rule = _rule()
    options = _options(pulse.compile(two_lines, unit_warnings=True).replace_idle(rule))
    assert options.units is True and options.idle_replacement is rule
    assert options.without_rule().unit_warnings is True
    copy = dataclasses.replace(options, schedule="asap")
    assert copy.idle_replacement is rule and copy.units is True
    assert copy.schedule == "asap" and copy != options


# -- A compilation with a rule ------------------------------------------------


def _compiled(kernel, **settings):
    return pulse.compile(kernel).replace_idle(_rule(**settings))


def test_a_wait_as_long_as_a_float_is_refused_with_the_way_out():
    with pytest.raises(pulse.CompilationError) as raised:
        _compiled(ramsey).lower(Q[0], 0.1, 300.0)
    assert str(raised.value).startswith(
        "idle replacement: the length of a wait in ramsey() is computed from the float "
        "parameter 'tau', so its idle windows differ at every call; annotate tau as int to "
        "compile for each value, or compile without idle replacement"
    )
    assert raised.value.code == pulse.ErrorCode.SYMBOLIC_PARAMETER


def test_refusing_a_float_wait_leaves_the_kernel_as_it_was():
    before = ramsey.lower(Q[0], 0.1, 300.0)
    with pytest.raises(pulse.CompilationError):
        _compiled(ramsey).lower(Q[0], 0.1, 300.0)
    assert ramsey.runtime_parameters == ("amp", "tau")
    after = ramsey.lower(Q[0], 0.1, 500.0)
    assert after.generic.mlir() == before.generic.mlir()
    assert [e.duration_cycles for e in after.schedule] == [40, 500, 40]


def test_qudits_that_each_call_binds_are_not_supported_yet():
    @pulse.kernel
    def anywhere(q: pulse.Qudit):
        drive(get_drive_line(q), square(40, 0.1))

    with pytest.raises(pulse.UnsupportedError, match="does not support yet"):
        _compiled(anywhere).lower(Q[0])


# -- The report of idle windows (a rule without a fill) -----------------------


@pulse.kernel
def host(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, rb)
    readout(rb, square(600, 0.05))
    sync(da, db, rb)  # ends the window
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))


@pulse.kernel
def rounds(a, b, n: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        sync(da, db, rb)
        readout(rb, square(600, 0.05))
        sync(da, db, rb)
        drive(da, square(40, 0.1))


@pulse.kernel
def crossed(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, square(40, 0.1))
    drive(db, square(400, 0.1), tone=da.tone)  # a's tone plays: a is not idle
    wait(db, 300)
    drive(db, square(40, 0.1))
    sync(da, db)
    drive(da, square(40, 0.1))


@pulse.kernel
def own_readout(a):
    da = get_drive_line(a)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    readout(ra, square(300, 0.05))
    wait(ra, 500)
    sync(da, ra)
    drive(da, square(40, 0.1))


@pulse.kernel
def written_wait(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, square(40, 0.1))
    wait(da, 400)
    drive(db, square(440, 0.1))
    sync(da, db)
    drive(da, square(40, 0.1))


@pulse.kernel
def before_a_branch(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    m = readout(rb, square(600, 0.05))
    if m:
        drive(db, square(40, 0.1))
    sync(da, db)
    drive(da, square(40, 0.1))


@pulse.kernel
def into_a_branch(a, b):
    da = get_drive_line(a)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    m = readout(rb, square(600, 0.05))
    if m:
        drive(da, square(40, 0.1))
    wait(da, 400)
    drive(da, square(40, 0.1))


@pulse.kernel
def detuned(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, square(40, 0.1))
    shift_frequency(da.tone, 1.0e6)
    drive(db, square(600, 0.1))
    sync(da, db)
    drive(da, square(40, 0.1))


@pulse.kernel
def uneven(a, b, n: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(db, square(400, 0.1))
        sync(da, db)
        drive(da, square(40, 0.1))
        drive(db, square(440, 0.2))


def _windows(kernel, *args, schedule="asap", **settings):
    rule = pulse.IdleReplacement(None, **({"threshold": 100} | settings))
    program = pulse.compile(kernel, schedule=schedule).replace_idle(rule)
    return program.lower(*args).idle_windows


def _spans(windows):
    return [(w.qudit, w.start, w.end, w.rounds) for w in windows]


_OPEN = "not filled: the rule has no fill"


def test_a_gap_the_schedule_made_is_a_window():
    (window,) = _windows(host, Q[0], Q[1])
    line = Path(__file__).read_text().splitlines().index("    sync(da, db, rb)  # ends the window")
    assert window == pulse.compiler.IdleWindow(
        0, 40, 640, 1, f"sync() at line {line + 1} of host()", False, _OPEN
    )
    assert window.cycles == 600


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
def test_the_report_is_the_same_under_every_policy_that_keeps_the_times(schedule):
    assert _spans(_windows(host, Q[0], Q[1], schedule=schedule)) == [(0, 40, 640, 1)]


def test_the_windows_print_as_a_table():
    text = str(_windows(host, Q[0], Q[1]))
    head, row = text.splitlines()
    assert head.split() == ["qudit", "start", "end", "cycles", "rounds", "before", "result"]
    assert row.split()[:5] == ["0", "40", "640", "600", "1"]
    assert row.endswith(_OPEN)
    assert str(_windows(host, Q[0], Q[1], threshold=601)) == "no idle windows"


def test_a_rule_without_a_fill_leaves_the_program_as_it_is():
    rule = pulse.IdleReplacement(None, threshold=100)
    program = pulse.compile(host).replace_idle(rule).lower(Q[0], Q[1])
    plain = pulse.compile(host).lower(Q[0], Q[1])
    assert program.mlir() == plain.mlir()
    assert program._module.serialize() == plain._module.serialize()
    # The program carries the options it was compiled with: the rule is the
    # kernel's (replace_idle), not the program's.
    assert program.options == plain.options
    assert plain.idle_windows is None
    assert program.bind(()).idle_windows is program.idle_windows


@pytest.mark.parametrize(
    ("threshold", "count"),
    [(600, 1), (601, 0), (300 * pulse.ns, 1), (300.25 * pulse.ns, 0)],
)
def test_a_window_is_at_least_the_threshold(threshold, count):
    # The clock runs two cycles a nanosecond: the window lasts 600 cycles.
    assert len(_windows(host, Q[0], Q[1], threshold=threshold)) == count


def test_the_rule_can_name_its_qudits():
    assert _windows(host, Q[0], Q[1], qudits=[Q[1]]) == ()
    assert _spans(_windows(host, Q[0], Q[1], qudits=[Q[0]])) == [(0, 40, 640, 1)]


def test_a_qudit_whose_tone_plays_from_another_line_is_not_idle():
    # a's line is free from 40 to 780; its tone plays on b's line until 440.
    assert _spans(_windows(crossed, Q[0], Q[1])) == [(0, 440, 780, 1)]


@pytest.mark.parametrize(("schedule", "start", "end"), [("asap", 300, 800), ("alap", 300, 760)])
def test_a_qudit_is_not_idle_while_its_own_readout_runs(schedule, start, end):
    # Under alap the readout is written after the gap it runs in.
    settings = {"leading": True} if schedule == "alap" else {}
    windows = _windows(own_readout, Q[0], schedule=schedule, **settings)
    assert _spans(windows) == [(0, start, end, 1)]
    assert windows[0].result == _OPEN


@pulse.kernel
def own_probe(a, b):
    da, ra, db = get_drive_line(a), get_readout_line(a), get_drive_line(b)
    drive(da, square(40, 0.1))
    drive(db, square(800, 0.1))
    wait(ra, 200)
    p = probe(ra, square(300, 0.05))
    acquire(p, 0, square(300, 1.0))
    sync(da, ra, db)
    drive(da, square(40, 0.1))


def test_a_qudit_is_not_idle_while_its_own_probe_runs():
    # The probe runs on ra from 200 to 500; the qudit is idle around it.
    windows = _windows(own_probe, Q[0], Q[1], qudits=[Q[0]])
    assert _spans(windows) == [(0, 40, 200, 1), (0, 500, 800, 1)]
    assert windows[0].before == "probe()"
    program = pulse.compile(own_probe, schedule="asap").replace_idle(_rule(threshold=100))
    played = [
        (e.start, e.end)
        for e in program.lower(Q[0], Q[1]).schedule
        if e.kind == "drive" and e.duration_cycles == 40
    ]
    assert played == [(0, 40), (100, 140), (630, 670), (800, 840)]


@pulse.kernel
def only_a_probe(a):
    da, ra = get_drive_line(a), get_readout_line(a)
    drive(da, square(40, 0.1))
    sync(da, ra)
    p = probe(ra, square(300, 0.05))
    acquire(p, 0, square(300, 1.0))
    sync(da, ra)
    drive(da, square(40, 0.1))


def test_a_gap_a_probe_takes_whole_is_no_window():
    program = _compiled(only_a_probe).lower(Q[0])
    assert program.idle_windows == ()
    assert program.schedule == pulse.compile(only_a_probe).lower(Q[0]).schedule


def test_a_written_wait_is_an_operation_and_no_window():
    assert _windows(written_wait, Q[0], Q[1]) == ()


def test_idle_before_the_first_operation_and_after_the_last_is_left_alone_unless_asked():
    (first,) = _windows(host, Q[0], Q[1], schedule="alap", threshold=30)[:1]
    assert _spans([first]) == [(0, 40, 640, 1)]  # nothing leads under alap here
    (lead,) = _windows(before_a_branch, Q[0], Q[1], schedule="alap")
    assert (lead.start, lead.end) == (0, 600)
    assert lead.result == ("left alone: before the qudit's first operation (leading=True fills it)")
    (asked,) = _windows(before_a_branch, Q[0], Q[1], schedule="alap", leading=True)
    assert asked.result == _OPEN
    tail = _windows(uneven, Q[0], Q[1], 1)[-1]
    assert (tail.start, tail.end, tail.before) == (440, 840, None)
    assert tail.result == "left alone: after the qudit's last operation (trailing=True fills it)"
    assert _windows(uneven, Q[0], Q[1], 1, trailing=True)[-1].result == _OPEN


def test_the_gap_before_a_branch_is_a_window_and_one_that_ends_in_an_arm_is_not():
    (window,) = _windows(before_a_branch, Q[0], Q[1])
    assert (window.start, window.end, window.result) == (40, 640, _OPEN)
    (window,) = _windows(into_a_branch, Q[0], Q[1])
    assert (window.start, window.end) == (40, 600)
    assert window.result == "left alone: in or next to an arm of a branch"


@pulse.kernel
def out_of_a_branch(a, b):
    """a's idle starts in an arm of a branch."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    m = readout(rb, square(200, 0.05))
    if m:
        drive(da, square(40, 0.1))
    drive(db, square(600, 0.1))
    sync(da, db)
    drive(da, square(40, 0.1))


def test_a_gap_that_starts_in_an_arm_of_a_branch_is_left_alone():
    # The idle that ends where the branch on a begins, and the one after
    # its arm.
    assert [w.result for w in _windows(out_of_a_branch, Q[0], Q[1])] == [
        "left alone: in or next to an arm of a branch",
        "left alone: in or next to an arm of a branch",
    ]


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
def test_a_fill_that_only_drives_leaves_a_window_that_ends_where_a_branch_begins_alone(schedule):
    # The program is the one without the rule. (Placed as late as
    # possible, a's first pulse is too, and its idle is before it.)
    program = _filled(into_a_branch, Q[0], Q[1], schedule=schedule)
    plain = pulse.compile(into_a_branch, schedule=schedule).lower(Q[0], Q[1])
    (window,) = program.idle_windows
    assert (window.start, window.end) == (40, 600)
    assert window.result == "left alone: in or next to an arm of a branch"
    assert program.export_to_controller() == plain.export_to_controller()


@pulse.kernel
def lanes_and_rounds(a, b, c, d, e, f, g, n: int):
    # many()'s lane-bound windows in each round, beside f's uneven rounds.
    lines = [get_drive_line(q) for q in (a, b, c, d)]
    de = get_drive_line(e)
    re = get_readout_line(e)
    df = get_drive_line(f)
    dg = get_drive_line(g)
    for _ in range(n):
        drive(df, square(40, 0.1))
        drive(dg, square(400, 0.1))
        sync(df, dg)
        for k, line in enumerate(lines):
            drive(line, square(40 + 20 * k, 0.1))
        drive(de, square(40, 0.1))
        drive(df, square(40, 0.1))
        drive(dg, square(440, 0.2))
        sync(*lines, de, re, df, dg)
        readout(re, square(600, 0.05))
        sync(*lines, de, re, df, dg)


@pytest.mark.parametrize("schedule", ["rcp", "alap_rcp"])
def test_windows_left_alone_for_lanes_keep_the_reasons_of_the_others(schedule):
    # A window the lane fallback never had to try (it was not to be filled
    # anyway) says why, as it would without the fallback, not UNTRIED.
    from cudaq_pulse._idle_windows import LANES, UNTRIED

    program = _filled(lanes_and_rounds, *Q[0:7], 6, fill=pair, schedule=schedule)
    results = [w.result for w in program.idle_windows]
    assert LANES in results
    assert UNTRIED not in results


def test_a_window_after_the_kernel_changes_the_tones_frequency_is_left_alone():
    (window,) = _windows(detuned, Q[0], Q[1])
    assert (window.start, window.end) == (40, 600)
    assert window.result == "left alone: the kernel changed the frequency of the qudit's tone"


@pytest.mark.parametrize("n", [3, 9, 1000])
def test_a_window_in_a_loop_counts_its_rounds(n):
    # Unrolled (3) and rolled (9, 1000): one window, as many rounds.
    (window,) = _windows(rounds, Q[0], Q[1], n)
    assert (window.start, window.end, window.rounds, window.result) == (40, 640, n, _OPEN)


def test_a_window_whose_rounds_differ_only_in_length_is_given_at_its_shortest():
    # The first round idles 360 cycles, the others 760: a fill fits 360.
    window = _windows(uneven, Q[0], Q[1], 50)[0]
    assert (window.start, window.end, window.rounds, window.result) == (40, 400, 50, _OPEN)


def test_windows_whose_rounds_differ_otherwise_are_listed_by_kind_of_round():
    # Under asap a's drive of a round follows its drive of the round before
    # at once in the second round and after the readout in the others.
    windows = _windows(memory, Q[0], Q[1], 20)
    assert [(w.qudit, w.start, w.end, w.rounds, w.result) for w in windows if w.qudit == 0][:1] == [
        (0, 80, 640, 18, "left alone: its rounds differ")
    ]


def test_an_error_of_the_program_is_the_one_it_raises_without_the_rule():
    # The schedule's errors print where the operation is; the operations of
    # a compilation with a rule carry numbers there.
    @pulse.kernel(max_duration_cycles=500)
    def budgeted(a):
        da = get_drive_line(a)
        drive(da, square(400, 0.1))
        wait(da, 200)

    with pytest.raises(RuntimeError) as plain:
        pulse.compile(budgeted).lower(Q[0])
    with pytest.raises(RuntimeError) as ruled:
        pulse.compile(budgeted).replace_idle(pulse.IdleReplacement(None, threshold=100)).lower(Q[0])
    assert "max_duration_cycles=500" in str(plain.value)
    assert str(ruled.value) == str(plain.value)
    assert type(ruled.value) is type(plain.value) is pulse.TimingError
    # Each is made of the schedule's own error, which neither shows.
    assert type(ruled.value.__context__) is type(plain.value.__context__) is RuntimeError
    assert ruled.value.__suppress_context__ and plain.value.__suppress_context__


# -- Fills --------------------------------------------------------------------


@pulse.kernel
def pi(qudit, window):
    line = get_drive_line(qudit)
    drive(line, gaussian(40, 0.2, 10))


@pulse.kernel
def whole(qudit, window):
    line = get_drive_line(qudit)
    drive(line, gaussian(window, 0.01, window / 4))


@pulse.kernel
def pair(qudit, window):
    line = get_drive_line(qudit)
    quarter = (window - 80) // 4
    wait(line, quarter)
    drive(line, gaussian(40, 0.2, 10))
    wait(line, 2 * quarter)
    drive(line, gaussian(40, 0.2, 10))
    wait(line, window - 80 - 3 * quarter)


@pulse.kernel
def train(qudit, window):
    line = get_drive_line(qudit)
    for _ in range(12):
        wait(line, 5)
        drive(line, gaussian(40, 0.2, 10))
        wait(line, 5)


@pulse.kernel
def many(a, b, c, d, e):
    lines = [get_drive_line(q) for q in (a, b, c, d)]
    de = get_drive_line(e)
    re = get_readout_line(e)
    for n, line in enumerate(lines):
        drive(line, square(40 + 20 * n, 0.1))
    drive(de, square(40, 0.1))
    sync(*lines, de, re)
    readout(re, square(600, 0.05))
    sync(*lines, de, re)
    for line in lines:
        drive(line, square(40, 0.1))


@pulse.kernel
def middle_tone(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, square(40, 0.1))
    wait(db, 200)
    drive(db, square(100, 0.1), tone=da.tone)  # a's tone plays 200..300 of a's gap
    wait(db, 300)
    sync(da, db)
    drive(da, square(40, 0.1))


@pulse.kernel
def into_a_loop(a, b, n: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, square(40, 0.1))
    drive(db, square(600, 0.1))
    for _ in range(n):
        sync(da, db)
        drive(da, square(40, 0.1))
        drive(db, square(100, 0.1))


@pulse.kernel
def waits_in_a_row(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    wait(da, 50)
    wait(da, 50)
    drive(da, square(40, 0.1))
    drive(db, square(600, 0.1))
    sync(da, db)
    drive(da, square(40, 0.1))


_POLICIES = ["asap", "alap", "rcp", "alap_rcp"]


def _filled(kernel, *args, fill=pi, schedule="asap", passes=None, **settings):
    rule = pulse.IdleReplacement(fill, **({"threshold": 100} | settings))
    return pulse.compile(kernel, schedule=schedule, passes=passes).replace_idle(rule).lower(*args)


def _events(program):
    return [(e.kind, e.line, e.start, e.end) for e in program.schedule]


def _kept(kernel, *args, schedule="asap", **settings):
    """The program with its windows filled, after checking that it is the
    program without the rule with something written into it."""
    filled = _filled(kernel, *args, schedule=schedule, **settings)
    plain = pulse.compile(kernel, schedule=schedule).lower(*args)
    host = _events(plain)
    assert [event for event in _events(filled) if event in host] == host
    assert filled.duration == plain.duration
    return filled


@pytest.mark.parametrize("schedule", _POLICIES)
def test_a_fill_is_written_into_its_window_and_nothing_else_moves(schedule):
    program = _kept(host, Q[0], Q[1], schedule=schedule)
    assert _events(program) == [
        ("drive", 0, 0, 40),
        ("drive", 1, 0, 40),
        ("readout", 2, 40, 640),
        ("wait", 0, 40, 320),
        ("drive", 0, 320, 360),
        ("wait", 0, 360, 640),
        ("drive", 0, 640, 680),
        ("drive", 1, 640, 680),
    ]
    (window,) = program.idle_windows
    assert (window.qudit, window.start, window.end, window.filled) == (0, 40, 640, True)
    assert window.result == "filled by pi()"


@pytest.mark.parametrize(
    ("align", "written"),
    [
        ("start", [("drive", 0, 40, 80), ("wait", 0, 80, 640)]),
        ("center", [("wait", 0, 40, 320), ("drive", 0, 320, 360), ("wait", 0, 360, 640)]),
        ("end", [("wait", 0, 40, 600), ("drive", 0, 600, 640)]),
    ],
)
@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_fill_shorter_than_its_window_is_placed_as_align_says(schedule, align, written):
    program = _kept(host, Q[0], Q[1], schedule=schedule, align=align)
    assert _events(program)[3:-2] == written


def test_a_fill_as_long_as_its_window_needs_no_wait():
    program = _kept(host, Q[0], Q[1], fill=whole)
    assert _events(program)[3:-2] == [("drive", 0, 40, 640)]


def test_a_fills_pulse_is_not_fused_with_the_kernels_pulse_next_to_it():
    # Square pulses of one amplitude, back to back: the passes would make
    # one pulse of the kernel's two and the fill's between them.
    @pulse.kernel
    def flat(qudit, window):
        drive(get_drive_line(qudit), square(window, 0.1))

    program = _kept(host, Q[0], Q[1], fill=flat)
    assert _events(program)[3:-2] == [("drive", 0, 40, 640)]


def test_a_fill_longer_than_its_window_is_an_error_that_names_both():
    @pulse.kernel
    def long(qudit, window):
        drive(get_drive_line(qudit), gaussian(700, 0.01, 100))

    with pytest.raises(pulse.CompilationError) as raised:
        _filled(host, Q[0], Q[1], fill=long)
    assert str(raised.value).startswith(
        "idle replacement: fill long() takes 700 cycles, 100 more than its window of 600 "
        "cycles on qudit 0; shorten the fill, or raise threshold= so that this window is "
        "left alone"
    )
    assert raised.value.code == pulse.ErrorCode.INVALID_DURATION


def _fill_that(body):
    """A fill whose statements after its line and tone are *body*."""
    scope = {"pulse": pulse, "Q": Q}
    source = (
        "@pulse.kernel\n"
        "def odd(qudit, window):\n"
        "    line = get_drive_line(qudit)\n"
        "    tone = line.tone\n" + "".join(f"    {line}\n" for line in body)
    )
    exec(source, scope)  # noqa: S102
    return scope["odd"]


@pytest.mark.parametrize(
    ("body", "what"),
    [
        (
            ["readout(get_readout_line(qudit), square(100, 0.05))"],
            "fetches a readout line the kernel does not hold (fetch the qudit's readout line "
            "in the kernel, before the window)",
        ),
        (["shift_frequency(tone, 1.0e6)"], "uses shift_frequency"),
        (["set_phase(tone, 0.5)"], "uses set_phase"),
        (
            ["shift_phase(tone, 0.5)", "drive(line, square(40, 0.1))"],
            "leaves its tone's phase shifted by 0.5 rad (its shifts must add up to zero)",
        ),
    ],
)
def test_a_fill_drives_and_waits_on_its_own_line_and_nothing_else(body, what):
    with pytest.raises(pulse.CompilationError) as raised:
        _filled(host, Q[0], Q[1], fill=_fill_that(body))
    assert str(raised.value).startswith(f"idle replacement: fill odd() {what}; in this version")
    assert raised.value.code == pulse.ErrorCode.UNSUPPORTED_CONSTRUCT


def test_a_fill_may_shift_its_tones_phase_by_constants_that_add_up_to_zero():
    fill = _fill_that(
        ["shift_phase(tone, 0.5)", "drive(line, gaussian(40, 0.2, 10))", "shift_phase(tone, -0.5)"]
    )
    program = _kept(host, Q[0], Q[1], fill=fill)
    assert ("drive", 0, 320, 360) in _events(program)


def test_a_fill_with_a_schedule_of_its_own_is_refused():
    @pulse.kernel(schedule="asap")
    def blocked(qudit, window):
        drive(get_drive_line(qudit), gaussian(40, 0.2, 10))

    with pytest.raises(pulse.CompilationError, match="has a schedule= of its own"):
        _filled(host, Q[0], Q[1], fill=blocked)


@pytest.mark.parametrize("schedule", _POLICIES)
def test_the_whole_gap_is_written_around_a_pulse_at_the_qudits_tone(schedule):
    # a idles 40..200 and 300..600; b's line plays a's tone in between.
    program = _kept(middle_tone, Q[0], Q[1], schedule=schedule, threshold=60, leading=True)
    spans = [(w.start, w.end, w.result) for w in program.idle_windows]
    written = [e for e in _events(program) if e[1] == 0 and e[0] == "wait"]
    if schedule in ("asap", "rcp"):
        assert spans == [(40, 200, "filled by pi()"), (300, 600, "filled by pi()")]
        assert written == [
            ("wait", 0, 40, 100),
            ("wait", 0, 140, 200),
            ("wait", 0, 200, 300),  # while the tone plays
            ("wait", 0, 300, 430),
            ("wait", 0, 470, 600),
        ]
    else:
        assert spans == [(0, 160, "filled by pi()"), (300, 600, "filled by pi()")]


def test_a_wait_is_written_while_the_qudits_own_readout_runs():
    program = _kept(own_readout, Q[0], schedule="alap", leading=True)
    assert [e for e in _events(program) if e[1] == 0][:4] == [
        ("wait", 0, 0, 300),
        ("wait", 0, 300, 510),
        ("drive", 0, 510, 550),
        ("wait", 0, 550, 760),
    ]


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_the_windows_of_several_qudits_that_end_at_one_sync_are_all_filled(schedule):
    program = _kept(many, Q[0], Q[1], Q[2], Q[3], Q[4], fill=pair, schedule=schedule)
    assert [(w.qudit, w.start, w.end, w.filled) for w in program.idle_windows] == [
        (qudit, 100, 700, True) for qudit in range(4)
    ]
    drives = [e for e in _events(program) if e[0] == "drive" and 100 <= e[2] < 700]
    assert drives == [("drive", line, at, at + 40) for line in range(4) for at in (230, 530)]


@pytest.mark.parametrize("schedule", ["rcp", "alap_rcp"])
def test_fills_that_fit_the_drive_lanes_are_made_under_the_rcp_policies(schedule):
    # Under rcp and alap_rcp a fill's pulses take drive lanes like any
    # pulse. The four windows' fills drive four lines at once, as the
    # kernel does at its start, within the four drive lanes; each drive
    # takes the lane freed last of those free when it is ready, so no fill
    # moves an operation of the kernel and every window is filled.
    # (test_windows_left_alone_for_lanes_keep_the_reasons_of_the_others
    # leaves windows alone for the lanes.)
    program = _filled(many, Q[0], Q[1], Q[2], Q[3], Q[4], fill=pair, schedule=schedule)
    plain = pulse.compile(many, schedule=schedule).lower(Q[0], Q[1], Q[2], Q[3], Q[4])
    assert [(w.qudit, w.start, w.end, w.result) for w in program.idle_windows] == [
        (qudit, 100, 700, "filled by pair()") for qudit in range(4)
    ]
    assert program.duration == plain.duration
    host = _events(plain)
    assert [event for event in _events(program) if event in host] == host
    drives = [(start, end) for kind, _, start, end in _events(program) if kind == "drive"]
    assert max(sum(1 for a, b in drives if a <= at < b) for at, _ in drives) == 4
    program = _filled(
        many, Q[0], Q[1], Q[2], Q[3], Q[4], fill=pair, schedule=schedule, qudits=[Q[0], Q[1]]
    )
    assert [w.qudit for w in program.idle_windows] == [0, 1]


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("n", [3, 9, 1000])
def test_a_window_in_a_loop_is_filled_in_every_round_and_the_loop_stays_rolled(schedule, n):
    program = _filled(rounds, Q[0], Q[1], n, schedule=schedule)
    (window,) = program.idle_windows
    assert (window.start, window.end, window.rounds, window.filled) == (40, 640, n, True)
    plain = pulse.compile(rounds, schedule=schedule).lower(Q[0], Q[1], n)
    assert program.duration == plain.duration
    if n > 8:
        # Rolled: as many ops for a thousand rounds as for nine.
        assert program.metrics.op_count == _filled(rounds, Q[0], Q[1], 9).metrics.op_count
    else:
        fills = [e for e in _events(program) if e[0] == "drive" and e[3] - e[2] == 40 and e[1] == 0]
        assert len(fills) == 3 * n


@pulse.kernel
def memory(a, b, n: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        sync(da, db, rb)
        readout(rb, square(600, 0.05))  # a idles until its drive of the next round


@pulse.kernel
def memory_then_gate(a, b, n: int, last: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        sync(da, db, rb)
        readout(rb, square(600, 0.05))
    drive(da, square(last, 0.1))


@pulse.kernel
def tone_first(a, b, n: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(n):
        drive(db, square(100, 0.1), tone=da.tone)
        drive(da, square(40, 0.1))
        sync(da, db, rb)
        readout(rb, square(600, 0.05))


@pytest.mark.parametrize("n", [3, 9, 1000])
def test_a_window_across_the_end_of_a_loop_iteration_is_filled_in_every_round(n):
    # Under alap a's drive of each round waits for the round before: a
    # idles from its drive to its drive of the next round, and after the
    # last round as long again, to the program's end.
    program = _filled(memory, Q[0], Q[1], n, schedule="alap")
    (window,) = program.idle_windows
    assert (window.start, window.end, window.rounds, window.filled) == (40, 600, n, True)
    assert window.before.startswith("drive() at line ")
    plain = pulse.compile(memory, schedule="alap").lower(Q[0], Q[1], n)
    assert program.duration == plain.duration
    if n == 3:
        host = _events(plain)
        written = [event for event in _events(program) if event not in host]
        assert written == [
            (kind, 0, 600 * k + a, 600 * k + b)
            for k in range(3)
            for kind, a, b in (("wait", 40, 300), ("drive", 300, 340), ("wait", 340, 600))
        ] + [("wait", 0, 1800, 1840)]
    else:
        assert (
            program.metrics.op_count
            == _filled(memory, Q[0], Q[1], 9, schedule="alap").metrics.op_count
        )


def test_a_window_to_the_programs_end_is_written_after_the_kernels_last_statement():
    # a's last operation is inside the loop; b plays on after it.
    @pulse.kernel
    def tail(a, b, n: int):
        da = get_drive_line(a)
        db = get_drive_line(b)
        for _ in range(n):
            drive(da, square(40, 0.1))
            drive(db, square(400, 0.2))

    program = _kept(tail, Q[0], Q[1], 20, trailing=True)
    (window,) = program.idle_windows
    assert (window.start, window.end, window.before, window.filled) == (800, 8000, None, True)


def test_a_loops_window_needs_as_much_room_after_the_last_round():
    program = _kept(memory_then_gate, Q[0], Q[1], 20, 40, schedule="alap")
    assert [(w.start, w.end, w.rounds, w.filled) for w in program.idle_windows] == [
        (40, 600, 20, True)
    ]
    # A longer gate after the loop starts sooner: the last round has less room.
    program = _kept(memory_then_gate, Q[0], Q[1], 20, 200, schedule="alap")
    window = program.idle_windows[0]
    assert (window.rounds, window.filled) == (19, False)
    assert window.result == "left alone: there is less room for it after the loop's last round"


def test_a_loops_window_with_the_tone_playing_at_the_start_of_the_next_round_is_left_alone():
    program = _kept(tone_first, Q[0], Q[1], 20, schedule="alap", threshold=60)
    assert {w.result for w in program.idle_windows if not w.filled} >= {
        "left alone: its tone plays or changes at the start of the next round"
    }


@pulse.kernel
def barrier_of_pairs(a, b, c):
    la = get_drive_line(a)
    lb = get_drive_line(b)
    lc = get_drive_line(c)
    drive(la, square(40, 0.1))
    drive(lb, square(300, 0.1))
    for one, other in ((la, lb), (lb, lc), (lb, lc), (la, lb)):
        sync(one, other)
    drive(lb, square(60, 0.1))
    drive(la, square(40, 0.1), tone=lc.tone)
    drive(la, square(40, 0.1))


def test_a_gap_is_cut_where_a_sync_of_its_line_meets():
    # a idles from 40 to the barrier at 300; c, with no operation of its
    # own, from the start to the barrier, then its tone plays on a's line.
    program = _kept(barrier_of_pairs, Q[0], Q[1], Q[2], leading=True)
    assert [(w.qudit, w.start, w.end, w.filled) for w in program.idle_windows] == [
        (0, 40, 300, True),
        (2, 0, 300, True),
    ]
    assert [e for e in _events(program) if e[1] == 2] == [
        ("wait", 2, 0, 130),
        ("drive", 2, 130, 170),
        ("wait", 2, 170, 300),
        ("wait", 2, 300, 380),  # the rest of c's gap, to the program's end
    ]


def _surface_code_cycle():
    """The kernel of examples/transmon/transmon_surface17_surface_code_cycle.py
    and its qudits."""
    import contextlib
    import importlib.util
    import io

    spec = importlib.util.spec_from_file_location(
        "surface_code_cycle_example",
        source_file("examples/transmon/transmon_surface17_surface_code_cycle.py"),
    )
    example = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(example)
    return example.surface_code_cycle, example.qs.qudits[: example.qudit_count]


@pulse.kernel
def calibrated_echo(qudit, window):
    line = get_drive_line(qudit)
    drive(line, line.get_calibration(pulse.gates.X))


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_the_gaps_of_the_surface_code_cycle_are_written_through_its_barriers(schedule):
    # The example's barriers are chains of syncs of two lines. A sync is no
    # time of its own, so a gap runs from one operation of its line to the
    # next and is written whole: a part before a sync left unwritten would
    # let what is written slide, under alap, towards the operation after.
    kernel, qudits = _surface_code_cycle()
    rule = pulse.IdleReplacement(calibrated_echo, threshold=50 * pulse.ns)
    program = pulse.compile(kernel, schedule=schedule).replace_idle(rule).lower(qudits)
    plain = pulse.compile(kernel, schedule=schedule).lower(qudits)
    host = _events(plain)
    assert [event for event in _events(program) if event in host] == host
    assert program.duration == plain.duration
    windows = program.idle_windows
    assert (len(windows), sum(w.filled for w in windows)) == (88, 46)
    assert {w.cycles for w in windows if w.filled} == {196}


@pulse.kernel(schedule="asap")
def layer(lines):
    for line in lines:
        drive(line, square(40, 0.1))


@pulse.kernel(schedule="alap")
def measured(drive_line, readout_line):
    sync(drive_line, readout_line)
    result = readout(readout_line, square(800, 0.05))
    if result:
        drive(drive_line, square(40, 0.3))
    return result


@pulse.kernel
def cycle(qudits, n: int):
    ancilla = get_drive_line(qudits[0])
    readout_line = get_readout_line(qudits[0])
    lines = [get_drive_line(q) for q in qudits[1:]]
    for _ in range(n):
        layer(lines)
        for line in lines:
            drive(ancilla, square(200, 0.05), tone=line.tone)
        layer(lines)
        measured(ancilla, readout_line)


@pytest.mark.parametrize("flatten", [False, True])
@pytest.mark.parametrize("n", [2, 50])
def test_the_data_qudits_of_a_stabilizer_cycle_are_filled_between_its_layers(flatten, n):
    # The layers are kernels with a schedule of their own; each data qudit
    # idles from the pulse at its tone to the next layer, 40 cycles longer
    # in the rounds after the first. The fill takes the shortest and is
    # written after the pulse at the tone, around the calls of the layers.
    rule = pulse.IdleReplacement(pair, threshold=100)
    register = Q[0:4]
    compiled = pulse.compile(cycle, flatten_schedules=flatten).replace_idle(rule)
    program = compiled.lower(register, n)
    plain = pulse.compile(cycle, flatten_schedules=flatten).lower(register, n)
    assert program.duration == plain.duration
    filled = [(w.qudit, w.cycles, w.rounds) for w in program.idle_windows if w.filled]
    assert filled == [
        (1, 1160, n),
        (2, 1000 if flatten else 960, n),
        (3, 800 if flatten else 760, n),
    ]
    if n == 2:
        host = _events(plain)
        assert [event for event in _events(program) if event in host] == host


def test_a_fill_may_hold_a_loop():
    program = _kept(host, Q[0], Q[1], fill=train)
    pulses = [e for e in _events(program) if e[1] == 0 and e[0] == "drive" and 40 <= e[2] < 640]
    assert pulses == [("drive", 0, 45 + 50 * k, 85 + 50 * k) for k in range(12)]


def test_a_gap_that_ends_inside_a_loop_is_written_after_the_operation_before_it():
    program = _kept(into_a_loop, Q[0], Q[1], 20)
    first = program.idle_windows[0]
    assert (first.start, first.end, first.rounds, first.filled) == (40, 600, 1, True)
    assert _events(program)[:5] == [
        ("drive", 0, 0, 40),
        ("wait", 0, 40, 300),
        ("drive", 0, 300, 340),
        ("wait", 0, 340, 600),
        ("drive", 1, 0, 600),
    ]


def test_a_window_before_waits_the_passes_merge_is_written_before_the_first():
    passes = (*DEFAULT_PASSES, pulse.Pass.MERGE_WAITS)
    program = _filled(waits_in_a_row, Q[0], Q[1], schedule="alap", passes=passes, leading=True)
    assert _events(program)[:4] == [
        ("wait", 0, 0, 210),
        ("drive", 0, 210, 250),
        ("wait", 0, 250, 460),
        ("wait", 0, 460, 560),
    ]


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(
    keep=[
        "memory-args8-settings8-alap",
        "tone_first-args11-settings11-alap",
        "uneven-args12-settings12-alap",
        "memory_then_gate-args10-settings10-alap",
    ]
)
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize(
    ("kernel", "args", "settings"),
    [
        (host, (Q[0], Q[1]), {}),
        (crossed, (Q[0], Q[1]), {"leading": True, "trailing": True}),
        (own_readout, (Q[0],), {"leading": True}),
        (before_a_branch, (Q[0], Q[1]), {"leading": True}),
        (middle_tone, (Q[0], Q[1]), {"threshold": 60, "leading": True}),
        (many, (Q[0], Q[1], Q[2], Q[3], Q[4]), {}),
        (rounds, (Q[0], Q[1], 200), {}),
        (into_a_loop, (Q[0], Q[1], 20), {"trailing": True}),
        (memory, (Q[0], Q[1], 20), {"trailing": True}),
        (memory_then_gate, (Q[0], Q[1], 20, 40), {"trailing": True}),
        (memory_then_gate, (Q[0], Q[1], 6, 200), {}),
        (tone_first, (Q[0], Q[1], 20), {"threshold": 60, "leading": True, "trailing": True}),
        (uneven, (Q[0], Q[1], 6), {"leading": True, "trailing": True}),
    ],
)
def test_waits_as_long_as_the_windows_change_no_schedule(
    monkeypatch, schedule, kernel, args, settings
):
    # Each window written as one wait: what finding the windows must get right.
    import cudaq_pulse._idle as idle

    monkeypatch.setattr(idle, "_PADS", True)
    program = _kept(kernel, *args, schedule=schedule, **settings)
    assert all(not w.filled or w.result == "filled by a wait" for w in program.idle_windows)


def test_a_program_with_filled_windows_pickles_as_the_program_it_is():
    import pickle

    program = _filled(host, Q[0], Q[1])
    again = pickle.loads(pickle.dumps(program))
    assert _events(again) == _events(program)
    assert again.idle_windows == program.idle_windows
    # The program carries the options it was compiled with, not the rule.
    assert (
        again.options
        == program.options
        == pulse.compile(host, schedule="asap").lower(Q[0], Q[1]).options
    )


def test_a_program_filled_by_a_kernel_defined_in_a_function_pickles():
    import pickle

    @pulse.kernel
    def local(qudit, window):
        drive(get_drive_line(qudit), gaussian(40, 0.2, 10))

    program = _filled(host, Q[0], Q[1], fill=local)
    again = pickle.loads(pickle.dumps(program))
    assert again.idle_windows[0].result == "filled by local()"


def test_a_rule_pickles_with_its_fill():
    import pickle

    rule = pulse.IdleReplacement(pi, threshold=100, align="end")
    again = pickle.loads(pickle.dumps(rule))
    assert again == rule and again.fill is pi


_PULSE = {"cycles": 40}


@pulse.kernel
def from_a_global(qudit, window):
    drive(get_drive_line(qudit), gaussian(_PULSE["cycles"], 0.2, 10))


def test_a_change_of_what_the_fill_reads_compiles_the_program_again(monkeypatch):
    compiled = pulse.compile(host, schedule="asap").replace_idle(
        pulse.IdleReplacement(from_a_global, threshold=100)
    )
    assert ("drive", 0, 320, 360) in _events(compiled.lower(Q[0], Q[1]))
    monkeypatch.setitem(_PULSE, "cycles", 80)
    assert ("drive", 0, 300, 380) in _events(compiled.lower(Q[0], Q[1]))


def test_a_float_argument_of_the_kernel_stays_an_argument_of_the_filled_program():
    @pulse.kernel
    def scaled(a, b, amp: float):
        da = get_drive_line(a)
        db = get_drive_line(b)
        drive(da, square(40, amp))
        drive(db, square(600, 0.1))
        sync(da, db)
        drive(da, square(40, amp))

    compiled = pulse.compile(scaled, schedule="asap").replace_idle(
        pulse.IdleReplacement(pi, threshold=100)
    )
    one, other = compiled.lower(Q[0], Q[1], 0.1), compiled.lower(Q[0], Q[1], 0.2)
    assert one.generic is other.generic
    assert one.generic.parameters == ("amp",)
    assert ("drive", 0, 300, 340) in _events(other)
    assert other.idle_windows[0].filled


def test_a_kernel_that_traces_differently_each_time_is_refused():
    import random

    @pulse.kernel
    def dice(a, b):
        da = get_drive_line(a)
        db = get_drive_line(b)
        drive(da, square(40, 0.1 * random.random()))
        drive(db, square(600, 0.1))
        sync(da, db)
        drive(da, square(40, 0.1))

    with pytest.raises(pulse.UnsupportedError, match="replacing its idle windows traces it twice"):
        _filled(dice, Q[0], Q[1])


# -- What a review of the first version found --------------------------------


def _executions(program):
    """Every execution of every timed op, loops in full: (kind, line, tone,
    start, end), and the lines as (role, qudit)."""
    lines, tree = program._module.site_tree()
    found = []

    def walk(nodes, iterations):
        for node in nodes:
            if node[0] == "for":
                for k in range(node[1]):
                    walk(node[2], (*iterations, k))
            elif node[0] == "if":
                walk(node[1], iterations)
                walk(node[2], iterations)
            elif node[0] not in ("sync", "answer"):
                _, _, line, tone, start, length, shifts, _ = node
                at = start + sum(k * shift for k, shift in zip(iterations, shifts, strict=True))
                found.append((node[0], line, tone, at, at + length))

    walk(tree, ())
    return [(str(role), int(qudit)) for role, qudit in lines], found


def _pulses_on_a_busy_qudit(plain, filled):
    """The pulses *filled* has and *plain* has not that play while their
    qudit's own readout runs or its tone plays from another line."""
    lines, before = _executions(plain)
    _, after = _executions(filled)
    readout_of = {qudit: i for i, (role, qudit) in enumerate(lines) if role == "readout"}
    host = set(before)
    wrong = []
    for kind, line, _, start, end in after:
        if kind != "drive" or (kind, line, line, start, end) in host:
            continue
        qudit = lines[line][1]
        for other, on, tone, a, b in after:
            own_readout = other == "readout" and on == readout_of.get(qudit)
            own_tone = other in ("drive", "readout") and tone == line and on != line
            if (own_readout or own_tone) and start < b and a < end:
                wrong.append((start, end, other, a, b))
    return wrong


@pulse.kernel
def read_every_round(a, b, n: int):
    da = get_drive_line(a)
    ra = get_readout_line(a)
    db = get_drive_line(b)
    drive(da, square(40, 0.1))
    sync(da, ra, db)
    for _ in range(n):
        readout(ra, square(100, 0.05))
        wait(ra, 400)
        drive(db, square(500, 0.1))
    sync(da, ra, db)
    drive(da, square(40, 0.1))


@pulse.kernel
def readouts_behind(a, b, n: int):
    da = get_drive_line(a)
    ra = get_readout_line(a)
    db = get_drive_line(b)
    wait(ra, 2000)
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(db, square(600, 0.1))
        sync(da, db)
        drive(da, square(40, 0.1))
        readout(ra, square(300, 0.05))


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_gap_through_a_loop_is_filled_between_the_qudits_readouts_of_every_round(schedule):
    # a's line is free from its first drive to its last, and a is read out
    # in each of the eight rounds in between: every readout is laid over
    # the gap, not only those of the two rounds a loop is read by.
    program = _filled(read_every_round, Q[0], Q[1], 8, fill=pair, schedule=schedule)
    plain = pulse.compile(read_every_round, schedule=schedule).lower(Q[0], Q[1], 8)
    assert program.duration == plain.duration
    assert [(w.start, w.end, w.filled) for w in program.idle_windows] == [
        (140 + 500 * k, 540 + 500 * k, True) for k in range(8)
    ]
    assert _pulses_on_a_busy_qudit(plain, program) == []


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_gap_through_a_loop_of_too_many_readouts_to_list_is_left_alone(schedule):
    program = _filled(read_every_round, Q[0], Q[1], 1000, fill=pair, schedule=schedule)
    plain = pulse.compile(read_every_round, schedule=schedule).lower(Q[0], Q[1], 1000)
    assert program.mlir() == plain.mlir()
    (window,) = program.idle_windows
    assert (window.start, window.end, window.filled) == (499640, 500040, False)
    assert window.result == (
        "left alone: a loop reads the qudit out, plays a coupling line that reaches it, or "
        "plays its tone in every round meanwhile"
    )


@pulse.kernel
def synced_every_round(a, b, n: int):
    da = get_drive_line(a)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    for _ in range(n):
        sync(da, rb)
        readout(rb, square(400, 0.05))
        sync(da, rb)
    drive(da, square(40, 0.1))


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("n", [1, 2, 4, 30])
def test_a_window_bounded_by_syncs_in_a_loop_is_filled_in_every_round(schedule, n):
    # a's line has no op in the loop, only syncs with b's readout line:
    # each round's stretch between them is a window of every round, as
    # between ops, and the loop stays rolled.
    program = _filled(synced_every_round, Q[0], Q[1], n, fill=pair, schedule=schedule)
    plain = pulse.compile(synced_every_round, schedule=schedule).lower(Q[0], Q[1], n)
    assert all(w.filled for w in program.idle_windows)
    assert sum(w.rounds for w in program.idle_windows) == n
    assert program.duration == plain.duration
    lines, before = _executions(plain)
    _, after = _executions(program)
    host = set(before)
    assert [e for e in after if e in host] == before
    written = [e for e in after if e not in host]
    assert all(lines[line] == ("drive", 0) for _, line, *_ in written)
    fills = sorted(e for e in written if e[0] == "drive")
    readouts = sorted(
        (start, end) for kind, line, _, start, end in before if lines[line] == ("readout", 1)
    )
    assert len(readouts) == n
    rounds = [
        [(f[3] - start, f[4] - start) for f in fills if start <= f[3] and f[4] <= end]
        for start, end in readouts
    ]
    assert len(fills) == 2 * n
    # Every round, rolled or not, as the single round of an unrolled loop.
    one = _filled(synced_every_round, Q[0], Q[1], 1, fill=pair, schedule=schedule)
    _, once = _executions(one)
    first = min(e[3] for e in once if lines[e[1]] == ("readout", 1))
    alone = sorted((e[3] - first, e[4] - first) for e in once if e[0] == "drive" and e[3] >= first)
    alone = [span for span in alone if span[1] <= 400]
    assert len(alone) == 2
    assert rounds == [alone] * n
    if n == 30:
        # Rolled: as many ops for thirty rounds as for four.
        four = _filled(synced_every_round, Q[0], Q[1], 4, fill=pair, schedule=schedule)
        assert program.metrics.op_count == four.metrics.op_count


def _kept_in_place(plain, program):
    """The executions *program* adds to *plain*'s, which keeps its own in
    order and its length; all of them on the drive line of qudit 0."""
    assert program.duration == plain.duration
    lines, before = _executions(plain)
    _, after = _executions(program)
    host = set(before)
    assert [e for e in after if e in host] == before
    written = [e for e in after if e not in host]
    assert all(lines[line] == ("drive", 0) for _, line, *_ in written)
    return lines, before, sorted(e for e in written if e[0] == "drive")


@pulse.kernel
def synced_to_the_end(a, b, n: int):
    da = get_drive_line(a)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    for _ in range(n):
        sync(da, rb)
        readout(rb, square(400, 0.05))
        sync(da, rb)


@pytest.mark.parametrize("n", [1, 4, 30])
def test_windows_bounded_by_syncs_after_the_qudits_last_operation_are_trailing(n):
    program = _filled(synced_to_the_end, Q[0], Q[1], n, fill=pair)
    assert program.idle_windows
    assert {w.result for w in program.idle_windows} == {
        "left alone: after the qudit's last operation (trailing=True fills it)"
    }
    program = _filled(synced_to_the_end, Q[0], Q[1], n, fill=pair, trailing=True)
    assert all(w.filled for w in program.idle_windows)
    plain = pulse.compile(synced_to_the_end).lower(Q[0], Q[1], n)
    _kept_in_place(plain, program)


@pulse.kernel
def synced_with_a_gap_between_rounds(a, b, n: int):
    da = get_drive_line(a)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    for _ in range(n):
        sync(da, rb)
        readout(rb, square(400, 0.05))
        sync(da, rb)
        readout(rb, square(200, 0.05))
    sync(da, rb)
    drive(da, square(40, 0.1))


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("n", [2, 4, 30])
def test_a_window_from_a_sync_into_the_next_round_is_filled_and_once_after_the_loop(schedule, n):
    # From the second sync of a round to the first of the next, a idles
    # through b's short readout: across the end of an iteration, written
    # at the end of the body and once more after the loop, before the sync
    # that ends it there.
    program = _filled(synced_with_a_gap_between_rounds, Q[0], Q[1], n, fill=pair, schedule=schedule)
    plain = pulse.compile(synced_with_a_gap_between_rounds, schedule=schedule).lower(Q[0], Q[1], n)
    lines, before, fills = _kept_in_place(plain, program)
    windows = [(w.cycles, w.rounds, w.filled) for w in program.idle_windows]
    if schedule == "alap_rcp":
        from cudaq_pulse._idle_windows import LANES

        assert all(w.filled or w.result == LANES for w in program.idle_windows)
    else:
        assert windows == [(400, n, True), (200, n, True)]
        readouts = [(a, b) for kind, line, _, a, b in before if lines[line] == ("readout", 1)]
        assert len(readouts) == 2 * n
        for start, end in readouts:
            assert len([f for f in fills if start <= f[3] and f[4] <= end]) == 2


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_window_from_a_sync_into_the_next_round_without_room_after_the_loop_says_so(schedule):
    @pulse.kernel
    def no_room(a, b, n: int):
        da = get_drive_line(a)
        rb = get_readout_line(b)
        drive(da, square(40, 0.1))
        for _ in range(n):
            sync(da, rb)
            readout(rb, square(400, 0.05))
            sync(da, rb)
            readout(rb, square(200, 0.05))
        drive(da, square(40, 0.1))

    program = _filled(no_room, Q[0], Q[1], 4, fill=pair, schedule=schedule)
    plain = pulse.compile(no_room, schedule=schedule).lower(Q[0], Q[1], 4)
    _kept_in_place(plain, program)
    results = {(w.cycles, w.rounds): w.result for w in program.idle_windows}
    assert results[(400, 4)] == "filled by pair()"
    assert results[(200, 3)] == "left alone: there is less room for it after the loop's last round"


@pulse.kernel
def a_loop_then_synced_rounds(a, b, n: int):
    da = get_drive_line(a)
    rb = get_readout_line(b)
    for _ in range(n):
        readout(rb, square(400, 0.05))
    drive(da, square(40, 0.1))
    for _ in range(n):
        sync(da, rb)
        readout(rb, square(300, 0.05))
        sync(da, rb)
    drive(da, square(40, 0.1))


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("n", [3, 30])
def test_syncs_in_a_loop_after_another_loop_of_their_lines_keep_the_program(schedule, n):
    program = _filled(a_loop_then_synced_rounds, Q[0], Q[1], n, fill=pair, schedule=schedule)
    plain = pulse.compile(a_loop_then_synced_rounds, schedule=schedule).lower(Q[0], Q[1], n)
    _kept_in_place(plain, program)
    assert any(w.filled and w.rounds == n for w in program.idle_windows)


@pulse.kernel
def read_out_beside_synced_rounds(a, b, n: int):
    da = get_drive_line(a)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    wait(ra, 1000)
    readout(ra, square(400, 0.05))  # during the third and fourth rounds
    for _ in range(n):
        sync(da, rb)
        readout(rb, square(400, 0.05))
        sync(da, rb)
    drive(da, square(40, 0.1))


@pulse.kernel
def read_out_before_trailing_rounds(a, b, n: int):
    da = get_drive_line(a)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    wait(ra, 150)
    readout(ra, square(80, 0.05))  # during the first round
    for _ in range(n):
        sync(da, rb)
        readout(rb, square(100, 0.05))
        sync(da, rb)
        readout(rb, square(100, 0.05))


@pulse.kernel
def read_out_then_synced_rounds(a, b, n: int):
    da = get_drive_line(a)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    readout(ra, square(400, 0.05))
    sync(da, ra)  # the readout ends before the loop
    wait(da, 100)
    for _ in range(n):
        sync(da, rb)
        readout(rb, square(400, 0.05))
        sync(da, rb)
    drive(da, square(40, 0.1))


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("n", [4, 30])
def test_a_readout_of_the_qudit_before_a_loop_of_syncs_leaves_its_rounds_filled(schedule, n):
    program = _filled(read_out_then_synced_rounds, Q[0], Q[1], n, fill=pair, schedule=schedule)
    plain = pulse.compile(read_out_then_synced_rounds, schedule=schedule).lower(Q[0], Q[1], n)
    _kept_in_place(plain, program)
    assert [(w.cycles, w.rounds, w.filled) for w in program.idle_windows if w.rounds == n] == [
        (400, n, True)
    ]


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("kernel", [read_out_beside_synced_rounds, read_out_before_trailing_rounds])
def test_syncs_in_a_loop_while_the_qudit_is_read_out_outside_it_cut_no_window(schedule, kernel):
    # A window of every round there would be laid over the readout in its
    # first round only, and one before the readout is not after the qudit's
    # last operation in every round: the windows are left alone.
    program = _filled(kernel, Q[0], Q[1], 4, fill=pi, schedule=schedule, threshold=60)
    plain = pulse.compile(kernel, schedule=schedule).lower(Q[0], Q[1], 4)
    assert program.mlir() == plain.mlir()
    assert program.idle_windows
    assert not any(w.filled for w in program.idle_windows)


@pulse.kernel
def own_op_after_the_window(a, b, n: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, square(40, 0.1))
    for _ in range(n):
        sync(da, db)
        drive(db, square(1000, 0.1))  # a idles here in every round
        sync(da, db)
        drive(da, square(4, 0.1))  # and plays after it


@pulse.kernel
def one(qudit, window):
    drive(get_drive_line(qudit), gaussian(40, 0.2, 10))


@pytest.mark.pairwise
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("align", ["center", "start"])
@pytest.mark.parametrize("n", [1, 2, 3, 12])
def test_the_windows_report_the_fills_the_program_plays(schedule, align, n):
    # a's line has an op of its own in the loop, after the window: the
    # syncs before it cut no gap, and each window says what the program
    # does there, in every round.
    program = _filled(
        own_op_after_the_window, Q[0], Q[1], n, fill=one, schedule=schedule, align=align
    )
    plain = pulse.compile(own_op_after_the_window, schedule=schedule).lower(Q[0], Q[1], n)
    _, before = _executions(plain)
    lines, after = _executions(program)
    host = set(before)
    fills = [e for e in after if e not in host and e[0] == "drive" and lines[e[1]] == ("drive", 0)]
    reported = sum(w.rounds for w in program.idle_windows if w.qudit == 0 and w.filled)
    assert len(fills) == reported
    # The window between the two syncs is filled in every round.
    assert reported == n


@pulse.kernel
def own_op_at_the_round_end(a, b, n: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    for _ in range(n):
        sync(da, db)
        drive(da, square(4, 0.1))  # asap: at the round's start; alap: after a idles
        drive(db, square(1004, 0.1))
    sync(da, db)
    drive(da, square(4, 0.1))


@pytest.mark.pairwise
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("leading", [False, True])
@pytest.mark.parametrize("n", [2, 3, 12])
def test_a_window_before_the_qudits_op_in_every_round_is_filled_in_every_round(
    schedule, leading, n
):
    # Under alap the qudit's op of a round comes after its window: the
    # window is in the loop's body in every round, the first one too, so it
    # is not the qudit's leading window and is filled as under asap.
    kernel = own_op_at_the_round_end
    program = _filled(kernel, Q[0], Q[1], n, fill=one, schedule=schedule, leading=leading)
    plain = pulse.compile(kernel, schedule=schedule).lower(Q[0], Q[1], n)
    _, _, fills = _kept_in_place(plain, program)
    reported = sum(w.rounds for w in program.idle_windows if w.qudit == 0 and w.filled)
    assert len(fills) == reported == n


@pulse.kernel
def nothing(qudit, window):
    pass


@pulse.kernel
def only_waits(qudit, window):
    wait(get_drive_line(qudit), window)


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("fill", [nothing, only_waits])
def test_a_window_a_fill_plays_no_pulse_in_is_left_alone_and_says_so(schedule, fill):
    program = _filled(rounds, Q[0], Q[1], 3, fill=fill, schedule=schedule)
    plain = pulse.compile(rounds, schedule=schedule).lower(Q[0], Q[1], 3)
    assert program.mlir() == plain.mlir()
    (window,) = program.idle_windows
    assert not window.filled
    assert window.result == (
        f"left alone: {fill.__name__}() plays no pulse in a window of {window.cycles} cycles"
    )


@pulse.kernel
def pulses_every_400(qudit, window):
    line = get_drive_line(qudit)
    for _ in range(window // 400):
        drive(line, gaussian(40, 0.2, 10))


def test_a_fill_whose_pulses_are_in_a_loop_of_no_rounds_plays_no_pulse():
    # In the 600-cycle window the fill's loop runs once; in a 260-cycle one
    # it runs none.
    program = _filled(rounds, Q[0], Q[1], 3, fill=pulses_every_400)
    assert program.idle_windows
    assert all(w.filled for w in program.idle_windows)

    @pulse.kernel
    def short_rounds(a, b, n: int):
        da = get_drive_line(a)
        db = get_drive_line(b)
        for _ in range(n):
            drive(da, square(40, 0.1))
            drive(db, square(300, 0.1))
            sync(da, db)

    program = _filled(short_rounds, Q[0], Q[1], 3, fill=pulses_every_400)
    plain = pulse.compile(short_rounds, schedule="asap").lower(Q[0], Q[1], 3)
    assert program.mlir() == plain.mlir()
    assert {w.result for w in program.idle_windows} == {
        "left alone: pulses_every_400() plays no pulse in a window of 260 cycles"
    }


@pulse.kernel
def first_op_after_a_loop(a, b, n: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    for _ in range(n):
        sync(da, db)
        drive(db, square(1004, 0.1))
        sync(da, db)
    drive(da, square(4, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize("leading", [False, True])
def test_a_loop_the_qudit_sits_out_before_its_first_operation_is_leading(schedule, leading):
    # The qudit has no op of its own in the loop: its windows there come
    # before its first operation in every round, so leading= decides.
    kernel = first_op_after_a_loop
    program = _filled(kernel, Q[0], Q[1], 4, fill=one, schedule=schedule, leading=leading)
    plain = pulse.compile(kernel, schedule=schedule).lower(Q[0], Q[1], 4)
    _, _, fills = _kept_in_place(plain, program)
    loop = [w for w in program.idle_windows if w.cycles >= 1000]
    assert [(w.rounds, w.filled) for w in loop] == [(4, leading)]
    assert len(fills) == (4 if leading else 0)
    if not leading:
        assert loop[0].result == (
            "left alone: before the qudit's first operation (leading=True fills it)"
        )


def test_a_fill_that_runs_other_than_its_windows_report_is_an_internal_error(monkeypatch):
    # The check behind the test above: each written fill runs as many
    # times as the windows it fills report, whatever the kernel.
    from cudaq_pulse._errors import InternalError
    from cudaq_pulse._idle_windows import Plan

    add = Plan.add

    def under(self, where, site, qudit, items, scope, runs=0):
        return add(self, where, site, qudit, items, scope, runs and runs + 1)

    monkeypatch.setattr(Plan, "add", under)
    with pytest.raises(InternalError, match="runs 1 times where the windows it fills report 2"):
        _filled(rounds, Q[0], Q[1], 1)


@pulse.kernel
def synced_inner_rounds(a, b, c):
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    for _ in range(2):
        sync(da, db, dc)
        for _ in range(2):
            drive(dc, square(40, 0.1))
            drive(db, square(1000, 0.1))
            sync(da, db, dc)


def test_a_fill_between_inner_rounds_runs_after_the_inner_loop_in_every_outer_round():
    # The fill is written at the end of the inner body: it runs between
    # the inner rounds and after the inner loop's last round, in the outer
    # loop's first round (before the sync that starts the second) as after
    # its last. The window reports all four.
    kernel = synced_inner_rounds
    program = _kept(kernel, Q[0], Q[1], Q[2], fill=one, leading=True, trailing=True, align="start")
    host = _events(pulse.compile(kernel, schedule="asap").lower(Q[0], Q[1], Q[2]))
    line = next(e.line for e in program.schedule if e.qudit == 2)
    written = [e for e in _events(program) if e not in host and e[0] == "drive"]
    assert written == [("drive", line, at, at + 40) for at in (40, 1040, 2040, 3040)]
    # One window for the four: the stretches after the inner loop's last
    # round are its rounds, not windows of their own.
    windows = [w for w in program.idle_windows if w.qudit == 2]
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows] == [(40, 1000, 4, True)]


@pulse.kernel
def six_outer_rounds(a, b, c):
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    for _ in range(6):
        sync(da, db, dc)
        for _ in range(5):
            drive(dc, square(40, 0.1))
            drive(db, square(1000, 0.1))
            sync(da, db, dc)


@pytest.mark.parametrize("schedule", ["alap", "alap_rcp"])
def test_a_window_refused_for_its_last_round_is_not_laid_out(schedule, monkeypatch):
    # Under these policies the window between the inner rounds is left
    # alone for what follows the loop's last round. That is decided from
    # the gaps alone: the window is not laid out to find its points, in a
    # loop inside a loop as in one that is in no other.
    from cudaq_pulse import _idle_windows

    laid_out = []
    tiles = _idle_windows._tiles

    def counted(gap, fills, log):
        if gap.wraps():
            laid_out.append((gap.qudit, gap.start, gap.end))
        return tiles(gap, fills, log)

    monkeypatch.setattr(_idle_windows, "_tiles", counted)
    program = _filled(six_outer_rounds, Q[0], Q[1], Q[2], fill=one, schedule=schedule)
    assert sum(w.rounds for w in program.idle_windows if w.filled) == 6
    assert laid_out == []


_NO_STATEMENT = "left alone: the program has no statement to write it before or after"
_TRAILING = "left alone: after the qudit's last operation (trailing=True fills it)"


@pulse.kernel
def last_round_with_no_point(a, b, c):
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    for _ in range(2):
        sync(ra, dc)
        readout(ra, square(200, 0.05))
        drive(dc, square(100, 0.1))
        drive(dc, square(40, 0.1))
    drive(db, square(460, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
def test_a_window_after_an_unwritten_last_round_holds_its_pulse(schedule):
    # The window between the rounds has no statement to be written at, so
    # nothing is written in the last round's cycles after the loop either:
    # they are a window of their own, left alone as the one between the
    # rounds, which counts its two rounds only. A wait holds what is
    # written into the rest of that stretch where it is planned.
    kernel = last_round_with_no_point
    program = _kept(
        kernel,
        Q[0],
        Q[1],
        Q[2],
        fill=one,
        schedule=schedule,
        threshold=60,
        align="end",
        leading=True,
        trailing=True,
    )
    host = _events(pulse.compile(kernel, schedule=schedule).lower(Q[0], Q[1], Q[2]))
    pulses = [e for e in _events(program) if e not in host and e[0] == "drive"]
    windows = [w for w in program.idle_windows if w.qudit == 2]
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows] == [
        (140, 200, 1, False),
        (340, 400, 1, False),
        (400, 460, 1, True),
    ]
    assert windows[0].result == windows[1].result
    assert [(start, end) for _, _, start, end in pulses] == [(420, 460)]
    assert ("wait", pulses[0][1], 340, 400) in _events(program)


def test_a_fill_after_an_unwritten_last_round_plays_earlier_when_holding_it_fails(monkeypatch):
    # The program is compiled as planned first, then with the wait that
    # holds the fill in its window. When that one fails (here as under
    # the drive lanes, where the held pulse can take the lane of another
    # fill), the first is kept: the fill plays from where the line is
    # free and its window is listed there; the cycles nothing is written
    # in are then the ones after it, left alone.
    from cudaq_pulse._idle import _LaneGapError

    left = _failing(monkeypatch, [None, _LaneGapError()])
    kernel = last_round_with_no_point
    program = _kept(
        kernel, Q[0], Q[1], Q[2], fill=one, threshold=60, align="end", leading=True, trailing=True
    )
    assert left == []
    host = _events(pulse.compile(kernel, schedule="asap").lower(Q[0], Q[1], Q[2]))
    written = [e for e in _events(program) if e not in host]
    windows = [w for w in program.idle_windows if w.qudit == 2]
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows] == [
        (140, 200, 1, False),
        (340, 400, 1, True),
        (400, 460, 1, False),
    ]
    assert windows[2].result == windows[0].result
    assert windows[2].before is None
    assert [(kind, start, end) for kind, _, start, end in written] == [
        ("wait", 340, 360),
        ("drive", 360, 400),
    ]


def test_only_what_is_filled_before_the_lines_next_sync_plays_earlier(monkeypatch):
    # Without the wait, what is written up to the line's next sync
    # starts 60 cycles earlier than planned; the sync holds what is
    # written after it. Only the first window is listed earlier.
    from cudaq_pulse._idle import _LaneGapError

    left = _failing(monkeypatch, [None, _LaneGapError()])
    kernel = last_round_with_no_point_then_a_sync
    program = _kept(
        kernel, Q[0], Q[1], Q[2], fill=one, threshold=60, align="start", leading=True, trailing=True
    )
    assert left == []
    host = _events(pulse.compile(kernel, schedule="asap").lower(Q[0], Q[1], Q[2]))
    pulses = [e for e in _events(program) if e not in host and e[0] == "drive"]
    windows = [w for w in program.idle_windows if w.qudit == 2]
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows] == [
        (140, 200, 1, False),
        (340, 940, 1, True),
        (940, 1000, 1, False),
        (1000, 1400, 1, True),
    ]
    assert windows[2].before == windows[1].before
    assert [(start, end) for _, _, start, end in pulses] == [(340, 380), (1000, 1040)]


def test_what_plays_earlier_starts_at_the_sync_inside_the_unwritten_cycles(monkeypatch):
    # The line is free from its sync at 3800, inside the unwritten
    # cycles: without the wait the fill plays from there. The cycles
    # before the sync are left alone, as are those the fill leaves
    # before the program's end.
    from cudaq_pulse._idle import _LaneGapError

    left = _failing(monkeypatch, [None, _LaneGapError()])
    kernel = last_round_with_no_point_across_a_sync
    program = _kept(
        kernel, Q[1], Q[2], fill=one, threshold=60, align="start", leading=True, trailing=True
    )
    assert left == []
    windows = [w for w in program.idle_windows if w.qudit == 2]
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows[-3:]] == [
        (2618, 3800, 1, False),
        (3800, 3900, 1, True),
        (3900, 4900, 1, False),
    ]


@pulse.kernel
def last_round_with_no_point_then_a_fill_and_a_readout(a, b, c):
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rc = get_readout_line(c)
    for _ in range(2):
        sync(ra, dc)
        readout(ra, square(200, 0.05))
        drive(dc, square(100, 0.1))
        drive(dc, square(40, 0.1))
    drive(db, square(600, 0.1))
    sync(rc, db)
    readout(rc, square(40, 0.05))
    wait(rc, 40)
    sync(dc, rc)
    drive(dc, square(40, 0.1))


@pulse.kernel
def last_round_with_no_point_shortly_after_a_sync(b, c):
    db = get_drive_line(b)
    dc = get_drive_line(c)
    for _ in range(2):
        sync(dc, db)
        for _ in range(2):
            drive(dc, square(18, 0.1))
            drive(db, square(200, 0.1))
            sync(db, dc)
            drive(db, square(30, 0.1))
    drive(db, square(100, 0.1))


@pytest.mark.parametrize(
    ("kernel", "args", "held", "earlier"),
    [
        # The fill ends at the qudit's readout, 80 cycles before the
        # line's next sync: the cycles it leaves are not all idle.
        (
            last_round_with_no_point_then_a_fill_and_a_readout,
            (Q[0], Q[1], Q[2]),
            [(340, 400, False), (400, 600, True)],
            [(340, 540, True)],
        ),
        # The line is free 30 cycles before the fill's window: what the
        # fill leaves is shorter than the threshold.
        (
            last_round_with_no_point_shortly_after_a_sync,
            (Q[1], Q[2]),
            [(678, 890, False), (920, 1020, True)],
            [(678, 890, False), (890, 990, True)],
        ),
    ],
)
def test_the_cycles_a_fill_that_plays_earlier_leaves_are_a_window_only_when_idle_and_long(
    kernel, args, held, earlier, monkeypatch
):
    settings = {"fill": one, "threshold": 60, "align": "start", "leading": True, "trailing": True}
    program = _kept(kernel, *args, **settings)
    last = [(w.start, w.end, w.filled) for w in program.idle_windows if w.qudit == 2]
    assert last[-len(held) :] == held
    before = len(last) - len(held)
    from cudaq_pulse._idle import _LaneGapError

    left = _failing(monkeypatch, [None, _LaneGapError()])
    program = _kept(kernel, *args, **settings)
    assert left == []
    last = [(w.start, w.end, w.filled) for w in program.idle_windows if w.qudit == 2]
    assert last[-len(earlier) :] == earlier
    assert len(last) == before + len(earlier)


@pytest.mark.parametrize(
    ("tail", "held", "calls"),
    [
        # The window after the unwritten cycles is filled: its wait is
        # written once, for the second compilation.
        (460, True, 1),
        # What follows the unwritten cycles is too short to fill: there
        # is no wait to write, and nothing asks for one.
        (430, False, 0),
    ],
)
def test_the_holding_waits_are_asked_for_once_and_only_by_a_plan_that_has_one(
    tail, held, calls, monkeypatch
):
    from cudaq_pulse._idle_windows import Plan

    asked = []
    hold = Plan.hold

    def counted(self):
        asked.append(hold(self))
        return asked[-1]

    monkeypatch.setattr(Plan, "hold", counted)
    program = _filled(
        last_round_with_no_point_then,
        Q[0],
        Q[1],
        Q[2],
        tail,
        fill=one,
        threshold=60,
        align="end",
        leading=True,
        trailing=True,
    )
    assert asked == [True] * calls
    assert any(w.filled for w in program.idle_windows if w.qudit == 2) is held


@pulse.kernel
def pulses_under_500(qudit, window):
    line = get_drive_line(qudit)
    for _ in range((1000 - window) // 500):
        drive(line, gaussian(40, 0.2, 10))


def test_a_window_left_alone_before_the_lines_next_sync_needs_no_holding_wait(monkeypatch):
    # The fill plays no pulse in the window before the line's sync at
    # 1000 and one in the window after it, which the sync holds: there
    # is no wait to write, and the program is compiled as planned.
    from cudaq_pulse._idle_windows import Plan

    asked = []
    hold = Plan.hold

    def counted(self):
        asked.append(hold(self))
        return asked[-1]

    monkeypatch.setattr(Plan, "hold", counted)
    kernel = last_round_with_no_point_then_a_sync
    settings = {"fill": pulses_under_500, "threshold": 60, "align": "start"}
    program = _kept(kernel, Q[0], Q[1], Q[2], leading=True, trailing=True, **settings)
    assert not any(asked)
    windows = [w for w in program.idle_windows if w.qudit == 2]
    assert [(w.start, w.end, w.filled) for w in windows[2:]] == [
        (400, 1000, False),
        (1000, 1400, True),
    ]
    line = next(e.line for e in program.schedule if e.qudit == 2 and e.kind == "drive")
    assert ("wait", line, 340, 400) not in _events(program)


@pulse.kernel
def last_round_with_no_point_then_a_readout_between_two_fills(a, b, c):
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rc = get_readout_line(c)
    for _ in range(2):
        sync(ra, dc)
        readout(ra, square(200, 0.05))
        drive(dc, square(100, 0.1))
        drive(dc, square(40, 0.1))
    drive(db, square(500, 0.1))
    sync(rc, db)
    readout(rc, square(40, 0.05))
    wait(rc, 160)
    sync(dc, rc)
    drive(dc, square(40, 0.1))


def test_the_cycles_left_are_those_after_the_last_window_that_plays_earlier(monkeypatch):
    # Two windows are filled before the line's next sync, at 700, one on
    # each side of the qudit's readout. Without the wait both play 60
    # cycles earlier; the cycles nothing is written in are those after
    # the second, up to the sync.
    from cudaq_pulse._idle import _LaneGapError

    kernel = last_round_with_no_point_then_a_readout_between_two_fills
    settings = {"fill": one, "threshold": 60, "align": "end", "leading": True, "trailing": True}
    program = _kept(kernel, Q[0], Q[1], Q[2], **settings)
    windows = [(w.start, w.end, w.filled) for w in program.idle_windows if w.qudit == 2]
    assert windows == [(140, 200, False), (340, 400, False), (400, 500, True), (540, 700, True)]
    left = _failing(monkeypatch, [None, _LaneGapError()])
    program = _kept(kernel, Q[0], Q[1], Q[2], **settings)
    assert left == []
    windows = [(w.start, w.end, w.filled) for w in program.idle_windows if w.qudit == 2]
    assert windows == [(140, 200, False), (340, 440, True), (480, 640, True), (640, 700, False)]
    host = _events(pulse.compile(kernel, schedule="asap").lower(Q[0], Q[1], Q[2]))
    line = next(e.line for e in program.schedule if e.qudit == 2)
    pulses = [e for e in _events(program) if e not in host and e[:2] == ("drive", line)]
    assert [(start, end) for _, _, start, end in pulses] == [(400, 440), (600, 640)]


@pytest.mark.parametrize(
    ("more", "early", "rows"),
    [
        # The line is free from the gap's start: the window plays from
        # there, and the qudit idles from its end to the gap's end.
        ([], 200, [(0, 158, True), (158, 358, False)]),
        # The qudit is read out again in the round's cycles: only the
        # cycles after that readout are a window.
        ([(160, 200, "readout")], 200, [(0, 158, True), (200, 358, False)]),
        # The line is free from a sync 40 cycles before the window: what
        # the window leaves is shorter than the threshold.
        (
            [(160, 160, "sync")],
            40,
            [(0, 60, False), (100, 160, False), (160, 318, True)],
        ),
    ],
)
def test_the_cycles_a_window_that_plays_earlier_leaves_are_listed_where_the_qudit_idles(
    more, early, rows
):
    # The gap after a loop's unwritten last round, whose 200 cycles hold
    # the round's readout; the window filled in the rest of it, listed
    # for a program compiled without its holding wait, and for the one
    # with it.
    from cudaq_pulse._idle_windows import Gap, IdleWindow, listed

    inner = [(None, 60, 100, "readout"), *[(None, a, b, what) for a, b, what in more]]
    gap = Gap(2, None, None, 0, 358, inner, False, False, False)
    planned = IdleWindow(2, 200, 358, 1, None, True, "filled by one()")
    noted = (0, gap, 200, True, False, 50, [], early, [0], None)
    slid = listed([planned], [noted], True)
    assert [(w.start, w.end, w.filled) for w in slid] == rows
    assert all(w.result == _NO_STATEMENT for w in slid if not w.filled)
    held = listed([planned], [noted])
    assert [(w.start, w.end) for w in held if w.filled] == [(200, 358)]
    assert all(w.end <= 200 for w in held if not w.filled)


@pulse.kernel
def last_round_with_no_point_then(a, b, c, tail: int):
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    for _ in range(2):
        sync(ra, dc)
        readout(ra, square(200, 0.05))
        drive(dc, square(100, 0.1))
        drive(dc, square(40, 0.1))
    drive(db, square(tail, 0.1))


@pytest.mark.parametrize(
    ("tail", "trailing", "rows"),
    [
        # Nothing follows the last round's cycles: one more round of the
        # window between the rounds.
        (400, True, []),
        # One cycle follows them: a window of its own, one cycle longer
        # than the one between the rounds.
        (401, True, [(340, 401, _NO_STATEMENT)]),
        # What follows is shorter than the threshold: one window.
        (430, True, [(340, 430, _NO_STATEMENT)]),
        # What follows is left alone for where it lies: one window, which
        # says that.
        (460, False, [(340, 460, _TRAILING)]),
    ],
)
def test_the_stretch_after_an_unwritten_last_round_is_one_window_or_one_more_round(
    tail, trailing, rows
):
    kernel = last_round_with_no_point_then
    args = (Q[0], Q[1], Q[2], tail)
    program = _filled(
        kernel, *args, fill=one, threshold=60, align="end", leading=True, trailing=trailing
    )
    plain = pulse.compile(kernel, schedule="asap").lower(*args)
    assert [e for e in _events(program) if e[0] != "wait"] == _events(plain)
    windows = [w for w in program.idle_windows if w.qudit == 2]
    rounds = 1 if rows else 2
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows[:1]] == [
        (140, 200, rounds, False)
    ]
    assert [(w.start, w.end, w.result) for w in windows[1:]] == rows
    assert all(w.result.startswith("left alone: ") for w in windows)


@pulse.kernel
def last_round_with_no_point_then_a_sync(a, b, c):
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    for _ in range(2):
        sync(ra, dc)
        readout(ra, square(200, 0.05))
        drive(dc, square(100, 0.1))
        drive(dc, square(40, 0.1))
    drive(db, square(1000, 0.1))
    sync(dc, db)
    drive(db, square(400, 0.1))
    sync(dc, db)
    drive(dc, square(40, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
def test_a_window_after_a_sync_that_follows_an_unwritten_last_round_stays(schedule):
    # The windows after the unwritten cycles are filled where they were
    # planned, before the line's next sync and after it.
    kernel = last_round_with_no_point_then_a_sync
    program = _kept(
        kernel,
        Q[0],
        Q[1],
        Q[2],
        fill=one,
        schedule=schedule,
        threshold=60,
        align="start",
        leading=True,
        trailing=True,
    )
    host = _events(pulse.compile(kernel, schedule=schedule).lower(Q[0], Q[1], Q[2]))
    pulses = [e for e in _events(program) if e not in host and e[0] == "drive"]
    windows = [w for w in program.idle_windows if w.qudit == 2]
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows] == [
        (140, 200, 1, False),
        (340, 400, 1, False),
        (400, 1000, 1, True),
        (1000, 1400, 1, True),
    ]
    assert [(start, end) for _, _, start, end in pulses] == [(400, 440), (1000, 1040)]


def test_a_fill_that_plays_no_pulse_after_an_unwritten_last_round_is_left_alone():
    # The same windows with a fill that only waits: each is left alone,
    # where it was planned, and says that the fill plays no pulse in it.
    kernel = last_round_with_no_point_then_a_sync
    program = _kept(
        kernel, Q[0], Q[1], Q[2], fill=only_waits, threshold=60, leading=True, trailing=True
    )
    windows = [w for w in program.idle_windows if w.qudit == 2]
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows] == [
        (140, 200, 1, False),
        (340, 400, 1, False),
        (400, 1000, 1, False),
        (1000, 1400, 1, False),
    ]
    assert [w.result for w in windows[2:]] == [
        "left alone: only_waits() plays no pulse in a window of 600 cycles",
        "left alone: only_waits() plays no pulse in a window of 400 cycles",
    ]
    # No wait holds waits in place: what is written there is what it was.
    line = next(e.line for e in program.schedule if e.qudit == 2 and e.kind == "drive")
    plain = _events(pulse.compile(kernel, schedule="asap").lower(Q[0], Q[1], Q[2]))
    assert [e for e in _events(program) if e not in plain] == [
        ("wait", line, 340, 940),
        ("wait", line, 1000, 1400),
    ]


@pulse.kernel
def last_round_with_no_point_then_a_readout(a, b, c):
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rc = get_readout_line(c)
    for _ in range(2):
        sync(ra, dc)
        readout(ra, square(200, 0.05))
        drive(dc, square(100, 0.1))
        drive(dc, square(40, 0.1))
    sync(ra, rc)
    wait(rc, 30)
    readout(rc, square(40, 0.05))
    wait(rc, 330)


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
@pytest.mark.parametrize("align", ["start", "end"])
def test_a_fill_after_an_unwritten_last_round_stays_clear_of_the_qudits_readout(schedule, align):
    # The qudit is read out at 430, 30 cycles after the unwritten cycles
    # end at 400: they are one window with the 30 that follow, too short
    # to be one. The window after the readout is filled where it is, held
    # there by one wait from 340, where the line is free. (Without it the
    # fill started 60 cycles earlier, across the readout.)
    kernel = last_round_with_no_point_then_a_readout
    program = _kept(
        kernel,
        Q[0],
        Q[1],
        Q[2],
        fill=one,
        schedule=schedule,
        threshold=60,
        align=align,
        leading=True,
        trailing=True,
    )
    host = _events(pulse.compile(kernel, schedule=schedule).lower(Q[0], Q[1], Q[2]))
    written = [e for e in _events(program) if e not in host]
    line = written[0][1]
    windows = [w for w in program.idle_windows if w.qudit == 2]
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows] == [
        (140, 200, 1, False),
        (340, 430, 1, False),
        (470, 800, 1, True),
    ]
    at = 470 if align == "start" else 760
    assert [e for e in written if e[0] == "drive"] == [("drive", line, at, at + 40)]
    assert ("wait", line, 340, 470) in written


@pulse.kernel
def last_round_with_no_point_then_its_sync(a, b, c):
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    for _ in range(2):
        sync(ra, dc)
        readout(ra, square(200, 0.05))
        drive(dc, square(100, 0.1))
        drive(dc, square(40, 0.1))
    sync(dc, ra)
    drive(db, square(1000, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
def test_a_sync_where_the_unwritten_last_round_ends_holds_the_window_that_follows(schedule):
    # The line's sync meets where the last round's cycles end: what is
    # written after it starts there, as planned, with no wait before it.
    kernel = last_round_with_no_point_then_its_sync
    program = _kept(
        kernel,
        Q[0],
        Q[1],
        Q[2],
        fill=one,
        schedule=schedule,
        threshold=60,
        align="start",
        leading=True,
        trailing=True,
    )
    host = _events(pulse.compile(kernel, schedule=schedule).lower(Q[0], Q[1], Q[2]))
    pulses = [e for e in _events(program) if e not in host and e[0] == "drive"]
    windows = [w for w in program.idle_windows if w.qudit == 2]
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows] == [
        (140, 200, 1, False),
        (340, 400, 1, False),
        (400, 1000, 1, True),
    ]
    assert [(start, end) for _, _, start, end in pulses] == [(400, 440)]
    assert not [e for e in _events(program) if e[0] == "wait" and e[3] <= 400]


@pulse.kernel
def last_round_with_no_point_across_a_sync(b, c):
    db = get_drive_line(b)
    dc = get_drive_line(c)
    for _ in range(2):
        sync(dc, db)
        for _ in range(2):
            drive(dc, square(18, 0.1))
            drive(db, square(200, 0.1))
            sync(db, dc)
            drive(db, square(1000, 0.1))
    drive(db, square(100, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
def test_a_sync_inside_the_unwritten_last_round_is_where_the_wait_before_the_rest_starts(schedule):
    # The window between the inner rounds runs across the body's sync of
    # the line and has no statement to be written at. After the last
    # round that sync meets at 3800, inside the cycles left unwritten:
    # the line is free from there, not from where the stretch starts, so
    # the wait that holds the rest in place is 1000 cycles long, and the
    # unwritten cycles are two windows, before the sync and after it.
    kernel = last_round_with_no_point_across_a_sync
    program = _kept(
        kernel,
        Q[1],
        Q[2],
        fill=one,
        schedule=schedule,
        threshold=60,
        align="start",
        leading=True,
        trailing=True,
    )
    host = _events(pulse.compile(kernel, schedule=schedule).lower(Q[1], Q[2]))
    pulses = [e for e in _events(program) if e not in host and e[0] == "drive"]
    windows = [w for w in program.idle_windows if w.qudit == 2]
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows] == [
        (18, 200, 2, False),
        (218, 1400, 1, False),
        (1400, 2400, 1, False),
        (2618, 3800, 1, False),
        (3800, 4800, 1, False),
        (4800, 4900, 1, True),
    ]
    assert [(start, end) for _, _, start, end in pulses] == [(4800, 4840)]
    assert ("wait", pulses[0][1], 3800, 4800) in _events(program)
    # With a higher threshold only the part of the unwritten cycles that
    # is as long is a window: not the 1100 cycles from the sync on.
    program = _filled(kernel, Q[1], Q[2], fill=one, schedule=schedule, threshold=1150)
    windows = [w for w in program.idle_windows if w.qudit == 2]
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows] == [
        (218, 1400, 1, False),
        (2618, 3800, 1, False),
    ]


@pulse.kernel
def last_round_with_no_point_placed_late(a, b, c):
    da = get_drive_line(a)
    dc = get_drive_line(c)
    rc = get_readout_line(c)
    for _ in range(2):
        sync(rc, da, dc)
        drive(dc, square(260, 0.1))
        for _ in range(2):
            sync(da, rc, dc)
            sync(da, rc)
            for _ in range(2):
                sync(da, rc)
                sync(dc, da, rc)
                drive(da, square(1000, 0.1))
    wait(da, 260)
    drive(da, square(260, 0.1))


def test_a_window_after_an_unwritten_last_round_stays_under_a_late_policy():
    # Under alap what is written is placed as late as it can be: the
    # cycles left unwritten after the loop's last round stay before it
    # with no wait written, and the window that follows is filled where
    # it was planned.
    from cudaq_pulse._idle_windows import _NO_POINT

    kernel = last_round_with_no_point_placed_late
    program = _kept(
        kernel,
        Q[0],
        Q[1],
        Q[2],
        fill=one,
        schedule="alap",
        threshold=60,
        align="start",
        leading=True,
        trailing=True,
    )
    host = _events(pulse.compile(kernel, schedule="alap").lower(Q[0], Q[1], Q[2]))
    line = next(e.line for e in program.schedule if e.qudit == 2 and e.kind == "drive")
    pulses = [e for e in _events(program) if e not in host and e[:2] == ("drive", line)]
    windows = [w for w in program.idle_windows if w.qudit == 2]
    assert [(w.start, w.end, w.rounds, w.result) for w in windows] == [
        (260, 1260, 1, _NO_POINT),
        (1260, 2260, 1, _NO_POINT),
        (2260, 3260, 1, _NO_POINT),
        (3260, 4260, 1, _NO_POINT),
        (4520, 5520, 1, _NO_POINT),
        (5520, 6520, 1, _NO_POINT),
        (6520, 7520, 1, _NO_POINT),
        (7520, 8520, 1, _NO_POINT),
        (8520, 9040, 1, "filled by one()"),
    ]
    assert [(start, end) for _, _, start, end in pulses] == [(8520, 8560)]
    written = [e for e in _events(program) if e not in host and e[:2] == ("wait", line)]
    assert written == [("wait", line, 8560, 9040)]


@pulse.kernel
def inner_rounds_then_a_sync(a, b, c):
    da = get_drive_line(a)
    rb = get_readout_line(b)
    rc = get_readout_line(c)
    for _ in range(2):
        sync(da, rc)
        for _ in range(2):
            sync(da, rb)
            drive(da, square(18, 0.1))
            readout(rb, square(40, 0.05))
            wait(rb, 100)


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
def test_a_fill_with_no_room_after_the_inner_loop_in_an_outer_round_is_left_alone(schedule):
    # After the inner loop's last round the outer loop's sync of the line
    # comes at once in its first round: what is written between the inner
    # rounds would run there too, so the window is left alone.
    kernel = inner_rounds_then_a_sync
    program = _filled(kernel, Q[2], Q[0], Q[1], schedule=schedule)
    plain = pulse.compile(kernel, schedule=schedule).lower(Q[2], Q[0], Q[1])
    assert _events(program) == _events(plain)
    assert [(w.start, w.end, w.rounds, w.result) for w in program.idle_windows] == [
        (158, 280, 1, "left alone: its rounds differ"),
        (18, 140, 2, "left alone: there is less room for it after the loop's last round"),
        (
            438,
            560,
            1,
            "left alone: after the qudit's last operation (trailing=True fills it)",
        ),
    ]


@pulse.kernel
def first_round_apart(b, c):
    db = get_drive_line(b)
    dc = get_drive_line(c)
    rc = get_readout_line(c)
    drive(db, square(200, 0.1))
    for _ in range(3):
        sync(dc, rc)
        drive(dc, square(40, 0.2))
        drive(dc, square(1000, 0.1))
        drive(db, square(40, 0.1))


def test_a_loop_whose_lines_keep_their_lanes_is_filled_under_alap_rcp_as_under_alap():
    # Two drive lines, four drive lanes: under alap_rcp each drive keeps a
    # lane of its own, so the loop is scheduled as under alap, its first
    # round with the others, and the window before it is filled.
    kernel = first_round_apart
    windows = {}
    for schedule in ("alap", "alap_rcp"):
        program = _filled(
            kernel, Q[1], Q[2], fill=echo, schedule=schedule, threshold=300, leading=True
        )
        plain = pulse.compile(kernel, schedule=schedule).lower(Q[1], Q[2])
        host = _events(plain)
        assert [event for event in _events(program) if event in host] == host
        assert program.duration == plain.duration
        windows[schedule] = [(w.start, w.end, w.filled, w.result) for w in program.idle_windows]
    assert windows["alap_rcp"] == windows["alap"] == [(0, 2800, True, "filled by echo()")]


@pulse.kernel
def rounds_the_fill_evens_out(a, b, c):
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    rc = get_readout_line(c)
    for _ in range(4):
        sync(ra, da, db, rc, rb)
        for _ in range(2):
            sync(rb, db, dc, ra)
        wait(rb, 1000)
        for _ in range(3):
            for _ in range(4):
                wait(dc, 1000)


def test_a_filled_program_scheduled_in_loops_of_another_shape_is_kept():
    # The schedule gives the filled program other loops than the plain one
    # (a round listed apart from its loop), and every operation of the
    # kernel is where it was: the program is the kernel's, filled.
    kernel = rounds_the_fill_evens_out
    program = _kept(kernel, Q[2], Q[0], Q[1], fill=one, leading=True, trailing=True, align="start")
    host = _events(pulse.compile(kernel, schedule="asap").lower(Q[2], Q[0], Q[1]))
    pulses = [e for e in _events(program) if e not in host and e[0] == "drive"]
    filled = [w for w in program.idle_windows if w.filled]
    assert len(pulses) == sum(w.rounds for w in filled) == 10
    lines = {e.qudit: e.line for e in program.schedule if e.kind == "drive"}
    for window in filled:
        assert ("drive", lines[window.qudit], window.start, window.start + 40) in pulses


@pulse.kernel
def synced_waits(a, b, c):
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    rc = get_readout_line(c)
    sync(dc, db, ra)
    sync(dc, ra, da, rb, db, rc)
    for _ in range(4):
        sync(da, dc)
        sync(ra, dc)
        wait(ra, 1000)


def test_an_operation_moved_into_other_loops_is_reported_as_moved():
    # Under alap these fills move the kernel's waits, and the schedule
    # lists the rounds in other loops: the error names the operation and
    # where it starts now, as for any operation a fill moves.
    with pytest.raises(pulse.CompilationError, match="with the idle windows of") as error:
        _filled(
            synced_waits,
            Q[2],
            Q[0],
            Q[1],
            schedule="alap",
            leading=True,
            trailing=True,
            align="start",
        )
    assert error.value.code == "timing"
    assert re.search(
        r"wait\(\) at line \d+ of synced_waits\(\) starts at cycle \d+ instead of \d+",
        str(error.value),
    )


def _event(site, start, path=(), shifts=(), kind="drive", length=40):
    from cudaq_pulse._idle_windows import _Event

    return _Event(site, kind, 0, 0, start, start + length, shifts, path, ())


def test_the_same_executions_in_loops_of_another_shape_are_the_same_program():
    # A loop of three rounds, and its first round listed apart with a loop
    # of the other two: every execution is where it was.
    from cudaq_pulse._errors import InternalError
    from cudaq_pulse._idle_windows import Site, _in_other_loops

    log = [Site("pulse.drive", 0, (), None, 40, set(), 0)]
    rolled = [
        _event(0, 100, ((1, 0, 3),), (500,)),
        _event(0, 600, ((1, 1, 3),), (500,)),
        ("advance", 1, 0, 1),
    ]
    apart = [
        _event(0, 100),
        _event(0, 600, ((1, 0, 2),), (500,)),
        _event(0, 1100, ((1, 1, 2),), (500,)),
    ]
    _in_other_loops(rolled, apart, log, "k")
    _in_other_loops(apart, rolled, log, "k")
    # A round that moved is named with where it starts now.
    moved = [_event(0, 100), _event(0, 640, ((1, 0, 2),), (500,)), apart[2]]
    with pytest.raises(pulse.CompilationError, match="starts at cycle 640 instead of 600") as error:
        _in_other_loops(rolled, moved, log, "k")
    assert error.value.code == "timing"
    # Another number of rounds is another kernel.
    with pytest.raises(InternalError, match="traced differently the second time"):
        _in_other_loops(rolled, apart[:2], log, "k")


def test_executions_too_many_to_list_in_other_loops_are_not_taken_for_the_same(monkeypatch):
    from cudaq_pulse import _idle_windows

    log = [_idle_windows.Site("pulse.drive", 0, (), None, 40, set(), 0)]
    rolled = [_event(0, 100, ((1, 0, 3),), (500,)), _event(0, 600, ((1, 1, 3),), (500,))]
    apart = [
        _event(0, 100),
        _event(0, 600, ((1, 0, 2),), (500,)),
        _event(0, 1100, ((1, 1, 2),), (500,)),
    ]
    monkeypatch.setattr(_idle_windows, "_LISTED", 2)
    # Not known to be the same, not known to differ: an error of its own,
    # with the error's text and the reason of a window left alone for it.
    from cudaq_pulse._idle_windows import _UncomparedError

    with pytest.raises(_UncomparedError) as error:
        _idle_windows._in_other_loops(rolled, apart, log, "k")
    message, reason = error.value.args
    assert "whether an operation moved was not checked" in message
    assert reason.startswith("left alone: ")
    for text in (message, reason):
        assert "run more than 2 times, the most that are compared one by one" in text


_NOT_COMPARED = (
    "left alone: with it filled the schedule lists the rounds of the kernel's loops in loops "
    "of another shape, and whether an operation moved was not checked: the kernel's "
    "operations run more than {} times, the most that are compared one by one"
)


@pytest.mark.parametrize(
    ("schedule", "kernel", "args", "settings", "limit"),
    [
        (
            "asap",
            rounds_the_fill_evens_out,
            (Q[2], Q[0], Q[1]),
            {"fill": one, "leading": True, "trailing": True, "align": "start"},
            8,
        ),
        (
            "alap",
            synced_waits,
            (Q[2], Q[0], Q[1]),
            {"leading": True, "trailing": True, "align": "start"},
            2,
        ),
    ],
)
def test_executions_too_many_to_compare_are_an_error_that_says_so(
    schedule, kernel, args, settings, limit, monkeypatch
):
    # Under asap and alap a filled program that may hold a moved operation
    # is an error: with more executions than are compared, the error says
    # that the comparison was not made.
    from cudaq_pulse import _idle_windows

    monkeypatch.setattr(_idle_windows, "_LISTED", limit)
    with pytest.raises(pulse.CompilationError, match="was not checked") as error:
        _filled(kernel, *args, schedule=schedule, **settings)
    assert type(error.value) is pulse.CompilationError
    assert error.value.code == "timing"
    assert f"run more than {limit} times, the most that are compared one by one" in str(error.value)
    assert "left alone" not in str(error.value)


def test_executions_too_many_to_compare_leave_the_window_alone_under_rcp(monkeypatch):
    # Under rcp the program compiles without the fill that was not
    # compared, and its window says that, not that the fill would move an
    # operation.
    from cudaq_pulse import _idle_windows

    monkeypatch.setattr(_idle_windows, "_LISTED", 8)
    kernel = rounds_the_fill_evens_out
    program = _kept(
        kernel,
        Q[2],
        Q[0],
        Q[1],
        fill=one,
        schedule="rcp",
        leading=True,
        trailing=True,
        align="start",
    )
    results = {(w.qudit, w.start, w.end): w.result for w in program.idle_windows}
    assert results[(2, 0, 1000)] == _NOT_COMPARED.format(8)
    assert _idle_windows.LANES not in results.values()
    assert sum(w.filled for w in program.idle_windows) == 3


def test_executions_too_many_to_compare_leave_a_fill_that_moves_nothing_made_under_alap_rcp(
    monkeypatch,
):
    # With fewer executions compared than the program has, a fill that
    # moves no operation (the window of the test above) is made all the
    # same: nothing needs comparing.
    from cudaq_pulse import _idle_windows

    monkeypatch.setattr(_idle_windows, "_LISTED", 8)
    kernel = first_round_apart
    program = _filled(
        kernel, Q[1], Q[2], fill=echo, schedule="alap_rcp", threshold=300, leading=True
    )
    assert [(w.start, w.end, w.filled, w.result) for w in program.idle_windows] == [
        (0, 2800, True, "filled by echo()"),
    ]


@pulse.kernel
def three_windows(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(db, square(400, 0.1))
    sync(da, db)
    drive(da, square(40, 0.1))
    drive(db, square(400, 0.1))
    sync(da, db)
    drive(da, square(40, 0.1))
    drive(db, square(400, 0.1))
    sync(da, db)
    drive(da, square(40, 0.1))


def _failing(monkeypatch, outcomes):
    """Make the compilations of the filled program end as *outcomes* say,
    one each in order: an exception to raise, or None to compile it."""
    from cudaq_pulse import _idle

    real = _idle._filled
    left = list(outcomes)

    def filled(*args):
        outcome = left.pop(0) if left else None
        if outcome is not None:
            raise outcome
        return real(*args)

    monkeypatch.setattr(_idle, "_filled", filled)
    return left


def test_a_window_not_compared_is_not_called_moved_when_the_kept_fills_move(monkeypatch):
    # The fills together fail; tried one at a time, the first was not
    # compared and the other two are kept; those two together move an
    # operation, so nothing is filled. The two say so; the first still
    # says that it was not compared.
    from cudaq_pulse._idle import _LaneGapError
    from cudaq_pulse._idle_windows import LANES, _UncomparedError

    unknown = _UncomparedError("not compared", "left alone: not compared")
    left = _failing(monkeypatch, [_LaneGapError(), unknown, None, None, _LaneGapError()])
    program = _filled(three_windows, Q[0], Q[1], schedule="rcp", leading=True)
    plain = pulse.compile(three_windows, schedule="rcp").lower(Q[0], Q[1])
    assert left == []
    assert _events(program) == _events(plain)
    assert [(w.start, w.end, w.result) for w in program.idle_windows if w.qudit == 0] == [
        (0, 400, "left alone: not compared"),
        (440, 800, LANES),
        (840, 1200, LANES),
    ]


def test_kept_fills_not_compared_together_are_left_alone_and_say_so(monkeypatch):
    # Each fill alone is kept; together they were not compared: none is
    # written, and each window says why.
    from cudaq_pulse._idle import _LaneGapError
    from cudaq_pulse._idle_windows import LANES, _UncomparedError

    unknown = _UncomparedError("not compared", "left alone: not compared")
    left = _failing(monkeypatch, [_LaneGapError(), _LaneGapError(), None, None, unknown])
    program = _filled(three_windows, Q[0], Q[1], schedule="rcp", leading=True)
    plain = pulse.compile(three_windows, schedule="rcp").lower(Q[0], Q[1])
    assert left == []
    assert _events(program) == _events(plain)
    assert [(w.start, w.end, w.result) for w in program.idle_windows if w.qudit == 0] == [
        (0, 400, LANES),
        (440, 800, "left alone: not compared"),
        (840, 1200, "left alone: not compared"),
    ]


def test_a_program_not_compared_with_every_fill_is_tried_window_by_window(monkeypatch):
    # With every window filled the program was not compared: under rcp
    # each fill is then tried with those kept before it, as when a fill
    # moves an operation, and here each is kept.
    from cudaq_pulse._idle_windows import _UncomparedError

    unknown = _UncomparedError("not compared", "left alone: not compared")
    left = _failing(monkeypatch, [unknown])
    program = _kept(three_windows, Q[0], Q[1], schedule="rcp", leading=True)
    assert left == []
    assert [w.filled for w in program.idle_windows if w.qudit == 0] == [True, True, True]


@pulse.kernel
def ends(qudit, window):
    line = get_drive_line(qudit)
    drive(line, square(44, 0.31))
    wait(line, window - 88)
    drive(line, square(44, 0.31))


@pulse.kernel
def one_then_the_other(x, y):
    drive(x, square(260, 0.1))
    sync(x, y)
    drive(y, square(200, 0.1))


@pulse.kernel
def rounds_of_a_window_that_moves_something(a, b, c):
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    rc = get_readout_line(c)
    drive(db, square(1000, 0.1))
    drive(dc, square(100, 0.1))
    for _ in range(2):
        for _ in range(3):
            readout(rb, square(40, 0.05))
            sync(dc, rc)
            shift_phase(db.tone, 0.25)
            drive(dc, square(18, 0.1))
        sync(rb, rc, db, dc, da, ra)
        drive(dc, square(100, 0.1))
        readout(rc, square(200, 0.05))
        drive(da, square(1000, 0.1))
    drive(db, square(18, 0.1))
    for _ in range(2):
        drive(da, square(1000, 0.1))
        for _ in range(2):
            drive(dc, square(18, 0.1))
        for _ in range(2):
            for _ in range(2):
                one_then_the_other(db, da)
            drive(dc, square(18, 0.1))
            sync(rc, dc, rb)
            for _ in range(3):
                set_phase(dc.tone, 0.5)
                sync(rc, da, dc, rb, db)
                sync(rb, db, ra, dc, rc, da)
                one_then_the_other(db, dc)
                drive(da, square(100, 0.1))
            for _ in range(2):
                sync(rb, rc)
                sync(ra, da, rc, db, rb, dc)
                sync(da, rc, db, rb, dc, ra)
                sync(dc, rc, ra, da, rb, db)


def _stretches(monkeypatch=None, outcomes=()):
    """The windows of 200 cycles of qudit 1 in the kernel above, and how
    many compilations of those in *outcomes* were not made."""
    left = _failing(monkeypatch, outcomes) if outcomes else []
    program = _kept(
        rounds_of_a_window_that_moves_something,
        Q[0],
        Q[1],
        Q[2],
        fill=ends,
        schedule="rcp",
        align="end",
        leading=True,
        trailing=True,
        qudits=(Q[1], Q[2]),
    )
    windows = [w for w in program.idle_windows if w.qudit == 1 and w.end - w.start == 200]
    return program, windows, len(left)


def test_the_stretch_after_the_rounds_of_a_window_is_filled_with_it_in_one_compilation(
    monkeypatch,
):
    # Qudit 1 idles for 200 cycles in every round of the innermost loop
    # of three rounds, and as long after its last round, a stretch that
    # runs on into the next round of the loop around. With every window
    # filled the stretch is a round of the window between the rounds; under
    # rcp each drive takes the lane freed last of those free when it is
    # ready, so that fill moves no other operation, and one compilation
    # fills every window, the stretch with the rounds of the window before
    # it. (The tests below make the fill move something with the test
    # hooks: the stretch is then a window of its own.)
    from cudaq_pulse import _idle_windows

    chosen = []
    plan = _idle_windows.plan

    def noting(*args, **more):
        chosen.append(args[7] if len(args) > 7 else None)
        return plan(*args, **more)

    monkeypatch.setattr(_idle_windows, "plan", noting)
    program, windows, left = _stretches()
    assert left == 0
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows] == [
        (4260, 4460, 4, True),
        (4720, 4920, 12, True),
    ]
    assert chosen == [None]
    assert sum(w.rounds for w in program.idle_windows if w.filled) == 18


def test_a_stretch_tried_after_the_others_is_left_alone_when_its_fill_moves_something(
    monkeypatch,
):
    # The fifth compilation tries the stretch: when it fails, the
    # stretch says that its fill would move an operation. What follows
    # its last round, which it then does not cover, was not tried.
    from cudaq_pulse._idle import _LaneGapError
    from cudaq_pulse._idle_windows import LANES, UNTRIED

    gap = _LaneGapError
    _, windows, left = _stretches(monkeypatch, [gap(), gap(), gap(), None, gap()])
    assert left == 0
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows] == [
        (4260, 4460, 4, False),
        (4720, 4920, 8, False),
        (5640, 5840, 3, False),
        (12680, 12880, 1, False),
    ]
    assert [w.result for w in windows] == [LANES, LANES, LANES, UNTRIED]


def test_a_stretch_tried_after_the_others_says_so_when_the_kept_fills_move_something(
    monkeypatch,
):
    # The stretch's fill is kept, as qudit 2's, and another stretch
    # follows it (here one the first covers, so no plan fills it); the
    # kept fills together then fail: nothing is filled, and every window
    # that was tried says that its fill would move an operation.
    from cudaq_pulse import _idle_windows
    from cudaq_pulse._idle import _LaneGapError
    from cudaq_pulse._idle_windows import LANES, UNTRIED

    monkeypatch.setattr(_idle_windows, "stretches", lambda *_: [[(1, 5840)], [(1, 12880)]])
    gap = _LaneGapError
    outcomes = [gap(), gap(), gap(), None, None, gap()]
    program, windows, left = _stretches(monkeypatch, outcomes)
    assert left == 0
    assert not any(w.filled for w in program.idle_windows)
    assert [(w.start, w.end, w.rounds) for w in windows] == [
        (4260, 4460, 4),
        (4720, 4920, 8),
        (5640, 5840, 3),
        (12680, 12880, 1),
    ]
    assert [w.result for w in windows] == [LANES, LANES, LANES, UNTRIED]


def test_a_stretch_tried_after_the_others_says_so_when_it_was_not_compared(monkeypatch):
    from cudaq_pulse._idle import _LaneGapError
    from cudaq_pulse._idle_windows import _UncomparedError

    gap = _LaneGapError
    unknown = _UncomparedError("not compared", "left alone: not compared")
    _, windows, left = _stretches(monkeypatch, [gap(), gap(), gap(), None, unknown])
    assert left == 0
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows][2:] == [
        (5640, 5840, 3, False),
        (12680, 12880, 1, False),
    ]
    assert windows[2].result == "left alone: not compared"


def test_only_the_stretches_across_the_end_of_an_outer_round_are_tried_after_the_others():
    # What a plan notes of the stretches it writes as rounds of a window
    # in a loop inside other loops gives the ones to try: those that run
    # across the end of an outer round, by the ends of their idle parts,
    # unless a part of the window is kept (the window covers them then).
    # The stretch after every loop is not one: a window filled between
    # the rounds covers it in any plan.
    from cudaq_pulse._idle_windows import Gap, stretches

    readout = [(None, 4800, 4820, "readout")]
    window = Gap(1, _event(7, 4680), _event(7, 4920), 4720, 4920, readout, False, False, False)
    across = Gap(1, _event(7, 5600), _event(3, 5840), 5640, 5840, [], False, False, False)
    after = Gap(1, _event(7, 12640), None, 12680, 12880, [], False, False, False)
    noted = ([window, across, after], {1: 200, 2: 200}, window, None)
    assert stretches(None, []) == []
    assert stretches(noted, []) == [[(1, 5840)]]
    assert stretches(noted, [(2, 4920), (1, 5840)]) == [[(1, 5840)]]
    assert stretches(noted, [(1, 4800)]) == []
    assert stretches(noted, [(1, 4920)]) == []
    # A plan notes each window's stretches before those noted earlier.
    readout = [(None, 30200, 30240, "readout")]
    other = Gap(2, _event(12, 20000), _event(12, 20400), 20040, 20400, [], False, False, False)
    later = Gap(2, _event(12, 30000), _event(11, 30400), 30040, 30400, readout, False, False, False)
    both = ([other, later], {1: 360}, other, noted)
    assert stretches(both, []) == [[(1, 5840)], [(2, 30200), (2, 30400)]]
    assert stretches(both, [(1, 4920)]) == [[(2, 30200), (2, 30400)]]
    assert stretches(both, [(2, 20400)]) == [[(1, 5840)]]


@pulse.kernel
def two_lines_in_inner_rounds(a, b, c):
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    for _ in range(3):
        sync(da, db, dc)
        for _ in range(3):
            drive(dc, square(40, 0.1))
            drive(da, square(40, 0.1))
            drive(db, square(1000, 0.1))
            sync(da, db, dc)


def test_a_stretch_that_a_plan_does_not_fill_is_not_compiled_and_says_why(monkeypatch):
    # The windows of a and c between the inner rounds cover the stretch
    # after the inner loop's last round. Their fills fail, each alone
    # too. On its own the stretch has no statement to be written at: no
    # program is compiled for it (the fourth outcome is not used), and
    # it says so, on both lines, with the stretch after the last round
    # of all as one more round.
    from cudaq_pulse import _idle_windows
    from cudaq_pulse._idle import _LaneGapError
    from cudaq_pulse._idle_windows import LANES

    gap = _LaneGapError
    program = _kept(two_lines_in_inner_rounds, Q[0], Q[1], Q[2], fill=one, schedule="rcp")
    windows = [(w.qudit, w.start, w.end, w.rounds, w.filled) for w in program.idle_windows]
    assert windows == [(0, 40, 1000, 9, True), (2, 40, 1000, 9, True)]
    left = _failing(monkeypatch, [gap(), gap(), gap(), RuntimeError("not compiled")])
    plans = []
    plan = _idle_windows.plan
    monkeypatch.setattr(_idle_windows, "plan", lambda *a, **k: plans.append(1) or plan(*a, **k))
    program = _kept(two_lines_in_inner_rounds, Q[0], Q[1], Q[2], fill=one, schedule="rcp")
    assert len(left) == 1
    # One plan for every window, one for each of the two windows, one
    # for each stretch; the last is the program's.
    assert len(plans) == 5
    assert [(w.qudit, w.start, w.end, w.rounds, w.result) for w in program.idle_windows] == [
        (0, 40, 1000, 6, LANES),
        (0, 2040, 3000, 3, _NO_STATEMENT),
        (2, 40, 1000, 6, LANES),
        (2, 2040, 3000, 3, _NO_STATEMENT),
    ]


@pulse.kernel
def inner_rounds_then_a_longer_gap(a, b, c):
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    for _ in range(3):
        sync(da, db, dc)
        for _ in range(3):
            drive(dc, square(40, 0.1))
            drive(db, square(1000, 0.1))
            sync(da, db, dc)
    drive(db, square(1000, 0.1))
    sync(db, dc)
    drive(dc, square(40, 0.1))


def test_the_plan_of_a_stretch_with_no_statement_and_a_longer_gap_after_it_is_not_kept(
    monkeypatch,
):
    # c idles longer after the last round of all than between the
    # rounds. The window between the inner rounds is left alone; the
    # stretch after the inner loop's last round has no statement to be
    # written at, and its plan lays out what is left of the longer gap
    # whatever the windows chosen: that plan is not the program's. The
    # windows are those of the plan of the kept windows, and the stretch
    # says why it is left alone.
    from cudaq_pulse._idle import _LaneGapError
    from cudaq_pulse._idle_windows import LANES, UNTRIED

    kernel = inner_rounds_then_a_longer_gap
    settings = {"fill": one, "schedule": "rcp", "qudits": (Q[2],)}
    program = _kept(kernel, Q[0], Q[1], Q[2], **settings)
    assert [(w.start, w.end, w.rounds, w.filled) for w in program.idle_windows] == [
        (40, 1000, 9, True),
        (9000, 10000, 1, True),
    ]
    gap = _LaneGapError
    left = _failing(monkeypatch, [gap(), gap(), None, RuntimeError("not compiled")])
    program = _kept(kernel, Q[0], Q[1], Q[2], **settings)
    assert len(left) == 1
    assert [(w.start, w.end, w.rounds, w.result) for w in program.idle_windows] == [
        (40, 1000, 6, LANES),
        (2040, 3000, 2, _NO_STATEMENT),
        (8040, 9000, 1, UNTRIED),
        (9000, 10000, 1, _NO_STATEMENT),
    ]


def test_a_stretch_no_plan_fills_keeps_its_reason_when_the_kept_fills_fail(monkeypatch):
    # a's window between the inner rounds is left alone and c's is kept.
    # a's stretch after the inner loop's last round has no statement to
    # be written at. The program with c's fill then fails: nothing is
    # filled, and a's stretch still says why it was left alone.
    from cudaq_pulse._idle import _LaneGapError
    from cudaq_pulse._idle_windows import LANES

    gap = _LaneGapError
    left = _failing(monkeypatch, [gap(), gap(), None, gap()])
    program = _kept(two_lines_in_inner_rounds, Q[0], Q[1], Q[2], fill=one, schedule="rcp")
    assert left == []
    rows = [(w.start, w.end, w.rounds, w.result) for w in program.idle_windows if w.qudit == 0]
    assert rows == [
        (40, 1000, 6, LANES),
        (2040, 3000, 2, _NO_STATEMENT),
        (8040, 9000, 1, _TRAILING),
    ]
    assert not any(w.filled for w in program.idle_windows)


def test_a_stretch_no_plan_fills_stays_a_window_of_the_plans_that_follow(monkeypatch):
    # Two stretches: no plan fills the first (here one that names no
    # window), the fill of the second moves an operation. The second is
    # planned with the first, and so are the kept windows after it.
    from cudaq_pulse import _idle_windows
    from cudaq_pulse._idle import _LaneGapError

    chosen = []
    plan = _idle_windows.plan

    def noting(*args, **more):
        chosen.append(args[7] if len(args) > 7 else None)
        return plan(*args, **more)

    monkeypatch.setattr(_idle_windows, "plan", noting)
    monkeypatch.setattr(_idle_windows, "stretches", lambda *_: [[(1, 99999)], [(1, 5840)]])
    gap = _LaneGapError
    _, windows, left = _stretches(monkeypatch, [gap(), gap(), gap(), None, gap()])
    assert left == 0
    assert chosen[4:] == [
        {(2, 2000), (1, 99999)},
        {(2, 2000), (1, 99999), (1, 5840)},
        {(2, 2000), (1, 99999)},
    ]
    assert [(w.start, w.end, w.rounds, w.filled) for w in windows][2:] == [
        (5640, 5840, 3, False),
        (12680, 12880, 1, False),
    ]


def test_a_numbered_and_an_unnumbered_operation_at_one_cycle_are_ordered():
    # The moved operations are named in the order of their cycles; one
    # without a number sorts with the others.
    from cudaq_pulse._idle_windows import Site, _in_other_loops

    log = [Site("pulse.drive", 0, (), None, 40, set(), 0)]
    base = [_event(0, 100), _event(None, 100, kind="wait")]
    moved = [_event(0, 140), _event(None, 140, kind="wait")]
    with pytest.raises(pulse.CompilationError, match="starts at cycle 140 instead of 100"):
        _in_other_loops(base, moved, log, "k")


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize("n", [3, 9, 12])
def test_no_fill_plays_while_readouts_of_other_rounds_run(schedule, n):
    # a's readouts start late and repeat faster than its drives: the readout
    # that runs during a round's gap is one of another round.
    program = _filled(readouts_behind, Q[0], Q[1], n, schedule=schedule, trailing=True)
    plain = pulse.compile(readouts_behind, schedule=schedule).lower(Q[0], Q[1], n)
    assert _pulses_on_a_busy_qudit(plain, program) == []
    assert program.duration == plain.duration


def test_the_quantum_systems_control_system_is_the_one_compiled_for():
    from cudaq_pulse.controller import DriveLine, ReadoutLine

    from tests._handles import ladder_target

    box = pulse.Controller(
        drive_lines=[DriveLine(q) for q in range(4)],
        readout_lines=[ReadoutLine(q) for q in range(4)],
    )
    qpu = ladder_target(
        4, control_system=pulse.ControlSystem(controllers=[box], max_concurrent_drives=1)
    )
    q = qpu.qudits
    # (A fill under "alap" is not here: with one drive at a time, the plain
    # program's two drives already do not fit under "alap".)
    for fill, schedule in ((None, "alap_rcp"), (None, "rcp")):
        plain = pulse.compile(two_lines, schedule=schedule).lower(q[0], q[1])
        rule = pulse.IdleReplacement(fill, threshold=100, leading=True)
        program = pulse.compile(two_lines, schedule=schedule).replace_idle(rule).lower(q[0], q[1])
        assert program.options.schedule_args() == plain.options.schedule_args()
        assert program.options.schedule_args()[1] == 1
        assert program.options.machine == plain.options.machine
        if fill is None:
            assert program.export_to_controller() == plain.export_to_controller()
    # One drive lane: the fill's pulse does not fit beside b's, so its
    # window is left alone and says why.
    from cudaq_pulse._idle_windows import LANES

    program = (
        pulse.compile(two_lines, schedule="alap_rcp")
        .replace_idle(pulse.IdleReplacement(pi, threshold=100, leading=True))
        .lower(q[0], q[1])
    )
    assert [w.result for w in program.idle_windows] == [LANES]


@pulse.kernel
def three_lines(a, b, c):
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    drive(da, square(40, 0.1))
    sync(da, db, dc)
    drive(db, square(400, 0.1))
    drive(dc, square(400, 0.1))
    sync(da, db, dc)
    drive(da, square(40, 0.1))


@pytest.mark.parametrize("schedule", ["alap", "asap"])
def test_a_fill_past_the_systems_drive_limit_fails_and_names_it(schedule):
    from cudaq_pulse.controller import ControllerLimitError, DriveLine, ReadoutLine

    from tests._handles import ladder_target

    box = pulse.Controller(
        drive_lines=[DriveLine(q) for q in range(4)],
        readout_lines=[ReadoutLine(q) for q in range(4)],
    )
    qpu = ladder_target(
        4, control_system=pulse.ControlSystem(controllers=[box], max_concurrent_drives=2)
    )
    q = qpu.qudits
    rule = pulse.IdleReplacement(pi, threshold=100)
    # Two lines play at once without the fill; its pulse on a's line makes three.
    plain = pulse.compile(three_lines, schedule=schedule).lower(q[0], q[1], q[2])
    assert float(plain.duration) > 0
    with pytest.raises(ControllerLimitError) as raised:
        pulse.compile(three_lines, schedule=schedule).replace_idle(rule).lower(q[0], q[1], q[2])
    text = str(raised.value)
    assert text.startswith(
        "idle replacement: with the idle windows of three_lines() filled by pi(), "
        "the program does not fit the control system:"
    )
    assert "max_concurrent_drives" in text
    assert text.endswith(
        "; fill fewer qudits (qudits=), use a fill with fewer pulses, or raise the "
        "control system's limit"
    )


class _Bare(pulse.CompilationError):
    """A compilation error that sets up nothing of its base."""

    def __init__(self) -> None:
        Exception.__init__(self, "bare")


class ControllerLimitError(pulse.CompilationError):
    """Not the controller's: only its name."""


class _FromTheController(pulse.CompilationError):
    """Not the controller's limit error: only its module's name."""

    __module__ = "cudaq_pulse.controller"


def _failing_trace(monkeypatch, error):
    """Make the trace of a filled program raise *error*."""
    from cudaq_pulse import _idle_windows

    start = _idle_windows.Sites.__init__

    def failing(self, plan=None, rule=None):
        if plan is not None:
            raise error
        start(self, plan, rule)

    monkeypatch.setattr(_idle_windows.Sites, "__init__", failing)


def test_an_error_derived_from_the_controllers_limit_error_is_reworded(monkeypatch):
    # As the controller's own: it lists its violations.
    from cudaq_pulse.controller import ControllerLimitError as LimitError

    class OwnLimitError(LimitError):
        """A limit error of a library built on this one."""

    error = OwnLimitError(["too many drives at once"], system=True)
    _failing_trace(monkeypatch, error)
    with pytest.raises(OwnLimitError) as raised:
        _filled(two_lines, Q[0], Q[1], leading=True)
    assert raised.value is error
    assert str(error).startswith(
        "idle replacement: with the idle windows of two_lines() filled by pi(), "
        "the program does not fit the control system:"
    )
    assert error.violations == ("too many drives at once",)


def test_a_compilation_error_that_lists_violations_is_taken_for_the_limit_error(monkeypatch):
    # What tells the limit error is that it lists violations: another
    # compilation error given that attribute is reworded too.
    error = pulse.CompilationError("over a limit of its own")
    error.violations = ("one",)
    _failing_trace(monkeypatch, error)
    with pytest.raises(pulse.CompilationError) as raised:
        _filled(two_lines, Q[0], Q[1], leading=True)
    assert raised.value is error
    assert str(error).startswith(
        "idle replacement: with the idle windows of two_lines() filled by pi(), "
        "over a limit of its own; fill fewer qudits"
    )


@pytest.mark.parametrize(
    "error",
    [
        _Bare(),
        pulse.CompilationError("not the controller's", code="controller_limit"),
        ControllerLimitError("not the controller's", code="controller_limit"),
        _FromTheController("not the limit error", code="controller_limit"),
    ],
    ids=["no code set", "the limit's code", "the limit's name", "the controller's module"],
)
def test_only_the_controllers_limit_error_is_reworded(error, monkeypatch):
    # Any other compilation error of the filled program comes out as it
    # is: one whose class sets no code, and one that carries the limit's
    # code without being the controller's error.
    before = error.args
    _failing_trace(monkeypatch, error)
    with pytest.raises(pulse.CompilationError) as raised:
        _filled(two_lines, Q[0], Q[1], leading=True)
    assert raised.value is error
    assert error.args == before


@pulse.kernel
def three_at_once(a, b, c):
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    drive(dc, square(40, 0.1))
    sync(da, db, dc)
    drive(da, square(400, 0.1))
    sync(da, db, dc)
    drive(db, square(40, 0.1))


@pytest.mark.parametrize(("schedule", "placed"), [("asap", "rcp"), ("alap", "alap_rcp")])
def test_a_program_past_the_drive_limit_without_fills_is_filled_as_its_rcp_schedule(
    schedule, placed
):
    from cudaq_pulse.controller import DriveLine, ReadoutLine

    from tests._handles import ladder_target

    box = pulse.Controller(
        drive_lines=[DriveLine(q) for q in range(4)],
        readout_lines=[ReadoutLine(q) for q in range(4)],
    )
    qpu = ladder_target(
        4, control_system=pulse.ControlSystem(controllers=[box], max_concurrent_drives=2)
    )
    q = qpu.qudits
    rule = pulse.IdleReplacement(pi, threshold=100)
    # Three lines play at once without the fill: the program is placed as
    # rcp (alap_rcp) places it, its windows read and filled there: b's
    # window beside a's long pulse takes the free lane, c's has none.
    filled = pulse.compile(three_at_once, schedule=schedule).replace_idle(rule).lower(*q[:3])
    as_placed = pulse.compile(three_at_once, schedule=placed).replace_idle(rule).lower(*q[:3])
    assert filled.options.schedule == placed
    assert [(w.qudit, w.filled) for w in filled.metrics.idle_windows] == [(1, True), (2, False)]
    assert [(e.kind, e.line, e.start_cycles) for e in filled.schedule] == [
        (e.kind, e.line, e.start_cycles) for e in as_placed.schedule
    ]


def test_a_float_parameter_that_sets_a_pulses_length_compiles_at_once():
    # The kernel is traced again with the parameter static: the record of
    # the first trace is not the second's.
    @pulse.kernel
    def widths(a, b, width: float):
        da = get_drive_line(a)
        db = get_drive_line(b)
        drive(da, square(width, 0.1))
        drive(db, square(600, 0.1))
        sync(da, db)
        drive(da, square(40, 0.1))

    with pytest.warns(Warning):
        program = _filled(widths, Q[0], Q[1], 40.0)
    assert [(w.start, w.end, w.filled) for w in program.idle_windows] == [(40, 600, True)]


@pulse.kernel
def virtual_z_rounds(a, b, n: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(n):
        drive(da, square(40, 0.1))
        shift_phase(da.tone, 0.25)
        drive(db, square(40, 0.1))
        sync(da, db, rb)
        readout(rb, square(600, 0.05))
        sync(da, db, rb)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize("n", [3, 20])
def test_a_phase_shift_of_the_kernel_before_a_window_may_fold_into_the_fill(schedule, n):
    # The passes fold a phase shift into the pulse after it, here the
    # fill's first: the fill plays in the shifted frame, as it should.
    program = _filled(virtual_z_rounds, Q[0], Q[1], n, schedule=schedule)
    plain = pulse.compile(virtual_z_rounds, schedule=schedule).lower(Q[0], Q[1], n)
    assert program.duration == plain.duration
    assert any(w.filled for w in program.idle_windows)
    host = [e for e in _events(plain) if e[0] != "shift_phase"]
    assert [e for e in _events(program) if e in host] == host


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize("n", [3, 20])
def test_a_fill_that_holds_a_loop_leaves_the_kernels_later_loops_their_places(schedule, n):
    @pulse.kernel
    def two_stage(a, b, n: int):
        da = get_drive_line(a)
        db = get_drive_line(b)
        drive(da, square(40, 0.1))
        drive(db, square(600, 0.1))
        sync(da, db)
        drive(da, square(40, 0.1))
        for _ in range(n):
            drive(da, square(40, 0.1))
            drive(db, square(600, 0.1))
            sync(da, db)
            drive(da, square(40, 0.1))

    @pulse.kernel
    def ten(qudit, window):
        line = get_drive_line(qudit)
        for _ in range(10):
            wait(line, 5)
            drive(line, gaussian(40, 0.2, 10))
            wait(line, 5)

    program = _filled(two_stage, Q[0], Q[1], n, fill=ten, schedule=schedule, leading=True)
    plain = pulse.compile(two_stage, schedule=schedule).lower(Q[0], Q[1], n)
    assert program.duration == plain.duration
    assert sum(w.filled for w in program.idle_windows) >= 2
    assert _pulses_on_a_busy_qudit(plain, program) == []


def test_two_pulses_of_a_fill_that_fuse_stay_apart_from_the_kernels():
    @pulse.kernel
    def doubled(qudit, window):
        line = get_drive_line(qudit)
        drive(line, square(20, 0.1))
        drive(line, square(20, 0.1))

    program = _kept(host, Q[0], Q[1], fill=doubled, align="start")
    assert _events(program)[3:5] == [("drive", 0, 40, 80), ("wait", 0, 80, 640)]


def test_a_fill_whose_request_is_sent_before_its_window_is_refused():
    from tests.classical import _schedule_matrix as matrix

    link = next(iter(matrix.LINKS))
    _, tau = matrix.FUNCTIONS[(link, next(iter(matrix.TAKES)))]

    @pulse.kernel
    def calling(a, b):
        da = get_drive_line(a)
        db = get_drive_line(b)
        drive(da, square(40, 0.1))
        future = tau.submit(1.0)
        drive(db, square(600, 0.1))
        sync(da, db)
        drive(da, square(40, 0.1))
        return future

    @pulse.kernel
    def submits(qudit, window):
        tau.submit(2.0)
        drive(get_drive_line(qudit), gaussian(40, 0.2, 10))

    with pytest.raises(pulse.CompilationError) as raised:
        pulse.compile(calling, schedule="asap", control_system=matrix.MACHINE).replace_idle(
            pulse.IdleReplacement(submits, threshold=100)
        ).lower(Q[0], Q[1])
    assert str(raised.value).startswith(
        "idle replacement: fill submits() sends its request to tau_controller_result() at "
        "cycle 8, outside the window it fills: a request is sent as soon as its arguments "
        "are ready"
    )
    assert raised.value.code == pulse.ErrorCode.TIMING


def test_qudits_of_another_quantum_system_are_refused():
    from tests._handles import ladder_target

    other = ladder_target(8)
    with pytest.raises(pulse.InvalidValueError, match="a qudit of another quantum system"):
        _filled(host, Q[0], Q[1], qudits=[other.qudits[0]])


def test_a_pulse_at_the_tone_written_before_the_gap_it_plays_in_leaves_the_gap_alone():
    # a's line only waits; its tone plays from b's line, written first.
    @pulse.kernel
    def tone_before(a, b):
        da = get_drive_line(a)
        db = get_drive_line(b)
        wait(db, 300)
        drive(db, square(100, 0.1), tone=da.tone)
        wait(da, 40)
        drive(db, square(600, 0.1))
        sync(da, db)
        wait(da, 40)

    program = _kept(tone_before, Q[0], Q[1], threshold=60)
    assert not any(w.filled for w in program.idle_windows if w.qudit == 0)


# -- A compilation without a rule pays nothing --------------------------------


def test_a_compilation_without_a_rule_is_the_program_it_always_was():
    plain = pulse.compile(two_lines).lower(Q[0], Q[1])
    assert type(plain.options) is CompileOptions
    filled = _compiled(two_lines, leading=True).lower(Q[0], Q[1])
    assert len(filled.schedule) == 6
    again = pulse.compile(two_lines).lower(Q[0], Q[1])
    assert again.idle_windows is None
    assert again.mlir() == plain.mlir()
    assert [(e.kind, e.line, e.start, e.end) for e in again.schedule] == [
        ("drive", 0, 360, 400),
        ("drive", 1, 0, 400),
        ("drive", 0, 400, 440),
    ]


_COLD = """
import sys
import cudaq_pulse as p
from cudaq_pulse.quantum_systems import PhysicalQudit

@p.kernel
def k(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, square(40, 0.1))
    drive(db, square(400, 0.1))
    sync(da, db)
    drive(da, square(40, 0.1))

qudits = {i: PhysicalQudit(i, 5.0e9 + 1e8 * i, 50.0, 30.0) for i in range(2)}
qs = p.quantum_system(name="cold", qudits=qudits)
p.compile(k, passes=p.compiler.DEFAULT_PASSES).lower(qs.qudits[0], qs.qudits[1]).schedule
k.lower(qs.qudits[0], qs.qudits[1]).mlir()
print("cudaq_pulse._idle" in sys.modules)
"""


def test_a_compilation_without_a_rule_does_not_load_the_module(tmp_path):
    script = tmp_path / "cold.py"
    script.write_text(_COLD)
    env = {**os.environ, "PYTHONPATH": _ROOT, "OMP_NUM_THREADS": "1"}
    result = subprocess.run(
        [sys.executable, str(script)], env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "False"


def test_a_pinned_kernel_with_replaced_windows_answers_as_the_compiled_kernel():
    # Pinned to a quantum system, as a compiled kernel is: a view of the
    # program needs what the compiled kernel's needs, and says the same.
    qs = pulse.quantum_system("transmon_surface17")
    compiled = pulse.compile(two_lines, quantum_system=qs, schedule="asap")
    filled = compiled.replace_idle(pulse.IdleReplacement(pi, threshold=100))
    with pytest.raises(TypeError) as plain_error:
        compiled.mlir()
    with pytest.raises(TypeError) as filled_error:
        filled.mlir()
    assert str(filled_error.value) == str(plain_error.value)
    program = filled.lower(qs.qudits[0], qs.qudits[1])
    assert program.idle_windows is not None


_FILL_AMPLITUDE = [0.2]


@pulse.kernel
def drifting(qudit, window):
    # A fill of constant length whose amplitude is drawn at trace time.
    import random

    drive(get_drive_line(qudit), square(40, 0.1 + 0.0 * random.random()))


def test_a_fill_whose_trace_can_differ_is_refused():
    rule = pulse.IdleReplacement(drifting, threshold=100)
    with pytest.raises(pulse.UnsupportedError, match=r"drifting\(\) calls a function"):
        pulse.compile(host).replace_idle(rule).lower(Q[0], Q[1])


@pulse.kernel
def reads_a_global(qudit, window):
    drive(get_drive_line(qudit), square(40, _FILL_AMPLITUDE[0]))


def test_a_program_left_unfilled_is_kept_only_while_the_fills_reads_hold():
    # One drive lane: every window is left alone for lanes. That depends on
    # the fill, so a change to what the fill reads compiles again.
    from cudaq_pulse.controller import DriveLine, ReadoutLine

    from tests._handles import ladder_target

    box = pulse.Controller(
        drive_lines=[DriveLine(q) for q in range(4)],
        readout_lines=[ReadoutLine(q) for q in range(4)],
    )
    qpu = ladder_target(
        4, control_system=pulse.ControlSystem(controllers=[box], max_concurrent_drives=1)
    )
    q = qpu.qudits
    rule = pulse.IdleReplacement(reads_a_global, threshold=100, leading=True)
    filled = pulse.compile(two_lines, schedule="alap_rcp").replace_idle(rule)
    first = filled.lower(q[0], q[1])
    assert not any(w.filled for w in first.idle_windows)
    assert filled.lower(q[0], q[1]) is first
    _FILL_AMPLITUDE[0] = 0.3
    try:
        assert filled.lower(q[0], q[1]) is not first
    finally:
        _FILL_AMPLITUDE[0] = 0.2


def test_an_int_subclass_is_a_threshold_in_cycles():
    import enum

    class Cycles(enum.IntEnum):
        HUNDRED = 100

    plain = _windows(host, Q[0], Q[1], threshold=100)
    assert _windows(host, Q[0], Q[1], threshold=Cycles.HUNDRED) == plain
    assert _windows(host, Q[0], Q[1], threshold=Cycles.HUNDRED + 0) == plain


@pulse.kernel(unroll_threshold=0)
def rolled_round(q, rounds: int):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(rounds):
        drive(d, square(40, 0.1))
        sync(d, r)
        wait(r, 2000)
        sync(d, r)
    drive(d, square(40, 0.1))


@pytest.mark.parametrize("schedule", _POLICIES)
def test_a_rolled_loop_of_one_round_is_filled_as_each_round_of_more(schedule):
    # A loop kept rolled at one trip has no second copy to read a sync's
    # shift per round from; its one round is filled all the same.
    filled = pulse.compile(rolled_round, schedule=schedule).replace_idle(
        pulse.IdleReplacement(echo, threshold=512)
    )
    once, twice = filled.lower(Q[0], 1), filled.lower(Q[0], 2)
    assert [(w.start, w.end, w.rounds, w.result) for w in once.idle_windows] == [
        (40, 2040, 1, "filled by echo()")
    ]
    assert [(w.start, w.end, w.rounds, w.filled) for w in twice.idle_windows] == [
        (40, 2040, 2, True)
    ]

    def drives(program):
        return [(e.start, e.end) for e in program.schedule if e.kind == "drive"]

    assert drives(once) == [(0, 40), (1020, 1060), (2040, 2080)]
    assert drives(twice)[:2] == drives(once)[:2]


def _nested_rounds(outer, inner, drive_first, unroll_threshold):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def rounds(data, ancilla):
        dd = get_drive_line(data)
        ad, ar = get_drive_line(ancilla), get_readout_line(ancilla)
        for _ in range(outer):
            if drive_first:
                drive(dd, square(40 * pulse.ns, 0.1))
            for _ in range(inner):
                drive(ad, square(40 * pulse.ns, 0.1))
                sync(dd, ad, ar)
                readout(ar, square(200 * pulse.ns, 0.05))
                sync(dd, ad, ar)

    return rounds


@pulse.kernel
def _echo_x(qudit, window):
    line = get_drive_line(qudit)
    drive(line, line.get_calibration(pulse.gates.X))


def _assert_kept_is_written_out(outer, inner, drive_first):
    qs = pulse.quantum_system("transmon_surface17")
    data, ancilla = qs.qudit("D1"), qs.qudit("X1")
    # trailing=True: a kept loop fills its last round's windows too.
    rule = pulse.IdleReplacement(_echo_x, threshold=100 * pulse.ns, qudits=[data], trailing=True)
    kept, written = (
        pulse.compile(_nested_rounds(outer, inner, drive_first, threshold))
        .replace_idle(rule)
        .lower(data, ancilla)
        for threshold in (0, 10**6)
    )
    # A written-out program pads between inner rounds with waits of its own.
    played = [
        sorted(event for event in _events(program) if event[0] != "wait")
        for program in (kept, written)
    ]
    assert played[0] == played[1]
    assert kept.duration == written.duration
    filled = [
        sum(w.rounds for w in program.idle_windows if w.filled) for program in (kept, written)
    ]
    assert filled[0] == filled[1]


@pytest.mark.parametrize("outer, drive_first", [(3, True), (1, True), (3, False)])
def test_kept_nested_rounds_are_filled_as_written_out(outer, drive_first):
    _assert_kept_is_written_out(outer, 2, drive_first)


@pytest.mark.parametrize("drive_first", [True, False])
@pytest.mark.parametrize("inner", [1, 2, 3])
@pytest.mark.parametrize("outer", [2, 3, 10])
def test_kept_nested_rounds_of_any_length_are_filled(outer, inner, drive_first):
    _assert_kept_is_written_out(outer, inner, drive_first)
