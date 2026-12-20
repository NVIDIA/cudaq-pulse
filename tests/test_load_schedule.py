# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``pulse.load(schedule=)`` schedules a function as ``pulse.compile``
schedules a kernel: with the control system's links, latencies and
controllers.

Each case compiles a kernel under a policy, writes its module as another
compiler would (a function of its qudits, with nothing of the target in it),
takes the schedule off, and loads that with ``schedule=`` on the same
control system. The loaded program is the compiled one: the same schedule,
the same export for each controller, the same classical calls.
"""

from __future__ import annotations

import itertools
import re

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync

from tests._calls_kept_programs import calls_in_rounds_of_rounds
from tests.test_load import _calls, _links, events, rounds
from tests.test_per_controller_links import _device, crossing, two_rounds

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
T = "!pulse.drive_line, !pulse.tone"


def module_of(lowered, link: str | None) -> tuple[str, list[int]]:
    """The module of a lowered kernel as a function of its qudits, its link
    stated by name (none without classical calls), and the qudits in
    argument order."""
    text = lowered.mlir()
    allocated = re.findall(r"(%\w+) = pulse\.qudit_alloc \{qudit = (\d+) : i64\}", text)
    assert allocated
    text = re.sub(r"^ *%\w+ = pulse\.qudit_alloc .*\n", "", text, flags=re.M)
    arguments = ", ".join(f"{name}: !pulse.qudit" for name, _ in allocated)
    assert "func.func @main()" in text
    text = text.replace("func.func @main()", f"func.func @main({arguments})")
    text = re.sub(r" \{frequency_hz = [^}]*\}", "", text)
    if link is None:
        return text, [int(index) for _, index in allocated]
    text, found = re.subn(
        r"classical\.links = \{.*?\}\}, ",
        f'classical.links = {{"0" = {{name = "{link}"}}}}, ',
        text,
        count=1,
    )
    assert found
    return text, [int(index) for _, index in allocated]


def unscheduled(text: str) -> str:
    """*text* without its schedule: no start, duration or period on any
    operation, and its function not marked scheduled."""
    assert "pulse.schedule_state = #pulse.schedule_state<timed>" in text
    text = text.replace("pulse.schedule_state = #pulse.schedule_state<timed>", "")
    text = re.sub(r"attributes \{\s*,?\s*\}", "", text)
    text = re.sub(r"duration_cycles = \d+ : i64, ", "", text)
    text = re.sub(r"period_cycles = array<i64: [^>]*>, ", "", text)
    text = re.sub(r",? ?start_cycles = \d+ : i64", "", text)
    text = text.replace(" <{}>", "")
    assert "start_cycles" not in text and "duration_cycles" not in text
    return text


def seen(program, controllers: tuple[int, ...]) -> list:
    """What is compared of a program: its schedule, and the export of each
    controller it plays on (of the program, on one controller)."""
    if not controllers:
        return [list(program.schedule), events(program), _calls(program)]
    parts = [program.export_to_controller(controller=k) for k in controllers]
    return [
        list(program.schedule),
        [(part["events"], part["calls"], part["links"]) for part in parts],
    ]


def _one_controller():
    system = pulse.quantum_system("transmon_surface17")
    return system, _links(), rounds, "host", ()


def _shared_link():
    return _device(False), None, two_rounds, "decoder", (0, 1)


def _per_controller_link():
    return _device(True), None, two_rounds, "decoder", (0, 1)


def _answer_crosses_controllers():
    return _device(False), None, crossing, "decoder", (0, 1)


CASES = (_one_controller, _shared_link, _per_controller_link, _answer_crosses_controllers)


def compiled_and_text(case, policy):
    qpu, machine, kernel, link, controllers = case()
    compiled = pulse.compile(
        kernel, quantum_system=qpu, control_system=machine, schedule=policy
    ).lower(qpu.qudits[0], qpu.qudits[2])
    text, indices = module_of(compiled, link)
    return compiled, text, [qpu.qudits[i] for i in indices], machine, controllers


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["shared_link-asap"])
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__.strip("_"))
def test_a_module_scheduled_on_load_is_the_compiled_program(case, policy):
    compiled, text, qudits, machine, controllers = compiled_and_text(case, policy)
    loaded = pulse.load(
        unscheduled(text), entry="main", qudits=qudits, control_system=machine, schedule=policy
    )
    assert loaded.options.schedule == policy
    assert seen(loaded, controllers) == seen(compiled, controllers)
    # And the module as it was scheduled loads to the same, without schedule=.
    as_written = pulse.load(text, entry="main", qudits=qudits, control_system=machine)
    assert seen(as_written, controllers) == seen(compiled, controllers)


GATE = f"""
  func.func private @gate16(%d: !pulse.drive_line, %t: !pulse.tone) -> ({T}) attributes
      {{pulse.length_cycles = 16 : i64, pulse.schedule_state = #pulse.schedule_state<timed>}} {{
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}> :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return %d1, %t1 : {T}
  }}
"""


def with_calls(text: str) -> str:
    """*text*, not scheduled, with each of its drives (all one 16-cycle
    pulse) as a call of a function that holds that drive."""
    text, found = re.subn(
        r"= pulse\.drive (%[\w#]+), %[\w#]+, (%[\w#]+) : "
        r"!pulse\.drive_line, !pulse\.waveform, !pulse\.tone -> !pulse\.drive_line, !pulse\.tone",
        rf"= pulse.call @gate16(\1, \2) : ({T}) -> ({T})",
        text,
    )
    assert found
    assert text.count("  func.func @main(") == 1
    return text.replace("  func.func @main(", GATE + "  func.func @main(", 1)


@pytest.mark.parametrize("policy", POLICIES)
def test_calls_beside_classical_calls_are_placed_as_their_drives_are(policy):
    """A program that takes an answer and branches on it, its drives applied
    as calls: the calls are placed where the drives are."""
    compiled, text, qudits, machine, controllers = compiled_and_text(_one_controller, policy)
    loaded = pulse.load(
        with_calls(unscheduled(text)),
        entry="main",
        qudits=qudits,
        control_system=machine,
        schedule=policy,
    )
    assert seen(loaded, controllers) == seen(compiled, controllers)


def with_drives(text: str) -> str:
    """*text*, not scheduled, with each of its drives a 16-cycle pulse of
    a fixed amplitude: what ``with_calls`` applies as a call, in place."""
    shape = (
        "%n16 = arith.constant 16 : i64\n    %half = arith.constant 0.5 : f64\n"
        "    %none = arith.constant 0.0 : f64\n"
        "    %w16 = pulse.square %n16, %half, %none : i64, f64, f64 -> !pulse.waveform\n    "
    )
    text, found = re.subn(
        r"= pulse\.drive (%[\w#]+), %[\w#]+, (%[\w#]+) : ",
        r"= pulse.drive \1, %w16, \2 : ",
        text,
    )
    assert found
    head = re.search(r"  func\.func @main\([^\n]*\n    ", text)
    assert head
    return text[: head.end()] + shape + text[head.end() :]


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "case",
    (_shared_link, _per_controller_link, _answer_crosses_controllers),
    ids=lambda case: case.__name__.strip("_"),
)
def test_calls_on_several_controllers_are_placed_as_their_drives_are(case, policy):
    """On several controllers, with a shared link, a link per controller and
    an answer that crosses controllers: the program whose drives are calls
    is the program with a drive of the definition's in the place of each.
    These controllers share no reference clock, so their starts are known to
    a cycle of their own: under resource limits each drive of a call waits on
    a lane the other controller held last as a drive in place does."""
    _, text, qudits, machine, controllers = compiled_and_text(case, policy)
    bare = unscheduled(text)
    loaded = [
        pulse.load(form, entry="main", qudits=qudits, control_system=machine, schedule=policy)
        for form in (with_calls(bare), with_drives(bare))
    ]
    assert seen(loaded[0], controllers) == seen(loaded[1], controllers)


def test_a_schedule_for_a_scheduled_function_is_refused_with_classical_calls_too():
    _, text, qudits, machine, _ = compiled_and_text(_one_controller, "alap")
    with pytest.raises(pulse.CompilationError, match="main is scheduled already and schedule="):
        pulse.load(text, entry="main", qudits=qudits, control_system=machine, schedule="alap")


@pulse.kernel(loop_exit="run_out")
def flip_until_zero(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        drive(d, square(16, 0.5))
        sync(d, r)
        m = readout(r, square(100, 0.05))
        sync(d, r)
        if not m:
            break
        drive(d, square(16, 0.5))
        sync(d, r)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_loop_that_runs_out_its_budget_is_scheduled_with_calls_in_its_round(policy):
    """A loop that is left at run time and runs out its budget
    (``loop_exit="run_out"``) is one loop whose rounds branch on whether it
    has been left. With its drives applied as calls, one of them in the
    branch on the readout, the calls are placed where the drives are: by
    ``load(schedule=)``, which writes them out, and by the schedule on the
    module, which keeps them."""
    import dataclasses

    from cudaq_pulse._loops import schedule_of
    from cudaq_pulse._native import _cudaq_pulse_native as native
    from cudaq_pulse.compiler import ScheduledEvent

    system = pulse.quantum_system("transmon_surface17")
    compiled = pulse.compile(flip_until_zero, quantum_system=system, schedule=policy).lower(
        system.qudits[0], 6
    )
    text, indices = module_of(compiled, None)
    assert indices == [0]
    calls = with_calls(unscheduled(text))

    loaded = pulse.load(calls, entry="main", qudits=[system.qudits[0]], schedule=policy)
    assert len(compiled.schedule) == 18
    assert list(loaded.schedule) == list(compiled.schedule)

    module = native.MLIRPipeline().parse_to_module(calls)
    module.schedule(policy)
    module.run_passes(["pulse-verify"])
    assert list(schedule_of(module.event_tree(10_000), ScheduledEvent)) == [
        dataclasses.replace(event, qudit=-1) for event in compiled.schedule
    ]


@pulse.classical(max_latency_ns=400, latency_mode="blocking", link="host")
def waited_for(bits: pulse.Bits) -> pulse.Length[pulse.Bits, 1]:
    return pulse.Bits([bits[0]])


@pulse.kernel
def syncs_after_an_answer(a, c):
    ro = get_readout_line(a)
    da = get_drive_line(a)
    dc = get_drive_line(c)
    for _ in range(2):
        drive(da, square(16, 0.5))
        sync(da, ro)
        m = readout(ro, square(100, 0.05))
        fix = waited_for.submit([m]).result()
        sync(dc, ro)
        if fix[0]:
            drive(dc, square(16, 0.5))
        sync(da, dc)


D, R, TONE = "!pulse.drive_line", "!pulse.readout_line", "!pulse.tone"
TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
# Functions that only sync the two lines they take.
SYNCS = f"""
  func.func private @sync_dr(%d: {D}, %r: {R}) -> ({D}, {R}) attributes
      {{pulse.length_cycles = 0 : i64, {TIMED}}} {{
    %s:2 = pulse.sync %d, %r : {D}, {R} -> {D}, {R}
    return %s#0, %s#1 : {D}, {R}
  }}
  func.func private @sync_dd(%d: {D}, %e: {D}) -> ({D}, {D}) attributes
      {{pulse.length_cycles = 0 : i64, {TIMED}}} {{
    %s:2 = pulse.sync %d, %e : {D}, {D} -> {D}, {D}
    return %s#0, %s#1 : {D}, {D}
  }}
"""
# A function that drives a line and then syncs it with a readout line.
DRIVE_THEN_SYNC = f"""
  func.func private @drive_then_sync(%d: {D}, %r: {R}, %t: {TONE}) -> ({D}, {R}, {TONE}) attributes
      {{pulse.length_cycles = 16 : i64, {TIMED}}} {{
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}> :
          {D}, !pulse.waveform, {TONE} -> {D}, {TONE}
    %s:2 = pulse.sync %d1, %r : {D}, {R} -> {D}, {R}
    return %s#0, %s#1, %t1 : {D}, {R}, {TONE}
  }}
"""


def _syncs_as_calls(text: str) -> str:
    """*text*, not scheduled, with every sync as a call of a function that
    only syncs its two lines, and every drive as a call."""
    text = with_calls(text)
    for name, other, count in (("sync_dr", R, 2), ("sync_dd", D, 1)):
        text, found = re.subn(
            rf"= pulse\.sync (%[\w#]+), (%[\w#]+) : {D}, {other} -> {D}, {other}",
            rf"= pulse.call @{name}(\1, \2) : ({D}, {other}) -> ({D}, {other})",
            text,
        )
        assert found == count
    return text.replace("  func.func @main(", SYNCS + "  func.func @main(", 1)


def _a_drive_and_its_sync_as_one_call(text: str) -> str:
    """*text*, not scheduled, with the round's first drive and the sync
    after it as one call of a function that holds both."""
    pair = re.search(
        rf"(%\w+), (%\w+) = pulse\.drive (%[\w#]+), %[\w#]+, (%[\w#]+) : "
        rf"{D}, !pulse\.waveform, {TONE} -> {D}, {TONE}\n"
        rf"( *)(%\w+):2 = pulse\.sync \1, (%[\w#]+) : {D}, {R} -> {D}, {R}\n",
        text,
    )
    assert pair
    _, tone, line, tone_in, pad, made, readout_line = pair.groups()
    types = f"({D}, {R}, {TONE})"
    text = text.replace(
        pair.group(0),
        f"{pad}{made}:3 = pulse.call @drive_then_sync({line}, {readout_line}, {tone_in})"
        f" : {types} -> {types}\n",
    )
    text = re.sub(re.escape(tone) + r"\b(?!_)", f"{made}#2", text)
    return text.replace("  func.func @main(", DRIVE_THEN_SYNC + "  func.func @main(", 1)


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("form", [_syncs_as_calls, _a_drive_and_its_sync_as_one_call])
def test_a_sync_a_call_runs_after_an_answer_waited_for_is_listed_as_the_sync_in_place(form, policy):
    """An answer waited for as long as it takes opens a segment, and a sync
    after it is listed no earlier than that segment starts. The same holds
    where the sync is in a function a call runs, alone or after a drive:
    the calls are placed where the operations are, and the two formats of
    the controller export are those of the compiled program."""
    system = pulse.quantum_system("transmon_surface17")
    machine = _links()
    compiled = pulse.compile(
        syncs_after_an_answer, quantum_system=system, control_system=machine, schedule=policy
    ).lower(system.qudits[0], system.qudits[2])
    text, indices = module_of(compiled, "host")
    calls = form(unscheduled(text))
    loaded = pulse.load(
        calls,
        entry="main",
        qudits=[system.qudits[i] for i in indices],
        control_system=machine,
        schedule=policy,
    )
    assert seen(loaded, ()) == seen(compiled, ())
    for version in (1, 2):
        assert loaded.export_to_controller(version=version) == compiled.export_to_controller(
            version=version
        )
    flat = loaded.export_to_controller(version=1)
    starts = [segment["start_cycles"] for segment in flat["segments"]]
    syncs = [event for event in flat["events"] if event["kind"] == "sync"]
    assert len(starts) == 3 and len(syncs) == 6
    assert all(event["start_cycles"] >= starts[event["segment"]] for event in syncs)
    # The sync after each answer stands where its segment starts.
    assert [event["start_cycles"] for event in syncs[1::3]] == starts[1:]


@pulse.classical(max_latency_ns=400, link="host")
def taken_late(bits: pulse.Bits) -> pulse.Length[pulse.Bits, 1]:
    return pulse.Bits([bits[0]])


@pulse.kernel(unroll_threshold=0)
def drives_in_a_loop_after_an_answer_waited_for(a, c):
    ro = get_readout_line(a)
    da = get_drive_line(a)
    dc = get_drive_line(c)
    late = taken_late.submit([readout(ro, square(100, 0.05))])
    sync(da, ro)
    fix = waited_for.submit([readout(ro, square(100, 0.05))]).result()
    for _ in range(6):
        drive(da, square(16, 0.5))
        drive(dc, square(16, 0.5))
    if late.result()[0]:
        drive(dc, square(16, 0.5))
    if fix[0]:
        drive(da, square(16, 0.5))


@pytest.mark.parametrize("policy", POLICIES)
def test_calls_in_a_kept_loop_after_an_answer_waited_for_are_placed_as_their_drives_are(policy):
    """A loop kept rolled after an answer waited for as long as it takes,
    its drives applied as calls, on a link of one slot that also holds a
    request whose answer is taken after the loop. The calls are placed where
    the drives are: the same schedule, the same classical calls, and the
    same link rows, each request counted in the slot until its answer is
    due."""
    from cudaq_pulse.classical import Link

    system = pulse.quantum_system("transmon_surface17")
    machine = pulse.ControlSystem(links={"host": Link(fixed_ns=50, feedback_ns=100, slots=1)})
    compiled = pulse.compile(
        drives_in_a_loop_after_an_answer_waited_for,
        quantum_system=system,
        control_system=machine,
        schedule=policy,
    ).lower(system.qudits[0], system.qudits[2])
    text, indices = module_of(compiled, "host")
    calls = with_calls(unscheduled(text))
    loaded = pulse.load(
        calls,
        entry="main",
        qudits=[system.qudits[i] for i in indices],
        control_system=machine,
        schedule=policy,
    )
    assert seen(loaded, ()) == seen(compiled, ())
    assert loaded.classical_report() == compiled.classical_report()
    usage = loaded.controller_usage
    assert usage == compiled.controller_usage
    (link,) = usage.links
    assert (link.calls_per_shot, link.peak_slots_used, link.slots) == (2, 1, 1)
    assert usage.within_limits


@pytest.mark.pairwise
@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
@pytest.mark.parametrize("penalty", (1, 2, 3, 5))
@pytest.mark.parametrize("drives", (1, 2))
def test_calls_on_a_grid_keep_the_switch_penalty_as_their_drives_do(drives, penalty, policy):
    """One controller whose clock gives a grid of 4 cycles, a line switch
    penalty that is not a multiple of it, and one or two drives at once:
    a loop kept rolled whose drives alternate two lines, its drives applied
    as calls. A call takes its lanes at a start on the grid, so the calls
    are placed where the drives are, and no drive starts on a lane sooner
    than the penalty after a drive on another line ends."""
    from cudaq_pulse.classical import Link

    system = pulse.quantum_system("transmon_surface17")
    machine = pulse.ControlSystem(
        links={"host": Link(fixed_ns=50, feedback_ns=100)},
        controllers=[pulse.Controller(clock_ghz=0.5)],
        max_concurrent_drives=drives,
        line_switch_penalty_cycles=penalty,
    )
    compiled = pulse.compile(
        drives_in_a_loop_after_an_answer_waited_for,
        quantum_system=system,
        control_system=machine,
        schedule=policy,
    ).lower(system.qudits[0], system.qudits[2])
    text, indices = module_of(compiled, "host")
    loaded = pulse.load(
        with_calls(unscheduled(text)),
        entry="main",
        qudits=[system.qudits[i] for i in indices],
        control_system=machine,
        schedule=policy,
    )
    assert seen(loaded, ()) == seen(compiled, ())
    assert loaded.controller_usage == compiled.controller_usage
    if drives == 1:
        placed = sorted(
            (event.start_cycles, event.start_cycles + event.duration_cycles, event.line)
            for event in loaded.schedule
            if event.kind == "drive"
        )
        assert all(
            later >= end + penalty
            for (_, end, line), (later, _, other) in itertools.pairwise(placed)
            if line != other
        )


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("outer", (3, 4, 40))
def test_calls_in_rounds_of_rounds_load_under_resource_limits(outer, policy):
    """Rounds of rounds with a call of a function of two drives at once in
    each, loaded on a control system that runs two drives at once. Placed
    from the end, the first call would start before time zero; the program
    fits, and loads under every policy with the schedule the pass on the
    module gives, its calls written out."""
    from cudaq_pulse._native import _cudaq_pulse_native as native

    system = pulse.quantum_system("transmon_surface17")
    machine = pulse.ControlSystem(max_concurrent_drives=2, max_concurrent_readouts=1)
    text = calls_in_rounds_of_rounds(outer)
    loaded = pulse.load(
        text, entry="kernel", qudits=system.qudits[:4], control_system=machine, schedule=policy
    )
    listed = [(e.kind, e.start_cycles, e.duration_cycles) for e in loaded.schedule]
    assert len(listed) == outer * 5 * 5 + 11
    assert min(start for _, start, _ in listed) == 0
    # Past the lanes, asap and alap load as rcp and alap_rcp place the module.
    placed = loaded.options.schedule
    module = native.MLIRPipeline().parse_to_module(text)
    limits = {"max_drives": 2, "max_readouts": 1} if "rcp" in placed else {}
    module.schedule(placed, **limits)
    module.run_passes(["pulse-verify", "pulse-expand-calls"])
    assert listed == [(kind, start, cycles) for kind, _, _, start, cycles in module.events()]
    if "rcp" in placed:
        edges = sorted(
            edge
            for kind, start, cycles in listed
            if kind == "drive"
            for edge in ((start, 1), (start + cycles, -1))
        )
        most = now = 0
        for _, step in edges:
            now += step
            most = max(most, now)
        assert most == 2


@pytest.mark.parametrize("policy", POLICIES)
def test_a_function_loaded_with_a_schedule_keeps_no_mark_and_no_call(policy):
    """``load(schedule=)`` hands the pass the entry with the functions its
    calls run beside it, marked as the one whose calls are written out once
    they are placed. The mark is the loader's own: the loaded program has
    none, in its module or its export, and holds no
    call, so its schedule is a tree of its own events alone."""
    compiled, text, qudits, machine, _ = compiled_and_text(_one_controller, policy)
    loaded = pulse.load(
        with_calls(unscheduled(text)),
        entry="main",
        qudits=qudits,
        control_system=machine,
        schedule=policy,
    )
    for program in (loaded, compiled):
        assert "loaded_entry" not in str(program.export_to_controller())
        # Past the events it lists, the native module gives the schedule as a
        # tree: one part, the events, with no part for functions that calls
        # run. ScheduledKernel.schedule and .duration read that part alone.
        tree = program._module.event_tree(0)
        assert type(tree) is not list and len(tree) == 1
    assert list(loaded.schedule) == list(compiled.schedule)
    assert loaded.duration == compiled.duration


@pulse.kernel
def two_drives_at_once(a, c):
    drive(get_drive_line(a), square(16, 0.5))
    drive(get_drive_line(c), square(16, 0.5))


def _one_drive_at_once(drives: int | None, clock_ghz: float):
    return pulse.ControlSystem(
        controllers=[pulse.Controller(clock_ghz=clock_ghz)], max_concurrent_drives=drives
    )


def exports(program) -> list:
    """Export /1 and /2 of *program*, or the error that refuses one: /2 is
    written only for a controller on the program clock."""
    seen = []
    for version in (1, 2):
        try:
            seen.append(program.export_to_controller(version=version))
        except pulse.UnsupportedError as error:
            seen.append(str(error))
    return seen


# A controller with a clock of its own (a grid of 4 program cycles), and one
# on the program clock of 2 GHz, for which export /2 is written.
CLOCKS = (0.5, 2.0)


@pytest.mark.parametrize("clock_ghz", CLOCKS)
@pytest.mark.parametrize("calls", (False, True), ids=("in_place", "as_calls"))
@pytest.mark.parametrize(("policy", "placed"), (("asap", "rcp"), ("alap", "alap_rcp")))
def test_asap_or_alap_past_a_concurrency_limit_loads_placed_by_the_limits(
    policy, placed, calls, clock_ghz
):
    """Two drives at once on a control system that plays one: compile places
    them one after the other under the policy that keeps the limit, and
    names it. ``load(schedule=)`` does the same, with the drives in place
    and as calls."""
    system = pulse.quantum_system("transmon_surface17")
    machine = _one_drive_at_once(1, clock_ghz)
    compiled = pulse.compile(
        two_drives_at_once, quantum_system=system, control_system=machine, schedule=policy
    ).lower(system.qudits[0], system.qudits[2])
    assert compiled.options.schedule == placed
    assert [event.start_cycles for event in compiled.schedule] == [0, 16]
    text, indices = module_of(compiled, None)
    text = unscheduled(text)
    loaded = pulse.load(
        with_calls(text) if calls else text,
        entry="main",
        qudits=[system.qudits[i] for i in indices],
        control_system=machine,
        schedule=policy,
    )
    assert loaded.options.schedule == placed
    assert list(loaded.schedule) == list(compiled.schedule)
    assert loaded.duration == compiled.duration
    assert isinstance(exports(compiled)[1], dict) == (clock_ghz == 2.0)
    assert exports(loaded) == exports(compiled)
    assert loaded.controller_usage == compiled.controller_usage


@pytest.mark.parametrize("clock_ghz", CLOCKS)
@pytest.mark.parametrize("calls", (False, True), ids=("in_place", "as_calls"))
@pytest.mark.parametrize("policy", ("asap", "alap"))
def test_asap_or_alap_within_the_limits_loads_as_it_places(policy, calls, clock_ghz):
    """The same two drives on a control system that plays two at once, or
    states no limit: asap and alap place them together, and ``load`` keeps
    the policy it was given."""
    system = pulse.quantum_system("transmon_surface17")
    for drives in (2, None):
        machine = _one_drive_at_once(drives, clock_ghz)
        compiled = pulse.compile(
            two_drives_at_once, quantum_system=system, control_system=machine, schedule=policy
        ).lower(system.qudits[0], system.qudits[2])
        assert compiled.options.schedule == policy
        assert [event.start_cycles for event in compiled.schedule] == [0, 0]
        text, indices = module_of(compiled, None)
        text = unscheduled(text)
        loaded = pulse.load(
            with_calls(text) if calls else text,
            entry="main",
            qudits=[system.qudits[i] for i in indices],
            control_system=machine,
            schedule=policy,
        )
        assert loaded.options.schedule == policy
        assert list(loaded.schedule) == list(compiled.schedule)
        assert exports(loaded) == exports(compiled)


# One drive at once (max_concurrent_drives=1), on a control system with a
# controller and on one with none; as given, and as the quantum system's own.
LIMITED = {
    "controller": lambda: _one_drive_at_once(1, 2.0),
    "no_controllers": lambda: pulse.ControlSystem(max_concurrent_drives=1),
}

# The policy each policy places two drives at once by, and their starts, with
# a controller or without: asap and alap fall back to the policies that keep
# to the limit.
PLACED = {
    "asap": ("rcp", [0, 16]),
    "alap": ("alap_rcp", [0, 16]),
    "rcp": ("rcp", [0, 16]),
    "alap_rcp": ("alap_rcp", [0, 16]),
}


# The cases beside the pairs each catch a fault the pairs miss.
@pytest.mark.pairwise(keep=["controller-asap-the_systems_own"])
@pytest.mark.parametrize("own", (False, True), ids=("given", "the_systems_own"))
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("limited", LIMITED)
def test_load_places_past_a_limit_as_compile_does_with_and_without_a_controller(
    limited, policy, own
):
    """Scheduled on load, two drives at once on a control system that plays
    one are placed as compile places them for that control system, with a
    controller or without: asap and alap fall back to rcp and alap_rcp, and
    rcp and alap_rcp keep to the limit."""
    machine = LIMITED[limited]()
    system = pulse.quantum_system("transmon_surface17")
    given = {"control_system": machine}
    if own:
        system = system.replace(control_system=machine)
        given = {}
    compiled = pulse.compile(
        two_drives_at_once, quantum_system=system, schedule=policy, **given
    ).lower(system.qudits[0], system.qudits[2])
    placed, starts = PLACED[policy]
    assert compiled.options.schedule == placed
    assert [event.start_cycles for event in compiled.schedule] == starts
    text, indices = module_of(compiled, None)
    loaded = pulse.load(
        unscheduled(text),
        entry="main",
        qudits=[system.qudits[i] for i in indices],
        schedule=policy,
        **given,
    )
    assert loaded.options.schedule == placed
    assert list(loaded.schedule) == list(compiled.schedule)


@pytest.mark.parametrize("limited", LIMITED)
def test_a_schedule_past_a_limit_is_refused_where_compile_holds_to_it(limited):
    """Two drives at once, scheduled as written: refused on the control
    system with a controller and on the one without, which check the limit
    as they check a compiled program; compile holds asap to it on both."""
    machine = LIMITED[limited]()
    system = pulse.quantum_system("transmon_surface17")
    free = pulse.compile(two_drives_at_once, quantum_system=system, schedule="asap").lower(
        system.qudits[0], system.qudits[2]
    )
    text, indices = module_of(free, None)
    qudits = [system.qudits[i] for i in indices]
    with pytest.raises(pulse.controller.ControllerLimitError) as refused:
        pulse.load(text, entry="main", qudits=qudits, control_system=machine)
    assert (
        "2 drives play at once from cycle 0; the control system plays at most 1 "
        "(max_concurrent_drives)" in str(refused.value)
    )
    compiled = pulse.compile(
        two_drives_at_once, quantum_system=system, control_system=machine, schedule="asap"
    ).lower(system.qudits[0], system.qudits[2])
    assert compiled.options.schedule == "rcp"
    assert [event.start_cycles for event in compiled.schedule] == [0, 16]


@pulse.kernel
def _drives_twice(q):
    d = get_drive_line(q)
    drive(d, square(8, 0.1))
    drive(d, square(8, 0.2))


def _with_a_sync_of_one_line(text: str) -> str:
    """*text* with a sync of the drive line alone before its second drive."""
    drives = list(re.finditer(r"= pulse\.drive (%[\w#]+), ", text))
    assert len(drives) == 2
    second = drives[1]
    line = second.group(1)
    start = text.rfind("\n", 0, second.start()) + 1
    pad = re.match(r" *", text[start:]).group(0)
    synced = f"{pad}%one_line = pulse.sync {line} : {D} -> {D}\n"
    body = text[start:].replace(f"pulse.drive {line}, ", "pulse.drive %one_line, ", 1)
    return text[:start] + synced + body


@pytest.mark.parametrize("policy", POLICIES)
def test_a_loaded_sync_of_one_line_holds_nothing_back(policy):
    # A sync of the one line read from MLIR text schedules as the kernel,
    # which has none, and leaves no record of a sync for a backend to walk.
    qpu = pulse.quantum_system("transmon_surface17")
    machine = pulse.ControlSystem(controllers=[pulse.Controller(cycles_per_timestep=4)])
    q = qpu.qudits[0]
    kernel = pulse.compile(
        _drives_twice, quantum_system=qpu, control_system=machine, schedule=policy
    ).lower(q)
    bare = pulse.compile(
        _drives_twice, quantum_system=qpu, control_system=machine, schedule=policy, passes=()
    ).lower(q)
    text, _ = module_of(kernel, None)
    text = _with_a_sync_of_one_line(unscheduled(text))
    loaded = pulse.load(text, entry="main", qudits=[q], control_system=machine, schedule=policy)
    starts = [e[2] for e in events(kernel)]
    assert starts == [0, 8]
    assert [e[2] for e in events(loaded)] == starts == [e[2] for e in events(bare)]
    assert list(loaded.schedule) == list(kernel.schedule)
    # No record of a sync in what a backend walks.
    for program in (loaded, kernel):
        exported = program.export_to_controller(version=2)
        assert all(e["kind"] != "sync" for e in exported["events"])
