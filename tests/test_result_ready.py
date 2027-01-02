# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A backend says when each readout's result is ready (``result_ready_cycles``).

The compiler asks the backend of each controller that names one, once the
program is scheduled, and places each branch on a readout no earlier than the
cycle the backend gives for that readout and the branch's line. The
controller's feedback latency stays the least wait; a backend without the
hook, or a controller without a backend, schedules as before."""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import InvalidTypeError, backends
from cudaq_pulse.controller import DriveLine, ReadoutLine

QS = pulse.quantum_system("transmon_surface17")
A, B = QS.qudit("X1"), QS.qudit("X2")
LATENCY = 40
STRUCTURED = "cudaq-pulse.controller/2"


class _Ready:
    """A backend whose results are ready *after* cycles past each readout's
    end, by the qudit of the branch's line (``default`` for the others); it
    records the programs it is given."""

    name = "ready"

    def __init__(self, after, default=0, formats=("cudaq-pulse.controller/1",)):
        self.after = after
        self.default = default
        self.formats = formats
        self.asked = []

    def control_system(self):
        raise NotImplementedError

    def emit(self, program):
        return program

    def run(self, artifact, *, shots_count=1):
        raise NotImplementedError

    def result_ready_cycles(self, program):
        self.asked.append(program)
        events = dict(_indexed(program))
        lines = {line["line"]: line for line in program["lines"]}
        ready = {}
        for event in events.values():
            for condition in event.get("conditions") or ():
                for read in condition["readouts"]:
                    readout = events[read]
                    end = readout["start_cycles"] + readout["duration_cycles"]
                    line = lines[event["line"]]
                    qudit = line["qudit"] if "qudit" in line else line["qudits"][0]
                    ready[(read, event["line"])] = end + self.after.get(qudit, self.default)
        return ready


class _NoHook(_Ready):
    result_ready_cycles = None  # type: ignore[assignment]


def _indexed(program):
    if program["format"] != STRUCTURED:
        return [(event["index"], event) for event in program["events"]]
    found = []

    def walk(events):
        for event in events:
            found.append(event)
            walk(event.get("body") or ())

    walk(program["events"])
    return list(enumerate(found))


@pytest.fixture
def backend():
    made = {}

    def make(name, backend):
        backends.register(name, lambda: backend)
        made[name] = backend
        return backend

    yield make
    for name in made:
        backends.unregister(name)


def _system(name):
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[A.index, B.index],
                readout_lines=[A.index, B.index],
                feedback_latency_cycles=LATENCY,
                backend=name,
            )
        ]
    )


@pulse.kernel
def reset_both(a, b):
    """A readout of *a*, and on its result a drive of *a* and of *b*."""
    da, db, ra = get_drive_line(a), get_drive_line(b), get_readout_line(a)
    m = readout(ra, square(duration=100, amplitude=0.1))
    sync(ra, da, db)
    if m:
        drive(da, square(duration=20, amplitude=0.2))
        drive(db, square(duration=20, amplitude=0.2))


@pulse.kernel(unroll_threshold=0)
def rounds(a, b, n: int):
    """The conditional-reset shape of a QEC round, in a kept loop."""
    da, db, ra = get_drive_line(a), get_drive_line(b), get_readout_line(a)
    for _ in range(n):
        sync(ra, da, db)
        m = readout(ra, square(duration=100, amplitude=0.1))
        sync(ra, da, db)
        if m:
            drive(da, square(duration=20, amplitude=0.2))
        drive(db, square(duration=20, amplitude=0.2))


def _branches(program):
    """Each branch drive as (its qudit, its start after the readout it reads
    ends), in program order."""
    events = {event["index"]: event for event in program["events"]}
    found = []
    for event in program["events"]:
        if event["kind"] == "drive" and event.get("conditions"):
            (read,) = event["conditions"][0]["readouts"]
            readout = events[read]
            found.append((event["qudit"], event["start_cycles"] - readout["end_cycles"]))
    return found


def _compiled(kernel, name, *args, schedule="asap"):
    compiled = pulse.compile(
        kernel, quantum_system=QS, control_system=_system(name), schedule=schedule
    )
    return compiled.lower(A, B, *args)


def test_a_backend_named_by_a_string_enum_sets_the_branch_wait(backend):
    from enum import StrEnum

    class Name(StrEnum):
        BOX = "box"

    box = backend("box", _Ready({}, default=200))
    branches = _branches(_compiled(reset_both, Name.BOX).export_to_controller())
    assert sorted(branches) == sorted([(A.index, 200), (B.index, 200)])
    assert backends.of(pulse.Controller(backend=Name.BOX)) is box


def test_each_branch_line_waits_its_own_time(backend):
    # A's drive line may branch 100 cycles after the readout ends, B's 300:
    # each waits its own, not the longer one.
    backend("ready", _Ready({A.index: 100, B.index: 300}))
    branches = _branches(_compiled(reset_both, "ready").export_to_controller())
    assert sorted(branches) == sorted([(A.index, 100), (B.index, 300)])


@pytest.mark.parametrize(
    ("program_ghz", "controller_ghz"), [(1.5, 0.3), (1.5, 1.2), (1.8, 1.2), (2.0, 1.0)]
)
def test_a_controller_on_its_own_clock_waits_for_the_result_and_no_longer(
    backend, program_ghz, controller_ghz
):
    @pulse.kernel
    def reset(a):
        da, ra = get_drive_line(a), get_readout_line(a)
        m = readout(ra, square(duration=60, amplitude=0.1))
        sync(ra, da)
        if m:
            drive(da, square(duration=60, amplitude=0.2))

    backend("ready", _Ready({}, default=24))
    system = pulse.quantum_system("transmon_surface17", clock_ghz=program_ghz)
    controller = pulse.Controller(
        drive_lines=[A.index],
        readout_lines=[A.index],
        clock_ghz=controller_ghz,
        feedback_latency_cycles=8,
        backend="ready",
    )
    low = pulse.compile(
        reset, quantum_system=system, control_system=pulse.ControlSystem(controllers=[controller])
    ).lower(system.qudits[A.index])
    # Both in the controller's own cycles.
    assert _branches(low.export_to_controller()) == [(A.index, 24)]


@pulse.kernel
def reset_then_hold(a, b):
    """reset_both, then a long pulse on *a*: a late schedule places the
    branch on *a* well before the one on *b*."""
    da, db, ra = get_drive_line(a), get_drive_line(b), get_readout_line(a)
    m = readout(ra, square(duration=100, amplitude=0.1))
    sync(ra, da, db)
    if m:
        drive(da, square(duration=20, amplitude=0.2))
        drive(db, square(duration=20, amplitude=0.2))
    drive(da, square(duration=400, amplitude=0.1))


def test_a_late_schedule_places_the_readout_by_the_line_that_needs_it_soonest(backend):
    # Late: the readout ends as late as each line's wait lets it. A's branch
    # must start 400 cycles before the end, so A's wait (100) places the
    # readout, and B's branch, at the end, starts later than its 300.
    backend("ready", _Ready({A.index: 100, B.index: 300}))
    branches = dict(
        _branches(_compiled(reset_then_hold, "ready", schedule="alap").export_to_controller())
    )
    assert branches[A.index] == 100
    assert branches[B.index] >= 300
    # With B's wait the longer by enough, B's places it.
    backend("ready2", _Ready({A.index: 100, B.index: 900}))
    branches = dict(
        _branches(_compiled(reset_then_hold, "ready2", schedule="alap").export_to_controller())
    )
    assert branches[B.index] == 900
    assert branches[A.index] >= 100


def test_a_time_the_latency_meets_changes_nothing(backend):
    asked = backend("ready", _Ready({}, default=LATENCY - 10))
    plain = _compiled(reset_both, None).export_to_controller()
    ready = _compiled(reset_both, "ready").export_to_controller()
    assert asked.asked
    assert _branches(ready) == _branches(plain) == [(A.index, LATENCY), (B.index, LATENCY)]
    assert ready["events"] == plain["events"]


def test_without_the_hook_the_program_is_unchanged(backend):
    backend("nohook", _NoHook({A.index: 500}))
    plain = _compiled(reset_both, None)
    named = _compiled(reset_both, "nohook")
    assert named.export_to_controller()["events"] == plain.export_to_controller()["events"]
    assert named.mlir() == plain.mlir()


def test_a_kept_loop_waits_in_every_round(backend):
    # The backend reads /2: the loop's readout is one event, asked once.
    asked = backend(
        "ready", _Ready({A.index: 250}, formats=("cudaq-pulse.controller/1", STRUCTURED))
    )
    lowered = _compiled(rounds, "ready", 6)
    assert asked.asked[0]["format"] == STRUCTURED
    readouts = [e for _, e in _indexed(asked.asked[0]) if e["kind"] == "readout"]
    assert len(readouts) == 1
    assert _branches(lowered.export_to_controller()) == [(A.index, 250)] * 6
    loops = [e for e in lowered.export_to_controller(version=2)["events"] if e["kind"] == "loop"]
    assert len(loops) == 1 and loops[0]["trips"] == 6


def test_a_wrong_answer_is_refused(backend):
    class Wrong(_Ready):
        def result_ready_cycles(self, program):
            return [1, 2]

    backend("wrong", Wrong({}))
    with pytest.raises(InvalidTypeError, match="result_ready_cycles"):
        _compiled(reset_both, "wrong")


@pulse.kernel
def held_reset(a, b, hold_ns: float):
    """reset_both after a wait a float sets: each call is scheduled again."""
    da, db, ra = get_drive_line(a), get_drive_line(b), get_readout_line(a)
    wait(ra, hold_ns * pulse.ns)
    m = readout(ra, square(duration=100, amplitude=0.1))
    sync(ra, da, db)
    if m:
        drive(da, square(duration=20, amplitude=0.2))
        drive(db, square(duration=20, amplitude=0.2))


@pulse.kernel
def any_reset(a: pulse.Qudit, b: pulse.Qudit):
    """reset_both on runtime qudits: each call binds them."""
    da, db, ra = get_drive_line(a), get_drive_line(b), get_readout_line(a)
    m = readout(ra, square(duration=100, amplitude=0.1))
    sync(ra, da, db)
    if m:
        drive(da, square(duration=20, amplitude=0.2))
        drive(db, square(duration=20, amplitude=0.2))


def test_a_call_scheduled_again_is_asked_again(backend):
    # A float wait and runtime qudits schedule each call again: each call's
    # branches wait their own times.
    backend("ready", _Ready({A.index: 100, B.index: 300}))
    compiled = pulse.compile(
        held_reset, quantum_system=QS, control_system=_system("ready"), schedule="asap"
    )
    for hold in (0.0, 500.0):
        call = compiled.lower(A, B, hold)
        assert call.rescheduled
        assert sorted(_branches(call.export_to_controller())) == [(A.index, 100), (B.index, 300)]
    # Lengths a call had before take the module kept for them: its branches
    # wait as the first call's did.
    for hold in (0.0, 500.0, 0.0, 500.0, 0.0):
        call = compiled.lower(A, B, hold)
        assert sorted(_branches(call.export_to_controller())) == [(A.index, 100), (B.index, 300)]
    placed = pulse.compile(
        any_reset, quantum_system=QS, control_system=_system("ready"), schedule="asap"
    ).lower(A, B)
    assert sorted(_branches(placed.export_to_controller())) == [(A.index, 100), (B.index, 300)]


@pulse.kernel
def acquire_then_reset(a, b):
    """A probe and an acquisition of *a*, and on its result a drive of *a*."""
    da, ra = get_drive_line(a), get_readout_line(a)
    p = probe(ra, square(100, 0.05))
    m = acquire(p, 20, (square(60, 1.0), square(60, 0.0)), ((0.0, 0.0, 0.5), (1.0, 0.0, 0.0)))
    sync(ra, da)
    if m:
        drive(da, square(duration=20, amplitude=0.2))


def test_a_program_that_acquires_is_not_asked(backend):
    # Its export is refused (a backend reads it through the walk), so the
    # backend is not asked and the branch keeps the controller's latency.
    asked = backend("ready", _Ready({A.index: 500}))
    named = _compiled(acquire_then_reset, "ready")
    plain = _compiled(acquire_then_reset, None)
    assert not asked.asked
    assert named.mlir() == plain.mlir()


def _delayed(name):
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine(A.index, delay_ns=4.0), B.index],
                readout_lines=[A.index, B.index],
                feedback_latency_cycles=LATENCY,
                backend=name,
            )
        ]
    )


def test_fine_delays_survive_flat_export_and_target_data():
    from cudaq_pulse._target import export

    control = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine(A.index, delay_ns=0.125), B.index],
                readout_lines=[ReadoutLine(A.index, delay_ns=0.25)],
                max_fine_delay_ns=0.375,
            )
        ]
    )
    program = pulse.compile(reset_both, quantum_system=QS, control_system=control).lower(A, B)
    lines = program.export_to_controller(version=1)["lines"]
    assert {(line["role"], line["qudit"]): line["fine_delay_ns"] for line in lines} == {
        ("drive", A.index): 0.125,
        ("drive", B.index): 0.0,
        ("readout", A.index): 0.25,
    }
    stored = export(QS, control)["control_system"]["native"]["lines"]
    assert {(readout, qudit): delay for readout, qudit, _, _, delay in stored if delay} == {
        (False, A.index): 0.125,
        (True, A.index): 0.25,
    }


def test_a_backend_reading_both_formats_gets_the_flat_one_where_the_structured_cannot_be_written(
    backend,
):
    # Line delays: /2 cannot be written for this machine, so a backend that
    # reads /1 too is given /1 and its waits hold; one that reads only /2 is
    # not asked.
    both = backend(
        "ready",
        _Ready({A.index: 100, B.index: 300}, formats=("cudaq-pulse.controller/1", STRUCTURED)),
    )
    lowered = pulse.compile(
        reset_both, quantum_system=QS, control_system=_delayed("ready"), schedule="asap"
    ).lower(A, B)
    assert both.asked and all(p["format"] != STRUCTURED for p in both.asked)
    # A's line is later by its own delay, with a backend as without one.
    plain = dict(
        _branches(
            pulse.compile(
                reset_both, quantum_system=QS, control_system=_delayed(None), schedule="asap"
            )
            .lower(A, B)
            .export_to_controller()
        )
    )
    delay = plain[A.index] - LATENCY
    assert plain[B.index] == LATENCY and delay > 0
    assert sorted(_branches(lowered.export_to_controller())) == [
        (A.index, 100 + delay),
        (B.index, 300),
    ]
    only = backend("ready2", _Ready({A.index: 100, B.index: 300}, formats=(STRUCTURED,)))
    pulse.compile(
        reset_both, quantum_system=QS, control_system=_delayed("ready2"), schedule="asap"
    ).lower(A, B)
    assert not only.asked


def _two_controllers(name):
    from tests._handles import ladder_target

    made = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[0, 1], readout_lines=[0, 1], feedback_latency_cycles=20, backend=name
            ),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3], feedback_latency_cycles=20),
        ],
        reference_clock_ghz=0.25,
    )
    return ladder_target(4, control_system=made)


@pulse.kernel
def reset_one(a, b):
    da, ra = get_drive_line(a), get_readout_line(a)
    m = readout(ra, square(duration=40, amplitude=0.1))
    sync(ra, da)
    if m:
        drive(da, square(duration=8, amplitude=0.2))


def test_on_several_controllers_a_backend_reading_only_the_structured_format_is_not_asked(backend):
    # /2 is written for one controller: on several, a backend is given /1,
    # and one that does not read /1 is left out.
    only = backend("ready", _Ready({0: 100}, formats=(STRUCTURED,)))
    flat = backend("ready_flat", _Ready({0: 100}))
    for name in ("ready", "ready_flat"):
        qpu = _two_controllers(name)
        pulse.compile(reset_one, quantum_system=qpu, schedule="asap").lower(*qpu.qudits[:2])
    assert not only.asked
    assert flat.asked and all(p["format"] != STRUCTURED for p in flat.asked)


class _Raising(_Ready):
    def result_ready_cycles(self, program):
        raise KeyError("line 7")


def test_an_error_the_hook_raises_names_the_backend(backend):
    backend("ready", _Raising({}))
    with pytest.raises(pulse.CompilationError, match=r"backend 'ready'.*KeyError.*line 7"):
        _compiled(reset_both, "ready")


def test_a_name_is_looked_up_once_however_often_it_compiles(monkeypatch):
    # A name that no backend of this process has: the installed backends are
    # read once, not at every compile or call (a partner's system file names
    # its backend, which need not be installed where it compiles).
    from cudaq_pulse import _result_ready

    read = []
    real = backends._entry_points
    monkeypatch.setattr(backends, "_entry_points", lambda: read.append(1) or real())
    monkeypatch.setattr(_result_ready, "_NAMED", {})
    named = pulse.compile(
        reset_both, quantum_system=QS, control_system=_system("not_installed"), schedule="asap"
    )
    plain = pulse.compile(
        reset_both, quantum_system=QS, control_system=_system(None), schedule="asap"
    )
    assert named.lower(A, B).mlir() == plain.lower(A, B).mlir()
    first = len(read)
    for _ in range(5):
        pulse.compile(
            reset_both, quantum_system=QS, control_system=_system("not_installed"), schedule="asap"
        ).lower(A, B)
    assert first and len(read) == first


def test_a_backend_registered_later_is_asked(backend):
    # The lookup kept for a name is dropped when a backend is registered.
    compiled = pulse.compile(
        reset_both, quantum_system=QS, control_system=_system("ready_later"), schedule="asap"
    )
    compiled.lower(A, B)
    later = backend("ready_later", _Ready({A.index: 500}))
    pulse.compile(
        reset_both, quantum_system=QS, control_system=_system("ready_later"), schedule="asap"
    ).lower(A, B)
    assert later.asked


def test_backends_are_asked_from_one_wrapping_whichever_threads_start_it(monkeypatch):
    import threading

    from cudaq_pulse import compiler

    wrapped = []
    monkeypatch.setattr(compiler, "_ANY_BACKENDS", False)
    monkeypatch.setattr(compiler, "_wrap_concrete", lambda: wrapped.append(1))
    start = threading.Barrier(8)

    def ask():
        start.wait()
        compiler._ask_backends()

    threads = [threading.Thread(target=ask) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert wrapped == [1]


class _InstalledLater(_Ready):
    name = "installed_later"
    made: list = []

    def __init__(self):
        super().__init__({A.index: 500})
        _InstalledLater.made.append(self)


def test_a_backend_installed_while_the_process_runs_is_asked_once_get_loads_it(monkeypatch):
    # A name no backend had when a compile looked for it is looked for again
    # once backends.get() loads a backend newly installed under it.
    from importlib.metadata import EntryPoint

    from cudaq_pulse import _result_ready

    monkeypatch.setattr(backends, "_loaded", {})
    monkeypatch.setattr(_result_ready, "_NAMED", {})
    monkeypatch.setattr(backends, "_entry_points", dict)
    plain = _compiled(reset_both, None).mlir()
    assert _compiled(reset_both, "installed_later").mlir() == plain
    found = EntryPoint("installed_later", "tests.test_result_ready:_InstalledLater", backends.GROUP)
    monkeypatch.setattr(backends, "_entry_points", lambda: {"installed_later": found})
    backends.get("installed_later")
    _compiled(reset_both, "installed_later")
    assert _InstalledLater.made[-1].asked


def test_the_names_looked_up_are_bounded(monkeypatch):
    from cudaq_pulse import _result_ready

    monkeypatch.setattr(_result_ready, "_NAMED", {})
    for k in range(3 * _result_ready._NAMES_KEPT):
        pulse.compile(
            reset_both, quantum_system=QS, control_system=_system(f"missing_{k}"), schedule="asap"
        ).lower(A, B)
    assert len(_result_ready._NAMED) <= _result_ready._NAMES_KEPT
