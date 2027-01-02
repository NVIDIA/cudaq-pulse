# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""When each readout's result is ready, as the controller's backend says.

A controller that names a backend (``Controller.backend``) whose backend has
``result_ready_cycles(program)`` is asked, once the program is scheduled, when
each readout's result is ready for each line that branches on it. The
program is what ``emit`` takes: ``export_to_controller(version=2)`` when the
backend reads ``/2`` and the program is on one controller, else ``/1``, of
that controller's part on a control system of several. The answer maps
(readout event index, line index) to the cycle, on the program's clock, from
which that line may start a branch on that readout. Where a branch starts
earlier, the readout is held to a wait by line
(``PulseModule.with_result_waits``) and the program is scheduled again, until
every branch starts at or after its result: a wait only grows, so this ends.
A readout the backend leaves out, or a time the controller's feedback latency
already meets, changes nothing; a program without the hook, or without a
branch on a readout, is never asked about and stays as it was scheduled;
so is one that measures with ``pulse.probe`` and ``pulse.acquire``, which
has no export. Where ``/2`` cannot be written for the machine (a controller
off the program clock, line delays), a backend that reads ``/1`` is given
``/1``, and one that does not is not asked. Only a compile for a controller
that names a backend loads this."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ._clocks import clock_ratio
from ._errors import InvalidTypeError, InvalidValueError, _hide
from .kernel.ir_builder import CompilationError

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from ._system import Controller
    from .compiler import ScheduledKernel

# The reschedules at most before the waits are refused as not settling.
MAX_ROUNDS = 64
# The /2 format's name (``controller.FORMAT`` is /1's).
_STRUCTURED = "cudaq-pulse.controller/2"
_FLAT = "cudaq-pulse.controller/1"
# Line kinds as ``pulse.result_waits`` names them: a drive line, a readout
# line, and any other line (which every wait of a readout holds).
_KINDS = {"drive": 0, "readout": 1}
_OTHER = 2

Hook = Callable[[Mapping[str, Any]], Mapping[Any, Any]]


# What an installed backend's name loads, by name: (backends._generation
# then, the backend or None where none of that name loads). Loading one
# reads the installed packages' entry points, which a compile does once per
# name. A name none loads is looked for again after backends.register,
# unregister, or a get() that loads a backend newly installed. At most
# _NAMES_KEPT names are kept; past that the table starts again.
_NAMED: dict[str, tuple[int, Any]] = {}
_NAMES_KEPT = 64
_MISSING = object()


def _backend_of(controller: Controller) -> Any:
    """The backend *controller* holds: its object, or what its name loads
    (``None`` where none does), kept by name."""
    from . import backends

    backend = controller.backend
    if backend.__class__ is not str:
        return backend
    generation = backends._generation
    kept = _NAMED.get(backend, _MISSING)
    if kept is not _MISSING and kept[0] == generation:  # type: ignore[index]
        return kept[1]  # type: ignore[index]
    try:
        found: Any = backends.get(backend)
    except backends.BackendError:
        found = None
    if len(_NAMED) >= _NAMES_KEPT:
        _NAMED.clear()
    _NAMED[backend] = (generation, found)
    return found


def hooks(kernel: ScheduledKernel) -> list[tuple[int | None, str, Hook, int, bool]]:
    """The controllers of *kernel* whose backend says when results are
    ready: (the controller's index on a control system of several, else
    None; the backend's name; its ``result_ready_cycles``; the export
    version it reads; whether it reads ``/1``). Kept on the machine model
    until a backend is registered or unregistered."""
    from . import backends

    machine = kernel.options.machine
    generation = backends._generation
    kept = machine.__dict__.get("_ready_hooks")
    if kept is not None and kept[0] == generation:
        return kept[1]  # type: ignore[no-any-return]
    system = machine._system
    controllers: Sequence[Controller | None]
    several = system is not None and len(system.controllers) > 1
    if system is not None:
        controllers = system.controllers
    else:
        controllers = (machine.controller,)
    found = []
    for index, controller in enumerate(controllers):
        if controller is None or controller.backend is None:
            continue
        backend = _backend_of(controller)
        if backend is None:
            continue
        hook = getattr(backend, "result_ready_cycles", None)
        if hook is None:
            continue
        reads = tuple(getattr(backend, "formats", ()) or ())
        flat = _FLAT in reads
        # /2 is written for one controller; a backend that reads neither
        # format it can be given is not asked.
        version = 2 if _STRUCTURED in reads and not several else 1
        if version == 1 and not flat:
            continue
        found.append((index if several else None, backend.name, hook, version, flat))
    object.__setattr__(machine, "_ready_hooks", (generation, found))
    return found


def _program(
    kernel: ScheduledKernel, index: int | None, version: int, reads_flat: bool
) -> Mapping[str, Any] | None:
    """What the backend is given for the controller *index*: the export in
    *version*; where ``/2`` cannot be written for this machine (a controller
    off the program clock, line delays), ``/1`` when the backend reads it,
    else ``None`` (the backend is not asked)."""
    from ._errors import UnsupportedError

    try:
        return kernel.export_to_controller(controller=index, version=version)
    except UnsupportedError:
        if version == 1 or not reads_flat:
            return None
    return kernel.export_to_controller(controller=index, version=1)


def _events(events: Sequence[Mapping[str, Any]]) -> Iterator[Mapping[str, Any]]:
    """Every event of a program in order, a loop before its body (the order
    ``/2`` numbers its events by)."""
    for event in events:
        yield event
        body = event.get("body")
        if body:
            yield from _events(body)


def _indexed(program: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    """Every event of *program* by its index: ``index`` in ``/1``, its
    place in order in ``/2``."""
    if program.get("format") == _STRUCTURED:
        return dict(enumerate(_events(program["events"])))
    return {event["index"]: event for event in program["events"]}


def _qudits_of(line: Mapping[str, Any]) -> list[int]:
    qudits = line.get("qudits")
    if qudits is not None:
        return list(qudits)
    return [] if line.get("qudit") is None else [line["qudit"]]


def _readout_qudit(event: Mapping[str, Any], lines: Mapping[int, Mapping[str, Any]]) -> int:
    if event.get("qudit") is not None:
        return int(event["qudit"])
    if event.get("qudits"):
        return int(event["qudits"][0])
    return int(_qudits_of(lines[event["line"]])[0])


def _key(event: Mapping[str, Any], lines: Mapping[int, Mapping[str, Any]]) -> tuple[Any, ...]:
    """A readout event as two walks of one schedule both give it."""
    return (
        _readout_qudit(event, lines),
        int(event["start_cycles"]),
        tuple(event.get("iteration") or ()),
    )


def _ask(hook: Hook, program: Mapping[str, Any], name: str) -> Mapping[Any, Any]:
    """*hook*'s answer for *program*; an error it raises names the backend."""
    try:
        return hook(program)
    except Exception as error:
        raise CompilationError(
            f"backend {name!r}: result_ready_cycles() raised {type(error).__name__}: {error}",
            code="other",
        ) from error


def _late(
    program: Mapping[str, Any], answer: Mapping[Any, Any], name: str
) -> dict[tuple[int, int], int]:
    """Of the backend's *answer* for *program*, the (readout, line) pairs
    whose branch on that line starts before the result is ready there, with
    the cycles after the readout's end it is ready."""
    if not isinstance(answer, Mapping):
        raise InvalidTypeError(
            f"backend {name!r}: result_ready_cycles() returns the cycle each result is ready by "
            f"(readout event index, line index), got {type(answer).__name__}"
        )
    events = _indexed(program)
    starts: dict[tuple[int, int], int] = {}
    for event in events.values():
        line = event.get("line")
        if line is None or "start_cycles" not in event:
            continue
        for condition in event.get("conditions") or ():
            for read in condition.get("readouts", ()):
                key = (read, line)
                start = int(event["start_cycles"])
                if key not in starts or start < starts[key]:
                    starts[key] = start
    late = {}
    for key, ready in answer.items():
        if not (
            isinstance(key, tuple)
            and len(key) == 2
            and all(isinstance(k, int) and not isinstance(k, bool) for k in key)
            and isinstance(ready, int)
            and not isinstance(ready, bool)
        ):
            raise InvalidTypeError(
                f"backend {name!r}: result_ready_cycles() maps (readout event index, line index) "
                f"to a cycle, int to int; got {key!r}: {ready!r}"
            )
        readout = events.get(key[0])
        if readout is None or readout.get("kind") != "readout":
            raise InvalidValueError(
                f"backend {name!r}: result_ready_cycles() names event {key[0]}, which is not a "
                "readout of the program"
            )
        earliest = starts.get(key)
        if earliest is None or earliest >= ready:
            continue
        end = int(readout["start_cycles"]) + int(readout["duration_cycles"])
        late[key] = ready - end
    return late


def settled(
    kernel: ScheduledKernel,
    module: Any,
    schedule_args: Sequence[Any],
    use: Callable[[Any], None],
    asked: Sequence[tuple[int | None, str, Hook, int, bool]],
) -> Any:
    """*module*, the schedule of *kernel*, or that module scheduled again
    with its readouts held to the waits its controllers' backends give
    (see the module's docstring); *asked*: ``hooks(kernel)``. *use* makes
    *kernel* export a module."""
    if not asked or module.holds_probes():
        # A program that measures with pulse.probe and pulse.acquire has no
        # export (a backend reads it through the walk): its branches keep
        # the controller's feedback latency.
        return module
    clock = kernel.quantum_system.clock_ghz
    # By op number, the wait of each (line kind, qudit) in program cycles.
    waits: dict[int, dict[tuple[int, int], int]] = {}
    current = module
    numbered = None
    for _ in range(MAX_ROUNDS):
        use(current)
        found: list[tuple[Mapping[str, Any], dict[tuple[int, int], int]]] = []
        for index, name, hook, version, reads_flat in asked:
            program = _program(kernel, index, version, reads_flat)
            if program is None or not any(
                condition.get("readouts")
                for event in _events(program["events"])
                for condition in event.get("conditions") or ()
            ):
                continue
            late = _late(program, _ask(hook, program, name), name)
            if late:
                found.append((program, late))
        if not found:
            return current
        if numbered is None:
            numbered = module.with_result_waits({}, *schedule_args)
            if current is module:
                current = numbered
        ids = _readout_ids(current)
        grew = False
        for asked_program, late in found:
            lines = {line["line"]: line for line in asked_program["lines"]}
            indexed = _indexed(asked_program)
            # The cycles of the controller's own clock in a program cycle.
            ratio = clock_ratio(asked_program.get("clock_ghz") or clock, clock)
            for (read, line), after in late.items():
                op = ids.get(_key(indexed[read], lines))
                if op is None:
                    raise InvalidValueError(
                        f"result_ready_cycles(): readout event {read} is not one the schedule "
                        "places (its controller's own clock is not the program's?)"
                    )
                cycles = math.ceil(after / ratio)
                entry = lines[line]
                kind = _KINDS.get(entry.get("role"), _OTHER)
                held = waits.setdefault(op, {})
                for qudit in _qudits_of(entry) or [-1]:
                    if cycles > held.get((kind, qudit), 0):
                        held[(kind, qudit)] = cycles
                        grew = True
        if not grew:
            raise CompilationError(
                "a branch starts before its readout's result is ready, as the controller's "
                "backend says, after the schedule held it to that wait",
                code="limit_exceeded",
            )
        flat = {
            op: [v for (kind, qudit), cycles in sorted(held.items()) for v in (kind, qudit, cycles)]
            for op, held in waits.items()
        }
        current = module.with_result_waits(flat, *schedule_args)
    raise CompilationError(
        f"placing branches after their readouts' results did not settle after {MAX_ROUNDS} "
        "schedules",
        code="limit_exceeded",
    )


def _readout_ids(module: Any) -> dict[tuple[Any, ...], int]:
    """Each readout of *module* (numbered: ``with_result_waits``), as
    ``_key`` gives it in both walks, by its op number."""
    from .controller import _AMPLITUDES, _PARAMETERS

    found: dict[tuple[Any, ...], int] = {}
    for rolled in (False, True):
        ids: list[int] = []
        lines, events, _ = module.controller_program(
            _PARAMETERS, _AMPLITUDES, False, rolled, exportable=False, ids=ids
        )
        by_line = dict(enumerate(lines)) if isinstance(lines, list) else lines
        for position, event in enumerate(_events(events)):
            if event.get("kind") != "readout":
                continue
            index = event.get("index", position)
            if index >= len(ids) or ids[index] < 0:
                continue
            try:
                key = _key(event, _line_entries(by_line))
            except (KeyError, IndexError, TypeError):
                continue
            found.setdefault(key, ids[index])
    return found


def _line_entries(lines: Any) -> dict[int, Mapping[str, Any]]:
    """The raw walk's lines as the export's entries by index."""
    out: dict[int, Mapping[str, Any]] = {}
    for index, line in lines.items() if isinstance(lines, Mapping) else enumerate(lines):
        if isinstance(line, Mapping):
            out[index] = line
        else:
            out[index] = {"line": index, "role": line[0], "qudit": line[1]}
    return out
