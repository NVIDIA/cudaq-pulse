# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``cudaq_pulse.load``: a scheduled function of the Pulse dialect that
another compiler built, as a compiled program."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, cast

from ._dialect_source import DIALECT_SOURCE
from ._errors import PulseError, _hide, _short_traceback

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from ._device import Qudit
    from ._system import Controller, ControlSystem
    from .compiler import ScheduledKernel


class _NoTrace:
    """What the clock plan sets on a tracing builder: a loaded function is
    already traced, and only its coupling lines read the plan's grids from
    it (``kernel._coupling.place_loaded_lines``)."""

    line_grid: Any = None
    wait_grid: Any = None
    wait_grids: Any = None
    sample_rate: Any = None
    sample_rate_of: Any = None
    tracer: Any = None

    def limit_cycles(self, count: int) -> None:
        pass


def _past_the_longest_program(error: Exception, code: str) -> Exception:
    """The error of a failed schedule or check: where the program is
    longer than a controller's longest program, the line that says so, as
    ``compile`` gives it; else the whole text, of *code*."""
    from ._errors import CompilationError

    text = str(error)
    at = text.find("'s max_program_duration of ")
    if at < 0:
        return CompilationError(text, code=code)
    at = text.rfind("kernel '", 0, at)
    return CompilationError(text[at:].partition("\n")[0], code="limit_exceeded")


def load(
    module: str | bytes,
    /,
    *,
    entry: str,
    qudits: Sequence[Qudit],
    control_system: ControlSystem | Controller | None = None,
    classical: Sequence[Any] = (),
    links: Mapping[int | str, str] | None = None,
    schedule: str | None = None,
    values: Mapping[str, float] | None = None,
) -> ScheduledKernel:
    """The compiled program of *entry*, a scheduled function of *module*.

    Example::

        import cudaq_pulse as pulse

        @pulse.kernel
        def excite(q: pulse.Qudit):
            drive(get_drive_line(q), square(40 * pulse.ns, 0.3))

        q = pulse.quantum_system("transmon_surface17").qudits[0]
        program = excite.lower(q)
        # The generic module takes q as an argument, as q is annotated
        # pulse.Qudit. The bound call allocates it.
        text = program.generic.mlir()
        restored = pulse.load(text, entry="main", qudits=[q])
        print(pulse.simulate(restored).level_population(1))

    *module* is the assembly or the bytecode of an MLIR module of the Pulse
    dialect, written by any compiler. *entry* names a function in it that
    takes its values and one ``!pulse.qudit`` per qudit it plays on, gets
    its lines from the qudits (``pulse.get_drive_line``,
    ``pulse.get_readout_line``) and is scheduled: every timed operation has
    its ``start_cycles`` and
    ``duration_cycles``, in cycles of the quantum system's clock, and the
    function is marked ``pulse.schedule_state = #pulse.schedule_state<timed>``.
    A call in it states its start (``pulse.start_cycles``) and is written in
    place. A module that states its clock
    (``pulse.control_system`` with ``clock_period_fs``) must state the
    quantum system's.

    Bytecode holds an operation's properties by position, in the shape of
    the writer's copy of the dialects, so it is read only with the dialect
    source that wrote it. A writer states that source in the bytecode's
    producer string, as ``cudaq-pulse-dialects=<source>``, as this package
    and ``cudaq-pulse-opt`` do, and bytecode that
    states another source than this build's is refused
    (``CompilationError``): give the module as assembly, which holds
    properties by name. Two sources are the same when their digests and the
    major and minor of their LLVM versions are: a writer built with another
    patch release of the same LLVM minor writes bytecode this build reads. A
    stated source that is not such a version, a hyphen and a digest is
    refused.
    Assembly states no source, and bytecode that states none is read as it
    is given.

    *qudits* gives, for each ``!pulse.qudit`` argument in order, the qudit
    of the quantum system it plays on; their quantum system is the
    program's. The lines get that system's frequencies. *control_system* is
    as for ``compile``; without it, the quantum system's own control system
    is used.

    A value argument is an ``f64`` or an ``i64`` that the module names in
    its ``pulse.param_names``, a list of one name per value argument in
    argument order, so that one function loads with any numbers. *values*
    gives each by its name (``values={"amplitude": 0.25}``): a value not
    given, a name the function does not take, a float for an ``i64``, or a
    number that is not real and finite is refused. The function passes its
    values on to the calls that take them. A value that sets a length (an
    ``i64``, or an ``f64`` that reaches the length of a wait or of a
    waveform, or a loop's bounds) is put in when the function is loaded, as
    a constant of the program. Every other value stays a float parameter of
    the program, as a compiled kernel's float parameters do:
    ``program.generic.parameters`` names them, ``program.arguments`` holds
    their numbers, and
    ``program.rebind({"amplitude": 0.3})`` gives the program with another
    number, its schedule as it is. A value argument may also be a
    ``!pulse.waveform``: a waveform value, given as a list of floats, one
    sample per cycle (an acquisition's weights, or samples of a shape). It
    stays a parameter, its samples put in as ``pulse.custom_samples``, and
    ``rebind`` takes a new list of the same length as it takes a number; a
    list of another length sets a length. With *schedule*, ``rebind`` takes a new
    number for a value that sets a length too: the first such rebind reads
    the module as ``load`` does and keeps one parse of it (that value an
    argument of the function), and every later one, of the program or of a
    program a rebind gave, loads a copy of that parse with the new number;
    the result is the program this function gives with that number.

    A ``pulse.call`` of a function the module does not hold (or only
    declares) runs the definition of that name in the quantum system's
    ``mlir_definitions``: the function a call runs is made from it, named
    after it and a digest of what it is (``@x.1d093cdc``), and put in the
    module once, as the native callee step makes it for every host
    (``cudaq-pulse/Transforms/Definitions.h``). The call passes the
    definition's ``f64`` and ``i64`` values, then for each of its qudits the
    drive line and tone and the readout line and tone it uses; a readout
    definition takes its qudit's drive line too where the control system has
    one, and its readout follows what that line played; where it has none,
    a drive line the definition only syncs is left out. A definition that
    drives a qudit the control system has no drive line for is refused. A
    call that passes other types, and a call of a name that is neither a
    function of the module nor a definition, are refused; so is a module
    function of a definition's name that is not the function the definition
    makes.

    The classical functions the function calls are the module's
    ``classical.callable`` declarations: their types, latency, link and
    dispatch key. *classical* gives functions declared here
    (``pulse.classical``) for them, by name: each must take and give what the
    module states, with its latency mode and submit policy, and its latency
    and implementation replace the module's. The links are the control
    system's: the module names each link its calls travel on
    (``classical.links``), and *links* gives the control system's name for a
    link the module names otherwise or only numbers
    (``links={"host": "nvqlink"}``). The dispatch keys are the control
    system's too, as for ``compile``: a key a controller fixes for a function
    replaces the module's, and a reserved key or two functions on one link
    and key are refused. A schedule that takes an
    answer before the latency and the link allow, or gives a submission
    less time than the link takes, is refused.

    The schedule is kept as written: ``load`` does not schedule again. A
    function that is not scheduled is refused, unless *schedule* names the
    policy to schedule it with: ``"asap"``, ``"alap"``, ``"rcp"`` or
    ``"alap_rcp"``, as for ``compile`` (the two with resource limits take
    them from the control system). As for ``compile``, on a control system
    with controllers or without, a function that ``"asap"`` or ``"alap"``
    places past a limit of the control system on how many drives or
    readouts play at once (``max_concurrent_drives``,
    ``max_concurrent_readouts``) is scheduled with ``"rcp"`` or
    ``"alap_rcp"`` instead, and the program's ``options.schedule`` names the
    policy used; a schedule as written that plays more at once is refused
    (``ControllerLimitError``). The entry is then scheduled where a
    compiled program is: on its qudits, with the control system's clocks on
    it. Only the entry is scheduled: a function it calls is kept as it is.
    A call in the entry that states no start is placed by the function it
    runs, which is scheduled already and records its length
    (``pulse.length_cycles``), takes lines, tones, ``f64`` and ``i64``,
    returns the lines and tones it takes and the measurements its readouts
    make (whatever reads one waits for it as for the readout written in
    place), and holds drives, readouts, waits
    of a fixed length, syncs and changes of a tone's phase or frequency; a call of any other
    function, one that is not scheduled among them, is refused. A function
    a call runs is timed at the numbers it is written with: a call that
    passes it numbers that set a length runs its copy with those numbers
    in, timed for them: each operation starts as much later (or earlier) as
    the latest end of what it takes moved, a sync joins its lines at the
    latest of their ends, and the copy records its new length (a function
    with a branch is refused where a length changes). Under
    ``"rcp"`` and ``"alap_rcp"`` a function with more drives or readouts at
    once than the control system runs at once is run as its copy scheduled
    again under the limits (see the compilation guide). On lines of
    controllers that start operations on coarser grids, a call starts on its
    lines' grids, and runs its function scheduled again for them where the
    function's own schedule does not fit them. The classical functions
    the entry calls are scheduled as a compiled kernel's are: with the
    latencies, links and controllers of the control system. *schedule* with
    a function that is scheduled already is refused. The function is
    verified on its qudits and control system as every scheduled
    program is, and checked against what the controllers can play and the
    control system's lanes; either raises ``CompilationError``. The program
    is held to each controller's ``max_program_duration`` as a compiled one
    is: the schedule, as written
    or as *schedule* makes it, to the end of its last operation on that
    controller's lines, with the lines' delays and the feedback latency it
    waits after a readout, every round of a loop, and the operations of
    every call; a wait whose length an answer sets counts at its highest
    length. A longer program is refused (``CompilationError``) with the
    error ``compile`` gives for it, naming the length it lasts. It is held
    to each controller's ``max_instructions`` as a compiled one is too: the
    events of the controller's export, a rolled loop's body once on a
    controller that runs loops, with the events of every call written out;
    a program with more is refused (``ControllerLimitError``).

    On a control system with line delays the program is placed as a
    compiled one is: every drive, readout and wait on a delayed line starts
    that line's delay later than it is scheduled, and the rest of a delay
    that is not a whole step of the line's grid is its fine delay
    (``program.fine_delays``). With *schedule* the passes apply the delays
    after scheduling, as for ``compile``: a branch on a readout waits for it
    to end on its delayed line, and a call on a delayed line runs the
    passes' copy of its function moved by the delays, which ``load`` writes
    out. Without *schedule* the schedule as written is in scheduled time
    (``timed``), before the delays: ``load`` writes its calls out, applies
    the control system's delays to it, places its tone changes again where
    a compiled program's are placed after the delays, and verifies the
    result, so a branch that starts before a delayed readout ends is
    refused. A function whose delays are applied already
    (``pulse.schedule_state = #pulse.schedule_state<placed>``, as in a
    compiled program's module on delayed lines), as the entry or as a
    function a call runs, is refused: which delays such a schedule holds is
    not known.

    A function may hold coupling lines (``pulse.get_coupling_line``) in a
    module that says so (``pulse.coupling_lines``). Each gets what
    ``compile`` gives a line a kernel fetches: the controller that drives
    it, its delay and its own timestep from the control system, and for a
    line driven at its tone (a ``pulse.tone`` driven on that line alone)
    the tone's frequency and its following of the qudits' drive tones
    (``pulse.coupling_tone``) from the quantum system; what the module
    states of those is not read. The program is the kernel compiled on that
    control system, and what ``compile`` refuses of a coupling line is
    refused in its words.

    The function and
    the functions it calls play on the qudits the entry takes and allocate
    none. A line, a tone and a link stay one from where they start: a
    branch whose arms give two as one result, a loop that yields another
    than it takes in, one made by anything but a Pulse or classical
    operation, ``scf.if`` or ``scf.for``, and a qudit picked by another
    operation or passed through a branch or a loop are refused. What the
    function returns is dropped: read a record from its
    readout in the export. Attributes another compiler put on the function
    or on its operations are not part of the program: an operation keeps its
    own attributes and those named ``pulse.``, a ``pulse.wait`` whose length
    is computed from the answer of a classical call its
    ``classical.variable`` (it then reserves its lowest length:
    ``duration_cycles`` is its ``pulse.min_cycles``), and a ``pulse.drive``
    its two phases, each a finite ``f64``: ``frame_phase_offset``, a phase shift
    folded into the drive, as ``compile`` writes it, and ``phase_offset``,
    the phase of that drive alone, which ``compile`` does not write and
    the export and the simulator read.

    A frame change keeps the start the module gives it. Which changes no
    drive or readout takes on some path, and so are frame updates in the
    export, is decided from the function's operations as ``compile`` decides
    it: the module does not have to say, and what it says of that (the
    marks ``compile`` writes on such changes, loops and branches) is not
    read.

    The result is what ``kernel.lower(...)`` returns: ``schedule``,
    ``timeline()``, ``export_to_controller()`` and the backends take it.
    """
    from ._device import Qudit
    from ._errors import CompilationError, InvalidTypeError, InvalidValueError
    from ._native import _cudaq_pulse_native as native
    from .compiler import (
        _LISTED_EVENTS,
        CompileMetrics,
        CompileOptions,
        _ClassicalFunctions,
        _limits_policy,
        _lowered,
    )

    # An error leaves with the caller's own lines.
    try:
        if isinstance(module, str):
            text = module.encode()
        elif isinstance(module, (bytes, bytearray, memoryview)):
            text = bytes(module)
            # The package's own bytecode states this build's dialect source in
            # a producer string known here; any other bytecode is held to it.
            if text[:4] == b"ML\xefR" and not text.startswith(_OWN_PRODUCER, 5):
                _check_dialect_source(text)
        else:
            raise InvalidTypeError(
                "load() takes a module's assembly (str) or bytecode (bytes), "
                f"got {type(module).__name__}"
            )
        if not isinstance(entry, str) or not entry:
            raise InvalidTypeError(f"load(entry=) takes the function's name, got {entry!r}")
        if isinstance(qudits, Qudit):
            raise InvalidTypeError(
                "load(qudits=) takes a sequence of qudits, got one Qudit: write qudits=[q]"
            )
        placed = tuple(qudits)
        for qudit in placed:
            if not isinstance(qudit, Qudit):
                raise InvalidTypeError(
                    f"load(qudits=) takes qudits of a quantum system, got {type(qudit).__name__}"
                )
        if not placed:
            raise InvalidValueError("load(qudits=) is empty: a loaded function plays on a qudit")
        target = placed[0].quantum_system
        if any(qudit.quantum_system is not target for qudit in placed):
            raise InvalidValueError("load(qudits=) names qudits of more than one quantum system")
        carriers = tuple(qudit.index for qudit in placed)
        if len(set(carriers)) != len(carriers):
            raise InvalidValueError("load(qudits=) names a qudit twice")
        numbers: dict[str, int | float] = {}
        if values is not None:
            from ._named_values import given_values

            numbers = given_values(values, entry)

        if control_system is None:
            control_system = target.control_system
        if schedule is None:
            options = CompileOptions.make(control_system=control_system)
        else:
            options = CompileOptions.make(schedule=schedule, control_system=control_system)
        machine = options.machine
        # A rebind of a length (_Read.again) loads with what its first load
        # read, and with a copy of its read of the module (``held``). The state
        # is this load's alone: a load nested in it reads its own module.
        again = _AGAIN.get()
        if again is None:
            held = fast = keep = None
            definitions = target.mlir_definitions
        else:
            _AGAIN.set(None)
            held, fast = again.held, again.fast
            keep = again.kept is not None and not again.copies
            # The module the schedule passes leave, if this load keeps it.
            placed_by_passes = None
            # The quantum system's definitions, or those rebind_definitions gave.
            definitions = (
                target.mlir_definitions if again.definitions is None else again.definitions
            )
        builder = native.PulseModuleBuilder()
        # The module is read once: parsed, verified, and with each call of a
        # definition of the quantum system's calibrations that it does not hold
        # running the callee of that definition. A rebind reads it again only
        # where the context of its read has been retired.
        # A load rebind_definitions gives a module written out already reads
        # nothing: its read (``held``, never None then) stays the one that
        # module was made from.
        if held is None or (fast is None and not builder.held_here(held, text)):
            # Only a module that calls a function can call a definition. Bytecode
            # names its ops apart from their dialect, and an op name may be
            # written with escapes ("pulse\2Ecall"), so a module of either kind,
            # or any text with a backslash, is always resolved.
            calls = bool(definitions) and (
                b"pulse.call" in text or b"\\" in text or text[:4] == b"ML\xefR"
            )
            lines: list[tuple[bool, bool]] = []
            if calls:
                from ._calibration_definitions import lines_of

                lines = (
                    lines_of(carriers, machine)
                    if again is None or again.lines is None
                    else again.lines
                )
            try:
                held = builder.read_module(text, dict(definitions) if calls else {}, entry, lines)
            except (RuntimeError, ValueError) as error:
                # A module that does not parse: the parser's reasons say where.
                raise CompilationError(str(error), code="wrong_argument") from None
            if again is not None:
                again.held = held
        # Whether the module holds a call, asked of its read before the load
        # takes it: as written, a rebind of a length loads it again.
        holds_call = bool(numbers) and schedule is None and held.holds_call()
        if again is not None and again.front is not None:
            given, declared, devices, stated, routes = again.front
        else:
            declared = cast("list[Any]", builder.load_callables(held))
            given = _given_functions(classical, declared)
            try:
                devices = _target_links(
                    sorted({row[2] for row in declared}),
                    cast("dict[int, str]", builder.load_link_names(held)),
                    links,
                    machine,
                )
            except RuntimeError as error:
                if isinstance(error, CompilationError):
                    raise
                raise CompilationError(_first_line(error), code="wrong_argument") from None
            declared = [(*row[:2], devices[row[2]], *row[3:]) for row in declared]
            # The module states the classical functions it calls: their schema and
            # latency. Their links and dispatch keys are the control system's.
            stated = [_stated_function(*row, given=given.get(row[0])) for row in declared]
            routes = _target_keys(stated, machine)
            if again is not None:
                again.front = (given, declared, devices, stated, routes)
        named: Any
        if numbers:
            named = (entry, "" if schedule is None else options.schedule, numbers)
        elif schedule is None:
            named = entry
        else:
            named = (entry, options.schedule)
        if again is not None and again.copies:
            named = (entry, options.schedule, numbers, True)
        # rebind_definitions keeps, for the programs it loads, the module as the
        # schedule passes left it (``keep``), and gives the next one a module
        # written out of such a module, its calls where they were (``fast``):
        # the program is then not scheduled again.
        if fast is not None:
            again.fast = None  # type: ignore[union-attr]
            bound, clocks, fine_delays = fast
        else:
            try:
                latencies = {
                    name: (fn.min_latency_ns, fn.nominal_latency_ns, fn.max_latency_ns)
                    for name, (fn, _) in given.items()
                }
                keys = {
                    function.name: route[1] for function, route in zip(stated, routes, strict=True)
                }
                # A rebind keeps its read and loads a copy; a first load takes it.
                load_held = builder.load_function if again is None else builder.load_function_from
                generic: Any = load_held(
                    held, named, target.clock_ghz, len(placed), latencies, keys, devices
                )
                _, frequencies, readouts = target._frequency_tables(max(carriers) + 1)
                bound = generic.place_carriers(carriers, frequencies, readouts)
            except (RuntimeError, ValueError) as error:
                if error.__class__ is InvalidValueError:
                    # The quantum system's own: a readout frequency its frequency
                    # tables refuse, as a compile for it reports it.
                    raise
                # The module or the entry is not what load() takes; a module that is
                # not valid as written here comes with the verifier's reasons.
                raise CompilationError(str(error), code="wrong_argument") from None
            if declared:
                # The links the calls travel on are the control system's.
                used = [row[2] for row in declared]
                system = machine._system
                bound.set_attributes(
                    machine.links_attribute(used)
                    if system is None or machine.controller is not None
                    else system._links_attribute(machine, used, target.clock_ghz)
                )
            traced = _NoTrace()
            clocks = machine._clocked_builder(traced, target)
            # Whether a coupling line has a delay: the control system's line delays
            # are of drive and readout lines.
            delayed = bool(machine._line_delays)
            if b"coupling_line" in text:
                # Each coupling line gets what compile gives a line it fetches, from
                # the control system and the quantum system, and its tone is
                # followed; what compile refuses of a line is refused in its words.
                from .kernel._coupling import place_loaded_lines

                try:
                    delayed |= place_loaded_lines(bound, machine, target, traced, bool(declared))
                except (RuntimeError, ValueError) as error:
                    if isinstance(error, PulseError):
                        raise
                    raise CompilationError(str(error), code="wrong_argument") from None
            fine_delays = machine._clocked_module(bound, target, clocks, None)
            if schedule is not None:
                # Scheduled where a compiled program is: bound, with the control
                # system's links and clocks on it; the calls the passes placed are
                # then written out, as the loader writes those that came placed.
                from ._programs import _schedule_args

                try:
                    if keep:
                        placed_by_passes = bound.schedule(
                            *_schedule_args(options, clocks), keep_placed=True
                        )
                    else:
                        bound.schedule(*_schedule_args(options, clocks))
                except (RuntimeError, ValueError) as error:
                    if isinstance(error, CompilationError):
                        raise
                    if (again is None or not again.copies) and (
                        "cannot determine the duration of this pulse" in str(error)
                    ):
                        # A function the passes schedule again reads its lengths
                        # from the numbers its call passes: loaded again with copies
                        # of the functions the calls run, the numbers in.
                        state = _Again(
                            (given, declared, devices, stated, routes),
                            None if again is None else again.held,
                            True,
                            None if again is None else again.definitions,
                        )
                        token = _AGAIN.set(state)
                        try:
                            program = load(
                                module,
                                entry=entry,
                                qudits=placed,
                                control_system=control_system,
                                classical=classical,
                                links=links,
                                schedule=schedule,
                                values=values,
                            )
                        finally:
                            _AGAIN.reset(token)
                        if numbers and again is not None and not again.copies:
                            # Its rebinds keep the state of this rebind's load.
                            kept_args = program.generic._reload  # type: ignore[attr-defined]
                            program.generic._reload = _Read(  # type: ignore[attr-defined]
                                kept_args if type(kept_args) is tuple else kept_args.args, again
                            )
                        program.generic._loaded_from = _record(
                            text,
                            entry,
                            placed,
                            control_system,
                            classical,
                            links,
                            schedule,
                            numbers,
                            again,
                        )
                        return program
                    raise _past_the_longest_program(error, "other") from None
            elif delayed or machine._longest:
                # The schedule as written is in scheduled time: it is held to the
                # controllers' longest programs as the passes hold a schedule they
                # make, then each line's delay is applied to it, as the passes
                # apply it after scheduling, and its tone changes are placed again
                # as a compiled program's are.
                from ._programs import _schedule_args

                latency = _schedule_args(options, clocks)[3]
                try:
                    if machine._longest:
                        bound.check_program_limits(latency)
                    if delayed:
                        bound.apply_line_delays(latency)
                except (RuntimeError, ValueError) as error:
                    raise _past_the_longest_program(error, "other") from None

        # The schedule as written is verified on the bound module, as a compiled
        # one is. A module that calls classical functions is also checked against
        # their latencies and its links: an answer is taken no earlier than it
        # is due.
        try:
            bound.run_passes(["pulse-verify"])
        except (RuntimeError, ValueError) as error:
            raise CompilationError(str(error), code="other") from None
        if declared:
            try:
                bound.run_passes(["pulse-classical-check"])
            except (RuntimeError, ValueError) as error:
                raise _past_the_longest_program(error, "timing") from None
            submissions = cast("list[Any]", builder.load_submissions(bound.serialize()[0]))
            _check_submissions(submissions)
            _check_messages(submissions, stated)
        # Which frame changes no drive or readout takes is decided here from the
        # function's operations, as for a compiled program, and not read from the
        # module: the export gives each as a frame update.
        bound.mark_frame_updates()
        metrics = CompileMetrics(quantum_system=target.name)
        # The values that set no length stay the function's float arguments.
        kept: tuple[str, ...] = tuple(bound.param_names()) if numbers else ()
        program = _lowered(
            bound,
            clocks,
            fine_delays,
            quantum_system=target,
            metrics=metrics,
            parameters=kept,
            qudits=tuple(sorted(carriers)),
            options=options,
        )
        if stated:
            called = _ClassicalFunctions(stated)
            called.routes = routes
            program.classical = called
        if schedule is None:
            program = _checked(program)
        else:
            try:
                program = _checked(program)
            except CompilationError as error:
                # Placed past a concurrency limit by asap or alap: loaded again
                # under the policy that keeps to the limits, as compile does.
                placed_by = _limits_policy(error, options)
                restore = None if again is None else _AGAIN.set(again)
                try:
                    program = load(
                        module,
                        entry=entry,
                        qudits=placed,
                        control_system=control_system,
                        classical=classical,
                        links=links,
                        schedule=placed_by,
                        values=values,
                    )
                except Exception:
                    # Placed by the limits, the program fails otherwise: the
                    # limit it is over is the error to give.
                    raise error from None
                finally:
                    if restore is not None:
                        _AGAIN.reset(restore)
                if numbers:
                    # A rebind loads as this load did: by the policy it was
                    # given, which places by the limits again where it must.
                    program.generic._reload = _Read(  # type: ignore[attr-defined]
                        (
                            text,
                            entry,
                            placed,
                            control_system,
                            classical,
                            links,
                            schedule,
                            numbers,
                        ),
                        None if again is None or again.copies else again,
                    )
                program.generic._loaded_from = _record(
                    text, entry, placed, control_system, classical, links, schedule, numbers, again
                )
                return program
        if numbers:
            from ._named_values import loaded

            record: Any = None
            # As written, a call runs its function timed for the numbers it
            # passes: a rebind of a length loads it again too.
            if schedule is not None or holds_call:
                # What a rebind of a length loads again with: the arguments, as
                # one tuple (_Read made of it by the first rebind); the program a
                # rebind gives rebinds from the same parse (``again``).
                record = (
                    text,
                    entry,
                    placed,
                    control_system,
                    classical,
                    links,
                    schedule,
                    numbers,
                )
                if again is not None and not again.copies:
                    record = _Read(record, again)
            program = loaded(program, numbers, kept, record)
        else:
            # What rebind_definitions loads again with; it wraps it in the
            # state of its own loads itself.
            program._loaded_from = (
                text,
                entry,
                placed,
                control_system,
                classical,
                links,
                schedule,
                numbers,
            )
        # The schedule's length, counted in the module: no event is made for it.
        # A schedule of up to _LISTED_EVENTS events is a list of them, and the
        # count refuses the readout that list would.
        scheduled = (
            program._concrete() if program.rescheduled or program.carriers else program._module
        )
        with program._lock:
            count = scheduled.event_count(_LISTED_EVENTS)
        program.metrics.op_count = len(program.schedule) if count is None else count
        # Set only where this load scheduled with ``keep`` (not ``fast``).
        if keep and placed_by_passes is not None:
            generic = program.generic
            # The module the schedule passes left, for rebind_definitions: by
            # the policy this load was given and the lengths it placed, the
            # latest _KEPT of them (a sweep of lengths keeps no more). Only
            # this cache holds it: the program holds its own module alone.
            state = cast("_Again", again)  # keep is set only with a state
            cache = cast("dict[Any, Any]", state.kept)
            key = _kept_key(schedule, getattr(generic, "_fixed", None))
            # Programs of one state are rebound and swapped from many threads.
            with _KEPT_LOCK:
                cache.pop(key, None)
                while len(cache) >= _KEPT:
                    del cache[next(iter(cache))]
                cache[key] = (placed_by_passes, state.definitions)
        return program
    except PulseError as error:
        _short_traceback(error)
        raise


# How many modules the schedule passes left the programs of one
# rebind_definitions state keeps, by lengths and policy.
_KEPT = 4
# Held while a load changes what a state keeps.
_KEPT_LOCK = threading.Lock()


def _record(
    text: bytes,
    entry: str,
    placed: tuple[Qudit, ...],
    control_system: Any,
    classical: Sequence[Any],
    links: Mapping[int | str, str] | None,
    schedule: str | None,
    numbers: Mapping[str, int | float],
    again: _Again | None,
) -> Any:
    """What a loaded program keeps for ``rebind_definitions``: ``load``'s
    arguments as one tuple, or the ``_Read`` of them with the state of the
    rebind that loaded it (the definitions its calls run among it)."""
    args = (text, entry, placed, control_system, classical, links, schedule, numbers)
    if again is None or again.copies:
        return args
    return _Read(args, again)


def _kept_key(policy: str | None, fixed: Mapping[str, int | float] | None) -> tuple[Any, ...]:
    """What a module the schedule passes left is kept by: the policy its
    load was given and the values that set its lengths."""
    return (policy, () if not fixed else tuple(sorted(fixed.items())))


class _Again:
    """What the rebinds of one program, and of the programs they give, share
    (``_AGAIN``): what the first of them read of the module (``front``: its
    classical functions as given, declared, on their links, stated and
    routed), the module read once, its definitions resolved, that each loads
    a copy of (``held``, the extension's ``read_module``), and whether the
    functions the calls run are copied with their numbers in (``copies``,
    for one load).

    ``rebind_definitions`` gives a program a state of its own: the
    definitions its calls run (``definitions``, None for the quantum
    system's), the modules the schedule passes left for the programs it
    loaded (``kept``: by ``_kept_key``, each with the definitions it was
    placed with, shared by every state made from one), and, for one load, a
    module written out of one of them with new definitions in and the clocks
    and fine delays it was placed with (``fast``), which that load takes in
    place of scheduling."""

    __slots__ = ("front", "held", "copies", "definitions", "kept", "fast", "lines")

    def __init__(
        self,
        front: Any = None,
        held: Any = None,
        copies: bool = False,
        definitions: Mapping[str, str] | None = None,
        kept: dict[Any, Any] | None = None,
    ) -> None:
        self.front = front
        self.held = held
        self.copies = copies
        self.definitions = definitions
        self.kept = kept
        self.fast: Any = None
        # The lines of each qudit's controller, as read_module takes them.
        self.lines: Any = None


# The _Again for the next load in this context, set by _Read.again: the load
# takes it and sets it back to None, so that no load nested in it sees it.
_AGAIN: ContextVar[_Again | None] = ContextVar("cudaq_pulse_load_again", default=None)


class _Read:
    """What a program ``load`` scheduled keeps to load again with a new
    number for a value that sets a length: the arguments ``load`` was given
    (``args``: the module as bytes, the entry, the qudits, the control
    system, the classical functions, the links, the policy and the values).
    ``load`` keeps them as a plain tuple, which the first rebind makes one
    of. The first rebind reads the module as ``load`` does and parses it
    once more; every later one, of this program or of a program a rebind
    gave, loads a copy of that parse (``state``, an ``_Again``). It pickles
    its module compressed, and of the state only the definitions it gives
    the program's calls."""

    __slots__ = ("args", "state")

    def __init__(self, args: tuple[Any, ...], state: _Again | None = None) -> None:
        self.args = args
        self.state = state

    def __reduce__(self) -> tuple[Any, ...]:
        import zlib

        state = self.state
        definitions = None if state is None else state.definitions
        return (_pickled_read, (zlib.compress(self.args[0], 6), self.args[1:], definitions))

    def again(self, numbers: Mapping[str, int | float]) -> ScheduledKernel:
        """The program ``load`` gives with *numbers*, loaded from a copy of
        the parse the rebinds of this program share."""
        state = self.state
        if state is None:
            state = self.state = _Again()
        module, entry, placed, control, classical, links, schedule, _ = self.args
        token = _AGAIN.set(state)
        try:
            return load(
                module,
                entry=entry,
                qudits=placed,
                control_system=control,
                classical=classical,
                links=links,
                schedule=schedule,
                values=numbers,
            )
        finally:
            _AGAIN.reset(token)


def _pickled_read(
    module: bytes, rest: tuple[Any, ...], definitions: Mapping[str, str] | None = None
) -> _Read:
    """A pickled ``_Read``: its module (*module*, compressed), the rest of
    what ``load`` was given and the definitions the program's calls run
    (None: the quantum system's)."""
    import zlib

    state = None if definitions is None else _Again(definitions=definitions)
    return _Read((zlib.decompress(module), *rest), state)


def _checked(program: ScheduledKernel) -> ScheduledKernel:
    """*program* checked against its controller limits, as compile checks
    a kernel: the walks of the check refuse a program that holds a coupling
    line, which its own check walks."""
    from .compiler import _check_controller

    try:
        return _check_controller(program)
    except NotImplementedError as refused:
        from ._coupling_limits import checked
        from ._coupling_limits import refused as coupled

        if not coupled(refused):
            raise
        return checked(program)


# What a writer puts before its dialect source in the producer string of the
# bytecode it writes: "<tool> cudaq-pulse-dialects=22.1.8-0123456789abcdef".
# The first one in the string counts, and the source is what follows it up
# to white space or the string's end.
_DIALECT_SOURCE_KEY = b"cudaq-pulse-dialects="

# The key and this build's dialect source, and the whole producer string of
# the bytecode the package writes, with the zero byte that ends it. That
# string follows the four magic bytes and the format's version, one byte
# today; after a longer version what is left of it still states the source.
_STATED_HERE = _DIALECT_SOURCE_KEY + DIALECT_SOURCE.encode()
_OWN_PRODUCER = b"cudaq-pulse " + _STATED_HERE + b"\0"


def _compared(source: str) -> tuple[str, str, str] | None:
    """What two dialect sources are compared by: the major and the minor of
    the LLVM version and the digest, or None for a source that is not an
    LLVM version, a hyphen and a digest. The digest is what follows the
    last hyphen (``23.0.0-rc1-0123456789abcdef``). The major and the minor
    are the version's first two components, each ASCII digits and compared
    as written; what follows the second dot is not compared
    (``22.1.4``, ``22.1.8git`` and ``22.1`` are the same ``22.1``). Patch
    releases of one LLVM minor write the same bytecode for the same dialect
    files; a writer knows only its own LLVM, so the rule is the reader's."""
    llvm, hyphen, digest = source.rpartition("-")
    parts = llvm.split(".")
    if not hyphen or len(parts) < 2:
        return None
    major, minor = parts[0], parts[1]
    if not (major.isascii() and major.isdigit() and minor.isascii() and minor.isdigit()):
        return None
    return major, minor, digest


_COMPARED_HERE = _compared(DIALECT_SOURCE)


def _stated_dialect_source(module: bytes) -> tuple[str, str] | None:
    """The dialect source the bytecode *module* states and its producer
    string, or None for a module that states none: assembly, or bytecode
    whose producer string does not name one. MLIR bytecode starts with four
    magic bytes, the format's version as a variable-length integer (the low
    bits of its first byte say how many bytes follow) and the producer
    string, which a zero byte ends; nothing else of the module is read."""
    if module[:4] != b"ML\xefR" or len(module) < 5:
        return None
    first = module[4]
    start = 4 + (9 if first == 0 else (first & -first).bit_length())
    end = module.find(b"\0", start)
    at = module.find(_DIALECT_SOURCE_KEY, start, end) if end >= 0 else -1
    if at < 0:
        return None
    rest = module[at + len(_DIALECT_SOURCE_KEY) : end]
    stated = rest.split(None, 1)[0] if rest and not rest[:1].isspace() else b""
    return stated.decode(errors="replace"), module[start:end][:120].decode(errors="replace")


def _check_dialect_source(module: bytes) -> None:
    """Refuse bytecode that states another dialect source than this
    build's (cmake/write_dialect_source.cmake), before anything after its
    producer string is read: bytecode holds an operation's properties by
    position, in the shape of the writer's dialects, and read with dialects
    of another shape a value lands in another property without an error.
    Two sources are the same when their digests and the major and minor of
    their LLVM versions are (``_compared``)."""
    # The producer string starts within 13 bytes of the module's start and a
    # zero byte ends it: a module without the key there states no source.
    at = module.find(_DIALECT_SOURCE_KEY, 5, module.find(b"\0", 13))
    if at < 0:
        return
    # This build's own source, ended by white space or the string's end, in
    # a module whose format version is one byte, so that the string starts
    # at byte 5: what cudaq-pulse-opt and a writer built from this build's
    # dialects write.
    end = at + len(_STATED_HERE)
    if (
        module[4] & 1
        and module.startswith(_STATED_HERE, at)
        and module[end : end + 1] in b"\0 \t\n\r\x0b\x0c"
    ):
        return
    found = _stated_dialect_source(module)
    if found is None:
        return
    from ._errors import CompilationError

    stated, producer = found
    compared = _compared(stated)
    if stated == DIALECT_SOURCE or (compared is not None and compared == _COMPARED_HERE):
        return
    # The module is another compiler's: what the message shows of it is
    # bounded and printable.
    shown = stated[:64]
    if not shown.isprintable():
        shown = repr(shown)
    # This build's own source is an LLVM version and a digest: the script
    # that writes it refuses another.
    here = _COMPARED_HERE or ("", "", "")
    if compared is None:
        differs = "the stated source is not an LLVM version, a hyphen and a digest"
    elif compared[2] == here[2]:
        differs = "the LLVM versions differ in their major.minor"
    elif compared[:2] == here[:2]:
        differs = "the digests of the dialects' definition files differ"
    else:
        differs = (
            "the digests of the dialects' definition files and the LLVM versions' "
            "major.minor differ"
        )
    raise CompilationError(
        f"load: this bytecode states the dialect source {shown or 'with no value'} "
        f"(its producer is {producer!r}), and this cudaq-pulse's is {DIALECT_SOURCE}: "
        f"{differs}; bytecode holds an operation's properties by position and is read "
        "only with the dialect source that wrote it: give the module as assembly, or "
        "write its bytecode with this source",
        code="wrong_argument",
    )


def _target_links(
    used: Sequence[int],
    named: Mapping[int, str],
    given: Mapping[int | str, str] | None,
    machine: Any,
) -> dict[int, int]:
    """Per link id the module's classical functions state, the id of that
    link on the control system: the link of the name the module gives it,
    or of the name ``load(links=)`` gives for that name or id."""
    from ._errors import CompilationError, InvalidTypeError, InvalidValueError

    given = dict(given or {})
    for key, name in given.items():
        if isinstance(key, bool) or not isinstance(key, (int, str)) or not isinstance(name, str):
            raise InvalidTypeError(
                "load(links=) maps a link's name or id in the module to the name of a "
                f"link of the control system, got {key!r}: {name!r}"
            )
    known = ", ".join(repr(name) for name in machine.link_names) or "none"
    out: dict[int, int] = {}
    taken: set[int | str] = set()
    for link in used:
        stated = named.get(link)
        found: str | None = stated
        keys: tuple[int | str, ...] = (link,) if stated is None else (stated, link)
        for key in keys:
            if key in given:
                found = given[key]
                taken.add(key)
                break
        if found is None:
            raise CompilationError(
                f"load: the module does not name its link {link}; name it in the module's "
                f"classical.links, or give load(links={{{link}: ...}}) the control system's "
                f"link (its links: {known})",
                code="control_system",
            )
        if found not in machine.link_names:
            raise CompilationError(
                f"load: the module's calls travel on the link {found!r}, and the control "
                f"system has no link of that name (its links: {known})",
                code="control_system",
            )
        out[link] = machine.link_names[found]
    unused = [key for key in given if key not in taken]
    if unused:
        raise InvalidValueError(
            f"load(links=) names {unused[0]!r}, which is not a link the module's calls travel on"
        )
    return out


def _target_keys(functions: Sequence[Any], machine: Any) -> list[tuple[int, int, str | None]]:
    """Per classical function of a loaded module, its link id, dispatch key
    and what fixes the key, by the rules ``compile`` applies: a controller
    that fixes the function's key gives it, a key reserved for decoder
    messages is refused for any function but those messages, and so are
    two functions on one link and key."""
    from ._errors import CompilationError
    from .classical import _RESERVED_KEYS
    from .compiler import _dispatch_tables
    from .kernel.packed_ir_builder import _collision, _fixed_key

    tables = (
        _dispatch_tables(machine)
        if machine.controller is not None or machine._system is not None
        else {}
    )
    routes: list[tuple[int, int, str | None]] = []
    seen: dict[tuple[int, int], Any] = {}
    for function in functions:
        key, fixed_by = function._dispatch_key, None
        # A decoder message's key is the decoding server's, and the versions
        # of one message share it: the decoder id tells them apart.
        own = function._key_route is None
        table = tables.get(function.link)
        if own and table is not None:
            key, fixed_by = _fixed_key(function, table)
        if own and key in _RESERVED_KEYS:
            raise CompilationError(
                f"{function.name} is dispatch key {key:#x}, which {_RESERVED_KEYS[key]} uses"
                " for its decoder messages; rename it",
                code="control_system",
            )
        other = seen.get((function.link, key))
        if other is not None and (own or other._key_route is None):
            raise CompilationError(_collision(other, function, key), code="control_system")
        seen.setdefault((function.link, key), function)
        routes.append((function.link, key, fixed_by))
    return routes


def _first_line(error: BaseException) -> str:
    return str(error).splitlines()[0] if str(error) else type(error).__name__


def _check_messages(submissions: Sequence[Any], functions: Sequence[Any]) -> None:
    """Hold every use of a decoder message to what ``compile`` sends for it.
    ``compile`` names a message's version after the decoder id and the
    length it sends, and a decoding server finds the decoder by the id on
    the wire: a loaded module must agree with itself. Per message,
    ``_cudaqx._WORDS`` says what each leading integer argument is: a number
    of the name, a constant, or the caller's value. *submissions* gives each
    submission's leading 64-bit integer arguments, None for one that is not
    a constant, and whether its future goes anywhere but into a wait."""
    from ._errors import CompilationError
    from .classical import _cudaqx

    routed = {fn.name for fn in functions if fn._key_route is not None}
    if not routed:
        return
    for name, _, _, words, passed_on in submissions:
        if passed_on:
            # A wait on a submission's own future names the function it
            # called, and the verifier holds it to that. A future yielded
            # from a branch or a loop, or passed on, is taken by a wait that
            # names whatever the module chose: a message's answer under
            # another name, or another function's answer under a message's.
            # So in a module with a decoder message every future goes
            # straight into its wait.
            raise CompilationError(
                f"load: the future of a submission to {name} is yielded or passed on; "
                "in a module that calls a decoder message every answer is taken from "
                "its submission's own future",
                code="wrong_argument",
            )
        if name not in routed:
            continue
        found = _cudaqx._message_version(name)
        assert found is not None
        message, numbers = found
        stated = dict(zip(("id", "length"), numbers, strict=False))
        for at, (what, rule) in enumerate(_cudaqx._WORDS[message.name]):
            if at >= len(words):
                raise CompilationError(
                    f"load: a submission to {name} does not send the {what} as a 64-bit "
                    f"integer, as {message.name} does",
                    code="wrong_argument",
                )
            if rule is None:
                continue
            sent, needed = words[at], stated[rule] if isinstance(rule, str) else rule
            if sent != needed:
                raise CompilationError(
                    f"load: a submission to {name} sends the {what} "
                    + ("as a value that is not a constant" if sent is None else str(sent))
                    + (
                        f", and its name states {needed}"
                        if isinstance(rule, str)
                        else f", and {message.name} sends {needed}"
                    ),
                    code="wrong_argument",
                )


def _check_submissions(submissions: Sequence[Any]) -> None:
    """Refuse a submission scheduled for less time than this control
    system's link takes to send it. *submissions* is every submission of the
    module as the native loader walks them: the function, the cycles the
    schedule gives it, and the cycles the classical check wrote that the
    link takes. One the check wrote nothing on is refused too: it was not
    checked."""
    from ._errors import CompilationError

    for name, written, needed, _, _ in submissions:
        if written < 0 or needed < 0:
            raise CompilationError(
                f"load: a submission to {name} has no "
                + ("duration" if written < 0 else "link time to check it against"),
                code="timing",
            )
        if written < needed:
            raise CompilationError(
                f"load: a submission to {name} is given {written} cycle(s), and on this "
                f"control system's link it takes {needed}",
                code="timing",
            )


def _stated_type(descriptor: str, function: str) -> Any:
    """The value type a module spells *descriptor*."""
    import re

    from ._errors import CompilationError
    from .classical import (
        _IQ,
        _Bits,
        _Byte,
        _Bytes,
        _Float,
        _Floats,
        _Integer,
        _Integers,
        _Levels,
    )

    found = re.fullmatch(r"(bits|levels|iq):(\d+)|(u8|i32|i64|f32|f64)(?:\[(\d+)\])?", descriptor)
    if found is not None:
        kind, count, scalar, length = found.groups()
        if kind is not None:
            return {"bits": _Bits, "levels": _Levels, "iq": _IQ}[kind](int(count))
        if scalar == "u8":
            return _Byte() if length is None else _Bytes(int(length))
        if scalar in ("f32", "f64"):
            bits = int(scalar[1:])
            return _Float(bits) if length is None else _Floats(int(length), bits)
        if length is None:
            return _Integer(int(scalar[1:]))
        if scalar == "i32":
            return _Integers(int(length))
    raise CompilationError(
        f"load: the classical function {function} takes or gives {descriptor!r}, "
        "which is not a type a classical function has",
        code="wrong_argument",
    )


def _stated_function(
    name: str,
    key: int,
    link: int,
    args: Sequence[str],
    results: Sequence[str],
    latency_ns: Sequence[float],
    mode: str,
    submit: str,
    timeout_ns: float | None,
    deadline_ns: float | None,
    reaction_deadline_ns: float | None,
    *,
    given: Any,
) -> Any:
    """The classical function a module declares; with *given*, the function
    declared for it, its implementation and latency."""
    import re

    from ._errors import CompilationError
    from .classical import ClassicalFunction

    version = None
    if given is not None:
        given, version = given
        latency_ns = (given.min_latency_ns, given.nominal_latency_ns, given.max_latency_ns)
    options: dict[str, Any] = {
        "min_latency_ns": latency_ns[0],
        "nominal_latency_ns": latency_ns[1],
        "max_latency_ns": latency_ns[2],
        "latency_mode": mode,
        "timeout_ns": timeout_ns,
        "submit": submit,
        "deadline_ns": deadline_ns,
        "reaction_deadline_ns": reaction_deadline_ns,
        "link": link,
    }
    try:
        # A decoder message of CUDA-Q QEC: its key and its route by the
        # decoder id are the message's, and the configured decoder answers
        # it, as for a kernel that calls it. With a CUDA-Q QEC function given
        # for it, its latency is that function's.
        message = _decoder_message(name, key, args, results, options)
        if message is not None:
            return message
        function: Any = ClassicalFunction(
            None if given is None else given.implementation,
            name=name,
            _dispatch_key=key,
            **options,
        )
    except CompilationError:
        raise
    except PulseError as error:
        raise CompilationError(
            f"load: the module's classical function {name}: {error}", code="wrong_argument"
        ) from None
    if version is not None:
        # The given function's own types: a ``-> bool`` answers one bool, as
        # its implementation returns it.
        function.args, function.results = tuple(version.args), tuple(version.results)
        function.base_name = given.name
        function.uniform = given.uniform
    else:
        function.args = tuple(_stated_type(spelled, name) for spelled in args)
        function.results = tuple(_stated_type(spelled, name) for spelled in results)
        # A version of a function of several lengths is named after it.
        function.base_name = re.sub(r"__i?\d+$", "", name)
    return function


def _decoder_message(
    name: str, key: int, args: Sequence[str], results: Sequence[str], options: dict[str, Any]
) -> Any:
    """The version of a CUDA-Q QEC decoder message that a module's function
    *name* is, or None for a function that is not named as one. A function
    is a decoder message if and only if it is named as ``compile`` names a
    version; it must then be one: a message of a CUDA-Q QEC release, with
    the message's dispatch key and types. A message's name is never an
    ordinary function."""
    from ._errors import CompilationError
    from .classical import _cudaqx

    found = _cudaqx._message_version(name)
    if found is None:
        return None
    message, numbers = found
    if not message.released:
        raise CompilationError(
            f"load: the module's {name} is named as CUDA-Q QEC's {message.name}, which is "
            f"in no CUDA-Q QEC release; load takes {_cudaqx._RELEASED}",
            code="wrong_argument",
        )
    if message.key != key:
        raise CompilationError(
            f"load: the module's {name} is named as CUDA-Q QEC's {message.name} and has "
            f"the dispatch key {key:#x}; the message's is {message.key:#x}",
            code="wrong_argument",
        )
    version = _cudaqx._Calls(message, options, None)._version(numbers)
    takes = [value.descriptor for value in version.args]
    gives = [value.descriptor for value in version.results]
    if (takes, gives) != (list(args), list(results)):
        raise CompilationError(
            f"load: the module's {name} is named as CUDA-Q QEC's {message.name}, which "
            f"takes ({', '.join(takes)}) and gives ({', '.join(gives)}); "
            f"the module's takes ({', '.join(args)}) and gives ({', '.join(results)})",
            code="wrong_argument",
        )
    return version


def _given_functions(given: Sequence[Any], declared: Sequence[Any]) -> dict[str, tuple[Any, Any]]:
    """Per classical function the module declares, the function of
    ``load(classical=)`` given for it and its version of the module's
    lengths: the one of its name, or the one it is a version of
    (``decode__1`` of ``decode``). Their types, latency mode and submit
    policy must agree."""
    import itertools
    import re

    from ._errors import CompilationError, InvalidTypeError, InvalidValueError
    from .classical import ClassicalFunction, _cudaqx, _resolve, _unsized_names

    out: dict[str, tuple[Any, Any]] = {}
    for function in given:
        if not isinstance(function, ClassicalFunction):
            raise InvalidTypeError(
                "load(classical=) takes classical functions (pulse.classical), "
                f"got {type(function).__name__}"
            )
        calls: Any = function.implementation
        if getattr(calls, "_route", None) is not None:
            # A CUDA-Q QEC function: the module's versions of its message.
            rows = [
                row
                for row in declared
                if (found := _cudaqx._message_version(row[0])) is not None
                and found[0].name == function.name
            ]
        else:
            calls = None
            versions = re.compile(re.escape(function.name) + r"(__i?\d+)?")
            rows = [row for row in declared if versions.fullmatch(row[0])]
            for row in rows:
                found = _cudaqx._message_version(row[0])
                if found is not None:
                    raise InvalidValueError(
                        f"load(classical=): the module's {row[0]} is CUDA-Q QEC's "
                        f"{found[0].name}; give pulse.classical(cudaq_qec.qec."
                        f"{found[0].name}, ...) for it, not {function.name}"
                    )
        if not rows:
            raise InvalidValueError(
                f"load(classical=): the module calls no classical function named {function.name}"
            )
        _resolve(function)
        for row in rows:
            if row[0] in out:
                raise InvalidValueError(
                    f"load(classical=) gives two functions for the module's {row[0]}"
                )
            stated = (list(row[3]), list(row[4]))
            # A function with lists of unstated length is declared once for
            # every length: its version for the module's lengths is compared.
            # A classical function has at most 8 arguments, so a row states at
            # most 8 lengths: at most C(8, 4) = 70 candidate versions.
            candidates: list[Any] = [function]
            if calls is not None:
                found = _cudaqx._message_version(row[0])
                assert found is not None
                candidates = [calls._version(found[1])]
            elif function._shape is not None:
                names = _unsized_names(function)
                counts = [int(n) for spelled in row[3] for n in re.findall(r"[:\[](\d+)", spelled)]
                candidates = []
                for chosen in itertools.combinations(counts, len(names)):
                    try:
                        candidates.append(
                            function.specialize(**dict(zip(names, chosen, strict=True)))
                        )
                    except (ValueError, PulseError):
                        continue
            version = next(
                (
                    made
                    for made in candidates
                    if (
                        [value.descriptor for value in made.args],
                        [value.descriptor for value in made.results],
                    )
                    == stated
                ),
                None,
            )
            if version is None:
                shown = candidates[0] if len(candidates) == 1 else None
                raise CompilationError(
                    f"load: the module's {row[0]} takes ({', '.join(row[3])}) and gives "
                    f"({', '.join(row[4])}), and the function given for it "
                    + (
                        "has no version of those lengths"
                        if shown is None
                        else f"takes ({', '.join(v.descriptor for v in shown.args)}) and gives "
                        f"({', '.join(v.descriptor for v in shown.results)})"
                    ),
                    code="wrong_argument",
                )
            for what, here, there in (
                ("latency mode", function.latency_mode, row[6]),
                ("submit policy", function.submit_policy, row[7]),
            ):
                if here != there:
                    raise CompilationError(
                        f"load: the module's {row[0]} has the {what} {there!r}, and the "
                        f"function given for it {here!r}",
                        code="wrong_argument",
                    )
            out[row[0]] = (function, version)
    return out
