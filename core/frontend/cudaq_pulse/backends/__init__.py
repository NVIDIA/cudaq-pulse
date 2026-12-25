# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Controller backends installed beside cudaq-pulse.

A controller backend turns a compiled kernel into a program for one
controller and runs it there. It ships as its own distribution and
registers an entry point in the group ``cudaq_pulse.backends``, under the
backend's name::

    [project.entry-points."cudaq_pulse.backends"]
    toy = "toy_controller:ToyBackend"

The entry point names a ``Backend`` or a callable without arguments that
returns one. ``available()`` lists the installed backends without importing
them, and ``get(name)`` loads one. A backend follows the ``Backend``
protocol: ``control_system()`` is the control system to compile for (a
``ControlSystem``, or its one ``Controller``), so that programs the
controller cannot play fail at compile time;
``emit(program)`` takes ``ScheduledKernel.export_to_controller()`` and returns the
controller's program; ``run(artifact, shots_count=...)`` runs it::

    from cudaq_pulse import backends

    backend = backends.get("toy")
    system = backend.control_system()
    scheduled = pulse.compile(kernel, quantum_system=qs, control_system=system).lower(q)
    artifact = backend.emit(scheduled.export_to_controller())
    result = backend.run(artifact, shots_count=100)

A backend may also list the export formats it reads in ``formats``
(``"cudaq-pulse.controller/1"``, ``cudaq_pulse.controller.FORMAT``, and the
structured ``"cudaq-pulse.controller/2"`` of ``export_to_controller(version=2)``);
``get`` refuses one that reads none of them.
A controller holds its backend: an installed backend's name
(``Controller(backend="toy")``, a backend with no state of its own), or the
backend object itself (``Controller(backend=ToyBackend(station))``, bound to
what it emits for); ``of(controller)`` gives that backend.
A backend may also say when each readout's result is ready,
``result_ready_cycles(program)``, given what ``emit`` takes (``/2`` when the
backend reads it) and returning ``{(readout event index, line index): cycle}``
on the program's clock; a branch on that readout on that line is placed no
earlier (the controller's feedback latency stays the least wait).
A backend may also count the
instructions each line holds, ``count_instructions(program)``, given what
``emit`` takes and returning them by line index; a controller that states
how many a line holds (``Controller.max_line_instructions``) and holds the
backend is checked with that count.
``register(name, factory)`` adds a backend in this process, without a
distribution. Nothing here runs until it is called: importing cudaq-pulse
neither imports this module nor looks for backends.
"""

from __future__ import annotations

import math
import numbers
import threading
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable
from weakref import ref as _reference

from .._errors import (
    InvalidTypeError,
    InvalidValueError,
    NotFoundError,
    PulseError,
    UnsupportedError,
    _closest,
    _hide,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from importlib.metadata import EntryPoint

    from .._system import Controller, ControlSystem
    from .._validation import _Report

__all__ = [
    "GROUP",
    "Backend",
    "BackendError",
    "BackendNotFoundError",
    "IncompatibleBackendError",
    "available",
    "get",
    "of",
    "register",
    "unregister",
    "validate",
]

GROUP = "cudaq_pulse.backends"


@runtime_checkable
class Backend(Protocol):
    """A controller backend."""

    name: str

    def control_system(self) -> ControlSystem | Controller:
        """The control system to compile for this controller: a
        ``ControlSystem``, or its one ``Controller``."""
        ...

    def emit(self, program: Mapping[str, Any]) -> Any:
        """The controller's program for ``ScheduledKernel.export_to_controller()``."""
        ...

    def run(self, artifact: Any, *, shots_count: int = 1) -> Any:
        """Run an emitted program on the controller."""
        ...


class BackendError(PulseError):
    """A controller backend cannot be found or used."""


class BackendNotFoundError(BackendError, NotFoundError):
    """No backend of that name is installed or registered."""


class IncompatibleBackendError(BackendError, TypeError):
    """A backend fails to load, is not a ``Backend``, or reads none of the
    export formats this version writes."""


_lock = threading.Lock()
_registered: dict[str, Callable[[], Backend]] = {}
_loaded: dict[tuple[str, str], Backend] = {}
# Grows by one at each register or unregister, and when get() first loads
# an installed backend: what a backend's name loads may have changed (read
# by _result_ready's caches).
_generation = 0


def _entry_points() -> dict[str, EntryPoint]:
    from importlib.metadata import entry_points

    return {ep.name: ep for ep in entry_points(group=GROUP)}


def available() -> list[str]:
    """The names of the backends installed or registered, sorted; none is
    imported.

    Example::

        backends.register("text", TextBackend)
        print(backends.available())  # ['text'] when no backend is installed
    """
    with _lock:
        names = set(_registered)
    return sorted(names | set(_entry_points()))


def register(name: str, factory: Callable[[], Backend]) -> None:
    """Make *factory* the backend *name* in this process; it takes precedence
    over an installed backend of the same name.

    *factory* is called with no arguments when the backend is first used,
    and must return a ``Backend`` (a class is called to make one).
    Registering again replaces the earlier factory. Raises
    ``InvalidTypeError`` when *name* is not a ``str`` or *factory* is
    not callable, and ``InvalidValueError`` when *name* is not an
    identifier.

    Example::

        backends.register("text", TextBackend)
        backend = backends.get("text")
    """
    if not isinstance(name, str):
        raise InvalidTypeError(f"a backend name is a str, got {name!r}")
    if not name or not name.isidentifier():
        raise InvalidValueError(f"a backend name is an identifier, got {name!r}")
    if not callable(factory):
        raise InvalidTypeError(
            f"a backend factory must be callable, got {factory!r}; "
            "pass the backend's class, or a function that returns it, such as lambda: backend"
        )
    global _generation
    with _lock:
        _registered[name] = factory
        _loaded.pop((name, "registered"), None)
        _generation += 1


def unregister(name: str) -> None:
    """Remove a backend ``register`` added.

    Does nothing when *name* was never registered. An installed backend
    of the same name is unaffected, and ``get`` finds it again. Raises
    ``InvalidTypeError`` when *name* is not a ``str``.
    """
    if not isinstance(name, str):
        raise InvalidTypeError(f"a backend name is a str, got {name!r}")
    global _generation
    with _lock:
        _registered.pop(name, None)
        _loaded.pop((name, "registered"), None)
        _generation += 1


def _instance(name: str, loaded: Any) -> Backend:
    backend = loaded
    if isinstance(loaded, type) or (not isinstance(loaded, Backend) and callable(loaded)):
        backend = loaded()
    if not isinstance(backend, Backend):
        raise IncompatibleBackendError(
            f"backend {name!r} is not a cudaq_pulse.backends.Backend: it needs a name, "
            "control_system(), emit() and run()"
        )
    formats = getattr(backend, "formats", None)
    if formats is not None:
        from ..controller import _FORMATS

        example = '("cudaq-pulse.controller/1",)'
        if isinstance(formats, str):
            raise IncompatibleBackendError(
                f"backend {name!r} gives formats as the string {formats!r}; formats is "
                f"a list or tuple of format names, as {example}"
            )
        try:
            names = tuple(formats)
        except TypeError:
            names = None
        if names is None or not all(isinstance(f, str) for f in names):
            raise IncompatibleBackendError(
                f"backend {name!r} gives formats {formats!r}; formats is a list or tuple "
                f"of format names, as {example}"
            )
        if not set(_FORMATS) & set(names):
            raise IncompatibleBackendError(
                f"backend {name!r} reads {', '.join(names) or 'no format'}; "
                f"this cudaq-pulse exports {' and '.join(_FORMATS)}"
            )
    return backend


def _load(name: str, found: EntryPoint) -> Any:
    try:
        return found.load()
    except Exception as e:
        source = f" from {found.dist.name} {found.dist.version}" if found.dist else ""
        raise IncompatibleBackendError(
            f"backend {name!r} ({found.value}{source}) failed to load: {type(e).__name__}: {e}"
        ) from e


def get(name: str) -> Backend:
    """The backend *name*, loaded on first use and kept.

    A registered backend takes precedence over an installed one of the
    same name. Raises ``InvalidTypeError`` when *name* is not a ``str``,
    ``BackendNotFoundError`` when no backend of that name is installed or
    registered, and ``IncompatibleBackendError`` when an installed backend
    fails to load, or when the backend is not a ``Backend`` or reads none
    of the formats this cudaq-pulse exports. An error a registered factory
    raises is passed on as it is.

    A factory may call ``available`` and ``get``. Threads that ask for a
    name at once may each call its factory, and all get the backend that
    was kept first.

    Example::

        backends.register("text", TextBackend)
        backend = backends.get("text")
        backends.get("text") is backend    # True
    """
    if not isinstance(name, str):
        raise InvalidTypeError(f"a backend name is a str, got {name!r}")
    key = (name, "registered")
    with _lock:
        factory = _registered.get(name)
        backend = _loaded.get(key)
    if factory is not None:
        if backend is None:
            backend = _instance(name, factory)
            with _lock:
                # Not kept if register or unregister changed the name meanwhile.
                if _registered.get(name) is factory:
                    backend = _loaded.setdefault(key, backend)
        return backend
    found = _entry_points().get(name)
    if found is None:
        names = available()
        installed = ", ".join(names) or "none"
        close = _closest(name, names)
        hint = "" if close is None else f"; did you mean {close!r}?"
        raise BackendNotFoundError(
            f"no controller backend {name!r} is installed (installed: {installed}){hint}; "
            f"install a backend that registers an entry point in the {GROUP!r} group, "
            "or call backends.register(name, factory) in this process"
        )
    key = (name, found.value)
    with _lock:
        backend = _loaded.get(key)
    if backend is None:
        backend = _instance(name, _load(name, found))
        global _generation
        with _lock:
            if key not in _loaded:
                # A backend installed since a compile looked for its name.
                _generation += 1
            backend = _loaded.setdefault(key, backend)
    return backend


def of(controller: Controller) -> Backend | None:
    """The backend of *controller*: the object it holds
    (``Controller(backend=...)``, a backend bound to what it emits for, such
    as a station), or the installed backend its name loads (``get``), or
    ``None`` when it names none. Compiling asks this backend when results
    are ready (``result_ready_cycles``)."""
    from .._system import Controller

    if not isinstance(controller, Controller):
        hint = (
            f"; use backends.get({controller!r}) to load a backend by name"
            if isinstance(controller, str)
            else ""
        )
        raise InvalidTypeError(
            f"backends.of() takes a Controller, got "
            f"{type(controller).__name__} {controller!r}{hint}"
        )
    backend = controller.backend
    if backend is None or backend.__class__ is not str:
        return backend  # type: ignore[return-value]
    return get(backend)


def validate(
    backend: Backend | str,
    controller: Controller | None = None,
    *,
    shots_count: int = 1000,
    tolerance: float = 0.05,
) -> _Report:
    """Run the export test corpus through *backend* (a ``Backend`` or the
    name of one) and report what it does wrong.

    The corpus has a program for each kind of event (``cudaq_pulse.Event``),
    one with a branch, ``answer_timeout``, which branches on whether a
    call's answer came in time and on the answer itself,
    ``timeout_function``, the same for a function declared with
    ``latency_mode="timeout"``, and two with
    values known only at run time (one a frequency change made ahead of
    the pulse that takes it), compiled
    for *controller* (by default the backend's control system's), in each
    format the backend reads. Four more are wired from that controller:
    ``shared_line``, both qudits read out at once on one readout line,
    ``shared_drive_line_two_tones`` and ``shared_drive_line_one_tone``, both
    driven at once on one drive line (the second on a system whose qudits
    share a frequency), and ``several_controllers``, on two controllers made from it, one of them
    reading out both qudits on such a line, each controller's part in format
    ``/1`` (not compared with ``emulate``). Each must be emitted or refused with
    ``IncompatibleBackendError``; a program
    with an event kind no format has, and one in a newer format, must be
    refused. A program that exceeds the controller's limits is skipped.
    Every pulse and wait of the corpus lasts the fewest whole times as long
    that the controllers play: on their lines' timestep and no shorter than
    their ``min_pulse_cycles``; as written wherever they play it so.

    ``branch`` plays its pulse on the readout's outcome once the
    controller's ``feedback_latency_cycles`` have passed after the readout
    ends: every schedule waits for it.

    A backend may offer two more methods, which make the checks stronger.
    ``events(artifact)`` gives back the emitted programs, one list per
    controller, each event a mapping with its ``kind``, ``line`` (the link
    of a call or answer), ``start_cycles`` and optionally
    ``duration_cycles``, every execution in program order; the count of
    programs and the timing and order of plays, acquisitions, calls and
    answers on each line must then match the controller program, and the
    pulses must respect the controller's limits. ``emulate(artifact,
    shots_count=...)`` gives each shot's measurement outcomes, in the order they
    end; the fraction of 1s of each must match ``cudaq_pulse.simulate``
    within *tolerance* plus three standard errors.

    The report's ``ok`` is whether nothing failed; ``str()`` gives one line
    per program, such as ``FAIL unsupported_event: emit() accepted
    'forward_outcome'; it should raise IncompatibleBackendError``.

    Example::

        backends.register("text", TextBackend)
        report = backends.validate("text")
        print(report.ok)  # True when nothing failed
        print(report)  # a line per program, then: backend 'text': ... passed, ... refused
    """
    # A bool is an Integral and a Real too, but neither a count nor a fraction.
    if isinstance(shots_count, bool) or not isinstance(shots_count, numbers.Integral):
        raise InvalidTypeError(f"shots_count must be an int, got {shots_count!r}")
    if isinstance(tolerance, bool) or not isinstance(tolerance, numbers.Real):
        raise InvalidTypeError(f"tolerance must be a number, got {tolerance!r}")
    if shots_count < 1:
        raise InvalidValueError(f"shots_count must be positive, got {shots_count}")
    if not tolerance >= 0:
        raise InvalidValueError(f"tolerance must be at least 0, got {tolerance}")
    if math.isinf(tolerance):
        raise InvalidValueError(f"tolerance must be a finite number, at least 0, got {tolerance}")
    found = get(backend) if isinstance(backend, str) else backend
    if not isinstance(found, Backend):
        raise IncompatibleBackendError(
            f"{found!r} is not a cudaq_pulse.backends.Backend: it needs a name, "
            "control_system(), emit() and run()"
        )
    from .. import _validation

    return _validation.validate(found, controller, shots_count, tolerance)


def _program_tree(backend: Any, scheduled: Any) -> Any:
    """The scheduled program of *scheduled* (a ``ScheduledKernel``) as the
    walk's tree ``(lines, nodes, definitions)``, for *backend*.

    A change of a tone's phase or frequency is ``(kind, op, -1, tone,
    start_cycles, duration_cycles, shifts, variable, amount)``, *kind*
    being ``"shift_phase"``, ``"set_phase"``, ``"shift_frequency"`` or
    ``"set_frequency"`` and ``amount`` what it shifts the tone by or sets it
    to, in rad for a phase and in Hz for a frequency, with the call's values
    bound. ``amount`` is None where it is known only when the program runs:
    computed from a readout or an answer, carried from one round of a loop
    to the next, or changing with a loop's round; and, in the nodes of a
    function a kept call runs, where it is an argument of that function.
    With it a backend follows the frequency of a tone through the program:
    a tone detuned by ``detuning_hz`` from its line's native frequency from
    cycle ``a`` to cycle ``b`` gains a phase of
    ``2*pi * detuning_hz * (b - a) / (clock_ghz * 1e9)``. A phase change
    the compiler folds into the next drive's phase offset, and a change by
    0, have no node.

    A program that holds a coupling line (a ``("coupling", qudits)`` entry
    in ``lines``) is given only to a backend that says it plays them, with
    ``coupling_lines = True``: a drive on such a line is the line's own
    samples, at baseband or at the line's tone, which a backend that reads
    every drive as a qudit's would play on a qudit's drive output. Any other
    backend is refused with ``IncompatibleBackendError``. A pulse on such a
    line with no tone is a ``"drive"`` node of tone -1 with two more
    fields, ``waveform`` and ``amplitude``, as the controller export gives
    them for a drive (``{"shape": ..., "params": ...}`` or
    ``{"shape": "custom_samples", "samples": [...]}``, and ``{"re": ...,
    "im": ...}``), with the program's values in; both are None in the
    nodes of a function a kept call runs. The waveform already holds the
    amplitude: ``sample_waveform(waveform, duration)`` is the pulse, and
    ``amplitude`` is its peak, not a factor to multiply it by.
    ``_coupling_pulses`` gives these pulses sampled, without the tree.

    A program that moves qudits is given only to a backend that says it
    plays move lines, with ``move_lines = True``; any other backend is
    refused with ``IncompatibleBackendError``, naming the move line. Its tree
    lists each move line as ``("move", (), name)``, ``name`` being the name
    of the control system's ``MoveLine`` (None for one without a name), and
    each move as ``("move", op, line, -1, start_cycles, duration_cycles,
    shifts, variable, qudits, from_sites, to_sites)``: the fields of any
    timed node, then the qudits it carries, the sites they leave (-1 where
    that depends on the path the program took) and the sites they reach.
    Its waits and syncs on a move line name that line.
    """
    from ._walk_native import read

    # The module the schedule reads, which numbers the lines of its events.
    module = (
        scheduled._concrete() if scheduled.rescheduled or scheduled.carriers else scheduled._module
    )
    # The call's values, which the walk binds to the arguments of a module
    # the schedule did not specialise (a specialised one has none).
    values: Any = () if module is not scheduled._module else scheduled.arguments
    for v in values:
        if v.__class__ is not float and v.__class__ is not int:
            values = scheduled._checked_arguments()
            break
    with scheduled._lock:
        tree: Any = read(module).tree(values)
    if _playable(backend, tree[0]):
        tree = _with_coupling_waveforms(scheduled, tree)
    if module.moves:
        tree = _moved_tree(backend, scheduled, tree)
    return tree


def _playable(backend: Any, lines: Any) -> bool:
    """Whether *lines* (the walk's) hold a coupling line, which only a
    backend that says it plays them (``coupling_lines = True``) is given;
    ``IncompatibleBackendError`` for any other."""
    coupled = False
    for index, line in enumerate(lines):
        if line[0] != "coupling":
            continue
        coupled = True
        if getattr(backend, "coupling_lines", False) is not True:
            name = getattr(backend, "name", None) or type(backend).__name__
            raise IncompatibleBackendError(
                f"backend {name!r} does not play coupling lines, and this program holds "
                f"one (line {index}, {line!r}); a backend that plays them on their own "
                "outputs says so with coupling_lines = True"
            )
    return coupled


def _drive_tones(backend: Any, scheduled: Any) -> Any:
    """``(lines, drives)`` of *scheduled* (a ``ScheduledKernel``) for
    *backend*: the drives whose tone is not their own line's tone, which a
    backend that tells the tones of a line apart reads instead of walking
    the whole ``_program_tree``. An empty ``drives`` says every drive plays
    its own line's tone.

    ``lines`` are ``_program_tree``'s. ``drives`` lists each such drive, in
    the order of the program, as ``(node, trips, arms)``: ``node`` is the
    drive's node of ``_program_tree`` (its tone, element 3, is another
    line's number for a drive at that line's tone, -1 for a tone that is no
    line's own); ``trips`` the rounds of the loops around it, outermost
    first (None for rounds known only when the program runs); ``arms`` the
    arms of the branches around it, outermost first (True for "then"). A
    drive in a function a kept call runs is given in the caller's numbers:
    its line and tone are the caller's lines, its start the call's plus its
    own, its shifts the call's then its own loops'.

    The module is read where it is, with no copy. A program that holds a
    coupling line is given only to a backend that says it plays them
    (``_program_tree`` refuses any other in the same words); its lines
    include the coupling lines, ``("coupling", qudits)``, and each pulse on
    one with no tone is listed as a drive of tone -1. A program that moves
    qudits is read through ``_program_tree``, which also refuses a backend
    that does not play move lines; there a drive in a called function is
    listed with the tone None (unknown).
    """
    module = (
        scheduled._concrete() if scheduled.rescheduled or scheduled.carriers else scheduled._module
    )
    with scheduled._lock:
        found: Any = module.drive_tones()
    if found is None:
        lines, nodes, definitions, *_ = _program_tree(backend, scheduled)
        found = (lines, _off_line(nodes, definitions, (), (), None))
    else:
        _playable(backend, found[0])
    return found


def _coupling_pulses(backend: Any, scheduled: Any) -> Any:
    """``(lines, pulses)`` of *scheduled* (a ``ScheduledKernel``) for
    *backend*: each pulse on a coupling line, sampled: those with no tone
    (``drive_baseband``), and those at the line's own tone (a pump,
    ``drive(line, ..., tone=line.tone)``), read where the module is.

    ``lines`` is ``scheduled.lines``: ``lines[line]`` gives the controller,
    the delay and, for a coupling line, ``amplitude_per_volt`` and
    ``max_volts``. ``pulses`` lists each pulse in the order of the program
    as ``(line, start, samples, trips, arms, call, tone)``:

    - ``line``, the index of its line in ``lines``;
    - ``start``, its start in program cycles at the first round of the
      loops around it (None where it is known only when the program runs);
    - ``samples``, a read-only array of one sample per program cycle, in
      the unit of the line's tuning or control (volts are ``samples /
      lines[line].amplitude_per_volt``), the waveform's amplitude in it:
      real for a pulse with no tone, complex (the envelope the tone is
      driven with) for a pulse at the line's tone; None where the waveform
      takes a value known only when the program runs. Equal waveforms
      share one array;
    - ``trips``, the rounds of the loops around it, outermost first (None
      for rounds known only when the program runs): a loop stays rolled,
      and its pulse is listed once;
    - ``arms``, the arms of the branches around it, outermost first (True
      for "then");
    - ``call``, ``(name, index)``, the call of a calibration definition the
      pulse came from: the definition (a copy the schedule made of it
      gives its name) and the call's rank among the program's calls of it,
      from 0 in program order; a pulse of a definition another one calls
      names the program's call. None for a pulse the program wrote, which
      every pulse at a line's tone is: a definition drives a coupling line
      with no tone only;
    - ``tone``, None for a pulse with no tone; for a pulse at the line's
      tone, ``(frequency_hz, phase_rad, shifts)``: the tone's frequency in
      Hz and its phase in radians at the pulse's start, at the first round
      of the loops around it, and for each of those loops, outermost
      first, ``(frequency_hz, phase_rad)`` by which one round of it changes
      them, or None where the walk does not say. The phase's change is
      None where a round also changes the frequency, which moves the phase
      by more each round. A frequency or phase known only when the program
      runs is None. The tone is the one the compiled program gives the
      pulse: after a measured ``if`` whose arms leave it different, its
      frequency or phase is None. A
      program that changes the phase or frequency of a
      drive tone a coupling line's tone follows (``shift_phase`` or
      ``shift_frequency`` on the drive tone of one of its qudits) is
      refused with ``UnsupportedError``: these do not count it yet.

    The rest of the program, ``_without_coupling_lines``, holds none of
    these pulses, nor the tones of coupling lines and their changes.

    A program that holds a coupling line is given only to a backend that
    says it plays them (``coupling_lines = True``), as ``_program_tree``
    gives it; any other is refused with ``IncompatibleBackendError``. A
    program with no coupling line has no such pulse. A program that moves
    qudits is read through ``_program_tree``.
    """
    lines = scheduled.lines
    if not any(line.role == "coupling" for line in lines):
        return lines, []
    module = scheduled._concrete()
    with scheduled._lock:
        found: Any = module.coupling_pulses()
    if found is None:
        return lines, _tree_pulses(backend, scheduled)
    _playable(backend, found[0])
    from ..controller import _tree, sample_waveform

    sampled: dict[Any, Any] = {}
    pulses: list[Any] = []
    for line, start, duration, nodes, trips, arms, call in found[1]:
        samples = None
        if nodes is not None and duration is not None:
            key = (nodes, duration)
            samples = sampled.get(key)
            waveform = _tree(nodes) if samples is None else None
            if waveform is not None:
                samples = _real(sample_waveform(waveform, duration))
                sampled[key] = samples
        pulses.append((line, start, samples, trips, arms, call, None))
    try:
        pumps = _PUMPS.get(_reference(scheduled))
    except TypeError:
        pumps = None
    if pumps is None:
        pumps = _pumps_of(scheduled, module)
    if pumps[0]:
        pulses = _with_pumps(scheduled, module, pulses, found[1], pumps)
    return lines, pulses


# By program, weakly: whether it drives a coupling line at its tone, and
# the qudits of those lines (None where the module does not say), read
# once: a program without one pays a lookup for it.
_PUMPS: dict[Any, tuple[bool, frozenset[int] | None]] = {}


def _forget(reference: Any) -> None:
    _PUMPS.pop(reference, None)


def _pumps_of(scheduled: Any, module: Any) -> tuple[bool, frozenset[int] | None]:
    """Whether *module* (of *scheduled*) drives a coupling line at its tone,
    and the qudits of the lines it does (``_PUMPS``). A pulse of the program
    only: a definition drives a coupling line with no tone. True, with no
    qudits, where the module's own reading of its coupling lines refuses
    it, so that the walk of every pulse reads it."""
    try:
        with scheduled._lock:
            held = module.coupling_lines()
    except (UnsupportedError, ValueError):
        # No qudits: every change of any drive tone counts as one a pump
        # follows (_turns_a_followed_tone), which refuses more, never less.
        found: tuple[bool, frozenset[int] | None] = (True, None)
    else:
        qudits = frozenset(q for line, toned in held if toned for q in line)
        found = (bool(qudits), qudits)
    try:
        _PUMPS[_reference(scheduled, _forget)] = found
    except TypeError:
        pass
    return found


def _turns_a_followed_tone(module: Any, qudits: frozenset[int] | None) -> bool:
    """Whether *module* changes the phase or frequency of the drive tone of
    one of *qudits* (any qudit, for None), which the tone of a coupling
    line between them follows."""
    try:
        lines, tree = module.site_tree()
    except (UnsupportedError, RuntimeError):
        # A module whose calls are kept as calls: the mark the compile put
        # on each such change.
        return "pulse.followed" in module.print()
    followed = {
        index
        for index, entry in enumerate(lines)
        if entry[0] == "drive" and (qudits is None or entry[1] in qudits)
    }
    stack = [tree]
    while stack:
        for node in stack.pop():
            kind = node[0]
            if kind in ("shift_phase", "shift_frequency"):
                if node[3] in followed:
                    return True
            elif kind == "for":
                stack.append(node[2])
            elif kind == "if":
                stack += (node[1], node[2])
    return False


def _with_pumps(
    scheduled: Any,
    module: Any,
    plain: list[Any],
    rows: list[Any],
    pumps: tuple[bool, frozenset[int] | None],
) -> list[Any]:
    """*plain*, the pulses of *scheduled* on its coupling lines with no
    tone (``rows``, as ``coupling_pulses`` read them), with its pulses at a
    coupling line's tone among them, in the order of the program. The
    module's walk of the drives off their own line's tone lists both, in
    the order *plain* lists the first: one that is not the next of *plain*,
    by line, start, length, rounds and arms, is at its line's tone. Its tone
    and its waveform are read from the walk that checks the coupling lines'
    limits, which lists a long rolled loop's first rounds and the rest
    once.

    Each pump's tone is the one that walk gives, which follows the compiled
    program: after a branch whose arms leave the tone different, its
    frequency or phase is None."""
    from ..controller import _AMPLITUDES, _PARAMETERS, sample_waveform

    if _turns_a_followed_tone(module, pumps[1]):
        # The tone of a pump turns with each change of the drive tones of the
        # qudits its coupling moves, which no walk here gives.
        raise UnsupportedError(
            "_coupling_pulses(): this program changes the phase or frequency of a qudit's "
            "drive tone (shift_phase or shift_frequency), which the tone of a coupling line "
            "follows, and the tone this reading gives a pulse at a coupling line's tone does "
            "not count such a change yet"
        )
    with scheduled._lock:
        lines, drives = module.drive_tones()
        _, events = module.coupled_controller_events(_PARAMETERS, _AMPLITUDES, None, [], [])
    # By line, start and the round of each loop around it: the drives at
    # a coupling line's tone, in the order of the program.
    toned: dict[tuple[Any, ...], list[Any]] = {}
    for event in events:
        if event.get("kind") != "drive" or event.get("frequency_hz") is None:
            continue
        line = event["line"]
        if not (0 <= line < len(lines)) or lines[line][0] != "coupling":
            continue
        key = (line, event["start_cycles"], tuple(event.get("iteration") or ()))
        toned.setdefault(key, []).append(event)

    def of(line: int, start: Any, rounds: tuple[int, ...]) -> Any:
        waiting = toned.get((line, start, rounds))
        return waiting.pop(0) if waiting else None

    # Each drive's whole key: its line, start, length, rounds and arms. Two
    # with one key and no start known can only be told apart by order, so
    # a key that both a plain pulse and a pump have is refused.
    walked = [
        (node, trips, arms)
        for node, trips, arms in drives
        if 0 <= node[2] < len(lines) and lines[node[2]][0] == "coupling"
    ]
    plain_keys = [(row[0], row[1], row[2], row[4], row[5]) for row in rows]
    counts: dict[tuple[Any, ...], int] = {}
    for node, trips, arms in walked:
        whole = (node[2], node[4], node[5], trips, arms)
        counts[whole] = counts.get(whole, 0) + 1
    unplaced: dict[tuple[Any, ...], int] = {}
    for whole in plain_keys:
        if whole[1] is None:
            unplaced[whole] = unplaced.get(whole, 0) + 1
    for whole, many in unplaced.items():
        if many < counts.get(whole, 0):
            raise UnsupportedError(
                f"_coupling_pulses(): on line {whole[0]}, a pulse with no tone and a pulse at "
                f"the line's tone, both {whole[2]} cycles long, start at a cycle known only "
                "when the program runs, in the same loops and arms, and which comes first is "
                "not known here"
            )

    sampled: dict[Any, Any] = {}
    out: list[Any] = []
    k = 0
    for node, trips, arms in walked:
        line = node[2]
        start, duration, shifts = node[4], node[5], node[6]
        if k < len(plain) and plain_keys[k] == (line, start, duration, trips, arms):
            out.append(plain[k])
            k += 1
            continue
        first = of(line, start, (0,) * len(trips))
        steps: list[Any] = []
        for loop in range(len(trips)):
            step = shifts[loop] if start is not None and loop < len(shifts) else None
            rounds = tuple(int(j == loop) for j in range(len(trips)))
            later = None if step is None else of(line, start + step, rounds)
            if first is None or later is None:
                steps.append(None)
                continue
            frequency = _difference(later.get("frequency_hz"), first.get("frequency_hz"))
            # A round that changes the frequency changes the phase at the
            # next start by more each round: no one step says it.
            phase = (
                _difference(later.get("phase_rad"), first.get("phase_rad"))
                if frequency == 0.0
                else None
            )
            steps.append((frequency, phase))
        samples = None
        waveform = None if first is None else first.get("waveform")
        if waveform is not None and duration is not None and not node[7]:
            shape = (repr(waveform), duration)
            samples = sampled.get(shape)
            if samples is None:
                samples = _complex(sample_waveform(waveform, duration))
                sampled[shape] = samples
        tone = (
            None if first is None else first.get("frequency_hz"),
            None if first is None else first.get("phase_rad"),
            steps,
        )
        out.append((line, start, samples, trips, arms, None, tone))
    if k != len(plain):
        raise UnsupportedError(
            f"_coupling_pulses(): {len(plain) - k} pulse(s) with no tone on a coupling line "
            "were not found among the program's drives in program order, so the pulses at a "
            "coupling line's tone cannot be placed among them"
        )
    return out


def _difference(later: Any, first: Any) -> Any:
    """*later* less *first*, None where either is not known."""
    return None if later is None or first is None else later - first


def _without_coupling_lines(scheduled: Any) -> Any:
    """*scheduled* (a ``ScheduledKernel``) without its coupling lines: the
    same scheduled program with every operation on a coupling line erased,
    which ``export_to_controller()`` (format /1 or /2) and the walks read as
    a program that holds none. A backend that plays coupling lines reads
    them with ``_coupling_pulses`` and everything else from this program::

        lines, pulses = backends._coupling_pulses(backend, program)
        rest = backends._without_coupling_lines(program).export_to_controller(version=2)

    It is a copy of the program's module with its values in, in which the
    operations that fetch a coupling line, drive it, wait on it, or make or
    change its tone are erased, and each sync, loop, branch and call loses
    the coupling lines and tones it carries. Each pulse it erases, with no
    tone or at its line's tone, is one ``_coupling_pulses`` lists, with the
    tone's frequency and phase. Nothing is scheduled again:
    every other operation keeps the start, phase, frequency and amplitude
    the program's own walk (and ``_coupling_pulses``) reads, which a delay
    of a coupling line does not move. A loop stays
    rolled, with the trip count and the round period it has in the program,
    so that the export's loops are the loops ``_coupling_pulses`` gives
    each pulse's ``trips`` from; a measured ``if`` keeps both arms. A sync
    keeps its other lines, and is listed where they meet; one left with a
    single line, or none, is erased. A kept call and the function it runs
    lose the coupling lines and tones they take and give back.

    Its ``lines`` are those of ``scheduled.lines`` that are not coupling
    lines, in the same order, numbered from 0: line ``k`` of the export is
    the ``k``-th line of ``scheduled.lines`` whose role is not
    ``"coupling"``. Its ``qudits`` are the qudits those lines reach. Its
    export numbers its tones (``tone``) and their updates
    (``frame_updates[].id``) among its own, as it numbers its lines.

    It is a program of its own, with the program's values in its module:
    it has no float parameters, and its ``generic`` is itself, so a pickle
    gives it back as it is, and ``rebind`` finds no value to change. A
    program with float parameters is taken with its values bound; one
    without them is an ``UnsupportedError``.

    The controller's limits, the coupling lines' own included, are checked
    on *scheduled* where it is compiled or its values bound; the export
    checks the other lines again, which keep to them there. The result is
    a view to export: compiling, checking or simulating it alone leaves the
    coupling lines out.

    A program that holds no coupling line is returned as it is. A program
    whose coupling line or tone reaches an operation this does not cut
    raises ``UnsupportedError``, naming the operation.
    """
    if scheduled.parameters and not scheduled.arguments:
        raise UnsupportedError(
            "_without_coupling_lines() takes a program with its values: this one has float "
            f"parameters {list(scheduled.parameters)} without them; bind them first "
            "(program.bind(values), or lower() with them)"
        )
    module = scheduled._concrete()
    with scheduled._lock:
        found: Any = module.without_coupling_lines()
    if found is None:
        return scheduled
    return _twin(scheduled, found)


def _twin(scheduled: Any, module: Any) -> Any:
    """A program of its own whose module is *module*, *scheduled*'s module
    without its coupling lines, with the values in: no generic module, no
    values, parameters or record of a load to go back to, so that a pickle,
    ``generic``, ``bind`` and ``rebind`` see this program, never the one
    with its coupling lines. Its clocks and fine delays are the program's."""
    from ..compiler import _lowered

    source = scheduled._generic or scheduled
    twin: Any = _lowered(
        module,
        source.clocks,
        source.fine_delays,
        quantum_system=scheduled.quantum_system,
        metrics=scheduled.metrics,
        parameters=(),
        qudits=scheduled.qudits,
        options=scheduled.options,
        scheduled=True,
        waits=None,
    )
    twin.classical = scheduled.classical
    twin.runtime_selects = scheduled.runtime_selects
    # The qudits that a line of it still reaches.
    reached = {q for line in twin.lines for q in (*line.qudits, *(line.output_qudits or ()))}
    twin.qudits = tuple(q for q in scheduled.qudits if q in reached)
    return twin


def _real(values: Any) -> Any:
    """The samples of a pulse on a coupling line: real, read-only."""
    import numpy as np

    if np.iscomplexobj(values):
        if np.any(values.imag != 0.0):
            raise InvalidValueError(
                "a pulse on a coupling line with no tone has real samples; this one is complex"
            )
        values = values.real
    samples = np.array(values, dtype=float)
    samples.flags.writeable = False
    return samples


def _complex(values: Any) -> Any:
    """The samples of a pulse at a coupling line's tone: its complex
    envelope, read-only."""
    import numpy as np

    samples = np.array(values, dtype=complex)
    samples.flags.writeable = False
    return samples


def _tree_pulses(backend: Any, scheduled: Any) -> list[Any]:
    """``_coupling_pulses``' pulses read from ``_program_tree``, for a
    program the one-pass read does not read (one that moves qudits)."""
    from ..controller import sample_waveform

    lines, nodes, _, *_ = _program_tree(backend, scheduled)
    out: list[Any] = []

    def walk(nodes: Any, trips: tuple[Any, ...], arms: tuple[bool, ...]) -> None:
        for node in nodes:
            kind = node[0]
            if kind == "drive" and node[3] == -1 and lines[node[2]][0] == "coupling":
                waveform = node[8] if len(node) > 8 else None
                samples = None
                if waveform is not None and node[5] is not None and not node[7]:
                    samples = _real(sample_waveform(waveform, node[5]))
                out.append((node[2], node[4], samples, trips, arms, None, None))
            elif kind == "for":
                walk(node[2], (*trips, node[1]), arms)
            elif kind == "if":
                walk(node[1], trips, (*arms, True))
                walk(node[2], trips, (*arms, False))

    walk(nodes, (), ())
    return out


def _off_line(
    nodes: Any,
    definitions: Any,
    trips: tuple[Any, ...],
    arms: tuple[bool, ...],
    call: Any,
) -> list[Any]:
    """The drives of tree *nodes* whose tone is not their line's own, as
    ``_drive_tones`` lists them. In the nodes of a function a call runs
    (*call* is that call's node), each drive is given on the call's line,
    at the call's start plus its own, with the tone None."""
    out: list[Any] = []
    for node in nodes:
        kind = node[0]
        if kind == "drive":
            if call is None:
                if node[3] == node[2] and node[2] >= 0:
                    continue
            else:
                _, site, place, _, start, duration, shifts, *rest = node
                taken = call[4]
                line = taken[place] if 0 <= place < len(taken) else -1
                start = None if start is None or call[2] is None else call[2] + start
                shifts = [*call[3], *shifts] if start is not None else []
                node = ("drive", site, line, None, start, duration, shifts, *rest)
            out.append((node, trips, arms))
        elif kind == "for":
            out += _off_line(node[2], definitions, (*trips, node[1]), arms, call)
        elif kind == "if":
            out += _off_line(node[1], definitions, trips, (*arms, True), call)
            out += _off_line(node[2], definitions, trips, (*arms, False), call)
        elif kind == "call" and node[1] in definitions:
            if call is not None:
                # A call in a called function: its lines and start in the
                # outer caller's numbers.
                taken = call[4]
                lines = tuple(taken[k] if 0 <= k < len(taken) else -1 for k in node[4])
                at = None if node[2] is None or call[2] is None else call[2] + node[2]
                node = ("call", node[1], at, [*call[3], *node[3]], lines)
            out += _off_line(definitions[node[1]], definitions, trips, arms, node)
    return out


def _with_coupling_waveforms(scheduled: Any, tree: Any) -> Any:
    """*tree*, of a program that holds a coupling line, with the waveform
    and amplitude of each pulse on such a line with no tone appended to its
    node, from the walk that checks the coupling lines' limits (it lists a
    long rolled loop's events once). A node is matched to the first event
    of the same line and start in a loop's first round, in the order of the
    program; the nodes of a function a kept call runs get None for both.
    The walk reads the program with its values in."""
    from ..controller import _AMPLITUDES, _PARAMETERS

    module = scheduled._concrete()
    with scheduled._lock:
        _, events = module.coupled_controller_events(_PARAMETERS, _AMPLITUDES, None, [], [])
    found: dict[tuple[int, int], list[Any]] = {}
    for event in events:
        if event.get("kind") != "drive" or event.get("frequency_hz") is not None:
            continue
        if any(event.get("iteration") or ()):
            continue
        found.setdefault((event["line"], event["start_cycles"]), []).append(event)

    lines = tree[0]

    def coupling(line: int, called: bool) -> bool:
        # In a called function's nodes a line is the place of a line
        # argument, whose role the tree does not say: every pulse there of
        # no tone is on a coupling line (pulse.drive_baseband).
        return called or (0 <= line < len(lines) and lines[line][0] == "coupling")

    def given(nodes: Any, events: dict[tuple[int, int], list[Any]] | None) -> list[Any]:
        out: list[Any] = []
        for node in nodes:
            kind = node[0]
            if kind == "drive" and node[3] == -1 and coupling(node[2], events is None):
                event = None
                if events is not None:
                    waiting = events.get((node[2], node[4]))
                    event = waiting.pop(0) if waiting else None
                waveform = None if event is None else event.get("waveform")
                amplitude = None if event is None else event.get("amplitude")
                out.append((*node, waveform, amplitude))
            elif kind == "for":
                out.append((kind, node[1], given(node[2], events)))
            elif kind == "if":
                out.append((kind, given(node[1], events), given(node[2], events)))
            else:
                out.append(node)
        return out

    nodes, definitions = tree[1], tree[2]
    return (
        lines,
        given(nodes, found),
        {name: given(body, None) for name, body in definitions.items()},
        *tree[3:],
    )


def _moved_tree(backend: Any, scheduled: Any, tree: Any) -> Any:
    """*tree*, of a program that moves qudits, for *backend*: each move
    line named as the control system names it, or ``IncompatibleBackendError``
    for a backend that does not play move lines."""
    from .._move_lines import lines_of

    found = lines_of(scheduled.options.machine)
    lines = list(tree[0])
    for index, line in enumerate(lines):
        if line[0] != "move":
            continue
        k = line[2]
        name = found[k].name if 0 <= k < len(found) else None
        if getattr(backend, "move_lines", False) is not True:
            label = getattr(backend, "name", None) or type(backend).__name__
            what = f"move line {name!r}" if name else f"move line {k}"
            raise IncompatibleBackendError(
                f"backend {label!r} does not play move lines, and this program moves qudits "
                f"on {what} (line {index}); a backend that carries qudits between sites says "
                "so with move_lines = True"
            )
        lines[index] = ("move", (), name)
    return (lines, *tree[1:])
