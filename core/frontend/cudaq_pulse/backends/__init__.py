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

from .._errors import InvalidTypeError, InvalidValueError, NotFoundError, PulseError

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
        raise InvalidTypeError(f"a backend factory must be callable, got {factory!r}")
    with _lock:
        _registered[name] = factory
        _loaded.pop((name, "registered"), None)


def unregister(name: str) -> None:
    """Remove a backend ``register`` added.

    Does nothing when *name* was never registered. An installed backend
    of the same name is unaffected, and ``get`` finds it again.
    """
    with _lock:
        _registered.pop(name, None)
        _loaded.pop((name, "registered"), None)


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
            # The factory runs without the lock: it may ask the registry
            # anything, and a slow factory blocks nobody. If *name* was
            # registered again meanwhile, the backend just built is the old
            # factory's, so it is not cached for the new one.
            backend = _instance(name, factory)
            with _lock:
                if _registered.get(name) is factory:
                    backend = _loaded.setdefault(key, backend)
        return backend
    found = _entry_points().get(name)
    if found is None:
        installed = ", ".join(available()) or "none"
        raise BackendNotFoundError(
            f"no controller backend {name!r} is installed (installed: {installed}); "
            f"a backend registers an entry point in the {GROUP!r} group"
        )
    key = (name, found.value)
    with _lock:
        backend = _loaded.get(key)
    if backend is None:
        backend = _instance(name, _load(name, found))
        with _lock:
            backend = _loaded.setdefault(key, backend)
    return backend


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

    A program that holds a coupling line (a ``("coupling", qudits)`` entry
    in ``lines``) is given only to a backend that says it plays them, with
    ``coupling_lines = True``: a drive on such a line is the line's own
    samples, at baseband or at the line's tone, which a backend that reads
    every drive as a qudit's would play on a qudit's drive output. Any other
    backend is refused with ``IncompatibleBackendError``.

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
    with scheduled._lock:
        tree: Any = read(module).tree()
    if getattr(backend, "coupling_lines", False) is not True:
        for index, line in enumerate(tree[0]):
            if line[0] == "coupling":
                name = getattr(backend, "name", None) or type(backend).__name__
                raise IncompatibleBackendError(
                    f"backend {name!r} does not play coupling lines, and this program holds "
                    f"one (line {index}, {line!r}); a backend that plays them on their own "
                    "outputs says so with coupling_lines = True"
                )
    if module.moves:
        tree = _moved_tree(backend, scheduled, tree)
    return tree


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
