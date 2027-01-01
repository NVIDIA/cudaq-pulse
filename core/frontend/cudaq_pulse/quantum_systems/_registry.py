# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The process quantum system, chosen outside user code.

``quantum_system()`` with no argument returns the quantum system named by
the ``CUDAQ_PULSE_QUANTUM_SYSTEM`` environment variable, which
``python -m cudaq_pulse --quantum-system NAME script.py`` sets for the script it
runs. A name is a registered quantum system, optionally with an argument after a
colon (``transmon_lattice:4``), or the path of a system file, which
``QuantumSystem.load`` reads. There is no default: ``quantum_system()`` without
one raises ``NoProcessQuantumSystemError``. Kernel calls never read the process quantum system;
they run on the quantum system of their qudit handles.
"""

from __future__ import annotations

import inspect
import os
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .._errors import (
    InvalidTypeError,
    InvalidValueError,
    NotFoundError,
    PulseError,
    _closest,
    _hide,
    _public_name,
)
from .base import _Description

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from .._device import QuantumSystem

ENV_VAR = "CUDAQ_PULSE_QUANTUM_SYSTEM"

QuantumSystemFactory = Callable[[str | None], Any]


class NoProcessQuantumSystemError(PulseError, RuntimeError):
    """``quantum_system()`` was called with no argument and ``CUDAQ_PULSE_QUANTUM_SYSTEM``
    names no process quantum system."""


_public_name(NoProcessQuantumSystemError)


class UnknownQuantumSystemError(NotFoundError):
    """A quantum system name, given to ``quantum_system()``, in a system file or in
    ``CUDAQ_PULSE_QUANTUM_SYSTEM``, is not registered; the message lists the
    registered ones."""


def _no_argument(name: str, factory: Callable[[], Any]) -> QuantumSystemFactory:
    def make(arg: str | None) -> Any:
        if arg is not None:
            raise InvalidValueError(f"quantum system {name!r} takes no argument, got {arg!r}")
        return factory()

    return make


def _lattice(name: str, factory: Callable[..., Any]) -> QuantumSystemFactory:
    def make(arg: str | None) -> Any:
        count, colon, topology = (arg or "").partition(":")
        if not (
            count.isascii() and count.isdigit() and count == str(int(count)) and int(count) >= 1
        ):
            if count:
                raise InvalidValueError(
                    f"quantum system {name!r} takes a qudit count of 1 or more, got {count!r}; "
                    f"e.g. {name}:4 or {name}:4:ring"
                )
            raise InvalidValueError(
                f"quantum system {name!r} needs a qudit count, e.g. {name}:4 or {name}:4:ring"
            )
        if colon and not topology:
            raise InvalidValueError(
                f"quantum system {name!r} has an empty topology after the second colon; "
                "use 'linear', 'ring', or 'grid'"
            )
        topologies = ("linear", "ring", "grid")
        if colon and topology not in topologies:
            close = _closest(topology.lower(), topologies)
            hint = f"; did you mean {close!r}?" if close else ""
            raise InvalidValueError(
                f"quantum system {name!r} is a line, a ring or a grid ('{name}:{count}', "
                f"'{name}:{count}:ring' or '{name}:{count}:grid'); got {topology!r}{hint}"
            )
        return factory(int(count), topology=topology) if colon else factory(int(count))

    return make


def _atom_array(arg: str | None) -> Any:
    """``"atom_array:N"`` or ``"atom_array:N:grid"``: the neutral-atom
    module is loaded only when the name is looked up."""
    count, colon, topology = (arg or "").partition(":")
    # A count in ASCII digits, with no leading zero, of 1 or more, so the
    # name a system is given is the one it is built under.
    if not (count.isascii() and count.isdigit() and count == str(int(count)) and int(count) >= 1):
        raise InvalidValueError(
            "quantum system 'atom_array' needs an atom count of 1 or more, "
            "e.g. atom_array:16 or atom_array:16:grid" + ("" if arg is None else f"; got {arg!r}")
        )
    if colon and topology != "grid":
        close = _closest(topology.lower(), ("grid",))
        hint = f"; did you mean {close!r}?" if close else ""
        raise InvalidValueError(
            f"quantum system 'atom_array' is a row or a grid ('atom_array:{count}' or "
            f"'atom_array:{count}:grid'); got {topology!r}{hint}"
        )
    from .neutral_atom import _described_atom_array

    return _described_atom_array(int(count), topology=topology or "linear")


def _cat_chain(arg: str | None) -> Any:
    """``"cat_chain:N"``: the cat-qubit module is loaded only when the name
    is looked up."""
    count = arg or ""
    if not (count.isascii() and count.isdigit() and count == str(int(count)) and int(count) >= 1):
        raise InvalidValueError(
            "quantum system 'cat_chain' needs a cat count of 1 or more, e.g. cat_chain:3"
            + ("" if arg is None else f"; got {arg!r}")
        )
    from .cat import _described_cat_chain

    return _described_cat_chain(int(count))


def _builtin_factories() -> dict[str, QuantumSystemFactory]:
    from .transmon import _described_lattice, _described_surface17

    return {
        "transmon_surface17": _no_argument("transmon_surface17", _described_surface17),
        "transmon_lattice": _lattice("transmon_lattice", _described_lattice),
        "atom_array": _atom_array,
        "cat_chain": _cat_chain,
    }


_lock = threading.Lock()
_factories: dict[str, QuantumSystemFactory] = {}
_resolved: dict[str, QuantumSystem] = {}


def _registry() -> dict[str, QuantumSystemFactory]:
    if not _factories:
        with _lock:
            if not _factories:
                _factories.update(_builtin_factories())
    return _factories


def register_quantum_system(name: str, factory: QuantumSystemFactory) -> None:
    """Make *factory* available as ``quantum_system("name[:arg]")`` and
    ``CUDAQ_PULSE_QUANTUM_SYSTEM=name[:arg]``.

    *factory* receives the text after the colon, or ``None``, and returns a
    ``QuantumSystem`` (or an object with ``to_quantum_system()``), as
    ``pulse.quantum_system(name=..., qudits=...)`` builds one; the name gives
    its qudits, couplings and model. A factory that cannot be called with that
    one argument is an ``InvalidTypeError`` here, not when the system is first
    asked for. Registering a name that is taken, a shipped one included,
    replaces it for the whole process. Which quantum system a process uses is
    still chosen by the environment.

    Example::

        import cudaq_pulse as pulse
        from cudaq_pulse.quantum_systems import PhysicalQudit
        from cudaq_pulse.systems import register_quantum_system

        def pair(arg):
            return pulse.quantum_system(
                name="pair",
                qudits={
                    0: PhysicalQudit(0, 5.0e9, 30.0, 20.0, anharmonicity_hz=-3e8),
                    1: PhysicalQudit(1, 5.1e9, 30.0, 20.0, anharmonicity_hz=-3e8),
                },
            )

        register_quantum_system("pair", pair)
        qs = pulse.quantum_system("pair")
        print(qs.name, len(qs.qudits))  # pair 2
    """
    if not isinstance(name, str):
        raise InvalidTypeError(f"a quantum system name is a str, got {type(name).__name__}")
    if not name or ":" in name or name != name.strip():
        raise InvalidValueError(f"invalid quantum system name {name!r}")
    if not callable(factory):
        raise InvalidTypeError(
            f"the factory of quantum system {name!r} must be callable, got {type(factory).__name__}"
        )
    _check_takes_one_argument(name, factory)
    registry = _registry()
    with _lock:
        registry[name] = factory
        for spec in [s for s in _resolved if s.partition(":")[0] == name]:
            del _resolved[spec]


def _check_takes_one_argument(name: str, factory: Callable[..., Any]) -> None:
    """Refuse a *factory* that cannot be called with the one positional
    argument ``make_quantum_system`` passes it. A factory whose signature
    cannot be read (a builtin) is accepted."""
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return
    try:
        signature.bind(None)
    except TypeError:
        got = (
            "a function of no arguments"
            if not signature.parameters
            else f"a function with signature {signature}"
        )
        raise InvalidTypeError(
            f"the factory of quantum system {name!r} takes the text after the colon, "
            f"or None; got {got}"
        ) from None


def available_quantum_systems() -> list[str]:
    """Names that ``quantum_system()`` and ``CUDAQ_PULSE_QUANTUM_SYSTEM`` accept.

    The list is sorted, and it includes names added with
    ``register_quantum_system``. Some names take an argument after a colon:
    ``"transmon_lattice"`` on its own is an error — a lattice needs a qudit
    count, so pass ``"transmon_lattice:4"`` (or ``"transmon_lattice:4:ring"``
    for a ring topology), ``"cat_chain:3"`` a line of cats and
    ``"atom_array:16"`` (or ``"atom_array:16:grid"``) an array of atoms. Each
    shipped name is also a function of ``pulse.systems`` that builds the same
    system: ``pulse.systems.transmon_lattice(4)``.

    Example::

        available_quantum_systems()
        ['atom_array', 'cat_chain', 'transmon_lattice', 'transmon_surface17']
    """
    registry = _registry()
    with _lock:
        return sorted(registry)


def make_quantum_system(spec: str) -> _Description:
    """The description of a registered name with its optional argument."""
    name, colon, arg = spec.partition(":")
    factory = _registry().get(name)
    if factory is None:
        names = available_quantum_systems()
        close = _closest(name, names)
        suggestion = f"{close}{spec[len(name) :]}" if close else ""
        hint = f"did you mean {suggestion!r}? " if close else ""
        raise UnknownQuantumSystemError(
            f"no registered quantum system {spec!r}; {hint}the registered names are "
            f"{', '.join(names)}"
        )
    target = factory(arg if colon else None)
    if isinstance(target, _Description):
        return target
    if hasattr(target, "to_quantum_system"):
        target = target.to_quantum_system()
    from .._device import QuantumSystem

    if not isinstance(target, QuantumSystem):
        raise InvalidTypeError(
            f"quantum system factory {name!r} returned {type(target).__name__}, not a QuantumSystem"
        )
    return target._description


def names_system_file(spec: str) -> bool:
    """Whether *spec*, a value of ``CUDAQ_PULSE_QUANTUM_SYSTEM``, is the path of a
    system file: it ends in ``.json`` or names a file. A registered name is never one."""
    if spec.partition(":")[0] in _registry():
        return False
    return spec.lower().endswith(".json") or os.path.isfile(spec)


def system_directory_error(spec: str) -> str | None:
    """Error message when *spec* names a directory instead of a system file or
    registered name; ``None`` otherwise. A registered name always wins."""
    if spec.partition(":")[0] in _registry() or not os.path.isdir(spec):
        return None
    example = os.path.join(spec, "lab.json")
    names = ", ".join(available_quantum_systems())
    return (
        f"{spec} is a directory, not a system file; give the path of a system file, "
        f"such as {example}, or a registered name: {names}"
    )


def current_quantum_system() -> QuantumSystem:
    """The process quantum system; ``NoProcessQuantumSystemError`` if none is
    configured. A system file is read whole, with its layout, calibration and
    control system.

    Resolved once per distinct ``CUDAQ_PULSE_QUANTUM_SYSTEM`` value.
    """
    spec = os.environ.get(ENV_VAR)
    if not spec:
        raise NoProcessQuantumSystemError(_no_quantum_system_message())
    resolved = _resolved.get(spec)
    if resolved is None:
        from .._device import QuantumSystem, _calibrated

        if names_system_file(spec):
            fresh = QuantumSystem.load(spec)
        else:
            fresh = _calibrated(
                make_quantum_system(spec), spec, f"env {ENV_VAR}={spec}", None, None
            )
        with _lock:
            resolved = _resolved.setdefault(spec, fresh)
    return resolved


def _no_quantum_system_message() -> str:
    return (
        "quantum_system() with no argument returns the process quantum system, and none is "
        'configured: name one, as quantum_system("transmon_surface17"), '
        "or set one of:\n"
        f"    {ENV_VAR}=transmon_surface17 python script.py\n"
        "    python -m cudaq_pulse --quantum-system transmon_surface17 script.py\n"
        f"Available quantum systems: {', '.join(available_quantum_systems())}"
    )
