# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quantum systems and qudit handles.

A ``QuantumSystem`` is a read-only description of one machine: its calibrated
physics and its layout, which maps the user's qudit numbering to its
carriers. ``qs.qudits[i]`` is a ``Qudit``: a handle that
names one carrier of that quantum system. A kernel called with handles runs on their
quantum system, so one compiled kernel serves every quantum system it is called with.

Quantum systems compare by content: two quantum systems built from the same values are equal
and share compiled kernels. The content is the physics, layout and
calibration (a shipped one by name, measurement run and file, any other by its
values); ``name`` and ``source`` are labels, and equal quantum systems may differ
in them.
"""

from __future__ import annotations

import dataclasses
import operator
import os
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from operator import attrgetter
from typing import TYPE_CHECKING, Any, Literal, overload

from ._errors import (
    IndexOutOfRangeError,
    InvalidTypeError,
    InvalidValueError,
    NotFoundError,
    Problem,
    PulseError,
    QuantumSystemDefinitionError,
    _closest,
    _count,
    _hide,
    _public_name,
    _ranges,
    _short_traceback,
)
from .quantum_systems._registry import (
    NoProcessQuantumSystemError,
    UnknownQuantumSystemError,
    _registry,
    make_quantum_system,
)
from .quantum_systems.base import (
    _DESCRIPTION_FIELDS,
    _DRIVE_FRAMES,
    _TRANSMON,
    PhysicalQudit,
    _as_float,
    _Description,
    _DressedTones,
    _exchange_pairs,
    dressed_frequencies,
)
from .quantum_systems.models import SimulationModel

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

try:
    # hashlib's own blake2b, without hashlib's import of OpenSSL (a millisecond).
    from _blake2 import blake2b as _blake2b
except ImportError:  # pragma: no cover - CPython builds without the _blake2 module
    from hashlib import blake2b as _blake2b

if TYPE_CHECKING:
    from array import array

    import numpy as np
    import numpy.typing as npt

    from ._stored_gate import StoredGate
    from ._system import ControlSystem
    from .gates import Gate
    from .kernel._kernel import Kernel
    from .quantum_systems.base import (
        Coupling,
        DragPulse,
        ReadoutCrosstalk,
        ReadoutPulse,
        ResidualZZ,
        VirtualZ,
    )
    from .quantum_systems.calibration import Calibration

    type _MaybeSystem = QuantumSystem | None

__all__ = [
    "QuantumSystem",
    "QuantumSystemMismatchError",
    "NoQuantumSystemError",
    "Qudit",
    "Register",
    "quantum_system",
]


class NoQuantumSystemError(NoProcessQuantumSystemError):
    """A kernel was called without qudit handles, reads none from its globals
    or closures, and was not compiled for a quantum system, so it has no
    quantum system to run on. The process quantum system is never used for a
    kernel call."""


class QuantumSystemMismatchError(PulseError, RuntimeError):
    """A kernel call mixes handles of different quantum systems, passed or read
    from the kernel's globals and closures, or of an unpinned one."""


_public_name(NoQuantumSystemError, QuantumSystemMismatchError)


_CARRIER = "qudit"
_CONFIG_KEYS = (
    "format",
    "written_by",
    "name",
    "qudits",
    "couplings",
    "residual_zz",
    "model",
    "attribution",
    "layout",
    "calibration",
    "measurement_run",
    "control_system",
    "clock_ghz",
    "frames",
    "readout_crosstalk",
    "sites",
    "zones",
)
# What QuantumSystem.replace changes on the description besides its fields.
_REPLACED_TOO = frozenset({"frames", "readout_crosstalk"})
# The keys that build a quantum system rather than name a registered one.
_BUILT_KEYS = ("qudits", "couplings", "residual_zz", "model", "attribution", "sites", "zones")
# Reserved for a model of how carriers move.
_RESERVED_CONFIG = frozenset({"moves", "transport"})
# Whether no qudit gives a site, read of every qudit at once.
_SITE = attrgetter("site")
_UNSITED = frozenset({None}).issuperset


def _read_only(array: Any) -> Any:
    array.setflags(write=False)
    return array


# What a readout adds to a fingerprint: its ``_content`` if it says what to
# hold (a DispersiveReadout leaves out fields it took later while they keep
# their defaults, so that a quantum system that does not state them keeps
# the fingerprint it had), else its values.
def _readout_content(readout: Any) -> tuple[Any, ...]:
    content = getattr(readout, "_content", None)
    values: tuple[Any, ...] = readout._values if content is None else content()
    return values


# What the fingerprint adds for *model*, of a class made outside cudaq_pulse:
# the values it holds, by name, which its repr need not show. NumPy prints an
# array in full, each number exactly.
def _model_state(model: Any) -> str:
    import sys

    import numpy as np

    state: Any = object.__getstate__(model)
    values: dict[str, Any] = {}
    for part in state if isinstance(state, tuple) else (state,):
        values.update(part or {})
    shown = [(name, _as_float(values[name])) for name in sorted(values)]
    with np.printoptions(threshold=sys.maxsize, floatmode="unique", formatter=None, legacy=False):
        return repr(shown)


# Content hash of everything a compiled kernel depends on, and of the
# calibration the quantum system holds: quantum systems of one fingerprint are one quantum
# system.
def _fingerprint(target: _Description, layout: tuple[int, ...], calibration: Any) -> str:
    def component(part: Any) -> Any:
        if part is None:
            return None
        return type(part).__name__, tuple(map(_as_float, part._values))

    qudits = [
        (
            q.index,
            _as_float(q.frequency_hz),
            _as_float(q.anharmonicity_hz),
            _as_float(q.t1_us),
            _as_float(q.t2_star_us),
            _as_float(q.t2_echo_us),
            _as_float(q.thermal_population),
            component(q.drive),
            None
            if (readout := q.readout) is None
            else (type(readout).__name__, tuple(map(_as_float, _readout_content(readout)))),
            q._calibrations._content,  # type: ignore[attr-defined]
        )
        # A qudit's own energies, where it gives them.
        + (() if q.energies_hz is None else (q.energies_hz,))
        for q in sorted(target.qudits.values(), key=lambda q: q.index)
    ]
    couplings = [
        (c.qudits, _as_float(c.strength_hz), c._calibrations._content)  # type: ignore[attr-defined]
        for c in target.couplings
    ]
    residual_zz = [(x.qudits, _as_float(x.rate_hz)) for x in target.residual_zz]
    content: tuple[Any, ...] = (
        target.model,
        _as_float(target.clock_ghz),
        qudits,
        couplings,
        residual_zz,
        layout,
    )
    # frames="dressed", no readout crosstalk and no residual ZZ entry that
    # names levels are the default and add nothing; the others do.
    content += target._fingerprint_extra
    # Uncalibrated quantum systems keep their fingerprints.
    if calibration is not None:
        content += (calibration._identity,)
    # A cudaq_pulse model's repr is all it holds.
    model = target.model
    if model is not None and not type(model).__module__.startswith("cudaq_pulse."):
        content += (_model_state(model),)
    return _blake2b(repr(content).encode(), digest_size=16).hexdigest()


class Qudit:
    """A handle naming one carrier of a quantum system.

    ``index`` is the carrier's index in the quantum system (the layout is applied
    when the handle is created); ``logical`` is the position the user
    indexed. A handle is identity, not location.
    """

    __slots__ = ("quantum_system", "carrier", "index", "logical", "_key")

    quantum_system: QuantumSystem
    carrier: str
    index: int
    logical: int

    def __init__(self, quantum_system: QuantumSystem, index: int, logical: int) -> None:
        self.quantum_system = quantum_system
        self.carrier = _CARRIER
        self.index = index
        self.logical = logical
        self._key = (quantum_system.fingerprint, _CARRIER, index)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Qudit) and other._key == self._key

    def __hash__(self) -> int:
        return hash(self._key)

    # Read-only: a copy is the handle itself.
    def __copy__(self) -> Qudit:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Qudit:
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        return (Qudit, (self.quantum_system, self.index, self.logical))

    @property
    def dressed_frequency_hz(self) -> float | None:
        """The qudit's 0-1 frequency in Hz with its quantum system's
        couplings included: the frequency its drive tone plays at. Without
        couplings it is the qudit's ``frequency_hz``, which stays the bare
        value the Hamiltonian uses. Where the qudits give their frequencies
        as offsets from a shared reference it is an ``Offset`` from it, and
        where they give none it is ``None``.

        Example::

            import cudaq_pulse as pulse

            qs = pulse.quantum_system("transmon_surface17")
            q = qs.qudits[0]
            print(f"Qudit 0 bare 0-1: {qs.qudit_freq[0] / 1e9:.6f} GHz")
            print(f"Qudit 0 dressed 0-1: {q.dressed_frequency_hz / 1e9:.6f} GHz")

            # Qudit 0 bare 0-1: 3.885000 GHz
            # Qudit 0 dressed 0-1: 3.884969 GHz
        """
        system = self.quantum_system
        frequency = float(system.frequencies[self.index])
        frame = system._description._frame
        if frame == "absolute":
            return frequency
        if frame == "shared_reference":
            from .quantum_systems.base import Offset

            return Offset(frequency)
        return None

    def __repr__(self) -> str:
        return (
            f"<Qudit {self.logical} -> {self.carrier} {self.index} of {self.quantum_system.name}>"
        )

    if TYPE_CHECKING:

        @overload
        def get_calibration(
            self,
            gate: Literal[Gate.X, Gate.X90, Gate.Y, Gate.Y90],
            transition: tuple[int, int] = (0, 1),
        ) -> DragPulse: ...
        @overload
        def get_calibration(
            self,
            gate: Literal[Gate.Z, Gate.S, Gate.T],
            transition: tuple[int, int] = (0, 1),
        ) -> VirtualZ: ...
        @overload
        def get_calibration(
            self, gate: Literal[Gate.READOUT], transition: tuple[int, int] = (0, 1)
        ) -> ReadoutPulse: ...
        @overload
        def get_calibration(
            self, gate: Gate, transition: tuple[int, int] = (0, 1)
        ) -> DragPulse | VirtualZ | ReadoutPulse: ...

    def get_calibration(self, gate: Any, transition: tuple[int, int] = (0, 1)) -> Any:
        """The calibrated pulse of *gate* on this qudit of its quantum system, as
        ``get_drive_line(q).get_calibration(gate)`` (``X`` to ``T``) and
        ``get_readout_line(q).get_calibration(pulse.gates.READOUT)`` give it
        in a kernel; see ``PhysicalQudit.get_calibration``."""
        return self.quantum_system._description.qudits[self.index].get_calibration(gate, transition)


class Register(Sequence[Qudit]):
    """An ordered selection of qudit handles of one quantum system.

    Make one from a system's qudits: ``qs.qudits[0:4]`` takes the first
    four, ``qs.qudits[[0, 2]]`` takes qudits 0 and 2. A kernel parameter
    annotated ``pulse.Register`` is a runtime value: the kernel compiles
    once for each register length and then runs on any qudits of the
    system. A register supports ``len()``, indexing, slicing and
    iteration: indexing with an ``int`` gives a ``Qudit``, while a slice
    or a list of indexes gives another ``Register``.

    Example::

        qs = pulse.quantum_system("transmon_surface17")
        reg = qs.qudits[0:4]
        len(reg)                    # 4
        reg[1::2]                   # Register([1, 3])
        [q.logical for q in reg]    # [0, 1, 2, 3]

    See "Quantum systems" for how a system names its qudits, and
    "Arguments" in "Calling and Compiling Kernels" for how a register
    parameter is compiled.
    """

    __slots__ = ("_qudits",)

    def __init__(self, qudits: Sequence[Qudit]) -> None:
        qudits = tuple(qudits)
        for position, qudit in enumerate(qudits):
            if not isinstance(qudit, Qudit):
                raise InvalidTypeError(
                    f"a Register holds Qudit handles; item {position} is {type(qudit).__name__}"
                )
            first, other = qudits[0].quantum_system, qudit.quantum_system
            if other is not first:
                got = f"qudits of {first.name} and {other.name}"
                if other.name == first.name:
                    got = f"qudits of two separate quantum systems, both named {other.name!r}"
                if other == first:
                    got += (
                        ", with the same definition, as two pulse.quantum_system() calls"
                        " make; pass handles of one quantum system"
                    )
                raise InvalidValueError(f"a Register holds qudits of one quantum system; got {got}")
        self._qudits = qudits

    def __len__(self) -> int:
        return len(self._qudits)

    @overload
    def __getitem__(self, index: int) -> Qudit: ...
    @overload
    def __getitem__(self, index: slice | Sequence[int]) -> Register: ...

    def __getitem__(self, index: Any) -> Qudit | Register:
        qudit: Qudit
        try:
            if index.__class__ is int:
                qudit = self._qudits[index]
                return qudit
            if isinstance(index, bool):
                raise _not_an_index(index)
            if isinstance(index, slice):
                return _register(self._qudits[index])
            if isinstance(index, Sequence) and not isinstance(index, str):
                if any(isinstance(i, bool) for i in index):
                    raise _not_an_index(index)
                return _register([self._qudits[i] for i in index])
            qudit = self._qudits[index]
        except IndexError:
            raise _out_of_range(index, len(self._qudits), self._owner()) from None
        except TypeError:
            if isinstance(index, slice):
                raise
            raise _not_an_index(index) from None
        return qudit

    def _owner(self) -> str:
        return "the register"

    def __iter__(self) -> Iterator[Qudit]:
        return iter(self._qudits)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Register) and other._qudits == self._qudits

    def __hash__(self) -> int:
        return hash(self._qudits)

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self._qudits,))

    def __repr__(self) -> str:
        return f"Register({[q.logical for q in self._qudits]})"


# A register of *qudits*, handles of a register already, so not checked again.
def _register(qudits: Sequence[Qudit]) -> Register:
    register = object.__new__(Register)
    register._qudits = tuple(qudits)
    return register


class _Handles:
    """``qs.qudits``: index with an int, a list of ints or a slice."""

    __slots__ = ("_all",)

    def __init__(self, qudits: tuple[Qudit, ...]) -> None:
        self._all = _DeviceRegister(qudits)

    def __len__(self) -> int:
        return len(self._all)

    def __iter__(self) -> Iterator[Qudit]:
        return iter(self._all)

    @overload
    def __getitem__(self, index: int) -> Qudit: ...
    @overload
    def __getitem__(self, index: slice | Sequence[int]) -> Register: ...

    def __getitem__(self, index: Any) -> Qudit | Register:
        handles: Qudit | Register = self._all[index]
        return handles

    def __reduce__(self) -> tuple[Any, ...]:
        return (_Handles, (self._all._qudits,))

    # One line for any size; a system with no qudits has no handle to name it.
    def __repr__(self) -> str:
        n = _count(len(self), "qudit")
        return f"<{n} of {self._all._qudits[0].quantum_system.name}>" if len(self) else f"<{n}>"


class _DeviceRegister(Register):
    """All the qudits of a quantum system, which its errors name."""

    __slots__ = ()

    # The handles a quantum system makes, which need no check.
    def __init__(self, qudits: tuple[Qudit, ...]) -> None:
        self._qudits = qudits

    def _owner(self) -> str:
        return (
            f"quantum system {self._qudits[0].quantum_system.name!r}"
            if self._qudits
            else "the quantum system"
        )


# The error for *index*, which names a qudit past the *n* of *owner*.
def _out_of_range(index: Any, n: int, owner: str) -> IndexOutOfRangeError:
    wrong = index
    if isinstance(index, Sequence) and not isinstance(index, str):
        wrong = next((i for i in index if isinstance(i, int) and not -n <= i < n), index)
    if n == 0:
        return IndexOutOfRangeError(f"qudit index {wrong!r} is out of range: {owner} has no qudits")
    return IndexOutOfRangeError(
        f"qudit index {wrong!r} is out of range: {owner} has {_count(n, 'qudit')}, "
        f"indexed 0 to {n - 1} (or -{n} to -1)"
    )


# The error for *index*, which is not an int, a slice or a sequence of ints.
def _not_an_index(index: Any) -> InvalidTypeError:
    wrong = index
    if isinstance(index, Sequence) and not isinstance(index, str):
        wrong = next(
            (i for i in index if isinstance(i, bool) or not hasattr(i, "__index__")), index
        )
    message = (
        f"a register is indexed by an int, a slice or a list of ints, got {type(wrong).__name__}"
    )
    if isinstance(wrong, str):
        message += f"; to find a qudit by its label, use qs.qudit({wrong!r})"
    return InvalidTypeError(message)


class QuantumSystem:
    """A read-only machine description; see the module docstring.

    ``clock_ghz`` is the program clock: kernels count time in its cycles.
    ``pulse.quantum_system(..., clock_ghz=)`` (a system file's ``"clock_ghz"``) sets
    it; else the fastest clock of the control
    system's controllers, when every other one divides it (controllers whose
    clocks do not divide evenly need it declared); else the quantum system's own. Each
    controller may run its own clock, a whole-cycle ratio of it (see
    ``cudaq_pulse.controller``).

    ``qudit_freq[q]`` is the 0-1 transition frequency of qudit ``q`` (Hz) and
    ``transition_freq[q, i, j]`` that of levels ``i`` and ``j`` (the upper
    level's energy less the lower's, in either order of ``i`` and ``j``),
    over the levels the system's model gives each qudit (NaN past a qudit's
    last level); both are indexed by the user's qudit numbering and are
    read-only arrays.
    ``control_system`` is the ``ControlSystem`` that plays it, if given;
    ``compile(kernel, quantum_system=dev)`` checks every program against it.

    A ``Drift`` (``cudaq_pulse.quantum_systems.drift``) gives the system at
    an age, ``drift(qs, age)``: ``physical_qudits`` and ``couplings`` are
    its calibrated values, all that compiling reads, and ``true_qudits`` and
    ``true_couplings`` the values ``simulate`` plays. It equals the system
    it was made from: the same fingerprint, compiled programs, exports and
    ``mlir_definitions``. Without drift, ``true_qudits`` is ``physical_qudits`` and
    ``true_couplings`` is ``couplings``.

    ``sites`` are the places its qudits can be, by index, each a position
    ``(x, y)`` or ``(x, y, z)`` in micrometres, and ``zones`` its named sets
    of them (``qs.zones["entangling"]``, a frozenset of site indices); a
    system built without them has ``()`` and an empty mapping.
    """

    # The registered name the quantum system was made from, as ``as_dict`` writes it.
    _spec: str | None = None
    _drift = False
    # Each qudit's dressed 0-1 frequency, in a system whose couplings move
    # some (dressed_frequencies); else None. Worked out with the frequencies
    # when first read (__getattr__), so no class value stands in for it.
    _dressed: dict[int, float] | None
    # What a kernel whose qudits are runtime parameters depends on, made by
    # the first such kernel (_programs._structure).
    _structure: str | None = None
    # The calibration definitions, as (name, text) pairs: part of what a
    # compiled kernel that calls one reads (kernel/_definition_calls.py), so
    # of the keys of its caches. Empty for a system without definitions.
    _definitions_key: tuple[tuple[str, str], ...] = ()

    def __init__(
        self,
        target: _Description,
        *,
        name: str,
        layout: Sequence[int] | None = None,
        source: str = "",
        calibration: Any = None,
        control_system: ControlSystem | None = None,
        clock_ghz: float | None = None,
        _variant: bool = False,
    ) -> None:
        if control_system is not None:
            from ._system import ControlSystem

            if not isinstance(control_system, ControlSystem):
                raise InvalidTypeError(
                    f"QuantumSystem control_system must be a ControlSystem, got {control_system!r}"
                )
        problems: list[Problem] = []
        if clock_ghz is not None or (control_system is not None and control_system._needs_clock):
            from ._clocks import _program_clock

            clock, problems = _program_clock(control_system, clock_ghz, target.clock_ghz)
            if clock is None:
                raise QuantumSystemDefinitionError(problems=problems)
            if clock != target.clock_ghz:
                target = target.replace(clock_ghz=clock)
        layout = (
            tuple(sorted(target.qudits))
            if layout is None
            else _layout(layout, target, name, problems)
        )
        if control_system is not None:
            from ._system import _wiring_problems

            problems.extend(_wiring_problems(control_system, target))
        if layout is None or problems:
            raise QuantumSystemDefinitionError(problems=problems)
        self.control_system = control_system
        # The target before its calibration was applied, as ``as_dict`` writes it.
        self._base_target = target
        self._description = target
        self.name = name
        self.source = source
        # The Calibration the target's fitted values came from, if any.
        self.calibration = calibration
        self.layout = layout
        self.clock_ghz = float(target.clock_ghz)
        self._arrays: tuple[Any, Any] | None = None
        # The frequency tables a compiled module records, as
        # _frequency_tables returns them: (count, 0-1 frequencies, readout
        # tones); none before the first compile.
        self._tables: tuple[int, Any, Any] = (-1, None, None)
        # A variant (replace) makes the rest when it is first read
        # (__getattr__): most are only simulated against, which reads none of it.
        # One with couplings reads its line tones through the dressed method,
        # which makes it first (a class attribute would not).
        if not _variant:
            self._finish()
        elif target.couplings:
            self._line_tones = self._dressed_line_tones  # type: ignore[method-assign]

    # The frequencies, fingerprint, identity and qudit handles.
    def _finish(self) -> None:
        target, layout, control_system = self._description, self.layout, self.control_system
        # The tones' frequencies: each qudit's 0-1 frequency, dressed by the
        # couplings in a system that has some (the Hamiltonian keeps the
        # bare frequency_hz). Those are worked out when first read
        # (__getattr__, _dress): building a large lattice reads none.
        if target.couplings and target.frames == "dressed" and _exchange_pairs(target):
            self._line_tones = self._dressed_line_tones  # type: ignore[method-assign]
        else:
            self.frequencies: Mapping[int, float] = target.frequencies
            # Couplings that move no frequency: kept, so a variant, whose
            # tones go through the dressed method (__init__), reads None
            # without __getattr__. Not read through self.__dict__, which
            # would make every system's attributes dict lookups.
            if target.couplings:
                self._dressed = None
        self.fingerprint = _fingerprint(target, layout, self.calibration)
        # What equality compares: the fingerprint alone without a control
        # system, so comparing such quantum systems costs one string comparison.
        self._identity: Any = (
            self.fingerprint if control_system is None else (self.fingerprint, control_system)
        )
        self.qudits = _Handles(tuple(Qudit(self, p, i) for i, p in enumerate(layout)))

    # Each qudit's 0-1 frequency, dressed by the couplings where they move it.
    def _dress(self) -> None:
        target = self._description
        dressed = dressed_frequencies(target)
        # The dressed table first: another thread that sees the frequencies
        # stored reads it, and must not read None in between.
        self._dressed = dressed
        self.frequencies = target.frequencies if dressed is None else dressed

    def _frequency_arrays(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        if self._arrays is None:
            import numpy as np

            target = self._description
            model = target.model if isinstance(target.model, SimulationModel) else SimulationModel()
            qudits = [target.qudits[p] for p in self.layout]
            levels = [model.levels_of(p) for p in self.layout]
            f01 = np.array([q._frame_hz for q in qudits], dtype=float)
            energies = np.full((len(qudits), max(levels, default=model.levels)), np.nan)
            for row, qudit, n in zip(energies, qudits, levels, strict=False):
                row[:n] = model.energies_hz(qudit, n)
            # A transition's frequency: its upper level's energy less its
            # lower's, for [q, i, j] and [q, j, i] alike; 0.0 between levels
            # of one energy, in either order (adding 0.0 makes a -0.0 one).
            level = np.arange(energies.shape[1])
            transitions = (energies[:, None, :] - energies[:, :, None]) * np.sign(
                level - level[:, None]
            ) + 0.0
            self._arrays = (_read_only(f01), _read_only(transitions))
        return self._arrays

    # The default transition of carrier *index*, and the frequency of
    # each transition its line has a tone for: every transition of a
    # drive line, only the default of a readout line.
    def _line_tones(
        self, index: int, readout: bool
    ) -> tuple[tuple[int, int], Mapping[tuple[int, int], float]]:
        target = self._description
        model = target.model if isinstance(target.model, SimulationModel) else SimulationModel()
        default = model.default_transition
        if index < 0:
            # A runtime qudit: its own tone is bound per call, and no other.
            return default, {}
        qudit = target.qudits[index]
        if readout:
            return default, {default: self._frequency_tables(index + 1)[2][index]}
        return default, model.transitions_hz(qudit, model.levels_of(index))

    # ``_line_tones`` of a system whose couplings dress its qudits: each tone
    # of a drive line at the difference of the qudit's dressed levels, the
    # 0-1 one its dressed frequency, a higher one worked out when a program
    # first plays it (quantum_systems.base._DressedTones).
    def _dressed_line_tones(
        self, index: int, readout: bool
    ) -> tuple[tuple[int, int], Mapping[tuple[int, int], float]]:
        default, tones = QuantumSystem._line_tones(self, index, readout)
        # Reading the dressed table first works it out (__getattr__).
        if self._dressed is None or readout or index < 0:
            return default, tones
        return default, _DressedTones(self._description, index, tones)

    # The 0-1 frequency of carriers 0 to *count* - 1 (or more), and the
    # tone of each one's readout line (its readout's ``frequency_hz``, else
    # its 0-1 frequency), by carrier index, as a compiled module records
    # them, after how many carriers from 0 on the target defines: *count*
    # or more, else the first it lacks (0 Hz in the tables, which then end
    # at its last carrier). Kept (``_tables``) until a caller needs more
    # carriers: a compile makes them for its program's qudits only, not
    # for the whole quantum system.
    def _frequency_tables(self, count: int) -> tuple[int, array[float], array[float]]:
        if self._tables[0] >= count:
            return self._tables
        from array import array

        frequencies, qudits = self.frequencies, self._description.qudits
        carriers: Sequence[int] = range(count)
        try:
            table = array("d", map(frequencies.__getitem__, carriers))
        except KeyError:
            size = min(count, max(frequencies, default=-1) + 1)
            made = self._tables[1]
            if made is not None and len(made) >= size:
                return self._tables
            carriers = [carrier for carrier in sorted(frequencies) if carrier < size]
            table = array("d", bytes(8 * size))
            for carrier in carriers:
                table[carrier] = frequencies[carrier]
            # The first carrier the target lacks.
            count = next((i for i, carrier in enumerate(carriers) if i != carrier), len(carriers))
        # The kept tables only grow: a thread that would keep larger ones
        # looks at them again, and makes the rest and keeps them, under one
        # lock that the tables of every quantum system grow under, so it never
        # keeps smaller tables over larger ones another thread kept meanwhile,
        # and the two reads above find tables at least as large the second
        # time. A call that finds them large enough, above, takes no lock,
        # also on a system that lacks a carrier. The lock is made at the first
        # growth in a process and kept among the attributes of this function:
        # not at import, and not among the attributes of the system or of the
        # module, where an added name makes later reads of the others slower.
        # A process forked from this one drops it (a thread that held it is
        # not in the child; what drops it is registered before the lock is
        # kept, and drops only the lock of what is in this function's place
        # in the child) and makes its own at its first growth. No new local
        # name: the loops keep the local slots they have without the lock, and
        # a growth costs nothing more per carrier.
        if "lock" not in QuantumSystem._frequency_tables.__dict__:
            os.register_at_fork(
                after_in_child=lambda: QuantumSystem._frequency_tables.__dict__.pop("lock", None)
            )
            QuantumSystem._frequency_tables.__dict__.setdefault(
                "lock", __import__("_thread").allocate_lock()
            )
        with QuantumSystem._frequency_tables.lock:  # type: ignore[attr-defined]
            # Tables kept meanwhile are as large as these when they count more
            # carriers, or as many with a 0-1 table that starts with this one
            # (as tuples, then as arrays: value by value, then by length). The
            # tables of one system agree at every carrier both have: its
            # frequency, or 0.0 where the target lacks it.
            if self._tables >= (count, table):
                return self._tables
            for carrier in carriers:
                if qudits[carrier].readout is not None:
                    break
            else:
                # Without a readout, a readout line plays at the 0-1 frequency.
                self._tables = (count, table, table)
                return self._tables
            from operator import attrgetter

            components = list(map(attrgetter("readout"), map(qudits.__getitem__, carriers)))
            try:
                given = list(map(attrgetter("frequency_hz"), components))
            except AttributeError:
                given = [None if r is None else r.frequency_hz for r in components]
            if not _ONLY_HZ(map(type, given)):
                _offset_readouts(self, carriers, given)
            if len(given) == len(table) and None not in given:
                readouts = array("d", given)
            else:
                readouts = array("d", table)
                for carrier, frequency in zip(carriers, given, strict=True):
                    if frequency is not None:
                        readouts[carrier] = frequency
            self._tables = (count, table, readouts)
            return self._tables

    @property
    def qudit_freq(self) -> npt.NDArray[np.float64]:
        """Read-only array; ``qudit_freq[q]`` gives qudit ``q``'s 0-1 transition
        frequency in Hz before coupling shifts. For the default 0-1 drive
        tone on a coupled system, use the qudit handle's
        ``dressed_frequency_hz``.

        Example::

            import cudaq_pulse as pulse

            qs = pulse.quantum_system("transmon_surface17")
            print(f"Qudit 0 bare 0-1: {qs.qudit_freq[0] / 1e9:.6f} GHz")

            # Qudit 0 bare 0-1: 3.885000 GHz
        """
        return self._frequency_arrays()[0]

    @property
    def transition_freq(self) -> npt.NDArray[np.float64]:
        """Read-only array of transition frequencies in Hz.

        ``transition_freq[q, i, j]`` gives the transition between levels ``i`` and ``j`` of
        qudit ``q``. Qudits use the user's numbering; entries beyond a qudit's last modeled
        level are NaN.

        For a runtime qudit, pass the 1-2 frequency into the kernel and
        set its drive tone explicitly.

        Example::

            import cudaq_pulse as pulse


            @pulse.kernel
            def drive_12(qudit: pulse.Qudit, f12_hz: float):
                drive_line = get_drive_line(qudit)
                set_frequency(drive_line.tone, f12_hz)
                drive(drive_line, gaussian(40, 0.18, 10.0))


            qs = pulse.quantum_system("transmon_surface17")
            f12_hz = float(qs.transition_freq[0, 1, 2])
            scheduled = drive_12.lower(qs.qudits[0], f12_hz)
            tone_hz = scheduled.detail().events[0].frequency_hz
            print(f"Qudit 0 1-2 drive tone: {tone_hz / 1e9:.6f} GHz")

            # Qudit 0 1-2 drive tone: 3.701000 GHz
        """
        return self._frequency_arrays()[1]

    def qudit(self, label: str) -> Qudit:
        """The handle of the qudit labelled *label* (``PhysicalQudit.label``), as in
        ``qs.qudit("D1")``; a ``NotFoundError`` names the labels there are."""
        if isinstance(label, int) and not isinstance(label, bool):
            raise InvalidTypeError(
                f"qs.qudit() takes a label such as 'D1'; for the qudit at index {label} "
                f"write qs.qudits[{label}]"
            )
        if isinstance(label, Qudit):
            raise InvalidTypeError(
                f"qs.qudit() takes a label such as 'D1'; {label!r} is already a qudit handle"
            )
        if not isinstance(label, str):
            raise InvalidTypeError(f"qs.qudit() takes a label (str), got {type(label).__name__}")
        qudits = self._description.qudits
        # The empty label is that of a qudit made without one: it names none.
        if label:
            for handle in self.qudits:
                if qudits[handle.index].label == label:
                    return handle
            carrier = next((q.index for q in qudits.values() if q.label == label), None)
        else:
            carrier = None
        labels = [qudits[p].label for p in self.layout if qudits[p].label]
        if carrier is not None:
            raise NotFoundError(
                f"qudit {label!r} is carrier {carrier} of {self._description.name}, which the "
                f"layout of quantum system {self.name!r} leaves out"
            )
        # A wrong case is a likely slip, and a two-character label then scores too low
        # for _closest.
        wanted = str(label).lower()
        cased = next((other for other in labels if other.lower() == wanted), None)
        close = cased or _closest(str(label), labels)
        hint = f"did you mean {close!r}? " if close else ""
        known = f"its labels are {', '.join(labels)}" if labels else "its qudits have no labels"
        raise NotFoundError(
            f"quantum system {self.name!r} has no qudit labelled {label!r}; {hint}{known}"
        )

    def coupling(self, a: Qudit, b: Qudit) -> Coupling:
        """The coupling of the quantum system's qudits *a* and *b* (handles, in either
        order), as calibrated: ``qs.coupling(a, b).get_calibration(
        pulse.gates.CZ)`` is its CZ. A ``NotFoundError`` names the qudits *a*
        couples to.

        Example::

            import cudaq_pulse as pulse

            qs = pulse.quantum_system("transmon_surface17")
            pair = qs.coupling(qs.qudits[0], qs.qudits[13])
            print(f"Qudits 0 and 13 exchange strength: {pair.strength_hz:.3f} Hz")

            # Qudits 0 and 13 exchange strength: 6067407.570 Hz
        """
        for handle in (a, b):
            if handle.__class__ is not Qudit:
                suggestion = ""
                if isinstance(handle, str):
                    arguments = []
                    for argument in (a, b):
                        if isinstance(argument, str):
                            arguments.append(f"qs.qudit({argument!r})")
                        elif argument.__class__ is Qudit:
                            arguments.append(f"qs.qudits[{argument.index}]")
                        elif isinstance(argument, int) and not isinstance(argument, bool):
                            arguments.append(f"qs.qudits[{argument}]")
                        else:
                            arguments.append(None)
                    if all(argument is not None for argument in arguments):
                        suggestion = (
                            f"; for a label, use qs.coupling({arguments[0]}, {arguments[1]})"
                        )
                elif isinstance(handle, int) and not isinstance(handle, bool):
                    suggestion = f"; for an index, use qs.qudits[{handle}]"
                raise InvalidTypeError(
                    f"QuantumSystem.coupling takes two qudit handles, as qs.qudits[i]; got "
                    f"{handle!r}{suggestion}"
                )
            if handle.quantum_system is not self and handle.quantum_system != self:
                if handle.quantum_system.name != self.name:
                    raise QuantumSystemMismatchError(
                        f"{handle!r} is a qudit of {handle.quantum_system.name!r}, "
                        f"not of {self.name!r}"
                    )
                from .kernel._kernel import _differences

                differences = _differences(self, handle.quantum_system, "this one", "the qudit's")
                raise QuantumSystemMismatchError(
                    f"{handle!r} is a qudit of another quantum system named {self.name!r}: "
                    f"{'; '.join(differences)}; take the qudits from this quantum system "
                    "(its qudits[i])"
                )
        if a.index == b.index:
            partners = sorted(
                q
                for coupling in self._description.couplings
                if a.index in coupling.qudits
                for q in coupling.qudits
                if q != a.index
            )
            if partners:
                which = f"qudit {a.index} couples to {', '.join(map(str, partners))}"
            else:
                which = f"qudit {a.index} has no couplings"
            raise InvalidValueError(
                f"QuantumSystem.coupling takes two different qudits, got qudit {a.index} "
                f"twice; {which}"
            )
        return self._description.coupling(a.index, b.index)

    if TYPE_CHECKING:
        # Set after the module's other names (_mlir_definitions).
        @property
        def mlir_definitions(self) -> Mapping[str, str]: ...

    def gate(self, name: str) -> StoredGate:
        """The gate *name* of ``mlir_definitions``, to call from a kernel by
        a name of its own::

            x = qs.gate("x")

            @pulse.kernel
            def shot(q, amplitude: float):
                x(q, amplitude=amplitude)   # as call("x", q, amplitude=amplitude)

        The gate is its name: the definition it
        runs is read when the kernel compiles, from the quantum system that
        compile binds. A ``NotFoundError`` names the definitions there are
        when this system has none of the name."""
        from ._stored_gate import StoredGate

        if not isinstance(name, str):
            raise InvalidTypeError(f"QuantumSystem.gate takes a name, a str; got {name!r}")
        definitions = self.mlir_definitions
        if name not in definitions:
            known = ", ".join(sorted(definitions)) or "none"
            raise NotFoundError(
                f"quantum system {self.name!r} has no definition {name!r} in its "
                f"mlir_definitions (its definitions: {known})"
            )
        return StoredGate(name)

    # ``line.get_calibration(gate, transition)`` of the drive (or
    # readout) line of carrier *index*, while a kernel is traced.
    def _line_calibration(
        self, index: int, readout: bool, gate: Any, transition: Any
    ) -> DragPulse | VirtualZ | ReadoutPulse:
        from .quantum_systems.base import _DRIVE_GATES, _gate_label, _gate_name, _qudit_calibration

        name = _gate_name(gate)
        if (name == "readout") is not readout:
            line, other = ("readout", "drive") if readout else ("drive", "readout")
            if name == "cz":
                fix = "it is a coupling's: qs.coupling(a, b).get_calibration(pulse.gates.CZ)"
            else:
                fix = (
                    f"it is the {other} line's: "
                    f"get_{other}_line(q).get_calibration({_gate_label(name)})"
                )
            gates = "pulse.gates.READOUT" if readout else ", ".join(map(_gate_label, _DRIVE_GATES))
            raise InvalidValueError(
                f"a {line} line has the calibrations of {gates}, not {_gate_label(name)}; {fix}"
            )
        pulse: DragPulse | VirtualZ | ReadoutPulse = _qudit_calibration(
            self._description.qudits[index], name, transition
        )
        return pulse

    @staticmethod
    def load(path: str | os.PathLike[str], /, *, backends: Iterable[Any] = ()) -> QuantumSystem:
        """The quantum system of a system file, as ``as_dict`` writes one: JSON with
        its format (``cudaq-pulse.system/1``), its quantum system (a
        registered name, or every value inline), layout, calibration,
        measurement run, control system and program clock, each as data, and
        the gates' definitions (``mlir_definitions``) in a file of format
        ``cudaq-pulse.system/2``. A controller that holds a backend object
        with a ``backend_id`` is written as ``{"name": ..., "id": ...}`` in a
        file of format ``cudaq-pulse.system/3``, and *backends* gives the
        objects back: the one of that name and ``backend_id`` (a file that
        names one not given is refused, naming it). A file
        with problems raises ``QuantumSystemDefinitionError`` listing all of them,
        each with its path in the file, its line and its column; ``python -m
        cudaq_pulse.doctor --system FILE`` runs the same checks."""
        if not isinstance(path, (str, os.PathLike)):
            hint = (
                "; to load its data, call QuantumSystem.from_dict"
                if isinstance(path, Mapping)
                else ""
            )
            raise InvalidTypeError(
                f"QuantumSystem.load takes the path of a system file, got {type(path).__name__}"
                + hint
            )
        return _with_backends(backends, _from_file, path)

    @staticmethod
    def from_dict(data: Mapping[str, Any], /, *, backends: Iterable[Any] = ()) -> QuantumSystem:
        """The quantum system of a system file's data, as ``as_dict`` returns it or
        ``json.load`` reads it; see ``load``, and its *backends*."""
        return _with_backends(backends, _from_data, data)

    @staticmethod
    def from_spectrum(
        device: Any,
        /,
        *,
        name: str,
        levels: int | Mapping[int, int] | None = None,
        drive: Any = None,
        t1_us: float | Mapping[int, float] | None = None,
        t2_star_us: float | Mapping[int, float] | None = None,
        resonators: str | Mapping[int, str] = "auto",
        readouts: Mapping[int, int] | None = None,
        energy_unit: str | None = None,
        coupling_unit: str | None = None,
        parameter_indices: tuple[int, ...] | None = None,
        snapshot: Callable[[Mapping[str, int | float]], Any] | None = None,
        **options: Any,
    ) -> QuantumSystem:
        """The quantum system of a whole device described in the user's own
        model of it: an object with ``subsystem_list`` and
        ``interaction_list`` (a scqubits ``HilbertSpace``, for one), an
        object holding one as ``hilbertspace``, an analysis whose
        ``add_interaction()`` makes one (Quantum Metal's lumped
        ``CompositeSystem``), or a single circuit. Each subsystem becomes a qudit
        (``PhysicalQudit.from_spectrum``) at *levels* levels (an int, or a
        dict by subsystem index; else the subsystem's ``truncated_dim``, else
        3). Each interaction ``g Xa Xb`` (its ``operator_list`` and
        ``g_strength``) gives a finite real coefficient and two Hermitian
        operators in the subsystems' eigenbases. A linear mode (evenly
        spaced levels) reads the qudit with the largest modeled
        absolute dispersive shift,
        each qudit read by one mode at most (where two want one, a mode
        coupled to it alone wins, then the stronger pair; the other reads
        nothing): that
        qudit gets a ``DispersiveReadout`` with a center between its two
        conditional resonator frequencies and half their difference as the
        dispersive shift. A mode coupled to its qudit
        alone is folded into it, with every term between the pair included
        in the dispersive shift and the qudit's dressed energies. The
        qudit's drive and remaining interactions are projected into the
        retained dressed states. Strongly hybridized modes without unique
        bare-state labels remain explicit. A mode
        coupled to more, or that reads no qudit, stays a qudit of its own.
        Each retained pair supports one ``Coupling``. Physical IDs of
        retained subsystems remain their original positions. Author
        *layout* and *control_system* against those IDs. A program that
        leaves a coupled qudit out takes it in at second order
        (``simulate``). *readouts* pairs by hand, ``{resonator: qudit}`` by
        subsystem; *resonators* says ``"mode"`` (reads nothing) or
        ``"readout"`` (must read one), for all or as ``{3: "mode"}``.
        With a two-level truncation, role inference asks the source for a
        third energy when available. If the source has only two levels,
        name the resonator and qudit explicitly with *readouts*.
        *drive*, *t1_us* and *t2_star_us* are ``from_spectrum``'s, for all
        or as dicts by subsystem. *energy_unit* overrides the frequency unit
        for every bare subsystem spectrum and defaults to each subsystem's
        own unit inference. *coupling_unit* sets the unit of ``g_strength``
        and defaults to *energy_unit* or the unit inferred for the first
        subsystem. Both accept ``"GHz"``, ``"MHz"``, ``"kHz"`` or ``"Hz"``.
        To import a scqubits ``ParameterSweep``, give *parameter_indices*,
        one index per parameter in sweep order, and a *snapshot* callable.
        It receives the selected parameter names and values and must build an
        independent circuit or HilbertSpace at those values. The import
        checks the model against the stored bare energies and records the
        selected point. The original sweep and its live HilbertSpace are
        left alone.
        *options* are ``quantum_system``'s
        (``control_system=``, ``clock_ghz=``, ...). Nothing of the device's
        package is imported.

        Example::

            hs = scq.HilbertSpace([t0, t1, bus])
            hs.add_interaction(g_strength=0.01, op1=t0.n_operator, op2=bus.n_operator)
            qs = pulse.QuantumSystem.from_spectrum(hs, name="chip", levels=4)
        """
        from .quantum_systems._spectrum import system_from_spectrum

        made: QuantumSystem = system_from_spectrum(
            device,
            name,
            levels,
            drive,
            resonators,
            readouts,
            {"t1_us": t1_us, "t2_star_us": t2_star_us},
            options,
            energy_unit=energy_unit,
            coupling_unit=coupling_unit,
            parameter_indices=parameter_indices,
            snapshot=snapshot,
        )
        return made

    if TYPE_CHECKING:
        # Read from the quantum system's description by __getattr__.
        @property
        def physical_qudits(self) -> Mapping[int, PhysicalQudit]: ...
        @property
        def couplings(self) -> Sequence[Coupling]: ...
        @property
        def residual_zz(self) -> Sequence[ResidualZZ]: ...
        @property
        def readout_crosstalk(self) -> Sequence[ReadoutCrosstalk]: ...
        @property
        def model(self) -> SimulationModel | type[SimulationModel] | None: ...
        @property
        def attribution(self) -> str: ...
        @property
        def anharmonicities(self) -> dict[int, float | None]: ...
        @property
        def t1_times(self) -> dict[int, float | Mapping[tuple[int, int], float]]: ...
        @property
        def t2_times(self) -> dict[int, float | Mapping[tuple[int, int], float]]: ...
        @property
        def t2_echo_times(self) -> dict[int, float | Mapping[tuple[int, int], float] | None]: ...
        @property
        def thermal_populations(self) -> dict[int, float]: ...
        @property
        def coupling_map(self) -> list[tuple[int, ...]]: ...
        def connectivity_graph(self) -> dict[int, list[int]]: ...
        def drive_amplitude_scale(self, qudit_index: int) -> float: ...
        @property
        def frequency_frame(self) -> str: ...
        @property
        def sites(self) -> tuple[tuple[float, ...], ...]: ...
        @property
        def zones(self) -> Mapping[str, frozenset[int]]: ...

        # Drift: read by __getattr__ without drift, and set by the system at
        # a drift age (quantum_systems.drift).
        @property
        def true_qudits(self) -> Mapping[int, PhysicalQudit]: ...
        @property
        def true_couplings(self) -> Sequence[Coupling]: ...

    def __getattr__(self, name: str) -> Any:
        """The description's fields, properties and methods, read from the
        description the quantum system was built from when asked for:
        ``physical_qudits`` (its ``qudits``; ``qudits`` are the handles),
        ``couplings``, ``residual_zz``, ``readout_crosstalk``, ``model``,
        ``attribution``, ``anharmonicities``, ``t1_times``, ``t2_times``, ``t2_echo_times``,
        ``thermal_populations``, ``coupling_map``, ``connectivity_graph()``,
        ``drive_amplitude_scale(i)``, ``sites`` and ``zones``."""
        if name == "physical_qudits":
            return self.__dict__["_description"].qudits
        if (
            name in ("qudits", "fingerprint", "_identity", "frequencies", "_dressed")
            and "layout" in self.__dict__
        ):
            if "qudits" not in self.__dict__:
                self._finish()
            if name in ("frequencies", "_dressed") and "frequencies" not in self.__dict__:
                self._dress()
            # _dressed is kept only where the couplings move a frequency.
            return self.__dict__.get(name) if name == "_dressed" else self.__dict__[name]
        if name in {
            "couplings",
            "residual_zz",
            "readout_crosstalk",
            "model",
            "attribution",
            "anharmonicities",
            "t1_times",
            "t2_times",
            "t2_echo_times",
            "thermal_populations",
            "coupling_map",
            "connectivity_graph",
            "drive_amplitude_scale",
            "frequency_frame",
            "sites",
            "zones",
        }:
            return getattr(self.__dict__["_description"], name)
        if name == "true_qudits":
            return self.__dict__["_description"].qudits
        if name == "true_couplings":
            return self.__dict__["_description"].couplings
        raise AttributeError(
            f"'QuantumSystem' object has no attribute {name!r}", name=name, obj=self
        )

    def replace(
        self, *, mlir_definitions: Mapping[str, str | Kernel[...]] | None = None, **changes: Any
    ) -> QuantumSystem:
        """A variant of the quantum system, as ``dataclasses.replace`` makes one:
        the quantum system ``pulse.quantum_system(name=..., qudits=...)`` builds
        from this one's ``name``, ``qudits`` (its ``physical_qudits``),
        ``couplings``, ``residual_zz``, ``model``, ``attribution``, ``frames``,
        ``readout_crosstalk``, ``layout``, ``control_system`` and ``clock_ghz``,
        with *changes* in their place:
        ``qs.replace(qudits={**qs.physical_qudits, 0: qudit})`` changes one
        qudit. The values are the calibrated ones, so the variant has no
        ``calibration`` of its own, and no drift age.

        ``mlir_definitions`` gives the variant's calibration definitions
        (``mlir_definitions``), all of them, by name: each a ``@pulse.kernel``
        or its Pulse MLIR text. A kernel is lowered on the variant to the text
        the system keeps: each ``float`` parameter a value of the definition
        and each ``Qudit`` parameter a qudit it acts on, in order, its
        schedule as it compiles, and the measurements it returns, if any, the
        definition's results. Each is checked as ``QuantumSystem.load``
        checks the ``"calibrations"`` block of a system file, against the
        variant's program clock, and a ``QuantumSystemDefinitionError`` lists
        every problem at the path load gives it
        (``calibrations.definitions.x``), a kernel that is not a definition
        included. Given alone, the quantum system is the same in all else,
        its calibration and registered name kept: equal to the one
        ``QuantumSystem.from_dict`` reads from its ``as_dict()`` with that
        block. An empty mapping gives a system without the block. ``None``,
        the default, keeps the definitions::

            @pulse.kernel
            def x(amplitude: float, q: Qudit):
                drive(get_drive_line(q), square(40, amplitude))

            qs = qs.replace(mlir_definitions={**qs.mlir_definitions, "x": x})
            qs = qs.replace(mlir_definitions={**qs.mlir_definitions, "x": text})
            qs = qs.replace(
                mlir_definitions={n: t for n, t in qs.mlir_definitions.items() if n != "x"}
            )
            json.dump(qs.as_dict(), file)  # with the block, format cudaq-pulse.system/2

        Given alone, ``mlir_definitions`` refuses a quantum system at a drift
        age, which has the definitions of the system it drifts from: give
        them to that one and drift it.
        """
        if mlir_definitions is not None:
            from ._calibration_definitions import replaced

            return replaced(self, mlir_definitions, changes)
        described = self._description
        layout = changes.pop(
            "layout", None if self.layout == tuple(sorted(described.qudits)) else self.layout
        )
        control_system = changes.pop("control_system", self.control_system)
        # The program clock, when it is not the description's own.
        clock_ghz = changes.pop(
            "clock_ghz", None if self.clock_ghz == described.clock_ghz else self.clock_ghz
        )
        unknown = sorted(changes.keys() - _DESCRIPTION_FIELDS - _REPLACED_TOO)
        if unknown:
            raise InvalidTypeError(
                f"QuantumSystem.replace() got an unexpected keyword argument {unknown[0]!r}; "
                f"it takes {', '.join(_DESCRIPTION_FIELDS[:-1])}, frames, readout_crosstalk, "
                "layout, control_system, clock_ghz and mlir_definitions"
            )
        if "name" in changes:
            new_name = changes["name"]
            if not isinstance(new_name, str):
                raise InvalidTypeError(
                    f"QuantumSystem.replace(): name must be a str, got {type(new_name).__name__}"
                )
            if not new_name:
                raise InvalidValueError("QuantumSystem.replace(): name must not be empty")
        if "attribution" in changes and not isinstance(changes["attribution"], str):
            raise InvalidTypeError(
                "QuantumSystem.replace(): attribution must be a str, "
                f"got {type(changes['attribution']).__name__}"
            )
        if "qudits" in changes:
            _validate_qudits(changes["qudits"])
        for arg, kind in (
            ("couplings", "couplings"),
            ("residual_zz", "residual ZZ entries"),
        ):
            if arg in changes:
                _validate_iterable_arg("QuantumSystem.replace()", arg, changes[arg], kind)
        try:
            return QuantumSystem(
                described.replace(**changes),
                name=changes.get("name", self.name),
                layout=layout,
                source=f"{self.name}.replace()",
                control_system=control_system,
                clock_ghz=clock_ghz,
                _variant=True,
            )
        except QuantumSystemDefinitionError as error:
            cause = self._some_qudits_cause(changes)
            if cause is None:
                raise
            # The cause first, then the problems of the variant asked for.
            raise QuantumSystemDefinitionError(
                f"{cause}\n{error._header()}", problems=error.problems
            ) from None

    # Why a variant whose ``qudits=`` names only some of the system's qudits,
    # and no ``couplings=``, has problems: ``qudits=`` replaces them all.
    # ``None`` when that is not the mistake.
    def _some_qudits_cause(self, changes: Mapping[str, Any]) -> str | None:
        given = changes.get("qudits")
        if not isinstance(given, Mapping) or "couplings" in changes:
            return None
        keys = [key for key in given if isinstance(key, int) and not isinstance(key, bool)]
        every = self.physical_qudits
        if len(keys) != len(given) or not set(keys) < set(every):
            return None
        names = ", ".join(map(str, sorted(keys)))
        edits = ", ".join(f"{key}: ..." for key in sorted(keys))
        return (
            f"QuantumSystem.replace(qudits=...) takes every qudit, and got {len(keys)} of "
            f"{len(every)} ({names}); to change some, pass "
            f"qudits={{**qs.physical_qudits, {edits}}}, or pass couplings= too for a "
            "smaller system"
        )

    def as_dict(self) -> dict[str, Any]:
        """The quantum system as JSON-serializable data, which ``QuantumSystem.from_dict``
        reads back: its format (``cudaq-pulse.system/1``), the version that
        wrote it, its quantum system (a registered name, or every value
        inline), layout and calibration, and its control system; and, with
        the format ``cudaq-pulse.system/2``, its ``mlir_definitions``."""
        from ._system import _device_data

        return _device_data(self)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, QuantumSystem) and other._identity == self._identity

    def __hash__(self) -> int:
        return hash(self.fingerprint)

    # Read-only: a copy is the quantum system itself.
    def __copy__(self) -> QuantumSystem:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> QuantumSystem:
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        from ._pickling import device_reduce

        return device_reduce(self)

    def __repr__(self) -> str:
        return f"<QuantumSystem {self.name} ({_count(len(self.layout), 'qudit')})>"


# The types of readout frequencies that are frequencies in Hz (or none
# given), and whether some types are all among them: any other takes
# _offset_readouts, which adds a float type it meets (numpy.float64).
_HZ_TYPES = {float, int, type(None)}
_ONLY_HZ = _HZ_TYPES.issuperset


# Refuse a readout frequency of *system* that is an ``Offset`` (or as a
# system file holds one) when its qudits give their frequencies in Hz:
# it would be read as a frequency in Hz. *given* are the readout
# frequencies of *carriers*. A system whose qudits give offsets from a
# shared reference checked its readouts when it was built.
def _offset_readouts(system: QuantumSystem, carriers: Sequence[int], given: Sequence[Any]) -> None:
    from .quantum_systems.base import Offset

    kinds = set(map(type, given))
    if Offset not in kinds and not any(issubclass(kind, Mapping) for kind in kinds):
        # Numbers of other types: the float types among them are looked at
        # once, here and where a system file is written.
        from . import _system

        floats = [k for k in kinds if issubclass(k, float) and not issubclass(k, Offset)]
        _HZ_TYPES.update(floats)
        _system._HZ_TYPES.update(floats)
        return
    target = system._description
    if target._frame != "absolute":
        return
    for carrier, frequency in zip(carriers, given, strict=True):
        if frequency.__class__ is Offset or isinstance(frequency, Mapping):
            raise InvalidValueError(
                f"the readout of qudit {carrier} of quantum system {target.name!r} gives its "
                f"frequency_hz as {frequency!r}, an offset from a shared reference, and the "
                "system's qudits give their frequencies in Hz; an Offset readout frequency "
                "needs qudits that give Offsets from the same reference"
            )


# ``_offset_readouts`` for the system file of *quantum_system*, whose
# qudits are *target*'s: the file would hold an ``Offset`` as its number.
def _offset_readouts_in_file(quantum_system: QuantumSystem, target: _Description) -> None:
    carriers = sorted(target.qudits)
    readouts = [target.qudits[carrier].readout for carrier in carriers]
    given = [None if readout is None else readout.frequency_hz for readout in readouts]
    _offset_readouts(quantum_system, carriers, given)


# The quantum system of *target*, registered as *spec* (``None`` for a
# ``_Description``), with *calibration* applied and *clock_ghz* (if
# given) its program clock.
def _calibrated(
    target: _Description,
    spec: str | None,
    source: str,
    layout: Sequence[int] | None,
    calibration: Any,
    control_system: ControlSystem | None = None,
    clock_ghz: float | None = None,
) -> QuantumSystem:
    base = target
    if calibration is not None:
        target = calibration._apply(target, spec)
    elif spec == "transmon_surface17":
        from .quantum_systems.calibration import shipped_calibration

        calibration = shipped_calibration("transmon_surface17")
    name = target.name if spec is None else spec
    made = QuantumSystem(
        target,
        name=name,
        layout=layout,
        source=source,
        calibration=calibration,
        control_system=control_system,
        clock_ghz=clock_ghz,
    )
    made._spec = spec
    made._base_target = base
    return made


# The description of the registered quantum system *spec* names.
def _target(spec: Any, problems: list[Problem], key: str = "name") -> _Description | None:
    from .quantum_systems._registry import available_quantum_systems, make_quantum_system

    if spec is None:
        problems.append(
            Problem(
                "is missing",
                path=key,
                fix="give a registered name ("
                + ", ".join(available_quantum_systems())
                + '), or "qudits" to build one',
            )
        )
        return None
    if not isinstance(spec, str):
        problems.append(
            Problem(
                f"must be a registered name, got {type(spec).__name__}",
                path=key,
                value=spec,
            )
        )
        return None
    try:
        return make_quantum_system(spec)
    except (UnknownQuantumSystemError, ValueError) as error:
        problems.append(Problem(Exception.__str__(error), path=key, value=spec))
        return None


# *layout* as carrier indices, checked against *target* when it is known.
def _layout(
    layout: Any,
    target: _Description | None,
    name: str,
    problems: list[Problem],
    *,
    rejected_qudit_indices: Container[int] = (),
) -> tuple[int, ...] | None:
    if isinstance(layout, (str, bytes)) or not isinstance(layout, Sequence):
        problems.append(
            Problem(
                f"must be a list of carrier indices, got {type(layout).__name__}",
                path="layout",
                value=layout,
            )
        )
        return None
    # The last index after the loop; it stays 0 for an empty layout, which
    # then fails the check that every entry named a new carrier.
    k = 0
    carriers: list[int] = []
    first: dict[int, int] = {}
    known = target.qudits if target is not None else None
    for k, entry in enumerate(layout):
        path = f"layout[{k}]"
        try:
            carrier = None if isinstance(entry, bool) else operator.index(entry)
        except TypeError:
            carrier = None
        if carrier is None:
            problems.append(
                Problem(f"must be a carrier index, got {entry!r}", path=path, value=entry)
            )
            continue
        if known is not None and carrier not in known and carrier not in rejected_qudit_indices:
            problems.append(
                Problem(
                    f"carrier {carrier} is not in quantum system {name!r} (it has "
                    f"{_ranges(known)})",
                    path=path,
                    value=carrier,
                )
            )
        elif carrier in first:
            problems.append(
                Problem(
                    f"carrier {carrier} is already named by layout[{first[carrier]}]",
                    path=path,
                    value=carrier,
                    fix="each qudit names a different carrier",
                )
            )
        else:
            first[carrier] = k
        carriers.append(carrier)
    return tuple(carriers) if len(first) > k else _empty(layout, problems)


# No layout: the problem of an empty one, unless its entries had others.
def _empty(layout: Sequence[Any], problems: list[Problem]) -> tuple[int, ...] | None:
    if len(layout) == 0:
        problems.append(
            Problem(
                "must name at least one carrier, got an empty list",
                path="layout",
                value=layout,
                fix="leave layout out for every carrier",
            )
        )
    return None


# The config's calibration: a Calibration, or a shipped name or a path,
# for the config's ``measurement_run`` (the file's default if absent).
def _calibration(config: Mapping[str, Any], problems: list[Problem]) -> Any:
    from .quantum_systems.calibration import Calibration

    given = config.get("calibration")
    measurement_run = config.get("measurement_run")
    if given is None:
        if measurement_run is not None:
            problems.append(
                Problem(
                    f"{measurement_run!r} is given without a calibration",
                    path="measurement_run",
                    value=measurement_run,
                    fix=(
                        'add "calibration", a shipped name or a file path, '
                        'or remove "measurement_run"'
                    ),
                )
            )
        return None
    if isinstance(given, Calibration):
        if measurement_run is not None and measurement_run != given.measurement_run:
            problems.append(
                Problem(
                    f"asks for measurement run {measurement_run!r} of a calibration loaded for "
                    f"{given.measurement_run!r}",
                    path="measurement_run",
                    value=measurement_run,
                    fix=f"pass Calibration.load(..., measurement_run={measurement_run!r})",
                )
            )
            return None
        return given
    if isinstance(given, Mapping):
        try:
            return Calibration(given, name="inline", measurement_run=measurement_run)
        except (KeyError, TypeError, ValueError) as error:
            problems.append(
                Problem(f"is not calibration data: {Exception.__str__(error)}", path="calibration")
            )
            return None
    if not isinstance(given, (str, os.PathLike)):
        problems.append(
            Problem(
                "must be a shipped calibration name, the path of a calibration file, "
                f"calibration data or a Calibration, got {type(given).__name__}",
                path="calibration",
                value=given,
            )
        )
        return None
    try:
        return Calibration.load(given, measurement_run=measurement_run)
    except NotFoundError as error:
        problems.append(Problem(str(error), path="calibration", value=given))
    except ValueError as error:
        import json

        if isinstance(error, json.JSONDecodeError):
            problems.append(
                Problem(f"the calibration file is not valid JSON: {error}", path="calibration")
            )
        else:
            problems.append(Problem(str(error), path="measurement_run", value=measurement_run))
    return None


# The quantum system of *config*, or ``None`` after adding its problems in the
# order of the config's keys. ``pulse.quantum_system`` gives the system it built
# from its keywords as the config's ``"name"``.
def _definition(config: Mapping[str, Any], source: str, problems: list[Problem]) -> _MaybeSystem:
    found = len(problems)
    quantum_system = _checked(config, source, problems)
    order = {str(key): i for i, key in enumerate(config)}
    problems[found:] = sorted(
        problems[found:], key=lambda p: order.get(p.path.split("[")[0].split(".")[0], -1)
    )
    return quantum_system


def _checked(config: Mapping[str, Any], source: str, problems: list[Problem]) -> _MaybeSystem:
    for key in sorted(set(config) & _RESERVED_CONFIG):
        problems.append(
            Problem(
                "is reserved for a model of how carriers move, which is not available yet",
                path=key,
                fix=f"remove {key!r}",
            )
        )
    for key in sorted(set(config) - set(_CONFIG_KEYS) - _RESERVED_CONFIG, key=str):
        if key in ("tunings", "controls", "interactions", "calibrated", "calibrations"):
            # What a system lists after its qudits and couplings, and its
            # calibration definitions, read after the rest
            # (quantum_systems.components.declared_in): noted, not a problem.
            from ._coupling_lines import declares

            problems.append(declares(key, config[key]))
            continue
        close = _closest(str(key), _CONFIG_KEYS)
        problems.append(
            Problem(
                "is not a key of a system file",
                path=str(key),
                value=key,
                fix=f"did you mean {close!r}?"
                if close
                else "the keys are " + ", ".join(_CONFIG_KEYS),
            )
        )
    spec = config.get("name")
    described = spec if isinstance(spec, _Description) else None
    built = described is not None or "qudits" in config
    if not built and config.keys() & _BUILT_KEYS:
        for key in sorted(config.keys() & _BUILT_KEYS):
            problems.append(
                Problem(
                    'builds a quantum system, with "qudits"; a registered name gives its own',
                    path=key,
                    fix='give "qudits" to build one, or remove ' + repr(key),
                )
            )
    if built:
        spec = None
    control = config.get("control_system")
    rejected_qudit_indices: Container[int] = ()
    # A quantum system by name or built from keywords, without a format or a
    # control system, needs none of the system file machinery.
    if described is not None and control is None:
        target: _Description | None = described
    elif "format" in config or built or control is not None:
        from ._system import _config_systems

        target, control, rejected_qudit_indices = _config_systems(
            config, source, problems, described
        )
    else:
        target = _target(spec, problems)
    name = spec if isinstance(spec, str) else getattr(target, "name", "")
    layout = config.get("layout")
    if layout is not None:
        layout = _layout(
            layout, target, name, problems, rejected_qudit_indices=rejected_qudit_indices
        )
    calibration = _calibration(config, problems)
    clock_ghz = config.get("clock_ghz")
    if clock_ghz is not None or (control is not None and control._needs_clock):
        from ._clocks import _program_clock

        problems.extend(
            _program_clock(control, clock_ghz, 0.0 if target is None else target.clock_ghz)[1]
        )
    frames = config.get("frames", "dressed")
    if target is not None and frames != target.frames:
        if frames.__class__ is str and frames in _DRIVE_FRAMES:
            target = target.replace(frames=frames)
        else:
            problems.append(
                Problem(
                    f'is {frames!r}; it is "dressed" (the default: a system with couplings '
                    'drives each qudit at its dressed frequency) or "bare"',
                    path="frames",
                )
            )
    crosstalk = config.get("readout_crosstalk")
    if target is not None and crosstalk is not None:
        target = _with_crosstalk(target, crosstalk, problems)
    if problems or target is None:
        if problems and target is not None:
            # Only notes of what the file declares, perhaps.
            from .quantum_systems.components import declared_in

            return declared_in(
                config,
                problems,
                target,
                lambda described, control: _calibrated(
                    described,
                    spec if isinstance(spec, str) else None,
                    source,
                    layout,
                    calibration,
                    control,
                    clock_ghz,
                ),
                control,
            )
        if problems:
            # What a file declares to be read after the rest (its controls,
            # coupling lines, tunings) is read only once there is a system:
            # without one it is no problem of its own.
            from ._coupling_lines import Declares

            problems[:] = [p for p in problems if p.__class__ is not Declares]
        return None
    try:
        return _calibrated(
            target,
            spec if isinstance(spec, str) else None,
            source,
            layout,
            calibration,
            control,
            clock_ghz,
        )
    except (KeyError, ValueError) as error:
        # What the quantum system itself finds wrong, as with its control
        # system's coupling lines, keeps its own paths.
        found = getattr(error, "problems", None)
        if found and all(p.path.startswith("control_system.") for p in found):
            problems.extend(found)
            return None
        problems.append(
            Problem(
                f"does not fit quantum system {name!r}: {Exception.__str__(error)}",
                path="calibration",
            )
        )
        return None


# The line and column of each value of the JSON *text*, by its path.
def _json_positions(text: str) -> dict[str, tuple[int, int]]:
    import json

    decoder = json.JSONDecoder()
    found: dict[str, int] = {}

    def skip(i: int) -> int:
        while text[i] in " \t\r\n":
            i += 1
        return i

    def value(i: int, path: str) -> int:
        i = skip(i)
        found[path] = i
        opening = text[i]
        if opening not in "{[":
            return decoder.raw_decode(text, i)[1]
        closing = "}" if opening == "{" else "]"
        i = skip(i + 1)
        n = 0
        while text[i] != closing:
            if opening == "{":
                key, i = decoder.raw_decode(text, i)
                i = skip(i) + 1
                i = value(i, f"{path}.{key}" if path else key)
            else:
                i = value(i, f"{path}[{n}]")
                n += 1
            i = skip(i)
            if text[i] == ",":
                i = skip(i + 1)
        return i + 1

    try:
        value(0, "")
    except (IndexError, ValueError):
        pass
    return {
        path: (text.count("\n", 0, i) + 1, i - text.rfind("\n", 0, i)) for path, i in found.items()
    }


def _located(problems: list[Problem], file: str, text: str) -> list[Problem]:
    positions = _json_positions(text)
    located = []
    for problem in problems:
        # A path the file has no value at (a missing key) points at the
        # nearest value that holds it.
        path = problem.path
        while path and path not in positions:
            path = path[: max(path.rfind("."), path.rfind("["), 0)]
        line, column = positions.get(path, (None, None))
        located.append(dataclasses.replace(problem, file=file, line=line, column=column))
    return located


def quantum_system(
    name: str | None = None,
    *,
    qudits: Mapping[int, PhysicalQudit] | None = None,
    couplings: Sequence[Coupling] = (),
    residual_zz: Sequence[ResidualZZ] = (),
    model: SimulationModel | type[SimulationModel] | None = _TRANSMON,
    attribution: str = "",
    layout: Sequence[int] | None = None,
    calibration: Calibration | str | os.PathLike[str] | None = None,
    measurement_run: str | None = None,
    control_system: ControlSystem | None = None,
    clock_ghz: float | None = None,
    frames: str = "dressed",
    sites: Sequence[Sequence[float]] | None = None,
    zones: Mapping[str, Iterable[int]] | None = None,
) -> QuantumSystem:
    """A quantum system: a registered one by name, or one built from its qudits.

    ``quantum_system("transmon_surface17")`` is a registered quantum system, with
    every carrier in order (a name takes its argument after a colon, as in
    ``"transmon_lattice:4"``); ``pulse.systems.available_quantum_systems()``
    lists the names, and ``pulse.systems`` has a function for each shipped
    one. A string is always a name: ``QuantumSystem.load(path)`` reads
    a system file, and ``QuantumSystem.from_dict(data)`` its data. ``quantum_system()`` is
    the process quantum system, named by ``CUDAQ_PULSE_QUANTUM_SYSTEM`` (``python -m
    cudaq_pulse --quantum-system NAME`` sets it), which may also be the path of
    a system file; without one it raises
    ``NoProcessQuantumSystemError``.

    Example::

        import cudaq_pulse as pulse

        surface = pulse.quantum_system("transmon_surface17")
        lattice = pulse.quantum_system("transmon_lattice:4")
        single = pulse.quantum_system(name="single", qudits={0: surface.physical_qudits[0]})

        @pulse.kernel
        def excite(q):
            drive(get_drive_line(q), square(40 * pulse.ns, 0.3))

        for system in (surface, lattice, single):
            program = excite.lower(system.qudits[0])

    ``quantum_system(name="chip", qudits={0: PhysicalQudit(...), ...})`` builds
    one: ``qudits`` are its ``PhysicalQudit`` carriers by index, ``couplings``
    and ``residual_zz`` its ``Coupling`` and ``ResidualZZ`` entries, ``model``
    how the simulator treats its qudits and how many levels each has (a
    ``SimulationModel`` class or instance, ``TransmonModel`` by default,
    ``TransmonModel(levels={0: 4})`` to give qudit 0 four levels, or ``None``
    for a system with no simulation model) and ``attribution`` where its
    values come from. Its couplings and residual ZZ entries are checked, and
    a problem is at its path (``couplings[3].qudits[1]``). These keywords
    build a system, so a registered name takes none of them.

    ``layout[i]`` is the carrier that qudit ``i`` names; by default every
    carrier of the quantum system, in order. ``calibration`` is a
    ``Calibration``, the name of a shipped one or the path of a calibration
    file, and ``measurement_run`` one of its measurement runs; the calibration's couplings
    replace the system's, and ``QuantumSystem.calibration`` holds it. The
    ``transmon_surface17`` quantum system uses the shipped ``transmon_surface17`` calibration by
    default. ``control_system`` is a ``ControlSystem``, whose lines must be
    carriers of the quantum system. ``clock_ghz`` is the program clock
    kernels count cycles of (``QuantumSystem.clock_ghz``); by default the fastest
    controller clock when the others divide it, else the quantum system's
    (2 GHz for one built here).
    Controller clocks that do not divide evenly into one need it, and the
    problem lists the clocks that work.

    ``frames`` is where the drive tones of a system with couplings play:
    ``"dressed"`` (the default) at each qudit's 0-1 frequency with the
    couplings included (``Qudit.dressed_frequency_hz``), so that a qudit
    does not precess at its neighbours' shift; ``"bare"`` at its
    ``frequency_hz``. A system without couplings is the same either way.

    A ``Drift`` (``cudaq_pulse.quantum_systems.drift``) gives the system at
    a drift age, ``drift(qs, age)``.

    ``sites`` are the places the system's qudits can be, each a position
    ``(x, y)`` or ``(x, y, z)`` in micrometres, numbered from 0 in order;
    ``PhysicalQudit(..., site=i)`` starts a qudit at site ``i``, one qudit
    per site. ``zones`` names sets of sites, as ``{"storage": range(0, 16),
    "entangling": range(16, 32)}``: plain data, which may overlap, leave
    sites out or be empty. Both build a system, so a registered name takes
    neither; ``QuantumSystem.sites`` and ``QuantumSystem.zones`` read them.

    Arguments with problems raise ``QuantumSystemDefinitionError`` listing all of
    them, each at the argument it is in.
    """
    # An error leaves with the caller's own lines.
    try:
        if qudits is not None:
            if name.__class__ is not str:
                _not_a_name(name)
                raise InvalidTypeError(
                    "pulse.quantum_system(qudits=...) builds a quantum system and needs its name=, "
                    f"got {type(name).__name__}"
                )
            if not name:
                raise InvalidValueError(
                    "pulse.quantum_system(qudits=...) builds a quantum system and needs a name "
                    "that is not empty"
                )
            if not isinstance(attribution, str):
                raise InvalidTypeError(
                    "pulse.quantum_system's attribution must be a str, "
                    f"got {type(attribution).__name__}"
                )
            _validate_qudits(qudits)
            for arg, value, kind in (
                ("couplings", couplings, "couplings"),
                ("residual_zz", residual_zz, "residual ZZ entries"),
            ):
                _validate_iterable_arg("pulse.quantum_system", arg, value, kind)
            described: _Description = _Description(
                name=name,
                qudits=qudits,
                couplings=couplings,
                residual_zz=residual_zz,
                model=model,
                attribution=attribution,
                # A clock that is no positive number is the program clock's problem.
                **(
                    {"clock_ghz": clock_ghz}
                    if clock_ghz is not None
                    and isinstance(clock_ghz, (int, float))
                    and not isinstance(clock_ghz, bool)
                    and 0 < clock_ghz < float("inf")
                    else {}
                ),
            )
            if sites is not None or zones is not None or not _UNSITED(map(_SITE, qudits.values())):
                from .quantum_systems._sited import sited

                described = sited(described, sites, zones)
        elif name.__class__ is str and name.partition(":")[0] not in _registry():
            _unknown_target(name)
        elif (
            couplings
            or residual_zz
            or attribution
            or model is not _TRANSMON
            or sites is not None
            or zones is not None
        ):
            _not_a_name(name)
            given = (
                "couplings"
                if couplings
                else "residual_zz"
                if residual_zz
                else "attribution"
                if attribution
                else "sites"
                if sites is not None
                else "zones"
            )
            raise InvalidTypeError(
                f"pulse.quantum_system's {'model' if model is not _TRANSMON else given} builds a "
                "quantum system with qudits=; a registered name gives its own"
            )
        elif name.__class__ is str:
            if (
                layout is None
                and calibration is None
                and measurement_run is None
                and control_system is None
                and clock_ghz is None
                and frames == "dressed"
            ):
                return _calibrated(
                    make_quantum_system(name), name, f"quantum system {name}", None, None
                )
        elif name is None:
            if (
                layout is None
                and calibration is None
                and measurement_run is None
                and control_system is None
                and clock_ghz is None
                and frames == "dressed"
            ):
                from .quantum_systems._registry import current_quantum_system

                return current_quantum_system()
            from .quantum_systems._registry import (
                ENV_VAR,
                _no_quantum_system_message,
                names_system_file,
            )

            name = os.environ.get(ENV_VAR)
            if not name:
                raise NoProcessQuantumSystemError(_no_quantum_system_message())
            if names_system_file(name):
                raise InvalidValueError(
                    f"the process quantum system is the system file {name!r}, which gives its own "
                    "layout, calibration, control system and clock; "
                    "pulse.quantum_system().replace(...) makes a variant of it"
                )
            if name.partition(":")[0] not in _registry():
                _unknown_target(name)
        elif isinstance(name, str):
            if name.partition(":")[0] not in _registry():
                _unknown_target(name)
        else:
            _not_a_name(name)
            fix = (
                "; QuantumSystem.from_dict(data) reads a system file's data"
                if isinstance(name, Mapping)
                else ""
            )
            raise InvalidTypeError(
                "pulse.quantum_system takes a registered name, or name= and qudits= to build "
                f"one, got {type(name).__name__}{fix}"
            )
        if isinstance(control_system, Mapping) or isinstance(calibration, Mapping):
            given = "control_system" if isinstance(control_system, Mapping) else "calibration"
            raise InvalidTypeError(
                f"pulse.quantum_system's {given} is a "
                + (
                    "ControlSystem"
                    if given == "control_system"
                    else "Calibration, a name or a path"
                )
                + ", not data; QuantumSystem.from_dict(data) reads a system file's data"
            )
        arguments = {
            "name": name if qudits is None else described,
            "layout": layout,
            "calibration": calibration,
            "measurement_run": measurement_run,
            "control_system": control_system,
            "clock_ghz": clock_ghz,
        }
        defined: dict[str, Any] = {k: v for k, v in arguments.items() if v is not None}
        if frames != "dressed":
            defined["frames"] = frames
        problems: list[Problem] = []
        found = _definition(defined, "arguments", problems)
        if found is None:
            raise QuantumSystemDefinitionError(
                f"{_count(len(problems), 'problem')} in pulse.quantum_system()", problems=problems
            )
        return found
    except PulseError as error:
        _short_traceback(error)
        raise


# *target* with the readout crosstalk entries of a system file, *given*
# (``readout_crosstalk``), each an object of resonator_of, qudit and
# chi_hz; or *target* itself, with the problems found added to *problems*.
def _with_crosstalk(target: _Description, given: Any, problems: list[Problem]) -> _Description:
    from .quantum_systems.base import ReadoutCrosstalk

    fields = ("resonator_of", "qudit", "chi_hz")
    if isinstance(given, (str, bytes)) or not isinstance(given, Sequence):
        problems.append(
            Problem(
                f"must be a list of entries, got {type(given).__name__}",
                path="readout_crosstalk",
                fix='give each as {"resonator_of": 14, "qudit": 4, "chi_hz": -20000.0}',
            )
        )
        return target
    entries = []
    found = len(problems)
    for i, item in enumerate(given):
        where = f"readout_crosstalk[{i}]"
        if not isinstance(item, Mapping):
            problems.append(
                Problem(
                    "must be an object of resonator_of, qudit and chi_hz, got "
                    + type(item).__name__,
                    path=where,
                )
            )
            continue
        unknown = sorted(set(item) - set(fields))
        missing = [k for k in fields if k not in item]
        for key in unknown:
            problems.append(
                Problem(
                    f"{key!r} is not a field of a readout crosstalk entry",
                    path=f"{where}.{key}",
                    fix="its fields are resonator_of, qudit and chi_hz",
                )
            )
        for key in missing:
            problems.append(Problem(f"{key} is missing", path=where))
        if not unknown and not missing:
            entries.append(ReadoutCrosstalk(**item))
    if len(problems) > found:
        return target
    try:
        return target.replace(readout_crosstalk=entries)
    except QuantumSystemDefinitionError as error:
        problems.extend(error.problems)
        return target


# Raise unless *qudits* maps each index to a PhysicalQudit.
def _validate_qudits(qudits: Any) -> None:
    if not isinstance(qudits, Mapping):
        raise InvalidTypeError(
            "qudits= maps each index to a PhysicalQudit, as in {0: PhysicalQudit(0, ...)}; "
            f"got {type(qudits).__name__}"
        )
    for key, qudit in qudits.items():
        if not isinstance(qudit, PhysicalQudit):
            raise InvalidTypeError(
                f"qudits[{key!r}] must be a PhysicalQudit, got {type(qudit).__name__}"
            )


# Raise unless *value*, *owner*'s *arg*, is an iterable of *kind* (not a str).
def _validate_iterable_arg(owner: str, arg: str, value: Any, kind: str) -> None:
    if not isinstance(value, Iterable) or isinstance(value, (str, bytes)):
        raise InvalidTypeError(
            f"{owner}'s {arg} must be an iterable of {kind}, got {type(value).__name__}"
        )


# Raise for a QuantumSystem given where ``pulse.quantum_system`` takes a name.
def _not_a_name(name: Any) -> None:
    if isinstance(name, QuantumSystem):
        raise InvalidTypeError(
            "pulse.quantum_system takes a registered name or the keywords that build a "
            "quantum system, not a QuantumSystem; qs.replace(...) makes a variant of "
            f"one, as qs.replace(layout=[0, 1]) for {name.name!r} on its first two qudits"
        )


# Raise ``UnknownQuantumSystemError`` for *name*, which names no registered
# quantum system, naming the way to read a file when it looks like the path of one.
def _unknown_target(name: str) -> None:
    if os.sep in name or name.endswith(".json") or os.path.exists(name):
        try:
            make_quantum_system(name)
        except UnknownQuantumSystemError as error:
            raise UnknownQuantumSystemError(
                f"{Exception.__str__(error)}; a string is a registered quantum system name: "
                f"to read a system file, use pulse.QuantumSystem.load({name!r})"
            ) from None
    make_quantum_system(name)


# ``QuantumSystem.from_dict``: the quantum system of a system file's data.
def _with_backends(
    backends: Iterable[Any], read: Callable[[Any], QuantumSystem], given: Any
) -> QuantumSystem:
    """``read(given)`` with *backends* the objects a file's controllers may
    name by {"name", "id"} (``_system._Reader.backend``)."""
    if isinstance(backends, (str, bytes)) or not isinstance(backends, Iterable):
        raise InvalidTypeError(f"backends is a list of backend objects, got {backends!r}")
    objects = tuple(backends)
    if not objects:
        return read(given)
    for backend in objects:
        if not isinstance(getattr(backend, "name", None), str):
            raise InvalidTypeError(
                f"backends holds backend objects (with a str name), got {backend!r}"
            )
    from ._system import _GIVEN_BACKENDS

    token = _GIVEN_BACKENDS.set(objects)
    try:
        return read(given)
    finally:
        _GIVEN_BACKENDS.reset(token)


def _from_data(data: Any) -> QuantumSystem:
    if not isinstance(data, Mapping):
        raise InvalidTypeError(f"quantum system data must be a mapping, got {type(data).__name__}")
    problems: list[Problem] = []
    found = _definition(data, "data", problems)
    if found is None:
        raise QuantumSystemDefinitionError(
            f"{_count(len(problems), 'problem')} in the quantum system data", problems=problems
        )
    return found


# ``QuantumSystem.load``: the quantum system of a system file.
def _from_file(path: str | os.PathLike[str]) -> QuantumSystem:
    import json

    file = os.fspath(path)
    with open(file, encoding="utf-8") as f:
        try:
            text = f.read()
        except UnicodeDecodeError as error:
            prefix = error.object[: error.start].decode("utf-8")
            prefix = prefix.replace("\r\n", "\n").replace("\r", "\n")
            problem = Problem(
                f"not valid UTF-8: {error.reason}",
                file=file,
                line=prefix.count("\n") + 1,
                column=len(prefix) - prefix.rfind("\n"),
            )
            raise QuantumSystemDefinitionError(
                f"1 problem in quantum system file {file}", problems=[problem]
            ) from error
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        message = f"not valid JSON: {error.msg}"
        line, column = error.lineno, error.colno
        if not text.strip():
            message = (
                "the file is empty; a quantum system file is a JSON object, "
                'as {"name": "transmon_surface17"}'
            )
            line = column = 1
        elif file.endswith((".toml", ".yaml", ".yml")):
            message += "; a quantum system file is JSON, whatever its extension"
        problem = Problem(message, file=file, line=line, column=column)
        raise QuantumSystemDefinitionError(
            f"1 problem in quantum system file {file}", problems=[problem]
        ) from error
    problems: list[Problem] = []
    if isinstance(data, Mapping):
        found = _definition(data, f"file {file}", problems)
    else:
        found = None
        problems.append(
            Problem(f"the file must hold a JSON object, got {type(data).__name__}", value=data)
        )
    if found is None:
        raise QuantumSystemDefinitionError(
            f"{_count(len(problems), 'problem')} in quantum system file {file}",
            problems=_located(problems, file, text),
        )
    return found


def _mlir_definitions(self: QuantumSystem) -> Mapping[str, str]:
    """The gates the system file's ``"calibrations"`` block defines: each
    definition's Pulse MLIR text, by its name, read-only. A definition is a
    module of one ``func.func``, a function of the qudits it plays on (and
    of the ``f64`` and ``i64`` values it reads), scheduled on its own.
    ``pulse.load`` runs a definition where a module calls it by name and
    holds no function of that name. Empty for a quantum system whose file
    holds no block, and for one built otherwise. ``as_dict`` writes the
    block back, ``replace`` keeps it, ``replace(mlir_definitions=...)``
    gives the system with other definitions, and two quantum systems with
    different definitions are not equal; the ``fingerprint`` does not
    include them, as no compiled kernel reads them."""
    from types import MappingProxyType

    return MappingProxyType({})


# Set on the class last, so that the objects the module made before are
# made as they were without it.
setattr(QuantumSystem, "mlir_definitions", property(_mlir_definitions))  # noqa: B010
del _mlir_definitions
