# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Simulation of pulse programs that measure and branch on the outcome.

The program evolves in intervals between measurements. A measurement of
qudit ``q`` at the end of its readout projects the state onto each level
``k`` of ``q``; each outcome continues along its own path, where branches on
that measurement take the arm the outcome selects. Summing the unnormalized
state of every path gives the ensemble

    rho' = sum_m U_m P_m rho P_m^dagger U_m^dagger

exactly, and with ``shots_count`` the branch weights also sample per-shot records.

Intervals are lowered by the native pipeline (pulse -> qop) along the path,
then evolved either by a NumPy reference integrator (``backend="cpu"``) or
by the cuDensityMat runtime (``backend="gpu"``), from the projected state.
"""

from __future__ import annotations

import functools
import math
import numbers
import operator
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from functools import lru_cache
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, overload

import numpy as np

from .. import _named_values
from .._errors import (
    ExecutionError,
    InvalidTypeError,
    InvalidValueError,
    NotFoundError,
    PulseError,
    UnsupportedError,
    _closest,
    _count,
    _hide,
    _positive_int,
    _short_traceback,
)
from .._native._cudaq_pulse_native import evaluate_callback
from .._units import Time, as_nanoseconds
from ..compiler import _LISTED_EVENTS, ScheduledEvent, ScheduledKernel, _bind_count_error
from . import _propagate
from ._attributes import (
    _VALID_INTEGRATORS,
    _check_levels,
    _f64,
    _level_attributes,
)
from ._calls import CallRecord
from ._state import _checked_state, _SharedStart

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

try:
    # hashlib's own blake2b, without hashlib's import of OpenSSL (a millisecond).
    from _blake2 import blake2b as _blake2b
except ImportError:  # pragma: no cover - CPython builds without the _blake2 module
    from hashlib import blake2b as _blake2b

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy.typing as npt

    from .._device import Qudit
    from ..kernel._kernel import CompiledKernel, Kernel
    from ..quantum_systems.models import SimulationModel
    from ._expectations import CodeState
    from ._map import KernelMap

__all__ = ["Branch", "BranchCoverage", "CallRecord", "Measurement", "SimulationResult", "simulate"]

# Branches whose weight falls below this fraction of the initial state's are
# not followed.
_NEGLIGIBLE = 1e-14


class BranchCoverage(StrEnum):
    """Which measurement branches ``simulate`` follows; the strings
    ``"all"`` and ``"sampled"`` mean the same."""

    #: Every outcome of every measurement: the exact ensemble.
    ALL = "all"
    #: Only the outcomes the shots draw, at most ``shots_count`` branches.
    SAMPLED = "sampled"


@dataclass(frozen=True)
class Measurement:
    """One execution of a readout: which one, on which (quantum system) qudit, and
    when."""

    #: Which readout: the kernel's ``readout`` calls are numbered from 0 in
    #: the order the kernel makes them, and a loop written out at compile
    #: time (see ``unroll_threshold``) makes one readout per round, each with
    #: its own number.
    readout: int
    #: The round of each loop around the readout that the program keeps,
    #: outermost first; empty outside such loops.
    iteration: tuple[int, ...]
    #: The quantum system's index of the qudit it measured.
    qudit: int
    #: When it starts, in ns from the start of the program.
    start_ns: float
    #: When it ends, in ns from the start of the program.
    end_ns: float


@dataclass(frozen=True)
class Branch:
    """One path of the ensemble: the levels its measurements gave, its
    probability, and the classical calls it made.

    ``levels`` holds one entry per entry of ``SimulationResult.measurements``,
    -1 where this branch did not measure. With ``branches="sampled"``,
    ``probability`` is the fraction of the shots that took the branch.
    ``values`` holds the value of each expectation the kernel takes
    (``expectation(...)``) on this branch, ordered by the statement's
    number (its place among the kernel's statements), NaN where the branch
    did not reach it; it is empty for a program that takes none."""

    #: The level each measurement gave, one per entry of
    #: ``SimulationResult.measurements``; -1 where this branch did not measure.
    levels: tuple[int, ...]
    #: The branch's probability; with ``branches="sampled"``, the fraction of
    #: the shots that took it.
    probability: float
    #: The classical calls this branch made, in time order.
    calls: tuple[CallRecord, ...] = ()
    # Set on the branches of a program that takes an expectation; not a
    # field, so a branch of any other program is made as before.
    values: ClassVar[tuple[Any, ...]] = ()

    def answers(self, function: str) -> list[Any]:
        """The answers of this branch's calls to *function* (its name), in
        call order. A function it did not call is a ``KeyError`` listing
        those it called.

        Example::

            coin = cudaq_pulse.classical.random_index(2)

            @cudaq_pulse.kernel
            def flip(q):
                if coin.submit().result() == 1:
                    drive(get_drive_line(q), square(20 * cudaq_pulse.ns, 0.1))

            qs = cudaq_pulse.quantum_system("transmon_surface17")
            result = cudaq_pulse.simulate(flip, qs.qudits[0])
            print(result.branches[1].answers("random_index"))  # [1]"""
        found = [call.answer for call in self.calls if call.function == function]
        if not found:
            called = list(dict.fromkeys(call.function for call in self.calls))
            raise NotFoundError(
                f"this branch made no call to {function!r}; it called "
                + (", ".join(map(repr, called)) if called else "no classical function")
            )
        return found


@dataclass(repr=False)
class SimulationResult:
    """The ensemble final state, and per-shot records if shots were taken.

    The state spans the qudits the program uses, ``qudits`` (quantum system
    indices, increasing), with ``dims[i]`` levels on ``qudits[i]``;
    ``density_matrix`` is indexed with ``qudits[0]`` as the least
    significant digit. It is in each simulated qudit's own reference, which
    turns at the qudit's frequency in the simulated system, not in the
    reference of the program's tones: a qudit the simulated system moves
    away from its tone shows no phase from that move (an idle shows none),
    while the next pulse on the tone would see it. ``gate_error``,
    ``leakage`` and ``pauli_error`` read the map seen from the tones.
    Qudits the program does not use are left out, with their couplings, as
    classical spectators in their ground state. ``measurements`` lists
    every measurement any path made, in the order of their end times;
    ``branches`` holds one ``Branch`` per path, with its measured levels
    (one per entry of ``measurements``, -1 where that path did not
    measure), its probability and its classical calls.
    ``records`` holds one row of levels per shot, -1 where the shot did not
    take the measurement, and ``returned`` what the kernel returned, for all
    shots. The levels are those reported: with a readout model
    (``simulate(readout=...)``) a level may be reported as another, and
    ``true_records`` holds, row for row, the level each measured qudit was
    in (with ``readout="ideal"`` it is ``records``). With
    ``branches="sampled"``, ``branches`` holds the branches the shots took,
    each with the fraction of shots that took it, and the state is their
    average. ``postselect`` gives the result over the branches a test
    keeps, and ``acceptance`` the fraction of the ensemble it kept.
    """

    density_matrix: npt.NDArray[np.complex128]
    dims: tuple[int, ...]
    qudits: tuple[int, ...]
    measurements: list[Measurement]
    branches: list[Branch]
    records: npt.NDArray[np.int64] | None = None
    times_ns: tuple[float, float] = (0.0, 0.0)
    #: The probability of the branches this result keeps: 1.0 unless
    #: ``postselect`` made it.
    acceptance: float = 1.0
    #: The true level of each measurement of each shot, row for row with
    #: ``records`` (which holds the reported ones); ``records`` itself
    #: where every level is reported as it is.
    true_records: npt.NDArray[np.int64] | None = None
    _states: list[Any] = field(default_factory=list, repr=False, compare=False)
    #: What the process readers (gate_error, leakage, pauli_error) read: an
    #: ``_Origin`` that ``simulate`` sets, then the map they read from it;
    #: None for a result made otherwise.
    _origin: Any = field(default=None, repr=False, compare=False)
    # Not a field: ``vars(result)["_iq_source"]``, an ``_IQSource`` of what
    # ``iq`` and ``iq_trace`` draw from (``runtime._iq``), is set only by a
    # simulation with ``iq=True``, so a result without it holds nothing for
    # them and pickles, compares and converts (``dataclasses.asdict``) as
    # one without the points.

    # The dataclass's own compares the fields as a tuple, and arrays there
    # have no single truth.
    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        for f in fields(self):
            if f.compare:
                a, b = getattr(self, f.name), getattr(other, f.name)
                if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
                    if not np.array_equal(a, b):
                        return False
                elif a != b:
                    return False
        return True

    def __repr__(self) -> str:
        paths = len(self.branches)
        parts = [
            f"qudits {self.qudits}",
            f"dims {self.dims}",
            _count(len(self.measurements), "measurement"),
            f"{paths} branch" if paths == 1 else f"{paths} branches",
            "no records" if self.records is None else _count(len(self.records), "record"),
            f"{self.times_ns[0]} to {self.times_ns[1]} ns",
        ]
        if self.acceptance != 1.0:
            parts.append(f"acceptance {self.acceptance:g}")
        return f"<SimulationResult {', '.join(parts)}>"

    def postselect(self, keep: Callable[[Branch], bool], /) -> SimulationResult:
        """The result over the branches *keep* accepts, a test of a
        ``Branch``, as ``lambda b: b.levels[0] == 0`` or ``lambda b:
        b.answers("herald")[-1]``: its state is theirs, normalized, each
        kept branch's probability is divided by their total, which is the
        result's ``acceptance`` (times this result's), and ``records``
        holds the kept branches' shots. Where branches of the same levels
        are both kept and not (calls that took IQ points, or timeouts with
        ``latency_branching``), a shot's levels do not say which it took,
        and ``records`` is ``None``.

        A test that keeps no branch raises ``InvalidValueError``, and a
        result that holds no state per branch ``UnsupportedError``. A result
        simulated by trajectories keeps the trajectories of the kept
        branches: its values are their means, with the errors so many state.

        Example::

            @cudaq_pulse.kernel
            def half_pi(q):
                d = get_drive_line(q)
                drive(d, d.get_calibration(cudaq_pulse.gates.X90))
                r = get_readout_line(q)
                readout(r, r.get_calibration(cudaq_pulse.gates.READOUT))

            qs = cudaq_pulse.quantum_system("transmon_surface17")
            result = cudaq_pulse.simulate(half_pi, qs.qudits[0])
            kept = result.postselect(lambda b: b.levels[0] == 0)
            print(round(kept.acceptance, 3))                        # 0.5
            print([round(p, 3) for p in kept.level_populations()])  # [1.0, 0.0, 0.0]"""
        if not callable(keep):
            raise InvalidTypeError(
                "postselect() takes a function of a branch that returns True to keep it, "
                f"got {type(keep).__name__}"
            )
        branches = self.branches
        states = self._states
        if len(states) != len(branches):
            raise UnsupportedError(
                "this result holds no state per branch to post-select; post-select its "
                "records instead"
            )
        kept = [bool(keep(branch)) for branch in branches]
        accepted = sum(b.probability for b, k in zip(branches, kept, strict=True) if k)
        if not accepted > 0.0:
            raise InvalidValueError(
                f"the test keeps none of the {len(branches)} branches, or only branches of "
                "probability 0; nothing is left to post-select"
            )
        dim = self.density_matrix.shape[0]
        rho = np.zeros((dim, dim), dtype=np.complex128)
        for branch, state, k in zip(branches, states, kept, strict=True):
            if not k or branch.probability <= 0.0:
                continue
            density = _Backend.density(state)
            rho += density * (branch.probability / float(np.real(np.trace(density))))
        records = self.records
        true_records = self.true_records
        chosen = None
        if records is not None:
            taken = {b.levels for b, k in zip(branches, kept, strict=True) if k}
            if taken.isdisjoint(b.levels for b, k in zip(branches, kept, strict=True) if not k):
                rows = [tuple(row) in taken for row in records.tolist()]
                if rows:
                    chosen = np.array(rows, dtype=bool)
                    same = true_records is records
                    records = records[chosen]
                    if true_records is not None:
                        true_records = records if same else true_records[chosen]
            else:
                records = true_records = None
        out = SimulationResult(
            density_matrix=rho / accepted,
            dims=self.dims,
            qudits=self.qudits,
            measurements=self.measurements,
            branches=[
                replace(b, probability=b.probability / accepted)
                for b, k in zip(branches, kept, strict=True)
                if k
            ],
            records=records,
            times_ns=self.times_ns,
            acceptance=self.acceptance * accepted,
            true_records=true_records,
            _states=[s for s, k in zip(states, kept, strict=True) if k],
        )
        if "_expected" in self.__dict__:
            from ._expectations import kept as with_values

            with_values(self, out, kept)
        if chosen is not None and "_iq_source" in self.__dict__:
            # The kept shots' points and traces, as this result draws them.
            out.__dict__["_iq_source"] = _IQSource(
                (self.__dict__["_iq_source"], chosen),
                out.measurements,
                out.records,
                out.true_records,
            )
        return out

    if TYPE_CHECKING:
        # What a result reads beside its fields; ``runtime._returned`` holds
        # it and says what it is.
        @property
        def returned(self) -> Any: ...
        @property
        def errors(self) -> Any: ...
        @property
        def counts(self) -> Any: ...
        def code_state(self, qudit: int | Qudit | None = None) -> CodeState: ...
        @property
        def iq(self) -> npt.NDArray[np.complex128]: ...
        def iq_trace(self, measurement: int | Measurement) -> npt.NDArray[np.complex64]: ...

    def gate_error(self, gate: Any) -> float:
        """1 - the average gate fidelity of one run of the program against
        *gate* on the computational subspace (levels 0 and 1 of each
        qudit), with the population that leaves it counted:
        ``1 - (d F_pro + 1 - L) / (d + 1)``, ``F_pro`` the process fidelity,
        ``L`` the leakage and d 2 for one qudit, 4 for two. *gate* is a gate
        of ``pulse.gates`` (``X``, ``X90``, ``Y``, ``Y90``, ``Z``, ``S``,
        ``T`` on one qudit, ``CZ`` on two) or a unitary on that subspace.

        The run is seen from the program's tones (see ``leakage``). The
        first of ``gate_error``, ``leakage`` and ``pauli_error`` read on a
        result simulates the program from L**2 states, L the levels of its
        qudits multiplied together (9 for one transmon at three levels, 81
        for two), with the options of the simulation that made the result,
        stacked in one simulation where the program allows; the result
        keeps what they give, and the other readers read it.

        Example::

            @pulse.kernel
            def x_gate(qubit):
                drive_line = get_drive_line(qubit)
                drive(drive_line, drive_line.get_calibration(pulse.gates.X))

            system = pulse.quantum_system("transmon_surface17")
            result = pulse.simulate(x_gate, system.qudits[0])
            print(f"{result.gate_error(pulse.gates.X):.2e}")  # 7.57e-04"""
        return self._process_map().gate_error(gate)

    def leakage(self) -> float:
        """The mean population that leaves the computational subspace
        (levels 0 and 1 of each qudit) in one run of the program, from its
        maximally mixed state.

        ``gate_error``, ``leakage`` and ``pauli_error`` read what one run
        does to any state of the program's qudits, seen from its tones: each
        qudit's output from the tone of the drive line that reaches it as
        that tone is at the end of the program, the phase the next pulse on
        it sees, where ``density_matrix`` is in each qudit's own reference.
        A measurement inside the program is kept unread: they read the run
        averaged over its outcomes. A program whose tone changes on a
        branch of a measurement so that it ends differently on different
        paths of outcomes, or is set from a value known only at run time,
        or that changes it on a branch when its measurements have more than
        1024 paths of outcomes, is refused with ``UnsupportedError``; so is
        a result simulated with ``t_end``, a post-selected result and an
        unpickled one, which hold no program to read.

        Example::

            @pulse.kernel
            def x_gate(qubit):
                drive_line = get_drive_line(qubit)
                drive(drive_line, drive_line.get_calibration(pulse.gates.X))

            system = pulse.quantum_system("transmon_surface17")
            result = pulse.simulate(x_gate, system.qudits[0])
            print(f"{result.leakage():.2e}")  # 1.45e-04"""
        return self._process_map().leakage()

    def pauli_error(self, gate: Any) -> dict[str, float]:
        """The probabilities of the Pauli errors that follow *gate* in one
        run of the program (the Pauli twirl of the run with *gate* undone,
        on the computational subspace), by label: ``"X"``, ``"Y"``, ``"Z"``
        for one qudit, ``"IX"`` to ``"ZZ"`` for two, the first letter the
        program's first qudit, in the order ``cudaq.Pauli1`` and
        ``cudaq.Pauli2`` take them. With the identity's share they sum to
        ``1 - leakage()``. *gate* is as for ``gate_error``.

        Example::

            @pulse.kernel
            def x_gate(qubit):
                drive_line = get_drive_line(qubit)
                drive(drive_line, drive_line.get_calibration(pulse.gates.X))

            system = pulse.quantum_system("transmon_surface17")
            result = pulse.simulate(x_gate, system.qudits[0])
            for label, p in result.pauli_error(pulse.gates.X).items():
                print(f"{label}: {p:.2e}")  # X: 3.45e-04, Y: 3.05e-04, Z: 2.68e-04"""
        return self._process_map().pauli_error(gate)

    def _process_map(self) -> KernelMap:
        """The map of one run that the process readers read, simulated when
        first asked for and kept in the result's ``_origin`` (_ORIGIN_OPTIONS)."""
        from ._map import KernelMap, result_map

        found = self._origin
        if not isinstance(found, KernelMap):
            # An error leaves with the caller's own lines.
            try:
                found = result_map(self)
            except PulseError as error:
                _short_traceback(error)
                raise
            self._origin = found
        return found

    def level_populations(self, qudit: int | Qudit | None = None) -> list[float]:
        """The probability of each level of *qudit*, from level 0 up: the
        diagonal of its reduced density matrix, summing to 1.

        *qudit* is a quantum system qudit index or a qudit handle, one of
        ``qudits``; it may be left out when the result models one qudit.

        Example::

            @cudaq_pulse.kernel
            def half_pi(q):
                d = get_drive_line(q)
                drive(d, d.get_calibration(cudaq_pulse.gates.X90))
                r = get_readout_line(q)
                readout(r, r.get_calibration(cudaq_pulse.gates.READOUT))

            @cudaq_pulse.kernel
            def two_qudit(q0, q1):
                d0 = get_drive_line(q0)
                drive(d0, d0.get_calibration(cudaq_pulse.gates.X90))
                r1 = get_readout_line(q1)
                readout(r1, r1.get_calibration(cudaq_pulse.gates.READOUT))

            qs = cudaq_pulse.quantum_system("transmon_surface17")
            one = cudaq_pulse.simulate(half_pi, qs.qudits[0])
            print([round(p, 3) for p in one.level_populations()])           # [0.5, 0.499, 0.0]
            two = cudaq_pulse.simulate(two_qudit, qs.qudits[0], qs.qudits[1])
            print([round(p, 3) for p in two.level_populations(qudit=0)])    # [0.5, 0.499, 0.0]"""
        mode = self._mode(qudit)
        dims = self.dims
        diagonal = np.real(np.diagonal(self.density_matrix)).reshape(dims[::-1])
        axis = len(dims) - 1 - mode
        others = tuple(a for a in range(len(dims)) if a != axis)
        return [float(p) for p in diagonal.sum(axis=others)]

    def level_population(self, level: int, qudit: int | Qudit | None = None) -> float:
        """The probability that *qudit* is in *level*, as in
        ``level_populations(qudit)[level]``.

        Example::

            @cudaq_pulse.kernel
            def half_pi(q):
                d = get_drive_line(q)
                drive(d, d.get_calibration(cudaq_pulse.gates.X90))
                r = get_readout_line(q)
                readout(r, r.get_calibration(cudaq_pulse.gates.READOUT))

            qs = cudaq_pulse.quantum_system("transmon_surface17")
            result = cudaq_pulse.simulate(half_pi, qs.qudits[0])
            print(round(result.level_population(1), 3))  # 0.499"""
        populations = self.level_populations(qudit)
        if level.__class__ is not int or not 0 <= level < len(populations):
            # Off the path of an int in range: a NumPy integer is a level too.
            index = _as_index(level)
            which = f"qudit {self.qudits[self._mode(qudit)]}"
            if index is None:
                raise InvalidTypeError(
                    f"a level is an integer, got {type(level).__name__} {level!r}; {which} "
                    f"has levels 0 to {len(populations) - 1} in this result"
                )
            if not 0 <= index < len(populations):
                raise InvalidValueError(
                    f"{which} has levels 0 to {len(populations) - 1} in this result "
                    f"({len(populations)} levels); got level {level!r}"
                )
            level = index
        return populations[level]

    def _mode(self, qudit: int | Qudit | None) -> int:
        """The position in ``qudits`` of *qudit*, a quantum system index or handle."""
        qudits = self.qudits
        if qudit is None:
            if len(qudits) == 1:
                return 0
            raise InvalidValueError(
                f"the result models qudits {list(qudits)}; pass qudit=, one of them"
            )
        index = qudit if isinstance(qudit, int) else getattr(qudit, "index", None)
        if index.__class__ is not int or index not in qudits:
            # Off the path of an int or a handle in the result: a NumPy integer
            # names a qudit too, and a value of any other type names none.
            from .._device import Qudit

            index = qudit.index if isinstance(qudit, Qudit) else _as_index(qudit)
            if index is None:
                raise InvalidTypeError(
                    f"a qudit is a quantum system index or a qudit handle, got "
                    f"{type(qudit).__name__} {qudit!r}; the result models qudits {list(qudits)}"
                )
            if index not in qudits:
                raise InvalidValueError(
                    f"qudit {qudit!r} is not in the result; it models qudits {list(qudits)}"
                )
        return qudits.index(index)


# *value* as an int when it is a Python or NumPy integer, else None. A bool is
# an int to Python but names no qudit or level, so it gives None too.
def _as_index(value: Any) -> int | None:
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        return operator.index(value)
    except TypeError:
        return None


# A result asked for a name its class does not hold comes here: ``returned``
# is given to the class by the module that works it out, when it is first
# read, and that module takes this method away again. It is set here, not
# defined in the class, so that the class is made as it was without it.
def _unheld(self: SimulationResult, name: str) -> Any:
    from . import _returned

    return _returned.first_read(self, name)


SimulationResult.__getattr__ = _unheld  # type: ignore[attr-defined]


# Refuse a *seed* that is not an integer of zero or more; a NumPy integer is
# one, a bool is not. ``simulate`` asks only for a seed that is not a plain
# int of zero or more.
def _check_seed(seed: Any) -> None:
    is_integer = (isinstance(seed, int) and not isinstance(seed, bool)) or (
        isinstance(seed, np.integer) and seed.dtype.kind in ("i", "u")
    )
    if not is_integer:
        raise InvalidTypeError(f"seed must be a non-negative int, got {seed!r}")
    if seed < 0:
        raise InvalidValueError(f"seed must be a non-negative int, got {seed!r}")


# Refuse an option *name* of ``simulate`` whose *value*
# is not a string: it takes one of *choices*.
def _check_string(name: str, value: Any, choices: Sequence[str]) -> None:
    if not isinstance(value, str):
        named = ", ".join(repr(c) for c in choices[:-1]) + f" or {choices[-1]!r}"
        raise InvalidTypeError(f"{name} must be {named}, got {value!r}")


# The error for a *value* of the option *name* of ``simulate`` that is none
# of *choices*: it says which one was likely meant, found as ``compile`` finds
# a schedule policy (``_closest`` of the lowered name), then *listed*, what
# the option takes.
def _unknown(name: str, value: str, choices: Sequence[str], listed: str) -> InvalidValueError:
    close = _closest(value.lower(), choices)
    hint = f"; did you mean {close!r}? " if close else "; "
    return InvalidValueError(f"unknown {name} {value!r}{hint}choose {listed}")


# Refuse a *backend*, *integrator* or *dephasing* that ``simulate`` does
# not take, before anything is lowered or simulated.
def _check_backend_options(backend: Any, integrator: Any, dephasing: Any) -> None:
    if backend.__class__ is not str or backend not in ("cpu", "gpu"):
        _check_string("backend", backend, ("cpu", "gpu"))
        if backend not in ("cpu", "gpu"):
            raise _unknown("backend", backend, ("cpu", "gpu"), "'cpu' or 'gpu'")
    if integrator.__class__ is not str or integrator not in _VALID_INTEGRATORS:
        _check_string("integrator", integrator, sorted(_VALID_INTEGRATORS))
        if integrator not in _VALID_INTEGRATORS:
            names = sorted(_VALID_INTEGRATORS)
            listed = f"{', '.join(names[:-1])} or {names[-1]}"
            raise _unknown("integrator", integrator, names, listed)
    if integrator != "rk4" and backend == "cpu":
        raise InvalidValueError(
            f"integrator={integrator!r} is for backend='gpu': the CPU backend integrates "
            "with RK4; leave integrator out, or pass backend='gpu'"
        )
    if dephasing.__class__ is not str or dephasing not in ("t2_star", "t2_echo"):
        _check_string("dephasing", dephasing, ("t2_star", "t2_echo"))
        if dephasing not in ("t2_star", "t2_echo"):
            raise _unknown("dephasing", dephasing, ("t2_star", "t2_echo"), "'t2_star' or 't2_echo'")


# Check the options of ``simulate`` that do not depend on the program, before
# it is lowered; the number of shots, as an int.
def _checked_accuracy(accuracy: Any, dt_ns: Any) -> float:
    """``simulate``'s *accuracy*, a positive finite number, given without a
    *dt_ns*."""
    if isinstance(accuracy, bool) or not isinstance(
        accuracy, (int, float, np.floating, np.integer)
    ):
        raise InvalidTypeError(f"accuracy must be a positive number, got {accuracy!r}")
    value = float(accuracy)
    if not (math.isfinite(value) and value > 0):
        raise InvalidValueError(f"accuracy must be a positive finite number, got {accuracy!r}")
    if dt_ns is not None:
        raise InvalidValueError(
            "simulate() got both dt_ns and accuracy: a step passed as dt_ns is the step; "
            "pass one of them"
        )
    return value


def _armed(model: Callable[..., Any], simulates: Any, accuracy: float) -> Callable[..., Any]:
    """*model*, a model's ``_simulate``, given *accuracy* where it simulates
    with ``_simulate_compiled`` alone (``OscillatorModel`` and its
    subclasses): another model, such as one of trajectories, keeps the
    default step."""
    from ..quantum_systems.models import OscillatorModel

    if type(simulates)._simulate is OscillatorModel._simulate:
        return functools.partial(model, accuracy=accuracy)
    return model


def _checked_options(
    shots_count: int | None,
    seed: Any,
    backend: Any,
    integrator: Any,
    dephasing: Any,
    handlers: Any,
    latency_branching: Any,
    branches: Any,
) -> int | None:
    # A plain int of zero or more is a seed; anything else is looked at.
    if seed is not None and (seed.__class__ is not int or seed < 0):
        _check_seed(seed)
    if shots_count is not None and (shots_count.__class__ is not int or shots_count < 1):
        shots_count = _positive_int("shots_count", shots_count)
    if branches not in ("all", "sampled"):
        _check_string("branches", branches, ("all", "sampled"))
        raise _unknown("branches", branches, ("all", "sampled"), "'all' or 'sampled'")
    if branches == "sampled" and not shots_count:
        raise InvalidValueError(
            "branches='sampled' follows the branches of the shots; pass shots_count >= 1"
        )
    _check_backend_options(backend, integrator, dephasing)
    if handlers is not None and not isinstance(handlers, Mapping):
        raise InvalidTypeError(
            "handlers must be a mapping from classical function names to callables, "
            f"got {handlers!r}"
        )
    if latency_branching.__class__ is not bool and not isinstance(latency_branching, np.bool_):
        raise InvalidTypeError(f"latency_branching must be a bool, got {latency_branching!r}")
    return shots_count


def _iq_seed(seed: Any) -> int:
    """The seed IQ points are drawn from: the simulation's, else one drawn
    now, so that a result gives the same points and traces however often,
    and after however many copies, they are read."""
    if seed is not None:
        return int(seed)
    return int(np.random.SeedSequence().entropy)  # type: ignore[arg-type]


def _check_iq(iq: Any, shots_count: int | None) -> None:
    """``simulate(iq=)`` other than ``False``: a bool, ``True`` with shots."""
    if iq.__class__ is not bool and not isinstance(iq, np.bool_):
        raise InvalidTypeError(f"iq must be a bool, got {iq!r}")
    if iq and not shots_count:
        raise InvalidValueError("iq=True keeps the IQ points of the shots; pass shots_count >= 1")


# ``simulate(readout=)`` other than one of its names: a mapping from qudits of
# *lowered* (quantum system indices or handles) to confusion matrices, as a
# dict by index of each matrix as ``DispersiveReadout`` holds it.
def _readout_matrices(readout: Any, lowered: ScheduledKernel) -> dict[int, Any]:
    from ..quantum_systems.base import _confusion_problem, _matrix

    if isinstance(readout, str):
        raise _unknown(
            "readout",
            readout,
            ("ideal", "model", "model_with_decay"),
            "'ideal', 'model' or 'model_with_decay', or give a confusion matrix by qudit, "
            "as readout={q: [[0.98, 0.02], [0.1, 0.9]]}",
        )
    if not isinstance(readout, Mapping):
        raise InvalidTypeError(
            "readout is 'ideal', 'model', 'model_with_decay' or a mapping from qudits to "
            f"confusion matrices; got {type(readout).__name__}"
        )
    matrices: dict[int, Any] = {}
    for key, given in readout.items():
        index = _as_index(key)
        if index is None:
            index = _as_index(getattr(key, "index", None))
        if index is None or index not in lowered.qudits:
            raise InvalidValueError(
                f"readout gives a matrix for {key!r}, which is not a qudit the program "
                f"measures or drives; it uses qudits {list(lowered.qudits)}"
            )
        try:
            matrix = _matrix(given)
        except InvalidTypeError:
            raise InvalidTypeError(
                f"readout[{index}] is a confusion matrix of numbers, one row per true level "
                f"and one column per reported level; got {given!r}"
            ) from None
        wrong = _confusion_problem(matrix)
        if wrong is not None:
            raise InvalidValueError(f"readout[{index}]: the confusion matrix {wrong}")
        matrices[index] = matrix
    return matrices


if TYPE_CHECKING:
    from ._sweep import SweepResult

    # An argument that sweeps a parameter: an array, or a list or tuple of
    # numbers (runtime._sweep).
    type _Swept = npt.NDArray[Any] | Sequence[float]


# The overloads say what a call returns from the types of its arguments: a
# SimulationResult where each argument has the type of its parameter, a
# SweepResult where some argument is an array, or a list or tuple of numbers,
# given for a parameter of another type (a float's, or a list[float]'s with
# an array of lists). Kernels of up to 12 parameters are told apart; a longer
# one types as a SimulationResult. A module of one call (ScheduledKernel)
# takes its float values.


@overload
def simulate(
    program: Kernel[[]] | CompiledKernel[[]],
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SimulationResult: ...


@overload
def simulate[A](
    program: Kernel[[A]] | CompiledKernel[[A]],
    a: A,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SimulationResult: ...


@overload
def simulate[A](  # type: ignore[overload-overlap]
    program: Kernel[[A]] | CompiledKernel[[A]],
    a: A | _Swept,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SweepResult: ...


@overload
def simulate[A, B](
    program: Kernel[[A, B]] | CompiledKernel[[A, B]],
    a: A,
    b: B,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SimulationResult: ...


@overload
def simulate[A, B](  # type: ignore[overload-overlap]
    program: Kernel[[A, B]] | CompiledKernel[[A, B]],
    a: A | _Swept,
    b: B | _Swept,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SweepResult: ...


@overload
def simulate[A, B, C](
    program: Kernel[[A, B, C]] | CompiledKernel[[A, B, C]],
    a: A,
    b: B,
    c: C,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SimulationResult: ...


@overload
def simulate[A, B, C](  # type: ignore[overload-overlap]
    program: Kernel[[A, B, C]] | CompiledKernel[[A, B, C]],
    a: A | _Swept,
    b: B | _Swept,
    c: C | _Swept,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SweepResult: ...


@overload
def simulate[A, B, C, D](
    program: Kernel[[A, B, C, D]] | CompiledKernel[[A, B, C, D]],
    a: A,
    b: B,
    c: C,
    d: D,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SimulationResult: ...


@overload
def simulate[A, B, C, D](  # type: ignore[overload-overlap]
    program: Kernel[[A, B, C, D]] | CompiledKernel[[A, B, C, D]],
    a: A | _Swept,
    b: B | _Swept,
    c: C | _Swept,
    d: D | _Swept,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SweepResult: ...


@overload
def simulate[A, B, C, D, E](
    program: Kernel[[A, B, C, D, E]] | CompiledKernel[[A, B, C, D, E]],
    a: A,
    b: B,
    c: C,
    d: D,
    e: E,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SimulationResult: ...


@overload
def simulate[A, B, C, D, E](  # type: ignore[overload-overlap]
    program: Kernel[[A, B, C, D, E]] | CompiledKernel[[A, B, C, D, E]],
    a: A | _Swept,
    b: B | _Swept,
    c: C | _Swept,
    d: D | _Swept,
    e: E | _Swept,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SweepResult: ...


@overload
def simulate[A, B, C, D, E, F](
    program: Kernel[[A, B, C, D, E, F]] | CompiledKernel[[A, B, C, D, E, F]],
    a: A,
    b: B,
    c: C,
    d: D,
    e: E,
    f: F,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SimulationResult: ...


@overload
def simulate[A, B, C, D, E, F](  # type: ignore[overload-overlap]
    program: Kernel[[A, B, C, D, E, F]] | CompiledKernel[[A, B, C, D, E, F]],
    a: A | _Swept,
    b: B | _Swept,
    c: C | _Swept,
    d: D | _Swept,
    e: E | _Swept,
    f: F | _Swept,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SweepResult: ...


@overload
def simulate[A, B, C, D, E, F, G](
    program: Kernel[[A, B, C, D, E, F, G]] | CompiledKernel[[A, B, C, D, E, F, G]],
    a: A,
    b: B,
    c: C,
    d: D,
    e: E,
    f: F,
    g: G,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SimulationResult: ...


@overload
def simulate[A, B, C, D, E, F, G](  # type: ignore[overload-overlap]
    program: Kernel[[A, B, C, D, E, F, G]] | CompiledKernel[[A, B, C, D, E, F, G]],
    a: A | _Swept,
    b: B | _Swept,
    c: C | _Swept,
    d: D | _Swept,
    e: E | _Swept,
    f: F | _Swept,
    g: G | _Swept,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SweepResult: ...


@overload
def simulate[A, B, C, D, E, F, G, H](
    program: Kernel[[A, B, C, D, E, F, G, H]] | CompiledKernel[[A, B, C, D, E, F, G, H]],
    a: A,
    b: B,
    c: C,
    d: D,
    e: E,
    f: F,
    g: G,
    h: H,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SimulationResult: ...


@overload
def simulate[A, B, C, D, E, F, G, H](  # type: ignore[overload-overlap]
    program: Kernel[[A, B, C, D, E, F, G, H]] | CompiledKernel[[A, B, C, D, E, F, G, H]],
    a: A | _Swept,
    b: B | _Swept,
    c: C | _Swept,
    d: D | _Swept,
    e: E | _Swept,
    f: F | _Swept,
    g: G | _Swept,
    h: H | _Swept,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SweepResult: ...


@overload
def simulate[A, B, C, D, E, F, G, H, I](
    program: Kernel[[A, B, C, D, E, F, G, H, I]] | CompiledKernel[[A, B, C, D, E, F, G, H, I]],
    a: A,
    b: B,
    c: C,
    d: D,
    e: E,
    f: F,
    g: G,
    h: H,
    i: I,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SimulationResult: ...


@overload
def simulate[A, B, C, D, E, F, G, H, I](  # type: ignore[overload-overlap]
    program: Kernel[[A, B, C, D, E, F, G, H, I]] | CompiledKernel[[A, B, C, D, E, F, G, H, I]],
    a: A | _Swept,
    b: B | _Swept,
    c: C | _Swept,
    d: D | _Swept,
    e: E | _Swept,
    f: F | _Swept,
    g: G | _Swept,
    h: H | _Swept,
    i: I | _Swept,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SweepResult: ...


@overload
def simulate[A, B, C, D, E, F, G, H, I, J](
    program: Kernel[[A, B, C, D, E, F, G, H, I, J]]
    | CompiledKernel[[A, B, C, D, E, F, G, H, I, J]],
    a: A,
    b: B,
    c: C,
    d: D,
    e: E,
    f: F,
    g: G,
    h: H,
    i: I,
    j: J,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SimulationResult: ...


@overload
def simulate[A, B, C, D, E, F, G, H, I, J](  # type: ignore[overload-overlap]
    program: Kernel[[A, B, C, D, E, F, G, H, I, J]]
    | CompiledKernel[[A, B, C, D, E, F, G, H, I, J]],
    a: A | _Swept,
    b: B | _Swept,
    c: C | _Swept,
    d: D | _Swept,
    e: E | _Swept,
    f: F | _Swept,
    g: G | _Swept,
    h: H | _Swept,
    i: I | _Swept,
    j: J | _Swept,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SweepResult: ...


@overload
def simulate[A, B, C, D, E, F, G, H, I, J, K](
    program: Kernel[[A, B, C, D, E, F, G, H, I, J, K]]
    | CompiledKernel[[A, B, C, D, E, F, G, H, I, J, K]],
    a: A,
    b: B,
    c: C,
    d: D,
    e: E,
    f: F,
    g: G,
    h: H,
    i: I,
    j: J,
    k: K,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SimulationResult: ...


@overload
def simulate[A, B, C, D, E, F, G, H, I, J, K](  # type: ignore[overload-overlap]
    program: Kernel[[A, B, C, D, E, F, G, H, I, J, K]]
    | CompiledKernel[[A, B, C, D, E, F, G, H, I, J, K]],
    a: A | _Swept,
    b: B | _Swept,
    c: C | _Swept,
    d: D | _Swept,
    e: E | _Swept,
    f: F | _Swept,
    g: G | _Swept,
    h: H | _Swept,
    i: I | _Swept,
    j: J | _Swept,
    k: K | _Swept,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SweepResult: ...


@overload
def simulate[A, B, C, D, E, F, G, H, I, J, K, M](
    program: Kernel[[A, B, C, D, E, F, G, H, I, J, K, M]]
    | CompiledKernel[[A, B, C, D, E, F, G, H, I, J, K, M]],
    a: A,
    b: B,
    c: C,
    d: D,
    e: E,
    f: F,
    g: G,
    h: H,
    i: I,
    j: J,
    k: K,
    m: M,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SimulationResult: ...


@overload
def simulate[A, B, C, D, E, F, G, H, I, J, K, M](  # type: ignore[overload-overlap]
    program: Kernel[[A, B, C, D, E, F, G, H, I, J, K, M]]
    | CompiledKernel[[A, B, C, D, E, F, G, H, I, J, K, M]],
    a: A | _Swept,
    b: B | _Swept,
    c: C | _Swept,
    d: D | _Swept,
    e: E | _Swept,
    f: F | _Swept,
    g: G | _Swept,
    h: H | _Swept,
    i: I | _Swept,
    j: J | _Swept,
    k: K | _Swept,
    m: M | _Swept,
    /,
    *,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SweepResult: ...


@overload
def simulate(  # type: ignore[overload-overlap]
    program: ScheduledKernel,
    /,
    *values: float,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SimulationResult: ...
@overload
def simulate(
    program: ScheduledKernel,
    /,
    *values: float | _Swept,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SweepResult: ...
@overload
def simulate(
    program: Kernel[...] | CompiledKernel[...] | ScheduledKernel,
    /,
    *args: Any,
    levels: int | dict[int, int] | None = ...,
    initial_state: npt.ArrayLike | None = ...,
    shots_count: int | None = ...,
    seed: int | None = ...,
    backend: str = ...,
    t_end: float | Time | None = ...,
    dt_ns: float | Time | None = ...,
    accuracy: float | None = ...,
    integrator: str = ...,
    dephasing: str = ...,
    handlers: Mapping[str, Callable[..., Any]] | None = ...,
    readout: str | Mapping[Any, Any] = ...,
    latency_branching: bool = ...,
    quantum_system: Any = ...,
    branches: BranchCoverage | str = ...,
    iq: bool = ...,
) -> SimulationResult: ...


def simulate(
    program: Kernel[...] | CompiledKernel[...] | ScheduledKernel,
    /,
    *args: Any,
    levels: int | dict[int, int] | None = None,
    initial_state: npt.ArrayLike | None = None,
    shots_count: int | None = None,
    seed: int | None = None,
    backend: str = "cpu",
    t_end: float | Time | None = None,
    dt_ns: float | Time | None = None,
    accuracy: float | None = None,
    integrator: str = "rk4",
    dephasing: str = "t2_star",
    handlers: Mapping[str, Callable[..., Any]] | None = None,
    readout: str | Mapping[Any, Any] = "ideal",
    latency_branching: bool = False,
    quantum_system: Any = None,
    branches: BranchCoverage | str = BranchCoverage.ALL,
    iq: bool = False,
    **kwargs: Any,
) -> SimulationResult | SweepResult:
    """Simulate one kernel call on the quantum system it is compiled for.

    ``simulate(kernel, *args)`` compiles the call as ``kernel.lower(*args)``
    does and simulates it, as ``compile(kernel)`` takes the kernel first and
    its options by keyword. A program compiled already is simulated without
    compiling it again, such as one a worker process receives pickled:
    ``simulate(program, *values)`` binds the values of its run-time float
    parameters as ``program.bind(values)`` does.

    An array (or a list or tuple of numbers) given for a ``float``
    parameter sweeps it: the program compiles once and is simulated once
    per value, and the call returns a ``SweepResult`` whose readers give
    arrays over the sweep. Several swept arguments broadcast together as a
    NumPy ufunc's do (``np.meshgrid`` makes a grid); a ``list[float]``
    parameter sweeps over an array whose last axis is each member's list.
    On the CPU backend the members are evolved stacked; see "Sweeps" in the
    simulation guide for what runs together and what runs one by one. A
    call with no swept argument returns a ``SimulationResult``. Type
    checkers see the same: a ``SimulationResult`` where every argument has
    its parameter's type, and a ``SweepResult`` where an array, or a list or
    tuple of numbers, stands for a ``float`` (for a kernel of up to 12
    parameters; a longer one is typed as a ``SimulationResult``). A type
    does not say how many dimensions an array has: an array of no
    dimensions for a ``float``, and a tuple or a 1-D array for a
    ``list[float]``, are one value, a ``SimulationResult``, that types as a
    ``SweepResult``; give a ``float`` or a list there for the two to agree.

    A program that moves qudits (``move()`` on a move line) is refused with
    ``UnsupportedError``, whatever the backend: the simulator keeps each
    atom at the site it starts at. One that takes a move line and runs no
    move (it waits on the line, or moves only in a loop of no rounds)
    simulates. Calling a compiled kernel runs it here, and is refused alike.

    Example::

        @pulse.kernel
        def x_gate(qubit):
            drive_line = get_drive_line(qubit)
            drive(drive_line, drive_line.get_calibration(pulse.gates.X))

        system = pulse.quantum_system("transmon_surface17")
        result = pulse.simulate(x_gate, system.qudits[0], initial_state=[1, 0, 0])
        result.level_populations()  # levels 0, 1 and 2: nearly all in level 1

    Parameters
    ----------
    program:
        A ``@cudaq_pulse.kernel`` or the ``CompiledKernel`` of one, called
        with *args*; a module with run-time float parameters, such as
        ``lowered.generic``, bound with *args*; or the module of one call,
        from ``kernel.lower(*args)`` or ``bind``, with no *args*.
    args:
        For a kernel, its arguments by position: the qudit handles, then its
        other parameters. For a module with run-time parameters, their
        values, in the order of ``program.parameters``. An array for a
        ``float`` parameter (any of a module's) sweeps it.
    kwargs:
        For a kernel, its arguments by name, bound as ``kernel.lower`` binds
        them; an array for a ``float`` parameter sweeps it, as one given by
        position does. The options below keep their names: a kernel
        parameter named like one (``seed``, ``levels``, ...) is given by
        position. A keyword-only parameter of the kernel keeps its default.
        A keyword that is neither an option nor a parameter of the kernel
        raises ``InvalidValueError``, naming the closest of them. The typed
        signature takes a kernel's arguments by position only, so a call
        that names one runs but does not type-check.
    levels:
        Levels per qudit. By default each qudit has the levels its quantum system's
        simulation model declares for it (``QuantumSystem.model``; 3 for
        a ``TransmonModel``); an int sets every qudit's, and a dict by quantum system
        qudit index or handle sets those it names. A transmon with three or more
        levels includes its anharmonicity.
    initial_state:
        A state vector or density matrix over ``lowered.qudits``, the
        qudits the program uses, with the first the least significant
        digit (the layout of ``SimulationResult.density_matrix``). A state
        vector has norm 1; a density matrix has trace 1, is Hermitian and has
        no eigenvalue below -1e-3 (a simulation's own result, slightly
        negative ones included, is taken as it is). By default each qudit starts in
        its thermal mixture: its excited level holds the quantum system's
        ``thermal_population`` p, and higher levels follow the same
        Boltzmann ratio p / (1 - p) per level (``|0...0>`` when every p is
        0). T1 then relaxes it back there, with downward and upward rates
        (1 - p) / T1 and p / T1, whatever the initial state.
    shots_count:
        Sample this many per-shot measurement records: a positive int.
        ``None`` (the default) samples none.
    seed:
        Seed for sampling the records: an int of zero or more.
    backend:
        ``"cpu"`` for the NumPy reference integrator (RK4), ``"gpu"`` for
        the cuDensityMat runtime.
    t_end:
        End of the simulation: a time (``40 * pulse.ns``) or a number of
        ns, 0 or more; the end of the schedule by default.
    dt_ns:
        Integration step: a time or a number of ns. By default 0.05 ns, or
        shorter when the simulation holds a faster frequency: a coupling
        turns at its qudits' detuning, and a qudit's levels at the spread of
        their energies in its frame (of four or more transmon levels, a
        multiple of its anharmonicity). The step resolves it with 20 steps
        per period (0.024 ns at 2.1 GHz), a whole fraction of a clock
        cycle. A step passed here that takes
        fewer than 20 steps per period of the fastest frequency the
        simulation holds, a qudit's anharmonicity with three or more levels
        or the detuning of coupled qudits, warns with a ``PulseWarning``
        that names that frequency and a step that resolves it. Without a
        step passed, the CPU backend steps a register too large to keep
        its RK4 maps (more than 4 levels in all) adaptively where that
        costs less than the default step: Dormand-Prince 5(4) steps, each
        held to an error of at most 1e-12 plus 1e-10 times the state's
        largest entry, from the default step up, ending on the edges of
        pulses and of the clock cycles they play in. Its steps follow the
        state: the process readers (``gate_error``) run their states, in batches or one at a
        time, on the fixed default step, so a state's column of a map may
        differ from ``simulate`` of that state alone by about that error;
        and results that differ by a small change of a parameter may
        differ by it too, so pass ``dt_ns`` for finite differences. A step so
        coarse that the integrator diverges raises ``ExecutionError``,
        naming the same and the line that called ``simulate``, rather
        than returning a state that is not finite.
    accuracy:
        The largest error the CPU backend may add to an entry of the result,
        a positive number such as ``1e-8``: a shaped stretch may then take a
        longer step than the default one. Left out, the default step is
        kept. Given, on a register of at most 4 levels in all, where 20
        steps per period of its fastest frequency allow a step at least 8
        times the default one, each shaped stretch takes the longest step,
        a whole multiple of the default step and a whole fraction of a
        clock cycle, no longer than that bound nor than 1/20 of the period
        at which the stretch's coefficients turn (a tone moved off its
        qudit turns them at that offset), whose error on the state it is
        given, estimated from two runs of the stretch at longer steps and
        RK4's fourth-order scaling, is within its share of ``accuracy``:
        its length over the time simulated, so the whole result is within
        ``accuracy`` of a converged step. Those runs are kept by the
        stretch's coefficients and step, so a recurring stretch reuses them
        from any state; a stretch too short for them to pay for themselves
        (on one two-level qudit, under about 150 ns) keeps the default
        step. A state the default step already misses by more than
        ``accuracy`` is not given a finer step, and no program takes more
        steps than with the default. The members of a sweep, the process
        readers (``gate_error``), the GPU backend and a model that
        simulates trajectories keep the default step, and so does a
        ``simulate`` a classical handler calls unless it is given one
        itself. Not with ``dt_ns``: a step passed there is the step.
    integrator:
        cuDensityMat integrator for the GPU backend: ``"rk1"``, ``"rk2"``,
        ``"rk4"``, ``"magnus"`` or ``"crank_nicolson"``. The CPU backend
        integrates with RK4, and refuses another with ``InvalidValueError``.
    dephasing:
        Dephase at each qudit's Ramsey T2* (``"t2_star"``, the default) or
        its Hahn-echo T2 (``"t2_echo"``), which every simulated qudit must
        have.
    handlers:
        For a program that calls classical functions, a mapping of what
        answers each call, by function name: a Python callable taking the
        call's arguments (bits and levels as lists of ints, numbers as
        floats), by default the function's own body. Anything but a mapping
        raises ``InvalidTypeError``. A key that names no function the
        program calls, nor a function's template name, raises
        ``NotFoundError`` naming the key and the functions called, before
        anything is simulated; a program that calls no classical function
        accepts and ignores any mapping.
        Each call's answer is bound to its path, and the
        path is scheduled again, so answers that set amplitudes, frequencies,
        branches or wait lengths take effect exactly.
    readout:
        ``"ideal"`` (the default) reports the measured level. ``"model"``
        reports through each qudit's assignment error, its
        ``DispersiveReadout``'s ``confusion`` (``confusion[k][r]``: the
        probability that true level ``k`` is reported ``r``; a level past its
        last row, or a qudit without one, is reported as itself) or its
        ``FluorescenceReadout``'s ``error_1to0`` and ``error_0to1``, and
        ``"model_with_decay"`` reports as ``"model"`` does (the true level
        is taken at the end of the readout's window, relaxation in it
        included) and changes only the IQ points, below. A
        mapping from qudits (quantum system indices or handles) to confusion
        matrices, as ``readout={q: [[0.98, 0.02], [0.1, 0.9]]}``, reports
        those qudits through the matrices given and the others as
        ``"model"`` does; each row must be a distribution. Branches,
        measured ifs, calls and ``records`` see the reported level,
        whatever the matrix's size, the state is projected on the true one,
        and ``result.true_records`` holds the true levels of each shot. A
        call that takes IQ points (``complex`` or ``list[complex]``) gets
        points synthesized per shot from each readout's tone's frequency and
        its pulse's envelope, as the resonator rings up and down and the
        receiver integrates its window (``IQModel``). The true level is
        taken at the end of the readout's window, relaxation in it included;
        a point is drawn at the level the window starts at, inferred from
        the populations of all levels at its end (a qutrit at ``|0>`` may
        have started at ``|2>``), under every ``readout``. With
        ``"model_with_decay"`` a qudit that relaxed in the window holds the
        field of each level it passed through until it changed, ringing
        towards the next level's, so its relaxation counts once. A point
        holds each level at most once in the window: exact without thermal
        population, and with one it misses a qudit excited and relaxed again
        within the window, which matters only where the window is long
        against T1 (0.095 of the separation of ``|0>`` and ``|1>`` for a 2
        us window at T1 = 0.3 us and thermal population 0.15, 0.005 at T1 =
        3 us). It needs
        ``shots_count``, and each shot from the call on is simulated as its own
        trajectory.
    quantum_system:
        A ``QuantumSystem`` to simulate instead of the one the program
        was compiled for: its qudits' frequencies, T1, T2, thermal
        populations, drive strength and readout parameters apply, while the
        program (its tones and pulses) stays as compiled. A system at a drift
        age (``drift(qs, age)``, ``cudaq_pulse.quantum_systems.drift``)
        plays its true values, ``true_qudits`` and ``true_couplings``,
        whether it is this one or the one the program is compiled for; the
        call moves no time.
    latency_branching:
        A bool. With a timeout, branch on whether the answer came in time
        with the probability of the function's latency model; by default,
        without shots, the answer is in time when the nominal latency is
        within the timeout. With shots the in-time outcome is always sampled.
    branches:
        ``"all"`` (the default) follows every outcome of every measurement,
        so the state is the exact ensemble. ``"sampled"`` follows only the
        outcomes the shots draw: at most ``shots_count`` branches, so a program
        that measures many times inside one shot (an adaptive loop of
        readouts and calls) does not cost time exponential in its
        measurements. A loop that waits each round on a variable or blocking
        wait costs the same host time per round at any length; other programs
        with calls are scheduled again whole after each answer, so their host
        time per interval grows with the rounds before it. The state is then
        the average over the shots'
        branches, and ``result.branches`` gives each one's share of the
        shots. It needs ``shots_count``. A ``BranchCoverage`` or its string.
    iq:
        A bool. ``True`` keeps what ``result.iq`` and ``result.iq_trace``
        draw the shots' IQ points and traces from; it needs
        ``shots_count``. By default a result keeps nothing for them, and
        reading ``result.iq`` raises an error that says to pass
        ``iq=True``. A classical call that takes IQ points gets them either
        way. The points are drawn from the simulation's ``seed``, or, when
        it gives none, from a seed drawn and kept by the simulation, so a
        copy or a pickle of the result reads the same points. It is
        refused, before anything is simulated, where no points are kept: a
        model that simulates by trajectories (a register past its dense
        size), a cat model whose buffer is eliminated, a program that takes
        expectations, and a program that holds a coupling line.
    """
    # An error leaves with the caller's own lines.
    try:
        shots_count = _checked_options(
            shots_count, seed, backend, integrator, dephasing, handlers, latency_branching, branches
        )
        if iq is not False:
            _check_iq(iq, shots_count)
        if (
            args
            and isinstance(program, ScheduledKernel)
            and program.parameters
            and len(args) != len(program.parameters)
        ):
            # Named for simulate(), which the user called, not the bind()
            # it calls (a sweep's members bind too).
            raise _bind_count_error(program.parameters, args, caller="simulate()")
        if kwargs:
            args = _named_arguments(program, args, kwargs)
        for value in args:
            # A list, a tuple or an array may sweep a float parameter
            # (runtime._sweep); any other argument is one value.
            if isinstance(value, (list, tuple, np.ndarray)) and _may_sweep(program, args):
                from . import _sweep

                sweep = _sweep.swept(program, args)
                if sweep is not None:
                    # A sweep keeps the default step: accuracy is checked
                    # and not used.
                    if accuracy is not None:
                        _checked_accuracy(accuracy, dt_ns)
                    return _sweep.simulated(
                        program,
                        sweep,
                        levels=levels,
                        initial_state=initial_state,
                        shots_count=shots_count,
                        seed=seed,
                        backend=backend,
                        t_end=t_end,
                        dt_ns=dt_ns,
                        integrator=integrator,
                        dephasing=dephasing,
                        handlers=handlers,
                        readout=readout,
                        latency_branching=latency_branching,
                        quantum_system=quantum_system,
                        branches=branches,
                        iq=iq,
                    )
                break

        if isinstance(program, ScheduledKernel):
            if not args:
                lowered = program
            elif program.parameters:
                lowered = program.bind(args)
            else:
                raise InvalidTypeError(
                    "simulate() got arguments with the module of a call, which has its "
                    "arguments already; pass the kernel and its arguments, as in "
                    "simulate(kernel, q), or the module alone"
                )
        else:
            # Named here, where a kernel is compiled: a program compiled already
            # does not ask for them.
            from ..kernel._kernel import CompiledKernel, Kernel

            if not isinstance(program, (Kernel, CompiledKernel)):
                raise InvalidTypeError(
                    "simulate() expects a kernel and its arguments, as in simulate(kernel, q), "
                    "a module and the values of its run-time parameters, as in "
                    "simulate(lowered.generic, 0.5), or the module of one call; "
                    f"got {type(program).__name__}"
                )
            lowered = program.lower(*args)
            if math.inf in lowered.arguments or -math.inf in lowered.arguments:
                kernel = program.kernel if isinstance(program, CompiledKernel) else program
                lowered._checked_arguments(caller=kernel.__name__)
        # accuracy by position: a 17th keyword would build a dict per call.
        result = _simulate_lowered(
            lowered,
            accuracy,
            levels=levels,
            initial_state=initial_state,
            shots_count=shots_count,
            seed=seed,
            backend=backend,
            t_end=t_end,
            dt_ns=dt_ns,
            integrator=integrator,
            dephasing=dephasing,
            handlers=handlers,
            readout=readout,
            latency_branching=latency_branching,
            quantum_system=quantum_system,
            branches=branches,
            iq=iq,
        )
        # What the process readers (gate_error, leakage, pauli_error)
        # simulate the program again with, if one is read (_ORIGIN_OPTIONS).
        generic = lowered._generic
        result._origin = _Origin(
            (
                lowered if generic is None else generic,
                None if generic is None else lowered.arguments,
                t_end,
                levels,
                quantum_system,
                backend,
                dt_ns,
                integrator,
                dephasing,
                handlers,
                readout,
                latency_branching,
            )
        )
        return result
    except PulseError as error:
        _short_traceback(error)
        raise


# What a result's ``_origin`` holds after ``simulate``, for the process
# readers (gate_error, leakage, pauli_error): an _Origin, a tuple of the program
# (the module without values that the call shares, or the call itself where
# it holds no values), the call's values (None for the call itself), t_end,
# then these options (``runtime._map.result_map``). Only what a call shares
# with every other call of its program is kept: never a module made for one
# call, so that keeping results keeps no module per result. Once a reader
# has read the map, ``_origin`` holds the map instead; a pickled or
# deep-copied result keeps the map, not the program.
_ORIGIN_OPTIONS = (
    "levels",
    "quantum_system",
    "backend",
    "dt_ns",
    "integrator",
    "dephasing",
    "handlers",
    "readout",
    "latency_branching",
)


# The kind a kernel gives a list[float] parameter (kernel._kernel._VECTOR),
# named here so that a call does not import it.
_LIST_KIND = 1


def _named_arguments(
    program: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Any, ...]:
    """The arguments of ``simulate(program, *args, **kwargs)`` by position: a
    keyword that names a parameter of the kernel goes to it, as
    ``kernel.lower`` takes it. An option of ``simulate`` keeps its name, so a
    kernel parameter named like one is given by position."""
    from ..kernel._kernel import CompiledKernel, Kernel

    kernel = program.kernel if isinstance(program, CompiledKernel) else program
    if not isinstance(kernel, Kernel):
        name = next(iter(kwargs))
        raise InvalidValueError(
            f"simulate() has no option {name!r}; a compiled module takes the values of its "
            "parameters by position, in the order of program.parameters"
        )
    parameters = kernel.__signature__.parameters
    for name in kwargs:
        parameter = parameters.get(name)
        if parameter is None or parameter.kind is parameter.VAR_KEYWORD:
            options = list(simulate.__kwdefaults__ or ())
            close = _closest(name, [*options, *parameters])
            hint = f"; did you mean {close}=?" if close else ""
            raise InvalidValueError(
                f"simulate() has no option {name!r} and {kernel.__name__}() no parameter "
                f"{name!r}{hint}"
            )
        if parameter.kind is parameter.KEYWORD_ONLY:
            raise InvalidValueError(
                f"simulate() gives {kernel.__name__}() its arguments by position, so its "
                f"keyword-only parameter {name!r} keeps its default"
            )
    try:
        bound = kernel.__signature__.bind(*args, **kwargs)
    except TypeError as error:
        raise InvalidValueError(f"{kernel.__name__}(): {error}") from None
    bound.apply_defaults()
    return bound.args


def _may_sweep(program: Any, args: tuple[Any, ...]) -> bool:
    """Whether ``simulate(program, *args)``, given a list, a tuple or an
    array, may sweep (``runtime._sweep``): not where each of them goes to
    a ``list[float]`` parameter as its one value (a list of numbers, not of
    lists, which runtime._sweep refuses by name), so that such a call does
    no work for a sweep."""
    kinds = getattr(program, "_kinds", None)
    if kinds is None:
        # A CompiledKernel's kernel holds them; a module or anything else
        # is left to runtime._sweep.
        kinds = getattr(getattr(program, "kernel", None), "_kinds", None)
        if kinds is None:
            return True
    for i, value in enumerate(args):
        if isinstance(value, (list, tuple, np.ndarray)) and (
            kinds.get(i) != _LIST_KIND
            or (
                value.ndim > 1
                if isinstance(value, np.ndarray)
                else len(value) > 0 and _nested(value[0])
            )
        ):
            return True
    return False


def _nested(value: Any) -> bool:
    return isinstance(value, (list, tuple, np.ndarray))


class _Origin(tuple[Any, ...]):
    """A result's program and options (_ORIGIN_OPTIONS). A deep copy and a
    pickle of it are empty: they keep no program (a shallow copy of the
    result shares it)."""

    __slots__ = ()

    def __reduce__(self) -> tuple[Any, ...]:
        return _Origin, ((),)

    def __deepcopy__(self, memo: Any) -> _Origin:
        return _Origin(())


def _runs_a_move(module: Any) -> bool:
    """Whether scheduled *module*, which takes a move line (``moves``), runs
    a move: one outside every loop of no rounds. A program that only waits
    on or syncs with its move line runs none. A tree ``site_tree`` cannot
    read counts as moving."""
    try:
        _, tree = module.site_tree()
    except (UnsupportedError, RuntimeError):
        return True
    stack = [tree]
    while stack:
        for node in stack.pop():
            kind = node[0]
            if kind == "move":
                return True
            if kind == "for":
                # site_tree() gives a loop whose count is not a constant 0
                # rounds, as it does a loop of none. A lowered program's
                # loops have constant counts (its arguments are bound), so
                # 0 here means the loop runs no round.
                if node[1] is None or node[1] > 0:
                    stack.append(node[2])
            elif kind == "if":
                stack += (node[1], node[2])
    return False


def _refuse_moves(lowered: ScheduledKernel, said: str) -> None:
    """Raise, saying *said* first, if *lowered* runs a move: the simulator
    keeps each atom at the site it starts at."""
    if _runs_a_move(lowered._module):
        raise UnsupportedError(
            f"{said}: this program moves qudits on a move line, and the simulator "
            "keeps each atom at the site it starts at, so its results would be those "
            "of the program without its moves; simulate a program without move()"
        )


def _simulate_lowered(
    lowered: ScheduledKernel,
    accuracy: float | None = None,
    *,
    levels: int | dict[int, int] | None = None,
    initial_state: npt.ArrayLike | None = None,
    shots_count: int | None = None,
    seed: int | None = None,
    backend: str = "cpu",
    t_start: float = 0.0,
    t_end: float | Time | None = None,
    dt_ns: float | Time | None = None,
    integrator: str = "rk4",
    dephasing: str = "t2_star",
    handlers: Mapping[str, Callable[..., Any]] | None = None,
    readout: str | Mapping[Any, Any] = "ideal",
    latency_branching: bool = False,
    quantum_system: Any = None,
    branches: BranchCoverage | str = BranchCoverage.ALL,
    iq: bool = False,
) -> SimulationResult:
    if lowered._module.moves:
        # Every simulation, of any model, backend, shots or expectations,
        # comes here: none carries qudits between sites.
        _refuse_moves(lowered, "simulate() does not simulate move()")
    if readout.__class__ is not str or readout not in ("ideal", "model", "model_with_decay"):
        readout = _readout_matrices(readout, lowered)
    if t_end is not None:
        t_end = as_nanoseconds(t_end)
        # A float is the common case and needs no look at its class's bases.
        if t_end.__class__ is not float and (
            t_end.__class__ is bool or not issubclass(t_end.__class__, numbers.Real)
        ):
            raise InvalidTypeError(f"t_end must be a time or a number of ns, got {t_end!r}")
        # A NaN passes every comparison below and ends the simulation at
        # time NaN; an infinite end cannot be reached.
        if not math.isfinite(t_end):
            raise InvalidValueError(f"t_end must be a finite time, got {t_end}")
        if t_end < 0:
            raise InvalidValueError(f"t_end must be a time of 0 or more, got {t_end:g} ns")
    if lowered.parameters:
        raise InvalidValueError(
            "the module has float parameters "
            f"({', '.join(lowered.parameters)}); pass their values, as in "
            "simulate(program, 0.5), or lower the kernel with them"
        )
    compiled_for = lowered.quantum_system
    if quantum_system is None:
        target = compiled_for._description
        if compiled_for._drift:
            # At a drift age: its true values are simulated.
            quantum_system = compiled_for._true_system()
            target = _check_quantum_system(lowered, quantum_system)
    else:
        target = _check_quantum_system(lowered, quantum_system)
        if quantum_system._drift:
            quantum_system = quantum_system._true_system()
            target = _check_quantum_system(lowered, quantum_system)
    # Before the step is worked out from the levels, which reads them with
    # int() and by qudit index, and before a kept step is found for a float
    # equal to an int.
    if levels is not None and levels.__class__ is not int:
        levels = _check_levels(levels, target, (compiled_for, quantum_system))
    try:
        step = _STEPS.get(
            (
                id(compiled_for._description),
                id(target),
                compiled_for.clock_ghz,
                lowered.qudits,
                levels,
                # True and 1+0j compare equal to 1.0 but must reach _step's type check.
                type(dt_ns),
                dt_ns,
            )
        )
    except TypeError:  # levels by qudit, a dict: unhashable, and never kept
        step = None
    if step is None:
        step = _step(lowered, target, levels, dt_ns)
    # Whether this call was given its step, from the call itself: _step
    # writes it only when it runs, and a kept step skips it.
    _FOUND.dt_given = dt_ns is not None
    # _step refused a target without a model; a target does not change.
    simulates: SimulationModel = target.model  # type: ignore[assignment]
    if simulates._with_terms is not None:
        # Its own terms, which every path below simulates with.
        target, step = simulates._with_terms(
            lowered,
            target,
            levels=levels,
            backend=backend,
            dt_ns=step,
            clock_ghz=compiled_for.clock_ghz,
        )
    model: Callable[..., SimulationResult] = simulates._simulate
    if accuracy is not None:
        # Given to this call alone: a simulate() a handler calls is not.
        accuracy = _checked_accuracy(accuracy, dt_ns)
        model = _armed(model, simulates, accuracy)
    if iq and not simulates._keeps_iq(lowered, target, levels):
        raise UnsupportedError(
            f"simulate(iq=True): {type(simulates).__name__} simulates this program without "
            "the dense stepper, and keeps no IQ points for result.iq; simulate without "
            "iq=True, or with a model and levels the dense stepper takes"
        )
    try:
        result = model(
            lowered,
            target,
            levels=levels,
            initial_state=initial_state,
            shots_count=shots_count,
            seed=seed,
            backend=backend,
            t_start=t_start,
            t_end=t_end,
            dt_ns=step,
            integrator=integrator,
            clock_ghz=compiled_for.clock_ghz,
            dephasing=dephasing,
            handlers=handlers,
            readout=readout,
            latency_branching=latency_branching,
            sampled=branches == "sampled",
            # Given only when asked for: a model that keeps IQ points takes it.
            **({"iq": True} if iq else {}),
        )
        return result
    except _DivergedError as e:
        raise _diverged_error(lowered, target, levels, as_nanoseconds(dt_ns), e.step_ns) from None
    except _ExpectationsHeldError:
        # A program that takes expectations: the walk of a program without
        # them refused it before anything was evolved.
        if iq:
            raise UnsupportedError(
                "simulate(iq=True): a program that takes expectations keeps no IQ points "
                "for result.iq; simulate it without iq=True"
            ) from None
        from ._expectations import simulated

        held: SimulationResult
        try:
            held = simulated(
                lowered,
                target,
                compiled_for if quantum_system is None else quantum_system,
                levels=levels,
                initial_state=initial_state,
                shots_count=shots_count,
                seed=seed,
                backend=backend,
                t_start=t_start,
                t_end=t_end,
                dt_ns=step,
                integrator=integrator,
                clock_ghz=compiled_for.clock_ghz,
                dephasing=dephasing,
                handlers=handlers,
                readout=readout,
                branches=branches,
                accuracy=accuracy,
            )
        except _DivergedError as e:
            raise _diverged_error(
                lowered, target, levels, as_nanoseconds(dt_ns), e.step_ns
            ) from None
        if getattr(simulates, "code_states", None) is not None:
            # A model whose qudits encode their qubit in states of its own
            # (CatModel) keeps itself on its results, for code_state.
            vars(held)["_model"] = simulates
        return held
    except UnsupportedError as refused:
        # A program that holds a coupling line is refused by the lowering
        # every other program takes, and simulated by the module that maps
        # its pulses with the quantum system (runtime/_coupled.py).
        if not str(refused).startswith("this program holds a coupling line"):
            raise
        if iq:
            raise UnsupportedError(
                "simulate(iq=True): a program that holds a coupling line keeps no IQ points "
                "for result.iq; simulate it without iq=True"
            ) from None
        from ._coupled import simulate_coupled

        coupled: SimulationResult = simulate_coupled(
            refused,
            lambda e: _diverged_error(lowered, target, levels, as_nanoseconds(dt_ns), e.step_ns),
            compiled_for if quantum_system is None else quantum_system,
            lowered,
            target,
            levels=levels,
            initial_state=initial_state,
            shots_count=shots_count,
            seed=seed,
            backend=backend,
            t_start=t_start,
            t_end=t_end,
            dt_ns=step,
            integrator=integrator,
            clock_ghz=compiled_for.clock_ghz,
            dephasing=dephasing,
            handlers=handlers,
            readout=readout,
            latency_branching=latency_branching,
            sampled=branches == "sampled",
        )
        return coupled


def _step(
    lowered: ScheduledKernel,
    target: Any,
    levels: int | dict[int, int] | None,
    dt_ns: float | Time | None,
) -> float:
    """The integration step of a simulation of *lowered* on *target*: *dt_ns*,
    checked, or the default step; kept in ``_STEPS`` unless it warns, its
    model may change or a coupling states its own operator."""
    _simulation_model(target)
    _FOUND.groups = {}
    given = as_nanoseconds(dt_ns)
    _FOUND.dt_given = given is not None
    step: float
    if given is None:
        step = _default_step(lowered, target, levels)
    elif given.__class__ is not float and (
        given.__class__ is bool or not issubclass(given.__class__, numbers.Real)
    ):
        raise InvalidTypeError(f"dt_ns must be a time or a number of ns, got {given!r}")
    elif not given > 0:
        # `not given > 0` also refuses a NaN, which `given <= 0` lets through.
        raise InvalidValueError(f"dt_ns must be positive, got {given}")
    elif not math.isfinite(given):
        raise InvalidValueError(f"dt_ns must be finite, got {given}")
    else:
        step = given
        # A step of fewer than 20 per period of what the simulation holds
        # warns, as the default step keeps, at every call.
        fastest, source = _fastest(target, lowered.qudits, levels)
        if fastest and fastest * step > _MAX_HZ_NS:
            _warn_coarse_step(target, source, fastest, step, lowered.quantum_system.clock_ghz)
            return step
    if (
        levels.__class__ is not dict
        and target.model.__class__ in _read_only_models()
        and not any(map(operator.attrgetter("operator"), target.couplings))
    ):
        # A step taken from a coupling's operator is not kept: the operator
        # is called at each simulation.
        compiled = lowered.quantum_system._description
        key = (
            id(compiled),
            id(target),
            lowered.quantum_system.clock_ghz,
            lowered.qudits,
            levels,
            type(dt_ns),
            dt_ns,
        )
        _remember(key, step, compiled, target)
    return step


def _remember(key: tuple[Any, ...], step: float, *targets: Any) -> None:
    """Keep *step* in ``_STEPS`` under *key*, which holds the ids of
    *targets*, and forget it when one of them is freed."""
    import weakref
    from functools import partial

    for target in targets:
        if id(target) not in _WATCHED:
            ref = weakref.ref(target, partial(_forget, id(target)))
            _WATCHED.setdefault(id(target), ref)
    if len(_STEPS) >= _MAX_STEPS:
        _STEPS.clear()
    _STEPS[key] = step


def _forget(target_id: int, _: Any = None) -> None:
    """Drop every step of the target whose id is *target_id*, which is being
    freed: run before its memory is, so no other object has its id yet."""
    _WATCHED.pop(target_id, None)
    for key in _STEPS.copy():
        if target_id in (key[0], key[1]):
            _STEPS.pop(key, None)


def _read_only_models() -> tuple[type, ...]:
    from ..quantum_systems.models import TransmonModel

    return (TransmonModel,)


# The step resolved for each compiled target, simulated target, clock,
# qudits, levels and dt_ns (by the ids of the targets): a call that hits it
# runs none of the checks that made it. Every input of the step is in the
# key or fixed with an object whose id is: targets, their qubits and
# couplings are frozen, and the models kept (_read_only_models) are
# read-only, with immutable classes. A quantum system may change its target or
# clock, both read into the key at each call. An entry holds no object; it
# is dropped when either target is freed (_forget, before the id can be
# reused), and the cache is emptied when it holds _MAX_STEPS. Each read and
# write is one dict operation on an immutable key and float, atomic in the
# free-threaded build too: a race recomputes a step, never returns another's.
_MAX_STEPS = 256
# The groups of each coupling operator (_operator_terms.groups) that this
# thread's latest step found, by coupling and levels, which the terms of the
# same simulation take (_operator_terms.operator_attributes): the operator is
# called once per simulation. Emptied at each step; a simulation that takes
# its step from _STEPS has no coupling operator. And whether that step's
# dt_ns was given (dt_given), which a model that shortens the default step
# reads (NeutralAtomModel, whose steps are never kept in _STEPS).
_FOUND = threading.local()
# Set while a process map (runtime._map) runs its states: a map is linear in the state only
# if every state takes the same steps, which steps adapted to each state's
# error do not, so its states take the fixed default step (as a batch of
# them does).
_FIXED_STEPS: ContextVar[bool] = ContextVar("_FIXED_STEPS", default=False)
_STEPS: dict[tuple[Any, ...], float] = {}
# A weak reference to each target with steps in _STEPS, by id.
_WATCHED: dict[int, Any] = {}


def _simulation_model(target: Any) -> Callable[..., SimulationResult]:
    """The simulator of *target*'s model, the one place a system is matched
    to a model."""
    model: SimulationModel | None = target.model
    if model is None:
        raise UnsupportedError(
            f"the system {target.name!r} has no simulation model (its model is None). "
            "Export and hardware runs work."
        )
    return model._simulate


def _check_quantum_system(lowered: ScheduledKernel, quantum_system: Any) -> Any:
    """The description of *quantum_system*, which defines every qudit of
    *lowered* and measures its frequencies from what the program's are
    measured from."""
    from .._device import QuantumSystem

    if not isinstance(quantum_system, QuantumSystem):
        raise InvalidTypeError(
            f"quantum_system must be a QuantumSystem, got {type(quantum_system).__name__}"
        )
    if quantum_system._tables[0] <= max(lowered.qudits):
        # A system no program was compiled for: its frequency tables are
        # made, which refuses a readout frequency it cannot read.
        quantum_system._frequency_tables(max(lowered.qudits) + 1)
    description = quantum_system._description
    for qudit in lowered.qudits:
        if qudit not in description.qudits:
            missing = [q for q in lowered.qudits if q not in description.qudits]
            raise InvalidValueError(
                f"the quantum system does not define qudits {missing} that the program uses"
            )
    if description._frame != lowered.quantum_system._description._frame:
        raise _frames_differ(lowered.quantum_system._description, description)
    return description


# What the frequencies of a system of each frequency_frame are.
_FRAMES = {
    "absolute": "its qudits give their frequencies",
    "shared_reference": "its frequencies are offsets from a reference its qudits share",
    "own_carrier": "each of its tones is an offset from its own qudit's carrier",
}


def _frames_differ(compiled: Any, simulated: Any) -> InvalidValueError:
    """The refusal of a program compiled for *compiled* on *simulated*, a
    system whose frequencies are measured from something else: the tones
    would be numbers in one frame played on qudits in another."""
    ours, theirs = compiled._frame, simulated._frame
    return InvalidValueError(
        f"the program was compiled for quantum system {compiled.name!r}, whose frequency_frame "
        f"is {ours!r} ({_FRAMES[ours]}), and quantum_system= is {simulated.name!r}, whose "
        f"frequency_frame is {theirs!r} ({_FRAMES[theirs]}): the program's tones would be read "
        "against qudit frequencies measured from something else. Simulate it on a system of the "
        f"same frequency_frame, or compile the kernel for {simulated.name!r}"
    )


_DEFAULT_STEP_NS = 0.05
_STEPS_PER_PERIOD = 20
# Steps per clock cycle a shaped stretch may be integrated at: whole
# fractions of a cycle, of which those that are whole multiples of the
# schedule step are taken.
_STEP_DIVISORS = (1, 2, 4, 5, 8, 10, 16, 20, 25, 40, 50, 80, 100)
# A stretch is estimated only where the longest step it may take is at least
# this many schedule steps: the two runs of the estimate then cost at most
# 3/16 of a run at the schedule step, the most a stretch that keeps the
# schedule step pays on top of it.
_ESTIMATE_FROM = 8


def _plan_of(h: float, h_max: float, cycle: float, n: int) -> tuple[int, ...] | None:
    """The multiples of the schedule step *h* a shaped stretch of *n* of
    them may take, longest first; None where it keeps *h*.

    A multiple m may be taken where m h is a whole fraction of *cycle*, at
    most *h_max*, and m divides *n*. The longest must be at least
    ``_ESTIMATE_FROM`` (``_pair`` then chooses the runs that estimate it)."""
    if not (cycle > 0 and h > 0) or n < 2:
        return None
    per_cycle = cycle / h
    k = round(per_cycle)
    if k < 1 or abs(per_cycle - k) > 1e-6 * k:
        return None
    multiples = {k // d for d in _STEP_DIVISORS if k % d == 0}
    allowed = tuple(
        sorted(
            (m for m in multiples if m > 1 and n % m == 0 and m * h <= h_max * (1.0 + 1e-9)),
            reverse=True,
        )
    )
    if not allowed or allowed[0] < _ESTIMATE_FROM:
        return None
    return allowed


# _plan_of by its arguments: the stretches of a simulation repeat them.
_PLANS: dict[tuple[float, float, float, int], tuple[int, ...] | None] = {}


def _step_plan(h: float, h_max: float, cycle: float, n: int) -> tuple[int, ...] | None:
    """``_plan_of``, kept by its arguments (at most 1024)."""
    key = (h, h_max, cycle, n)
    if key in _PLANS:
        return _PLANS[key]
    if len(_PLANS) >= 1024:
        _PLANS.clear()
    plan = _PLANS[key] = _plan_of(h, h_max, cycle, n)
    return plan


def _pair(allowed: Sequence[int], n: int) -> tuple[int, int] | None:
    """The multiples of the coarse and the fine run that estimate a stretch
    of *n* schedule steps whose longest step is ``allowed[0]`` (m0): 2 m0
    and m0 where 2 m0 divides *n* (the cheaper pair: the coarse run is only
    compared, never taken), else m0 and m0 / 2; None where neither is a
    whole number of steps or m0 is under ``_ESTIMATE_FROM``."""
    if not allowed or allowed[0] < _ESTIMATE_FROM:
        return None
    m0 = allowed[0]
    if n % (2 * m0) == 0:
        return 2 * m0, m0
    if m0 % 2 == 0:
        return m0, m0 // 2
    return None


def _envelope_cap(values: npt.NDArray[np.float64], h: float) -> int:
    """The longest step, in schedule steps *h*, that resolves what the drive
    coefficients of a stretch carry (terms x steps x 3: each step's start,
    middle and end) with ``_STEPS_PER_PERIOD`` steps per period.

    A tone moved off its qudit turns its coefficients at that offset, which
    the frequency bound (``_coarsest_step``) does not see. The rate is read
    from the samples the schedule step holds, half a step apart: in each
    step, the smaller of its two changes (a turn changes the value in both
    halves; a jump, as where one pulse meets the next, in one), at the
    largest over the term's largest value. A frequency near what those
    samples resolve reads as about 2 over that spacing, which allows no
    longer step at all. A longer step samples a subset of them, so its runs
    could not see a faster turn (aliasing); this cap keeps every step of a
    stretch far from that."""
    middle = values[:, :, 1]
    changes = np.minimum(np.abs(middle - values[:, :, 0]), np.abs(values[:, :, 2] - middle))
    largest = np.abs(middle).max(axis=1)
    held = largest > 0
    if not held.any():
        return 1 << 30
    rate = float((changes.max(axis=1)[held] / largest[held]).max()) / (0.5 * h)
    if rate <= 0:
        return 1 << 30
    return int(2.0 * math.pi / (_STEPS_PER_PERIOD * rate * h))


def _chosen_multiple(
    difference: float, coarse: int, fine: int, allowed: Sequence[int], tolerance: float
) -> int:
    """The multiple of the schedule step a stretch takes: the longest of
    *allowed* whose error, estimated from *difference* (the largest entry
    by which the runs at *coarse* and *fine* differ, from the same state),
    is within *tolerance* (the stretch's share of the accuracy asked for);
    1, the schedule step, where none is.

    RK4's error scales as the fourth power of the step, so the coarse run
    carries 16/15 of the difference and the fine run 1/15 of it (step
    doubling). Other steps are judged by that scaling, with half the
    tolerance as a margin."""
    error = difference * 16.0 / 15.0
    for m in allowed:
        if m == coarse:
            met = error <= tolerance
        elif m == fine:
            met = difference / 15.0 <= tolerance
        else:
            met = error * (m / coarse) ** 4 <= 0.5 * tolerance
        if met:
            return m
    return 1


def _coarsened(values: npt.NDArray[np.float64], m: int) -> npt.NDArray[np.float64]:
    """Coefficients (... x terms x steps x 3) of steps *m* schedule steps
    long, from those of the schedule steps (start, middle and end of each):
    a long step's start, middle and end are samples the schedule steps
    already hold, so nothing is evaluated again."""
    if m == 1:
        return values
    *lead, terms, n, _ = values.shape
    v = values.reshape(*lead, terms, n // m, m, 3)
    middle = v[..., m // 2, 0] if m % 2 == 0 else v[..., m // 2, 1]
    return np.stack([v[..., 0, 0], middle, v[..., m - 1, 2]], axis=-1)


# The part of a stretch its estimate runs first, as a fraction of it: where
# its coefficients are largest. A difference of that part, scaled to the
# whole stretch by length (an error that grows with the steps taken), that
# already rejects every longer step keeps the schedule step without the
# runs of the whole, at about 1/32 of their cost. The part only ever
# rejects: a step it lets through is judged on the whole.
_PART_FRACTION = 32

# How far RK4's leading error with each coefficient at its largest, taken
# as if it held the whole stretch, may overstate the error the stretch's
# runs then estimate, for the stretch to be rejected on it alone
# (``_Stepper._chosen``). It reads from about the runs' estimate to a few
# times it on smooth pulses: 2 rejects most stretches the runs would, and
# loses a longer step only near its edge.
_FORESEEN = 2.0

# Work, in schedule steps times the cube of the map's size (each RK4 step
# multiplies maps of the squared register dimension): what building a map
# costs beyond its steps, and the least a stretch must hold to be estimated
# at all. Below that, looking at a stretch that then keeps the schedule
# step costs more than 1% of its map (about 150 ns of one two-level qudit,
# 3 ns of two).
_CALL_WORK = 3000
_WORTH_ESTIMATING = 3000 * 4**3


def _worth_estimating(n: int, size: int, coarse: int, fine: int, multiple: int) -> bool:
    """Whether a stretch of *n* schedule steps, on maps of *size*, gains by
    runs at *coarse* and *fine* and then a map at *multiple*: their work is
    under 0.7 of the schedule step's map."""
    work = size**3
    runs = (n // coarse + n // fine) * work + 2 * _CALL_WORK
    taken = 0 if multiple == fine else n // multiple * work + _CALL_WORK
    return runs + taken < 0.7 * (n * work + _CALL_WORK)


def _strongest_part(values: npt.NDArray[np.float64], n: int, coarse: int) -> tuple[int, int]:
    """Where the part of a stretch of *n* schedule steps that its estimate
    runs first starts, and its length: a whole number of *coarse* steps,
    about ``1 / _PART_FRACTION`` of the stretch, where its coefficients
    (terms x steps x 3), read once per coarse step, add up most. Length 0
    where that part would hold fewer than 4 coarse steps: the whole's runs
    then cost about what a part's would, and a part that lets the step
    through would only add to them."""
    length = (n // _PART_FRACTION) // coarse * coarse
    if length < 4 * coarse:
        return 0, 0
    strength = np.abs(values[:, : n - coarse + 1 : coarse, 1]).max(axis=0)
    sums = np.concatenate([[0.0], np.cumsum(strength)])
    width = length // coarse
    return int(np.argmax(sums[width:] - sums[:-width])) * coarse, length


def _default_step(
    lowered: ScheduledKernel, target: Any = None, levels: int | dict[int, int] | None = None
) -> float:
    """The schedule step: 0.05 ns, or 20 steps per period of the fastest
    frequency the simulation holds (see ``_fastest``), rounded down to a
    whole fraction of a clock cycle.

    This is the step both backends are given. On the CPU, given an
    ``accuracy``, a shaped stretch may take a longer one; it is never a
    shorter one, so no program takes more steps than this schedule. The frequencies are those
    of the simulated *target* (the compiled quantum system by default), whose
    couplings and levels give the simulation its terms."""
    if target is None:
        target = lowered.quantum_system._description
    fastest = _fastest(target, lowered.qudits, levels)[0]
    step = _DEFAULT_STEP_NS
    if fastest > 0:
        step = min(step, 1e9 / (_STEPS_PER_PERIOD * fastest))
    # A whole number of steps per clock cycle keeps pulse edges on the grid.
    cycle = 1.0 / lowered.quantum_system.clock_ghz
    return cycle / math.ceil(cycle / step - 1e-9)


def _level_spread(
    target: Any, qudits: tuple[int, ...], levels: int | dict[int, int] | None
) -> tuple[float, int, int]:
    """The widest spread, in Hz, of the level offsets (``_level_offsets_hz``)
    of one of *qudits*, with the qudit and its levels; zero with two levels
    each, whose offsets are both zero."""
    spread, qudit, count = 0.0, 0, 0
    model = target.model
    for q in qudits:
        if levels is None:
            d = model.levels_of(q)
        elif isinstance(levels, dict):
            d = levels[q] if q in levels else model.levels_of(q)
        else:
            d = int(levels)
        if d > 2:
            offsets = _level_offsets_hz(model, target.qudits[q], d)
            width = max(offsets) - min(offsets)
            if width > spread:
                spread, qudit, count = width, q, d
    return spread, qudit, count


def _fastest(
    target: Any,
    active: tuple[int, ...],
    levels: int | dict[int, int] | None,
) -> tuple[float, tuple[str, int, int]]:
    """The fastest frequency, in Hz, that a simulation of *active* on
    *target* holds, with its source: ``("levels", qudit, levels)``,
    ``("coupling", qudit, qudit)``, or ``("", 0, 0)`` if none turns.

    Each qudit turns in the frame of its 0-1 transition: a coherence of two
    of its levels turns at the difference of their energies' offsets from
    evenly spaced levels, which is zero with two levels, and an exchange
    coupling at the qudits' detuning. A coupling that states its own
    operator turns as that operator's parts do, where its static term is
    simulated: not at strength 0 (a pulse on its coupling line gives the
    term, and shortens the step itself, ``_coupled.mapped_step``), nor on a
    buffer the model leaves out (``CatModel(buffer="eliminated")``): the
    elimination bounds its own steps, and takes a given step only as a
    further bound (``_cat_eliminated``)."""
    fastest = 0.0
    source = ("", 0, 0)
    if levels.__class__ is not int or levels > 2:
        fastest, q, d = _level_spread(target, active, levels)
        source = ("levels", q, d)
    qudits = target.qudits
    model = target.model
    left_out = set(model.cats.values()) if getattr(model, "_buffer", None) == "eliminated" else ()
    for c in target.couplings:
        a, b = c.qudits
        if a in active and b in active:
            if c.operator is not None and (a in left_out or b in left_out or c.strength_hz == 0):
                continue
            if c.operator is None:
                detuning = abs(qudits[a]._frame_hz - qudits[b]._frame_hz)
                if detuning > fastest:
                    fastest, source = detuning, ("coupling", a, b)
            else:
                from ._operator_terms import coupling_hz

                turns = coupling_hz(c, qudits, target.model, levels)
                if turns > fastest:
                    fastest, source = turns, ("operator", a, b)
    return fastest, source


def _coarsest_step(
    target: Any,
    qudits: tuple[int, ...],
    levels: int | dict[int, int] | None,
    clock_ghz: float,
    schedule_step: float,
) -> float:
    """The longest step a shaped stretch may take: 20 per period of the fastest
    frequency the simulation holds, including the sum of its residual ZZ rates
    (the bound a neutral-atom model shortens the schedule to), or one clock
    cycle when nothing turns. Never shorter than *schedule_step*.

    A schedule already shorter than both 0.05 ns and that bound was shortened
    by a frequency this does not see, and stays the bound."""
    fastest = _fastest(target, qudits, levels)[0]
    rates = []
    for entry in getattr(target, "residual_zz", ()) or ():
        rate = getattr(entry, "rate_hz", None)
        if rate is not None:
            rates.append(abs(float(rate)))
    if rates:
        fastest = max(fastest, sum(rates))
    cycle = 1.0 / clock_ghz
    if fastest > 0:
        longest = 1e9 / (_STEPS_PER_PERIOD * fastest)
        longest = cycle if longest >= cycle else cycle / math.ceil(cycle / longest - 1e-9)
    else:
        longest = cycle
    if schedule_step < min(_DEFAULT_STEP_NS, longest) * (1.0 - 1e-6):
        return schedule_step
    return max(schedule_step, longest)


def _arm_default_step(
    engine: Any,
    target: Any,
    qudits: tuple[int, ...],
    levels: int | dict[int, int] | None,
    clock_ghz: float,
    dt_ns: float,
    span_ns: float,
    accuracy: float,
) -> None:
    """Let a CPU stepper lengthen shaped stretches to *accuracy* (``simulate``'s
    ``accuracy``) from the schedule step *dt_ns*.

    *span_ns* is the time the simulation covers: each stretch is held to its
    share of *accuracy*, by its length over that time, so the stretches of
    the whole program add to no more than it.

    A backend that fixed its step (a coupling line mapped per interval) keeps
    the step it chose. Only a register of at most 4 levels in all
    (``MAX_MAPPED_DIM``), whose RK4 maps are kept, is armed: a larger one
    keeps the schedule step, or ``_adaptive``'s Dormand-Prince steps where
    those cost less. A process reader (``runtime._map``) keeps the fixed
    schedule step (``_FIXED_STEPS``), as the choice depends on the state."""
    if (
        engine.fixed_step
        or engine.dim > _propagate.MAX_MAPPED_DIM
        or _FIXED_STEPS.get()
        or not span_ns > 0
    ):
        return
    # Kept beside _STEPS, for a target whose steps it keeps: a kept step
    # skips _fastest, which the bound would otherwise call again.
    key = None
    h_max = None
    if id(target) in _WATCHED and levels.__class__ is not dict:
        key = ("coarsest", id(target), qudits, levels, clock_ghz, dt_ns)
        h_max = _STEPS.get(key)
    if h_max is None:
        h_max = _coarsest_step(target, qudits, levels, clock_ghz, dt_ns)
        if key is not None:
            _remember(key, h_max, target)
    engine._stepper = functools.partial(
        _AdaptingStepper,
        h_max=h_max,
        cycle_ns=1.0 / clock_ghz,
        tolerance_per_ns=accuracy / span_ns,
    )


# The largest frequency (Hz) times step (ns) that keeps 20 steps per period.
_MAX_HZ_NS = 1e9 / _STEPS_PER_PERIOD * (1 + 1e-9)


def _level_offsets_hz(model: Any, qudit: Any, levels: int) -> list[float]:
    """Each level's energy less that of evenly spaced levels at the 0-1
    frequency: the frequency it turns at in the qudit's frame."""
    f01 = qudit._frame_hz
    return [e - k * f01 for k, e in enumerate(model.energies_hz(qudit, levels))]


def _hz(frequency: float) -> str:
    if frequency >= 1e9:
        return f"{frequency / 1e9:.4g} GHz"
    return f"{frequency / 1e6:.4g} MHz"


def _cause(target: Any, source: tuple[str, int, int], fastest: float) -> str:
    """What turns at *fastest*, from ``_fastest``'s *source*."""
    kind, a, b = source
    if kind == "levels":
        offsets = _level_offsets_hz(target.model, target.qudits[a], b)
        low, high = sorted((offsets.index(min(offsets)), offsets.index(max(offsets))))
        return (
            f"qudit {a} has {b} levels, and in its frame the coherence of levels "
            f"{low} and {high} turns at {_hz(fastest)}"
        )
    if kind == "operator":
        return f"the operator of the coupling of qudits {a} and {b} turns at {_hz(fastest)}"
    return f"the exchange coupling of qudits {a} and {b} turns at their detuning, {_hz(fastest)}"


def _suggestion(fastest: float, clock_ghz: float) -> str:
    """The largest step, as printed, that keeps 20 steps per period of
    *fastest* and a whole number of steps per clock cycle, and why."""
    bound = 1e9 / (_STEPS_PER_PERIOD * fastest)
    cycle = 1.0 / clock_ghz
    per_cycle = math.ceil(cycle / bound - 1e-9)
    # The step as printed must not exceed the bound once rounded.
    while float(f"{cycle / per_cycle:.3g}") > bound * (1 + 1e-9):
        per_cycle += 1
    return (
        f"dt_ns={cycle / per_cycle:.3g} or less ({per_cycle} steps per {cycle:g} ns "
        "clock cycle keep pulse edges on the step grid)"
    )


def _package_dir() -> str:
    import os

    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _warn_coarse_step(
    target: Any, source: tuple[str, int, int], fastest: float, dt_ns: float, clock_ghz: float
) -> None:
    import warnings

    from .._errors import _CoarseStepWarning

    warnings.warn(
        f"simulate(dt_ns={dt_ns:g}): {_cause(target, source, fastest)}, so a step of "
        f"{dt_ns:g} ns takes {1e9 / (fastest * dt_ns):.3g} steps per period of it. A "
        f"fixed-step integrator damps and dephases what it resolves with fewer than "
        f"{_STEPS_PER_PERIOD} steps per period, so the result may be wrong. "
        f"Pass {_suggestion(fastest, clock_ghz)}.",
        _CoarseStepWarning,
        skip_file_prefixes=(_package_dir(),),
    )


class _Batch:
    """Initial density matrices stacked (batch x dim x dim), which
    a process map (``runtime._map``) passes as ``initial_state`` so that one run of the
    stepper evolves them all: only a program without calls or expectations,
    with the ideal readout, on the CPU backend is run so
    (``_simulate_compiled``); any other refuses it with ``_UnbatchedError``,
    and its states run one by one. A measurement is applied to the stack as
    the sum of its projections (``_through_measurements``)."""

    __slots__ = ("states",)

    def __init__(self, states: npt.NDArray[np.complex128]) -> None:
        self.states = states


class _Members(_Batch):
    """The members of a sweep (``runtime._sweep``), which ``_simulate_members``
    simulates together: each member's program (a call of one compiled
    program with its own values), and the initial state every member starts
    from (``initial_state`` of ``simulate``), in ``states``. Passed as
    ``initial_state`` to the simulation of the first member; where that
    simulation is one ``_simulate_members`` runs, it fills ``results`` with
    every member's. Any other simulation refuses it with ``_UnbatchedError``
    (as it does a ``_Batch``), and the members are simulated one by one."""

    __slots__ = ("lowered", "results")

    def __init__(self, states: Any, lowered: list[Any]) -> None:
        super().__init__(states)
        self.lowered = lowered
        self.results: list[SimulationResult] | None = None


class _UnbatchedError(Exception):
    """A simulation that does not run a ``_Batch`` of states at once."""


def _batch_refused(lowered: Any, backend: str) -> bool:
    """Whether a process map (``runtime._map``) runs the states of *lowered* one at a time
    without trying a batch: on the GPU, and for a program that calls
    functions, selects values by outcomes or takes expectations (what
    ``_simulate_compiled`` refuses a ``_Batch`` for), found from its module
    without a simulation. A module that cannot say is tried; the simulation
    refuses it."""
    if (
        backend != "cpu"
        or bool(getattr(lowered, "classical", None))
        or bool(getattr(lowered, "runtime_selects", False))
    ):
        return True
    try:
        lowered._module.next_measurement([])
    except _ExpectationsHeldError:
        return True
    except Exception:
        return False
    return False


class _IQSource:
    """What a result's ``iq`` and ``iq_trace`` draw from (``runtime._iq``),
    kept as ``vars(result)["_iq_source"]`` by a simulation with ``iq=True``:
    the program's paths and windows (a 7-tuple), the same as plain data
    once read (a 4-tuple), or a post-selected result's parent's
    ``_IQSource`` and kept rows (a pair); beside it the result's
    measurements and records, so that it reads them without the result;
    the readout model, made when first read; and the points, once drawn.
    It pickles as plain data (``_iq.pickled``), without the model, so that
    a result without it needs no hook of its own to pickle."""

    __slots__ = ("drawn", "measurements", "model", "records", "source", "true_records")

    def __init__(
        self,
        source: tuple[Any, ...],
        measurements: list[Measurement],
        records: npt.NDArray[np.int64] | None,
        true_records: npt.NDArray[np.int64] | None,
        drawn: tuple[Any, Any] | None = None,
    ) -> None:
        self.source = source
        self.measurements = measurements
        self.records = records
        self.true_records = true_records
        self.drawn = drawn
        self.model: Any = None

    def __reduce__(self) -> tuple[Any, ...]:
        from ._iq import pickled

        return (
            _IQSource,
            (pickled(self), self.measurements, self.records, self.true_records, self.drawn),
        )


class _ExpectationsHeldError(Exception):
    """Raised by the walk of a program without expectations when the
    program takes one: ``_simulate_lowered`` then simulates it as
    ``runtime._expectations`` does."""


class _DivergedError(Exception):
    """An integration step of *step_ns* let the state grow without bound."""

    def __init__(self, step_ns: float) -> None:
        super().__init__(step_ns)
        self.step_ns = step_ns


def _diverged_error(
    lowered: ScheduledKernel,
    target: Any,
    levels: int | dict[int, int] | None,
    dt_ns: float | None,
    step_ns: float,
) -> ExecutionError:
    """The error for a run whose state *step_ns* let grow without bound,
    with the note of the line that called ``simulate``."""
    import sys

    fastest, source = _fastest(target, lowered.qudits, levels)
    call = "simulate()" if dt_ns is None else f"simulate(dt_ns={dt_ns:g})"
    text = (
        f"{call}: the integrator diverged: with a step of {step_ns:.3g} ns its state "
        "grew without bound, so there is no result."
    )
    if fastest and fastest * step_ns > _MAX_HZ_NS:
        cause = _cause(target, source, fastest)
        text += (
            f" {cause[0].upper()}{cause[1:]}, and a step of {step_ns:.3g} ns takes "
            f"{1e9 / (fastest * step_ns):.3g} steps per period of it: a fixed-step "
            f"integrator needs {_STEPS_PER_PERIOD} to be accurate and diverges with "
            f"fewer than about 2. Pass {_suggestion(fastest, lowered.quantum_system.clock_ghz)}."
        )
    else:
        text += (
            " The step resolves every frequency of the qudits' levels and couplings, so "
            "a drive or decay rate is too fast for it: pass a smaller dt_ns, such as "
            f"dt_ns={step_ns / 10:.3g}."
        )
    error = ExecutionError(text)
    package = _package_dir()
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(package):
        frame = frame.f_back  # type: ignore[assignment]
    if frame is not None:
        error.add_note(
            f'simulate was called at File "{frame.f_code.co_filename}", line {frame.f_lineno}'
        )
    return error


class _Backend:
    """Interval evolution and projection for one state representation.

    *base* holds the module attributes of the target and levels, in MLIR
    syntax without braces; every interval sets them, then its own. The text
    of *base* is the same in every interval: the module's context parses it
    once.
    """

    # Whether evolve_together runs states as one batch; if not, a walk
    # gains nothing by gathering siblings first.
    batches = False
    # fixed_step: a subclass chose the step itself and it must stand
    # (_arm_default_step). _stepper makes the stepper of an interval:
    # _Stepper (set below its class), or an _AdaptingStepper that
    # _arm_default_step puts on a backend it arms. Class attributes, so a
    # backend that was not armed (a GPU stand-in, which calls
    # _CpuBackend.evolve on itself) reads these.
    fixed_step = False
    _stepper: Callable[..., Any]

    def __init__(
        self, module: Any, dims: tuple[int, ...], dt_ns: float, base: str, lock: Any
    ) -> None:
        self.module = module
        self.dims = dims
        self.dim = math.prod(dims)
        self.dt_ns = dt_ns
        self.base = "{" + base + "}"
        self.lock = lock

    def steps(self, t0: float, t1: float) -> int:
        return max(1, math.ceil((t1 - t0) / self.dt_ns - 1e-9))

    def prepare(self, state: npt.NDArray[np.complex128]) -> Any:
        return state

    def evolve(self, state: Any, entries: list[list[int]], t0: float, t1: float) -> Any:
        raise NotImplementedError

    def evolve_together(
        self, states: list[Any], paths: list[list[list[int]]], t0: float, t1: float
    ) -> list[Any]:
        """Evolve each state along its path (``evolve``) over the same window."""
        return [self.evolve(s, e, t0, t1) for s, e in zip(states, paths, strict=True)]

    @staticmethod
    def project(state: Any, dims: tuple[int, ...], qudit: int, level: int) -> Any:
        mask = _level_mask(dims, qudit, level)
        if state.ndim == 1:
            return state * mask
        return state * np.outer(mask, mask)

    @staticmethod
    def weight(state: Any) -> float:
        if state.ndim == 1:
            return float(np.vdot(state, state).real)
        return float(np.trace(state).real)

    @staticmethod
    def density(state: Any) -> npt.NDArray[np.complex128]:
        if state.ndim == 1:
            return np.asarray(np.outer(state, state.conj()))
        return np.asarray(state)


class _CpuBackend(_Backend):
    """RK4 on the density matrix: the reference for the GPU path.

    The schedule step is fixed. A shaped stretch may take a longer one on a
    backend armed for ``simulate``'s ``accuracy`` (``_arm_default_step``);
    otherwise every step is the one it is given. The lowering takes the
    float arguments as values, so a call with new values lowers no
    differently from the last one.
    """

    def __init__(
        self,
        module: Any,
        dims: tuple[int, ...],
        dt_ns: float,
        base: str,
        lock: Any,
        arguments: list[float],
    ) -> None:
        super().__init__(module, dims, dt_ns, base, lock)
        self.arguments = arguments

    # Set by _simulate_compiled: the default step, adapted (``_adaptive``),
    # and the clock cycle in ns.
    adaptive = False
    cycle_ns = 1.0

    def prepare(self, state: npt.NDArray[np.complex128]) -> Any:
        return self.density(state)

    def evolve(self, state: Any, entries: list[list[int]], t0: float, t1: float) -> Any:
        steps = self.steps(t0, t1)
        with self.lock:
            self.module.set_attributes(self.base, _interval_attributes(entries, t0, t1, steps))
            _, hamiltonian, collapse, *_ = self.module.operator_program(self.arguments)
        static = np.zeros((self.dim, self.dim), dtype=np.complex128)
        driven = []
        for re, im, kind, params, factors in hamiltonian:
            if kind:
                # An unrolled program lists every pulse it plays; only those
                # that overlap the interval act in it.
                start, end = _propagate.support(params)
                if end <= t0 or start >= t1:
                    continue
                driven.append((kind, params, _full_operator(factors, self.dims)))
            else:
                static += (re + 1j * im) * _full_operator(factors, self.dims)
        jumps = [(re + 1j * im) * _full_operator(f, self.dims) for re, im, _, _, f in collapse]
        decay = sum((c.conj().T @ c for c in jumps), np.zeros_like(static))
        if t1 <= t0:
            return state
        h = (t1 - t0) / steps
        stepper = self._stepper(self.dims, static, driven, jumps, decay, h)
        if getattr(self, "adaptive", False):
            stepper.t0 = t0
            stepper.cycle = self.cycle_ns
        if self.dims[1:] and any(k == 1 and p[1] >= 1e300 for k, p, _ in driven):
            # Couplings of detuned qudits play throughout: idle stretches
            # are propagated in the frame that turns with them.
            from ._idle import step_through

            rho = step_through(stepper, self.dims, state, t0, steps, self.dt_ns)
            if rho is not None:
                return rho
        if driven:
            ranges = stepper.ranges(t0, steps)
            if len(ranges) > _APART_RANGES:
                # Drives apart from each other: each stretch of them asks
                # only its own terms.
                return stepper.play_apart(state, t0, steps, ranges)
            for lo, hi in ranges:
                state = stepper.idle(state, lo - stepper.done)
                state = stepper.play(state, t0, lo, hi)
        return stepper.idle(state, steps - stepper.done)


# The latest modules with values put in (``_with_values``), by the module
# they were made from and the values: the module itself is kept with them,
# so its id stands for it.
_VALUES_PUT_IN: dict[tuple[int, bytes], tuple[Any, Any]] = {}
_VALUES_PUT_IN_LOCK = threading.Lock()


def _with_values(compiled: Any, arguments: Sequence[Any]) -> Any:
    """*compiled*'s module with *arguments* put in and its schedule as it
    is (``with_values``, ``fold_arithmetic``), shared by the calls that put
    in the same values."""
    from .._named_values import put_in
    from .._programs import _bits

    module = compiled._module
    # A waveform value's samples are keyed by their text (repr tells -0.0
    # from 0.0), the numbers by their bits.
    key = (
        id(module),
        repr(tuple(arguments)).encode()
        if _named_values._SAMPLES_GIVEN and tuple in map(type, arguments)
        else _bits(tuple(arguments)),
    )
    found = _VALUES_PUT_IN.get(key)
    if found is not None and found[0] is module:
        return found[1]
    with compiled._lock:
        made = put_in(module, arguments)
    # Each interval lowers the module: its arithmetic of values done once.
    made.fold_arithmetic()
    with _VALUES_PUT_IN_LOCK:
        if not _VALUES_PUT_IN:
            # The kept modules are native objects: given back before the
            # interpreter shuts the native module down, which otherwise
            # reports them as leaked.
            import atexit

            atexit.register(_VALUES_PUT_IN.clear)
        while len(_VALUES_PUT_IN) >= 4:
            del _VALUES_PUT_IN[next(iter(_VALUES_PUT_IN))]
        _VALUES_PUT_IN[key] = (module, made)
    return made


def _module_for(
    compiled: Any,
    arguments: list[Any],
    functions: tuple[Any, ...],
    backend: str,
    values_put_in: bool,
) -> tuple[Any, list[Any], Any]:
    """The module *compiled* is simulated with, the arguments its lowering
    takes and the lock its intervals take."""
    lock = compiled._lock
    if functions:
        # Calls are bound one execution at a time, on the concrete module
        # with loops that hold calls unrolled.
        from .._programs import _schedule_args

        module = compiled._concrete().simulation_module(
            *_schedule_args(compiled.options, compiled.clocks)
        )
        arguments = []
        lock = threading.RLock()
    elif (values_put_in and not compiled.waits and arguments) or (
        _named_values._SAMPLES_GIVEN and tuple in map(type, arguments)
    ):
        # A waveform value's samples are put in: the simulator reads a
        # waveform from its ops, not from an argument.
        module = _with_values(compiled, arguments)
        arguments = []
    elif backend == "gpu" or compiled.waits:
        module = compiled._concrete()
    elif compiled.carriers:
        from .._programs import _placement

        # With float values, the placement's module evaluated at them: no
        # copy of the module per value.
        module = _placement(compiled) if compiled.arguments else compiled._concrete()
    else:
        module = compiled._module
    if compiled.runtime_selects:
        # A path takes the values its measurements select: on a copy, each op
        # that reads a run-time value runs in both arms of an if on the
        # measurement, at the time the schedule gave it.
        module = module.resolve_selects()
        lock = threading.RLock()
    return module, arguments, lock


def _program_end(module: Any, clock_ghz: float) -> float:
    """When the program of *module* ends, in ns."""
    # The latest end of the events that have a start and a length. Past
    # _LISTED_EVENTS of them a loop kept as a loop comes as a loop, whose
    # latest end is that of its last iteration: its events are not listed
    # once per iteration.
    events = module.event_tree(_LISTED_EVENTS)
    if events.__class__ is list:
        ends = [
            start + length
            for _, _, _, start, length in events
            if start is not None and length is not None
        ]
        latest = max(ends, default=0)
    else:
        from .._loops import Schedule

        end = Schedule(events[0], ScheduledEvent).latest_end(timed_only=True)
        assert end is not None
        latest = end
    if module.moves:
        # The moves and the waits on move lines, which no event lists: a
        # program that ends with a move ends when that move does.
        from .._move_lines import latest_end

        latest = max(latest, latest_end(module))
    end_ns: float = latest / clock_ghz
    return end_ns


def _simulate_compiled(
    compiled: Any,
    target: Any,
    *,
    levels: int | dict[int, int] | None,
    initial_state: npt.ArrayLike | _SharedStart | None,
    shots_count: int | None,
    seed: int | None,
    backend: str,
    t_start: float,
    t_end: float | None,
    dt_ns: float,
    integrator: str,
    clock_ghz: float,
    dephasing: str = "t2_star",
    handlers: Mapping[str, Callable[..., Any]] | None = None,
    readout: str | Mapping[Any, Any] = "ideal",
    latency_branching: bool = False,
    sampled: bool = False,
    cpu_backend: Callable[..., _Backend] = _CpuBackend,
    gpu_backend: Callable[..., _Backend] | None = None,
    values_put_in: bool = False,
    iq: bool = False,
    accuracy: float | None = None,
) -> SimulationResult:
    # *cpu_backend* makes the CPU backend: the coupled simulation passes one
    # that maps pulses on coupling lines (runtime/_coupled.py), which reads
    # their samples from the waveforms' values. With *values_put_in*, a
    # program whose float values set no length is simulated with them put
    # into its module as it was scheduled: its pulses play at the times it
    # was compiled with, and its measurements are numbered as it numbers
    # them.
    #
    # A cached specialization's module is shared by every call of it, from
    # any thread: an interval sets the module attributes it lowers with and
    # reads the lowering under the module's lock, in one step. The GPU path,
    # and a call whose values set wait lengths, bind the float arguments into
    # a private copy of the module.
    lock = compiled._lock
    arguments = list(compiled.arguments)
    for v in arguments:
        if v.__class__ is not float and v.__class__ is not int or v - v != 0.0:
            arguments = compiled._checked_arguments()
            break
    functions = tuple(getattr(compiled, "classical", ()))
    tree = bool(functions) or readout != "ideal"
    batch = isinstance(initial_state, _Batch)
    if batch and isinstance(initial_state, _Members):
        # The members of a sweep (runtime._sweep), simulated together.
        return _simulate_members(
            initial_state,
            compiled,
            target,
            levels=levels,
            shots_count=shots_count,
            seed=seed,
            backend=backend,
            t_start=t_start,
            t_end=t_end,
            dt_ns=dt_ns,
            integrator=integrator,
            clock_ghz=clock_ghz,
            dephasing=dephasing,
            handlers=handlers,
            readout=readout,
            latency_branching=latency_branching,
            sampled=sampled,
            cpu_backend=cpu_backend,
            values_put_in=values_put_in,
            iq=iq,
            tree=tree,
        )
    if batch and (tree or backend != "cpu" or compiled.runtime_selects):
        # A process map's states run one at a time: refused before any module
        # is made for them.
        raise _UnbatchedError
    if functions:
        # Calls are bound one execution at a time, on the concrete module
        # with loops that hold calls unrolled.
        from .._programs import _schedule_args

        module = compiled._concrete().simulation_module(
            *_schedule_args(compiled.options, compiled.clocks)
        )
        arguments = []
        lock = threading.RLock()
    elif (values_put_in and not compiled.waits and arguments) or (
        _named_values._SAMPLES_GIVEN and tuple in map(type, arguments)
    ):
        # A waveform value's samples are put in: the simulator reads a
        # waveform from its ops, not from an argument.
        module = _with_values(compiled, arguments)
        arguments = []
    elif backend == "gpu" or compiled.waits:
        module = compiled._concrete()
    elif compiled.carriers:
        from .._programs import _placement

        # With float values, the placement's module evaluated at them: no
        # copy of the module per value.
        module = _placement(compiled) if compiled.arguments else compiled._concrete()
    else:
        module = compiled._module
    if compiled.runtime_selects:
        # A path takes the values its measurements select: on a copy, each op
        # that reads a run-time value runs in both arms of an if on the
        # measurement, at the time the schedule gave it.
        module = module.resolve_selects()
        lock = threading.RLock()
    if batch:
        # A program that takes expectations runs a process map's states one at
        # a time: refused as soon as its module is chosen.
        try:
            module.next_measurement([])
        except _ExpectationsHeldError:
            raise _UnbatchedError from None
    qudits = compiled.qudits
    if not qudits:
        raise InvalidValueError("the program uses no qudits; there is nothing to simulate")
    mode = {q: i for i, q in enumerate(qudits)}
    dims, level_fields = _level_attributes(target, qudits, levels)
    base = target._simulation_attributes(
        qudits,
        integrator=integrator,
        dephasing=dephasing,
        levels=level_fields,
        module=module,
    )

    path_end = t_end is None and bool(functions)
    if t_end is None:
        # The latest end of the events that have a start and a length. Past
        # _LISTED_EVENTS of them a loop kept as a loop comes as a loop, whose
        # latest end is that of its last iteration: its events are not
        # listed once per iteration.
        events = module.event_tree(_LISTED_EVENTS)
        if events.__class__ is list:
            ends = [
                start + length
                for _, _, _, start, length in events
                if start is not None and length is not None
            ]
            latest = max(ends, default=0)
        else:
            from .._loops import Schedule

            end = Schedule(events[0], ScheduledEvent).latest_end(timed_only=True)
            assert end is not None
            latest = end
        if module.moves:
            # The moves and the waits on move lines, which no event lists: a
            # program that ends with a move ends when that move does.
            from .._move_lines import latest_end

            latest = max(latest, latest_end(module))
        t_end = latest / clock_ghz
    if t_end < t_start:
        raise InvalidValueError(f"t_end ({t_end}) must not precede t_start ({t_start})")

    dim = math.prod(dims)
    if isinstance(initial_state, _Batch):
        return _batched(
            initial_state,
            module,
            dims,
            qudits,
            dt_ns,
            base,
            lock,
            arguments,
            cpu_backend=cpu_backend,
            t_start=t_start,
            t_end=t_end,
        )
    state = _initial_state(initial_state, dim)
    if initial_state is None:
        state = _thermal_state(target, qudits, dims, state)
    engine: _Backend
    if backend == "cpu":
        engine = cpu_backend(module, dims, dt_ns, base, lock, arguments)
        if (
            isinstance(engine, _CpuBackend)
            and not getattr(_FOUND, "dt_given", True)
            and not _FIXED_STEPS.get()
        ):
            engine.adaptive = True
            engine.cycle_ns = 1.0 / clock_ghz
            # Only this backend may lengthen a shaped stretch, and only when
            # simulate() was given an accuracy (_armed), never with dt_ns.
            if accuracy is not None:
                _arm_default_step(
                    engine, target, qudits, levels, clock_ghz, dt_ns, t_end - t_start, accuracy
                )
    else:
        # A program with classical calls lowers only with their answers
        # bound: the backend lowers its placeholders, as each interval does.
        probe = module.placeholders() if functions else module
        engine = (gpu_backend or _GpuBackend)(probe, dims, dt_ns, base, lock, integrator)
    state = engine.prepare(state)

    if tree:
        return _simulate_tree(
            module,
            engine,
            dims,
            state,
            t_start,
            None if path_end else t_end,
            shots_count,
            np.random.default_rng(seed),
            functions,
            handlers,
            compiled,
            target,
            readout,
            latency_branching,
            clock_ghz,
            mode,
            sampled,
            _iq_seed(seed) if iq else None,
            iq,
        )
    # Only shots draw: numpy.random, and the hashing it imports, load for them.
    rng: np.random.Generator = None if shots_count is None else np.random.default_rng(seed)  # type: ignore[assignment]
    seen: dict[tuple[int, tuple[int, ...]], Measurement] = {}
    leaves: list[
        tuple[Any, list[tuple[tuple[int, tuple[int, ...]], int, Any, list[int]]], int]
    ] = []
    found = module.next_measurement([])
    if found is None or found[4] > t_end:
        if t_end > t_start:
            state = engine.evolve(state, [], t_start, t_end)
        leaves.append((state, [], shots_count or 0))
    else:
        _measurement_tree(
            module,
            engine,
            dims,
            mode,
            state,
            (t_start, t_end),
            shots_count or 0,
            rng,
            sampled,
            leaves,
            seen,
        )

    # The kernel's numbers are looked up only where something was measured.
    measurements, column = _columns(_kernel_numbered(module, seen)) if seen else ([], {})
    rho = np.zeros((dim, dim), dtype=np.complex128)
    branches = []
    rows = []
    for leaf, path, count in leaves:
        density = engine.density(leaf)
        if sampled:
            density = density * (count / (shots_count or 1) / float(density.trace().real))
        rho += density
        outcomes = [-1] * len(measurements)
        for key, k, _, _ in path:
            outcomes[column[key]] = k
        branches.append(Branch(tuple(outcomes), float(density.trace().real)))
        rows.extend([outcomes] * count)
    if shots_count is None:
        return SimulationResult(
            density_matrix=rho,
            dims=dims,
            qudits=qudits,
            measurements=measurements,
            branches=branches,
            times_ns=(t_start, t_end),
            _states=[leaf for leaf, _, _ in leaves],
        )
    records = np.array(rows, dtype=np.int64).reshape(len(rows), len(measurements))
    rng.shuffle(records)
    result = SimulationResult(
        density_matrix=rho,
        dims=dims,
        qudits=qudits,
        measurements=measurements,
        branches=branches,
        records=records,
        times_ns=(t_start, t_end),
        true_records=records,
        _states=[leaf for leaf, _, _ in leaves],
    )
    if iq:
        vars(result)["_iq_source"] = _IQSource(
            (False, target, False, _iq_seed(seed), leaves, column, module),
            result.measurements,
            result.records,
            result.true_records,
        )
    return result


def _batched(
    batch: _Batch,
    module: Any,
    dims: tuple[int, ...],
    qudits: tuple[int, ...],
    dt_ns: float,
    base: str,
    lock: Any,
    arguments: list[float],
    *,
    cpu_backend: Callable[..., _Backend],
    t_start: float,
    t_end: float,
) -> SimulationResult:
    """The states of *batch* evolved together over the program by the CPU
    backend: its ``density_matrix`` stacks theirs, in order. A program that
    calls functions or takes expectations, and the GPU backend, refused the
    batch before (``_simulate_compiled``); a program whose arms cannot be
    summed where its measurements end refuses it here."""
    dim = math.prod(dims)
    if batch.states.shape[1:] != (dim, dim):
        raise _UnbatchedError
    engine = cpu_backend(module, dims, dt_ns, base, lock, arguments)
    states = batch.states
    first = module.next_measurement([])
    if first is None or first[4] > t_end:
        if t_end > t_start:
            states = engine.evolve(states, [], t_start, t_end)
    else:
        states = _through_measurements(module, engine, dims, qudits, states, t_start, t_end)
    return SimulationResult(
        density_matrix=np.asarray(states),
        dims=dims,
        qudits=qudits,
        measurements=[],
        branches=[],
        times_ns=(t_start, t_end),
    )


# Two times within this many ns are one: the end of an arm and the time of a
# join come from the same cycles, so they differ by rounding only.
_JOIN_TOLERANCE_NS = 1e-9

_Entry = tuple[int, ...]
_PathKey = tuple[_Entry, ...]


class _DensePath(tuple[_Entry, ...]):
    """A path of outcomes that remembers, while it stays a dense path of one
    readout's loop rounds (entries [0, i, outcome] for i in order, at most one
    outcome not 0), the triple (length, index, outcome) that describes it in
    constant space. `dense` is None once it is not."""

    dense: tuple[int, int, int] | None

    def __new__(
        cls, entries: tuple[_Entry, ...], dense: tuple[int, int, int] | tuple[()] | None = ()
    ) -> _DensePath:
        self = super().__new__(cls, entries)
        if dense is not None and len(dense) == 0:
            self.dense = (0, -1, 0) if len(entries) == 0 else None
        else:
            self.dense = dense
        return self


def _extend_path(path: _PathKey, entry: _Entry) -> _PathKey:
    dense = getattr(path, "dense", None)
    entries = (*path, entry)
    if dense is None:
        return entries
    length, index, outcome = dense
    if len(entry) != 3 or entry[0] != 0 or entry[1] != length:
        return _DensePath(entries, None)
    if entry[2] != 0:
        if index >= 0:
            return _DensePath(entries, None)
        return _DensePath(entries, (length + 1, length, entry[2]))
    return _DensePath(entries, (length + 1, index, outcome))


def _dense_of(path: _PathKey) -> tuple[int, int, int] | None:
    """(length, index, outcome) of *path* if it is a dense path of one
    readout's loop rounds: entries [0, i, outcome] for i = 0..length-1,
    all outcome 0 except at most one. A plain tuple path, as the trajectory
    simulations keep, is never dense and takes the explicit route."""
    return getattr(path, "dense", None)


# The all-zero dense path of each length, reused so that the paths retired to
# it are one key. Only the current round's sibling outcomes reuse it.
_retired_dense_paths: dict[int, _DensePath] = {}


def _retired(module: Any, path: _PathKey, t: float, joinable: bool) -> _PathKey:
    """*path*, with outcome 0 put for each measurement that nothing reads
    from *t* on, which every path of the other outcomes of it shares.
    *joinable*: no branch of the program changes a tone, so the arms of a
    branch that have ended leave nothing behind. A dense path (see
    ``_DensePath``) is retired in constant space; any other path, a plain
    tuple included, is retired entry by entry."""
    dense = _dense_of(path)
    if dense is not None:
        if dense[1] < 0:
            return path
    elif not any(entry[-1] != 0 for entry in path):
        return path
    if dense is not None and hasattr(module, "outcome_reads_dense"):
        ended, unrun, unnamed = module.outcome_reads_dense(*dense)
    else:
        ended, unrun, unnamed = module.outcome_reads([list(entry) for entry in path])
    if unnamed:
        return path
    ends = {(index, tuple(iteration)): ns for index, iteration, ns in ended}
    held = {(index, tuple(iteration)) for index, iteration in unrun}
    if dense is not None:
        length, index, _ = dense
        if index < 0:
            return path
        key = (path[index][0], path[index][1:-1])
        if key not in held:
            end = ends.get(key)
            if end is None or (joinable and end <= t + _JOIN_TOLERANCE_NS):
                # The tuple is also the key that joins equivalent paths.
                # Reuse the canonical all-zero path when possible.
                retired = _retired_dense_paths.get(length)
                if retired is None:
                    retired = _DensePath(
                        tuple((*e[:-1], 0) if i == index else e for i, e in enumerate(path)),
                        (length, -1, 0),
                    )
                    _retired_dense_paths.clear()
                    _retired_dense_paths[length] = retired
                return retired
        return path
    kept: list[_Entry] = []
    for entry in path:
        key = (entry[0], entry[1:-1])
        if entry[-1] != 0 and key not in held:
            end = ends.get(key)
            if end is None or (joinable and end <= t + _JOIN_TOLERANCE_NS):
                entry = (*entry[:-1], 0)
        kept.append(entry)
    return tuple(kept)


def _through_measurements(
    module: Any,
    engine: _Backend,
    dims: tuple[int, ...],
    qudits: tuple[int, ...],
    states: npt.NDArray[np.complex128],
    t_start: float,
    t_end: float,
) -> npt.NDArray[np.complex128]:
    """The stack *states* evolved over the program, which measures before it
    ends, and summed over every path of outcomes (the result's average).

    A measurement ends a stretch: the stack of each path is evolved to the
    end of the path's next measurement (``next_measurement``), as one run of
    ``engine.evolve`` for all its states, and then replaced by one stack per
    outcome, its projection (unnormalized: the weights stay in the states).
    Paths that no later part of the program tells apart are one stack: the
    outcome of a measurement that nothing reads (``outcome_reads``) is
    summed over as soon as it is made, which is the measurement as a channel;
    the outcome of one that a branch reads is summed over once the arms of
    its branches have ended, and nothing reads it after. A tone change on a
    branch moves the tone every later drive plays with, so a program that
    holds one keeps the paths of every outcome that is read apart to the end,
    and a program whose reads the walk cannot name keeps every path apart.
    The paths are then summed where the program ends, as ``simulate`` sums
    its branches; the stretches are the same ones it evolves, so a stack
    holds what each of its states would give alone. Paths kept apart double
    with each measurement read: once the stacks waiting to run or to be
    split pass ``_MAP_PATHS_BYTES``, the batch is refused with
    ``_UnbatchedError``, and the map runs its states one at a time.
    """
    from ._map import _MAP_PATHS_BYTES

    mode = {q: i for i, q in enumerate(qudits)}
    joinable = not module.tones_on_branches()
    # Stacks to run to their path's next measurement, by (path, time); stacks
    # at the end of that measurement, by (path, time, measurement).
    ready: dict[tuple[_PathKey, float], Any] = {}
    arrived: dict[tuple[_PathKey, float, tuple[Any, ...]], Any] = {}
    done: list[Any] = []

    def listed(path: _PathKey) -> list[list[int]]:
        if getattr(path, "dense", None) is not None:
            return path  # type: ignore[return-value]
        return [list(entry) for entry in path]

    def put(table: dict[Any, Any], key: Any, stack: Any) -> None:
        table[key] = table[key] + stack if key in table else stack

    def stage(path: _PathKey, t: float, stack: Any) -> None:
        put(ready, (_retired(module, path, t, joinable), t), stack)

    def advance(path: _PathKey, t: float, stack: Any) -> None:
        entries = listed(path)
        dense = _dense_of(path)
        if dense is not None and hasattr(module, "next_measurement_dense"):
            found = module.next_measurement_dense(*dense)
        else:
            found = module.next_measurement(entries)
        if found is None or found[4] > t_end:
            if t_end > t:
                stack = engine.evolve(stack, entries, t, t_end)
            done.append(stack)
            return
        end = found[4]
        if end > t:
            stack = engine.evolve(stack, entries, t, end)
        t = max(end, t)
        joined = _retired(module, path, t, joinable)
        dense_joined = _dense_of(joined)
        if dense_joined is not None and hasattr(module, "next_measurement_dense"):
            again = module.next_measurement_dense(*dense_joined)
        else:
            again = module.next_measurement(listed(joined))
        if joined != path and again != found:
            joined = path
        measurement = (found[0], tuple(found[1]), found[2], found[3], found[4])
        put(arrived, (joined, t, measurement), stack)

    def split(path: _PathKey, t: float, measurement: tuple[Any, ...], stack: Any) -> None:
        index, iteration, qudit = measurement[:3]
        if qudit not in mode:
            raise _UnbatchedError
        slot = mode[qudit]
        for k in range(dims[slot]):
            extended = _extend_path(path, (index, *iteration, k))
            stage(extended, t, engine.project(stack, dims, slot, k))

    stage(_DensePath(()), t_start, states)
    while ready or arrived:
        next_ready = min((key[1] for key in ready), default=math.inf)
        next_arrival = min((key[1] for key in arrived), default=math.inf)
        # Every stack that reaches a time is there before the stacks of that
        # time are split.
        if next_ready <= next_arrival:
            ready_key = next(key for key in ready if key[1] == next_ready)
            advance(*ready_key, ready.pop(ready_key))
        else:
            arrived_key = next(key for key in arrived if key[1] == next_arrival)
            split(*arrived_key, arrived.pop(arrived_key))
        if (len(ready) + len(arrived)) * states.nbytes > _MAP_PATHS_BYTES:
            raise _UnbatchedError
    total = done[0]
    for stack in done[1:]:
        total = total + stack
    return total  # type: ignore[no-any-return]


def _simulate_members(
    members: _Members,
    compiled: Any,
    target: Any,
    *,
    levels: int | dict[int, int] | None,
    shots_count: int | None,
    seed: int | None,
    backend: str,
    t_start: float,
    t_end: float | None,
    dt_ns: float,
    integrator: str,
    clock_ghz: float,
    dephasing: str,
    handlers: Mapping[str, Callable[..., Any]] | None,
    readout: str | Mapping[Any, Any],
    latency_branching: bool,
    sampled: bool,
    cpu_backend: Callable[..., _Backend],
    values_put_in: bool,
    iq: bool,
    tree: bool,
) -> SimulationResult:
    """The members of a sweep simulated together; their results go to
    ``members.results``, and the first member's is returned.

    The members evolve together from the start, each to its program's first
    measurement or its end (``_evolve_members``), whether their programs
    share a module (calls of one compiled program with their own values) or
    each has its own (values that set lengths). Each member then goes on
    alone from its own state there, as ``simulate`` of it alone does: it
    measures, branches and draws its shots from its own seed. A program
    without measurements can take expectations on the stack at its end.
    On the GPU backend the members evolve together in batched runs in which
    each drives its own envelopes (``_simulate_members_gpu``).
    A program that calls functions, takes expectations at
    earlier times or reads run-time values, a readout model, a backend of its own (a coupled
    program's), programs on different qudits and a register whose steps
    adapt to its state refuse the members with ``_UnbatchedError``: each is
    then simulated alone by ``simulate``."""
    lowered = members.lowered
    if (
        tree
        or backend not in ("cpu", "gpu")
        or cpu_backend is not _CpuBackend
        or compiled is not lowered[0]
        or members.results is not None
        or len(lowered) == 1
        or not compiled.qudits
        # *target* and *dt_ns* are those of the first member's qudits.
        or any(
            c.qudits != compiled.qudits or c.runtime_selects or getattr(c, "classical", ())
            for c in lowered
        )
    ):
        raise _UnbatchedError
    qudits = compiled.qudits
    dims, level_fields = _level_attributes(target, qudits, levels)
    dim = math.prod(dims)
    options: dict[str, Any] = {
        "levels": levels,
        "shots_count": shots_count,
        "seed": seed,
        "backend": backend,
        "t_end": t_end,
        "dt_ns": dt_ns,
        "integrator": integrator,
        "clock_ghz": clock_ghz,
        "dephasing": dephasing,
        "handlers": handlers,
        "readout": readout,
        "latency_branching": latency_branching,
        "sampled": sampled,
        "values_put_in": values_put_in,
        "iq": iq,
    }
    if backend == "gpu":
        return _simulate_members_gpu(
            members, target, dims, level_fields, t_start=t_start, options=options
        )
    if (
        dim > _propagate.MAX_MAPPED_DIM
        and not getattr(_FOUND, "dt_given", True)
        and not _FIXED_STEPS.get()
    ):
        # Alone, a register of more than 4 levels without a dt_ns takes
        # steps adapted to its own state; stacked members would take the
        # fixed step, and differ from it by that step's error.
        raise _UnbatchedError

    # The members by the module each is simulated with.
    programs: dict[int, _Program] = {}
    final: dict[int, tuple[int, ...]] | None = None
    for k, member in enumerate(lowered):
        arguments = list(member.arguments)
        for v in arguments:
            if v.__class__ is not float and v.__class__ is not int or v - v != 0.0:
                arguments = member._checked_arguments()
                break
        module, arguments, lock = _module_for(member, arguments, (), backend, values_put_in)
        program = programs.get(id(module))
        if program is None:
            base = target._simulation_attributes(
                qudits,
                integrator=integrator,
                dephasing=dephasing,
                levels=level_fields,
                module=module,
            )
            layout = None
            try:
                found = module.next_measurement([])
            except _ExpectationsHeldError:
                from . import _expectations

                if iq or sampled or values_put_in or t_end is not None:
                    raise _UnbatchedError from None
                end, layout = _expectations.final_stops(module, target, member.qudits, clock_ghz)
                found = None
            else:
                end = _program_end(module, clock_ghz) if t_end is None else t_end
            if programs and layout != final:
                raise _UnbatchedError
            final = layout
            if end < t_start:
                raise InvalidValueError(f"t_end ({end}) must not precede t_start ({t_start})")
            # To the first measurement, or to the end.
            if found is not None and found[4] <= end:
                end = max(found[4], t_start)
            engine = _CpuBackend(module, dims, dt_ns, base, lock, arguments)
            program = _Program(engine, end, [], [])
            programs[id(module)] = program
        program.members.append(k)
        program.arguments.append(arguments)
    state = _initial_state(members.states, dim)
    if members.states is None:
        state = _thermal_state(target, qudits, dims, state)
    states = np.broadcast_to(_Backend.density(state), (len(lowered), dim, dim))
    if final is not None:
        from . import _expectations

        matrices = _expectations.member_matrices(lowered, dims, final)
    states = _evolve_members(list(programs.values()), states, t_start)
    if final is not None:
        ends = [0.0] * len(lowered)
        for program in programs.values():
            for k in program.members:
                ends[k] = program.end
        members.results = _expectations.member_results(
            lowered, states, dims, final, matrices, t_start, ends, shots_count, seed
        )
        return members.results[0]
    results: list[Any] = [None] * len(lowered)
    for program in programs.values():
        for k in program.members:
            result = _simulate_compiled(
                lowered[k],
                target,
                initial_state=_SharedStart.made(states[k]),
                t_start=program.end,
                **options,
            )
            result.times_ns = (t_start, result.times_ns[1])
            results[k] = result
    members.results = results
    first_result: SimulationResult = results[0]
    return first_result


def _simulate_members_gpu(
    members: _Members,
    target: Any,
    dims: tuple[int, ...],
    level_fields: Any,
    *,
    t_start: float,
    options: dict[str, Any],
) -> SimulationResult:
    """``_simulate_members`` on the GPU backend. Each member evolves with
    the others from *t_start* to its program's first measurement or its
    end, in batched runs in which each drives its own envelopes
    (``_evolve_members_gpu``), then goes on alone from its own state there,
    as ``simulate`` of it alone does. A program that takes expectations
    refuses the members with ``_UnbatchedError``."""
    lowered = members.lowered
    qudits = lowered[0].qudits
    t_end = options["t_end"]
    integrator = options["integrator"]
    compiler = None
    engines: list[_GpuBackend] = []
    ends: list[float] = []
    for member in lowered:
        module, _, lock = _module_for(
            member, list(member.arguments), (), "gpu", options["values_put_in"]
        )
        try:
            found = module.next_measurement([])
        except _ExpectationsHeldError:
            raise _UnbatchedError from None
        end = _program_end(module, options["clock_ghz"]) if t_end is None else t_end
        if end < t_start:
            raise InvalidValueError(f"t_end ({end}) must not precede t_start ({t_start})")
        # To the first measurement, or to the end.
        if found is not None and found[4] <= end:
            end = max(found[4], t_start)
        base = target._simulation_attributes(
            qudits,
            integrator=integrator,
            dephasing=options["dephasing"],
            levels=level_fields,
            module=module,
        )
        engine = _GpuBackend(module, dims, options["dt_ns"], base, lock, integrator, compiler)
        compiler = engine.compiler
        engines.append(engine)
        ends.append(end)
    state = _initial_state(members.states, math.prod(dims))
    if members.states is None:
        state = _thermal_state(target, qudits, dims, state)
    states = [engine.prepare(state) for engine in engines]
    # The members that evolve together to each time.
    together: dict[float, list[int]] = {}
    for k, end in enumerate(ends):
        if end > t_start:
            together.setdefault(end, []).append(k)
    for end, group in together.items():
        evolved = _evolve_members_gpu(
            [engines[k] for k in group], [states[k] for k in group], t_start, end
        )
        for k, evolved_state in zip(group, evolved, strict=True):
            states[k] = evolved_state
    # The members go on alone, each compiling with the compiler they shared.
    gpu_backend = functools.partial(_GpuBackend, compiler=compiler)
    results: list[SimulationResult] = []
    for k, member in enumerate(lowered):
        result = _simulate_compiled(
            member,
            target,
            initial_state=_SharedStart.made(states[k]),
            t_start=ends[k],
            gpu_backend=gpu_backend,
            **options,
        )
        result.times_ns = (t_start, result.times_ns[1])
        results.append(result)
    members.results = results
    return results[0]


class _Program(NamedTuple):
    """A module that members of a sweep are simulated with: its backend, the
    time they evolve with the others to (ns), their places among the members
    and the arguments of each."""

    engine: _CpuBackend
    end: float
    members: list[int]
    arguments: list[list[float]]


class _Run(NamedTuple):
    """One member's steps over an interval: its place among the members, the
    length of its steps (ns) and their number, and the parameters of its
    drive terms."""

    member: int
    h: float
    steps: int
    params: list[Any]


def _evolve_members(
    programs: list[_Program], states: npt.NDArray[np.complex128], t0: float
) -> npt.NDArray[np.complex128]:
    """*states* (members x dim x dim), each member's evolved by the CPU
    backend from *t0* to the end of its program of *programs* with its own
    arguments, as ``_CpuBackend.evolve`` evolves one, on the fixed step.

    Members whose Hamiltonians and jumps have the same operators (their
    values differ only in the drive terms' coefficients, and in when the
    terms play) and whose steps are equally long step together: those of one
    program through its pulses side by side (``_step_program``), those of
    several each at its own pace (``_step_members``). On a small register,
    whose pulses' maps are kept, a member with a program to itself takes its
    pulses by those. A program whose couplings act throughout
    (``_idle.step_through``) steps each member as ``_CpuBackend.evolve``
    does."""
    dims, dim = programs[0].engine.dims, programs[0].engine.dim
    # The members by their operators, what a program holds but its drive
    # terms' parameters, and by their step (ns), with the first one's terms:
    # the runs of each program's.
    shapes: list[tuple[Any, float, Any, list[tuple[_Program, list[_Run]]]]] = []
    for program in programs:
        engine, t1 = program.engine, program.end
        if t1 <= t0:
            continue
        steps = engine.steps(t0, t1)
        h = (t1 - t0) / steps
        with engine.lock:
            engine.module.set_attributes(engine.base, _interval_attributes([], t0, t1, steps))
            terms = [engine.module.operator_program(a) for a in program.arguments]
        for k, (_, hamiltonian, collapse, *_) in zip(program.members, terms, strict=True):
            run = _Run(k, h, steps, [p for _, _, kind, p, _ in hamiltonian if kind])
            shape = (
                [(re, im, kind, factors) for re, im, kind, _, factors in hamiltonian if not kind],
                [(kind, factors) for _, _, kind, _, factors in hamiltonian if kind],
                [(re, im, factors) for re, im, _, _, factors in collapse],
            )
            for held, length, _, parts in shapes:
                # One dt_ns over different lengths of time: equal to rounding.
                if h != length and not math.isclose(h, length, rel_tol=1e-15):
                    continue
                try:
                    same = bool(held == shape)
                except ValueError:
                    same = False
                if same:
                    if parts[-1][0] is program:
                        parts[-1][1].append(run)
                    else:
                        parts.append((program, [run]))
                    break
            else:
                shapes.append((shape, h, (hamiltonian, collapse), [(program, [run])]))
    out = np.array(states)
    # Whether the members start Hermitian, as density matrices are: RK4
    # then keeps them so, and a step may take a r + (a r)^+ for a r + r b
    # (_rk4_members). An initial_state is Hermitian only to 1e-9
    # (_checked_state), so this compares exactly.
    hermitian = bool(np.array_equal(out, out.conj().transpose(0, 2, 1)))
    for _, h, (hamiltonian, collapse), parts in shapes:
        static = np.zeros((dim, dim), dtype=np.complex128)
        driven = []
        for re, im, kind, params, factors in hamiltonian:
            if kind:
                driven.append((kind, params, _full_operator(factors, dims)))
            else:
                static += (re + 1j * im) * _full_operator(factors, dims)
        jumps = [(re + 1j * im) * _full_operator(f, dims) for re, im, _, _, f in collapse]
        decay = sum((c.conj().T @ c for c in jumps), np.zeros_like(static))
        # As in _CpuBackend.evolve, only the drive terms that overlap the
        # interval act in it (for some member).
        spans = [[[_propagate.support(p) for p in run.params] for run in runs] for _, runs in parts]
        keep = [
            i
            for i in range(len(driven))
            if any(
                not (s[i][1] <= t0 or s[i][0] >= program.end)
                for (program, _), each in zip(parts, spans, strict=True)
                for s in each
            )
        ]
        if len(keep) < len(driven):
            driven = [driven[i] for i in keep]
            parts = [
                (program, [run._replace(params=[run.params[i] for i in keep]) for run in runs])
                for program, runs in parts
            ]
            spans = [[[s[i] for i in keep] for s in each] for each in spans]
        if dims[1:] and any(
            kind == 1 and p[1] >= 1e300 and not (end <= t0 or start >= program.end)
            for (program, runs), each in zip(parts, spans, strict=True)
            for run, s in zip(runs, each, strict=True)
            for (kind, _, _), p, (start, end) in zip(driven, run.params, s, strict=True)
        ):
            for program, runs in parts:
                values = dict(zip(program.members, program.arguments, strict=True))
                for run in runs:
                    program.engine.arguments = values[run.member]
                    out[run.member] = program.engine.evolve(out[run.member], [], t0, program.end)
            continue
        stepper = _Stepper(dims, static, driven, jumps, decay, h)
        if len(parts) == 1 and parts[0][1][1:]:
            runs = parts[0][1]
            rows = [run.member for run in runs]
            out[rows] = _step_program(stepper, out[rows], runs, spans[0], t0, hermitian)
            continue
        apart: dict[bool, list[tuple[_Run, list[tuple[float, float]]]]] = {}
        for (_, runs), each in zip(parts, spans, strict=True):
            mapped = len(runs) == 1 and dim <= _propagate.MAX_MAPPED_DIM
            apart.setdefault(mapped, []).extend(zip(runs, each, strict=True))
        for mapped, members in apart.items():
            ranges = [_member_ranges(run, s, t0) for run, s in members]
            # As many members at a time as hold at most _SWEEP_BYTES of
            # coefficients, 24 bytes a step and operator of a range.
            longest = max((hi - lo for member in ranges for lo, hi, _ in member), default=1)
            count = max(1, _SWEEP_BYTES // (24 * longest * max(1, len(stepper.operators))))
            for first in range(0, len(members), count):
                runs = [run for run, _ in members[first : first + count]]
                rows = [run.member for run in runs]
                stretches = _stretches(stepper, runs, ranges[first : first + count], t0)
                out[rows] = _step_members(stepper, out[rows], stretches, hermitian, mapped)
    return out


def _step_program(
    stepper: _Stepper,
    states: npt.NDArray[np.complex128],
    runs: list[_Run],
    supports: list[list[tuple[float, float]]],
    t0: float,
    hermitian: bool,
) -> npt.NDArray[np.complex128]:
    """Each member's state of *states* after its run of *runs* from *t0*,
    where the members share a program: those whose drive terms, on their
    *supports*, play in the same ranges of steps go through them together,
    idle between the ranges by one propagator for all."""
    out = np.array(states)
    h, steps = stepper.h, runs[0].steps
    by_ranges: dict[tuple[tuple[int, int], ...], list[int]] = {}
    for position, spans in enumerate(supports):
        stepper.supports = spans
        by_ranges.setdefault(tuple(stepper.ranges(t0, steps)), []).append(position)
    for ranges, positions in by_ranges.items():
        rho = out[positions]
        stepper.done = 0
        for lo, hi in ranges:
            rho = stepper.idle(rho, lo - stepper.done)
            values = np.zeros((len(positions), len(stepper.operators), hi - lo, 3))
            for m, position in enumerate(positions):
                for (kind, _, _), row, p, support in zip(
                    stepper.driven,
                    stepper.row_of,
                    runs[position].params,
                    supports[position],
                    strict=True,
                ):
                    a, b = _step_range(support, t0, h, hi)
                    a = max(a, lo)
                    if b <= a:
                        continue
                    times = _step_times(t0, h, a, b).tolist()
                    values[m, row, a - lo : b - lo, :] += np.asarray(
                        evaluate_callback(kind, p, times), dtype=float
                    ).reshape(b - a, 3)
            rho = _play_members(stepper, rho, values, hermitian)
            stepper.done = hi
        out[positions] = stepper.idle(rho, steps - stepper.done)
    return out


def _member_ranges(
    run: _Run, supports: list[tuple[float, float]], t0: float
) -> list[tuple[int, int, tuple[Any, ...]]]:
    """The ranges of *run*'s steps from *t0* where its drive terms play
    (``_Stepper.ranges``), each with those that do, in the terms' order: a
    term's number, its first step, past its last and its parameters."""
    playing = []
    for term, support in enumerate(supports):
        lo, hi = _step_range(support, t0, run.h, run.steps)
        if hi > lo:
            playing.append((term, lo, hi, tuple(run.params[term])))
    ranges: list[tuple[int, int, list[Any]]] = []
    for each in sorted(playing, key=operator.itemgetter(1)):
        _, lo, hi, _ = each
        if ranges and lo <= ranges[-1][1]:
            first, past, held = ranges[-1]
            held.append(each)
            ranges[-1] = (first, max(past, hi), held)
        else:
            ranges.append((lo, hi, [each]))
    return [(lo, hi, tuple(sorted(held, key=operator.itemgetter(0)))) for lo, hi, held in ranges]


def _stretches(
    stepper: _Stepper,
    runs: list[_Run],
    ranges: list[list[tuple[int, int, tuple[Any, ...]]]],
    t0: float,
) -> list[Iterator[tuple[int, Any]]]:
    """The stretches each of *runs* goes through from *t0*, as
    ``_Stepper.idle`` and ``play`` step them, found as they are asked for:
    a number of steps and the drive coefficients over them, one per
    operator where they are constant, else operators x steps x 3 (a step's
    start, middle and end). Runs that play the same terms at the same times
    get the same arrays."""
    idle = np.zeros(len(stepper.operators))

    @lru_cache(maxsize=len(runs))
    def played(h: float, lo: int, hi: int, terms: tuple[Any, ...]) -> list[tuple[int, Any]]:
        values = np.zeros((len(stepper.operators), hi - lo, 3))
        for term, a, b, params in terms:
            times = _step_times(t0, h, a, b).tolist()
            values[stepper.row_of[term], a - lo : b - lo, :] += np.asarray(
                evaluate_callback(stepper.driven[term][0], params, times), dtype=float
            ).reshape(b - a, 3)
        flat = (values[:, :, 0] == values[:, :, 1]).all(axis=0)
        if not flat.any():
            return [(hi - lo, values)]
        flat &= (values[:, :, 1] == values[:, :, 2]).all(axis=0)
        same = np.zeros(hi - lo, dtype=bool)
        same[1:] = flat[1:] & flat[:-1] & (values[:, 1:, 0] == values[:, :-1, 0]).all(axis=0)
        # Copies, so that the steps between the pulses of a train are freed.
        return [
            (past - first, (values[:, first, 0] if constant else values[:, first:past]).copy())
            for first, past, constant in _segments(flat, same)
        ]

    def walk(run: _Run, member: list[tuple[int, int, tuple[Any, ...]]]) -> Iterator[Any]:
        done = 0
        for lo, hi, terms in member:
            if lo > done:
                yield lo - done, idle
            yield from played(run.h, lo, hi, terms)
            done = hi
        if run.steps > done:
            yield run.steps - done, idle

    return [walk(run, member) for run, member in zip(runs, ranges, strict=True)]


def _step_members(
    stepper: _Stepper,
    states: npt.NDArray[np.complex128],
    stretches: list[Iterator[tuple[int, Any]]],
    hermitian: bool,
    mapped: bool,
) -> npt.NDArray[np.complex128]:
    """Each member's state of *states* after its own *stretches*.

    A member takes a stretch of constant coefficients, an idle one or a
    swept wait among them, as ``_Stepper.constant`` does, and waits at one
    that varies until every other member is at one or done. Those of equal
    length then step together, one RK4 step of all of them at a time, each
    with its own coefficients (``_rk4_members``), or, where *mapped*, each by
    the kept map of its steps (``_Stepper._stretch``). Members in one state that
    take the same stretch take it once: up to its first wait, a sweep of
    waits is one member."""
    kept: dict[bytes, Any] = {}
    rho = [kept.setdefault(state.tobytes(), state) for state in states]
    # The stretch each member is at, and the members that go on to their next.
    turns: dict[int, tuple[int, Any]] = {}
    moving: Sequence[int] = range(len(rho))
    while True:
        for m in moving:
            turn = next(stretches[m], None)
            if turn is None:
                turns.pop(m, None)
            else:
                turns[m] = turn
        if not turns:
            return np.stack(rho)
        constant = [m for m, (_, values) in turns.items() if values.ndim == 1]
        moving = constant or list(turns)
        alike = _grouped(moving, [(id(rho[m]), turns[m][0], id(turns[m][1])) for m in moving])
        keys = [(turns[m][0], turns[m][1].tobytes() if constant else b"") for m, *_ in alike]
        for group in _grouped(alike, keys):
            n, values = turns[group[0][0]]
            before = [rho[m] for m, *_ in group]
            after: Any
            if constant:
                after = stepper.constant(np.stack(before), n, values)
            elif mapped or len(group) == 1:
                after = [
                    stepper._stretch(state, turns[m][1])
                    for state, (m, *_) in zip(before, group, strict=True)
                ]
            else:
                each = np.stack([turns[m][1] for m, *_ in group])
                after = _rk4_members(stepper, np.stack(before), each, hermitian)
            for members, state in zip(group, after, strict=True):
                for m in members:
                    rho[m] = state


def _grouped(items: Sequence[Any], keys: Sequence[Any]) -> list[list[Any]]:
    """*items* of equal *keys* together, in the order they come."""
    found: dict[Any, list[Any]] = {}
    for item, key in zip(items, keys, strict=True):
        found.setdefault(key, []).append(item)
    return list(found.values())


def _segments(flat: Any, same: Any) -> tuple[tuple[int, int, bool], ...]:
    """The stretches ``_Stepper.play`` steps a range in, from its steps'
    *flat* and *same* (as ``play`` finds them): (first, past the last,
    whether its coefficients are constant)."""
    count = len(flat)
    starts = flat.nonzero()[0].tolist()
    if not starts:
        return ((0, count, False),)
    # Only the flat steps can start a constant stretch: the others are
    # passed over in one move, not one Python step at a time.
    following = same.tolist()
    found = []
    j = 0
    pending = 0
    for start in starts:
        if start < j:
            continue
        k = start + 1
        while k < count and following[k]:
            k += 1
        if k - start >= 2:
            if pending < start:
                found.append((pending, start, False))
            found.append((start, k, True))
            pending = k
        j = k
    if pending < count:
        found.append((pending, count, False))
    return tuple(found)


def _play_members(stepper: _Stepper, rho: Any, values: Any, hermitian: bool) -> Any:
    """``_Stepper.play`` of each member of *rho* (members x dim x dim) over
    one range of steps, its coefficients *values* (members x terms x steps
    x 3): its stretches of constant coefficients by its exact propagator,
    and the others by RK4 for every member whose stretches are the same at
    once (``_rk4_members``, told whether the members started *hermitian*)."""
    flat = np.all(values[:, :, :, 0] == values[:, :, :, 1], axis=1) & np.all(
        values[:, :, :, 1] == values[:, :, :, 2], axis=1
    )
    same = np.zeros(flat.shape, dtype=bool)
    same[:, 1:] = (
        flat[:, 1:] & flat[:, :-1] & np.all(values[:, :, 1:, 0] == values[:, :, :-1, 0], axis=1)
    )
    by_segments: dict[tuple[tuple[int, int, bool], ...], list[int]] = {}
    for m in range(len(rho)):
        by_segments.setdefault(_segments(flat[m], same[m]), []).append(m)
    out = np.array(rho)
    done = stepper.done
    for segments, members in by_segments.items():
        part = out[members]
        for j, k, constant in segments:
            if constant:
                for i, m in enumerate(members):
                    stepper.done = done
                    part[i] = stepper.constant(
                        part[i], k - j, np.ascontiguousarray(values[m, :, j, 0])
                    )
            else:
                part = _rk4_members(stepper, part, values[members][:, :, j:k, :], hermitian)
        out[members] = part
    return out


def _rk4_members(stepper: _Stepper, rho: Any, values: Any, hermitian: bool) -> Any:
    """RK4 steps of each member of *rho* (members x dim x dim) under its own
    coefficients *values* (members x terms x steps x 3), every member one
    step at a time.

    A member's Lindbladian at a time is the static part plus each drive
    term's part times the member's coefficient. On a register small enough
    for kept maps, each stage applies the static part and every term's
    superoperator (those ``_propagate.rk4_map`` builds its maps from) to
    all members' flattened states at once, and adds the term's parts with
    each member's coefficients. Otherwise each stage forms each member's
    Hamiltonian and applies its Lindbladian to the member's matrix, as
    ``_Stepper._rk4`` does, all members at once; where the members started
    *hermitian*, a r + r a^+ is taken as (a r) + (a r)^+."""
    count, terms, n = values.shape[0], values.shape[1], values.shape[2]
    h = stepper.h
    dim = stepper.dim
    start = rho
    with np.errstate(over="ignore", invalid="ignore"):
        if dim <= _propagate.MAX_MAPPED_DIM:
            # Each member's coefficients at the start, middle and end of each
            # step, the static part's (1) first: samples x members x (1 + terms).
            weights = np.ones((n * 3, count, 1 + terms))
            weights[:, :, 1:] = values.transpose(2, 3, 0, 1).reshape(n * 3, count, terms)
            weights = weights[:, :, None, :]
            if stepper._dissipator is None:
                stepper._dissipator = _propagate.dissipator(stepper.jumps, dim, stepper.key[3])
            if stepper._terms is None:
                stepper._terms = _propagate.commutators(stepper.operators)
            size = dim * dim
            static = _propagate.liouvillian(stepper.static, stepper._dissipator)
            # Every part's superoperator, transposed and side by side: a
            # state's row times it is every part applied to the state.
            parts = np.ascontiguousarray(
                np.concatenate([static[None], stepper._terms]).transpose(2, 0, 1)
            ).reshape(size, (1 + terms) * size)

            def apply(v: Any, w: Any) -> Any:
                applied = (v @ parts).reshape(count, 1 + terms, size)
                return (w @ applied)[:, 0, :]

            v = rho.reshape(count, size)
            for i in range(0, 3 * n, 3):
                k1 = apply(v, weights[i])
                k2 = apply(v + (0.5 * h) * k1, weights[i + 1])
                k3 = apply(v + (0.5 * h) * k2, weights[i + 1])
                k4 = apply(v + h * k3, weights[i + 2])
                v = v + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            rho = v.reshape(count, dim, dim)
        else:
            # As _Stepper._rk4 does, on every member at once: each member's
            # Hamiltonian at a sample, its summed terms, then one
            # commutator of it per member, not one per term.
            operators, static = stepper.operators, stepper.static
            jumps = len(stepper.jumps)
            half_decay = 0.5 * stepper.decay if jumps else None
            if jumps:
                # The jumps side by side: r c^+ for every jump and member is
                # one product, and the sum of c (r c^+) over the jumps one
                # product per member.
                lefts = np.concatenate(stepper.jumps, axis=1)
                rights = np.concatenate([c.conj().T for c in stepper.jumps], axis=1)
            # Each step's coefficients: steps x 3 x members x terms.
            coefficients = values.transpose(2, 3, 0, 1)

            def side(w: Any) -> Any:
                # a = -iH - decay/2 of each member's Hamiltonian H.
                a = np.tensordot(w, operators, axes=1)
                a += static
                a *= -1j
                if half_decay is not None:
                    a -= half_decay
                return a

            def lindblad(r: Any, a: Any) -> Any:
                # a r + r a^+, as (a r) + (a r)^+ where the members are
                # Hermitian, and the jumps' sum.
                out = a @ r
                if hermitian:
                    out += out.conj().transpose(0, 2, 1)
                else:
                    out += r @ a.conj().transpose(0, 2, 1)
                if jumps:
                    applied = (r.reshape(count * dim, dim) @ rights).reshape(count, dim, jumps, dim)
                    out += lefts @ applied.transpose(0, 2, 1, 3).reshape(count, jumps * dim, dim)
                return out

            for step in coefficients:
                a0, a1, a2 = side(step[0]), side(step[1]), side(step[2])
                k1 = lindblad(rho, a0)
                k2 = lindblad(rho + 0.5 * h * k1, a1)
                k3 = lindblad(rho + 0.5 * h * k2, a1)
                k4 = lindblad(rho + h * k3, a2)
                rho = rho + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    if not _bounded(rho, start):
        raise _DivergedError(h)
    return rho


def _kernel_numbered(
    module: Any, seen: dict[tuple[int, tuple[int, ...]], Measurement]
) -> dict[tuple[int, tuple[int, ...]], Measurement]:
    """*seen*, by the module's readout index and loop iteration, each
    measurement given the number and iteration the kernel gave its readout:
    peeling and unrolling a loop copy its readouts, and every schedule
    reports them as the kernel made them."""
    keys = list(seen)
    numbered = module.readout_keys([[index, *iteration] for index, iteration in keys])
    return {
        key: replace(seen[key], readout=number, iteration=tuple(iteration))
        for key, (number, iteration) in zip(keys, numbered, strict=True)
    }


def _columns(
    seen: dict[tuple[int, tuple[int, ...]], Measurement],
) -> tuple[list[Measurement], dict[tuple[int, tuple[int, ...]], int]]:
    """The measurements of *seen* in the order they end, and the column of
    each path key (readout index and iteration in the module) among them.

    Copies of one execution of a kernel's readout (an op that reads a
    measurement runs in both arms of an if on it) share one column: a shot
    runs one of them, and the column holds its level. The measurement
    listed is the copy that ends first."""
    keys = sorted(seen, key=lambda k: (seen[k].end_ns, seen[k].readout, seen[k].iteration))
    measurements: list[Measurement] = []
    of: dict[tuple[int, tuple[int, ...]], int] = {}
    column = {}
    for key in keys:
        m = seen[key]
        column[key] = of.setdefault((m.readout, m.iteration), len(measurements))
        if column[key] == len(measurements):
            measurements.append(m)
    return measurements, column


def _measurement_tree(
    module: Any,
    engine: _Backend,
    dims: tuple[int, ...],
    mode: Mapping[int, int],
    state: Any,
    window: tuple[float, float],
    shots: int,
    rng: np.random.Generator,
    sampled: bool,
    leaves: list[tuple[Any, list[tuple[tuple[int, tuple[int, ...]], int, Any, list[int]]], int]],
    seen: dict[tuple[int, tuple[int, ...]], Measurement],
) -> None:
    """Walk the outcome paths of a program without classical calls from
    *state* over *window*, appending each path's end (state, outcomes, shots)
    to *leaves* in depth-first order and each measurement to *seen*. An
    outcome is (measurement, level, the measured qudit's level populations
    at the measurement's end, for IQ points (``result.iq``), and the path
    entry the module reads, ``[index, *iteration, level]``).

    Shots are drawn at each measurement in that order, as each path is
    reached. Paths that reach the same window together evolve together
    (``_Backend.evolve_together``): siblings, and without *sampled* every
    path of a depth."""
    t_start, t_end = window

    # A path is [outcomes, state, time, shots]; one that measures gets its
    # measurement, outcome weights and followed outcomes appended.
    def advance(paths: list[list[Any]]) -> list[Any]:
        """Evolve *paths* to their next measurements and measure them; paths
        over the same window evolve together. Returns each one's
        projections, or None where it ends."""
        found = []
        windows: dict[tuple[float, float], list[int]] = {}
        for i, path in enumerate(paths):
            entries = [outcome[3] for outcome in path[0]]
            next_one = module.next_measurement(entries)
            boundary = t_end if next_one is None or next_one[4] > t_end else next_one[4]
            found.append(next_one)
            if boundary > path[2]:
                windows.setdefault((path[2], boundary), []).append(i)
                path.append(entries)
        for (t, boundary), members in windows.items():
            evolved = engine.evolve_together(
                [paths[i][1] for i in members], [paths[i].pop() for i in members], t, boundary
            )
            for i, state in zip(members, evolved, strict=True):
                paths[i][1] = state
        projections: list[Any] = []
        for path, next_one in zip(paths, found, strict=True):
            if next_one is None or next_one[4] > t_end:
                projections.append(None)
                continue
            index, iteration, qudit, start, end = next_one
            path.append(Measurement(index, tuple(iteration), qudit, start, end))
            state = path[1]
            path[1] = None
            projected = [
                engine.project(state, dims, mode[qudit], k) for k in range(dims[mode[qudit]])
            ]
            # Exact propagation leaves an empty level at a trace of +-1e-17.
            projections.append((projected, np.maximum([engine.weight(s) for s in projected], 0.0)))
        return projections

    def outcome_counts(count: int, weights: npt.NDArray[np.float64]) -> Any:
        total = weights.sum()
        return (
            rng.multinomial(count, weights / total)
            if count and total > 0
            else np.zeros(len(weights), dtype=np.int64)
        )

    def follow(paths: list[list[Any]]) -> None:
        """Walk the paths shots take from *paths*, each to its end."""
        # The paths still to walk are on a stack, the next one last: a path
        # is as deep as it has measurements, past any recursion limit.
        pending = list(zip(paths, advance(paths), strict=True))[::-1]
        while pending:
            path, projection = pending.pop()
            if projection is None:
                leaves.append((path[1], path[0], path[3]))
                continue
            measurement = path[4]
            key = (measurement.readout, measurement.iteration)
            seen[key] = measurement
            projected, weights = projection
            counts = outcome_counts(path[3], weights)
            # A path of many measurements is improbable as a whole; each
            # followed outcome is kept at unit weight instead. A measurement
            # that ends before t_start projects the initial state; evolution
            # still starts at t_start.
            t = max(measurement.end_ns, path[2])
            total = weights.sum()
            entry = [measurement.readout, *measurement.iteration]
            children = [
                [[*path[0], (key, k, weights, [*entry, k])], branch / w, t, int(counts[k])]
                for k, (branch, w) in enumerate(zip(projected, weights, strict=False))
                if counts[k] and w > _NEGLIGIBLE * total
            ]
            pending.extend(list(zip(children, advance(children), strict=True))[::-1])

    def draw(root: list[Any]) -> None:
        """Give the shots of *root* to its outcomes, as followed in order."""
        pending = [root]
        while pending:
            path = pending.pop()
            if len(path) == 4:
                leaves.append((path[1], path[0], path[3]))
                continue
            measurement, weights, children = path[4:]
            seen[(measurement.readout, measurement.iteration)] = measurement
            counts = outcome_counts(path[3], weights)
            for k, child in children:
                child[3] = int(counts[k])
            pending.extend(child for _, child in reversed(children))

    norm = engine.weight(state)
    root: list[Any] = [[], state, t_start, shots]
    if sampled:
        follow([root])
    else:
        # Every outcome above the floor is followed whatever the shots draw,
        # so the tree is grown a measurement deep at a time, every path at
        # that depth evolving at once, and the shots drawn after.
        frontier = [root]
        while frontier:
            deeper: list[list[Any]] = []
            for path, projection in zip(frontier, advance(frontier), strict=True):
                if projection is None:
                    continue
                projected, weights = projection
                t = max(path[4].end_ns, path[2])
                key = (path[4].readout, path[4].iteration)
                entry = [path[4].readout, *path[4].iteration]
                children = [
                    (k, [[*path[0], (key, k, weights, [*entry, k])], branch, t, 0])
                    for k, (branch, w) in enumerate(zip(projected, weights, strict=False))
                    if w > _NEGLIGIBLE * norm
                ]
                path += [weights, children]
                deeper.extend(child for _, child in children)
            frontier = deeper
        draw(root)


def _simulate_tree(
    module: Any,
    engine: _Backend,
    dims: tuple[int, ...],
    state: Any,
    t_start: float,
    t_end: float | None,
    shots_count: int | None,
    rng: np.random.Generator,
    functions: tuple[Any, ...],
    handlers: Mapping[str, Callable[..., Any]] | None,
    compiled: Any,
    target: Any,
    readout: str | Mapping[int, Any],
    latency_branching: bool,
    clock_ghz: float,
    mode: Mapping[int, int],
    sampled: bool = False,
    seed: Any = None,
    iq: bool = False,
) -> SimulationResult:
    """Simulate a program with classical calls or a readout model.

    Without *t_end* each path runs to the end of its own schedule, which
    variable waits make path-dependent."""
    from .._programs import _schedule_args
    from ..classical import _handlers_for
    from ._calls import IQModel, ReadoutModel, simulate_tree, takes_iq

    chosen = _handlers_for(functions, handlers)
    model = (
        None
        if readout == "ideal"
        else ReadoutModel(
            target,
            compiled.qudits,
            dims,
            matrices=readout if isinstance(readout, Mapping) else None,
        )
    )
    leaves, seen_raw = simulate_tree(
        module,
        engine,
        dims,
        state,
        t_start,
        t_end,
        shots_count,
        rng,
        functions,
        chosen,
        _schedule_args(compiled.options, compiled.clocks),
        model,
        latency_branching,
        clock_ghz,
        mode,
        (
            IQModel(target, compiled.qudits, decay=readout == "model_with_decay")
            if any(takes_iq(f) for f in functions)
            else None
        ),
        sampled,
        iq,
    )
    seen = {key: Measurement(*value) for key, value in seen_raw.items()}
    if t_end is None:
        t_end = max((leaf.end for leaf in leaves), default=t_start)
    measurements, column = _columns(seen)
    dim = math.prod(dims)
    rho = np.zeros((dim, dim), dtype=np.complex128)
    branches = []
    rows = []
    # With a readout model, each leaf's true levels beside its reported ones,
    # and its shots.
    true_rows: list[list[int]] | None = None if model is None else []
    shots: list[int] = []
    for leaf in leaves:
        density = engine.density(leaf.state)
        if sampled:
            density = density * (leaf.count / (shots_count or 1) / float(density.trace().real))
        else:
            density = leaf.weight * density
        rho += density
        outcomes = [-1] * len(measurements)
        for key, k in leaf.path:
            outcomes[column[key]] = k
        branches.append(Branch(tuple(outcomes), float(density.trace().real), tuple(leaf.calls)))
        rows.extend([outcomes] * leaf.count)
        if true_rows is not None:
            true = [-1] * len(measurements)
            # Every measurement on the path has its true level in truth.
            for key, (k, _) in (leaf.truth or {}).items():
                true[column[key]] = k
            true_rows.append(true)
            shots.append(leaf.count)
    if shots_count is None:
        return SimulationResult(
            density_matrix=rho,
            dims=dims,
            qudits=compiled.qudits,
            measurements=measurements,
            branches=branches,
            times_ns=(t_start, t_end),
            _states=[leaf.state for leaf in leaves],
        )
    width = len(measurements)
    records = np.array(rows, dtype=np.int64).reshape(len(rows), width)
    if true_rows is None:
        rng.shuffle(records)
        true_records = records
    else:
        # One order for both, the one shuffle() would give the records
        # alone, so that the rows stay paired and every seed's records are
        # what they are without the true levels.
        order = rng.permutation(len(rows))
        records = records[order]
        trues = np.array(true_rows, dtype=np.int64).reshape(len(true_rows), width)
        true_records = np.repeat(trues, shots, axis=0)[order]
    result = SimulationResult(
        density_matrix=rho,
        dims=dims,
        qudits=compiled.qudits,
        measurements=measurements,
        branches=branches,
        records=records,
        times_ns=(t_start, t_end),
        true_records=true_records,
        _states=[leaf.state for leaf in leaves],
    )
    if iq:
        vars(result)["_iq_source"] = _IQSource(
            (True, target, readout == "model_with_decay", seed, leaves, column, module),
            result.measurements,
            result.records,
            result.true_records,
        )
    return result


def _initial_state(
    state: npt.ArrayLike | _SharedStart | None,
    dim: int,
    eigh: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.complex128]]] | None = None,
) -> npt.NDArray[np.complex128]:
    """The state a simulation of *dim* levels starts from (``_checked_state``,
    which appends to *eigh* the decomposition it makes); a ``_Batch`` of
    states is refused with ``_UnbatchedError``."""
    if isinstance(state, _Batch):
        raise _UnbatchedError
    return _checked_state(state, dim, eigh=eigh)


def _thermal_state(
    target: Any,
    qudits: tuple[int, ...],
    dims: tuple[int, ...],
    cold: npt.NDArray[np.complex128],
) -> npt.NDArray[np.complex128]:
    """The product of the thermal mixtures of *qudits* (*dims* levels each),
    or *cold* if none is hot."""
    populations = [float(target.qudits[q].thermal_population) for q in qudits]
    if not any(populations):
        return cold
    diagonal: npt.NDArray[Any] = np.ones(1)
    for i in reversed(range(len(dims))):
        p = populations[i]
        weights = (p / (1.0 - p)) ** np.arange(dims[i], dtype=float)
        diagonal = np.kron(diagonal, weights / weights.sum())
    return np.diag(diagonal).astype(np.complex128)


def _level_mask(dims: tuple[int, ...], qudit: int, level: int) -> npt.NDArray[np.bool_]:
    stride = math.prod(dims[:qudit])
    indices = np.arange(math.prod(dims))
    return np.asarray((indices // stride) % dims[qudit] == level)


def _interval_attributes(entries: list[list[int]], t0: float, t1: float, steps: int) -> str:
    dense = getattr(entries, "dense", None)
    if dense is not None:
        return (
            f"{{pulse.path_dense = array<i64: {dense[0]}, {dense[1]}, {dense[2]}>, "
            f"qop.t_start = {_f64(t0)}, qop.t_end = {_f64(t1)}, "
            f"qop.step_count = {steps} : i64}}"
        )
    path = ", ".join(f"array<i64: {', '.join(map(str, e))}>" for e in entries)
    return (
        f"{{pulse.path = [{path}], pulse.path_dense = array<i64: -1>, "
        f"qop.t_start = {_f64(t0)}, qop.t_end = {_f64(t1)}, "
        f"qop.step_count = {steps} : i64}}"
    )


def _bounded(state: Any, start: Any) -> bool:
    """Whether every entry of *state*, evolved from *start*, is finite and
    at most twice what evolution keeps it to: *start*'s trace bounds each
    entry of a density matrix, and its norm each of a vector."""
    if start.ndim == 3:
        return all(_bounded(s, s0) for s, s0 in zip(state, start, strict=True))
    if start.ndim == 1:
        bound = math.sqrt(float(np.vdot(start, start).real))
    else:
        bound = abs(complex(np.trace(start)))
    return bool(np.abs(state).max() <= 2.0 * bound)


def _full_operator(factors: list[Any], dims: tuple[int, ...]) -> npt.NDArray[np.complex128]:
    """The product of single-mode factors on the whole register."""
    on_mode: dict[int, npt.NDArray[np.complex128]] = {}
    for mode, d, data in factors:
        values = np.asarray(data, dtype=float)
        matrix = (values[0::2] + 1j * values[1::2]).reshape((d, d), order="F")
        on_mode[mode] = matrix @ on_mode[mode] if mode in on_mode else matrix
    full: npt.NDArray[np.complex128] = np.ones((1, 1), dtype=np.complex128)
    for mode in reversed(range(len(dims))):
        full = np.asarray(
            _propagate.kron(full, on_mode.get(mode, np.eye(dims[mode]))), dtype=np.complex128
        )
    return full


def _step_times(t0: float, h: float, lo: int, hi: int) -> npt.NDArray[np.float64]:
    """The start, middle and end of steps lo .. hi - 1, flattened.

    Callbacks are right-continuous on half-open intervals: like the
    cuDensityMat integrator, a step's end is sampled just inside the step so
    that a pulse ending there is not lost."""
    starts = t0 + h * np.arange(lo, hi)
    ends = np.maximum(
        starts,
        starts
        + h
        - np.maximum(h * 1e-9, 8 * np.finfo(float).eps * np.maximum(1.0, np.abs(starts + h))),
    )
    return np.stack([starts, starts + 0.5 * h, ends], axis=1).ravel()


def _step_range(support: tuple[float, float], t0: float, h: float, steps: int) -> tuple[int, int]:
    """The steps, of an interval from *t0* in steps of *h*, that a drive term
    with this support can be nonzero on."""
    start, end = support
    # As Python floats: a term that plays throughout ends at
    # sys.float_info.max, and dividing that by a NumPy float (a NumPy t_end
    # makes h one) overflows with a RuntimeWarning, where a Python float
    # gives inf silently.
    t0, h = float(t0), float(h)
    # Clamped as floats first: a term that plays throughout has a huge or
    # infinite duration.
    lo = int(math.floor(min(max((start - t0) / h - 1, 0.0), float(steps))))
    hi = int(math.ceil(min(max((end - t0) / h + 1, 0.0), float(steps))))
    return lo, hi


def _active_ranges(
    driven: list[tuple[int, Any, Any]], t0: float, h: float, steps: int
) -> list[tuple[int, int]]:
    """The ranges of steps, merged and in order, on which some drive term
    can be nonzero; every coefficient is zero on the other steps."""
    ranges = []
    for _, params, _ in driven:
        lo, hi = _step_range(_propagate.support(params), t0, h, steps)
        if hi > lo:
            ranges.append((lo, hi))
    ranges.sort()
    merged: list[tuple[int, int]] = []
    for lo, hi in ranges:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


# Past this many ranges of steps on which drive terms play, each range is
# stepped with its own terms alone (_Stepper.play_apart). Up to it, asking
# every term in every range costs no more than sorting the terms into
# their ranges does.
_APART_RANGES = 3

# A driven stretch of a register too large for kept maps builds the
# Hamiltonians of its steps (three per step) in parts; a part and the one
# built after it take at most about this many bytes.
_STRETCH_BYTES = 1 << 25
# The fewest fixed steps a stretch takes adaptive steps over: fewer gain
# nothing on the first adaptive step, which is the fixed step.
_ADAPTIVE_FROM = 4
# The steps of RK4 on the state whose Lindbladian sides (_Stepper._rk4) are
# formed at once.
_RK4_BLOCK = 256
# The fewest RK4 steps under one Hamiltonian without jumps taken in its
# eigenbasis (_Stepper._rk4_eigen): its eigendecomposition and four products
# cost about as much as 5 to 7 steps (64 to 512 levels, one core).
_EIGEN_FROM = 8

# The drive coefficients of the members of a sweep that step together take
# at most about this many bytes, and as many again while they are stacked.
_SWEEP_BYTES = 1 << 27

# The states of one batched GPU run take at most this many bytes.
_BATCH_BYTES = 1 << 28


class _StretchAccount:
    """RK4 steps the CPU stepper applied on this thread, for tests of a
    step chosen to an accuracy. ``step`` is that length when every stretch agreed, else NaN."""

    __slots__ = ("applied_steps", "estimates", "step")

    def __init__(self) -> None:
        self.applied_steps = 0
        self.estimates = 0
        self.step: float | None = None


_account_local = threading.local()


def _stretch_account() -> _StretchAccount:
    account = getattr(_account_local, "account", None)
    if account is None:
        account = _StretchAccount()
        _account_local.account = account
    return account


# Set by _reset_stretch_account: the stretches count their steps only once
# a test has asked for an account.
_COUNTING = [False]


def _reset_stretch_account() -> _StretchAccount:
    _COUNTING[0] = True
    account = _StretchAccount()
    _account_local.account = account
    return account


def _keep_map(key: Any, propagator: npt.NDArray[np.complex128], h: float) -> None:
    """Cache the RK4 map *propagator* of steps of *h*, unless it diverges.

    A map that evolves states has no entry above 1 (each is a matrix element
    of the image of a unit-trace-norm operator); one with a larger or
    non-finite entry amplifies what it maps. Checked once, as it is built:
    the cache keeps no map that diverges, and a hit is not checked again."""
    if not np.abs(propagator).max() <= 2.0:
        raise _DivergedError(h)
    _propagate.keep(key, propagator)


def _map_acceptable(propagator: npt.NDArray[np.complex128]) -> bool:
    """Whether *propagator* is finite and does not amplify what it maps
    (``_keep_map``), for a map of a longer step, which is not taken if not."""
    return bool(np.isfinite(propagator).all() and np.abs(propagator).max() <= 2.0)


class _Stepper:
    """Steps one interval's density matrix in order (see ``_propagate``):
    exactly where the Lindbladian is constant, else with RK4, reusing kept
    maps on small registers."""

    def __init__(
        self,
        dims: tuple[int, ...],
        static: npt.NDArray[np.complex128],
        driven: list[tuple[int, Any, Any]],
        jumps: list[npt.NDArray[np.complex128]],
        decay: npt.NDArray[np.complex128],
        h: float,
    ) -> None:
        self.dim = static.shape[0]
        self.static = static
        self.driven = driven
        # Terms with one operator (every pulse of a line's quadrature) add
        # into one coefficient: a train of n pulses costs n evaluations of
        # its own steps, not n over the whole train.
        rows: dict[bytes, int] = {}
        operators: list[npt.NDArray[np.complex128]] = []
        self.row_of: list[int] = []
        for _, _, op in driven:
            row = rows.setdefault(op.tobytes(), len(operators))
            if row == len(operators):
                operators.append(op)
            self.row_of.append(row)
        self.supports = [_propagate.support(params) for _, params, _ in driven]
        self.operators = (
            np.stack(operators)
            if operators
            else np.zeros((0, self.dim, self.dim), dtype=np.complex128)
        )
        self.jumps = jumps
        self.decay = decay
        self.h = h
        self.done = 0
        self.key = (
            dims,
            h,
            static.tobytes(),
            b"".join(c.tobytes() for c in jumps),
            self.operators.tobytes(),
        )
        self._dissipator: npt.NDArray[np.complex128] | None = None
        self._terms: npt.NDArray[np.complex128] | None = None
        # An exact propagator costs about (12 + log2 of its norm) products of
        # (dim^2)^2 matrices; an RK4 step about 4 (4 + 2 jumps) products of
        # dim^2 matrices and its Python overhead.
        self._rk4_cost = 4 * (4 + 2 * len(jumps)) * self.dim**3 + 5e4
        self._exact_base = float(self.dim) ** 6

    # Set where the default step adapts (``_adaptive``): the interval's
    # start and the clock cycle (ns). Steps a register too large for kept
    # maps would take with RK4 then take adaptive steps instead.
    t0 = 0.0
    cycle: float | None = None

    # Set once a stretch's adaptive steps cost more than fixed ones: the
    # interval's later stretches take fixed steps.
    dearer = False

    def _adapts(self, n: int) -> bool:
        return (
            self.cycle is not None
            and not self.dearer
            and n >= _ADAPTIVE_FROM
            and self.dim > _propagate.MAX_MAPPED_DIM
        )

    def _adaptive(self, rho: Any, static: Any, driven: list[Any], n: int) -> tuple[Any, int]:
        """Up to *n* steps from ``done`` in adaptive steps
        (``_adaptive.evolve``), while they cost less than fixed ones: the
        state and the fixed steps they cover (``done`` counts them); none
        where a term turns too fast for them to (``turns_too_fast``)."""
        from . import _adaptive

        assert self.cycle is not None
        start = self.t0 + self.done * self.h
        if _adaptive.turns_too_fast(driven, start, start + n * self.h, self.h):
            return rho, 0
        rho, reached = _adaptive.evolve(
            rho,
            static,
            driven,
            self.jumps,
            self.decay,
            start,
            start + n * self.h,
            self.h,
            self.cycle,
            self.h,
        )
        covered = min(n, round((reached - start) / self.h))
        self.done += covered
        if covered < n:
            self.dearer = True
        return rho, covered

    def _exact_pays(self, n: int, hamiltonian: npt.NDArray[np.complex128]) -> bool:
        if self.dim <= 8:
            return True
        norm = 2 * float(np.abs(hamiltonian).sum(axis=1).max()) + float(
            np.abs(self.decay).sum(axis=1).max()
        )
        squarings = max(0.0, math.log2(max(norm * n * self.h, 1.0)))
        return bool((12 + squarings) * self._exact_base < n * self._rk4_cost)

    def idle(self, rho: Any, n: int) -> Any:
        return self.constant(rho, n, np.zeros(len(self.operators))) if n > 0 else rho

    def constant(self, rho: Any, n: int, values: npt.NDArray[np.float64]) -> Any:
        """*n* steps with every drive coefficient at *values*."""
        hamiltonian = self.static + np.tensordot(values, self.operators, axes=1)
        if not self._exact_pays(n, hamiltonian) and self._adapts(n):
            rho, covered = self._adaptive(rho, hamiltonian, [], n)
            n -= covered
            if n == 0:
                return rho
        self.done += n
        if not self._exact_pays(n, hamiltonian):
            if (
                not self.jumps
                and n >= _EIGEN_FROM
                and np.array_equal(hamiltonian, hamiltonian.conj().T)
            ):
                return self._rk4_eigen(rho, hamiltonian, n)
            hs = np.broadcast_to(hamiltonian, (n * 3, self.dim, self.dim))
            return self._rk4(rho, (hs,))
        key = (self.key, "exact", values.tobytes(), n)
        propagator = _propagate.cached(key)
        if propagator is None:
            if self._dissipator is None:
                self._dissipator = _propagate.dissipator(self.jumps, self.dim, self.key[3])
            generator = _propagate.liouvillian(hamiltonian, self._dissipator)
            propagator = _propagate.expm(generator * (n * self.h))
            _propagate.keep(key, propagator)
        return _propagate.apply(propagator, rho)

    def play(self, rho: Any, t0: float, lo: int, hi: int) -> Any:
        """Steps lo .. hi - 1 (``done`` is lo), where drive terms play."""
        values = np.zeros((len(self.operators), hi - lo, 3))
        for (kind, params, _), row, support in zip(
            self.driven, self.row_of, self.supports, strict=False
        ):
            a, b = _step_range(support, t0, self.h, hi)
            a = max(a, lo)
            if b <= a:
                continue
            times = _step_times(t0, self.h, a, b).tolist()
            values[row, a - lo : b - lo, :] += np.asarray(
                evaluate_callback(kind, params, times), dtype=float
            ).reshape(b - a, 3)
        flat = np.all(values[:, :, 0] == values[:, :, 1], axis=0) & np.all(
            values[:, :, 1] == values[:, :, 2], axis=0
        )
        same = np.zeros(hi - lo, dtype=bool)
        same[1:] = flat[1:] & flat[:-1] & np.all(values[:, 1:, 0] == values[:, :-1, 0], axis=0)
        flags = flat.tolist()
        if True not in flags:
            # No step is flat: one stretch of RK4 steps.
            return self._stretch(rho, values)
        if hi - lo > 1 and False not in flags and False not in same[1:].tolist():
            # Every step flat at one value (a square pulse): one propagator.
            return self.constant(rho, hi - lo, np.ascontiguousarray(values[:, 0, 0]))
        for first, past, constant in _segments(flat, same):
            if constant:
                rho = self.constant(rho, past - first, np.ascontiguousarray(values[:, first, 0]))
            else:
                rho = self._stretch(rho, values[:, first:past, :])
        return rho

    def ranges(self, t0: float, steps: int) -> list[tuple[int, int]]:
        """``_active_ranges`` of this stepper's drive terms over *steps*
        steps from *t0*, from the supports it keeps."""
        ranges = []
        for support in self.supports:
            lo, hi = _step_range(support, t0, self.h, steps)
            if hi > lo:
                ranges.append((lo, hi))
        ranges.sort()
        merged: list[tuple[int, int]] = []
        for lo, hi in ranges:
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        return merged

    def play_apart(self, rho: Any, t0: float, steps: int, ranges: list[tuple[int, int]]) -> Any:
        """All *steps* steps from *t0*: the idle stretches and each of
        *ranges* (``ranges(t0, steps)``) in turn, as ``idle`` and ``play``
        step them, but each range asking only its own terms.

        A term's steps lie in one range, the last that starts at or before
        them, and ``play`` adds nothing for a term outside the range it
        steps. So a copy of this stepper that holds a range's terms alone,
        in the order they have here, plays the range with the same
        coefficients, added in the same order: the result is the same to
        the last bit, and n terms in n ranges cost n evaluations where
        asking every term in every range costs n times n tests."""
        import copy
        from bisect import bisect_right

        starts = [lo for lo, _ in ranges]
        members: list[list[tuple[Any, int, tuple[float, float]]]] = [[] for _ in ranges]
        for term in zip(self.driven, self.row_of, self.supports, strict=True):
            lo, hi = _step_range(term[2], t0, self.h, steps)
            if hi > lo:
                members[bisect_right(starts, lo) - 1].append(term)
        part = copy.copy(self)
        for (lo, hi), terms in zip(ranges, members, strict=True):
            part.driven, part.row_of, part.supports = (
                list(column) for column in zip(*terms, strict=True)
            )
            rho = part.idle(rho, lo - part.done)
            rho = part.play(rho, t0, lo, hi)
        rho = part.idle(rho, steps - part.done)
        self.done = part.done
        return rho

    def _stretch(self, rho: Any, values: npt.NDArray[np.float64]) -> Any:
        """RK4 over steps whose coefficients (terms x steps x 3) vary."""
        n = values.shape[1]
        if self._adapts(n):
            rho, covered = self._adaptive(rho, self.static, self.driven, n)
            if covered == n:
                return rho
            values = values[:, covered:, :]
            n -= covered
        self.done += n
        if self.dim > _propagate.MAX_MAPPED_DIM:
            flat = values.reshape(len(self.operators), n * 3).T
            rows = 3 * max(1, _STRETCH_BYTES // (96 * self.dim * self.dim))
            return self._rk4(
                rho, (self._hamiltonians(flat[lo : lo + rows]) for lo in range(0, 3 * n, rows))
            )
        # A digest, not the coefficients: a long pulse train's run to
        # megabytes, and the cache keeps thousands of keys.
        digest = _blake2b(np.round(values, 12).tobytes(), digest_size=16).digest()
        key = (self.key, "rk4", digest)
        propagator = _propagate.cached(key)
        if propagator is None:
            if self._dissipator is None:
                self._dissipator = _propagate.dissipator(self.jumps, self.dim, self.key[3])
            if self._terms is None:
                self._terms = _propagate.commutators(self.operators)
            propagator = _propagate.rk4_map(
                _propagate.liouvillian(self.static, self._dissipator), self._terms, values, self.h
            )
            _keep_map(key, propagator, self.h)
        return _propagate.apply(propagator, rho)

    def _hamiltonians(self, coefficients: npt.NDArray[np.float64]) -> npt.NDArray[np.complex128]:
        """The Hamiltonian at each row of drive coefficients (rows x terms)."""
        hs: npt.NDArray[np.complex128] = np.tensordot(coefficients, self.operators, axes=1)
        hs += self.static
        return hs

    def _rk4_eigen(self, rho: Any, hamiltonian: npt.NDArray[np.complex128], n: int) -> Any:
        """*n* RK4 steps under one Hamiltonian H and no jumps, the steps
        ``_rk4`` takes, in the eigenbasis of H. There the Lindbladian
        multiplies r_ij by z_ij / h = -i (E_i - E_j), and so a step by
        P(z_ij), P(z) = 1 + z + z^2/2 + z^3/6 + z^4/24, the polynomial of
        RK4 on a constant linear equation: n steps multiply r_ij by
        P(z_ij)^n. The same map as stepping, with its truncation error, at
        the cost of one eigendecomposition and four products."""
        energies, vectors = np.linalg.eigh(hamiltonian)
        adjoint = vectors.conj().T
        z = -1j * self.h * (energies[:, None] - energies[None, :])
        with np.errstate(over="ignore", invalid="ignore"):
            factor = (1.0 + z * (1.0 + z / 2.0 * (1.0 + z / 3.0 * (1.0 + z / 4.0)))) ** n
            out = vectors @ ((adjoint @ rho @ vectors) * factor) @ adjoint
        if not _bounded(out, rho):
            raise _DivergedError(self.h)
        return out

    def _rk4(self, rho: Any, parts: Iterable[npt.NDArray[np.complex128]]) -> Any:
        """RK4 steps on *rho*, each under three Hamiltonians (its start,
        middle and end), from *parts* in order."""
        h = self.h
        # The Lindbladian of a Hamiltonian H on r is a r + r b + sum c r c^+,
        # a = -iH - decay/2 and b = iH - decay/2 (no decay without jumps):
        # a and b of a block of steps' Hamiltonians at once, and the jumps as
        # one stack, so that a step costs a few array operations, not a few
        # per jump (a step of a small register is mostly their overhead).
        jumps = np.stack(self.jumps) if self.jumps else None
        adjoints = jumps.conj().transpose(0, 2, 1) if jumps is not None else None
        half_decay = 0.5 * self.decay if jumps is not None else None

        # The Lindbladian chosen once, before the steps: without jumps; with
        # them on one state, as one stack; on a batch of states
        # (a process map), one jump at a time, so that no stack of a jump per
        # state is formed.
        if jumps is None or adjoints is None:

            def lindblad(r: Any, a: Any, b: Any) -> Any:
                out = a @ r
                out += r @ b
                return out

        elif rho.ndim == 2:
            stacked, stacked_adjoints = jumps, adjoints

            def lindblad(r: Any, a: Any, b: Any) -> Any:
                out = a @ r
                out += r @ b
                out += (stacked @ r @ stacked_adjoints).sum(axis=0)
                return out

        else:
            pairs = list(zip(jumps, adjoints, strict=True))

            def lindblad(r: Any, a: Any, b: Any) -> Any:
                out = a @ r
                out += r @ b
                for c, cd in pairs:
                    out += c @ r @ cd
                return out

        def sides(hs: Any) -> tuple[Any, Any]:
            if hs.ndim == 3 and hs.strides[0] == 0:
                # One Hamiltonian for every step (constant): its a and b once.
                a, b = sides(hs[0])
                return np.broadcast_to(a, hs.shape), np.broadcast_to(b, hs.shape)
            a, b = -1j * hs, 1j * hs
            if half_decay is not None:
                a -= half_decay
                b -= half_decay
            return a, b

        start = rho
        # A state that diverges raises _DivergedError below, not numpy's warnings.
        with np.errstate(over="ignore", invalid="ignore"):
            for hs in parts:
                count = len(hs) // 3
                # a and b a block of steps at a time: a part's Hamiltonians
                # may already take _STRETCH_BYTES.
                for lo in range(0, count, _RK4_BLOCK):
                    a, b = sides(hs[3 * lo : 3 * min(count, lo + _RK4_BLOCK)])
                    for i in range(0, len(a), 3):
                        k1 = lindblad(rho, a[i], b[i])
                        k2 = lindblad(rho + 0.5 * h * k1, a[i + 1], b[i + 1])
                        k3 = lindblad(rho + 0.5 * h * k2, a[i + 1], b[i + 1])
                        k4 = lindblad(rho + h * k3, a[i + 2], b[i + 2])
                        rho = rho + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if not _bounded(rho, start):
            raise _DivergedError(h)
        return rho


class _AdaptingStepper(_Stepper):
    """A ``_Stepper`` armed for ``simulate``'s ``accuracy``
    (``_arm_default_step``): a shaped stretch may take a longer step, a
    whole multiple of the schedule step and a whole fraction of a clock
    cycle, never longer than *h_max* nor the envelope's bound
    (``_envelope_cap``): the longest whose error on the state, estimated
    from two runs of the stretch (``_step_plan``, ``_chosen_multiple``), is
    within the stretch's share of the accuracy (*tolerance_per_ns* times
    its length). The maps are kept by the stretch's coefficients and step,
    not the state: a recurring stretch reuses them from any state, and only
    compares them on it. A register too large for a kept map is never
    armed: there is no map to compare or keep."""

    # The Lindbladian without drive, built once (_generators).
    _lindbladian: npt.NDArray[np.complex128] | None = None

    def __init__(
        self,
        dims: tuple[int, ...],
        static: npt.NDArray[np.complex128],
        driven: list[tuple[int, Any, Any]],
        jumps: list[npt.NDArray[np.complex128]],
        decay: npt.NDArray[np.complex128],
        h: float,
        *,
        h_max: float,
        cycle_ns: float,
        tolerance_per_ns: float,
    ) -> None:
        super().__init__(dims, static, driven, jumps, decay, h)
        self.h_max = h_max
        self.cycle_ns = cycle_ns
        self.tolerance_per_ns = tolerance_per_ns

    def _stretch(self, rho: Any, values: npt.NDArray[np.float64]) -> Any:
        n = values.shape[1]
        if self.dim > _propagate.MAX_MAPPED_DIM or self._adapts(n):
            return super()._stretch(rho, values)
        self.done += n
        digest = _blake2b(np.round(values, 12).tobytes(), digest_size=16).digest()
        return self._adapted(rho, values, n, (self.key, "rk4", digest))

    def _adapted(
        self, rho: Any, values: npt.NDArray[np.float64], n: int, key: tuple[Any, ...]
    ) -> Any:
        """``_stretch`` of an armed stepper: the stretch of *values*, kept
        under *key*, at the multiple of the schedule step ``_chosen`` takes."""
        allowed = None
        if n * self.dim**6 >= _WORTH_ESTIMATING:
            allowed = _step_plan(self.h, self.h_max, self.cycle_ns, n)
        multiple = 1
        propagator = None
        if allowed is not None and rho.ndim == 2:
            state = np.ascontiguousarray(rho, dtype=np.complex128)
            # The choice depends on the stretch, the state and the bounds
            # alone: kept by them, a repeated run makes it once.
            choice_key = (key, state.tobytes(), self.h_max, self.cycle_ns, self.tolerance_per_ns)
            found = _propagate.choice(choice_key)
            if found is None:
                multiple = self._chosen(key, values, n, state.reshape(-1), allowed)
            else:
                multiple = found
            if multiple != 1:
                propagator = self._map(key, values, multiple)
                if propagator is None:
                    multiple = 1
            if found is None:
                _propagate.keep_choice(choice_key, multiple)
        if propagator is None:
            propagator = self._map(key, values, 1)
        assert propagator is not None
        self._note(multiple * self.h, n // multiple)
        return _propagate.apply(propagator, rho)

    def _chosen(
        self,
        key: tuple[Any, ...],
        values: npt.NDArray[np.float64],
        n: int,
        state: npt.NDArray[np.complex128],
        allowed: tuple[int, ...],
    ) -> int:
        """The multiple of the schedule step the stretch of *values* takes
        from *state*: the longest of *allowed* under the envelope's bound
        (``_envelope_cap``) whose estimated error is within the stretch's
        share of the accuracy (``_chosen_multiple``)."""
        pair = _pair(allowed, n)
        if pair is None:
            return 1
        coarse, fine = pair
        tolerance = self.tolerance_per_ns * n * self.h
        # Before any run: RK4's leading error at the coarse step, with each
        # coefficient at its largest, as if that held the whole stretch. Where even
        # _FORESEEN times less than that leaves no step whose map, with the
        # runs, would cost clearly less than the schedule step's
        # (_worth_estimating), none is run; a stretch it lets through is
        # judged by its runs.
        generator, terms = self._generators()
        size = generator.shape[0]
        largest = np.abs(values[:, :, 1]).max(axis=1)
        driven = (largest @ terms.reshape(len(terms), -1)).reshape(size, size)
        lindbladian = (coarse * self.h) * (generator + driven)
        turned = lindbladian @ (lindbladian @ state)
        turned = lindbladian @ (lindbladian @ (lindbladian @ turned))
        foreseen = float(np.abs(turned).max()) / 120.0 * (n // coarse)
        foreseen_multiple = _chosen_multiple(foreseen / _FORESEEN, coarse, fine, allowed, tolerance)
        if foreseen_multiple == 1 or not _worth_estimating(
            n, size, coarse, fine, foreseen_multiple
        ):
            return 1
        # Then the strongest part (_strongest_part): where it already
        # rejects every longer step, the whole is not run at them. The part
        # only rejects: it may miss what the rest holds.
        start, length = _strongest_part(values, n, coarse)
        if length:
            part = values[:, start : start + length, :]
            part_key = (*key, "part", start, length)
            maps = self._map(part_key, part, coarse, True), self._map(part_key, part, fine, True)
            if maps[0] is None or maps[1] is None:
                return 1
            difference = float(np.abs(maps[0] @ state - maps[1] @ state).max())
            if _chosen_multiple(difference * n / length, coarse, fine, allowed, tolerance) == 1:
                return 1
        # Only then the envelope's bound, which may leave shorter steps.
        cap = _envelope_cap(values, self.h)
        if allowed[0] > cap:
            allowed = tuple(m for m in allowed if m <= cap)
            pair = _pair(allowed, n)
            if pair is None:
                return 1
            coarse, fine = pair
        maps = self._map(key, values, coarse, True), self._map(key, values, fine, True)
        if maps[0] is None or maps[1] is None:
            return 1
        difference = float(np.abs(maps[0] @ state - maps[1] @ state).max())
        return _chosen_multiple(difference, coarse, fine, allowed, tolerance)

    def _map(
        self,
        key: tuple[Any, ...],
        values: npt.NDArray[np.float64],
        multiple: int,
        estimate: bool = False,
    ) -> npt.NDArray[np.complex128] | None:
        """The RK4 map of the stretch of *values* (at the schedule step) in
        steps of *multiple* schedule steps, kept under *key* and the step.
        The schedule step's map raises ``_DivergedError`` if it diverges; a
        longer step's is None, and that step is not taken. A map built to
        *estimate* with is kept apart (``_propagate.keep_estimate``), so it
        never pushes a map a simulation applies out of the cache; one that
        is then applied moves to the cache."""
        if multiple != 1:
            key = (*key, multiple)
        propagator = _propagate.cached(key)
        if propagator is not None:
            return propagator
        propagator = _propagate.cached_estimate(key, take=not estimate)
        if propagator is not None:
            if not estimate:
                _propagate.keep(key, propagator)
            return propagator
        generator, terms = self._generators()
        if multiple == 1:
            propagator = _propagate.rk4_map(generator, terms, values, self.h)
            _keep_map(key, propagator, self.h)
            return propagator
        if _COUNTING[0]:
            _stretch_account().estimates += 1
        with np.errstate(over="ignore", invalid="ignore"):
            propagator = _propagate.rk4_map(
                generator, terms, _coarsened(values, multiple), multiple * self.h
            )
        if not _map_acceptable(propagator):
            return None
        if estimate:
            _propagate.keep_estimate(key, propagator)
        else:
            _propagate.keep(key, propagator)
        return propagator

    def _generators(self) -> tuple[npt.NDArray[np.complex128], Any]:
        """The static Lindbladian and the superoperators the coefficients
        multiply, built once per stepper."""
        if self._dissipator is None:
            self._dissipator = _propagate.dissipator(self.jumps, self.dim, self.key[3])
        if self._terms is None:
            self._terms = _propagate.commutators(self.operators)
        if self._lindbladian is None:
            self._lindbladian = _propagate.liouvillian(self.static, self._dissipator)
        return self._lindbladian, self._terms

    def _note(self, step: float, taken: int) -> None:
        """Count *taken* RK4 steps of length *step* on this thread's account
        (once ``_reset_stretch_account`` has opened one)."""
        if not _COUNTING[0]:
            return
        account = _stretch_account()
        account.applied_steps += taken
        if account.step is None:
            account.step = step
        elif not math.isclose(account.step, step, rel_tol=1e-9, abs_tol=1e-15):
            account.step = math.nan


# Every backend steps with _Stepper unless _arm_default_step arms it.
_Backend._stepper = _Stepper


class _GpuBackend(_Backend):
    """Each interval is lowered and JIT-run by the cuDensityMat runtime."""

    batches = True

    def __init__(
        self,
        module: Any,
        dims: tuple[int, ...],
        dt_ns: float,
        base: str,
        lock: Any,
        integrator: str,
        compiler: Any = None,
    ) -> None:
        super().__init__(module, dims, dt_ns, base, lock)
        if compiler is None:
            from ._jit import JITCompiler

            compiler = JITCompiler()
        # The members of a sweep each have a backend, and share one compiler.
        self.compiler = compiler
        self.integrator = integrator
        # Collapse operators depend on the target alone. A program that
        # measures lowers only along a measurement path over a window, so ask
        # along the empty path over an empty window at 0 ns, which ends before
        # any measurement; every interval then sets its own path and window.
        with lock:
            module.set_attributes(self.base, _interval_attributes([], 0.0, 0.0, 1))
            _, _, collapse, *_ = module.operator_program()
        self.dissipative = bool(collapse)

    def prepare(self, state: npt.NDArray[np.complex128]) -> Any:
        if self.dissipative and state.ndim == 1:
            return self.density(state)
        return state

    def evolve(self, state: Any, entries: list[list[int]], t0: float, t1: float) -> Any:
        steps = self.steps(t0, t1)
        # An idle stretch long enough to pay for lowering and running the
        # rest in parts (_idle.GPU_IDLE_STEPS) is propagated on the host.
        if steps >= 1024:
            from ._idle import through_gpu

            results = through_gpu(self, [state], entries, t0, t1, steps)
            if results is not None:
                return results[0]
        mixed = state.ndim == 2
        attributes = _interval_attributes(entries, t0, t1, steps)
        attributes = attributes[:-1]
        if mixed and not self.dissipative:
            attributes += ", qop.mixed_state"
        with self.lock:
            self.module.set_attributes(self.base, attributes + "}")
            text = self.module.print()
        (result,) = self._execute(text, [state], mixed)
        if not _bounded(result, state):
            raise _DivergedError((t1 - t0) / steps)
        return result

    def evolve_together(
        self, states: list[Any], paths: list[list[list[int]]], t0: float, t1: float
    ) -> list[Any]:
        """Evolve each state along its path over the same window. States
        whose paths lower to the same operators there (sibling branches that
        no outcome between them changes) evolve as one batched run, member
        for member what each would give alone."""
        if len(states) == 1:
            return [self.evolve(states[0], paths[0], t0, t1)]
        steps = self.steps(t0, t1)
        programs = []
        with self.lock:
            for entries in paths:
                self.module.set_attributes(self.base, _interval_attributes(entries, t0, t1, steps))
                programs.append(self.module.operator_program())
        groups: list[list[int]] = []
        for i, program in enumerate(programs):
            for group in groups:
                first = group[0]
                if states[first].ndim == states[i].ndim and programs[first] == program:
                    group.append(i)
                    break
            else:
                groups.append([i])
        results: list[Any] = [None] * len(states)
        limit = max(1, _BATCH_BYTES // states[0].nbytes)
        for group in groups:
            for lo in range(0, len(group), limit):
                members = group[lo : lo + limit]
                if len(members) > 1 and steps >= 1024:
                    from ._idle import through_gpu

                    # As evolve: idle stretches on the host, member by
                    # member, and the rest of the interval as one batch.
                    split = through_gpu(
                        self, [states[i] for i in members], paths[members[0]], t0, t1, steps
                    )
                    if split is not None:
                        for i, result in zip(members, split, strict=True):
                            results[i] = result
                        continue
                if len(members) == 1:
                    results[members[0]] = self.evolve(states[members[0]], paths[members[0]], t0, t1)
                    continue
                mixed = states[members[0]].ndim == 2
                attributes = _interval_attributes(paths[members[0]], t0, t1, steps)[:-1]
                if mixed and not self.dissipative:
                    attributes += ", qop.mixed_state"
                with self.lock:
                    self.module.set_attributes(self.base, attributes + "}")
                    text = self.module.print()
                evolved = self._execute(text, [states[i] for i in members], mixed)
                for i, result in zip(members, evolved, strict=True):
                    if not _bounded(result, states[i]):
                        raise _DivergedError((t1 - t0) / steps)
                    results[i] = result
        return results

    def _execute(
        self,
        text: str,
        states: list[Any],
        mixed: bool,
        envelopes: npt.NDArray[np.float64] | None = None,
    ) -> list[Any]:
        """Run one interval, the module *text*, on the GPU from each of
        *states*, as one batch: every member under the envelopes of *text*,
        or each under its own of the table *envelopes*
        (``_member_envelopes``)."""
        jit_module = self.compiler.compile_pulse_mlir(text)
        # cuDensityMat stores a density matrix with the ket index fastest,
        # and a batch member after member.
        buffer = np.ascontiguousarray(
            np.concatenate([s.ravel(order="F") for s in states])
            if len(states) > 1
            else states[0].ravel(order="F")
            if mixed
            else states[0]
        )
        library = self.compiler._runtime.library
        if library.cudm_set_initial_state(buffer.ctypes.data, buffer.nbytes, len(states)) != 0:
            raise ExecutionError("could not set the cuDensityMat initial state")
        if envelopes is not None and (
            library.cudm_set_member_envelopes(envelopes.ctypes.data, envelopes.size, len(states))
            != 0
        ):
            # The next run on this thread takes none of this one's states.
            library.cudm_set_initial_state(None, 0, 1)
            raise ExecutionError("could not set the cuDensityMat member envelopes")
        results = self.compiler.load_and_run(
            jit_module, qudit_count=len(self.dims), state_dim=self.dim, count=len(states)
        )
        if mixed:
            return [r.to_numpy().ravel().reshape((self.dim, self.dim), order="F") for r in results]
        return [r.to_numpy().ravel() for r in results]


def _evolve_members_gpu(
    engines: list[_GpuBackend], states: list[Any], t0: float, t1: float
) -> list[Any]:
    """Each member's state of *states* evolved from *t0* to *t1* by its
    backend of *engines*, the GPU backend of its own program, over a window
    without measurements.

    Members whose programs lower to the same operators there, their drive
    envelopes aside, run as one batched run, bounded by ``_BATCH_BYTES``, in
    which each drives its own envelopes (``_member_envelopes``): the first
    one's module is compiled, and the runtime evaluates each member's
    envelopes in its place. Where the run would propagate idle stretches on
    the host (``_idle.through_gpu``), their stretches must be the same too.
    Any other member runs alone, as ``evolve`` runs it."""
    from ._idle import through_gpu

    first = engines[0]
    steps = first.steps(t0, t1)
    attributes = _interval_attributes([], t0, t1, steps)
    programs = []
    for engine in engines:
        with engine.lock:
            engine.module.set_attributes(engine.base, attributes)
            programs.append(engine.module.operator_program())
    groups: list[tuple[Any, list[int]]] = []
    for k, program in enumerate(programs):
        shape = (_operator_shape(program), states[k].ndim, engines[k].dissipative)
        for held, group in groups:
            try:
                same = bool(held == shape)
            except ValueError:
                same = False
            if same:
                group.append(k)
                break
        else:
            groups.append((shape, [k]))
    results: list[Any] = [None] * len(states)
    limit = max(1, _BATCH_BYTES // states[0].nbytes)
    for _, group in groups:
        for lo in range(0, len(group), limit):
            members = group[lo : lo + limit]
            envelopes = None
            if len(members) > 1:
                envelopes = _member_envelopes([programs[k] for k in members])
            if (
                envelopes is not None
                and steps >= 1024
                and len({_drive_spans(programs[k], t0, t1) for k in members}) > 1
            ):
                envelopes = None
            if envelopes is None:
                for k in members:
                    results[k] = engines[k].evolve(states[k], [], t0, t1)
                continue
            leader = engines[members[0]]
            batch = [states[k] for k in members]
            if steps >= 1024:
                split = through_gpu(leader, batch, [], t0, t1, steps, envelopes)
                if split is not None:
                    for k, result in zip(members, split, strict=True):
                        results[k] = result
                    continue
            mixed = batch[0].ndim == 2
            run = attributes[:-1]
            if mixed and not leader.dissipative:
                run += ", qop.mixed_state"
            with leader.lock:
                leader.module.set_attributes(leader.base, run + "}")
                text = leader.module.print()
            evolved = leader._execute(text, batch, mixed, envelopes)
            for k, result in zip(members, evolved, strict=True):
                if not _bounded(result, states[k]):
                    raise _DivergedError((t1 - t0) / steps)
                results[k] = result
    return results


def _operator_shape(program: Any) -> Any:
    """What of an operator program (``operator_program``) the module the GPU
    backend compiles from it depends on, but the parameters of its callback
    terms: its extents, its constant terms, and its callback terms'
    coefficients, kinds and operators, Hamiltonian and collapse."""
    extents, hamiltonian, collapse, *_ = program
    return (
        extents,
        [
            (re, im, kind, factors) if kind else (re, im, factors)
            for re, im, kind, _, factors in hamiltonian
        ],
        [(re, im, kind, factors) for re, im, kind, _, factors in collapse],
    )


def _member_envelopes(programs: list[Any]) -> npt.NDArray[np.float64] | None:
    """The table of the envelopes that the members of a batched GPU run drive
    (``cudm_set_member_envelopes``), of their operator programs *programs*
    (of one ``_operator_shape``): for each envelope that the first member's
    callback terms drive, its kind, then each member's parameters of it.
    The runtime names an envelope by the first member's kind and
    parameters, so None if another member drives two such terms apart."""
    terms = [[(kind, params) for _, _, kind, params, _ in (*p[1], *p[2]) if kind] for p in programs]
    listed: dict[tuple[float, ...], list[tuple[float, ...]]] = {}
    table = [0.0]
    for position, (kind, params) in enumerate(terms[0]):
        own = [tuple(member[position][1]) for member in terms]
        key = (kind, *params)
        held = listed.get(key)
        if held is not None:
            if held != own:
                return None
            continue
        listed[key] = own
        table.append(float(kind))
        for parameters in own:
            table.append(float(len(parameters)))
            table.extend(parameters)
    table[0] = float(len(listed))
    return np.array(table, dtype=np.float64)


def _drive_spans(program: Any, t0: float, t1: float) -> tuple[Any, ...]:
    """What ``_idle.through_gpu`` splits the window from *t0* to *t1* of an
    operator program by: the supports of the drives in it, and the terms
    that act throughout."""
    from ._idle import plays_throughout

    found: list[Any] = []
    for _, _, kind, params, _ in program[1]:
        if kind:
            start, end = _propagate.support(params)
            if end > t0 and start < t1:
                found.append((kind, *params) if plays_throughout(kind, params) else (start, end))
    return tuple(found)
