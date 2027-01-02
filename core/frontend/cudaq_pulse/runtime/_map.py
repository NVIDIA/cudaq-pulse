# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The map of a kernel: what one run does to any state, seen from the
program's tones.

``SimulationResult.gate_error``, ``leakage`` and ``pauli_error`` read the
map of the program a result simulated: ``result_map`` simulates the
program from a basis of states and their pairwise superpositions of every
simulated level, with the options of that simulation, and returns the
linear map they make, a ``KernelMap``. ``simulate`` reports a state in each
simulated qudit's own reference, which turns at the qudit's frequency in
the simulated system; the map turns its output into the reference of the
program's tones instead: each qudit's drive tone at the end of the program,
its frequency and the phase changes the program made to it. So a qudit that
the simulated system moves away from its tone shows the phase it gathers
against that tone, which is what a gate's next pulse sees, and the maps of
kernels run one after the other compose to the map of the whole.

Its figures read the computational subspace (levels 0 and 1 of each
qudit): ``gate_error(ideal)``, ``leakage()`` and ``pauli_error(ideal)``.
"""

from __future__ import annotations

import itertools
import math
import numbers
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from .._errors import (
    InvalidTypeError,
    InvalidValueError,
    PulseError,
    UnsupportedError,
    _count,
    _hide,
    _short_traceback,
)
from ._state import _checked_state

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from .._units import Time
    from ..compiler import ScheduledKernel

__all__: list[str] = []

# The states a map evolves together, and what one step of the stepper
# forms from them, take at most this many bytes: about what a core's cache
# holds, past which a batch's array operations wait on memory (81 levels in
# batches of 26 took 1.35 times as long as one at a time). What a step forms
# is an estimate, _COPIES stacks: the state and the step's start, RK4's four
# slopes, the argument of the next slope and the sum, and the Lindbladian's
# products, with a margin. Left out: an exact propagator of a constant
# stretch ((dim**2)**2 numbers, 1 MB at 16 levels) and a kept map, which the
# stepper forms and keeps once whether the states run in batches or one at
# a time.
_MAP_BATCH_BYTES = 1 << 21
_COPIES = 14

# The most bytes the stacks of a batch's paths of outcomes hold at once
# while it runs through its measurements (``_through_measurements``): a
# program whose paths do not join past it, such as one whose reads the walk
# cannot name or whose arms change a tone, runs its states one at a time.
_MAP_PATHS_BYTES = 4 * _MAP_BATCH_BYTES

# Batches are formed for registers of at most this many levels in all. A
# map's time against its states one at a time, on one runner: 0.28 (4
# levels), 0.08 (8), 0.23 (9), 0.63 to 0.78 (16); past 16 the gain is a few
# percent or none (0.94 at 25, 1.00 at 36), and 27 levels took 0.93 on one
# runner and 1.20 on another.
_MAP_BATCH_UP_TO = 16

_PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def _rx(theta: float) -> npt.NDArray[np.complex128]:
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def _ry(theta: float) -> npt.NDArray[np.complex128]:
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


# The gates of pulse.gates whose ideal is known, by their name.
_GATES: dict[str, Callable[[], npt.NDArray[np.complex128]]] = {
    "x": lambda: _PAULI["X"],
    "x90": lambda: _rx(math.pi / 2),
    "y": lambda: _PAULI["Y"],
    "y90": lambda: _ry(math.pi / 2),
    "z": lambda: _PAULI["Z"],
    "s": lambda: np.diag([1, 1j]).astype(complex),
    "t": lambda: np.diag([1, np.exp(1j * math.pi / 4)]).astype(complex),
    "cz": lambda: np.diag([1, 1, 1, -1]).astype(complex),
}


class KernelMap:
    """What one run of a program does to any state of its qudits, seen from
    the program's tones (``result_map`` makes one).

    ``qudits`` are the program's qudits, the first the least significant
    digit of a state, as in ``SimulationResult.density_matrix``, and
    ``levels`` the levels each is simulated with. ``superoperator`` is the
    map as a matrix on states flattened row by row
    (``state.reshape(-1)``), over every simulated level. A map is called on
    a state (a vector or a density matrix) to give the state after the run,
    and ``second @ first`` is the map of *first* then *second*.

    ``gate_error(ideal)``, ``leakage()`` and ``pauli_error(ideal)`` read the
    computational subspace, levels 0 and 1 of each qudit; *ideal* is a
    unitary on it or a gate of ``pulse.gates`` (``X``, ``X90``, ``Y``,
    ``Y90``, ``Z``, ``S``, ``T`` on one qudit, ``CZ`` on two).

    Example (``result._process_map()`` is the map a result's process
    readers read)::

        x_map = pulse.simulate(x_gate, system.qudits[0])._process_map()
        x_map.qudits, x_map.levels  # ((0,), (3,))
        x_map([1, 0, 0])  # the 3 x 3 density matrix after one X from level 0
        twice = x_map @ x_map  # the map of two X gates in a row
        twice.gate_error(np.eye(2))  # its error against the identity
    """

    __slots__ = ("_superoperator", "levels", "qudits")

    qudits: tuple[int, ...]
    levels: tuple[int, ...]

    def __init__(
        self,
        superoperator: npt.ArrayLike,
        qudits: Sequence[int],
        levels: Sequence[int],
    ) -> None:
        dim = math.prod(levels)
        matrix = np.array(superoperator, dtype=complex)
        if matrix.shape != (dim * dim, dim * dim):
            raise InvalidValueError(
                f"a KernelMap of {len(levels)} qudits of {tuple(levels)} levels is a "
                f"{dim * dim} x {dim * dim} matrix, got shape {matrix.shape}"
            )
        matrix.setflags(write=False)
        self._superoperator = matrix
        self.qudits = tuple(qudits)
        self.levels = tuple(levels)

    @property
    def superoperator(self) -> npt.NDArray[np.complex128]:
        """The map on states flattened row by row, over every simulated
        level; read-only."""
        return self._superoperator

    def __call__(self, state: npt.ArrayLike) -> npt.NDArray[np.complex128]:
        """The density matrix after the run, from *state* (a vector or a
        density matrix over every simulated level)."""
        dim = math.prod(self.levels)
        rho = _checked_state(state, dim, "the state the map acts on")
        if rho.ndim == 1:
            rho = np.outer(rho, rho.conj())
        after: npt.NDArray[np.complex128] = (self._superoperator @ rho.reshape(-1)).reshape(
            dim, dim
        )
        return after

    def __matmul__(self, first: KernelMap) -> KernelMap:
        if not isinstance(first, KernelMap):
            return NotImplemented
        if (first.qudits, first.levels) != (self.qudits, self.levels):
            raise InvalidValueError(
                "maps compose on the same qudits with the same levels: "
                f"{first.qudits} at {first.levels} then {self.qudits} at {self.levels}"
            )
        return KernelMap(self._superoperator @ first._superoperator, self.qudits, self.levels)

    def _computational(self) -> tuple[npt.NDArray[np.complex128], int]:
        """The map from and to the computational subspace, and its dimension."""
        n = len(self.levels)
        d = 2**n
        index = []
        for i in range(d):
            flat, stride = 0, 1
            for k, levels in enumerate(self.levels):
                flat += ((i >> k) & 1) * stride
                stride *= levels
            index.append(flat)
        dim = math.prod(self.levels)
        keep = [a * dim + b for a in index for b in index]
        return self._superoperator[np.ix_(keep, keep)], d

    def leakage(self) -> float:
        """The mean population that leaves the computational subspace in one
        run, from its maximally mixed state."""
        block, d = self._computational()
        kept = sum(block[i * d + i, k * d + k] for i in range(d) for k in range(d))
        return float(1.0 - kept.real / d)

    def _ideal(self, ideal: Any) -> npt.NDArray[np.complex128]:
        d = 2 ** len(self.levels)
        from ..gates import Gate

        if isinstance(ideal, Gate):
            if ideal.value not in _GATES:
                raise InvalidValueError(
                    f"{ideal!r} has no ideal unitary on the computational subspace; give the "
                    "unitary as a matrix"
                )
            matrix = _GATES[ideal.value]()
        else:
            try:
                values = np.asarray(ideal)
                # Converting directly to complex also accepts numeric strings and None.
                if values.dtype.kind not in "biufc" and (
                    values.dtype.kind != "O"
                    or not all(isinstance(v, (numbers.Number, np.bool_)) for v in values.flat)
                ):
                    raise InvalidTypeError(
                        "the ideal gate is a unitary matrix or a gate of pulse.gates, "
                        f"got {ideal!r}"
                    )
                matrix = np.asarray(values, dtype=complex)
            except InvalidTypeError:
                raise
            except (OverflowError, TypeError, ValueError):
                raise InvalidTypeError(
                    f"the ideal gate is a unitary matrix or a gate of pulse.gates, got {ideal!r}"
                ) from None
        if matrix.shape != (d, d):
            raise InvalidValueError(
                f"the map is on {_count(len(self.levels), 'qudit')}: its ideal gate is {d} x {d}, "
                f"got {ideal!r} of shape {matrix.shape}"
            )
        if not np.allclose(matrix.conj().T @ matrix, np.eye(d), atol=1e-9):
            raise InvalidValueError(f"the ideal gate is not unitary: {ideal!r}")
        return matrix

    def gate_error(self, ideal: Any) -> float:
        """1 - the average gate fidelity of the run against *ideal* on the
        computational subspace, leakage counted: ``F = (d F_pro + 1 - L) /
        (d + 1)``, ``F_pro`` the process fidelity and ``L`` the leakage."""
        block, d = self._computational()
        u = self._ideal(ideal)
        target = np.kron(u, u.conj())
        process = float(np.real(np.trace(target.conj().T @ block))) / d**2
        return float(1.0 - (d * process + 1.0 - self.leakage()) / (d + 1))

    def pauli_error(self, ideal: Any) -> dict[str, float]:
        """The probabilities of the Pauli errors that follow *ideal* in one
        run (the Pauli twirl of the run with the ideal undone, on the
        computational subspace), by label: ``"X"``, ``"Y"``, ``"Z"`` for one
        qudit, ``"IX"`` to ``"ZZ"`` for two, the first letter the program's
        first qudit. The labels come in the order ``cudaq.Pauli1`` and
        ``cudaq.Pauli2`` take their probabilities. With the identity's share
        they sum to ``1 - leakage()``."""
        block, d = self._computational()
        u = self._ideal(ideal)
        after = block @ np.kron(u, u.conj()).conj().T  # the error after the ideal gate
        n = len(self.levels)
        labels = ["".join(p) for p in itertools.product("IXYZ", repeat=n)]

        def operator(label: str) -> npt.NDArray[np.complex128]:
            # The first letter is the first qudit, the least significant digit.
            out = np.eye(1, dtype=complex)
            for letter in label:
                out = np.kron(_PAULI[letter], out)
            return out

        fidelity = {}
        for label in labels:
            p = operator(label)
            image = (after @ p.reshape(-1)).reshape(d, d)
            fidelity[label] = float(np.real(np.trace(p.conj().T @ image))) / d

        def commute(a: str, b: str) -> bool:
            clashes = sum(x != "I" and y != "I" and x != y for x, y in zip(a, b, strict=True))
            return clashes % 2 == 0

        return {
            a: sum((1 if commute(a, b) else -1) * fidelity[b] for b in labels) / d**2
            for a in labels[1:]
        }

    def __repr__(self) -> str:
        return f"<KernelMap of qudits {self.qudits} at levels {self.levels}>"


# The outcome paths a map walks to find the tones at the end; past this, a
# program whose tones a measurement can change is refused.
_PATHS = 1024

_RUN_TIME = (
    "the program sets the tone of qudit {}'s drive line to a value known only at run time, "
    "so its tone at the end is not known; gate_error, leakage and pauli_error read programs "
    "whose tones are known when they compile"
)
_BRANCH = (
    "the program changes the tone of qudit {}'s drive line on a branch of a measurement, so "
    "its tone at the end depends on the outcomes; gate_error, leakage and pauli_error read "
    "programs whose tones end one way"
)


def _outcome_paths(module: Any) -> list[list[list[int]]]:
    """Every path of outcomes through *module*'s measurements, as the walk
    takes them; refused past _PATHS."""
    done: list[list[list[int]]] = []
    waiting: list[list[list[int]]] = [[]]
    while waiting:
        entries = waiting.pop()
        found = module.next_measurement(entries)
        if found is None:
            done.append(entries)
            continue
        if len(done) + len(waiting) + 2 > _PATHS:
            raise UnsupportedError(
                f"the program has more than {_PATHS} paths of measurement outcomes, more than "
                "gate_error, leakage and pauli_error walk to check that its drive lines' tones "
                "end one way, and a tone change of one of those lines lies where an outcome decides"
            )
        index, iteration = found[0], found[1]
        waiting.extend(entries + [[index, *iteration, k]] for k in (1, 0))
    return done


def _end_tones(lowered: ScheduledKernel, duration_ns: float) -> dict[int, tuple[float, float]]:
    """Each qudit a drive line reaches (a broadcast line reaches every qudit
    it names), with that line's native frequency and the phase of the line's
    own tone at the end of *lowered*, past the phase a tone at the native
    frequency would have, read from the scheduled program on every path of
    outcomes: the last drive or change on that tone. Refused when that tone
    ends in a way known only at run time, or one way on one path of
    outcomes and another on another."""
    # Each drive line: the qudit the walk names it by, the qudits it reaches
    # and the frequency its tone starts at.
    lines: dict[int, tuple[int, tuple[int, ...], float]] = {}
    try:
        exported = lowered.export_to_controller()
    except UnsupportedError as refused:
        from .._coupling_limits import refused as coupled

        if not coupled(refused):
            raise
        lines = _drive_lines(lowered)
    else:
        for line in exported["lines"]:
            if line.get("role") == "drive":
                reached = tuple(line.get("qudits") or (line["qudit"],))
                lines[line["line"]] = (line["qudit"], reached, float(line["native_frequency_hz"]))
    by_root: dict[int, int] = {}
    for index, (root, _, _) in lines.items():
        by_root.setdefault(root, index)
    # The module of this call, its values bound. The walk of the scheduled
    # program follows each line's own tone through its drives and changes,
    # gives it no number from a change known only at run time on, and says
    # whether any change lies on a branch.
    module = lowered._concrete()
    ends: dict[int, float] | None = None
    with lowered._lock:
        walks = [module.drive_frames([], 0, True)[1]]
        if module.tones_on_branches():
            walks = [module.drive_frames(path, 0, True)[1] for path in _outcome_paths(module)]
        for finals in walks:
            last = {f[0]: f for f in reversed(finals) if f[1] == "drive"}
            phases: dict[int, float] = {}
            for index, (root, _reached, native) in lines.items():
                if by_root[root] != index:
                    continue
                _, _, frequency, phase, at_ns = last.get(root, (root, "drive", native, 0.0, 0.0))
                if not (math.isfinite(frequency) and math.isfinite(phase)):
                    raise UnsupportedError(_RUN_TIME.format(root))
                # Its phase at the end, from its last phase at the rate it is
                # off the native frequency.
                turned = 2 * math.pi * (frequency - native) * (duration_ns - at_ns) * 1e-9
                phases[index] = phase + turned
            if ends is None:
                ends = phases
                continue
            for index, phase in phases.items():
                if abs(math.remainder(ends[index] - phase, 2 * math.pi)) > 1e-9:
                    raise UnsupportedError(_BRANCH.format(lines[index][0]))
    assert ends is not None
    tones: dict[int, tuple[float, float]] = {}
    for index, phase in ends.items():
        _, reached, native = lines[index]
        for qudit in reached:
            tones.setdefault(qudit, (native, phase))
    return tones


def _drive_lines(lowered: ScheduledKernel) -> dict[int, tuple[int, tuple[int, ...], float]]:
    """The drive lines of *lowered*, a program that holds a coupling line,
    which is not exported, as the export gives them: by the number the
    export gives each drive and readout line, the qudit the line's row
    names, the qudits its output reaches and the frequency of its own tone.
    That frequency is the one the line states (a broadcast line's tone, a
    line of a transition of its own), found by the line's place among the
    qudit's lines as the export finds it, else the quantum system's drive
    frequency of the qudit. A coupling line's tone is no qudit's reference."""
    rows = [row for row in lowered.lines if row.role != "coupling"]
    drives = [row for row in rows if row.role == "drive"]
    if not drives:
        return {}
    _, table, _ = lowered.quantum_system._frequency_tables(
        max(q for row in drives for q in (*row.qudits, *(row.output_qudits or ()))) + 1
    )
    system = lowered.options.machine._system
    stated: list[float | None] = [None] * len(rows)
    if system is not None:
        from .._named_lines import _NamedModel

        if isinstance(system._machine, _NamedModel):
            from .._named_lines import table as named

            # As _named_lines._own_frequencies gives an export's lines theirs.
            module = lowered._concrete()
            with lowered._lock:
                acquired = [row for row in module.lines() if row[0] != "coupling"]
                found = module.line_frequencies()
                places = module.line_places()
            on = named(system).on
            for index, (role, qudits) in enumerate(acquired):
                place = places[index] if index < len(places) else 0
                specs = on.get((role, qudits[0])) if qudits else None
                spec = specs[place] if specs is not None and place < len(specs) else None
                if spec is not None and (
                    spec.broadcast or (role == "drive" and spec.transition is not None)
                ):
                    stated[index] = found[index] if index < len(found) else None
        else:
            from .._broadcast_lines import _lines

            broadcast = _lines(system)
            for index, row in enumerate(rows):
                line = broadcast.get(row.qudits[0])
                if row.role == "drive" and line is not None and len(row.output_qudits or ()) > 1:
                    stated[index] = line[3]
    found_lines: dict[int, tuple[int, tuple[int, ...], float]] = {}
    for index, row in enumerate(rows):
        if row.role != "drive":
            continue
        hz = stated[index]
        native = float(table[row.qudits[0]]) if hz is None else float(hz)
        found_lines[index] = (row.qudits[0], tuple(row.output_qudits or row.qudits), native)
    return found_lines


def _reference_turns(lowered: ScheduledKernel, simulated: Any, duration_ns: float) -> list[float]:
    """For each qudit of *lowered*, the angle its own reference in *simulated*
    has turned past the tone of the drive line that reaches it by the
    program's end, for level 1 (level k turns k times as far); 0 for a qudit
    no drive line reaches."""
    qudits = tuple(lowered.qudits)
    tones = _end_tones(lowered, duration_ns)
    seconds = duration_ns * 1e-9
    # Each simulated qudit's own reference turns at the frequency the
    # simulation gives it (runtime._attributes): its frequency, moved where
    # couplings to qudits left out of the simulation dress it.
    description = simulated._description
    own = {q: float(description.qudits[q]._frame_hz) for q in qudits}
    if description.couplings:
        from ..quantum_systems.base import layout_frequencies

        own.update(layout_frequencies(description, qudits))
    turns = []
    for q in qudits:
        if q not in tones:
            turns.append(0.0)
            continue
        native, tone = tones[q]
        turns.append(2 * math.pi * (own[q] - native) * seconds - tone)
    return turns


def result_map(result: Any) -> KernelMap:
    """The map of one run of the program *result* simulated, with the
    options it was simulated with (``simulate._ORIGIN_OPTIONS``)."""
    from .simulate import _ORIGIN_OPTIONS, _Origin

    origin = result._origin
    if origin.__class__ is not _Origin or not origin:
        raise UnsupportedError(
            "this result holds no program to read gate_error, leakage or pauli_error from: a "
            "post-selected, deep-copied or unpickled result keeps none (a map read before "
            "it was copied or pickled is kept); read them on the result simulate returned"
        )
    program, values, t_end, *options = origin
    if t_end is not None:
        raise UnsupportedError(
            "gate_error, leakage and pauli_error read one whole run of the program, and this "
            "result was simulated up to t_end; read them on a result simulated without t_end"
        )
    # The call again: its module without values bound to its values (the
    # same program, scheduled again where they set lengths), or the call.
    lowered = program if values is None else program.bind(values)
    return kernel_map(lowered, **dict(zip(_ORIGIN_OPTIONS, options, strict=True)))


def kernel_map(
    lowered: ScheduledKernel,
    *,
    levels: int | dict[int, int] | None = None,
    quantum_system: Any = None,
    backend: str = "cpu",
    dt_ns: float | Time | None = None,
    integrator: str = "rk4",
    dephasing: str = "t2_star",
    handlers: Any = None,
    readout: Any = "ideal",
    latency_branching: bool = False,
) -> KernelMap:
    """The map of one run of *lowered*, the module of one call, seen from
    its tones (see ``KernelMap``), with the options of ``simulate``.

    The map is built from ``simulate`` of the program from L**2 states, L
    the levels of its qudits multiplied together. On the CPU backend they
    run together, stacked, in one ``simulate``; a program that calls
    functions or takes expectations, a model simulated by trajectories, and
    the GPU backend run one ``simulate`` per state. A measurement inside
    the program is kept unread: the map is that of the run averaged over its
    outcomes. A measurement whose outcome nothing reads costs one more
    stretch of the run, not a branch. A measurement whose outcome a later
    branch or feedback reads is followed on each outcome until nothing reads
    it again, and the arms then join; so a loop of measured rounds, each
    resetting its qudit, costs a fixed number of stretches per round instead
    of doubling with each round. Where the arms cannot be shown to
    join (they are at different times, a later stretch lowers to different
    operators for them, or the outcome is read again), each path of outcomes
    is followed, and the cost doubles with each such round. Each qudit's
    output is seen from the tone of the drive line that reaches it as it is
    at the end of the program; a program whose tone does not end one way is
    refused with ``UnsupportedError`` before any simulation."""
    from .simulate import (
        _FIXED_STEPS,
        _Batch,
        _batch_refused,
        _UnbatchedError,
        simulate,
    )

    # An error leaves with the caller's own lines.
    try:
        options: dict[str, Any] = {
            "levels": levels,
            "quantum_system": quantum_system,
            "backend": backend,
            "dt_ns": dt_ns,
            "integrator": integrator,
            "dephasing": dephasing,
            "handlers": handlers,
            "readout": readout,
            "latency_branching": latency_branching,
        }

        def run(state: Any) -> Any:
            # Fixed steps for every state (``_FIXED_STEPS``).
            token = _FIXED_STEPS.set(True)
            try:
                return simulate(lowered, initial_state=state, **options)
            finally:
                _FIXED_STEPS.reset(token)

        simulated = _simulated_system(lowered, quantum_system)
        from ._attributes import _check_levels, _level_attributes

        if levels is not None and levels.__class__ is not int:
            levels = _check_levels(
                levels, simulated._description, (lowered.quantum_system, simulated)
            )
            options["levels"] = levels
        dims, _ = _level_attributes(simulated._description, tuple(lowered.qudits), levels)
        # The tones first: a program whose tones do not end one way is refused
        # before any simulation.
        turns = _reference_turns(lowered, simulated, float(lowered.duration))
        dim = math.prod(dims)
        basis = np.eye(dim, dtype=complex)
        # Each basis state, then for each pair i < j their sum and their sum
        # with j turned by i, normalized: dim**2 states, the k-th made when
        # it runs.
        pairs = [(i, j) for i in range(dim) for j in range(i + 1, dim)]

        def state(k: int) -> Any:
            if k < dim:
                return basis[k]
            i, j = pairs[(k - dim) // 2]
            turn = 1.0 if (k - dim) % 2 == 0 else 1j
            return (basis[i] + turn * basis[j]) / math.sqrt(2)

        # Each state's end goes into its column as it comes: a basis state's
        # is its column; a pair's sum waits for its turned sum, and the two
        # with the basis states' ends give the pair's two columns.
        columns = np.zeros((dim * dim, dim * dim), dtype=complex)
        waiting: list[npt.NDArray[np.complex128]] = []

        def put(k: int, rho: npt.NDArray[np.complex128]) -> None:
            if k < dim:
                columns[:, k * dim + k] = rho.reshape(-1)
                return
            if (k - dim) % 2 == 0:
                waiting.append(rho.copy())
                return
            i, j = pairs[(k - dim) // 2]
            ends_i = columns[:, i * dim + i].reshape(dim, dim)
            ends_j = columns[:, j * dim + j].reshape(dim, dim)
            off = waiting.pop() + 1j * rho - 0.5 * (1 + 1j) * (ends_i + ends_j)
            columns[:, i * dim + j] = off.reshape(-1)
            columns[:, j * dim + i] = off.conj().T.reshape(-1)

        # Where the program allows, one run of the stepper for each batch of
        # states, the batch and what a step forms from it at most
        # _MAP_BATCH_BYTES. A program that calls functions or takes
        # expectations, or on the GPU, is not tried, and runs its states one
        # at a time; so does a register of more than _MAP_BATCH_UP_TO levels.
        # A program that measures is batched; one whose paths of outcomes
        # the batch cannot join is refused once their stacks pass
        # _MAP_PATHS_BYTES, and runs one at a time.
        size = max(1, _MAP_BATCH_BYTES // (_COPIES * 16 * dim * dim))
        together = dim <= _MAP_BATCH_UP_TO and not _batch_refused(lowered, backend)
        k = 0
        while k < dim * dim:
            if not together:
                put(k, np.asarray(run(state(k)).density_matrix))
                k += 1
                continue
            stop = min(k + size, dim * dim)
            stack = np.stack([np.outer(s, s.conj()) for s in map(state, range(k, stop))])
            try:
                ends = np.asarray(run(_Batch(stack)).density_matrix)
            except _UnbatchedError:
                together = False
                continue
            del stack
            for rho in ends:
                put(k, rho)
                k += 1
            del ends
        phase = np.zeros(dim)
        for flat in range(dim):
            rest = flat
            for k, levels_k in enumerate(dims):
                phase[flat] += (rest % levels_k) * turns[k]
                rest //= levels_k
        u = np.exp(-1j * phase)
        columns *= np.outer(u, u.conj()).reshape(-1)[:, None]
        return KernelMap(columns, tuple(lowered.qudits), dims)
    except PulseError as error:
        _short_traceback(error)
        raise


def _simulated_system(lowered: ScheduledKernel, quantum_system: Any) -> Any:
    """The quantum system whose values the simulation of *lowered* plays."""
    system = lowered.quantum_system if quantum_system is None else quantum_system
    if getattr(system, "_drift", False):
        return system._true_system()
    return system
