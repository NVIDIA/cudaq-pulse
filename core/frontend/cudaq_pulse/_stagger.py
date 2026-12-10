# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The colours of a staggered idle replacement (``IdleReplacement(fill,
stagger=...)``): which qudits' fills must differ so that the ZZ between
them cancels. Only a rule with a stagger loads this.

Coupled qudits, or groups of them, get different colours, and each window's
fill is traced as ``fill(qudit, window, colour)``. Two qudits whose fills
toggle their states with orthogonal sign patterns (different Walsh
functions) keep none of the ZZ between them, however many colours there
are; a fill may also offset one flip train by its colour.
"""

from __future__ import annotations

import heapq
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ._idle import IdleReplacement

# The levels each qudit of a pair is given for its ZZ under the exchange
# (0, 1 and the next, which the exchange mixes into |11>); a coupling's own
# operator may reach higher, and is read at _MOST - 1 and _MOST levels.
_LEVELS = 3
_MOST = 12
# A coupling whose ZZ is below this many Hz is no coupling of the stagger.
_NO_ZZ_HZ = 1e-3

# The colourings made, by quantum system and rule: plan and fill both ask.
_MADE: dict[tuple[Any, ...], tuple[dict[int, int], int]] = {}
# By quantum system: its coupled pairs (lower index first) with their
# couplings and residual entries, each qudit's partners, and whether a
# coupling states its own operator; and the ZZ rates worked out so far.
_Pairs = tuple[dict[tuple[int, int], tuple[list[Any], list[Any]]], dict[int, set[int]], bool]
_PAIRS: dict[Any, _Pairs] = {}
_RATES: dict[Any, dict[tuple[int, int], float | None]] = {}


def colours(
    target: Any, rule: IdleReplacement, used: Iterable[int] | None = None
) -> tuple[dict[int, int], int]:
    """Each qudit the rule may fill, by index, with its colour; and the
    number of colours. With *used*, the qudits the program drives (by
    index), only those are coloured. Nodes are the rule's groups
    (``stagger=[...]``), each one node (the couplings within a group are
    not cancelled: its qudits flip alike), and every other qudit it may
    fill alone; two nodes
    joined by a coupling of *target* differ. The colouring is DSatur:
    the node whose neighbours have the most colours next, ties to the one
    with the most couplings, then to the first (groups in the order given,
    then qudits by index); each takes the lowest colour its neighbours
    leave free. Exact on bipartite graphs, as square grids are."""
    chosen = None if used is None else frozenset(used)
    key = (target.fingerprint, rule, chosen)
    made = _MADE.get(key)
    if made is not None:
        return made
    if rule.qudits is None:
        fillable = [q.index for q in target.qudits]
    else:
        fillable = [q.index for q in rule.qudits]
    allowed = set(fillable) if chosen is None else set(fillable) & chosen
    node_of: dict[int, int] = {}
    nodes: list[list[int]] = []
    if rule.stagger is not True:
        for group in rule.stagger:  # type: ignore[union-attr]
            members = [q.index for q in group if q.index in allowed]
            if members:
                for index in members:
                    node_of[index] = len(nodes)
                nodes.append(members)
    for index in sorted(allowed):
        if index not in node_of:
            node_of[index] = len(nodes)
            nodes.append([index])
    weight: dict[tuple[int, int], float] = {}
    for (a, b), rate in weights(target, allowed).items():
        if node_of[a] != node_of[b] and rate:
            u, v = sorted((node_of[a], node_of[b]))
            weight[u, v] = weight.get((u, v), 0.0) + rate
    neighbours: list[dict[int, float]] = [{} for _ in nodes]
    for (u, v), w in weight.items():
        neighbours[u][v] = w
        neighbours[v][u] = w
    degree = [sum(n.values()) for n in neighbours]
    colour: list[int] = [-1] * len(nodes)
    seen: list[set[int]] = [set() for _ in nodes]
    # A heap of (-colours around, -weighted degree, node); an entry whose
    # count is out of date is skipped: O((nodes + couplings) log nodes).
    heap = [(0, -degree[n], n) for n in range(len(nodes))]
    heapq.heapify(heap)
    while heap:
        around, _, best = heapq.heappop(heap)
        if colour[best] >= 0 or -around != len(seen[best]):
            continue
        c = 0
        while c in seen[best]:
            c += 1
        colour[best] = c
        for other in neighbours[best]:
            if colour[other] < 0 and c not in seen[other]:
                seen[other].add(c)
                heapq.heappush(heap, (-len(seen[other]), -degree[other], other))
    made = ({index: colour[node] for index, node in node_of.items()}, max(colour, default=0) + 1)
    # A coupling operator may read a value that changes, which the
    # fingerprint does not see: such a system is coloured afresh.
    if not _pairs(target)[2]:
        if len(_MADE) > 64:
            _MADE.clear()
        _MADE[key] = made
    return made


def weights(target: Any, among: Iterable[int] | None = None) -> dict[tuple[int, int], float]:
    """The weight of each coupled pair of *target* (its couplings and its
    ``residual_zz`` entries, by qudit index, lower first), of the qudits
    *among* (all for None): its ZZ rate's size in Hz (``zz_rates``), 0 for
    one under a millihertz. A pair whose rate is not known weighs as the
    largest known of them; when none is known, every pair weighs 1."""
    rates = zz_rates(target, among)
    known = [abs(rate) for rate in rates.values() if rate is not None]
    if not known:
        return dict.fromkeys(rates, 1.0)
    # The largest known rate, or (all of them zero) a weight that keeps
    # the unknown pairs apart all the same.
    top = max(known) if max(known) >= _NO_ZZ_HZ else 1.0
    return {
        pair: top if rate is None else (abs(rate) if abs(rate) >= _NO_ZZ_HZ else 0.0)
        for pair, rate in rates.items()
    }


def _pairs(target: Any) -> _Pairs:
    """*target*'s coupled pairs, each qudit's partners, and whether any
    coupling states its own operator: read once per quantum system."""
    key = target.fingerprint
    found = _PAIRS.get(key)
    if found is not None:
        return found
    pairs: dict[tuple[int, int], tuple[list[Any], list[Any]]] = {}
    for coupling in target.couplings:
        a, b = coupling.qudits[0], coupling.qudits[-1]
        pairs.setdefault((min(a, b), max(a, b)), ([], []))[0].append(coupling)
    for entry in target.residual_zz:
        a, b = entry.qudits[0], entry.qudits[-1]
        pairs.setdefault((min(a, b), max(a, b)), ([], []))[1].append(entry)
    partners: dict[int, set[int]] = {}
    for a, b in pairs:
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)
    operators = any(c.operator is not None for c in target.couplings)
    found = (pairs, partners, operators)
    if len(_PAIRS) > 16:
        _PAIRS.clear()
        _RATES.clear()
    _PAIRS[key] = found
    return found


def zz_rates(
    target: Any, among: Iterable[int] | None = None
) -> dict[tuple[int, int], float | None]:
    """The ZZ rate in Hz, E11 - E10 - E01 + E00, of each coupled pair of
    *target* (lower index first) whose two qudits are *among* (all for
    None), from the system's own Hamiltonian of the two qudits alone: their
    model's level energies, the coupling's operator (``operator=``, or the
    model's exchange) at ``strength_hz``, and the pair's ``residual_zz``
    terms. The exchange takes three levels each. A coupling's own operator
    is read at eleven and at twelve levels, and its rate is the one at
    twelve when the two agree to 1% (and a millihertz); one that is zero at
    twelve levels and at twenty-four adds nothing, and one zero at twelve
    only has no rate. |00> and |11> are the eigenstates holding most of
    them, and E01 + E10 the sum of the two that hold most of |01> and |10>,
    which a resonance between them does not change. A pair with no coupling
    has the sum of its residual terms on the 0-1 levels. None for a pair
    whose rate the system does not give: a coupling of unknown strength, a
    qudit without a frequency or (a transmon) an anharmonicity, a model with
    no level energies or coupling operator, a rate that does not settle, or
    two-excitation states so mixed that no eigenstate holds most of |11>.
    Worked out once per pair and system; for a coupling's own operator,
    which may read values that change, once per matrix it gives at twelve
    levels."""
    pairs, partners, operators = _pairs(target)
    if among is None:
        wanted = list(pairs)
    else:
        inside = set(among)
        wanted = [
            (a, b)
            for a in sorted(inside)
            for b in sorted(partners.get(a, ()))
            if a < b and b in inside
        ]
    known = _RATES.setdefault(target.fingerprint, {})
    if len(known) > 1 << 16:
        # A fresh table, not a cleared one: a call reading this one keeps it.
        known = _RATES[target.fingerprint] = {}
    reads = _Reads()
    rates: dict[tuple[int, int], float | None] = {}
    for a, b in wanted:
        couplings, residual = pairs[a, b]
        key: tuple[Any, ...] = (a, b)
        states: list[Any] = []
        if operators and any(c.operator is not None for c in couplings):
            # An operator may read values that change: the pair's rate is
            # kept for what each operator gives now, at twelve levels.
            states = [reads.state(c, a) for c in couplings if c.operator is not None]
            key = (a, b, *states)
        if key in known:
            rate = known.get(key)
        else:
            rate = _pair_rate(target, a, b, couplings, residual, states, reads)
            known[key] = rate
        rates[a, b] = rate
    return rates


# The levels at which an operator zero at _MOST is read once more: zero
# there too, it is no coupling; not zero, it reaches past what a rate is
# read at, and the pair's rate is not known.
_BEYOND = 24


class _Reads:
    """The matrices of coupling operators read in one call, by operator,
    by which of its pair's qudits is first, and by levels: an operator sees
    only those, so one read serves every pair it couples."""

    __slots__ = ("matrices", "states")

    def __init__(self) -> None:
        self.matrices: dict[tuple[int, bool, int], Any] = {}
        self.states: dict[tuple[int, bool], bytes | bool | None] = {}

    def matrix(self, coupling: Any, a: int, n: int) -> Any:
        """*coupling*'s operator at *n* levels each (qudit *a* first), or
        None if it raises or gives another shape."""
        key = (id(coupling.operator), coupling.qudits[0] == a, n)
        if key not in self.matrices:
            self.matrices[key] = _operator_matrix(coupling, a, n)
        return self.matrices[key]

    def state(self, coupling: Any, a: int) -> bytes | bool | None:
        """A digest of *coupling*'s operator at _MOST levels; None for an
        operator zero there and at _BEYOND (it is no coupling); False for
        one that fails, or is zero at _MOST only (its rate is not known)."""
        import hashlib

        key = (id(coupling.operator), coupling.qudits[0] == a)
        if key in self.states:
            return self.states[key]
        found: bytes | bool | None
        matrix = self.matrix(coupling, a, _MOST)
        if matrix is None:
            found = False
        elif matrix.any():
            found = hashlib.blake2b(matrix.tobytes(), digest_size=16).digest()
        else:
            further = self.matrix(coupling, a, _BEYOND)
            found = None if further is not None and not further.any() else False
        self.states[key] = found
        return found


def operator_reads(target: Any, used: Iterable[int]) -> list[tuple[Any, int]]:
    """One coupling, with its first qudit, for each operator and orientation
    that couples two of the qudits *used* of *target*: what a guard of a
    program's colours reads again (``operator_matrices``)."""
    pairs, _, operators = _pairs(target)
    if not operators:
        return []
    inside = set(used)
    seen: dict[tuple[int, bool], tuple[Any, int]] = {}
    for (a, b), (couplings, _) in pairs.items():
        if a in inside and b in inside:
            for c in couplings:
                if c.operator is not None:
                    seen.setdefault((id(c.operator), c.qudits[0] == a), (c, a))
    return list(seen.values())


def operator_matrices(reads: list[tuple[Any, int]]) -> list[Any]:
    """The matrix each operator of *reads* gives now at _MOST levels (None
    for one that fails)."""
    return [_operator_matrix(c, a, _MOST) for c, a in reads]


def same_matrices(old: list[Any], new: list[Any]) -> bool:
    """Whether two lists of ``operator_matrices`` are equal."""
    import numpy as np

    return all(
        (x is None and y is None) or (x is not None and y is not None and np.array_equal(x, y))
        for x, y in zip(old, new, strict=True)
    )


def _operator_matrix(coupling: Any, a: int, n: int) -> Any:
    """The matrix of *coupling*'s own operator at *n* levels each (its pair's
    qudit *a* first), or None if it raises or gives another shape."""
    import numpy as np

    first, second = _lowering(n)
    if coupling.qudits[0] != a:
        first, second = second, first
    try:
        term = np.asarray(coupling.operator(first, second), dtype=np.complex128)
    except Exception:  # noqa: BLE001 - anyone's callable
        return None
    return term if term.shape == (n * n, n * n) else None


# The lowering operators of two qudits, by levels each (``_lowering``).
_LOWERING: dict[int, tuple[Any, Any]] = {}


def _lowering(n: int) -> tuple[Any, Any]:
    """The lowering operators of two qudits of *n* levels each, as the
    simulator gives them to a coupling's operator (the first qudit first).
    Read-only: an operator may not change them for the next."""
    made = _LOWERING.get(n)
    if made is None:
        import numpy as np

        lower = np.diag(np.sqrt(np.arange(1.0, n)), 1)
        eye = np.eye(n)
        first, second = np.kron(lower, eye), np.kron(eye, lower)
        first.flags.writeable = False
        second.flags.writeable = False
        made = _LOWERING[n] = (first, second)
    return made


def _pair_rate(
    target: Any,
    a: int,
    b: int,
    couplings: list[Any],
    residual: list[Any],
    states: list[Any] | None = None,
    reads: _Reads | None = None,
) -> float | None:
    """The ZZ rate of qudits *a* and *b* of *target* (see ``zz_rates``);
    *states*, for each coupling with its own operator, what ``_Reads.state``
    gives, and *reads* the matrices read so far."""
    if not couplings:
        # Residual ZZ alone is diagonal: the 0-1 levels see the terms
        # without levels and those of levels (1, 1), whatever the model.
        return float(
            sum(e.rate_hz for e in residual if e.levels is None or tuple(e.levels) == (1, 1))
        )
    from .quantum_systems.base import _coupling_operator

    model = target.model
    if any(c.strength_hz is None for c in couplings):
        return None
    if any(c.operator is None for c in couplings) and (
        model is None or _coupling_operator(model) != "exchange"
    ):
        return None
    reads = reads or _Reads()
    qudits = target.physical_qudits
    own = [c for c in couplings if c.operator is not None]
    if own:
        if not states:
            states = [reads.state(c, a) for c in own]
        if any(state is False for state in states):
            return None
        # An operator zero at twelve levels and at twenty-four adds nothing.
        couplings = [c for c in couplings if c.operator is None] + [
            c for c, state in zip(own, states, strict=True) if state is not None
        ]
        if not couplings:
            return _pair_rate(target, a, b, [], residual)
    if all(c.operator is None for c in couplings):
        return _rate_at(model, qudits.get(a), qudits.get(b), a, couplings, residual, _LEVELS, True)
    # Settled when eleven and twelve levels agree: a low term alone can
    # make fewer levels agree before a high one reaches anything.
    most = _rate_at(
        model, qudits.get(a), qudits.get(b), a, couplings, residual, _MOST, False, reads
    )
    if most is None:
        return None
    fewer = _rate_at(
        model, qudits.get(a), qudits.get(b), a, couplings, residual, _MOST - 1, False, reads
    )
    if fewer is None or abs(most - fewer) > 0.01 * abs(most) + _NO_ZZ_HZ:
        return None
    return most


def _rate_at(
    model: Any,
    qa: Any,
    qb: Any,
    a: int,
    couplings: list[Any],
    residual: list[Any],
    n: int,
    exchange: bool,
    reads: _Reads | None = None,
) -> float | None:
    """The ZZ rate of the pair at *n* levels each, or None (``zz_rates``);
    *reads* holds the operators' matrices read so far.
    With *exchange* (every coupling the model's exchange, which keeps the
    number of excitations), a common frequency times that number is taken
    off first: the eigenstates stay, the rate is the same, and frequencies
    far from zero keep their digits."""
    import numpy as np

    ea, eb = _energies(model, qa, n), _energies(model, qb, n)
    if ea is None or eb is None:
        return None
    if exchange:
        common = (ea[1] + eb[1]) / 2
        ea = [e - k * common for k, e in enumerate(ea)]
        eb = [e - k * common for k, e in enumerate(eb)]
    eye = np.eye(n)
    number = np.diag(np.arange(float(n)))
    h = (np.kron(np.diag(ea), eye) + np.kron(eye, np.diag(eb))).astype(np.complex128)
    for coupling in couplings:
        if coupling.operator is not None:
            term = (reads or _Reads()).matrix(coupling, a, n)
            if term is None:
                return None
        else:
            first, second = _lowering(n)
            if coupling.qudits[0] != a:
                first, second = second, first
            term = first.conj().T @ second
        h += coupling.strength_hz * (term + term.conj().T)
    for entry in residual:
        if entry.levels is None:
            h += entry.rate_hz * np.kron(number, number)
            continue
        i, j = entry.levels if entry.qudits[0] == a else entry.levels[::-1]
        if i < n and j < n:
            h += entry.rate_hz * np.kron(np.diag(eye[i]), np.diag(eye[j]))
    values, vectors = np.linalg.eigh(h)
    weight = np.abs(vectors) ** 2
    # The two eigenstates that hold most of |01> and |10>: their sum is
    # E01 + E10 in any basis of the two.
    single = weight[1] + weight[n]
    one = sorted(range(n * n), key=lambda k: -single[k])[:2]
    if single[one[0]] + single[one[1]] <= 1.0:
        return None
    rest = [k for k in range(n * n) if k not in one]
    ground = max(rest, key=lambda k: weight[0, k])
    double = max((k for k in rest if k != ground), key=lambda k: weight[n + 1, k])
    if weight[0, ground] <= 0.5 or weight[n + 1, double] <= 0.5:
        return None
    return float(values[double] - values[one[0]] - values[one[1]] + values[ground])


def _energies(model: Any, qudit: Any, levels: int) -> list[float] | None:
    """*qudit*'s first *levels* level energies in Hz from its ground level,
    as its model gives them, or None when they are not known."""
    if model is None or qudit is None or not hasattr(model, "energies_hz"):
        return None
    if qudit.frequency_hz is None:
        return None
    from .quantum_systems.models import TransmonModel

    if isinstance(model, TransmonModel) and qudit.anharmonicity_hz is None:
        return None
    try:
        energies = [float(e) for e in model.energies_hz(qudit, levels)]
    except Exception:  # noqa: BLE001 - a model of anyone's
        return None
    return energies if len(energies) == levels else None
