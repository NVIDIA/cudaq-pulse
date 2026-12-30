# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The terms a coupling that states its own operator adds to the simulated
Hamiltonian (``Coupling(..., operator=f)``).

The simulator calls ``f`` at each simulation, with the two qudits'
lowering operators on their joint space (``a = A (x) 1``, ``b = 1 (x) B``,
in the order the coupling names them), and keeps the matrix ``O`` it
gives for that simulation only: a callable that reads a parameter gives
the value it has then. The term is ``2 pi g (O + O^dagger)``, g the coupling's
``strength_hz``. Each qudit is simulated in the rotating reference of its
carrier, at its 0-1 frequency, so an element ``<i j| O |k l>`` turns at
``(i - k) f_a + (j - l) f_b``: the elements are grouped by those level
changes, and a group ``O_w`` that turns at ``w`` gives

    2 pi g [cos(w t) (O_w + O_w^dagger) + sin(w t) i (O_w - O_w^dagger)],

a static term where ``w`` is zero. Each group is a sum of products of one
matrix per qudit, ``O_w = sum_k X_k (x) Y_k``, by one singular value
decomposition of its reshuffled matrix (exact, and the fewest products);
a product whose singular value is below 1e-12 of the operator's largest is
left out. The lowering takes each product as two matrix leaves, as it
takes the exchange of qudits of more than two levels.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np

from .._errors import InvalidValueError, UnsupportedError, _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    import numpy.typing as npt

# Relative size below which a product of a decomposition is left out.
_DROPPED = 1e-12

_LEVEL_COUNTS = re.compile(r"level_counts = \[([^\]]*)\]")


def _lowering(d: int) -> npt.NDArray[np.complex128]:
    return np.diag(np.sqrt(np.arange(1, d, dtype=float)), 1).astype(np.complex128)


def _where(coupling: Any) -> str:
    a, b = coupling.qudits
    return f"the coupling of qudits {a} and {b}"


def _refuse(coupling: Any, what: str) -> NoReturn:
    raise InvalidValueError(f"the operator of {_where(coupling)} {what}")


_Products = dict[
    tuple[int, int], list[tuple["npt.NDArray[np.complex128]", "npt.NDArray[np.complex128]"]]
]


def groups(coupling: Any, da: int, db: int, qa: Any = None, qb: Any = None) -> _Products:
    """The products of *coupling*'s operator at *da* and *db* levels, by the
    change of level of each qudit its elements make; the operator is called
    at each call, never kept from an earlier simulation. *qa* and *qb*, the
    coupling's qudits, give their own lowering operators where they give
    their own drive operator (``_spectra.lowering_of``): the exchange
    ``a b^dagger`` of a coupling of no operator is made through them, and an
    operator given as two matrices is in their basis (``_spectra.gauged``)."""
    return _decomposed(_matrix(coupling, da, db, qa, qb), da, db)


def _matrix(coupling: Any, da: int, db: int, qa: Any, qb: Any) -> npt.NDArray[np.complex128]:
    """The matrix ``O`` of *coupling*'s operator at *da* and *db* levels
    (``groups``)."""
    operator = coupling.operator
    n = da * db
    if qa is None:
        la, lb = _lowering(da), _lowering(db)
    else:
        from ._spectra import lowering_of

        la, lb = lowering_of(qa, da), lowering_of(qb, db)
    a = np.kron(la, np.eye(db))
    b = np.kron(np.eye(da), lb)
    if operator is None:
        given = a @ b.conj().T
    elif operator.__class__ is tuple:
        from ._spectra import gauged

        what = f"the operator of {_where(coupling)}"
        if qa is None:
            xa = np.asarray(operator[0], dtype=np.complex128)[:da, :da]
            xb = np.asarray(operator[1], dtype=np.complex128)[:db, :db]
        else:
            xa, xb = gauged(qa, operator[0], da, what), gauged(qb, operator[1], db, what)
        # The term g Xa Xb, as g (O + O^dagger) of O = Xa Xb / 2.
        given = 0.5 * np.kron(xa, xb)
    else:
        try:
            given = operator(a, b)
        except Exception as error:  # noqa: BLE001 - anyone's callable
            _refuse(coupling, f"raised {type(error).__name__}: {error}")
    try:
        matrix = np.asarray(given, dtype=np.complex128)
    except (TypeError, ValueError):
        _refuse(coupling, f"gives {type(given).__name__}, not a matrix")
    if matrix.shape != (n, n):
        shape = " x ".join(map(str, matrix.shape)) or "scalar"
        _refuse(
            coupling,
            f"gives a {shape} matrix; its qudits are simulated with {da} and {db} levels, "
            f"so it is {n} x {n}",
        )
    if not np.all(np.isfinite(matrix)):
        _refuse(coupling, f"gives a matrix with a non-finite entry at {da} and {db} levels")
    return matrix


def _decomposed(matrix: npt.NDArray[np.complex128], da: int, db: int) -> _Products:
    """*matrix*, on two qudits of *da* and *db* levels, as products of one
    matrix per qudit, by the change of level of each (``groups``)."""
    n = da * db
    index = np.arange(n)
    level_a, level_b = index // db, index % db
    change_a = level_a[:, None] - level_a[None, :]
    change_b = level_b[:, None] - level_b[None, :]
    rows, columns = np.nonzero(matrix)
    moved = zip(change_a[rows, columns].tolist(), change_b[rows, columns].tolist(), strict=True)
    changes = sorted(set(moved))
    decomposed = []
    for p, q in changes:
        part = np.where((change_a == p) & (change_b == q), matrix, 0)
        # O[(i, j), (k, l)] as R[(i, k), (j, l)]: a product X (x) Y is a
        # rank-one R.
        reshuffled = part.reshape(da, db, da, db).transpose(0, 2, 1, 3).reshape(da * da, db * db)
        u, s, vh = np.linalg.svd(reshuffled, full_matrices=False)
        decomposed.append(((p, q), u, s, vh))
    largest = max((float(s[0]) for _, _, s, _ in decomposed if s.size), default=0.0)
    made: dict[tuple[int, int], list[Any]] = {}
    for change, u, s, vh in decomposed:
        products = [
            (
                (s[k] * u[:, k]).reshape(da, da),
                vh[k].reshape(db, db),
            )
            for k in range(s.size)
            if s[k] > _DROPPED * largest
        ]
        if products:
            made[change] = products
    return made


def levels_of(model: Any, qudit: int, levels: Any) -> int:
    """The levels *qudit* is simulated with, as ``simulate(levels=...)``
    gives them."""
    if levels is None:
        return int(model.levels_of(qudit))
    if isinstance(levels, dict):
        return int(levels[qudit]) if qudit in levels else int(model.levels_of(qudit))
    return int(levels)


def coupling_hz(coupling: Any, qudits: Any, model: Any, levels: Any) -> float:
    """The fastest frequency, in Hz, at which a group of *coupling*'s
    operator turns in its qudits' rotating references, *qudits* the system's qudits by
    index and *levels* as ``simulate(levels=...)`` gives them."""
    from .simulate import _FOUND

    a, b = coupling.qudits
    fa, fb = qudits[a]._frame_hz, qudits[b]._frame_hz
    da, db = levels_of(model, a, levels), levels_of(model, b, levels)
    found = groups(coupling, da, db, qudits[a], qudits[b])
    # The terms of this simulation take the same groups: the operator is
    # called once.
    _FOUND.__dict__.setdefault("groups", {})[coupling, da, db] = found
    return max((abs(p * fa + q * fb) for p, q in found), default=0.0)


def _matrix_data(matrix: npt.NDArray[np.complex128]) -> list[float]:
    """A matrix as a leaf holds it: column-major, real and imaginary parts
    interleaved."""
    flat = matrix.ravel(order="F")
    data: list[float] = np.column_stack((flat.real, flat.imag)).ravel().tolist()
    return data


# The largest ratio of a folded coupling's element to the detuning it
# crosses (``_fold``). Against the same qudits simulated in full (two
# transmons and a transmon coupler), up to 0.034 the level shift is within
# 0.2%, the ZZ it gives two qudits within 1.2% and a pi pulse's P(1) within
# 1e-3; at 0.068 the ZZ is 8% off, past 0.13 tens of percent.
FOLD_RATIO = 0.05


def _energies(target: Any, q: int, d: int) -> npt.NDArray[np.float64]:
    return np.asarray(target.model.energies_hz(target.qudits[q], d), dtype=float)


def _over(x: Any, gap: Any) -> Any:
    """*x* by *gap*, element by element, 0 where *x* is."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x == 0, 0.0, x / gap)


def _fold(
    target: Any, folded: dict[int, list[tuple[int, int, Any]]], counts: list[int]
) -> tuple[dict[int, Any], dict[tuple[int, int], Any]]:
    """Qudits the program leaves out (the keys of *folded*), each in its
    ground level and joined to simulated qudits by couplings that state
    their own operator ((index, simulated qudit, coupling) by left-out
    qudit), taken in at second order: the shift of each level of each
    simulated qudit, and the coupling it gives each two simulated qudits
    that share one, as a matrix in Hz on their two spaces. With
    ``V = g (O + O^dagger)`` of a coupling and ``M_m`` its block that takes
    the left-out qudit from 0 to m (``e_m`` above 0), level i of qudit k
    moves by ``sum_m sum_n |M_m[n, i]|^2 / (E_i - E_n - e_m)``, and two
    qudits a, b are joined by the Schrieffer-Wolff term
    ``1/2 sum_m M_b^dagger M_a [1 / (E_i - E_n - e_m) + 1 / (E_j - E_n - e_m)]``
    and its mirror. Refused where an element is more than ``FOLD_RATIO`` of
    the detuning it crosses."""
    shifts: dict[int, Any] = {}
    pairs: dict[tuple[int, int], Any] = {}
    qudits = target.qudits
    for left, joined in folded.items():
        dl = counts[left] if left < len(counts) else 2
        el = _energies(target, left, dl)
        eps = el[1:] - el[0]
        # Each simulated qudit's blocks M_m, its couplings to *left* summed.
        blocks: dict[int, list[Any]] = {}
        for i, kept, c in joined:
            a, b = c.qudits
            da = counts[a] if a < len(counts) else 2
            db = counts[b] if b < len(counts) else 2
            o = _matrix(c, da, db, qudits[a], qudits[b])
            v4 = (float(c.strength_hz) * (o + o.conj().T)).reshape(da, db, da, db)
            if kept == b:
                v4 = v4.transpose(1, 0, 3, 2)
            dk = da if kept == a else db
            m = v4[:, 1:, :, 0].transpose(1, 0, 2)  # [m - 1, row, column]
            if kept in blocks:
                blocks[kept][1] = blocks[kept][1] + m
            else:
                blocks[kept] = [i, m, _energies(target, kept, dk)]
        for kept, (i, m, ek) in blocks.items():
            # gap[m - 1, n, i] = E_i - E_n - e_m.
            gap = ek[None, None, :] - ek[None, :, None] - eps[:, None, None]
            # An element across no gap (a resonance) is past any ratio.
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(m == 0, 0.0, np.abs(m) / np.abs(gap))
            worst = float(ratio.max()) if ratio.size else 0.0
            if worst > FOLD_RATIO:
                mm, n, k = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
                top = int(max(n, k))
                fewer = (
                    f", or simulate qudit {kept} with {top} levels "
                    f"(simulate(..., levels={{{kept}: {top}}})), which leaves level {top} out"
                    if top >= 2
                    else ""
                )
                raise UnsupportedError(
                    f"couplings[{i}] (qudits {kept} and {left}) states its own operator, and the "
                    f"program has no line on qudit {left}, which is then taken in at second "
                    f"order; its element of {abs(m[mm, n, k]) / 1e6:.4g} MHz from levels "
                    f"({k}, 0) to ({n}, {mm + 1}) is {worst:.3g} of the "
                    f"{abs(gap[mm, n, k]) / 1e6:.4g} MHz between them, more than the "
                    f"{FOLD_RATIO} second order holds to; give qudit {left} a line in the "
                    f"program (get_drive_line), so that it is simulated{fewer}"
                )
            shift = _over(np.abs(m) ** 2, gap).sum(axis=(0, 1))
            shifts[kept] = shifts.get(kept, 0.0) + shift
        kept_ones = sorted(blocks)
        for x, first in enumerate(kept_ones):
            for second in kept_ones[x + 1 :]:
                ma, ea = blocks[first][1], blocks[first][2]
                mb, eb = blocks[second][1], blocks[second][2]
                wa = ea[:, None] - ea[None, :]
                wb = eb[:, None] - eb[None, :]
                h: Any = 0.0
                for level, e in enumerate(eps):
                    xa, xb = ma[level], mb[level]
                    h = h + 0.5 * (
                        np.kron(_over(xa, -wa - e), xb.conj().T)
                        + np.kron(xa, _over(xb.conj().T, wb - e))
                        + np.kron(_over(xa.conj().T, wa - e), xb)
                        + np.kron(xa.conj().T, _over(xb, -wb - e))
                    )
                pairs[first, second] = pairs.get((first, second), 0.0) + h
    return shifts, pairs


def operator_attributes(
    target: Any,
    couplings: Any,
    active: set[int],
    levels: str,
    frequencies: list[str],
) -> tuple[list[Any], str, dict[int, Any]]:
    """The couplings of *target* between simulated qudits (*active*) that
    have the model's operator, and the attribute of the terms of those that
    state their own (``pulse.operator_terms``, empty if none gives one), at
    the levels of the ``level_counts`` in *levels* and the carrier
    frequencies *frequencies* (by qudit, as ``_target_attributes`` writes
    them).

    A record of ``pulse.operator_terms`` is: qudit a, qudit b, 0 for a
    static term (coefficient ``amplitude``) or 1 for one that turns
    (``amplitude / 2`` times the cosine, quadrature 0, or the sine,
    quadrature 1, of ``rate`` times t, as a square pulse from 0 that never
    ends), the quadrature, the rate in rad/ns, the amplitude in rad/ns, the
    levels of a and of b, then the matrix of a and the matrix of b.

    A qudit the program leaves out that such a coupling joins to a
    simulated one is taken in at second order (``_fold``): the shifts of the
    simulated qudits' levels are returned, by qudit, for
    ``pulse.qudit_spectra``, and the coupling it gives two of them is a
    record here."""
    from ..quantum_systems.base import _unmeasured
    from ._attributes import _f64_array
    from .simulate import _FOUND

    listed = _LEVEL_COUNTS.search(levels)
    counts = [int(c) for c in listed.group(1).split(",")] if listed else []
    exchange = []
    records: list[float] = []
    folded: dict[int, list[tuple[int, int, Any]]] = {}
    from ._attributes import _own_drive

    qudits = target.qudits
    for i, c in enumerate(couplings):
        a, b = c.qudits
        if c.operator is None and not (
            a in active and b in active and (_own_drive(qudits[a]) or _own_drive(qudits[b]))
        ):
            if a in active and b in active:
                exchange.append(c)
            continue
        if a not in active and b not in active:
            continue
        if a not in active or b not in active:
            if c.strength_hz == 0:
                # Strength 0: off unless a line of the program reaches
                # both its qudits, which none does here (a cat's exchange
                # while the program leaves its buffer alone).
                continue
            if c.strength_hz is None:
                raise _unmeasured(
                    target,
                    [i],
                    "simulating needs the strength of every coupling of the program's qudits",
                    "give the strength in Hz, or leave those qudits out of the program",
                )
            left, kept = (a, b) if a not in active else (b, a)
            folded.setdefault(left, []).append((i, kept, c))
            continue
        if c.strength_hz is None:
            raise _unmeasured(
                target,
                [i],
                "simulating needs the strength of every coupling of the program's qudits",
                "give the strength in Hz, or leave those qudits out of the program",
            )
        da = counts[a] if a < len(counts) else 2
        db = counts[b] if b < len(counts) else 2
        g = 2.0 * math.pi * float(c.strength_hz) * 1.0e-9
        fa, fb = float(frequencies[a]), float(frequencies[b])
        # The groups this simulation's step found (coupling_hz), else
        # found now.
        found = _FOUND.__dict__.get("groups", {}).pop((c, da, db), None)
        if found is None:
            found = groups(c, da, db, qudits[a], qudits[b])
        if target._frame == "shared_reference" and any(p + q for p, q in found):
            # A part that changes the qudits' total level turns also at the
            # reference times that change, which offsets do not give.
            p, q = next((p, q) for p, q in found if p + q)
            raise UnsupportedError(
                f"couplings[{i}] (qudits {a} and {b}) states its own operator, and a part of it "
                f"changes the levels of qudits {a} and {b} by ({p}, {q}): it turns at "
                f"{p} f_{a} + {q} f_{b}, which takes the shared reference the system's "
                "frequencies are offsets from, and the system does not give it; give the "
                "qudits their frequencies in Hz, or an operator whose parts keep the total level"
            )
        for (p, q), products in found.items():
            rate = 2.0 * math.pi * (p * fa + q * fb) * 1.0e-9
            for x, y in products:
                xd, yd = x.conj().T, y.conj().T
                if rate == 0.0:
                    terms = [(0, 0.0, g, x, y), (0, 0.0, g, xd, yd)]
                else:
                    # g [cos (X Y + X^+ Y^+) + sin (i X Y - i X^+ Y^+)].
                    terms = [
                        (1, 0.0, 2.0 * g, x, y),
                        (1, 0.0, 2.0 * g, xd, yd),
                        (1, 1.0, 2.0 * g, 1j * x, y),
                        (1, 1.0, 2.0 * g, -1j * xd, yd),
                    ]
                for kind, quadrature, amplitude, mx, my in terms:
                    records += (a, b, kind, quadrature, rate, amplitude, da, db)
                    records += _matrix_data(mx)
                    records += _matrix_data(my)
    shifts: dict[int, Any] = {}
    if folded:
        shifts, pairs = _fold(target, folded, counts)
        unit = 2.0 * math.pi * 1.0e-9  # rad/ns of 1 Hz
        for (a, b), h in pairs.items():
            da = counts[a] if a < len(counts) else 2
            db = counts[b] if b < len(counts) else 2
            fa, fb = float(frequencies[a]), float(frequencies[b])
            # h = g (O + O^dagger) of O = h / 2 at g 1 Hz: its parts that
            # keep the total level, as an exchange does.
            for (p, q), products in _decomposed(0.5 * h, da, db).items():
                if p + q:
                    continue
                rate = 2.0 * math.pi * (p * fa + q * fb) * 1.0e-9
                for x, y in products:
                    xd, yd = x.conj().T, y.conj().T
                    if rate == 0.0:
                        terms = [(0, 0.0, unit, x, y), (0, 0.0, unit, xd, yd)]
                    else:
                        terms = [
                            (1, 0.0, 2.0 * unit, x, y),
                            (1, 0.0, 2.0 * unit, xd, yd),
                            (1, 1.0, 2.0 * unit, 1j * x, y),
                            (1, 1.0, 2.0 * unit, -1j * xd, yd),
                        ]
                    for kind, quadrature, amplitude, mx, my in terms:
                        records += (a, b, kind, quadrature, rate, amplitude, da, db)
                        records += _matrix_data(mx)
                        records += _matrix_data(my)
    # Also when empty: a module keeps the attributes of its last simulation,
    # and an operator that gives no term now must not keep the terms it gave
    # then.
    attribute = "pulse.operator_terms = " + (_f64_array(records) if records else "array<f64>")
    return exchange, attribute, shifts
