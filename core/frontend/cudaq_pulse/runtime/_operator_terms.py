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

from .._errors import InvalidValueError, UnsupportedError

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


def groups(
    coupling: Any, da: int, db: int
) -> dict[tuple[int, int], list[tuple[npt.NDArray[np.complex128], npt.NDArray[np.complex128]]]]:
    """The products of *coupling*'s operator at *da* and *db* levels, by the
    change of level of each qudit its elements make; the operator is called
    at each call, never kept from an earlier simulation."""
    operator = coupling.operator
    n = da * db
    a = np.kron(_lowering(da), np.eye(db))
    b = np.kron(np.eye(da), _lowering(db))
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
    found = groups(coupling, da, db)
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


def operator_attributes(
    target: Any,
    couplings: Any,
    active: set[int],
    levels: str,
    frequencies: list[str],
) -> tuple[list[Any], str]:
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
    levels of a and of b, then the matrix of a and the matrix of b."""
    from ..quantum_systems.base import _unmeasured
    from ._attributes import _f64_array
    from .simulate import _FOUND

    listed = _LEVEL_COUNTS.search(levels)
    counts = [int(c) for c in listed.group(1).split(",")] if listed else []
    exchange = []
    records: list[float] = []
    for i, c in enumerate(couplings):
        a, b = c.qudits
        if c.operator is None:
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
            left = a if a not in active else b
            raise UnsupportedError(
                f"couplings[{i}] (qudits {a} and {b}) states its own operator, which is "
                f"simulated with both its qudits, and the program has no line on qudit {left}, "
                f"which is then not simulated; give qudit {left} a line in the program "
                "(get_drive_line), so that the coupling is not left out"
            )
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
            found = groups(c, da, db)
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
    # Also when empty: a module keeps the attributes of its last simulation,
    # and an operator that gives no term now must not keep the terms it gave
    # then.
    return exchange, "pulse.operator_terms = " + (_f64_array(records) if records else "array<f64>")
