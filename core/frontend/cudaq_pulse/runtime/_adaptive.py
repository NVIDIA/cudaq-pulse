# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adaptive steps for the CPU backend's default step.

Where ``simulate`` is given no ``dt_ns``, a stretch the CPU backend would
step with fixed RK4 steps on the state (a register too large for kept
maps, ``_propagate.MAX_MAPPED_DIM``, where its coefficients vary or an
exact propagator does not pay) is stepped by the Dormand-Prince 5(4) pair
while that costs less: each step's fifth-order result is kept, and
its difference from the embedded fourth-order one is the step's error
estimate. A step is accepted when that error, in the largest entry, is at
most ``atol + rtol * max|rho|``; the next step is sized from it (safety
0.9, exponent 1/5, between 0.2 and 5 times the last). No step is capped by
a fixed length. Three things bound a step instead, all taken from the
program:

- its edges: no step straddles the edge of a pulse or of a clock cycle in
  which a pulse plays (a step ends on the edge, and the next starts from
  the value after it). A pulse of more than one sample per cycle also
  changes between those edges; there, the error estimate, which sees the
  samples at its stages, shortens the steps;
- the rate of a term a pulse switches on (``params[9]``, rad/ns, as the
  lowering and ``_coupled`` write it): a step takes at most a quarter turn
  of it, so that no step sees a turning term at one phase, as if resonant;
- the step the error estimate gives.

The first step of a stretch is the fixed default step (20 per period of the
fastest rate the simulation holds), which the estimate then grows or shrinks.
Once the last ``_WINDOW`` accepted steps, with their rejections, cost more
evaluations than fixed steps over the same time (``_RK4_EVALUATIONS``
each), the stretch steps on to the next point of the fixed grid and takes
fixed steps from there; a stretch where a playing term turns a quarter
turn in fewer than ``_FASTEST_TURN`` fixed steps takes them from the
start. Stretches where nothing plays and the Lindbladian is constant are
propagated exactly, as with the fixed step.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np
import numpy.typing as npt

from .._native._cudaq_pulse_native import evaluate_callback
from . import _propagate

# Defaults: an accepted step's error is at most ATOL + RTOL * max|rho|.
RTOL = 1e-10
ATOL = 1e-12

# Dormand-Prince 5(4): nodes, stages, the fifth-order weights (= the last
# stage's row, first same as last) and the error weights (fifth less fourth).
_C = np.array([0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0])
_A = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
_E = (
    71 / 57600,
    0.0,
    -71 / 16695,
    71 / 1920,
    -17253 / 339200,
    22 / 525,
    -1 / 40,
)
_SAFETY, _SHRINK, _GROW = 0.9, 0.2, 5.0
# The most of a turn a step takes of a term that turns: a quarter.
_QUARTER = 0.5 * math.pi
# What a fixed RK4 step costs, in evaluations of the Lindbladian, for the
# switch back to it: four, counted as one and a half, so that adaptive
# steps must cover four fixed ones each. An RK4 step's Hamiltonians are
# built in blocks and its coefficients asked for a stretch at once, so
# each costs much less than a Dormand-Prince stage: on the flux CZ
# tutorial, adaptive steps of about three fixed ones were 6% slower.
_RK4_EVALUATIONS = 1.5
# The switch judges the last this many accepted steps (with the rejected
# ones between them), not the stretch so far: the first steps, from the
# fixed step up, would count against a stretch that adaptive steps win.
_WINDOW = 6
# A step refused more often than this in a row, or shorter than _SHORTEST
# times the time it starts at, raises _DivergedError.
_MOST_REFUSED = 50
_SHORTEST = 1e-12
# A quarter turn shorter than this many fixed steps keeps them
# (``turns_too_fast``).
_FASTEST_TURN = 3


def turns_too_fast(driven: list[tuple[int, Any, Any]], t0: float, t1: float, grid: float) -> bool:
    """Whether a term of *driven* that plays in (t0, t1) turns so fast that
    a quarter turn of it, which bounds an adaptive step, is shorter than
    ``_FASTEST_TURN`` fixed steps: then adaptive ones cannot pay."""
    least = _FASTEST_TURN * grid
    for _, params, _ in driven:
        if len(params) <= 9 or not params[9]:
            continue
        lo, hi = _propagate.support(params)
        if lo < t1 and hi > t0 and _QUARTER / abs(float(params[9])) < least:
            return True
    return False


def _edges(driven: list[tuple[int, Any, Any]], t0: float, t1: float, cycle: float) -> list[float]:
    """The times in (t0, t1) a step must end on: the edges of each pulse,
    and of each clock cycle in which one plays. A pulse of more than one
    sample per cycle changes between them too, which the error estimate,
    not an edge, resolves."""
    found = {t1}
    for _, params, _ in driven:
        start, end = _propagate.support(params)
        if end >= 1e300:
            continue
        lo, hi = max(start, t0), min(end, t1)
        if hi <= lo:
            continue
        found.add(lo)
        found.add(hi)
        first = math.ceil(lo / cycle - 1e-9)
        last = math.floor(hi / cycle + 1e-9)
        found.update(k * cycle for k in range(first, last + 1))
    return sorted(t for t in found if t0 < t <= t1)


def evolve(
    rho: npt.NDArray[np.complex128],
    static: npt.NDArray[np.complex128],
    driven: list[tuple[int, Any, Any]],
    jumps: list[npt.NDArray[np.complex128]],
    decay: npt.NDArray[np.complex128],
    t0: float,
    t1: float,
    first: float,
    cycle: float,
    grid: float,
    rtol: float = RTOL,
    atol: float = ATOL,
) -> tuple[npt.NDArray[np.complex128], float]:
    """*rho* from *t0* toward *t1* under ``static + sum_k c_k(t) op_k``
    (each driven term's callback times its operator) and the jumps, in
    adaptive Dormand-Prince steps; *first*: the first step's length,
    *cycle*: the clock cycle (ns), *grid*: the fixed RK4 step.

    Adaptive steps run only while they cost less than fixed RK4 steps
    would over the time they cover (``_RK4_EVALUATIONS`` per step of
    *grid*), over their last ``_WINDOW`` accepted steps: once they cost
    more, they go on only to the next point of the
    fixed grid (``t0 + k * grid``) and stop there. Returns the state and
    the time it reached: *t1*, or that grid point, from which the caller
    takes fixed RK4 steps."""
    stack = np.stack(jumps) if jumps else None
    adjoints = stack.conj().transpose(0, 2, 1) if stack is not None else None
    half_decay = 0.5 * decay if jumps else None
    terms = [(kind, params, op) for kind, params, op in driven]
    supports = [_propagate.support(params) for _, params, _ in terms]
    rates = [abs(float(params[9])) if len(params) > 9 else 0.0 for _, params, _ in terms]

    # Terms with one operator (every pulse of a line's quadrature) add into
    # one coefficient, as the fixed steps' do: a step's seven Hamiltonians
    # are one product of its coefficients with the distinct operators.
    rows: dict[bytes, int] = {}
    distinct: list[npt.NDArray[np.complex128]] = []
    row_of = []
    for _, _, op in terms:
        row = rows.setdefault(op.tobytes(), len(distinct))
        if row == len(distinct):
            distinct.append(op)
        row_of.append(row)
    operators = np.stack(distinct) if distinct else None
    row_index = np.asarray(row_of, dtype=np.intp)

    def generators(values: npt.NDArray[np.float64]) -> list[Any]:
        """The (a, b) of each of the seven stages of a step."""
        if operators is None:
            hs = np.broadcast_to(static, (7, *static.shape))
        else:
            summed = np.zeros((len(distinct), 7))
            np.add.at(summed, row_index, values)
            hs = np.tensordot(summed.T, operators, axes=1)
            hs += static
        a = -1j * hs
        b = 1j * hs
        if half_decay is not None:
            a -= half_decay
            b -= half_decay
        return list(zip(a, b, strict=True))

    def lindblad(r: Any, ab: Any) -> Any:
        a, b = ab
        out = a @ r
        out += r @ b
        if stack is not None:
            out += (stack @ r @ adjoints).sum(axis=0)
        return out

    def coefficients(t: float, h: float, active: list[int]) -> npt.NDArray[np.float64]:
        # The stages' times; the last two just inside the step, so that a
        # pulse that ends on its edge is seen, as _step_times does.
        inside = t + h - max(h * 1e-9, 8 * np.finfo(float).eps * max(1.0, abs(t + h)))
        times = [t + c * h for c in _C[:5]] + [inside, inside]
        values = np.zeros((len(terms), len(times)))
        for k in active:
            values[k] = np.asarray(evaluate_callback(terms[k][0], terms[k][1], times), dtype=float)
        return values

    edges = _edges(terms, t0, t1, cycle)
    t = t0
    h = first
    start = rho
    stop = t1
    used = 0
    recent: deque[tuple[int, float]] = deque(maxlen=_WINDOW)
    from .simulate import _bounded, _DivergedError

    in_a_row = 0
    with np.errstate(over="ignore", invalid="ignore"):
        for edge in edges:
            edge = min(edge, stop)
            if t >= stop - 1e-12 * max(1.0, abs(stop)):
                break
            active = [k for k, (lo, hi) in enumerate(supports) if lo < edge and hi > t]
            k1 = None
            while t < edge - 1e-12 * max(1.0, abs(edge)):
                h = min(h, edge - t)
                values = coefficients(t, h, active)
                # A quarter turn of each term that turns and is not zero on
                # the step (a coupling at strength 0 turns, but adds nothing).
                most = min(
                    (_QUARTER / rates[k] for k in active if rates[k] > 0.0 and values[k].any()),
                    default=math.inf,
                )
                if h > most:
                    h = most
                    values = coefficients(t, h, active)
                stages = generators(values)
                k = [lindblad(rho, stages[0]) if k1 is None else k1]
                for i in range(1, 7):
                    y = rho
                    for j, a in enumerate(_A[i]):
                        if a:
                            y = y + (h * a) * k[j]
                    if i == 6:
                        new = y
                    k.append(lindblad(y, stages[i]))
                used += 6 if k1 is not None else 7
                error = sum((h * e) * kj for e, kj in zip(_E, k, strict=True) if e)
                scale = atol + rtol * max(float(np.abs(rho).max()), float(np.abs(new).max()))
                err = float(np.abs(error).max()) / scale
                if not math.isfinite(err):
                    err = 1e10
                if err > 1.0:
                    # A step the estimate keeps refusing, or one so short
                    # that time no longer moves: the state diverges (or its
                    # error is not finite), as a fixed step's would.
                    in_a_row += 1
                    if in_a_row > _MOST_REFUSED or h <= _SHORTEST * max(1.0, abs(t)):
                        raise _DivergedError(h)
                else:
                    in_a_row = 0
                if err <= 1.0:
                    t += h
                    rho = new
                    k1 = k[6]
                    recent.append((used, h))
                    used = 0
                    if (
                        stop == t1
                        and len(recent) == _WINDOW
                        and sum(e for e, _ in recent)
                        > _RK4_EVALUATIONS * sum(s for _, s in recent) / grid
                    ):
                        # Dearer than fixed steps: on to the next grid point.
                        stop = min(t1, t0 + math.ceil((t - t0) / grid - 1e-9) * grid)
                        edge = min(edge, stop)
                factor = _GROW if err == 0.0 else _SAFETY * err**-0.2
                h *= min(_GROW, max(_SHRINK, factor))
            t = edge
    if not _bounded(rho, start):
        raise _DivergedError(h)
    return rho, stop
