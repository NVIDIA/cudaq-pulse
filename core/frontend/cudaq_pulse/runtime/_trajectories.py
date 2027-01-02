# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quantum trajectories: state vectors with quantum jumps in place of the
density matrix, for registers too large for it.

The density matrix of ``d`` levels holds ``d**2`` numbers; a trajectory
holds ``d``. The Lindblad equation that the dense stepper integrates,

    d rho / dt = -i [H, rho] + sum_c (c rho c^+ - {c^+ c, rho} / 2),

is the mean over trajectories of a state vector that evolves under the
no-jump Hamiltonian ``H_eff = H - (i / 2) sum_c c^+ c`` (which shrinks its
norm) and jumps, ``psi -> c psi / |c psi|``, at random times. The jump times
are drawn by the waiting-time method: a trajectory draws ``r`` uniform in
(0, 1) and jumps when its squared norm falls to ``r``, by channel ``c`` with
probability ``|c psi|**2 / sum_c |c psi|**2``; it is then normalized and
draws its next ``r``. This unravelling is exact: the only errors are the
integration of ``H_eff`` and the location of the time where the norm
crosses ``r``.

Integration follows the dense stepper's steps. A run of steps on which every
drive coefficient is constant (idle stretches, square pulses) is one
constant non-Hermitian generator: it is diagonalized once, every
trajectory crosses the whole run in one product, and the crossing time of a
trajectory that jumps is found by bisection on the exact norm. Steps on
which a coefficient varies are RK4 steps on the state vectors, with the
Hamiltonian at each step's start, middle and end as the dense stepper
takes it; the crossing time inside such a step is found by bisection on the
step's cubic Hermite interpolant, whose error is of the order of the step's
own (h**4 per jump), and the rest of the step after a jump is one RK4 step
with the coefficients interpolated through the three samples.

Each shot is one trajectory. Trajectory ``k`` draws its random numbers from
its own stream, ``SeedSequence(entropy, spawn_key=(k,))``, after its first
threshold and the draws of its initial pure state, which are row ``k`` of
the root stream's draws (one row per trajectory, its length set by the
start alone); so a trajectory's draws never depend on another trajectory,
on how many there are or on how they are grouped. Groups of trajectories are
sized from the register's dimension alone, and a group's starting states are
formed when the group runs: one group's states are held at a time.

A mixed start is drawn per trajectory without forming its pure states: a
level of a diagonal state, or, for a product of per-qudit populations (a
thermal register), a level of each qudit in turn.

Every mean a result gives states its error and the number of trajectories
that carry it, ``(sum x)**2 / sum x**2`` over the trajectories' values
``x`` measured from either end of their range (the smaller of the two): a
mean that a few trajectories set, as the population of a level only rare
jumps reach, carries few; the count is information only. Every stated
error is a bound at ``_CONFIDENCE`` for any distribution of the values in
their range: the larger distance from the mean to an end of the betting
interval (Waudby-Smith and Ramdas, "Estimating means of bounded random
variables by betting", JRSS-B 2023: the hedged capital with predictable
plug-in bets for a fixed count of trajectories, taken in their order). For
``n`` trajectories it is about the larger of 4.5 standard errors and
``log(2 / (1 - _CONFIDENCE)) / (_BET_CAP * n)`` (13.8 / n) of the range.
The second sets the error of a mean that a few trajectories set, as a level
only rare jumps reach: a bound that holds for any distribution states at
least ``log(1 / (1 - _CONFIDENCE)) / n`` (9.7 / n) there, since a value no
trajectory drew may be large.

A rare branch that no trajectory takes leaves no spread to see, so before
it runs a call is checked against the jump rates: one evolution without
jumps gives, for each jump operator, the probability that a trajectory's
first jump is by it within the window (its rate integrated along the
no-jump state). For a mixed start this evolution takes only the pure states
whose probability is above the negligible bound below; the probability of
the others is added to every error, as their branches can move a value in
[0, 1] by no more. A branch of probability ``q`` is resolved by ``n``
trajectories when, at ``_CONFIDENCE``, at least ``_EFFECTIVE`` of them take
it (``n * q`` at least the Poisson mean whose chance of fewer than
``_EFFECTIVE`` draws is ``1 - _CONFIDENCE``, 55.7). A branch whose
probability is at most ``1 / (2 * _EFFECTIVE * sqrt(n))``, a thirtieth of
the largest standard error a mean of ``n`` values in [0, 1] can have, may go
unresolved: its probability is added to every error the result states, for
the same reason. Any other branch refuses the call
by name, with the number of trajectories that resolves every branch.

At the end of a measurement each trajectory draws the measured qudit's level
from its own state's populations and is projected onto it. The projected
state keeps the squared norm it had: given that a trajectory has not jumped,
its threshold is uniform below that norm, whatever level it drew, so the wait
for its next jump goes on as if nothing had measured. The outcomes a
trajectory drew choose the arms of the branches that read them, and
trajectories on which the rest of the program is the same evolve together
(``simulate._retired``). The outcomes are the result's records, one row per
trajectory; its branches are the distinct rows, each with the fraction of
the trajectories that drew it.

The evolution without jumps that finds the rare branches goes through every
outcome, each projection scaled by the root of its probability. Its states
multiply with the measurements; one whose probability is below the negligible
bound goes on with the chance (its probability over the bound) that keeps
every mean, at the bound's weight, so there are never more than the
bound's reciprocal of them. A rare outcome itself refuses nothing: it is no
jump the program may miss but a value drawn, and the stated error of its
mean holds for any distribution.

Classical calls, the readout model, a program that both measures and takes
expectations, and the GPU backend are not taken yet: each is refused by name.
"""

from __future__ import annotations

import copy
import itertools
import math
import threading
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from .._errors import InvalidTypeError, InvalidValueError, UnsupportedError, _hide
from .._native._cudaq_pulse_native import evaluate_callback
from ..quantum_systems.models import OscillatorModel
from . import _propagate
from ._attributes import _level_attributes, _target_attributes
from .simulate import (
    Branch,
    Measurement,
    SimulationResult,
    _columns,
    _DivergedError,
    _initial_state,
    _interval_attributes,
    _kernel_numbered,
    _retired,
    _simulate_compiled,
    _step_range,
    _step_times,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import numpy.typing as npt

    from .simulate import _PathKey

# A group of trajectories holds at most this many amplitudes per array.
_GROUP_AMPLITUDES = 1 << 22

# Bisection on a crossing time stops at this fraction of the interval.
_BISECTION_STEPS = 52

# A diagonalization of a run's generator is used where its eigenvectors'
# condition number is below this; above, the run is stepped with RK4.
_MAX_CONDITION = 1e8

# The confidence of every bound a result of trajectories states and of the
# number of trajectories a call needs: that of four standard errors of a
# normal mean, two-sided (1 - 6.3e-5).
_CONFIDENCE = math.erf(4.0 / math.sqrt(2.0))

# A branch is resolved when this many trajectories take it.
_EFFECTIVE = 30

# A bet of the betting interval risks at most this share of the capital
# (Waudby-Smith and Ramdas 2023, their c); its ends are found to this
# fraction of their distance from the mean, in at most this many steps.
_BET_CAP = 0.75
_ROOT_TOLERANCE = 1e-4
_ROOT_STEPS = 100

# The betting interval takes the columns of a result in groups that hold
# about this many bytes at once.
_ESTIMATE_BYTES = 1 << 26

# A constant run is exact (one diagonalization of its dim x dim generator,
# shared by every trajectory and every run of equal coefficients) up to this
# dimension; above, RK4 steps.
_EXACT_RUNS_UP_TO = 2048

# A result forms its density matrix (dim**2 numbers) up to this dimension.
_DENSITY_UP_TO = 2048

# H_eff may be applied as one dense matrix (one per driven row held, dim**2
# numbers each) up to this dimension; above, mode by mode.
_DENSE_UP_TO = 128


class _TrajectoryOscillatorModel(OscillatorModel):
    """``OscillatorModel`` that simulates a register larger than
    ``dense_up_to`` (its dimension, the product of its levels) by
    trajectories, and smaller ones with the dense stepper."""

    __slots__ = ("_dense_up_to",)
    _dense_up_to: int

    def __init__(self, levels: dict[int, int] | None = None, dense_up_to: int = 512) -> None:
        super().__init__(levels)
        if dense_up_to.__class__ is not int or dense_up_to < 0:
            raise InvalidValueError(f"dense_up_to must be an int of 0 or more, got {dense_up_to!r}")
        object.__setattr__(self, "_dense_up_to", dense_up_to)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_dense_up_to":
            raise AttributeError(f"{type(self).__name__} is read-only")
        super().__setattr__(name, value)

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (dict(self._levels) or None, self._dense_up_to)

    def __eq__(self, other: object) -> bool:
        return super().__eq__(other) and other._dense_up_to == self._dense_up_to  # type: ignore[attr-defined]

    def __hash__(self) -> int:
        return hash((super().__hash__(), self._dense_up_to))

    def __repr__(self) -> str:
        own = f"levels={dict(self._levels)!r}, " if self._levels else ""
        return f"{type(self).__name__}({own}dense_up_to={self._dense_up_to})"

    def _keeps_iq(self, compiled: Any, target: Any, levels: Any) -> bool:
        # Trajectories keep no paths' ends for IQ points; the dense stepper does.
        dims, _ = _level_attributes(target, compiled.qudits, levels)
        return math.prod(dims) <= self._dense_up_to

    def _simulate(self, compiled: Any, target: Any, **options: Any) -> SimulationResult:
        dims, _ = _level_attributes(target, compiled.qudits, options["levels"])
        if math.prod(dims) <= self._dense_up_to:
            return _simulate_compiled(compiled, target, **options)
        return simulate_trajectories(compiled, target, **options)


class _TrajectoryResult(SimulationResult):
    """A ``SimulationResult`` of trajectories: its state is the mean of the
    trajectories' projectors, formed when first read and only for a
    register of at most ``_DENSITY_UP_TO`` levels; level populations are
    the means of the trajectories' own, each with its stated error."""

    # The sum over trajectories of their final projectors (dim x dim), kept
    # where the density matrix may be formed.
    _projectors: npt.NDArray[np.complex128] | None = None
    _trajectories: int = 0
    _populations: list[npt.NDArray[np.float64]]
    # The probability of the branches left unresolved, added to every error.
    _unresolved: float = 0.0
    # Per jump operator, the probability that a trajectory's first jump is by it.
    _branches: list[float]
    # Per trajectory, its jumps in time order: (time in ns, jump operator).
    _jumps: list[list[tuple[float, int]]]
    # Of a program that measures, the trajectories' final states (dim x
    # trajectories), where one group held them all: what post-selection
    # forms a density matrix from.
    _finals: npt.NDArray[np.complex128] | None = None

    @property
    def density_matrix(self) -> npt.NDArray[np.complex128]:
        rho: npt.NDArray[np.complex128] | None = self.__dict__.get("_density")
        if rho is None:
            projectors = self._projectors
            if projectors is None and self._finals is not None:
                projectors = self._finals @ self._finals.conj().T
            if projectors is None:
                dim = math.prod(self.dims)
                if dim <= _DENSITY_UP_TO:
                    raise UnsupportedError(
                        f"this post-selection of a result of trajectories holds no density "
                        f"matrix: the trajectories' states, on a register of {dim} levels, "
                        "were more than a result keeps; read level_populations(), which the "
                        f"trajectories give without it, or take at most "
                        f"{_GROUP_AMPLITUDES // dim} shots"
                    )
                raise UnsupportedError(
                    f"this result of {self._trajectories} trajectories on a register of {dim} "
                    f"levels holds no density matrix ({dim}**2 numbers, above the "
                    f"{_DENSITY_UP_TO}**2 it forms); read level_populations(), which the "
                    "trajectories give without it"
                )
            rho = self.__dict__["_density"] = projectors / self._trajectories
        return rho

    @density_matrix.setter
    def density_matrix(self, value: npt.NDArray[np.complex128] | None) -> None:
        self.__dict__["_density"] = value

    def level_populations(self, qudit: Any = None) -> list[float]:
        return [float(p) for p in self._populations[self._mode(qudit)].mean(axis=0)]

    def postselect(self, keep: Any, /) -> SimulationResult:
        if not callable(keep):
            raise InvalidTypeError(
                "postselect() takes a function of a branch that returns True to keep it, "
                f"got {type(keep).__name__}"
            )
        kept = [bool(keep(branch)) for branch in self.branches]
        if all(kept):
            return copy.copy(self)
        if not any(kept):
            raise InvalidValueError(
                f"the test keeps none of the {len(kept)} branches; nothing is left to post-select"
            )
        # More than one branch: a program that measured, whose branches are
        # the distinct rows of its records.
        assert self.records is not None
        levels = {b.levels for b, k in zip(self.branches, kept, strict=True) if k}
        chosen = np.array([tuple(row) in levels for row in self.records.tolist()], dtype=bool)
        count = int(chosen.sum())
        accepted = count / self._trajectories
        records = self.records[chosen]
        out = _TrajectoryResult(
            density_matrix=None,  # type: ignore[arg-type]
            dims=self.dims,
            qudits=self.qudits,
            measurements=self.measurements,
            branches=[
                replace(b, probability=b.probability / accepted)
                for b, k in zip(self.branches, kept, strict=True)
                if k
            ],
            records=records,
            times_ns=self.times_ns,
            acceptance=self.acceptance * accepted,
            true_records=records,
        )
        out._trajectories = count
        out._populations = [per[chosen] for per in self._populations]
        # The unresolved branches may all lie among the kept ones.
        out._unresolved = min(1.0, self._unresolved / accepted)
        out._branches = self._branches
        out._jumps = [taken for taken, k in zip(self._jumps, chosen, strict=True) if k]
        out._finals = None if self._finals is None else self._finals[:, chosen]
        if "_model" in vars(self):
            vars(out)["_model"] = vars(self)["_model"]
        return out

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(trajectories={self._trajectories}, dims={self.dims}, "
            f"qudits={self.qudits}, times_ns={self.times_ns})"
        )

    def _level_populations_with_errors(
        self, qudit: Any = None
    ) -> tuple[list[float], list[float], list[float]]:
        """The mean over trajectories of each level population of *qudit*,
        its stated error and the number of trajectories that carry it
        (``_values``)."""
        means, errors, counts = self._values(self._populations[self._mode(qudit)])
        return means.tolist(), errors.tolist(), counts.tolist()

    def _values(
        self, per: npt.NDArray[np.float64], low: float = 0.0, high: float = 1.0
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """The mean of per-trajectory values *per* (one row per trajectory)
        that lie in [*low*, *high*], its stated error and the number of
        trajectories that carry it, each of the shape of a row: see the
        module's text. The error is NaN for one trajectory."""
        return _estimate(per, low, high, self._unresolved * (high - low))


def _estimate(
    per: npt.NDArray[np.float64],
    low: float | npt.NDArray[np.float64],
    high: float | npt.NDArray[np.float64],
    floor: float | npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Per column of *per* (one row per trajectory, values in [*low*,
    *high*], each a number or one per column): the mean, its stated error
    and the number of trajectories that carry it. The error is the larger
    distance from the mean to an end of the betting interval at
    ``_CONFIDENCE`` (``_lowest_mean``), plus *floor*; NaN for one
    trajectory. Columns are taken in groups of about ``_ESTIMATE_BYTES``."""
    n, cols = per.shape
    means: npt.NDArray[np.float64] = per.mean(axis=0)
    lows = np.broadcast_to(np.asarray(low, dtype=np.float64), (cols,))
    highs = np.broadcast_to(np.asarray(high, dtype=np.float64), (cols,))
    floors = np.broadcast_to(np.asarray(floor, dtype=np.float64), (cols,))
    counts = np.empty(cols)
    errors = np.full(cols, math.nan)
    # About eight arrays of n numbers per column are held at once.
    group = max(1, _ESTIMATE_BYTES // (64 * n))
    for start in range(0, cols, group):
        at = slice(start, start + group)
        part, lo, hi = per[:, at], lows[at], highs[at]
        counts[at] = np.minimum(_carried(part - lo), _carried(hi - part))
        if n < 2:
            continue
        span = hi - lo
        y = np.clip((part - lo) / span, 0.0, 1.0)
        # The upper end of the interval of y is one less the lower end of 1 - y.
        k = y.shape[1]
        ends = _lowest_mean(y)
        centre = y.mean(axis=0)
        reach = np.maximum(centre - ends[:k], (1.0 - ends[k:]) - centre)
        errors[at] = np.maximum(reach, 0.0) * span + floors[at]
    return means, errors, counts


def _lowest_mean(y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Per column of *y* (values in [0, 1], one row per trajectory in the
    order they were drawn) and then per column of ``1 - y``, the lower end
    of the betting interval at ``_CONFIDENCE`` (Waudby-Smith and Ramdas
    2023, the hedged capital with predictable plug-in bets for a fixed
    count): the least m at which the capital
    ``prod_t (1 + min(lambda_t, c / m) (y_t - m))`` stays below
    ``2 / alpha``. The capital falls as m grows, so the end is one root;
    the value given is the side of it the capital reaches ``2 / alpha``
    at, never inside the interval. A column and its complement take the
    same bets, ``lambda_t``, as their spreads are the same."""
    n, half = y.shape
    cols = 2 * half
    target = math.log(2.0 / (1.0 - _CONFIDENCE))
    t = np.arange(1.0, n + 1.0)
    # One row per column, y's then 1 - y's: the sums run along contiguous rows.
    values = np.empty((cols, n))
    values[:half] = y.T
    np.subtract(1.0, values[:half], out=values[half:])
    # The bet on trajectory t takes the spread of those before it.
    bets = np.cumsum(values[:half], axis=1)
    bets += 0.5
    bets /= t + 1.0
    np.subtract(values[:half], bets, out=bets)
    bets **= 2
    bets[:, 1:] = np.cumsum(bets[:, :-1], axis=1)
    bets[:, 0] = 0.0
    bets += 0.25
    bets[:, 1:] /= t[:-1] + 1.0
    np.divide(2.0 * target / n, bets, out=bets)
    np.sqrt(bets, out=bets)

    def excess(m: npt.NDArray[np.float64], at: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        # log capital at m, less log(2 / alpha), for the columns *at*.
        with np.errstate(divide="ignore"):
            cap = (_BET_CAP / m)[:, None]
        work = values[at]
        work -= m[:, None]
        bet = bets[at % half]
        np.minimum(bet, cap, out=bet)
        work *= bet
        np.log1p(work, out=work)
        out: npt.NDArray[np.float64] = work.sum(axis=1) - target
        return out

    # Two first guesses near the end, from the interval's width where the
    # values spread (sqrt(2 log(2 / alpha) / n) standard deviations) and
    # where a few set the mean (log(2 / alpha) / (c n)). Each column's
    # bracket, excess(a) >= 0 > excess(b), is the closest that the guesses, 0
    # and 1 give; the capital at 1 is at most 1, so excess(1) <= -log(2 / alpha).
    centre = values.mean(axis=1)
    width = np.sqrt(2.0 * target / n * values.var(axis=1)) + target / (_BET_CAP * n)
    every = np.arange(cols)
    outer = np.maximum(centre - 0.75 * width, 0.0)
    inner = np.maximum(centre - 0.55 * width, 0.0)
    f_outer, f_inner = excess(outer, every), excess(inner, every)
    a = np.where(f_inner >= 0.0, inner, np.where(f_outer >= 0.0, outer, 0.0))
    fa = np.where(f_inner >= 0.0, f_inner, np.where(f_outer >= 0.0, f_outer, np.nan))
    b = np.where(f_outer < 0.0, outer, np.where(f_inner < 0.0, inner, 1.0))
    fb = np.where(f_outer < 0.0, f_outer, np.where(f_inner < 0.0, f_inner, -target))
    # Where both guesses are in the interval, the capital at 0 decides.
    low = np.flatnonzero(np.isnan(fa))
    if low.size:
        fa[low] = excess(np.zeros(low.size), low)
    end = np.zeros(cols)
    # Where the capital at 0 stays below the target, 0 is in the interval.
    live = every[fa >= 0.0]
    a, fa, b, fb, centre = a[live], fa[live], b[live], fb[live], centre[live]
    # The secant through the last two points taken (the guesses first),
    # kept inside the bracket; a step that would leave it bisects. A column
    # is done when its bracket is within the tolerance, or when the secant
    # puts the end within it of a. Each point is taken half the tolerance
    # below the secant's, so that a converged one lands on the side of a.
    p, fp = inner[live], f_inner[live]
    q, fq = outer[live], f_outer[live]
    for _ in range(_ROOT_STEPS):
        if live.size == 0:
            break
        with np.errstate(divide="ignore", invalid="ignore"):
            m = p - fp * (p - q) / (fp - fq)
        inside = (m >= a) & (m < b)
        tolerance = _ROOT_TOLERANCE * np.abs(centre - a) + 1e-15
        done = (b - a <= tolerance) | (inside & (m - a <= tolerance))
        end[live[done]] = a[done]
        keep = ~done
        live, centre, m, inside = live[keep], centre[keep], m[keep], inside[keep]
        a, fa, b, fb = a[keep], fa[keep], b[keep], fb[keep]
        p, fp, q, fq = p[keep], fp[keep], q[keep], fq[keep]
        if live.size == 0:
            break
        m = m - 0.5 * _ROOT_TOLERANCE * np.abs(centre - m)
        m = np.where(inside & (m > a), m, 0.5 * (a + b))
        fm = excess(m, live)
        above = fm >= 0.0
        a, fa = np.where(above, m, a), np.where(above, fm, fa)
        b, fb = np.where(above, b, m), np.where(above, fb, fm)
        q, fq, p, fp = p, fp, m, fm
    end[live] = a
    return end


def _carried(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """``(sum x)**2 / sum x**2`` over the rows of *x* (values of 0 or
    more): n when every row gives the same value, 1 when one gives it all,
    0 when none gives any."""
    total = x.sum(axis=0)
    squares = (x * x).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out: npt.NDArray[np.float64] = np.where(squares > 0, total * total / squares, 0.0)
    return out


def _reach() -> float:
    """The Poisson mean at which fewer than ``_EFFECTIVE`` draws have
    probability ``1 - _CONFIDENCE`` (55.7): a branch of probability q is
    resolved by n trajectories when n * q is at least this."""
    miss = 1.0 - _CONFIDENCE
    lo, hi = float(_EFFECTIVE), 10.0 * _EFFECTIVE
    for _ in range(_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        term = total = math.exp(-mid)
        for k in range(1, _EFFECTIVE):
            term *= mid / k
            total += term
        if total > miss:
            lo = mid
        else:
            hi = mid
    return hi


def _negligible(n: int) -> float:
    """The probability up to which a branch may go unresolved by *n*
    trajectories: a thirtieth of the largest standard error of a mean of *n*
    values in [0, 1]."""
    return 1.0 / (2.0 * _EFFECTIVE * math.sqrt(n))


def _unresolved(n: int, probabilities: list[float], names: list[str]) -> float:
    """The total probability of the branches *n* trajectories may leave
    unresolved; refuses *n* when another branch is not resolved, naming the
    number of trajectories that resolves every branch and the jump that
    sets it."""
    reach = _reach()

    def fine(q: float, m: int) -> bool:
        return q * m >= reach or q <= _negligible(m)

    need, first, setter = n, -1, -1
    while True:
        open_ = [c for c, q in enumerate(probabilities) if not fine(q, need)]
        if not open_:
            break
        # More trajectories state smaller errors, under which rarer
        # branches count: the count grows until every branch is fine.
        setter = min(open_, key=lambda c: probabilities[c])
        first = setter if first < 0 else first
        need = max(need, math.ceil(reach / probabilities[setter]))
    if setter >= 0:
        q = probabilities[setter]
        then = f", which a branch of probability {q:.2g} ({names[setter]}) sets"
        if setter == first:
            then = ""
        raise InvalidValueError(
            f"{n} trajectories cannot resolve a branch of probability "
            f"{probabilities[first]:.2g} ({names[first]}); use at least {need}{then}"
        )
    return sum(q for q in probabilities if q * n < reach)


def _device() -> Any:
    """CuPy, which holds the state vectors of trajectories on a GPU."""
    try:
        import cupy
    except ImportError:
        raise UnsupportedError(
            "this register is simulated by trajectories, which the GPU backend runs with "
            "CuPy: install cupy-cuda12x or cupy-cuda13x to match your CUDA, or simulate "
            "with backend='cpu'"
        ) from None
    return cupy


def simulate_trajectories(
    compiled: Any,
    target: Any,
    *,
    levels: int | dict[int, int] | None,
    initial_state: npt.ArrayLike | None,
    shots_count: int | None,
    seed: int | None,
    backend: str,
    t_start: float,
    t_end: float | None,
    dt_ns: float,
    integrator: str,
    clock_ghz: float,
    dephasing: str = "t2_star",
    handlers: Any = None,
    readout: str = "ideal",
    latency_branching: bool = False,
    sampled: bool = False,
    taken: dict[str, Any] | None = None,
    mapping: Any = None,
) -> SimulationResult:
    """Simulate *compiled* on *target* with ``shots_count`` trajectories.

    *taken*, given by ``runtime._expectations`` for a program that takes
    expectations, receives each trajectory's value of each and what the
    result states of them. *mapping*, given by ``runtime._coupled`` for a
    program that holds a coupling line, wraps the module in one that maps
    the pulses on its coupling lines."""
    device = None if backend == "cpu" else _device()
    if getattr(compiled, "classical", ()):
        raise UnsupportedError(
            "this register is simulated by trajectories, which do not take classical "
            "calls yet; a program with calls is simulated on a register small enough for "
            "the density matrix"
        )
    if readout != "ideal":
        raise UnsupportedError(
            f"this register is simulated by trajectories, which do not take readout="
            f"{readout!r} yet; simulate it with readout='ideal'"
        )
    if shots_count is None:
        raise InvalidValueError(
            "this register is simulated by trajectories, one per shot; pass shots_count"
        )
    arguments = list(compiled.arguments)
    for v in arguments:
        if v.__class__ is not float and v.__class__ is not int or v - v != 0.0:
            arguments = compiled._checked_arguments()
            break
    if compiled.waits:
        module = compiled._concrete()
    elif compiled.carriers:
        from .._programs import _placement

        module = _placement(compiled) if compiled.arguments else compiled._concrete()
    else:
        module = compiled._module
    lock = compiled._lock
    if mapping is not None:
        if arguments:
            # A pulse's samples are read from its waveform's values: the
            # program with its float arguments substituted.
            module, arguments = compiled._concrete(), []
    if compiled.runtime_selects and taken is None:
        # As the dense stepper does: on a copy, each op that reads a value
        # measurements select runs in both arms of an if on them.
        module = module.resolve_selects()
        lock = threading.RLock()
    if mapping is not None:
        module = mapping(module)
    qudits = compiled.qudits
    if not qudits:
        raise InvalidValueError("the program uses no qudits; there is nothing to simulate")
    dims, level_fields = _level_attributes(target, qudits, levels)
    base = _target_attributes(
        target,
        qudits,
        integrator=integrator,
        dephasing=dephasing,
        levels=level_fields,
        module=module,
    )
    if t_end is None:
        from .._loops import Schedule
        from ..compiler import _LISTED_EVENTS, ScheduledEvent

        events = module.event_tree(_LISTED_EVENTS)
        if events.__class__ is list:
            latest = max(
                (
                    start + length
                    for _, _, _, start, length in events
                    if start is not None and length is not None
                ),
                default=0,
            )
        else:
            end = Schedule(events[0], ScheduledEvent).latest_end(timed_only=True)
            assert end is not None
            latest = end
        t_end = latest / clock_ghz
    if t_end < t_start:
        raise InvalidValueError(f"t_end ({t_end}) must not precede t_start ({t_start})")
    found = module.next_measurement([]) if taken is None else module.expectation_stops([])
    measures = found is not None and found[4] <= t_end
    if taken is not None and (measures or compiled.runtime_selects):
        raise UnsupportedError(
            "this register is simulated by trajectories, which do not take measurements "
            "in a program that takes expectations yet; simulate a program without readouts "
            "or without expectations, or a register small enough for the density matrix"
        )

    dim = math.prod(dims)
    if initial_state is None:
        start = _thermal_start(target, qudits, dims, dim)
    else:
        # One decomposition of a density matrix checks it and gives its
        # eigenvectors.
        decomposed: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.complex128]]] = []
        start = _Start.of(_initial_state(initial_state, dim, decomposed), *decomposed)

    sequence = np.random.SeedSequence(seed)
    if measures:
        return _simulate_measuring(
            _Paths(
                module,
                arguments,
                "{" + base + "}",
                lock,
                dims,
                qudits,
                (t_start, t_end),
                dt_ns,
                None if mapping is None else 1.0 / clock_ghz,
                sequence,
                device,
            ),
            start,
            shots_count,
            target,
        )
    steps = max(1, math.ceil((t_end - t_start) / dt_ns - 1e-9))
    with lock:
        module.set_attributes("{" + base + "}", _interval_attributes([], t_start, t_end, steps))
        _, hamiltonian, collapse, *_ = module.operator_program(arguments)
        if mapping is not None:
            from ._coupled import mapped_step

            step = mapped_step(module.fastest, dt_ns, 1.0 / clock_ghz, t_start, t_end)
            if step != dt_ns:
                dt_ns, steps = step, max(1, math.ceil((t_end - t_start) / step - 1e-9))
                module.set_attributes(
                    "{" + base + "}", _interval_attributes([], t_start, t_end, steps)
                )
                _, hamiltonian, collapse, *_ = module.operator_program(arguments)
    operators = _Operators(dims, hamiltonian, collapse, t_start, t_end)
    names = [_jump_name(f, qudits, target) for _, _, _, _, f in collapse]

    unravel = _Unravelling(operators, t_start, t_end, steps, sequence, device)
    totals = np.zeros(len(collapse))
    left_out = start.branch_starts(
        _negligible(shots_count),
        max(1, _GROUP_AMPLITUDES // dim),
        lambda columns: unravel.first_jumps(columns, totals),
    )
    branches = [float(q) for q in totals]
    unresolved = _unresolved(shots_count, branches, names) + left_out
    if taken is None:
        populations, projectors = unravel.run(start, shots_count, dim <= _DENSITY_UP_TO)
    else:
        populations, projectors = _run_taking(
            unravel,
            operators,
            (t_start, t_end, dt_ns),
            start,
            shots_count,
            dim <= _DENSITY_UP_TO,
            taken,
            (module, getattr(qudits, "returns", None), qudits, dims, clock_ghz, unresolved),
        )
    result = _TrajectoryResult(
        density_matrix=None,  # type: ignore[arg-type]
        dims=dims,
        qudits=qudits,
        measurements=[],
        branches=[Branch((), 1.0)],
        records=np.zeros((shots_count, 0), dtype=np.int64),
        times_ns=(t_start, t_end),
    )
    result._projectors = projectors
    result._trajectories = shots_count
    result._populations = populations
    result._unresolved = unresolved
    result._branches = branches
    result._jumps = unravel.log
    return result


class _Paths:
    """A program that measures, over a window, as stretches between its
    measurements: a path of outcomes (entries ``(readout, *iteration,
    level)``, as the module reads them) says which arms its branches take and
    so when it next measures and what it plays until then."""

    def __init__(
        self,
        module: Any,
        arguments: list[Any],
        base: str,
        lock: Any,
        dims: tuple[int, ...],
        qudits: tuple[int, ...],
        window: tuple[float, float],
        dt_ns: float,
        cycle_ns: float | None,
        sequence: np.random.SeedSequence,
        device: Any = None,
    ) -> None:
        self.device = device
        self.module = module
        self.arguments = arguments
        self.base = base
        self.lock = lock
        self.dims = dims
        self.dim = math.prod(dims)
        self.qudits = qudits
        self.mode = {q: i for i, q in enumerate(qudits)}
        self.window = window
        self.dt_ns = dt_ns
        # The program's cycle, given for a program whose pulses on coupling
        # lines are mapped: a stretch may shorten the step for one.
        self.cycle_ns = cycle_ns
        self.sequence = sequence
        self.joinable = not module.tones_on_branches()
        with lock:
            self.collapse = self._lower((), window[0], window[0], 1)[2]
        self._next: dict[_PathKey, Any] = {}
        # Stretches are kept for the next group of trajectories, as many as
        # hold about a group's amplitudes in one diagonalization each.
        self._stretches: dict[tuple[_PathKey, float, float], _Unravelling] = {}
        self._most = max(1, _GROUP_AMPLITUDES // min(self.dim, _EXACT_RUNS_UP_TO) ** 2)

    def _lower(self, path: _PathKey, t0: float, t1: float, steps: int) -> Any:
        entries = [list(entry) for entry in path]
        self.module.set_attributes(self.base, _interval_attributes(entries, t0, t1, steps))
        return self.module.operator_program(self.arguments)

    def next_measurement(self, path: _PathKey) -> Any:
        """The next measurement of *path* that ends in the window, or None."""
        if path not in self._next:
            found = self.module.next_measurement([list(entry) for entry in path])
            self._next[path] = None if found is None or found[4] > self.window[1] else found
        return self._next[path]

    def stretch(self, path: _PathKey, t0: float, t1: float) -> _Unravelling:
        """The generator of *path* from *t0* to *t1*, and its steps."""
        key = (path, t0, t1)
        kept = self._stretches.get(key)
        if kept is not None:
            return kept
        step = self.dt_ns
        steps = max(1, math.ceil((t1 - t0) / step - 1e-9))
        with self.lock:
            _, hamiltonian, collapse, *_ = self._lower(path, t0, t1, steps)
            if self.cycle_ns is not None:
                from ._coupled import mapped_step

                step = mapped_step(self.module.fastest, step, self.cycle_ns, t0, t1)
                if step != self.dt_ns:
                    steps = max(1, math.ceil((t1 - t0) / step - 1e-9))
                    _, hamiltonian, collapse, *_ = self._lower(path, t0, t1, steps)
        operators = _Operators(self.dims, hamiltonian, collapse, t0, t1)
        if len(self._stretches) >= self._most:
            del self._stretches[next(iter(self._stretches))]
        made = self._stretches[key] = _Unravelling(
            operators, t0, t1, steps, self.sequence, self.device
        )
        return made

    def walk(
        self,
        psi: npt.NDArray[np.complex128],
        which: npt.NDArray[np.int64],
        cross: Callable[..., npt.NDArray[np.complex128]],
        split: Callable[..., Iterator[tuple[int, Any, Any]]],
    ) -> Iterator[tuple[npt.NDArray[np.int64], npt.NDArray[np.complex128]]]:
        """The columns of *psi* (numbered *which*) from the window's start to
        its end, in the parts that end together: *cross* takes a part
        through a stretch, and *split* gives, at a measurement, the
        projected columns of each outcome that go on."""
        t_start, t_end = self.window
        waiting: dict[tuple[_PathKey, float], list[tuple[Any, Any]]]
        waiting = {((), t_start): [(which, psi)]}
        del which, psi
        while waiting:
            # The earliest first: the columns that join a path are there
            # when it goes on.
            path, t = key = min(waiting, key=lambda k: k[1])
            parts = waiting.pop(key)
            if len(parts) == 1:
                members, columns = parts[0]
            else:
                members = np.concatenate([m for m, _ in parts])
                columns = np.concatenate([c for _, c in parts], axis=1)
            del parts
            found = self.next_measurement(path)
            end = t_end if found is None else max(found[4], t)
            if end > t:
                columns = cross(self.stretch(path, t, end), columns, members)
            if found is None:
                yield members, columns
                continue
            index, iteration = found[0], tuple(found[1])
            for level, m, c in split(found, columns, members):
                taken = (*path, (index, *iteration, level))
                joined = _retired(self.module, taken, end, self.joinable)
                if joined != taken and self.next_measurement(joined) != self.next_measurement(
                    taken
                ):
                    joined = taken
                waiting.setdefault((joined, end), []).append((m, c))

    def weights(
        self, psi: npt.NDArray[np.complex128], qudit: int
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
        """The squared norm of each column of *psi* on each level of *qudit*
        (levels x columns), and the level of each row of *psi*."""
        mode = self.mode[qudit]
        d, below = self.dims[mode], math.prod(self.dims[:mode])
        squared = (psi.real**2 + psi.imag**2).reshape(-1, d, below, psi.shape[1])
        return squared.sum(axis=(0, 2)), np.arange(self.dim) // below % d


def _first_jumps_through(
    paths: _Paths,
    psi: npt.NDArray[np.complex128],
    totals: npt.NDArray[np.float64],
    bound: float,
    rng: np.random.Generator,
) -> None:
    """``_Unravelling.first_jumps`` through the measurements of *paths*: the
    columns follow every outcome, those of a squared norm below *bound* by a
    draw of *rng* that keeps each mean (see the module's text)."""

    def split(found: Any, columns: Any, members: Any) -> Iterator[tuple[int, Any, Any]]:
        weights, level_of = paths.weights(columns, found[2])
        for level, weight in enumerate(weights):
            scale = np.where(weight >= bound, 1.0, 0.0)
            small = np.flatnonzero((weight > 0.0) & (weight < bound))
            drawn = small[rng.random(small.size) * bound < weight[small]]
            scale[drawn] = np.sqrt(bound / weight[drawn])
            on = np.flatnonzero(scale)
            if on.size:
                yield (
                    level,
                    members[on],
                    np.where((level_of == level)[:, None], columns[:, on] * scale[on], 0.0),
                )

    def cross(stretch: _Unravelling, columns: Any, _: Any) -> Any:
        return stretch.first_jumps(columns, totals)

    for _ in paths.walk(psi, np.arange(psi.shape[1]), cross, split):
        pass


def _simulate_measuring(paths: _Paths, start: _Start, n: int, target: Any) -> _TrajectoryResult:
    """``simulate_trajectories`` of a program that measures."""
    dims, dim, qudits = paths.dims, paths.dim, paths.qudits
    group = max(1, _GROUP_AMPLITUDES // dim)
    names = [_jump_name(f, qudits, target) for _, _, _, _, f in paths.collapse]
    totals = np.zeros(len(names))
    bound = max(_negligible(n), 1.0 / group)
    # A stream of its own, that no trajectory's (k,) is.
    follows = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence(paths.sequence.entropy, spawn_key=(0, 0)))
    )

    def look(columns: npt.NDArray[np.complex128]) -> None:
        if names:
            _first_jumps_through(paths, columns, totals, bound, follows)

    left_out = start.branch_starts(_negligible(n), group, look)
    branches = [float(q) for q in totals]
    unresolved = _unresolved(n, branches, names) + left_out

    draws = _Draws(paths.sequence, start, n)
    populations = [np.empty((n, d)) for d in dims]
    keep = dim <= _DENSITY_UP_TO
    projectors = np.zeros((dim, dim), dtype=np.complex128) if keep else None
    finals = np.empty((dim, n), dtype=np.complex128) if keep and n <= group else None
    seen: dict[tuple[int, tuple[int, ...]], Measurement] = {}
    levels: dict[tuple[int, tuple[int, ...]], npt.NDArray[np.int64]] = {}

    def cross(stretch: _Unravelling, columns: Any, members: Any) -> Any:
        draws.give(stretch)
        return stretch._group(columns, members)

    def split(found: Any, columns: Any, members: Any) -> Iterator[tuple[int, Any, Any]]:
        index, iteration, qudit, begins, ends = found
        key = (index, tuple(iteration))
        seen[key] = Measurement(index, tuple(iteration), qudit, begins, ends)
        weights, level_of = paths.weights(columns, qudit)
        u = np.array([draws.stream(k).random() for k in members.tolist()])
        cumulative = np.cumsum(weights, axis=0)
        norms = cumulative[-1]
        # The first level past the draw has weight. A draw that rounds up to
        # the whole norm takes the last level that has.
        outcome = np.sum(cumulative <= u * norms, axis=0)
        over = np.flatnonzero(outcome == len(weights))
        outcome[over] = len(weights) - 1 - np.argmax(weights[::-1, over] > 0.0, axis=0)
        levels.setdefault(key, np.full(n, -1, dtype=np.int64))[members] = outcome
        for level in np.unique(outcome).tolist():
            on = np.flatnonzero(outcome == level)
            # Onto the level, at the squared norm the column had.
            scale = np.sqrt(norms[on] / weights[level, on])
            yield (
                level,
                members[on],
                np.where((level_of == level)[:, None], columns[:, on] * scale, 0.0),
            )

    for lo in range(0, n, group):
        hi = min(n, lo + group)
        begun = start.columns(draws.picks[lo:hi], hi - lo)
        for members, psi in paths.walk(begun, np.arange(lo, hi), cross, split):
            out = _tallied(psi, members, dims, populations, projectors)
            if finals is not None:
                finals[:, members] = out
        del begun

    measurements, column = _columns(_kernel_numbered(paths.module, seen))
    records = np.full((n, len(measurements)), -1, dtype=np.int64)
    for key, drawn in levels.items():
        took = drawn >= 0
        records[took, column[key]] = drawn[took]
    rows, counts = np.unique(records, axis=0, return_counts=True)
    result = _TrajectoryResult(
        density_matrix=None,  # type: ignore[arg-type]
        dims=dims,
        qudits=qudits,
        measurements=measurements,
        branches=[
            Branch(tuple(row), count / n)
            for row, count in zip(rows.tolist(), counts.tolist(), strict=True)
        ],
        records=records,
        times_ns=paths.window,
        true_records=records,
    )
    result._projectors = projectors
    result._finals = finals
    result._trajectories = n
    result._populations = populations
    result._unresolved = unresolved
    result._branches = branches
    result._jumps = draws.log
    return result


class _Draws:
    """What *n* trajectories draw and log, shared by the windows they cross:
    each one's threshold, start, stream and jumps."""

    def __init__(self, sequence: np.random.SeedSequence, start: _Start, n: int) -> None:
        self.sequence = sequence
        root = np.random.Generator(np.random.PCG64(sequence))
        # Row k is trajectory k's: its first threshold, then its start's draws.
        draws = root.random((n, 1 + start.draws))
        self.thresholds = np.ascontiguousarray(draws[:, 0])
        self.picks = start.picks(draws[:, 1:])
        self.streams: dict[int, np.random.Generator] = {}
        self.log: list[list[tuple[float, int]]] = [[] for _ in range(n)]

    def give(self, unit: _Unravelling) -> None:
        """Have *unit* draw from these and log to them."""
        unit.streams = self.streams
        unit.thresholds = self.thresholds
        unit.log = self.log

    def stream(self, k: int) -> np.random.Generator:
        """Trajectory *k*'s own stream."""
        return _stream(self.streams, self.sequence, k)


def _stream(
    streams: dict[int, np.random.Generator], sequence: np.random.SeedSequence, k: int
) -> np.random.Generator:
    """Trajectory *k*'s own stream, kept in *streams* once made."""
    stream = streams.get(k)
    if stream is None:
        child = np.random.SeedSequence(sequence.entropy, spawn_key=(k,))
        stream = streams[k] = np.random.Generator(np.random.PCG64(child))
    return stream


def _tallied(
    psi: npt.NDArray[np.complex128],
    members: npt.NDArray[np.int64],
    dims: tuple[int, ...],
    populations: list[npt.NDArray[np.float64]],
    projectors: npt.NDArray[np.complex128] | None,
) -> npt.NDArray[np.complex128]:
    """The final states *psi* of the trajectories *members*, normalized;
    writes their level populations and adds their projectors."""
    squared = psi.real**2 + psi.imag**2
    norms = squared.sum(axis=0)
    out: npt.NDArray[np.complex128] = psi / np.sqrt(norms)
    squared = (squared / norms).reshape((*dims[::-1], len(members)))
    for mode in range(len(dims)):
        axis = len(dims) - 1 - mode
        others = tuple(a for a in range(len(dims)) if a != axis)
        populations[mode][members] = squared.sum(axis=others).T
    if projectors is not None:
        projectors += out @ out.conj().T
    return out


def _run_taking(
    unravel: _Unravelling,
    operators: _Operators,
    window: tuple[float, float, float],
    start: _Start,
    n: int,
    keep: bool,
    taken: dict[str, Any],
    program: tuple[Any, ...],
) -> tuple[list[npt.NDArray[np.float64]], npt.NDArray[np.complex128] | None]:
    """``unravel.run``, for a program that takes expectations: the window
    is cut at each statement's time into windows of their own steps, which
    every trajectory crosses in turn with its own draws (the same streams,
    thresholds and jump log for all of them), and at each cut each
    trajectory's value of the statements taken there is kept. *taken*
    receives them and what the result states of them."""
    from ._expectations import trajectory_statistics, trajectory_stops, trajectory_value

    module, spec, qudits, dims, clock_ghz, unresolved = program
    t_start, t_end, dt_ns = window
    stops, hermitian = trajectory_stops(module, spec, qudits, dims, clock_ghz, t_end)
    numbers = sorted(hermitian)
    column = {number: j for j, number in enumerate(numbers)}
    cuts = sorted({t for t, _ in stops if t_start < t < t_end})
    edges = [t_start, *cuts, t_end]
    segments = []
    for a, b in itertools.pairwise(edges):
        steps = max(1, math.ceil((b - a) / dt_ns - 1e-9))
        segments.append(_Unravelling(operators, a, b, steps, unravel.sequence))
    # The statements taken where each segment ends (index -1: at the start).
    at: dict[int, list[tuple[int, Any, tuple[int, ...]]]] = {}
    for t, taken_then in stops:
        where = -1 if t <= t_start else (len(edges) - 2 if t >= t_end else cuts.index(t))
        at.setdefault(where, []).extend(taken_then)

    root = np.random.Generator(np.random.PCG64(unravel.sequence))
    draws = root.random((n, 1 + start.draws))
    thresholds = np.ascontiguousarray(draws[:, 0])
    picks = start.picks(draws[:, 1:])
    del draws
    streams: dict[int, np.random.Generator] = {}
    log: list[list[tuple[float, int]]] = [[] for _ in range(n)]
    for unit in (unravel, *segments):
        unit.streams = streams
        unit.thresholds = thresholds
        unit.log = log
    dim = unravel.dim
    group = max(1, _GROUP_AMPLITUDES // dim)
    populations = [np.empty((n, d)) for d in dims]
    projectors = np.zeros((dim, dim), dtype=np.complex128) if keep else None
    per = np.full((n, len(numbers)), np.nan, dtype=np.complex128)

    def take(where: int, psi: npt.NDArray[np.complex128], lo: int, hi: int) -> None:
        if where not in at:
            return
        norms = unravel._norms(psi)
        for number, op, modes in at[where]:
            per[lo:hi, column[number]] = trajectory_value(psi, norms, op, dims, modes)

    for lo in range(0, n, group):
        hi = min(n, lo + group)
        psi = start.columns(picks[lo:hi], hi - lo)
        take(-1, psi, lo, hi)
        for where, segment in enumerate(segments):
            psi = segment._group(psi, np.arange(lo, hi))
            take(where, psi, lo, hi)
        out = psi / np.sqrt(unravel._norms(psi))
        squared = (out.real**2 + out.imag**2).reshape((*dims[::-1], hi - lo))
        for mode in range(len(dims)):
            axis = len(dims) - 1 - mode
            others = tuple(a for a in range(len(dims)) if a != axis)
            populations[mode][lo:hi] = squared.sum(axis=others).T
        if projectors is not None:
            projectors += out @ out.conj().T
    matrices = {number: op for _, group_ in stops for number, op, _ in group_}
    reached = [number for number in numbers if number in matrices]
    stated = trajectory_statistics(
        per[:, [column[number] for number in reached]].reshape(n, len(reached)),
        reached,
        matrices,
        hermitian,
        unresolved,
    )
    taken.update(
        numbers=numbers,
        per=per,
        hermitian=[hermitian[number] for number in numbers],
        stated=stated,
    )
    return populations, projectors


def _jump_name(factors: list[Any], qudits: tuple[int, ...], target: Any) -> str:
    """What a jump operator does, by the shape of its single-mode factor:
    a decay lowers a level, a thermal excitation raises one, a dephasing is
    diagonal."""
    if len(factors) != 1:
        return "a jump on qudits " + ", ".join(str(qudits[m]) for m, _, _ in factors)
    mode, d, data = factors[0]
    values = np.asarray(data, dtype=float)
    matrix = (values[0::2] + 1j * values[1::2]).reshape((d, d), order="F")
    # A lowering operator takes level n to n - 1: its entries sit above the
    # diagonal.
    if not np.any(np.tril(matrix)):
        kind = "decay"
    elif not np.any(np.triu(matrix)):
        kind = "thermal excitation"
    elif not np.any(matrix - np.diag(np.diagonal(matrix))):
        kind = "dephasing"
    else:
        kind = "a jump"
    index = qudits[mode]
    label = getattr(target.qudits[index], "label", "")
    return f"{kind} on qudit {index}" + (f" ({label!r})" if label else "")


def _thermal_start(target: Any, qudits: tuple[int, ...], dims: tuple[int, ...], dim: int) -> _Start:
    """The start of a register left to its qudits' thermal populations: the
    ground state if none is hot, else the product of each qudit's thermal
    level populations, as the dense stepper's ``_thermal_state`` takes it
    (never a dim x dim matrix)."""
    populations = [float(target.qudits[q].thermal_population) for q in qudits]
    if not any(populations):
        ground = np.zeros(dim, dtype=np.complex128)
        ground[0] = 1.0
        return _Start(vector=ground)
    factors = []
    for p, d in zip(populations, dims, strict=True):
        weights = (p / (1.0 - p)) ** np.arange(d, dtype=float)
        factors.append(weights / weights.sum())
    return _Start(factors=factors)


class _Start:
    """The pure states trajectories start in, drawn per trajectory and
    formed per group: one state (*vector*); a density matrix's eigenvectors
    (*vectors*, with probabilities *weights*); or the levels of a product of
    per-mode level populations (*factors*, mode 0 the least significant
    digit; one factor over the whole register for any diagonal state), drawn
    mode by mode."""

    def __init__(
        self,
        *,
        vector: npt.NDArray[np.complex128] | None = None,
        vectors: npt.NDArray[np.complex128] | None = None,
        weights: npt.NDArray[np.float64] | None = None,
        factors: list[npt.NDArray[np.float64]] | None = None,
    ) -> None:
        self.vector = vector
        self.vectors = vectors
        self.weights = weights
        self.factors = factors
        if vector is not None:
            self.dim = vector.shape[0]
            self.draws = 0
        elif vectors is not None:
            self.dim = vectors.shape[0]
            self.draws = 1
        else:
            assert factors is not None
            self.dim = math.prod(len(f) for f in factors)
            self.draws = len(factors)

    @classmethod
    def of(
        cls,
        state: npt.NDArray[np.complex128],
        decomposed: tuple[npt.NDArray[np.float64], npt.NDArray[np.complex128]] | None = None,
    ) -> _Start:
        """The start of a state vector, a column of level populations or a
        density matrix (its levels if it is diagonal, else its
        eigenvectors: *decomposed*, its ``np.linalg.eigh``, if given)."""
        if state.ndim == 1:
            return cls(vector=np.ascontiguousarray(state, dtype=np.complex128))
        if state.shape[1] > 1 and not np.any(state - np.diag(np.diagonal(state))):
            # A diagonal density matrix: its levels, in their own order on
            # every platform (an eigensolver may order equal weights either way).
            state = np.diagonal(state)[:, None]
        if state.shape[1] == 1:
            populations = np.maximum(state[:, 0].real, 0.0)
            return cls(factors=[populations / populations.sum()])
        weights, vectors = np.linalg.eigh(state) if decomposed is None else decomposed
        weights = np.maximum(weights, 0.0)
        return cls(
            vectors=np.ascontiguousarray(vectors, dtype=np.complex128),
            weights=weights / weights.sum(),
        )

    def picks(self, draws: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
        """The start of each trajectory from its row of *draws* (uniform in
        [0, 1), ``self.draws`` per row): a column of ``vectors`` or a level."""
        if self.vectors is not None:
            assert self.weights is not None
            return _pick(self.weights, draws[:, 0])
        level = np.zeros(draws.shape[0], dtype=np.int64)
        stride = 1
        for i, factor in enumerate(self.factors or ()):
            level += _pick(factor, draws[:, i]) * stride
            stride *= len(factor)
        return level

    def columns(self, picks: npt.NDArray[np.int64], count: int) -> npt.NDArray[np.complex128]:
        """The starting states of *count* trajectories with these *picks*, as
        columns."""
        if self.vector is not None:
            return np.repeat(self.vector[:, None], count, axis=1)
        if self.vectors is not None:
            return np.ascontiguousarray(self.vectors[:, picks])
        out = np.zeros((self.dim, count), dtype=np.complex128)
        out[picks, np.arange(count)] = 1.0
        return out

    def branch_starts(self, bound: float, group: int, evolve: Any) -> float:
        """Calls *evolve* on the pure states of probability above *bound*,
        each scaled by the square root of its probability, at most *group*
        columns at a time; returns the probability of the others."""
        if self.vector is not None:
            evolve(self.vector[:, None])
            return 0.0
        if self.vectors is not None:
            assert self.weights is not None
            weights: npt.NDArray[Any] = self.weights
            kept = np.flatnonzero(weights > bound)
            for lo in range(0, len(kept), group):
                part = kept[lo : lo + group]
                evolve(self.vectors[:, part] * np.sqrt(weights[part]))
        else:
            # The product of the factors (dim numbers, mode 0 the least
            # significant digit, as the dense stepper's _thermal_state).
            weights = np.ones(1)
            for factor in reversed(self.factors or ()):
                weights = np.kron(weights, factor)
            kept = np.flatnonzero(weights > bound)
            for lo in range(0, len(kept), group):
                part = kept[lo : lo + group]
                columns = np.zeros((self.dim, len(part)), dtype=np.complex128)
                columns[part, np.arange(len(part))] = np.sqrt(weights[part])
                evolve(columns)
        out = np.ones(len(weights), dtype=bool)
        out[kept] = False
        return float(weights[out].sum())


def _pick(weights: npt.NDArray[np.float64], u: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
    """The index each uniform draw *u* falls on in the cumulative *weights*
    (never one of weight 0)."""
    cumulative = np.cumsum(weights)
    last = int(np.flatnonzero(weights > 0.0)[-1])
    out: npt.NDArray[np.int64] = np.minimum(np.searchsorted(cumulative, u, side="right"), last)
    return out


def _on_modes(factors: list[Any]) -> dict[int, npt.NDArray[np.complex128]]:
    """A product of single-mode factors as one matrix per mode (later
    factors of a mode act after earlier ones)."""
    on: dict[int, npt.NDArray[np.complex128]] = {}
    for mode, d, data in factors:
        values = np.asarray(data, dtype=float)
        matrix = (values[0::2] + 1j * values[1::2]).reshape((d, d), order="F")
        on[mode] = matrix @ on[mode] if mode in on else matrix
    return on


class _Operators:
    """``H_eff`` and the jump operators of a register, each applied mode by
    mode to state vectors without forming a ``dim x dim`` matrix.

    A state vector of the register is indexed with mode 0 as the least
    significant digit, so as an array of shape ``(A, d, B)`` its mode ``m``
    is the middle axis (``A`` the product of the modes above, ``B`` of those
    below, times the number of columns). Every single-mode term, static,
    driven or a jump operator's ``-i/2 c^+ c``, adds into one ``d x d``
    matrix per mode, applied as one product along that axis (``dim * d``
    multiplications per column); a product of diagonal factors on several
    modes (a ZZ term) into one diagonal over the register (``dim``); any
    other product of several modes is applied factor by factor.

    On a register of at most ``_DENSE_UP_TO`` levels whose products take at
    least ``dim * dim`` multiplications per column (a small register with a
    coupling of two modes), the static part and each driven row are also
    held as ``dim x dim`` matrices. ``H_eff`` at a step's coefficients is
    then formed once (``4 * dim * dim`` per nonzero coefficient) and applied in
    one product, wherever that, the forming included, takes no more
    multiplications than the products mode by mode: on many columns, not on
    the one column of a trajectory that jumps inside a step."""

    def __init__(
        self,
        dims: tuple[int, ...],
        hamiltonian: list[Any],
        collapse: list[Any],
        t0: float,
        t1: float,
    ) -> None:
        self.dims = dims
        self.dim = dim = math.prod(dims)
        self.local = [np.zeros((d, d), dtype=np.complex128) for d in dims]
        self.diagonal = np.zeros(dim, dtype=np.complex128)
        self.products: list[tuple[complex, dict[int, npt.NDArray[np.complex128]]]] = []
        # Terms on one operator add into one coefficient, as in the dense stepper.
        self.rows: list[dict[int, npt.NDArray[np.complex128]]] = []
        self.driven: list[tuple[int, Any, int]] = []
        keys: dict[tuple[Any, ...], int] = {}
        for re, im, kind, params, factors in hamiltonian:
            on = _on_modes(factors)
            if not kind:
                self._add(re + 1j * im, on)
                continue
            first, last = _propagate.support(params)
            if last <= t0 or first >= t1:
                continue
            key = tuple((m, on[m].tobytes()) for m in sorted(on))
            row = keys.setdefault(key, len(self.rows))
            if row == len(self.rows):
                self.rows.append(on)
            self.driven.append((kind, params, row))
        self.jumps = [(re + 1j * im, _on_modes(f)) for re, im, _, _, f in collapse]
        for c, on in self.jumps:
            self._add(-0.5j * abs(c) ** 2, {m: f.conj().T @ f for m, f in on.items()})
        self.has_diagonal = bool(np.any(self.diagonal))
        self.used = [m for m, matrix in enumerate(self.local) if np.any(matrix)]
        self.multiplications = self._multiplications()
        # The dense form, where one dense product takes no more
        # multiplications per column than the products mode by mode: the
        # static matrix and one matrix per driven row.
        self.static: npt.NDArray[np.complex128] | None = None
        self.row_matrices: list[npt.NDArray[np.complex128]] = []
        if dim <= _DENSE_UP_TO and dim * dim <= self.multiplications:
            eye = np.eye(dim, dtype=np.complex128)
            self.static = self._mode_by_mode(eye, np.zeros(0))
            self.row_matrices = [self._product(on, eye) for on in self.rows]

    def on_device(self, asarray: Callable[[Any], Any]) -> _Operators:
        """A copy whose matrices are *asarray* of these (``cupy.asarray``:
        on a GPU), to apply to state vectors held there. The coefficients of
        the driven rows stay NumPy values."""
        other = copy.copy(self)
        other.diagonal = asarray(self.diagonal)
        other.local = [asarray(m) for m in self.local]
        other.rows = [{m: asarray(f) for m, f in on.items()} for on in self.rows]
        other.products = [(c, {m: asarray(f) for m, f in on.items()}) for c, on in self.products]
        other.jumps = [(c, {m: asarray(f) for m, f in on.items()}) for c, on in self.jumps]
        if self.static is not None:
            other.static = asarray(self.static)
            other.row_matrices = [asarray(m) for m in self.row_matrices]
        return other

    def _multiplications(self) -> int:
        """The multiplications per column of ``H_eff psi`` mode by mode,
        every driven row counted."""
        dim, dims = self.dim, self.dims
        count = dim if self.has_diagonal else 0
        local = set(self.used)
        for on in self.rows:
            if len(on) == 1:
                local.update(on)
            else:
                count += sum(dim * dims[m] for m in on)
        count += sum(dim * dims[m] for m in local)
        count += sum(dim * dims[m] for _, on in self.products for m in on)
        return count

    def _generator(self, coefficients: npt.NDArray[np.float64]) -> npt.NDArray[np.complex128]:
        """``H_eff`` as a dense matrix at these coefficients of the driven
        rows (none: the static part, not a copy), from the dense form."""
        assert self.static is not None
        if not np.any(coefficients):
            return self.static
        out = self.static.copy()
        term = np.empty_like(out)
        for value, matrix in zip(coefficients.tolist(), self.row_matrices, strict=True):
            if value != 0.0:
                np.multiply(matrix, value, out=term)
                out += term
        return out

    def at(
        self, coefficients: npt.NDArray[np.float64], columns: int, uses: int = 1
    ) -> Callable[[npt.NDArray[np.complex128]], npt.NDArray[np.complex128]]:
        """``psi -> H_eff psi`` at these coefficients of the driven rows,
        for *uses* products on *columns* columns: one dense product where,
        forming the matrix included, it takes no more multiplications than
        the products mode by mode; else those."""
        if self.static is not None:
            # Forming adds each nonzero row's matrix in two passes (scale,
            # add), each pass on memory: four multiplications' worth an entry.
            formed = 4 * int(np.count_nonzero(coefficients)) * self.dim * self.dim
            dense = formed + uses * columns * self.dim * self.dim
            if dense <= uses * columns * self.multiplications:
                return self._generator(coefficients).__matmul__
        return lambda psi: self._mode_by_mode(psi, coefficients)

    def _add(self, coefficient: complex, on: dict[int, npt.NDArray[np.complex128]]) -> None:
        if len(on) == 1:
            ((mode, matrix),) = on.items()
            self.local[mode] += coefficient * matrix
        elif all(not np.any(f - np.diag(np.diagonal(f))) for f in on.values()):
            diagonal: npt.NDArray[np.complex128] = np.ones(1, dtype=np.complex128)
            for mode in reversed(range(len(self.dims))):
                f = on.get(mode)
                part = np.diagonal(f) if f is not None else np.ones(self.dims[mode])
                diagonal = np.kron(diagonal, part).astype(np.complex128)
            self.diagonal += coefficient * diagonal
        else:
            self.products.append((coefficient, on))

    def _along(
        self, mode: int, matrix: npt.NDArray[np.complex128], psi: npt.NDArray[np.complex128]
    ) -> npt.NDArray[np.complex128]:
        """*matrix* applied to mode *mode* of the columns of *psi*."""
        d = self.dims[mode]
        above = self.dim // (d * math.prod(self.dims[:mode]))
        out: npt.NDArray[np.complex128] = (matrix @ psi.reshape(above, d, -1)).reshape(psi.shape)
        return out

    def _product(
        self, on: dict[int, npt.NDArray[np.complex128]], psi: npt.NDArray[np.complex128]
    ) -> npt.NDArray[np.complex128]:
        for mode, matrix in on.items():
            psi = self._along(mode, matrix, psi)
        return psi

    def apply(
        self, psi: npt.NDArray[np.complex128], coefficients: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.complex128]:
        """``H_eff psi`` for the columns of *psi*, at these coefficients of
        the driven rows (none: the static part)."""
        return self.at(coefficients, psi.shape[1])(psi)

    def _mode_by_mode(
        self, psi: npt.NDArray[np.complex128], coefficients: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.complex128]:
        local = self.local
        used = self.used
        extra: list[tuple[complex, dict[int, npt.NDArray[np.complex128]]]] = []
        if coefficients.size:
            local = [matrix.copy() for matrix in local]
            for value, on in zip(coefficients.tolist(), self.rows, strict=True):
                if value == 0.0:
                    continue
                if len(on) == 1:
                    ((mode, matrix),) = on.items()
                    local[mode] += value * matrix
                else:
                    extra.append((value, on))
            used = [m for m, matrix in enumerate(local) if np.any(matrix)]
        if self.has_diagonal:
            out = self.diagonal[:, None] * psi
        else:
            out = np.zeros_like(psi)
        for mode in used:
            out += self._along(mode, local[mode], psi)
        for c, on in self.products + extra:
            out += c * self._product(on, psi)
        return out

    def jump(self, c: int, psi: npt.NDArray[np.complex128]) -> npt.NDArray[np.complex128]:
        """Jump operator *c* applied to the columns of *psi*."""
        coefficient, on = self.jumps[c]
        out: npt.NDArray[np.complex128] = coefficient * self._product(on, psi)
        return out

    def matrix(self, coefficients: npt.NDArray[np.float64]) -> npt.NDArray[np.complex128]:
        """``H_eff`` as a ``dim x dim`` matrix: only for a register small
        enough to diagonalize (``_EXACT_RUNS_UP_TO``)."""
        if self.static is not None:
            return self._generator(coefficients).copy()
        return self._mode_by_mode(np.eye(self.dim, dtype=np.complex128), coefficients)


class _Unravelling:
    """The no-jump generator of one window and its steps, and the jumps."""

    def __init__(
        self,
        operators: _Operators,
        t0: float,
        t1: float,
        steps: int,
        sequence: np.random.SeedSequence,
        device: Any = None,
    ) -> None:
        self.operators = operators
        # With a device (CuPy), the products over many columns run on it. The
        # states, random draws, jumps and crossing times stay in NumPy.
        self.device = device
        self._stepping = operators if device is None else operators.on_device(device.asarray)
        self._uploaded: dict[int, Any] = {}
        self.dim = operators.dim
        self.t0 = t0
        self.steps = steps
        self.h = (t1 - t0) / steps
        self.jumps = operators.jumps
        self.sequence = sequence
        values = np.zeros((len(operators.rows), steps, 3))
        for kind, params, row in operators.driven:
            a, b = _step_range(_propagate.support(params), t0, self.h, steps)
            if b <= a:
                continue
            times = _step_times(t0, self.h, a, b).tolist()
            values[row, a:b, :] += np.asarray(
                evaluate_callback(kind, params, times), dtype=float
            ).reshape(b - a, 3)
        self.values = values
        self.runs = self._runs(values)
        # Each distinct constant generator's diagonalization, computed once
        # for the branches, every group and every run of equal coefficients.
        self._diagonalized: dict[bytes, Any] = {}

    @staticmethod
    def _runs(values: npt.NDArray[np.float64]) -> list[tuple[int, int, bool]]:
        """The steps in runs ``(lo, hi, constant)``: a constant run's steps
        have every coefficient equal at their three samples and to each
        other's; every other step is a run of its own."""
        steps = values.shape[1]
        flat = np.all(values[:, :, 0] == values[:, :, 1], axis=0) & np.all(
            values[:, :, 1] == values[:, :, 2], axis=0
        )
        same = np.zeros(steps, dtype=bool)
        same[1:] = flat[1:] & flat[:-1] & np.all(values[:, 1:, 0] == values[:, :-1, 0], axis=0)
        runs = []
        j = 0
        while j < steps:
            k = j + 1
            if flat[j]:
                while k < steps and same[k]:
                    k += 1
            runs.append((j, k, bool(flat[j])))
            j = k
        return runs

    def _apply(
        self, psi: npt.NDArray[np.complex128], coefficients: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.complex128]:
        """``-i H_eff psi`` at these drive coefficients."""
        return -1j * self.operators.apply(psi, coefficients)

    def _exact(
        self, coefficients: npt.NDArray[np.float64]
    ) -> (
        tuple[npt.NDArray[np.complex128], npt.NDArray[np.complex128], npt.NDArray[np.complex128]]
        | None
    ):
        """The eigenvalues, eigenvectors and the eigenvectors' inverse of
        ``H_eff`` at these coefficients, where the register is small enough
        to diagonalize and the eigenvectors are well conditioned; else None.
        Computed once per distinct coefficients."""
        if self.dim > _EXACT_RUNS_UP_TO:
            return None
        key = np.ascontiguousarray(coefficients).tobytes()
        if key in self._diagonalized:
            return self._diagonalized[key]  # type: ignore[no-any-return]
        eigenvalues, vectors = np.linalg.eig(self.operators.matrix(coefficients))
        exact = None
        if np.linalg.cond(vectors) < _MAX_CONDITION:
            exact = eigenvalues, vectors, np.linalg.inv(vectors)
        self._diagonalized[key] = exact
        return exact

    def _times(
        self, matrix: npt.NDArray[np.complex128], columns: npt.NDArray[np.complex128]
    ) -> npt.NDArray[np.complex128]:
        """``matrix @ columns``, on the device for more than one column.
        *matrix* is one of a diagonalization, which is kept: uploaded once."""
        if self.device is None or columns.shape[1] == 1:
            return matrix @ columns  # type: ignore[no-any-return]
        held = self._uploaded.get(id(matrix))
        if held is None:
            held = self._uploaded[id(matrix)] = self.device.asarray(matrix)
        return self.device.asnumpy(held @ self.device.asarray(columns))  # type: ignore[no-any-return]

    # --- randomness -------------------------------------------------------

    def _jump(
        self, psi: npt.NDArray[np.complex128], k: int, t: float
    ) -> npt.NDArray[np.complex128]:
        """Trajectory *k*'s state after a jump from *psi* at time *t*,
        normalized; draws its next threshold."""
        stream = _stream(self.streams, self.sequence, k)
        images = [image[:, 0] for image in self._images(psi[:, None])]
        weights = np.array([float(np.vdot(v, v).real) for v in images])
        total = weights.sum()
        u = stream.random() * total
        channel = int(np.searchsorted(np.cumsum(weights), u, side="right"))
        channel = min(channel, len(images) - 1)
        # u can equal the total only by rounding: take the last channel of weight.
        while weights[channel] <= 0.0 and channel > 0:
            channel -= 1
        self.thresholds[k] = stream.random()
        self.log[k].append((t, channel))
        out: npt.NDArray[np.complex128] = images[channel] / math.sqrt(weights[channel])
        return out

    # --- the branches -----------------------------------------------------

    def first_jumps(
        self, psi: npt.NDArray[np.complex128], totals: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.complex128]:
        """Adds to *totals*, per jump operator ``c``, the integral over the
        window of ``sum |c psi|**2`` over the columns of *psi* evolved
        without jumps: for columns that are pure states scaled by the square
        roots of their probabilities, the probability that a trajectory's
        first jump is by ``c``. Returns the columns at the window's end (as
        they came, for a register without jumps)."""
        if not self.jumps:
            return psi
        for lo, hi, constant in self.runs:
            if constant:
                psi = self._constant_without_jumps(psi, hi - lo, self.values[:, lo, 0], totals)
            else:
                psi = self._steps_without_jumps(psi, self.values[:, lo : lo + 1, :], totals)
        return psi

    def _rates(self, psi: npt.NDArray[np.complex128]) -> npt.NDArray[np.float64]:
        return np.array([float(np.vdot(v, v).real) for v in self._images(psi)])

    def _images(self, psi: npt.NDArray[np.complex128]) -> list[npt.NDArray[np.complex128]]:
        """Each jump operator applied to the columns of *psi*."""
        return [self.operators.jump(c, psi) for c in range(len(self.jumps))]

    def _steps_without_jumps(
        self,
        psi: npt.NDArray[np.complex128],
        values: npt.NDArray[np.float64],
        totals: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.complex128]:
        """RK4 steps (coefficients *values*, rows x steps x 3), adding the
        trapezoid rule of each jump operator's rate to *totals*."""
        h = self.h
        before = self._rates(psi)
        for step in range(values.shape[1]):
            psi = self._rk4(psi, values[:, step, :], h)[0]
            after = self._rates(psi)
            totals += 0.5 * h * (before + after)
            before = after
        return psi

    def _constant_without_jumps(
        self,
        psi: npt.NDArray[np.complex128],
        n: int,
        coefficients: npt.NDArray[np.float64],
        totals: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.complex128]:
        """*n* steps under one constant ``H_eff``, adding each jump
        operator's rate integrated in closed form to *totals*: with
        ``psi(t) = V exp(-i L t) a``, ``|c psi|**2`` is a sum of
        exponentials ``exp(i (conj(l_j) - l_k) t)``."""
        span = n * self.h
        exact = self._exact(coefficients)
        if exact is None:
            values = np.broadcast_to(coefficients[:, None, None], (len(coefficients), n, 3))
            return self._steps_without_jumps(psi, values, totals)
        eigenvalues, vectors, inverse = exact
        a = inverse @ psi
        mu = eigenvalues.conj()[:, None] - eigenvalues[None, :]
        x = 1j * mu * span
        with np.errstate(invalid="ignore", divide="ignore"):
            integral = np.where(np.abs(x) > 1e-12, np.expm1(x) / x, 1.0 + 0.5 * x) * span
        weights = (a.conj() @ a.T) * integral
        for c, image in enumerate(self._images(vectors)):
            totals[c] += float(np.sum(weights * (image.conj().T @ image)).real)
        out: npt.NDArray[np.complex128] = vectors @ (np.exp(-1j * eigenvalues * span)[:, None] * a)
        return out

    # --- the run ----------------------------------------------------------

    def run(
        self, start: _Start, n: int, keep: bool
    ) -> tuple[list[npt.NDArray[np.float64]], npt.NDArray[np.complex128] | None]:
        """*n* trajectories from *start*: per mode, each trajectory's final
        level populations (n x levels); and, if *keep*, the sum of their
        final projectors (dim x dim). Each group's starting and final states
        are formed when it runs and dropped after it."""
        root = np.random.Generator(np.random.PCG64(self.sequence))
        self.streams: dict[int, np.random.Generator] = {}
        # Row k is trajectory k's: its first threshold, then its start's draws.
        draws = root.random((n, 1 + start.draws))
        self.thresholds = np.ascontiguousarray(draws[:, 0])
        picks = start.picks(draws[:, 1:])
        del draws
        self.log: list[list[tuple[float, int]]] = [[] for _ in range(n)]
        dim = self.dim
        group = max(1, _GROUP_AMPLITUDES // dim)
        dims = self.operators.dims
        populations = [np.empty((n, d)) for d in dims]
        projectors = np.zeros((dim, dim), dtype=np.complex128) if keep else None
        for lo in range(0, n, group):
            hi = min(n, lo + group)
            out = self._group(start.columns(picks[lo:hi], hi - lo), np.arange(lo, hi))
            out /= np.sqrt(self._norms(out))
            squared = (out.real**2 + out.imag**2).reshape((*dims[::-1], hi - lo))
            for mode in range(len(dims)):
                axis = len(dims) - 1 - mode
                others = tuple(a for a in range(len(dims)) if a != axis)
                populations[mode][lo:hi] = squared.sum(axis=others).T
            if projectors is not None:
                projectors += out @ out.conj().T
        return populations, projectors

    def _group(
        self, psi: npt.NDArray[np.complex128], members: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.complex128]:
        """The columns of *psi*, those of the trajectories *members*, from
        the window's start to its end."""
        for lo, hi, constant in self.runs:
            t = self.t0 + lo * self.h
            if constant:
                psi = self._constant(psi, members, hi - lo, self.values[:, lo, 0], t)
            else:
                psi = self._rk4_step(psi, members, self.values[:, lo, :], self.h, t)
        return psi

    def _norms(self, psi: npt.NDArray[np.complex128]) -> npt.NDArray[np.float64]:
        return np.einsum("ij,ij->j", psi.conj(), psi).real  # type: ignore[no-any-return]

    def _constant(
        self,
        psi: npt.NDArray[np.complex128],
        members: npt.NDArray[np.int64],
        n: int,
        coefficients: npt.NDArray[np.float64],
        t: float,
    ) -> npt.NDArray[np.complex128]:
        """*n* steps from time *t* under one constant ``H_eff``: exact."""
        span = n * self.h
        exact = self._exact(coefficients)
        if exact is None:
            # A register too large to diagonalize, or a generator close to
            # a defective one: steps of RK4 under the constant H_eff.
            values = np.broadcast_to(coefficients[:, None], (len(coefficients), 3))
            for step in range(n):
                psi = self._rk4_step(psi, members, values, self.h, t + step * self.h)
            return psi
        eigenvalues, vectors, inverse = exact

        def at(c: npt.NDArray[np.complex128], tau: float) -> npt.NDArray[np.complex128]:
            return self._times(vectors, np.exp(-1j * eigenvalues * tau)[:, None] * c)

        coefficients_in = self._times(inverse, psi)
        out = at(coefficients_in, span)
        if not self.jumps:
            return out
        norms = self._norms(out)
        thresholds = self.thresholds[members]
        for j in np.flatnonzero(norms < thresholds).tolist():
            k = int(members[j])
            column = coefficients_in[:, j : j + 1]
            left = 0.0
            while True:
                # The norm falls monotonically under H_eff: bisect for the
                # time it reaches the threshold.
                lo, hi = left, span
                r = self.thresholds[k]
                for _ in range(_BISECTION_STEPS):
                    mid = 0.5 * (lo + hi)
                    v = at(column, mid - left)
                    if float(np.vdot(v, v).real) > r:
                        lo = mid
                    else:
                        hi = mid
                tau = hi
                jumped = self._jump(at(column, tau - left)[:, 0], k, t + tau)
                column = inverse @ jumped[:, None]
                left = tau
                end = at(column, span - left)
                if float(np.vdot(end, end).real) >= self.thresholds[k]:
                    out[:, j] = end[:, 0]
                    break
        return out

    def _rk4(
        self, psi: npt.NDArray[np.complex128], values: npt.NDArray[np.float64], h: float
    ) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.complex128]]:
        """One RK4 step of length *h* with coefficients *values* (rows x 3:
        start, middle, end), without jumps; with the first slope."""
        n = psi.shape[1]
        # One column (the rest of a step after a jump) is not worth a transfer.
        device = self.device if n > 1 else None
        operators = self.operators if device is None else self._stepping
        start = operators.at(values[:, 0], n)
        middle = operators.at(values[:, 1], n, uses=2)
        end = operators.at(values[:, 2], n)
        state = psi if device is None else device.asarray(psi)
        k1 = -1j * start(state)
        k2 = -1j * middle(state + 0.5 * h * k1)
        k3 = -1j * middle(state + 0.5 * h * k2)
        k4 = -1j * end(state + h * k3)
        out = state + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if device is not None:
            out, k1 = device.asnumpy(out), device.asnumpy(k1)
        if not np.all(self._norms(out) <= 2.0 * self._norms(psi) + 1e-12):
            raise _DivergedError(self.h)
        return out, k1

    def _rk4_step(
        self,
        psi: npt.NDArray[np.complex128],
        members: npt.NDArray[np.int64],
        values: npt.NDArray[np.float64],
        h: float,
        t: float,
    ) -> npt.NDArray[np.complex128]:
        """One RK4 step of length *h* from time *t*, then the jumps it holds."""
        out, k1 = self._rk4(psi, values, h)
        if not self.jumps:
            return out
        norms = self._norms(out)
        thresholds = self.thresholds[members]
        for j in np.flatnonzero(norms < thresholds).tolist():
            k = int(members[j])
            out[:, j] = self._within(psi[:, j], k1[:, j], out[:, j], values, h, k, t)
        return out

    def _within(
        self,
        start: npt.NDArray[np.complex128],
        slope0: npt.NDArray[np.complex128],
        end: npt.NDArray[np.complex128],
        values: npt.NDArray[np.float64],
        h: float,
        k: int,
        t: float,
    ) -> npt.NDArray[np.complex128]:
        """Trajectory *k* over a step from time *t* it jumps in: the
        crossing time by bisection on the step's cubic Hermite interpolant,
        the jump, and the rest of the step (which may jump again)."""
        slope1 = self._apply(end[:, None], values[:, 2])[:, 0]
        r = self.thresholds[k]
        lo, hi = 0.0, 1.0
        for _ in range(_BISECTION_STEPS):
            mid = 0.5 * (lo + hi)
            v = _hermite(start, slope0, end, slope1, h, mid)
            if float(np.vdot(v, v).real) > r:
                lo = mid
            else:
                hi = mid
        s = hi
        psi = self._jump(_hermite(start, slope0, end, slope1, h, s), k, t + s * h)
        if s >= 1.0:
            return psi
        # The rest of the step, its coefficients interpolated through the
        # step's three samples (a quadratic in the step's fraction).
        rest = np.stack([_quadratic(values, x) for x in (s, 0.5 * (s + 1.0), 1.0)], axis=1)
        out = self._rk4_step(psi[:, None], np.array([k]), rest, (1.0 - s) * h, t + s * h)
        return out[:, 0]


def _hermite(
    p0: npt.NDArray[np.complex128],
    m0: npt.NDArray[np.complex128],
    p1: npt.NDArray[np.complex128],
    m1: npt.NDArray[np.complex128],
    h: float,
    s: float,
) -> npt.NDArray[np.complex128]:
    s2, s3 = s * s, s * s * s
    out: npt.NDArray[np.complex128] = (
        (2 * s3 - 3 * s2 + 1) * p0
        + (s3 - 2 * s2 + s) * h * m0
        + (-2 * s3 + 3 * s2) * p1
        + (s3 - s2) * h * m1
    )
    return out


def _quadratic(values: npt.NDArray[np.float64], x: float) -> npt.NDArray[np.float64]:
    """The coefficients at fraction *x* of a step, through their samples at
    0, 1/2 and 1 (rows x 3)."""
    a, m, b = values[:, 0], values[:, 1], values[:, 2]
    out: npt.NDArray[np.float64] = (
        a * (2 * x - 1) * (x - 1) + m * 4 * x * (1 - x) + b * x * (2 * x - 1)
    )
    return out
