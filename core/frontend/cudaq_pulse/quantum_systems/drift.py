# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drift: a function from time to quantum system.

A ``Drift`` is a value of its own, apart from any system: laws on named
parameters and a seed. Called with a quantum system and an age, it gives
the system at that age::

    drift = Drift({4: {"frequency_hz": RandomWalk(20e3, per=3600 * pulse.s)}}, seed=5)
    aged = drift(qs, 4 * 3600 * pulse.s)
    pulse.simulate(program, quantum_system=aged)

The system at an age holds two sets of values:

- the calibrated values (``aged.physical_qudits``, ``aged.couplings``), which
  are all that compiling reads: it compiles, caches, fingerprints and
  exports exactly as *qs* does;
- the true values (``aged.true_qudits``, ``aged.true_couplings``), which
  ``pulse.simulate`` plays: each law's value at that age.

There is no clock. ``(seed, parameter, age)`` fixes a true value: each
parameter has one history, read at any age in any order, so the system at
4 h is the same whether 1 h was asked first or not, and the same in every
process. ``simulate`` moves no time; a program that wants the system later
asks for it at a later age.

Laws are keyed as ``replace`` names the values: a qudit by its index, then
the names of its fields (``"frequency_hz"``, ``"t1_us"``, ``"t2_star_us"``,
...), its drive's and readout's fields in a dict of their own
(``"drive": {"amplitude_scale_rad_per_ns": law}``, ``"readout":
{"dispersive_shift_hz": law}``); a coupling by the pair of qudits it names
(``(14, 4): {"strength_hz": law}``). ``ParameterDrift()`` gives a qudit
typical transmon laws. A law's size is in the parameter's own unit
(``OrnsteinUhlenbeck(20e3, ...)`` on a frequency is 20 kHz), except where
the law is a ratio (``Telegraph``'s ``low_fraction``, ``LogWalk``).

A law of one's own is a plain function ``law(calibrated, seconds, w)``
returning the value at that age: *calibrated* is the parameter's calibrated
value, *seconds* the age and ``w(seconds)`` the parameter's own standard
Brownian path (``w(0) == 0``, variance *seconds*), the same path at every
read. A function defined at the top level of a module pickles; a lambda
does not. A ``Drift`` keeps dicts of its own, so a later change to the dicts
it was given changes nothing; each law is held as given: the named laws are
frozen, and a law of one's own that changes, or reads something that does,
changes the drift.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import numbers
import threading
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from .._device import QuantumSystem, Qudit, _Handles
from .._errors import InvalidTypeError, InvalidValueError, UnsupportedError, _count, _hide
from .._units import Time
from ..compiler import _COPIED_SLOTS, _copied_slots
from .base import (
    Coupling,
    DispersiveReadout,
    MicrowaveDrive,
    PhysicalQudit,
    _frequency_frame,
    _HeldQudit,
    _qudit_value_problems,
    _unit_photons,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from ..compiler import ScheduledKernel
    from ..kernel._kernel import _Entry

__all__ = [
    "ConstantRate",
    "Drift",
    "LogWalk",
    "OrnsteinUhlenbeck",
    "ParameterDrift",
    "RandomWalk",
    "Telegraph",
]

_SECOND_NS = 1e9


def _seconds(value: Any, what: str) -> float:
    """*value*, a ``Time`` that is not negative, in seconds."""
    if value.__class__ is not Time:
        raise InvalidTypeError(
            f"{what} is a time, as 10 * pulse.s; got {type(value).__name__} {value!r}"
        )
    if not float(value) >= 0:
        raise InvalidValueError(f"{what} must not be negative, got {value!r}")
    return float(value) / _SECOND_NS


# A bool is a numbers.Real, but not a drift parameter.
def _is_number(value: object) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _size(law: str, name: str, value: Any) -> None:
    """Check *value*, a law's size *name*: a finite number, 0 or more."""
    # A float is a number; anything else is looked at.
    if value.__class__ is not float and not _is_number(value):
        raise InvalidTypeError(f"{law} {name} is a number, got {value!r}")
    if not math.isfinite(value):
        raise InvalidValueError(f"{law} {name} must be a finite number, 0 or more, got {value!r}")
    if not value >= 0:
        raise InvalidValueError(f"{law} {name} must not be negative, got {value!r}")


def _positive_time(law: str, name: str, value: Any) -> float:
    seconds = _seconds(value, f"{law} {name}")
    if not seconds > 0:
        raise InvalidValueError(f"{law} {name} must be positive, got {value!r}")
    return seconds


# ── The random source: one history per parameter, read at any age ─────────
#
# A parameter's numbers come from a counter-based generator (Philox) keyed
# by (seed, the parameter's name): the number at a counter is the same
# whatever else was drawn before, so a path is a function of age. A
# Gauss-Markov path has exact values on a coarse grid (its step 2^_COARSE
# times the law's fine step; blocks of _BLOCK steps, each block from its own
# counter), and between two grid points an exact bridge, refined by halving
# down to 2^-_FINE of the fine step; past that the path is the straight line
# between the two ends, whose spread is far below anything a simulation
# resolves. The coarse grid keeps an age far past the law's time scale
# quick: an hour of a millisecond process is a few hundred coarse steps.

_BLOCK = 256
_COARSE = 20
_FINE = 24
_DEPTH = _COARSE + _FINE
# A telegraph's tree of windows: children of a node, and levels below a top node.
_WINDOWS = 1024
_LEVELS = 3
# Counter words: what a number is for.
_GRID, _BRIDGE, _SWITCHES, _RATE, _POSITIONS, _SPLIT = 1, 2, 3, 4, 5, 6
# Bridge values kept per path, for reads close in age; past this, forgotten.
_KEPT = 1 << 16


def _key(seed: int, name: tuple[Any, ...]) -> int:
    digest = hashlib.blake2b(repr((seed, name)).encode(), digest_size=16).digest()
    return int.from_bytes(digest, "little")


def _generator(key: int, purpose: int, first: int = 0, second: int = 0) -> np.random.Generator:
    """The generator of the numbers for *purpose* at (*first*, *second*):
    the purpose in the counter's most significant word, the indices below
    it, and the least significant word left at 0, which a draw advances, so
    that no two draws share a stream."""
    return np.random.Generator(np.random.Philox(key=key, counter=[0, second, first, purpose]))


def _age(seconds: float) -> float:
    """*seconds*, an age a path is read at: 0 or more."""
    if not seconds >= 0 or seconds == math.inf:
        raise InvalidValueError(
            f"w(t) is the path at an age of 0 or more (finite, in seconds), got {seconds!r}"
        )
    return seconds


class _GaussMarkov:
    """A path from 0 at age 0, read at any age in seconds: a Brownian path
    (*theta* 0) or an Ornstein-Uhlenbeck one ``dx = -theta x dt + dW``;
    *step* is the law's fine step."""

    __slots__ = ("grid", "key", "kept", "lock", "step", "theta")

    def __init__(self, key: int, step: float, theta: float = 0.0) -> None:
        self.key = key
        self.step = step * 2.0**_COARSE
        self.theta = theta
        # The values and how many of them are made, replaced together so a
        # read without the lock sees one or the other whole.
        self.grid = (np.zeros(_BLOCK + 1), 1)
        self.kept: dict[tuple[int, int, int], float] = {}
        self.lock = threading.Lock()

    def _extend(self, upto: int) -> np.ndarray:
        with self.lock:
            grid, size = self.grid
            if upto + _BLOCK >= len(grid):
                # Grown by doubling, with room for the whole blocks written
                # below: each value is copied a bounded number of times.
                grown = np.zeros(max(2 * len(grid), upto + _BLOCK + 1))
                grown[:size] = grid[:size]
                grid = grown
            h = self.step
            while size <= upto:
                block = (size - 1) // _BLOCK
                z = _generator(self.key, _GRID, block).standard_normal(_BLOCK)
                x = float(grid[size - 1])
                if self.theta == 0.0:
                    grid[size : size + _BLOCK] = x + np.cumsum(math.sqrt(h) * z)
                else:
                    r = math.exp(-self.theta * h)
                    s = math.sqrt((1 - r * r) / (2 * self.theta))
                    for i in range(_BLOCK):
                        x = x * r + s * z[i]
                        grid[size + i] = x
                size += _BLOCK
            self.grid = (grid, size)
            return grid

    def _bridge(self, a: float, b: float, xa: float, xb: float, z: float) -> float:
        """The value at the middle of [a, b] given the ends, for a normal *z*."""
        m = (a + b) / 2
        if self.theta == 0.0:
            mean = (xa + xb) / 2
            var = (b - a) / 4
        else:
            r1 = math.exp(-self.theta * (m - a))
            r = r1 * r1
            mean = r1 * (1 - r1 * r1) * (xa + xb) / (1 - r * r)
            var = (1 - r1 * r1) ** 2 / (1 - r * r) / (2 * self.theta)
        return mean + math.sqrt(var) * z

    def __call__(self, seconds: float) -> float:
        seconds = _age(seconds)
        k = int(seconds // self.step)
        grid, size = self.grid
        if size <= k + 1:
            grid = self._extend(k + 1)
        a, b = k * self.step, (k + 1) * self.step
        xa, xb = float(grid[k]), float(grid[k + 1])
        kept = self.kept
        index = 0
        for level in range(_DEPTH):
            if seconds == a:
                return xa
            m = (a + b) / 2
            node = (k, level, index)
            xm = kept.get(node)
            if xm is None:
                # The level in the top byte: an index at a level is below 2^level.
                z = float(_generator(self.key, _BRIDGE, k, (level << 56) | index).standard_normal())
                xm = self._bridge(a, b, xa, xb, z)
                if len(kept) >= _KEPT:
                    kept.clear()
                kept[node] = xm
            if seconds < m:
                b, xb, index = m, xm, 2 * index
            else:
                a, xa, index = m, xm, 2 * index + 1
        return xa + (seconds - a) / (b - a) * (xb - xa)


class _Switches:
    """Whether a telegraph is switched at an age: the parity of a Poisson
    process of rate 1 / *dwell*. Its switches are counted in a tree of
    windows of length *dwell*: a top node of _WINDOWS**_LEVELS windows draws
    its count, and each node splits its count among its _WINDOWS children
    (a multinomial, from a generator of its own), so a read at any age
    draws a few nodes; each window places its switches by a generator of
    its own."""

    __slots__ = ("before", "dwell", "key", "kept", "lock")

    def __init__(self, key: int, dwell: float) -> None:
        self.key = key
        self.dwell = dwell
        # The switches before each top node.
        self.before = [0]
        # Each split node's switches before each child.
        self.kept: dict[tuple[int, int], np.ndarray] = {}
        self.lock = threading.Lock()

    def _top(self, node: int) -> int:
        return int(_generator(self.key, _SWITCHES, node).poisson(float(_WINDOWS**_LEVELS)))

    def _split(self, level: int, node: int, count: int) -> np.ndarray:
        """The switches before each child of *node* at *level* (top 0), of
        its *count*."""
        kept = self.kept.get((level, node))
        if kept is None:
            rng = _generator(self.key, _SPLIT, level, node)
            children = rng.multinomial(count, np.full(_WINDOWS, 1.0 / _WINDOWS))
            kept = np.concatenate(([0], np.cumsum(children)))
            if len(self.kept) >= _KEPT // 64:
                self.kept.clear()
            self.kept[(level, node)] = kept
        return kept

    def __call__(self, seconds: float) -> bool:
        k = int(_age(seconds) // self.dwell)
        top, inside_top = divmod(k, _WINDOWS**_LEVELS)
        before = self.before
        if len(before) <= top + 1:
            with self.lock:
                before = self.before
                while len(before) <= top + 1:
                    before.append(before[-1] + self._top(len(before) - 1))
        count = before[top + 1] - before[top]
        switched = before[top]
        node = top
        for level in range(_LEVELS):
            span = _WINDOWS ** (_LEVELS - 1 - level)
            child, inside_top = divmod(inside_top, span)
            starts = self._split(level, node, count)
            switched += int(starts[child])
            count = int(starts[child + 1] - starts[child])
            node = node * _WINDOWS + child
        inside = 0
        if count:
            places = _generator(self.key, _POSITIONS, k).random(count)
            inside = int(np.count_nonzero(places < seconds / self.dwell - k))
        return bool((switched + inside) % 2)


# ── The laws ──────────────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class OrnsteinUhlenbeck:
    """An offset that wanders and returns: a stationary Gaussian process of
    standard deviation ``sigma`` (in the parameter's unit) and correlation
    time ``correlation_time``, at 0 at age 0 (a freshly calibrated chip).
    Its variance at age t is ``sigma**2 * (1 - exp(-2 t / correlation_time))``."""

    sigma: float
    correlation_time: Time

    def __post_init__(self) -> None:
        _size("OrnsteinUhlenbeck", "sigma", self.sigma)
        _positive_time("OrnsteinUhlenbeck", "correlation_time", self.correlation_time)

    def _path(self, key: int) -> _GaussMarkov:
        tau = float(self.correlation_time) / _SECOND_NS
        return _GaussMarkov(key, tau / 64, theta=1 / tau)

    def _offset(self, seconds: float, path: Any) -> float:
        tau = float(self.correlation_time) / _SECOND_NS
        return self.sigma * math.sqrt(2 / tau) * float(path(seconds))

    def _value(self, calibrated: float, seconds: float, path: Any) -> float:
        return calibrated + self._offset(seconds, path)


@dataclasses.dataclass(frozen=True)
class Telegraph:
    """A value switching at random between its calibrated value and
    ``low_fraction`` of it, staying a mean ``dwell_time`` in each and
    starting at the calibrated value, as T1 does when a two-level defect
    near the qudit switches in and out of resonance. The chance it is low
    at age t is ``(1 - exp(-2 t / dwell_time)) / 2``."""

    low_fraction: float
    dwell_time: Time

    def __post_init__(self) -> None:
        if self.low_fraction.__class__ is not float and not _is_number(self.low_fraction):
            raise InvalidTypeError(f"Telegraph low_fraction is a number, got {self.low_fraction!r}")
        if not 0 < self.low_fraction <= 1:
            raise InvalidValueError(
                f"Telegraph low_fraction is in (0, 1], got {self.low_fraction!r}"
            )
        _positive_time("Telegraph", "dwell_time", self.dwell_time)

    def _path(self, key: int) -> _Switches:
        return _Switches(key, float(self.dwell_time) / _SECOND_NS)

    def _value(self, calibrated: float, seconds: float, path: Any) -> float:
        return calibrated * self.low_fraction if path(seconds) else calibrated


@dataclasses.dataclass(frozen=True)
class RandomWalk:
    """A random walk from the calibrated value: ``sigma`` (in the
    parameter's unit) per square root of ``per``, so its variance at age t
    is ``sigma**2 * t / per``."""

    sigma: float
    per: Time

    def __post_init__(self) -> None:
        _size("RandomWalk", "sigma", self.sigma)
        _positive_time("RandomWalk", "per", self.per)

    def _path(self, key: int) -> _GaussMarkov:
        return _GaussMarkov(key, float(self.per) / _SECOND_NS / 16)

    def _value(self, calibrated: float, seconds: float, path: Any) -> float:
        return calibrated + self.sigma * float(path(seconds)) / math.sqrt(
            float(self.per) / _SECOND_NS
        )


@dataclasses.dataclass(frozen=True)
class ConstantRate:
    """A drift at a constant rate, drawn once per parameter: normal with
    standard deviation ``sigma`` (in the parameter's unit) per ``per``, so
    the value at age t is the calibrated one plus ``rate * t / per``."""

    sigma: float
    per: Time

    def __post_init__(self) -> None:
        _size("ConstantRate", "sigma", self.sigma)
        _positive_time("ConstantRate", "per", self.per)

    def _path(self, key: int) -> float:
        return float(_generator(key, _RATE).standard_normal())

    def _value(self, calibrated: float, seconds: float, path: Any) -> float:
        return calibrated + self.sigma * float(path) * seconds / (float(self.per) / _SECOND_NS)


@dataclasses.dataclass(frozen=True)
class LogWalk:
    """The calibrated value times ``exp`` of a random walk of ``sigma`` per
    square root of ``per``: a value that stays positive and whose spread
    grows with age, with mean ``exp(sigma**2 * t / per / 2)`` times the
    calibrated one at age t."""

    sigma: float
    per: Time

    def __post_init__(self) -> None:
        _size("LogWalk", "sigma", self.sigma)
        _positive_time("LogWalk", "per", self.per)

    def _path(self, key: int) -> _GaussMarkov:
        return _GaussMarkov(key, float(self.per) / _SECOND_NS / 16)

    def _value(self, calibrated: float, seconds: float, path: Any) -> float:
        walk = float(path(seconds)) / math.sqrt(float(self.per) / _SECOND_NS)
        return calibrated * math.exp(self.sigma * walk)


_LAWS = (OrnsteinUhlenbeck, Telegraph, RandomWalk, ConstantRate, LogWalk)


class _OwnLaw:
    """A plain function ``law(calibrated, seconds, w)``, *w* the parameter's
    own Brownian path."""

    __slots__ = ("function",)

    def __init__(self, function: Callable[..., Any]) -> None:
        self.function = function

    def _path(self, key: int) -> _GaussMarkov:
        return _GaussMarkov(key, 1.0)

    def _value(self, calibrated: Any, seconds: float, path: Any) -> Any:
        return self.function(calibrated, seconds, path)


class _Relative:
    """*law*, an ``OrnsteinUhlenbeck`` of a relative size: the calibrated
    value times one plus its offset."""

    __slots__ = ("law",)

    def __init__(self, law: OrnsteinUhlenbeck) -> None:
        self.law = law

    def _path(self, key: int) -> _GaussMarkov:
        return self.law._path(key)

    def _value(self, calibrated: float, seconds: float, path: Any) -> float:
        return calibrated * (1.0 + self.law._offset(seconds, path))


def _hour() -> Time:
    return Time(3600 * _SECOND_NS)


@dataclasses.dataclass(frozen=True)
class ParameterDrift:
    """Typical transmon laws for one qudit: its frequency, T1 and drive
    amplitude drift independently, each part ``None`` to leave it fixed.
    ``Drift({4: ParameterDrift()})`` gives them to qudit 4, and
    ``Drift({i: ParameterDrift() for i in qs.physical_qudits})`` to every
    qudit.

    The defaults are of the size measured on superconducting transmons
    (see the user guide): the frequency wanders by about 20 kHz over an
    hour (``frequency=OrnsteinUhlenbeck(20e3, 3600 * pulse.s)``, in Hz), T1
    drops to half its calibrated value and back, staying about ten minutes
    in each (``t1=Telegraph(0.5, 600 * pulse.s)``), and the drive amplitude
    wanders by about 0.2% over an hour (``amplitude=OrnsteinUhlenbeck(0.002,
    3600 * pulse.s)``, relative to the calibrated amplitude). They are slow:
    an example that wants visible drift in seconds passes faster parts."""

    frequency: OrnsteinUhlenbeck | None = dataclasses.field(
        default_factory=lambda: OrnsteinUhlenbeck(20e3, _hour())
    )
    t1: Telegraph | None = dataclasses.field(
        default_factory=lambda: Telegraph(0.5, Time(600 * _SECOND_NS))
    )
    amplitude: OrnsteinUhlenbeck | None = dataclasses.field(
        default_factory=lambda: OrnsteinUhlenbeck(0.002, _hour())
    )

    def __post_init__(self) -> None:
        for name, kind in (
            ("frequency", OrnsteinUhlenbeck),
            ("t1", Telegraph),
            ("amplitude", OrnsteinUhlenbeck),
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, kind):
                raise InvalidTypeError(
                    f"ParameterDrift {name} is a {kind.__name__} or None, got {value!r}"
                )
        if self.frequency is None and self.t1 is None and self.amplitude is None:
            raise InvalidValueError(
                "ParameterDrift(frequency=None, t1=None, amplitude=None) drifts nothing; "
                "leave the qudit out of the Drift"
            )

    def _laws(self) -> dict[str, Any]:
        """Its laws, keyed as a qudit's are."""
        laws: dict[str, Any] = {}
        if self.frequency is not None:
            laws["frequency_hz"] = self.frequency
        if self.t1 is not None:
            laws["t1_us"] = self.t1
        if self.amplitude is not None:
            laws["drive"] = {"amplitude_scale_rad_per_ns": _Relative(self.amplitude)}
        return laws


# ── Drift ─────────────────────────────────────────────────────────────────


def _law(value: Any, where: str) -> Any:
    """*value*, a law at *where*: a named law or a plain function."""
    if isinstance(value, _LAWS) or value.__class__ is _Relative:
        return value
    if callable(value) and not isinstance(value, type):
        return _OwnLaw(value)
    raise InvalidTypeError(
        f"Drift law at {where} is an OrnsteinUhlenbeck, Telegraph, RandomWalk, ConstantRate, "
        f"LogWalk or a function (calibrated, seconds, w) -> value; got {value!r}"
    )


def _laws_of(fields: Any, where: str, stages: bool = False) -> dict[Any, Any]:
    """The laws *fields* gives one qudit, coupling, drive or readout, or
    with *stages* the stages of an amplifier chain by position."""
    if isinstance(fields, ParameterDrift):
        fields = fields._laws()
    if not isinstance(fields, Mapping):
        raise InvalidTypeError(
            f"Drift's laws at {where} are a dict of laws by the names replace() takes, as "
            f'{{"frequency_hz": law}}, or a ParameterDrift; got {fields!r}'
        )
    laws: dict[Any, Any] = {}
    for name, value in fields.items():
        inner = f"{where}[{name!r}]"
        if stages:
            # A stage of a readout's amplifier chain is named by its position.
            if name.__class__ is not int or not isinstance(value, Mapping):
                raise InvalidTypeError(
                    f"Drift's laws at {where} name the chain's stages by position, as "
                    f'{{0: {{"gain_db": law}}}}; got {name!r}: {value!r}'
                )
            laws[name] = _laws_of(value, inner)
            continue
        if name.__class__ is not str:
            raise InvalidTypeError(f"Drift names a parameter at {where} by a str, got {name!r}")
        laws[name] = (
            _laws_of(value, inner, stages=name == "amplifiers")
            if isinstance(value, Mapping)
            else _law(value, inner)
        )
    return laws


def _target_name(target: Any) -> str:
    return f"qudit {target}" if target.__class__ is int else f"the coupling {target}"


class Drift:
    """A function from time to quantum system: laws on named parameters
    and a seed (see the module docstring). ``drift(qs, age)`` is *qs* at
    *age*, a ``Time`` of 0 or more: it compiles as *qs* and ``simulate``
    plays the laws' values at that age.

    *laws* is a dict: a qudit index, or the pair of qudits of a coupling
    (as ``Coupling.qudits`` names them), to a dict of laws by the names
    ``replace`` takes (or, for a qudit, a ``ParameterDrift``). *seed* (an
    int) fixes every history; ``None`` (the default) draws one, which the
    value keeps, so one ``Drift`` gives the same system at the same age."""

    __slots__ = ("_given", "_laws", "_lock", "_paths", "_seed")

    def __init__(self, laws: Mapping[Any, Any], *, seed: int | None = None) -> None:
        if not isinstance(laws, Mapping):
            raise InvalidTypeError(
                "Drift takes a dict of laws by qudit index or coupling pair, as "
                f'{{4: {{"frequency_hz": law}}}}; got {type(laws).__name__}'
            )
        if seed is None:
            seed = int(np.random.SeedSequence().entropy)  # type: ignore[arg-type]
        elif seed.__class__ is not int or seed < 0:
            raise InvalidTypeError(f"Drift's seed is a non-negative int or None, got {seed!r}")
        # Dicts of its own, so that a change to the caller's dicts changes
        # nothing here, in a copy or in a pickle; the laws themselves are
        # held as given (the named ones are frozen).
        laws = _own_dicts(laws)
        checked: dict[Any, dict[str, Any]] = {}
        pairs: set[frozenset[int]] = set()
        for target, fields in laws.items():
            if target.__class__ is int:
                pass
            elif (
                target.__class__ is tuple
                and len(target) == 2
                and all(q.__class__ is int for q in target)
            ):
                if isinstance(fields, ParameterDrift):
                    raise InvalidTypeError(
                        f"a ParameterDrift gives a qudit its laws, not the coupling {target}"
                    )
                pair = frozenset(target)
                if pair in pairs:
                    a, b = sorted(target)
                    raise InvalidValueError(
                        f"Drift names the coupling of qudits {a} and {b} twice, as {target} and "
                        f"{target[::-1]}; give its laws once"
                    )
                pairs.add(pair)
            else:
                raise InvalidTypeError(
                    "Drift's laws are keyed by a qudit index or a pair of qudit indices "
                    f"(a coupling), got {target!r}"
                )
            checked[target] = _laws_of(fields, f"{_target_name(target)}")
            if "calibrations" in checked[target]:
                owner = _target_name(target)
                instead = (
                    f"drift {owner}'s readout.photons_at_unit_amplitude (the line's "
                    "attenuation) or drive.amplitude_scale_rad_per_ns"
                    if target.__class__ is int
                    else f"drift {owner}'s strength_hz"
                )
                raise InvalidValueError(
                    f"Drift names {owner}'s calibrations: calibrations are what the "
                    f"controller drives the lines with and do not drift; {instead}"
                )
        self._given = laws
        self._laws = checked
        self._seed = seed
        self._paths: dict[tuple[Any, ...], Any] = {}
        self._lock = threading.Lock()

    @property
    def seed(self) -> int:
        """The seed every history is drawn from."""
        return self._seed

    @property
    def laws(self) -> Mapping[Any, Any]:
        """The laws as given, by qudit index or coupling pair; read-only."""
        return _read_only(self._given)

    def _path(self, name: tuple[Any, ...], law: Any) -> Any:
        path = self._paths.get(name)
        if path is None:
            with self._lock:
                path = self._paths.get(name)
                if path is None:
                    path = self._paths[name] = law._path(_key(self._seed, name))
        return path

    def _moved(
        self, value: Any, laws: dict[str, Any], seconds: float, name: tuple[Any, ...], qudit: Any
    ) -> Any:
        """*value* (a qudit, coupling, drive or readout) with its *laws* at
        *seconds*."""
        changes: dict[str, Any] = {}
        for field, law in laws.items():
            here = (*name, field)
            try:
                current = getattr(value, field)
            except AttributeError:
                raise InvalidValueError(
                    f"Drift names {_where(here)}, which {type(value).__name__} does not have"
                ) from None
            stated = current
            if current is None and field == "drive" and value.__class__ is not Coupling:
                current = MicrowaveDrive()
            if current is None and field == "amplitude_scale_rad_per_ns":
                # Derived by the system from the qudit's frequency.
                current = _drive_scale(qudit)
            if (
                current is None
                and field == "photons_at_unit_amplitude"
                and isinstance(value, DispersiveReadout)
            ):
                # Derived by the system from the READOUT calibration's amplitude.
                current = _unit_photons(qudit)
            if current is None and field == "efficiency" and isinstance(value, DispersiveReadout):
                if value.amplifiers:
                    raise InvalidValueError(
                        f"Drift has a law for {_where(here)}, which the amplifier chain gives: "
                        f"drift {_where((*name, 'amplifiers'))} or {_where((*name, 'loss_db'))}"
                    )
                current = 0.5
            if isinstance(law, dict) and current.__class__ is tuple:
                # The stages of a chain, by position.
                stages = list(current)
                for position, inner in law.items():
                    if position.__class__ is not int or not 0 <= position < len(stages):
                        held = f"stages 0 to {len(stages) - 1}" if stages else "no stages"
                        raise InvalidValueError(
                            f"Drift names {_where((*here, position))}, but {_where(here)} has "
                            f"{held}"
                        )
                    stages[position] = self._moved(
                        stages[position], inner, seconds, (*here, position), qudit
                    )
                if stages != list(current):
                    changes[field] = tuple(stages)
                continue
            if isinstance(law, dict):
                if current is None:
                    raise InvalidValueError(
                        f"Drift has laws for {_where(here)}, which the quantum system does not "
                        "state"
                    )
                moved = self._moved(current, law, seconds, here, qudit)
                if moved is not current:
                    changes[field] = moved
                continue
            if current.__class__ is MappingProxyType:
                raise UnsupportedError(
                    f"{_where(here)} is stated per transition ({current!r}), and a law moves "
                    "one number: give it as a number to drift it"
                )
            if current is None or not _is_number(current):
                raise InvalidValueError(
                    f"Drift has a law for {_where(here)}, whose calibrated value is {current!r}: "
                    "a law moves a number the quantum system states"
                )
            new = law._value(float(current), seconds, self._path(here, law))
            # A derived value the law leaves as it was stays unstated.
            if stated is not None or new != current:
                changes[field] = new
        if changes and isinstance(value, (PhysicalQudit, Coupling)):
            _keep_circuit(value, changes)
        return value.replace(**changes) if changes else value

    def __call__(self, quantum_system: QuantumSystem, age: Time) -> QuantumSystem:
        if not isinstance(quantum_system, QuantumSystem):
            raise InvalidTypeError(
                f"a Drift is called with a QuantumSystem and an age, as drift(qs, 4 * pulse.s); "
                f"got {type(quantum_system).__name__}"
            )
        seconds = _seconds(age, "the drift's age")
        twin = (
            quantum_system._twin
            if isinstance(quantum_system, _DriftingQuantumSystem)
            else quantum_system
        )
        if twin.model is None:
            raise UnsupportedError(
                f"quantum system {twin.name!r} has no simulation model (its model is None), so "
                "nothing would play its true values; drift needs a model"
            )
        calibrated = twin.physical_qudits
        true = dict(calibrated)
        couplings = list(twin.couplings)
        for target, laws in self._laws.items():
            if target.__class__ is int:
                if target not in calibrated:
                    raise InvalidValueError(
                        f"Drift names qudit {target}, which quantum system {twin.name!r} does "
                        f"not define (it defines qudits {', '.join(map(str, calibrated))})"
                    )
                qudit = calibrated[target]
                if isinstance(qudit, _HeldQudit):
                    raise UnsupportedError(
                        f"qudit {target} gives no absolute frequency_hz (it is "
                        f"{qudit.frequency_hz!r}), so its true value has no frequency to drift "
                        "from; drift needs qudits with frequencies"
                    )
                moved = self._moved(qudit, laws, seconds, (target,), qudit)
                true[target] = _checked(moved, target, seconds)
                continue
            found = [i for i, c in enumerate(couplings) if set(c.qudits) == set(target)]
            if not found:
                pairs = ", ".join(str(c.qudits) for c in couplings) or "none"
                raise InvalidValueError(
                    f"Drift names the coupling {target}, which quantum system {twin.name!r} does "
                    f"not define (its couplings: {pairs})"
                )
            i = found[0]
            # Its history is the coupling's, whichever order the pair is named in.
            own = (tuple(couplings[i].qudits),)
            couplings[i] = self._moved(couplings[i], laws, seconds, own, None)
        return _DriftingQuantumSystem._made(twin, true, tuple(couplings), float(age))

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not Drift:
            return NotImplemented
        return (self.seed, self._given) == (other.seed, other._given)

    def __hash__(self) -> int:
        return hash(self.seed)

    def __reduce__(self) -> tuple[Any, ...]:
        return (_drift_rebuilt, (self._given, self.seed))

    def __repr__(self) -> str:
        return f"Drift({self._given!r}, seed={self._seed})"


def _own_dicts(laws: Mapping[Any, Any]) -> dict[Any, Any]:
    """*laws* with every nested dict copied and each law as given."""
    return {k: _own_dicts(v) if isinstance(v, Mapping) else v for k, v in laws.items()}


def _read_only(laws: Mapping[Any, Any]) -> Mapping[Any, Any]:
    """*laws* as nested read-only mappings."""
    return MappingProxyType(
        {k: _read_only(v) if isinstance(v, Mapping) else v for k, v in laws.items()}
    )


def _drift_rebuilt(laws: dict[Any, Any], seed: int) -> Drift:
    return Drift(laws, seed=seed)


def _where(name: tuple[Any, ...]) -> str:
    target, *fields = name
    return f"{_target_name(target)}'s {'.'.join(map(str, fields))}"


class _OneQudit:
    """The part of a description ``drive_amplitude_scale`` reads, for one qudit."""

    __slots__ = ("name", "qudits")

    def __init__(self, qudit: PhysicalQudit) -> None:
        self.name = qudit.label or f"qudit {qudit.index}"
        self.qudits = {qudit.index: qudit}


def _drive_scale(qudit: PhysicalQudit) -> float:
    """The rad/ns per unit amplitude the simulator drives *qudit* with."""
    from .base import _Description

    one: Any = _OneQudit(qudit)
    return _Description.drive_amplitude_scale(one, qudit.index)


# What a qudit's and a coupling's coupling lines act through: the qudit's
# tuning (its circuit), the coupling's control and charge coupling. A
# calibration gives them to the qudit or coupling of its own values only, so
# a drifted value would read none: each is kept as given, the circuit being
# the device's at any age (a tuning maps a pulse to a shift from the qudit's
# own frequency, whatever that is).
_CIRCUIT = {PhysicalQudit: ("tuning",), Coupling: ("control", "charge_coupling_hz")}


def _keep_circuit(value: Any, changes: dict[str, Any]) -> None:
    """Add to *changes*, the drifted fields of *value*, its circuit as it
    reads it: what the true value keeps of the calibrated one."""
    kind = PhysicalQudit if isinstance(value, PhysicalQudit) else Coupling
    for field in _CIRCUIT[kind]:
        if field not in changes:
            kept = getattr(value, field)
            if kept is not None:
                changes[field] = kept


def _checked(qudit: PhysicalQudit, carrier: int, seconds: float) -> PhysicalQudit:
    """*qudit*, qudit *carrier*'s true value at *seconds*, if it is one a
    quantum system can have: checked here, so the error names the drift
    and the age and not the system's definition at the next ``simulate``."""
    problems = _qudit_value_problems(qudit, f"qudit {carrier} at drift age {seconds:g} s")
    if problems:
        frequency = qudit.frequency_hz
        drifts = (
            ""
            if frequency is not None and _frequency_frame(frequency) == "absolute"
            else f" (its frequency_hz is {frequency!r}: drift needs qudits with "
            "frequencies, and a true value keeps one)"
        )
        raise InvalidValueError(
            f"the drift's laws give qudit {carrier} values a quantum system cannot have at age "
            f"{seconds:g} s{drifts}",
            problems=problems,
        )
    return qudit


class _DriftingQuantumSystem(QuantumSystem):
    """A quantum system at a drift age (see the module docstring): equal to
    the system it was made from, which it compiles as."""

    _drift = True

    # Set by _made.
    _twin: QuantumSystem
    _true: dict[int, PhysicalQudit]
    _true_couplings: tuple[Coupling, ...]
    _age_ns: float
    _truth: QuantumSystem | None

    @classmethod
    def _made(
        cls,
        twin: QuantumSystem,
        true: dict[int, PhysicalQudit],
        couplings: tuple[Coupling, ...],
        age_ns: float,
    ) -> _DriftingQuantumSystem:
        if twin.mlir_definitions:
            cls = _with_definitions()
        made = cls.__new__(cls)
        state = vars(made)
        state.update(vars(twin))
        state.pop("_pickled", None)
        made.qudits = _Handles(tuple(Qudit(made, p, i) for i, p in enumerate(twin.layout)))
        made._twin = twin
        made._true = true
        made._true_couplings = couplings
        made._age_ns = age_ns
        made._truth = None
        return made

    @property
    def true_qudits(self) -> Mapping[int, PhysicalQudit]:
        """The qudits' true parameters at this age, by carrier index as
        ``physical_qudits``: what ``simulate`` plays."""
        return MappingProxyType(self._true)

    @property
    def true_couplings(self) -> tuple[Coupling, ...]:
        """The couplings' true values at this age, in the order of
        ``couplings``: what ``simulate`` plays."""
        return self._true_couplings

    def _true_system(self) -> QuantumSystem:
        """A quantum system of the true values, for ``simulate``: built at
        its first use."""
        truth = self._truth
        if truth is None:
            twin = self._twin
            truth = QuantumSystem.__new__(QuantumSystem)
            vars(truth).update(vars(twin))
            vars(truth).pop("_pickled", None)
            changes: dict[str, Any] = {"qudits": self._true}
            if self._true_couplings != tuple(twin.couplings):
                changes["couplings"] = self._true_couplings
            truth._description = twin._description.replace(**changes)
            self._truth = truth
        return truth

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuilt, (self._twin, self._true, self._true_couplings, self._age_ns))

    def __repr__(self) -> str:
        return (
            f"<QuantumSystem {self.name} ({_count(len(self.layout), 'qudit')}) at drift age "
            f"{Time(self._age_ns)}>"
        )


_WITH_DEFINITIONS: list[type[_DriftingQuantumSystem]] = []


def _with_definitions() -> type[_DriftingQuantumSystem]:
    """The class of a quantum system at a drift age whose twin has
    calibration definitions: it has them too, ``as_dict`` writes them, and
    ``pulse.load`` runs them. Made at its first use, as the module of the
    definitions is loaded only for a system that has some."""
    if not _WITH_DEFINITIONS:
        from .._calibration_definitions import _WithDefinitions

        made = type(
            "_DriftingWithDefinitions",
            (_DriftingQuantumSystem, _WithDefinitions),
            {"__doc__": "A quantum system at a drift age, with its twin's definitions."},
        )
        _WITH_DEFINITIONS.append(made)
    return _WITH_DEFINITIONS[0]


def _rebuilt(
    twin: QuantumSystem,
    true: dict[int, PhysicalQudit],
    couplings: tuple[Coupling, ...],
    age_ns: float,
) -> _DriftingQuantumSystem:
    return _DriftingQuantumSystem._made(twin, dict(true), tuple(couplings), age_ns)


# ── Compiling ─────────────────────────────────────────────────────────────


def _rebound(lowered: ScheduledKernel, system: QuantumSystem) -> ScheduledKernel:
    """*lowered*, a view of the same module, for *system*."""
    view = lowered.__class__.__new__(lowered.__class__)
    names = _COPIED_SLOTS.get(lowered.__class__)
    if names is None:
        names = _copied_slots(lowered.__class__)
    for name in names:
        try:
            value = getattr(lowered, name)
        except AttributeError:
            continue
        object.__setattr__(view, name, value)
    if hasattr(lowered, "__dict__"):
        vars(view).update(vars(lowered))
    view.quantum_system = system
    return view


def _entry_for(entry: _Entry, system: QuantumSystem) -> _Entry:
    """A kernel cache entry whose program is *system*'s."""
    if entry.lowered.quantum_system is system:
        return entry
    made = entry.__class__.__new__(entry.__class__)
    for name in entry.__class__.__slots__:
        try:
            object.__setattr__(made, name, getattr(entry, name))
        except AttributeError:
            continue
    made.lowered = _rebound(entry.lowered, system)
    return made


def _kept(entry: _Entry, system: QuantumSystem, kernel: Any) -> tuple[_Entry, _Entry]:
    """The entry to keep in *kernel*'s cache for *entry*, compiled for
    *system* (at a drift age): its twin's, so no cached program plays
    another system's true values; and the entry to return. The
    specializations the kernel keeps to schedule again are made its twin's
    too."""
    twin = system._twin
    traced = kernel._traced
    for key, kept in list(traced.items()):
        if kept.lowered.quantum_system is system:
            traced[key] = _entry_for(kept, twin)
    return _entry_for(entry, twin), _entry_for(entry, system)
