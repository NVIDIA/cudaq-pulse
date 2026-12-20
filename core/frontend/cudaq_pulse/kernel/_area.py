# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``area=`` of the waveform constructors while tracing: a waveform asked
for by the rotation it makes, ``gaussian(40 * pulse.ns, area=math.pi,
tone=d.tone)``. Loaded by the first keyword call of a waveform constructor.

The rotation of a pulse of envelope ``A s(t)`` on a transition is the
integral of the Rabi rate the drive gives at that amplitude,
``integral Omega(A s(t)) dt`` (``Drive.rabi_rate_rad_per_ns``). The tone
names the line, its qudit and the transition; the qudit's drive gives
``Omega``. The constructor solves the numbers it was not given and emits the
plain op with them, so the waveform is an ordinary value: it prints,
exports, combines and is chosen as any other. A drive whose response is
linear, ``Omega(A) = A r``, has the closed form ``A = area / (r S)`` with
``S`` the envelope's area per unit amplitude; any other is solved by
integrating the response along the sampled envelope.

What is solved, by what the call gives:

- *duration* (and no amplitude): the amplitude.
- *amplitude* (and no duration): a ceiling; the pulse is the shortest whole
  number of cycles that reaches the area under it, its amplitude trimmed so
  the area is exact.
- neither: the shortest whole number of cycles whose spectrum stays clear
  of the neighbouring transition, ``|F(w)| <= 1% |F(0)|`` at every detuning
  ``w`` from the qudit's anharmonicity out, with the amplitude within the
  controller's ``max_amplitude``. On a qudit without an anharmonicity, the
  amplitude limit alone.
- both: an error naming the conflict.

Shape parameters not given scale with the length (a Gaussian's sigma is a
quarter of it); ``gaussian_square`` solves its flat top instead. For a
linear drive and such a shape the length is a closed form of the area
(``_closed``), the same for a float and for a runtime area, which the module
rounds up (``ir_builder.rounded_up`` and ``larger``): one compile for every
area.

The rotation a waveform is for (its qudits and the rate it was solved at)
stays with it on the builder (``_rotations``), through arithmetic, the arms
of an if and the rounds of a loop: a drive of it at another tone or on a
line of another rate of the qudit scales it to make the same rotation
there, and one on a line of another qudit, a readout or a coupling line is
refused (``_driven``). A trace without area= pays nothing for this.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from .._errors import CompilationError, PulseError, _hide
from .._units import Time
from .ir_builder import IRValue, is_symbolic, larger, rounded_up

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._emitter import PulseIREmitter

# The constructors that take area=, with the count of their parameters that
# are required without it.
REQUIRED = {
    "gaussian": 3,
    "square": 2,
    "drag": 4,
    "cosine": 2,
    "tanh_ramp": 3,
    "gaussian_square": 4,
    "custom": 2,
    "custom_samples": 1,
}
# The bound on the spectrum at the neighbouring transition and beyond, as a
# fraction of its value at 0 (the area).
LEAKAGE = 0.01
# The longest pulse a search tries, in cycles; one whose spectrum it checks
# at each length.
_LONGEST = 1 << 22
_CHECKED = 1 << 14


def keyword_only(fn: Any, bound: Any) -> list[Any]:
    """A keyword call of *fn* that *bound* binds with keyword-only
    parameters: for a waveform constructor, its arguments as a positional
    list without ``area=``, else a list of an ``AreaCall`` that the op's
    arity check emits (``_emit_errors.arity_error``); for any other op, an
    error."""
    fname = getattr(fn, "__name__", fn)
    required = REQUIRED.get(fname)
    if required is None:
        raise CompilationError(f"{fname}: keyword-only parameters", code="wrong_argument")
    kw = bound.kwargs
    if kw["area"] is None and kw["tone"] is None and kw["qudit"] is None:
        # The plain call, as before area=: its arguments in order.
        args = bound.args
        for value in args[:required]:
            if value is None:
                break
        else:
            return list(args)
    given = dict(bound.arguments)
    area = given.pop("area")
    tone = given.pop("tone")
    qudit = given.pop("qudit")
    if area is None:
        if tone is not None or qudit is not None:
            said = "tone=" if qudit is None else "qudit=" if tone is None else "tone= and qudit="
            them = "them" if said == "tone= and qudit=" else "it"
            raise CompilationError(
                f"{fname}(): {said} say what area= rotates; give area= with {them}, or leave "
                f"{them} out",
                code="wrong_argument",
            )
        names = list(given)
        missing = [n for n in names[: REQUIRED[fname]] if given[n] is None]
        if missing:
            which = (
                missing[0] if len(missing) == 1 else ", ".join(missing[:-1]) + " and " + missing[-1]
            )
            one = len(missing) == 1
            raise CompilationError(
                f"{fname}(): {which} {'is' if one else 'are'} missing; give "
                f"{'it' if one else 'them'}, or ask for a rotation with area= and tone=",
                code="wrong_argument",
            )
        return [given[n] for n in names]
    # More arguments than any constructor takes, so that the op's arity
    # check, which only a wrong call reaches, emits it.
    return [AreaCall(fname, given, area, tone, qudit)] * 5


class AreaCall:
    """A waveform constructor called with ``area=``, solved and emitted where
    the op is traced (``emit``)."""

    __slots__ = ("fname", "given", "area", "tone", "qudit")

    def __init__(self, fname: str, given: dict[str, Any], area: Any, tone: Any, qudit: Any):
        self.fname = fname
        self.given = given
        self.area = area
        self.tone = tone
        self.qudit = qudit

    def emit(self, em: PulseIREmitter) -> IRValue:
        fname = self.fname
        target = _Target(em.b, fname, self.tone, self.qudit)
        try:
            waveform = _solved(em, fname, self.given, self.area, target)
        except PulseError:
            raise
        except (ValueError, TypeError, ArithmeticError) as error:
            raise CompilationError(f"{fname}(): {error}", code="wrong_argument") from error
        # The rotation it is for, which a drive at another tone or line
        # makes again (_driven).
        rate = target.rate if target.rate is not None else (None, target.transition)
        _rotations(em.b)[waveform.vid] = (target.qudits, frozenset((rate,)), True, target.peak)
        return waveform


# ── The target: line, qudit, transition, response ────────────────────────


def _aimed(b: Any, said: str, tone: Any) -> tuple[Any, int, tuple[int, ...], tuple[int, int], Any]:
    """What the drive line's tone *tone* names: the quantum system, the
    line's qudit, the qudits the line reaches, the transition and the named
    line's spec (or None)."""
    held = getattr(getattr(tone, "chan", None), "held", None)
    if tone.__class__ is not IRValue or tone.vtype != "tone" or held is None:
        raise CompilationError(
            f"{said}: tone= is a drive line's tone, as d.tone or d.tones[(1, 2)]; got "
            f"{_shown(tone)}",
            code="wrong_argument",
        )
    return _keyed(b, said, held.key)


def _keyed(
    b: Any, said: str, key: tuple[Any, ...]
) -> tuple[Any, int, tuple[int, ...], tuple[int, int], Any]:
    """``_aimed`` of the channel key of a line or tone."""
    transition = key[2] if len(key) == 3 else None
    line_key = key[:2]
    made_by = str(line_key[1])
    if made_by != "get_drive_line":
        kind = "a readout line" if made_by == "get_readout_line" else "a coupling line"
        raise CompilationError(
            f"{said}: tone= is the tone of {kind}, which states no Rabi rate of a qudit, so it "
            "rotates nothing: area= is for a drive line's tone",
            code="wrong_argument",
        )
    system = getattr(getattr(b, "line_tones", None), "__self__", None)
    index = getattr(b, "_qref_to_qudit", {}).get(line_key[0])
    if system is None or index is None:
        raise CompilationError(
            f"{said} needs the quantum system's Rabi rates; this trace has no quantum system",
            code="calibration",
        )
    if index < 0:
        raise CompilationError(
            f"{said} needs the qudit's Rabi rate, and this qudit is a runtime parameter "
            "(annotated Qudit), which each call binds; leave the parameter unannotated, or "
            "give the waveform's amplitude",
            code="calibration",
        )
    spec = None
    named = getattr(b, "named_lines", None)
    if named is not None:
        spec = named.held.get(line_key)
    reached: tuple[int, ...] = (index,)
    broadcast = getattr(b, "broadcast_lines", None)
    if spec is not None and spec.broadcast:
        reached = tuple(spec.qudits)
    elif broadcast:
        entry = broadcast.get(index)
        if entry is not None and entry.values[0].vid == line_key[0]:
            reached = tuple(entry.qudits)
    if transition is None:
        if spec is not None and spec.transition is not None:
            transition = spec.transition
        else:
            transition = b.line_tones(index, False)[0]
    return system, index, reached, transition, spec


class _Target:
    """What ``tone=`` (and ``qudit=``) name: the qudits the rotation is of,
    the transition, the drive's response, the neighbouring transition's
    detuning and the amplitude limit."""

    __slots__ = (
        "qudits",
        "transition",
        "rate",
        "response",
        "alpha",
        "detuning",
        "most",
        "where",
        "peak",
    )

    def __init__(self, b: Any, fname: str, tone: Any, qudit: Any) -> None:
        said = f"{fname}(area=...)"
        # The solved amplitude and the amplitude= ceiling it is under, when
        # both are known while compiling (_solved): a drive at a faster
        # tone scales it (_driven).
        self.peak: tuple[float, float] | None = None
        if tone is None:
            raise CompilationError(
                f"{said} needs tone=, the tone of the transition it rotates, as tone=d.tone or "
                "tone=d.tones[(1, 2)] for d = get_drive_line(q)",
                code="wrong_argument",
            )
        system, _, reached, transition, spec = _aimed(b, said, tone)
        chosen = reached
        if qudit is not None:
            picked = (
                getattr(b, "_qref_to_qudit", {}).get(qudit.vid)
                if qudit.__class__ is IRValue and qudit.vtype == "qref"
                else None
            )
            if picked is None:
                raise CompilationError(
                    f"{said}: qudit= is a qudit of the kernel, got {_shown(qudit)}",
                    code="wrong_argument",
                )
            if picked not in reached:
                raise CompilationError(
                    f"{said}: qudit= is qudit {picked}, and the line of tone= reaches "
                    f"{_qudits(reached)}",
                    code="wrong_argument",
                )
            chosen = (picked,)
        description = system._description
        physical = [description.qudits[q] for q in chosen]
        responses = [_response(spec, q, transition, said) for q in physical]
        rates = {r for r, _ in responses}
        # A drive whose response is not linear is not compared by a rate:
        # one qudit's at a time.
        if len(chosen) > 1 and (len(rates) > 1 or None in rates):
            shown = ", ".join(
                f"qudit {q}: {'its drive model' if r is None else f'{r:.6g} rad/ns'}"
                for q, (r, _) in zip(chosen, responses, strict=True)
            )
            differ = "differ" if len(rates) > 1 else "are not linear"
            raise CompilationError(
                f"{said}: the line of tone= is a broadcast line, and its qudits' Rabi rates on "
                f"{transition} {differ} ({shown}); say whose rotation it is with qudit=",
                code="wrong_argument",
            )
        self.where = said
        self.qudits = frozenset(chosen)
        self.transition = transition
        self.rate, self.response = responses[0]
        alphas = [
            2.0 * math.pi * float(q.anharmonicity_hz) * 1e-9
            for q in physical
            if isinstance(q.anharmonicity_hz, (int, float)) and q.anharmonicity_hz
        ]
        # The anharmonicity in rad/ns (of the qudit nearest its neighbouring
        # transition): the neighbouring transitions of a ladder transition are
        # |alpha| away. A qudit with a carrier per transition (no frequency
        # and no anharmonicity) states none.
        self.alpha = min(alphas, key=abs) if len(alphas) == len(physical) else None
        self.detuning = None if self.alpha is None else abs(self.alpha)
        self.most = _max_amplitude(b, chosen)


def _response(
    spec: Any, qudit: Any, transition: tuple[int, int], said: str
) -> tuple[float | None, Callable[[float], float] | None]:
    """The drive's response on *qudit*: its Rabi rate per unit amplitude for
    a linear one, else the response itself."""
    from ..quantum_systems.base import _SCALED_DRIVES, Drive

    if spec is not None and spec.scale is not None and (spec.transition or (0, 1)) == transition:
        return float(spec.scale), None
    drive = qudit.drive
    if drive is None:
        raise CompilationError(
            f"{said}: qudit {qudit.index} has no drive, so no Rabi rate",
            code="calibration",
        )
    if type(drive) in _SCALED_DRIVES:
        return float(drive.rabi_rate_rad_per_ns(1.0, qudit, transition)), None
    if type(drive).rabi_rate_rad_per_ns is Drive.rabi_rate_rad_per_ns:
        raise CompilationError(
            f"{said}: qudit {qudit.index}'s drive, a {type(drive).__name__}, states no Rabi "
            "response (Drive.rabi_rate_rad_per_ns), so area= has nothing to solve through; "
            "give the amplitude",
            code="calibration",
        )
    return None, lambda amplitude: float(drive.rabi_rate_rad_per_ns(amplitude, qudit, transition))


def _max_amplitude(b: Any, qudits: tuple[int, ...]) -> float | None:
    """The lowest ``Controller.max_amplitude`` of the controllers that drive
    *qudits*, or ``None``: no limit."""
    machine = getattr(b, "machine", None)
    controller = getattr(machine, "controller", None)
    if controller is not None:
        return controller.max_amplitude  # type: ignore[no-any-return]
    system = getattr(machine, "_system", None)
    if system is None:
        return None
    owners = system._line_owners
    limits = [
        system.controllers[owner].max_amplitude
        for q in qudits
        if (owner := owners.get(("drive", q))) is not None
    ]
    limits = [m for m in limits if m is not None]
    return min(limits) if limits else None


def _shown(value: Any) -> str:
    if value.__class__ is IRValue:
        return {"drive_line": "a drive line", "readout_line": "a readout line"}.get(
            value.vtype, f"a {value.vtype}"
        )
    return repr(value)


def _qudits(qudits: tuple[int, ...]) -> str:
    return f"qudit {qudits[0]}" if len(qudits) == 1 else f"qudits {list(qudits)}"


# ── Shapes ────────────────────────────────────────────────────────────────


class _Shape:
    """A waveform family at a length: its parameters in cycles, its area per
    unit amplitude in ns, and its envelope at unit amplitude (of the time in
    ns from the start)."""

    __slots__ = ("cycles", "length_ns", "params", "area_ns", "envelope")

    def __init__(
        self,
        cycles: int,
        length_ns: float,
        params: list[Any],
        area_ns: float,
        envelope: Callable[[Any], Any],
    ) -> None:
        self.cycles = cycles
        self.length_ns = length_ns
        self.params = params
        self.area_ns = area_ns
        self.envelope = envelope


def _gaussian_area(length_ns: float, sigma_ns: float) -> float:
    return (
        sigma_ns
        * math.sqrt(2.0 * math.pi)
        * math.erf(length_ns / (2.0 * math.sqrt(2.0) * sigma_ns))
    )


def _family(
    fname: str,
    given: dict[str, Any],
    clock: float,
    alpha: float | None,
    said: str,
    alone: bool = False,
) -> Callable[[int], _Shape]:
    """*fname*'s shape at a length in cycles, its parameters the user gave
    kept and the others scaled with the length (``gaussian_square``: its
    flat top solved by the length). *alone*: the length is to be clear of
    the neighbouring transition, which a Gaussian's sigma may forbid."""
    import numpy as np

    if fname == "square":

        def square(n: int) -> _Shape:
            return _Shape(n, n / clock, [n, None], n / clock, lambda t: np.ones_like(t))

        square.scaling = "square"  # type: ignore[attr-defined]
        return square
    if fname == "cosine":

        def cosine(n: int) -> _Shape:
            length = n / clock
            return _Shape(
                n,
                length,
                [n, None],
                length / 2.0,
                lambda t: (1.0 - np.cos(2.0 * np.pi * t / length)) / 2.0,
            )

        cosine.scaling = "cosine"  # type: ignore[attr-defined]
        return cosine
    if fname in ("gaussian", "drag", "tanh_ramp"):
        fixed = _cycles(given.get("sigma"), "sigma", clock, said)
        if alone and fixed is not None and fname != "tanh_ramp" and alpha:
            # However long, a Gaussian's spectrum at w is exp(-(w sigma)**2 / 2)
            # of its area at the least: one of a smaller sigma is never clear.
            least = math.sqrt(2.0 * math.log(1.0 / LEAKAGE)) / abs(alpha) * clock
            if fixed < least:
                raise CompilationError(
                    f"{said}: a Gaussian of sigma {fixed / clock:g} ns is never clear of the "
                    f"neighbouring transition, {abs(alpha) / (2.0 * math.pi) * 1e3:.4g} MHz away, "
                    f"however long: its spectrum there stays above {LEAKAGE:g} of its area; "
                    f"give sigma of at least {least / clock:.4g} ns, a duration or an amplitude",
                    code="wrong_argument",
                )
        beta = _cycles(given.get("beta"), "beta", clock, said) if fname == "drag" else None
        if fname == "drag" and beta is None:
            # -1 / alpha, alpha the anharmonicity in rad/ns, in cycles: the
            # DRAG coefficient that cancels the leading leakage.
            beta = -clock / alpha if alpha else 0.0

        def gaussian(n: int) -> _Shape:
            sigma = n / 4.0 if fixed is None else fixed
            length, width = n / clock, sigma / clock
            middle = length / 2.0
            if fname == "tanh_ramp":
                return _Shape(
                    n,
                    length,
                    [n, None, sigma],
                    length / 2.0,
                    lambda t: (1.0 + np.tanh((t - middle) / width)) / 2.0,
                )
            params = [n, None, sigma] if beta is None else [n, None, sigma, beta]
            return _Shape(
                n,
                length,
                params,
                _gaussian_area(length, width),
                lambda t: np.exp(-((t - middle) ** 2) / (2.0 * width * width)),
            )

        if fixed is None:
            # Its sigma scales with its length: tanh_ramp's own spectrum, the
            # Gaussian's for gaussian and drag (DRAG's in-phase envelope).
            gaussian.scaling = "tanh_ramp" if fname == "tanh_ramp" else "gaussian"  # type: ignore[attr-defined]
        return gaussian
    # gaussian_square: edges of at least 2 sigma each, whole cycles together,
    # and a flat top of n - edges cycles.
    sigma = _cycles(given.get("sigma"), "sigma", clock, said)
    if sigma is None:
        sigma = _clear_sigma(clock, None if alpha is None else abs(alpha), said)
    edges = _edges(sigma)

    def flat_top(n: int) -> _Shape:
        return _flat_top(n, sigma, max(n - edges, 0), clock)

    flat_top.shortest = edges  # type: ignore[attr-defined]
    flat_top.sigma = sigma  # type: ignore[attr-defined]
    return flat_top


def _edges(sigma: float) -> int:
    """The cycles of a gaussian_square's two edges, each at least 2 *sigma*
    long: the fewest even number (the edges are of equal whole length)."""
    edges = max(2, math.ceil(4.0 * sigma - 1e-9))
    return edges + edges % 2


def _flat_top(n: int, sigma: float, top: int, clock: float) -> _Shape:
    """A gaussian_square of *n* cycles, edge sigma *sigma* and flat top *top*
    (cycles)."""
    import numpy as np

    length, width = n / clock, sigma / clock
    edge = (n - top) / 2.0 / clock
    rise = math.sqrt(2.0 * math.pi) * width * math.erf(edge / (math.sqrt(2.0) * width))

    def envelope(t: Any) -> Any:
        before = np.exp(-((t - edge) ** 2) / (2.0 * width * width))
        after = np.exp(-((t - (length - edge)) ** 2) / (2.0 * width * width))
        return np.where(t < edge, before, np.where(t < length - edge, 1.0, after))

    return _Shape(n, length, [n, None, sigma, top], top / clock + rise, envelope)


def _clear_sigma(clock: float, detuning: float | None, said: str) -> float:
    """The sigma in cycles of the shortest Gaussian (four sigma long) clear of
    the neighbouring transition."""
    if detuning is None:
        raise CompilationError(
            f"{said}: give sigma=; the qudit states no anharmonicity, from which the "
            "edges would be made clear of the neighbouring transition",
            code="wrong_argument",
        )
    return _crossing("gaussian") / detuning * clock / 4.0


# For each shape whose parameters scale with its length T, the least
# ``x = w T`` from which its spectrum stays within ``LEAKAGE`` of its area
# (``_crossing_of`` computes them; a test computes them again).
_CROSSINGS = {
    "square": 198.1899747167481,
    "cosine": 17.565939520136453,
    "gaussian": 41.94477260351414,
    "tanh_ramp": 198.8076825872995,
}


def _crossing(fname: str) -> float:
    """``_CROSSINGS[fname]``: clear of a transition ``w`` away once
    ``T >= x / w``."""
    return _CROSSINGS[fname]


def _crossing_of(fname: str) -> float:
    """The least ``x = w T`` from which *fname*'s spectrum, its parameters
    scaled with its length T, stays within ``LEAKAGE`` of its area."""
    import numpy as np

    samples = 8192
    u = (np.arange(samples) + 0.5) / samples
    shape = {
        "square": np.ones_like(u),
        "cosine": (1.0 - np.cos(2.0 * np.pi * u)) / 2.0,
        "gaussian": np.exp(-((u - 0.5) ** 2) / (2.0 * 0.25**2)),
        "tanh_ramp": (1.0 + np.tanh((u - 0.5) / 0.25)) / 2.0,
    }[fname]
    level = LEAKAGE * float(shape.mean())

    def clear(x: float) -> bool:
        return _peak(shape, u, x) <= level

    hi = 1.0
    while not clear(hi):
        hi *= 2.0
    lo = hi / 2.0
    for _ in range(40):
        middle = (lo + hi) / 2.0
        lo, hi = (lo, middle) if clear(middle) else (middle, hi)
    return hi


def _peak(shape: Any, u: Any, x: float) -> float:
    """The largest ``|F(w)|`` of *shape* (sampled at *u* over a unit length)
    for ``w`` in ``[x, x + 6 pi]``, three sidelobes past *x*: past them its
    sidelobes only fall."""
    import numpy as np

    frequencies = np.linspace(x, x + 6.0 * np.pi, 193)
    # A few frequencies at a time: at most about 16 MB of phases.
    step = max(1, (1 << 20) // len(u))
    peak = 0.0
    for at in range(0, len(frequencies), step):
        phases = np.exp(-1j * np.outer(frequencies[at : at + step], u))
        peak = max(peak, float(np.abs(phases @ shape).max()))
    return peak / len(u)


def _clear(shape: _Shape, clock: float, detuning: float) -> bool:
    """Whether *shape*'s spectrum stays within ``LEAKAGE`` of its area from
    *detuning* (rad/ns) out."""
    import numpy as np

    length = shape.cycles / clock
    samples = max(512, math.ceil(32.0 * (detuning * length + 6.0 * math.pi)))
    u = (np.arange(samples) + 0.5) / samples
    values = shape.envelope(u * length)
    return _peak(values, u, detuning * length) <= LEAKAGE * float(values.mean())


def _cycles(value: Any, what: str, clock: float, said: str) -> float | None:
    """*value*, a time or a number of cycles, in cycles (``None`` stays)."""
    if value is None:
        return None
    if is_symbolic(value):
        raise CompilationError(
            f"{said}: {what} is a runtime value; with area= the waveform's {what} must be known "
            "while the kernel compiles (the area itself may be a runtime value)",
            code="runtime_value",
        )
    if value.__class__ is Time:
        return float(value) * clock
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CompilationError(
            f"{said}: {what} is a number of cycles or a time, got {value!r}", code="wrong_argument"
        )
    return float(value)


# ── Solving ───────────────────────────────────────────────────────────────


def _solved(
    em: PulseIREmitter, fname: str, given: dict[str, Any], area: Any, target: _Target
) -> IRValue:
    b = em.b
    clock = float(getattr(b, "clock_ghz", 2.0))
    said = target.where
    runtime = is_symbolic(area)
    if not runtime and (
        isinstance(area, bool) or not isinstance(area, (int, float)) or not math.isfinite(area)
    ):
        raise CompilationError(
            f"{said}: area is a rotation in radians, a finite real number, got {area!r}",
            code="wrong_argument",
        )
    if runtime and target.rate is None:
        raise CompilationError(
            f"{said}: the area is a runtime value, and the drive's response is not linear, so "
            "the amplitude is not proportional to it; give the area while the kernel compiles",
            code="runtime_value",
        )
    if fname in ("custom", "custom_samples"):
        return _scaled(em, fname, given, area, target, clock)
    duration, amplitude = given["duration"], given["amplitude"]
    if duration is not None and amplitude is not None:
        raise CompilationError(
            f"{said} was given a duration, an amplitude and an area: the area fixes one of the "
            "other two; leave out the amplitude (solved for the duration) or the duration "
            "(the shortest pulse under the amplitude)",
            code="wrong_argument",
        )
    if amplitude is not None:
        if is_symbolic(amplitude):
            raise CompilationError(
                f"{said}: the amplitude ceiling must be known while the kernel compiles",
                code="runtime_value",
            )
        if (
            isinstance(amplitude, bool)
            or not isinstance(amplitude, (int, float))
            or not amplitude > 0
            or not math.isfinite(amplitude)
        ):
            raise CompilationError(
                f"{said}: with area=, amplitude is the ceiling of the pulse's peak, a positive "
                f"real number, got {amplitude!r}",
                code="wrong_argument",
            )
    if fname == "gaussian_square" and given.get("width") is not None:
        if duration is None:
            raise CompilationError(
                f"{said} solves the flat top of a gaussian_square when its length is not given; "
                "leave out width=, or give the duration",
                code="wrong_argument",
            )
    if duration is not None:
        n = _whole(duration, clock, said)
        shape = _at_length(fname, given, n, clock, target, said)
    else:
        family = _family(fname, given, clock, target.alpha, said, alone=amplitude is None)
        if amplitude is None and target.detuning is None and target.most is None:
            raise CompilationError(
                f"{said} needs a duration or an amplitude here: the qudit states no "
                "anharmonicity and its controller no max_amplitude, so nothing bounds "
                "the pulse",
                code="wrong_argument",
            )
        if target.rate is not None and (
            getattr(family, "scaling", None) is not None or fname == "gaussian_square"
        ):
            params = _closed(fname, family, target, area, amplitude, clock, said)
            _peaked(target, params[1], amplitude)
            (waveform,) = em._emit_pulse_call(fname, params)
            return waveform  # type: ignore[no-any-return]
        if runtime:
            raise CompilationError(
                f"{said}: the area is a runtime value, and with sigma given the length that "
                "makes it is found by a search the program cannot run; give the duration, or "
                "leave sigma out so that it scales with the length",
                code="runtime_value",
            )
        need = abs(float(area))
        if amplitude is not None:
            ceiling = float(amplitude)
            shape = _shortest(family, lambda s: _rotation(target, ceiling, s) >= need, said)
        else:
            if fname == "gaussian_square":
                _edges_clear(family, target, clock, said)
            # A spectrum checked at each length: within _CHECKED cycles.
            shape = _shortest(family, _fits(fname, family, target, need, clock), said, _CHECKED)
    solved = _amplitude(target, area, shape, said)
    if duration is None and target.rate is not None:
        solved = _capped(solved, float(amplitude) if amplitude is not None else target.most)
    _peaked(target, solved, amplitude)
    params = list(shape.params)
    params[1] = solved
    (waveform,) = em._emit_pulse_call(fname, params)
    return waveform  # type: ignore[no-any-return]


def _peaked(target: _Target, solved: Any, ceiling: Any) -> None:
    # The solved amplitude under an amplitude= ceiling, both known while
    # compiling: kept with the waveform for a drive at a faster tone.
    if ceiling is not None and not is_symbolic(solved):
        target.peak = (abs(float(solved)), float(ceiling))


def _whole(duration: Any, clock: float, said: str) -> int:
    if is_symbolic(duration):
        raise CompilationError(
            f"{said}: with area=, the duration must be known while the kernel compiles (the "
            "area may be a runtime value)",
            code="runtime_value",
        )
    if duration.__class__ is float:
        raise CompilationError(
            f"{said}: duration is a float ({duration!r}). Durations are an int number of "
            "cycles, or a time with units, as 80 or 40 * pulse.ns",
            code="invalid_duration",
        )
    cycles = _cycles(duration, "duration", clock, said)
    assert cycles is not None
    n = round(cycles)
    if abs(cycles - n) > 1e-9 or n < 1:
        raise CompilationError(
            f"{said}: the duration is {cycles:g} cycles; a waveform lasts a whole, positive "
            "number of cycles",
            code="invalid_duration",
        )
    return n


def _at_length(
    fname: str, given: dict[str, Any], n: int, clock: float, target: _Target, said: str
) -> _Shape:
    """*fname* at *n* cycles with the parameters given; a gaussian_square's
    sigma, when not given, an eighth of the length (a quarter of what its
    flat top leaves, when that is given), and its flat top, when not given,
    what edges of 2 sigma leave."""
    if fname != "gaussian_square":
        return _family(fname, given, clock, target.alpha, said)(n)
    sigma = _cycles(given.get("sigma"), "sigma", clock, said)
    top = _cycles(given.get("width"), "width", clock, said)
    if sigma is None:
        sigma = n / 8.0 if top is None else (n - top) / 4.0
    if top is None:
        top = float(n - min(_edges(sigma), n - n % 2))
    if not (sigma > 0 and 0 <= top <= n and float(top).is_integer()):
        raise CompilationError(
            f"{said}: a gaussian_square of {n} cycles takes a positive sigma and a flat top of "
            f"a whole 0 to {n} cycles; got sigma {sigma:g} and width {top:g} cycles",
            code="wrong_argument",
        )
    return _flat_top(n, sigma, int(top), clock)


def _rotation(target: _Target, amplitude: float, shape: _Shape) -> float:
    """The rotation of *shape* at *amplitude*: ``integral Omega(A s(t)) dt``."""
    if target.rate is not None:
        return target.rate * amplitude * shape.area_ns
    import numpy as np

    response = target.response
    assert response is not None
    # Eight points a cycle, each the middle of its interval.
    count = shape.cycles * 8
    values = shape.envelope((np.arange(count) + 0.5) * (shape.length_ns / count))
    return math.fsum(response(amplitude * float(v)) for v in values) * (shape.length_ns / count)


def _amplitude(target: _Target, area: Any, shape: _Shape, said: str) -> Any:
    """The amplitude at which *shape* makes *area*."""
    if shape.area_ns <= 0:
        raise CompilationError(f"{said}: the envelope has no area", code="wrong_argument")
    if target.rate is not None:
        if is_symbolic(area):
            return area * (1.0 / (target.rate * shape.area_ns))
        return float(area) / (target.rate * shape.area_ns)
    need = abs(float(area))
    hi = 1.0
    while _rotation(target, hi, shape) < need:
        hi *= 2.0
        if hi > 1e12:
            raise CompilationError(
                f"{said}: the drive's response never reaches a rotation of {need:g} rad over "
                f"{shape.cycles} cycles",
                code="wrong_argument",
            )
    lo = 0.0
    for _ in range(200):
        middle = (lo + hi) / 2.0
        if _rotation(target, middle, shape) < need:
            lo = middle
        else:
            hi = middle
        if hi - lo <= 1e-15 * hi:
            break
    return math.copysign((lo + hi) / 2.0, float(area))


def _closed(
    fname: str,
    family: Callable[[int], _Shape],
    target: _Target,
    area: Any,
    ceiling: Any,
    clock: float,
    said: str,
) -> list[Any]:
    """The parameters of the shortest *fname* that makes *area* under
    *ceiling* (else the controller's limit and the neighbouring
    transition), on a linear drive and for a shape whose area grows with its
    length by a fixed amount a cycle: a closed form, the same for an area
    known while compiling and for one each call gives (``rounded_up`` and
    ``larger`` of it), so a sweep compiles once and makes the lengths a
    compile for each value makes."""
    rate = target.rate
    assert rate is not None
    most = target.most if ceiling is None else float(ceiling)
    need = larger(area, -area)
    runtime = is_symbolic(area)
    if fname == "gaussian_square":
        if ceiling is None:
            _edges_clear(family, target, clock, said)
        sigma: float = family.sigma  # type: ignore[attr-defined]
        edges: int = family.shortest  # type: ignore[attr-defined]
        rise = _flat_top(edges, sigma, 0, clock).area_ns
        top: Any = 0.0
        if most is not None:
            top = larger(rounded_up(need * (clock / (abs(rate) * most)) - rise * clock), 0.0)
        if runtime and is_symbolic(top):
            amplitude = _capped(area * (1.0 / rate) / (top * (1.0 / clock) + rise), most)
            return [top + float(edges), amplitude, sigma, top]
        if top > _LONGEST:
            raise CompilationError(
                f"{said}: no pulse of up to {_LONGEST} cycles makes this rotation; give a "
                "larger amplitude, or a duration",
                code="limit_exceeded",
            )
        shape = _flat_top(int(top) + edges, sigma, int(top), clock)
    else:
        per = family(1).area_ns
        least = 1.0
        if ceiling is None and target.detuning is not None:
            scaling: str = family.scaling  # type: ignore[attr-defined]
            least = float(max(1, math.ceil(_crossing(scaling) / target.detuning * clock - 1e-9)))
        n: Any = least
        if most is not None:
            n = larger(rounded_up(need * (1.0 / (abs(rate) * most * per))), least)
        if runtime and is_symbolic(n):
            amplitude = _capped(area * (1.0 / (rate * per)) / n, most)
            sigma_beta = family(1).params[2:]
            params = [n, amplitude]
            if sigma_beta:
                # sigma a quarter of the length; drag's beta as it is.
                params.append(n * 0.25)
                params.extend(sigma_beta[1:])
            return params
        if n > _LONGEST:
            raise CompilationError(
                f"{said}: no pulse of up to {_LONGEST} cycles makes this rotation; give a "
                "larger amplitude, or a duration",
                code="limit_exceeded",
            )
        shape = family(int(n))
    params = list(shape.params)
    params[1] = _capped(_amplitude(target, area, shape, said), most)
    return params


def _capped(amplitude: Any, most: float | None) -> Any:
    """*amplitude*, a solved length's, within ``[-most, most]``: the
    division that trims it to the area may round it one ulp over the
    ceiling it was solved under, which costs the area at most one ulp."""
    if most is None:
        return amplitude
    if is_symbolic(amplitude):
        return -larger(-larger(amplitude, -most), -most)
    return max(-most, min(amplitude, most))


_EDGES_CLEAR: dict[tuple[float, float, float], bool] = {}


def _edges_clear(family: Any, target: _Target, clock: float, said: str) -> None:
    """Refuse a gaussian_square whose edges leave it unclear of the
    neighbouring transition at a flat top it may have: checked at flat tops
    of 0 to 64 cycles (a longer top only adds area), once per sigma."""
    detuning = target.detuning
    if detuning is None:
        return
    sigma, edges = family.sigma, family.shortest
    key = (sigma, detuning, clock)
    clear = _EDGES_CLEAR.get(key)
    if clear is None:
        clear = _EDGES_CLEAR[key] = all(
            _clear(_flat_top(edges + top, sigma, top, clock), clock, detuning)
            for top in (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
        )
    if not clear:
        least = _crossing("gaussian") / detuning / 4.0
        raise CompilationError(
            f"{said}: a gaussian_square with edges of sigma {sigma / clock:g} ns is not clear of "
            "the neighbouring transition at every flat top; give sigma of at least "
            f"{least:.4g} ns (or leave it out), a duration or an amplitude",
            code="wrong_argument",
        )


def _fits(
    fname: str, family: Callable[[int], _Shape], target: _Target, need: float, clock: float
) -> Callable[[_Shape], bool]:
    """Whether a shape is clear of the neighbouring transition and reaches
    *need* within the amplitude limit. A shape whose parameters scale with
    its length is clear from a length on (``_crossing``); one with a sigma
    given is checked at each length; a gaussian_square's edges are made
    clear by its sigma."""
    detuning, most = target.detuning, target.most
    scaling = getattr(family, "scaling", None)
    floor = 0
    checked = detuning is not None and fname != "gaussian_square"
    if checked and scaling is not None:
        assert detuning is not None
        floor = math.ceil(_crossing(scaling) / detuning * clock - 1e-9)
        checked = False

    def fits(shape: _Shape) -> bool:
        if shape.cycles < floor:
            return False
        if most is not None and _rotation(target, most, shape) < need:
            return False
        return not checked or _clear(shape, clock, detuning)  # type: ignore[arg-type]

    return fits


def _shortest(
    family: Callable[[int], _Shape],
    fits: Callable[[_Shape], bool],
    said: str,
    longest: int = _LONGEST,
) -> _Shape:
    """The shape of the fewest cycles up to *longest* that *fits*, which
    holds for every length past the first that it holds for."""
    lo = getattr(family, "shortest", 1) - 1
    hi = max(lo + 1, 1)
    while not fits(family(hi)):
        lo = hi
        hi *= 2
        if hi > longest:
            if lo < longest and fits(family(longest)):
                hi = longest
                break
            raise CompilationError(
                f"{said}: no pulse of up to {longest} cycles makes this rotation"
                + (" clear of the neighbouring transition" if longest < _LONGEST else "")
                + "; give a larger amplitude, or a duration",
                code="limit_exceeded",
            )
    while hi - lo > 1:
        middle = (lo + hi) // 2
        if fits(family(middle)):
            hi = middle
        else:
            lo = middle
    return family(hi)


# ── Envelopes the user gives ──────────────────────────────────────────────


def _scaled(
    em: PulseIREmitter,
    fname: str,
    given: dict[str, Any],
    area: Any,
    target: _Target,
    clock: float,
) -> IRValue:
    """``custom`` or ``custom_samples`` scaled to make *area*: their area is
    the sum of their samples times the time each lasts."""
    said = target.where
    if fname == "custom":
        duration, function = given["duration"], given["envelope_fn"]
        n = _whole(duration, clock, said)
        if not callable(function):
            raise CompilationError(
                f"{said}: envelope_fn is a function f(t) of the time in cycles",
                code="wrong_argument",
            )
        from ._emitter import _sample_envelope

        # As custom() samples it, at the lines' rate when they state one.
        rate = getattr(em.b, "sample_rate", None)
        values = [complex(v).real for v in _sample_envelope(n, function, rate)]
        area_ns = math.fsum(values) / clock * (1.0 if rate is None else rate[1] / rate[0])
        (wave,) = em._emit_pulse_call("custom", [duration, function])
    else:
        samples, rate = given["samples"], given["sample_rate_ghz"]
        values = [float(v) for v in samples]
        area_ns = math.fsum(values) / (clock if rate is None else float(rate))
        (wave,) = em._emit_pulse_call("custom_samples", [samples, rate])
    if target.rate is None:
        raise CompilationError(
            f"{said}: a {fname} envelope is scaled to its area through a linear drive only, and "
            f"the drive of {_qudits(tuple(sorted(target.qudits)))} is not linear; give the "
            "envelope at its amplitude",
            code="calibration",
        )
    if area_ns == 0:
        raise CompilationError(f"{said}: the envelope has no area", code="wrong_argument")
    factor = area * (1.0 / (target.rate * area_ns))
    (scaled,) = em._emit_pulse_call("wf_scale", [wave, factor])
    return scaled  # type: ignore[no-any-return]


# ── At drive() ────────────────────────────────────────────────────────────
#
# A waveform made with area= keeps the rotation it is for: the builder of
# its trace records, by waveform id, the qudits, the Rabi rates (rad/ns at
# amplitude 1) it was solved at, and whether it is that waveform scaled
# (scales, negation, a derivative, sums of such of one rate) or holds more.
# A drive of it at another tone or on another line with another rate makes
# the rotation again: the waveform scaled by the ratio of the rates (its
# length stays, chosen for tone=). The builder records through every op
# that makes a waveform of one, the arms of an if and the values a loop
# carries, and checks every drive it writes, whoever calls it.


# A recorded rotation: (qudits, rates, scaled only).
_Intent = tuple[frozenset[int], frozenset[Any], bool, "tuple[float, float] | None"]

_DRIVES = frozenset(("pulse.drive", "pulse.readout", "pulse.probe", "pulse.drive_baseband"))
# Ops whose waveform is a multiple of their first operand's.
_SCALES = frozenset(("pulse.wf_scale", "pulse.wf_neg", "pulse.derivative"))
_SUMS = frozenset(("pulse.wf_add", "pulse.wf_sub"))
# Coupling-line drives the packed builder writes without emit (_coupling).
_COUPLING_DRIVES = (45, 51)

_ROTATING: dict[type, type] = {}


def _rotating(cls: type) -> type:
    """*cls*, a builder's class, as it is once its trace has made a waveform
    with area=: each op it emits comes here first. A trace without area=
    keeps its builder's class and pays nothing for this."""
    made = _ROTATING.get(cls)
    if made is None:
        base_emit = cls.emit  # type: ignore[attr-defined]
        base_insert = getattr(cls, "insert", None)
        base_rollback = getattr(cls, "rollback", None)
        base_put = getattr(cls, "_put", None)
        base_select = getattr(cls, "select", None)

        def emit(
            self: Any,
            kind: str,
            operands: tuple[IRValue, ...] = (),
            result_types: tuple[str, ...] = (),
            attrs: dict[str, Any] | None = None,
        ) -> tuple[IRValue, ...]:
            record = self._area_rotations
            if (
                kind in _DRIVES
                and len(operands) > 1
                and getattr(operands[1], "vid", None) in record
            ):
                operands = _driven(self, base_emit, kind, operands)
            results: tuple[IRValue, ...] = base_emit(self, kind, operands, result_types, attrs)
            if kind == "scf.yield":
                self._area_yields = (self._area_then, operands)
                self._area_then = None
            elif kind == "scf.if_end":
                then, other = self._area_yields
                _merged(record, results, then or (), other)
            elif kind == "scf.for_end":
                _merged(record, results, self._area_yields[1], operands)
            elif results and results[0].vtype == "waveform":
                _carried(record, kind, operands, results[0])
            return results

        def insert(self: Any, index: int, kind: str, operands: tuple[IRValue, ...]) -> None:
            base_insert(self, index, kind, operands)  # type: ignore[misc]
            if kind == "scf.yield":
                self._area_then = operands

        def rollback(self: Any, checkpoint: tuple[Any, ...]) -> None:
            base_rollback(self, checkpoint)  # type: ignore[misc]
            # Ids from the checkpoint's next one on are made again.
            first = checkpoint[1]
            record = self._area_rotations
            for vid in [v for v in record if v >= first]:
                del record[vid]

        def put(self: Any, words: Any) -> None:
            if words and words[0] & 0xFF in _COUPLING_DRIVES and words[2] in self._area_rotations:
                raise _wrong_line(self._area_rotations[words[2]][0], "drive", "a coupling line")
            base_put(self, words)  # type: ignore[misc]

        def select(self: Any, value: Any, dtype: str, specializes: bool = True) -> int:
            vid: int = base_select(self, value, dtype, specializes)  # type: ignore[misc]
            if dtype == "waveform":
                _merged(
                    self._area_rotations,
                    (IRValue(vid, "waveform"),),
                    (value.then,),
                    (value.other,),
                )
            return vid

        body: dict[str, Any] = {"_area_rotating": True, "emit": emit}
        if base_insert is not None:
            body["insert"] = insert
        if base_rollback is not None and getattr(cls, "checkpoint", None) is not None:
            body["rollback"] = rollback
        if base_put is not None:
            body["_put"] = put
        if base_select is not None:
            body["select"] = select
        made = _ROTATING[cls] = type(cls.__name__, (cls,), body)
    return made


def _rotations(builder: Any) -> dict[int, _Intent]:
    """The record of *builder*: by waveform id, the rotation of each waveform
    made with area= or of one; the builder, from the first, of its
    ``_rotating`` class, and the emit wrappers made before (which hold its
    emit as it was) calling it."""
    record: dict[int, _Intent] | None = builder.__dict__.get("_area_rotations")
    if record is None:
        record = builder.__dict__["_area_rotations"] = {}
        builder.__dict__["_area_then"] = None
        builder.__dict__["_area_yields"] = (None, ())
        if not getattr(builder, "_area_rotating", False):
            old = builder.__class__.emit
            builder.__class__ = _rotating(builder.__class__)
            _rewired(builder, old, builder.__class__.emit.__get__(builder))
    return record


def _rewired(builder: Any, old: Any, new: Any) -> None:
    """Point the emit wrappers on *builder* (an instance ``emit``, and the
    choices' ``_unwatched_emit``), and the wrappers each holds, at *new*
    where they hold the builder's emit *old* as it was."""

    def stale(value: Any) -> bool:
        return (
            getattr(value, "__self__", None) is builder and getattr(value, "__func__", None) is old
        )

    for name in ("emit", "_unwatched_emit"):
        if stale(builder.__dict__.get(name)):
            builder.__dict__[name] = new
    todo = [builder.__dict__.get("emit"), builder.__dict__.get("_unwatched_emit")]
    seen: set[int] = set()
    while todo:
        fn = todo.pop()
        if fn is None or id(fn) in seen:
            continue
        seen.add(id(fn))
        for cell in getattr(fn, "__closure__", None) or ():
            try:
                held = cell.cell_contents
            except ValueError:
                continue
            if stale(held):
                cell.cell_contents = new
            elif callable(held) and getattr(held, "__closure__", None):
                todo.append(held)


def _carried(record: dict[int, _Intent], kind: str, operands: Any, result: Any) -> None:
    """Record for *result*, a waveform the op *kind* made of *operands*, the
    rotation of those of them made with area=; forget a reused id's entry."""
    found = [record.get(getattr(o, "vid", None)) for o in operands]  # type: ignore[arg-type]
    held = [f for f in found if f is not None]
    if not held:
        record.pop(result.vid, None)
        return
    qudits = frozenset().union(*(f[0] for f in held))
    rates = frozenset().union(*(f[1] for f in held))
    if kind in _SCALES:
        scaled = held[0][2]
    elif kind in _SUMS:
        waves = [o for o in operands if getattr(o, "vtype", None) == "waveform"]
        scaled = len(held) == len(waves) and all(f[2] for f in held) and len(rates) == 1
    else:
        scaled = False
    # A negation keeps the peak; anything else may change it.
    peak = held[0][3] if kind == "pulse.wf_neg" else None
    record[result.vid] = (qudits, rates, scaled, peak)


def _merged(record: dict[int, _Intent], results: Any, then: Any, other: Any) -> None:
    """Record for each waveform of *results*, which the arms of an if or the
    rounds of a loop give from *then* or *other* (by position), the rotation
    either gives."""
    for at, result in enumerate(results):
        if getattr(result, "vtype", None) != "waveform":
            continue
        both = [
            record.get(getattr(side[at], "vid", None))  # type: ignore[arg-type]
            for side in (then, other)
            if at < len(side)
        ]
        held = [f for f in both if f is not None]
        if not held:
            record.pop(result.vid, None)
            continue
        rates = frozenset().union(*(f[1] for f in held))
        record[result.vid] = (
            frozenset().union(*(f[0] for f in held)),
            rates,
            len(held) == len(both) and all(f[2] for f in held) and len(rates) == 1,
            None,
        )


def _wrong_line(qudits: frozenset[int], fname: str, on: str) -> CompilationError:
    return CompilationError(
        f"{fname}(): the waveform's area= is a rotation of {_qudits(tuple(sorted(qudits)))}, at "
        f"its Rabi rate, and it is driven on {on}; make it with tone= of a drive line of that "
        "qudit",
        code="wrong_argument",
    )


def _driven(
    b: Any, base_emit: Any, kind: str, operands: tuple[IRValue, ...]
) -> tuple[IRValue, ...]:
    """*operands* of the drive *kind* of a waveform made with area=: refused
    on a line that does not reach its qudits; at a tone or on a line of
    another Rabi rate, the waveform scaled to make the same rotation there."""
    fname = kind[6:]
    line, wave = operands[0], operands[1]
    qudits, rates, scaled, peak = b._area_rotations[wave.vid]
    if line.vtype != "drive_line" or kind == "pulse.drive_baseband":
        on = "a coupling line" if kind == "pulse.drive_baseband" else _shown(line)
        raise _wrong_line(qudits, fname, on)
    key = getattr(getattr(getattr(line, "chan", None), "held", None), "key", None)
    index = None if key is None else getattr(b, "_qref_to_qudit", {}).get(key[0])
    if key is None or index is None or index < 0:
        raise _wrong_line(qudits, fname, "a line of a qudit a call binds")
    said = f"{fname}()"
    system, _, reached, _, spec = _keyed(b, said, key[:2])
    if not qudits.issubset(reached):
        raise _wrong_line(qudits, fname, f"the drive line of {_qudits(reached)}")
    tone = operands[2] if len(operands) > 2 else None
    tone_key = getattr(getattr(getattr(tone, "chan", None), "held", None), "key", None)
    transition = (
        _keyed(b, said, tone_key)[3] if tone_key is not None else _keyed(b, said, key[:2])[3]
    )
    if tone_key is not None and tone_key[:2] != key[:2]:
        # The tone of another line: its spec says the rate.
        spec = _keyed(b, said, tone_key)[4]
    description = system._description
    # A response that is not linear is kept with its transition: the same
    # transition is the same rotation, another one cannot be scaled to.
    here: frozenset[Any] = frozenset(
        (None, transition) if r is None else r
        for r in (_response(spec, description.qudits[q], transition, said)[0] for q in qudits)
    )
    if here == rates:
        return operands
    (was,) = rates if len(rates) == 1 else (None,)
    (now,) = here if len(here) == 1 else (None,)
    if was.__class__ is tuple:
        was = None
    if now.__class__ is tuple:
        now = None
    if not scaled or was is None or now is None:
        raise CompilationError(
            f"{fname}(): the waveform made with area= is driven at a tone or on a line of "
            f"another Rabi rate ({_rates(here)} on {transition}, and it was solved at "
            f"{_rates(rates)}), and it cannot be made again there: "
            + (
                "the drive's response is not linear"
                if was is None or now is None
                else "it holds more than that waveform scaled"
            )
            + "; make it with tone= of the tone it is driven at",
            code="wrong_argument",
        )
    if peak is not None and peak[0] * (was / now) > peak[1]:
        raise CompilationError(
            f"{fname}(): the waveform made with area= is driven at a tone or on a line of "
            f"another Rabi rate ({_rates(here)} on {transition}, and it was solved at "
            f"{_rates(rates)}): there it takes an amplitude of {peak[0] * (was / now):.6g}, "
            f"above its amplitude= ceiling of {peak[1]:g}; make it with tone= of the tone it "
            "is driven at, or give a higher ceiling",
            code="wrong_argument",
        )
    (again,) = base_emit(b, "pulse.wf_scale", (wave,), ("waveform",), {"scale": was / now})
    b._area_rotations[again.vid] = (qudits, here, True, None)
    return (line, again, *operands[2:])


def _rates(rates: frozenset[Any]) -> str:
    return " and ".join(
        "a response that is not linear" if r.__class__ is tuple else f"{r:.6g} rad/ns"
        for r in sorted(rates, key=str)
    )
