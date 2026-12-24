# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The classical calls of a simulated or emulated program: the record of
a call, a function's latency, the values that go in and come back, and
the IQ points of readouts.

The simulation of programs that call classical functions, or that read out
through a readout model, is in ``_call_tree``, which needs numpy;
``ReadoutModel`` and ``simulate_tree`` are reached through this module.
Every export imports this module, so it loads neither numpy nor
``_call_tree`` until a simulation asks for one of them.
"""

from __future__ import annotations

import math
import sys
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .._errors import InvalidTypeError, InvalidValueError, _hide
from ..classical import ClassicalFunction

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    import numpy as np

    from ._call_tree import ReadoutModel as ReadoutModel
    from ._call_tree import simulate_tree as simulate_tree


@dataclass(frozen=True)
class CallRecord:
    """One call a path made: what went in, what came back, in time.

    ``function`` is the name it is declared with and ``compiled_name`` the
    name it is compiled and served under: a version's, such as
    ``"flip__3"``, for a function whose list lengths come from its calls.
    """

    #: The name the classical function was declared with.
    function: str
    #: The name it is compiled and served under, such as ``"flip__3"`` for a
    #: version whose list lengths come from its calls.
    compiled_name: str
    #: When the call was made, in ns from the start of the program.
    start_ns: float
    #: The argument values passed to the call.
    inputs: tuple[Any, ...]
    #: The answer returned by the call, or ``None`` when the answer came too late.
    answer: Any
    #: Whether the answer came within its timeout.
    in_time: bool


def latency_in_time_probability(function: ClassicalFunction[..., Any], timeout_ns: float) -> float:
    """P(latency <= timeout) for the function's latency, triangular on
    [min, max] with its mode at the nominal latency."""
    lo, mode, hi = function.min_latency_ns, function.nominal_latency_ns, function.max_latency_ns
    if timeout_ns >= hi:
        return 1.0
    if timeout_ns < lo:
        return 0.0
    if hi == lo:
        return 1.0
    x = timeout_ns
    if x <= mode:
        return (x - lo) ** 2 / ((hi - lo) * (mode - lo)) if mode > lo else 0.0
    return 1.0 - (hi - x) ** 2 / ((hi - lo) * (hi - mode))


def _point(value: Any) -> complex:
    return complex(value) if isinstance(value, complex) else complex(*value)


def takes_iq(function: ClassicalFunction[..., Any]) -> bool:
    return any(spec.descriptor.startswith("iq") for spec in function.args)


def _call_inputs(
    function: ClassicalFunction[..., Any],
    arguments: Sequence[tuple[int, int, Sequence[int], float]],
    outcomes: Mapping[tuple[int, tuple[int, ...]], int],
    iq: Callable[[tuple[int, tuple[int, ...]]], tuple[float, float]] | None = None,
) -> tuple[Any, ...]:
    """The handler's arguments, grouped by the function's argument types.

    *iq* gives the IQ point of a measurement, for IQ arguments."""
    values: list[Any] = []
    keys: list[tuple[int, tuple[int, ...]]] = []
    for kind, readout, iteration, number in arguments:
        key = (readout, tuple(iteration))
        keys.append(key)
        values.append(outcomes[key] if kind == 0 else number)
    grouped: list[Any] = []
    cursor = 0
    for spec in function.args:
        part = values[cursor : cursor + spec.count]
        part_keys = keys[cursor : cursor + spec.count]
        cursor += spec.count
        if spec.descriptor.startswith("bits"):
            part = [int(v != 0) for v in part]
        elif spec.descriptor.startswith("iq"):
            if iq is None:
                raise InvalidValueError(
                    f"{function.name}: IQ points are drawn per shot; simulate with shots_count"
                )
            part = [_point(iq(key)) for key in part_keys]
        elif spec.source == "integer":
            part = [int(v) for v in part]
        grouped.append(part[0] if spec.is_scalar else list(part))
    return tuple(grouped)


def _answer_values(function: ClassicalFunction[..., Any], answer: Any) -> list[float]:
    """The handler's answer as the flat list of SSA values the wait gives."""
    results = function.results
    parts = answer if len(results) > 1 else (answer,)
    if len(results) > 1 and (not isinstance(answer, (tuple, list)) or len(answer) != len(results)):
        raise InvalidTypeError(
            f"{function.name} must return {len(results)} results, got {answer!r}"
        )
    flat: list[float] = []
    for spec, part in zip(results, parts, strict=False):
        if spec.is_scalar:
            items = [part]
        else:
            items = list(part)
            if len(items) != spec.answer_count:
                from ..classical import _wrong_length

                position = [s is spec for s in results].index(True)
                raise InvalidTypeError(_wrong_length(function, position, len(items)))
        for item in items:
            if spec.answer == "i64" and item.__class__ is not int:
                from ..classical import _whole_answer

                item = _whole_answer(function, spec, item)
            flat.append(float(bool(item)) if spec.answer == "i1" else float(item))
    return flat


def _record(path: Sequence[int], times: Sequence[float]) -> tuple[float, ...]:
    """The levels a point held, *path*, and the times it changed level at,
    as one row: the first level, then per change its time and the level
    after (``IQModel.drawn_path``, the rows of ``IQModel.points``)."""
    row = [float(path[0])]
    for t, level in zip(times, path[1:], strict=True):
        row += (float(t), float(level))
    return tuple(row)


def _unrecord(row: Sequence[float]) -> tuple[list[int], list[float]]:
    """The levels and change times of a row of ``_record``, NaN-padded."""
    path = [int(row[0])]
    times: list[float] = []
    for i in range(1, len(row) - 1, 2):
        if row[i] != row[i]:
            break
        times.append(float(row[i]))
        path.append(int(row[i + 1]))
    return path, times


class ReadoutSignal:
    """What the receiver of one readout hears, as ``readout_drives`` gives
    it: the complex envelope, per cycle, of the pulse that drives the
    resonator (a readout's own, an acquisition's probe's; ``None`` where a
    sample is not a number), the window's start in cycles from that pulse's
    start and its length in cycles, and its weights per cycle (``None``: a
    flat window, a readout's; for an acquisition, weights that are not
    numbers). Compared by value, so that the receiver's response is worked
    out once for each signal."""

    __slots__ = ("envelope", "offset", "window", "weights", "acquired", "_key")

    def __init__(
        self,
        envelope: Sequence[complex] | None,
        offset: int,
        window: int,
        weights: Sequence[complex] | None,
        acquired: bool,
    ) -> None:
        import numpy as np

        self.envelope = None if envelope is None else np.asarray(envelope, dtype=np.complex128)
        self.offset = int(offset)
        self.window = int(window)
        self.weights = None if weights is None else np.asarray(weights, dtype=np.complex128)
        self.acquired = bool(acquired)
        self._key = (
            None if self.envelope is None else self.envelope.tobytes(),
            self.offset,
            self.window,
            None if self.weights is None else self.weights.tobytes(),
            self.acquired,
        )

    @classmethod
    def of(cls, drive: Sequence[Any]) -> tuple[float, float, float, ReadoutSignal]:
        """(frequency, amplitude, start frequency, signal) of one entry of
        ``readout_drives``."""
        _, _, frequency, amplitude, start, envelope, offset, window, weights, acquired = drive
        signal = cls(
            envelope if len(envelope) or not window else None,
            offset,
            window,
            weights if len(weights) else None,
            acquired,
        )
        return frequency, amplitude, start, signal

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ReadoutSignal) and other._key == self._key

    def __hash__(self) -> int:
        return hash(self._key)


def _settle(x: np.ndarray, factor: complex) -> np.ndarray:
    """y with y[0] = 0 and y[n + 1] = factor y[n] + x[n], for every n: the
    resonator's field at each cycle boundary, in blocks short enough that
    the powers of 1 / factor stay small."""
    import numpy as np

    n = len(x)
    y = np.zeros(n + 1, dtype=np.complex128)
    block = 128
    powers = factor ** np.arange(block + 1)
    inverse = 1.0 / powers[:block]
    for start in range(0, n, block):
        part = x[start : start + block]
        m = len(part)
        y[start + 1 : start + m + 1] = powers[1 : m + 1] * y[start] + powers[:m] * np.cumsum(
            inverse[:m] * part
        )
    return y


class _Response:
    """The receiver's response to one signal of one qudit at one detuning:
    per level, the noiseless point and what a level change within the
    window needs (``IQModel._through``); the window's start after the
    pulse's (``offset_ns``) and how far it lasts past the readout's end,
    where the simulation takes the state (``past_ns``)."""

    __slots__ = ("scale", "sd", "offset_ns", "past_ns", "levels", "_model", "_args")

    def __init__(
        self,
        scale: complex,
        sd: float,
        offset_ns: float,
        past_ns: float,
        model: Any,
        args: tuple[Any, ...],
    ) -> None:
        self.scale = scale
        self.sd = sd
        self.offset_ns = offset_ns
        self.past_ns = past_ns
        self.levels: dict[int, tuple[Any, ...]] = {}
        self._model = model
        self._args = args

    def level(self, level: int) -> tuple[Any, ...]:
        found = self.levels.get(level)
        if found is None:
            found = self.levels[level] = self._model._level(level, *self._args)
        return found


class IQModel:
    """Synthesized IQ points of readouts, from each qudit's
    ``DispersiveReadout``, which must give its ``dispersive_shift_hz`` and
    ``linewidth_hz``, and its ``READOUT`` calibration (a ``ReadoutPulse``;
    one with every field left out if it publishes none); a qudit without a
    readout, or with another, is ``UnsupportedError``.

    The resonator, at its ``frequency_hz`` (else at the tone its readout
    line starts the program at, so that tone sits midway between the pulled
    frequencies and a ``shift_frequency`` of it detunes the readout), is
    pulled by ``chi_k = (2k - 1) chi`` for qudit level ``k``
    (``dispersive_shift_hz``), with linewidth ``linewidth_hz`` (kappa / 2
    pi). Driven at the readout tone's frequency ``f`` by the readout's
    envelope ``u(t)``, its field follows

        d alpha_k / dt = -(kappa / 2 - i Delta_k) alpha_k + epsilon u(t),
        Delta_k = 2 pi (f - f_r - chi_k),

    from empty, solved exactly over each cycle: it rings up while the pulse
    drives it and down after. ``epsilon`` scales with the envelope: an envelope
    of 1 driving midway holds the readout's ``photons_at_unit_amplitude``
    (else ``4 / A**2`` of the ``READOUT`` amplitude ``A``, 1.0 when not
    published), ``|epsilon / (kappa / 2 - i 2 pi chi)|^2``.
    The receiver hears ``sqrt(kappa) alpha_k`` ``delay_ns`` late, turned by
    ``phase_rad + 2 pi (f - f_r) delay_ns``, and integrates it over the
    window against the conjugate of its weights ``w``: a readout's window
    starts with its pulse and lasts ``integration_ns`` (else the readout's
    length), with weights 1; an acquisition's starts at its offset from its
    probe and lasts as long as its weights. The point is

        sqrt(eta) sum_n conj(w_n) s_n dt / sqrt(window) + noise,

    with efficiency ``efficiency`` eta (0.5 when not stated, times the
    transmission of ``loss_db``) and vacuum noise of variance
    ``mean |w|^2 / 2`` per quadrature: 1/2 for weights of magnitude 1, and
    a window long against 1 / kappa gives the steady state's
    ``sqrt(eta kappa tau) alpha_k``. A readout with ``amplifiers`` gives its
    points at the chain's output instead,

        G (sqrt(T) sum_n conj(w_n) s_n dt / sqrt(window) + noise),

    with the chain's voltage gain ``G``, the transmission ``T`` of
    ``loss_db`` and noise of variance ``T mean |w|^2 / (2 eta)``, eta the
    chain's (``DispersiveReadout``).

    A simulation evolves the qudit, its relaxation included, through the
    readout and takes the true level at the end of the readout's window;
    ``sample`` is given that level and the probabilities of the level the
    window started at (``window_starts``), inferred from the populations of
    all simulated levels at the end under the simulation's rates: a qudit
    that ends at ``|0>`` may have started at ``|2>`` and cascaded through
    ``|1>``. Without ``decay`` a point is drawn at the level the window
    starts at, held from the pulse's start: no relaxation within it. With
    ``decay``, a qudit whose level changed in the window went the shortest
    way, one step at a time (``|2>`` to ``|1>`` to ``|0>``; a single change
    where a step has no rate), at times drawn from the rates of the levels
    it held: at each change the field it held rings towards the field the
    next level drives. One that stayed holds its level's field, and changes
    level again only in an ``integration_ns`` longer than the readout. A
    point thus holds each level at most once in the window: a qudit that
    went back and forth in it, as thermal excitation allows, is not drawn
    (``window_starts`` has the regime). Each point draws its own noise and
    changes, so two acquisitions of one probe are drawn as two readouts.

    A readout whose tone frequency (with a ``frequency_hz``) or pulse
    amplitude is not a number where the readout drives it is ``UnsupportedError``.
    """

    def __init__(self, target: Any, qudits: Sequence[int], decay: bool) -> None:
        from cudaq_pulse.quantum_systems.base import (
            DispersiveReadout,
            ReadoutPulse,
            _unit_photons,
        )

        self.decay = decay
        # The point last drawn, for its trace: the level its window started
        # at, then per change the time after its pulse's start it changed at
        # and the level it changed to (``_record``).
        self.drawn_path: tuple[float, ...] = ()
        self._clock = float(target.clock_ghz)
        self._params: dict[int, dict[str, float]] = {}
        # The qudits' T1 and thermal population, for their rates (``_rates``).
        self._decay: dict[int, tuple[Any, float]] = {}
        # By (qudit, levels): the rates; by (qudit, levels, window): the
        # window's propagator, its truncated inverse and the steady state.
        self._generators: dict[tuple[int, int], Any] = {}
        self._ladders: dict[tuple[int, int], tuple[list[list[float]], list[float]]] = {}
        # The qudits without rates: their level holds through any window.
        self._still: set[int] = set()
        self._windows: dict[tuple[int, int, float], tuple[Any, Any, Any]] = {}
        self._responses: dict[tuple[Any, ...], _Response] = {}
        # Each qudit's amplifier chain: (gain in dB, noise temperature in K) by stage.
        self._chains: dict[int, tuple[tuple[float, float], ...]] = {}
        nan = math.nan
        for qudit in qudits:
            q = target.qudits[qudit]
            r = q.readout
            if not isinstance(r, DispersiveReadout):
                from .._errors import UnsupportedError

                problem = (
                    f"qudit {qudit} has no readout"
                    if r is None
                    else f"no readout model for {type(r).__name__} (qudit {qudit})"
                )
                raise UnsupportedError(
                    f"{problem}: IQ points are synthesized from a DispersiveReadout"
                )
            # DispersiveReadout._fields, in their order.
            f_r, chi, linewidth, eta, _, depletion, phase, delay, loss, chain, _ = r._values
            pulse = q._calibrations.get("readout") or ReadoutPulse()
            tau = pulse._values[3]
            if chi is None or linewidth is None:
                from .._errors import UnsupportedError

                missing = [
                    n
                    for n, v in (("dispersive_shift_hz", chi), ("linewidth_hz", linewidth))
                    if v is None
                ]
                raise UnsupportedError(
                    f"the IQ points of qudit {qudit} need its DispersiveReadout's "
                    f"{' and '.join(missing)}, which it does not give"
                )
            self._decay[qudit] = (q.t1_us, float(q.thermal_population))
            if not self._rates(q.t1_us, 0.0, 2).any() and not (
                q.t1_us.__class__ is types.MappingProxyType and any(q.t1_us.values())
            ):
                self._still.add(qudit)
            self._params[qudit] = {
                "chi": float(chi),
                "kappa": 2 * math.pi * float(linewidth) * 1e-9,
                "f_r": nan if f_r is None else float(f_r),
                "photons": _unit_photons(q),
                "eta": 0.5 if eta is None else float(eta),
                "transmission": 10 ** (-float(loss) / 10),
                "tau": nan if tau is None else float(tau),
                "depletion": nan if depletion is None else float(depletion),
                "phase": float(phase),
                "delay": float(delay),
            }
            self._chains[qudit] = tuple(
                (float(stage.gain_db), float(stage.noise_temperature_k)) for stage in chain
            )

    @staticmethod
    def _rates(t1_us: Any, thermal: float, levels: int) -> Any:
        """The generator ``G`` of a qudit's level populations over *levels*
        levels, per ns, as the simulation relaxes them (``dP/dt = G P``;
        ``G[to, from]`` is the rate from ``from`` to ``to``): for a number
        T1 and thermal population p the lowering and raising operators,
        ``k (1 - p) / T1`` from ``k`` to ``k - 1`` and ``k p / T1`` back,
        else ``1 / T`` for each entry ``(from, to): T`` of a T1 given per
        transition."""
        import numpy as np

        g = np.zeros((levels, levels))
        if t1_us.__class__ is types.MappingProxyType:
            for (start, to), t in t1_us.items():
                if start < levels and to < levels and start != to and float(t) > 0:
                    g[to, start] += 1 / (float(t) * 1e3)
        elif float(t1_us) > 0:
            t1 = float(t1_us) * 1e3
            for k in range(1, levels):
                g[k - 1, k] += k * (1 - thermal) / t1
                g[k, k - 1] += k * thermal / t1
        g -= np.diag(g.sum(axis=0))
        return g

    def _ladder(self, qudit: int, levels: int) -> tuple[list[list[float]], list[float]]:
        """*qudit*'s ``_rates`` over *levels* levels as lists, ``[to][from]``,
        and the rate of leaving each level, kept."""
        key = (qudit, levels)
        found = self._ladders.get(key)
        if found is None:
            g = self._generator(qudit, levels)
            found = self._ladders[key] = (g.tolist(), (-g.diagonal()).tolist())
        return found

    def _generator(self, qudit: int, levels: int) -> Any:
        """*qudit*'s ``_rates`` over *levels* levels, kept."""
        key = (qudit, levels)
        g = self._generators.get(key)
        if g is None:
            g = self._generators[key] = self._rates(*self._decay[qudit], levels)
        return g

    def depletion_ns(self, qudit: int) -> float:
        """The time the resonator takes to empty to 1% of its photons
        (its ``depletion_ns`` if given)."""
        explicit = self._params[qudit].get("depletion")
        if explicit is not None and math.isfinite(explicit):
            return explicit
        return math.log(100.0) / self._params[qudit]["kappa"]

    def _tones(
        self, qudit: int, frequency_hz: float, start_hz: float | None
    ) -> tuple[float, float]:
        """The readout tone's frequency and the resonator's, refused where
        the points depend on one that is not a number."""
        p = self._params[qudit]
        f_r = p["f_r"]
        if not math.isfinite(frequency_hz):
            if math.isfinite(f_r):
                from .._errors import UnsupportedError

                raise UnsupportedError(
                    f"the IQ points of a readout of qudit {qudit} depend on its tone's "
                    "frequency, which is not a number where the readout plays: the readout "
                    "model computes it from constants, float arguments and the answers of "
                    "earlier calls; its DispersiveReadout's frequency_hz needs it"
                )
            if start_hz is not None and math.isfinite(start_hz):
                from .._errors import UnsupportedError

                raise UnsupportedError(
                    f"the IQ points of a readout of qudit {qudit} depend on its tone's "
                    "frequency, which is not a number where the readout plays: the readout "
                    "model computes it from constants, float arguments and the answers of "
                    "earlier calls; its resonator sits at the tone its line starts the program "
                    f"at, {start_hz:g} Hz, and the readout's detuning from it needs it"
                )
            return 0.0, 0.0
        if not math.isfinite(f_r):
            if start_hz is None:
                f_r = frequency_hz
            elif math.isfinite(start_hz):
                f_r = start_hz
            else:
                from .._errors import UnsupportedError

                raise UnsupportedError(
                    f"the IQ points of a readout of qudit {qudit} depend on the frequency its "
                    "line's tone starts the program at, where its resonator sits without a "
                    "DispersiveReadout frequency_hz; that frequency is not a number: the "
                    "readout model computes it from constants"
                )
        return frequency_hz, f_r

    def _response(
        self,
        qudit: int,
        frequency_hz: float,
        amplitude: float,
        duration_ns: float,
        start_hz: float | None,
        signal: ReadoutSignal | None,
    ) -> _Response:
        # NaN, a value that is not a number, is never equal to itself.
        key = (
            qudit,
            frequency_hz if frequency_hz == frequency_hz else None,
            amplitude if amplitude == amplitude else None,
            duration_ns,
            # None (at the tone) and NaN (not a number) mean different things.
            "at the tone" if start_hz is None else start_hz if start_hz == start_hz else None,
            signal,
        )
        found = self._responses.get(key)
        if found is not None:
            return found
        import numpy as np

        p = self._params[qudit]
        f, f_r = self._tones(qudit, frequency_hz, start_hz)
        clock = self._clock
        if (
            signal is not None
            and signal.acquired
            and signal.window
            and (signal.envelope is None or signal.weights is None)
        ):
            from .._errors import UnsupportedError

            which = "probe's envelope" if signal.envelope is None else "weights"
            raise UnsupportedError(
                f"the IQ points of an acquisition of qudit {qudit} depend on its {which}, "
                "which is not a number where the readout drives it: the readout model samples "
                "built-in "
                "and custom_samples waveforms of constant parameters"
            )
        if signal is not None and signal.envelope is not None:
            drive = signal.envelope
            offset, window = signal.offset, signal.window
        else:
            if not math.isfinite(amplitude):
                from .._errors import UnsupportedError

                raise UnsupportedError(
                    f"the IQ points of a readout of qudit {qudit} depend on its pulse's "
                    "peak amplitude, which is not a number where the readout drives it (or the "
                    "readout model found no pulse for it): the readout model computes it "
                    "from constants, float arguments and the answers of earlier calls, for "
                    "a built-in waveform"
                )
            cycles = (
                signal.window if signal is not None else max(int(round(duration_ns * clock)), 1)
            )
            drive = np.full(cycles, amplitude, dtype=np.complex128)
            offset, window = 0, cycles
        weights = None if signal is None else signal.weights
        if weights is None:
            tau = p["tau"]
            # A readout's window lasts the calibration's integration time.
            if math.isfinite(tau) and not (signal is not None and signal.acquired):
                window = max(int(round(tau * clock)), 1)
            weights = np.ones(window, dtype=np.complex128)
        dt = 1.0 / clock
        # A field e^{-i omega t} heard delay late, demodulated at f: turned by
        # +2 pi (f - f_r) delay against the resonator, as the resonator's own
        # phase rises with f (both delay the signal).
        theta = p["phase"] + 2 * math.pi * (f - f_r) * p["delay"] * 1e-9
        eta, gain = self._receiver(qudit, f_r)
        mean_square = float(np.mean(np.abs(weights) ** 2)) if window else 0.0
        if gain is None:
            # No chain: the point in units of the vacuum noise, sqrt(eta) of the signal.
            level_scale, sd = math.sqrt(eta), math.sqrt(0.5 * mean_square)
        else:
            # The chain's output: the signal through the loss, and the vacuum
            # and the chain's added noise, 1 / (2 eta) of the signal's power
            # referred to the input, times the chain's gain.
            through = math.sqrt(p["transmission"])
            level_scale = gain * through
            sd = gain * through * math.sqrt(0.5 * mean_square / eta)
        # A window of no cycles integrates nothing.
        scale = (
            level_scale
            * complex(math.cos(theta), math.sin(theta))
            * math.sqrt(p["kappa"])
            * dt
            / math.sqrt(window * dt)
            if window
            else 0j
        )
        # The field cycle each window sample hears: late by the delay.
        first = offset - int(round(p["delay"] * clock))
        # A readout's state is taken at its pulse's end: an integration_ns
        # longer than the pulse integrates past it. An acquisition's window
        # is its measurement's.
        acquired = signal is not None and signal.acquired
        past = window * dt - duration_ns if not acquired else 0.0
        response = _Response(
            scale,
            sd,
            offset * dt,
            past if past > 1e-9 else 0.0,
            self,
            (qudit, f - f_r, drive, first, np.conj(weights), dt),
        )
        self._responses[key] = response
        return response

    def _receiver(self, qudit: int, f_r: float) -> tuple[float, float | None]:
        """The measurement efficiency of *qudit*'s readout and its chain's
        voltage gain (None without a chain), at the resonator's frequency
        *f_r*: the chain's added noise by Friis's formula."""
        p = self._params[qudit]
        chain = self._chains[qudit]
        if not chain:
            return p["eta"] * p["transmission"], None
        if not f_r > 0:
            from .._errors import UnsupportedError

            raise UnsupportedError(
                f"the IQ points of qudit {qudit} need its resonator's frequency, for the noise "
                "of its amplifier chain in photons: give its DispersiveReadout's frequency_hz, "
                "or read out at a tone that is a number"
            )
        photon = 6.62607015e-34 * f_r / 1.380649e-23  # h f / k_B, in K
        added, power = 0.0, 1.0
        for gain_db, temperature in chain:
            added += temperature / photon / power
            power *= 10 ** (gain_db / 10)
        return p["transmission"] / (1 + 2 * added), math.sqrt(power)

    def _level(
        self,
        level: int,
        qudit: int,
        detuning_hz: float,
        drive: np.ndarray,
        first: int,
        conj_weights: np.ndarray,
        dt: float,
    ) -> tuple[Any, ...]:
        """For *level*: the integral of the window, its running sums, the
        field at each cycle boundary, and what a field left over at a cycle
        adds to the window (``_through``)."""
        import numpy as np

        p = self._params[qudit]
        kappa, chi = p["kappa"], p["chi"]
        lam = complex(kappa / 2, -2 * math.pi * (detuning_hz - (2 * level - 1) * chi) * 1e-9)
        # Midway, an envelope of 1 holds the readout's photons at unit amplitude.
        epsilon = math.sqrt(p["photons"]) * abs(complex(kappa / 2, -2 * math.pi * chi * 1e-9))
        window = len(conj_weights)
        cycles = max(first + window, len(drive), 0)
        u = np.zeros(cycles, dtype=np.complex128)
        u[: len(drive)] = drive
        settled = epsilon * u / lam
        decay = complex(np.exp(-lam * dt))
        carry = (1 - decay) / (lam * dt)
        boundary = _settle((1 - decay) * settled, decay)
        means = settled + (boundary[:-1] - settled) * carry
        heard = np.zeros(window, dtype=np.complex128)
        index = np.arange(first, first + window)
        inside = (index >= 0) & (index < cycles)
        heard[inside] = means[index[inside]]
        terms = conj_weights * heard
        running = np.concatenate(([0.0], np.cumsum(terms)))
        # left[b]: the window from sample b on, against a field of 1 left at
        # the cycle sample b hears, decaying at this level's rate.
        left = _settle(conj_weights[::-1], decay)[::-1] * carry
        return complex(running[-1]), running, boundary, left, decay, carry, first, heard

    def _segments(
        self, response: _Response, levels: Sequence[int], times_ns: Sequence[float]
    ) -> list[tuple[int, int, int, int, complex]]:
        """The window samples of a qudit at *levels* in turn, changing at
        *times_ns* after its readout's pulse starts: per level held, the
        level, the first window sample that hears it and the one after its
        last, the window sample of the cycle it changed to it at, and the
        field it then held over the one it drives, which rings down at its
        rate."""
        level = levels[0]
        first = response.level(level)[6]
        window = len(response.level(level)[1]) - 1
        found = []
        s = b = 0
        held = 0j
        at = 0
        for after, t_ns in zip(levels[1:], times_ns, strict=False):
            cycle = int(t_ns * self._clock)
            changed = cycle - first
            if changed >= window:
                break
            e = max(changed, 0)
            found.append((level, s, e, b, held))
            _, _, boundary, _, decay, *_ = response.level(level)
            field = boundary[cycle] + (held * decay ** (cycle - at) if held else 0j)
            held = complex(field - response.level(after)[2][cycle])
            level, s, b, at = after, e, changed, cycle
        found.append((level, s, window, b, held))
        return found

    def _through(
        self, response: _Response, levels: Sequence[int], times_ns: Sequence[float]
    ) -> complex:
        """The noiseless point of a qudit at *levels* in turn, changing at
        *times_ns* after its readout's pulse starts: at each change the
        field it held rings towards the field the next level drives."""
        value = 0j
        for level, s, e, b, held in self._segments(response, levels, times_ns):
            if s >= e:
                continue
            _, running, _, left, decay, *_ = response.level(level)
            value += running[e] - running[s]
            if held:
                tail = left[e] * decay ** (e - s) if e < len(left) else 0.0
                value += held * decay ** (s - b) * (left[s] - tail)
        return response.scale * complex(value)

    def _switched(self, response: _Response, before: int, after: int, t_ns: float) -> complex:
        """The noiseless point of a qudit at *before* that is at *after* from
        *t_ns* after its readout's pulse starts (``_through``)."""
        return self._through(response, (before, after), (t_ns,))

    def center(
        self,
        qudit: int,
        level: int,
        frequency_hz: float,
        amplitude: float,
        duration_ns: float,
        start_hz: float | None = None,
        signal: ReadoutSignal | None = None,
    ) -> complex:
        """The noiseless integrated IQ point of *level*, read out at the tone
        *frequency_hz* on a line whose tone started the program at
        *start_hz*, where a resonator without a ``frequency_hz`` sits (None:
        at the tone), by *signal* (None: a flat pulse of *amplitude* for
        *duration_ns*, integrated as a readout's). NaN is a value that is
        not a number."""
        response = self._response(qudit, frequency_hz, amplitude, duration_ns, start_hz, signal)
        return complex(response.scale * response.level(level)[0])

    def sample(
        self,
        rng: np.random.Generator,
        qudit: int,
        truth: tuple[int, Sequence[float]],
        frequency_hz: float,
        amplitude: float,
        duration_ns: float,
        start_hz: float | None = None,
        signal: ReadoutSignal | None = None,
    ) -> tuple[float, float]:
        """A noisy point of a readout of *truth*: its true level at the end
        of its window of *duration_ns* and the probabilities that the window
        started at each level (``window_starts``; none: at that level)."""
        response = self._response(qudit, frequency_hz, amplitude, duration_ns, start_hz, signal)
        path, times = self._path(rng, qudit, truth, duration_ns, response.past_ns)
        if times:
            # The field's time starts with the pulse, before the window.
            times = [response.offset_ns + t for t in times]
            point = self._through(response, path, times)
            self.drawn_path = _record(path, times)
        else:
            point = response.scale * response.level(path[0])[0]
            self.drawn_path = (float(path[0]),)
        noise = rng.normal(0.0, response.sd, 2)
        return (point.real + noise[0], point.imag + noise[1])

    def _path(
        self,
        rng: np.random.Generator,
        qudit: int,
        truth: tuple[int, Sequence[float]],
        duration_ns: float,
        past_ns: float,
    ) -> tuple[list[int], list[float]]:
        """The levels a readout of *truth* (``sample``) held in turn, from
        the one its window started at, and the times it changed level at,
        after the start of its readout of *duration_ns*, whose window lasts
        *past_ns* past its end."""
        level, starts = truth
        start = level
        if starts and starts[level] < 1.0:
            u = rng.random()
            for j, chance in enumerate(starts):
                if j != level and chance > 0:
                    u -= chance
                    if u < 0:
                        start = j
                        break
        if not self.decay or qudit in self._still:
            return [start], []
        g, leave = self._ladder(qudit, max(len(starts), level + 1, start + 1, 2))
        if start != level:
            # The shortest way, one step at a time where every step has a
            # rate, else at once; its times have the density
            # exp(-sum of each level's leaving rate times its hold).
            step = 1 if level > start else -1
            path = list(range(start, level + step, step))
            if any(g[b][a] <= 0 for a, b in zip(path, path[1:], strict=False)):
                path = [start, level]
            return path, self._change_times(rng, [leave[k] for k in path], duration_ns)
        if past_ns > 0 and leave[level] > 0:
            # Integrated past the readout's end, where the state was taken.
            t = duration_ns + rng.exponential(1 / leave[level])
            to = [k for k in range(len(leave)) if k != level and g[k][level] > 0]
            after = (
                to[0]
                if len(to) == 1
                else int(rng.choice(to, p=[g[k][level] / leave[level] for k in to]))
            )
            return [level, after], [t]
        return [level], []

    @staticmethod
    def _change_times(
        rng: np.random.Generator, rates: Sequence[float], window_ns: float
    ) -> list[float]:
        """The times of the changes of a qudit that held the levels whose
        leaving *rates* these are, in turn, within *window_ns*: the density
        of change times ``t_1 < ... < t_m`` is ``exp(-sum (rates[i - 1] -
        rates[i]) t_i)``, each a truncated exponential, kept in order."""

        def draw(rate: float) -> float:
            u = rng.random()
            if abs(rate * window_ns) <= 1e-12:
                return u * window_ns
            if rate < 0 and -rate * window_ns > 50:
                # From the window's end, where the density is greatest.
                return window_ns + math.log1p(u * math.expm1(rate * window_ns)) / rate
            return -math.log1p(u * math.expm1(-rate * window_ns)) / rate

        slopes = [rates[i - 1] - rates[i] for i in range(1, len(rates))]
        if len(slopes) == 1:
            return [draw(slopes[0])]
        for _ in range(64):
            times = [draw(slope) for slope in slopes]
            if all(a <= b for a, b in zip(times, times[1:], strict=False)):
                return times
        return sorted(times)

    def window_starts(
        self, qudit: int, populations: Sequence[float], window_ns: float
    ) -> list[tuple[float, ...]]:
        """By level ``k``: the probabilities that a readout of *qudit* whose
        true level at the end of its window of *window_ns* is ``k`` started
        the window at each level, from *populations*, the qudit's level
        populations at the window's end (none for a qudit without rates:
        it started where it ended).

        With nothing else driving the qudit in the window, its populations
        move under the simulation's rates (``_rates``) from the start ``S``
        to ``M S`` at the end, ``M = exp(G window)``: the start is ``M``'s
        inverse of the end, and ``M[k, j] S[j]`` the joint probability of
        starting at ``j`` and ending at ``k``. Where the window is so long
        against a rate that the end no longer tells the start (``M`` shrinks
        a change of the populations under 1e-6), the start is taken as
        steady along it.

        ``sample`` draws a point that holds each level at most once in the
        window. That is exact without thermal excitation (each level only
        relaxes); with a thermal population p it misses a qudit that went
        back and forth (up and down again within the window): about
        ``p (window / T1)^2 / 2`` of the shots while the window is short
        against T1, more as it grows. Measured on a qubit started at |0>
        with p = 0.15, the mean point is off by 0.005 of the separation of
        |0> and |1> at T1 = 3 us over a 2 us window, by 0.058 at T1 = 0.3 us
        over 1 us and by 0.095 at T1 = 0.3 us over 2 us."""
        import numpy as np

        n = len(populations)
        if qudit in self._still:
            # Every level started where it ended.
            return [()] * n
        g = self._generator(qudit, n)
        if not g.any():
            return [()] * n
        alone = [tuple(float(j == k) for j in range(n)) for k in range(n)]
        end = np.maximum(np.asarray(populations, dtype=float), 0.0)
        total = float(end.sum())
        if total <= 0:
            return alone
        end /= total
        key = (qudit, n, float(window_ns))
        kept = self._windows.get(key)
        if kept is None:
            from ._propagate import expm

            m = np.maximum(expm(g * window_ns), 0.0)
            # M keeps the total: a start moves from the steady state along
            # the directions of no total (an orthonormal basis z), and M's
            # inverse on them drops what it shrinks under 1e-6.
            z = np.linalg.svd(np.eye(n) - 1 / n)[0][:, : n - 1]
            u, sv, vt = np.linalg.svd(m @ z, full_matrices=False)
            inverse = z @ (vt.T * np.where(sv > 1e-6, 1 / sv, 0.0)) @ u.T
            # The steady populations each start relaxes to.
            slowest = float(np.min(-g.diagonal()[g.diagonal() < 0]))
            steady = np.maximum(expm(g * (1e3 * n / slowest)), 0.0)
            kept = self._windows[key] = (m, inverse, steady)
        m, inverse, steady = kept
        held = steady @ end
        start = np.maximum(held + inverse @ (end - held), 0.0)
        if start.sum() <= 0:
            return alone
        joint = m * (start / start.sum())
        found = []
        for k in range(n):
            row = joint[k]
            weight = float(row.sum())
            if weight <= 0 or row[k] >= weight:
                found.append(alone[k])
                continue
            row = np.where(row > 1e-15 * weight, row / weight, 0.0)
            found.append(tuple(map(float, row)))
        return found

    def points(
        self,
        rng: np.random.Generator,
        response: _Response,
        qudit: int,
        truth: tuple[int, Sequence[float]],
        n: int,
        duration_ns: float,
    ) -> tuple[Any, Any]:
        """*n* points of a readout of *truth* (its true level at the end of
        its window of *duration_ns* and the probabilities of the level the
        window started at, as ``sample`` takes them), drawn as ``sample``
        draws each, and per point the levels it held and when it changed,
        as rows of ``_record`` (NaN-padded; None where every point started
        and stayed at the true level)."""
        import numpy as np

        level, starts = truth
        first = np.full(n, level)
        if starts and starts[level] < 1.0:
            u = rng.random(n)
            chosen = np.zeros(n, dtype=bool)
            held = 0.0
            for j, chance in enumerate(starts):
                if j != level and chance > 0:
                    held += chance
                    now = ~chosen & (u < held)
                    first[now] = j
                    chosen |= now
        paths: list[tuple[list[int], list[float]] | None] = [None] * n
        if self.decay and qudit not in self._still:
            g, leave = self._ladder(qudit, max(len(starts), level + 1, 2))
            offset = response.offset_ns
            for j in np.unique(first).tolist():
                rows = np.flatnonzero(first == j)
                if j != level:
                    # The shortest way, as sample takes it.
                    step = 1 if level > j else -1
                    path = list(range(j, level + step, step))
                    if any(g[b][a] <= 0 for a, b in zip(path, path[1:], strict=False)):
                        path = [j, level]
                    rates = [leave[k] for k in path]
                    if len(path) == 2:
                        # The one change, drawn at once.
                        rate = rates[0] - rates[1]
                        u = rng.random(len(rows))
                        times = (
                            -np.log1p(u * math.expm1(-rate * duration_ns)) / rate
                            if abs(rate * duration_ns) > 1e-12
                            else u * duration_ns
                        )
                        for row, t in zip(rows.tolist(), times.tolist(), strict=True):
                            paths[row] = (path, [offset + t])
                    else:
                        for row in rows.tolist():
                            drawn = self._change_times(rng, rates, duration_ns)
                            paths[row] = (path, [offset + t for t in drawn])
                elif response.past_ns > 0 and leave[level] > 0:
                    # Integrated past the readout's end, where the state was taken.
                    times = duration_ns + rng.exponential(1 / leave[level], len(rows))
                    to = [k for k in range(len(leave)) if k != level and g[k][level] > 0]
                    afters = (
                        np.full(len(rows), to[0])
                        if len(to) == 1
                        else rng.choice(to, len(rows), p=[g[k][level] / leave[level] for k in to])
                    )
                    for row, t, after in zip(
                        rows.tolist(), times.tolist(), afters.tolist(), strict=True
                    ):
                        paths[row] = ([level, int(after)], [offset + t])
        centers = np.full(n, response.scale * response.level(level)[0], dtype=complex)
        for j in np.unique(first[first != level]).tolist():
            centers[first == j] = response.scale * response.level(j)[0]
        widest = 1
        for row, found in enumerate(paths):
            if found is not None:
                centers[row] = self._through(response, *found)
                widest = max(widest, 2 * len(found[1]) + 1)
        noise = rng.normal(0.0, response.sd, (n, 2))
        changes = None
        if widest > 1 or (first != level).any():
            changes = np.full((n, widest), np.nan)
            changes[:, 0] = first
            for row, found in enumerate(paths):
                if found is not None:
                    record = _record(*found)
                    changes[row, : len(record)] = record
        return centers + noise[:, 0] + 1j * noise[:, 1], changes

    def traces(
        self,
        rng: np.random.Generator,
        response: _Response,
        level: int,
        points: Any,
        changes: Any,
    ) -> Any:
        """The demodulated signal of each window sample, one row per point of
        *points* (of *level*, or as *changes* gives each, in ``points``'s
        rows: the levels it held and when it changed, as rows of
        ``_record``; None: all held *level*), with its noise: white per
        sample, and drawn given the point, so that a row integrates to it,
        ``sum(conj(w) row) dt / sqrt(window)``."""
        import numpy as np

        _, _, _, first, conj_weights, dt = response._args
        window = len(conj_weights)
        n = len(points)
        if not window:
            return np.zeros((n, 0), dtype=np.complex128)
        k = math.sqrt(dt / window)
        per_sample = response.scale / k
        *_, heard = response.level(level)
        mean = np.broadcast_to(per_sample * heard, (n, window)).copy()
        if changes is not None:
            j = np.arange(window)
            # The rows that started at another level or changed level; NaN
            # marks a point that was not drawn here.
            starts = changes[:, 0]
            other = ~np.isnan(starts) & (starts != level)
            if changes.shape[1] > 1:
                other |= ~np.isnan(changes[:, 1])
            for row in np.flatnonzero(other).tolist():
                path, times = _unrecord(changes[row].tolist())
                for held_level, s, e, b, held in self._segments(response, path, times):
                    if s >= e:
                        continue
                    _, _, _, _, decay, carry, _, heard_at = response.level(held_level)
                    part = heard_at[s:e]
                    if held:
                        # The field held at the change rings to this level's.
                        part = part + held * decay ** (j[s:e] - b) * carry
                    mean[row, s:e] = per_sample * part
        weights = np.conj(conj_weights)
        power = float(np.sum(np.abs(weights) ** 2))
        if not power:
            return mean
        sigma = response.sd / (k * math.sqrt(power))
        noise = rng.normal(0.0, sigma, (n, window, 2))
        rows = mean + noise[..., 0] + 1j * noise[..., 1]
        rest = np.asarray(points) - k * (rows @ conj_weights)
        return rows + rest[:, None] * (weights / (k * power))[None, :]


class _FromTree(str):
    """The name of a ``_call_tree`` attribute, imported on first use and then
    kept in this module's namespace, where later reads find it as a plain
    attribute."""

    def __get__(self, module: types.ModuleType | None, owner: type) -> Any:
        if module is None:
            return self
        from . import _call_tree

        name = str(self)
        value = module.__dict__[name] = getattr(_call_tree, name)
        return value


class _CallsModule(types.ModuleType):
    # Not a module __getattr__: the import system asks a module for __path__
    # on every ``from ... import``, and simulate() imports from this module
    # on every call.
    ReadoutModel = _FromTree("ReadoutModel")
    simulate_tree = _FromTree("simulate_tree")


sys.modules[__name__].__class__ = _CallsModule
