# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Simulation of a program that holds a coupling line.

What a pulse on a coupling line does is the quantum system's to say: the
tuning of the qudit the line tunes (``PhysicalQudit.tuning``), or the control
of the coupling it reaches (``Coupling.control``). The compiled program holds
neither, so it is the same program on every system, and the lowering to
operators writes each such pulse as terms that hold the pulse's amplitude at
every cycle (``kMappedSamples`` in PulseToQOp.cpp). This module maps them
with the system the program is simulated on:

- a pulse on the line of one qudit, of amplitude ``a(t)``, adds
  ``2 pi (f(a) - f(0)) n + pi (alpha(a) - alpha(0)) n (n - 1)``, the
  change from the qudit's idle frequency, which the simulation turns at;
- a pulse on the line of a pair adds the change of the pair's exchange,
  ``2 pi (J(a) - J(0)) (a^dagger b + a b^dagger)``, turning at the
  difference of the two qudits' frequencies as the static exchange does;
- a pulse on the line of a pair whose coupling states its own operator
  (``Coupling(..., operator=f, control=c)``) adds
  ``2 pi (c(a) - c(0)) (O + O^dagger)``, each part of ``O`` turning as its
  static term turns (``_operator_terms``);
- a pulse at that line's tone (a pump; also on the exchange's line, whose
  tone is at the qudits' detuning) is the real modulation ``2 Re(G e^{-i
  theta})``, ``G = c(a) - c(0)`` at the complex amplitude and ``theta`` the
  tone's phase, in the rotating-wave form: on each part ``O_w`` that turns at
  ``w < 0`` it adds ``2 pi (conj(G) e^{i theta} O_w + h.c.)`` (``G e^{-i
  theta}`` at ``w > 0``), the half that turns at ``|w| - f``; the half at
  ``|w| + f`` is dropped, and a part that does not turn takes none.

``simulate`` comes here only after the lowering refused a program for
holding a coupling line: a program without one is simulated by the code it
always was. Loaded by the first such simulation.
"""

from __future__ import annotations

import functools
import math
import re
import struct
from typing import Any

import numpy as np

from .._errors import InvalidValueError, NotFoundError, UnsupportedError, _hide
from .._native._cudaq_pulse_native import MLIRPipeline
from . import simulate as _simulate
from ._attributes import _level_attributes

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# How the refusal of a program that holds a coupling line starts
# (bindings.cpp, refuseSimulatedCouplingLines; PulseToQOp.cpp).
_REFUSAL = "this program holds a coupling line"
# The callback kind of an unmapped pulse, and of the samples it becomes.
_UNMAPPED = 7 | 0x400
_SAMPLES = 7
# A callback that adds callbacks (WaveformCallback.h, kSumKind): the number
# of them, then each one's kind, size and parameters.
_SUM = 0x200
# The first ``what`` of a drive at a coupling line's tone (PulseToQOp.cpp):
# 4 on a term of the operator a coupling states, 5 on the exchange's. After
# its qudits come the tone's rate (rad/ns) and its phase at the pulse's
# start, then the real and imaginary part of each cycle's sample.
_PUMPED = 4
_HEADER = 10
# Hz to rad/ns.
_RADIANS = 2.0 * math.pi * 1.0e-9
_CIRCLE = 2.0 * math.pi
# The most a mapped coefficient may turn in one step of the integrator, in
# radians: the step is shortened to it in the intervals a pulse plays in.
_TURN = 0.05
_MOST_STEPS = 20_000_000


def simulate_coupled(
    refused: UnsupportedError,
    diverged: Any,
    system: Any,
    lowered: Any,
    target: Any,
    **options: Any,
) -> Any:
    """``simulate`` of *lowered* on the quantum system *system* (its
    description: *target*) after the lowering *refused* it for holding a
    coupling line; any other refusal is raised again. *diverged* makes the
    error of an integrator that diverged."""
    traced = _checked(refused, lowered, target, options["backend"])
    from ._trajectories import simulate_trajectories

    if getattr(target.model, "_buffer", None) == "eliminated":
        from ..quantum_systems._cat_eliminated import simulate_eliminated

        return simulate_eliminated(lowered, target, mapping=system, **options)
    if traced:
        dims, _ = _level_attributes(target, lowered.qudits, options["levels"])
        if math.prod(dims) > target.model._dense_up_to:
            found = simulate_trajectories(
                lowered, target, mapping=functools.partial(_Mapping, target=system), **options
            )
        else:
            try:
                found = _compiled(system, lowered)(lowered, target, **options)
            except _simulate._DivergedError as error:
                raise diverged(error) from None
        if getattr(target.model, "code_states", None) is not None:
            # A model whose qudits encode their qubit in states of its own
            # (CatModel) keeps itself on its results, for code_state.
            vars(found)["_model"] = target.model
        return found
    try:
        return _compiled(system, lowered)(lowered, target, **options)
    except _simulate._DivergedError as error:
        raise diverged(error) from None


def _checked(refused: UnsupportedError, lowered: Any, target: Any, backend: str) -> bool:
    """Whether *target*'s model may simulate *lowered* by trajectories, once
    the lowering *refused* it for holding a coupling line. Any other refusal,
    and a model that simulates in a way of its own, raise *refused*; what a
    program with a coupling line does not take yet is refused by name."""
    if not str(refused).startswith(_REFUSAL):
        raise refused
    from ..quantum_systems.models import TransmonModel
    from ._trajectories import _TrajectoryOscillatorModel

    simulates = getattr(type(target.model), "_simulate", None)
    # The trajectory model, and its subclasses (CatModel), choose their stepper.
    traced = isinstance(target.model, _TrajectoryOscillatorModel)
    if simulates is not TransmonModel._simulate and not traced:
        raise refused
    if backend != "cpu" and getattr(target.model, "_buffer", None) == "eliminated":
        raise UnsupportedError(
            "a program with a coupling line on a system with an eliminated buffer is "
            'simulated by the CPU backend (backend="cpu")'
        ) from None
    if getattr(lowered, "carriers", None):
        raise UnsupportedError(
            "a program with a coupling line and a qudit that a call binds (a parameter "
            "annotated Qudit) is not simulated yet; pass the qudit as a static argument"
        ) from None
    return traced


def _compiled(system: Any, lowered: Any) -> Any:
    """``simulate._simulate_compiled`` with a CPU backend that maps the
    pulses on coupling lines of *lowered* with *system*, passed in as its
    ``cpu_backend``. The function itself runs: free-threaded CPython caches
    the globals a code object reads, so a copy of its code with other
    globals may read the wrong names under load."""
    return functools.partial(
        _simulate._simulate_compiled,
        cpu_backend=functools.partial(_MappingBackend, system, lowered),
        gpu_backend=functools.partial(_GpuMappingBackend, system, lowered),
        values_put_in=True,
    )


class _MappingBackend(_simulate._CpuBackend):
    """The CPU backend on a module whose pulses on coupling lines are
    mapped; its step is the given one, shortened in the intervals where a
    mapped coefficient turns faster than ``_TURN`` per step."""

    def __init__(
        self,
        target: Any,
        compiled: Any,
        module: Any,
        dims: tuple[int, ...],
        dt_ns: float,
        base: str,
        lock: Any,
        arguments: list[float],
    ) -> None:
        if arguments:
            # A pulse's samples are read from its waveform's values: the
            # program with its float arguments substituted (simulate() gives
            # the program with them put in where they set no length).
            module, arguments = compiled._concrete(), []
        super().__init__(module, dims, dt_ns, base, lock, arguments)
        self.module = _Mapping(module, target)
        self._given = dt_ns
        self._cycle_ns = 1.0 / float(compiled.quantum_system.clock_ghz)
        # Each interval may shorten the step for a fast mapped coefficient.
        # That step is the one the interval integrates at.
        self.fixed_step = True

    def evolve(self, state: Any, entries: list[list[int]], t0: float, t1: float) -> Any:
        with self.lock:
            self.module.set_attributes(
                self.base, _simulate._interval_attributes(entries, t0, t1, 1)
            )
            self.module.operator_program(self.arguments)
        self.dt_ns = mapped_step(self.module.fastest, self._given, self._cycle_ns, t0, t1)
        return super().evolve(state, entries, t0, t1)


def mapped_step(fastest: float, given: float, cycle: float, t0: float, t1: float) -> float:
    """The integrator's step from *t0* to *t1* (ns): *given*, shortened to
    whole steps per program cycle of *cycle* ns where a mapped coefficient
    turns at *fastest* rad/ns, faster than ``_TURN`` per step. A pulse's
    samples change at the cycles' edges, which a step must not straddle."""
    if fastest * given <= _TURN:
        return given
    step = cycle / math.ceil(cycle * fastest / _TURN)
    if (t1 - t0) / step > _MOST_STEPS:
        raise InvalidValueError(
            f"simulate(): a pulse on a coupling line turns a level at "
            f"{fastest:.3g} rad/ns between {t0:g} and {t1:g} ns, which takes more "
            f"than {_MOST_STEPS} steps of the integrator"
        )
    return step


class _GpuMappingBackend(_simulate._GpuBackend):
    """The GPU backend on a module whose pulses on coupling lines are
    mapped, with the step of ``_MappingBackend``."""

    # Each run of a batch could need its own step: they evolve one by one.
    batches = False

    def __init__(
        self,
        target: Any,
        compiled: Any,
        module: Any,
        dims: tuple[int, ...],
        dt_ns: float,
        base: str,
        lock: Any,
        integrator: str,
    ) -> None:
        super().__init__(_GpuMapping(module, target), dims, dt_ns, base, lock, integrator)
        self._given = dt_ns
        self._cycle_ns = 1.0 / float(compiled.quantum_system.clock_ghz)

    def evolve(self, state: Any, entries: list[list[int]], t0: float, t1: float) -> Any:
        with self.lock:
            self.module.set_attributes(
                self.base, _simulate._interval_attributes(entries, t0, t1, 1)
            )
            self.module.operator_program()
        self.dt_ns = mapped_step(self.module.fastest, self._given, self._cycle_ns, t0, t1)
        return super().evolve(state, entries, t0, t1)

    def evolve_together(
        self, states: list[Any], paths: list[list[list[int]]], t0: float, t1: float
    ) -> list[Any]:
        return [self.evolve(s, p, t0, t1) for s, p in zip(states, paths, strict=True)]


class _Mapping:
    """A compiled module whose operator program has the pulses on coupling
    lines mapped by the quantum system *target*; everything else is the
    module's."""

    __slots__ = ("_module", "_target", "_kept", "fastest")

    def __init__(self, module: Any, target: Any) -> None:
        self._module = module
        self._target = target
        # The shifts of the pulses mapped so far, by qudits and samples.
        self._kept: dict[Any, Any] = {}
        self.fastest = 0.0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._module, name)

    def set_attributes(self, base: str, interval: str) -> None:
        # The lowering writes the pulses for whoever asks it to.
        self._module.set_attributes(base, interval[:-1] + ", pulse.simulate_coupling_lines = true}")

    def operator_program(self, arguments: Any) -> Any:
        try:
            program = self._module.operator_program(arguments)
        finally:
            # The module is shared: whoever lowers it next has not asked.
            self._module.set_attributes("{pulse.simulate_coupling_lines = false}")
        self.fastest = 0.0
        hamiltonian = []
        for term in program[1]:
            kind = term[2]
            if kind == _UNMAPPED:
                # A pump gives two terms of one operator: the real and the
                # imaginary part of its coefficient.
                for member in self._mapped(term[3]):
                    hamiltonian.append((*term[:2], _SAMPLES, member, term[4]))
                continue
            if kind == _SUM:
                term = (*term[:3], self._summed(term[3]), term[4])
            hamiltonian.append(term)
        return (program[0], hamiltonian, *program[2:])

    def _summed(self, params: Any) -> Any:
        """The parameters of a sum of callbacks with its unmapped ones mapped."""
        members = []
        at = 1
        changed = False
        for _ in range(int(params[0])):
            kind, size = int(params[at]), int(params[at + 1])
            member = params[at + 2 : at + 2 + size]
            at += 2 + size
            if kind == _UNMAPPED:
                members += [(_SAMPLES, m) for m in self._mapped(member)]
                changed = True
            else:
                members.append((kind, member))
        if not changed:
            return params
        out = [float(len(members))]
        for kind, member in members:
            out += [float(kind), float(len(member)), *member]
        return out if params.__class__ is list else tuple(out)

    def _mapped(self, params: Any) -> list[Any]:
        """The parameters of an unmapped pulse as samples: its header and
        the coefficient at each cycle; a pump (*what* 4 or 5) gives two, the
        real and the imaginary part of its complex coefficient."""
        what, sign, count = int(params[_HEADER]), params[_HEADER + 1], int(params[_HEADER + 2])
        if what >= _PUMPED:
            return self._pumped(params)
        first = _HEADER + 3 + count
        qudits = tuple(int(q) for q in params[_HEADER + 3 : first])
        amplitudes = np.asarray(params[first:], dtype=float)
        key = (what, qudits, amplitudes.tobytes())
        shift = self._kept.get(key)
        if shift is None:
            shift = self._kept[key] = self._shift(what, qudits, amplitudes)
        # A callback's value is half its sample (WaveformCallback.h): the
        # number operator's coefficient is the whole shift, the exchange's
        # half of it on each of X X and Y Y, and a term of a stated
        # operator's the whole change, as its static term holds the
        # coupling's strength (_operator_terms.operator_attributes).
        values = (_RADIANS if what == 1 or what == 2 else 2.0 * _RADIANS) * sign * shift
        self.fastest = max(self.fastest, float(np.max(np.abs(values), initial=0.0)))
        if what == 3:
            self._turning(float(params[9]), values)
        mapped = [*params[:_HEADER], *values.tolist()]
        return [mapped if params.__class__ is list else tuple(mapped)]

    def _pumped(self, params: Any) -> list[Any]:
        """A pulse at the tone of a coupling line (*what* 4: on one term of
        the operator its coupling states; 5: on one of the exchange's), in
        the rotating-wave form. After the header (the term's quadrature, and
        its rate w and phase w t at the pulse's start, as the static term
        turns), what, sign, 2 and the qudits come the tone's rate (rad/ns)
        and its phase at the pulse's start, then the complex samples as
        (real, imaginary) pairs.

        The pulse's real modulation, ``2 Re(G e^{-i theta(t)})`` with ``G =
        c(A) - c(0)`` (the coupling's control at the complex sample ``A``)
        and ``theta`` the tone's phase, multiplies the term: of its two
        halves, the one that turns at ``|w| - f`` is kept, ``conj(G) e^{i
        theta}`` on a term that turns at ``w < 0``, ``G e^{-i theta}`` at
        ``w > 0``; the other, at ``|w| + f``, is dropped. On a term that
        does not turn (``w = 0``) both halves turn at ``f``, and both are
        dropped. The kept half is two sample terms: its real part, and its
        imaginary part a quarter turn on."""
        what, sign, count = int(params[_HEADER]), params[_HEADER + 1], int(params[_HEADER + 2])
        first = _HEADER + 3 + count
        qudits = tuple(int(q) for q in params[_HEADER + 3 : first])
        tone_rate, tone_phase = float(params[first]), float(params[first + 1])
        values = np.asarray(params[first + 2 :], dtype=float)
        amplitudes = values[0::2] + 1j * values[1::2]
        key = (-1, qudits, amplitudes.tobytes())
        change = self._kept.get(key)
        if change is None:
            change = self._kept[key] = self._pump_change(qudits, amplitudes)
        rate, phase = float(params[9]), float(params[7])
        # As at baseband: a callback's value is half its sample, and the
        # exchange's change is shared by its X X and Y Y.
        scale = (_RADIANS if what == _PUMPED + 1 else 2.0 * _RADIANS) * sign
        side = 1.0 if rate < 0.0 else -1.0
        coefficient = scale * (np.conj(change) if rate < 0.0 else change)
        if rate == 0.0:
            coefficient = np.zeros_like(coefficient)
        self.fastest = max(self.fastest, float(np.max(np.abs(coefficient), initial=0.0)))
        header = [float(v) for v in params[:_HEADER]]
        header[2:7] = [0.0] * 5
        header[9] = rate + side * tone_rate
        self._turning(header[9], coefficient)
        header[7] = phase + side * tone_phase
        imaginary = list(header)
        imaginary[7] += 0.5 * math.pi
        made = [
            [*header, *coefficient.real.tolist()],
            [*imaginary, *coefficient.imag.tolist()],
        ]
        return made if params.__class__ is list else [tuple(m) for m in made]

    def _turning(self, rate: float, coefficient: Any) -> None:
        """A term a pulse on a coupling line gives, turning at *rate*
        (rad/ns) with *coefficient* where a pulse on its line plays: the step
        keeps 20 per period of that rate there (20 exactly, rounded either
        way, keeps the step). ``_simulate._fastest`` counts no static term at
        strength 0, and a pump's kept half turns at ``|w| - f``, which may be
        faster than the static term's ``|w|``."""
        if not rate or not np.any(coefficient):
            return
        turning = abs(rate) * _TURN * _simulate._STEPS_PER_PERIOD / (_CIRCLE * (1 + 1e-9))
        self.fastest = max(self.fastest, turning)

    def _pump_change(self, qudits: tuple[int, ...], amplitudes: Any) -> Any:
        """In Hz, complex: the control of the coupling of *qudits* at each
        complex amplitude, less its value at 0."""
        from ..quantum_systems.tuning import evaluated

        target = self._target
        control = target._description.coupling(*qudits).control
        if control is None:
            raise NotFoundError(
                f"simulate(): the coupling of qudits {qudits[0]} and {qudits[1]} of quantum "
                f"system {target.name!r} has no control, so nothing says what the pulse at its "
                "coupling line's tone does there; give it one: Coupling(..., control=...)"
            )
        found = np.asarray(evaluated(control, amplitudes), dtype=complex)
        return found - complex(np.asarray(evaluated(control, np.zeros(1)))[0])

    def _shift(self, what: int, qudits: tuple[int, ...], amplitudes: Any) -> Any:
        """In Hz, at each of *amplitudes*: the frequency shift of the qudit
        (*what* 0), its anharmonicity's (1), the change of the pair's
        exchange (2), or of the rate of the operator its coupling states
        (3)."""
        from ..quantum_systems.tuning import evaluated

        target = self._target
        described = target._description
        if what == 2 or what == 3:
            control = described.coupling(*qudits).control
            if control is None:
                raise NotFoundError(
                    f"simulate(): the coupling of qudits {qudits[0]} and {qudits[1]} of quantum "
                    f"system {target.name!r} has no control, so nothing says what the pulse on "
                    "its coupling line does there; give it one: Coupling(..., control=...)"
                )
            change = evaluated(control, amplitudes) - evaluated(control, np.zeros(1))[0]
            if change.dtype.kind == "c":
                raise InvalidValueError(
                    f"simulate(): the control of the coupling of qudits {qudits[0]} and "
                    f"{qudits[1]} gives a complex rate for a real amplitude played at "
                    "baseband, whose phase nothing turns; play it at the line's tone, "
                    "drive(line, waveform, tone=line.tone), or give a real rate"
                )
            return change
        (qudit,) = qudits
        tuning = described.qudits[qudit].tuning
        if tuning is None:
            raise NotFoundError(
                f"simulate(): qudit {qudit} has no tuning in quantum system {target.name!r}, so "
                "nothing says what the pulse on its coupling line does there; give it one: "
                "PhysicalQudit(..., tuning=...)"
            )
        found = evaluated(tuning, amplitudes)
        idle = evaluated(tuning, np.zeros(1))
        if isinstance(found, tuple):
            return found[what] - idle[what][0]
        # A tuning that gives the frequency alone leaves the anharmonicity.
        return found - idle[0] if what == 0 else np.zeros_like(found)


_CALLBACK = re.compile(
    r"cudm\.callback_kind = (\d+) : i32, cudm\.callback_params = array<f64: ([^>]*)>"
)


def _number(text: str) -> float:
    """A double as MLIR prints it: decimal, or its bits in hex (inf, nan)."""
    text = text.strip()
    if text.startswith("0x"):
        return float(struct.unpack(">d", int(text, 16).to_bytes(8, "big"))[0])
    return float(text)


def _printed(value: float) -> str:
    if math.isfinite(value):
        return f"{value:.17e}"
    return "0x" + struct.pack(">d", value).hex().upper()


class _GpuMapping(_Mapping):
    """``_Mapping`` for the GPU, which compiles the printed module rather
    than reading its operator program: the module is printed as operators
    (qop), with each unmapped pulse's callback replaced by its samples."""

    __slots__ = ()

    def operator_program(self, arguments: Any = None) -> Any:
        return super().operator_program([] if arguments is None else arguments)

    def print(self) -> str:
        try:
            text = self._module.print()
        finally:
            self._module.set_attributes("{pulse.simulate_coupling_lines = false}")
        return _CALLBACK.sub(self._replaced, MLIRPipeline().run_pulse_to_qop(text))

    def _replaced(self, found: re.Match[str]) -> str:
        if int(found[1]) != _UNMAPPED:
            return found[0]
        members = self._mapped([_number(v) for v in found[2].split(",")])
        if len(members) == 1:
            kind, params = _SAMPLES, list(members[0])
        else:
            # A pump's two parts act through one operator: one callback adds them.
            kind, params = _SUM, [float(len(members))]
            for member in members:
                params += [float(_SAMPLES), float(len(member)), *member]
        values = ", ".join(_printed(v) for v in params)
        return f"cudm.callback_kind = {kind} : i32, cudm.callback_params = array<f64: {values}>"
