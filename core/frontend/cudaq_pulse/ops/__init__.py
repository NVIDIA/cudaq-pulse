# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kernel DSL operations for pulse programming.

These functions form the "language extension" vocabulary used as bare
names inside ``@pulse.kernel`` decorated functions.  During bytecode
tracing the decorator intercepts calls to these names and lowers them
to MLIR ops.  Called outside a kernel, each raises ``CompilationError``
naming it.
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NoReturn, overload

from .._errors import CompilationError, InvalidTypeError, _hide
from ..kernel.ir_builder import Parameter

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from .._units import Time
    from ..gates import Gate
    from ._moving import get_move_line as get_move_line
    from ._moving import move as move

__all__ = [
    "acquire",
    "call",
    "cosine",
    "custom",
    "custom_samples",
    "derivative",
    "drag",
    "drive",
    "gaussian",
    "gaussian_square",
    "get_coupling_line",
    "get_drive_line",
    "get_move_line",
    "get_readout_line",
    "move",
    "probe",
    "readout",
    "set_frequency",
    "set_phase",
    "shift_frequency",
    "shift_phase",
    "square",
    "sync",
    "tanh_ramp",
    "wait",
    "wf_add",
    "wf_mul",
    "wf_neg",
    "wf_scale",
    "wf_sub",
]

Numeric = int | float | Parameter

# ── Opaque type aliases (for IDE hover-docs, not enforced at runtime) ────


class Waveform:
    """Opaque waveform handle returned by envelope constructors. In a
    kernel, ``+``, ``-`` and ``*`` of two waveforms, ``*`` and ``/`` by a
    number and unary ``-`` are the waveform functions (``wf_add``,
    ``wf_sub``, ``wf_mul``, ``wf_scale`` and ``wf_neg``)."""

    def __add__(self, other: Waveform, /) -> Waveform:
        return _require_context("wf_add")

    def __sub__(self, other: Waveform, /) -> Waveform:
        return _require_context("wf_sub")

    def __mul__(self, other: Waveform | Numeric | complex, /) -> Waveform:
        return _require_context("wf_mul")

    def __rmul__(self, other: Numeric | complex, /) -> Waveform:
        return _require_context("wf_scale")

    def __truediv__(self, other: Numeric | complex, /) -> Waveform:
        return _require_context("wf_scale")

    def __neg__(self) -> Waveform:
        return _require_context("wf_neg")


class Tone:
    """Opaque tone handle for phase and frequency operations."""


class Probe:
    """A probe pulse ``probe()`` played on a readout line: what ``acquire()``
    places its acquisition windows against."""


class Line:
    """A qudit's drive line, from ``get_drive_line()``, or its readout line,
    from ``get_readout_line()``. A line is one value, not a pair: it is not
    iterable or unpackable."""

    @property
    def tone(self) -> Tone:
        """The line's own tone, at its qudit's frequency: the tone of the
        default transition of the system's model. ``drive(line, waveform)``
        and ``readout(line, waveform)`` play on it, and the phase and
        frequency ops change it, as in ``shift_phase(line.tone, phase)``."""
        return _require_context("Line.tone")

    @property
    def tones(self) -> Mapping[tuple[int, int], Tone]:
        """The tone of each transition of the line's qudit, by its
        ``(lower, upper)`` levels, as the system's model numbers them: read
        only. The default transition's is ``line.tone``; another's starts
        at that transition's frequency with phase 0, as in
        ``drive(line, waveform, tone=line.tones[(1, 2)])``. A readout line
        has only its own tone. A transition the qudit does not have raises
        a ``KeyError`` that lists those it has."""
        return _require_context("Line.tones")

    def get_calibration(self, gate: Gate, transition: tuple[int, int] = (0, 1)) -> Any:
        """The calibrated pulse of *gate* (a ``pulse.gates.Gate``) on the
        line's qudit, from the quantum system the kernel compiles for (a
        line that holds calibrations, ``DriveLine(..., calibrations=...)``,
        gives its own, on its transition, else its qudit's): a
        ``DragPulse`` for ``X``, ``X90``, ``Y`` and ``Y90`` and a
        ``VirtualZ`` for ``Z``, ``S`` and ``T`` on a drive line, a
        ``ReadoutPulse`` for ``READOUT`` on a readout line, derived as
        ``pulse.gates`` describes where not published. All play:
        ``drive(line, line.get_calibration(pulse.gates.X))``, and
        ``drive(line, line.get_calibration(pulse.gates.T))`` shifts the
        phase of the line's tone by pi / 4, with no pulse; their fields are
        numbers known while the kernel compiles. *transition*
        names another transition's calibration, which must be published;
        play it at that transition's tone, ``line.tones[transition]``."""
        return _require_context("Line.get_calibration")


class MeasurementResult(int):
    """One measurement from ``readout()``: its value is the outcome index
    (0 or 1 for a qubit, 0 to d-1 for a qudit). Kernels pass it to classical
    functions as ``pulse.Bits``, ``list[int]`` or ``complex``."""


class RoundDirection(enum.StrEnum):
    """Which way ``round_duration`` rounds a length onto its line's grid; the
    strings ``"up"``, ``"down"`` and ``"nearest"`` mean the same."""

    UP = "up"
    DOWN = "down"
    NEAREST = "nearest"


def round_duration(
    line: Any, duration: float, direction: RoundDirection | str = RoundDirection.UP
) -> int:
    """*duration*, an int number of program cycles or a time
    (``10.5 * pulse.ns``), rounded to whole timesteps of *line*: the nearest
    length (or start) its controller can time, ``"up"`` (default),
    ``"down"`` or ``"nearest"``, in program cycles.

    Call it in a kernel with a line from ``get_drive_line`` or
    ``get_readout_line``; *duration* must be known while the kernel compiles.
    In a kernel it is written ``pulse.round_duration(...)``, not by bare name
    as ``drive`` is.
    A line whose timestep is one cycle takes every whole cycle, so
    ``round_duration(line, n)`` is ``ceil(n)``.

    Example::

        @pulse.kernel
        def k(qudit):
            line = get_drive_line(qudit)
            # With Controller(cycles_per_timestep=4): 44 cycles, or 40 with "down".
            drive(line, gaussian(pulse.round_duration(line, 41), 0.1, 10.0))
    """
    # In a kernel, a call whose line is a line never runs this; one whose
    # line is not reaches it as a plain call and fails like a bad argument.
    raise InvalidTypeError(
        "round_duration() takes a line from get_drive_line or get_readout_line, inside a "
        f"@cudaq_pulse.kernel function; got {line!r}"
    )


def __getattr__(name: str) -> Any:
    # get_move_line and move are defined in ._moving, loaded at their first
    # use, so that a program that moves no qudit loads none of them.
    if name in ("get_move_line", "move"):
        from . import _moving

        return getattr(_moving, name)
    # expectation is made by kernel._expectation when first asked for (What
    # a simulation reads, below).
    if name == "expectation":
        from ..kernel._expectation import expectation

        globals()["expectation"] = expectation
        return expectation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), "get_move_line", "move"})


def _require_context(op_name: str) -> NoReturn:
    raise CompilationError(
        f"{op_name}() must be called inside a @cudaq_pulse.kernel function",
        code="unsupported_construct",
    )


# ── Channel access ───────────────────────────────────────────────────────


def get_drive_line(qudit: Any = None, *others: Any, line: str | None = None) -> Line:
    """The drive line of a qudit.

    A qudit has one drive line for the whole program: later calls, also
    from called kernels, return it as it now is, so pulses on it play in
    sequence. Its tone is ``line.tone``.

    On a control system that declares a broadcast drive line,
    ``DriveLine([0, 1, 2], broadcast=True)``, the line of any of its qudits
    is that one line, whose one tone reaches all of them, and a drive on it
    drives every one. ``get_drive_line(a, b, c)``, with all the line's
    qudits, gives the same line and says what it reaches.

    A line declared with a name, ``DriveLine(0, name="ef")``, is taken by
    it: ``get_drive_line(q, line="ef")`` is its line for qudit ``q``, and
    ``get_drive_line(line="raman")`` the whole line, without a qudit (of a
    line with a tone per qudit, a tuple of its qudits' lines). Where two
    drive lines reach a qudit, ``get_drive_line(q)`` takes the one without
    a name, and ``line=`` is required where each is named. A line
    that states a transition, ``DriveLine(0, name="ef", transition=(1,
    2))``, has its tone at that transition's frequency.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            drive(drive_line, gaussian(40 * pulse.ns, 0.3, 10 * pulse.ns))

    Args:
        qudit: The qudit whose drive line to use.
        others: The other qudits of a broadcast drive line, when the line
            is named by all its qudits.
        line: The name of the line to take.
    """
    return _require_context("get_drive_line")


def get_readout_line(qudit: Any = None, *, line: str | None = None) -> Line:
    """The readout line of a qudit.

    Like the drive line, a qudit has one readout line for the whole
    program. Its tone is ``line.tone``, at the frequency its readout gives
    (a ``DispersiveReadout``'s ``frequency_hz``), else at its 0-1
    frequency. A readout line declared with a name,
    ``ReadoutLine([0, 1, 2, 3], max_concurrent_tones=4, name="feed")``, is
    taken by it: ``get_readout_line(q, line="feed")``. Where two readout
    lines reach a qudit, ``get_readout_line(q)`` takes the one without a
    name, and ``line=`` is required where each is named.

    Example::

        @pulse.kernel
        def k(qudit):
            readout_line = get_readout_line(qudit)
            return readout(readout_line, square(400 * pulse.ns, 0.05))

    Args:
        qudit: The qudit whose readout line to use.
        line: The name of the line to take.
    """
    return _require_context("get_readout_line")


def get_coupling_line(*qudits: Any) -> Line:
    """The coupling line of a control of the quantum system: of one qudit,
    the line that tunes it; of two, the line of the control of their
    coupling. The qudits name the line as a set, in any order.

    A coupling line plays a baseband waveform with ``drive(line,
    waveform)``: it has no tone, so no ``line.tone`` and no tone state, and the
    waveform is real. Its amplitude is what the control receives, in the
    unit of the quantum system's component (flux quanta from the idle
    point for a ``FluxTuning``), and signed. Like the other lines it is
    fetched once for the whole program, whatever the order of the qudits,
    and ``wait`` and ``sync`` take it.

    Example::

        @pulse.kernel
        def detune(a, b, amplitude: float):
            tuning = get_coupling_line(a)
            pair = get_coupling_line(a, b)
            drive(tuning, square(20 * pulse.ns, amplitude))
            sync(tuning, pair)

    Args:
        qudits: The qudits whose control the line reaches.
    """
    return _require_context("get_coupling_line")


# ── Scheduling ops ──────────────────────────────────────────────────────


def drive(line: Line, waveform: Waveform, *, tone: Tone | None = None) -> None:
    """Drive a waveform on a drive line, or on a coupling line.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            readout_line = get_readout_line(qudit)
            drive(drive_line, gaussian(40 * pulse.ns, 0.3, 10 * pulse.ns))
            sync(drive_line, readout_line)
            return readout(readout_line, square(400 * pulse.ns, 0.05))

    Args:
        line: Drive line from ``get_drive_line()``, or coupling line from
            ``get_coupling_line()``.
        waveform: Waveform envelope to drive (e.g. from ``gaussian()``); on
            a coupling line, a real one.
        tone: The tone to drive it at; by default the line's own,
            ``line.tone``. Another transition's, ``line.tones[(1, 2)]``,
            or another line's tone retunes the drive. A coupling line
            is driven at baseband and takes none.
    """
    _require_context("drive")


def readout(line: Line, waveform: Waveform, *, tone: Tone | None = None) -> MeasurementResult:
    """Acquire a measurement through a readout line.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            readout_line = get_readout_line(qudit)
            drive(drive_line, gaussian(40 * pulse.ns, 0.3, 10 * pulse.ns))
            sync(drive_line, readout_line)
            return readout(readout_line, square(400 * pulse.ns, 0.05))

    Args:
        line: Readout line from ``get_readout_line()``.
        waveform: Readout waveform envelope.
        tone: The tone to read out at; by default the line's own,
            ``line.tone``.

    Returns:
        Measurement result handle.
    """
    _require_context("readout")


def call(name: str, /, *qudits: Any, **values: Numeric) -> Any:
    """Run the calibration definition *name* of the quantum system the
    kernel compiles for, on *qudits*, with its values given by keyword.

    A definition is a gate kept as Pulse MLIR in the system's
    ``mlir_definitions`` (see the calibration database guide). The call
    fetches the lines the definition plays on, as ``get_drive_line()``,
    ``get_readout_line()`` and ``get_coupling_line()`` fetch them, and runs
    the definition as one unit: the schedule places it by the definition's
    own schedule, line by line, and each line goes on after it. A line the
    kernel holds goes on after the call too. A gate bound to a Python name,
    ``cz = system.gate("cz")``, runs this call when a kernel calls it:
    ``cz(aux, data, ...)`` is ``call("cz", aux, data, ...)``.

    Each value is given by the name the definition gives it, as a number or
    a float argument of the kernel. A number is a value of the program,
    named after the qudits, the definition and the value:
    ``"X2__D4.cz.amplitude"``, the qudits' labels joined by ``__``, so
    ``program.rebind({"X2__D4.cz.amplitude": 0.22})`` changes it (a qudit
    without a label by its index, ``q3``). A float argument of the kernel
    keeps its own name; an int argument is a number the kernel is compiled
    for, named after the call as a literal is. Two calls that give one name different numbers are
    refused, and so is one name for two values (of other definitions, values
    or qudits), naming both calls. A number that sets a length (an ``i64``
    value, or an ``f64`` one the definition waits or plays for) is a whole
    number of cycles from 1 to 2**53, put in when the kernel compiles: a
    ``rebind`` of it, or of a float argument given as one, compiles the
    kernel again. Every keyword is a value of the definition, ``tone`` and
    ``name`` too.

    Example::

        from cudaq_pulse.quantum_systems.transmon import transmon_surface17_flux_cz

        qs = pulse.quantum_system("transmon_surface17").replace(
            mlir_definitions={"cz": transmon_surface17_flux_cz()}
        )

        @pulse.kernel
        def k(aux, data, transition: float):
            call("cz", aux, data, amplitude=0.21, transition=transition,
                 park=0.33, phase_aux=0.0, phase_data=0.0,
                 plateau=51, step=2, ramp=32, buffer=8)
            d = get_drive_line(data)
            drive(d, gaussian(40, 0.3, 10))

        aux, data = qs.qudit("X2"), qs.qudit("D4")
        program = pulse.compile(k).lower(aux, data, 0.199)
        stronger = program.rebind({"X2__D4.cz.amplitude": 0.22})

    Args:
        name: The definition's name, a key of the quantum system's
            ``mlir_definitions``.
        qudits: The qudits it plays on, in the order the definition takes
            them.
        values: Each value the definition takes, by its name.

    Returns:
        The measurements the definition returns: ``None``, one
        ``MeasurementResult``, or a tuple of them.
    """
    import sys

    gate = sys.modules.get("cudaq_pulse._stored_gate")
    if gate is not None and sys._getframe(1).f_code is gate.CALL_CODE:
        # A stored gate called outside a kernel: named as the program names it.
        raise CompilationError(
            f"the gate {name!r} (QuantumSystem.gate) must be called inside a "
            "@cudaq_pulse.kernel function",
            code="unsupported_construct",
        )
    return _require_context("call")


def probe(line: Line, waveform: Waveform, *, tone: Tone | None = None) -> Probe:
    """Play a probe pulse on a readout line, for acquisitions.

    The pulse plays as ``readout()``'s does, and measures nothing itself:
    each ``acquire()`` of the probe it returns integrates a window of the
    signal the line receives. The windows sit on no line, so they may
    overlap one another, the probe and what the line plays next.

    Example::

        @pulse.kernel
        def measure(qudit):
            readout_line = get_readout_line(qudit)
            p = probe(readout_line, square(400, 0.1))
            return acquire(p, 64, square(320, 1.0))

    Args:
        line: Readout line from ``get_readout_line()``.
        waveform: The probe pulse's envelope.
        tone: The tone to play it at, which the acquisitions demodulate at;
            by default the line's own, ``line.tone``.

    Returns:
        The probe, for ``acquire()``.
    """
    return _require_context("probe")


def acquire(
    probe: Probe,
    offset: int | Parameter,
    weights: Waveform | tuple[Waveform, Waveform],
    levels: Sequence[tuple[Numeric, Numeric, Numeric]] = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
) -> MeasurementResult:
    """Measure a window of a probe's signal (``pulse.acquire``).

    The window starts *offset* cycles after the probe starts (a negative
    offset starts it before the probe) and lasts as long as *weights*; the
    signal, demodulated at the probe's tone, is integrated against the
    weights' complex conjugate into ``I + i Q``, and the outcome is the
    level ``j`` whose row ``(a_j, b_j, c_j)`` of *levels* gives the largest
    ``a_j I + b_j Q + c_j``. The default rows are a threshold at 0 on
    ``I``; a threshold ``t`` is ``((0, 0, t), (1, 0, 0))``. The measurement
    completes at the window's end, and a branch on it waits that and the
    controller's feedback latency.

    Example::

        @pulse.kernel
        def measure(qudit, threshold: float):
            readout_line = get_readout_line(qudit)
            p = probe(readout_line, square(400, 0.1))
            weights = (square(320, 1.0), square(320, 0.0))
            return acquire(p, 64, weights, ((0.0, 0.0, threshold), (1.0, 0.0, 0.0)))

    Args:
        probe: The probe, from ``probe()``.
        offset: The window's start, in cycles from the probe's start.
        weights: The integration weights: one complex waveform, or its
            in-phase and quadrature parts as two real waveforms of one
            length, ``(weights_i, weights_q)``.
        levels: One row of three numbers per level, at least two levels.

    Returns:
        Measurement result handle, as ``readout()`` gives.
    """
    return _require_context("acquire")


def wait(
    target: Line, duration: Numeric, bounds: tuple[int | Time, int | Time | None] | None = None
) -> None:
    """Insert an idle delay on a line.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            drive(drive_line, gaussian(40 * pulse.ns, 0.3, 10 * pulse.ns))
            wait(drive_line, 100 * pulse.ns)
            drive(drive_line, gaussian(40 * pulse.ns, 0.3, 10 * pulse.ns))

    Args:
        target: Drive, readout or coupling line.
        duration: Wait duration: an int number of clock cycles, or a time
            (``20 * pulse.ns``) that is a whole number of them; a plain float
            is an error. It may be computed from ``float`` kernel
            parameters with ``+``, ``-``, ``*`` and ``/``; the kernel then
            compiles once, and each call rounds the length to the nearest
            cycle (ties up) and schedules with it. When a classical answer
            sets the duration, only the lines on the wait's timeline sync
            before the wait. Later operations on those lines shift by the
            duration determined at run time. Lines on other timelines keep
            their scheduled times.
            An answer in nanoseconds is ``f.result() * pulse.ns``, converted
            with one multiply by a constant.
        bounds: ``(lowest, highest)``, each in clock cycles or a time;
            ``highest`` may be ``None``. A call whose parameter-derived
            length falls outside them raises ``ValueError``; a length from
            an answer is rounded and clamped to them, and where the lines
            move in timesteps of several cycles (controllers with clocks or
            timesteps of their own) rounded up to a whole timestep, as the
            program states it for the controller that runs it. Without bounds the
            length must not be negative. Scheduling without the length puts
            the wait at ``lowest``.
    """
    _require_context("wait")


def sync(*targets: Line) -> None:
    """Synchronize lines to a common time point.

    All lines are padded to the latest time among them before
    subsequent operations proceed. When their controllers start operations
    only every few program cycles, they meet at the next time that is a
    whole number of every line's timesteps. A sync of one line does
    nothing, not even that alignment to a timestep, so code written for
    any number of qudits, such as
    ``sync(*[get_drive_line(q) for q in qudits])``, also runs for one.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            readout_line = get_readout_line(qudit)
            drive(drive_line, gaussian(40 * pulse.ns, 0.3, 10 * pulse.ns))
            sync(drive_line, readout_line)
            return readout(readout_line, square(400 * pulse.ns, 0.05))

    Args:
        targets: One or more drive, readout or coupling lines to
            synchronize, or lists and tuples of them; none is an error.
    """
    _require_context("sync")


# ── What a simulation reads ─────────────────────────────────────────────
#
# Not in __all__ (nor a builtin of the editors' stub) until the statement is
# built for loops, ifs and several qudits and documented: a kernel imports
# it from here. It is made by ``kernel._expectation`` when first asked for,
# so that importing cudaq_pulse makes nothing for it.

if TYPE_CHECKING:
    import functools

    # expectation(qudit, operator) -> float: the expectation value of
    # *operator*, a function of the qudit's lowering operator, on *qudit* (or
    # a tuple of qudits) at this point of the program, as a simulation gives
    # it (kernel._expectation).
    expectation: functools.partial[float]


# ── Phase / frequency ops ───────────────────────────────────────────────


def shift_phase(tone: Tone, phase: Numeric) -> Tone:
    """Advance a tone's phase: a virtual Z rotation by *phase*.

    Following McKay et al., PRA 96, 022330 (2017), a pulse on the tone after
    it turns about an axis rotated by ``-phase``.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            shift_phase(drive_line.tone, math.pi / 2)
            drive(drive_line, gaussian(40, 0.3, 10))

    Args:
        tone: Tone handle, such as ``line.tone``.
        phase: Phase increment in radians.
    """
    _require_context("shift_phase")


def set_phase(tone: Tone, phase: Numeric) -> Tone:
    """Set the phase of a tone, with the sign of ``shift_phase``.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            set_phase(drive_line.tone, math.pi / 2)
            drive(drive_line, gaussian(40, 0.3, 10))

    Args:
        tone: Tone handle.
        phase: Absolute phase in radians.
    """
    _require_context("set_phase")


def shift_frequency(tone: Tone, frequency: Numeric) -> Tone:
    """Add a relative frequency offset to a tone.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            shift_frequency(drive_line.tone, 2e6)  # 2 MHz above
            drive(drive_line, gaussian(40, 0.3, 10))

    Args:
        tone: Tone handle.
        frequency: Frequency offset in Hz.
    """
    _require_context("shift_frequency")


def set_frequency(tone: Tone, frequency: Numeric) -> Tone:
    """Set the absolute frequency of a tone.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            set_frequency(drive_line.tone, 5.0e9)  # 5 GHz, whatever the tone was at
            drive(drive_line, gaussian(40, 0.3, 10))

    Args:
        tone: Tone handle.
        frequency: Absolute frequency in Hz.
    """
    _require_context("set_frequency")


# ── Waveform constructors ───────────────────────────────────────────────


@overload
def gaussian(
    duration: Numeric,
    amplitude: Numeric,
    sigma: Numeric,
    *,
    area: None = None,
    tone: None = None,
    qudit: Any = None,
) -> Waveform: ...
@overload
def gaussian(
    duration: Numeric | None = None,
    amplitude: Numeric | None = None,
    sigma: Numeric | None = None,
    *,
    area: Numeric,
    tone: Tone,
    qudit: Any = None,
) -> Waveform: ...
def gaussian(
    duration: Numeric | None = None,
    amplitude: Numeric | None = None,
    sigma: Numeric | None = None,
    *,
    area: Numeric | None = None,
    tone: Tone | None = None,
    qudit: Any = None,
) -> Waveform:
    """Create a Gaussian envelope waveform.

    The envelope is ``amplitude * exp(-(t - duration / 2)**2 / (2 * sigma**2))``
    at time ``t`` from the start of the pulse. It is cut off at the ends of
    *duration*, with no offset subtracted: with ``duration = 4 * sigma`` it
    starts and ends at about 14% of *amplitude*.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            drive(drive_line, gaussian(40 * pulse.ns, 0.3, 10 * pulse.ns))

    Ask for a rotation: with ``area=`` the amplitude, and the length when
    not given, are solved so that the pulse turns the transition of
    ``tone=`` by *area* radians at the qudit's Rabi rate (the integral of
    the envelope times the rate, ``Drive.rabi_rate_rad_per_ns``). With a
    *duration*, the amplitude is solved; with an *amplitude*, it is a
    ceiling and the pulse is the shortest whole number of cycles that
    reaches *area* under it, its amplitude then trimmed; with neither, the
    pulse is the shortest whose spectrum stays clear of the neighbouring
    transition (within 1% of its value at zero detuning, the pulse's area,
    from the qudit's anharmonicity out: about 6.7 / ``|anharmonicity|``, 36.5 ns
    at 184 MHz on a 2 GHz clock) and whose amplitude stays within
    ``Controller.max_amplitude`` (on a qudit with no anharmonicity, that
    limit alone). *sigma* not given is a quarter of the length. The
    waveform holds the solved numbers, so it prints, exports and combines
    as any other::

        @pulse.kernel
        def pi_pulse(qudit):
            d = get_drive_line(qudit)
            drive(d, gaussian(40 * pulse.ns, area=math.pi, tone=d.tone))
            drive(d, gaussian(area=math.pi, tone=d.tones[(1, 2)]), tone=d.tones[(1, 2)])

        qs = pulse.quantum_system("transmon_surface17")
        event = pi_pulse.lower(qs.qudits[0]).export_to_controller()["events"][0]
        print(event["waveform"])
        # {'shape': 'gaussian', 'params': {'duration': 80.0,
        #  'amplitude': 0.1313058652516393, 'sigma': 20.0}}: the qudit's X

    Args:
        duration: Pulse duration: an int number of clock cycles, or a time
            (``20 * pulse.ns``).
        amplitude: Peak amplitude, with no limit but the controller's
            (``Controller.max_amplitude``).
        sigma: Standard deviation in clock cycles, or a time.
        area: The rotation in radians the waveform makes on the transition
            of *tone*, in place of an amplitude (see ``gaussian``, and "Ask
            for a rotation" in the operations guide). Negative turns the
            other way.
        tone: With *area*: the tone the waveform is for, ``line.tone`` or
            ``line.tones[(1, 2)]``, which names the line, its qudit and the
            transition.
        qudit: With *area* on a broadcast line: the qudit whose Rabi rate
            the rotation is of (needed when its qudits' rates differ).

    Returns:
        Waveform value for use with ``drive()`` or waveform arithmetic.
    """
    return _require_context("gaussian")


@overload
def square(
    duration: Numeric,
    amplitude: Numeric | complex | Sequence[float],
    *,
    area: None = None,
    tone: None = None,
    qudit: Any = None,
) -> Waveform: ...
@overload
def square(
    duration: Numeric | None = None,
    amplitude: Numeric | complex | Sequence[float] | None = None,
    *,
    area: Numeric,
    tone: Tone,
    qudit: Any = None,
) -> Waveform: ...
def square(
    duration: Numeric | None = None,
    amplitude: Numeric | complex | Sequence[float] | None = None,
    *,
    area: Numeric | None = None,
    tone: Tone | None = None,
    qudit: Any = None,
) -> Waveform:
    """Create a flat-top (square) envelope waveform.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            drive(drive_line, square(40 * pulse.ns, 0.3))

    With ``area=`` and ``tone=`` the amplitude, or with an amplitude
    ceiling the length, is solved for that rotation, as ``gaussian``
    describes; its area per unit amplitude is its length. Alone, the
    shortest square pulse whose spectrum stays clear of the neighbouring
    transition is long (its sidelobes fall only as one over the detuning):
    about 31.5 / ``|anharmonicity|`` (171.5 ns at 184 MHz, on a 2 GHz clock).

    Example::

        @pulse.kernel
        def k(qudit):
            d = get_drive_line(qudit)
            drive(d, square(20 * pulse.ns, area=math.pi / 2, tone=d.tone))

    Args:
        duration: Pulse duration: an int number of clock cycles, or a time
            (``20 * pulse.ns``).
        amplitude: Constant amplitude: a real number, a complex number
            ``re + im*1j``, or ``[re, im]``, with no limit but the
            controller's (``Controller.max_amplitude``).
        area: The rotation in radians the waveform makes on the transition
            of *tone*, in place of an amplitude (see ``gaussian``, and "Ask
            for a rotation" in the operations guide). Negative turns the
            other way.
        tone: With *area*: the tone the waveform is for, ``line.tone`` or
            ``line.tones[(1, 2)]``, which names the line, its qudit and the
            transition.
        qudit: With *area* on a broadcast line: the qudit whose Rabi rate
            the rotation is of (needed when its qudits' rates differ).

    Returns:
        Waveform value.
    """
    return _require_context("square")


@overload
def drag(
    duration: Numeric,
    amplitude: Numeric,
    sigma: Numeric,
    beta: Numeric,
    *,
    area: None = None,
    tone: None = None,
    qudit: Any = None,
) -> Waveform: ...
@overload
def drag(
    duration: Numeric | None = None,
    amplitude: Numeric | None = None,
    sigma: Numeric | None = None,
    beta: Numeric | None = None,
    *,
    area: Numeric,
    tone: Tone,
    qudit: Any = None,
) -> Waveform: ...
def drag(
    duration: Numeric | None = None,
    amplitude: Numeric | None = None,
    sigma: Numeric | None = None,
    beta: Numeric | None = None,
    *,
    area: Numeric | None = None,
    tone: Tone | None = None,
    qudit: Any = None,
) -> Waveform:
    """Create a DRAG (Derivative Removal by Adiabatic Gate) waveform.

    The envelope is ``G(t) + i beta dG/dt`` with ``G`` the Gaussian (Motzoi
    et al., PRL 103, 110501 (2009)). Leakage to the second excited level of
    a transmon with anharmonicity ``alpha`` is smallest near
    ``beta = -1 / alpha``, with ``alpha`` in radians per clock cycle.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            drive(drive_line, drag(40 * pulse.ns, 0.3, 10 * pulse.ns, 0.1 * pulse.ns))

    With ``area=`` and ``tone=`` it is solved as ``gaussian`` is, the area
    being that of the in-phase Gaussian (the derivative quadrature
    integrates to about 0). *beta* not given is ``-1 / alpha``, the
    qudit's anharmonicity in radians per ns, or 0 on a qudit without one.

    Example::

        @pulse.kernel
        def k(qudit):
            d = get_drive_line(qudit)
            drive(d, drag(area=math.pi, tone=d.tone))   # length, sigma, beta solved

    Args:
        duration: Pulse duration: an int number of clock cycles, or a time
            (``20 * pulse.ns``).
        amplitude: Peak amplitude, with no limit but the controller's
            (``Controller.max_amplitude``).
        sigma: Gaussian standard deviation in clock cycles, or a time.
        beta: DRAG coefficient in clock cycles, or a time.
        area: The rotation in radians the waveform makes on the transition
            of *tone*, in place of an amplitude (see ``gaussian``, and "Ask
            for a rotation" in the operations guide). Negative turns the
            other way.
        tone: With *area*: the tone the waveform is for, ``line.tone`` or
            ``line.tones[(1, 2)]``, which names the line, its qudit and the
            transition.
        qudit: With *area* on a broadcast line: the qudit whose Rabi rate
            the rotation is of (needed when its qudits' rates differ).

    Returns:
        Waveform value.
    """
    return _require_context("drag")


@overload
def cosine(
    duration: Numeric,
    amplitude: Numeric,
    *,
    area: None = None,
    tone: None = None,
    qudit: Any = None,
) -> Waveform: ...
@overload
def cosine(
    duration: Numeric | None = None,
    amplitude: Numeric | None = None,
    *,
    area: Numeric,
    tone: Tone,
    qudit: Any = None,
) -> Waveform: ...
def cosine(
    duration: Numeric | None = None,
    amplitude: Numeric | None = None,
    *,
    area: Numeric | None = None,
    tone: Tone | None = None,
    qudit: Any = None,
) -> Waveform:
    """Create a raised-cosine envelope waveform.

    The envelope is ``amplitude * (1 - cos(2 * pi * t / duration)) / 2``
    at time ``t`` from the start of the pulse. It starts at 0, peaks at
    *amplitude* in the middle, and returns to 0 at the end.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            drive(drive_line, cosine(40 * pulse.ns, 0.3))

    With ``area=`` and ``tone=`` it is solved as ``gaussian`` is; its area
    per unit amplitude is half its length. Alone, it is the shortest of the
    shapes clear of the neighbouring transition, about 2.8 / ``|anharmonicity|``
    (15.5 ns at 184 MHz, on a 2 GHz clock): it starts and ends at 0 with no
    step.

    Example::

        @pulse.kernel
        def k(qudit):
            d = get_drive_line(qudit)
            drive(d, cosine(area=math.pi, tone=d.tone))

    Args:
        duration: Pulse duration: an int number of clock cycles, or a time
            (``20 * pulse.ns``).
        amplitude: Peak amplitude, with no limit but the controller's
            (``Controller.max_amplitude``).
        area: The rotation in radians the waveform makes on the transition
            of *tone*, in place of an amplitude (see ``gaussian``, and "Ask
            for a rotation" in the operations guide). Negative turns the
            other way.
        tone: With *area*: the tone the waveform is for, ``line.tone`` or
            ``line.tones[(1, 2)]``, which names the line, its qudit and the
            transition.
        qudit: With *area* on a broadcast line: the qudit whose Rabi rate
            the rotation is of (needed when its qudits' rates differ).

    Returns:
        Waveform value.
    """
    return _require_context("cosine")


@overload
def tanh_ramp(
    duration: Numeric,
    amplitude: Numeric,
    sigma: Numeric,
    *,
    area: None = None,
    tone: None = None,
    qudit: Any = None,
) -> Waveform: ...
@overload
def tanh_ramp(
    duration: Numeric | None = None,
    amplitude: Numeric | None = None,
    sigma: Numeric | None = None,
    *,
    area: Numeric,
    tone: Tone,
    qudit: Any = None,
) -> Waveform: ...
def tanh_ramp(
    duration: Numeric | None = None,
    amplitude: Numeric | None = None,
    sigma: Numeric | None = None,
    *,
    area: Numeric | None = None,
    tone: Tone | None = None,
    qudit: Any = None,
) -> Waveform:
    """Create a hyperbolic-tangent ramp waveform.

    The envelope is ``amplitude * (1 + tanh((t - duration / 2) / sigma)) / 2``
    at time ``t`` from the start of the pulse. It passes *amplitude* / 2 at
    the midpoint ``t = duration / 2``, rising from
    ``amplitude * (1 - tanh(duration / (2 * sigma))) / 2`` at the start to
    ``amplitude * (1 + tanh(duration / (2 * sigma))) / 2`` at the end: with
    ``duration = 4 * sigma``, about 2% and 98% of *amplitude*.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            drive(drive_line, tanh_ramp(40 * pulse.ns, 0.3, 10 * pulse.ns))

    With ``area=`` and ``tone=`` it is solved as ``gaussian`` is; its area
    per unit amplitude is half its length, whatever *sigma* (a quarter of
    the length when not given).

    Example::

        @pulse.kernel
        def k(qudit):
            d = get_drive_line(qudit)
            drive(d, tanh_ramp(40 * pulse.ns, area=math.pi / 2, tone=d.tone))

    Args:
        duration: Pulse duration: an int number of clock cycles, or a time
            (``20 * pulse.ns``).
        amplitude: Peak amplitude, with no limit but the controller's
            (``Controller.max_amplitude``).
        sigma: Rise/fall steepness in clock cycles, or a time.
        area: The rotation in radians the waveform makes on the transition
            of *tone*, in place of an amplitude (see ``gaussian``, and "Ask
            for a rotation" in the operations guide). Negative turns the
            other way.
        tone: With *area*: the tone the waveform is for, ``line.tone`` or
            ``line.tones[(1, 2)]``, which names the line, its qudit and the
            transition.
        qudit: With *area* on a broadcast line: the qudit whose Rabi rate
            the rotation is of (needed when its qudits' rates differ).

    Returns:
        Waveform value.
    """
    return _require_context("tanh_ramp")


@overload
def gaussian_square(
    duration: Numeric,
    amplitude: Numeric,
    sigma: Numeric,
    width: Numeric,
    *,
    area: None = None,
    tone: None = None,
    qudit: Any = None,
) -> Waveform: ...
@overload
def gaussian_square(
    duration: Numeric | None = None,
    amplitude: Numeric | None = None,
    sigma: Numeric | None = None,
    width: Numeric | None = None,
    *,
    area: Numeric,
    tone: Tone,
    qudit: Any = None,
) -> Waveform: ...
def gaussian_square(
    duration: Numeric | None = None,
    amplitude: Numeric | None = None,
    sigma: Numeric | None = None,
    width: Numeric | None = None,
    *,
    area: Numeric | None = None,
    tone: Tone | None = None,
    qudit: Any = None,
) -> Waveform:
    """Create a Gaussian-square (flat-top Gaussian) waveform.

    A square pulse with Gaussian rise and fall edges.

    The envelope is a Gaussian rise, a flat top of *width*, and a Gaussian
    fall. With ``edge = (duration - width) / 2`` the length of each edge,
    it is ``amplitude * exp(-(t - edge)**2 / (2 * sigma**2))`` for
    ``t < edge``, *amplitude* for ``edge <= t < duration - edge``, and
    ``amplitude * exp(-(t - (duration - edge))**2 / (2 * sigma**2))``
    after that. It starts and ends at
    ``amplitude * exp(-edge**2 / (2 * sigma**2))``.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            drive(drive_line, gaussian_square(40 * pulse.ns, 0.3, 5 * pulse.ns, 20 * pulse.ns))

    With ``area=`` and ``tone=`` it is solved as ``gaussian`` is, by its
    flat top: each edge lasts at least ``2 * sigma`` (the edges together an
    even number of cycles) and *width* is solved, a whole number of
    cycles. With a *duration* and no *width*, *sigma* not given is an
    eighth of the length; with neither, *sigma* is that of the shortest
    Gaussian clear of the neighbouring transition, and the flat top grows
    until the amplitude is within ``Controller.max_amplitude``.

    Example::

        @pulse.kernel
        def k(qudit):
            d = get_drive_line(qudit)
            drive(d, gaussian_square(amplitude=0.05, sigma=5 * pulse.ns, area=math.pi, tone=d.tone))

    Args:
        duration: Total pulse duration: an int number of clock cycles, or
            a time (``20 * pulse.ns``).
        amplitude: Peak amplitude, with no limit but the controller's
            (``Controller.max_amplitude``).
        sigma: Gaussian edge standard deviation in clock cycles, or a time.
        width: Flat-top width: an int number of clock cycles, or a time.
        area: The rotation in radians the waveform makes on the transition
            of *tone*, in place of an amplitude (see ``gaussian``, and "Ask
            for a rotation" in the operations guide). Negative turns the
            other way.
        tone: With *area*: the tone the waveform is for, ``line.tone`` or
            ``line.tones[(1, 2)]``, which names the line, its qudit and the
            transition.
        qudit: With *area* on a broadcast line: the qudit whose Rabi rate
            the rotation is of (needed when its qudits' rates differ).

    Returns:
        Waveform value.
    """
    return _require_context("gaussian_square")


def custom(
    duration: int | Time,
    envelope_fn: Callable[[float], float],
    *,
    area: Numeric | None = None,
    tone: Tone | None = None,
    qudit: Any = None,
) -> Waveform:
    """Create a waveform by sampling a Python function while the kernel is traced.

    *envelope_fn* is called once per sample of the lines it plays on, at the
    middle of each: ``t = 0.5, 1.5, ..., duration - 0.5``, in clock cycles
    from the start of the pulse, when a line plays one sample per clock
    cycle. A controller with its own clock or several samples per cycle
    plays at its own rate, and the envelope is sampled at that rate instead
    (every 2 clock cycles at half the clock: ``t = 1, 3, ...``). Each value
    is held until the next, like ``custom_samples`` of the values (which is
    what the kernel's IR records), so the waveform compiles, schedules and
    simulates like the built-in envelopes. A function that matches a
    built-in envelope, such as
    ``lambda t: a * math.exp(-((t - duration / 2) ** 2) / (2 * sigma**2))``
    for ``gaussian(duration, a, sigma)``, gives the same waveform up to that
    sampling.

    The duration must be known while tracing (an ``int`` or a time, as an
    argument or a constant) and at most 252 samples (250 at a controller's own rate);
    play a longer envelope as consecutive drives. The function must return
    real numbers that do not depend on kernel parameters: scale the waveform
    by a parameter with
    ``wf_scale(custom(duration, f), amplitude)``. Define the function outside
    the kernel: a lambda or ``def`` in a kernel body raises
    ``CompilationError``.

    With ``area=`` and ``tone=`` the envelope is scaled
    (``wf_scale``) so that it makes that rotation: its area is the sum of
    its samples, one per clock cycle, times the cycle.

    Example::

        import math

        def triangle(t):
            # 0 at the ends of the 80 cycles (40 ns at 2 GHz), 1 at the middle
            return 1 - abs(t - 40) / 40

        @pulse.kernel
        def k(qudit):
            d = get_drive_line(qudit)
            drive(d, custom(40 * pulse.ns, triangle, area=math.pi, tone=d.tone))

    Args:
        duration: Pulse duration: an int number of clock cycles, or a time
            (``20 * pulse.ns``).
        envelope_fn: A function ``f(t) -> float`` of the time in clock cycles.
        area: The rotation in radians the waveform makes on the transition
            of *tone*, in place of an amplitude (see ``gaussian``, and "Ask
            for a rotation" in the operations guide). Negative turns the
            other way.
        tone: With *area*: the tone the waveform is for, ``line.tone`` or
            ``line.tones[(1, 2)]``, which names the line, its qudit and the
            transition.
        qudit: With *area* on a broadcast line: the qudit whose Rabi rate
            the rotation is of (needed when its qudits' rates differ).

    Returns:
        Waveform value.
    """
    return _require_context("custom")


def custom_samples(
    samples: Sequence[float],
    sample_rate_ghz: float | None = None,
    *,
    area: Numeric | None = None,
    tone: Tone | None = None,
    qudit: Any = None,
) -> Waveform:
    """Create a waveform from pre-computed sample data.

    Each sample is held until the next. One waveform holds at most 252
    samples (250 at a controller's own rate), the length of one sample
    record; more samples than that are a ``CompilationError`` when the
    kernel compiles. Use consecutive drives for a longer envelope. The samples are made
    for one rate, and play only on lines at that rate: by default one per clock cycle of
    the quantum system (``QuantumSystem.clock_ghz``), or *sample_rate_ghz*. A line plays its
    controller's rate, its ``sample_rate_ghz`` (a coupling line its own, where it states
    one: ``CouplingLine.sample_rate_ghz``); samples made for another rate are a
    ``CompilationError``, never a change in how long they last. Resample
    them for the line, or use ``custom``, which samples at the line's rate.

    With ``area=`` and ``tone=`` the samples are scaled (``wf_scale``)
    so that they make that rotation: their area is their sum over the rate.

    Example::

        @pulse.kernel
        def k(qudit):
            d = get_drive_line(qudit)
            drive(d, custom_samples([0.2, 1.0, 1.0, 0.2], area=math.pi / 2, tone=d.tone))

    Args:
        samples: Non-empty array-like of real envelope sample values.
        sample_rate_ghz: The rate the samples were made for, in GHz; they
            must last a whole number of clock cycles.
        area: The rotation in radians the waveform makes on the transition
            of *tone*, in place of an amplitude (see ``gaussian``, and "Ask
            for a rotation" in the operations guide). Negative turns the
            other way.
        tone: With *area*: the tone the waveform is for, ``line.tone`` or
            ``line.tones[(1, 2)]``, which names the line, its qudit and the
            transition.
        qudit: With *area* on a broadcast line: the qudit whose Rabi rate
            the rotation is of (needed when its qudits' rates differ).

    Returns:
        Waveform value.
    """
    return _require_context("custom_samples")


# ── Waveform arithmetic ─────────────────────────────────────────────────


def wf_add(left: Waveform, right: Waveform) -> Waveform:
    """Add two waveforms element-wise.

    The two operands must have the same duration; a mismatch is a
    ``CompilationError`` when the kernel compiles. The sum stays exact.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            drive(drive_line, wf_add(gaussian(40, 0.3, 10), gaussian(40, 0.1, 10)))

    Args:
        left: First waveform.
        right: Second waveform (must have same duration as *left*).

    Returns:
        Combined waveform ``left + right``.
    """
    return _require_context("wf_add")


def wf_sub(left: Waveform, right: Waveform) -> Waveform:
    """Subtract two waveforms element-wise.

    The two operands must have the same duration; a mismatch is a
    ``CompilationError`` when the kernel compiles. The difference stays
    exact.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            drive(drive_line, wf_sub(gaussian(40, 0.3, 10), gaussian(40, 0.1, 10)))

    Args:
        left: First waveform.
        right: Second waveform (must have same duration as *left*).

    Returns:
        Difference waveform ``left - right``.
    """
    return _require_context("wf_sub")


def wf_mul(left: Waveform, right: Waveform) -> Waveform:
    """Multiply two waveforms element-wise.

    The two operands must have the same duration; a mismatch is a
    ``CompilationError`` when the kernel compiles. The product is sampled
    once per clock cycle into piecewise-constant samples, as
    ``custom_samples`` would be, while ``wf_add``, ``wf_sub``, ``wf_scale``
    and ``wf_neg`` stay exact.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            drive(drive_line, wf_mul(gaussian(40, 0.3, 10), gaussian(40, 0.1, 10)))

    Args:
        left: First waveform.
        right: Second waveform (must have same duration as *left*).

    Returns:
        Product waveform ``left * right``.
    """
    return _require_context("wf_mul")


def wf_scale(waveform: Waveform, scalar: Numeric | complex, /) -> Waveform:
    """Scale a waveform by a constant factor, ``scalar * waveform`` in a
    kernel. The scaled waveform stays exact.

    Example::

        @pulse.kernel
        def k(qudit, beta: float):
            drive_line = get_drive_line(qudit)
            drive(drive_line, wf_scale(gaussian(40, 0.3, 10), 0.5))
            drive(drive_line, wf_scale(derivative(cosine(40, 1.0)), 1j * beta))

    Args:
        waveform: Waveform to scale.
        scalar: The factor: a real or complex number, a float argument of
            the kernel, or arithmetic of both.

    Returns:
        Scaled waveform ``scalar * waveform``.
    """
    return _require_context("wf_scale")


def derivative(waveform: Waveform) -> Waveform:
    """The exact time derivative of a waveform, per cycle (``pulse.derivative``).

    *waveform* is analytic: a square (whose derivative is 0), Gaussian,
    flat-topped Gaussian, raised cosine or tanh ramp, or sums, differences,
    multiples and negations of those. With a complex factor it makes the
    DRAG pulse of any shape, ``w + i beta dw/dt``.

    Example::

        @pulse.kernel
        def x90(qudit, amp: float, beta: float):
            drive_line = get_drive_line(qudit)
            envelope = cosine(32, 1.0)
            drive(drive_line, amp * envelope + 1j * beta * derivative(envelope))

    Args:
        waveform: The waveform to differentiate.

    Returns:
        Its derivative, as a waveform of the same length.
    """
    return _require_context("derivative")


def wf_neg(waveform: Waveform) -> Waveform:
    """Negate a waveform (flip sign of all samples). The negated waveform
    stays exact.

    Example::

        @pulse.kernel
        def k(qudit):
            drive_line = get_drive_line(qudit)
            drive(drive_line, wf_neg(gaussian(40, 0.3, 10)))

    Args:
        waveform: Waveform to negate.

    Returns:
        Negated waveform ``-waveform``.
    """
    return _require_context("wf_neg")
