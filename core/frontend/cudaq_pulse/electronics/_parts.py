# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The parts control hardware is composed of, components, lines and wires.

A leaf part is a frozen dataclass compared by identity: two parts are the
same part only when they are the same object, so passing one object to two
places says that the two places share it. A component is a class whose class
attributes are parts; ``Cls()`` copies them (``Component``).
"""

from __future__ import annotations

import copy
import math
import numbers
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any

from .._errors import IndexOutOfRangeError, InvalidTypeError, InvalidValueError, _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


# A dataclass field that refers to a part without owning it: copying the part
# that holds it keeps the same object (a lab-wide reference clock, the two
# ends of a wire).
_REFERS: dict[str, bool] = {"owned": False}


class Part:
    """Base of every part of control hardware: a leaf (a frozen dataclass,
    compared by identity) or a ``Component``."""

    __slots__ = ()


def _number(owner: str, name: str, value: Any, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise InvalidTypeError(f"{owner}.{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        need = "positive" if positive else "zero or more"
        raise InvalidValueError(f"{owner}.{name} must be {need} and finite, got {value!r}")
    return float(value)


def _count(owner: str, name: str, value: Any, *, least: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise InvalidTypeError(f"{owner}.{name} must be an int, got {value!r}")
    if value < least:
        raise InvalidValueError(f"{owner}.{name} must be at least {least}, got {value!r}")
    return int(value)


def short(value: Any) -> str:
    """*value* in a few words, for a message: ``an Output``, ``QuantumElement(0).drive``."""
    if isinstance(value, Part) and not isinstance(value, Stage):
        name = type(value).__name__
        return f"{'an' if name[0] in 'AEIOU' else 'a'} {name}"
    return repr(value)


def _set(part: Part, name: str, value: Any) -> None:
    object.__setattr__(part, name, value)


def _one_of(owner: str, name: str, value: Any, kinds: type | tuple[type, ...]) -> None:
    if not isinstance(value, kinds):
        names = " or ".join(k.__name__ for k in (kinds if isinstance(kinds, tuple) else (kinds,)))
        article = "an" if names[0] in "AEIOU" else "a"
        raise InvalidTypeError(f"{owner}.{name} must be {article} {names}, got {short(value)}")


@dataclass(frozen=True, eq=False)
class Port:
    """A named port of a part, and its index on a part that has several of
    it: ``tones[2]`` is ``Port(tones, "tone", 2)`` and ``QuantumElement(0).drive`` is
    ``Port(QuantumElement(0), "drive")``. Lines and wires end on ports or parts.
    Ports compare by their part, name and index."""

    part: Any
    name: str
    index: int | None = None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Port):
            return NotImplemented
        return (self.part is other.part or self.part == other.part) and (
            self.name,
            self.index,
        ) == (other.name, other.index)

    def __hash__(self) -> int:
        part = self.part if isinstance(self.part, QuantumElement) else id(self.part)
        return hash((part, self.name, self.index))

    def __repr__(self) -> str:
        at = "" if self.index is None else f"[{self.index}]"
        return f"{self.part!r}.{self.name}{at}"

    @property
    def probe(self) -> Port:
        """The probe half of an element's readout port,
        ``QuantumElement(k).readout.probe``: the key of the probe line's
        measured delay in ``System(measured=...)``. Only a readout port has
        one."""
        if not isinstance(self.part, QuantumElement) or self.name != "readout":
            raise InvalidValueError(
                f"{self!r} has no probe half: only an element's readout port has one, "
                "QuantumElement(k).readout.probe"
            )
        return Port(self.part, "readout.probe")


# ---- leaves -----------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Reference(Part):
    """A clock distributed to sequencers, at ``ghz``: every sequencer locked
    to it runs a whole multiple of it. One object passed to several
    sequencers is one reference they share, and a component that refers to
    it does not copy it."""

    ghz: float

    def __post_init__(self) -> None:
        _set(self, "ghz", _number("Reference", "ghz", self.ghz, positive=True))


@dataclass(frozen=True, eq=False)
class Sequencer(Part):
    """The processor that issues a stream of operations, at ``clock_ghz``.
    ``reference`` is the clock it locks to (``None``: none); its clock must
    be a whole multiple of the reference's. ``issue_cycles``: it issues an
    operation only every this many of its cycles, so operations start on
    those cycles."""

    clock_ghz: float
    reference: Reference | None = field(default=None, metadata=_REFERS)
    issue_cycles: int = 1

    def __post_init__(self) -> None:
        _set(self, "clock_ghz", _number("Sequencer", "clock_ghz", self.clock_ghz, positive=True))
        if self.reference is not None:
            _one_of("Sequencer", "reference", self.reference, Reference)
        _set(self, "issue_cycles", _count("Sequencer", "issue_cycles", self.issue_cycles))


@dataclass(frozen=True, eq=False)
class DAC(Part):
    """A digital-to-analog converter at ``rate_ghz`` samples per ns. A
    waveform starts and lasts whole multiples of ``grid_samples`` samples,
    and lasts at least ``min_samples`` (0: no least)."""

    rate_ghz: float
    grid_samples: int = 1
    min_samples: int = 0

    def __post_init__(self) -> None:
        _set(self, "rate_ghz", _number("DAC", "rate_ghz", self.rate_ghz, positive=True))
        _set(self, "grid_samples", _count("DAC", "grid_samples", self.grid_samples))
        _set(self, "min_samples", _count("DAC", "min_samples", self.min_samples, least=0))


@dataclass(frozen=True, eq=False)
class ADC(Part):
    """An analog-to-digital converter at ``rate_ghz`` samples per ns, whose
    samples reach the discriminator ``pipeline_ns`` after they arrive."""

    rate_ghz: float
    pipeline_ns: float = 0.0

    def __post_init__(self) -> None:
        _set(self, "rate_ghz", _number("ADC", "rate_ghz", self.rate_ghz, positive=True))
        _set(self, "pipeline_ns", _number("ADC", "pipeline_ns", self.pipeline_ns))


@dataclass(frozen=True, eq=False)
class Tones(Part):
    """A bank of ``count`` numerically controlled oscillators, the tones the
    outputs or inputs that use it may play. ``tones[k]`` is its tone ``k``,
    an ``IndexError`` past its end."""

    count: int

    def __post_init__(self) -> None:
        _set(self, "count", _count("Tones", "count", self.count))

    def __getitem__(self, k: int) -> Port:
        if isinstance(k, bool) or not isinstance(k, numbers.Integral):
            raise InvalidTypeError(f"a tone is taken by an int index, got {k!r}")
        if not 0 <= k < self.count:
            raise IndexOutOfRangeError(
                f"tones[{k}] is out of range: this bank has {self.count} tones, "
                f"tones[0] to tones[{self.count - 1}]"
            )
        return Port(self, "tone", int(k))

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[Port]:
        return (Port(self, "tone", k) for k in range(self.count))


@dataclass(frozen=True, eq=False)
class Memory(Part):
    """A waveform memory of ``samples`` samples."""

    samples: int

    def __post_init__(self) -> None:
        _set(self, "samples", _count("Memory", "samples", self.samples))


@dataclass(frozen=True, eq=False)
class Discriminator(Part):
    """What turns acquired samples into a measured bit, ``latency_ns`` after
    the last sample reaches it."""

    latency_ns: float

    def __post_init__(self) -> None:
        _set(self, "latency_ns", _number("Discriminator", "latency_ns", self.latency_ns))


@dataclass(frozen=True, eq=False)
class DigitalLink(Part):
    """A connection that carries a measured bit, ``latency_ns`` from end to
    end: a digital I/O cable, a serial link, a backplane."""

    latency_ns: float

    def __post_init__(self) -> None:
        _set(self, "latency_ns", _number("DigitalLink", "latency_ns", self.latency_ns))


@dataclass(frozen=True, eq=False)
class FineDelay(Part):
    """A delay an output adds below its sequencer's timestep: any whole
    number of ``step_ns`` up to ``range_ns`` (both positive, the step at
    most the range). A line's delay goes on the timestep grid in whole
    timesteps and the rest into this, at its nearest step."""

    step_ns: float
    range_ns: float

    def __post_init__(self) -> None:
        _set(self, "step_ns", _number("FineDelay", "step_ns", self.step_ns, positive=True))
        _set(self, "range_ns", _number("FineDelay", "range_ns", self.range_ns, positive=True))
        if self.step_ns > self.range_ns:
            raise InvalidValueError(
                f"FineDelay step_ns ({self.step_ns:g}) must be at most range_ns "
                f"({self.range_ns:g}): it adds whole steps up to its range"
            )


@dataclass(frozen=True, eq=False)
class Output(Part):
    """An analog output: the ``sequencer`` that issues its waveforms, its
    ``dacs`` (one, or two for I and Q), the ``tones`` it modulates with,
    the waveform ``memory`` it reads from, and its ``fine_delay``
    (``None``: none). Outputs given one bank or one memory share it. An
    output drives elements or probes their readout, not both."""

    sequencer: Sequencer
    dacs: tuple[DAC, ...]
    tones: Tones
    memory: Memory
    fine_delay: FineDelay | None = None

    def __post_init__(self) -> None:
        _one_of("Output", "sequencer", self.sequencer, Sequencer)
        dacs = tuple(self.dacs) if isinstance(self.dacs, list | tuple) else (self.dacs,)
        if not dacs:
            raise InvalidValueError("Output.dacs must hold at least one DAC, got none")
        for dac in dacs:
            _one_of("Output", "dacs", dac, DAC)
        if len(dacs) > 2:
            raise InvalidValueError(
                f"Output.dacs must hold one or two DACs for I and Q, got {len(dacs)}"
            )
        if len(dacs) == 2 and dacs[0] is dacs[1]:
            raise InvalidValueError(
                "Output.dacs requires separate DACs for I and Q, each with its own DAC(...) object"
            )
        _set(self, "dacs", dacs)
        _one_of("Output", "tones", self.tones, Tones)
        _one_of("Output", "memory", self.memory, Memory)
        if self.fine_delay is not None:
            _one_of("Output", "fine_delay", self.fine_delay, FineDelay)


@dataclass(frozen=True, eq=False)
class Input(Part):
    """A readout input: the ``sequencer`` that times its acquisitions, its
    ``adc``, the ``discriminator`` that gives the measured bit and the
    ``tones`` it demodulates with."""

    sequencer: Sequencer
    adc: ADC
    discriminator: Discriminator
    tones: Tones

    def __post_init__(self) -> None:
        _one_of("Input", "sequencer", self.sequencer, Sequencer)
        _one_of("Input", "adc", self.adc, ADC)
        _one_of("Input", "discriminator", self.discriminator, Discriminator)
        _one_of("Input", "tones", self.tones, Tones)


@dataclass(frozen=True, eq=False)
class Wire(Part):
    """An edge with properties: the measured bit of ``source`` (an ``Input``
    or its ``Discriminator``) reaches ``target`` (a ``Sequencer``, or an
    ``Output`` for its sequencer) over ``via`` (``None``: at once). A wire
    refers to its ends: copying a component that holds one keeps the ends
    it refers to, and copies those the component owns."""

    source: Input | Discriminator = field(metadata=_REFERS)
    target: Sequencer | Output = field(metadata=_REFERS)
    via: DigitalLink | None = None

    def __post_init__(self) -> None:
        _one_of("Wire", "source", self.source, (Input, Discriminator))
        _one_of("Wire", "target", self.target, (Sequencer, Output))
        if self.via is not None:
            _one_of("Wire", "via", self.via, DigitalLink)


# ---- stages of a line --------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Stage(Part):
    """One stage of a line, whatever it is made of: what a schedule needs of
    it is its delay ``delay_ns``, its gain ``gain_db`` (negative for a
    loss) and the band it passes, ``band_hz`` as ``(low, high)`` (``None``:
    any)."""

    delay_ns: float = 0.0
    gain_db: float = 0.0
    band_hz: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        kind = type(self).__name__
        _set(self, "delay_ns", _number(kind, "delay_ns", self.delay_ns))
        gain = self.gain_db
        if isinstance(gain, bool) or not isinstance(gain, numbers.Real):
            raise InvalidTypeError(f"{kind}.gain_db must be a number, got {gain!r}")
        if not math.isfinite(gain):
            raise InvalidValueError(f"{kind}.gain_db must be finite, got {gain!r}")
        _set(self, "gain_db", float(gain))
        if self.band_hz is not None:
            band: Any = self.band_hz
            if hasattr(band, "tolist"):  # a NumPy array
                band = band.tolist()
            if (
                not isinstance(band, tuple | list)
                or len(band) != 2
                or any(isinstance(f, bool) or not isinstance(f, numbers.Real) for f in band)
            ):
                raise InvalidTypeError(
                    f"{kind}.band_hz must be (low, high), two numbers of Hz, got {band!r}"
                )
            low, high = band
            if not (math.isfinite(low) and math.isfinite(high) and 0 <= low < high):
                raise InvalidValueError(
                    f"{kind}.band_hz must be (low, high), finite, with 0 <= low < high, "
                    f"got {band!r}"
                )
            _set(self, "band_hz", (float(low), float(high)))


@dataclass(frozen=True, eq=False, repr=False)
class Cable(Stage):
    """A cable: ``delay_ns`` long, losing ``loss_db``; ``band_hz`` as a
    ``Stage``'s. ``dataclasses.replace`` takes its own fields."""

    gain_db: float = field(init=False, default=0.0)
    loss_db: float = 0.0
    band_hz: tuple[float, float] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        _set(self, "loss_db", _number("Cable", "loss_db", self.loss_db))
        _set(self, "gain_db", -self.loss_db)
        super().__post_init__()

    def __repr__(self) -> str:
        band = "" if self.band_hz is None else f", band_hz={self.band_hz}"
        return f"Cable(delay_ns={self.delay_ns}, loss_db={self.loss_db}{band})"


@dataclass(frozen=True, eq=False, repr=False)
class Attenuator(Stage):
    """An attenuator of ``db`` dB, with no delay; ``band_hz`` as a
    ``Stage``'s."""

    delay_ns: float = field(init=False, default=0.0)
    gain_db: float = field(init=False, default=0.0)
    db: float = 0.0
    band_hz: tuple[float, float] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        _set(self, "db", _number("Attenuator", "db", self.db))
        _set(self, "gain_db", -self.db)
        super().__post_init__()

    def __repr__(self) -> str:
        band = "" if self.band_hz is None else f", band_hz={self.band_hz}"
        return f"Attenuator(db={self.db}{band})"


@dataclass(frozen=True, eq=False, repr=False)
class Amplifier(Stage):
    """An amplifier of ``gain_db`` dB, ``delay_ns`` from input to output;
    ``band_hz`` as a ``Stage``'s."""

    delay_ns: float = field(default=0.0, kw_only=True)
    gain_db: float = 0.0
    band_hz: tuple[float, float] | None = field(default=None, kw_only=True)

    def __repr__(self) -> str:
        band = "" if self.band_hz is None else f", band_hz={self.band_hz}"
        return f"Amplifier(gain_db={self.gain_db}, delay_ns={self.delay_ns}{band})"


# ---- the quantum side ----------------------------------------------------------


@dataclass(frozen=True)
class QuantumElement:
    """An element of the quantum chip as the control hardware reaches it,
    by its ``index`` (``PhysicalQudit.index``): its ports ``drive`` and
    ``readout`` are where lines end and start. Elements compare by index."""

    index: int

    def __post_init__(self) -> None:
        index = _count("QuantumElement", "index", self.index, least=0)
        object.__setattr__(self, "index", index)

    def __repr__(self) -> str:
        return f"QuantumElement({self.index})"

    @property
    def drive(self) -> Port:
        """The port a drive line ends on."""
        return Port(self, "drive")

    @property
    def readout(self) -> Port:
        """The port a readout probe goes into and its return comes out of."""
        return Port(self, "readout")


class Line:
    """A run of stages between control hardware and an element's port, one
    of three kinds, by its ends:

    * ``"drive"``: from an ``Output`` to an element's drive port,
      ``Line(core.out, Attenuator(20), Cable(14.2),
      QuantumElement(0).drive)``;
    * ``"probe"``: from an ``Output`` to an element's readout port, the
      outgoing half of a readout, ``Line(qa.probe, Cable(12.0),
      QuantumElement(0).readout)``;
    * ``"return"``: from an element's readout port to an ``Input``, the
      half that comes back, ``Line(QuantumElement(0).readout, Cable(16.0),
      Amplifier(40, delay_ns=2.5), qa.read)``.

    The sum of its stages' delays is its ``delay_ns``, the time a signal
    takes along it. The control system compensates it: the ``delay_ns`` of
    the ``DriveLine`` or ``ReadoutLine`` a drive or probe line becomes is
    the delay the controller adds, the longest drive or probe line's
    minus its own, so that every line reaches its element at once. A probe
    and its return together are the readout's round trip, the
    ``return_delay_ns`` of its ``ReadoutLine``."""

    __slots__ = ("source", "stages", "target")
    source: Output | Port
    stages: tuple[Stage, ...]
    target: Port | Input

    def __init__(self, source: Output | Port, *rest: Stage | Port | Input) -> None:
        if not rest:
            raise InvalidValueError("a Line runs from a source to a target; it was given one end")
        *stages, target = rest
        for k, stage in enumerate(stages):
            if not isinstance(stage, Stage):
                raise InvalidTypeError(
                    f"stage {k} of a Line must be a Stage (a Cable, an Attenuator, an "
                    f"Amplifier, ...), got {short(stage)}"
                )
        out = isinstance(source, Output) and isinstance(target, Port)
        back = isinstance(source, Port) and isinstance(target, Input)
        if not (out or back):
            raise InvalidTypeError(
                "a Line runs from an Output to an element's port (QuantumElement(k).drive or "
                ".readout), or from an element's readout port to an Input; got "
                f"{short(source)} to {short(target)}"
            )
        port = target if out else source
        assert isinstance(port, Port)
        if not isinstance(port.part, QuantumElement):
            raise InvalidTypeError(f"a Line ends on an element's port, got {short(port)}")
        if port.name not in ("drive", "readout") or (back and port.name != "readout"):
            raise InvalidValueError(
                "a Line from an Output ends on an element's drive or readout port, and one "
                f"into an Input starts from its readout port; got {short(source)} to "
                f"{short(target)}"
            )
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "stages", tuple(stages))
        object.__setattr__(self, "target", target)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"a Line is read-only; make another to change {name!r}")

    @property
    def kind(self) -> str:
        """``"drive"``, ``"probe"`` or ``"return"``, by its ends."""
        if isinstance(self.target, Input):
            return "return"
        assert isinstance(self.target, Port)
        return "drive" if self.target.name == "drive" else "probe"

    @property
    def element(self) -> int:
        """The index of the element it reaches."""
        port = self.target if isinstance(self.target, Port) else self.source
        assert isinstance(port, Port) and isinstance(port.part, QuantumElement)
        return port.part.index

    @property
    def hardware(self) -> Output | Input:
        """The ``Output`` it starts from or the ``Input`` it ends on."""
        end = self.source if isinstance(self.source, Output) else self.target
        assert isinstance(end, Output | Input)
        return end

    @property
    def delay_ns(self) -> float:
        """The sum of its stages' delays, in ns (summed exactly, so the
        order of the stages does not change it)."""
        return math.fsum(s.delay_ns for s in self.stages)

    @property
    def gain_db(self) -> float:
        """The sum of its stages' gains, in dB."""
        return math.fsum(s.gain_db for s in self.stages)

    def __repr__(self) -> str:
        return "Line(" + ", ".join(repr(x) for x in (self.source, *self.stages, self.target)) + ")"


# ---- components ------------------------------------------------------------------


def _holds_parts(value: Any) -> bool:
    if isinstance(value, Part):
        return True
    return (
        isinstance(value, list | tuple) and bool(value) and all(isinstance(v, Part) for v in value)
    )


def declared_parts(cls: type) -> dict[str, Any]:
    """The parts a component class declares, by name, its bases' first."""
    out: dict[str, Any] = {}
    for klass in reversed(cls.__mro__):
        for name, value in vars(klass).items():
            if not name.startswith("_") and _holds_parts(value):
                out[name] = value
    return out


def _items(value: Any) -> tuple[Any, ...]:
    return tuple(value) if isinstance(value, list | tuple) else (value,)


def children(part: Any) -> Iterator[tuple[str, Any, bool]]:
    """(name, value, owned) of each field of *part* that holds parts: a
    component's declared parts, a leaf's part fields."""
    if isinstance(part, Component):
        for name in declared_parts(type(part)):
            yield name, getattr(part, name), True
    elif is_dataclass(part):
        for f in fields(part):
            value = getattr(part, f.name)
            if _holds_parts(value):
                yield f.name, value, f.metadata.get("owned", True)


def _owned(roots: Sequence[Any]) -> set[int]:
    """The ids of *roots* and of every part they own, through owned fields."""
    owned: set[int] = set()
    todo = [p for root in roots for p in _items(root) if isinstance(p, Part)]
    while todo:
        part = todo.pop()
        if id(part) in owned:
            continue
        owned.add(id(part))
        for _, value, own in children(part):
            if own:
                todo.extend(p for p in _items(value) if isinstance(p, Part))
    return owned


def _reachable(roots: Sequence[Any]) -> Iterator[Any]:
    seen: set[int] = set()
    todo = [p for root in roots for p in _items(root) if isinstance(p, Part)]
    while todo:
        part = todo.pop()
        if id(part) in seen:
            continue
        seen.add(id(part))
        yield part
        for _, value, _own in children(part):
            todo.extend(p for p in _items(value) if isinstance(p, Part))


# Where a part sits, from the roots: ("cores", 0, "sequencer").
Address = tuple[str | int, ...]


def address_text(address: Address) -> str:
    """``cores[0].sequencer`` for ``("cores", 0, "sequencer")``."""
    text = ""
    for key in address:
        if isinstance(key, int):
            text += f"[{key}]"
        elif key:
            text += f".{key}" if text else key
    return text


def _homes(values: dict[str, Any]) -> dict[int, tuple[Address, Any]]:
    """The address of each part and list of parts that *values* own, where
    it is reached first through owned fields, by id."""
    homes: dict[int, tuple[Address, Any]] = {}

    def visit(address: Address, value: Any) -> None:
        if id(value) in homes:
            return
        if isinstance(value, list | tuple):
            homes[id(value)] = (address, value)
            for k, item in enumerate(value):
                visit((*address, k), item)
        elif isinstance(value, Part):
            homes[id(value)] = (address, value)
            for key, child, own in children(value):
                if own:
                    visit((*address, key), child)

    for name, value in values.items():
        visit((name,), value)
    return homes


def _at(value: Any, address: Address) -> Any:
    """What sits at *address* inside *value*, or ``None``."""
    for key in address:
        if isinstance(key, int):
            if not isinstance(value, list | tuple) or not 0 <= key < len(value):
                return None
            value = value[key]
        elif isinstance(value, Component):
            if key not in declared_parts(type(value)):
                return None
            value = getattr(value, key)
        elif is_dataclass(value) and key in {f.name for f in fields(value)}:
            value = getattr(value, key)
        else:
            return None
    return value


def _follow_swaps(
    values: dict[str, Any], swaps: dict[int, Any], memo: dict[int, Any], where: str
) -> None:
    """Puts in *memo*, for each part inside a swapped one, the part at the
    same address inside its swap, so that a part beside the swapped one
    that uses a part inside it (a wire from ``qa.read``) uses the new one.
    A part beside it that uses a part the swap has no counterpart for is an
    ``InvalidValueError``."""
    homes = _homes(values)
    swapped = {homes[i][0]: swaps[i] for i in swaps if i in homes}
    missing: dict[int, tuple[Address, Address]] = {}
    dropped: set[int] = set(swaps)
    for key, (address, part) in homes.items():
        if key in swaps:
            continue
        # The swap it sits inside, if any: the one at a prefix of its address.
        at = next((address[:n] for n in range(1, len(address)) if address[:n] in swapped), None)
        if at is None:
            continue
        dropped.add(key)
        if not isinstance(part, Part):
            continue
        counterpart = _at(swapped[at], address[len(at) :])
        if isinstance(counterpart, type(part)):
            memo[key] = counterpart
        else:
            missing[key] = (address, at)
    if not missing:
        return
    for user in _reachable(list(values.values())):
        if id(user) in dropped:
            continue
        for field_name, value, _own in children(user):
            for item in _items(value):
                if id(item) in missing:
                    address, at = missing[id(item)]
                    found = homes.get(id(user))
                    user_text = address_text((*found[0], field_name)) if found else short(user)
                    raise InvalidValueError(
                        f"{where}: {user_text} uses {address_text(address)}, which the swap of "
                        f"{address_text(at) or 'the part'} takes away: the new part has no "
                        f"{type(item).__name__} at {address_text(('', *address[len(at) :]))}; "
                        "swap that use too, or keep the part it uses"
                    )


def _copy(
    values: dict[str, Any],
    swaps: dict[int, Any],
    where: str = "",
    kept: Mapping[int, Any] | None = None,
) -> dict[str, Any]:
    """Copies of *values*: of every part they own, keeping the sharing among
    them; a part they only refer to stays the same object, and a part whose
    id *swaps* names is replaced by its value there (not copied), as is
    each part inside it that a part beside it uses, by the part at the same
    address in the swap. A part whose id *kept* names stays that part."""
    roots = list(values.values())
    owned = _owned(roots)
    memo: dict[int, Any] = dict(kept or {})
    for part in _reachable(roots):
        if id(part) not in owned:
            memo[id(part)] = part
    if swaps:
        placed = {key: _placed(new, owned, memo) for key, new in swaps.items()}
        memo.update(placed)
        _follow_swaps(values, placed, memo, where)
    return copy.deepcopy(values, memo)


def _fresh(new: Any, kept: dict[int, Any]) -> Any:
    """A copy of *new* of its own: of the parts it owns, keeping their
    sharing; the parts in *kept* (by id) and those it only refers to stay
    the same objects."""
    memo = dict(kept)
    its_own = _owned(_items(new))
    for part in _reachable(_items(new)):
        if id(part) not in its_own:
            memo.setdefault(id(part), part)
    for key in kept:
        its_own.discard(key)
    return copy.deepcopy(new, memo)


def _placed(new: Any, owned: set[int], memo: dict[int, Any]) -> Any:
    """What a swap puts in place of a part: *new* as given, unless it uses
    a part of the template being copied (*owned*: ``AWGCore.sequencer`` in
    ``AWGCore(out=Output(AWGCore.sequencer, ...))``), when it is copied with
    the copy, through *memo*, so that it uses the copy's part; a list is
    a list of its own."""
    reached = list(_reachable(_items(new)))
    if any(id(part) in owned for part in reached):
        its_own = _owned(_items(new))
        for part in reached:
            if id(part) not in owned and id(part) not in its_own:
                memo.setdefault(id(part), part)
        return copy.deepcopy(new, memo)
    return list(new) if isinstance(new, list) else new


def _fixed(value: Any) -> Any:
    """A list of parts as a tuple, so that a component's parts stay as
    they were made: ``hd.cores.append(...)`` is an ``AttributeError``."""
    return tuple(value) if isinstance(value, list) else value


class Component(Part):
    """A part made of parts: a class whose class attributes are parts (or
    lists of parts), declared once::

        class AWGCore(pulse.electronics.Component):
            sequencer = Sequencer(0.3, reference=lab_clock)
            tones = Tones(4)
            memory = Memory(64_000_000)
            i = DAC(2.4, grid_samples=16, min_samples=32)
            q = DAC(2.4, grid_samples=16, min_samples=32)
            out = Output(sequencer, (i, q), tones, memory)

    ``AWGCore()`` is a new core: a copy of the parts its class declares and
    of the parts those own, sharing among them what the class shares
    (``out`` uses the copy's ``tones``); a part they only refer to, as the
    sequencer refers to ``lab_clock``, stays the same object.
    ``AWGCore(tones=Tones(16))`` swaps the declared part ``tones`` for the
    given one, which every part that used it then uses (``out.tones`` is the
    new bank). A swap must be of the declared part's type. A swap built
    from the class's parts, ``AWGCore(out=Output(AWGCore.sequencer, ...))``,
    is copied with each instance and uses the instance's parts; one that
    uses none of them is used as given, and a list given is copied into a
    tuple of the instance's own; a list the class declares is a tuple on
    each instance. A component is read-only:
    ``pulse.electronics.replace`` makes a changed copy."""

    def __init__(self, **swaps: Part | Sequence[Part]) -> None:
        declared = declared_parts(type(self))
        replaced: dict[int, Any] = {}
        for name, new in swaps.items():
            if name not in declared:
                known = ", ".join(declared) or "none"
                raise InvalidValueError(
                    f"{type(self).__name__} has no part {name!r}; its parts are {known}"
                )
            _check_swap(f"{type(self).__name__}.{name}", declared[name], new)
            replaced[id(declared[name])] = new
        where = f"{type(self).__name__}({', '.join(f'{n}=...' for n in swaps)})"
        for name, value in _copy(declared, replaced, where).items():
            object.__setattr__(self, name, _fixed(value))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(
            f"{type(self).__name__} is read-only; swap {name!r} with "
            f"{type(self).__name__}({name}=...) or pulse.electronics.replace"
        )

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is read-only")

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


def _check_swap(where: str, old: Any, new: Any) -> None:
    if isinstance(old, list | tuple):
        # A list of parts may be swapped for a list of any length of the
        # same kinds of part: four cores for eight.
        kinds = tuple({type(part) for part in old})
        names = " or ".join(sorted(k.__name__ for k in kinds))
        if not isinstance(new, list | tuple) or not new:
            raise InvalidTypeError(f"{where} is a list of {names}; got {short(new)}")
        for k, part in enumerate(new):
            if not isinstance(part, kinds):
                raise InvalidTypeError(
                    f"{where} is a list of {names}; item {k} of the swap is {short(part)}"
                )
        return
    if not isinstance(new, type(old)):
        raise InvalidTypeError(
            f"{where} is a {type(old).__name__}; a swap must be one too, got {short(new)}"
        )


def replace[T](obj: T, select: Callable[[T], Any], new: Any) -> T:
    """A copy of *obj* with the part *select* picks out of it replaced by
    *new*; everything that used the old part uses the new one. *obj* is a
    component or a part, and *select* a function of it::

        big = pulse.electronics.replace(hd, lambda h: h.cores[2].tones, Tones(16))

    The copy of a component is made as ``Cls()`` makes one: the parts *obj*
    owns are copied, keeping their sharing, and the parts it only refers to
    stay the same objects. The copy of a leaf part (an ``Output``) is new
    only along the way to the replaced part; the parts beside it (its
    sequencer, DACs and memory) stay the same objects, those of the
    component it sits in. *new* is copied, so that two calls given one part
    do not share it, and the parts it only refers to stay the same objects;
    where it uses parts of *obj* (``Output(hd.sequencer, ...)``) its copy
    uses the copy's parts. A selector that returns a
    list or tuple replaces each part in it: given one *new* part, each gets
    its own copy of it, and given a list of as many, the part at the same
    place (the same object twice to share it). A selected part must be one
    *obj* owns, of *new*'s type. A part beside a replaced one that uses a
    part inside it uses the part at the same place in *new*; one that uses
    a part *new* has no counterpart for is an ``InvalidValueError``."""
    if not callable(select):
        raise InvalidTypeError(
            f"replace expects a function of the object, such as lambda c: c.tones, got {select!r}"
        )
    picked = select(obj)
    several = isinstance(picked, list | tuple)
    spots = list(picked) if several else [picked]
    if isinstance(new, list):
        if len(new) != len(spots):
            raise InvalidValueError(
                f"the selector picked {len(spots)} parts and {len(new)} replacements were given; "
                "replace swaps the parts it picks one for one: a list of another length is "
                "swapped where it is declared, Cls(name=[...]), as in replace(obj, lambda o: "
                "o.inner, Inner(name=[...]))"
            )
    # Each spot its own copy of *new*, so that two calls given one part do
    # not share it; a part of *obj* it uses stays that part (then the
    # copy's, as _placed makes it), as does a part it only refers to.
    kept = {id(part): part for part in _reachable([obj])}
    if isinstance(new, list):
        news = list(_fresh(list(new), kept))
    else:
        news = [_fresh(new, kept) for _ in spots]
    owned = _owned([obj])
    homes = _homes(
        {name: getattr(obj, name) for name in declared_parts(type(obj))}
        if isinstance(obj, Component)
        else {"": obj}
    )
    swaps: dict[int, Any] = {}
    for old, part in zip(spots, news, strict=True):
        if not isinstance(old, Part) or id(old) not in owned:
            raise InvalidValueError(
                f"the selector picked {short(old)}, which is not a part {type(obj).__name__} owns"
            )
        if id(old) in swaps:
            raise InvalidValueError(
                f"the selector picked {address_text(homes[id(old)][0]) or short(old)} twice; "
                "pick each part once"
            )
        address, _ = homes.get(id(old), ((), None))
        _check_swap(address_text(address) or type(old).__name__, old, part)
        swaps[id(old)] = part
    addresses = {homes[key][0] for key in swaps if key in homes}
    for address in addresses:
        outer = next(
            (address[:n] for n in range(1, len(address)) if address[:n] in addresses), None
        )
        if outer is not None:
            raise InvalidValueError(
                f"the selector picked {address_text(outer) or type(obj).__name__} and "
                f"{address_text(address)}, a part inside it; replace the one, or the other "
                "inside the part given for the one"
            )
    if id(obj) in swaps:
        return swaps[id(obj)]  # type: ignore[no-any-return]
    if isinstance(obj, Component):
        values = {name: getattr(obj, name) for name in declared_parts(type(obj))}
        made = object.__new__(type(obj))
        for name, value in _copy(values, swaps, "replace").items():
            object.__setattr__(made, name, _fixed(value))
        return made
    # A leaf is copied only along the way to what is replaced: the parts
    # beside it (an output's sequencer, DACs and memory) are its
    # component's, and stay the same objects.
    way = {address[:n] for address in addresses for n in range(len(address))}
    beside = {
        key: part
        for key, (address, part) in homes.items()
        if isinstance(part, Part) and key not in swaps and address not in way
    }
    copied = _copy({"": obj}, swaps, "replace", beside)[""]
    return copied  # type: ignore[no-any-return]


def walk(parts: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    """(name, part) of every part *parts* own, each once, by the first name
    it is reached under through owned fields: ``hd.cores[0].tones``."""
    seen: set[int] = set()

    def visit(name: str, part: Any) -> Iterator[tuple[str, Any]]:
        if id(part) in seen:
            return
        seen.add(id(part))
        yield name, part
        for key, value, own in children(part):
            if not own:
                # A part it only refers to (a wire's ends, a reference
                # clock) is named where it is owned, or not at all.
                continue
            if isinstance(value, list | tuple):
                for k, item in enumerate(value):
                    yield from visit(f"{name}.{key}[{k}]", item)
            else:
                yield from visit(f"{name}.{key}", value)

    for name, value in parts.items():
        if isinstance(value, list | tuple):
            for k, item in enumerate(value):
                yield from visit(f"{name}[{k}]", item)
        else:
            yield from visit(name, value)
