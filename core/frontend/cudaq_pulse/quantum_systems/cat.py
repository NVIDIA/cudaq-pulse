# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cat-qubit target: cats stabilized by a two-photon exchange.

Loaded on first use (``from cudaq_pulse.quantum_systems.cat import ...``, or
the name ``"cat_chain:N"``), so a program that uses no cats pays nothing for
it.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .._errors import InvalidTypeError, InvalidValueError
from ..runtime._trajectories import _TrajectoryOscillatorModel
from .base import Coupling

if TYPE_CHECKING:
    from .._device import QuantumSystem
    from ..kernel._kernel import Kernel
    from .base import _Description

__all__ = ["CatModel", "cat_chain", "pump_fill", "two_photon_exchange"]

# How a model with a buffer kept and one with the buffer left out say so.
_BUFFERS = ("modeled", "eliminated")


def two_photon_exchange(a: Any, b: Any) -> Any:
    """``a^2 b^dagger``: two storage photons become one buffer photon, the
    operator of the coupling between a cat's storage *a* and its buffer *b*
    under ``CatModel`` (the simulator adds the Hermitian conjugate)."""
    return a @ a @ b.conj().T


class CatModel(_TrajectoryOscillatorModel):
    """Cat qubits: each a storage, a linear mode that holds the cat, and a
    buffer, a lossy linear mode, joined by the two-photon exchange
    ``g2 (a^2 b^dagger + a^dagger^2 b)``.

    ``cats`` maps each storage's qudit index to its buffer's. A coupling of
    the system between a storage and its buffer, given in that order and
    without ``operator=``, is that exchange, with ``strength_hz`` g2 / 2 pi
    and its ``control`` the pump on its coupling line; every other coupling
    is the exchange ``OscillatorModel`` gives. Driving the buffer at eps_d
    while the pump gives g2 stabilizes the storage at ``|alpha|^2 = eps_d /
    g2`` photons, at the two-photon loss ``kappa_2 = 4 g2^2 / kappa_b``.

    ``photons`` is ``|alpha|^2``, the cat size the code states of each
    storage are built at: one number for every cat, or a dict by storage.
    ``result.code_state(storage)`` gives the state in ``|+alpha>`` (code
    state 0) and ``|-alpha>`` (1), alpha real and positive; every other
    qudit's code states are its levels 0 and 1.

    ``levels`` sets qudits' levels as ``OscillatorModel`` does; the storage's
    anharmonicity is its self-Kerr. With the buffer modeled (the default,
    ``buffer="modeled"``), a register of at most ``dense_up_to`` levels in
    all is simulated as a density matrix, a larger one by quantum
    trajectories, one per shot, each mean with its stated error.

    ``buffer="eliminated"`` leaves each buffer out of the simulation, for
    a buffer that loses its photons much faster than the pump moves them:
    each storage then loses photon pairs through ``sqrt(2 Gamma / (Gamma^2 +
    w^2)) F_w``, with ``F_w`` the pump's ``g2 a^2`` and the drive's ``eps_d``
    turning at ``w`` against the buffer and Gamma the buffer's coherence
    decay rate, read from the same program (``2 (g2 a^2 + eps_d) /
    sqrt(kappa_b)`` on resonance). A pump that reaches ``4 g2^2 / kappa_b^2
    > 0.25`` is refused. The storages and the other qudits are simulated as
    a density matrix on the CPU, up to ``dense_up_to`` levels without the
    buffers (larger registers are refused), without measurements or shots.

    Example::

        CatModel(cats={0: 1}, photons=4.0, levels={0: 20, 1: 4})
    """

    __slots__ = ("_cats", "_photons", "_buffer")
    _cats: Mapping[int, int]
    _photons: Mapping[int, float]
    _buffer: str

    def __init__(
        self,
        cats: Mapping[int, int],
        photons: float | Mapping[int, float],
        levels: dict[int, int] | None = None,
        dense_up_to: int = 512,
        buffer: str = "modeled",
    ) -> None:
        super().__init__(levels, dense_up_to)
        set_ = object.__setattr__
        set_(self, "_cats", MappingProxyType(_cats(cats)))
        set_(self, "_photons", MappingProxyType(_photons(photons, self._cats)))
        if buffer not in _BUFFERS:
            raise InvalidValueError(
                'buffer is "modeled" (the buffer a qudit) or "eliminated" (left out), '
                f"got {buffer!r}"
            )
        set_(self, "_buffer", buffer)

    @property
    def cats(self) -> Mapping[int, int]:
        """Each storage's qudit index, mapped to its buffer's."""
        return self._cats

    @property
    def photons(self) -> float | Mapping[int, float]:
        """``|alpha|^2`` of the code states: one number when every cat has
        the same, else a read-only dict by storage."""
        values = set(self._photons.values())
        if len(values) == 1:
            return next(iter(values))
        return self._photons

    @property
    def dense_up_to(self) -> int:
        """The largest register, in levels in all, simulated as a density
        matrix. With the buffer modeled a larger one is simulated by
        trajectories; with ``buffer="eliminated"`` it is refused."""
        return self._dense_up_to

    @property
    def buffer(self) -> str:
        """``"modeled"`` or ``"eliminated"``."""
        return self._buffer

    def alpha(self, storage: int) -> float:
        """alpha of the code states of *storage*: ``sqrt(photons)``."""
        if storage not in self._cats:
            raise InvalidValueError(
                f"qudit {storage} is not a storage of this CatModel; its storages are "
                f"{sorted(self._cats)}"
            )
        return math.sqrt(self._photons[storage])

    def code_states(self, qudit: int, levels: int) -> Any:
        """The two code states of *qudit* at *levels* levels: ``|+alpha>``
        and ``|-alpha>`` of a storage, levels 0 and 1 of any other qudit."""
        import numpy as np

        if qudit not in self._cats:
            if qudit in self._cats.values():
                raise InvalidValueError(
                    f"qudit {qudit} is a buffer; the qubit of its cat is in the storage "
                    f"{next(s for s, b in self._cats.items() if b == qudit)}"
                )
            return np.eye(2, levels, dtype=np.complex128)
        alpha = self.alpha(qudit)
        n = np.arange(levels)
        log_factorial = np.cumsum(np.log(np.maximum(n, 1)))
        magnitude = np.exp(-(alpha**2) / 2 + n * math.log(alpha) - log_factorial / 2)
        return np.stack([magnitude, magnitude * (-1.0) ** n]).astype(np.complex128)

    def _couples(
        self, couplings: Sequence[Any], qudits: Mapping[int, Any]
    ) -> tuple[tuple[Any, ...], tuple[int, ...]]:
        """*couplings* with each one between a storage and its buffer, given
        no operator, made the two-photon exchange; the others as given. Each
        storage and buffer must be a qudit of the system, and each cat must
        have its storage-buffer coupling: a ``QuantumSystemDefinitionError``
        names every one that is not."""
        from .._errors import Problem, QuantumSystemDefinitionError

        problems = []
        for storage, buffer in self._cats.items():
            for role, qudit in (("storage", storage), ("buffer", buffer)):
                if qudit not in qudits:
                    problems.append(
                        Problem(
                            f"names the {role} {qudit}, which is not a qudit of the system",
                            path="model.cats",
                            value=dict(self._cats),
                            fix="give the qudit indices of each cat's storage and buffer",
                        )
                    )
        found = []
        made = []
        joined: set[int] = set()
        for i, coupling in enumerate(couplings):
            if isinstance(coupling, Coupling) and len(coupling.qudits) == 2:
                a, b = coupling.qudits
                if self._cats.get(b) == a:
                    joined.add(b)
                    problems.append(
                        Problem(
                            f"names the buffer {a} first; a cat's coupling names its storage first",
                            path=f"couplings[{i}].qudits",
                            value=[a, b],
                            fix=f"Coupling(({b}, {a}), ...)",
                        )
                    )
                elif self._cats.get(a) == b:
                    joined.add(a)
                    if coupling.operator is None:
                        coupling = _exchanged(coupling)
                        made.append(i)
            found.append(coupling)
        for storage, buffer in self._cats.items():
            if storage not in joined and storage in qudits and buffer in qudits:
                problems.append(
                    Problem(
                        f"names the cat of storage {storage} and buffer {buffer}, which no "
                        "coupling of the system joins",
                        path="model.cats",
                        fix=f"give the cat its exchange: Coupling(({storage}, {buffer}), 0.0, "
                        "control=...)",
                    )
                )
        if problems:
            raise QuantumSystemDefinitionError(
                f"{len(problems)} problem{'s' if len(problems) > 1 else ''} with the cats of the "
                "CatModel",
                problems=problems,
            )
        return tuple(found), tuple(made)

    def _uncouples(self, couplings: Sequence[Any], made: Sequence[int]) -> tuple[Any, ...]:
        """*couplings* as given before ``_couples`` made those at the
        indices *made* the two-photon exchange, for another model to decide
        their operator; an operator the user gave stays."""
        return tuple(_plain(c) if i in made else c for i, c in enumerate(couplings))

    def _made_operator(self, coupling: Any) -> bool:
        """Whether this model made *coupling*'s operator (a storage-buffer
        pair given no operator): a system file writes it as given."""
        return (
            coupling.operator is two_photon_exchange
            and self._cats.get(coupling.qudits[0]) == coupling.qudits[1]
        )

    def _file_data(self) -> dict[str, Any]:
        """The keywords a system file holds of the model, beside its kind."""
        photons = self.photons
        data: dict[str, Any] = {
            "cats": {str(s): b for s, b in self._cats.items()},
            "photons": photons
            if photons.__class__ is float
            else {str(s): n for s, n in self._photons.items()},
        }
        if self._levels:
            data["levels"] = {str(q): n for q, n in self._levels.items()}
        data["dense_up_to"] = self._dense_up_to
        data["buffer"] = self._buffer
        return data

    @classmethod
    def _from_file(cls, reader: Any, entry: Mapping[str, Any], path: str) -> Any:
        """The model a system file's *entry* gives, its problems noted on
        *reader*: ``cats`` and ``photons`` by storage, keys written as
        ``as_dict`` writes them ("0", never " 0" or "00")."""

        def by_qudit(key: str, value: Any) -> Any:
            if not isinstance(value, Mapping):
                return value
            if not all(
                isinstance(q, str) and q.isascii() and q.isdigit() and q == str(int(q))
                for q in value
            ):
                reader.problem(f"{path}.{key}", "keys must be qudit indices", value)
                return None
            return {int(q): v for q, v in value.items()}

        missing = False
        for key, fix in (
            ("cats", 'give each storage\'s buffer by qudit index, as {"0": 1}'),
            ("photons", "give |alpha|^2 of the code states, as 4.0"),
        ):
            if key not in entry:
                reader.problem(f"{path}.{key}", "is missing", fix=fix)
                missing = True
        if missing:
            return None
        given = {
            key: by_qudit(key, entry[key]) for key in ("cats", "photons", "levels") if key in entry
        }
        if any(value is None for key, value in given.items() if entry.get(key) is not None):
            return None
        given.update({key: entry[key] for key in ("dense_up_to", "buffer") if key in entry})
        return reader.build(path, cls, **given)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_cats", "_photons", "_buffer"):
            raise AttributeError(f"{type(self).__name__} is read-only")
        super().__setattr__(name, value)

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (
            dict(self._cats),
            dict(self._photons),
            dict(self._levels) or None,
            self._dense_up_to,
            self._buffer,
        )

    def __eq__(self, other: object) -> bool:
        return (
            super().__eq__(other)
            and other._cats == self._cats  # type: ignore[attr-defined]
            and other._photons == self._photons  # type: ignore[attr-defined]
            and other._buffer == self._buffer  # type: ignore[attr-defined]
        )

    def __hash__(self) -> int:
        return hash(
            (
                super().__hash__(),
                tuple(self._cats.items()),
                tuple(self._photons.items()),
                self._buffer,
            )
        )

    def __repr__(self) -> str:
        parts = [f"cats={dict(self._cats)!r}", f"photons={self.photons!r}"]
        if self._levels:
            parts.append(f"levels={dict(self._levels)!r}")
        parts.append(f"dense_up_to={self._dense_up_to}")
        if self._buffer != "modeled":
            parts.append(f"buffer={self._buffer!r}")
        return f"{type(self).__name__}({', '.join(parts)})"

    def _simulate(self, compiled: Any, target: Any, **options: Any) -> Any:
        if self._buffer == "eliminated":
            from ._cat_eliminated import simulate_eliminated

            return simulate_eliminated(compiled, target, **options)
        found = _TrajectoryOscillatorModel._simulate(self, compiled, target, **options)
        # Kept on the result, for code_state's code states.
        vars(found)["_model"] = self
        return found


def _cats(given: Any) -> dict[int, int]:
    if not isinstance(given, Mapping):
        raise InvalidTypeError(
            "cats maps each storage's qudit index to its buffer's, as CatModel(cats={0: 1}, ...); "
            f"got {type(given).__name__}"
        )
    if not given:
        raise InvalidValueError("cats names no cat; give each storage and its buffer, as {0: 1}")
    seen: set[int] = set()
    for storage, buffer in given.items():
        for qudit in (storage, buffer):
            if qudit.__class__ is not int or qudit < 0:
                raise InvalidValueError(f"cats holds qudit indices (ints from 0), got {qudit!r}")
            if qudit in seen:
                raise InvalidValueError(f"cats names qudit {qudit} twice; a qudit is in one cat")
            seen.add(qudit)
    return dict(sorted(given.items()))


def _photons(given: Any, cats: Mapping[int, int]) -> dict[int, float]:
    if isinstance(given, Mapping):
        if set(given) != set(cats):
            raise InvalidValueError(
                f"photons by storage names the storages {sorted(given)}; the cats are "
                f"{sorted(cats)}"
            )
        return {s: _size(given[s], f"photons[{s}]") for s in sorted(given)}
    size = _size(given, "photons")
    return dict.fromkeys(cats, size)


def _size(value: Any, where: str) -> float:
    if value.__class__ is bool or not isinstance(value, numbers.Real):
        raise InvalidTypeError(
            f"{where} is |alpha|^2, a number of photons, as photons=4.0; got {value!r}"
        )
    size = float(value)
    if not (math.isfinite(size) and size > 0):
        raise InvalidValueError(
            f"{where} must be a positive finite number of photons, got {value!r}"
        )
    return size


def _plain(coupling: Any) -> Any:
    """*coupling* without its operator, with its calibrations and control."""
    from .base import _NO_CALIBRATIONS

    # The operator's identity rides on its calibrations' content: a plain
    # dict of them leaves it behind.
    calibrations = dict(coupling._calibrations) or _NO_CALIBRATIONS
    control = coupling.control
    if control is None:
        return Coupling(coupling.qudits, coupling.strength_hz, calibrations)
    return Coupling(coupling.qudits, coupling.strength_hz, calibrations, None, control)


def _exchanged(coupling: Any) -> Any:
    """*coupling* as the two-photon exchange, with its control."""
    control = coupling.control
    if control is None:
        return Coupling(
            coupling.qudits, coupling.strength_hz, coupling._calibrations, two_photon_exchange
        )
    return Coupling(
        coupling.qudits,
        coupling.strength_hz,
        coupling._calibrations,
        two_photon_exchange,
        control,
    )


def pump_fill(quantum_system: QuantumSystem, pump: float = 1.0) -> Kernel[...]:
    """The fill that keeps each cat of *quantum_system* held while its
    storage idles: a ``@pulse.kernel`` of ``(storage, window)`` for
    ``pulse.IdleReplacement``.

    For the whole window it drives the pump on the coupling line of the
    storage and its buffer at amplitude *pump*, at the line's tone, and the
    buffer's drive line at the amplitude that holds the cat at the model's
    ``photons``: ``eps_d = photons g2``, with g2 the change of the
    coupling's control from amplitude 0 to *pump* (the exchange the pump
    adds to the coupling's static strength) and eps_d the buffer line's
    drive at that amplitude, its sign
    putting alpha on the real axis, where the code states are. The values
    are read from the system when the fill is made and passed to the
    kernel as plain numbers. A window whose buffer or coupling line is busy
    is left alone, and says why.

    Example::

        system = pulse.quantum_system("cat_chain:2")
        storages = [system.qudit("C0"), system.qudit("C1")]
        rule = pulse.IdleReplacement(
            pump_fill(system), threshold=100 * pulse.ns, qudits=storages, leading=True
        )
        held = pulse.compile(program).replace_idle(rule)

    Parameters
    ----------
    quantum_system : QuantumSystem
        A system whose model is a ``CatModel``.
    pump : float
        The pump's amplitude on each coupling line.
    """
    import cudaq_pulse as pulse

    from ..ops import drive, get_coupling_line, get_drive_line, square

    model = getattr(quantum_system, "model", None)
    if not isinstance(model, CatModel):
        raise InvalidValueError(
            "pump_fill() holds the cats of a system whose model is a CatModel; "
            f"this one's is {type(model).__name__}"
        )
    if pump.__class__ is bool or not isinstance(pump, numbers.Real) or not math.isfinite(pump):
        raise InvalidTypeError(f"pump is the pump's amplitude, a finite number; got {pump!r}")
    pump = float(pump)
    handles = {q.index: q for q in quantum_system.qudits}
    buffers: dict[Any, Any] = {}
    amplitudes: dict[Any, float] = {}
    for storage, buffer in model.cats.items():
        coupling = next(c for c in quantum_system.couplings if c.qudits == (storage, buffer))
        # The exchange the pump adds, as the simulator pumps it: the
        # control's change from amplitude 0 (its static strength) to *pump*.
        control = coupling.control
        g2_hz = float(control(pump) - control(0.0)) if control is not None else 0.0
        scale = quantum_system.drive_amplitude_scale(buffer)
        if not g2_hz or not scale:
            raise InvalidValueError(
                f"pump_fill(): the cat of storage {storage} has "
                + (f"g2 = 0 at pump {pump:g}" if not g2_hz else "a buffer with no drive scale")
                + ", so no buffer drive holds it"
            )
        drive_hz = scale / 2 / (2 * math.pi) * 1e9  # eps / 2 pi at amplitude 1
        buffers[handles[storage]] = handles[buffer]
        amplitudes[handles[storage]] = -model._photons[storage] * g2_hz / drive_hz

    @pulse.kernel
    def pump_on(storage, window):
        buffer = buffers[storage]
        pump_line = get_coupling_line(storage, buffer)
        drive(pump_line, square(window, pump), tone=pump_line.tone)
        drive(get_drive_line(buffer), square(window, amplitudes[storage]))

    return pump_on


# ── The shipped system ──────────────────────────────────────────────────────

# Illustrative values of the order the public literature reports for
# dissipatively stabilized cats, not those of a device.
_STORAGE_HZ = 4.0e9  # cat k's storage at 4.0 + 0.2 k GHz
_BUFFER_HZ = 7.0e9  # its buffer at 7.0 + 0.2 k GHz: the pump 2 f_s - f_b = 1.0 + 0.2 k GHz
_ANCILLA_HZ = 6.0e9  # ancilla k at 6.0 + 0.1 k GHz
_SPACING_HZ = 0.2e9
_ANCILLA_SPACING_HZ = 0.1e9
_READOUT_HZ = 8.0e9  # ancilla k read at 8.0 + 0.05 k GHz
_READOUT_SPACING_HZ = 0.05e9
_STORAGE_T1_US, _STORAGE_T2_US = 100.0, 150.0
_STORAGE_KERR_HZ = -10.0e3
_BUFFER_T1_US, _BUFFER_T2_US = 0.016, 0.032  # kappa_b / 2 pi = 9.9 MHz, no pure dephasing
_ANCILLA_T1_US, _ANCILLA_T2_US = 50.0, 30.0
_ANCILLA_ALPHA_HZ = -200.0e6
_G2_HZ = 1.0e6  # at pump amplitude 1
_CHI_HZ = 1.0e6  # each ancilla's shift per photon of each neighbouring storage
_PHOTONS = 4.0
_DRIVE_HZ = 10.0e6  # eps / 2 pi at amplitude 1 on a storage's or a buffer's line
_ANCILLA_RABI_HZ = 20.0e6  # Rabi rate at amplitude 1 on an ancilla's line
_READOUT_ERRORS = ((0.99, 0.01), (0.02, 0.98))
_LEVELS = (20, 4, 2)  # storage, buffer, ancilla
_CHAIN_ATTRIBUTION = (
    "Illustrative values of the order the public literature reports for cat qubits "
    "stabilized by a two-photon exchange: g2 of 1 MHz at pump amplitude 1, a buffer "
    "kappa_b of 10 MHz, a storage T1 of 100 us and Kerr of -10 kHz, cats of 4 photons, "
    "and transmon ancillas shifted by 1 MHz per photon of each neighbour. Not a device."
)


def cat_chain(cat_count: int) -> QuantumSystem:
    """A line of *cat_count* cat qubits, named ``"cat_chain:N"`` as the
    registry names it.

    Cat k is a storage (``C{k}``, qudit 2 k) and its buffer (``B{k}``, qudit
    2 k + 1), joined by the two-photon exchange: a coupling whose control is
    the pump, g2 / 2 pi of 1 MHz at amplitude 1. Between cats k and k + 1 is
    a transmon ancilla (``A{k}{k+1}``, after the cats) that each of the two
    storages shifts by 1 MHz per photon, so that it reads their joint
    parity, the repetition code's ``X_k X_(k+1)``. The system has
    ``CatModel`` with cats of 4 photons. The values are illustrative, of
    the order the public literature reports, not those of a device
    (``attribution`` says so). It has no control system: each qudit gets
    the lines of its own, and each cat a coupling line, unless a program
    gives a control system.

    Parameters
    ----------
    cat_count : int
        Number of cats, 1 or more.
    """
    from .._device import _calibrated

    built = _described_cat_chain(cat_count)
    return _calibrated(built, None, f"cat_chain({cat_count})", None, None)


def _described_cat_chain(cat_count: int) -> _Description:
    """The description ``cat_chain(...)`` and the name ``"cat_chain:N"``
    are built from."""
    from .base import DispersiveReadout, MicrowaveDrive, PhysicalQudit, ResidualZZ, _Description
    from .tuning import Table

    if isinstance(cat_count, bool) or not isinstance(cat_count, numbers.Integral):
        raise InvalidTypeError(f"cat_count must be an int, got {cat_count!r}")
    if cat_count < 1:
        raise InvalidValueError(f"cat_count must be >= 1, got {cat_count}")
    count = int(cat_count)
    # amplitude 1 drives at eps: H = (A s / 2)(b + b^dagger), s = 2 eps.
    mode_drive = MicrowaveDrive(amplitude_scale_rad_per_ns=2 * 2 * math.pi * _DRIVE_HZ * 1e-9)
    qudits: dict[int, Any] = {}
    for k in range(count):
        qudits[2 * k] = PhysicalQudit(
            2 * k,
            _STORAGE_HZ + k * _SPACING_HZ,
            _STORAGE_T1_US,
            _STORAGE_T2_US,
            anharmonicity_hz=_STORAGE_KERR_HZ,
            label=f"C{k}",
            drive=mode_drive,
        )
        qudits[2 * k + 1] = PhysicalQudit(
            2 * k + 1,
            _BUFFER_HZ + k * _SPACING_HZ,
            _BUFFER_T1_US,
            _BUFFER_T2_US,
            label=f"B{k}",
            drive=mode_drive,
        )
    ancilla_drive = MicrowaveDrive(amplitude_scale_rad_per_ns=2 * math.pi * _ANCILLA_RABI_HZ * 1e-9)
    residual_zz = []
    for k in range(count - 1):
        index = 2 * count + k
        qudits[index] = PhysicalQudit(
            index,
            _ANCILLA_HZ + k * _ANCILLA_SPACING_HZ,
            _ANCILLA_T1_US,
            _ANCILLA_T2_US,
            anharmonicity_hz=_ANCILLA_ALPHA_HZ,
            label=f"A{k}{k + 1}",
            drive=ancilla_drive,
            readout=DispersiveReadout(
                frequency_hz=_READOUT_HZ + k * _READOUT_SPACING_HZ,
                confusion=_READOUT_ERRORS,
            ),
        )
        residual_zz += [
            ResidualZZ((2 * k, index), _CHI_HZ),
            ResidualZZ((2 * k + 2, index), _CHI_HZ),
        ]
    pump = Table(
        (-1.0, 0.0, 1.0), (-_G2_HZ, 0.0, _G2_HZ), source="g2 / 2 pi against the pump amplitude"
    )
    storage_levels, buffer_levels, ancilla_levels = _LEVELS
    levels = {}
    for k in range(count):
        levels[2 * k], levels[2 * k + 1] = storage_levels, buffer_levels
    for k in range(count - 1):
        levels[2 * count + k] = ancilla_levels
    return _Description(
        name=f"cat_chain:{count}",
        qudits=qudits,
        couplings=[Coupling((2 * k, 2 * k + 1), 0.0, control=pump) for k in range(count)],
        residual_zz=residual_zz,
        model=CatModel(
            cats={2 * k: 2 * k + 1 for k in range(count)}, photons=_PHOTONS, levels=levels
        ),
        attribution=_CHAIN_ATTRIBUTION,
        clock_ghz=1.0,
    )
