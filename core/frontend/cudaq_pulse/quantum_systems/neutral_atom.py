# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The neutral-atom target: atoms held in optical tweezers.

Loaded on first use (``from cudaq_pulse.quantum_systems.neutral_atom import
...``), so a program that uses no atoms pays nothing for it.
"""

from __future__ import annotations

import math
import numbers
from typing import TYPE_CHECKING, Any, ClassVar

from .._errors import InvalidTypeError, InvalidValueError, Problem, UnsupportedError
from .base import Readout, ResidualZZ, _Field, _finite
from .models import OscillatorModel, SimulationModel

if TYPE_CHECKING:
    from .._device import QuantumSystem
    from .base import _Description

__all__ = ["FluorescenceReadout", "NeutralAtomModel", "atom_array"]


class NeutralAtomModel(SimulationModel):
    """Atoms of two levels each, the ground level 0 and a Rydberg level 1,
    which interact only when both are in the Rydberg level.

    ``c6_hz_um6`` is the van der Waals coefficient of the Rydberg level,
    C6 / h in Hz um^6: two atoms ``r`` um apart, both in level 1, are raised
    by h C6 / r^6. The distance is read from the system's sites
    (``pulse.quantum_system(..., sites=[(x, y), ...])``) and each atom's
    ``PhysicalQudit(..., site=i)``. With every atom's ground-Rydberg
    transition taken out, the simulated Hamiltonian is, in rad/ns,

        H = sum_k (W / 2) (cos(phi) X_k - sin(phi) Y_k) - D sum_k n_k
            + sum_(a<b) V_ab n_a n_b,    V_ab = 2 pi C6 / r_ab^6,

    with W a drive's amplitude times the atom's ``amplitude_scale_rad_per_ns``,
    phi the tone's phase (``shift_phase(line.tone, phi)`` turns later pulses
    about the axis at -phi) and D the tone's offset
    (``shift_frequency(line.tone, D)``), so a
    drive on one line that reaches every atom (``DriveLine(range(n),
    broadcast=True)``) is the global laser. Each pair adds the term of
    ``ResidualZZ((a, b), rate_hz=C6 / r_ab^6, levels=(1, 1))`` to the
    system's own ``residual_zz`` entries, when the program is simulated: the
    system, its compiled programs and their exports hold no pair terms, and a
    ``residual_zz`` entry of the system with ``levels=(1, 1)`` on a pair the
    model covers is refused. The pair terms add: the state with every atom in
    its Rydberg level turns at their sum, so the default step is shortened to
    a twentieth of the period of the sum of all pair terms or less, rounded
    down to a whole fraction of a clock cycle, when it is longer; a
    ``dt_ns`` given is used as given, with a warning that names that sum
    and the strongest pair when it is longer. The model simulates on the
    CPU, two levels per atom.

    Example::

        NeutralAtomModel(c6_hz_um6=862.69e9)  # 87Rb, the 70S Rydberg level
    """

    levels: ClassVar[int] = 2

    __slots__ = ("_c6_hz_um6",)
    _c6_hz_um6: float

    def __init__(self, c6_hz_um6: float) -> None:
        if c6_hz_um6.__class__ is bool or not isinstance(c6_hz_um6, (int, float)):
            raise InvalidTypeError(
                f"c6_hz_um6 is a number in Hz um^6, as NeutralAtomModel(c6_hz_um6=862.69e9); "
                f"got {type(c6_hz_um6).__name__}"
            )
        if not (math.isfinite(c6_hz_um6) and c6_hz_um6 > 0):
            raise InvalidValueError(
                f"c6_hz_um6 must be a positive finite number in Hz um^6, got {c6_hz_um6!r}"
            )
        super().__init__()
        object.__setattr__(self, "_c6_hz_um6", float(c6_hz_um6))

    @property
    def c6_hz_um6(self) -> float:
        """The van der Waals coefficient C6 / h of the Rydberg level, in Hz um^6."""
        return self._c6_hz_um6

    def interaction_hz(self, distance_um: float) -> float:
        """The interaction C6 / r^6, in Hz, of two atoms *distance_um* apart,
        both in the Rydberg level."""
        return self._c6_hz_um6 / _positive(distance_um, "distance_um", "um") ** 6

    def blockade_radius_um(self, rabi_hz: float) -> float:
        """The distance in um at which the interaction equals *rabi_hz*, the
        Rabi rate W / 2 pi in Hz: (C6 / rabi_hz)^(1/6). Closer atoms are
        blockaded at that drive."""
        return float((self._c6_hz_um6 / _positive(rabi_hz, "rabi_hz", "Hz")) ** (1.0 / 6.0))

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_c6_hz_um6":
            raise AttributeError(f"{type(self).__name__} is read-only")
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if name == "_c6_hz_um6":
            raise AttributeError(f"{type(self).__name__} is read-only")
        super().__delattr__(name)

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (self._c6_hz_um6,)

    def __eq__(self, other: object) -> bool:
        return other.__class__ is self.__class__ and other._c6_hz_um6 == self._c6_hz_um6

    def __hash__(self) -> int:
        return hash((self.__class__, self._c6_hz_um6))

    def __repr__(self) -> str:
        return f"{type(self).__name__}(c6_hz_um6={self._c6_hz_um6!r})"

    # Simulated as two-level oscillators are, with the pair terms added by
    # _with_terms, which simulate() calls before it chooses a path.
    _simulate = OscillatorModel._simulate

    def _with_terms(
        self,
        lowered: Any,
        target: Any,
        *,
        levels: Any,
        backend: str,
        dt_ns: float,
        clock_ghz: float,
    ) -> tuple[Any, float]:
        """*target* with the pair term of each two simulated atoms, and the
        step: *dt_ns*, shortened when it is the default and too long for
        the pair terms."""
        from ..runtime.simulate import _FOUND, _MAX_HZ_NS

        given = levels.values() if isinstance(levels, dict) else (levels,)
        if any(n is not None and n != 2 for n in given):
            raise InvalidValueError(
                f"{type(self).__name__} simulates two levels per atom, ground and Rydberg; "
                f"got levels={levels!r}: leave levels out"
            )
        if backend != "cpu":
            raise UnsupportedError(
                f"{type(self).__name__} simulates on the CPU only; pass backend='cpu'"
            )
        pairs = self._pairs(target, lowered.qudits)
        if not pairs:
            return target, dt_ns
        _refuse_covered(self, target, pairs)
        target = target.replace(residual_zz=(*target.residual_zz, *pairs))
        fastest = _pair_sum(pairs)
        if not _FOUND.dt_given:
            dt_ns = _resolving(dt_ns, fastest, clock_ghz)
        elif fastest * dt_ns > _MAX_HZ_NS:
            _warn_coarse(pairs, fastest, dt_ns, clock_ghz)
        return target, dt_ns

    def _pairs(self, target: Any, qudits: tuple[int, ...]) -> list[ResidualZZ]:
        """The pair term of each two of *qudits*, from their sites on *target*."""
        if len(qudits) < 2:
            return []
        sites = getattr(target, "sites", ())
        unsited = [q for q in qudits if target.qudits[q].site is None]
        if unsited:
            raise InvalidValueError(
                f"{type(self).__name__} reads the distance between atoms from their sites, "
                f"and qudit {unsited[0]} of {target.name!r} has none: give the system "
                "sites=[(x, y), ...] in um and each atom PhysicalQudit(..., site=i)"
            )
        where = [sites[target.qudits[q].site] for q in qudits]
        return [
            ResidualZZ(
                (a, b),
                rate_hz=self.interaction_hz(math.dist(where[i], where[j])),
                levels=(1, 1),
            )
            for i, a in enumerate(qudits)
            for j, b in enumerate(qudits)
            if i < j
        ]


def _positive(value: Any, name: str, unit: str) -> float:
    """*value*, a real number above 0 in *unit*, else refused by name."""
    if value.__class__ is bool or not isinstance(value, (int, float)):
        raise InvalidTypeError(f"{name} is a number in {unit}, got {type(value).__name__}")
    if not (math.isfinite(value) and value > 0):
        raise InvalidValueError(f"{name} must be a positive finite number in {unit}, got {value!r}")
    return float(value)


def _refuse_covered(model: Any, target: Any, pairs: list[ResidualZZ]) -> None:
    """Refuse a ``residual_zz`` entry of *target* at levels (1, 1) on a pair
    of *pairs*, the terms *model* adds itself."""
    covered = {frozenset(p.qudits) for p in pairs}
    for index, entry in enumerate(target.residual_zz):
        levels = entry.levels
        on_pair = frozenset(entry.qudits) in covered
        if on_pair and levels is not None and tuple(levels) == (1, 1):
            a, b = entry.qudits
            raise InvalidValueError(
                f"{type(model).__name__} adds the (1, 1) term of qudits {a} and {b} itself, "
                f"from their sites; residual_zz[{index}] of {target.name!r} gives it again: "
                "leave it out, or give it without levels to add its rate to the interaction"
            )


def _pair_sum(pairs: list[ResidualZZ]) -> float:
    """The sum of the pair terms, in Hz: the frequency the state with every
    atom in its Rydberg level turns at."""
    return sum(abs(p.rate_hz) for p in pairs)


def _warn_coarse(pairs: list[ResidualZZ], total: float, step_ns: float, clock_ghz: float) -> None:
    """Warn that the given *step_ns* is too long for the pair terms *pairs*,
    which add to *total* Hz."""
    import warnings

    from .._errors import _CoarseStepWarning
    from ..runtime.simulate import _STEPS_PER_PERIOD, _package_dir, _suggestion

    strongest = max(pairs, key=lambda p: abs(p.rate_hz))
    a, b = strongest.qudits
    warnings.warn(
        f"simulate(dt_ns={step_ns:g}): the pair terms (C6 / r^6) of the simulated atoms add "
        f"to {total / 1e6:.4g} MHz, the frequency of every atom in its Rydberg level; the "
        f"strongest, atoms {a} and {b}, is {abs(strongest.rate_hz) / 1e6:.4g} MHz. So a step "
        f"of {step_ns:g} ns takes "
        f"{1e9 / (total * step_ns):.3g} steps per period of their sum. "
        "A fixed-step integrator damps and dephases what it resolves "
        f"with fewer than {_STEPS_PER_PERIOD} steps per period, so the result may be wrong. "
        f"Pass {_suggestion(total, clock_ghz)}, or leave dt_ns out.",
        _CoarseStepWarning,
        skip_file_prefixes=(_package_dir(),),
    )


def _resolving(step_ns: float, fastest_hz: float, clock_ghz: float) -> float:
    """*step_ns*, or a shorter step of twenty per period of *fastest_hz*,
    a whole fraction of a clock cycle."""
    from ..runtime.simulate import _STEPS_PER_PERIOD

    longest = 1e9 / (_STEPS_PER_PERIOD * fastest_hz)
    if step_ns <= longest:
        return step_ns
    cycle = 1.0 / clock_ghz
    return cycle / math.ceil(cycle / longest - 1e-9)


class FluorescenceReadout(Readout):
    """A readout by fluorescence imaging: the atom is lit, an atom in its
    bright state scatters photons onto a camera and one in its dark state
    does not, and the photons counted against a threshold report the level.

    ``error_1to0`` and ``error_0to1`` are the probabilities of reporting 0
    for ``|1>`` and 1 for ``|0>``, whichever of the two is bright: the
    overlap of the bright and dark counts. Imaging leaves the atom in its
    level: an atom lost or pumped out of its state while it is imaged is not
    modelled yet. ``readout="model"`` reports levels 0 and 1 through them,
    as for a ``DispersiveReadout``, and a higher level as itself;
    ``"model_with_decay"`` adds relaxation during the readout window.

    There is no resonator: a call that takes the readout's IQ points is
    refused, and so is a ``readout_crosstalk`` entry that shifts another
    qudit by its photons; the next readout need not wait after one.
    """

    __slots__ = ()
    _fields = ("error_1to0", "error_0to1")

    def __init__(self, *, error_1to0: float = 0.0, error_0to1: float = 0.0) -> None:
        object.__setattr__(self, "_values", (error_1to0, error_0to1))

    if TYPE_CHECKING:

        @property
        def error_1to0(self) -> float:
            """The probability that ``|1>`` is reported 0."""
            ...

        @property
        def error_0to1(self) -> float:
            """The probability that ``|0>`` is reported 1."""
            ...

    else:
        # In the order of _fields.
        error_1to0, error_0to1 = map(_Field, range(2))

    def _assignment_errors(self) -> tuple[float, float]:
        return self._values

    def _problems(self, where: str) -> list[Problem]:
        return [
            Problem(
                f"{value!r} is not a finite number in [0, 1]",
                path=f"{where}.readout.{field}",
                value=value,
                fix="give the assignment error as a fraction from 0 to 1",
            )
            for field, value in zip(self._fields, self._values, strict=True)
            if not (_finite(value) and 0 <= value <= 1)
        ]


# The values of atom_array, illustrative and of the order the public
# literature reports for arrays of 87Rb atoms, not those of a device.
_ARRAY_C6_HZ_UM6 = 862.69e9  # C6 / h of the 70S Rydberg level
_ARRAY_SPACING_UM = 5.0
_ARRAY_RABI_HZ = 2.0e6  # at amplitude 1
_ARRAY_T1_US = 150.0  # the Rydberg level's lifetime
_ARRAY_T2_STAR_US = 4.0  # the ground-Rydberg coherence
_ARRAY_ERRORS = (0.02, 0.01)  # imaging: error_1to0, error_0to1
_ARRAY_ATTRIBUTION = (
    "Illustrative values of the order the public literature reports for arrays of 87Rb "
    "atoms in optical tweezers: the van der Waals C6 of the 70S Rydberg level, sites 5 um "
    "apart, a 2 MHz Rabi rate at amplitude 1, a Rydberg lifetime of 150 us, a "
    "ground-Rydberg T2* of 4 us and imaging errors of 2 % and 1 %. Not a device."
)


def atom_array(atom_count: int, *, topology: str = "linear") -> QuantumSystem:
    """A neutral-atom quantum system of *atom_count* atoms 5 um apart, in a
    row or on a square grid, named ``"atom_array:N"`` (``"atom_array:N:grid"``
    for the grid), as the registry names it.

    Each atom is a ``PhysicalQudit`` of two levels, ground 0 and Rydberg 1,
    with no frequency of its own: a line's tone is an offset from its
    ground-Rydberg transition. The system has ``NeutralAtomModel`` with the
    C6 of 87Rb's 70S level, a ``Drive`` of a 2 MHz Rabi rate at amplitude 1,
    a ``FluorescenceReadout`` with errors of 2 % (1 read as 0) and 1 % (0 read
    as 1), a Rydberg lifetime of 150 us and a ground-Rydberg T2* of 4 us, on
    a 1 GHz clock. The values are illustrative, of the order the public
    literature reports, not those of a device (``attribution`` says so).
    It has no control system: each atom gets a drive line and a readout
    line of its own unless a program gives one.

    Parameters
    ----------
    atom_count : int
        Number of atoms, 1 or more.
    topology : str
        ``"linear"`` (a row along x, atom k at ``(5 k, 0)`` um) or
        ``"grid"`` (a square grid of side ``ceil(sqrt(atom_count))``,
        filled row by row).
    """
    from .._device import _calibrated

    built = _described_atom_array(atom_count, topology=topology)
    return _calibrated(built, None, f"atom_array({atom_count})", None, None)


def _described_atom_array(atom_count: int, *, topology: str = "linear") -> _Description:
    """The description ``atom_array(...)`` and the name ``"atom_array:N"``
    are built from."""
    from ._sited import sited
    from .base import Drive, PhysicalQudit, _Description

    if isinstance(atom_count, bool) or not isinstance(atom_count, numbers.Integral):
        raise InvalidTypeError(f"atom_count must be an int, got {atom_count!r}")
    if atom_count < 1:
        raise InvalidValueError(f"atom_count must be >= 1, got {atom_count}")
    count = int(atom_count)
    if topology == "linear":
        name = f"atom_array:{count}"
        sites = [(_ARRAY_SPACING_UM * k, 0.0) for k in range(count)]
    elif topology == "grid":
        name = f"atom_array:{count}:grid"
        side = math.ceil(math.sqrt(count))
        sites = [
            (_ARRAY_SPACING_UM * (k % side), _ARRAY_SPACING_UM * (k // side)) for k in range(count)
        ]
    else:
        raise InvalidValueError(f"Unknown topology {topology!r}. Use 'linear' or 'grid'.")
    error_1to0, error_0to1 = _ARRAY_ERRORS
    qudits = {
        k: PhysicalQudit(
            k,
            None,
            t1_us=_ARRAY_T1_US,
            t2_star_us=_ARRAY_T2_STAR_US,
            label=f"A{k}",
            drive=Drive(amplitude_scale_rad_per_ns=2 * math.pi * _ARRAY_RABI_HZ * 1e-9),
            readout=FluorescenceReadout(error_1to0=error_1to0, error_0to1=error_0to1),
            site=k,
        )
        for k in range(count)
    }
    described = _Description(
        name=name,
        qudits=qudits,
        model=NeutralAtomModel(c6_hz_um6=_ARRAY_C6_HZ_UM6),
        attribution=_ARRAY_ATTRIBUTION,
        clock_ghz=1.0,
    )
    return sited(described, sites, None)
