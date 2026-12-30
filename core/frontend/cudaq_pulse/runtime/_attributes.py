# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Module attributes that carry a quantum system's calibration into the lowering."""

from __future__ import annotations

import math
import numbers
import re
import struct
from itertools import compress
from operator import attrgetter
from typing import Any, NoReturn

from .._errors import InvalidTypeError, InvalidValueError, UnsupportedError, _hide
from ..quantum_systems.base import (
    _SCALED_DRIVES,
    _Description,
    _unmeasured,
    layout_anharmonicities,
    layout_frequencies,
)
from ..quantum_systems.models import OscillatorModel, TransmonModel

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

_QUDITS = attrgetter("qudits")
_ANHARMONICITIES = re.compile(r"anharmonicity_hz = \[([^\]]*)\]")

# The attributes _target_attributes writes when there is nothing to hold.
_NO_THERMAL = "pulse.thermal_populations = array<f64>"
_NO_OPERATOR_TERMS = "pulse.operator_terms = array<f64>"
# Written over by a description whose qudits state their decay per
# transition (quantum_systems._decay).
_NO_COLLAPSE = "pulse.collapse_operators = array<f64>"
_NO_COUPLINGS = ["pulse.coupling_pairs = array<i64>", "pulse.coupling_strength_hz = array<f64>"]
_NO_CROSSTALK = [
    "pulse.crosstalk_pairs = array<i64>",
    "pulse.crosstalk_chi_hz = array<f64>",
    "pulse.readout_resonators = array<f64>",
]

_VALID_INTEGRATORS = frozenset(
    {
        "rk1",
        "rk2",
        "rk4",
        "magnus",
        "crank_nicolson",
    }
)


def _check_levels(levels: object, target: Any, systems: tuple[Any, ...]) -> Any:
    """Refuse *levels* that is neither None, an int nor a dict of ints by
    qudit index or handle: a bool, a float or a string would otherwise go
    through ``int()``. NumPy integers are ints here. ``simulate`` asks once,
    before anything reads the levels, and only for a value that is neither
    None nor a plain int.

    A dict comes back by quantum system qudit index, as everything after
    reads it: a handle of one of *systems* (the quantum systems the program
    was compiled for and is simulated on) is its index. A key that is no
    qudit of *target*, the description simulated, or a handle of another
    system is an ``InvalidValueError``, and one that is neither an int nor a
    handle an ``InvalidTypeError``, naming the key and *target*'s qudits. A
    qudit the program does not use may be named, and is not simulated."""
    message = "levels must be an int or a dict of ints by qudit index, got"
    if isinstance(levels, dict):
        for q, d in levels.items():
            if d.__class__ is not int and not _is_int(d):
                raise InvalidTypeError(f"{message} {d!r} for qudit {q}")
        from .._device import Qudit
        from .._errors import _ranges

        by_index: dict[int, Any] = {}
        for q, d in levels.items():
            if isinstance(q, Qudit) and any(q.quantum_system == s for s in systems):
                index = q.index
            elif _is_int(q) and int(q) in target.qudits:
                index = int(q)
            else:
                name, has = repr(target.name), _ranges(target.qudits)
                if isinstance(q, Qudit):
                    raise InvalidValueError(
                        f"levels names {q!r}, of another quantum system; "
                        f"quantum system {name} has qudits {has}"
                    )
                if _is_int(q):
                    raise InvalidValueError(
                        f"levels names qudit {q!r}, which quantum system {name} does not have; "
                        f"it has qudits {has}"
                    )
                raise InvalidTypeError(
                    f"levels takes qudit indices or handles as keys, got {q!r}; "
                    f"quantum system {name} has qudits {has}"
                )
            if index in by_index:
                raise InvalidValueError(f"levels names qudit {index} twice, the second as {q!r}")
            by_index[index] = d
        return by_index
    if levels is not None and not _is_int(levels):
        raise InvalidTypeError(f"{message} {levels!r}")
    return levels


def _own_drive(qudit: Any) -> bool:
    """Whether *qudit* gives its own drive operator (``Drive(operator=)``)."""
    drive = qudit.drive
    return drive.__class__ in _SCALED_DRIVES and len(drive._values) > 1


def _is_int(value: object) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _model_alpha(model: Any, qudit: Any, levels: int) -> float:
    """The single anharmonicity the oscillator lowering can represent."""
    energies = model.energies_hz(qudit, levels)
    frequency = qudit._frame_hz
    alpha = float(energies[2] - 2 * frequency)
    for k, energy in enumerate(energies):
        expected = k * frequency + k * (k - 1) / 2 * alpha
        if not math.isclose(energy, expected, rel_tol=1e-12, abs_tol=1e-6):
            raise UnsupportedError(
                f"{type(model).__name__} gives qudit {qudit.index} level {k} at {energy} Hz; "
                f"the oscillator simulator needs {expected} Hz for a single anharmonicity"
            )
    return alpha


def _level_attributes(
    target: Any, qudits: tuple[int, ...], levels: int | dict[int, int] | None
) -> tuple[tuple[int, ...], str]:
    """Levels of each simulated qudit, in the order of *qudits*, and the
    ``#pulse.quantum_system`` fields that model them (indexed by quantum
    system qudit).

    A qudit has the levels its target's model declares for it
    (``model.levels_of``) unless *levels* sets them: an int for every
    qudit, a dict by quantum system qudit index for those it names."""
    model = target.model
    if levels is None:
        dims = tuple(model.levels_of(q) for q in qudits)
    elif isinstance(levels, dict):
        dims = tuple(levels[q] if q in levels else model.levels_of(q) for q in qudits)
    else:
        dims = (int(levels),) * len(qudits)
    for q, d in zip(qudits, dims, strict=False):
        if d < 2:
            noun = "level" if d == 1 else "levels"
            raise InvalidValueError(f"qudit {q} has {d} {noun}; every qudit needs at least two")
    # Qudits the program does not use are not simulated, and keep the levels
    # they would have.
    extent = _extent(qudits)
    if levels is None or isinstance(levels, dict):
        by_index = [model.levels_of(q) for q in range(extent)]
    else:
        by_index = [int(levels)] * extent
    for q, d in zip(qudits, dims, strict=False):
        by_index[q] = d
    fields = [f"level_counts = [{', '.join(map(str, by_index))}]"]
    if any(d > 2 for d in dims):
        alphas = [0.0] * _extent(qudits)
        own: set[int] = set()
        custom = type(model).energies_hz not in (
            TransmonModel.energies_hz,
            OscillatorModel.energies_hz,
        )
        for q, d in zip(qudits, dims, strict=False):
            qudit = target.qudits[q]
            if qudit.energies_hz is not None or _own_drive(qudit):
                # Its own levels: pulse.qudit_spectra (runtime._spectra).
                own.add(q)
                continue
            if custom and d > 2 and qudit.frequency_hz is not None:
                alphas[q] = _model_alpha(model, qudit, d)
            elif qudit.anharmonicity_hz is None:
                # The model refuses the levels if they need the anharmonicity.
                model.energies_hz(qudit, d)
                if d > 2 and qudit.frequency_hz is None:
                    from ..quantum_systems._carriers import mark

                    mark(model, target, q, d, qudits, alphas)
            else:
                alphas[q] = float(qudit.anharmonicity_hz)
        if target.couplings:
            # A qudit simulated without a qudit its couplings reach keeps that
            # qudit's share of its 1-2 transition.
            for q, alpha in layout_anharmonicities(target, qudits, dims).items():
                if q not in own:
                    alphas[q] = alpha
        fields.append(f"anharmonicity_hz = {_f64_list(alphas)}")
    return dims, ", ".join(fields)


def _extent(qudits: tuple[int, ...]) -> int:
    """The length of an attribute indexed by quantum system qudit."""
    return max(qudits) + 1


def _f64_literal(value: float) -> str:
    value = float(value)
    if math.isfinite(value):
        return format(value, ".17e")
    return f"0x{struct.unpack('<Q', struct.pack('<d', value))[0]:016X}"


def _f64(value: float) -> str:
    return f"{_f64_literal(value)} : f64"


def _f64_array(values: list[float]) -> str:
    return "array<f64: " + ", ".join(_f64_literal(v) for v in values) + ">"


def _f64_list(values: list[float]) -> str:
    return "[" + ", ".join(map(_f64_literal, values)) + "]"


def _target_attributes(
    target: Any,
    qudits: tuple[int, ...],
    *,
    integrator: str,
    dephasing: str = "t2_star",
    levels: str = "",
    module: Any = None,
) -> str:
    """Module attributes, in MLIR syntax and comma-separated, that the
    cuDensityMat lowering reads, but for the time window, which each interval
    sets: ``pulse.quantum_system`` with the *levels* fields
    (``_level_attributes``), and beside it what it does not describe.

    *qudits* are the simulated qudits, one mode each in this order; the
    others are left out, along with their couplings. Each simulated qudit is
    at its frequency on *target*, which may differ from the frequency the
    program was compiled for, moved where couplings to left-out qudits dress
    it (``layout_frequencies``); the others' are 0 Hz. Qudits dephase at
    their Ramsey T2* (*dephasing*
    ``"t2_star"``) or their Hahn-echo T2 (``"t2_echo"``).
    """
    qudit_count = _extent(qudits)
    frequencies = ["0.0"] * qudit_count
    t1_ns = [0.0] * qudit_count
    t2_ns = [0.0] * qudit_count
    thermal = [0.0] * qudit_count
    drive_scales = [1.0] * qudit_count
    # Qudits that give their own drive operator (runtime._spectra), or energies.
    own_drive = own_levels = False
    for qi in qudits:
        qudit = target.qudits[qi]
        drive = qudit.drive
        if drive.__class__ in _SCALED_DRIVES and len(drive._values) > 1:
            own_drive = own_levels = True
        elif qudit.energies_hz is not None:
            own_levels = True
        t2_us = qudit.t2_star_us if dephasing == "t2_star" else qudit.t2_echo_us
        if t2_us is None:
            raise InvalidValueError(f"qudit {qi} has no Hahn-echo T2 to dephase at")
        # A frequency is finite, so it is spelled as _f64_literal would.
        frequencies[qi] = f"{qudit._frame_hz:.17e}"
        # _f64_literal makes each a float.
        t1_ns[qi] = max(0.0, qudit.t1_us) * 1.0e3
        t2_ns[qi] = max(0.0, t2_us) * 1.0e3
        thermal[qi] = qudit.thermal_population
        drive_scales[qi] = target.drive_amplitude_scale(qi)
    active = set(qudits)
    # pulse.coupling_* is the exchange, the operator of the couplings of the
    # models that simulate (quantum_systems.base._COUPLING_OPERATORS);
    # pulse.operator_terms the terms of couplings that state their own.
    terms = _NO_OPERATOR_TERMS
    # Level shifts of simulated qudits from left-out ones folded in.
    shifts: dict[int, Any] = {}
    couplings = target.couplings
    if couplings:
        # The drive tones are at the whole system's dressed frequencies: a
        # simulated qudit whose couplings to left-out qudits dress it is
        # given the frequency that the kept couplings dress to the same.
        for qi, hz in layout_frequencies(target, qudits).items():
            frequencies[qi] = f"{hz:.17e}"
        if own_drive or any(map(attrgetter("operator"), couplings)):
            # Couplings that state their own operator add its terms, as do
            # those of qudits that give their own drive operator.
            from ._operator_terms import operator_attributes

            couplings, terms, shifts = operator_attributes(
                target, couplings, active, levels, frequencies
            )
        else:
            couplings = list(compress(couplings, map(active.issuperset, map(_QUDITS, couplings))))
    # Each attribute is written, empty if need be, at each simulation: the
    # module keeps the attributes of its last one, which another system,
    # other levels or another value of what an operator reads must not
    # inherit.
    attrs = [
        f"qop.qudit_count = {len(qudits)} : i64",
        f"pulse.modes = array<i64: {', '.join(map(str, qudits))}>",
        f'qop.integrator = "{integrator}"',
        f"pulse.thermal_populations = {_f64_array(thermal)}" if any(thermal) else _NO_THERMAL,
        terms,
        _NO_COLLAPSE,
    ]
    if own_levels or shifts:
        from . import _spectra
        from ._operator_terms import _LEVEL_COUNTS

        listed = _LEVEL_COUNTS.search(levels)
        counts = [int(c) for c in listed.group(1).split(",")] if listed else []
        dims = [counts[q] if q < len(counts) else 2 for q in qudits]
        listed_alphas = _ANHARMONICITIES.search(levels) if shifts else None
        # A NaN (spelled in hex) selects transition tones and has no energy.
        alphas = (
            [
                0.0 if c.strip().startswith("0x") else float(c)
                for c in listed_alphas.group(1).split(",")
            ]
            if listed_alphas
            else []
        )
        spectra = _spectra.attribute(target, qudits, dims, shifts, alphas)
        if spectra:
            attrs.append(spectra)
    if couplings:
        strengths = [c.strength_hz for c in couplings]
        if None in strengths:
            raise _unmeasured(
                target,
                [
                    i
                    for i, c in enumerate(target.couplings)
                    if c.strength_hz is None and active.issuperset(c.qudits)
                ],
                "simulating needs the strength of every coupling of the program's qudits",
                "give the strength in Hz, or leave those qudits out of the program",
            )
        pairs = ", ".join(f"{c.qudits[0]}, {c.qudits[1]}" for c in couplings)
        attrs.append(f"pulse.coupling_pairs = array<i64: {pairs}>")
        attrs.append("pulse.coupling_strength_hz = " + _f64_array(strengths))
    else:
        attrs += _NO_COUPLINGS
    system = (
        f"qudit_frequency_hz = [{', '.join(frequencies)}], {levels}{levels and ', '}"
        f"t1_ns = [{', '.join(_f64_literal(v) for v in t1_ns)}], "
        f"t2_ns = [{', '.join(_f64_literal(v) for v in t2_ns)}], "
        f"drive_scale_rad_per_ns = [{', '.join(_f64_literal(v) for v in drive_scales)}]"
    )
    residual = target.residual_zz
    if residual:
        residual = list(compress(residual, map(active.issuperset, map(_QUDITS, residual))))
    if residual:
        if target._levels_zz:
            terms = _levels_terms(target, residual, levels)
        else:
            terms = ", ".join(
                f"#pulse.static_term<zz, qudits = [{x.qudits[0]}, {x.qudits[1]}], "
                f"rate_hz = {_f64_literal(x.rate_hz)}>"
                for x in residual
            )
        system += f", static_terms = [{terms}]"
    if target.readout_crosstalk:
        attrs += _crosstalk_attributes(target, active, module)
    else:
        attrs += _NO_CROSSTALK
    return f"{', '.join(attrs)}, pulse.quantum_system = #pulse.quantum_system<{system}>"


def _levels_terms(target: Any, residual: list[Any], levels: str) -> str:
    """The static terms of *residual*, the simulated ``ResidualZZ`` entries of
    *target*, some of which name levels; an entry that names a level the
    simulation does not keep is refused. *levels* holds the fields
    ``_level_attributes`` writes, the first of them ``level_counts`` (a
    qudit has 2 levels without it, as in the lowering)."""
    counts = levels.partition("level_counts = [")[2].partition("]")[0]
    by_index = [int(n) for n in counts.split(", ")] if counts else []
    terms = []
    for x in residual:
        (a, b), rate = x.qudits, _f64_literal(x.rate_hz)
        if x.levels is None:
            terms.append(f"#pulse.static_term<zz, qudits = [{a}, {b}], rate_hz = {rate}>")
            continue
        i, j = x.levels
        for q, level in ((a, i), (b, j)):
            kept = by_index[q] if q < len(by_index) else 2
            if level >= kept:
                index = next(k for k, y in enumerate(target.residual_zz) if y is x)
                raise InvalidValueError(
                    f"residual_zz[{index}] of {target.name!r} couples level {level} of qudit "
                    f"{q}, which is simulated with {kept} levels; simulate it with "
                    f"levels={{{q}: {level + 1}}} or more"
                )
        terms.append(
            f"#pulse.static_term<zz, qudits = [{a}, {b}], levels = [{i}, {j}], rate_hz = {rate}>"
        )
    return ", ".join(terms)


# What simulate asks a description for: a description whose qudits state
# their decay per transition has its own (quantum_systems._decay).
_Description._simulation_attributes = _target_attributes  # type: ignore[attr-defined]


def _crosstalk_attributes(target: Any, active: set[int], module: Any = None) -> list[str]:
    """The module attributes of *target*'s readout crosstalk between the
    simulated qudits *active*: ``pulse.crosstalk_pairs`` (the qudit read
    out, the one shifted, and how many shifts by level follow),
    ``pulse.crosstalk_chi_hz`` and ``pulse.readout_resonators`` (per qudit
    read out: index, dispersive shift, linewidth, resonator frequency, 1 if
    it is given (else the resonator is at the tone), photons at an envelope
    of 1). A qudit whose resonator an entry names needs
    a ``DispersiveReadout`` with its ``dispersive_shift_hz`` and
    ``linewidth_hz`` when the program reads it out (a readout of it in
    *module*, the program's module, in any branch); an entry of a qudit
    without one that the program does not read out lowers nothing."""

    pairs: list[int] = []
    chis: list[float] = []
    resonators: dict[int, list[float]] = {}
    # The qudits the program reads out, when needed; and the qudits it does
    # not read out, without a resonator to model.
    read_out: set[int] | None = None
    unread: set[int] = set()
    for i, entry in enumerate(target.readout_crosstalk):
        z, d = entry.resonator_of, entry.qudit
        if z not in active or d not in active or z in unread:
            continue
        if z not in resonators:
            resonator = _resonator(target, z)
            if resonator is None:
                if module is not None:
                    if read_out is None:
                        read_out = _read_out(module)
                    if z not in read_out:
                        unread.add(z)
                        continue
                _refuse_resonator(target, z, d, i)
            resonators[z] = resonator
        chi = entry.chi_hz if entry.chi_hz.__class__ is tuple else (entry.chi_hz,)
        pairs += (z, d, len(chi))
        chis += map(float, chi)
    if not pairs:
        return _NO_CROSSTALK
    return [
        f"pulse.crosstalk_pairs = array<i64: {', '.join(map(str, pairs))}>",
        f"pulse.crosstalk_chi_hz = {_f64_array(chis)}",
        f"pulse.readout_resonators = {_f64_array([v for r in resonators.values() for v in r])}",
    ]


def _resonator(target: Any, z: int) -> list[float] | None:
    """The resonator values of qudit *z* that ``pulse.readout_resonators``
    holds, or None if its readout gives no model of them."""
    from ..quantum_systems.base import DispersiveReadout, _unit_photons

    qudit = target.qudits[z]
    readout = qudit.readout
    # DispersiveReadout._fields, in their order.
    values = readout._values if isinstance(readout, DispersiveReadout) else None
    if values is None or values[1] is None or values[2] is None:
        return None
    return [
        float(z),
        float(values[1]),
        float(values[2]),
        0.0 if values[0] is None else float(values[0]),
        0.0 if values[0] is None else 1.0,
        _unit_photons(qudit),
    ]


def _read_out(module: Any) -> set[int]:
    """The qudits *module* reads out: the qudits of the lines its readouts,
    in any loop or branch, play on (every readout line's, for a readout
    whose line is not known)."""
    lines, nodes = module.site_tree()
    found: set[int] = set()
    stack = [nodes]
    while stack:
        for node in stack.pop():
            kind = node[0]
            if kind in ("readout", "probe"):
                if node[2] >= 0:
                    found.add(lines[node[2]][1])
                else:
                    found.update(q for role, q in lines if role == "readout")
            elif kind == "for":
                stack.append(node[2])
            elif kind == "if":
                stack += (node[1], node[2])
    return found


def _refuse_resonator(target: Any, z: int, d: int, i: int) -> NoReturn:
    """Raise for entry *i*, which shifts qudit *d* by the photons of qudit
    *z*, read out by the program without a model of its resonator."""
    from ..quantum_systems.base import DispersiveReadout

    readout = target.qudits[z].readout
    values = readout._values if isinstance(readout, DispersiveReadout) else None
    if values is None:
        has = "has no readout" if readout is None else f"has a {type(readout).__name__}"
    else:
        missing = [
            n
            for n, v in zip(("dispersive_shift_hz", "linewidth_hz"), values[1:3], strict=True)
            if v is None
        ]
        has = f"gives no {' and no '.join(missing)}"
    raise UnsupportedError(
        f"readout_crosstalk[{i}] shifts qudit {d} by the photons in qudit {z}'s "
        "resonator, which simulating needs as a DispersiveReadout with its "
        f"dispersive_shift_hz and linewidth_hz; qudit {z} {has}"
    )
