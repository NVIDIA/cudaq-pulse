# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable bare circuits and dressed mode results from superconducting EDA."""

from __future__ import annotations

import csv
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np

from .._device import QuantumSystem, quantum_system
from .._errors import InvalidValueError
from .base import DispersiveReadout, MicrowaveDrive, PhysicalQudit, ResidualZZ
from .models import TransmonModel

FORMAT = "cudaq-pulse.circuit/1"
__all__ = [
    "FORMAT",
    "import_circuit",
    "load_circuit",
    "palace_matrix",
    "pyepr_circuit",
    "save_circuit",
]

_PLANCK = 6.62607015e-34
_CHARGE = 1.602176634e-19
_HBAR = _PLANCK / (2 * math.pi)
_FLUX_REDUCED = _HBAR / (2 * _CHARGE)
_SYSTEM_OPTIONS = {"attribution", "layout", "control_system", "clock_ghz", "sites", "zones"}


def _invalid(path: str, problem: str) -> InvalidValueError:
    return InvalidValueError(f"{path}: {problem}")


def _object(value: Any, path: str, allowed: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise _invalid(path, "expected an object with string keys")
    if allowed is not None and (unknown := value.keys() - allowed):
        raise _invalid(path, f"unexpected fields {', '.join(sorted(unknown))}")
    return dict(value)


def _items(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise _invalid(path, "expected an array")
    return value


def _name(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise _invalid(path, "expected a nonempty name without leading or trailing spaces")
    return value


def _number(value: Any, path: str, *, minimum: float | None = None) -> float:
    if type(value) not in (int, float):
        raise _invalid(path, "expected a finite number")
    try:
        number = float(value)
    except OverflowError:
        raise _invalid(path, "expected a finite number") from None
    if not math.isfinite(number) or (minimum is not None and number < minimum):
        raise _invalid(
            path, "expected a finite number" if minimum is None else f"expected at least {minimum}"
        )
    return number


def _positive(value: Any, path: str) -> float:
    number = _number(value, path)
    if number <= 0:
        raise _invalid(path, "expected a positive number")
    return number


def _pair(value: Any, path: str) -> tuple[Any, Any]:
    values = _items(value, path)
    if len(values) != 2:
        raise _invalid(path, "expected two entries")
    return values[0], values[1]


def _positive_matrix(value: Any, size: int, path: str) -> np.ndarray:
    rows = _items(value, path)
    if len(rows) != size or any(not isinstance(row, list) or len(row) != size for row in rows):
        raise _invalid(path, f"expected a {size} × {size} matrix in the declared order")
    matrix = np.asarray([[_number(entry, path) for entry in row] for row in rows])
    scale = float(np.max(np.abs(matrix)))
    if scale == 0 or not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12 * scale):
        raise _invalid(path, "expected a symmetric positive definite matrix")
    matrix = matrix / 2 + matrix.T / 2
    try:
        np.linalg.cholesky(matrix / scale)
    except np.linalg.LinAlgError:
        raise _invalid(path, "expected a symmetric positive definite matrix") from None
    return matrix


@dataclass(frozen=True)
class _Mode:
    """Circuit mode identity, measurement role, and loss metadata."""

    id: str
    role: str
    reads: str | None
    t1_us: float
    t2_star_us: float
    quality_factors: dict[str, Any]


@dataclass(frozen=True)
class _Branch:
    """An ordered circuit branch between two named terminals."""

    mode: _Mode
    kind: str
    terminals: tuple[str, str]
    levels: int


@dataclass(frozen=True)
class _Bare:
    """Grounded circuit matrices expressed in branch coordinates."""

    branches: list[_Branch]
    ground: str
    inverse_capacitance: np.ndarray
    inverse_inductance: np.ndarray


@dataclass(frozen=True)
class _DressedMode:
    """Measured mode energies or conditional readout frequencies in Hz."""

    mode: _Mode
    energies: tuple[float, ...] = ()
    conditional_frequencies: tuple[float, float] | None = None


@dataclass(frozen=True)
class _Dressed:
    """A dressed spectrum and the remaining signed Kerr interactions."""

    modes: list[_DressedMode]
    kerr: list[tuple[str, str, float]]


_MODE_FIELDS = {"id", "role", "reads", "t1_us", "t2_star_us", "quality_factors"}


def _quality(value: Any, path: str) -> dict[str, Any]:
    given = _object(value, path, {"loaded", "external"})
    result: dict[str, Any] = {}
    if "loaded" in given:
        result["loaded"] = _positive(given["loaded"], f"{path}.loaded")
    if "external" in given:
        external = _object(given["external"], f"{path}.external")
        result["external"] = {
            _name(port, f"{path}.external"): _positive(q, f"{path}.external.{port}")
            for port, q in external.items()
        }
    return result


def _mode(row: dict[str, Any], path: str) -> _Mode:
    role = row.get("role")
    if role not in ("qudit", "mode", "readout"):
        raise _invalid(f"{path}.role", "expected qudit, mode, or readout")
    if role != "readout" and "reads" in row:
        raise _invalid(f"{path}.reads", "only a readout mode can declare the qudit it reads")
    if role == "readout" and ("t1_us" in row or "t2_star_us" in row):
        raise _invalid(path, "use quality_factors for a readout mode and decay times on its qudit")
    return _Mode(
        _name(row.get("id"), f"{path}.id"),
        role,
        _name(row.get("reads"), f"{path}.reads") if role == "readout" else None,
        _number(row.get("t1_us", 0.0), f"{path}.t1_us", minimum=0.0),
        _number(row.get("t2_star_us", 0.0), f"{path}.t2_star_us", minimum=0.0),
        _quality(row.get("quality_factors", {}), f"{path}.quality_factors"),
    )


def _validate_modes(modes: list[_Mode], path: str) -> None:
    by_id = {mode.id: mode for mode in modes}
    if not modes or len(by_id) != len(modes):
        raise _invalid(path, "provide at least one mode and unique IDs")
    readers = [mode.reads for mode in modes if mode.reads is not None]
    qudits = {mode.id for mode in modes if mode.role == "qudit"}
    if not set(readers) <= qudits or len(readers) != len(set(readers)):
        raise _invalid(path, "each readout must reference a distinct declared qudit")


def _parse_bare(value: Any) -> _Bare:
    bare = _object(
        value,
        "bare",
        {"reference_ground", "terminals", "capacitance_f", "branches", "inductance_h"},
    )
    ground = _name(bare.get("reference_ground"), "bare.reference_ground")
    terminals = [
        _name(value, "bare.terminals") for value in _items(bare.get("terminals"), "bare.terminals")
    ]
    terminal_indices = {terminal: index for index, terminal in enumerate(terminals)}
    if not terminals or ground in terminal_indices or len(terminals) != len(terminal_indices):
        raise _invalid(
            "bare.terminals", "give unique non-ground terminals in grounded Maxwell matrix order"
        )
    cap = _positive_matrix(bare.get("capacitance_f"), len(terminals), "bare.capacitance_f")
    tolerance = 1e-10 * float(np.max(np.abs(cap)))
    if np.any(cap - np.diag(np.diag(cap)) > tolerance) or np.any(cap.sum(axis=1) < -tolerance):
        raise _invalid(
            "bare.capacitance_f", "use a grounded Maxwell matrix with nonpositive off-diagonals"
        )

    branches = []
    for index, entry in enumerate(_items(bare.get("branches"), "bare.branches")):
        path = f"bare.branches[{index}]"
        row = _object(entry, path, _MODE_FIELDS | {"kind", "terminals", "levels"})
        mode = _mode(row, path)
        kind = _name(row.get("kind"), f"{path}.kind")
        if (kind, mode.role) not in (
            ("josephson", "qudit"),
            ("linear", "mode"),
            ("linear", "readout"),
        ):
            raise _invalid(path, "use a Josephson qudit or a linear mode/readout")
        p, n = (
            _name(v, f"{path}.terminals") for v in _pair(row.get("terminals"), f"{path}.terminals")
        )
        if p == n or any(v != ground and v not in terminal_indices for v in (p, n)):
            raise _invalid(f"{path}.terminals", "use distinct declared terminals or ground")
        levels = row.get("levels", 4)
        if type(levels) is not int or levels < 2:
            raise _invalid(f"{path}.levels", "expected an integer of at least two")
        branches.append(_Branch(mode, kind, (p, n), levels))

    _validate_modes([branch.mode for branch in branches], "bare.branches")
    ind = _positive_matrix(bare.get("inductance_h"), len(branches), "bare.inductance_h")
    incidence = np.zeros((len(terminals), len(branches)))
    for i, branch in enumerate(branches):
        for terminal, sign in zip(branch.terminals, (1.0, -1.0), strict=True):
            if terminal != ground:
                incidence[terminal_indices[terminal], i] = sign
        if branch.kind == "josephson" and np.count_nonzero(ind[i]) != 1:
            raise _invalid(
                "bare.inductance_h",
                f"mutual inductance at Josephson branch {branch.mode.id!r} is unsupported",
            )
    if np.linalg.matrix_rank(incidence) != len(branches):
        raise _invalid("bare.branches", "branch fluxes must be independent; reduce loops first")
    # q_node = B q_branch for the modeled branch charges. Ground and the
    # passive conductors carry no independent charge coordinate.
    inverse_capacitance = incidence.T @ np.linalg.solve(cap, incidence)
    inverse_inductance = np.linalg.inv(ind)
    if not np.isfinite(inverse_capacitance).all() or not np.isfinite(inverse_inductance).all():
        raise _invalid("bare", "matrix inverses are outside the supported numerical range")
    return _Bare(branches, ground, inverse_capacitance, inverse_inductance)


def _parse_dressed(value: Any) -> _Dressed:
    dressed = _object(value, "dressed", {"modes", "kerr"})
    modes = []
    for index, entry in enumerate(_items(dressed.get("modes"), "dressed.modes")):
        path = f"dressed.modes[{index}]"
        row = _object(entry, path, _MODE_FIELDS | {"energies_hz", "conditional_frequencies_hz"})
        mode = _mode(row, path)
        if mode.role == "readout":
            if "energies_hz" in row:
                raise _invalid(path, "use only conditional frequencies for a folded readout")
            frequency_path = f"{path}.conditional_frequencies_hz"
            f0, f1 = _pair(row.get("conditional_frequencies_hz"), frequency_path)
            modes.append(
                _DressedMode(
                    mode,
                    conditional_frequencies=(
                        _positive(f0, frequency_path),
                        _positive(f1, frequency_path),
                    ),
                )
            )
        else:
            if "conditional_frequencies_hz" in row:
                raise _invalid(path, "only a readout takes conditional frequencies")
            energy_path = f"{path}.energies_hz"
            energies = tuple(
                _number(e, energy_path) for e in _items(row.get("energies_hz"), energy_path)
            )
            if (
                len(energies) < 2
                or energies[0] != 0
                or any(b <= a for a, b in zip(energies, energies[1:], strict=False))
            ):
                raise _invalid(energy_path, "use increasing energies in Hz, starting at zero")
            modes.append(_DressedMode(mode, energies))

    _validate_modes([item.mode for item in modes], "dressed.modes")
    oscillator_ids = {item.mode.id for item in modes if item.energies}
    kerr = []
    seen = set()
    for index, entry in enumerate(_items(dressed.get("kerr", []), "dressed.kerr")):
        path = f"dressed.kerr[{index}]"
        row = _object(entry, path, {"modes", "rate_hz"})
        a, b = (_name(v, f"{path}.modes") for v in _pair(row.get("modes"), f"{path}.modes"))
        pair = tuple(sorted((a, b)))
        if a == b or not {a, b} <= oscillator_ids or pair in seen:
            raise _invalid(
                f"{path}.modes", "use a unique pair of distinct retained modes for dressed Kerr"
            )
        seen.add(pair)
        kerr.append((a, b, _number(row.get("rate_hz"), f"{path}.rate_hz")))
    return _Dressed(modes, kerr)


def _parse(document: Mapping[str, Any]) -> tuple[str, dict[str, Any], _Bare | _Dressed]:
    data = _object(document, "circuit", {"format", "name", "kind", "provenance", "bare", "dressed"})
    if data.get("format") != FORMAT:
        raise _invalid("circuit.format", f"expected {FORMAT}")
    name = _name(data.get("name"), "circuit.name")
    provenance = _object(data.get("provenance"), "circuit.provenance")
    _name(provenance.get("source"), "circuit.provenance.source")
    try:
        provenance = json.loads(json.dumps(provenance, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise _invalid("circuit.provenance", "expected portable JSON values") from error

    kind = data.get("kind")
    if kind == "bare" and "dressed" not in data:
        return name, provenance, _parse_bare(data.get("bare"))
    if kind == "dressed" and "bare" not in data:
        return name, provenance, _parse_dressed(data.get("dressed"))
    raise _invalid("circuit.kind", "choose exactly one matching bare or dressed representation")


@dataclass(frozen=True)
class _Spectrum:
    """Local eigenenergies and operators exposed to the spectrum importer."""

    id_str: str
    energies: np.ndarray
    operators: dict[str, np.ndarray]
    truncated_dim: int

    def eigenvals(self, evals_count: int) -> np.ndarray:
        return self.energies[:evals_count]

    def matrixelement_table(self, operator: str, evals_count: int) -> np.ndarray:
        return self.operators[operator][:evals_count, :evals_count]


@dataclass(frozen=True)
class _Term:
    """One product of two local circuit operators with a coupling in Hz."""

    g_strength: float
    operator_list: tuple[tuple[int, str], tuple[int, str]]


def _bare_spectrum(
    branch: _Branch, inverse_c: float, inverse_l: float
) -> tuple[_Spectrum, float, float]:
    levels = max(3, branch.levels)
    if branch.kind == "josephson":
        ncut = max(30, levels)
        charges = np.arange(-ncut, ncut + 1, dtype=float)
        ec = _CHARGE**2 * inverse_c / (2 * _PLANCK)
        ej = _FLUX_REDUCED**2 * inverse_l / _PLANCK
        off_diagonal = -0.5 * ej * np.ones(charges.size - 1)
        hamiltonian = (
            np.diag(4 * ec * charges**2) + np.diag(off_diagonal, 1) + np.diag(off_diagonal, -1)
        )
        energies, vectors = np.linalg.eigh(hamiltonian)
        vectors = vectors[:, :levels]
        charge = vectors.T @ (charges[:, None] * vectors)
        return (
            _Spectrum(branch.mode.id, energies[:levels], {"n_operator": charge}, branch.levels),
            2 * _CHARGE,
            0.0,
        )

    impedance = math.sqrt(inverse_c / inverse_l)
    frequency = math.sqrt(inverse_c) * math.sqrt(inverse_l) / (2 * math.pi)
    lower = np.diag(np.sqrt(np.arange(1.0, levels)), 1)
    charge = 1j * (lower.T - lower)
    flux = lower + lower.T
    spectrum = _Spectrum(
        branch.mode.id,
        frequency * np.arange(levels),
        {
            "n_operator": charge,
            "phi_operator": flux,
        },
        branch.levels,
    )
    return spectrum, math.sqrt(_HBAR / (2 * impedance)), math.sqrt(_HBAR * impedance / 2)


def _metadata(kind: str, mode: _Mode, provenance: dict[str, Any]) -> dict[str, Any]:
    return {
        "circuit": {
            "format": FORMAT,
            "kind": kind,
            "id": mode.id,
            "role": mode.role,
            "quality_factors": mode.quality_factors,
            "provenance": provenance,
        }
    }


def _branch_metadata(branch: _Branch, ground: str, provenance: dict[str, Any]) -> dict[str, Any]:
    fields = _metadata("bare", branch.mode, provenance)["circuit"]
    return {**fields, "terminals": list(branch.terminals), "reference_ground": ground}


def _readout_from_frequencies(f0: float, f1: float, quality: dict[str, Any]) -> DispersiveReadout:
    center = f0 / 2 + f1 / 2
    loaded = quality.get("loaded")
    return DispersiveReadout(
        frequency_hz=center,
        dispersive_shift_hz=(f1 - f0) / 2,
        linewidth_hz=center / loaded if loaded is not None else None,
    )


def _import_bare(
    bare: _Bare, name: str, provenance: dict[str, Any], options: dict[str, Any]
) -> QuantumSystem:
    branches = bare.branches
    indices = {branch.mode.id: i for i, branch in enumerate(branches)}
    spectra, charges, fluxes = zip(
        *(
            _bare_spectrum(
                branch,
                bare.inverse_capacitance[i, i],
                bare.inverse_inductance[i, i],
            )
            for i, branch in enumerate(branches)
        ),
        strict=True,
    )
    terms = []
    for i in range(len(branches)):
        for j in range(i + 1, len(branches)):
            charge_hz = float(bare.inverse_capacitance[i, j] * charges[i] * charges[j] / _PLANCK)
            flux_hz = float(bare.inverse_inductance[i, j] * fluxes[i] * fluxes[j] / _PLANCK)
            if charge_hz:
                terms.append(_Term(charge_hz, ((i, "n_operator"), (j, "n_operator"))))
            if flux_hz:
                terms.append(_Term(flux_hz, ((i, "phi_operator"), (j, "phi_operator"))))
    readouts = {
        i: indices[branch.mode.reads]
        for i, branch in enumerate(branches)
        if branch.mode.reads is not None
    }
    system = QuantumSystem.from_spectrum(
        SimpleNamespace(subsystem_list=spectra, interaction_list=terms),
        name=name,
        energy_unit="Hz",
        resonators={i: "mode" for i, b in enumerate(branches) if b.mode.role == "mode"},
        readouts=readouts,
        t1_us={i: branch.mode.t1_us for i, branch in enumerate(branches)},
        t2_star_us={i: branch.mode.t2_star_us for i, branch in enumerate(branches)},
        **options,
    )
    qudits = dict(system.physical_qudits)
    for index, qudit in qudits.items():
        metadata = {
            **dict(qudit.metadata),
            "circuit": _branch_metadata(branches[index], bare.ground, provenance),
        }
        qudits[index] = qudit.replace(metadata=metadata)
    for r, q in readouts.items():
        readout = qudits[q].readout
        if isinstance(readout, DispersiveReadout):
            loaded = branches[r].mode.quality_factors.get("loaded")
            metadata = dict(qudits[q].metadata)
            metadata["circuit_readout"] = _branch_metadata(branches[r], bare.ground, provenance)
            if loaded is not None and isinstance(readout.frequency_hz, float):
                readout = readout.replace(linewidth_hz=readout.frequency_hz / loaded)
            qudits[q] = qudits[q].replace(metadata=metadata, readout=readout)
    return system.replace(qudits=qudits)


def _import_dressed(
    dressed: _Dressed, name: str, provenance: dict[str, Any], options: dict[str, Any]
) -> QuantumSystem:
    readouts = {
        item.mode.reads: item for item in dressed.modes if item.conditional_frequencies is not None
    }
    indices = {}
    qudits = {}
    for index, item in enumerate(dressed.modes):
        if not item.energies:
            continue
        mode = item.mode
        indices[mode.id] = index
        metadata = _metadata("dressed", mode, provenance)
        readout = None
        measured = readouts.get(mode.id)
        if measured is not None and measured.conditional_frequencies is not None:
            readout = _readout_from_frequencies(
                *measured.conditional_frequencies, measured.mode.quality_factors
            )
            metadata["circuit_readout"] = _metadata("dressed", measured.mode, provenance)["circuit"]
        qudits[index] = PhysicalQudit(
            index,
            item.energies[1],
            mode.t1_us,
            mode.t2_star_us,
            energies_hz=item.energies,
            label=mode.id,
            drive=MicrowaveDrive(),
            readout=readout,
            anharmonicity_hz=item.energies[2] - 2 * item.energies[1]
            if len(item.energies) > 2
            else None,
            metadata=metadata,
        )
    model = TransmonModel(
        levels={i: len(item.energies) for i, item in enumerate(dressed.modes) if item.energies}
    )
    kerr = [ResidualZZ((indices[a], indices[b]), hz) for a, b, hz in dressed.kerr]
    return quantum_system(name=name, qudits=qudits, model=model, residual_zz=kerr, **options)


def import_circuit(document: Mapping[str, Any], /, **system_options: Any) -> QuantumSystem:
    """Convert a bare network or dressed result to a native Pulse quantum system.

    Bare inputs give a grounded Maxwell capacitance matrix in farads, an
    inductance matrix in henries, and the oriented terminal pair of each
    capacitive-coupled Josephson or linear branch. Non-branch conductors are
    held at zero charge. Branch fluxes must be independent. Dressed inputs
    give energies above the ground level, signed Kerr interactions and
    conditional readout frequencies in Hz. Their readout dressing is already
    included, so only the supplied residual Kerr terms are added.

    Options such as ``clock_ghz``, ``layout`` and ``control_system`` configure
    the quantum system. Use its ``as_dict()`` for the normal system export.
    """
    if unknown := system_options.keys() - _SYSTEM_OPTIONS:
        raise _invalid(
            "system options",
            f"unexpected {', '.join(sorted(unknown))}; set physics on the circuit modes",
        )
    name, provenance, model = _parse(document)
    if isinstance(model, _Bare):
        return _import_bare(model, name, provenance, system_options)
    return _import_dressed(model, name, provenance, system_options)


def _unique_json_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise _invalid("circuit", "JSON contains duplicate field names")
    return result


def load_circuit(path: str | Path, /, **system_options: Any) -> QuantumSystem:
    """Load a ``cudaq-pulse.circuit/1`` JSON file as a native quantum system."""
    try:
        data = json.loads(
            Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_json_fields
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise _invalid("circuit", f"cannot read {path!s}: {error}") from error
    return import_circuit(data, **system_options)


def save_circuit(document: Mapping[str, Any], path: str | Path, /) -> None:
    """Validate and write a portable circuit JSON file, retaining its source provenance."""
    _parse(document)
    text = json.dumps(dict(document), allow_nan=False, indent=2, ensure_ascii=False) + "\n"
    Path(path).write_text(text, encoding="utf-8")


def palace_matrix(
    path: str | Path,
    labels: Mapping[int, str],
    /,
    *,
    quantity: Literal["capacitance", "inductance"],
) -> tuple[list[str], list[list[float]]]:
    """Read Palace ``terminal-C.csv`` in F or ``terminal-M.csv`` in H.

    Map the solver's numeric terminal or branch IDs to circuit names. The
    returned names state the order of both axes of the returned matrix. Other
    Palace matrix families, such as mutual or inverse capacitance, are refused.
    """
    quantities = {"capacitance": ("C", "F"), "inductance": ("M", "H")}
    if quantity not in quantities:
        raise _invalid("quantity", "choose capacitance or inductance")
    prefix, unit = quantities[quantity]
    pattern = re.compile(rf"{prefix}\[i\]\[(\d+)\] \({unit}\)")
    field = f"Palace {quantity} matrix"
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            header, *rows = csv.reader(stream)
        columns = [pattern.fullmatch(value.strip()) for value in header[1:]]
        if not header or header[0].strip() != "i" or not columns or any(m is None for m in columns):
            raise _invalid(field, f"expected labeled {prefix}[i][j] columns in {unit}")
        ids = [int(m[1]) for m in columns if m is not None]
        if len(set(ids)) != len(ids) or set(ids) != labels.keys():
            raise _invalid(field, "supply one label for every distinct Palace ID")
        indexed = {int(row[0]): [float(v) for v in row[1:]] for row in rows}
        if len(indexed) != len(rows) or set(indexed) != set(ids):
            raise _invalid(field, "matrix rows must have the same unique IDs as the columns")
        names = [_name(labels[index], field) for index in ids]
        if len(set(names)) != len(names):
            raise _invalid(field, "labels must be unique")
        values = [indexed[index] for index in ids]
        _positive_matrix(values, len(ids), field)
        return names, values
    except InvalidValueError:
        raise
    except (OSError, ValueError, IndexError, csv.Error) as error:
        raise _invalid(field, f"cannot read {path!s}: {error}") from error


def pyepr_circuit(
    result: Mapping[str, Any],
    /,
    *,
    name: str,
    variation: str,
    modes: Mapping[int, Mapping[str, Any]],
    numeric: bool = True,
    version: str | None = None,
) -> dict[str, Any]:
    """Build a dressed artifact from one ``QuantumAnalysis.results[variation]``.

    Pass the position of each selected mode and its artifact fields (``id``,
    ``role``, ``reads`` and optional decay times and ``quality_factors``).
    ``levels`` on a retained mode defaults to three. The imported spectrum
    uses the dressed transition plus the source's self-Kerr; provide explicit
    ``energies_hz`` through the portable format if more levels were measured.
    Quality factors are supplied by port and mode to keep their meaning explicit.
    """
    f_key, chi_key = ("f_ND", "chi_ND") if numeric else ("f_1", "chi_O1")
    frequency = np.asarray(result.get(f_key))
    chi = np.asarray(result.get(chi_key))
    if frequency.ndim != 1 or chi.shape != (len(frequency), len(frequency)):
        raise _invalid(
            "pyEPR result", f"expected one variation with {f_key} and a square {chi_key}"
        )
    if frequency.dtype.kind not in "fciu" or chi.dtype.kind not in "fciu":
        raise _invalid("pyEPR result", "frequencies and Kerr coefficients must be numeric")
    for values in (frequency, chi):
        if not np.isfinite(values).all():
            raise _invalid("pyEPR result", "frequencies and Kerr coefficients must be finite")
        if np.any(np.abs(values.imag) > 1e-9):
            raise _invalid("pyEPR result", "frequency and Kerr imaginary parts must be below 1 mHz")
    if any(type(index) is not int or not 0 <= index < len(frequency) for index in modes):
        raise _invalid("pyEPR modes", "choose valid positions in the result's frequency array")

    # QuantumAnalysis stores frequencies in MHz, and pyEPR's Kerr convention
    # uses positive magnitudes for red shifts. Our energy differences are signed.
    frequency = frequency.real.astype(float) * 1e6
    kerr_hz = -chi.real.astype(float) * 1e6
    if not np.isfinite(frequency).all() or not np.isfinite(kerr_hz).all():
        raise _invalid("pyEPR result", "frequencies and Kerr coefficients must be finite")
    if not np.allclose(kerr_hz, kerr_hz.T, rtol=1e-10, atol=1e-3):
        raise _invalid("pyEPR result", "expected a symmetric Kerr matrix")
    rows = {
        i: _object(row, f"pyEPR modes[{i}]", _MODE_FIELDS | {"levels"}) for i, row in modes.items()
    }
    mode_ids = {i: _mode(row, f"pyEPR modes[{i}]") for i, row in rows.items()}
    _validate_modes(list(mode_ids.values()), "pyEPR modes")
    indices = {mode.id: i for i, mode in mode_ids.items()}
    for i, row in rows.items():
        levels = row.pop("levels", 3)
        measured = mode_ids[i].reads
        if measured is None:
            if type(levels) is not int or levels < 2:
                raise _invalid(f"pyEPR modes[{i}].levels", "expected an integer of at least two")
            row["energies_hz"] = [
                float(n * frequency[i] + n * (n - 1) / 2 * kerr_hz[i, i]) for n in range(levels)
            ]
        else:
            row["conditional_frequencies_hz"] = [
                float(frequency[i]),
                float(frequency[i] + kerr_hz[i, indices[measured]]),
            ]

    interactions = []
    selected = list(rows)
    for position, i in enumerate(selected):
        for j in selected[position + 1 :]:
            rate = float(kerr_hz[i, j])
            a, b = mode_ids[i], mode_ids[j]
            if not rate or a.reads == b.id or b.reads == a.id:
                continue
            if a.reads is not None or b.reads is not None:
                raise _invalid(
                    "pyEPR modes", f"retain {a.id!r} and {b.id!r} as modes to keep their cross-Kerr"
                )
            interactions.append({"modes": [a.id, b.id], "rate_hz": rate})

    provenance = {
        "source": "pyEPR",
        "variation": _name(variation, "variation"),
        "method": "numerical diagonalization" if numeric else "first-order perturbation",
        "mode_indices": indices,
    }
    if version is not None:
        provenance["version"] = _name(version, "version")
    document = {
        "format": FORMAT,
        "name": name,
        "kind": "dressed",
        "provenance": provenance,
        "dressed": {"modes": list(rows.values()), "kerr": interactions},
    }
    _parse(document)
    return document
