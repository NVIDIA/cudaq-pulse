# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qudits whose levels and drive come from the user's own model of them.

A qudit may give its levels' energies (``PhysicalQudit(..., energies_hz=)``)
and the matrix of its drive operator in its eigenbasis
(``Drive(operator=)``), as plain numbers. ``PhysicalQudit.from_spectrum``
asks an object for both. An ``eigensys(evals_count=)`` is used as the common
basis for the energies and operators when available. A source that only
provides ``eigenvals(evals_count=)`` supplies its own eigenbasis tables.
The caller can state the unit, or let the importer read it from the object's
package if it has already been loaded.

Loaded only where a qudit gives either, so that a system of ladders never
loads it.
"""

from __future__ import annotations

import inspect
import math
import numbers
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

from .._errors import InvalidTypeError, InvalidValueError, Problem, _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from .base import PhysicalQudit

    type _Basis = tuple[Any, Any]

# Hz per energy unit, by the name a package's ``get_units()`` gives.
_UNITS = {"GHz": 1.0e9, "MHz": 1.0e6, "kHz": 1.0e3, "Hz": 1.0}
# Relative difference within which two frequencies are the same.
_SAME = 1.0e-9


def as_matrix(given: Any, what: str) -> Any:
    """*given* as a square complex numpy matrix: an array-like, or an object
    that gives one by ``.full()`` (a QuTiP operator), ``.to_numpy()`` (a
    table), or ``.toarray()`` (a sparse operator already in the level basis).
    Native-basis sparse operators are projected before conversion."""
    import numpy as np

    for method in ("full", "to_numpy", "toarray"):
        convert = getattr(given, method, None)
        if callable(convert) and not isinstance(given, np.ndarray):
            given = convert()
            break
    try:
        matrix = np.asarray(given, dtype=np.complex128)
    except (TypeError, ValueError):
        raise InvalidTypeError(
            f"{what} is a matrix (an array-like, or an object with .full(), .to_numpy(), "
            "or .toarray()); "
            f"got {type(given).__name__}"
        ) from None
    _check_square(matrix.shape, what)
    if not np.all(np.isfinite(matrix)):
        raise InvalidValueError(f"{what} has a non-finite entry")
    return matrix


def _check_square(shape: tuple[int, ...], what: str) -> None:
    if len(shape) != 2 or shape[0] != shape[1] or shape[0] < 2:
        dimensions = " x ".join(map(str, shape)) or "scalar"
        raise InvalidValueError(f"{what} is a square matrix of 2 or more levels; got {dimensions}")


def frozen(matrix: Any) -> tuple[tuple[Any, ...], ...]:
    """*matrix* as rows of numbers: floats where it is real, else complex."""
    import numpy as np

    if not np.any(matrix.imag):
        return tuple(tuple(row) for row in matrix.real.tolist())
    return tuple(tuple(row) for row in matrix.tolist())


def drive_operator(given: Any) -> tuple[tuple[Any, ...], ...]:
    """What ``Drive(operator=given)`` holds: a Hermitian matrix as rows of
    numbers."""
    matrix = as_matrix(given, "the drive operator")
    if not _hermitian(matrix):
        raise InvalidValueError(
            "the drive operator is a Hermitian matrix (an observable such as n or phi, in the "
            "qudit's eigenbasis); this one is not"
        )
    return frozen(matrix)


def _hermitian(matrix: Any) -> bool:
    import numpy as np

    return bool(np.allclose(matrix, matrix.conj().T, rtol=0.0, atol=1e-9 * np.abs(matrix).max()))


def neighbour_elements(operator: Any, levels: int) -> list[float]:
    """The sizes of *operator*'s elements between neighbouring levels
    ``(k, k + 1)`` of its first *levels* levels, relative to its 0-1
    element: what the simulator drives a qudit by, as a ladder by
    ``sqrt(k + 1)``."""
    if levels > len(operator):
        raise InvalidValueError(
            f"the drive operator gives {len(operator)} levels, and {levels} are asked for; "
            "give the matrix at as many levels as the qudit is simulated with"
        )
    first = abs(operator[0][1])
    if first == 0.0:
        raise InvalidValueError(
            "the drive operator's 0-1 element is 0: it does not drive the qudit's 0-1 "
            "transition, which its drive scale is the Rabi rate of; give the operator that "
            "drives it (phi_operator for a fluxonium driven by flux, say)"
        )
    return [abs(operator[k][k + 1]) / first for k in range(levels - 1)]


def level_energies(given: Any, index: int) -> tuple[float, ...]:
    """What ``PhysicalQudit(..., energies_hz=given)`` holds: floats, at least
    two, the first 0."""
    try:
        energies = tuple(float(e) for e in given)
    except (TypeError, ValueError):
        raise InvalidTypeError(
            f"energies_hz of qudit {index} are its levels' energies in Hz from its ground "
            f"level, a sequence of numbers; got {type(given).__name__}"
        ) from None
    return energies


def energy_problems(qudit: PhysicalQudit, where: str) -> list[Problem]:
    """The problems with *qudit*'s ``energies_hz``: two or more finite
    numbers from 0, in order, its 0-1 energy its ``frequency_hz`` and its
    level 2 its anharmonicity's."""
    energies = qudit.energies_hz
    assert energies is not None
    path = f"{where}.energies_hz"
    found = []
    if (
        len(energies) < 2
        or energies[0] != 0.0
        or not all(map(math.isfinite, energies))
        or any(b < a for a, b in zip(energies, energies[1:], strict=False))
    ):
        found.append(
            Problem(
                "are not two or more finite energies in Hz from the ground level (0.0), in order",
                path=path,
                value=list(energies),
                fix="give each level's energy in Hz minus the ground level's, lowest first",
            )
        )
        return found
    frequency = qudit.frequency_hz
    if frequency.__class__ is not float or not _same(frequency, energies[1]):
        found.append(
            Problem(
                f"put level 1 at {energies[1]!r} Hz, and frequency_hz is {frequency!r}",
                path=path,
                value=list(energies),
                fix="give frequency_hz as the 0-1 energy, energies_hz[1], in Hz",
            )
        )
    alpha = qudit.anharmonicity_hz
    if len(energies) > 2 and alpha is not None:
        expected = energies[2] - 2.0 * energies[1]
        if not math.isclose(alpha, expected, rel_tol=_SAME, abs_tol=1e-3):
            found.append(
                Problem(
                    f"put level 2 at {energies[2]!r} Hz, an anharmonicity of {expected!r} Hz, "
                    f"and anharmonicity_hz is {alpha!r}",
                    path=path,
                    value=list(energies),
                    fix="give anharmonicity_hz as energies_hz[2] - 2 energies_hz[1], or None",
                )
            )
    return found


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=_SAME, abs_tol=1e-3)


def _spectrum_unit(circuit: Any, unit: str | None, *, argument: str) -> tuple[float, str]:
    """Hz per unit and its name, from an explicit argument, a loaded package, or GHz."""
    if unit is not None:
        choices = ", ".join(_UNITS)
        if not isinstance(unit, str):
            raise InvalidTypeError(f"{argument} must name a frequency unit ({choices})")
        if unit not in _UNITS:
            raise InvalidValueError(f"{argument} must be one of {choices}; got {unit!r}")
        return _UNITS[unit], unit

    root = type(circuit).__module__.partition(".")[0]
    package = sys.modules.get(root)
    units = getattr(package, "get_units", None)
    if callable(units):
        name = str(units())
        if name not in _UNITS:
            raise InvalidValueError(
                f"{root} states its energies in {name!r}; the energies taken are in "
                f"{', '.join(_UNITS)}"
            )
        return _UNITS[name], name
    return _UNITS["GHz"], "GHz"


def _decay_us(
    circuit: Any,
    given: float | None,
    method: str,
    per_us: float,
    name: str,
    basis: _Basis | None,
) -> tuple[float, str]:
    """A decay time in microseconds and where it came from: *given*, else
    ``circuit.<method>()`` in the circuit's time unit (*per_us* of them in a
    microsecond), else 0 (no decay), as when it gives infinity."""
    if given is not None:
        return given, "given"
    ask = getattr(circuit, method, None)
    if not callable(ask):
        return 0.0, f"none given and {type(circuit).__name__} has no {method}(): 0 (no decay)"
    try:
        value = float(ask(esys=basis) if basis is not None and _accepts(ask, "esys") else ask())
    except Exception as error:  # noqa: BLE001 - anyone's model
        raise InvalidValueError(
            f"{type(circuit).__name__}.{method}() raised {type(error).__name__}: {error}; "
            f"give {name}= yourself"
        ) from None
    if value == math.inf:
        # No channel of the model limits it.
        return 0.0, f"{method}() gave inf: 0 (no decay)"
    if not math.isfinite(value) or value < 0.0:
        raise InvalidValueError(
            f"{type(circuit).__name__}.{method}() gave {value!r}; give {name}= yourself"
        )
    return value / per_us, f"{method}()"


# The operators a circuit is driven through when ``drive=`` names none, in
# order: the first whose table drives the 0-1 transition is taken.
_DRIVES = ("n_operator", "phi_operator", "sx_operator")


def _accepts(callback: Any, keyword: str) -> bool:
    try:
        parameters = inspect.signature(callback).parameters
    except (TypeError, ValueError):
        return False
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        or (p.name == keyword and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY))
        for p in parameters.values()
    )


def _table(circuit: Any, operator: str, levels: int, basis: _Basis | None) -> tuple[Any, str]:
    """The matrix of *circuit*'s *operator* in its eigenbasis at *levels*
    levels, and where it came from."""
    name = type(circuit).__name__
    table = getattr(circuit, "matrixelement_table", None)
    method = getattr(circuit, operator, None)
    shared_table = basis is not None and callable(table) and _accepts(table, "evecs")
    if callable(table) and (shared_table or basis is None or not callable(method)):
        try:
            kwargs = {"evecs": basis[1]} if shared_table and basis is not None else {}
            matrix = table(operator, evals_count=levels, **kwargs)
            return matrix, f"matrixelement_table({operator!r})"
        except NotImplementedError:
            # scqubits Oscillator implements eigensys() but has no table.
            pass
        except Exception as error:  # noqa: BLE001 - anyone's model
            raise InvalidValueError(
                f"{name}.matrixelement_table({operator!r}) could not provide an operator in "
                f"the eigenbasis: {type(error).__name__}: {error}; "
                "supply the eigenbasis matrix explicitly"
            ) from None
    if not callable(method):
        raise InvalidValueError(
            f"the drive operator {operator!r} of {name} has no matrixelement_table and "
            f"{name} has no method {operator}(); its operators are "
            f"{', '.join(_operators(circuit)) or 'none named *_operator'}"
        )
    try:
        made = method()
    except Exception as error:  # noqa: BLE001 - anyone's model
        raise InvalidValueError(
            f"{name}.{operator}() raised {type(error).__name__}: {error}"
        ) from None
    return (
        _transform_operator(circuit, made, levels, basis),
        f"{operator}() transformed by eigensys()",
    )


def _operators(circuit: Any) -> list[str]:
    return [m for m in dir(circuit) if m.endswith("_operator") and not m.startswith("_")]


def _node_charges(circuit: Any) -> list[str]:
    """The charges of a circuit of several nodes, by node: ``n1_operator``,
    ``n_2_operator`` and the like."""
    charges = []
    for m in _operators(circuit):
        digits = m[1:-9].lstrip("_")
        if m[0] == "n" and digits.isdigit():
            charges.append((int(digits), m))
    return [m for _, m in sorted(charges)]


def _default_drive(circuit: Any, levels: int, basis: _Basis | None) -> tuple[Any, str]:
    """The drive operator of a circuit given no ``drive=``: the first of
    ``_DRIVES``, then of its node charges (``n1_operator``, ...), whose table
    drives its 0-1 transition, else ``a + a^dagger`` of its
    ``annihilation_operator``."""
    name = type(circuit).__name__
    tried = []
    for operator in (*_DRIVES, *_node_charges(circuit), "annihilation_operator"):
        try:
            table, source = _table(circuit, operator, levels, basis)
            matrix = as_matrix(table, f"{name}.{operator}")[:levels, :levels]
        except (InvalidTypeError, InvalidValueError):
            continue
        if operator == "annihilation_operator":
            matrix, source = matrix + matrix.conj().T, f"a + a^dagger of {source}"
        # A 0-1 element a millionth of the largest is a selection rule's
        # zero left by the eigensolver.
        if abs(matrix[0, 1]) > 1e-6 * float(abs(matrix).max()):
            return matrix, source
        tried.append(f"{operator} (its 0-1 element is 0)")
    raise InvalidValueError(
        f"from_spectrum found no operator of {name} that drives its 0-1 transition"
        + (f" among {', '.join(tried)}" if tried else "")
        + f"; give drive= the name of one ({', '.join(_operators(circuit)) or 'it names none'})"
        " or its matrix in the eigenbasis"
    )


def _ordered_energies(given: Any, levels: int, source: str) -> Any:
    import numpy as np

    raw = np.asarray(given)
    if np.iscomplexobj(raw):
        raise InvalidValueError(f"{source} must give real energies")
    values = np.asarray(raw, dtype=float)
    if values.shape != (levels,):
        raise InvalidValueError(
            f"{source} gave energies with shape {values.shape}, expected ({levels},)"
        )
    if not np.all(np.isfinite(values)) or np.any(values[1:] < values[:-1]):
        raise InvalidValueError(
            f"{source} must give finite energies in ascending order to match the operator basis"
        )
    return values


def _eigenbasis(circuit: Any, levels: int) -> _Basis | None:
    eigensys = getattr(circuit, "eigensys", None)
    if not callable(eigensys):
        return None

    import numpy as np

    source = f"{type(circuit).__name__}.eigensys(evals_count={levels})"
    energies, eigenvectors = eigensys(evals_count=levels)
    values = _ordered_energies(energies, levels, source)
    vectors = _vectors(eigenvectors)
    if vectors.ndim == 2 and vectors.shape[0] < levels:
        raise InvalidValueError(
            f"{source} has a {vectors.shape[0]}-dimensional native basis and needs {levels} levels"
        )
    if (
        vectors.ndim != 2
        or vectors.shape[1] != levels
        or not np.all(np.isfinite(vectors))
        or not np.allclose(vectors.conj().T @ vectors, np.eye(levels), rtol=0.0, atol=1e-8)
    ):
        raise InvalidValueError(
            f"{source} must give {levels} finite orthonormal eigenvector columns"
        )
    return values, vectors


def from_spectrum(
    cls: type,
    index: int,
    circuit: Any,
    levels: int,
    drive: Any,
    t1_us: float | None,
    t2_star_us: float | None,
    fields: dict[str, Any],
    *,
    energy_unit: str | None,
    basis: _Basis | None = None,
) -> Any:
    """``PhysicalQudit.from_spectrum``: see there."""
    from .base import Drive, MicrowaveDrive

    if levels.__class__ is not int or levels < 2:
        raise InvalidValueError(f"levels is an int, 2 or more; got {levels!r}")
    name = type(circuit).__name__
    if basis is None:
        basis = _eigenbasis(circuit, levels)
    scale, unit = _spectrum_unit(circuit, energy_unit, argument="energy_unit")
    if basis is None:
        eigenvals = getattr(circuit, "eigenvals", None)
        if not callable(eigenvals):
            raise InvalidTypeError(
                f"from_spectrum asks the circuit for eigensys(evals_count=...) or "
                f"eigenvals(evals_count=...), which a {name} does not have"
            )
        spectrum = f"eigenvals(evals_count={levels})"
        values = _ordered_energies(eigenvals(evals_count=levels), levels, f"{name}.{spectrum}")
    else:
        spectrum = f"eigensys(evals_count={levels})"
        values = basis[0]
    energies = ((values - values[0]) * scale).tolist()
    if drive is None:
        matrix, drive_source = _default_drive(circuit, levels, basis)
    elif isinstance(drive, str):
        table, drive_source = _table(circuit, drive, levels, basis)
        matrix = as_matrix(table, f"the drive operator of {name}")
    else:
        matrix, drive_source = as_matrix(drive, f"the drive operator of {name}"), "given"
    if matrix.shape[0] < levels:
        raise InvalidValueError(
            f"the drive operator of {name} gives {matrix.shape[0]} levels, and levels is {levels}"
        )
    matrix = matrix[:levels, :levels]
    per_us = scale * 1.0e-6
    t1, t1_source = _decay_us(circuit, t1_us, "t1_effective", per_us, "t1_us", basis)
    t2, t2_source = _decay_us(circuit, t2_star_us, "t2_effective", per_us, "t2_star_us", basis)
    given_drive = fields.pop("drive", None)
    if given_drive is None:
        made_drive: Drive = MicrowaveDrive(operator=matrix)
    else:
        made_drive = given_drive.replace(operator=matrix)
    module = type(circuit).__module__
    package = sys.modules.get(module.partition(".")[0])
    record: dict[str, Any] = {
        "class": f"{module}.{type(circuit).__qualname__}",
        "version": str(getattr(package, "__version__", "")),
        "energy_unit": unit,
        "levels": levels,
        "energies_hz": spectrum,
        "drive_operator": drive_source,
        "t1_us": t1_source,
        "t2_star_us": t2_source,
    }
    if "tuning" not in fields:
        tuning = _flux_tuning(circuit, scale)
        if tuning is not None:
            fields["tuning"] = tuning
            record["tuning"] = tuning.source
    metadata = dict(fields.pop("metadata", None) or {})
    metadata["from_spectrum"] = record
    alpha = energies[2] - 2.0 * energies[1] if levels > 2 else None
    return cls(
        index,
        energies[1],
        t1,
        t2,
        anharmonicity_hz=alpha,
        energies_hz=energies,
        drive=made_drive,
        metadata=metadata,
        **fields,
    )


def _flux_tuning(circuit: Any, scale: float) -> Any:
    """The ``FluxTuning`` of a circuit that states an asymmetric SQUID
    transmon (``EJmax``, ``EC``, ``d`` and ``flux``, at offset charge 0),
    so its coupling line moves it; else None."""
    from .tuning import FluxTuning

    values = [getattr(circuit, name, None) for name in ("EJmax", "EC", "d", "flux")]
    if any(not isinstance(v, numbers.Real) for v in values) or getattr(circuit, "ng", 0.0) != 0.0:
        return None
    ej_max, ec, asymmetry, flux = (float(v) for v in values)  # type: ignore[arg-type]
    # The circuit is periodic and even in flux: idle at the equal point in
    # [0, 1/2].
    idle = flux % 1.0
    idle = min(idle, 1.0 - idle)
    return FluxTuning(
        ec_hz=ec * scale,
        ej_max_hz=ej_max * scale,
        asymmetry=abs(asymmetry),
        idle_flux=idle,
        source=f"{type(circuit).__qualname__}: EJmax, EC, d, flux",
    )


def has_spectrum(qudit: Any) -> bool:
    """Whether *qudit* gives its own energies or drive operator."""
    from .base import _SCALED_DRIVES

    drive = qudit.drive
    return qudit.energies_hz is not None or (
        drive.__class__ in _SCALED_DRIVES and drive.operator is not None
    )


def spectra_of(qudits: Mapping[int, Any]) -> list[int]:
    """The indices of *qudits* that give their own energies or drive operator."""
    return [i for i, q in qudits.items() if has_spectrum(q)]


def matrix_data(matrix: tuple[tuple[Any, ...], ...]) -> Any:
    """*matrix* (rows of numbers) as a system file holds it: rows of floats,
    or ``{"real": rows, "imag": rows}`` for a complex one."""
    if all(v.__class__ is float for row in matrix for v in row):
        return [list(row) for row in matrix]
    return {
        "real": [[complex(v).real for v in row] for row in matrix],
        "imag": [[complex(v).imag for v in row] for row in matrix],
    }


def matrix_from_data(data: Any) -> Any:
    """A matrix as ``matrix_data`` writes it, as nested lists of numbers."""
    if isinstance(data, Mapping) and set(data) == {"real", "imag"}:
        real, imag = data["real"], data["imag"]
        try:
            return [
                [complex(r, i) for r, i in zip(rr, ii, strict=True)]
                for rr, ii in zip(real, imag, strict=True)
            ]
        except (TypeError, ValueError):
            raise InvalidValueError(
                "a complex matrix is written as {real: rows, imag: rows} of the same shape"
            ) from None
    return data


# ── A whole device ───────────────────────────────────────────────────────────


def _in_eigenbasis(
    subsystem: Any, operator: Any, levels: int, basis: _Basis | None
) -> tuple[Any, str]:
    """*operator* of *subsystem*, as an interaction names it, as a matrix in
    the subsystem's eigenbasis at *levels* levels: a name or a method of the
    subsystem (its ``matrixelement_table``, ``_table``), or a matrix in the
    subsystem's own basis, turned by its ``eigensys(evals_count=)``."""
    name = getattr(operator, "__name__", None)
    if isinstance(operator, str) or (
        callable(operator) and getattr(operator, "__self__", None) is subsystem and name
    ):
        table, source = _table(
            subsystem, operator if isinstance(operator, str) else str(name), levels, basis
        )
        matrix = as_matrix(table, source)
        if matrix.shape[0] < levels:
            raise InvalidValueError(
                f"{source} gives {matrix.shape[0]} levels, and the interaction needs {levels}"
            )
        return matrix[:levels, :levels], source
    if callable(operator):
        if basis is not None and _accepts(operator, "energy_esys"):
            matrix = as_matrix(operator(energy_esys=basis), "the interaction operator")
            if matrix.shape != (levels, levels):
                raise InvalidValueError(
                    f"the interaction operator returned shape {matrix.shape}, "
                    f"expected ({levels}, {levels}) from energy_esys"
                )
            return matrix, "an operator evaluated with energy_esys"
        operator = operator()
    matrix = _transform_operator(subsystem, operator, levels, basis)
    return matrix, "a matrix in its own basis, by eigensys()"


def _transform_operator(subsystem: Any, operator: Any, levels: int, basis: _Basis | None) -> Any:
    name = type(subsystem).__name__
    what = f"an operator of {name}"
    if callable(getattr(operator, "toarray", None)):
        matrix = operator
        _check_square(matrix.shape, what)
    else:
        matrix = as_matrix(operator, what)
    if levels > matrix.shape[0]:
        raise InvalidValueError(
            f"{what} has a {matrix.shape[0]}-dimensional native basis and needs {levels} levels"
        )
    if basis is None:
        raise InvalidValueError(
            f"the native-basis operator of {name} requires eigensys(evals_count=...) "
            "to transform it to the eigenbasis"
        )
    _, vectors = basis
    if vectors.shape != (matrix.shape[0], levels):
        raise InvalidValueError(
            f"{name}.eigensys(evals_count={levels}) gave eigenvectors with shape {vectors.shape}, "
            f"expected {levels} columns in the operator's {matrix.shape[0]}-dimensional basis"
        )
    return as_matrix(vectors.conj().T @ (matrix @ vectors), f"{what} in its eigenbasis")


def _vectors(vectors: Any) -> Any:
    import numpy as np

    full = getattr(vectors, "full", None)
    return np.asarray(full() if callable(full) else vectors, dtype=np.complex128)


def _linear(subsystem: Any, energies: tuple[float, ...] | None) -> bool | None:
    """Infer harmonicity without changing the number of imported levels."""
    assert energies is not None
    if len(energies) == 2:
        try:
            extra = _ordered_energies(subsystem.eigenvals(evals_count=3), 3, "eigenvals()")
        except Exception:  # noqa: BLE001 - the source may only have two levels
            return None
        energies = tuple((extra - extra[0]).tolist())
    step = energies[1]
    return all(abs(e - k * step) <= _SAME * step * k for k, e in enumerate(energies))


class _DressedReadout(NamedTuple):
    center_hz: float
    shift_hz: float
    energies_hz: list[float]
    embedding: Any

    def project(self, matrix: Any) -> Any:
        """An operator on the qudit, projected into the retained dressed states."""
        import numpy as np

        return np.einsum("ark,ab,brl->kl", self.embedding.conj(), matrix, self.embedding)


def _dispersive_readout(
    qudit: Any, mode: Any, terms: list[tuple[float, Any, Any]]
) -> _DressedReadout | None:
    """The readout center, half the difference of the two conditional
    frequencies, and the qudit's dressed levels when the resonator is in
    its ground level. Include all ``g Xq Xr`` terms by diagonalizing the pair
    and matching each bare state to its largest dressed overlap."""
    import numpy as np

    eq, er = np.asarray(qudit.energies_hz), np.asarray(mode.energies_hz)
    dq, dr = len(eq), len(er)
    h = np.kron(np.diag(eq), np.eye(dr)) + np.kron(np.eye(dq), np.diag(er))
    h = h.astype(np.complex128)
    for g, xq, xr in terms:
        h += g * np.kron(xq, xr)
    values, vectors = np.linalg.eigh(h)

    rows = [k * dr for k in range(dq)] + [1, dr + 1]
    overlap = np.abs(vectors[rows, :]) ** 2
    indices = np.argmax(overlap, axis=1)
    weights = overlap[np.arange(len(rows)), indices]
    # A label is usable only when a single bare state constitutes a majority
    # of the dressed eigenvector. Strongly hybridized states stay explicit.
    if len(set(indices)) != len(rows) or np.any(weights <= 0.5 + _SAME):
        return None
    dressed = values[indices]
    if np.any(np.diff(dressed[:dq]) < 0):
        return None
    f0 = float(dressed[dq] - dressed[0])
    f1 = float(dressed[dq + 1] - dressed[1])
    phases = vectors[rows[:dq], indices[:dq]]
    embedding = vectors[:, indices[:dq]] * (phases.conj() / np.abs(phases))
    return _DressedReadout(
        (f0 + f1) / 2.0,
        (f1 - f0) / 2.0,
        (dressed[:dq] - dressed[0]).tolist(),
        embedding.reshape(dq, dr, dq),
    )


def _sweep_snapshot(
    sweep: Any, grid: Mapping[str, Any], indices: tuple[int, ...] | None, snapshot: Any
) -> tuple[Any, list[Any], dict[str, Any]]:
    """Select stored reference energies and build an independent model of that point."""
    import numpy as np

    if indices is None or not callable(snapshot):
        raise InvalidValueError(
            "Import a parameter sweep with parameter_indices=(...) and a snapshot factory "
            "that builds a detached model from the selected parameter values."
        )
    if not isinstance(indices, tuple) or len(indices) != len(grid):
        raise InvalidValueError(f"Give one parameter index for each of {', '.join(grid)}")

    parameters: dict[str, int | float] = {}
    for (key, values), index in zip(grid.items(), indices, strict=True):
        if (
            isinstance(index, bool)
            or not isinstance(index, numbers.Integral)
            or not 0 <= index < len(values)
        ):
            raise InvalidValueError(f"Parameter {key!r} needs an index from 0 to {len(values) - 1}")
        value = values[index]
        if not isinstance(value, numbers.Real) or not math.isfinite(value):
            raise InvalidValueError(
                f"The selected value for parameter {key!r} must be finite and real"
            )
        parameters[key] = int(value) if isinstance(value, numbers.Integral) else float(value)

    original = sweep.hilbertspace
    originals = tuple(original.subsystem_list)
    original_terms = tuple(getattr(original, "interaction_list", None) or ())
    try:
        stored = sweep["bare_evals"]
        references = [np.array(stored[i][indices], copy=True) for i in range(len(originals))]
    except (KeyError, IndexError, TypeError, AttributeError) as error:
        raise InvalidValueError(
            "Cannot read bare eigenvalues at the selected parameter point. "
            "Run the sweep before importing it."
        ) from error
    for i, subsystem in enumerate(originals):
        values = references[i]
        levels = values.size
        if levels < 2:
            raise InvalidValueError(
                f"The sweep must store at least two bare energies for subsystem {i}"
            )
        _ordered_energies(values, levels, f"the sweep's bare energies for subsystem {i}")
        scale, _ = _spectrum_unit(subsystem, None, argument="energy_unit")
        references[i] = (values - values[0]) * scale

    try:
        selected = snapshot(dict(parameters))
    except Exception as error:  # noqa: BLE001 - caller's model factory
        raise InvalidValueError(f"The sweep snapshot factory failed: {error}") from error
    selected_subsystems = tuple(getattr(selected, "subsystem_list", None) or (selected,))
    selected_terms = tuple(getattr(selected, "interaction_list", None) or ())
    if (
        selected is original
        or any(new is old for new in selected_subsystems for old in originals)
        or any(new is old for new in selected_terms for old in original_terms)
        or len(selected_subsystems) != len(originals)
        or getattr(selected, "hilbertspace", None) is original
    ):
        raise InvalidValueError(
            "The sweep snapshot must build a detached circuit or HilbertSpace with the same "
            "subsystems in the same order."
        )
    source = type(sweep)
    package = sys.modules.get(source.__module__.partition(".")[0])
    provenance = {
        "class": f"{source.__module__}.{source.__qualname__}",
        "version": str(getattr(package, "__version__", "")),
        "parameter_order": list(grid),
        "parameter_indices": [int(i) for i in indices],
        "parameters": parameters,
    }
    return selected, references, provenance


def system_from_spectrum(
    space: Any,
    name: str,
    levels: Any,
    drive: Any,
    resonators: Any,
    readouts: Any,
    decay: dict[str, Any],
    options: dict[str, Any],
    *,
    energy_unit: str | None,
    coupling_unit: str | None,
    parameter_indices: tuple[int, ...] | None,
    snapshot: Any,
) -> Any:
    """``QuantumSystem.from_spectrum``: see there."""
    from .._device import quantum_system
    from .base import Coupling, DispersiveReadout
    from .models import TransmonModel

    references: list[Any] = []
    provenance: dict[str, Any] = {}
    grid = getattr(space, "param_info", None)
    if (
        isinstance(grid, Mapping)
        and hasattr(space, "hilbertspace")
        and callable(getattr(space, "bare_eigenvals", None))
    ):
        space, references, provenance = _sweep_snapshot(space, grid, parameter_indices, snapshot)
    elif parameter_indices is not None or snapshot is not None:
        raise InvalidValueError("parameter_indices and snapshot apply to a parameter sweep")

    if getattr(space, "subsystem_list", None) is None:
        if hasattr(space, "hilbertspace"):
            # A sweep over a device: read at the parameters its space holds.
            space = space.hilbertspace
        elif callable(getattr(space, "add_interaction", None)):
            # An analysis that makes the space with its interactions.
            space = space.add_interaction()
    subsystems = list(getattr(space, "subsystem_list", None) or [space])
    interactions = list(getattr(space, "interaction_list", None) or [])

    def levels_of(i: int, subsystem: Any) -> int:
        if isinstance(levels, Mapping):
            given = levels.get(i)
        else:
            given = levels
        if given is None:
            given = getattr(subsystem, "truncated_dim", None) or 3
        return int(given)

    def drive_of(i: int) -> Any:
        return drive.get(i) if isinstance(drive, Mapping) else drive

    made = []
    for i, subsystem in enumerate(subsystems):
        made.append(
            PhysicalQuditOf(
                i, subsystem, levels_of(i, subsystem), drive_of(i), decay, energy_unit=energy_unit
            )
        )
    for i, expected in enumerate(references):
        imported = made[i]
        energies = imported.qudit.energies_hz
        assert energies is not None
        overlap = min(len(energies), len(expected))
        pairs = zip(energies[:overlap], expected[:overlap], strict=True)
        if not all(_same(float(a), float(b)) for a, b in pairs):
            raise InvalidValueError(
                f"The snapshot's bare spectrum for subsystem {i} does not match the "
                "selected sweep point. Build it with the supplied parameter values and units."
            )
    # Each interaction as (subsystem a, subsystem b, g in Hz, Xa, Xb).
    terms = []
    coupling_scale, _ = _spectrum_unit(
        subsystems[0],
        coupling_unit if coupling_unit is not None else energy_unit,
        argument="coupling_unit",
    )
    for k, term in enumerate(interactions):
        operators = list(getattr(term, "operator_list", None) or [])
        g = getattr(term, "g_strength", None)
        if len(operators) != 2 or g is None:
            raise InvalidValueError(
                f"interaction_list[{k}] is not a term g Xa Xb of two subsystems (its "
                "operator_list and g_strength); write it as one, or leave it out"
            )
        try:
            strength_value = complex(g)
        except (TypeError, ValueError, OverflowError):
            raise InvalidValueError(
                f"interaction_list[{k}].g_strength must be a finite real scalar; got {g!r}"
            ) from None
        strength_hz = strength_value.real * coupling_scale
        if strength_value.imag != 0.0 or not math.isfinite(strength_hz):
            raise InvalidValueError(
                f"interaction_list[{k}].g_strength must give a finite real strength in Hz; "
                f"got {g!r}. Give a real coefficient and two Hermitian operators"
            )
        (a, xa), (b, xb) = operators
        la, lb = made[a].levels, made[b].levels
        ma = _in_eigenbasis(subsystems[a], xa, la, made[a].basis)[0]
        mb = _in_eigenbasis(subsystems[b], xb, lb, made[b].basis)[0]
        if getattr(term, "add_hc", False):
            raise InvalidValueError(
                f"interaction_list[{k}] adds its Hermitian conjugate (add_hc=True); give it as a "
                "product of two Hermitian operators, as g n_a n_b"
            )
        if not (_hermitian(ma) and _hermitian(mb)):
            raise InvalidValueError(
                f"interaction_list[{k}] must give two Hermitian operators in the "
                "subsystems' eigenbases"
            )
        terms.append((a, b, strength_hz, ma, mb))

    # Each linear mode reads the qudit with the greatest dispersive shift,
    # each qudit by one mode at most. *readouts* ({mode: qudit}) pairs by hand.
    linear = [
        _linear(subsystem, imported.qudit.energies_hz)
        for subsystem, imported in zip(subsystems, made, strict=True)
    ]
    given_pairs = dict(readouts or {})
    partners: dict[int, set[int]] = {}
    for a, b, *_ in terms:
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)
    for r, q in given_pairs.items():
        if r == q or any(
            not isinstance(i, numbers.Integral)
            or isinstance(i, bool)
            or not 0 <= int(i) < len(made)
            for i in (r, q)
        ):
            raise InvalidValueError(
                f"readouts must pair distinct subsystem indices from 0 to {len(made) - 1}; "
                f"got {r!r}: {q!r}"
            )
        if q not in partners.get(r, ()):
            raise InvalidValueError(
                f"readouts pairs subsystem {r} with subsystem {q}, which it does not couple "
                f"to; it couples to subsystems {sorted(partners.get(r, ()))}"
            )
        if linear[r] is False:
            raise InvalidValueError(
                f"readouts pairs subsystem {r}, which is no linear mode; readouts maps "
                "a resonator's subsystem to the qudit's it reads"
            )
        if linear[q] is True or q in given_pairs:
            raise InvalidValueError(
                f"readouts pairs subsystem {r} with subsystem {q}, which is a linear mode "
                "or is already designated as a readout resonator. Choose the qudit it reads"
            )
        linear[r], linear[q] = True, False
    readout_terms: dict[tuple[int, int], list[tuple[float, Any, Any]]] = {}
    for a, b, g, ma, mb in terms:
        for r, q, mr, mq in ((a, b, ma, mb), (b, a, mb, ma)):
            if linear[r] is True and linear[q] is False:
                readout_terms.setdefault((r, q), []).append((g, mq, mr))
    wanted: dict[int, str] = {}
    for i in range(len(made)):
        given = resonators.get(i) if isinstance(resonators, Mapping) else resonators
        if given not in (None, "auto", "readout", "mode"):
            raise InvalidValueError(
                f"resonators gives subsystem {i} {given!r}; a linear mode is a 'readout' "
                "resonator of a qudit it couples to, or a 'mode' of its own"
            )
        if linear[i] is not True:
            if isinstance(resonators, Mapping) and given == "readout":
                raise InvalidValueError(
                    f"cannot identify subsystem {i} as a linear readout mode from its spectrum. "
                    "If only two energies are available, give readouts={resonator: qudit}"
                )
            continue
        if i in given_pairs:
            q = given_pairs[i]
            if given == "mode":
                raise InvalidValueError(
                    f"subsystem {i} is a 'mode' in resonators and reads qudit {q} in readouts; "
                    "give it one of the two"
                )
            given = "readout"
        if given == "readout" and not any(r == i for r, _ in readout_terms):
            raise InvalidValueError(
                f"subsystem {i} is a linear mode coupled to no qudit (subsystems "
                f"{sorted(partners.get(i, ()))}); a readout resonator couples to a qudit: give "
                f"resonators={{{i}: 'mode'}}"
            )
        wanted[i] = "mode" if given == "mode" else ("readout" if given == "readout" else "auto")
    analyses = {}
    for (r, q), pair_terms in readout_terms.items():
        if wanted[r] == "mode" or (r in given_pairs and given_pairs[r] != q):
            continue
        qudit = made[q].qudit
        analysis = _dispersive_readout(qudit, made[r].qudit, pair_terms)
        if analysis is None:
            continue
        if partners[r] == {q}:
            projected = analysis.project(qudit.drive.operator)
            if abs(projected[0, 1]) <= _SAME * abs(projected).max():
                continue
        analyses[r, q] = analysis
    strength = {pair: abs(analysis.shift_hz) for pair, analysis in analyses.items()}
    reads: dict[int, int] = {}  # mode -> the qudit it reads
    read_by: dict[int, int] = {}
    # Each mode's candidate: the qudit given by hand, else the one it couples
    # to most strongly. Where two want one qudit, a mode coupled to it alone
    # (a dedicated readout resonator) wins, then the stronger pair.
    candidate: dict[int, int] = {}
    for (r, q), value in strength.items():
        if wanted.get(r) == "mode":
            continue
        if r in given_pairs:
            candidate[r] = given_pairs[r]
        elif r not in candidate or value > strength[(r, candidate[r])]:
            candidate[r] = q
    ranked = sorted(
        candidate.items(),
        key=lambda pair: (
            pair[0] not in given_pairs,
            len(partners.get(pair[0], ())),
            -strength[pair],
        ),
    )
    for r, q in ranked:
        if q in read_by:
            continue
        reads[r], read_by[q] = q, r
    for i, want in wanted.items():
        if want == "readout" and i not in reads:
            if i not in candidate:
                raise InvalidValueError(
                    f"Cannot identify distinct dispersive states for readout subsystem {i}. "
                    f"Keep it explicit with resonators={{{i}: 'mode'}}."
                )
            raise InvalidValueError(
                f"subsystem {i} is to be a readout resonator, but the qudit it couples to most "
                f"strongly (subsystem {candidate[i]}) is read by subsystem "
                f"{read_by[candidate[i]]} (given by hand, coupled to it alone, or more "
                "strongly); pair them by hand with readouts={resonator: qudit}"
            )
    # Absorb a mode coupled only to the qudit it reads. Preserve original
    # subsystem IDs so authored layout and electronic wiring still address
    # the same physical qudits after absorption.
    folded = {r for r, q in reads.items() if partners[r] == {q}}
    readouts_of: dict[int, Any] = {}
    # A qudit's levels dressed by a readout resonator that is no mode of its
    # own, and the resonator.
    dressed: dict[int, tuple[_DressedReadout, int]] = {}
    through: dict[int, int] = {}  # qudit -> the mode it is read through
    kept = [i for i in range(len(made)) if i not in folded]
    for r, q in reads.items():
        analysis = analyses[r, q]
        readouts_of[q] = DispersiveReadout(
            frequency_hz=analysis.center_hz, dispersive_shift_hz=analysis.shift_hz
        )
        if r in folded:
            dressed[q] = (analysis, r)
        else:
            through[q] = r
    couplings = [
        Coupling(
            (a, b),
            g,
            operator=(
                dressed[a][0].project(ma) if a in dressed else ma,
                dressed[b][0].project(mb) if b in dressed else mb,
            ),
        )
        for a, b, g, ma, mb in terms
        if a not in folded and b not in folded
    ]
    qudits = {}
    for i in kept:
        q = made[i].qudit
        changes: dict[str, Any] = {}
        metadata = {**dict(q.metadata), "subsystem": i}
        if i in through:
            changes["readout"] = readouts_of[i]
            metadata["from_spectrum"] = {
                **dict(metadata.get("from_spectrum", {})),
                "readout": (
                    f"through subsystem {through[i]}, which couples to more than this qudit and "
                    "stays a qudit with all its couplings"
                ),
            }
        elif i in readouts_of:
            changes["readout"] = readouts_of[i]
            analysis, r = dressed[i]
            energies = analysis.energies_hz
            changes["energies_hz"] = energies
            changes["frequency_hz"] = energies[1]
            if len(energies) > 2:
                changes["anharmonicity_hz"] = energies[2] - 2.0 * energies[1]
            changes["drive"] = q.drive.replace(operator=analysis.project(q.drive.operator))
            source = dict(metadata.get("from_spectrum", {}))
            source["energies_hz"] = (
                f"{source.get('energies_hz', 'eigenvals()')}, dressed by its readout "
                f"resonator (subsystem {r}) in its ground level"
            )
            source["drive_operator"] += ", projected into the dressed levels"
            metadata["from_spectrum"] = source
        label = getattr(subsystems[i], "id_str", None)
        if isinstance(label, str) and label:
            changes["label"] = label
        if provenance:
            metadata["from_spectrum"] = {
                **dict(metadata["from_spectrum"]),
                "sweep_point": provenance,
            }
        changes["metadata"] = metadata
        qudits[i] = q.replace(**changes)
    model = TransmonModel(levels={i: made[i].levels for i in kept})
    return quantum_system(name=name, qudits=qudits, couplings=couplings, model=model, **options)


class PhysicalQuditOf:
    """A subsystem of a device as a qudit, with the levels it was taken at."""

    __slots__ = ("qudit", "levels", "basis")

    def __init__(
        self,
        i: int,
        subsystem: Any,
        levels: int,
        drive: Any,
        decay: dict[str, Any],
        *,
        energy_unit: str | None,
    ):
        from .base import PhysicalQudit

        self.levels = levels
        self.basis = _eigenbasis(subsystem, levels)
        t1 = decay["t1_us"]
        t2 = decay["t2_star_us"]
        self.qudit = from_spectrum(
            PhysicalQudit,
            i,
            subsystem,
            levels,
            drive,
            t1.get(i) if isinstance(t1, Mapping) else t1,
            t2.get(i) if isinstance(t2, Mapping) else t2,
            {},
            energy_unit=energy_unit,
            basis=self.basis,
        )
