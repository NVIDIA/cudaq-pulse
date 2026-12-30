# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Simulating qudits that give their own levels and drive operator
(``energies_hz``, ``Drive(operator=)``; ``quantum_systems._spectrum``).

Each qudit is simulated, as a ladder is, in the frame that turns level k at
k times its 0-1 frequency, in the rotating-wave approximation. Its level k
then sits at ``E_k - k f01``, and its drive is its operator's elements
between neighbouring levels relative to the 0-1 one, ``A = sum_k
|D_{k,k+1}| / |D_{01}| |k><k+1|``, in place of the ladder's ``sqrt(k +
1)``: a tone drives ``A + A^dagger``, T1 decays through ``A`` (level k to
k - 1 at ``|A_{k-1,k}|^2 / T1``), an exchange coupling is ``g (A^dagger B
+ A B^dagger)``, and a coupling that states its own operator is called
with ``A`` as the qudit's lowering operator. The levels' phases are those
that make the neighbouring elements positive, as a ladder's are: a
coupling given as two matrices in the qudits' eigenbases is turned into
that basis (``gauged``).

The simulation's attributes carry them as ``pulse.qudit_spectra``, records
of qudit, levels, each level's offset in Hz and each neighbouring element
(``attribute``). The shared operator lowering uses the records for the CPU simulators.
The GPU backend still rejects spectrum models.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from .._errors import _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    import numpy.typing as npt

MARK = "pulse.qudit_spectra = array<f64: "


def operator_of(qudit: Any) -> Any:
    """*qudit*'s own drive operator, or None."""
    from ..quantum_systems.base import _SCALED_DRIVES

    drive = qudit.drive
    return drive.operator if drive.__class__ in _SCALED_DRIVES else None


def phases(operator: Any, levels: int) -> npt.NDArray[np.complex128]:
    """The phases ``u_k`` of the levels that make the neighbouring elements of
    *operator* positive: ``conj(u_k) D_{k,k+1} u_{k+1} >= 0``."""
    u = np.ones(levels, dtype=np.complex128)
    for k in range(levels - 1):
        element = complex(operator[k][k + 1])
        size = abs(element)
        u[k + 1] = u[k] * (element.conjugate() / size if size else 1.0)
    return u


def lowering_of(qudit: Any, levels: int) -> npt.NDArray[np.complex128]:
    """*qudit*'s lowering operator at *levels* levels: its own drive
    operator's neighbouring elements (``_spectrum.neighbour_elements``), else
    the ladder's ``sqrt(k + 1)``."""
    operator = operator_of(qudit)
    if operator is None:
        elements = np.sqrt(np.arange(1, levels, dtype=float))
    else:
        from ..quantum_systems._spectrum import neighbour_elements

        elements = np.asarray(neighbour_elements(operator, levels))
    return np.diag(elements, 1).astype(np.complex128)


def gauged(qudit: Any, matrix: Any, levels: int, what: str) -> npt.NDArray[np.complex128]:
    """*matrix*, an operator of *qudit* in its eigenbasis, at *levels* levels,
    in the basis the simulation takes (``phases``)."""
    from .._errors import InvalidValueError

    given = np.asarray(matrix, dtype=np.complex128)
    if given.shape[0] < levels:
        raise InvalidValueError(
            f"{what} gives {given.shape[0]} levels of qudit {qudit.index}, which is simulated "
            f"with {levels}; give it at {levels} levels or more"
        )
    given = given[:levels, :levels]
    operator = operator_of(qudit)
    if operator is None:
        return given
    u = phases(operator, levels)
    return np.asarray(u.conj()[:, None] * given * u[None, :])


def attribute(
    target: Any,
    qudits: tuple[int, ...],
    dims: Any,
    shifts: dict[int, Any],
    alphas: list[float],
) -> str:
    """``pulse.qudit_spectra`` of the simulated *qudits* (levels *dims*) that
    give their own energies or drive operator at three or more levels, or
    whose levels *shifts* moves (Hz by level, by qudit: left-out qudits
    folded in, ``_operator_terms._fold``); empty if none. Each level k is
    offset from k times the 0-1 frequency the simulation gives the qudit
    (its own, or where couplings to left-out qudits move it). These records
    replace the scalar anharmonicity, so an ordinary ladder includes its
    own ``alphas[q] * k * (k - 1) / 2`` along with any spectator shift."""
    from ..quantum_systems._spectrum import has_spectrum, neighbour_elements

    model = target.model
    records: list[float] = []
    for q, d in zip(qudits, dims, strict=True):
        qudit = target.qudits[q]
        own = d >= 3 and has_spectrum(qudit)
        if not own and q not in shifts:
            continue
        if own:
            energies = model.energies_hz(qudit, d)
            operator = operator_of(qudit)
            offsets = [e - k * energies[1] for k, e in enumerate(energies)]
        else:
            operator = None
            alpha = alphas[q] if q < len(alphas) else 0.0
            offsets = [alpha * (k * (k - 1) / 2) for k in range(d)]
        elements = (
            neighbour_elements(operator, d)
            if operator is not None
            else [math.sqrt(k + 1) for k in range(d - 1)]
        )
        if q in shifts:
            offsets = [o + float(s) for o, s in zip(offsets, shifts[q], strict=True)]
        records += [float(q), float(d)]
        records += offsets
        records += elements
    if not records:
        return ""
    from ._attributes import _f64_array

    return "pulse.qudit_spectra = " + _f64_array(records)
