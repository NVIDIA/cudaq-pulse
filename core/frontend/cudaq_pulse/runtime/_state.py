# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validation shared by state preparation and kernel maps."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .._errors import InvalidTypeError, InvalidValueError


def _initial_state(
    state: npt.ArrayLike | None, dim: int, name: str = "initial_state"
) -> npt.NDArray[np.complex128]:
    if state is None:
        psi = np.zeros(dim, dtype=np.complex128)
        psi[0] = 1.0
        return psi
    try:
        array = np.asarray(state, dtype=np.complex128)
    except (OverflowError, TypeError, ValueError):
        raise InvalidTypeError(
            f"{name} must contain values convertible to complex numbers"
        ) from None
    if array.shape not in ((dim,), (dim, dim)):
        if name == "state":
            raise InvalidValueError(
                f"the map acts on states of dimension {dim}, got shape {array.shape}"
            )
        raise InvalidValueError(f"{name} must have shape ({dim},) or ({dim}, {dim})")
    if not np.isfinite(array).all():
        raise InvalidValueError(f"{name} must contain only finite values")
    with np.errstate(over="ignore", invalid="ignore"):
        if array.ndim == 1:
            norm = float(np.linalg.norm(array))
            if abs(norm - 1.0) > 1e-9:
                raise InvalidValueError(
                    f"{name} is a state vector with norm {norm:.17g}; it must be 1"
                )
        else:
            trace = np.trace(array)
            if abs(trace - 1.0) > 1e-9:
                raise InvalidValueError(
                    f"{name} is a density matrix with trace {trace}; it must be 1"
                )
            if not np.allclose(array, array.conj().T, atol=1e-9, rtol=0.0):
                raise InvalidValueError(f"{name} density matrix must be Hermitian")
            min_eigenvalue = float(np.linalg.eigvalsh(array).min())
            if min_eigenvalue < -1e-9:
                raise InvalidValueError(
                    f"{name} density matrix must be positive semidefinite; "
                    f"minimum eigenvalue is {min_eigenvalue:.17g}"
                )
    return array
