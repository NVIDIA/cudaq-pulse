# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The checks of a state that ``simulate`` starts from and that a process
map is applied to."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .._errors import InvalidTypeError, InvalidValueError, _hide

if TYPE_CHECKING:
    # Loaded for type checking only: simulating loads no numpy.typing.
    import numpy.typing as npt

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


# The lowest eigenvalue a density matrix may have. A simulation's own
# result has slightly negative ones (fixed-step RK4 at a coarse dt_ns gave
# -1.2e-4, with no warning), and a result is taken back as a start: below
# this, the matrix is not a state.
_LOWEST_EIGENVALUE = -1e-3


class _SharedStart:
    """A start state that several simulations take (the members of a
    sweep, simulated one by one): checked by the first that reads it, then
    taken as checked."""

    __slots__ = ("checked", "state")

    def __init__(self, state: npt.ArrayLike) -> None:
        self.state = state
        self.checked: npt.NDArray[np.complex128] | None = None

    @classmethod
    def made(cls, state: npt.NDArray[np.complex128]) -> _SharedStart:
        """A state a simulation made (a member's state at its first
        measurement), taken as it is."""
        start = cls(state)
        start.checked = state
        return start


def _checked_state(
    state: npt.ArrayLike | _SharedStart | None,
    dim: int,
    name: str = "initial_state",
    eigh: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.complex128]]] | None = None,
) -> npt.NDArray[np.complex128]:
    """*state* as an array: a vector of norm 1, or a Hermitian matrix of
    trace 1 with no eigenvalue below -1e-3, of dimension *dim*; the ground
    state for ``None``. *name* is what the errors call it. A matrix that is
    not diagonal is checked by its eigenvalues: given *eigh*, a list, its
    ``np.linalg.eigh`` is appended to it for a caller that needs it too."""
    if isinstance(state, _SharedStart):
        if state.checked is None or state.checked.shape[0] != dim:
            state.checked = _checked_state(state.state, dim, name, eigh)
        return state.checked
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
        raise InvalidValueError(
            f"{name} must have shape ({dim},) or ({dim}, {dim}), got shape {array.shape}"
        )
    if not np.isfinite(array).all():
        raise InvalidValueError(f"{name} must contain only finite values")
    with np.errstate(over="ignore", invalid="ignore"):
        if array.ndim == 1:
            norm = float(np.linalg.norm(array))
            if abs(norm - 1.0) > 1e-9:
                raise InvalidValueError(
                    f"{name} is a state vector with norm {norm:.17g}; it must be 1"
                )
            return array
        trace = np.trace(array)
        if abs(trace - 1.0) > 1e-9:
            raise InvalidValueError(f"{name} is a density matrix with trace {trace}; it must be 1")
        if not np.allclose(array, array.conj().T, atol=1e-9, rtol=0.0):
            raise InvalidValueError(f"{name} is a density matrix that is not Hermitian; it must be")
        diagonal = np.diagonal(array)
        if not np.any(array - np.diag(diagonal)):
            # Its eigenvalues are its diagonal.
            lowest = float(diagonal.real.min())
        elif eigh is not None:
            weights, vectors = np.linalg.eigh(array)
            eigh.append((weights, vectors))
            lowest = float(weights.min())
        else:
            lowest = float(np.linalg.eigvalsh(array).min())
        if lowest < _LOWEST_EIGENVALUE:
            raise InvalidValueError(
                f"{name} is a density matrix with eigenvalue {lowest:.6g}; it must have "
                f"none below {_LOWEST_EIGENVALUE:g}"
            )
    return array
