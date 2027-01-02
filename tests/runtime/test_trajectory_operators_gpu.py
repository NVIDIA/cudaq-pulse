# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The trajectory operators give on a GPU what they give in NumPy."""

import numpy as np
import pytest
from cudaq_pulse.runtime._trajectories import _Operators


def _operators(dims):
    """A register with a local term per mode, a two-mode exchange and decay."""

    def lower(d):
        return np.diag(np.sqrt(np.arange(1, d)), 1).astype(np.complex128)

    a, b = (lower(d) for d in dims)
    hamiltonian = [
        (1.0, 0.0, 0, [], [(0, dims[0], a + a.conj().T)]),
        (0.3, 0.0, 0, [], [(0, dims[0], a), (1, dims[1], b.conj().T)]),
    ]
    collapse = [(0.1, 0.0, 0, [], [(1, dims[1], b)])]
    return hamiltonian, collapse


@pytest.mark.gpu
def test_the_operators_on_a_gpu_match_numpy(monkeypatch):
    cupy = pytest.importorskip("cupy")
    from cudaq_pulse.runtime import _trajectories

    # The factors as (mode, matrix) triples, without the program's encoding.
    monkeypatch.setattr(_trajectories, "_on_modes", lambda factors: {m: f for m, _, f in factors})
    dims = (40, 16)
    operators = _Operators(dims, *_operators(dims), 0.0, 1.0)
    rng = np.random.default_rng(1)
    psi = rng.standard_normal((640, 8)) + 1j * rng.standard_normal((640, 8))
    none = np.zeros(0)
    want = operators.apply(psi, none)
    got = operators.on_device(cupy.asarray).apply(cupy.asarray(psi), none)
    np.testing.assert_allclose(cupy.asnumpy(got), want, atol=1e-10)
