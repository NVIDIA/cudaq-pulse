# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate dense CPU integration cases from the NumPy propagator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from cudaq_pulse.runtime import _propagate

GOLDEN = Path(__file__).with_name("cpu_simulation.json")
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.diag([1, -1]).astype(complex)
_GROUND = np.diag([1, 0]).astype(complex)


def _complex(values):
    flat = np.asarray(values).ravel()
    return np.stack((flat.real, flat.imag), axis=1).tolist()


def _matrices(rows, dim):
    cells = np.asarray(rows).reshape(-1, 2)
    return (cells[:, 0] + 1j * cells[:, 1]).reshape(-1, dim, dim)


def evolve(case):
    """Run one dense interval with the canonical Python solver."""
    dim = case["dimension"]
    hamiltonian = _matrices(case["hamiltonian"], dim)[0]
    jumps = _matrices(case["collapse_operators"], dim)
    drives = _matrices(case["drive_operators"], dim)
    rho = _matrices(case["initial_density"], dim)[0]
    coefficients = np.asarray(case["amplitudes"])
    dissipator = _propagate.dissipator(jumps, dim, jumps.tobytes())
    if steps := case["steps"]:
        generator = _propagate.liouvillian(hamiltonian, dissipator)
        terms = _propagate.commutators(drives)
        values = coefficients.reshape(len(drives), steps, 3)
        evolution = _propagate.rk4_map(generator, terms, values, case["time_ns"])
    else:
        if coefficients.size:
            hamiltonian = hamiltonian + np.tensordot(coefficients, drives, axes=1)
        generator = _propagate.liouvillian(hamiltonian, dissipator)
        evolution = _propagate.expm(generator * case["time_ns"])
    return _complex(_propagate.apply(evolution, rho))


def _entry(name, hamiltonian, jumps, drives, time, amplitudes, rho, steps=0):
    case = {
        "name": name,
        "dimension": len(hamiltonian),
        "hamiltonian": _complex(hamiltonian),
        "collapse_operators": _complex(jumps),
        "drive_operators": _complex(drives),
        "time_ns": time,
        "steps": steps,
        "amplitudes": np.asarray(amplitudes).ravel().tolist(),
        "initial_density": _complex(rho),
    }
    return {**case, "density": evolve(case)}


def _cases():
    for detuning in (-0.08, 0.0, 0.1):
        for duration in (0.0, 9.0, 83.25):
            yield _entry(
                f"Rabi at detuning {detuning}, duration {duration}",
                detuning * _Z,
                [],
                [_X, _Y],
                duration,
                [0.04, -0.013],
                _GROUND,
            )

    t1, t2 = 72.0, 48.0
    relaxation = np.array([[0, 1 / np.sqrt(t1)], [0, 0]])
    dephasing = np.sqrt((1 / t2 - 0.5 / t1) / 2) * _Z
    rho = np.array([[0.5, 0.5j], [-0.5j, 0.5]])
    for duration in (0.75, 200.0):
        yield _entry(
            f"T1/T2 at duration {duration}",
            np.zeros((2, 2)),
            [relaxation, dephasing],
            [],
            duration,
            [],
            rho,
        )

    rng = np.random.default_rng(43)

    def complex_random(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    def hermitian(shape):
        matrix = complex_random(shape)
        return (matrix + matrix.swapaxes(-1, -2).conj()) / 2

    for dim, steps in ((2, 1), (3, 7), (4, 513)):
        source = complex_random((dim, dim))
        rho = source @ source.T.conj()
        rho /= rho.trace()
        hamiltonian = 0.015 * hermitian((dim, dim))
        jumps = 0.02 * complex_random((2, dim, dim))
        drives = 0.035 * hermitian((2, dim, dim))
        times = 0.05 * (np.arange(steps)[:, None] + np.array([0.0, 0.5, 1.0]))
        coefficients = np.stack((np.cos(times), np.sin(0.5 * times)), axis=0)
        yield _entry(
            f"RK4 on {dim} levels for {steps} steps",
            hamiltonian,
            jumps,
            drives,
            0.05,
            coefficients,
            rho,
            steps,
        )


if __name__ == "__main__":
    rows = [json.dumps(case, separators=(",", ":"), allow_nan=False) for case in _cases()]
    GOLDEN.write_text("[\n" + ",\n".join(rows) + "\n]\n", encoding="utf-8")
