# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Seeded trajectory reference for a storage oscillator with photon loss."""

import json
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.ops import expectation  # noqa: F401 - resolved by the kernel tracer
from cudaq_pulse.systems import cat_chain

GOLDEN = Path(__file__).with_name("cpu_trajectory.json")
LARGE_GOLDEN = Path(__file__).with_name("cpu_trajectory_large.json")
COHERENT_GOLDEN = Path(__file__).with_name("cpu_trajectory_coherent.json")
DRIVEN_GOLDEN = Path(__file__).with_name("cpu_trajectory_driven.json")


def centred_population(a):
    return np.diag(np.arange(len(a)) - 1.0)


@pulse.kernel
def decay_with_expectations(storage):
    before = expectation(storage, centred_population)
    wait(get_drive_line(storage), 120 * pulse.ns)
    return before, expectation(storage, centred_population)


def trajectory_oracle():
    system = cat_chain(1).as_dict()
    system["name"] = "trajectory-reference"
    system["model"]["dense_up_to"] = 1
    system["model"]["levels"] = {"0": 3, "1": 2}
    system["qudits"][0].update(t1_us=0.004, t2_star_us=0.008)
    target = pulse.QuantumSystem.from_dict(system)
    program = decay_with_expectations.lower(target.qudits[0])
    shots = 128
    seed = 301
    dt_ns = 0.05
    result = pulse.simulate(
        program, shots_count=shots, seed=seed, dt_ns=dt_ns, initial_state=[0, 1, 0]
    )
    # With no measurement the result has one branch: keeping it keeps the
    # result, keeping nothing is refused.
    kept = result.postselect(lambda _: True)
    assert kept is not result
    np.testing.assert_array_equal(kept.density_matrix, result.density_matrix)
    try:
        result.postselect(lambda _: False)
    except pulse.InvalidValueError as error:
        assert error.location is None
        postselection = {
            "branches": len(result.branches),
            "kept_acceptance": kept.acceptance,
            "rejected": {
                "kind": type(error).__name__,
                "code": getattr(error, "code", None),
                "exact_message": str(error),
            },
        }
    else:
        raise AssertionError("a trajectory result should refuse to keep none of its branches")
    negligible_until_ns = 0.001
    negligible = pulse.simulate(
        program,
        shots_count=shots,
        seed=seed,
        dt_ns=dt_ns,
        initial_state=[0, 1, 0],
        t_end=negligible_until_ns,
    )
    unresolved_at_ns = 1.0
    try:
        pulse.simulate(
            program,
            shots_count=shots,
            seed=seed,
            dt_ns=dt_ns,
            initial_state=[0, 1, 0],
            t_end=unresolved_at_ns,
        )
    except pulse.InvalidValueError as error:
        text = str(error)
        assert "decay on qudit 0" in text
        required = int(text.rsplit("use at least ", 1)[1])
    else:
        raise AssertionError("Python accepted an unresolved trajectory branch")
    return {
        "rare_jump": {
            "negligible_until_ns": negligible_until_ns,
            "allowed_error": negligible.errors[0],
            "unresolved_at_ns": unresolved_at_ns,
            "required_shots": required,
        },
        "system": system,
        "shots": shots,
        "seed": seed,
        "dt_ns": dt_ns,
        "solver": type(result).__name__,
        "postselection": postselection,
        "times_ns": list(result.times_ns),
        "density": [[float(value.real), float(value.imag)] for value in result.density_matrix.flat],
        "values": list(result.returned),
        "counts": list(result.counts),
        "errors": list(result.errors),
    }


def test_seeded_cpu_trajectory_reference_is_reproducible():
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    actual = trajectory_oracle()
    assert actual["solver"] == expected["solver"] == "_TrajectoryResult"
    assert actual["shots"] == expected["shots"]
    assert actual["postselection"] == expected["postselection"]
    for key in ("values", "counts", "errors", "density", "times_ns"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=0.0, atol=1e-10)
    for key, value in actual["rare_jump"].items():
        np.testing.assert_allclose(value, expected["rare_jump"][key], rtol=0.0, atol=1e-10)


@pulse.kernel
def decay_pair(storage, buffer):
    wait(get_drive_line(storage), 40 * pulse.ns)
    wait(get_drive_line(buffer), 40 * pulse.ns)


def large_trajectory_case(levels, *, t_end=None, dense_up_to=128, shots=64):
    system = cat_chain(1).as_dict()
    system["name"] = f"large-trajectory-{levels**2}"
    system["model"]["dense_up_to"] = dense_up_to
    system["model"]["levels"] = {"0": levels, "1": levels}
    system["qudits"][1].update(t1_us=0.001, t2_star_us=0.002)
    target = pulse.QuantumSystem.from_dict(system)
    program = decay_pair.lower(target.qudits[0], target.qudits[1])
    initial = np.zeros(levels * levels)
    initial[levels] = 1
    seed = 301
    dt_ns = 0.1
    result = pulse.simulate(
        program, shots_count=shots, seed=seed, dt_ns=dt_ns, initial_state=initial, t_end=t_end
    )
    try:
        matrix = result.density_matrix
    except pulse.UnsupportedError as error:
        assert "level_populations" in str(error)
        has_density = False
    else:
        assert matrix.shape == (levels**2, levels**2)
        has_density = True
    return {
        "system": system,
        "shots": shots,
        "seed": seed,
        "dt_ns": dt_ns,
        "solver": type(result).__name__,
        "times_ns": list(result.times_ns),
        "dims": list(result.dims),
        "initial_basis": levels,
        "populations": [result.level_populations(qudit) for qudit in result.qudits],
        "has_density": has_density,
    }


def large_trajectory_oracle():
    return {
        "with_density": large_trajectory_case(12),
        "population_only": large_trajectory_case(48, t_end=1e-6),
        "dense": large_trajectory_case(12, t_end=1.0, dense_up_to=512, shots=None),
    }


def test_large_cpu_trajectory_reference_is_reproducible():
    expected = json.loads(LARGE_GOLDEN.read_text(encoding="utf-8"))
    actual = large_trajectory_oracle()
    for key in ("with_density", "population_only", "dense"):
        reference, observed = expected[key], actual[key]
        solver = "SimulationResult" if key == "dense" else "_TrajectoryResult"
        assert observed["solver"] == reference["solver"] == solver
        assert observed["dims"] == reference["dims"]
        np.testing.assert_allclose(
            observed["populations"], reference["populations"], rtol=0, atol=1e-10
        )
        assert observed["times_ns"] == reference["times_ns"]
        assert observed["has_density"] == reference["has_density"] == (key != "population_only")


def coherence_operator(a):
    operator = np.zeros((len(a), len(a)), dtype=complex)
    operator[0, 1] = 2 + 1j
    operator[1, 0] = 1 - 0.5j
    return operator


@pulse.kernel
def coherent_expectation(storage):
    value = expectation(storage, coherence_operator)
    wait(get_drive_line(storage), 1 * pulse.ns)
    return value


def coherent_trajectory_oracle():
    system = cat_chain(1).as_dict()
    system["name"] = "coherent-trajectory-reference"
    system["model"]["dense_up_to"] = 1
    system["model"]["levels"] = {"0": 3, "1": 2}
    target = pulse.QuantumSystem.from_dict(system)
    program = coherent_expectation.lower(target.qudits[0])
    density = np.array([[0.5, -0.5j, 0], [0.5j, 0.5, 0], [0, 0, 0]])
    shots = 128
    result = pulse.simulate(program, shots_count=shots, seed=301, t_end=0, initial_state=density)

    mixed_state = 0.75 * density
    mixed_state[2, 2] = 0.25
    mixed = pulse.simulate(program, shots_count=512, seed=301, t_end=0, initial_state=mixed_state)

    def pair(value):
        return [float(value.real), float(value.imag)]

    return {
        "system": system,
        "shots": shots,
        "seed": 301,
        "mixed_shots": 512,
        "mixed_density": [pair(value) for value in mixed.density_matrix.flat],
        "mixed_initial": [pair(value) for value in mixed_state.flat],
        "density": [pair(value) for value in result.density_matrix.flat],
        "initial": [pair(value) for value in density.flat],
        "value": pair(result.returned),
        "error": pair(result.errors),
        "count": result.counts,
    }


def test_coherent_cpu_trajectory_reference_is_reproducible():
    expected = json.loads(COHERENT_GOLDEN.read_text(encoding="utf-8"))
    actual = coherent_trajectory_oracle()
    for key in ("density", "initial", "value", "error", "count", "mixed_density", "mixed_initial"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=0.0, atol=1e-10)


def pauli_y(a):
    return np.array([[0, -1j], [1j, 0]])


@pulse.kernel
def shaped_drive_expectations(storage):
    line = get_drive_line(storage)
    before = expectation(storage, pauli_y)
    drive(line, gaussian(32 * pulse.ns, 0.25, 8 * pulse.ns))
    return before, expectation(storage, pauli_y)


def driven_trajectory_oracle():
    system = cat_chain(1).as_dict()
    system["name"] = "driven-trajectory-reference"
    system["model"]["dense_up_to"] = 1
    system["model"]["levels"] = {"0": 2, "1": 2}
    system["qudits"][0].update(t1_us=0, t2_star_us=0)
    target = pulse.QuantumSystem.from_dict(system)
    program = shaped_drive_expectations.lower(target.qudits[0])
    shots, seed, dt_ns = 16, 301, 0.05
    result = pulse.simulate(program, shots_count=shots, seed=seed, dt_ns=dt_ns)
    return {
        "system": system,
        "shots": shots,
        "seed": seed,
        "dt_ns": dt_ns,
        "solver": type(result).__name__,
        "times_ns": list(result.times_ns),
        "density": [[float(value.real), float(value.imag)] for value in result.density_matrix.flat],
        "values": list(result.returned),
        "counts": list(result.counts),
        "errors": list(result.errors),
    }


def test_driven_cpu_trajectory_reference_is_reproducible():
    expected = json.loads(DRIVEN_GOLDEN.read_text(encoding="utf-8"))
    actual = driven_trajectory_oracle()
    assert actual["solver"] == expected["solver"] == "_TrajectoryResult"
    assert abs(actual["values"][1]) > 0.1
    for key in ("density", "values", "counts", "errors", "times_ns"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=0.0, atol=1e-10)


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(trajectory_oracle(), sort_keys=True) + "\n", encoding="utf-8")
    LARGE_GOLDEN.write_text(
        json.dumps(large_trajectory_oracle(), sort_keys=True) + "\n", encoding="utf-8"
    )
    COHERENT_GOLDEN.write_text(
        json.dumps(coherent_trajectory_oracle(), sort_keys=True) + "\n", encoding="utf-8"
    )
    DRIVEN_GOLDEN.write_text(
        json.dumps(driven_trajectory_oracle(), sort_keys=True) + "\n", encoding="utf-8"
    )
