# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify calibrated readout IQ and final density through the Python Lab worker."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from .engine_fixture import EngineFixture, read_profile

SYSTEM_PATH = "devices/iq.system.json"
SYSTEM = {
    "format": "cudaq-pulse.system/1",
    "name": "readout-iq",
    "clock_ghz": 2,
    "layout": [0],
    "model": {"kind": "transmon", "levels": {"0": 2}},
    "qudits": [
        {
            "index": 0,
            "frequency_hz": 5e9,
            "anharmonicity_hz": -2e8,
            "t1_us": 0,
            "t2_star_us": 0,
            "drive": {"kind": "drive", "amplitude_scale_rad_per_ns": 1},
            "readout": {
                "kind": "dispersive",
                "frequency_hz": 6e9,
                "dispersive_shift_hz": -2e6,
                "linewidth_hz": 6.3e6,
                "photons_at_unit_amplitude": 1600,
                "efficiency": 0.5,
            },
            "calibrations": [
                {"gate": "readout", "duration_ns": 300, "amplitude": 0.05, "integration_ns": 240}
            ],
        }
    ],
}

PYTHON = """import math
import cudaq_pulse as pulse

@pulse.kernel
def readout_iq(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(20 * pulse.ns, math.pi / 40.0))
    sync(d, r)
    first = readout(r, square(300 * pulse.ns, 0.05))
    if first:
        readout(r, square(300 * pulse.ns, 0.05))
"""

PYTHON_DENSITY = """import cudaq_pulse as pulse

@pulse.kernel
def mixed_density(active, idle, amplitude: float):
    active_line = get_drive_line(active)
    idle_line = get_drive_line(idle)
    drive(active_line, square(20 * pulse.ns, amplitude))
    drive(idle_line, square(20 * pulse.ns, 0.0))
"""


def run(engine, name, shots, iq=None, *, density=False, sampled=False):
    options = {"system_file": SYSTEM_PATH, "controller_export": False}
    if iq is not None:
        options["simulation"] = {"iq": iq, "seed": 11}
    if density:
        options.setdefault("simulation", {})["record_density_matrix"] = True
    if sampled:
        options.setdefault("simulation", {}).update(branches="sampled", seed=13, dt_ns=0.05)
    options.setdefault("simulation", {})["levels"] = 2
    return engine.run_source(
        "python",
        name,
        {
            "path": "routines/readout-iq.py",
            "suggested_path": "",
            "entry": "readout_iq",
            "text": PYTHON,
            "parameters": [],
        },
        shots=shots,
        overrides=options,
    )


def check_mixed_density(engine):
    system_path = "devices/mixed-density.system.json"
    qudit = {
        key: value
        for key, value in SYSTEM["qudits"][0].items()
        if key not in {"readout", "calibrations"}
    }
    engine.call(
        "create_file",
        path=system_path,
        text=json.dumps(
            {
                **SYSTEM,
                "name": "mixed-density",
                "layout": [5, 2],
                "model": {"kind": "transmon", "levels": {"2": 3, "5": 2}},
                "qudits": [{**qudit, "index": carrier} for carrier in (2, 5)],
            }
        ),
    )
    axes = [
        {"name": "amplitude", "label": "Amplitude", "start": 0.0, "stop": math.pi / 40, "count": 2}
    ]
    dimensions = {2: 3, 5: 2}
    run = engine.run_source(
        "python",
        "mixed-density",
        {
            "suggested_path": "routines/mixed-density.py",
            "entry": "mixed_density",
            "text": PYTHON_DENSITY,
            "parameters": [],
        },
        carriers=(0, 1),
        axes=axes,
        overrides={
            "metric_qudit": 5,
            "controller_export": False,
            "system_file": system_path,
            "simulation": {"record_density_matrix": True, "dt_ns": 0.025},
        },
    )
    for index, population in enumerate((0.0, 0.5)):
        point = engine.point(run, index)
        density = engine.artifact_json(run, "density_matrix", index)
        modes = density["modes_fastest_first"]
        assert density["source"] == "direct" and density["dimension"] == 6, density
        assert [mode["carrier"] for mode in modes] == point["simulation_modes"], (point,)
        assert {mode["carrier"]: mode["levels"] for mode in modes} == dimensions, (modes,)
        basis_index = 1 if modes[0]["carrier"] == 5 else modes[0]["levels"]
        matrix = [complex(*cell) for cell in density["row_major"]]
        assert abs(matrix[0] - (1 - population)) < 1e-7, density
        assert abs(matrix[basis_index * 7] - population) < 1e-7, density
        assert abs(matrix[basis_index] - 1j * population) < 1e-7, density
        assert abs(matrix[basis_index * 6] + 1j * population) < 1e-7, density
        assert point["population_qudit"] == 5
        assert abs(point["metrics"]["population"] - population) < 1e-7, point


def check(engine):
    engine.call("create_file", path=SYSTEM_PATH, text=json.dumps(SYSTEM))
    engine.call("create_file", path="routines/readout-iq.py", text=PYTHON)
    recorded = run(engine, "record-iq", 512, True, density=True)
    duplicate = run(engine, "repeat-iq", 512, True)
    artifact = engine.artifact_json(recorded, "iq_samples")
    assert artifact == engine.artifact_json(duplicate, "iq_samples")
    assert artifact["format"] == "pulse-lab.readout-iq/1"
    assert len(artifact["shots"]) == 512
    assert artifact["measurements"] == [
        {"readout": 0, "iteration": [], "qudit": 0, "start_ns": 20.0, "end_ns": 320.0},
        {"readout": 1, "iteration": [], "qudit": 0, "start_ns": 320.0, "end_ns": 620.0},
    ]
    density = engine.artifact_json(recorded, "density_matrix")
    assert density["format"] == "cudaq-pulse.lab.density-matrix/1"
    assert density["source"] == "exact-ensemble"
    assert density["dimension"] == 2 and density["modes_fastest_first"] == [
        {"carrier": 0, "levels": 2}
    ]
    exact_population = engine.point(recorded)["metrics"]["population"]
    wanted = [[1 - exact_population, 0], [0, 0], [0, 0], [exact_population, 0]]
    assert all(
        math.dist(cell, state) < 1e-10
        for cell, state in zip(density["row_major"], wanted, strict=True)
    )
    rows = engine.artifact_json(recorded, "shot_records")
    clusters = {0: [], 1: []}
    skipped = 0
    for shot, levels in zip(artifact["shots"], rows, strict=True):
        assert len(shot) == 2 and shot[0] is not None
        for entry, level in zip(shot, levels, strict=True):
            assert (entry is None) == (level == -1)
            if entry is not None:
                assert entry[2] == level and all(math.isfinite(x) for x in entry[:2])
        assert (shot[1] is None) == (shot[0][2] == 0)
        if shot[1] is None:
            skipped += 1
        clusters[shot[0][2]].append(complex(*shot[0][:2]))
    assert 128 < skipped < 384
    assert all(len(samples) > 128 for samples in clusters.values())
    centers = [
        mean(x.real for x in points) + 1j * mean(x.imag for x in points)
        for points in clusters.values()
    ]
    separation = abs(centers[1] - centers[0])
    assert separation > 1.0
    one = run(engine, "single-iq", 1, True)
    assert len(engine.artifact_json(one, "iq_samples")["shots"]) == 1
    off = run(engine, "omit-iq", 16)
    artifacts = engine.point(off)["artifacts"]
    assert (
        "shot_records" in artifacts
        and "iq_samples" not in artifacts
        and "density_matrix" not in artifacts
    )
    sampled = run(engine, "sampled-density", 1, density=True, sampled=True)
    repeat = run(engine, "repeat-sampled-density", 1, density=True, sampled=True)
    sampled_density = engine.artifact_json(sampled, "density_matrix")
    assert sampled_density["source"] == "sampled-ensemble"
    assert sampled_density == engine.artifact_json(repeat, "density_matrix")
    sampled_point = engine.point(sampled)
    assert sampled_point["record_count"] == sampled_point["branch_count"] == 1
    assert sampled_point["branches"][0]["probability"] == 1
    population = sampled_point["metrics"]["population"]
    assert min(abs(population), abs(population - 1)) < 1e-10
    assert math.dist(sampled_density["row_major"][3], [population, 0]) < 1e-10
    summary = {
        "run": recorded["id"],
        "samples": 512,
        "skipped": skipped,
        "centers": [[x.real, x.imag] for x in centers],
        "cluster_separation": separation,
    }
    check_mixed_density(engine)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--keep", type=Path)
    args = parser.parse_args()
    profile = read_profile(args.profile)
    if args.keep:
        with EngineFixture(args.keep.resolve(), profile) as engine:
            print(json.dumps(check(engine), indent=2))
    else:
        with TemporaryDirectory(prefix="readout-iq-", dir=args.scratch) as directory:
            with EngineFixture(Path(directory).resolve(), profile) as engine:
                print(json.dumps(check(engine), indent=2))


if __name__ == "__main__":
    main()
