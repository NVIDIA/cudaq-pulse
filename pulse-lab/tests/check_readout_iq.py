# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify calibrated readout IQ and final density through both SDK-backed Lab workers."""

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

RUST = """use cudaq_pulse::{BuildError, Kernel, NS, Target, kernel};

#[kernel]
fn readout_iq() {
    let q = qudit(0)?;
    let mut d = drive_line(&q)?;
    let mut r = readout_line(&q)?;
    drive(&mut d, square(NS.checked_scale(20.0)?, std::f64::consts::PI / 40.0)?)?;
    sync(&mut d, &mut r)?;
    let first = readout(&mut r, square(NS.checked_scale(300.0)?, 0.05)?)?;
    if first {
        readout(&mut r, square(NS.checked_scale(300.0)?, 0.05)?)?;
    }
}

pub fn lab_kernel(target: &Target) -> Result<Kernel<'_>, BuildError> {
    readout_iq(target)
}
"""

PYTHON_DENSITY = """import cudaq_pulse as pulse

@pulse.kernel
def mixed_density(active, idle, amplitude: float):
    active_line = get_drive_line(active)
    idle_line = get_drive_line(idle)
    drive(active_line, square(20 * pulse.ns, amplitude))
    drive(idle_line, square(20 * pulse.ns, 0.0))
"""

RUST_DENSITY = """use cudaq_pulse::{BuildError, Kernel, NS, Param, Target, kernel};

#[kernel]
fn mixed_density() {
    let active = qudit(5)?;
    let idle = qudit(2)?;
    let mut active_line = drive_line(&active)?;
    let mut idle_line = drive_line(&idle)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    drive(&mut active_line, square(NS.checked_scale(20.0)?, &amplitude)?)?;
    drive(&mut idle_line, square(NS.checked_scale(20.0)?, 0.0)?)?;
}

pub fn lab_kernel(target: &Target) -> Result<Kernel<'_>, BuildError> {
    mixed_density(target)
}
"""


def run(engine, language, name, shots, iq=None, *, density=False, sampled=False):
    options = {"system_file": SYSTEM_PATH, "controller_export": False}
    if iq is not None:
        options["simulation"] = {"iq": iq, "seed": 11}
    if density:
        options.setdefault("simulation", {})["record_density_matrix"] = True
    if sampled:
        options.setdefault("simulation", {}).update(branches="sampled", seed=13, dt_ns=0.05)
    if language == "python":
        options.setdefault("simulation", {})["levels"] = 2
    else:
        options["level_counts"] = [2]
        if sampled:
            # The base Rust recipe has a flat step. Exercise the editor's nested setting.
            options["dt_ns"] = None
    return engine.run_source(
        language,
        name,
        {
            "path": f"routines/readout-iq.{('py' if language == 'python' else 'rs')}",
            "suggested_path": "",
            "entry": "readout_iq" if language == "python" else "lab_kernel",
            "text": PYTHON if language == "python" else RUST,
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
    for language, source, entry, carriers, options in (
        ("python", PYTHON_DENSITY, "mixed_density", (0, 1), {"metric_qudit": 5}),
        (
            "rust",
            RUST_DENSITY,
            "lab_kernel",
            (5, 2),
            {"population_qudit": 5, "level_counts": [0, 0, 3, 0, 0, 2]},
        ),
    ):
        extension = "py" if language == "python" else "rs"
        run = engine.run_source(
            language,
            "mixed-density",
            {
                "suggested_path": f"routines/mixed-density.{extension}",
                "entry": entry,
                "text": source,
                "parameters": [],
            },
            carriers=carriers,
            axes=axes,
            overrides={
                **options,
                "controller_export": False,
                "system_file": system_path,
                "simulation": {"record_density_matrix": True, "dt_ns": 0.025},
            },
        )
        for index, population in enumerate((0.0, 0.5)):
            point = engine.point(run, index)
            density = engine.artifact_json(run, "density_matrix", index)
            modes = density["modes_fastest_first"]
            assert density["source"] == "direct" and density["dimension"] == 6, (language, density)
            assert [mode["carrier"] for mode in modes] == point["simulation_modes"], (
                language,
                point,
            )
            assert {mode["carrier"]: mode["levels"] for mode in modes} == dimensions, (
                language,
                modes,
            )
            basis_index = 1 if modes[0]["carrier"] == 5 else modes[0]["levels"]
            matrix = [complex(*cell) for cell in density["row_major"]]
            assert abs(matrix[0] - (1 - population)) < 1e-7, (language, density)
            assert abs(matrix[basis_index * 7] - population) < 1e-7, (language, density)
            assert abs(matrix[basis_index] - 1j * population) < 1e-7, (language, density)
            assert abs(matrix[basis_index * 6] + 1j * population) < 1e-7, (language, density)
            assert point["population_qudit"] == 5
            assert abs(point["metrics"]["population"] - population) < 1e-7, (language, point)


def check(engine):
    engine.call("create_file", path=SYSTEM_PATH, text=json.dumps(SYSTEM))
    engine.call("create_file", path="routines/readout-iq.py", text=PYTHON)
    engine.call("create_file", path="routines/readout-iq.rs", text=RUST)
    summaries = {}
    for language in ("python", "rust"):
        recorded = run(engine, language, "record-iq", 512, True, density=True)
        duplicate = run(engine, language, "repeat-iq", 512, True)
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
        if language == "rust":
            assert rows["measurements"] == artifact["measurements"]
            rows = rows["records"]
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
        one = run(engine, language, "single-iq", 1, True)
        assert len(engine.artifact_json(one, "iq_samples")["shots"]) == 1
        off = run(engine, language, "omit-iq", 16)
        artifacts = engine.point(off)["artifacts"]
        assert (
            "shot_records" in artifacts
            and "iq_samples" not in artifacts
            and "density_matrix" not in artifacts
        )
        sampled = run(engine, language, "sampled-density", 1, density=True, sampled=True)
        repeat = run(engine, language, "repeat-sampled-density", 1, density=True, sampled=True)
        sampled_density = engine.artifact_json(sampled, "density_matrix")
        assert sampled_density["source"] == "sampled-ensemble"
        assert sampled_density == engine.artifact_json(repeat, "density_matrix")
        sampled_point = engine.point(sampled)
        assert sampled_point["record_count"] == sampled_point["branch_count"] == 1
        assert sampled_point["branches"][0]["probability"] == 1
        population = sampled_point["metrics"]["population"]
        assert min(abs(population), abs(population - 1)) < 1e-10
        assert math.dist(sampled_density["row_major"][3], [population, 0]) < 1e-10
        if language == "rust":
            rust_replay = run(
                engine, language, "sampled-iq-replay", 128, True, density=True, sampled=True
            )
            bundle = engine.call(
                "export_browser_run",
                id=rust_replay["id"],
                index=0,
                input_revision=rust_replay["input_revision"],
            )
            replay = bundle["recipe"]["routine"]["options"]
            assert (
                bundle["recipe"]["shots"] == 128
                and replay["seed"] == 13
                and replay["dt_ns"] == 0.05
            )
            assert replay["simulation"] == {"branches": "sampled", "record_density_matrix": True}
            assert replay["iq_replay"]["measurements"] == engine.point(rust_replay)["measurements"]
        summaries[language] = {
            "run": recorded["id"],
            "samples": 512,
            "skipped": skipped,
            "centers": [[x.real, x.imag] for x in centers],
            "cluster_separation": separation,
        }
    assert all(
        math.dist(x, y) < 0.3
        for x, y in zip(
            summaries["python"]["centers"],
            summaries["rust"]["centers"],
            strict=True,
        )
    ), summaries
    check_mixed_density(engine)
    return summaries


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
