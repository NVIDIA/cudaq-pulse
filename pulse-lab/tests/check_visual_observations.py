# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare named observation checkpoints through Python, Rust, and native C ABI simulations."""

import argparse
import copy
import json
import math
import tempfile

from pulselab.visual_program import generate_visual
from pulselab.workspace import WorkspaceError

from .check_native_expectation_stops import READOUT_TIE_BODY, RETURN
from .check_visual_parity import check_pinned_program, materialize
from .engine_fixture import EngineFixture, read_profile

CARRIER = 2
LEVELS = 8
DURATION_NS = 20
AMPLITUDES = (0.025, 0.05)
AXES = [
    {"name": "amplitude", "start": AMPLITUDES[0], "stop": AMPLITUDES[-1], "count": len(AMPLITUDES)}
]
SYSTEM_PATH = "routines/observation-system.json"


def checkpoint(metric, operator):
    return {
        "id": metric,
        "kind": "expectation",
        "carrier": CARRIER,
        "operator": operator,
        "metric": metric,
    }


def drive(operation):
    return {
        "id": operation,
        "kind": "square",
        "channel": "drive",
        "duration_ns": DURATION_NS,
        "amplitude": "amplitude",
    }


def graph():
    return {
        "version": 2,
        "name": "oscillator_observations",
        "profile": "cudaq-pulse-0.35",
        "channels": [{"id": "drive", "kind": "drive", "carrier": CARRIER}],
        "parameters": [{"name": "amplitude", "type": "float", "default": AMPLITUDES[0]}],
        "operations": [
            checkpoint("vacuum_number", "number"),
            checkpoint("vacuum_parity", "parity"),
            drive("displace"),
            checkpoint("driven_number", "number"),
            checkpoint("driven_parity", "parity"),
            {"id": "reverse", "kind": "set_phase", "channel": "drive", "radians": math.pi},
            drive("undisplace"),
            checkpoint("restored_number", "number"),
            checkpoint("restored_parity", "parity"),
        ],
    }


def recipe_for(language, saved):
    options = {"language": language, "system_file": SYSTEM_PATH}
    if language == "python":
        options["simulation"] = {"levels": LEVELS, "dt_ns": 0.025}
    return {
        "version": 1,
        "name": f"Oscillator checkpoints ({language})",
        "target": "oscillator",
        "shots": 1,
        "axes": AXES,
        "routine": {"kind": "visual", "source": saved["path"], "options": options},
    }


def check_invalid_graphs():
    for mutation, expected in [
        ({"profile": "stable"}, "cudaq-pulse-0.35"),
        ({"operations": [checkpoint("population", "number")]}, "already used"),
        (
            {
                "operations": [
                    checkpoint("invalid", "number"),
                    {**checkpoint("invalid", "parity"), "id": "unique"},
                ]
            },
            "already used",
        ),
        (
            {
                "operations": [
                    {
                        "id": "loop",
                        "kind": "repeat",
                        "count": 2,
                        "body": [checkpoint("nested", "parity")],
                    }
                ]
            },
            "main sequence",
        ),
    ]:
        try:
            generate_visual("python", {**graph(), **mutation})
        except ValueError as error:
            assert expected in str(error), error
        else:
            raise AssertionError(f"Invalid observation graph accepted: {mutation}")


def check_invalid_recipes(engine, recipe):
    for changes, sim, expected in [
        ({"backend": "hardware:mock"}, {}, "CPU simulator"),
        ({}, {"backend": "gpu"}, "CPU simulator"),
        ({"shots": 16}, {}, "without sampled shots"),
        ({}, {"shots_count": 1}, "without sampled shots"),
        ({}, {"branches": "sample"}, "exact branches"),
        ({}, {"iq": True}, "exact branches"),
    ]:
        invalid = {**copy.deepcopy(recipe), **changes}
        invalid["routine"]["options"]["simulation"].update(sim)
        try:
            engine.call("create_recipe", path="experiments/invalid.lab.json", recipe=invalid)
        except WorkspaceError as error:
            assert error.code == "observation_simulation" and expected in str(error), error
        else:
            raise AssertionError(f"Invalid observation recipe accepted: {invalid}")


def expected_metrics(amplitude):
    number = (amplitude * DURATION_NS / 2) ** 2
    return {
        "vacuum_number": 0,
        "vacuum_parity": 1,
        "driven_number": number,
        "driven_parity": math.exp(-2 * number),
        "restored_number": 0,
        "restored_parity": 1,
    }


def check_metrics(point, amplitude):
    assert "record_count" not in point and "shot_records" not in point.get("artifacts", {}), point
    row = {}
    for name, expected in expected_metrics(amplitude).items():
        actual = point["metrics"][name]
        assert math.isclose(actual, expected, rel_tol=0, abs_tol=1e-8), (name, actual, expected)
        row[name] = actual
    return row


def check_results(engine, run):
    rows = []
    for index, amplitude in enumerate(AMPLITUDES):
        point = engine.point(run, index)
        assert point["point"] == {"amplitude": amplitude}, point
        rows.append(check_metrics(point, amplitude))
    return rows


def run_concrete(engine, stem, text, options):
    source = f"routines/{stem}.mlir"
    path = f"experiments/{stem}.lab.json"
    engine.call("create_file", path=source, text=text)
    recipe = {
        "version": 1,
        "name": stem,
        "target": "oscillator",
        "shots": 1,
        "axes": [],
        "parameters": {},
        "routine": {
            "kind": "mlir",
            "source": source,
            "entry": "main",
            "options": {"concrete": True, **options},
        },
    }
    persisted = engine.call("create_recipe", path=path, recipe=recipe)
    submitted = engine.call("submit", path=path, revision=persisted["revision"], action="run")
    run = engine.service.runs.wait(submitted["id"], 120)
    assert run["status"] == "succeeded", (stem, run.get("error"))
    point = engine.point(run)
    assert point["point"] == {}, point
    return point


def check_concrete(engine, rust_run, observation_specs, system):
    (qudit,) = system["qudits"]
    frequencies = [0] * CARRIER + [qudit["frequency_hz"]]
    options = {
        "clock_ghz": system["clock_ghz"],
        "qudit_count": CARRIER + 1,
        "carriers": [CARRIER],
        "modes": [CARRIER],
        "level_counts": [0] * CARRIER + [LEVELS],
        "drive_frequencies_hz": frequencies,
        "qudit_frequency_hz": frequencies,
        "drive_scale_rad_per_ns": [0] * CARRIER + [qudit["drive"]["amplitude_scale_rad_per_ns"]],
        "visual_observations": observation_specs,
    }
    rows = []
    for index, amplitude in enumerate(AMPLITUDES):
        artifact = engine.call(
            "read_artifact", id=rust_run["id"], index=index, name="scheduled_mlir"
        )
        point = run_concrete(engine, f"checkpoints-native-{index}", artifact["text"], options)
        rows.append(check_metrics(point, amplitude))
    return rows


def check_concrete_tie(engine):
    options = {
        "clock_ghz": 2,
        "qudit_count": 3,
        "carriers": [2],
        "modes": [2],
        "level_counts": [0, 0, 2],
        "thermal_populations": [0, 0, 0.25],
    }
    point = run_concrete(
        engine, "checkpoints-readout-tie", (READOUT_TIE_BODY + RETURN).decode(), options
    )
    assert "record_count" not in point and "shot_records" not in point.get("artifacts", {}), point
    (window,) = point["measurements"]
    assert (window["qudit"], window["end_ns"]) == (2, 20), window
    probabilities = {tuple(branch["levels"]): branch["probability"] for branch in point["branches"]}
    assert probabilities.keys() == {(0,), (1,)}, probabilities
    assert math.isclose(probabilities[(0,)], 0.75) and math.isclose(probabilities[(1,)], 0.25), (
        probabilities
    )
    expected = {"expectation_0": 0.25, "expectation_1": 0.5}
    row = {name: point["metrics"][name] for name in expected}
    assert all(math.isclose(actual, expected[name]) for name, actual in row.items()), row
    return row


def check(engine):
    system = {
        "format": "cudaq-pulse.system/1",
        "name": "oscillator",
        "clock_ghz": 2,
        "layout": [CARRIER],
        "model": {"kind": "oscillator", "levels": {str(CARRIER): LEVELS}},
        "qudits": [
            {
                "index": CARRIER,
                "frequency_hz": 5e9,
                "anharmonicity_hz": 0,
                "t1_us": 0,
                "t2_star_us": 0,
                "drive": {"kind": "drive", "amplitude_scale_rad_per_ns": 1},
            }
        ],
    }
    engine.call("create_file", path=SYSTEM_PATH, text=json.dumps(system))
    authored = graph()
    saved = engine.call(
        "save_visual", path="visual/oscillator-observations.pulse.json", program=authored
    )
    check_invalid_recipes(engine, recipe_for("python", saved))
    rows = {}
    for language in ("python", "rust"):
        recipe = recipe_for(language, saved)
        path = f"experiments/checkpoints-{language}.lab.json"
        persisted = engine.call("create_recipe", path=path, recipe=recipe)
        submitted = engine.call("submit", path=path, revision=persisted["revision"], action="run")
        run = engine.service.runs.wait(submitted["id"], 120)
        assert run["status"] == "succeeded", (language, run.get("error"))
        recorded = engine.call("read_run_visual", id=run["id"])
        assert recorded["revision"] == saved["revision"], recorded
        assert all(op["id"] in recorded["source_map"] for op in authored["operations"]), recorded
        rows[language] = check_results(engine, run)

        emitted = materialize(engine, language, saved)
        options = dict(recipe["routine"]["options"])
        options.pop("language")
        if language == "rust":
            options["level_counts"] = []
        source_run = engine.run_source(
            language, authored["name"], emitted, axes=AXES, carriers=(CARRIER,), overrides=options
        )
        check_pinned_program(engine, source_run, authored, saved["revision"], emitted)
        assert check_results(engine, source_run) == rows[language]
        if language == "rust":
            rows["native"] = check_concrete(
                engine, run, emitted["routine_options"]["visual_observations"], system
            )

    for python, rust, native in zip(rows["python"], rows["rust"], rows["native"], strict=True):
        assert all(
            math.isclose(python[name], rust[name], rel_tol=0, abs_tol=1e-8) for name in python
        ), rows
        assert all(
            math.isclose(native[name], frontend[name], rel_tol=0, abs_tol=1e-8)
            for frontend in (python, rust)
            for name in native
        ), rows
    rows["native_readout_tie"] = check_concrete_tie(engine)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--scratch")
    args = parser.parse_args()
    check_invalid_graphs()
    with tempfile.TemporaryDirectory(prefix="visual-observations-", dir=args.scratch) as directory:
        with EngineFixture(directory, read_profile(args.profile)) as engine:
            print(json.dumps(check(engine), indent=2))


if __name__ == "__main__":
    main()
