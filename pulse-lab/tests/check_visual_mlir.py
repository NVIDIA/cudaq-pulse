# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare direct visual MLIR schedules with the Python and Rust workers."""

import argparse
import json
import math
import tempfile
from pathlib import Path

from .check_visual_parity import timed_drives
from .engine_fixture import EngineFixture, read_profile
from .visual_cases import CASES, Q0, READOUT, node, program


def compile_graph(engine, case, language, names, options=None, action="compile", **recipe_fields):
    source = f"programs/{case}.pulse.json"
    target = {}
    if language in ("python", "rust"):
        target = engine.call("read_recipe", path=f"experiments/rabi-{language}.lab.json")["recipe"][
            "routine"
        ]["options"]
        target["qudits" if language == "python" else "modes"] = list(names)
    elif options is None:
        target.update(target_profile="routines/transmon-target.json", schedule="alap")
    recipe = {
        "version": 1,
        "name": f"{case} {language}",
        "target": "transmon_surface17",
        "routine": {
            "kind": "visual",
            "source": source,
            "options": {**target, "language": language, **(options or {})},
        },
        "axes": [],
        **recipe_fields,
    }
    if language == "mlir" and options is not None:
        recipe["routine"]["options"]["modes"] = list(names)
    path = f"experiments/{case}-{language}.lab.json"
    saved = engine.call("create_recipe", path=path, recipe=recipe)
    submitted = engine.call("submit", path=path, revision=saved["revision"], action=action)
    run = engine.service.runs.wait(submitted["id"], 90)
    if run["status"] != "succeeded":
        raise AssertionError(f"{case} {language}: {run.get('error')}")
    return run


def stable_schedule(run):
    return {"duration_ns": run["schedule"]["duration_ns"], "drives": timed_drives(run)}


def explicit_feedback():
    return program(
        "direct_feedback",
        [
            node("prepare", "square", channel="q0", duration_ns=20, amplitude=math.pi / 80),
            node(
                "envelope",
                "waveform",
                shape="square",
                result="probe_envelope",
                duration_ns=16,
                amplitude=0.08,
            ),
            node("align", "sync", channels=["q0", "r0"]),
            node("measure", "measure", channel="r0", waveform="probe_envelope", result="read_bit"),
            node("await_measurement", "sync", channels=["q0", "r0"]),
            node(
                "branch",
                "conditional",
                condition="read_bit",
                body=[
                    node("correct", "square", channel="q0", duration_ns=8, amplitude=0.12),
                ],
                else_body=[node("idle", "wait", channel="q0", duration_ns=8)],
            ),
            node("align_outcome", "sync", channels=["q0", "r0"]),
            node("final_read", "measure", channel="r0", waveform="probe_envelope", result="final"),
        ],
        channels=(Q0, READOUT),
    )


def check_gaussian_area(engine):
    profile_path = "devices/linear-drive-system.json"
    root = Path(__file__).resolve().parents[1]
    profile = json.loads(
        (root / "examples/starters/transmons/devices/lattice-system.json").read_text()
    )
    profile["qudits"][0]["drive"] = {"kind": "microwave", "amplitude_scale_rad_per_ns": 0.17}
    engine.call("create_file", path=profile_path, text=json.dumps(profile))
    graph = CASES["area_calibration"]()
    graph["operations"][1]["area_rad"] = "theta"
    engine.call("save_visual", path="programs/linear_gaussian_area.pulse.json", program=graph)
    sweep = [{"name": "theta", "spacing": "values", "values": [-1.57, 0.4]}]
    envelopes = {}
    for language in ("python", "rust", "mlir"):
        key = "target_profile" if language == "mlir" else "system_file"
        run = compile_graph(
            engine,
            "linear_gaussian_area",
            language,
            [0],
            options={
                key: profile_path,
                "artifacts_per_point": True,
            },
            action="run",
            axes=sweep,
        )
        envelopes[language] = [
            [
                event["waveform"]["params"]
                for event in engine.artifact_json(run, "controller", index)["events"]
                if event["kind"] == "drive"
            ]
            for index in range(len(sweep[0]["values"]))
        ]
    for language in ("rust", "mlir"):
        for actual, expected in zip(envelopes[language], envelopes["python"], strict=True):
            assert len(actual) == len(expected) == 3, (language, actual, expected)
            for found, reference in zip(actual, expected, strict=True):
                assert found.keys() == reference.keys()
                for field in reference:
                    assert math.isclose(found[field], reference[field], abs_tol=1e-13), (
                        language,
                        field,
                        found,
                        reference,
                    )
    return envelopes["mlir"]


def check_authored_motion(engine):
    graph = CASES["motion"]()
    graph["channels"].append(Q0)
    graph["operations"].insert(0, node("prepare_mover", "wait", channel="tweezers", duration_ns=20))
    graph["operations"].extend(
        [
            node("align_mover", "sync", channels=["tweezers", "q0"]),
            node("verify_timing", "square", channel="q0", duration_ns=100, amplitude=0.01),
            node("align_after_drive", "sync", channels=["tweezers", "q0"]),
            node("parked_wait", "wait", channel="tweezers", duration_ns=300),
        ]
    )
    engine.call("save_visual", path="programs/direct_motion.pulse.json", program=graph)
    options = {
        "clock_ghz": 1,
        "drive_frequencies_hz": [0],
        "level_counts": [2],
        "t1_ns": [200],
        "dt_ns": 0.25,
    }
    run = compile_graph(engine, "direct_motion", "mlir", [0], options=options)
    schedule = run["schedule"]
    (move,) = schedule["motion_events"]
    assert [move["start_ns"], move["duration_ns"], schedule["duration_ns"]] == [
        20,
        40_000,
        40_420,
    ], schedule
    assert move["moves"] == [{"carrier": 0, "from": 0, "to": 4}], move
    assert timed_drives(run) == [(0, 40_020, 100)], schedule

    def move_line_waits(point):
        return [
            (event["start_ns"], event["duration_ns"])
            for event in point["events"]
            if event["operation"] == "wait" and event["channel"] == move["channel"]
        ]

    assert move_line_waits(schedule) == [(0, 20), (40_120, 300)], schedule
    assert "controller" not in run["artifacts"]
    assert engine.call("read_run_visual", id=run["id"])["source_map"]["park_atom"]
    refused = engine.call("submit", path=run["recipe_path"], action="run")
    failed = engine.service.runs.wait(refused["id"], 60)
    assert failed["status"] == "failed" and "cannot evolve qudit motion" in failed["error"], failed

    graph["name"] = "stationary_motion_line"
    graph["operations"].pop(1)
    engine.call("save_visual", path="programs/stationary_motion_line.pulse.json", program=graph)
    stationary = compile_graph(
        engine, "stationary_motion_line", "mlir", [0], options=options, action="run"
    )
    point = engine.point(stationary)
    assert point["schedule"]["motion_events"] == []
    assert point["schedule"]["duration_ns"] == 420
    assert move_line_waits(point["schedule"]) == [(0, 20), (120, 300)]
    assert math.isclose(point["metrics"]["population"], 0.04032698961911051, abs_tol=1e-12)
    return move


def check(engine):
    reports = {}
    for case in (
        "timeline",
        "waveforms",
        "frames",
        "repeat",
        "acquire",
        "variable_timing",
        "scalar_expression",
        "scheduled_region",
    ):
        graph = CASES[case]()
        names = sorted({channel["carrier"] for channel in graph["channels"]})
        engine.call("save_visual", path=f"programs/{case}.pulse.json", program=graph)
        reports[case] = {}
        envelopes = []
        for language in ("python", "rust", "mlir"):
            options = None
            if case == "waveforms":
                options = {"sample_rate_ghz": 2.0}
                if language == "mlir":
                    options.update(target_profile="routines/transmon-target.json", schedule="alap")
            run = compile_graph(engine, case, language, names, options)
            reports[case][language] = stable_schedule(run)
            if case == "waveforms":
                artifact = engine.artifact_json(run, "controller")
                (envelope,) = (
                    event
                    for event in artifact["events"]
                    if event.get("waveform", {}).get("shape") == "gaussian_square"
                )
                envelopes.append(envelope["samples"])
            if language == "mlir":
                captured = engine.call("read_run_visual", id=run["id"])
                assert captured["language"] == "mlir" and captured["source"].endswith(".mlir")
                assert captured["source_map"], captured
        expected = reports[case]["python"]
        assert reports[case]["rust"] == expected, reports[case]
        assert reports[case]["mlir"] == expected, reports[case]
        if envelopes:
            for channel in ("re", "im"):
                assert len(envelopes[0][channel]) == 64
                for actual in envelopes[1:]:
                    assert all(
                        math.isclose(value, expected, abs_tol=1e-12)
                        for value, expected in zip(
                            actual[channel], envelopes[0][channel], strict=True
                        )
                    ), envelopes

    graph = explicit_feedback()
    engine.call("save_visual", path="programs/direct_feedback.pulse.json", program=graph)
    result = compile_graph(
        engine,
        "direct_feedback",
        "mlir",
        [0],
        options={
            "drive_frequencies_hz": [5e9],
            "readout_frequencies_hz": [6.75e9],
            "qudit_frequency_hz": [5e9],
            "drive_scale_rad_per_ns": [1],
            "population_level": 0,
        },
        action="run",
        shots=32,
    )
    point = engine.point(result)
    assert len(point["measurements"]) == 2 and point["record_count"] == 32, point
    assert point["branch_count"] > 1
    replay = engine.call("reproduce_run", id=result["id"], input_revision=result["input_revision"])
    repeated = engine.service.runs.wait(replay["id"], 90)
    assert repeated["status"] == "succeeded", repeated.get("error")
    assert engine.point(repeated)["metrics"] == point["metrics"]
    reports["feedback"] = {
        "duration_ns": point["schedule"]["duration_ns"],
        "branches": point["branch_count"],
        "records": point["record_count"],
        "population": point["metrics"]["population"],
    }

    starter = Path(__file__).resolve().parents[1] / "browser-starter"
    reset_path = "experiments/browser-visual-reset.lab.json"
    recipe = json.loads((starter / reset_path).read_text())
    source = recipe["routine"]["source"]
    original_profile = recipe["routine"]["options"]["target_profile"]
    profile = "devices/calibrated-reset-target.json"
    recipe["routine"]["options"]["target_profile"] = profile
    graph = json.loads((starter / source).read_text())
    saved_graph = engine.call("save_visual", path=source, program=graph)
    captured_profile = engine.call(
        "create_file", path=profile, text=(starter / original_profile).read_text()
    )
    saved = engine.call("create_recipe", path=reset_path, recipe=recipe)
    context = {
        "path": source,
        "revision": saved_graph["revision"],
        "language": "mlir",
        "recipe_path": reset_path,
    }
    preview = engine.call(
        "generate_visual", language="mlir", program=graph, graph_path=source, recipe_path=reset_path
    )
    review = engine.call("visual_diff", **context)
    assert "pulse.drag" in review["text"] and review["text"].count("pulse.readout ") == 2
    assert preview["text"] == review["text"]
    submitted = engine.call("submit", path=reset_path, revision=saved["revision"], action="run")
    reset = engine.service.runs.wait(submitted["id"], 90)
    assert reset["status"] == "succeeded", reset.get("error")
    recorded = engine.point(reset)
    windows = [(row["start_ns"], row["end_ns"]) for row in recorded["measurements"]]
    assert windows == [(40, 340), (380, 680)], recorded["measurements"]
    assert recorded["record_count"] == 64 and recorded["branch_count"] == 9
    assert math.isclose(recorded["metrics"]["population"], 0.998702086616831, abs_tol=1e-13)
    assert engine.call("read_run_visual", id=reset["id"])["source_map"] == preview["source_map"]
    assert reset["files"][profile]["revision"] == captured_profile["revision"]
    changed = json.loads(captured_profile["text"])
    for row in changed["gate_calibrations"]:
        if row["qudit"] == 0 and row["gate"] == "x90" and row["transition"] == [0, 1]:
            row["pulse"]["amplitude"] *= 0.75
    engine.call(
        "write_file", path=profile, revision=captured_profile["revision"], text=json.dumps(changed)
    )
    try:
        engine.call("materialize_visual", **context, target_revision=review["target_revision"])
    except ValueError as error:
        assert "target profile changed" in str(error)
    else:
        raise AssertionError("Materialized source against a stale calibration review.")
    latest = engine.call("visual_diff", **context)
    emitted = engine.call(
        "materialize_visual", **context, target_revision=latest["target_revision"]
    )
    assert emitted["text"] != preview["text"]
    assert emitted["routine_options"]["target_profile"] == profile
    reports["calibrated_reset"] = {
        "duration_ns": recorded["schedule"]["duration_ns"],
        "windows": windows,
        "population": recorded["metrics"]["population"],
    }

    adaptive_path = "experiments/browser-classical-wait.lab.json"
    recipe = json.loads((starter / adaptive_path).read_text())
    routine = recipe["routine"]
    for path in (routine["source"], routine["options"]["target_profile"]):
        engine.call("create_file", path=path, text=(starter / path).read_text())
    saved = engine.call("create_recipe", path=adaptive_path, recipe=recipe)
    submitted = engine.call("submit", path=adaptive_path, revision=saved["revision"], action="run")
    adaptive = engine.service.runs.wait(submitted["id"], 90)
    assert adaptive["status"] == "succeeded", adaptive.get("error")
    durations = [step["metrics"]["simulated_duration_ns"] for step in adaptive["results"]]
    assert durations == [206.5, 218.5], durations
    reports["allocated_adaptive_wait"] = durations
    reports["linear_gaussian_area"] = check_gaussian_area(engine)
    reports["authored_motion"] = check_authored_motion(engine)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch) as scratch:
        with EngineFixture(scratch, read_profile(args.profile)) as engine:
            reports = check(engine)
    print(json.dumps(reports, indent=2))
    if args.report:
        args.report.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
