# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify that a saved broadcast lane compiles as one physical laser."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from .engine_fixture import EngineFixture, read_profile


def graph():
    return {
        "version": 2,
        "name": "global_laser",
        "profile": "cudaq-pulse-0.35",
        "channels": [
            {"id": "laser", "kind": "broadcast_drive", "carriers": [1, 0], "line": "rydberg"}
        ],
        "operations": [
            {
                "id": "square",
                "kind": "square",
                "channel": "laser",
                "duration_ns": 120,
                "amplitude": 0.12,
            },
            {"id": "hold", "kind": "wait", "channel": "laser", "duration_ns": 20},
            {
                "id": "gaussian",
                "kind": "gaussian",
                "channel": "laser",
                "duration_ns": 80,
                "amplitude": 0.08,
                "sigma_ns": 16,
            },
        ],
    }


def broadcast_report(engine, run, language):
    controller = engine.artifact_json(run, "controller")
    (line,) = [line for line in controller["lines"] if line["role"] == "drive"]
    assert line["qudits"] == [0, 1], (language, line)
    drives = [event for event in controller["events"] if event["kind"] == "drive"]
    assert [event["line"] for event in drives] == [line["line"], line["line"]], (language, drives)
    intervals = [(event["start_cycles"], event["duration_cycles"]) for event in drives]
    assert intervals == [(0, 120), (140, 80)], (language, intervals)
    scheduled = [event for event in run["schedule"]["events"] if event["operation"] == "drive"]
    assert len(scheduled) == 2 and len({event["line"] for event in scheduled}) == 1, (
        language,
        scheduled,
    )
    return {"carriers": line["qudits"], "drive_intervals_cycles": intervals, "physical_lanes": 1}


def check(directory, profile):
    fixture = subprocess.run(
        [profile["python"], str(Path(__file__).with_name("broadcast_system.py"))],
        env={**os.environ, **profile.get("variables", {})},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert fixture.returncode == 0, fixture.stderr
    program = graph()
    report = {}
    with EngineFixture(directory, profile) as engine:
        for kind, document in json.loads(fixture.stdout).items():
            engine.call(
                "create_file", path=f"routines/broadcast-{kind}.json", text=json.dumps(document)
            )
        saved = engine.call("save_visual", path="visual/global_laser.pulse.json", program=program)
        for language in ("python", "rust"):
            params = {"path": saved["path"], "revision": saved["revision"], "language": language}
            preview = engine.call("visual_diff", **params)
            assert preview["program"]["channels"][0]["carriers"] == [0, 1]
            generated = engine.call(
                "materialize_visual", **params, source_revision=preview["current_revision"]
            )
            carriers_key = "qudits" if language == "python" else "modes"
            assert generated["routine_options"][carriers_key] == [0, 1]
            options = (
                {"system_file": "routines/broadcast-system.json"}
                if language == "python"
                else {
                    "target_json": "routines/broadcast-target.json",
                }
            )
            run = engine.run_source(
                language,
                program["name"],
                generated,
                mode="compile",
                carriers=(0, 1),
                overrides=options,
            )
            report[language] = broadcast_report(engine, run, language)
        path = "experiments/global_laser-mlir.lab.json"
        recipe = {
            "version": 1,
            "name": "Global laser",
            "target": "broadcast-atom-pair",
            "axes": [],
            "routine": {
                "kind": "visual",
                "source": saved["path"],
                "options": {"language": "mlir", "target_profile": "routines/broadcast-target.json"},
            },
        }
        created = engine.call("create_recipe", path=path, recipe=recipe)
        submitted = engine.call("submit", path=path, revision=created["revision"], action="compile")
        run = engine.service.runs.wait(submitted["id"], 120)
        assert run["status"] == "succeeded", run.get("error")
        report["mlir"] = broadcast_report(engine, run, "mlir")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(
        prefix="test-visual-broadcast-", dir=args.scratch
    ) as directory:
        report = check(directory, read_profile(args.profile))
    summary = json.dumps(report, indent=2) + "\n"
    if args.report:
        args.report.write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
