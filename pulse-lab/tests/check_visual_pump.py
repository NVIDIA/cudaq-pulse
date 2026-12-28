# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the native Cat pump tone, its frame followers, and scoped placement."""

import argparse
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

from .engine_fixture import EngineFixture, read_profile

CAT_FIXTURE = """
import json
import cudaq_pulse as pulse
from cudaq_pulse._target import export

system = pulse.quantum_system('cat_chain:1')
print(json.dumps({'system': system.as_dict(), 'target': export(system)}))
"""


def check(directory, profile):
    fixture = subprocess.run(
        [profile["python"], "-c", CAT_FIXTURE],
        env={**os.environ, **profile.get("variables", {})},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert fixture.returncode == 0, fixture.stderr
    graph = {
        "version": 2,
        "name": "cat_pump_hold",
        "profile": "cudaq-pulse-0.35",
        "channels": [
            {"id": "storage", "kind": "drive", "carrier": 0},
            {"id": "buffer", "kind": "drive", "carrier": 1},
            {"id": "pump", "kind": "coupling", "carriers": [0, 1]},
        ],
        "operations": [
            {
                "id": "pump_envelope",
                "kind": "waveform",
                "shape": "square",
                "duration_ns": 200,
                "amplitude": 0.25,
                "result": "pump_waveform",
            },
            {
                "id": "buffer_envelope",
                "kind": "waveform",
                "shape": "square",
                "duration_ns": 200,
                "amplitude": -0.3,
                "result": "buffer_waveform",
            },
            {"id": "frame", "kind": "phase", "channel": "storage", "radians": 0.125},
            {
                "id": "hold",
                "kind": "pumped_coupling",
                "channel": "pump",
                "storage": "storage",
                "follower": "buffer",
                "waveform": "pump_waveform",
                "follower_waveform": "buffer_waveform",
            },
            {
                "id": "after_hold",
                "kind": "square",
                "channel": "storage",
                "duration_ns": 20,
                "amplitude": 0.02,
            },
        ],
    }
    report = {}
    with EngineFixture(directory, profile) as engine:
        for kind, document in json.loads(fixture.stdout).items():
            engine.call(
                "create_file", path=f"routines/cat-pump-{kind}.json", text=json.dumps(document)
            )
        saved = engine.call("save_visual", path="visual/cat_pump_hold.pulse.json", program=graph)
        for language in ("python", "rust"):
            params = {"path": saved["path"], "revision": saved["revision"], "language": language}
            preview = engine.call("visual_diff", **params)
            generated = engine.call(
                "materialize_visual", **params, source_revision=preview["current_revision"]
            )
            options = (
                {"system_file": "routines/cat-pump-system.json"}
                if language == "python"
                else {
                    "target_json": "routines/cat-pump-target.json",
                }
            )
            run = engine.run_source(
                language,
                graph["name"],
                generated,
                mode="compile",
                carriers=(0, 1),
                overrides=options,
            )
            ir = engine.call("read_artifact", id=run["id"], index=0, name="scheduled_mlir")["text"]
            (tone,) = [
                line
                for line in ir.splitlines()
                if "pulse.coupling_tone = array<i64: 0, 2, 1, -1>" in line
            ]
            frequency = re.search(r"pulse\.tone (%[\w.]+)", tone)[1]
            source = re.search(rf"{re.escape(frequency)} = arith\.constant ([+\-\deE.]+) : f64", ir)
            assert source and math.isclose(float(source[1]), 1e9), (language, tone, ir)
            assert sum("pulse.followed" in line for line in ir.splitlines()) >= 1, (language, ir)
            drives = [event for event in run["schedule"]["events"] if event["operation"] == "drive"]
            intervals = sorted((event["start_ns"], event["duration_ns"]) for event in drives)
            assert intervals == [(0, 200), (0, 200), (200, 20)], (language, drives)
            assert len({event["line"] for event in drives}) == 3, (language, drives)
            report[language] = {
                "pump_hz": float(source[1]),
                "followers": [[0, 2], [1, -1]],
                "drive_intervals_ns": intervals,
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="test-visual-pump-", dir=args.scratch) as directory:
        report = check(directory, read_profile(args.profile))
    summary = json.dumps(report, indent=2) + "\n"
    if args.report:
        args.report.write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
