# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify local schedule policy and cycle budgets on the native and Wasm runtimes."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .check_visual_mlir import compile_graph
from .engine_fixture import EngineFixture, read_profile
from .visual_cases import Q0, Q1, node, program

LAB = Path(__file__).resolve().parents[1]
OPTIONS = {"drive_frequencies_hz": [0, 0], "sample_rate_ghz": 2, "schedule": "asap"}
BUDGET_ERROR = "takes 32 cycles, more than max_duration_cycles=31"


def graph(name, policy, maximum=None):
    return program(
        name,
        [
            node("lead_in", "wait", channel="q0", duration_ns=8),
            node("entry_sync", "sync", channels=["q0", "q1"]),
            node(
                "local",
                "schedule_region",
                policy=policy,
                max_duration_cycles=maximum,
                body=[
                    node("local_drive", "square", channel="q0", duration_ns=4, amplitude=0.15),
                    node("local_wait", "wait", channel="q1", duration_ns=16),
                    node("local_sync", "sync", channels=["q0", "q1"]),
                    node("phase", "set_phase", channel="q0", radians=0.25),
                ],
            ),
            node("tail", "square", channel="q0", duration_ns=6, amplitude=0.05),
        ],
        channels=(Q0, Q1),
    )


def check_native(engine):
    fixtures = []
    for name, policy, maximum, start in (
        ("local_asap", "asap", None, 16),
        ("local_alap", "alap", None, 40),
        ("local_at_limit", "alap", 32, 40),
        ("local_over_limit", "asap", 31, None),
    ):
        authored = graph(name, policy, maximum)
        engine.call("save_visual", path=f"programs/{name}.pulse.json", program=authored)
        if start is None:
            try:
                compile_graph(engine, name, "mlir", [0, 1], options=OPTIONS)
            except AssertionError as error:
                assert BUDGET_ERROR in str(error), error
            else:
                raise AssertionError(
                    "Native C ABI accepted a schedule over its declared cycle budget."
                )
            fixtures.append({"graph": authored, "error": BUDGET_ERROR})
            continue
        run = compile_graph(engine, name, "mlir", [0, 1], options=OPTIONS)
        events = [
            (event["operation"], event["qudit"], event["start_cycles"], event["duration_cycles"])
            for event in run["schedule"]["events"]
        ]
        assert events == [
            ("wait", 0, 0, 16),
            ("drive", 0, start, 8),
            ("wait", 1, 16, 32),
            ("drive", 0, 48, 12),
        ], events
        assert run["schedule"]["duration_cycles"] == 60
        controller = engine.artifact_json(run, "controller")
        drives = [
            (event["start_cycles"], event["phase_rad"])
            for event in controller["events"]
            if event["kind"] == "drive"
        ]
        assert drives == [(start, 0), (48, 0.25)], drives
        source = engine.call("read_run_visual", id=run["id"])
        parent = source["source_map"]["local"]
        child = source["source_map"]["local_drive"]
        assert (
            parent["start_line"] < child["start_line"] <= child["end_line"] < parent["end_line"]
        ), source
        fixtures.append({"graph": authored, "events": events, "drives": drives, "duration": 60})
    return {"cases": fixtures, "options": OPTIONS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument(
        "--engine",
        required=True,
        type=Path,
        help="Installed pulse_engine.mjs beside pulse_engine.wasm",
    )
    parser.add_argument("--esbuild", type=Path, default=LAB / "console/node_modules/.bin/esbuild")
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="pulse-visual-schedule-", dir=args.scratch) as directory:
        scratch = Path(directory).resolve()
        with EngineFixture(scratch / "lab", read_profile(args.profile)) as engine:
            fixture = scratch / "schedule-regions.json"
            fixture.write_text(json.dumps(check_native(engine)), encoding="utf-8")
        emitter = scratch / "visual-mlir.mjs"
        subprocess.run(
            [
                str(args.esbuild.resolve()),
                str(LAB / "console/src/pulse/browser/visualMlir.ts"),
                "--bundle",
                "--platform=node",
                "--format=esm",
                f"--outfile={emitter}",
            ],
            check=True,
            timeout=60,
        )
        subprocess.run(
            [
                "node",
                str(LAB / "tests/check_visual_schedule_regions.mjs"),
                str(args.engine.resolve()),
                str(emitter),
                str(fixture),
            ],
            check=True,
            timeout=60,
        )


if __name__ == "__main__":
    main()
