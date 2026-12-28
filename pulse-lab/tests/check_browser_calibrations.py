# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare captured calibrated graph schedules across Python, Rust, and browser Wasm."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .check_visual_parity import materialize
from .engine_fixture import EngineFixture, read_profile
from .visual_cases import calibrated_named_readout_program

LAB = Path(__file__).resolve().parents[1]
SYSTEM = "devices/browser-calibrated.system.json"
TARGET = "devices/browser-calibrated.target.json"


def transition_graph():
    gates = [("Y90", [0, 1]), ("S", [1, 2]), ("Y90", [1, 2]), ("X90", [0, 1]), ("X90", [1, 2])]
    return {
        "version": 2,
        "name": "calibrated_transition_tones",
        "channels": [{"id": "drive", "kind": "drive", "carrier": 0}],
        "operations": [
            {
                "id": f"gate_{index}",
                "kind": "calibrated_gate",
                "channel": "drive",
                "gate": gate,
                "transition": transition,
            }
            for index, (gate, transition) in enumerate(gates)
        ],
    }


def capture(engine):
    process = subprocess.run(
        [engine.profile["python"], "-B", str(LAB / "tests/named_readout_system.py")],
        cwd=LAB,
        env={**os.environ, **engine.profile.get("variables", {})},
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    profile = json.loads(process.stdout)
    engine.call("create_file", path=SYSTEM, text=json.dumps(profile["system"]))
    engine.call("create_file", path=TARGET, text=json.dumps(profile["target"]))
    cases = []
    for graph in (calibrated_named_readout_program(), transition_graph()):
        saved = engine.call("save_visual", path=f"visual/{graph['name']}.pulse.json", program=graph)
        references = {}
        for language in ("python", "rust"):
            generated = materialize(engine, language, saved)
            capture_option = (
                {"system_file": SYSTEM} if language == "python" else {"target_json": TARGET}
            )
            run = engine.run_source(
                language,
                graph["name"],
                generated,
                mode="compile",
                overrides={**capture_option, "sample_rate_ghz": 2},
            )
            references[language] = engine.artifact_json(run, "controller")
        cases.append({"graph": graph, "references": references})
    return {"target": profile["target"], "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument(
        "--engine",
        required=True,
        type=Path,
        help="Installed pulse_engine.mjs beside pulse_engine.wasm",
    )
    parser.add_argument(
        "--baseline-engine",
        type=Path,
        help="Optionally compare raw controller bytes with a pinned Wasm export",
    )
    parser.add_argument("--esbuild", type=Path, default=LAB / "console/node_modules/.bin/esbuild")
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="pulse-browser-calibrations-", dir=args.scratch) as directory:
        scratch = Path(directory).resolve()
        with EngineFixture(scratch / "lab", read_profile(args.profile)) as engine:
            fixture = scratch / "calibrations.json"
            fixture.write_text(json.dumps(capture(engine)), encoding="utf-8")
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
        check = [
            "node",
            str(LAB / "tests/check_browser_calibrations.mjs"),
            str(args.engine.resolve()),
            str(emitter),
            str(fixture),
        ]
        if args.baseline_engine:
            check.append(str(args.baseline_engine.resolve()))
        subprocess.run(check, check=True, timeout=60)


if __name__ == "__main__":
    main()
