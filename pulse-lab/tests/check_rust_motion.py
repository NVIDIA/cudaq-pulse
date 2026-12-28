# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check that the Rust worker compiles motion and refuses to simulate it."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .engine_fixture import read_profile

SOURCE = """
use cudaq_pulse::{BuildError, Kernel, SiteMove, Target, kernel};

#[kernel]
fn moving(trips: i64) {
    let qudit = qudit(0)?;
    let mut mover = move_line(0)?;
    let mut control = drive_line(&qudit)?;
    for _ in 0..trips {
        move_qudits(
            &mut mover,
            &[SiteMove { qudit, source: Some(0), destination: 4 }],
            40_000,
        )?;
    }
    sync(&mut mover, &mut control)?;
    let waveform = square(100, 0.01)?;
    drive(&mut control, waveform)?;
}

pub fn reachable(target: &Target) -> Result<Kernel<'_>, BuildError> {
    moving(target, 1)
}

pub fn zero_trip(target: &Target) -> Result<Kernel<'_>, BuildError> {
    moving(target, 0)
}
"""


def execute(project, profile, action, entry, target):
    worker = Path(__file__).resolve().parents[1] / "native" / "rust_worker.py"
    request = {
        "version": 1,
        "action": action,
        "backend": "simulator",
        "project_root": str(project),
        "environment": profile,
        "routine": {
            "kind": "rust",
            "source": "motion.rs",
            "entry": entry,
            "options": {"target_json": target, "modes": [0], "level_counts": [2], "dt_ns": 1},
        },
        "points": [{}],
        "shots": 1,
    }
    result = subprocess.run(
        [sys.executable, "-B", str(worker)],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        check=True,
        timeout=180,
    )
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", type=Path, required=True, help="Local Pulse Lab Rust/C ABI profile"
    )
    parser.add_argument("--scratch", type=Path, help="Parent directory for the temporary project")
    args = parser.parse_args()
    profile = read_profile(args.profile)
    target_path = (
        Path(profile["rust_crate"]).parents[1]
        / "examples"
        / "rust"
        / "targets"
        / "neutral_atom_control_electronics.json"
    )
    target = json.loads(target_path.read_bytes())
    with TemporaryDirectory(prefix="pulse-rust-motion-", dir=args.scratch) as directory:
        project = Path(directory).resolve()
        (project / "motion.rs").write_text(SOURCE, encoding="utf-8")
        (project / "target.json").write_text(json.dumps(target), encoding="utf-8")
        (project / "target-unlisted.json").write_text(
            json.dumps({**target, "move_lines": []}), encoding="utf-8"
        )

        compiled = execute(project, profile, "compile", "reachable", "target.json")
        assert compiled["ok"], compiled.get("error")
        schedule = compiled["schedule"]
        (move,) = (event for event in schedule["events"] if event["operation"] == "move")
        (drive,) = (event for event in schedule["events"] if event["operation"] == "drive")
        assert move["moves"] == [{"carrier": 0, "from": 0, "to": 4}], move
        assert (move["start_ns"], move["duration_ns"], drive["start_ns"]) == (0, 40_000, 40_000), (
            schedule
        )

        for filename in ("target.json", "target-unlisted.json"):
            run = execute(project, profile, "run", "reachable", filename)
            assert not run["ok"] and "Rust simulation cannot evolve qudit motion" in run["error"], (
                run
            )
            assert "results" not in run, run

        zero_trip = execute(project, profile, "run", "zero_trip", "target.json")
        assert zero_trip["ok"], zero_trip.get("error")
        (point,) = zero_trip["results"]
        assert point["schedule"]["duration_ns"] == 100, point
        assert math.isclose(point["metrics"]["population"], math.sin(0.5) ** 2, abs_tol=1e-9), point

    print(
        "PASS Rust motion compile, Run refusal, missing target metadata, and zero-trip simulation."
    )


if __name__ == "__main__":
    main()
