# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check compact controller export through native, Python, and Rust Lab workers."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .check_control_composition import device_profile
from .engine_fixture import EngineFixture, read_profile

PYTHON = """import cudaq_pulse as pulse

@pulse.kernel(unroll_threshold=0)
def repeated_drive(carrier):
    line = get_drive_line(carrier)
    for _ in range(3):
        drive(line, square(12 * pulse.ns, 0.125))
        wait(line, 4 * pulse.ns)
"""

RUST = """use cudaq_pulse::{BuildError, Kernel, LoopMode, NS, Target, kernel};

#[kernel]
fn repeated_drive() {
    let carrier = qudit(0)?;
    let mut line = drive_line(&carrier)?;
    repeat(0..3, LoopMode::Recorded, {
        drive(&mut line, square(NS.checked_scale(12.0)?, 0.125)?)?;
        wait(&mut line, NS.checked_scale(4.0)?)?;
    })?;
}

pub fn lab_kernel(target: &Target) -> Result<Kernel<'_>, BuildError> {
    repeated_drive(target)
}
"""


def compile_recipe(engine, kind, source, entry, options, name=None):
    name = name or kind
    recipe = {
        "version": 1,
        "name": name,
        "target": "controller-v2",
        "backend": "simulator",
        "shots": 1,
        "axes": [],
        "routine": {
            "kind": kind,
            "source": source,
            "entry": entry,
            "options": options,
        },
    }
    saved = engine.call("create_recipe", path=f"experiments/{name}.lab.json", recipe=recipe)
    submitted = engine.call(
        "submit", path=saved["path"], revision=saved["revision"], action="compile"
    )
    run = engine.service.runs.wait(submitted["id"], 60)
    if run["status"] != "succeeded":
        log = engine.state / "runs" / run["id"] / "worker.log"
        raise AssertionError(
            f"{name}: {run.get('error')}\n{log.read_text() if log.is_file() else ''}"
        )
    return run


def check(engine):
    profile_path = "devices/controller-v2.system.json"
    engine.call(
        "create_file",
        path=profile_path,
        text=json.dumps(
            {
                **device_profile(),
                "name": "controller-v2",
                "clock_ghz": 2,
            }
        ),
    )
    engine.call("create_file", path="routines/repeat.py", text=PYTHON)
    engine.call("create_file", path="routines/repeat.rs", text=RUST)
    controller = {"version": 2, "sample_rate_ghz": 4}
    python = compile_recipe(
        engine,
        "python",
        "routines/repeat.py",
        "repeated_drive",
        {
            "controller": controller,
            "system_file": profile_path,
            "qudits": [0],
        },
    )
    source = engine.call("read_artifact", id=python["id"], index=0, name="scheduled_mlir")["text"]
    source_path = "routines/repeat.mlir"
    engine.call("create_file", path=source_path, text=source)
    native_options = {
        "controller": controller,
        "concrete": True,
        "target_profile": profile_path,
        "use_target_profile": True,
        "carriers": [0],
        "schedule": "alap",
    }
    native = compile_recipe(engine, "mlir", source_path, "main", native_options)
    rust = compile_recipe(
        engine,
        "rust",
        "routines/repeat.rs",
        "lab_kernel",
        {
            "controller": controller,
            "system_file": profile_path,
        },
    )
    documents = {
        name: engine.artifact_json(run, "controller")
        for name, run in (("native", native), ("python", python), ("rust", rust))
    }
    for name, document in documents.items():
        assert document["format"] == "cudaq-pulse.controller/2", (name, document)
        assert document["sample_rate_ghz"] == 4
        assert document["events"][0]["kind"] == "loop", document["events"]
        assert len(document["waveforms"]) == 1
    assert documents["native"] == documents["python"], documents
    assert documents["native"] == documents["rust"], documents

    native_dir = Path(__file__).resolve().parents[1] / "native"
    sys.path.insert(0, str(native_dir))
    from capi import PulseABI
    from worker import options_for

    abi = PulseABI(Path(engine.profile["capi_library"]))
    with abi.read(source.encode(), "main") as module:
        canonical = abi.controller_bytes(
            module, options_for({"options": native_options}, engine.project), "controller-v2"
        )
    artifact = engine.service.runs.artifact(native["id"], "controller", index=0)
    assert artifact.read_bytes() == canonical
    legacy = compile_recipe(
        engine,
        "mlir",
        source_path,
        "main",
        {
            **native_options,
            "controller": {},
        },
        "legacy",
    )
    assert engine.artifact_json(legacy, "controller")["format"] == "cudaq-pulse.controller/1"
    skipped = compile_recipe(
        engine,
        "mlir",
        source_path,
        "main",
        {
            **native_options,
            "controller_export": False,
        },
        "no-controller",
    )
    assert "controller" not in engine.point(skipped)["artifacts"]
    qualified = "devices/qualified.system.json"
    engine.call(
        "create_file",
        path=qualified,
        text=json.dumps(
            {
                **device_profile(),
                "clock_ghz": 2,
                "control_system": {"controllers": [{"clock_ghz": 2, "drive_lines": [0]}]},
            }
        ),
    )
    preserved = compile_recipe(
        engine,
        "mlir",
        source_path,
        "main",
        {
            **native_options,
            "target_profile": qualified,
        },
        "qualified",
    )
    point = engine.point(preserved)
    assert "scheduled_mlir" in point["artifacts"] and "controller" not in point["artifacts"]
    diagnostics = engine.call("get_run", id=preserved["id"])["diagnostics"]
    assert any("attached controller metadata" in row["message"] for row in diagnostics)
    return {
        "format": documents["native"]["format"],
        "waveforms": len(documents["native"]["waveforms"]),
        "bytes": len(canonical),
        "engines": sorted(documents),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="controller-v2-", dir=args.scratch) as directory:
        with EngineFixture(Path(directory).resolve(), read_profile(args.profile)) as engine:
            print(json.dumps(check(engine), indent=2))


if __name__ == "__main__":
    main()
