# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile real multi-controller named readouts through the Pulse Lab C ABI worker."""

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from pulselab.starters import read_toolchain

from .engine_fixture import EngineFixture


def check(directory, profile, wasm_engine=None):
    fixture = subprocess.run(
        [
            profile.get("python", sys.executable),
            str(Path(__file__).with_name("controller_partition_system.py")),
        ],
        env={**os.environ, **profile.get("variables", {})},
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    data = json.loads(fixture.stdout)
    target = data["target"]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native"))
    from capi import PulseABI
    from worker import options_for

    abi = PulseABI(Path(profile["capi_library"]))
    assert abi.has_line_places and abi.has_acquisition_windows, (
        "The pristine ABI must provide both inspection tables"
    )
    with EngineFixture(directory, profile) as engine:
        for name, mlir in data["programs"].items():
            engine.call("create_file", path=f"routines/readout-{name}.mlir", text=mlir)
        base = engine.call("read_recipe", path="experiments/rabi.lab.json")["recipe"]
        base.update(axes=[], parameters={})

        def compile_recipe(name, source, controller=None, status="succeeded", version=1):
            recipe = copy.deepcopy(base)
            recipe["name"] = name
            recipe["routine"].update(
                source=f"routines/readout-{source}.mlir",
                options={
                    "concrete": True,
                    "clock_ghz": target["clock_ghz"],
                    "carriers": [0, 1],
                    "drive_frequencies_hz": target["qudit_frequencies_hz"],
                    "readout_frequencies_hz": target["readout_frequencies_hz"],
                    "controller": {
                        "version": version,
                        **({"controller": controller} if controller is not None else {}),
                    },
                },
            )
            saved = engine.call("create_recipe", path=f"experiments/{name}.lab.json", recipe=recipe)
            requested = engine.call(
                "submit", action="compile", path=saved["path"], revision=saved["revision"]
            )
            run = engine.service.runs.wait(requested["id"], 60)
            assert run["status"] == status, run
            return run, recipe

        implicit, _ = compile_recipe("implicit", "both")
        schedule = engine.artifact_json(implicit, "schedule")
        assert [(event["line"], event["qudit"]) for event in schedule["events"]] == [
            (0, 0),
            (1, 1),
        ], schedule
        assert "controller" not in implicit["artifacts"]
        assert "scheduled_mlir" in implicit["artifacts"]
        assert "acquisition_windows" not in implicit["artifacts"]
        assert schedule["line_places"] == [1, 2]
        assert any("pass controller=" in item["message"] for item in implicit["diagnostics"])

        invalid, _ = compile_recipe("out-of-range", "both", 2)
        assert "controller" not in invalid["artifacts"]
        assert any(
            "outside the control system" in item["message"] for item in invalid["diagnostics"]
        )
        assert engine.artifact_json(invalid, "schedule") == schedule
        malformed, _ = compile_recipe("invalid-selector-type", "both", True, status="failed")
        assert "must be a nonnegative controller index" in malformed["error"]

        report = {}
        for name, source, selector, place in (
            ("default", "default", 0, None),
            ("alternate", "alternate", 0, 1),
            ("controller-0", "both", 0, 1),
            ("controller-1", "both", 1, 2),
        ):
            run, recipe = compile_recipe(name, source, selector)
            artifact = engine.service.runs.artifact(run["id"], "controller", index=0)
            with abi.read(data["programs"][source].encode(), "main") as module:
                canonical = abi.controller_bytes(
                    module, options_for(recipe["routine"]), recipe["target"], selector
                )
            assert artifact.read_bytes() == canonical
            controller = engine.artifact_json(run, "controller")
            assert controller["format"] == "cudaq-pulse.controller/1"
            assert controller["controller"] == selector
            (line,) = controller["lines"]
            assert (line["line"], line["qudit"], line["role"]) == (selector, selector, "readout"), (
                line
            )
            assert "line_place" not in line, line
            places = run["schedule"].get("line_places", [])
            assert (places[selector] if places else None) == place
            assert "acquisition_windows" not in run["artifacts"]
            assert [event["line"] for event in controller["events"]] == [selector]
            if source == "both":
                assert engine.artifact_json(run, "schedule") == schedule
                assert [event["line"] for event in run["schedule"]["events"]] == [0, 1]
            report[name] = controller
        assert report["default"]["events"] == report["alternate"]["events"]

        run, recipe = compile_recipe("canonical-v2", "default_single", 0, version=2)
        with abi.read(data["programs"]["default_single"].encode(), "main") as module:
            canonical = abi.controller_bytes(
                module, options_for(recipe["routine"]), recipe["target"], 0
            )
        artifact = engine.service.runs.artifact(run["id"], "controller", index=0)
        assert artifact.read_bytes() == canonical
        assert "acquisition_windows" not in run["artifacts"]
        report["canonical-v2"] = json.loads(canonical)

        expected = {
            "format": "pulse-lab.acquisition-windows/1",
            "clock_ghz": target["clock_ghz"],
            "windows": [
                {
                    "qudit": 0,
                    "end_cycles": 24,
                    "rounds": [
                        {"trips": 3, "shift_cycles": 64},
                        {"trips": 2, "shift_cycles": 32},
                    ],
                }
            ],
        }
        for version in (1, 2):
            run, _ = compile_recipe(f"acquisition-v{version}", "acquire_rounds", 0, version=version)
            assert "controller" not in run["artifacts"], run
            assert any("acquisition windows" in item["message"] for item in run["diagnostics"]), (
                run["diagnostics"]
            )
            assert engine.artifact_json(run, "acquisition_windows") == expected
        report["acquisition"] = expected
        if wasm_engine:
            fixture = Path(directory) / "acquisition-fixture.json"
            fixture.write_text(
                json.dumps(
                    {
                        "source": data["programs"]["acquire_rounds"],
                        "target": target,
                        "expected": expected,
                    }
                ),
                encoding="utf-8",
            )
            subprocess.run(
                ["node", str(Path(__file__).with_suffix(".mjs")), str(wasm_engine), str(fixture)],
                check=True,
                timeout=60,
            )
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument(
        "--wasm-engine",
        type=Path,
        help="Installed pulse_engine.mjs to compare with the pristine native ABI",
    )
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    profile = read_toolchain(args.profile)
    if not profile.get("capi_library"):
        parser.error("the profile needs environment.capi_library")
    with TemporaryDirectory(prefix="test-controller-partitions-", dir=args.scratch) as directory:
        report = check(directory, profile, args.wasm_engine.resolve() if args.wasm_engine else None)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
