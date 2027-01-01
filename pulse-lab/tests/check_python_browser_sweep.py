# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare a saved symbolic Python draft with the installed Wasm CPU engine."""

import argparse
import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from pulselab.workspace import WorkspaceError

from tests.engine_fixture import EngineFixture, read_profile

SOURCE = (
    "import cudaq_pulse as pulse\n\n"
    '@pulse.kernel(schedule="asap")\n'
    "def response(q: pulse.Qudit, amplitude: float, detuning_hz: float, "
    "wait_cycles: int, phase_rad: float):\n"
    """\
    line = get_drive_line(q)
    shift_frequency(line.tone, detuning_hz)
    drive(line, gaussian(16, amplitude, 4))
    wait(line, wait_cycles)
    shift_phase(line.tone, phase_rad)
    drive(line, gaussian(16, amplitude, 4))
"""
)

PROFILE = {
    "format": "cudaq-pulse.system/1",
    "name": "Python sweep parity",
    "clock_ghz": 2,
    "model": {"kind": "transmon"},
    "layout": [0],
    "qudits": [
        {
            "index": 0,
            "frequency_hz": 5e9,
            "t1_us": 0,
            "t2_star_us": 0,
            "drive": {"kind": "drive", "amplitude_scale_rad_per_ns": 1},
        }
    ],
}

NODE = """
import { readFileSync } from 'node:fs';
const engine = await (await import(process.argv[1])).default();
const request = readFileSync(0, 'utf8');
const pointer = engine.ccall('pulse_engine_run_json', 'number', ['string'], [request]);
try { console.log(engine.UTF8ToString(pointer)); }
finally { engine._pulse_engine_free_json(pointer); }
"""


def drives(schedule):
    return [
        (event["start_cycles"], event["duration_cycles"])
        for event in schedule["events"]
        if event["operation"] == "drive"
    ]


def verify(profile, engine):
    source_path = "routines/python-browser-sweep.py"
    profile_path = "devices/python-browser-sweep.json"
    recipe_path = "experiments/python-browser-sweep.lab.json"
    axes = [
        {
            "name": "amplitude",
            "label": "Amplitude",
            "spacing": "values",
            "type": "float",
            "values": [0.05, 0.075, 0.125],
        },
        {
            "name": "detuning_hz",
            "label": "Detuning",
            "spacing": "values",
            "type": "float",
            "unit": "MHz",
            "values": [-2, 0, 2],
        },
    ]
    recipe = {
        "version": 1,
        "name": "Python browser sweep",
        "target": "Parity transmon",
        "backend": "simulator",
        "shots": 1,
        "parameters": {"phase_rad": 0.125},
        "routine": {
            "kind": "python",
            "source": source_path,
            "entry": "response",
            "options": {
                "system_file": profile_path,
                "qudits": [0],
                "kwargs": {"wait_cycles": 8},
                "simulation": {"levels": 2, "dt_ns": 0.025},
                "artifacts_per_point": True,
            },
        },
        "axes": axes,
    }
    with (
        TemporaryDirectory(prefix="python-browser-sweep-") as scratch,
        EngineFixture(scratch, profile) as host,
    ):
        authored = host.call("create_file", path=source_path, text=SOURCE)
        host.call("create_file", path=profile_path, text=json.dumps(PROFILE))
        recorded = host.call("create_recipe", path=recipe_path, recipe=recipe)
        edited = SOURCE.replace("wait(line, wait_cycles)", "wait(line, wait_cycles + 3)")
        started = host.call(
            "compile_source",
            path=recipe_path,
            revision=recorded["revision"],
            source=source_path,
            source_revision=authored["revision"],
            text=edited,
            point_index=4,
        )
        compiled = host.service.runs.wait(started["id"], 60)
        assert compiled["status"] == "succeeded", compiled.get("error")
        assert compiled["completed_points"] == 1 and compiled["editor_draft"]
        assert host.call("read_file", path=source_path)["text"] == SOURCE
        parameters = {
            "id": compiled["id"],
            "input_revision": compiled["input_revision"],
            "index": 4,
        }
        concrete = host.call("export_browser_run", **parameters)
        bundle = host.call("export_browser_run", **parameters, sweep=True)
        assert (
            concrete["recipe"]["axes"] == []
            and concrete["recipe"]["routine"]["options"]["concrete"]
        )
        assert (
            len(bundle["recipe"]["axes"]) == 2
            and bundle["recipe"]["routine"]["options"]["place_qudits"]
        )
        assert bundle["recipe"]["parameters"] == {"phase_rad": 0.125}
        assert "pulse.param_names" in bundle["source"]
        assert "Captured Python source SHA-256" not in bundle["source"]
        assert bundle["python_capture"]["source_revision"] == compiled["source_revision"]
        try:
            host.call("export_browser_run", **{**parameters, "input_revision": "stale"}, sweep=True)
        except WorkspaceError as error:
            assert error.code == "conflict"
        else:
            raise AssertionError("A stale symbolic capture revision was accepted")
        host.call("write_file", path=source_path, revision=authored["revision"], text=edited)
        started = host.call("submit", path=recipe_path, revision=recorded["revision"], action="run")
        native = host.service.runs.wait(started["id"], 60)
        assert native["status"] == "succeeded", native.get("error")
        points = [host.point(native, index) for index in range(9)]
        widths = [
            {
                "name": "wait_cycles",
                "label": "Wait",
                "type": "integer",
                "spacing": "values",
                "values": [4, 12],
            }
        ]
        structural = host.call(
            "create_recipe",
            path="experiments/python-width.lab.json",
            recipe={
                **recipe,
                "axes": widths,
                "parameters": {"amplitude": 0.075, "detuning_hz": 0.0, "phase_rad": 0.125},
                "routine": {
                    **recipe["routine"],
                    "options": {**recipe["routine"]["options"], "kwargs": {}},
                },
            },
        )
        job = host.call(
            "submit", path=structural["path"], revision=structural["revision"], action="compile"
        )
        fixed = host.service.runs.wait(job["id"], 60)
        assert fixed["status"] == "succeeded", fixed.get("error")
        assert host.call(
            "export_browser_run", id=fixed["id"], input_revision=fixed["input_revision"]
        )["source"]
        try:
            host.call(
                "export_browser_run",
                id=fixed["id"],
                input_revision=fixed["input_revision"],
                sweep=True,
            )
        except WorkspaceError as error:
            assert error.code == "unsupported_adapter"
        else:
            raise AssertionError("A structural Python width axis was exported as a symbolic sweep")
    request = {
        "action": "run",
        "source": bundle["source"],
        "entry": "main",
        "shots": bundle["recipe"]["shots"],
        "points": [row["point"] for row in points],
        "options": bundle["recipe"]["routine"]["options"],
    }
    wasmed = subprocess.check_output(
        ["node", "--input-type=module", "-e", NODE, engine.resolve().as_uri()],
        input=json.dumps(request),
        encoding="utf-8",
        timeout=60,
    )
    browser = json.loads(wasmed)
    assert browser["ok"], browser.get("error")
    errors = []
    for native, actual in zip(points, browser["results"], strict=True):
        assert native["point"] == actual["point"]
        assert drives(native["schedule"]) == drives(actual["schedule"]) == [(0, 16), (27, 16)]
        error = abs(native["metrics"]["population"] - actual["metrics"]["population"])
        assert math.isfinite(error) and error < 1e-11
        errors.append(error)
    return bundle, max(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    args = parser.parse_args()
    _, error = verify(read_profile(args.profile), args.engine)
    print(
        "Nine symbolic Python sweep points matched Wasm timing and populations. "
        f"Maximum absolute population error {error:.3g}."
    )


if __name__ == "__main__":
    main()
