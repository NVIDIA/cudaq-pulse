# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify automatic DRAG with native CUDA-Q Pulse 0.35 calibration and sampled I/Q."""

import argparse
import copy
import json
import math
import os
import subprocess
import tempfile

from pulselab.visual_program import generate_visual

from .check_visual_parity import check_pinned_program, materialize
from .engine_fixture import EngineFixture, read_profile

ANGLES = (math.pi / 2, math.pi)
CLOCK_GHZ = 2.0
DURATION_CYCLES = 73
TRANSITIONS = ((0, 1), (1, 2))
FREQUENCIES_HZ = (3_884_968_867.2938495, 3_700_973_468.558414)


def graph():
    return {
        "version": 2,
        "name": "drag_rotation_sweep",
        "profile": "cudaq-pulse-0.35",
        "channels": [{"id": "d0", "kind": "drive", "carrier": 0}],
        "parameters": [{"name": "theta", "type": "float", "unit": "rad", "default": ANGLES[0]}],
        "operations": [
            {
                "id": "drag01",
                "kind": "drag_area",
                "channel": "d0",
                "transition": [0, 1],
                "area_rad": "theta",
            },
            {
                "id": "drag12",
                "kind": "drag_area",
                "channel": "d0",
                "transition": [1, 2],
                "area_rad": "theta",
            },
        ],
    }


def check_validation(document):
    for update, expected in [
        ({"profile": "stable"}, "cudaq-pulse-0.35"),
        (
            {"channels": [{"id": "d0", "kind": "drive", "carrier": 0, "line": "ge"}]},
            "unnamed physical drive",
        ),
        ({"operations": [{**document["operations"][0], "transition": None}]}, "Transition"),
    ]:
        invalid = copy.deepcopy(document)
        invalid.update(update)
        try:
            generate_visual("rust", invalid)
        except ValueError as error:
            assert expected in str(error), error
        else:
            raise AssertionError(f"Accepted invalid DRAG area input: {update!r}")


def capture_calibration(engine):
    result = subprocess.run(
        [
            engine.profile["python"],
            "-B",
            "-c",
            (
                "import json, cudaq_pulse as pulse\n"
                "system = pulse.quantum_system('transmon_surface17')\n"
                "print(json.dumps({'system': system.as_dict(), 'clock': system.clock_ghz, "
                "'drive_scale': system.drive_amplitude_scale(0), "
                "'anharmonicity_hz': system.physical_qudits[0].anharmonicity_hz}))"
            ),
        ],
        cwd=engine.project,
        env={**os.environ, **engine.profile.get("variables", {})},
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    calibration = json.loads(result.stdout)
    path = "routines/drag-area-system.json"
    engine.call("create_file", path=path, text=json.dumps(calibration.pop("system")))
    return path, calibration


def near(actual, expected, tol=1e-10):
    assert math.isclose(actual, expected, rel_tol=0, abs_tol=tol), (actual, expected)


def check_pulse(event, angle, position, calibration):
    assert event["start_cycles"] == position * DURATION_CYCLES, event
    assert event["duration_cycles"] == DURATION_CYCLES, event
    near(event["frequency_hz"], FREQUENCIES_HZ[position], tol=1e-5)
    assert event["waveform"]["shape"] == "drag", event
    params = event["waveform"]["params"]
    near(params["duration"], DURATION_CYCLES)
    near(params["sigma"], DURATION_CYCLES / 4)
    near(params["beta"], -CLOCK_GHZ / (math.tau * calibration["anharmonicity_hz"] * 1e-9))
    near(event["amplitude"]["re"], params["amplitude"])
    near(event["amplitude"]["im"], 0)
    shape_area = (
        params["sigma"]
        * math.sqrt(math.tau)
        * math.erf(DURATION_CYCLES / (2 * math.sqrt(2) * params["sigma"]))
        / CLOCK_GHZ
    )
    rate = calibration["drive_scale"] * math.sqrt(TRANSITIONS[position][1])
    near(params["amplitude"] * shape_area * rate, angle)

    samples = event["samples"]
    assert len(samples["re"]) == len(samples["im"]) == DURATION_CYCLES, samples
    for sample, (real, imaginary) in enumerate(zip(samples["re"], samples["im"], strict=True)):
        offset = sample - DURATION_CYCLES / 2
        gaussian = params["amplitude"] * math.exp(-0.5 * (offset / params["sigma"]) ** 2)
        near(real, gaussian)
        near(imaginary, -params["beta"] * offset / params["sigma"] ** 2 * gaussian)
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--scratch")
    args = parser.parse_args()
    document = graph()
    check_validation(document)
    with tempfile.TemporaryDirectory(prefix="visual-drag-area-", dir=args.scratch) as directory:
        with EngineFixture(directory, read_profile(args.profile)) as engine:
            system_path, calibration = capture_calibration(engine)
            assert calibration["clock"] == CLOCK_GHZ, calibration
            saved = engine.call("save_visual", path="visual/drag-area.pulse.json", program=document)
            axes = [
                {
                    "name": "theta",
                    "unit": "rad",
                    "start": ANGLES[0],
                    "stop": ANGLES[1],
                    "count": len(ANGLES),
                }
            ]
            observed = {}
            for language in ("python", "rust"):
                materialized = materialize(engine, language, saved)
                run = engine.run_source(
                    language,
                    document["name"],
                    materialized,
                    axes=axes,
                    overrides={
                        "system_file": system_path,
                        "sample_rate_ghz": CLOCK_GHZ,
                        "artifacts_per_point": True,
                    },
                )
                check_pinned_program(engine, run, document, saved["revision"], materialized)
                rows = []
                for index, angle in enumerate(ANGLES):
                    controller = engine.artifact_json(run, "controller", index)
                    drives = [event for event in controller["events"] if event["kind"] == "drive"]
                    assert len(drives) == len(TRANSITIONS), (language, drives)
                    rows.append(
                        [
                            check_pulse(event, angle, i, calibration)
                            for i, event in enumerate(drives)
                        ]
                    )
                observed[language] = rows
            assert observed["python"] == observed["rust"], observed
            print("PASS Python and Rust calibrated DRAG for π/2 and π on 0→1 and 1→2")
            print(
                f"{DURATION_CYCLES} cycles ({DURATION_CYCLES / CLOCK_GHZ:g} ns); "
                f"{DURATION_CYCLES} matched I/Q samples per pulse"
            )
            for angle, pulses in zip(ANGLES, observed["python"], strict=True):
                for (lower, upper), params in zip(TRANSITIONS, pulses, strict=True):
                    print(
                        f"{angle:.12g} rad, {lower}→{upper}: amplitude {params['amplitude']:.12g}, "
                        f"sigma {params['sigma']:g} cycles, beta {params['beta']:.12g} cycles"
                    )


if __name__ == "__main__":
    main()
