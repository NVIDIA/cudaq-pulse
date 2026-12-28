# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check an authored transition-tone workflow through the installed Python and Rust compilers."""

import argparse
import math
import os
import subprocess
import tempfile

from pulselab.visual_program import generate_visual

from .check_visual_parity import check_pinned_program, controller_drives, materialize
from .engine_fixture import EngineFixture, read_profile

DRIVE = {"id": "d", "kind": "drive", "carrier": 0}
STARTS = (0, 12, 32, 60, 76, 92, 116)
DURATIONS = (12, 20, 28, 16, 16, 24, 16)
SHIFT_HZ = 7_500_000
SET_HZ = 3_900_000_000


def op(name, kind, **fields):
    return {"id": name, "kind": kind, "channel": "d", **fields}


def graph():
    return {
        "version": 2,
        "name": "transition_tones",
        "channels": [DRIVE],
        "operations": [
            op("default-before", "square", duration_ns=12, amplitude=0.05),
            op("upper-before", "square", transition=[1, 2], duration_ns=20, amplitude=0.06),
            op("upper-shift-frequency", "frequency", transition=[1, 2], hz=SHIFT_HZ),
            op("upper-shift-phase", "phase", transition=[1, 2], radians=0.125),
            op(
                "upper-shifted-drive",
                "gaussian",
                transition=[1, 2],
                duration_ns=28,
                sigma_ns=7,
                amplitude=0.07,
            ),
            {
                "id": "shape",
                "kind": "waveform",
                "result": "envelope",
                "shape": "square",
                "duration_ns": 16,
                "amplitude": 0.08,
            },
            op("default-play", "drive_waveform", waveform="envelope"),
            op("upper-set-frequency", "set_frequency", transition=[1, 2], hz=SET_HZ),
            op("upper-set-phase", "set_phase", transition=[1, 2], radians=0.25),
            op("upper-set-play", "drive_waveform", transition=[1, 2], waveform="envelope"),
            op("explicit-default-phase", "set_phase", transition=[0, 1], radians=0.375),
            op("aliased-default", "square", duration_ns=24, amplitude=0.09),
            op("upper-after-default", "square", transition=[1, 2], duration_ns=16, amplitude=0.1),
        ],
    }


def check_validation():
    first = graph()
    expected = generate_visual("python", first)
    assert "transition" not in expected["program"]["operations"][0]
    first["operations"][0]["transition"] = None
    assert generate_visual("python", first) == expected
    for channel, levels in [
        (DRIVE, [1, 1]),
        (DRIVE, []),
        (DRIVE, [0, 128]),
        (DRIVE, ["1", 2]),
        ({**DRIVE, "line": "secondary"}, [1, 2]),
        ({"id": "d", "kind": "coupling", "carriers": [0]}, [1, 2]),
    ]:
        invalid = {
            **graph(),
            "channels": [channel],
            "operations": [op("bad-tone", "square", transition=levels)],
        }
        try:
            generate_visual("python", invalid)
        except ValueError as error:
            assert "Transition" in str(error) or "transition" in str(error), error
        else:
            raise AssertionError(f"Accepted unsupported transition {levels!r} on {channel!r}")
    invalid = {
        **graph(),
        "channels": [{"id": "d", "kind": "readout", "carrier": 0}],
        "operations": [op("bad-tone", "phase", transition=[1, 2])],
    }
    try:
        generate_visual("rust", invalid)
    except ValueError as error:
        assert "unnamed drive channel" in str(error), error
    else:
        raise AssertionError("Accepted a transition on a readout frame")


def capture_system(engine):
    result = subprocess.run(
        [
            engine.profile["python"],
            "-B",
            "-c",
            "import json, cudaq_pulse as pulse; "
            "print(json.dumps(pulse.quantum_system('transmon_surface17').as_dict()))",
        ],
        cwd=engine.project,
        env={**os.environ, **engine.profile.get("variables", {})},
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    path = "routines/transition-system.json"
    engine.call("create_file", path=path, text=result.stdout)
    return path


def check_events(engine, language, run):
    scheduled = [event for event in run["schedule"]["events"] if event["operation"] == "drive"]
    assert tuple(event["start_ns"] for event in scheduled) == STARTS, (language, scheduled)
    assert tuple(event["duration_ns"] for event in scheduled) == DURATIONS, (language, scheduled)
    assert all(event["qudit"] == 0 for event in scheduled), (language, scheduled)
    drives = controller_drives(engine, run)
    assert len(drives) == len(STARTS), (language, drives)
    default, upper = drives[0]["frequency_hz"], drives[1]["frequency_hz"]
    assert abs(default - upper) > 1e6, (language, default, upper)
    frequency = (default, upper, upper + SHIFT_HZ, default, SET_HZ, default, SET_HZ)
    # The final return to the upper tone includes the controller's phase
    # continuity correction. Compare that phase between the compiled runs.
    phase = (0, 0, 0.125, 0, 0.25, 0.375, None)
    results = tuple((event["frequency_hz"], event["phase_rad"]) for event in drives)
    for actual, hz, radians in zip(results, frequency, phase, strict=True):
        assert math.isclose(actual[0], hz, rel_tol=0, abs_tol=1e-5), (language, actual, hz)
        assert math.isfinite(actual[1]), (language, actual)
        if radians is not None:
            delta = math.remainder(actual[1] - radians, 2 * math.pi)
            assert abs(delta) < 1e-8, (language, actual, radians)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--scratch")
    options = parser.parse_args()
    check_validation()
    with tempfile.TemporaryDirectory(
        prefix="visual-transitions-", dir=options.scratch
    ) as directory:
        with EngineFixture(directory, read_profile(options.profile)) as engine:
            system_file = capture_system(engine)
            authored = graph()
            saved = engine.call(
                "save_visual", path="visual/transition-tones.pulse.json", program=authored
            )
            observed = {}
            for language in ("python", "rust"):
                materialized = materialize(engine, language, saved)
                run = engine.run_source(
                    language,
                    authored["name"],
                    materialized,
                    mode="compile",
                    overrides={"system_file": system_file},
                )
                check_pinned_program(engine, run, authored, saved["revision"], materialized)
                observed[language] = check_events(engine, language, run)
            for python, rust in zip(observed["python"], observed["rust"], strict=True):
                assert math.isclose(python[0], rust[0], rel_tol=0, abs_tol=1e-5), observed
                assert abs(math.remainder(python[1] - rust[1], 2 * math.pi)) < 1e-8, observed
            print("PASS Python and Rust default, 0→1 and 1→2 tone states agree:")
            print("start ns | duration ns | frequency Hz | phase rad")
            for start, duration, (hz, phase) in zip(
                STARTS, DURATIONS, observed["python"], strict=True
            ):
                print(f"{start:>8} | {duration:>11} | {hz:>12.5f} | {phase:.6f}")


if __name__ == "__main__":
    main()
