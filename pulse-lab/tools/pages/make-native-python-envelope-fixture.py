# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the sampled waveform regression fixture using the pinned native SDK."""

import importlib.util
import json
import re
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit

PAGES = Path(__file__).resolve().parent
SOURCE = PAGES.parents[1] / "console/src/pulse/browser/examples/waveform-suite.py"


def main():
    fixture = importlib.util.spec_from_file_location("waveform_suite", SOURCE)
    module = importlib.util.module_from_spec(fixture)
    fixture.loader.exec_module(module)
    system = pulse.quantum_system(
        name="Pulse Lab waveform oracle",
        clock_ghz=2,
        qudits={0: PhysicalQudit(0, 5e9, 0, 0, drive=Drive(amplitude_scale_rad_per_ns=1))},
    )
    beta = 0.35
    points = []
    for amplitude in (0.125, 0.2):
        program = module.waveform_suite.lower(system.qudits[0], amplitude, beta)
        artifact = program.export_to_controller(sample_rate_ghz=2)
        events = [
            {
                "start_cycles": event["start_cycles"],
                "duration_cycles": event["duration_cycles"],
                "samples": event["samples"],
            }
            for event in artifact["events"]
        ]
        points.append(
            {
                "amplitude": amplitude,
                "events": events,
                "cycles": sum(row["duration_cycles"] for row in events),
            }
        )
    build = (PAGES / "build-browser-engine.sh").read_text(encoding="utf-8")
    revision = re.search(r"^pulse_revision=([0-9a-f]{40})$", build, re.MULTILINE).group(1)
    data = {
        "format": "cudaq-pulse.lab.native-python-envelopes/1",
        "core_revision": revision,
        "sample_rate_ghz": 2,
        "beta": beta,
        "points": points,
    }
    (PAGES / "native-python-envelopes.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
