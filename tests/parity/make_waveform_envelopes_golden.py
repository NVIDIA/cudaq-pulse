# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the Python waveform-envelopes example's per-cycle I/Q samples."""

import json
import runpy
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.controller import sample_waveform

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/29_waveform_envelopes.py"
GOLDEN = ROOT / "tests/parity/waveform_envelopes.json"


def fixture():
    """Compile the published example and sample each exported drive."""
    example = runpy.run_path(str(EXAMPLE))
    system = pulse.quantum_system("transmon_surface17")
    program = pulse.compile(example["every_envelope"], quantum_system=system).lower(
        system.qudits[0],
        duration=20 * pulse.ns,
        sigma=5 * pulse.ns,
        drag_beta=0.25 * pulse.ns,
        tanh_sigma=2 * pulse.ns,
        flat_top_duration=60 * pulse.ns,
        flat_top_width=40 * pulse.ns,
    )
    drives = [
        event for event in program.export_to_controller()["events"] if event["kind"] == "drive"
    ]
    result = []
    for name, event in zip(example["EXPECTED"], drives, strict=True):
        waveform = event["waveform"]
        cycles = event["duration_cycles"]
        samples = sample_waveform(waveform, cycles)
        result.append(
            {
                "name": name,
                "shape": waveform["shape"],
                "start_cycles": event["start_cycles"],
                "duration_cycles": cycles,
                "samples": {"re": samples.real.tolist(), "im": samples.imag.tolist()},
            }
        )
    return result


if __name__ == "__main__":
    rows = [
        json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) for row in fixture()
    ]
    GOLDEN.write_text("[\n  " + ",\n  ".join(rows) + "\n]\n", encoding="utf-8")
