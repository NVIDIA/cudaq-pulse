# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the Python repetition-code schedules and CPU readout results."""

import json
import runpy
from pathlib import Path

from cudaq_pulse.quantum_systems.base import layout_frequencies

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "docs/tutorials/scripts/realtime_decoding.py"
GOLDEN = ROOT / "docs/rust/targets/realtime_decoding.json"


def result_summary(tutorial, result):
    syndrome, probability = tutorial["syndrome_read"](result)
    return {
        "syndrome": syndrome,
        "probability": probability,
        "decoder_used": tutorial["decoder_used"](result),
        "restored": tutorial["data_restored"](result),
    }


def fixture():
    tutorial = runpy.run_path(str(SOURCE))
    call = tutorial["call"]
    system = tutorial["system"]
    modes = tuple(range(5))
    description = system._description
    frequencies = layout_frequencies(description, modes)
    return {
        "timing": [call.submit_cycles, call.submit_duration_cycles, call.due_cycles],
        "frame_hz": [frequencies.get(q, description.qudits[q]._frame_hz) for q in modes],
        "drive_scale": [description.drive_amplitude_scale(q) for q in modes],
        "late": [
            result_summary(tutorial, tutorial["results"][error]) for error in tutorial["ERRORS"]
        ],
        "in_time": result_summary(tutorial, tutorial["in_time"]),
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), indent=2, sort_keys=True) + "\n")
