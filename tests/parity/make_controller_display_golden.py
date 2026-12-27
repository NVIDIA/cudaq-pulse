# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python controller and exposure text for the Rust P12 test."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.compiler import QuditExposure
from cudaq_pulse.controller import Shot


def run():
    cases = {
        "default shot": Shot(),
        "periodic shot": Shot(
            overhead=2 * pulse.us, result_transfer=50 * pulse.ns, period=pulse.us
        ),
        "split shot with continued tones": Shot(
            programs_per_shot=4, program_gap=0.125, tones_across_programs="continue"
        ),
        "split shot with restarted tones": Shot(
            overhead=1e-5,
            result_transfer=-0.0,
            programs_per_shot=3,
            program_gap=0.0,
            tones_across_programs="restart",
            outcomes_across_programs=True,
            cut_at="idle",
        ),
        "outside loops": QuditExposure(2, None, 1, 90, 20, 0, 70, True),
        "coupled in a loop": QuditExposure(2, 0, 200, 48, 7, 24, 12, False, 1e-5, 2e-4, 5),
    }
    values = {name: str(value) for name, value in cases.items()}
    Path(__file__).with_name("controller_display.json").write_text(
        json.dumps(values, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    run()
