# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python's schedule summary for the flat three-drive guide kernel."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.summary import summary

from tests.test_schedule_summary import LANES, POLICIES, SMALL, Q, compiled_lines, three_lines


def main():
    unlimited = pulse.ControlSystem()
    rows = {
        policy: summary(
            compiled_lines(three_lines, policy, LANES if "rcp" in policy else unlimited),
            *Q,
        )
        for policy in POLICIES
    }
    rows["refused"] = summary(compiled_lines(three_lines, "asap", SMALL), *Q)
    Path(__file__).with_name("schedule_usage.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
