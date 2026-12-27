# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the text of Python calibration records and definition diagnostics."""

import json
from pathlib import Path

from cudaq_pulse import Problem
from cudaq_pulse.classical.loop import Estimate, ParameterStore, Update


def run() -> None:
    store = ParameterStore({"zed": 1.0, "alpha": -0.0, "echo'Ω": 8e-7})
    initial = str(store)
    store.set("zed", 12.5, iteration=7)
    values = {
        "empty store": str(ParameterStore()),
        "initial store": initial,
        "updated store": str(store),
        "initial update": str(store.history[1]),
        "later update": str(store.history[-1]),
        "quoted update": str(Update("echo'\"Ω\n", 5e19, 9, -1)),
        "estimate with absent extras": str(Estimate(0, "t1_us", 21.3)),
        "estimate with all extras": str(Estimate(2, "line'Ω", -0.0, 2e-7, 20.0, 3.5)),
        "problem with path and fix": str(
            Problem(
                "duration must be positive",
                "controllers[0].duration",
                fix="choose a positive duration",
            )
        ),
        "problem with neither path nor fix": str(Problem("bad declaration")),
        "problem with empty fix": str(Problem("unknown program", "name", fix="")),
        "problem with fix only": str(Problem("bad declaration", fix="remove the extra field")),
    }
    Path(__file__).with_name("calibration_record_display.json").write_text(
        json.dumps(values, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    run()
