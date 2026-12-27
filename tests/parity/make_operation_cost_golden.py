# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python controller operation tables in their canonical class order."""

import json
from pathlib import Path

from cudaq_pulse.controller import OpClass, OpCounts, OpCycles


def case(counts, cycles):
    counts = OpCounts().replace(**counts)
    cycles = OpCycles().replace(**cycles)
    return {
        "counts": dict(counts._given()),
        "cycles": dict(cycles._given()),
        "total": counts.total,
        "counts_text": repr(counts),
        "cycles_text": repr(cycles),
    }


def fixture():
    names = [str(kind) for kind in OpClass]
    counts = dict(zip(reversed(names[:-1]), range(1, 13), strict=True))
    cycles = dict(zip(reversed(names), range(2, 15), strict=True))
    return {
        "classes": names,
        "cases": [
            case({}, {}),
            case({"exp": 1, "add": 8, "load": 0}, {"loop": 2, "div": 20, "load": 0}),
            case(counts, cycles),
            case({"mul": 2**64 - 1, "popcount": 7}, {"sqrt": 2**64 - 1}),
        ],
    }


if __name__ == "__main__":
    path = Path(__file__).with_name("operation_cost.json")
    path.write_text(json.dumps(fixture(), indent=2) + "\n", encoding="utf-8")
