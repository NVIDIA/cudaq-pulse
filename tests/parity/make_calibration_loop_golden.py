# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture calibration log ordering, tracking error and partial parameter updates."""

import json
from dataclasses import asdict
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.classical.loop import Estimate, EstimateLog, ParameterStore


def fixture():
    log = EstimateLog()
    log.record(-1, "phase Ω", -0.0, truth=-0.5, time_s=0.0)
    log.record(0, "wait", 64.0, uncertainty=0.25)
    recorded = [asdict(entry) for entry in log.entries]
    extended = [
        Estimate(1, "phase Ω", 1.0, uncertainty=0.125, truth=0.75, time_s=2.0),
        Estimate(2, "phase Ω", 200.0),
    ]
    log.extend(iter(extended))
    errors = {}
    for name in ("wait", "unknown'\"Ω"):
        try:
            log.tracking_error(name)
        except pulse.InvalidValueError as error:
            errors[name] = str(error)
        else:
            raise AssertionError(f"unexpected tracking error for {name}")

    store = ParameterStore({"phase": 0.25, "wait": 20.0})
    store.set("gain", 3.0, iteration=1)
    store.update({"phase": 0.75, "wait": 64.0}, iteration=2)
    try:
        store.update({"phase": 1.25, "wait": float("nan"), "gain": 9.0}, iteration=3)
    except pulse.InvalidValueError as error:
        failed_update = str(error)
    else:
        raise AssertionError("the store accepted a non-finite parameter")

    return {
        "log": {
            "recorded": recorded,
            "extended": [asdict(entry) for entry in extended],
            "entries": [asdict(entry) for entry in log.entries],
            "series": {
                name: [asdict(row) for row in log.series(name)]
                for name in ("phase Ω", "wait", "unknown")
            },
            "tracking_error": log.tracking_error("phase Ω"),
            "tracking_errors": errors,
            "json": log.to_json(),
            "text": str(log),
        },
        "store": {
            "history": [asdict(change) for change in store.history],
            "snapshot": store.snapshot(),
            "version": store.version,
            "failed_update": failed_update,
        },
    }


if __name__ == "__main__":
    Path(__file__).with_name("calibration_loop_behavior.json").write_text(
        json.dumps(fixture(), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
