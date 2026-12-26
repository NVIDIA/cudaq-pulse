# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture calibrated targets and output for the Rust hardware composition examples."""

import contextlib
import io
import json
import runpy
from pathlib import Path

from cudaq_pulse._target import export

ROOT = Path(__file__).resolve().parents[2]
COPYRIGHT = (
    "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
    "All rights reserved.\n"
    "# SPDX-License-Identifier: Apache-2.0\n\n"
)


def target_file(relative, value):
    (ROOT / relative).write_text(json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n")


def tutorial_fixture(variant):
    path = ROOT / f"docs/tutorials/scripts/compose_control_hardware-{variant}.py"
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        tutorial = runpy.run_path(str(path))
    chip = tutorial["chip"]
    return {
        "early": export(chip, tutorial["rack"].control_system),
        "late": export(chip, tutorial["later"].control_system),
        "quarter_rate": tutorial.get("quarter_rate"),
    }


def run():
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        example = runpy.run_path(str(ROOT / "examples/35_compose_control_hardware.py"))
    target_file(
        "examples/rust/targets/composed_hardware_example35.json",
        export(example["qs"], example["control_system"]),
    )
    Path(__file__).with_name("hardware_composition_example.txt").write_text(
        COPYRIGHT + output.getvalue()
    )
    target_file(
        "docs/rust/targets/compose_control_hardware.json",
        {key: tutorial_fixture(key) for key in ("transmons", "cat-qubits")},
    )


if __name__ == "__main__":
    run()
