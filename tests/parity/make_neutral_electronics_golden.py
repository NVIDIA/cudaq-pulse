# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the atom-row electronics example and its compile target."""

import contextlib
import io
import json
import runpy
from pathlib import Path

from cudaq_pulse._target import export

ROOT = Path(__file__).resolve().parents[2]


def run():
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        example = runpy.run_path(str(ROOT / "examples/neutral_atom/control_electronics.py"))
    system = example["system"]
    target = export(system, system.control_system)
    destination = ROOT / "examples/rust/targets/neutral_atom_control_electronics.json"
    destination.write_text(json.dumps(target, separators=(",", ":"), sort_keys=True) + "\n")
    Path(__file__).with_name("neutral_atom_control_electronics.txt").write_text(
        "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
        "All rights reserved.\n"
        "# SPDX-License-Identifier: Apache-2.0\n\n" + output.getvalue()
    )


if __name__ == "__main__":
    run()
