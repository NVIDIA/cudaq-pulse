# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python calibration and structured option text for Rust Display tests."""

import json
import math
from pathlib import Path

from cudaq_pulse import QuantumSystem
from cudaq_pulse.classical.calibration import GoldenSection, NelderMead
from cudaq_pulse.compiler import Pass
from cudaq_pulse.quantum_systems.calibration import Calibration
from cudaq_pulse.runtime.simulate import BranchCoverage


def run():
    path = Path(__file__)
    document = json.loads((path.parent / "systems" / "measurement-data.json").read_text())
    system = QuantumSystem.from_dict({"name": "transmon_surface17", "layout": [2, 0, 1]})
    values = {
        "branches": {coverage.name: str(coverage) for coverage in BranchCoverage},
        "passes": {optimization.name: str(optimization) for optimization in Pass},
        "calibration and registers": {
            "shipped calibration": str(Calibration.load()),
            "explicit measurement run": str(Calibration.load(measurement_run="2025-flux-tuning")),
            "inline calibration": str(
                Calibration(
                    document["calibration"],
                    name="inline",
                    measurement_run=document.get("measurement_run"),
                )
            ),
            "empty register": str(system.qudits[:0]),
            "logical register": str(system.qudits[[1, 0, 1]]),
        },
        "calibration searches": {
            "initial golden section": str(GoldenSection.start(-0.0, 1.0, 0.01)),
            "restored golden section": str(
                GoldenSection.from_floats([0.0, 4.0, 1.25, 2.75, -0.0, math.inf, 1e-6])
            ),
            "one-dimensional simplex": str(NelderMead.start([-0.0], 1.0, 0.1)),
            "restored simplex": str(
                NelderMead.from_floats(
                    [
                        0.0,
                        0.0,
                        1.0,
                        0.0,
                        0.0,
                        1.0,
                        2.0,
                        0.0,
                        1.0,
                        3.0,
                        2.0,
                        0.05,
                        -1.0,
                        0.25,
                        0.125,
                    ],
                    dim=2,
                )
            ),
        },
    }
    path.with_name("calibration_register_display.json").write_text(
        json.dumps(values, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    run()
