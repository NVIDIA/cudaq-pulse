# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the two-carrier readout oracle with the pinned native SDK."""

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import cudaq_pulse as pulse

PAGES = Path(__file__).resolve().parent
EXAMPLES = PAGES.parents[1] / "console/src/pulse/browser/examples"


def main():
    source = EXAMPLES / "joint-readout-feedback.py"
    profile = EXAMPLES / "joint-readout-system.json"
    spec = importlib.util.spec_from_file_location("joint_feedback", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    system = pulse.QuantumSystem.from_dict(json.loads(profile.read_bytes()))
    points = []
    fields = ("kind", "qudit", "start_cycles", "duration_cycles", "frequency_hz", "conditions")
    for amplitude in (0.125, 0.22):
        correction = 0.3
        program = module.joint_feedback.lower(*system.qudits, amplitude, correction)
        result = pulse.simulate(program, levels=2, readout="ideal", branches="all", dt_ns=0.025)
        assert list(result.qudits) == [0, 1]
        points.append(
            {
                "parameters": {"amplitude": amplitude, "correction": correction},
                "events": [
                    [event.get(key) for key in fields]
                    for event in program.export_to_controller()["events"]
                ],
                "branches": [
                    [list(branch.levels), branch.probability] for branch in result.branches
                ],
                "populations": result.density_matrix.diagonal().real.tolist(),
            }
        )
    build = (PAGES / "build-browser-engine.sh").read_text(encoding="utf-8")
    fixture = {
        "core_revision": re.search(r"^pulse_revision=([0-9a-f]{40})$", build, re.MULTILINE).group(
            1
        ),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "profile_sha256": hashlib.sha256(profile.read_bytes()).hexdigest(),
        "points": points,
    }
    (PAGES / "native-python-readout.json").write_text(
        json.dumps(fixture, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
