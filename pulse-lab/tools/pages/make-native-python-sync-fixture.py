# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the two-carrier synchronization reference with the pinned native SDK."""

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import cudaq_pulse as pulse

PAGES = Path(__file__).resolve().parent
EXAMPLES = PAGES.parents[1] / "console/src/pulse/browser/examples"


def main():
    source = EXAMPLES / "synchronized-pair.py"
    profile = EXAMPLES / "independent-pair-system.json"
    spec = importlib.util.spec_from_file_location("synchronized_pair", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    system = pulse.QuantumSystem.from_dict(json.loads(profile.read_bytes()))
    points = []
    fields = ("kind", "qudit", "start_cycles", "duration_cycles", "frequency_hz", "phase_rad")
    for detuning_hz, phase_rad in ((1e6, 0.5), (-2e6, -0.4)):
        program = module.synchronized_pair.lower(*system.qudits, detuning_hz, phase_rad)
        result = pulse.simulate(program, levels=2, dt_ns=0.025, seed=391)
        assert list(result.qudits) == [0, 1], (
            "The browser compares physical carrier 0 as the low basis bit."
        )
        points.append(
            {
                "parameters": {"detuning_hz": detuning_hz, "phase_rad": phase_rad},
                "events": [
                    [event.get(key) for key in fields]
                    for event in program.export_to_controller()["events"]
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
    (PAGES / "native-python-sync.json").write_text(
        json.dumps(fixture, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
