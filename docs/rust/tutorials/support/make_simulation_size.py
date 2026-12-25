# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture dimensions and numerical reference values from the simulation-size scripts."""

import json
import math
import runpy
from pathlib import Path
from unittest.mock import patch

import cudaq_pulse as pulse
from cudaq_pulse._target import export
from cudaq_pulse.quantum_systems.base import layout_anharmonicities, layout_frequencies

ROOT = Path(__file__).resolve().parents[4]
GOLDEN = ROOT / "docs/rust/targets/simulation_size.json"


def snapshot(target):
    source = f"docs/tutorials/scripts/simulation_size-{target}.py"
    simulate = pulse.simulate
    runs = []

    def record(*args, **kwargs):
        result = simulate(*args, **kwargs)
        runs.append(
            {
                "dims": list(result.dims),
                "branches": len(result.branches),
                "ground": float(result.density_matrix[0, 0].real),
            }
        )
        return result

    with patch.object(pulse, "simulate", record):
        scope = runpy.run_path(str(ROOT / source))
    system = scope["system"]
    program, dimensions = scope["program"], scope["dims"]
    qudits = list(program.qudits)
    duration = float(program.duration)
    step = scope["step"] if target == "neutral-atoms" else 0.05
    data = {
        "source": source,
        "modes": qudits,
        "names": [scope["names"][q] for q in qudits],
        "dims": dimensions,
        "duration": duration,
        "steps": math.ceil(duration / step),
        "step_ns": step,
    }
    first_read = int(target == "cat-qubits")
    data["branches"] = [run["branches"] for run in runs[first_read : first_read + 3]]
    data["timings"] = runs[first_read + 3 :]
    if target == "transmons":
        data["data"] = [q.index for q in scope["data"]]
        data["cz_ns"] = scope["cz_ns"]
        data["physics"] = []
        for count in range(1, 5):
            carriers = list(range(count))
            alphas = layout_anharmonicities(system._description, carriers, [3] * count)
            frequencies = layout_frequencies(system._description, carriers)
            data["physics"].append(
                [
                    {
                        "frequency_hz": frequencies[q],
                        "anharmonicity_hz": alphas[q],
                        "t1_ns": system.physical_qudits[q].t1_us * 1000,
                        "t2_ns": system.physical_qudits[q].t2_star_us * 1000,
                        "thermal": system.physical_qudits[q].thermal_population,
                        "drive_scale": system.drive_amplitude_scale(q),
                    }
                    for q in carriers
                ]
            )
    elif target == "cat-qubits":
        data["drive_scale"] = [system.drive_amplitude_scale(q) for q in (0, 4)]
        data["thermal"] = [system.physical_qudits[q].thermal_population for q in (0, 4)]
        data["t1_ns"] = [system.physical_qudits[q].t1_us * 1000 for q in (0, 4)]
        data["t2_ns"] = [system.physical_qudits[q].t2_star_us * 1000 for q in (0, 4)]
        data["anharmonicity_hz"] = [
            system.physical_qudits[q].anharmonicity_hz or 0.0 for q in (0, 4)
        ]
        buffer = scope["b0"].index
        buffer_physics = system.physical_qudits[buffer]
        assert math.isclose(buffer_physics.t2_star_us, 2 * buffer_physics.t1_us)
        reduced = scope["eliminated"]
        coherence = reduced.density_matrix[0, 2]
        data["pump"] = {
            "buffer_amplitude": scope["buffer_amplitude"],
            "buffer_drive_scale": system.drive_amplitude_scale(buffer),
            "buffer_t1_ns": buffer_physics.t1_us * 1000,
            "modes": list(scope["held"].qudits),
            "dims": scope["held_dims"],
            "duration": float(scope["held"].duration),
            "g2_hz": scope["g2_hz"],
            "eliminated": {
                "dims": list(reduced.dims),
                "ground": float(reduced.density_matrix[0, 0].real),
                "coherence": [float(coherence.real), float(coherence.imag)],
            },
        }
    else:
        targets = [scope["atom_row"](count) for count in range(1, 6)]
        data["targets"] = [export(row) for row in targets]
        data["benchmark_steps"] = [
            math.ceil(250.0 / scope["step_ns"](row, [q.index for q in row.qudits]))
            for row in targets
        ]
        data["drive_scale"] = system.drive_amplitude_scale(0)
        data["t1_ns"] = system.physical_qudits[0].t1_us * 1000
        data["t2_ns"] = system.physical_qudits[0].t2_star_us * 1000
    data["size"] = {
        key: data.pop(key)
        for key in ("modes", "names", "dims", "duration", "steps", "step_ns", "branches", "timings")
    }
    return data


if __name__ == "__main__":
    data = {name: snapshot(name) for name in ("transmons", "cat-qubits", "neutral-atoms")}
    GOLDEN.write_text(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )
