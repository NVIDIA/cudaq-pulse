# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a bounded calibration run from the Python example."""

import json
import math
import runpy
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems.base import layout_anharmonicities, layout_frequencies

from tests._sources import source_file

GOLDEN = Path(__file__).with_name("pipelined_calibration.json")
BATCHES = 4


def shot_count(p, uniform, shots):
    accumulated = 0.0
    for count in range(shots):
        accumulated += math.comb(shots, count) * p**count * (1 - p) ** (shots - count)
        if accumulated >= uniform:
            return count
    return shots


def fixture():
    example = runpy.run_path(str(source_file("examples/24_pipelined_calibration.py")))
    nominal = example["quantum_system"]
    qudit = nominal.physical_qudits[0]
    true = nominal.replace(
        qudits={
            **nominal.physical_qudits,
            0: qudit.replace(frequency_hz=qudit.frequency_hz + example["hidden_offset_hz"]),
        }
    )
    program = (
        pulse.compile(example["pi_train"], quantum_system=nominal)
        .lower(nominal.qudits[0], example["repetitions"], example["pi_amplitude"], 0.0)
        .generic
    )
    # Keep both ends and the middle of each axis, with two intermediate points.
    grid = example["settings"].reshape(25, 25, 2)[::6, ::6].reshape(-1, 2)
    probabilities = [
        example["excited_population"](program.bind(list(setting)), true) for setting in grid
    ]
    compiled = program.bind(list(grid[0])).export_to_controller(
        version=2, sample_rate_ghz=example["sample_rate_ghz"]
    )
    event = compiled["events"][0]
    schedule = {key: event[key] for key in ("duration_cycles", "trips", "period_cycles")}
    settings_per_batch = example["settings_per_batch"]
    shots_count = example["shots_count"]
    rng = np.random.default_rng(1)
    normals = rng.standard_normal((BATCHES, len(grid), settings_per_batch))
    uniforms = np.random.default_rng(2).random((BATCHES, settings_per_batch))

    def suggest(optimizer, batch):
        mean, covariance = optimizer.posterior()
        root = np.linalg.cholesky(covariance + 1e-6 * np.eye(len(grid)))
        return (mean[:, None] + root @ normals[batch]).argmax(axis=0).tolist()

    runs = {}
    for pipelined in (False, True):
        optimizer = example["ThompsonSampler"](grid)
        indices = suggest(optimizer, 0)
        chosen, counts = [], []
        for batch in range(BATCHES):
            chosen.append(indices)
            last = batch == BATCHES - 1
            upcoming = suggest(optimizer, batch + 1) if pipelined and not last else None
            observed = [
                shot_count(probabilities[index], uniforms[batch, slot], shots_count)
                for slot, index in enumerate(indices)
            ]
            counts.append(observed)
            optimizer.observe(indices, [count / shots_count for count in observed])
            if not last:
                indices = suggest(optimizer, batch + 1) if upcoming is None else upcoming
        runs["pipelined" if pipelined else "serial"] = {
            "chosen": chosen,
            "counts": counts,
            "best": optimizer.best(),
        }
    return {
        "settings": grid.tolist(),
        "probabilities": probabilities,
        "normals": normals.transpose(0, 2, 1).tolist(),
        "uniforms": uniforms.tolist(),
        "runs": runs,
        "schedule": schedule,
        "simulation": {
            "frequency_hz": layout_frequencies(true._description, (0,))[0],
            "anharmonicity_hz": layout_anharmonicities(true._description, (0,), (3,))[0],
            "t1_ns": 1e3 * qudit.t1_us,
            "t2_ns": 1e3 * qudit.t2_star_us,
            "thermal": qudit.thermal_population,
            "scale_rad_per_ns": true.drive_amplitude_scale(0),
        },
    }


if __name__ == "__main__":
    GOLDEN.write_text(
        json.dumps(fixture(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )
