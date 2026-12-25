# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture example 26 with each finished calibration applied at the next batch."""

import json
import runpy
from pathlib import Path

import numpy as np
from cudaq_pulse.classical import calibration as cal
from cudaq_pulse.quantum_systems.base import layout_anharmonicities, layout_frequencies

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).with_name("drift_following.json")


def fixture():
    example = runpy.run_path(str(ROOT / "examples/26_drift_following.py"))
    system = example["qs"]
    carrier = example["qudit_index"]
    qudit = system.physical_qudits[carrier]
    nominal_hz = qudit.frequency_hz
    fixed = example["fringe_top"].lower(system.qudits[carrier])
    rng = np.random.default_rng(5)
    seed = rng.bit_generator.state["state"]
    drift = example["Drift"]({carrier: {"frequency_hz": example["wander"]}}, seed=5)
    run_batch = example["run_batch"]
    trace = []

    class BatchExchange:
        program = fixed
        written_hz = 0
        mean_hz = 0.0
        sigma_hz = example["prior_sigma_hz"]
        counts = None

        def get(self):
            batch = len(trace)
            if batch == example["batches"]:
                return None
            qpu = drift(system, batch * example["batch_time"])
            offset_hz = qpu.true_qudits[carrier].frequency_hz - nominal_hz
            trace.append(
                {
                    "offset_hz": offset_hz,
                    "written_hz": int(self.written_hz),
                    "fixed_error": run_batch(fixed, qpu),
                    "tracking_error": run_batch(self.program, qpu),
                }
            )
            wait_ns, phase = cal.ramsey_setting(self.mean_hz, self.sigma_hz, max_wait_ns=2000.0)
            probability = cal.ramsey_probability(wait_ns, phase, offset_hz)
            return batch, [
                (wait_ns, phase, int(rng.random() < probability))
                for _ in range(example["ramsey_shots"])
            ]

        def put(self, update):
            if update == "ready":
                return
            if isinstance(update, dict):
                self.counts = update
                return
            _, self.mean_hz, self.sigma_hz, fresh = update
            trace[-1]["mean_hz"] = self.mean_hz
            trace[-1]["sigma_hz"] = self.sigma_hz
            if fresh is not None:
                self.written_hz, self.program = fresh

    exchange = BatchExchange()
    example["calibration_worker"](exchange, exchange)
    return {
        "seed_state": str(seed["state"]),
        "seed_increment": str(seed["inc"]),
        "model": {
            "nominal_hz": nominal_hz,
            "carrier_hz": layout_frequencies(system._description, (carrier,))[carrier],
            "anharmonicity_hz": layout_anharmonicities(system._description, (carrier,), (3,))[
                carrier
            ],
            "t1_ns": qudit.t1_us * 1000.0,
            "t2_ns": qudit.t2_star_us * 1000.0,
            "thermal": qudit.thermal_population,
            "drive_scale": system.drive_amplitude_scale(carrier),
            "half_pi_amplitude": example["half_pi_amplitude"],
        },
        "counts": exchange.counts,
        "trace": trace,
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), indent=2, sort_keys=True) + "\n")
