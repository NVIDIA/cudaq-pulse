# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record the Python error-budget tutorial's single-round and retained-loop references."""

import json
import runpy
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import export

ROOT = Path(__file__).resolve().parents[4]
GOLDEN = ROOT / "docs/rust/targets/error_budget.json"


def capture(kind):
    source = f"docs/tutorials/scripts/error_budget-{kind}.py"
    example = runpy.run_path(str(ROOT / source))
    system = example["system"]
    if kind == "transmons":
        round_on = example["round_on"]
        qpu = example["qpu"]
        data = [q.index for q in example["data"]]
        cz_ns = example["cz_ns"]
        scale = 0.0
        idle_simulation = example["relaxed"]
        feedback = (100, 400)
    else:

        def round_on(target):
            return example["check"].lower(target.qudit("C0"), target.qudit("A01"))

        def qpu(delay_ns):
            controller = pulse.Controller(
                feedback_latency_cycles=round(delay_ns * system.clock_ghz)
            )
            return system.replace(control_system=pulse.ControlSystem(controllers=[controller]))

        data = [example["storage"].index]
        cz_ns = 0.0
        scale = example["scale"]
        idle_simulation = example["lost"]
        feedback = (0, 100, 400)

    rounds = []
    for delay in feedback:
        target = qpu(delay) if delay else system
        program = round_on(target)
        budgets = example["budget"](program, target)
        rows = [
            {
                "qudit": row.qudit,
                "label": example["names"][row.qudit],
                "drive": row.drive_cycles,
                "readout": row.readout_cycles,
                "idle": row.idle_cycles,
                "exact": row.exact,
                "budget": budgets[example["names"][row.qudit]],
            }
            for row in program.exposure
        ]
        rounds.append(
            {
                "feedback_ns": delay,
                "control_system": export(target)["control_system"],
                "duration": float(program.duration),
                "rows": rows,
            }
        )
    qudits = []
    for row in rounds[0]["rows"]:
        carrier = row["qudit"]
        qudit = system.physical_qudits[carrier]
        confusion = getattr(qudit.readout, "confusion", None)
        qudits.append(
            {
                "carrier": carrier,
                "label": qudit.label,
                "t1_ns": qudit.t1_us * 1000,
                "t2_ns": qudit.t2_star_us * 1000,
                "thermal": qudit.thermal_population,
                "confusion": [list(part) for part in confusion] if confusion is not None else None,
            }
        )
    return {
        "source": source,
        "qudits": qudits,
        "data": data,
        "cz_ns": cz_ns,
        "scale": scale,
        "idle_simulation": idle_simulation,
        "rounds": rounds,
        "repeated": [
            {
                "loop_index": row.loop,
                "rounds": row.rounds,
                "cycles": row.cycles,
                "idle": row.idle_cycles,
                "decay": row.decay,
            }
            for row in example["many"].exposure
            if example["names"][row.qudit] == ("D5" if kind == "transmons" else "C0")
        ],
    }


if __name__ == "__main__":
    data = {kind: capture(kind) for kind in ("transmons", "cat-qubits")}
    GOLDEN.write_text(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )
