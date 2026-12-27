# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record the Python reference for the physical T-state tutorial."""

import json
import runpy
from pathlib import Path

from cudaq_pulse._target import export
from cudaq_pulse.quantum_systems.base import layout_anharmonicities, layout_frequencies

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "docs/tutorials/scripts/t_state_injection.py"
GOLDEN = ROOT / "docs/rust/targets/t_state_injection.json"


def fixture():
    reference = runpy.run_path(str(SOURCE))
    system = reference["system"]
    carrier = reference["qubit"].index
    qudit = system.physical_qudits[carrier]
    modes = (carrier,)
    description = system._description
    measured = reference["measured_fidelity"]
    ground = reference["ground"]
    compiled = reference["compiled"]
    single_attempt = compiled.lower(reference["qubit"], 1, reference["Z_AXIS"])
    call = single_attempt.classical_report()[0]
    chain = reference["chain"]

    def chain_frames(modes):
        description = chain._description
        frequencies = {index: description.qudits[index]._frame_hz for index in modes}
        frequencies.update(layout_frequencies(description, modes))
        return [frequencies.get(index, 0.0) for index in range(3)]

    cnots = []
    for name in ("first", "second"):
        neighbor = reference[name]
        gate = reference["cnots"][name]
        flipped = [
            reference["target_excited"](reference["cnot_check"], neighbor, excite, *gate)
            for excite in (0, 1)
        ]
        cnots.append(
            {
                "carrier": neighbor.index,
                "frame_hz": chain_frames((1, neighbor.index)),
                "gate": gate,
                "flipped": flipped,
            }
        )

    pulse = reference["pulse"]
    encoded = []
    for axis in (reference["Z_AXIS"], reference["T_AXIS"]):
        prepared = reference["encode_and_measure"].lower(
            reference["source"],
            reference["first"],
            reference["second"],
            *reference["cnots"]["first"],
            *reference["cnots"]["second"],
            axis,
        )
        encoded.append(
            pulse.simulate(prepared, initial_state=[1.0] + [0.0] * 7, **reference["CHAIN"])
        )
    injection = reference["compiled_injection"].lower(
        reference["source"],
        reference["first"],
        reference["second"],
        2,
        *reference["cnots"]["first"],
        *reference["cnots"]["second"],
        reference["T_AXIS"],
    )
    heralds = []
    for mode, most in (("ideal", 3), ("model", 2)):
        for attempts in range(1, most + 1):
            fidelity, acceptance, taken = reference["heralded_fidelity"](attempts, mode)
            heralds.append([acceptance, 1.0 - fidelity, taken])
    injected = []
    for mode in ("ideal", "model"):
        z = reference["injected"](reference["Z_AXIS"], mode)
        t = reference["injected"](reference["T_AXIS"], mode)
        injected.append(
            [
                z.acceptance,
                reference["in_code_space"](z),
                reference["parity"](t),
                reference["encoded_fidelity"](z, t),
            ]
        )
    return {
        "carrier": carrier,
        "label": qudit.label,
        "frame_hz": layout_frequencies(description, modes)[carrier],
        "anharmonicity_hz": layout_anharmonicities(description, modes, (3,)).get(
            carrier, qudit.anharmonicity_hz
        ),
        "t1_ns": qudit.t1_us * 1000.0,
        "t2_ns": qudit.t2_star_us * 1000.0,
        "thermal_population": qudit.thermal_population,
        "drive_scale": description.drive_amplitude_scale(carrier),
        "confusion": qudit.readout.confusion,
        "control_system": export(system, reference["control_system"])["control_system"],
        "herald_timing": [call.submit_cycles, call.due_cycles, call.slack_cycles],
        "heralds": heralds,
        "ground_infidelity": [
            1.0 - measured(mode, initial_state=ground) for mode in ("ideal", "model")
        ],
        "thermal_infidelity": [1.0 - measured(mode) for mode in ("ideal", "model")],
        "cnots": cnots,
        "chain_drive_scales": [chain._description.drive_amplitude_scale(i) for i in range(3)],
        "chain_frame_hz": chain_frames((0, 1, 2)),
        "chain_state": [reference["in_code_space"](encoded[0]), reference["parity"](encoded[1])],
        "injection_duration_cycles": round(float(injection.duration) * chain.clock_ghz),
        "injection_calls": [
            [row.submit_cycles, row.due_cycles, row.slack_cycles]
            for row in injection.classical_report()
        ],
        "injected": injected,
    }


if __name__ == "__main__":
    GOLDEN.write_text(
        json.dumps(fixture(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
