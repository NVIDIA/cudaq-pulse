# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate Python's targets, normalized definitions, and invalid paths."""

import json
from copy import deepcopy
from pathlib import Path

from cudaq_pulse import QuantumSystem, QuantumSystemDefinitionError, quantum_system
from cudaq_pulse._system import _quantum_data
from cudaq_pulse._target import canonical_bytes, export
from cudaq_pulse.quantum_systems._shipped_calibrations import SHIPPED as SHIPPED_CALIBRATIONS
from cudaq_pulse.quantum_systems.calibration import Calibration

SYSTEMS = Path(__file__).with_name("systems")
FRAME_FREQUENCIES = SYSTEMS / "frame_frequencies.json"
REGISTERED = SYSTEMS.parent / "targets/registered_systems.json"
CALIBRATIONS = SYSTEMS.parent / "targets/registered_calibrations.json"
BOUND_BACKEND = SYSTEMS.parent / "targets/bound_backend.json"
BOUND_BACKEND_GOLDEN = BOUND_BACKEND.with_suffix(".golden.json")
MEASUREMENT_CIRCUIT = SYSTEMS.parent / "targets/measurement_circuit.json"
REGISTERED_MEASUREMENT = SYSTEMS.parent / "targets/registered_measurement.json"
SHIPPED = {
    "atom_array.json": "atom_array:4:grid",
    "cat_chain.json": "cat_chain:2",
    "transmon_lattice.json": "transmon_lattice:4",
    "transmon_surface17.json": "transmon_surface17",
}


def system_data(system, source):
    data = system.as_dict()
    # Preserve the file's writer version across Python builds.
    if "written_by" in source:
        data["written_by"] = source["written_by"]
    else:
        data.pop("written_by")
    return data


def frame_frequency_data():
    registered = {name: quantum_system(name).qudit_freq.tolist() for name in SHIPPED.values()}
    inline = {}
    for target in sorted(SYSTEMS.glob("*.target.json")):
        name = target.name.removesuffix(".target.json")
        inline[name] = QuantumSystem.load(SYSTEMS / f"{name}.json").qudit_freq.tolist()
    return {"registered": registered, "inline": inline}


def registered_system_data():
    descriptions = {}
    for name in SHIPPED.values():
        system = quantum_system(name)
        target = system._description
        data = _quantum_data(target)
        for index, entry in target._levels_zz:
            data["residual_zz"][index]["levels"] = list(entry.levels)
        data.update(name=name, clock_ghz=system.clock_ghz, layout=list(system.layout))
        if target.sites:
            data["sites"] = [list(position) for position in target.sites]
            if target.zones:
                data["zones"] = {zone: sorted(sites) for zone, sites in target.zones.items()}
        descriptions[name] = data
    return descriptions


def registered_calibration_data():
    return {
        name: {"default_run": default, "runs": sorted(runs)}
        for name, (_, default, runs, *_rest) in SHIPPED_CALIBRATIONS.items()
    }


def bound_backend_system_data():
    class FixtureBackend:
        name = "fixture"
        backend_id = "unit-test-1"

    source = json.loads(BOUND_BACKEND.read_bytes())
    system = QuantumSystem.from_dict(source, backends=[FixtureBackend()])
    return {"system": system_data(system, source), "target": export(system)}


def measurement_circuit_data():
    calibration = Calibration.load("transmon_surface17")
    auxiliary_hz = calibration.circuit("X2").f01_hz(0.1)
    data_hz = calibration.circuit("D4").f01_hz(0.15)
    return {
        "auxiliary_hz": auxiliary_hz,
        "data_hz": data_hz,
        "exchange_hz": calibration.exchange_hz("X2-D4", auxiliary_hz, data_hz),
        "d4_detuning_at_quarter_flux_hz": calibration.detuning_for_flux("D4", 0.25),
        "d4_flux_at_500_mhz_detuning": calibration.flux_for_detuning("D4", 500e6),
        "d4_charging_energy_hz": calibration.entry("qudits", "D4", "ec")["value"],
        "x2_d4_idle_exchange_hz": calibration.exchange_hz("X2-D4"),
        "x2_d4_exchange_with_retuned_auxiliary_hz": calibration.exchange_hz(
            "X2-D4", auxiliary_hz=auxiliary_hz
        ),
        "x2_d4_exchange_at_4_4_ghz_hz": calibration.exchange_hz("X2-D4", data_hz=4.4e9),
        "x2_d4_idle_zz_hz": calibration.idle_zz_hz("X2-D4"),
        "x2_detuning_at_quarter_flux_hz": calibration.detuning_for_flux("X2", 0.25),
    }


def registered_measurement_data():
    calibration = json.loads((SYSTEMS / "measurement-data.json").read_bytes())["calibration"]
    calibration["coupling"]["charge_coupling_g_c"]["idle_exchange"] = {}
    items = []
    for name, label in (("transmon_lattice:4", "Q0"), ("transmon_surface17", "D1")):
        data = deepcopy(calibration)
        groups = [
            data["qudits"],
            *data["single_qubit_gates"].values(),
            data["readout"]["assignment"],
        ]
        for group in groups:
            group[label] = group.pop("Q0")
        source = {"name": name, "calibration": data, "measurement_run": "run-b"}
        system = QuantumSystem.from_dict(source)
        items.append(
            {"source": source, "system": system_data(system, source), "target": export(system)}
        )
    return items


def main():
    REGISTERED_MEASUREMENT.write_bytes(canonical_bytes(registered_measurement_data()))
    MEASUREMENT_CIRCUIT.write_bytes(canonical_bytes(measurement_circuit_data()))
    BOUND_BACKEND_GOLDEN.write_bytes(canonical_bytes(bound_backend_system_data()))
    CALIBRATIONS.write_bytes(canonical_bytes(registered_calibration_data()))
    REGISTERED.write_bytes(canonical_bytes(registered_system_data()))
    for path in sorted(SYSTEMS.glob("*.json")):
        if path.name in {"problems.json", FRAME_FREQUENCIES.name} or path.name.endswith(
            (".system.json", ".target.json")
        ):
            continue
        source = json.loads(path.read_bytes())
        system = QuantumSystem.from_dict(source)
        target = path.with_suffix(".target.json")
        target.write_bytes(canonical_bytes(export(system)))
        normalized = path.with_suffix(".system.json")
        data = canonical_bytes(system_data(system, source))
        if data != canonical_bytes(source):
            normalized.write_bytes(data)
        else:
            normalized.unlink(missing_ok=True)

    path = SYSTEMS / "problems.json"
    problems = json.loads(path.read_bytes())
    for case in problems:
        if case["kind"] != "invalid":
            continue
        try:
            QuantumSystem.from_dict(case["input"])
        except QuantumSystemDefinitionError as error:
            case["paths"] = sorted({problem.path for problem in error.problems})
        else:
            raise ValueError(f"invalid system accepted: {case['name']}")
    path.write_text(json.dumps(problems, indent=2) + "\n", encoding="utf-8")
    FRAME_FREQUENCIES.write_text(
        json.dumps(frame_frequency_data(), indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
