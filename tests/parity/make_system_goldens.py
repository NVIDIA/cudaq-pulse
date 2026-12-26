# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate Python's targets, normalized definitions, and invalid paths."""

import json
from pathlib import Path

from cudaq_pulse import QuantumSystem, QuantumSystemDefinitionError, quantum_system
from cudaq_pulse._system import _quantum_data
from cudaq_pulse._target import canonical_bytes, export
from cudaq_pulse.quantum_systems._shipped_calibrations import SHIPPED as SHIPPED_CALIBRATIONS

SYSTEMS = Path(__file__).with_name("systems")
FRAME_FREQUENCIES = SYSTEMS / "frame_frequencies.json"
REGISTERED = SYSTEMS.parent / "targets/registered_systems.json"
CALIBRATIONS = SYSTEMS.parent / "targets/registered_calibrations.json"
BOUND_BACKEND = SYSTEMS.parent / "targets/bound_backend.json"
BOUND_BACKEND_GOLDEN = BOUND_BACKEND.with_suffix(".golden.json")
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


def main():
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
