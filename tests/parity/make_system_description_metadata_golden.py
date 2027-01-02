# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture physical-system metadata through Python's public accessors."""

import copy
import json
from collections.abc import Mapping
from pathlib import Path

from cudaq_pulse import InvalidValueError, NotFoundError, QuantumSystem, quantum_system


def decay_values(values):
    return {
        index: (
            {str(pair): float(time) for pair, time in value.items()}
            if isinstance(value, Mapping)
            else None
            if value is None
            else float(value)
        )
        for index, value in values.items()
    }


def error_message(operation, *args):
    try:
        operation(*args)
    except (NotFoundError, InvalidValueError) as error:
        return str(error)
    raise AssertionError(
        "The oracle expected a missing carrier or coupling, or the same qudit twice"
    )


def describe(system):
    return {
        "attribution": system.attribution,
        "frequency_frame": system.frequency_frame,
        "anharmonicities": system.anharmonicities,
        "t1_times": decay_values(system.t1_times),
        "t2_times": decay_values(system.t2_times),
        "t2_echo_times": decay_values(system.t2_echo_times),
        "thermal_populations": system.thermal_populations,
        "couplings": [[row.qudits, row.strength_hz] for row in system.couplings],
        "coupling_map": system.coupling_map,
        "connectivity_graph": system.connectivity_graph(),
        "drive_scale": {
            index: system.drive_amplitude_scale(index) for index in system.physical_qudits
        },
    }


def constructor_sources(path):
    registered = quantum_system("transmon_surface17")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["control_system"] = {"controllers": [{}]}
    inline = QuantumSystem.from_dict(data)
    loaded = QuantumSystem.load(path)
    explicit = QuantumSystem(
        inline._base_target,
        name=inline.name,
        layout=inline.layout,
        control_system=inline.control_system,
        source="lab calibration workbook",
    )
    assert explicit.fingerprint == inline.fingerprint
    return {
        "registered": registered.source,
        "registered_data": QuantumSystem.from_dict({"name": registered.name}).source,
        "parameterized": quantum_system("transmon_lattice:3").source,
        "data": inline.source,
        "explicit": explicit.source,
        "file": loaded.source.replace(str(path), "{path}", 1),
        "controller_replacement": inline.replace(control_system=inline.control_system).source,
        "definitions_replacement": registered.replace(mlir_definitions={}).source,
    }


def metadata_fixture():
    directory = Path(__file__).with_name("systems")
    files = ("oscillator.system.json", "offset.system.json", "neutral-atom.system.json")
    inputs = {file: json.loads((directory / file).read_text()) for file in files}
    result = {file: describe(QuantumSystem.from_dict(source)) for file, source in inputs.items()}
    result["constructor_sources"] = constructor_sources(directory / "oscillator.system.json")

    source = copy.deepcopy(inputs["oscillator.system.json"])
    del source["qudits"][0]["drive"]["amplitude_scale_rad_per_ns"]
    unscaled = QuantumSystem.from_dict(source)
    system = QuantumSystem.from_dict(inputs["oscillator.system.json"])
    atoms = QuantumSystem.from_dict(inputs["neutral-atom.system.json"])
    result["calibrated_drive_scale"] = unscaled.drive_amplitude_scale(0)
    result["forward_coupling"] = system.coupling(system.qudits[0], system.qudits[1]).qudits
    result["reverse_coupling"] = system.coupling(system.qudits[1], system.qudits[0]).qudits
    result["missing_coupling"] = error_message(system.coupling, system.qudits[0], system.qudits[0])
    result["isolated_coupling"] = error_message(atoms.coupling, atoms.qudits[0], atoms.qudits[1])
    result["missing_drive"] = error_message(system.drive_amplitude_scale, 7)
    return result


def main():
    Path(__file__).with_name("system_description_metadata.json").write_text(
        json.dumps(metadata_fixture(), allow_nan=False, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
