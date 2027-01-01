# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture a shared feedline's controller projection using the pinned Python SDK."""

import argparse
import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import DispersiveReadout, Drive, PhysicalQudit
from pulselab.electronics import build_system


def part(identifier, kind, **fields):
    return {"id": identifier, "kind": kind, "fields": fields}


def rack(tones, memory=512):
    return {
        "version": 1,
        "parts": [
            part("seq", "Sequencer", clock_ghz=1, reference="reference"),
            part("reference", "Reference", ghz=0.1),
            part("dac", "DAC", rate_ghz=2, grid_samples=2, min_samples=2),
            part("adc", "ADC", rate_ghz=2, pipeline_ns=4),
            part("decide", "Discriminator", latency_ns=3),
            part("tones", "Tones", count=tones),
            part("probe-memory", "Memory", samples=memory),
            part("drive-memory", "Memory", samples=memory),
            part(
                "probe",
                "Output",
                sequencer="seq",
                dacs=["dac"],
                tones="tones",
                memory="probe-memory",
            ),
            part(
                "drive",
                "Output",
                sequencer="seq",
                dacs=["dac"],
                tones="tones",
                memory="drive-memory",
            ),
            part(
                "input", "Input", sequencer="seq", adc="adc", discriminator="decide", tones="tones"
            ),
            part("probe-cable", "Cable", delay_ns=5),
            part("drive-cable", "Cable", delay_ns=8),
            part("return0-cable", "Cable", delay_ns=2),
            part("return1-cable", "Cable", delay_ns=7),
        ],
        "lines": [
            {
                "id": "drive0",
                "kind": "drive",
                "carrier": 0,
                "terminal": "drive",
                "stages": ["drive-cable"],
            },
            {
                "id": "probe0",
                "kind": "probe",
                "carrier": 0,
                "terminal": "probe",
                "stages": ["probe-cable"],
            },
            {
                "id": "probe1",
                "kind": "probe",
                "carrier": 1,
                "terminal": "probe",
                "stages": ["probe-cable"],
            },
            {
                "id": "return0",
                "kind": "return",
                "carrier": 0,
                "terminal": "input",
                "stages": ["return0-cable"],
            },
            {
                "id": "return1",
                "kind": "return",
                "carrier": 1,
                "terminal": "input",
                "stages": ["return1-cable"],
            },
        ],
        "wires": [],
        "measurements": [],
    }


@pulse.kernel(schedule="asap")
def overlap(a, b):
    d = get_drive_line(a)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    drive(d, square(20, 0.08))
    sync(d, ra, rb)
    readout(ra, square(40, 0.05))
    readout(rb, square(32, 0.05))


@pulse.kernel(schedule="asap")
def serial(a, b):
    d = get_drive_line(a)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    drive(d, square(20, 0.08))
    sync(d, ra)
    readout(ra, square(40, 0.05))
    sync(ra, rb)
    readout(rb, square(32, 0.05))


@pulse.kernel(schedule="asap")
def raw(a, b):
    d = get_drive_line(a)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    drive(d, square(20, 0.08))
    sync(d, ra, rb)
    acquire(probe(ra, square(40, 0.05)), 4, square(16, 1.0))
    acquire(probe(rb, square(32, 0.05)), 4, square(16, 1.0))


def measure(document, kernel):
    control = build_system(document).control_system
    qudits = {
        index: PhysicalQudit(
            index,
            5e9 + index * 1e8,
            0,
            0,
            anharmonicity_hz=-2e8,
            drive=Drive(amplitude_scale_rad_per_ns=1),
            readout=DispersiveReadout(frequency_hz=6.1e9 + index * 1e8, depletion_ns=0),
        )
        for index in range(2)
    }
    target = pulse.quantum_system("shared-readout-pair", qudits=qudits, control_system=control)
    return control.as_dict(), target, kernel.lower(target.qudits[0], target.qudits[1])


def fixture():
    runs = {}
    for name, kernel, slots in [("overlap", overlap, [0, 1]), ("serial", serial, [0, 0])]:
        document = rack(2)
        control, target, compiled = measure(document, kernel)
        exported = compiled.export_to_controller(2)
        simulation = pulse.simulate(compiled, levels=2, dt_ns=0.05, readout="ideal")
        tones_used = [event for event in exported["events"] if event.get("tone_slot") is not None]
        readouts = [event for event in tones_used if event["kind"] == "readout"]
        assert [event["qudit"] for event in readouts] == [0, 1]
        assert [event["tone_slot"] for event in readouts] == slots
        runs[name] = {
            "rack": document,
            "control": control,
            "controller": exported,
            "clock": target.clock_ghz,
            "mlir": compiled.mlir("pulse"),
            "population": simulation.density_matrix.diagonal().real.tolist(),
            "target": target.as_dict(),
        }
    invalid = {}
    for name, document, kernel in [
        ("overlap_capacity", rack(1), overlap),
        ("overlap_memory", rack(2, memory=143), overlap),
        ("probe_capacity", rack(1), raw),
    ]:
        try:
            measure(document, kernel)
        except pulse.PulseError as error:
            invalid[name] = str(error)
        else:
            raise AssertionError(f"The SDK accepted {name}")
    control, target, compiled = measure(rack(2), raw)
    simulated = pulse.simulate(compiled, levels=2, dt_ns=0.05, readout="ideal")
    return {
        "runs": runs,
        "refused": invalid,
        "raw": {
            "control": control,
            "mlir": compiled.mlir("pulse"),
            "clock": target.clock_ghz,
            "target": target.as_dict(),
            "population": simulated.density_matrix.diagonal().real.tolist(),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(fixture(), indent=2) + "\n")
