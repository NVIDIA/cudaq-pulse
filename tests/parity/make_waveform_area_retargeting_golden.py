# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python's calibrated waveform retargeting for the Rust frontend."""

import json
import math
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.controller import sample_waveform

GOLDEN = Path(__file__).with_name("waveform_area_retargeting.json")
SAMPLE_INDICES = (0, 5, 19, 20, 35, 39)


@pulse.kernel
def retarget(q, area: float):
    line = get_drive_line(q)
    alternate = line.tones[(1, 2)]
    waveform = gaussian(40, area=area, tone=alternate)
    drive(line, waveform)
    drive(line, waveform, tone=alternate)
    drive(line, -waveform * 0.5)
    combined = gaussian(40, area=0.75, tone=line.tone) + gaussian(40, area=0.25, tone=line.tone)
    drive(line, combined, tone=alternate)


@pulse.kernel
def named(q):
    source = get_drive_line(q, line="ge")
    destination = get_drive_line(q, line="ef")
    drive(destination, gaussian(40, area=0.5, tone=source.tone))


@pulse.kernel
def wrong_carrier(a, b):
    line = get_drive_line(a)
    drive(get_drive_line(b), gaussian(40, area=1.0, tone=line.tone))


@pulse.kernel
def mixed(q):
    line = get_drive_line(q)
    waveform = gaussian(40, area=1.0, tone=line.tone) + gaussian(40, 0.1, 10)
    drive(line, waveform, tone=line.tones[(1, 2)])


@pulse.kernel
def selected_wrong_carrier(a, b):
    line = get_drive_line(a)
    waveform = gaussian(40, 0.1, 10)
    area = gaussian(40, area=1.0, tone=line.tone)
    command = readout(get_readout_line(a), square(16, 0.05))
    if command:
        waveform = area
    drive(get_drive_line(b), waveform)


@pulse.kernel
def expanded_feedback(a, b, wrong):
    line = get_drive_line(a)
    waveform = gaussian(40, area=1.0, tone=line.tone)
    for _ in range(9):
        waveform = -waveform
        drive(line, waveform)
    if wrong:
        drive(get_drive_line(b), waveform)
    else:
        drive(line, waveform, tone=line.tones[(1, 2)])


@pulse.kernel
def wrong_readout(q):
    line = get_drive_line(q)
    readout(get_readout_line(q), gaussian(40, area=1.0, tone=line.tone))


@pulse.kernel
def ceiling(q):
    line = get_drive_line(q)
    waveform = gaussian(amplitude=0.1, area=math.pi, tone=line.tones[(1, 2)])
    drive(line, waveform)


def samples(lowered):
    result = []
    for event in lowered.export_to_controller()["events"]:
        duration = event["duration_cycles"]
        signal = sample_waveform(event["waveform"], duration)
        result.append(
            {
                "duration": duration,
                "frequency_hz": event["frequency_hz"],
                "re": [float(signal[index].real) for index in SAMPLE_INDICES],
            }
        )
    return result


def fixture():
    system = pulse.quantum_system("transmon_surface17")
    carrier = system.qudits[0]
    compiled = pulse.compile(retarget, quantum_system=system)
    runs = [
        {"area": area, "pulses": samples(compiled.lower(carrier, area))}
        for area in (-1.0, 0.5, 2.0)
    ]
    assert compiled.cache_info().compiled == 1

    named_source = {
        "format": "cudaq-pulse.system/1",
        "name": "named_area_lines",
        "clock_ghz": 2.0,
        "model": {"kind": "transmon"},
        "qudits": [
            {
                "index": 0,
                "frequency_hz": 5e9,
                "anharmonicity_hz": -2e8,
                "t1_us": 0.0,
                "t2_star_us": 0.0,
                "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 0.2},
            }
        ],
        "control_system": {
            "controllers": [
                {
                    "drive_lines": [
                        {"qudit": 0, "name": "ge"},
                        {
                            "qudit": 0,
                            "name": "ef",
                            "transition": [1, 2],
                            "amplitude_scale_rad_per_ns": 0.08,
                        },
                    ],
                    "readout_lines": [0],
                }
            ]
        },
    }
    machine = pulse.QuantumSystem.from_dict(named_source)
    rejected = {}
    for kernel, arguments, message in (
        (wrong_carrier, (carrier, system.qudits[1]), "drive line of qudit 1"),
        (mixed, (carrier,), "holds more than that waveform scaled"),
        (
            selected_wrong_carrier,
            (carrier, system.qudits[1]),
            "drive line of qudit 1",
        ),
        (wrong_readout, (carrier,), "a readout line"),
        (ceiling, (carrier,), "above its amplitude= ceiling"),
        (expanded_feedback, (carrier, system.qudits[1], True), "drive line of qudit 1"),
    ):
        try:
            kernel.lower(*arguments)
        except pulse.CompilationError as error:
            assert message in str(error), error
            rejected[kernel.__name__] = str(error.code)
        else:
            raise AssertionError(f"{kernel.__name__} unexpectedly compiled")

    return {
        "sample_indices": SAMPLE_INDICES,
        "retargeted": runs,
        "named_system": named_source,
        "named": samples(named.lower(machine.qudits[0])),
        "expanded": samples(expanded_feedback.lower(carrier, system.qudits[1], False)),
        "rejected": rejected,
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
