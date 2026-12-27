# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python's area calibration on a broadcast drive."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.controller import sample_waveform

GOLDEN = Path(__file__).with_name("waveform_area_broadcast.json")


@pulse.kernel
def rotate_on_broadcast(a, chosen):
    line = get_drive_line(a, line="shared")
    envelope = gaussian(40, area=2.0, tone=line.tone, qudit=chosen)
    drive(line, envelope)


@pulse.kernel
def rotate_in_expanded_loop(a, chosen):
    line = get_drive_line(a, line="shared")
    envelope = gaussian(40, area=2.0, tone=line.tone, qudit=chosen)
    for _ in range(3):
        envelope = -envelope
        drive(line, envelope)


@pulse.kernel
def rotate_all(a, area: float, duration):
    line = get_drive_line(a, line="shared")
    drive(line, gaussian(duration, area=area, tone=line.tone))


@pulse.kernel
def rotate_combined(a, b):
    line = get_drive_line(a, line="shared")
    first = gaussian(40, area=0.5, tone=line.tone, qudit=a)
    second = gaussian(40, area=1.0, tone=line.tone, qudit=b)
    waveform = first + second
    for _ in range(10):
        drive(line, waveform)


@pulse.kernel
def rotate_selected(a, b):
    line = get_drive_line(a, line="shared")
    waveform = gaussian(40, area=0.5, tone=line.tone, qudit=a)
    other = gaussian(40, area=1.0, tone=line.tone, qudit=b)
    if readout(get_readout_line(a), square(16, 0.05)):
        waveform = other
    drive(line, waveform)


@pulse.kernel
def rotate_subset(a):
    shared = get_drive_line(a, line="shared")
    direct = get_drive_line(a, line="direct")
    drive(direct, gaussian(40, area=2.0, tone=shared.tone))


def system_description(shared_scale, rates):
    broadcast = {"qudits": [0, 1], "name": "shared", "broadcast": True, "frequency_hz": 5.1e9}
    if shared_scale is not None:
        broadcast["amplitude_scale_rad_per_ns"] = shared_scale
    return {
        "format": "cudaq-pulse.system/1",
        "name": "broadcast_area",
        "clock_ghz": 2.0,
        "model": {"kind": "transmon"},
        "qudits": [
            {
                "index": carrier,
                "frequency_hz": 5.0e9 + carrier * 0.1e9,
                "anharmonicity_hz": -1.0e8 if carrier == 1 else -2.0e8,
                "t1_us": 0.0,
                "t2_star_us": 0.0,
                "drive": {
                    "kind": "microwave",
                    "amplitude_scale_rad_per_ns": rate,
                },
            }
            for carrier, rate in enumerate(rates)
        ],
        "control_system": {
            "controllers": [
                {
                    "drive_lines": [broadcast, {"qudit": 0, "name": "direct"}, 2],
                    "readout_lines": [0, 1, 2],
                    "max_amplitude": 0.5,
                }
            ]
        },
    }


def describe_drives(lowered, selected=None):
    events = lowered.export_to_controller()["events"]
    return [
        {
            **({"selected": selected} if selected is not None else {}),
            "members": event["qudits"],
            "frequency_hz": event["frequency_hz"],
            "duration": event["duration_cycles"],
            "center_amplitude": float(
                sample_waveform(event["waveform"], event["duration_cycles"])[
                    event["duration_cycles"] // 2
                ].real
            ),
        }
        for event in events
        if event["kind"] == "drive"
    ]


def fixture(shared_scale, rates=(0.5, 0.6, 0.7)):
    source = system_description(shared_scale, rates)
    system = pulse.QuantumSystem.from_dict(source)
    qudits = system.qudits
    compiled = pulse.compile(rotate_on_broadcast, quantum_system=system)
    cases = []
    for selected in (0, 1):
        (drive,) = describe_drives(compiled.lower(qudits[1 - selected], qudits[selected]), selected)
        cases.append(drive)
    expanded = describe_drives(rotate_in_expanded_loop.lower(qudits[0], qudits[1]), 1)
    try:
        compiled.lower(qudits[0], qudits[2])
    except pulse.CompilationError as error:
        assert "qudit= is qudit 2" in str(error), error
        rejected = str(error.code)
    else:
        raise AssertionError("an out-of-range broadcast selection unexpectedly compiled")
    implicit = []
    implicit_rejected = None
    together = pulse.compile(rotate_all, quantum_system=system)
    try:
        for area, duration in ((2.0, 40), (0.5, None), (25.0, None)):
            (drive,) = describe_drives(together.lower(qudits[0], area, duration))
            implicit.append({"area": area, "requested_duration": duration, "drive": drive})
    except pulse.CompilationError as error:
        assert not implicit and "rates on (0, 1) differ" in str(error), error
        implicit_rejected = str(error.code)

    subset_rejected = None
    if implicit:
        try:
            rotate_subset.lower(qudits[0])
        except pulse.CompilationError as error:
            assert "rotation of qudits [0, 1]" in str(error), error
            subset_rejected = str(error.code)
        else:
            raise AssertionError("a broadcast rotation unexpectedly played on one carrier")
    combined = describe_drives(rotate_combined.lower(qudits[0], qudits[1]))
    assert len(combined) == 10 and all(event == combined[0] for event in combined)
    return {
        "system": source,
        "cases": cases,
        "expanded": expanded,
        "rejected": rejected,
        "implicit": implicit,
        "implicit_rejected": implicit_rejected,
        "subset_rejected": subset_rejected,
        "combined": {"count": len(combined), "drive": combined[0]},
        "selected": describe_drives(rotate_selected.lower(qudits[0], qudits[1])),
    }


if __name__ == "__main__":
    data = [fixture(None), fixture(0.8), fixture(None, (0.5, 0.5, 0.7))]
    GOLDEN.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
