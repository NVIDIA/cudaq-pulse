# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare a measured visual Gaussian routine to the installed CUDA-Q Pulse SDK."""

import argparse
import json
import math
from itertools import pairwise

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit
from native.capi import PulseABI
from pulselab.visual_program import generate_visual

from tests.test_measured_gaussian_area import CLOCK, CURVE, MODEL, measured_area_graph


class MeasuredDrive(Drive):
    __slots__ = ()

    def rabi_rate_rad_per_ns(self, amplitude, qudit, transition=(0, 1)):
        # The SDK's initial search bracket can sample above the observed range.
        # The test only compares roots inside that range.
        for (left, low), (right, high) in pairwise(CURVE):
            if amplitude <= right:
                return low + (high - low) * (amplitude - left) / (right - left)
        return CURVE[-1][1]


@pulse.kernel(schedule="asap")
def measured(q):
    line = get_drive_line(q)
    drive(line, gaussian(28 * pulse.ns, area=-1.7, tone=line.tone))
    drive(line, gaussian(amplitude=0.29, area=2.7, tone=line.tone))
    drive(line, gaussian(area=2.7, tone=line.tone))


def envelopes(artifact):
    return [
        {"cycles": event["duration_cycles"], **event["waveform"]["params"]}
        for event in artifact["events"]
        if event["kind"] == "drive"
    ]


def check(capi_library):
    frequency = 5e9
    target = pulse.quantum_system(
        name="measured-drive",
        qudits={
            0: PhysicalQudit(
                0,
                frequency,
                0.0,
                0.0,
                anharmonicity_hz=MODEL["anharmonicity_hz"],
                drive=MeasuredDrive(),
            )
        },
        control_system=pulse.ControlSystem(
            controllers=[
                pulse.Controller(
                    clock_ghz=CLOCK, drive_lines=[0], max_amplitude=MODEL["peak_amplitude"]
                ),
            ]
        ),
    )
    expected = envelopes(measured.lower(target.qudits[0]).export_to_controller())
    generated = generate_visual(
        "mlir",
        measured_area_graph(),
        target_options={
            "clock_ghz": CLOCK,
            "area_drives": {"0": MODEL},
            "drive_frequencies_hz": [frequency],
        },
    )
    options = {
        **generated["routine_options"],
        "schedule": "asap",
        "readout_latency_cycles": 0,
        "max_drives": 0,
        "max_readouts": 0,
        "switch_penalty_cycles": 0,
        "drive_frequencies_hz": [frequency],
        "readout_frequencies_hz": [frequency],
    }
    abi = PulseABI(capi_library)
    with abi.read(generated["text"].encode(), generated["entry"]) as raw:
        with abi.load(raw, generated["entry"], {}, options) as (loaded, _):
            with abi.schedule(loaded, [], [], options, place=True) as scheduled:
                found = envelopes(abi.controller(scheduled, options, target.name))
    assert len(expected) == len(found) == 3
    for actual, reference in zip(found, expected, strict=True):
        assert actual["cycles"] == reference["cycles"], (actual, reference)
        assert actual["sigma"] == reference["sigma"], (actual, reference)
        assert math.isclose(actual["amplitude"], reference["amplitude"], abs_tol=1e-13), (
            actual,
            reference,
        )
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capi-library", required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.capi_library), indent=2))
