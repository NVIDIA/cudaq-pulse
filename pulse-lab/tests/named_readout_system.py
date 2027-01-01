# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export one physical system with two named readout lines on the same carrier."""

import json

import cudaq_pulse as pulse
from cudaq_pulse._target import export
from cudaq_pulse.controller import ReadoutLine
from cudaq_pulse.quantum_systems import ReadoutPulse


def main():
    control = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                clock_ghz=2.0,
                drive_lines=[0],
                readout_lines=[
                    ReadoutLine(0, name="r12", transition=(1, 2)),
                    ReadoutLine(0, name="r01", transition=(0, 1)),
                ],
            )
        ]
    )
    system = pulse.quantum_system("transmon_surface17", layout=[0], control_system=control)
    qudits = dict(system.physical_qudits)
    qudits[0] = qudits[0].replace(
        calibrations={
            pulse.gates.READOUT: ReadoutPulse(duration_ns=24, amplitude=0.025),
            (pulse.gates.READOUT, (1, 2)): ReadoutPulse(duration_ns=64, amplitude=0.037),
        }
    )
    system = system.replace(qudits=qudits)
    print(json.dumps({"system": system.as_dict(), "target": export(system)}))


if __name__ == "__main__":
    main()
