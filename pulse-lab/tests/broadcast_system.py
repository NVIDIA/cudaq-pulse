# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export a two-atom system wired to one physical global laser."""

import json
import math

import cudaq_pulse as pulse
from cudaq_pulse._target import export
from cudaq_pulse.controller import DriveLine
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit
from cudaq_pulse.quantum_systems.neutral_atom import NeutralAtomModel


def main():
    carriers = (0, 1)
    controller = pulse.Controller(
        clock_ghz=1.0,
        drive_lines=[DriveLine(carriers, broadcast=True, name="rydberg")],
    )
    system = pulse.quantum_system(
        name="broadcast-atom-pair",
        qudits={
            carrier: PhysicalQudit(
                carrier,
                None,
                t1_us=0.0,
                t2_star_us=0.0,
                drive=Drive(amplitude_scale_rad_per_ns=2 * math.pi * 1e-3),
                site=carrier,
            )
            for carrier in carriers
        },
        sites=[(0.0, 0.0), (5.0, 0.0)],
        model=NeutralAtomModel(c6_hz_um6=862.69e9),
        control_system=pulse.ControlSystem(controllers=[controller]),
    )
    print(json.dumps({"system": system.as_dict(), "target": export(system)}))


if __name__ == "__main__":
    main()
