# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile kernels on two controllers with several readout lines per carrier."""

import json

import cudaq_pulse as pulse
from cudaq_pulse._target import export
from cudaq_pulse.controller import ReadoutLine


@pulse.kernel
def default(qudit):
    readout(get_readout_line(qudit), square(40 * pulse.ns, 0.05))


@pulse.kernel
def alternate(qudit):
    readout(get_readout_line(qudit, line="alternate0"), square(40 * pulse.ns, 0.05))


@pulse.kernel
def both(left, right):
    readout(get_readout_line(left, line="alternate0"), square(40 * pulse.ns, 0.05))
    readout(get_readout_line(right, line="alternate1"), square(40 * pulse.ns, 0.05))


@pulse.kernel(unroll_threshold=0)
def acquire_rounds(qudit):
    line = get_readout_line(qudit)
    for _ in range(3):
        for _ in range(2):
            envelope = probe(line, square(16 * pulse.ns, 0.05))
            acquire(envelope, 8, square(8 * pulse.ns, 1.0))


def main():
    control = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[0],
                readout_lines=[0, ReadoutLine(0, name="alternate0", transition=(1, 2))],
            ),
            pulse.Controller(
                drive_lines=[1],
                readout_lines=[
                    1,
                    ReadoutLine(1, name="middle", transition=(0, 2)),
                    ReadoutLine(1, name="alternate1", transition=(1, 2)),
                ],
            ),
        ]
    )
    system = pulse.quantum_system("transmon_surface17", layout=[0, 1], control_system=control)
    programs = {}
    for kernel, count in ((default, 1), (alternate, 1), (both, 2)):
        program = pulse.compile(kernel, quantum_system=system).lower(*system.qudits[:count])
        programs[kernel.__name__] = program.mlir()
    single = pulse.quantum_system(
        "transmon_surface17",
        layout=[0],
        control_system=pulse.ControlSystem(
            controllers=[
                pulse.Controller(drive_lines=[0], readout_lines=[0]),
            ]
        ),
    )
    programs["default_single"] = (
        pulse.compile(default, quantum_system=single).lower(single.qudits[0]).mlir()
    )
    programs["acquire_rounds"] = (
        pulse.compile(acquire_rounds, quantum_system=single).lower(single.qudits[0]).mlir()
    )
    print(json.dumps({"system": system.as_dict(), "target": export(system), "programs": programs}))


if __name__ == "__main__":
    main()
