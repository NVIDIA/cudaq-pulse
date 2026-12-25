# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture exact emulator artifacts from supported flat controller programs."""

from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import export as export_target
from cudaq_pulse.quantum_systems import PhysicalQudit

from tests.export_v2.plugin import canonical
from tests.parity.make_controller_v1_goldens import export_cases

GOLDEN = Path(__file__).with_name("emulator_artifacts.json")


@pulse.classical(link="decoder", min_latency_ns=60, nominal_latency_ns=80, max_latency_ns=100)
def decode(outcome: pulse.Bits) -> bool:
    return bool(outcome[0])


@pulse.classical(link="decoder", max_latency_ns=20)
def gap(outcome: pulse.Bits) -> float:
    return 100.0 * outcome[0]


@pulse.kernel
def rolled(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(3):
        shift_phase(d.tone, 0.25)
        drive(d, square(20, 0.2))
        sync(d, r)
        wait(r, 4)
    readout(r, square(40, 0.05))


@pulse.kernel
def timed_reply(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    measured = readout(r, square(40, 0.05))
    arrived, reply = decode.submit([measured]).result(timeout=120 * pulse.ns)
    sync(d, r)
    if arrived:
        if reply:
            drive(d, square(20, 0.2))
    elif measured:
        drive(d, square(20, 0.3))


@pulse.kernel
def bounded_wait(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    measured = readout(r, square(40, 0.05))
    cycles = gap.submit([measured]).result()
    drive(d, square(20, 0.2))
    wait(d, cycles, bounds=(0, 200))
    sync(d, r)
    readout(r, square(40, 0.05))


def fixture():
    system = pulse.quantum_system(
        name="emulator_artifacts",
        clock_ghz=2.0,
        qudits={
            0: PhysicalQudit(
                index=0, frequency_hz=5e9, anharmonicity_hz=-300e6, t1_us=0.0, t2_star_us=0.0
            )
        },
    )
    controls = pulse.ControlSystem(links={"decoder": pulse.Link(feedback_ns=5, slots=8)})
    cases = {}
    programs = {}

    def record(case, name, program, controller=None, control=None):
        if name not in programs:
            if control is None:
                machine = program.options.machine
                control = machine._system if machine._system is not None else machine.controller
            programs[name] = {
                "target": export_target(program.quantum_system, control),
                "mlir": program.mlir(),
                "quantum_system": program.quantum_system.name,
                "schedule": program.options.schedule,
            }
        cases[case] = {
            "program": name,
            "controller": controller,
            "artifact": canonical(program.export_to_emulator(controller=controller)).decode(),
        }

    for kernel in (rolled, timed_reply, bounded_wait):
        scheduled = pulse.compile(
            kernel, quantum_system=system, control_system=controls, unroll_threshold=0
        ).lower(system.qudits[0])
        record(kernel.__name__, kernel.__name__, scheduled, control=controls)

    flat_cases = export_cases()
    for part in (0, 1):
        case = flat_cases[f"validation--mixed-clocks--controller-{part}"]
        record(f"mixed_clocks_{part}", "mixed_clocks", case.program(), part)

    return {"cases": cases, "programs": programs}


if __name__ == "__main__":
    GOLDEN.write_bytes(canonical(fixture()) + b"\n")
