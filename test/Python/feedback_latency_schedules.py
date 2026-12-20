# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# On one controller, every schedule starts an operation that depends on a
# readout once the readout has ended and the controller's feedback latency
# has passed: a branch on it, a measured value out of an if, a request that
# sends it. alap and alap_rcp end a program at its last operation, not after
# a readout's hold. Replaces these tests of
# tests/test_feedback_latency_schedules.py:
# test_a_branch_on_a_readout_waits_for_the_latency,
# test_a_measured_value_out_of_an_if_waits_for_the_latency,
# test_a_request_that_sends_a_readout_waits_for_the_latency,
# test_readouts_nothing_depends_on_do_not_wait,
# test_one_controller_at_another_clock_waits_in_program_cycles,
# test_alap_ends_at_the_last_readout_not_after_its_hold,
# test_alap_rcp_ends_a_loop_that_syncs_a_readout_line_at_its_last_pulse,
# test_alap_rcp_starts_no_operation_before_its_forward_start.

import cudaq_pulse as pulse
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import ReadoutLine
from cudaq_pulse.quantum_systems import PhysicalQudit

POLICIES = ["asap", "alap", None, "rcp", "alap_rcp"]


def _qudits(count=2):
    return {
        i: PhysicalQudit(i, 4.5e9 + 1.0e5 * i, 37.7, 9.2, anharmonicity_hz=-215e6)
        for i in range(count)
    }


def _qpu(latency, clock_ghz=2.0, steps=8):
    extra = {"feedback_latency_cycles": latency} if latency else {}
    controller = Controller(
        clock_ghz=clock_ghz,
        cycles_per_timestep=steps,
        drive_lines=[0, 1],
        readout_lines=[ReadoutLine([0, 1], max_concurrent_tones=2)],
        max_amplitude=1.0,
        **extra,
    )
    system = ControlSystem(
        controllers=[controller],
        reference_clock_ghz=clock_ghz,
        max_concurrent_drives=2,
        max_concurrent_readouts=2,
    )
    return pulse.quantum_system(
        name=f"latency_{latency}_{clock_ghz}",
        qudits=_qudits(),
        control_system=system,
        clock_ghz=2.0,
    )


def _lowered(kernel, qpu, policy):
    options = {"schedule": policy} if policy else {}
    return pulse.compile(kernel, quantum_system=qpu, **options).lower(qpu.qudits[0:2])


def _cycles(lowered):
    return round(float(lowered.duration) * 2)


def _events(lowered):
    return sorted(
        (e.start_cycles, e.kind, e.line) for e in lowered.schedule if e.kind in ("drive", "readout")
    )


@pulse.kernel
def drive_in_if(qs):
    d = get_drive_line(qs[0])
    r = get_readout_line(qs[0])
    bit = readout(r, square(400, 0.05))
    if bit:
        drive(d, square(40, 0.3))


@pulse.kernel
def remeasure_in_if(qs):
    d1 = get_drive_line(qs[1])
    r0 = get_readout_line(qs[0])
    m = readout(r0, square(48, 0.05))
    if m:
        wait(r0, 2000)
        m = readout(r0, square(400, 0.05))
    if m:
        drive(d1, square(40, 0.5))


@pulse.classical(max_latency_ns=100)
def echo_bit(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


@pulse.kernel
def call_branch(qs):
    d = get_drive_line(qs[0])
    r = get_readout_line(qs[0])
    m = readout(r, square(400, 0.05))
    fix = echo_bit.submit([m]).result()
    if fix[0]:
        drive(d, square(40, 0.3))


@pulse.kernel
def two_readouts(qs):
    r = get_readout_line(qs[0])
    readout(r, square(400, 0.05))
    readout(r, square(400, 0.05))


def _submits(lowered):
    return [call.submit_cycles for call in lowered.classical_report()]


# A branch on a readout: the drive starts at 400 + latency and the
# controller check passes.
for latency in (0, 400):
    for policy in POLICIES:
        print(f"// CASE: branch (latency={latency}, policy={policy})")
        lowered = _lowered(drive_in_if, _qpu(latency), policy)
        print(lowered.mlir())
        print(f"check: {pulse.controller.check(lowered)}")

# A measured value out of an if: the drive waits for the second outcome.
for latency in (0, 400):
    for policy in POLICIES:
        print(f"// CASE: measured (latency={latency}, policy={policy})")
        print(_lowered(remeasure_in_if, _qpu(latency), policy).mlir())

# A request that sends a readout leaves once the outcome is usable.
for latency in (0, 400):
    for policy in POLICIES:
        print(f"// CASE: request (latency={latency}, policy={policy})")
        lowered = _lowered(call_branch, _qpu(latency), policy)
        print(lowered.mlir())
        print(f"submit_cycles: {_submits(lowered)}")

# Readouts nothing depends on do not wait: only rcp holds the line.
for policy in ["asap", "alap", None, "rcp"]:
    print(f"// CASE: two readouts (policy={policy})")
    print(_lowered(two_readouts, _qpu(400), policy).mlir())

# 100 cycles of feedback latency at 0.5 and 1 GHz under a 2 GHz program.
for clock_ghz in (0.5, 1.0):
    for policy in POLICIES:
        print(f"// CASE: clock (clock_ghz={clock_ghz}, policy={policy})")
        qpu = _qpu(100, clock_ghz=clock_ghz, steps=1)
        lowered = _lowered(drive_in_if, qpu, policy)
        print(lowered.mlir())
        print(f"check: {pulse.controller.check(lowered)}")
        print(f"submit_cycles: {_submits(_lowered(call_branch, qpu, policy))}")


@pulse.kernel
def measure_while_driving(qs):
    d1 = get_drive_line(qs[1])
    drive(d1, square(40, 0.2))
    readout(get_readout_line(qs[0]), square(400, 0.05))


# alap and alap_rcp end the program with the readout, not after its hold.
for policy in ["alap", "alap_rcp"]:
    print(f"// CASE: hold (policy={policy})")
    lowered = _lowered(measure_while_driving, _qpu(400), policy)
    print(lowered.mlir())
    print(f"schedule: {sorted((e.kind, e.start_cycles) for e in lowered.schedule)}")
    print(f"cycles: {_cycles(lowered)}")


@pulse.kernel(unroll_threshold=0)
def readout_synced_in_a_loop(qs):
    d0 = get_drive_line(qs[0])
    d1 = get_drive_line(qs[1])
    r0 = get_readout_line(qs[0])
    for _ in range(50):
        readout(r0, square(400, 0.05))
        sync(r0, d0)
        drive(d1, square(40, 0.2))


# The line synced to the readout carries its hold; the loop still ends at
# the last readout's end, as unrolled.
print("// CASE: synced loop")
qpu = _qpu(400)
rolled, unrolled = (
    pulse.compile(
        readout_synced_in_a_loop,
        quantum_system=qpu,
        schedule="alap_rcp",
        unroll_threshold=threshold,
        passes=(),
    ).lower(qpu.qudits[0:2])
    for threshold in (0, 10**7)
)
print(rolled.mlir())
print(f"events as unrolled: {_events(rolled) == _events(unrolled)}")
print(f"cycles: {_cycles(rolled)}")


@pulse.classical(max_latency_ns=200)
def delay_of(bits: pulse.Bits) -> float:
    return 48.0 + 24.0 * bits[0]


def _blocking_controller():
    """One controller that blocks on calls, its feedback latency 200 cycles,
    three drive and readout lanes."""
    controller = Controller(
        clock_ghz=2.0,
        drive_lines=[0, 1, 2],
        readout_lines=[ReadoutLine([0, 1], max_concurrent_tones=2), 2],
        max_amplitude=1.0,
        feedback_latency_cycles=200,
        blocks_on_calls=True,
    )
    system = ControlSystem(
        controllers=[controller],
        reference_clock_ghz=2.0,
        max_concurrent_drives=3,
        max_concurrent_readouts=3,
    )
    return pulse.quantum_system(
        name="blocking", qudits=_qudits(3), control_system=system, clock_ghz=2.0
    )


def _call_then_drives(threshold):
    @pulse.kernel(unroll_threshold=threshold)
    def call_then_drives(qs):
        d0 = get_drive_line(qs[0])
        d1 = get_drive_line(qs[1])
        d2 = get_drive_line(qs[2])
        r0 = get_readout_line(qs[0])
        r1 = get_readout_line(qs[1])
        m = readout(r1, square(36, 0.05))
        wait(d2, delay_of.submit([m]).result(), bounds=(48, 384))
        drive(d1, square(96, 0.2))
        m = readout(r0, square(96, 0.05))
        for _ in range(40):
            drive(d0, square(12, 0.2))
        if m:
            readout(r1, square(96, 0.05))

    return call_then_drives


# The d1 drive starts no earlier than its forward start (685): it starts at
# 1069, ending with the program at 1165 cycles, as under alap and as long as
# under rcp. (Before, ops took the lane freed first: the program was
# scheduled without the last end, the drive at 725, and ran 1277 cycles.)
for threshold in (0, 10**6):
    print(f"// CASE: forward start (threshold={threshold})")
    qpu = _blocking_controller()
    lowered = pulse.compile(
        _call_then_drives(threshold), quantum_system=qpu, schedule="alap_rcp", passes=()
    ).lower(qpu.qudits[0:3])
    print(lowered.mlir())
    print(f"cycles: {_cycles(lowered)}")

# CHECK-LABEL: // CASE: branch (latency=0, policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 400 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []

# CHECK-LABEL: // CASE: branch (latency=0, policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 400 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []

# CHECK-LABEL: // CASE: branch (latency=0, policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 400 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []

# CHECK-LABEL: // CASE: branch (latency=0, policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 400 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []

# CHECK-LABEL: // CASE: branch (latency=0, policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 400 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []

# CHECK-LABEL: // CASE: branch (latency=400, policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 800 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []

# CHECK-LABEL: // CASE: branch (latency=400, policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 800 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []

# CHECK-LABEL: // CASE: branch (latency=400, policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 800 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []

# CHECK-LABEL: // CASE: branch (latency=400, policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 800 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []

# CHECK-LABEL: // CASE: branch (latency=400, policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 800 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []

# CHECK-LABEL: // CASE: measured (latency=0, policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 2448 : i64}>
# CHECK-NOT:   = pulse.drive %

# CHECK-LABEL: // CASE: measured (latency=0, policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 2448 : i64}>
# CHECK-NOT:   = pulse.drive %

# CHECK-LABEL: // CASE: measured (latency=0, policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 2448 : i64}>
# CHECK-NOT:   = pulse.drive %

# CHECK-LABEL: // CASE: measured (latency=0, policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 2448 : i64}>
# CHECK-NOT:   = pulse.drive %

# CHECK-LABEL: // CASE: measured (latency=0, policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 2448 : i64}>
# CHECK-NOT:   = pulse.drive %

# CHECK-LABEL: // CASE: measured (latency=400, policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 3248 : i64}>
# CHECK-NOT:   = pulse.drive %

# CHECK-LABEL: // CASE: measured (latency=400, policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 3248 : i64}>
# CHECK-NOT:   = pulse.drive %

# CHECK-LABEL: // CASE: measured (latency=400, policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 3248 : i64}>
# CHECK-NOT:   = pulse.drive %

# CHECK-LABEL: // CASE: measured (latency=400, policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 3248 : i64}>
# CHECK-NOT:   = pulse.drive %

# CHECK-LABEL: // CASE: measured (latency=400, policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 3248 : i64}>
# CHECK-NOT:   = pulse.drive %

# CHECK-LABEL: // CASE: request (latency=0, policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 608 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       submit_cycles: [400]

# CHECK-LABEL: // CASE: request (latency=0, policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 608 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       submit_cycles: [400]

# CHECK-LABEL: // CASE: request (latency=0, policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 608 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       submit_cycles: [400]

# CHECK-LABEL: // CASE: request (latency=0, policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 608 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       submit_cycles: [400]

# CHECK-LABEL: // CASE: request (latency=0, policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 608 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       submit_cycles: [400]

# CHECK-LABEL: // CASE: request (latency=400, policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1008 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       submit_cycles: [800]

# CHECK-LABEL: // CASE: request (latency=400, policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1008 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       submit_cycles: [800]

# CHECK-LABEL: // CASE: request (latency=400, policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1008 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       submit_cycles: [800]

# CHECK-LABEL: // CASE: request (latency=400, policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1008 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       submit_cycles: [800]

# CHECK-LABEL: // CASE: request (latency=400, policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1008 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       submit_cycles: [800]

# CHECK-LABEL: // CASE: two readouts (policy=asap)
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = 400 : i64}>
# CHECK-NOT:   = pulse.readout %

# CHECK-LABEL: // CASE: two readouts (policy=alap)
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = 400 : i64}>
# CHECK-NOT:   = pulse.readout %

# CHECK-LABEL: // CASE: two readouts (policy=None)
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = 400 : i64}>
# CHECK-NOT:   = pulse.readout %

# CHECK-LABEL: // CASE: two readouts (policy=rcp)
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = 800 : i64}>
# CHECK-NOT:   = pulse.readout %

# CHECK-LABEL: // CASE: clock (clock_ghz=0.5, policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 800 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []
# CHECK:       submit_cycles: [800]

# CHECK-LABEL: // CASE: clock (clock_ghz=0.5, policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 800 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []
# CHECK:       submit_cycles: [800]

# CHECK-LABEL: // CASE: clock (clock_ghz=0.5, policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 800 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []
# CHECK:       submit_cycles: [800]

# CHECK-LABEL: // CASE: clock (clock_ghz=0.5, policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 800 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []
# CHECK:       submit_cycles: [800]

# CHECK-LABEL: // CASE: clock (clock_ghz=0.5, policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 800 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []
# CHECK:       submit_cycles: [800]

# CHECK-LABEL: // CASE: clock (clock_ghz=1.0, policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 600 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []
# CHECK:       submit_cycles: [600]

# CHECK-LABEL: // CASE: clock (clock_ghz=1.0, policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 600 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []
# CHECK:       submit_cycles: [600]

# CHECK-LABEL: // CASE: clock (clock_ghz=1.0, policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 600 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []
# CHECK:       submit_cycles: [600]

# CHECK-LABEL: // CASE: clock (clock_ghz=1.0, policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 600 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []
# CHECK:       submit_cycles: [600]

# CHECK-LABEL: // CASE: clock (clock_ghz=1.0, policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 600 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       check: []
# CHECK:       submit_cycles: [600]

# CHECK-LABEL: // CASE: hold (policy=alap)
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 360 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.readout %{{.*}} start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       schedule: [('drive', 360), ('readout', 0)]
# CHECK:       cycles: 400

# CHECK-LABEL: // CASE: hold (policy=alap_rcp)
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 360 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.readout %{{.*}} start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       schedule: [('drive', 360), ('readout', 0)]
# CHECK:       cycles: 400

# CHECK-LABEL: // CASE: synced loop
# CHECK:       scf.for %{{.*}} = %c0 to %c50 step %c1
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.readout %{{.*}}period_cycles = array<i64: 800>, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 40>, start_cycles = 37600 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       scf.yield
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       events as unrolled: True
# CHECK:       cycles: 39600

# CHECK-LABEL: // CASE: forward start (threshold=0)
# CHECK:       [[Q1:%[0-9]+]] = pulse.qudit_alloc {qudit = 1 : i64}
# CHECK:       [[D1:%[a-z0-9_]+]], {{%[a-z0-9_]+}} = pulse.get_drive_line [[Q1]]
# CHECK-NOT:   pulse.drive [[D1]],
# CHECK:       = pulse.drive [[D1]], {{.*}} start_cycles = 1069 : i64}>
# CHECK-NOT:   pulse.drive [[D1]],
# CHECK:       cycles: 1165

# CHECK-LABEL: // CASE: forward start (threshold=1000000)
# CHECK:       [[Q1:%[0-9]+]] = pulse.qudit_alloc {qudit = 1 : i64}
# CHECK:       [[D1:%[a-z0-9_]+]], {{%[a-z0-9_]+}} = pulse.get_drive_line [[Q1]]
# CHECK-NOT:   pulse.drive [[D1]],
# CHECK:       = pulse.drive [[D1]], {{.*}} start_cycles = 1069 : i64}>
# CHECK-NOT:   pulse.drive [[D1]],
# CHECK:       cycles: 1165
