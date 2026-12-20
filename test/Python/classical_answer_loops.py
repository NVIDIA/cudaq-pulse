# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# Loops that branch on a classical call's answer, kept rolled: how many
# timed operations their scheduled program holds, whatever their trips.
# Replaces test_a_loop_that_repeats_every_iteration_is_not_regrouped,
# test_lanes_regroup_a_loop_of_calls_only_past_their_tries and
# test_a_round_of_feedback_is_rolled_two_iterations_at_a_time
# (tests/classical/test_answer_loops.py). As the suite does, the process
# quantum system is the ladder of 8192 qudits and the handles are those of
# the ladder of 256 (tests/conftest.py, tests/_handles.py).

import os

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import PhysicalQudit
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system


def ladder_target(n: int) -> pulse.QuantumSystem:
    return pulse.quantum_system(
        name=f"ladder:{n}",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-300e6)
            for i in range(n)
        },
    )


register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")
Q = ladder_target(256).qudits


@pulse.classical(max_latency_ns=400)
def decide(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


def round_of_feedback(n: int):
    @pulse.kernel
    def round_(q, r, t):
        d = get_drive_line(q)
        ro = get_readout_line(q)
        for _ in range(n):
            m = readout(ro, square(100, 0.05))
            fix = decide.submit([m]).result()
            sync(d, ro)
            if fix[0]:
                drive(d, square(20, 0.3))

    return round_


def settled(n: int):
    @pulse.kernel
    def early(q, r):
        line = get_drive_line(q)
        other = get_drive_line(r)
        probe = get_readout_line(q)
        m = readout(probe, square(40, 0.05))
        sync(probe, line)
        for _ in range(n):
            if m:
                drive(line, square(8, 0.1))
            wait(line, 3)
            drive(other, square(5, 0.1))

    @pulse.kernel
    def two_lines(q, r):
        a = get_drive_line(q)
        b = get_drive_line(r)
        for _ in range(n):
            drive(a, square(5, 0.1))
            drive(b, gaussian(8, 0.1, 2.0))

    @pulse.kernel
    def feedback(q, r):
        line = get_drive_line(q)
        probe = get_readout_line(r)
        for _ in range(n):
            m = readout(probe, square(40, 0.05))
            if m:
                drive(line, square(8, 0.1))
            else:
                drive(line, square(4, 0.2))

    return {"early": early, "two_lines": two_lines, "feedback": feedback}


def answered_feedback(n: int):
    @pulse.kernel
    def answered(q, r):
        line = get_drive_line(q)
        probe = get_readout_line(r)
        for _ in range(n):
            m = readout(probe, square(40, 0.05))
            if decide.submit([m]).result()[0]:
                drive(line, square(8, 0.1))
            else:
                drive(line, square(4, 0.2))

    return answered


def pulse_ir(kernel, schedule: str, *qudits) -> str:
    return pulse.compile(kernel, schedule=schedule, unroll_threshold=0).lower(*qudits).mlir("pulse")


# A loop that repeats every iteration, line by line or once its lanes settle,
# is extrapolated as it was before loops could be regrouped, to a program of
# the same size at 64 and 300 trips. Under rcp and alap_rcp each op takes the
# lane freed last of those free when it is ready, so each line keeps its lane
# and the loops are as small as under asap and alap.
for trips in (64, 300):
    kernels = settled(trips)
    for name, schedule in (
        ("early", "asap"),
        ("early", "alap"),
        ("early", "rcp"),
        ("early", "alap_rcp"),
        ("two_lines", "rcp"),
        ("two_lines", "alap_rcp"),
    ):
        print(f"// CASE: settled trips={trips} {name} {schedule}")
        print(pulse_ir(kernels[name], schedule, Q[0], Q[1]))

# CHECK-LABEL: // CASE: settled trips=64 early asap
# CHECK-COUNT-4: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: settled trips=64 early alap
# CHECK-COUNT-4: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: settled trips=64 early rcp
# CHECK-COUNT-4: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: settled trips=64 early alap_rcp
# CHECK-COUNT-4: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: settled trips=64 two_lines rcp
# CHECK-COUNT-2: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: settled trips=64 two_lines alap_rcp
# CHECK-COUNT-2: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: settled trips=300 early asap
# CHECK-COUNT-4: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: settled trips=300 early alap
# CHECK-COUNT-4: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: settled trips=300 early rcp
# CHECK-COUNT-4: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: settled trips=300 early alap_rcp
# CHECK-COUNT-4: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: settled trips=300 two_lines rcp
# CHECK-COUNT-2: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: settled trips=300 two_lines alap_rcp
# CHECK-COUNT-2: start_cycles
# CHECK-NOT:     start_cycles

# The readouts keep one lane (each takes the lane freed last of those free
# when it is ready), so the lanes repeat every iteration and a loop of calls
# stays one iteration a trip, at 17, 64 and 300 trips alike. (Before, they
# took four lanes in turn, and past the tries a long loop of calls was run
# four iterations at a time.) One without calls is left as it was, for the
# controller check to summarize.
for schedule in ("rcp", "alap_rcp"):
    for trips in (17, 64, 300):
        print(f"// CASE: lanes {schedule} answered trips={trips}")
        print(pulse_ir(answered_feedback(trips), schedule, Q[0], Q[1]))
    for trips in (17, 64, 300):
        print(f"// CASE: lanes {schedule} feedback trips={trips}")
        print(pulse_ir(settled(trips)["feedback"], schedule, Q[0], Q[1]))

# CHECK-LABEL: // CASE: lanes rcp answered trips=17
# CHECK-COUNT-5: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: lanes rcp answered trips=64
# CHECK-COUNT-5: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: lanes rcp answered trips=300
# CHECK-COUNT-5: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: lanes rcp feedback trips=17
# CHECK-COUNT-3: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: lanes rcp feedback trips=64
# CHECK-COUNT-3: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: lanes rcp feedback trips=300
# CHECK-COUNT-3: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: lanes alap_rcp answered trips=17
# CHECK-COUNT-5: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: lanes alap_rcp answered trips=64
# CHECK-COUNT-5: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: lanes alap_rcp answered trips=300
# CHECK-COUNT-5: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: lanes alap_rcp feedback trips=17
# CHECK-COUNT-3: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: lanes alap_rcp feedback trips=64
# CHECK-COUNT-3: start_cycles
# CHECK-NOT:     start_cycles
# CHECK-LABEL: // CASE: lanes alap_rcp feedback trips=300
# CHECK-COUNT-3: start_cycles
# CHECK-NOT:     start_cycles

# A round of feedback: the next readout overlaps the call, so each iteration
# repeats the one two before it, 921 cycles later. One loop, with that
# period, and fewer than 40 timed operations for 1000 iterations.
for schedule in ("asap", "alap", "rcp", "alap_rcp"):
    text = pulse_ir(round_of_feedback(1000), schedule, Q[0], Q[1], Q[2])
    print(f"// CASE: round of feedback {schedule}")
    print(f"fewer than 40 starts: {text.count('start_cycles') < 40}")
    print(text)
print("// END")

# CHECK-LABEL: // CASE: round of feedback asap
# CHECK:       fewer than 40 starts: True
# CHECK:       scf.for
# CHECK:       period_cycles = array<i64: 921>
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: round of feedback alap
# CHECK:       fewer than 40 starts: True
# CHECK:       scf.for
# CHECK:       period_cycles = array<i64: 921>
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: round of feedback rcp
# CHECK:       fewer than 40 starts: True
# CHECK:       scf.for
# CHECK:       period_cycles = array<i64: 921>
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: round of feedback alap_rcp
# CHECK:       fewer than 40 starts: True
# CHECK:       scf.for
# CHECK:       period_cycles = array<i64: 921>
# CHECK-NOT:   scf.for
# CHECK-LABEL: // END
