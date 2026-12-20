# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Loops of readouts under each schedule policy: how many readouts the
# scheduled module holds once a loop is peeled, a readout copied into both
# arms of an if, or iterations run several at a time. Replaces, from
# tests/test_readout_numbers.py, the module checks of:
#   test_branches_on_peeled_readouts_take_the_outcomes_of_the_kernels_readouts
#   test_a_readout_copied_into_both_arms_of_an_if_is_one_readout
#   test_a_loop_peeled_at_its_end_keeps_the_kernels_numbers
#   test_a_loop_of_calls_run_several_iterations_at_a_time_keeps_the_kernels_numbers

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
ROLLED = 0
SYSTEM = pulse.quantum_system("transmon_surface17")


@pulse.kernel
def feedback_loop(data, ancilla):
    d = get_drive_line(data)
    a = get_drive_line(ancilla)
    r = get_readout_line(ancilla)
    rd = get_readout_line(data)
    xd = d.get_calibration(pulse.gates.X)
    xa = a.get_calibration(pulse.gates.X)
    m = r.get_calibration(pulse.gates.READOUT)
    md = rd.get_calibration(pulse.gates.READOUT)
    for _ in range(3):
        drive(d, xd)
        drive(a, xa)
        sync(d, a, r)
        if readout(r, m):
            drive(a, xa)
    sync(d, a, r, rd)
    return readout(rd, md)


@pulse.kernel
def selected(data, ancilla):
    d = get_drive_line(data)
    a = get_drive_line(ancilla)
    r = get_readout_line(ancilla)
    rd = get_readout_line(data)
    x = d.get_calibration(pulse.gates.X)
    m = r.get_calibration(pulse.gates.READOUT)
    md = rd.get_calibration(pulse.gates.READOUT)
    for _ in range(3):
        drive(d, x)
        sync(d, a, r)
        readout(r, m)
    sync(d, rd)
    m1 = readout(rd, md)
    amp = 0.05
    if m1:
        amp = 0.06
    sync(d, a, r, rd)
    last = readout(r, square(400, amp))
    sync(d, a, r, rd)
    tail = readout(rd, md)
    return last, tail


@pulse.kernel
def drifts_then_locks(q, r):
    b = get_drive_line(r)
    p = get_readout_line(q)
    wait(b, 600)
    for _ in range(30):
        m = readout(p, square(40, 0.05))
        if m:
            drive(b, square(10, 0.1))


@pulse.classical(max_latency_ns=400)
def decide(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


@pulse.kernel
def answered(q, r):
    line = get_drive_line(q)
    probe = get_readout_line(r)
    for _ in range(26):
        m = readout(probe, square(40, 0.05))
        if decide.submit([m]).result()[0]:
            drive(line, square(8, 0.1))
        else:
            drive(line, square(4, 0.2))


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


for policy in POLICIES:
    qudits = (SYSTEM.qudits[0], SYSTEM.qudits[1])
    for name, kernel in (("feedback", feedback_loop), ("selected", selected)):
        compiled = pulse.compile(kernel, schedule=policy, unroll_threshold=ROLLED)
        case(f"{name}_{policy}", compiled.lower(*qudits).mlir("pulse"))
    for name, kernel in (("drifts", drifts_then_locks), ("answered", answered)):
        compiled = pulse.compile(kernel, schedule=policy, unroll_threshold=ROLLED)
        case(f"{name}_{policy}", compiled.lower(Q[0], Q[1]).mlir("pulse"))

# asap and rcp peel the first iteration of the feedback loop off.
# The drive of drifts moves by its own length, then by the readout's: asap
# and rcp roll each part into a loop of its own with one iteration between
# (3 readouts), and alap and alap_rcp roll the two parts (2). Under rcp and
# alap_rcp each op takes the lane freed last of those free when it is ready,
# so each case schedules as under asap or alap: answered keeps its readout
# on one lane and stays one loop (1). (Before, rcp rolled drifts as alap
# does, and answered's readouts took four lanes in turn, so its loop ran
# four iterations a trip with two peeled off: 6.)
# CHECK-LABEL: // CASE: feedback_asap{{$}}
# CHECK-COUNT-3: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: selected_asap{{$}}
# CHECK-COUNT-6: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: drifts_asap{{$}}
# CHECK-COUNT-3: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: answered_asap{{$}}
# CHECK-COUNT-1: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}

# CHECK-LABEL: // CASE: feedback_alap{{$}}
# CHECK-COUNT-2: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: selected_alap{{$}}
# CHECK-COUNT-5: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: drifts_alap{{$}}
# CHECK-COUNT-2: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: answered_alap{{$}}
# CHECK-COUNT-1: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}

# CHECK-LABEL: // CASE: feedback_rcp{{$}}
# CHECK-COUNT-3: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: selected_rcp{{$}}
# CHECK-COUNT-6: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: drifts_rcp{{$}}
# CHECK-COUNT-3: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: answered_rcp{{$}}
# CHECK-COUNT-1: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}

# CHECK-LABEL: // CASE: feedback_alap_rcp{{$}}
# CHECK-COUNT-2: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: selected_alap_rcp{{$}}
# CHECK-COUNT-5: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: drifts_alap_rcp{{$}}
# CHECK-COUNT-2: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: answered_alap_rcp{{$}}
# CHECK-COUNT-1: pulse.readout{{ }}
# CHECK-NOT:   pulse.readout{{ }}
