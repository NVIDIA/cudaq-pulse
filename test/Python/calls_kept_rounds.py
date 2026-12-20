# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Calls kept in rounds of rounds, placed from the end under resource limits,
# and loops of loops in an arm after a run-time wait on another controller.
# Replaces, from tests/test_calls_kept.py:
#   test_a_call_in_rounds_of_rounds_starts_no_earlier_than_time_zero
#   test_loops_in_an_arm_after_a_run_time_wait_on_another_controller_are_scheduled_as_written_out

import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._calls_kept_programs import calls_in_rounds_of_rounds  # noqa: E402
from tests.test_run_time_waits_across_controllers import (  # noqa: E402
    _SLOW,
    _device,
    when_it_comes,
)

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# Rounds of rounds with a call in each, by index: a line idle through both
# loops; inner lines that move alike; three loops; three loops whose inner
# reads from before it; the same with lines alike.
ROUNDS_OF_ROUNDS = (
    {},
    {"idle_through_inner": False},
    {"middle": 6},
    {"middle": 6, "reads_before": True},
    {"middle": 6, "reads_before": True, "idle_through_inner": False},
)


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# test_a_call_in_rounds_of_rounds_starts_no_earlier_than_time_zero: no
# start is negative, and the call of the first round written in a loop
# starts at 0 with the periods of the loops around it. Each op takes the
# lane that frees soonest after it of those free then, so the rounds are
# placed from the end as alap places them; with three outer rounds of the
# two loops, the outer rounds are written out and the call's loop is the
# inner one.
for shape, options in enumerate(ROUNDS_OF_ROUNDS):
    for outer in (3, 4, 5, 1000):
        for drives in (2, 3):
            module = native.MLIRPipeline().parse_to_module(
                calls_in_rounds_of_rounds(outer, **options)
            )
            module.schedule("alap_rcp", max_drives=drives, max_readouts=1)
            text = module.print()
            case(f"rounds_{shape}_{outer}_{drives}_starts", text)
            case(f"rounds_{shape}_{outer}_{drives}_call", text)
# CHECK-LABEL: // CASE: rounds_0_3_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_0_3_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_0_3_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_0_3_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_0_4_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_0_4_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_0_4_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_0_4_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_0_5_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_0_5_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_0_5_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_0_5_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_0_1000_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_0_1000_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_0_1000_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_0_1000_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_1_3_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_1_3_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_1_3_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_1_3_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_1_4_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_1_4_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_1_4_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_1_4_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_1_5_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_1_5_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_1_5_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_1_5_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_1_1000_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_1_1000_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_1_1000_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_1_1000_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_2_3_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_2_3_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_2_3_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_2_3_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_2_4_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_2_4_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_2_4_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_2_4_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_2_5_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_2_5_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_2_5_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_2_5_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_2_1000_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_2_1000_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_2_1000_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_2_1000_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_3_3_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_3_3_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_3_3_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_3_3_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_3_4_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_3_4_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_3_4_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_3_4_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_3_5_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_3_5_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_3_5_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_3_5_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_3_1000_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_3_1000_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_3_1000_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_3_1000_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_4_3_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_4_3_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_4_3_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_4_3_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_4_4_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_4_4_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_4_4_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_4_4_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_4_5_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_4_5_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_4_5_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_4_5_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_4_1000_2_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_4_1000_2_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: rounds_4_1000_3_starts{{$}}
# CHECK-NOT:   start_cycles = -
# CHECK-LABEL: // CASE: rounds_4_1000_3_call{{$}}
# CHECK:       pulse.call @three(%arg{{[^)]*}}) <{duration_cycles = 64 : i64, period_cycles = array<i64: 1920, 320, 64>, start_cycles = 0 : i64}>


# test_loops_in_an_arm_after_a_run_time_wait_on_another_controller_are_scheduled_as_written_out
def _loops_in_an_arm_after_a_wait(unroll_threshold: int):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def loops_in_an_arm_after_a_wait(a, b):
        ra, da = get_readout_line(a), get_drive_line(a)
        rb, db = get_readout_line(b), get_drive_line(b)
        m = readout(ra, square(40, 0.1))
        if when_it_comes.submit([m]).result()[0]:
            drive(da, square(8, 0.1))
        n = readout(rb, square(40, 0.1))
        if n:
            for _ in range(3):
                for _ in range(4):
                    drive(db, square(8, 0.1))
                drive(da, square(8, 0.1))

    return loops_in_an_arm_after_a_wait


qpu = _device(False, **_SLOW)
for policy in POLICIES:
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            _loops_in_an_arm_after_a_wait(threshold), quantum_system=qpu, schedule=policy, passes=()
        ).lower(qpu.qudits[0], qpu.qudits[2])
        case(f"arm_{policy}_{threshold}", lowered.mlir())
# CHECK-LABEL: // CASE: arm_asap_0{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: arm_asap_1000000{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: arm_alap_0{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: arm_alap_1000000{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: arm_rcp_0{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: arm_rcp_1000000{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: arm_alap_rcp_0{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: arm_alap_rcp_1000000{{$}}
# CHECK-NOT:   scf.for
