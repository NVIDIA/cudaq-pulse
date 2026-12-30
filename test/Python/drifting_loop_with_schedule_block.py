# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: env CUDAQ_PULSE_TEST_JUMP_CHECKS=1 %python %s | FileCheck %s

# A kept loop whose lines drift apart and that calls a kernel with its own
# schedule= is jumped over. It places what the written-out loop places, and no
# check of a jump fails.

import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, wait

qs = pulse.quantum_system("transmon_surface17")
a, b = qs.qudit("D1"), qs.qudit("X1")


@pulse.kernel(schedule="alap")
def echo_block(line):
    drive(line, square(8 * pulse.ns, 0.4))
    wait(line, 4 * pulse.ns)


def make(rounds):
    @pulse.kernel
    def loop(a, b):
        da, rb = get_drive_line(a), get_readout_line(b)
        for _ in range(rounds):
            readout(rb, square(150 * pulse.ns, 0.05))
            echo_block(da)

    return loop


def lowered(rounds, policy, unroll_threshold):
    compiled = pulse.compile(
        make(rounds), schedule=policy, unroll_threshold=unroll_threshold, passes=()
    )
    return compiled.lower(a, b)


def events(program):
    return sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in program.schedule)


for policy in ("asap", "alap"):
    for rounds in (97, 250):
        kept = lowered(rounds, policy, 0)
        text = kept.mlir()
        same = events(kept) == events(lowered(rounds, policy, 10**6))
        print(policy, rounds, "kept", "scf.for" in text, "same", same)
        print("checks", text.split("pulse.test_jump_checks = ")[1].split(">")[0] + ">")

# CHECK: asap 97 kept True same True
# CHECK-NEXT: checks array<i64: 0, 0>
# CHECK: asap 250 kept True same True
# CHECK-NEXT: checks array<i64: 0, 0>
# CHECK: alap 97 kept True same True
# CHECK-NEXT: checks array<i64: 0, 0>
# CHECK: alap 250 kept True same True
# CHECK-NEXT: checks array<i64: 0, 0>
