// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s | cudaq-pulse-opt | FileCheck %s --check-prefix=ROUND
// RUN: cudaq-pulse-opt %s --emit-bytecode | cudaq-pulse-opt | FileCheck %s --check-prefix=ROUND
// RUN: cudaq-pulse-opt --pulse-schedule-asap %s | FileCheck %s --check-prefix=ASAP
// RUN: cudaq-pulse-opt --pulse-schedule-alap %s | FileCheck %s --check-prefix=ALAP
// RUN: cudaq-pulse-opt --pulse-schedule-rcp %s | FileCheck %s --check-prefix=ASAP
// RUN: cudaq-pulse-opt --pulse-fuse-pulses --pulse-schedule-asap %s | FileCheck %s --check-prefix=FUSED
// RUN: cudaq-pulse-opt --pulse-fuse-pulses --pulse-schedule-alap %s | FileCheck %s --check-prefix=FUSED

// An expectation takes the qudit's lines and gives each back at the time it
// came in: no pulse moves. Under asap a line comes in when it is free (the
// drive line at 40, the readout line at 0), under alap when it is next
// needed (the drive line at 40, the readout line at 28, where its readout
// starts so that it ends with the last drive). The op stands at the latest.
// Fused, the two drives are one of 60 cycles where the first was, as without
// the statement, which takes the fused drive's line and stands 40 cycles into
// that drive.

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform

// ROUND-LABEL: func.func @taken
// ROUND: simulation.expectation %{{.*}}, %{{.*}} {number = 0 : i64, operator_name = "number__0"} : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
// ASAP-LABEL: func.func @taken
// ASAP: pulse.drive {{.*}}duration_cycles = 40{{.*}}start_cycles = 0
// ASAP: simulation.expectation {{.*}}<{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
// ASAP: pulse.drive {{.*}}duration_cycles = 20{{.*}}start_cycles = 40
// ASAP: pulse.readout {{.*}}duration_cycles = 32{{.*}}start_cycles = 0
// ALAP-LABEL: func.func @taken
// ALAP: pulse.drive {{.*}}duration_cycles = 40{{.*}}start_cycles = 0
// ALAP: simulation.expectation {{.*}}<{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
// ALAP: pulse.drive {{.*}}duration_cycles = 20{{.*}}start_cycles = 40
// ALAP: pulse.readout {{.*}}duration_cycles = 32{{.*}}start_cycles = 28
// FUSED-LABEL: func.func @taken
// FUSED: pulse.drive {{.*}}duration_cycles = 60{{.*}}start_cycles = 0
// FUSED: simulation.expectation {{.*}}<{duration_cycles = 0 : i64, start_cycles = 40 : i64}> {{{.*}}simulation.line_offsets = array<i64: 40, 0>
// FUSED-NOT: pulse.drive {{.*}}duration_cycles = 20
func.func @taken() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %r0, %u0 = pulse.get_readout_line %q : (!pulse.qudit) -> (!r, !t)
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %c40 = arith.constant 40 : i64
  %c20 = arith.constant 20 : i64
  %c32 = arith.constant 32 : i64
  %long = pulse.square %c40, %amp, %zero : i64, f64, f64 -> !w
  %short = pulse.square %c20, %amp, %zero : i64, f64, f64 -> !w
  %probe = pulse.square %c32, %amp, %zero : i64, f64, f64 -> !w
  %d1, %t1 = pulse.drive %d0, %long, %t0 : !d, !w, !t -> !d, !t
  %d2, %r1 = simulation.expectation %d1, %r0 {number = 0 : i64, operator_name = "number__0"} : !d, !r -> !d, !r
  %d3, %t2 = pulse.drive %d2, %short, %t1 : !d, !w, !t -> !d, !t
  %r2, %u1, %m = pulse.readout %r1, %probe, %u0, iq : !r, !w, !t -> !r, !t, !pulse.measurement
  return
}
