// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// An op takes the lane freed last of those free when it is ready, else the
// lane freed first. Four drives in a row on qudit 0's line keep one lane, so
// the drive on qudit 1's line, ready at 0, finds one of the three others free
// at 0, as it does where the four are one drive of 32 cycles, or where it is
// written first. Before, each of the four took the lane freed first, a new one
// each time, and the drive on qudit 1 waited for the first of them, to 8.
// RUN: cudaq-pulse-opt '--pulse-schedule-rcp=max-drives=4 max-readouts=2' %s | FileCheck %s --check-prefix=RCP
// RUN: cudaq-pulse-opt '--pulse-schedule-rcp=alap max-drives=4 max-readouts=2' %s | FileCheck %s --check-prefix=ALAP
// RUN: cudaq-pulse-opt '--pulse-schedule-rcp=max-drives=4 max-readouts=2' --pulse-verify %s > /dev/null

// RCP-LABEL: func.func @four_then_other
// RCP-COUNT-4: pulse.drive {{.*}}duration_cycles = 8 : i64
// RCP: pulse.drive {{.*}}<{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
// RCP-LABEL: func.func @one_long_then_other
// RCP: pulse.drive {{.*}}duration_cycles = 32 : i64
// RCP: pulse.drive {{.*}}<{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
// RCP-LABEL: func.func @other_first
// RCP: pulse.drive {{.*}}<{duration_cycles = 8 : i64, start_cycles = 0 : i64}>

// ALAP-LABEL: func.func @four_then_other
// ALAP-COUNT-4: pulse.drive {{.*}}duration_cycles = 8 : i64
// ALAP: pulse.drive {{.*}}<{duration_cycles = 8 : i64, start_cycles = 24 : i64}>
// ALAP-LABEL: func.func @one_long_then_other
// ALAP: pulse.drive {{.*}}duration_cycles = 32 : i64
// ALAP: pulse.drive {{.*}}<{duration_cycles = 8 : i64, start_cycles = 24 : i64}>
// ALAP-LABEL: func.func @other_first
// ALAP: pulse.drive {{.*}}<{duration_cycles = 8 : i64, start_cycles = 24 : i64}>

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

func.func @four_then_other() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %n8 = arith.constant 8 : i64
  %a = arith.constant 0.05 : f64
  %z = arith.constant 0.0 : f64
  %w = pulse.square %n8, %a, %z : i64, f64, f64 -> !w
  %a1, %b1 = pulse.drive %d0, %w, %t0 : !d, !w, !t -> !d, !t
  %a2, %b2 = pulse.drive %a1, %w, %b1 : !d, !w, !t -> !d, !t
  %a3, %b3 = pulse.drive %a2, %w, %b2 : !d, !w, !t -> !d, !t
  %a4, %b4 = pulse.drive %a3, %w, %b3 : !d, !w, !t -> !d, !t
  %c1, %e1 = pulse.drive %d1, %w, %t1 : !d, !w, !t -> !d, !t
  return
}

func.func @one_long_then_other() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %n8 = arith.constant 8 : i64
  %n32 = arith.constant 32 : i64
  %a = arith.constant 0.05 : f64
  %z = arith.constant 0.0 : f64
  %w = pulse.square %n8, %a, %z : i64, f64, f64 -> !w
  %long = pulse.square %n32, %a, %z : i64, f64, f64 -> !w
  %a1, %b1 = pulse.drive %d0, %long, %t0 : !d, !w, !t -> !d, !t
  %c1, %e1 = pulse.drive %d1, %w, %t1 : !d, !w, !t -> !d, !t
  return
}

func.func @other_first() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %n8 = arith.constant 8 : i64
  %a = arith.constant 0.05 : f64
  %z = arith.constant 0.0 : f64
  %w = pulse.square %n8, %a, %z : i64, f64, f64 -> !w
  %c1, %e1 = pulse.drive %d1, %w, %t1 : !d, !w, !t -> !d, !t
  %a1, %b1 = pulse.drive %d0, %w, %t0 : !d, !w, !t -> !d, !t
  %a2, %b2 = pulse.drive %a1, %w, %b1 : !d, !w, !t -> !d, !t
  %a3, %b3 = pulse.drive %a2, %w, %b2 : !d, !w, !t -> !d, !t
  %a4, %b4 = pulse.drive %a3, %w, %b3 : !d, !w, !t -> !d, !t
  return
}
