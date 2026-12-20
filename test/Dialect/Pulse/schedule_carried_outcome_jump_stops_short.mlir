// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A random program (seed 30037 of the scheduler fuzz): five rounds of a loop
// of 100,000 rounds that carries bits read out in it. A branch after the
// inner loop reads one of them, so backward that bit is due by the branch
// and keeps its time while the lines move, until the round's own reader of
// it catches up and it moves with them. The jump over the inner loop's
// rounds stops one round before the two meet, and jumps again past it, so
// neither pass goes through every round; both schedule and verify. The
// rounds keep their periods: 864 cycles a round of the inner loop, and the
// outer loop's rounds a round of 100,000 of them apart. Under alap_rcp the
// schedule is the one alap places: each op takes the lane freed last of
// those free when it is ready, so no lane holds one back (before, ops took
// the lane freed first, and the outer rounds were 86,400,200 cycles apart).
// RUN: cudaq-pulse-opt --pulse-schedule-alap --pulse-verify %s | FileCheck %s --check-prefix=ALAP
// RUN: cudaq-pulse-opt "--pulse-schedule-rcp=alap=true" --pulse-verify %s | FileCheck %s --check-prefix=RCP

// ALAP: pulse.readout {{.*}}<{duration_cycles = 24 : i64, period_cycles = array<i64: 86400124>, start_cycles = 40 : i64}>
// ALAP: scf.for
// ALAP: pulse.readout {{.*}}<{duration_cycles = 64 : i64, period_cycles = array<i64: 86400124, 864>, start_cycles = 64 : i64}>
// ALAP: pulse.readout {{.*}}<{duration_cycles = 100 : i64, period_cycles = array<i64: 86400124, 864>, start_cycles = 128 : i64}>
// ALAP: pulse.readout {{.*}}<{duration_cycles = 100 : i64, period_cycles = array<i64: 86400124, 864>, start_cycles = 228 : i64}>

// RCP: pulse.readout {{.*}}<{duration_cycles = 24 : i64, period_cycles = array<i64: 86400124>, start_cycles = 40 : i64}>
// RCP: scf.for
// RCP: pulse.readout {{.*}}<{duration_cycles = 64 : i64, period_cycles = array<i64: 86400124, 864>, start_cycles = 64 : i64}>
// RCP: pulse.readout {{.*}}<{duration_cycles = 100 : i64, period_cycles = array<i64: 86400124, 864>, start_cycles = 128 : i64}>
// RCP: pulse.readout {{.*}}<{duration_cycles = 100 : i64, period_cycles = array<i64: 86400124, 864>, start_cycles = 228 : i64}>

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement
func.func @main() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
  %q3 = pulse.qudit_alloc {qudit = 3 : i64} : !pulse.qudit
  %q4 = pulse.qudit_alloc {qudit = 4 : i64} : !pulse.qudit
  %R0, %S0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %R1, %S1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
  %D0, %T0 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
  %D1, %T1 = pulse.get_drive_line %q3 : (!pulse.qudit) -> (!d, !t)
  %D2, %T2 = pulse.get_drive_line %q4 : (!pulse.qudit) -> (!d, !t)
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %zi = arith.constant 0 : i64
  %one = arith.constant 1 : i64
  %two = arith.constant 2 : i64
  %three = arith.constant 3 : i64
  %true = arith.constant true
  %false = arith.constant false
  %lb = arith.constant 0 : index
  %x1 = arith.constant 1 : index
  %u1 = arith.constant 1 : index
  %u2 = arith.constant 2 : index
  %u3 = arith.constant 3 : index
  %ub = arith.constant 100000 : index
  %uo = arith.constant 5 : index
  %k24 = arith.constant 24 : i64
  %w24 = pulse.square %k24, %amp, %zero : i64, f64, f64 -> !w
  %k64 = arith.constant 64 : i64
  %w64 = pulse.square %k64, %amp, %zero : i64, f64, f64 -> !w
  %k100 = arith.constant 100 : i64
  %w100 = pulse.square %k100, %amp, %zero : i64, f64, f64 -> !w
  %k200 = arith.constant 200 : i64
  %w200 = pulse.square %k200, %amp, %zero : i64, f64, f64 -> !w
  %l1, %t2 = pulse.drive %D2, %w200, %T2 : !d, !w, !t -> !d, !t
  %l3, %t4, %m5 = pulse.readout %R0, %w64, %S0, discriminated : !r, !w, !t -> !r, !t, !m
  %b6 = pulse.is_set %m5 : !m -> i1
  %e7 = arith.extui %b6 : i1 to i64
  %res22, %res23, %res24, %res25, %res26, %res27, %res28, %res29, %res30, %res31, %res32, %res33, %res34 = scf.for %i8 = %lb to %uo step %u1 iter_args(%a9 = %l3, %a10 = %t4, %a11 = %R1, %a12 = %S1, %a13 = %D0, %a14 = %T0, %a15 = %D1, %a16 = %T1, %a17 = %l1, %a18 = %t2, %c19 = %b6, %c20 = %e7, %c21 = %false) -> (!r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i1) {
    %e35 = arith.extui %c21 : i1 to i64
    %c36 = arith.cmpi ne, %e35, %zi : i64
    %x37 = arith.xori %c21, %true : i1
    %x38 = arith.ori %c36, %x37 : i1
    %y39 = scf.if %x38 -> (i64) {
      scf.yield %c20 : i64
    } else {
      scf.yield %zi : i64
    }
    %l40, %t41, %m42 = pulse.readout %a11, %w24, %a12, discriminated : !r, !w, !t -> !r, !t, !m
    %b43 = pulse.is_set %m42 : !m -> i1
    %u44 = arith.xori %c21, %b43 : i1
    %res59, %res60, %res61, %res62, %res63, %res64, %res65, %res66, %res67, %res68, %res69, %res70, %res71 = scf.for %i45 = %lb to %ub step %u1 iter_args(%a46 = %a9, %a47 = %a10, %a48 = %l40, %a49 = %t41, %a50 = %a13, %a51 = %a14, %a52 = %a15, %a53 = %a16, %a54 = %a17, %a55 = %a18, %c56 = %c19, %c57 = %c20, %c58 = %u44) -> (!r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i1) {
      %c72 = arith.trunci %c57 : i64 to i1
      %s73 = arith.select %c72, %b6, %c19 : i1
      %l92, %t93, %y94 = scf.if %s73 -> (!r, !t, i1) {
        %x74 = arith.xori %b43, %true : i1
        %l80, %t81, %y82 = scf.if %x74 -> (!r, !t, i1) {
          %l75, %t76, %m77 = pulse.readout %a48, %w64, %a49, discriminated : !r, !w, !t -> !r, !t, !m
          %b78 = pulse.is_set %m77 : !m -> i1
          %u79 = arith.andi %c58, %b78 : i1
          scf.yield %l75, %t76, %u79 : !r, !t, i1
        } else {
          scf.yield %a48, %a49, %c58 : !r, !t, i1
        }
        %l83, %t84, %m85 = pulse.readout %l80, %w100, %t81, discriminated : !r, !w, !t -> !r, !t, !m
        %b86 = pulse.is_set %m85 : !m -> i1
        %u87 = arith.andi %y82, %b86 : i1
        %l88, %t89, %m90 = pulse.readout %l83, %w100, %t84, discriminated : !r, !w, !t -> !r, !t, !m
        %b91 = pulse.is_set %m90 : !m -> i1
        scf.yield %l88, %t89, %u87 : !r, !t, i1
      } else {
        scf.yield %a48, %a49, %c58 : !r, !t, i1
      }
      %e95 = arith.extui %b43 : i1 to i64
      %c96 = arith.cmpi ne, %e95, %zi : i64
      %l169, %t170, %l171, %t172, %l173, %t174, %l175, %t176, %l177, %t178, %y179 = scf.if %c96 -> (!r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1) {
        %x97 = arith.xori %c56, %true : i1
        %l100, %t101 = scf.if %x97 -> (!d, !t) {
          scf.yield %a52, %a53 : !d, !t
        } else {
          %l98, %t99 = pulse.drive %a52, %w200, %a53 : !d, !w, !t -> !d, !t
          scf.yield %l98, %t99 : !d, !t
        }
        %res116, %res117, %res118, %res119, %res120, %res121, %res122, %res123, %res124, %res125, %res126, %res127, %res128 = scf.for %i102 = %lb to %u2 step %u1 iter_args(%a103 = %a46, %a104 = %a47, %a105 = %l92, %a106 = %t93, %a107 = %a50, %a108 = %a51, %a109 = %l100, %a110 = %t101, %a111 = %a54, %a112 = %a55, %c113 = %c56, %c114 = %c57, %c115 = %y94) -> (!r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i1) {
          %l129, %t130, %m131 = pulse.readout %a103, %w100, %a104, discriminated : !r, !w, !t -> !r, !t, !m
          %b132 = pulse.is_set %m131 : !m -> i1
          %u133 = arith.andi %c115, %b132 : i1
          %l134, %t135 = pulse.drive %a107, %w24, %a108 : !d, !w, !t -> !d, !t
          scf.yield %l129, %t130, %a105, %a106, %l134, %t135, %a109, %a110, %a111, %a112, %c113, %c114, %u133 : !r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i1
        }
        %res148, %res149, %res150, %res151, %res152, %res153, %res154, %res155, %res156, %res157, %res158 = scf.for %i136 = %lb to %u3 step %u1 iter_args(%a137 = %res116, %a138 = %res117, %a139 = %res118, %a140 = %res119, %a141 = %res120, %a142 = %res121, %a143 = %res122, %a144 = %res123, %a145 = %res124, %a146 = %res125, %c147 = %c21) -> (!r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1) {
          %l159, %t160, %m161 = pulse.readout %a139, %w200, %a140, discriminated : !r, !w, !t -> !r, !t, !m
          %b162 = pulse.is_set %m161 : !m -> i1
          %u163 = arith.andi %c147, %b162 : i1
          %l164, %t165, %m166 = pulse.readout %a137, %w64, %a138, discriminated : !r, !w, !t -> !r, !t, !m
          %b167 = pulse.is_set %m166 : !m -> i1
          %u168 = arith.ori %u163, %b167 : i1
          scf.yield %l164, %t165, %l159, %t160, %a141, %a142, %a143, %a144, %a145, %a146, %u168 : !r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1
        }
        scf.yield %res148, %res149, %res150, %res151, %res152, %res153, %res154, %res155, %res156, %res157, %res126 : !r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1
      } else {
        scf.yield %a46, %a47, %l92, %t93, %a50, %a51, %a52, %a53, %a54, %a55, %c56 : !r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1
      }
      scf.yield %l169, %t170, %l171, %t172, %l173, %t174, %l175, %t176, %l177, %t178, %y179, %c57, %y94 : !r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i1
    }
    %x180 = arith.xori %res69, %true : i1
    %l187, %t188, %l189, %t190 = scf.if %x180 -> (!r, !t, !d, !t) {
      %l181, %t182 = pulse.drive %res67, %w100, %res68 : !d, !w, !t -> !d, !t
      scf.yield %res61, %res62, %l181, %t182 : !r, !t, !d, !t
    } else {
      %l183, %t184, %m185 = pulse.readout %res61, %w100, %res62, discriminated : !r, !w, !t -> !r, !t, !m
      %b186 = pulse.is_set %m185 : !m -> i1
      scf.yield %l183, %t184, %res67, %res68 : !r, !t, !d, !t
    }
    %l191, %t192, %m193 = pulse.readout %res59, %w200, %res60, discriminated : !r, !w, !t -> !r, !t, !m
    %b194 = pulse.is_set %m193 : !m -> i1
    %e196 = arith.extui %b194 : i1 to i64
    %u195 = arith.addi %res70, %e196 : i64
    scf.yield %l191, %t192, %l187, %t188, %res63, %res64, %res65, %res66, %l189, %t190, %res69, %u195, %res71 : !r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i1
  }
  return
}
