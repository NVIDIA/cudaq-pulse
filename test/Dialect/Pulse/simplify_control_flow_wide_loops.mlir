// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --pulse-simplify-control-flow --allow-unregistered-dialect %s | FileCheck %s

// A loop of 16 values or more is looked over for two values that enter and
// leave it as one before MLIR's pattern compares them pair by pair: a loop
// that carries no such pair is left as it is, and one that does carries
// them as one value, as a narrower loop does.

// No two of the sixteen values enter and leave as one: all sixteen stay.
// CHECK-LABEL: func.func @distinct
// CHECK: scf.for {{.*}} -> (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)
func.func @distinct(%ub: index) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c4 = arith.constant 4 : i64
  %c5 = arith.constant 5 : i64
  %c6 = arith.constant 6 : i64
  %c7 = arith.constant 7 : i64
  %c8 = arith.constant 8 : i64
  %c9 = arith.constant 9 : i64
  %c10 = arith.constant 10 : i64
  %c11 = arith.constant 11 : i64
  %c12 = arith.constant 12 : i64
  %c13 = arith.constant 13 : i64
  %c14 = arith.constant 14 : i64
  %c15 = arith.constant 15 : i64
  %c16 = arith.constant 16 : i64
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11, %r12, %r13, %r14, %r15 = scf.for %i = %lb to %ub step %step iter_args(%x0 = %c0, %x1 = %c0, %x2 = %c0, %x3 = %c0, %x4 = %c0, %x5 = %c0, %x6 = %c0, %x7 = %c0, %x8 = %c0, %x9 = %c0, %x10 = %c0, %x11 = %c0, %x12 = %c0, %x13 = %c0, %x14 = %c0, %x15 = %c0) -> (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) {
    %n0 = arith.addi %x0, %c1 : i64
    %n1 = arith.addi %x1, %c2 : i64
    %n2 = arith.addi %x2, %c3 : i64
    %n3 = arith.addi %x3, %c4 : i64
    %n4 = arith.addi %x4, %c5 : i64
    %n5 = arith.addi %x5, %c6 : i64
    %n6 = arith.addi %x6, %c7 : i64
    %n7 = arith.addi %x7, %c8 : i64
    %n8 = arith.addi %x8, %c9 : i64
    %n9 = arith.addi %x9, %c10 : i64
    %n10 = arith.addi %x10, %c11 : i64
    %n11 = arith.addi %x11, %c12 : i64
    %n12 = arith.addi %x12, %c13 : i64
    %n13 = arith.addi %x13, %c14 : i64
    %n14 = arith.addi %x14, %c15 : i64
    %n15 = arith.addi %x15, %c16 : i64
    scf.yield %n0, %n1, %n2, %n3, %n4, %n5, %n6, %n7, %n8, %n9, %n10, %n11, %n12, %n13, %n14, %n15 : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64
  }
  "test.use"(%r0) : (i64) -> ()
  "test.use"(%r1) : (i64) -> ()
  "test.use"(%r2) : (i64) -> ()
  "test.use"(%r3) : (i64) -> ()
  "test.use"(%r4) : (i64) -> ()
  "test.use"(%r5) : (i64) -> ()
  "test.use"(%r6) : (i64) -> ()
  "test.use"(%r7) : (i64) -> ()
  "test.use"(%r8) : (i64) -> ()
  "test.use"(%r9) : (i64) -> ()
  "test.use"(%r10) : (i64) -> ()
  "test.use"(%r11) : (i64) -> ()
  "test.use"(%r12) : (i64) -> ()
  "test.use"(%r13) : (i64) -> ()
  "test.use"(%r14) : (i64) -> ()
  "test.use"(%r15) : (i64) -> ()
  return
}

// The last value enters as the first does and leaves as the first does: the
// loop carries fifteen.
// CHECK-LABEL: func.func @duplicate
// CHECK: scf.for {{.*}} -> (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) {
func.func @duplicate(%ub: index) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c4 = arith.constant 4 : i64
  %c5 = arith.constant 5 : i64
  %c6 = arith.constant 6 : i64
  %c7 = arith.constant 7 : i64
  %c8 = arith.constant 8 : i64
  %c9 = arith.constant 9 : i64
  %c10 = arith.constant 10 : i64
  %c11 = arith.constant 11 : i64
  %c12 = arith.constant 12 : i64
  %c13 = arith.constant 13 : i64
  %c14 = arith.constant 14 : i64
  %c15 = arith.constant 15 : i64
  %c16 = arith.constant 16 : i64
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11, %r12, %r13, %r14, %r15 = scf.for %i = %lb to %ub step %step iter_args(%x0 = %c0, %x1 = %c0, %x2 = %c0, %x3 = %c0, %x4 = %c0, %x5 = %c0, %x6 = %c0, %x7 = %c0, %x8 = %c0, %x9 = %c0, %x10 = %c0, %x11 = %c0, %x12 = %c0, %x13 = %c0, %x14 = %c0, %x15 = %c0) -> (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) {
    %n0 = arith.addi %x0, %c1 : i64
    %n1 = arith.addi %x1, %c2 : i64
    %n2 = arith.addi %x2, %c3 : i64
    %n3 = arith.addi %x3, %c4 : i64
    %n4 = arith.addi %x4, %c5 : i64
    %n5 = arith.addi %x5, %c6 : i64
    %n6 = arith.addi %x6, %c7 : i64
    %n7 = arith.addi %x7, %c8 : i64
    %n8 = arith.addi %x8, %c9 : i64
    %n9 = arith.addi %x9, %c10 : i64
    %n10 = arith.addi %x10, %c11 : i64
    %n11 = arith.addi %x11, %c12 : i64
    %n12 = arith.addi %x12, %c13 : i64
    %n13 = arith.addi %x13, %c14 : i64
    %n14 = arith.addi %x14, %c15 : i64
    scf.yield %n0, %n1, %n2, %n3, %n4, %n5, %n6, %n7, %n8, %n9, %n10, %n11, %n12, %n13, %n14, %n0 : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64
  }
  "test.use"(%r0) : (i64) -> ()
  "test.use"(%r1) : (i64) -> ()
  "test.use"(%r2) : (i64) -> ()
  "test.use"(%r3) : (i64) -> ()
  "test.use"(%r4) : (i64) -> ()
  "test.use"(%r5) : (i64) -> ()
  "test.use"(%r6) : (i64) -> ()
  "test.use"(%r7) : (i64) -> ()
  "test.use"(%r8) : (i64) -> ()
  "test.use"(%r9) : (i64) -> ()
  "test.use"(%r10) : (i64) -> ()
  "test.use"(%r11) : (i64) -> ()
  "test.use"(%r12) : (i64) -> ()
  "test.use"(%r13) : (i64) -> ()
  "test.use"(%r14) : (i64) -> ()
  "test.use"(%r15) : (i64) -> ()
  return
}
