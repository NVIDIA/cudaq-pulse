// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --pulse-classical-check --verify-diagnostics
// RUN: cudaq-pulse-opt %s --split-input-file --pulse-classical-check=summarize-trips=0 --verify-diagnostics

// One case per diagnostic of pulse-classical-check. The schedules are written
// by hand so that each breaks exactly one rule; the scheduler never produces
// them. Long loops are checked from one copy of their body, or with
// summarize-trips=0 iteration by iteration, with the same diagnostics.

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
                   classical.links = {"0" = {slot_bytes = 32 : i64}}} {
  // expected-error @+1 {{a request of 'f' takes 40 bytes, but a slot of link 0 holds 32}}
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = ["f64", "f64"], results = [], latency_min_ns = 0.0,
      latency_nominal_ns = 0.0, latency_max_ns = 0.0, mode = "bounded",
      submit = "eager"}
}

// -----

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
                   classical.links = {"0" = {slot_bytes = 30 : i64}}} {
  // expected-error @+1 {{an answer of 'f' takes 32 bytes, but a slot of link 0 holds 30}}
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = ["f64"], latency_min_ns = 0.0,
      latency_nominal_ns = 0.0, latency_max_ns = 0.0, mode = "bounded",
      submit = "eager"}
}

// -----

// A deadline shorter than the budget: 1 cycle to submit and 1000 to answer
// is 1001, against a deadline of 800 (slack -201).
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = ["f64"], latency_min_ns = 0.0,
      latency_nominal_ns = 500.0, latency_max_ns = 1000.0, mode = "bounded",
      submit = "eager", deadline_ns = 800.0}
  func.func @late() {
    %l = classical.get_link {device = 0 : i64} : !classical.link
    // expected-error @+1 {{'f' cannot meet its deadline: its answer is due 1001 cycles after the submission starts, but the deadline is 800 (slack -201); raise deadline_ns, lower max_latency_ns or use a faster link}}
    %l1, %h = classical.submit %l, @f() <{duration_cycles = 1 : i64, start_cycles = 0 : i64}> : () -> (!classical.link, !classical.future)
    %v = classical.wait %h, @f <{duration_cycles = 0 : i64, start_cycles = 1001 : i64}> : f64
    return
  }
}

// -----

// The link's feedback latency counts against the deadline too.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
                   classical.links = {"0" = {feedback_ns = 300.0 : f64}}} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = ["f64"], latency_min_ns = 0.0,
      latency_nominal_ns = 500.0, latency_max_ns = 1000.0, mode = "bounded",
      submit = "eager", deadline_ns = 1200.0}
  func.func @late() {
    %l = classical.get_link {device = 0 : i64} : !classical.link
    // expected-error @+1 {{its answer is due 1301 cycles after the submission starts, but the deadline is 1200 (slack -101)}}
    %l1, %h = classical.submit %l, @f() <{duration_cycles = 1 : i64, start_cycles = 0 : i64}> : () -> (!classical.link, !classical.future)
    %v = classical.wait %h, @f <{duration_cycles = 0 : i64, start_cycles = 1301 : i64}> : f64
    return
  }
}

// -----

// The timeout of the wait that takes the answer stands for max_latency_ns:
// 1 cycle to submit and 3000 to answer is 3001, against a deadline of 1500.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = ["f64"], latency_min_ns = 0.0,
      latency_nominal_ns = 500.0, latency_max_ns = 1000.0, mode = "bounded",
      submit = "eager", deadline_ns = 1500.0}
  func.func @late() {
    %l = classical.get_link {device = 0 : i64} : !classical.link
    // expected-error @+1 {{'f' cannot meet its deadline: its answer is due 3001 cycles after the submission starts, but the deadline is 1500 (slack -1501); raise deadline_ns, lower the timeout of the wait that takes it or use a faster link}}
    %l1, %h = classical.submit %l, @f() <{duration_cycles = 1 : i64, start_cycles = 0 : i64}> : () -> (!classical.link, !classical.future)
    %ok, %v = classical.wait %h, @f <{duration_cycles = 0 : i64, start_cycles = 3001 : i64, timeout_ns = 3000.0 : f64}> : i1, f64
    return
  }
}

// -----

// A timeout past the cycles int64 counts: no answer is due that late.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = ["f64"], latency_min_ns = 0.0,
      latency_nominal_ns = 50.0, latency_max_ns = 100.0, mode = "timeout",
      submit = "eager", timeout_ns = 1.0e30}
  func.func @never() {
    %l = classical.get_link {device = 0 : i64} : !classical.link
    // expected-error @+1 {{the call of 'f' takes more than 2**60 cycles to answer, longer than a program lasts}}
    %l1, %h = classical.submit %l, @f() <{duration_cycles = 1 : i64, start_cycles = 0 : i64}> : () -> (!classical.link, !classical.future)
    %ok, %v = classical.wait %h, @f <{duration_cycles = 0 : i64, start_cycles = 1 : i64}> : i1, f64
    return
  }
}

// -----

// S7: the answer is taken before it is due (10 + 1 + 100 = 111).
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = ["f64"], latency_min_ns = 0.0,
      latency_nominal_ns = 50.0, latency_max_ns = 100.0, mode = "bounded",
      submit = "eager"}
  func.func @early() {
    %l = classical.get_link {device = 0 : i64} : !classical.link
    %l1, %h = classical.submit %l, @f() <{duration_cycles = 1 : i64, start_cycles = 10 : i64}> : () -> (!classical.link, !classical.future)
    // expected-error @+1 {{the answer of 'f' is taken at 50, before it is due at 111}}
    %v = classical.wait %h, @f <{duration_cycles = 0 : i64, start_cycles = 50 : i64}> : f64
    return
  }
}

// -----

// S7 in a loop: due 1 + 100 + 10k, taken 101 + 5k, late from k = 1 on.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = ["f64"], latency_min_ns = 0.0,
      latency_nominal_ns = 50.0, latency_max_ns = 100.0, mode = "bounded",
      submit = "eager"}
  func.func @drifting() {
    %l0 = classical.get_link {device = 0 : i64} : !classical.link
    %lb = arith.constant 0 : index
    %ub = arith.constant 4 : index
    %step = arith.constant 1 : index
    %ln = scf.for %i = %lb to %ub step %step iter_args(%l = %l0) -> (!classical.link) {
      %l1, %h = classical.submit %l, @f() <{duration_cycles = 1 : i64, period_cycles = array<i64: 10>, start_cycles = 0 : i64}> : () -> (!classical.link, !classical.future)
      // expected-error @+1 {{the answer of 'f' is taken at 116, before it is due at 131}}
      %v = classical.wait %h, @f <{duration_cycles = 0 : i64, period_cycles = array<i64: 5>, start_cycles = 101 : i64}> : f64
      scf.yield %l1 : !classical.link
    }
    return
  }
}

// -----

// S8: three requests in flight on a link with two slots.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
                   classical.links = {"0" = {slots = 2 : i64}}} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = [], latency_min_ns = 0.0,
      latency_nominal_ns = 50.0, latency_max_ns = 100.0, mode = "bounded",
      submit = "eager"}
  func.func @crowded() {
    %l0 = classical.get_link {device = 0 : i64} : !classical.link
    // expected-error @+1 {{link 0 holds 3 requests at once at 2, more than its 2 slots}}
    %l1, %a = classical.submit %l0, @f() <{duration_cycles = 1 : i64, start_cycles = 0 : i64}> : () -> (!classical.link, !classical.future)
    %l2, %b = classical.submit %l1, @f() <{duration_cycles = 1 : i64, start_cycles = 1 : i64}> : () -> (!classical.link, !classical.future)
    %l3, %c = classical.submit %l2, @f() <{duration_cycles = 1 : i64, start_cycles = 2 : i64}> : () -> (!classical.link, !classical.future)
    return
  }
}

// -----

// S9: the second submission starts before the first is sent.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
                   classical.links = {"0" = {bytes_per_ns = 1.0 : f64}}} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = [], latency_min_ns = 0.0,
      latency_nominal_ns = 50.0, latency_max_ns = 100.0, mode = "bounded",
      submit = "eager"}
  func.func @overlapping() {
    %l0 = classical.get_link {device = 0 : i64} : !classical.link
    %l1, %a = classical.submit %l0, @f() <{duration_cycles = 24 : i64, start_cycles = 0 : i64}> : () -> (!classical.link, !classical.future)
    // expected-error @+1 {{submission on link 0 starts at 10, before the one before it in program order ends at 24}}
    %l2, %b = classical.submit %l1, @f() <{duration_cycles = 24 : i64, start_cycles = 10 : i64}> : () -> (!classical.link, !classical.future)
    return
  }
}

// -----

// A future carried out of the loop that submitted it.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = ["f64"], latency_min_ns = 0.0,
      latency_nominal_ns = 50.0, latency_max_ns = 100.0, mode = "bounded",
      submit = "eager"}
  func.func @escaping(%h0: !classical.future) {
    %l0 = classical.get_link {device = 0 : i64} : !classical.link
    %lb = arith.constant 0 : index
    %ub = arith.constant 1 : index
    %step = arith.constant 1 : index
    %ln, %hn = scf.for %i = %lb to %ub step %step iter_args(%l = %l0, %h = %h0) -> (!classical.link, !classical.future) {
      %l1, %g = classical.submit %l, @f() <{duration_cycles = 1 : i64, start_cycles = 0 : i64}> : () -> (!classical.link, !classical.future)
      scf.yield %l1, %g : !classical.link, !classical.future
    }
    // expected-error @+1 {{the answer of 'f' is taken in another loop iteration than its submission}}
    %v = classical.wait %hn, @f <{duration_cycles = 0 : i64, start_cycles = 500 : i64}> : f64
    return
  }
}

// -----

// reaction_deadline_ns: the answer is due 100 + 1 + 800 = 901, 801 cycles after the
// readout it carries ends at 100, against 600.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = ["bits:1"], results = ["bits:1"], latency_min_ns = 0.0,
      latency_nominal_ns = 800.0, latency_max_ns = 800.0, mode = "bounded",
      submit = "eager", reaction_deadline_ns = 600.0}
  func.func @slow(%r0: !pulse.readout_line, %rt0: !pulse.tone, %ro: !pulse.waveform) {
    %r1, %rt1, %m = pulse.readout %r0, %ro, %rt0, iq <{duration_cycles = 100 : i64, start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %l = classical.get_link {device = 0 : i64} : !classical.link
    // expected-error @+1 {{'f' cannot react in time: its answer is due 801 cycles after the readouts it carries end, but reaction_deadline_ns allows 600 (slack -201); submit it sooner, lower max_latency_ns, use a faster link or raise reaction_deadline_ns}}
    %l1, %h = classical.submit %l, @f(%m) <{duration_cycles = 1 : i64, start_cycles = 100 : i64}> : (!pulse.measurement) -> (!classical.link, !classical.future)
    return
  }
}

// -----

// reaction_deadline_ns in a loop: the readout ends at 100 before the loop, and the
// submission starts at 100 + 50k, so the last of 8 iterations is the worst.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = ["bits:1"], results = ["bits:1"], latency_min_ns = 0.0,
      latency_nominal_ns = 100.0, latency_max_ns = 100.0, mode = "bounded",
      submit = "eager", reaction_deadline_ns = 400.0}
  func.func @drifting(%r0: !pulse.readout_line, %rt0: !pulse.tone, %ro: !pulse.waveform) {
    %r1, %rt1, %m = pulse.readout %r0, %ro, %rt0, iq <{duration_cycles = 100 : i64, start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %l0 = classical.get_link {device = 0 : i64} : !classical.link
    %lb = arith.constant 0 : index
    %ub = arith.constant 8 : index
    %step = arith.constant 1 : index
    %ln = scf.for %i = %lb to %ub step %step iter_args(%l = %l0) -> (!classical.link) {
      // expected-error @+1 {{'f' cannot react in time: in iteration (7) its answer is due 451 cycles after the readouts it carries end, but reaction_deadline_ns allows 400 (slack -51)}}
      %l1, %h = classical.submit %l, @f(%m) <{duration_cycles = 1 : i64, period_cycles = array<i64: 50>, start_cycles = 100 : i64}> : (!pulse.measurement) -> (!classical.link, !classical.future)
      scf.yield %l1 : !classical.link
    }
    return
  }
}

// -----

// reaction_deadline_ns: a wait whose length is known only when the program runs, between
// the readout and the submission, counts at its highest length: 101 + 300.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = ["bits:1"], results = ["bits:1"], latency_min_ns = 0.0,
      latency_nominal_ns = 100.0, latency_max_ns = 100.0, mode = "bounded",
      submit = "eager", reaction_deadline_ns = 200.0}
  func.func @stretched(%tau: f64, %d0: !pulse.drive_line, %r0: !pulse.readout_line, %rt0: !pulse.tone, %ro: !pulse.waveform) {
    %r1, %rt1, %m = pulse.readout %r0, %ro, %rt0, iq <{duration_cycles = 100 : i64, start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %n = arith.fptosi %tau : f64 to i64
    %len = pulse.duration_from_int %n : (i64) -> !pulse.duration
    %d1 = pulse.wait %d0, %len <{duration_cycles = 0 : i64, start_cycles = 100 : i64}> {pulse.variable_wait, pulse.min_cycles = 0 : i64, pulse.max_cycles = 300 : i64}
        : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %l = classical.get_link {device = 0 : i64} : !classical.link
    // expected-error @+1 {{its answer is due 401 cycles after the readouts it carries end, but reaction_deadline_ns allows 200 (slack -201)}}
    %l1, %h = classical.submit %l, @f(%m) <{duration_cycles = 1 : i64, start_cycles = 100 : i64}> : (!pulse.measurement) -> (!classical.link, !classical.future)
    return
  }
}

// -----

// reaction_deadline_ns: a measurement out of a branch has no readout known statically.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = ["bits:1"], results = ["bits:1"], latency_min_ns = 0.0,
      latency_nominal_ns = 100.0, latency_max_ns = 100.0, mode = "bounded",
      submit = "eager", reaction_deadline_ns = 2000.0}
  func.func @branch(%c: i1, %r0: !pulse.readout_line, %rt0: !pulse.tone, %ro: !pulse.waveform) {
    %r1, %rt1, %m = scf.if %c -> (!pulse.readout_line, !pulse.tone, !pulse.measurement) {
      %r2, %rt2, %m2 = pulse.readout %r0, %ro, %rt0, iq <{duration_cycles = 100 : i64, start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      scf.yield %r2, %rt2, %m2 : !pulse.readout_line, !pulse.tone, !pulse.measurement
    } else {
      %r3, %rt3, %m3 = pulse.readout %r0, %ro, %rt0, iq <{duration_cycles = 50 : i64, start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      scf.yield %r3, %rt3, %m3 : !pulse.readout_line, !pulse.tone, !pulse.measurement
    }
    %l = classical.get_link {device = 0 : i64} : !classical.link
    // expected-error @+1 {{'f' has reaction_deadline_ns, but a measurement it carries comes out of a branch or a loop iteration, so its readout is not known; read it out where the request is made, or drop reaction_deadline_ns}}
    %l1, %h = classical.submit %l, @f(%m) <{duration_cycles = 1 : i64, start_cycles = 100 : i64}> : (!pulse.measurement) -> (!classical.link, !classical.future)
    return
  }
}

// -----

// S8 in a long loop: two requests start every 40 cycles, each in flight for
// 101, and the one before the loop is still in flight over the first three
// iterations.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
                   classical.links = {"0" = {slots = 3 : i64}}} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = [], latency_min_ns = 0.0,
      latency_nominal_ns = 50.0, latency_max_ns = 100.0, mode = "bounded",
      submit = "eager"}
  func.func @streaming() {
    %l0 = classical.get_link {device = 0 : i64} : !classical.link
    // expected-error @+1 {{link 0 holds 7 requests at once at 82, more than its 3 slots}}
    %l1, %a = classical.submit %l0, @f() <{duration_cycles = 1 : i64, start_cycles = 0 : i64}> : () -> (!classical.link, !classical.future)
    %lb = arith.constant 0 : index
    %ub = arith.constant 1000 : index
    %step = arith.constant 1 : index
    %ln = scf.for %i = %lb to %ub step %step iter_args(%l = %l1) -> (!classical.link) {
      %l2, %h = classical.submit %l, @f() <{duration_cycles = 1 : i64, period_cycles = array<i64: 40>, start_cycles = 1 : i64}> : () -> (!classical.link, !classical.future)
      %l3, %g = classical.submit %l2, @f() <{duration_cycles = 1 : i64, period_cycles = array<i64: 40>, start_cycles = 2 : i64}> : () -> (!classical.link, !classical.future)
      scf.yield %l3 : !classical.link
    }
    return
  }
}

// -----

// S9 in a long loop: the second request of each iteration starts 2 cycles
// after the first is sent in iteration 0 and 1 cycle earlier each
// iteration, so from iteration 3 on before it is sent.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = [], latency_min_ns = 0.0,
      latency_nominal_ns = 1.0, latency_max_ns = 1.0, mode = "bounded",
      submit = "eager"}
  func.func @drifting_order() {
    %l0 = classical.get_link {device = 0 : i64} : !classical.link
    %lb = arith.constant 0 : index
    %ub = arith.constant 1000 : index
    %step = arith.constant 1 : index
    %ln = scf.for %i = %lb to %ub step %step iter_args(%l = %l0) -> (!classical.link) {
      %l1, %h = classical.submit %l, @f() <{duration_cycles = 2 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}> : () -> (!classical.link, !classical.future)
      // expected-error @+1 {{submission on link 0 starts at 301, before the one before it in program order ends at 302}}
      %l2, %g = classical.submit %l1, @f() <{duration_cycles = 2 : i64, period_cycles = array<i64: 99>, start_cycles = 4 : i64}> : () -> (!classical.link, !classical.future)
      scf.yield %l2 : !classical.link
    }
    return
  }
}

// -----

// S8 in the middle of a long loop: a short request in a branch after the
// loop, out of program order (which S11 reports too), is in flight from 20025
// to 20056, while only iterations 499 and 500 are; the loop's next request
// makes four.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
                   classical.links = {"0" = {slots = 3 : i64}}} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = [], latency_min_ns = 0.0,
      latency_nominal_ns = 50.0, latency_max_ns = 100.0, mode = "bounded",
      submit = "eager"}
  classical.callable @g {dispatch_key = 3792446982 : i64, device = 0 : i64,
      args = [], results = [], latency_min_ns = 0.0,
      latency_nominal_ns = 30.0, latency_max_ns = 30.0, mode = "bounded",
      submit = "eager"}
  func.func @interleaved(%c: i1) {
    %l0 = classical.get_link {device = 0 : i64} : !classical.link
    %lb = arith.constant 0 : index
    %ub = arith.constant 1000 : index
    %step = arith.constant 1 : index
    %ln = scf.for %i = %lb to %ub step %step iter_args(%l = %l0) -> (!classical.link) {
      // expected-error @+1 {{link 0 holds 4 requests at once at 20041, more than its 3 slots}}
      %l1, %h = classical.submit %l, @f() <{duration_cycles = 1 : i64, period_cycles = array<i64: 40>, start_cycles = 1 : i64}> : () -> (!classical.link, !classical.future)
      scf.yield %l1 : !classical.link
    }
    %lm = scf.if %c -> (!classical.link) {
      // expected-error @+1 {{submission on link 0 starts at 20025, before the one before it on its path ends at 39962}}
      %l2, %g = classical.submit %ln, @g() <{duration_cycles = 1 : i64, start_cycles = 20025 : i64}> : () -> (!classical.link, !classical.future)
      scf.yield %l2 : !classical.link
    } else {
      scf.yield %ln : !classical.link
    }
    return
  }
}

// -----

// S10: a call starts before the readout it sends ends, in a function with a
// branch (a function without one relies on S10 nowhere).
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = ["bits:1"], results = ["bits:1"], latency_min_ns = 0.0,
      latency_nominal_ns = 100.0, latency_max_ns = 100.0, mode = "bounded",
      submit = "eager"}
  func.func @early(%c: i1, %r0: !pulse.readout_line, %rt0: !pulse.tone, %ro: !pulse.waveform) {
    %r1, %rt1, %m = pulse.readout %r0, %ro, %rt0, iq <{duration_cycles = 100 : i64, start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %l = classical.get_link {device = 0 : i64} : !classical.link
    // expected-error @+1 {{the call of 'f' starts at 90, before the readout it sends ends at 100}}
    %l1, %h = classical.submit %l, @f(%m) <{duration_cycles = 1 : i64, start_cycles = 90 : i64}> : (!pulse.measurement) -> (!classical.link, !classical.future)
    scf.if %c {
    }
    return
  }
}

// -----

// S10: a call starts before the answer it sends is taken at 150 (it is due
// at 0 + 1 + 100), in a function with a branch.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = ["f64"], results = ["f64"], latency_min_ns = 0.0,
      latency_nominal_ns = 100.0, latency_max_ns = 100.0, mode = "bounded",
      submit = "eager"}
  func.func @chained(%c: i1, %x: f64) {
    %l = classical.get_link {device = 0 : i64} : !classical.link
    %l1, %h = classical.submit %l, @f(%x) <{duration_cycles = 1 : i64, start_cycles = 0 : i64}> {classical.budget_cycles = 100 : i64} : (f64) -> (!classical.link, !classical.future)
    %v = classical.wait %h, @f <{duration_cycles = 0 : i64, start_cycles = 150 : i64}> : f64
    // expected-error @+1 {{the call of 'f' starts at 120, before the answer it sends ends at 150}}
    %l2, %h2 = classical.submit %l1, @f(%v) <{duration_cycles = 1 : i64, start_cycles = 120 : i64}> {classical.budget_cycles = 100 : i64} : (f64) -> (!classical.link, !classical.future)
    scf.if %c {
    }
    return
  }
}

// -----

// S11: in a branch, a call starts before the one before it on its link ends.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = [], latency_min_ns = 0.0,
      latency_nominal_ns = 50.0, latency_max_ns = 100.0, mode = "bounded",
      submit = "eager"}
  func.func @reordered(%c: i1) {
    %l0 = classical.get_link {device = 0 : i64} : !classical.link
    %l1, %a = classical.submit %l0, @f() <{duration_cycles = 24 : i64, start_cycles = 20 : i64}> : () -> (!classical.link, !classical.future)
    %l3 = scf.if %c -> (!classical.link) {
      // expected-error @+1 {{submission on link 0 starts at 0, before the one before it on its path ends at 44}}
      %l2, %b = classical.submit %l1, @f() <{duration_cycles = 24 : i64, start_cycles = 0 : i64}> : () -> (!classical.link, !classical.future)
      scf.yield %l2 : !classical.link
    } else {
      scf.yield %l1 : !classical.link
    }
    return
  }
}

// -----

// S12: a drive in a branch on an answer starts before it is taken at 150 (it
// is due at 0 + 1 + 100).
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = ["f64"], latency_min_ns = 0.0,
      latency_nominal_ns = 100.0, latency_max_ns = 100.0, mode = "bounded",
      submit = "eager"}
  func.func @unanswered(%d0: !pulse.drive_line, %t0: !pulse.tone, %w: !pulse.waveform) {
    %l = classical.get_link {device = 0 : i64} : !classical.link
    %l1, %h = classical.submit %l, @f() <{duration_cycles = 1 : i64, start_cycles = 0 : i64}> {classical.budget_cycles = 100 : i64} : () -> (!classical.link, !classical.future)
    %v = classical.wait %h, @f <{duration_cycles = 0 : i64, start_cycles = 150 : i64}> : f64
    %half = arith.constant 0.5 : f64
    %c = arith.cmpf ogt, %v, %half : f64
    %d1, %t1 = scf.if %c -> (!pulse.drive_line, !pulse.tone) {
      // expected-error @+1 {{an operation in a branch on an answer starts at 120, before the answer is taken at 150}}
      %d2, %t2 = pulse.drive %d0, %w, %t0 <{duration_cycles = 16 : i64, start_cycles = 120 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %d2, %t2 : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %d0, %t0 : !pulse.drive_line, !pulse.tone
    }
    return
  }
}

// -----

// S12 in a long loop: each answer is taken at 100 + 10 k and the drive in the
// branch on it starts at 150 + 9 k, before it from iteration 51 on. The
// diagnostic names the last iteration.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = [], results = ["f64"], latency_min_ns = 0.0,
      latency_nominal_ns = 50.0, latency_max_ns = 50.0, mode = "bounded",
      submit = "eager"}
  func.func @drifting(%d0: !pulse.drive_line, %t0: !pulse.tone, %w: !pulse.waveform) {
    %l0 = classical.get_link {device = 0 : i64} : !classical.link
    %half = arith.constant 0.5 : f64
    %lb = arith.constant 0 : index
    %ub = arith.constant 64 : index
    %step = arith.constant 1 : index
    %dn, %tn, %ln = scf.for %i = %lb to %ub step %step
        iter_args(%d = %d0, %t = %t0, %l = %l0)
        -> (!pulse.drive_line, !pulse.tone, !classical.link) {
      %l1, %h = classical.submit %l, @f() <{duration_cycles = 1 : i64, period_cycles = array<i64: 10>, start_cycles = 0 : i64}> {classical.budget_cycles = 50 : i64} : () -> (!classical.link, !classical.future)
      %v = classical.wait %h, @f <{duration_cycles = 0 : i64, period_cycles = array<i64: 10>, start_cycles = 100 : i64}> : f64
      %c = arith.cmpf ogt, %v, %half : f64
      %d1, %t1 = scf.if %c -> (!pulse.drive_line, !pulse.tone) {
        // expected-error @+1 {{an operation in a branch on an answer starts at 717, before the answer is taken at 730}}
        %d2, %t2 = pulse.drive %d, %w, %t <{duration_cycles = 4 : i64, period_cycles = array<i64: 9>, start_cycles = 150 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %d2, %t2 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %d, %t : !pulse.drive_line, !pulse.tone
      }
      scf.yield %d1, %t1, %l1 : !pulse.drive_line, !pulse.tone, !classical.link
    }
    return
  }
}
