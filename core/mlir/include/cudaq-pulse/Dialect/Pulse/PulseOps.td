// -*- tablegen -*-
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_DIALECT_PULSE_OPS
#define CUDAQ_PULSE_DIALECT_PULSE_OPS

include "cudaq-pulse/Dialect/Pulse/PulseDialect.td"
include "cudaq-pulse/Dialect/Pulse/PulseAttrs.td"
include "cudaq-pulse/Dialect/Pulse/PulseTypes.td"
include "cudaq-pulse/Dialect/Pulse/PulseTiming.td"
include "cudaq-pulse/Dialect/Pulse/PulseInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/IR/OpBase.td"

class PulseOp<string mnemonic, list<Trait> traits = []> :
    Op<PulseDialect, mnemonic, traits>;

// Effects on lines and tones are on the values an op takes and returns
// (PulseResources.h).
def Pulse_LineResource : Resource<"::pulse::LineResource">;
def Pulse_ToneResource : Resource<"::pulse::ToneResource">;

//===----------------------------------------------------------------------===//
// Qudit allocation
//===----------------------------------------------------------------------===//

def QuditAllocOp : PulseOp<"qudit_alloc", [Pure]> {
  let summary = "A qudit of the quantum system, by its index";
  let description = [{
    Qudit `qudit` of the quantum system, by its index there. Lines and
    tones are obtained from it with `pulse.get_drive_line` and
    `pulse.get_readout_line`, which find the index here.

    ```mlir
    %q = pulse.qudit_alloc {qudit = 3 : i64} : !pulse.qudit
    ```
  }];
  let arguments = (ins ConfinedAttr<I64Attr, [IntNonNegative]>:$qudit);
  let results = (outs QuditType:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

//===----------------------------------------------------------------------===//
// Line operations
//===----------------------------------------------------------------------===//

def GetDriveLineOp : PulseOp<"get_drive_line", [Pure]> {
  let summary = "Get the drive line and tone for a qudit";
  let description = [{
    The drive line of a qudit and the line's own tone, at the qudit's
    frequency. The line starts at time 0 and is a linear value: each op
    that plays on it returns the updated line, which the next op on the
    line takes.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    ```

    A broadcast drive line reaches several qudits with one tone: the op
    names all of them, and a drive on the line drives every one. Its
    `frequency_hz` is the frequency of the line's tone. The verifier
    requires each qudit of a broadcast line to come from a
    `pulse.qudit_alloc`, named once, lowest index first.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %q0, %q1 {frequency_hz = 5.0e+09 : f64}
        : (!pulse.qudit, !pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    ```
  }];
  let arguments = (ins QuditType:$qudit, Variadic<QuditType>:$others);
  let results = (outs DriveLineType:$line, ToneType:$tone);
  let assemblyFormat = "$qudit (`,` $others^)? attr-dict `:` functional-type(operands, results)";
  // The builder of a line of one qudit, as before the line could name more.
  let builders = [
    OpBuilder<(ins "::mlir::Type":$line, "::mlir::Type":$tone,
                   "::mlir::Value":$qudit), [{
      $_state.addOperands(qudit);
      $_state.addTypes(line);
      $_state.addTypes(tone);
    }]>
  ];
  let hasVerifier = 1;
}

def GetReadoutLineOp : PulseOp<"get_readout_line", [Pure]> {
  let summary = "Get the readout line and tone for a qudit";
  let description = [{
    The readout line and readout tone of a qudit. As with
    `pulse.get_drive_line`, the line starts at time 0 and is a linear
    value: each op that uses it returns the updated line, which the next
    op on the line consumes.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %r0, %u0 = pulse.get_readout_line %q0
        : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    ```
  }];
  let arguments = (ins QuditType:$qudit);
  let results = (outs ReadoutLineType:$line, ToneType:$tone);
  let assemblyFormat = "$qudit attr-dict `:` functional-type(operands, results)";
}

def GetCouplingLineOp : PulseOp<"get_coupling_line", [Pure]> {
  let summary = "Get the coupling line of a qudit or of several qudits";
  let description = [{
    The coupling line that reaches the control of `qudits`: of one qudit,
    its own tuning; of two, the control of their coupling; of more, a
    control they share. The line is named by the set of its qudits, which
    must be distinct. It has no tone: `pulse.drive_baseband` plays a real
    waveform on it. As with the other lines, it starts at time 0 and is
    a linear value.

    A module that holds one says so with the unit attribute
    `pulse.coupling_lines`: the passes ask that of the module once and
    look for the ops of a coupling line only then. The verifier refuses
    the op in a module without it, with no qudit, or with a qudit named
    twice.

    ```mlir
    module attributes {pulse.coupling_lines} {
      func.func @lines() {
        %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
        %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
        %c = pulse.get_coupling_line %q0 : (!pulse.qudit) -> !pulse.coupling_line
        %p = pulse.get_coupling_line %q0, %q1
            : (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line
        return
      }
    }
    ```
  }];
  let arguments = (ins Variadic<QuditType>:$qudits);
  let results = (outs CouplingLineType:$line);
  let assemblyFormat = "$qudits attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def GetMoveLineOp : PulseOp<"get_move_line", [Pure]> {
  let summary = "Get a move line of the control system";
  let description = [{
    Move line `line` of the control system: its index among the move lines
    of the controllers, in their order. It starts at time 0 and, as any
    line, is a linear value: each op that uses it returns the updated line.
    It belongs to no qudit: it carries the qudits each `pulse.move` names.
    Its module has the unit attribute `pulse.moves`; the verifier refuses
    the op in a module without it.

    ```mlir
    module attributes {pulse.moves} {
      func.func @mover() {
        %mover = pulse.get_move_line {line = 0 : i64} : !pulse.move_line
        return
      }
    }
    ```
  }];
  let arguments = (ins ConfinedAttr<I64Attr, [IntNonNegative]>:$line);
  let results = (outs MoveLineType:$result);
  let assemblyFormat = "attr-dict `:` qualified(type($result))";
  // The module says it takes a move line (pulse.moves): what reads a
  // program asks the module that, not its ops.
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Tone operations
//===----------------------------------------------------------------------===//

def ToneOp : PulseOp<"tone"> {
  let summary = "Create a pulse tone with explicit frequency and phase";
  let description = [{
    A tone with an explicit carrier frequency (Hz) and phase (radians),
    rather than the native tone of a line. Tones are linear values:
    `pulse.drive`, `pulse.readout` and the phase and frequency ops return
    the updated tone.

    Each `pulse.tone` is a tone state of its own, even with the same
    frequency and phase as another: it allocates its result, so it is not
    merged with another one or moved out of a loop, and is removed only
    when unused.

    A tone of a transition of a qudit with a carrier per transition carries
    `pulse.transition = array<i64: lower, upper>`: its frequency is an
    offset from that transition's carrier, and it drives that transition
    alone.

    ```mlir
    %f = arith.constant 4.8e+09 : f64
    %phase = arith.constant 0.0 : f64
    %tone = pulse.tone %f, %phase : f64, f64 -> !pulse.tone
    ```
  }];
  let arguments = (ins
    AnyFloat:$frequency_hz,
    AnyFloat:$phase_rad
  );
  let results = (outs Res<ToneType, "", [MemAlloc<Pulse_ToneResource>]>:$tone);
  let assemblyFormat = "$frequency_hz `,` $phase_rad attr-dict `:` qualified(type($frequency_hz)) `,` qualified(type($phase_rad)) `->` qualified(type($tone))";
}

//===----------------------------------------------------------------------===//
// Waveform construction
//===----------------------------------------------------------------------===//

def SquarePulseOp : PulseOp<"square", [Pure]> {
  let summary = "Create a constant-amplitude (square) pulse";
  let description = [{
    A constant envelope `amp_real + i amp_imag` over `duration` clock
    cycles. A constant `duration` must be positive (`pulse-verify` checks
    it); one that is a function argument is checked once it is specialized.

    ```mlir
    %n = arith.constant 40 : i64
    %re = arith.constant 0.5 : f64
    %im = arith.constant 0.0 : f64
    %w = pulse.square %n, %re, %im : i64, f64, f64 -> !pulse.waveform
    ```
  }];
  let arguments = (ins
    I64:$duration,
    AnyFloat:$amp_real,
    AnyFloat:$amp_imag
  );
  let results = (outs WaveformType:$pulse);
  let assemblyFormat = "$duration `,` $amp_real `,` $amp_imag attr-dict `:` type($duration) `,` type($amp_real) `,` type($amp_imag) `->` type($pulse)";
}

def GaussianPulseOp : PulseOp<"gaussian", [Pure]> {
  let summary = "Create a Gaussian pulse";
  let description = [{
    A Gaussian envelope over `duration` clock cycles, centered in the
    pulse, with peak `amplitude` and standard deviation `sigma` in clock
    cycles. Constant `duration` and `sigma` must be positive (`pulse-verify`
    checks them).

    ```mlir
    %n = arith.constant 40 : i64
    %a = arith.constant 0.3 : f64
    %sigma = arith.constant 10.0 : f64
    %w = pulse.gaussian %n, %a, %sigma : i64, f64, f64 -> !pulse.waveform
    ```
  }];
  let arguments = (ins
    I64:$duration,
    AnyFloat:$amplitude,
    AnyFloat:$sigma
  );
  let results = (outs WaveformType:$pulse);
  let assemblyFormat = "$duration `,` $amplitude `,` $sigma attr-dict `:` type($duration) `,` type($amplitude) `,` type($sigma) `->` type($pulse)";
}

def GaussianSquarePulseOp : PulseOp<"gaussian_square", [Pure]> {
  let summary = "Create a flat-topped Gaussian pulse";
  let description = [{
    A Gaussian rising edge, a flat top at the given amplitude, and a
    Gaussian falling edge. `risefall` is the duration of each edge in clock
    cycles. `pulse-verify` checks that constant `duration`, `sigma` and
    `risefall` are positive and that `risefall` is at most half the
    duration.

    ```mlir
    %n = arith.constant 200 : i64
    %a = arith.constant 0.2 : f64
    %sigma = arith.constant 8.0 : f64
    %edge = arith.constant 32 : i64
    %w = pulse.gaussian_square %n, %a, %sigma, %edge
        : i64, f64, f64, i64 -> !pulse.waveform
    ```
  }];
  let arguments = (ins
    I64:$duration,
    AnyFloat:$amplitude,
    AnyFloat:$sigma,
    I64:$risefall
  );
  let results = (outs WaveformType:$pulse);
  let assemblyFormat = "$duration `,` $amplitude `,` $sigma `,` $risefall attr-dict `:` type($duration) `,` type($amplitude) `,` type($sigma) `,` type($risefall) `->` type($pulse)";
}

def DRAGPulseOp : PulseOp<"drag", [Pure]> {
  let summary = "Create a DRAG pulse for reducing leakage";
  let description = [{
    A DRAG envelope, `G + i beta dG/dt` for the Gaussian `G` of
    `pulse.gaussian`: the imaginary part is
    `-beta (t - duration / 2) / sigma^2` times `G`. `sigma` and `beta` are
    in clock cycles. Leakage of a transmon is smallest near
    `beta = -1 / alpha`, for the anharmonicity `alpha` in radians per
    clock cycle.

    ```mlir
    %n = arith.constant 40 : i64
    %a = arith.constant 0.3 : f64
    %sigma = arith.constant 10.0 : f64
    %beta = arith.constant 0.5 : f64
    %w = pulse.drag %n, %a, %sigma, %beta : i64, f64, f64, f64 -> !pulse.waveform
    ```
  }];
  let arguments = (ins
    I64:$duration,
    AnyFloat:$amplitude,
    AnyFloat:$sigma,
    AnyFloat:$beta
  );
  let results = (outs WaveformType:$pulse);
  let assemblyFormat = "$duration `,` $amplitude `,` $sigma `,` $beta attr-dict `:` type($duration) `,` type($amplitude) `,` type($sigma) `,` type($beta) `->` type($pulse)";
}

def CosinePulseOp : PulseOp<"cosine", [Pure]> {
  let summary = "Create a raised-cosine envelope pulse";
  let description = [{
    A raised-cosine envelope `amplitude (1 - cos(2 pi t / duration)) / 2`
    over `duration` clock cycles, zero at both ends.

    ```mlir
    %n = arith.constant 48 : i64
    %a = arith.constant 0.4 : f64
    %w = pulse.cosine %n, %a : i64, f64 -> !pulse.waveform
    ```
  }];
  let arguments = (ins
    I64:$duration,
    AnyFloat:$amplitude
  );
  let results = (outs WaveformType:$pulse);
  let assemblyFormat = "$duration `,` $amplitude attr-dict `:` type($duration) `,` type($amplitude) `->` type($pulse)";
}

def TanhRampOp : PulseOp<"tanh_ramp", [Pure]> {
  let summary = "Create a hyperbolic-tangent ramp pulse";
  let description = [{
    Smooth ramp from 0 to `amplitude` using tanh shaping. `sigma` controls
    the steepness of the ramp.

    ```mlir
    %n = arith.constant 64 : i64
    %a = arith.constant 0.25 : f64
    %sigma = arith.constant 6.0 : f64
    %w = pulse.tanh_ramp %n, %a, %sigma : i64, f64, f64 -> !pulse.waveform
    ```
  }];
  let arguments = (ins
    I64:$duration,
    AnyFloat:$amplitude,
    AnyFloat:$sigma
  );
  let results = (outs WaveformType:$pulse);
  let assemblyFormat = "$duration `,` $amplitude `,` $sigma attr-dict `:` type($duration) `,` type($amplitude) `,` type($sigma) `->` type($pulse)";
}

def CustomOp : PulseOp<"custom", [Pure]> {
  let summary = "Create a custom waveform via callback function";
  let description = [{
    A waveform whose envelope is the function `callee`, for compiler
    experiments. Execution needs samples, so the GPU lowering rejects it
    until a pass specializes it to `pulse.custom_samples`.

    ```mlir
    func.func private @envelope(f64) -> f64
    %n = arith.constant 40 : i64
    %w = pulse.custom @envelope, %n : i64 -> !pulse.waveform
    ```
  }];
  let arguments = (ins
    FlatSymbolRefAttr:$callee,
    I64:$duration
  );
  let results = (outs WaveformType:$pulse);
  let assemblyFormat = "$callee `,` $duration attr-dict `:` type($duration) `->` type($pulse)";
}

def CustomSamplesOp : PulseOp<"custom_samples", [Pure]> {
  let summary = "Create a waveform from raw sample data";
  let description = [{
    A waveform from explicit real samples, each held constant until the
    next. Without `rate` there is one sample per clock cycle, so the
    duration is the number of samples; with `rate = array<i64: n, d>` there
    are `n` samples every `d` cycles (the rate of the line's controller the
    samples were made for), and the samples must last a whole number of
    cycles. The verifier refuses an empty array, a `rate` that is not two
    positive integers, and samples that do not last a whole number of
    cycles.

    ```mlir
    %ramp = pulse.custom_samples [0.0, 0.25, 0.5, 0.75] : !pulse.waveform
    // Two samples every cycle: the same four samples last 2 cycles.
    %fast = pulse.custom_samples [0.0, 0.25, 0.5, 0.75] {rate = array<i64: 2, 1>}
        : !pulse.waveform
    ```
  }];
  let arguments = (ins
    F64ArrayAttr:$samples,
    OptionalAttr<DenseI64ArrayAttr>:$rate
  );
  let results = (outs WaveformType:$pulse);
  let assemblyFormat = "$samples attr-dict `:` type($pulse)";
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    /// The duration in clock cycles: the samples at their rate.
    int64_t getDurationCycles();
  }];
}

//===----------------------------------------------------------------------===//
// Pulse application operations
//===----------------------------------------------------------------------===//

def DriveOp : PulseOp<"drive", []> {
  let summary = "Apply a waveform to a drive line at a tone";
  let description = [{
    Applies a waveform to a drive line at the specified tone's frequency and
    phase. Advances line time by pulse duration. Returns the updated drive
    line and tone. The pulse plays at the tone state the changes before it
    on that tone left: a change takes effect at the next pulse.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 40 : i64
    %a = arith.constant 0.3 : f64
    %sigma = arith.constant 10.0 : f64
    %w = pulse.gaussian %n, %a, %sigma : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d0, %w, %t0
        : !pulse.drive_line, !pulse.waveform, !pulse.tone
        -> !pulse.drive_line, !pulse.tone
    ```

    Scheduled, the drive holds its start and length in its properties:
    `pulse.drive %d0, %w, %t0 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>`.

    On a coupling line (`!pulse.coupling_line`, in a module that holds
    one) the op plays the waveform at the line's own tone: the `pulse.tone`
    marked `pulse.coupling_tone` for the line's two qudits, at the frequency
    the coupling's operator turns at (a pump). `pulse-verify` checks that the
    tone is that one and that the updated line is a coupling line.
  }];
  let arguments = !con((ins
    DrivenLineType:$line,
    WaveformType:$pulse,
    ToneType:$tone
  ),
                       PulseTimingArgs);
  let results = (outs DrivenLineType:$updated_line, ToneType:$updated_tone);
  let assemblyFormat = [{
    $line `,` $pulse `,` $tone `` custom<Timing>("getOperationName()", $start_cycles, $duration_cycles, $period_cycles) attr-dict `:` qualified(type($line))
    `,` qualified(type($pulse)) `,` qualified(type($tone))
    `->` qualified(type($updated_line)) `,` qualified(type($updated_tone))
  }];
}

def DriveBasebandOp : PulseOp<"drive_baseband", []> {
  let summary = "Apply a waveform to a coupling line, at baseband";
  let description = [{
    Applies a waveform to a coupling line. The line plays the waveform
    itself: the op takes no tone, and the waveform must be real
    (`pulse-verify` checks it). Advances line time by pulse duration and
    returns the updated line. The verifier refuses the op in a module
    without the unit attribute `pulse.coupling_lines`.

    ```mlir
    module attributes {pulse.coupling_lines} {
      func.func @flux() {
        %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
        %c0 = pulse.get_coupling_line %q0 : (!pulse.qudit) -> !pulse.coupling_line
        %n = arith.constant 40 : i64
        %a = arith.constant 0.1 : f64
        %z = arith.constant 0.0 : f64
        %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
        %c1 = pulse.drive_baseband %c0, %w
            : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
        return
      }
    }
    ```
  }];
  let arguments = !con((ins
    CouplingLineType:$line,
    WaveformType:$pulse
  ),
                       PulseTimingArgs);
  let results = (outs CouplingLineType:$updated_line);
  let assemblyFormat = [{
    $line `,` $pulse `` custom<Timing>("getOperationName()", $start_cycles, $duration_cycles, $period_cycles) attr-dict `:` qualified(type($line))
    `,` qualified(type($pulse))
    `->` qualified(type($updated_line))
  }];
  let hasVerifier = 1;
}

// pulse.readout makes a measurement (MeasurementProducer) through a model
// the dialect attaches as it registers the op (attachReadoutMeasurement in
// PulseOps.cpp), not through its trait list: every query of its traits stays
// as short as it was before the interface existed.
def ReadoutOp : PulseOp<"readout", []> {
  let summary = "Apply a readout pulse and produce a measurement result";
  let description = [{
    Plays `pulse` on a readout line at `tone` and measures the qudit,
    returning the updated line and tone and a `!pulse.measurement`. The
    measurement completes at the end of the pulse: `pulse.is_set` and
    `pulse.outcome` read it, and `pulse-verify` checks that ops
    conditioned on it start after it completes. `mode` names what the
    acquisition gives: `iq` (demodulated and discriminated into a level, what
    the frontend emits), `discriminated`, `trace` or `counts`. Only `iq` is
    simulated and exported so far; the others are refused there.

    Readouts are numbered in walk order, the kernel's order: a module built
    from a kernel in which a pass can copy a readout (one in a loop, or one
    after an if or a select) gives each readout its number,
    `pulse.readout_number`, before any pass runs (in another module,
    scheduling numbers a function's readouts before it first copies one);
    without it, a readout's number is its place among the readouts. A copy
    keeps the number: an op that reads a measurement run in both arms of an
    if on it, or a readout of a loop that scheduling peels or unrolls, which
    also gets `pulse.readout_iteration`: three integers (depth, scale,
    offset) per loop of the kernel around it, outermost first; its iteration
    of that loop is scale * k + offset, k the iteration of its enclosing
    `scf.for` at depth `depth`, or `offset` where `depth` is -1.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %r0, %u0 = pulse.get_readout_line %q0
        : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %n = arith.constant 400 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %u1, %m = pulse.readout %r0, %w, %u0, iq
        : !pulse.readout_line, !pulse.waveform, !pulse.tone
        -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    ```
  }];
  let arguments = !con((ins
    ReadoutLineType:$line,
    WaveformType:$pulse,
    ToneType:$tone,
    EnumProp<ReadoutMode>:$mode
  ),
                       PulseTimingArgs);
  let results = (outs
    ReadoutLineType:$updated_line,
    ToneType:$updated_tone,
    MeasurementType:$result
  );
  let assemblyFormat = [{
    $line `,` $pulse `,` $tone `,` $mode `` custom<Timing>("getOperationName()", $start_cycles, $duration_cycles, $period_cycles) attr-dict `:` qualified(type($line))
    `,` qualified(type($pulse)) `,` qualified(type($tone))
    `->` qualified(type($updated_line)) `,` qualified(type($updated_tone))
    `,` qualified(type($result))
  }];
}

def ProbeOp : PulseOp<"probe", []> {
  let summary = "Play a probe pulse on a readout line, for acquisitions";
  let description = [{
    Plays `pulse` on a readout line at `tone`, as `pulse.readout` plays its
    pulse, and measures nothing itself: it returns the updated line and
    tone and a `!pulse.probe`, to which `pulse.acquire` anchors its
    acquisition windows. It is a timed op of the readout line; the windows
    are not, so they may overlap one another, the probe, and what the line
    plays next. The acquisitions demodulate at the probe's tone.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %r0, %u0 = pulse.get_readout_line %q0
        : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %n = arith.constant 400 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %u1, %p = pulse.probe %r0, %w, %u0
        : !pulse.readout_line, !pulse.waveform, !pulse.tone
        -> !pulse.readout_line, !pulse.tone, !pulse.probe
    ```
  }];
  let arguments = !con((ins
    ReadoutLineType:$line,
    WaveformType:$pulse,
    ToneType:$tone
  ),
                       PulseTimingArgs);
  let results = (outs
    ReadoutLineType:$updated_line,
    ToneType:$updated_tone,
    ProbeType:$probe
  );
  let assemblyFormat = [{
    $line `,` $pulse `,` $tone `` custom<Timing>("getOperationName()", $start_cycles, $duration_cycles, $period_cycles) attr-dict `:` qualified(type($line))
    `,` qualified(type($pulse)) `,` qualified(type($tone))
    `->` qualified(type($updated_line)) `,` qualified(type($updated_tone))
    `,` qualified(type($probe))
  }];
}

def AcquireOp : PulseOp<"acquire", [
    DeclareOpInterfaceMethods<MeasurementProducer>]> {
  let summary = "Acquire a window of a probe's signal and discriminate it";
  let description = [{
    Integrates the signal the readout line of `probe` receives over a
    window that starts `offset` cycles after the probe starts (negative:
    before it) and lasts as long as `weights`, weighted by the complex
    conjugate of `weights` and demodulated at the probe's tone, and gives
    the level a linear discriminator assigns to the integral `I + i Q`:
    `levels` holds three numbers `(a_j, b_j, c_j)` per level `j`, and the
    level is the `j` with the largest `a_j I + b_j Q + c_j` (the first, of
    equals). A threshold `t` on `I` is the two levels `(0, 0, t)` and
    `(1, 0, 0)`.

    The window belongs to no line: it may overlap other windows of the
    probe, the probe, and what the readout line plays next. The
    measurement completes at the window's end, and on a controller with a
    feedback latency that many cycles later; a shot ends after its last
    window, and the controller's stop dead time after it. The window must
    start at or after the program's first cycle. A probe and the
    acquisitions anchored to it are in one function.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %r0, %u0 = pulse.get_readout_line %q0
        : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %n = arith.constant 400 : i64
    %a = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %w = pulse.square %n, %a, %zero : i64, f64, f64 -> !pulse.waveform
    %r1, %u1, %p = pulse.probe %r0, %w, %u0
        : !pulse.readout_line, !pulse.waveform, !pulse.tone
        -> !pulse.readout_line, !pulse.tone, !pulse.probe
    %off = arith.constant 64 : i64
    %k = arith.constant 320 : i64
    %weights = pulse.square %k, %one, %zero : i64, f64, f64 -> !pulse.waveform
    %t = arith.constant 0.002 : f64
    %m = pulse.acquire %p, %off, %weights,
        levels(%zero, %zero, %t, %one, %zero, %zero) : i64 -> !pulse.measurement
    ```
  }];
  let arguments = (ins
    ProbeType:$probe,
    I64:$offset,
    WaveformType:$weights,
    Variadic<F64>:$levels
  );
  let results = (outs MeasurementType:$result);
  let assemblyFormat = [{
    $probe `,` $offset `,` $weights `,` `levels` `(` $levels `)` attr-dict `:`
    type($offset) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Measurement results
//===----------------------------------------------------------------------===//

def OutcomeOp : PulseOp<"outcome", [Pure]> {
  let summary = "Level observed by a readout";
  let description = [{
    The level `k` in `[0, d)` that the `pulse.readout` producing
    `measurement` observed on its `d`-level qudit. `pulse-verify` checks that
    the measurement comes from a `pulse.readout`. Compare it with
    `arith.cmpi` to branch on a particular level of a qudit:

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %r0, %u0 = pulse.get_readout_line %q0
        : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %n = arith.constant 400 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %u1, %m = pulse.readout %r0, %w, %u0, iq
        : !pulse.readout_line, !pulse.waveform, !pulse.tone
        -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %k = pulse.outcome %m : !pulse.measurement -> i64
    %c2 = arith.constant 2 : i64
    %is2 = arith.cmpi eq, %k, %c2 : i64
    ```

    `scf.if %is2` then branches on level 2, as `pulse.is_set` shows for a
    nonzero level.
  }];
  let arguments = (ins MeasurementType:$measurement);
  let results = (outs I64:$level);
  let assemblyFormat = [{
    $measurement attr-dict `:` qualified(type($measurement)) `->` type($level)
  }];
}

def IsSetOp : PulseOp<"is_set", [Pure]> {
  let summary = "Whether a readout observed a nonzero level";
  let description = [{
    `true` when the `pulse.readout` producing `measurement` observed any
    level other than 0: the truth value a kernel tests with `if result:`.
    Measurement-conditioned feedback is an `scf.if` on this condition, with
    the lines and tones either branch advances passed through `scf.yield`:

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r0, %u0 = pulse.get_readout_line %q0
        : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %n = arith.constant 40 : i64
    %a = arith.constant 0.5 : f64
    %z = arith.constant 0.0 : f64
    %x = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %u1, %m = pulse.readout %r0, %x, %u0, iq
        : !pulse.readout_line, !pulse.waveform, !pulse.tone
        -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %bit = pulse.is_set %m : !pulse.measurement -> i1
    %d1, %t1 = scf.if %bit -> (!pulse.drive_line, !pulse.tone) {
      %d, %t = pulse.drive %d0, %x, %t0
          : !pulse.drive_line, !pulse.waveform, !pulse.tone
          -> !pulse.drive_line, !pulse.tone
      scf.yield %d, %t : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %d0, %t0 : !pulse.drive_line, !pulse.tone
    }
    ```

    Its canonicalization writes `arith.cmpi ne` of a `pulse.outcome` and 0
    as `pulse.is_set`.
  }];
  let arguments = (ins MeasurementType:$measurement);
  let results = (outs I1:$condition);
  let assemblyFormat = [{
    $measurement attr-dict `:` qualified(type($measurement)) `->` type($condition)
  }];
  let hasCanonicalizer = 1;
}

//===----------------------------------------------------------------------===//
// Timing operations
//===----------------------------------------------------------------------===//

def WaitOp : PulseOp<"wait", [AllTypesMatch<["line", "updated_line"]>]> {
  let summary = "Idle a line for a specified duration";
  let description = [{
    Idles a drive, readout or coupling line for `duration` and returns the
    updated line, of the same kind. The scheduler reads the length from a
    `pulse.duration_from_int` of a constant. A wait changes no tone's phase
    (an OpenPulse delay, unlike it, advances the phase); the carrier runs
    on, so a detuned tone's phase, seen from its qudit, advances with the
    elapsed time as it does during pulses.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %c = arith.constant 20 : i64
    %idle = pulse.duration_from_int %c : (i64) -> !pulse.duration
    %d1 = pulse.wait %d0, %idle : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    ```

    A wait marked `pulse.variable_wait` takes its length from a value computed
    from the function's float arguments, so it is known only when they are
    bound. It carries `pulse.min_cycles` and, optionally, `pulse.max_cycles`: the
    bounds of its length in clock cycles. Without bound arguments, the module
    is scheduled with the wait at `pulse.min_cycles`; binding them folds the
    length to a constant within the bounds, and scheduling again gives the
    exact schedule. The verifier refuses the bounds on a wait not so marked,
    a variable wait without `pulse.min_cycles`, a negative minimum, and a
    maximum below the minimum.
  }];
  let arguments = !con((ins
    AnyLineType:$line,
    DurationType:$duration
  ),
                       PulseTimingArgs);
  let results = (outs AnyLineType:$updated_line);
  let assemblyFormat = "$line `,` $duration `` custom<Timing>(\"getOperationName()\", $start_cycles, $duration_cycles, $period_cycles) attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
  let hasFolder = 1;
  let hasCanonicalizer = 1;
}

def MoveOp : PulseOp<"move", []> {
  let summary = "Carry qudits from their sites to others on a move line";
  let description = [{
    Carries `qudits` from `from_sites` to `to_sites`, one site of each per
    qudit in their order, as one operation of `duration` on the move line,
    which it holds for the whole duration as a wait does. A site is an index
    of the quantum system's sites. The frontend states where each qudit is
    when the move starts, from the moves before it in program order;
    `from_sites` holds -1 for a qudit whose site there depends on the
    outcomes of measurements the program branched on. A move changes no
    tone, and takes no lane of a line that plays pulses. After scheduling,
    the compiler checks that nothing reaches a qudit while it is carried
    (the module attribute `pulse.moves` marks a module that has moves).

    The verifier requires at least one qudit, one `from_sites` and one
    `to_sites` entry per qudit, each qudit carried once and each to-site
    reached by one qudit; a from-site is a site's index or -1, a to-site a
    site's index.

    ```mlir
    module attributes {pulse.moves} {
      func.func @carry() {
        %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
        %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
        %mover0 = pulse.get_move_line {line = 0 : i64} : !pulse.move_line
        %c = arith.constant 1000 : i64
        %d = pulse.duration_from_int %c : (i64) -> !pulse.duration
        %mover1 = pulse.move %mover0, %d, %q0, %q1
            {from_sites = array<i64: 0, 1>, to_sites = array<i64: 16, 17>}
            : (!pulse.move_line, !pulse.duration, !pulse.qudit, !pulse.qudit)
            -> !pulse.move_line
        return
      }
    }
    ```
  }];
  let arguments = !con((ins
    MoveLineType:$line,
    DurationType:$duration,
    Variadic<QuditType>:$qudits,
    DenseI64ArrayAttr:$from_sites,
    DenseI64ArrayAttr:$to_sites
  ),
                       PulseTimingArgs);
  let results = (outs MoveLineType:$updated_line);
  let assemblyFormat = "$line `,` $duration (`,` $qudits^)? `` custom<Timing>(\"getOperationName()\", $start_cycles, $duration_cycles, $period_cycles) attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def SyncOp : PulseOp<"sync", []> {
  let summary = "Synchronize lines to the same time";
  let description = [{
    Aligns the time of one or more lines: every returned line is at
    max(T1, ..., Tk), the latest of their times, and is of the kind of the
    line it returns. A sync of one line does nothing: the compiler erases
    each one in MLIR it reads from text before any pass, schedule or walk
    sees it, as the kernel front end emits none, and
    pulse-simplify-control-flow removes one too. Tones pass through
    unchanged: a
    change of a tone made before a sync applies to the next pulse on the
    tone after it. The verifier requires at least one line and one result
    of the same type per line.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r0, %u0 = pulse.get_readout_line %q0
        : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %d1, %r1 = pulse.sync %d0, %r0
        : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
    ```
  }];
  let arguments = (ins Variadic<AnyLineType>:$lines);
  let results = (outs Variadic<AnyLineType>:$synced_lines);
  let assemblyFormat = "$lines attr-dict `:` qualified(type($lines)) `->` qualified(type($synced_lines))";
  let hasVerifier = 1;
  let hasFolder = 1;
}

def GetCurrentTimeOp : PulseOp<"get_current_time", [Pure]> {
  let summary = "Get the current time of a line as a timepoint";
  let description = [{
    The time a line has reached, as a `!pulse.timepoint`. The line is not
    consumed: a line may be read any number of times, and then played on,
    and a read inside a loop of a line the loop does not carry reads the
    same time every iteration.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %start = pulse.get_current_time %d0 : !pulse.drive_line -> !pulse.timepoint
    %c = arith.constant 20 : i64
    %idle = pulse.duration_from_int %c : (i64) -> !pulse.duration
    %d1 = pulse.wait %d0, %idle : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %end = pulse.get_current_time %d1 : !pulse.drive_line -> !pulse.timepoint
    %span = pulse.timepoint_subtract %end, %start
        : (!pulse.timepoint, !pulse.timepoint) -> !pulse.duration
    %cycles = pulse.duration_to_int %span : (!pulse.duration) -> i64
    %at = pulse.timepoint_to_int %end : !pulse.timepoint -> i64
    ```
  }];
  let arguments = (ins AnyLineType:$line);
  let results = (outs TimepointType:$time);
  let assemblyFormat = "$line attr-dict `:` qualified(type($line)) `->` qualified(type($time))";
}

def TimepointToIntOp : PulseOp<"timepoint_to_int", [Pure]> {
  let summary = "Convert a timepoint to integer cycles";
  let description = [{
    A timepoint as a number of clock cycles from the start of the
    program. The example of `pulse.get_current_time` uses it.
  }];
  let arguments = (ins TimepointType:$time);
  let results = (outs I64:$time_in_cycles);
  let assemblyFormat = "$time attr-dict `:` qualified(type($time)) `->` qualified(type($time_in_cycles))";
}

def TimepointSubtractOp : PulseOp<"timepoint_subtract", [Pure]> {
  let summary = "Compute the duration between two timepoints";
  let description = [{
    The duration `lhs - rhs` between two timepoints. The example of
    `pulse.get_current_time` uses it.
  }];
  let arguments = (ins TimepointType:$lhs, TimepointType:$rhs);
  let results = (outs DurationType:$duration);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
}

def DurationFromIntOp : PulseOp<"duration_from_int", [Pure]> {
  let summary = "Convert an integer to a duration";
  let description = [{
    A `!pulse.duration` of `cycles` clock cycles, as `pulse.wait` takes.

    ```mlir
    %c = arith.constant 20 : i64
    %idle = pulse.duration_from_int %c : (i64) -> !pulse.duration
    ```
  }];
  let arguments = (ins I64:$cycles);
  let results = (outs DurationType:$duration);
  let assemblyFormat = "$cycles attr-dict `:` functional-type(operands, results)";
}

def DurationToIntOp : PulseOp<"duration_to_int", [Pure]> {
  let summary = "Convert a duration to an integer";
  let description = [{
    The number of clock cycles of a duration. The example of
    `pulse.get_current_time` uses it.
  }];
  let arguments = (ins DurationType:$duration);
  let results = (outs I64:$cycles);
  let assemblyFormat = "$duration attr-dict `:` functional-type(operands, results)";
}

//===----------------------------------------------------------------------===//
// Tone modulation operations (zero-duration, instantaneous)
//===----------------------------------------------------------------------===//

def ShiftFrequencyOp : PulseOp<"shift_frequency", []> {
  let summary = "Apply a relative frequency shift to a tone";
  let description = [{
    Adds `frequency_hz` to the tone's carrier frequency. The tone's phase
    stays continuous, and gains phase at the new frequency from where the
    program makes the change, after the waits before it on the tone's line:
    shifted by `+d` before a wait of `T` and by `-d` after it, the tone's
    phase is `2 pi d T` further on. It takes no time.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %df = arith.constant -2.0e+08 : f64
    %t1 = pulse.shift_frequency %t0, %df : !pulse.tone, f64 -> !pulse.tone
    ```
  }];
  let arguments = !con((ins ToneType:$tone, F64:$frequency_hz),
                       PulseTimingArgs);
  let results = (outs ToneType:$updated_tone);
  let assemblyFormat = "$tone `,` $frequency_hz `` custom<Timing>(\"getOperationName()\", $start_cycles, $duration_cycles, $period_cycles) attr-dict `:` qualified(type($tone)) `,` type($frequency_hz) `->` qualified(type($updated_tone))";
  let hasFolder = 1;
  let hasCanonicalizer = 1;
}

def ShiftPhaseOp : PulseOp<"shift_phase", []> {
  let summary = "Apply a relative phase shift to a tone (virtual Z gate)";
  let description = [{
    Advances the tone's phase by `phase_rad`: a virtual Z rotation, in the
    convention of McKay et al., PRA 96, 022330 (2017). A pulse played after
    it turns about an axis rotated by `-phase_rad`. It takes no time and
    takes effect at the next pulse on the tone, and `pulse-fold-phases`
    folds it into the next drive.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %half_pi = arith.constant 1.5707963267948966 : f64
    %t1 = pulse.shift_phase %t0, %half_pi : !pulse.tone, f64 -> !pulse.tone
    ```
  }];
  let arguments = !con((ins ToneType:$tone, F64:$phase_rad),
                       PulseTimingArgs);
  let results = (outs ToneType:$updated_tone);
  let assemblyFormat = "$tone `,` $phase_rad `` custom<Timing>(\"getOperationName()\", $start_cycles, $duration_cycles, $period_cycles) attr-dict `:` qualified(type($tone)) `,` type($phase_rad) `->` qualified(type($updated_tone))";
  let hasFolder = 1;
  let hasCanonicalizer = 1;
}

def SetPhaseOp : PulseOp<"set_phase", []> {
  let summary = "Set absolute phase of a tone";
  let description = [{
    Sets the tone's phase to `phase_rad`, with the sign of
    `pulse.shift_phase`. It takes no time and takes effect at the next
    pulse on the tone.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %zero = arith.constant 0.0 : f64
    %t1 = pulse.set_phase %t0, %zero : !pulse.tone, f64 -> !pulse.tone
    ```
  }];
  let arguments = !con((ins ToneType:$tone, F64:$phase_rad),
                       PulseTimingArgs);
  let results = (outs ToneType:$updated_tone);
  let assemblyFormat = "$tone `,` $phase_rad `` custom<Timing>(\"getOperationName()\", $start_cycles, $duration_cycles, $period_cycles) attr-dict `:` qualified(type($tone)) `,` type($phase_rad) `->` qualified(type($updated_tone))";
  let hasFolder = 1;
  let hasCanonicalizer = 1;
}

def SetFrequencyOp : PulseOp<"set_frequency", []> {
  let summary = "Set absolute frequency of a tone";
  let description = [{
    Sets the tone's carrier frequency to `frequency_hz`. The tone's phase
    stays continuous, and gains phase at the new frequency from where the
    program makes the change, after the waits before it on the tone's line.
    It takes no time.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %f12 = arith.constant 4.8e+09 : f64
    %t1 = pulse.set_frequency %t0, %f12 : !pulse.tone, f64 -> !pulse.tone
    ```
  }];
  let arguments = !con((ins ToneType:$tone, F64:$frequency_hz),
                       PulseTimingArgs);
  let results = (outs ToneType:$updated_tone);
  let assemblyFormat = "$tone `,` $frequency_hz `` custom<Timing>(\"getOperationName()\", $start_cycles, $duration_cycles, $period_cycles) attr-dict `:` qualified(type($tone)) `,` type($frequency_hz) `->` qualified(type($updated_tone))";
  let hasFolder = 1;
  let hasCanonicalizer = 1;
}

//===----------------------------------------------------------------------===//
// Waveform algebra
//===----------------------------------------------------------------------===//

def PulseAddOp : PulseOp<"add", [Pure, Commutative]> {
  let summary = "Add two waveforms element-wise";
  let description = [{
    The element-wise sum of two waveforms. Both must have the same
    duration when it is known; a mismatch is an error rather than a
    truncation.

    The waveform ops, in one example:

    ```mlir
    %n = arith.constant 40 : i64
    %a = arith.constant 0.3 : f64
    %sigma = arith.constant 10.0 : f64
    %z = arith.constant 0.0 : f64
    %g = pulse.gaussian %n, %a, %sigma : i64, f64, f64 -> !pulse.waveform
    %s = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %sum = pulse.add %g, %s : !pulse.waveform
    %difference = pulse.sub %g, %s : !pulse.waveform
    %product = pulse.mul %g, %s : !pulse.waveform
    %half = arith.constant 0.5 : f64
    %scaled = pulse.scale %sum, %half : !pulse.waveform, f64 -> !pulse.waveform
    %negated = pulse.neg %scaled : !pulse.waveform
    ```
  }];
  let arguments = (ins WaveformType:$lhs, WaveformType:$rhs);
  let results = (outs WaveformType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` qualified(type($result))";
  let hasFolder = 1;
}

def PulseSubOp : PulseOp<"sub", [Pure]> {
  let summary = "Subtract two waveforms element-wise";
  let description = [{
    The element-wise difference `lhs - rhs` of two waveforms of the same
    duration. The example of `pulse.add` uses it.
  }];
  let arguments = (ins WaveformType:$lhs, WaveformType:$rhs);
  let results = (outs WaveformType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` qualified(type($result))";
  let hasFolder = 1;
}

def PulseMulOp : PulseOp<"mul", [Pure, Commutative]> {
  let summary = "Multiply two waveforms element-wise";
  let description = [{
    The element-wise product of two waveforms of the same duration. The
    drive is not linear in it, so execution samples it once per clock
    cycle into piecewise-constant samples. The example of `pulse.add` uses
    it.
  }];
  let arguments = (ins WaveformType:$lhs, WaveformType:$rhs);
  let results = (outs WaveformType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` qualified(type($result))";
  let hasFolder = 1;
}

def PulseScaleOp : PulseOp<"scale", [Pure]> {
  let summary = "Scale a waveform by a scalar factor";
  let description = [{
    The waveform `pulse` times a real or complex `scale`. The example of
    `pulse.add` uses it.
  }];
  let arguments = (ins
    WaveformType:$pulse,
    AnyTypeOf<[AnyFloat, AnyComplex]>:$scale
  );
  let results = (outs WaveformType:$result);
  let assemblyFormat = "$pulse `,` $scale attr-dict `:` qualified(type($pulse)) `,` type($scale) `->` qualified(type($result))";
  let hasFolder = 1;
}

def PulseNegOp : PulseOp<"neg", [Pure]> {
  let summary = "Negate a waveform";
  let description = [{
    The waveform `pulse` negated. The example of `pulse.add` uses it.
  }];
  let arguments = (ins WaveformType:$pulse);
  let results = (outs WaveformType:$result);
  let assemblyFormat = "$pulse attr-dict `:` qualified(type($result))";
  let hasFolder = 1;
  let hasCanonicalizer = 1;
}

def PulseDerivativeOp : PulseOp<"derivative", [Pure]> {
  let summary = "The time derivative of a waveform";
  let description = [{
    The exact time derivative of `pulse`, per clock cycle: d/dt of the
    envelope with t in cycles. `pulse` is an analytic waveform, a
    `pulse.square` (whose derivative is 0), `pulse.gaussian`,
    `pulse.gaussian_square`, `pulse.cosine` or `pulse.tanh_ramp`, or sums,
    differences, real or complex multiples and negations of those; the
    verifier refuses any other (samples, products, `pulse.drag`, a
    derivative).

    With a complex scale it makes the DRAG pulse of any of those shapes,
    `w + i beta dw/dt`:

    ```mlir
    %n = arith.constant 32 : i64
    %a = arith.constant 0.2 : f64
    %zero = arith.constant 0.0 : f64
    %beta = arith.constant 0.5 : f64
    %w = pulse.cosine %n, %a : i64, f64 -> !pulse.waveform
    %dw = pulse.derivative %w : !pulse.waveform
    %ib = complex.create %zero, %beta : complex<f64>
    %q = pulse.scale %dw, %ib : !pulse.waveform, complex<f64> -> !pulse.waveform
    %drag = pulse.add %w, %q : !pulse.waveform
    ```
  }];
  let arguments = (ins WaveformType:$pulse);
  let results = (outs WaveformType:$result);
  let assemblyFormat = "$pulse attr-dict `:` qualified(type($result))";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Schedule region
//===----------------------------------------------------------------------===//

def YieldOp : PulseOp<"yield", [Pure, Terminator, ReturnLike]> {
  let summary = "Yield from a pulse region";
  let description = [{
    Ends the body of a `pulse.schedule_block`, passing the lines, tones
    and measurements that leave it to the block's results. The example of
    `pulse.schedule_block` ends in one.
  }];
  let arguments = (ins Variadic<AnyTimedType>:$values);
  let assemblyFormat = "attr-dict ($values^ `:` type($values))?";
}

def ScheduleBlockOp : PulseOp<"schedule_block", [
    RecursiveMemoryEffects, SingleBlock,
    DeclareOpInterfaceMethods<RegionBranchOpInterface,
                              ["getEntrySuccessorOperands"]>]> {
  let summary = "A subroutine scheduled on its own, then placed as one unit";
  let description = [{
    The body is scheduled in isolation with its own `policy` (`asap` or
    `alap`), every input available at local time 0. The enclosing schedule
    then places the whole block at one start time, so the relative timing of
    the ops inside is the same wherever the block appears.

    Drive, readout and move lines, tones and measurements cross the
    boundary explicitly, as with `scf.for` iteration arguments: each operand
    is passed to the matching block argument, and the `pulse.yield` operands
    become the results. A line or tone that enters the block continues as
    one of its results. Values of other types (waveforms, constants) may be
    used from the enclosing region directly. The verifier requires the body to end in
    `pulse.yield` and refuses a drive, readout or move line, a tone, a
    measurement or a link used inside it that did not enter as an operand.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 40 : i64
    %a = arith.constant 0.5 : f64
    %z = arith.constant 0.0 : f64
    %x = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.schedule_block asap (%d0, %t0)
        : (!pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone) {
    ^bb0(%d: !pulse.drive_line, %t: !pulse.tone):
      %d2, %t2 = pulse.drive %d, %x, %t
          : !pulse.drive_line, !pulse.waveform, !pulse.tone
          -> !pulse.drive_line, !pulse.tone
      pulse.yield %d2, %t2 : !pulse.drive_line, !pulse.tone
    }
    ```

    Scheduling inlines the block, so later passes see flat IR. Before that,
    the scheduler records the block's shape on it: `length_cycles`, for each
    operand the local time it is first needed (`in_offset_cycles`, -1 if no
    timed op depends on it), and for each result the local time it is
    available (`out_offset_cycles`), or -1 with `out_source` naming the operand
    it passes through unchanged. With `max_duration_cycles`, scheduling fails
    if the block can take longer than that many cycles.
  }];
  let arguments = !con((ins EnumProp<SchedulePolicy>:$policy,
                       Variadic<AnyTimedType>:$inputs,
                       OptionalAttr<StrAttr>:$callee),
                       PulseTimingArgs);
  let results = (outs Variadic<AnyTimedType>:$outputs);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = [{
    $policy ` ` `(` $inputs `)` `` custom<Timing>("getOperationName()", $start_cycles, $duration_cycles, $period_cycles, $callee) attr-dict `:` functional-type($inputs, $outputs)
    $body
  }];
  let hasRegionVerifier = 1;
}

def CallOp : PulseOp<"call", [
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Run a function scheduled on its own, placed as one unit";
  let description = [{
    Runs `callee`, a function of the module with a schedule of its own, at
    one start time: every timed op of the callee keeps its start relative to
    the call's start, wherever and however often it is called.

    Lines, tones and measurements cross as with `pulse.schedule_block`: each
    timed operand is the callee's matching argument, and each result is what
    the callee returns at that place. A line or tone that enters the call
    continues as one of its results. Numbers (`f64`, `i64`) are the values at
    the call.

    The callee records its length in `pulse.length_cycles`. A placed call
    lasts `duration_cycles`, at least that length; one that states its start
    alone lasts the callee's length (`pulse.load` gives it that length, after
    timing the callee for the numbers the call passes). The verifier holds a
    call that passes no number to that length; one that passes numbers may
    time its callee otherwise, and `pulse.load` holds it to the length it
    runs. When it lasts longer,
    every line the callee plays on is held until the call's end, so nothing
    else plays on it before then.

    A call that states no start is placed by the schedule passes when they
    run on the module (on one function alone they refuse it), by the
    callee's own schedule on each line: a line the callee first uses at its
    cycle 40 is free for the caller until 40 cycles after the call's start,
    so two calls may overlap in time where their lines do not. The call
    stays a call and lasts the callee's length. The passes place a call of a
    callee that takes lines (coupling lines among them), tones, `f64` and
    `i64`, returns the lines and tones it takes and the measurements its
    readouts make, and holds drives, readouts, pulses on coupling lines
    (`pulse.drive_baseband`), waits of a fixed length, syncs and changes of a
    tone's phase or frequency; they refuse any other, and every call in a program with a
    longest duration. A function that some call of the
    module runs keeps the schedule it has: the passes do not touch it, and
    refuse a call of one that has none. A measurement the call returns is
    usable where its readout's would be with the callee's operations in
    place: the readout's end, then the feedback latency. Under resource
    limits a call takes a lane for each of the callee's pulses at one
    start. A callee with more pulses at once than may run at once is
    scheduled again under the limits, as a copy beside it: a private
    function named after it and the limits (`@x.limit1.2` for one drive and
    two readouts at once, a switch penalty a third number, `.lat50` for a
    feedback latency a callee that reads out holds its readout line for),
    which states
    `pulse.scheduled_from = @x` and `pulse.lane_limits`. The call then runs
    the copy and lasts its length; every call of the callee shares one
    copy, and the callee itself stays as it is written. Likewise on lines
    whose controllers start operations on grids (`@x.grid4.3`, stating
    `pulse.line_grids`), and on lines with a delay: there the call keeps its
    start and runs a copy whose drives, readouts and waits on each line
    start the delay of that line later and whose tone changes fall in the
    same gap of their tone as those written in place, named after the delay
    of the line of each
    line and tone argument (`@x.delay3.3` for one line and its tone 3
    cycles late), stating `pulse.line_delays` and placed.

    The verifier refuses an argument that is not a drive, readout or move
    line, a tone, a measurement, a link, an `f64` or an `i64`; a call of a
    name that is no function of the module, or only a declaration; a call
    whose types are not the callee's; and a call with only one of
    `start_cycles` and `duration_cycles`. A placed call needs a callee that
    records its `pulse.length_cycles`, and lasts at least that long.

    ```mlir
    func.func private @x90(%d: !pulse.drive_line, %t: !pulse.tone)
        -> (!pulse.drive_line, !pulse.tone)
        attributes {pulse.length_cycles = 40 : i64,
                    pulse.schedule_state = #pulse.schedule_state<timed>} {
      %n = arith.constant 40 : i64
      %a = arith.constant 0.25 : f64
      %z = arith.constant 0.0 : f64
      %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
      %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
          : !pulse.drive_line, !pulse.waveform, !pulse.tone
          -> !pulse.drive_line, !pulse.tone
      return %d1, %t1 : !pulse.drive_line, !pulse.tone
    }
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %d1, %t1 = pulse.call @x90(%d0, %t0) <{duration_cycles = 40 : i64, start_cycles = 8 : i64}>
        : (!pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    ```
  }];
  let arguments = !con((ins FlatSymbolRefAttr:$callee,
                            Variadic<AnyType>:$args),
                       PulseTimingArgs);
  let results = (outs Variadic<AnyTimedType>:$results);
  let assemblyFormat = [{
    $callee `(` $args `)` `` custom<Timing>("getOperationName()", $start_cycles, $duration_cycles, $period_cycles) attr-dict `:` functional-type($args, results)
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    /// The function this call runs: the function its callee names, a
    /// definition or a copy the schedule passes made of one. Null where the
    /// module has none of that name.
    ::mlir::Operation *getCalledFunction();
    /// The definition the function this call runs was made of: the function
    /// a copy names in `pulse.scheduled_from`, or the called function itself
    /// where it is no copy. Null where the module has neither.
    ::mlir::Operation *getDefinition();
  }];
}

def LeaveIfOp : PulseOp<"leave_if", []> {
  let summary = "Leave the loop around it here when a flag is set";
  let description = [{
    The place in a round of an `scf.for` where the loop is left while the
    program runs. The loop's bounds stay constants: they are the most
    rounds it runs.

    It takes the flag and one value for each value the loop carries (its
    `iter_args`), in their order and of their types. When the flag is set,
    the loop ends there and its results are those values: the rest of the
    round and the rounds after it do not run. When it is not, the op's
    results are the same values, the rest of the round runs with them, and
    `scf.yield` carries on as in any loop. A loop whose flag is never set
    runs all its rounds and gives what `scf.yield` gives.

    Lines and tones are used once: the op takes each one the loop carries
    and gives it back, as `pulse.sync` does with lines, so every line the
    loop carries meets there.

    The op stands directly in the body of its loop (not in a branch of it),
    anywhere in the round, and a loop has at most one. The flag is any `i1`.
    The verifier checks each of these, that the values it takes and gives
    are of the types the loop carries, and that, placed, it takes no time.

    A reset that stops at the first readout of 0, in at most 16 rounds:

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r0, %u0 = pulse.get_readout_line %q0
        : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %n = arith.constant 40 : i64
    %a = arith.constant 0.5 : f64
    %z = arith.constant 0.0 : f64
    %x = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %ro = pulse.square %n, %z, %z : i64, f64, f64 -> !pulse.waveform
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    %d9, %t9, %r9, %u9 = scf.for %i = %c0 to %c16 step %c1
        iter_args(%d = %d0, %t = %t0, %r = %r0, %u = %u0)
        -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
      %r1, %u1, %m = pulse.readout %r, %ro, %u, iq
          : !pulse.readout_line, !pulse.waveform, !pulse.tone
          -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %d1, %r2 = pulse.sync %d, %r1
          : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      %one = pulse.is_set %m : !pulse.measurement -> i1
      %zero = arith.xori %one, %true : i1
      %d2, %t2, %r3, %u2 = pulse.leave_if %zero, %d1, %t, %r2, %u1
          : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
      %d3, %t3 = pulse.drive %d2, %x, %t2
          : !pulse.drive_line, !pulse.waveform, !pulse.tone
          -> !pulse.drive_line, !pulse.tone
      %d4, %r4 = pulse.sync %d3, %r3
          : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      scf.yield %d4, %t3, %r4, %u2
          : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    ```

    The schedule passes, `pulse-simplify-control-flow`, `pulse-verify`, the
    lowering to the simulator and `load()` do not take a loop that holds
    one yet; each refuses it by name.
  }];
  let arguments = !con((ins I1:$flag, Variadic<AnyType>:$values),
                       PulseTimingArgs);
  let results = (outs Variadic<AnyType>:$kept);
  let assemblyFormat = [{
    $flag (`,` $values^)? `` custom<Timing>("getOperationName()", $start_cycles, $duration_cycles, $period_cycles) attr-dict `` custom<CarriedTypes>(type($values), type($kept))
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// IQ operations
//===----------------------------------------------------------------------===//

def IQAcquireOp : PulseOp<"iq_acquire", []> {
  let summary = "Acquire raw IQ data from a readout line";
  let description = [{
    Plays `pulse` on a readout line at `tone` and returns the raw
    demodulated IQ point instead of a discriminated measurement. Like
    `pulse.readout`, it returns the updated line and tone, so one tone can
    be acquired with again. Unlike `pulse.readout`, it is not scheduled: it
    gets no start or duration, and the controller export has no event for
    it.

    The IQ ops, in one example:

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %r0, %u0 = pulse.get_readout_line %q0
        : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %n = arith.constant 400 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %u1, %iq = pulse.iq_acquire %r0, %w, %u0
        : !pulse.readout_line, !pulse.waveform, !pulse.tone
        -> !pulse.readout_line, !pulse.tone, !pulse.iq_data
    %i, %q = pulse.extract_iq %iq : !pulse.iq_data -> f64, f64
    %point = pulse.create_iq %i, %q : f64, f64 -> !pulse.iq_data
    %magnitude = pulse.iq_magnitude %point : !pulse.iq_data -> f64
    %phase = pulse.iq_phase %point : !pulse.iq_data -> f64
    ```
  }];
  let arguments = (ins
    ReadoutLineType:$line,
    WaveformType:$pulse,
    ToneType:$tone
  );
  let results = (outs ReadoutLineType:$updated_line, ToneType:$updated_tone,
                      IQDataType:$iq_data);
  let assemblyFormat = [{
    $line `,` $pulse `,` $tone attr-dict `:` qualified(type($line))
    `,` qualified(type($pulse)) `,` qualified(type($tone))
    `->` qualified(type($updated_line)) `,` qualified(type($updated_tone))
    `,` qualified(type($iq_data))
  }];
}

def ExtractIQOp : PulseOp<"extract_iq", [Pure]> {
  let summary = "Extract I and Q components from IQ data";
  let description = [{
    The in-phase and quadrature components of an IQ point. The example of
    `pulse.iq_acquire` uses it.
  }];
  let arguments = (ins IQDataType:$iq_data);
  let results = (outs F64:$i_value, F64:$q_value);
  let assemblyFormat = "$iq_data attr-dict `:` qualified(type($iq_data)) `->` type($i_value) `,` type($q_value)";
}

def CreateIQOp : PulseOp<"create_iq", [Pure]> {
  let summary = "Create IQ data from I and Q values";
  let description = [{
    An IQ point from its in-phase and quadrature components. The example
    of `pulse.iq_acquire` uses it.
  }];
  let arguments = (ins F64:$i_value, F64:$q_value);
  let results = (outs IQDataType:$iq_data);
  let assemblyFormat = "$i_value `,` $q_value attr-dict `:` type($i_value) `,` type($q_value) `->` qualified(type($iq_data))";
}

def IQMagnitudeOp : PulseOp<"iq_magnitude", [Pure]> {
  let summary = "Compute magnitude of IQ data: sqrt(I^2 + Q^2)";
  let description = [{
    The magnitude `sqrt(I^2 + Q^2)` of an IQ point. The example of
    `pulse.iq_acquire` uses it.
  }];
  let arguments = (ins IQDataType:$iq_data);
  let results = (outs F64:$magnitude);
  let assemblyFormat = "$iq_data attr-dict `:` qualified(type($iq_data)) `->` type($magnitude)";
}

def IQPhaseOp : PulseOp<"iq_phase", [Pure]> {
  let summary = "Compute phase of IQ data: atan2(Q, I)";
  let description = [{
    The phase `atan2(Q, I)` of an IQ point, in radians. The example of
    `pulse.iq_acquire` uses it.
  }];
  let arguments = (ins IQDataType:$iq_data);
  let results = (outs F64:$phase);
  let assemblyFormat = "$iq_data attr-dict `:` qualified(type($iq_data)) `->` type($phase)";
}

#endif // CUDAQ_PULSE_DIALECT_PULSE_OPS
