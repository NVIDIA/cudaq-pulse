// -*- tablegen -*-
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_DIALECT_PULSE
#define CUDAQ_PULSE_DIALECT_PULSE

include "mlir/IR/OpBase.td"

def PulseDialect : Dialect {
  let name = "pulse";
  let summary = "Linear-typed MLIR dialect for pulse-level quantum control";
  let description = [{
    The `pulse` dialect is the program a kernel compiles to: the qudits it
    plays on, the lines that reach them, the tones played on those lines,
    the waveforms, readouts and timing between them. A control system is
    checked against it and a controller backend is handed it, and the
    simulation lowers it through `qop` and `cudm`.

    - **Lines** (`!pulse.drive_line`, `!pulse.readout_line`, and in a module
      that says so `!pulse.coupling_line` and `!pulse.move_line`) are linear
      values: each op that uses one returns the line's next value, which the
      next op on the line takes, so the order of the ops on a line is
      explicit in the IR. Each line has a time, which a pulse or a wait
      advances and a `pulse.sync` aligns with other lines.
    - **Tones** (`!pulse.tone`) are linear too. A tone holds its tone state:
      a carrier frequency and a phase. A change of either takes no time and
      applies to the next pulse played on the tone.
    - **Waveforms** (`!pulse.waveform`) are ordinary values, made by the
      envelope ops and the element-wise waveform algebra; one waveform may
      be played on any number of lines.
    - **Readouts** give a `!pulse.measurement`, which `pulse.is_set` and
      `pulse.outcome` read, and which `scf.if` branches on.

    Durations are in cycles of the program clock (the clock of the module's
    `pulse.control_system`); scheduling records each timed op's
    `start_cycles` and `duration_cycles` in the same unit, in the op's
    properties, and each function's `pulse.schedule_state`.

    One Gaussian pulse on qudit 0, at its drive line's own tone:

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %tone_q0 = pulse.get_drive_line %q0
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %duration = arith.constant 40 : i64
    %amplitude = arith.constant 0.3 : f64
    %sigma = arith.constant 10.0 : f64
    %wf = pulse.gaussian %duration, %amplitude, %sigma
        : i64, f64, f64 -> !pulse.waveform
    %d0_out, %tone_out = pulse.drive %d0, %wf, %tone_q0
        : !pulse.drive_line, !pulse.waveform, !pulse.tone
        -> !pulse.drive_line, !pulse.tone
    ```
  }];
  let cppNamespace = "::pulse";
  // Written in PulseDialect.cpp: the generated parser and printer, then
  // !pulse.coupling_line and !pulse.move_line, which are not generated
  // (CouplingLineType.h).
  let useDefaultTypePrinterParser = 0;
  let useDefaultAttributePrinterParser = 1;
  let extraClassDeclaration = [{
    void registerTypes();
    void registerAttributes();
    /// Registers the ops and the type of coupling lines, which initialize()
    /// leaves out (pulse::registerCouplingLines, CouplingLines.h).
    void addCouplingLines();
    /// Registers the type and ops of move lines, which initialize() leaves
    /// out: addCouplingLines() calls this (MoveLinesDialect.cpp).
    void addMoveLines();
    ::mlir::Type parseType(::mlir::DialectAsmParser &parser) const override;
    /// The generated types by mnemonic, made once (initialize()): a parse
    /// finds its type here without a lookup in the context's uniquer.
    std::array<std::pair<::llvm::StringRef, ::mlir::Type>, 9> parsedTypes;
    void printType(::mlir::Type type,
                   ::mlir::DialectAsmPrinter &printer) const override;
    /// The discardable attribute names the passes read and set on every
    /// compile, interned once, the first time namesIn is asked: interning
    /// a name looks it up in the context's uniquer, which a pass that did
    /// it on each run paid for on each compile.
    struct InternedNames {
      ::mlir::StringAttr holdCycles;    // pulse.hold_cycles
      ::mlir::StringAttr variable;      // classical.variable
      ::mlir::StringAttr scheduleState; // pulse.schedule_state
      // What a module built from a kernel's record states, and the
      // frequency of each line it fetches.
      ::mlir::StringAttr quditCount;    // pulse.qudit_count
      ::mlir::StringAttr controlSystem; // pulse.control_system
      ::mlir::StringAttr quantumSystem; // pulse.quantum_system
      ::mlir::StringAttr frequencyHz;   // frequency_hz
    };
    InternedNames names;
    /// The InternedNames of `context`: null where it has no pulse dialect
    /// loaded.
    static const InternedNames *namesIn(::mlir::MLIRContext *context);
    /// The InternedNames interned in `context` now: what namesIn gives,
    /// for a context without the dialect loaded.
    static InternedNames internNames(::mlir::MLIRContext *context);
    /// The marks the tone-change pass sets (its Names), interned the first
    /// time a run of it asks (marksIn): a program without a tone change
    /// never makes them.
    struct ToneChangeMarks {
      ::mlir::StringAttr unconsumed, carried, carriedIn, exitUpdates,
          thenUpdates, elseUpdates;
    };
    ToneChangeMarks marks;
    /// The ToneChangeMarks of `context`, made the first time: null where it
    /// has no pulse dialect loaded.
    static const ToneChangeMarks *marksIn(::mlir::MLIRContext *context);
    /// What namesIn and marksIn hold while they intern, and whether each
    /// set is made: one per dialect object, so a child forked while another
    /// thread interned starts with a new context and a lock nobody holds.
    struct NameState;
    using NameStatePtr = ::std::unique_ptr<NameState, void (*)(NameState *)>;
    NameStatePtr nameState{nullptr, nullptr};
    static NameStatePtr makeNameState();
  }];
}

#endif // CUDAQ_PULSE_DIALECT_PULSE
