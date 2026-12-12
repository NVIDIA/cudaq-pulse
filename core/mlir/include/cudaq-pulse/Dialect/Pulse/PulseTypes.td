// -*- tablegen -*-
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_DIALECT_PULSE_TYPES
#define CUDAQ_PULSE_DIALECT_PULSE_TYPES

include "cudaq-pulse/Dialect/Pulse/PulseDialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

class PulseType<string name, string typeMnemonic, list<Trait> traits = [],
        string baseCppClass = "mlir::Type">
    : TypeDef<PulseDialect, name, traits, baseCppClass> {
  let mnemonic = typeMnemonic;
}

//===----------------------------------------------------------------------===//
// Qudit
//===----------------------------------------------------------------------===//

def QuditType : PulseType<"Qudit", "qudit"> {
  let summary = "A qudit of the quantum system";
  let description = [{
    A reference to one qudit, as `pulse.qudit_alloc` gives it or as a
    function takes a runtime qudit. Its number of levels is the quantum
    system's, not part of the type.
  }];
}

//===----------------------------------------------------------------------===//
// Measurement result
//===----------------------------------------------------------------------===//

def MeasurementType : PulseType<"Measurement", "measurement"> {
  let summary = "The level a readout observed";
  let description = [{
    What a `pulse.readout` gives: the level it observed, available at the
    end of the readout and, on a controller with a feedback latency, that
    many cycles later. `pulse.outcome` reads the level and `pulse.is_set`
    whether it is nonzero; an op conditioned on either starts after the
    measurement is available. A `classical.submit` sends measurements to a
    classical function.
  }];
}

// `!pulse.probe`: what a `pulse.probe` gives beside its line and tone, the
// probe pulse itself, to which each `pulse.acquire` anchors its window by an
// offset in cycles. Any number of acquisitions may take one probe. Written
// by hand (CouplingLineType.h), as the type of a coupling line is: a context
// registers it, with pulse.probe, pulse.acquire and pulse.derivative, beside
// the ops of coupling lines (CouplingLines.h), only for a program that holds
// one, so a context for programs without one registers what it did before
// they existed.
def ProbeType : Type<CPred<"::llvm::isa<::pulse::ProbeType>($_self)">,
                     "A probe pulse that acquisition windows are anchored to",
                     "::pulse::ProbeType">,
                BuildableType<"::pulse::ProbeType::get($_builder.getContext())">;

//===----------------------------------------------------------------------===//
// Drive and readout lines (linear resources)
//===----------------------------------------------------------------------===//

def DriveLineType : PulseType<"DriveLine", "drive_line"> {
  let summary = "Physical drive channel (linear resource)";
  let description = [{
    A `drive_line` represents a physical drive channel. It is a linear resource:
    each value is produced exactly once and consumed exactly once. Operations
    that consume a drive line produce a new value with advanced time state.
    `pulse.get_drive_line` gives a qudit's, with its tone; `pulse-verify`
    checks that each value is consumed once.
  }];
}

def ReadoutLineType : PulseType<"ReadoutLine", "readout_line"> {
  let summary = "Physical readout channel (linear resource)";
  let description = [{
    A `readout_line` represents a physical readout channel. Like drive lines,
    readout lines are linear resources with time state.
    `pulse.get_readout_line` gives a qudit's, with its readout tone.
  }];
}

//===----------------------------------------------------------------------===//
// Tone and timing types
//===----------------------------------------------------------------------===//

def ToneType : PulseType<"Tone", "tone"> {
  let summary = "Carrier signal tone (frequency and phase, linear resource)";
  let description = [{
    A `tone` represents a carrier tone and its tone state: a frequency and
    a phase. Tones are separate from physical lines, enabling
    cross-resonance and position-independent calibrations. A tone is a
    linear value: `pulse.drive`, `pulse.readout` and the phase and frequency
    ops take it and return its next value. A line's own tone comes with it
    from `pulse.get_drive_line` or `pulse.get_readout_line`; `pulse.tone`
    makes another.
  }];
}

def TimepointType : PulseType<"Timepoint", "timepoint"> {
  let summary = "Abstract point in time on a line";
  let description = [{
    The time a line has reached, from `pulse.get_current_time`, in clock
    cycles from the start of the program. `pulse.timepoint_subtract` gives
    the duration between two and `pulse.timepoint_to_int` the cycles.
  }];
}

def DurationType : PulseType<"Duration", "duration"> {
  let summary = "Time interval in clock cycles";
  let description = [{
    A length of time in clock cycles, as `pulse.wait` and `pulse.move`
    take: from an `i64` with `pulse.duration_from_int`, or between two
    timepoints with `pulse.timepoint_subtract`.
  }];
}

//===----------------------------------------------------------------------===//
// Waveform (value type, not linear)
//===----------------------------------------------------------------------===//

def WaveformType : PulseType<"Waveform", "waveform"> {
  let summary = "Pulse envelope shape (value type, not linear)";
  let description = [{
    A `waveform` represents a time-domain pulse envelope. Waveforms are value
    types and can be freely passed around and applied to multiple lines.
    The envelope ops (`pulse.square`, `pulse.gaussian` and the others) make
    one, and the waveform algebra (`pulse.add`, `pulse.scale`, ...) combines
    them; its length in clock cycles is the envelope's `duration`.
  }];
}

//===----------------------------------------------------------------------===//
// IQ data
//===----------------------------------------------------------------------===//

def IQDataType : PulseType<"IQData", "iq_data"> {
  let summary = "Raw IQ signal data from readout (value type)";
  let description = [{
    One demodulated IQ point, from `pulse.iq_acquire` or
    `pulse.create_iq`. `pulse.extract_iq`, `pulse.iq_magnitude` and
    `pulse.iq_phase` read it.
  }];
}

//===----------------------------------------------------------------------===//
// Readout modes and scheduling policies
//===----------------------------------------------------------------------===//

def ReadoutMode : I32Enum<"ReadoutMode", "readout mode", [
    I32EnumCase<"IQ", 0, "iq">,
    I32EnumCase<"Discriminated", 1, "discriminated">,
    I32EnumCase<"Trace", 2, "trace">,
    I32EnumCase<"Counts", 3, "counts">
  ]> {
  let cppNamespace = "::pulse";
}

def SchedulePolicy : I32Enum<"SchedulePolicy", "schedule policy", [
    I32EnumCase<"ASAP", 0, "asap">,
    I32EnumCase<"ALAP", 1, "alap">
  ]> {
  let cppNamespace = "::pulse";
}

// `!pulse.coupling_line`: a channel that plays a baseband waveform, with no
// tone, on a control of the quantum system: one qudit's own tuning, or the
// control of the coupling of several qudits. Like drive and readout lines,
// coupling lines are linear resources with time state. The type is written
// by hand (CouplingLineType.h), not generated here: a context registers it,
// with the ops of coupling lines, only for a program that holds one
// (CouplingLines.h), and the dialect's generated type parser and printer,
// which every program's types go through, are those of the types above.
def CouplingLineType : Type<CPred<"::llvm::isa<::pulse::CouplingLineType>($_self)">,
                            "Physical coupling channel (linear resource)",
                            "::pulse::CouplingLineType">;

// `!pulse.move_line`: a line that carries qudits from the sites they sit at
// to other sites of the quantum system. It belongs to no qudit: each
// `pulse.move` on it names the qudits it carries. Like drive lines, it is a
// linear resource with time state: `pulse.move`, `pulse.wait` and
// `pulse.sync` consume it and return its next value. Written by hand
// (CouplingLineType.h), as the type of a coupling line is: a context
// registers it, with the ops of move lines, beside those of coupling lines
// (CouplingLines.h), only for a program that holds one.
def MoveLineType : Type<CPred<"::llvm::isa<::pulse::MoveLineType>($_self)">,
                        "Line that carries qudits between sites (linear resource)",
                        "::pulse::MoveLineType">;

//===----------------------------------------------------------------------===//
// Composite type predicates
//===----------------------------------------------------------------------===//

// The line of a `pulse.drive`: a drive line, or a coupling line played at a
// tone of its own (a pump at the frequency its coupling's operator turns at).
def DrivenLineType : Type<
  Or<[DriveLineType.predicate, CouplingLineType.predicate]>,
  "drive line, or coupling line played at its tone"
>;

def AnyLineType : Type<
  Or<[DriveLineType.predicate, ReadoutLineType.predicate,
      CouplingLineType.predicate, MoveLineType.predicate]>,
  "any pulse line type"
>;

// Values that become available at a time: lines, tones, measurements, and
// the links and call handles of the classical dialect.
def AnyTimedType : Type<
  Or<[DriveLineType.predicate, ReadoutLineType.predicate,
      MoveLineType.predicate, CouplingLineType.predicate, ToneType.predicate,
      MeasurementType.predicate, ProbeType.predicate,
      CPred<"$_self.getDialect().getNamespace() == \"classical\"">]>,
  "a pulse line, tone, measurement, probe, link or call handle"
>;

#endif // CUDAQ_PULSE_DIALECT_PULSE_TYPES
