// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// !pulse.coupling_line, written by hand rather than generated from
// PulseTypes.td: a context registers it with the ops of coupling lines, only
// for a program that holds one (CouplingLines.h), and the dialect's
// generated type parser and printer stay those of the other types.
// Included beside PulseTypes.h.inc wherever the dialect's types are.

#pragma once

#include "mlir/IR/Types.h"
#include "mlir/Support/TypeID.h"

namespace pulse {

/// A channel that plays a baseband waveform, with no tone, on a control of
/// the quantum system: one qudit's own tuning, or the control of the
/// coupling of several qudits. Like drive and readout lines, a coupling line
/// is a linear resource with time state.
class CouplingLineType
    : public mlir::Type::TypeBase<CouplingLineType, mlir::Type,
                                  mlir::TypeStorage> {
public:
  using Base::Base;
  static constexpr llvm::StringLiteral name = "pulse.coupling_line";
  static constexpr llvm::StringLiteral getMnemonic() {
    return {"coupling_line"};
  }
};

/// A line that carries qudits between sites: it belongs to no qudit, and
/// each move on it names the qudits it carries. Written by hand for the
/// same reason: a context registers it, with the ops of move lines, beside
/// the type and ops of coupling lines (CouplingLines.h).
class MoveLineType
    : public mlir::Type::TypeBase<MoveLineType, mlir::Type, mlir::TypeStorage> {
public:
  using Base::Base;
  static constexpr llvm::StringLiteral name = "pulse.move_line";
  static constexpr llvm::StringLiteral getMnemonic() { return {"move_line"}; }
};

/// The probe pulse a pulse.probe plays, to which each pulse.acquire anchors
/// its window. Written by hand for the same reason: a context registers it,
/// with pulse.probe, pulse.acquire and pulse.derivative, beside the type and
/// ops of coupling lines (CouplingLines.h).
class ProbeType
    : public mlir::Type::TypeBase<ProbeType, mlir::Type, mlir::TypeStorage> {
public:
  using Base::Base;
  static constexpr llvm::StringLiteral name = "pulse.probe";
  static constexpr llvm::StringLiteral getMnemonic() { return {"probe"}; }
};

} // namespace pulse

MLIR_DECLARE_EXPLICIT_TYPE_ID(::pulse::CouplingLineType)
MLIR_DECLARE_EXPLICIT_TYPE_ID(::pulse::MoveLineType)
MLIR_DECLARE_EXPLICIT_TYPE_ID(::pulse::ProbeType)

// The op interfaces of the dialect (PulseInterfaces.td): declared here,
// because every file that declares the op classes includes this header
// before them.
#include "mlir/IR/OpDefinition.h"

#include "cudaq-pulse/Dialect/Pulse/PulseInterfaces.h.inc"

namespace pulse {
/// Whether `type` is one of the timed values: lines (drive, readout, move,
/// coupling), tones, measurements, probes, and the links and call handles of
/// the classical dialect. This is the one definition of the set: AnyTimedType
/// in PulseTypes.td calls it, and so do the verifiers of pulse.schedule_block
/// and pulse.call, so the three cannot disagree. Defined in PulseDialect.cpp,
/// where every one of the types is complete.
bool isTimedValueType(mlir::Type type);

/// Attach pulse.readout's MeasurementProducer model to the op in `context`,
/// as the dialect registers it (PulseOps.cpp).
void attachReadoutMeasurement(mlir::MLIRContext &context);

/// Whether `op` is one of the ops `Ops`, from its TypeID read once: what
/// `mlir::isa<Ops...>` says, without asking each class in turn.
template <typename... Ops>
inline bool isOneOf(mlir::Operation *op) {
  mlir::TypeID id = op->getName().getTypeID();
  return ((id == mlir::TypeID::get<Ops>()) || ...);
}
template <typename... Ops>
inline bool isOneOf(mlir::Operation &op) {
  return isOneOf<Ops...>(&op);
}
template <typename... Ops>
inline bool isOneOf(const mlir::Operation &op) {
  return isOneOf<Ops...>(const_cast<mlir::Operation *>(&op));
}
} // namespace pulse
