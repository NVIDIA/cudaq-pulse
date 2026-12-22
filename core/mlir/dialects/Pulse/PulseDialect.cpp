// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "llvm/ADT/TypeSwitch.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include <tuple>
#include <type_traits>

#include "cudaq-pulse/Dialect/Pulse/CouplingLines.h"
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIfOp.h.inc"

using namespace mlir;

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.cpp.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseInterfaces.cpp.inc"

#include "cudaq-pulse/Dialect/Pulse/PulseEnums.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.cpp.inc"

MLIR_DEFINE_EXPLICIT_TYPE_ID(::pulse::CouplingLineType)
MLIR_DEFINE_EXPLICIT_TYPE_ID(::pulse::MoveLineType)
MLIR_DEFINE_EXPLICIT_TYPE_ID(::pulse::ProbeType)

namespace pulse {

/// A type of the dialect: a generated one (parsedTypes), then
/// !pulse.coupling_line, !pulse.move_line and !pulse.probe, in a context that
/// registers them.
Type PulseDialect::parseType(DialectAsmParser &parser) const {
  llvm::SMLoc typeLoc = parser.getCurrentLocation();
  llvm::StringRef mnemonic;
  if (succeeded(parser.parseOptionalKeyword(&mnemonic))) {
    // Every generated type, without the generated parser's lookup of it.
    for (const auto &[name, type] : parsedTypes)
      if (name == mnemonic)
        return type;
  } else {
    // No keyword: the generated parser says what it expected.
    Type genType;
    auto parseResult = generatedTypeParser(parser, &mnemonic, genType);
    if (parseResult.has_value())
      return genType;
  }
  if (mnemonic == CouplingLineType::getMnemonic() &&
      holdsCouplingLines(*getContext()))
    return CouplingLineType::get(getContext());
  if (mnemonic == MoveLineType::getMnemonic() &&
      holdsCouplingLines(*getContext()))
    return MoveLineType::get(getContext());
  if (mnemonic == ProbeType::getMnemonic() && holdsCouplingLines(*getContext()))
    return ProbeType::get(getContext());
  parser.emitError(typeLoc) << "unknown  type `" << mnemonic << "` in dialect `"
                            << getNamespace() << "`";
  return {};
}

/// !pulse.coupling_line, !pulse.move_line and !pulse.probe, the types the
/// generated printer does not print: apart, so that the printer every
/// program's types go through is compiled as the generated one alone is.
[[gnu::noinline, gnu::cold]] static void
printOtherType(Type type, DialectAsmPrinter &printer) {
  if (isa<CouplingLineType>(type))
    printer << CouplingLineType::getMnemonic();
  else if (isa<MoveLineType>(type))
    printer << MoveLineType::getMnemonic();
  else if (isa<ProbeType>(type))
    printer << ProbeType::getMnemonic();
}

/// A type of the dialect: the generated printer's, then
/// !pulse.coupling_line, !pulse.move_line or !pulse.probe. Every program's
/// types are printed here, and what the compiler inlines of the generated
/// printer moves with the code around it: flattened, each type's mnemonic is
/// written inline, whatever else this file holds.
[[gnu::flatten]] void
PulseDialect::printType(Type type, DialectAsmPrinter &printer) const {
  if (succeeded(generatedTypePrinter(type, printer)))
    return;
  printOtherType(type, printer);
}

namespace {
template <typename... Ts>
struct List {};
} // namespace

void PulseDialect::initialize() {
  registerAttributes();
  // Every type and op but those of coupling lines and move lines, and
  // pulse.probe, pulse.acquire, !pulse.probe and pulse.derivative, which a
  // context registers only for a program that holds one
  // (registerCouplingLines): a context for programs without one registers
  // what it did before they existed. (Their types are not among the
  // generated ones.)
  addTypes<
#define GET_TYPEDEF_LIST
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.cpp.inc"
      >();
  [this]<typename... Types>(List<Types...>) {
    static_assert(sizeof...(Types) == std::tuple_size_v<decltype(parsedTypes)>);
    size_t k = 0;
    ((parsedTypes[k++] = {Types::getMnemonic(), Types::get(getContext())}),
     ...);
  }(List<
#define GET_TYPEDEF_LIST
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.cpp.inc"
      >{});
  [this]<typename... Ops>(List<Ops...>) {
    ((std::is_same_v<Ops, GetCouplingLineOp> ||
              std::is_same_v<Ops, DriveBasebandOp> ||
              std::is_same_v<Ops, GetMoveLineOp> ||
              std::is_same_v<Ops, MoveOp> || std::is_same_v<Ops, ProbeOp> ||
              std::is_same_v<Ops, AcquireOp> ||
              std::is_same_v<Ops, PulseDerivativeOp>
          ? void()
          : addOperations<Ops>()),
     ...);
  }(List<
#define GET_OP_LIST
#include "cudaq-pulse/Dialect/Pulse/PulseOps.cpp.inc"
      >{});
  addOperations<CallOp>();
  addOperations<LeaveIfOp>();
  attachReadoutMeasurement(*getContext());
  nameState = makeNameState();
}

// PulseDialect::addCouplingLines is in CouplingLinesDialect.cpp: the models
// of its ops are made there, so that this file makes those of the other ops
// as it did before they existed.

bool isTimedValueType(mlir::Type type) {
  return isa<DriveLineType, ReadoutLineType, MoveLineType, CouplingLineType,
             ToneType, MeasurementType, ProbeType>(type) ||
         type.getDialect().getNamespace() == "classical";
}

bool holdsCouplingLines(mlir::MLIRContext &context) {
  return context.isOperationRegistered(GetCouplingLineOp::getOperationName());
}

void registerCouplingLines(mlir::MLIRContext &context) {
  if (!holdsCouplingLines(context))
    context.getOrLoadDialect<PulseDialect>()->addCouplingLines();
  // The complex numbers of a pulse.scale's complex factor, which the rarer
  // programs these contexts are made for hold; every other context goes
  // without loading the dialect.
  context.getOrLoadDialect<mlir::complex::ComplexDialect>();
}

void addCouplingLinesExtension(mlir::DialectRegistry &registry) {
  registry.insert<mlir::complex::ComplexDialect>();
  registry.addExtension(+[](mlir::MLIRContext *, PulseDialect *dialect) {
    dialect->addCouplingLines();
  });
}

} // namespace pulse
