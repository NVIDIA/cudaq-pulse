// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "Module.h"
#include "Diagnostics.h"
#include "Packed.h"
#include "PassPipeline.h"
#include "cudaq-pulse/Transforms/Passes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIfOp.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include <stdexcept>

namespace cudaq_pulse {

std::string printModule(mlir::ModuleOp module, PrintVerification verification) {
  std::string result;
  llvm::raw_string_ostream output(result);
  mlir::OpPrintingFlags flags;
  // The printer verifies a module first, to print an invalid one in generic
  // form. A module verified since its last change can use the custom form.
  if (verification != PrintVerification::Automatic) {
    if (verification == PrintVerification::RecheckVerified &&
        mlir::failed(mlir::verify(module)))
      throw std::runtime_error(
          "print: a module noted as verified does not verify");
    flags.assumeVerified();
  }
  module.print(output, flags);
  return result;
}

void addLowerSelectsPass(mlir::PassManager &pm,
                         llvm::ArrayRef<std::string> runtime) {
  pm.addNestedPass<mlir::func::FuncOp>(
      pulse::createPulseLowerSelectsPass(runtime));
}

bool runLowerSelectsPass(mlir::PassManager &pm, mlir::ModuleOp module,
                         bool &runsAtRuntime) {
  runPipeline(pm, module, "lowering selects failed");
  bool kept = false, runTime = false;
  module.walk([&](mlir::Operation *op) {
    if (mlir::isa<mlir::arith::SelectOp>(op)) {
      kept = true;
      return mlir::WalkResult::interrupt();
    }
    if (mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                  pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op))
      runTime |= op->getParentOfType<mlir::scf::IfOp>() != nullptr;
    else if (mlir::isa<classical::SubmitOp>(op))
      runTime = true;
    else if (mlir::isa<mlir::scf::IfOp>(op))
      runTime |= llvm::any_of(op->getResultTypes(), yieldsValue);
    return mlir::WalkResult::advance();
  });
  runsAtRuntime = kept || runTime;
  return kept;
}

void mergeModuleAttributes(mlir::ModuleOp module, mlir::Attribute attribute) {
  auto entries = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(attribute);
  if (!entries)
    throw std::invalid_argument("expected an MLIR dictionary attribute");
  // An attribute is uniqued. Values the module already holds require no write.
  for (mlir::NamedAttribute entry : entries)
    if (module->getAttr(entry.getName()) != entry.getValue())
      module->setAttr(entry.getName(), entry.getValue());
}

std::string writeModuleBytecode(mlir::ModuleOp module, const char *producer) {
  std::string bytes;
  llvm::raw_string_ostream output(bytes);
  if (mlir::failed(mlir::writeBytecodeToFile(
          module, output, mlir::BytecodeWriterConfig(producer))))
    throw std::runtime_error("cannot write the module as bytecode");
  return bytes;
}

void checkProgramLimits(mlir::ModuleOp module, int64_t readoutLatency) {
  DiagnosticCollector diagnostics(module.getContext());
  if (mlir::failed(pulse::checkScheduledLimits(module, readoutLatency)))
    diagnostics.fail("pulse scheduling failed");
}

void dropModuleArguments(mlir::func::FuncOp funcOp) {
  auto &entryBlock = funcOp.getBody().front();
  while (entryBlock.getNumArguments() > 0)
    entryBlock.eraseArgument(entryBlock.getNumArguments() - 1);
  funcOp.setType(mlir::FunctionType::get(funcOp.getContext(), {}, {}));
  if (funcOp.getArgAttrsAttr())
    funcOp.removeArgAttrsAttr();
}

mlir::OwningOpRef<mlir::ModuleOp>
bindModuleValues(mlir::ModuleOp module, llvm::ArrayRef<double> f64_args,
                 const std::map<int64_t, std::vector<double>> &samples) {
  auto owning = mlir::OwningOpRef<mlir::ModuleOp>(module.clone());
  auto funcOp = owning->lookupSymbol<mlir::func::FuncOp>("main");
  if (!funcOp || funcOp.isExternal())
    throw std::runtime_error("with_values: no 'main' func in module");
  mlir::Block &entryBlock = funcOp.getBody().front();
  // One f64 per value, and for a waveform value its samples (`samples`,
  // by argument; its f64 is not read).
  if (entryBlock.getNumArguments() != f64_args.size() ||
      !llvm::all_of(
          llvm::enumerate(entryBlock.getArgumentTypes()), [&](auto indexed) {
            auto [index, type] = indexed;
            return type.isF64() || (mlir::isa<pulse::WaveformType>(type) &&
                                    samples.count(static_cast<int64_t>(index)));
          }))
    throw std::invalid_argument(
        "with_values: main takes other arguments than one f64 or one "
        "waveform's samples per value");
  mlir::OpBuilder builder(module.getContext());
  builder.setInsertionPointToStart(&entryBlock);
  for (auto [index, arg, value] :
       llvm::enumerate(entryBlock.getArguments(), f64_args)) {
    if (mlir::isa<pulse::WaveformType>(arg.getType())) {
      const std::vector<double> &given =
          samples.at(static_cast<int64_t>(index));
      llvm::SmallVector<mlir::Attribute> numbers;
      numbers.reserve(given.size());
      for (double sample : given)
        numbers.push_back(builder.getF64FloatAttr(sample));
      auto made = pulse::CustomSamplesOp::create(
          builder, funcOp.getLoc(), arg.getType(),
          builder.getArrayAttr(numbers), mlir::DenseI64ArrayAttr());
      arg.replaceAllUsesWith(made.getResult());
      continue;
    }
    arg.replaceAllUsesWith(mlir::arith::ConstantFloatOp::create(
        builder, funcOp.getLoc(), builder.getF64Type(), llvm::APFloat(value)));
  }
  dropModuleArguments(funcOp);
  return owning;
}

} // namespace cudaq_pulse
