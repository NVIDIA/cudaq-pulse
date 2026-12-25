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
#include "mlir/Transforms/Passes.h"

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
  if (mlir::succeeded(pulse::checkScheduledLimits(module, readoutLatency)))
    return;
  try {
    diagnostics.fail("pulse scheduling failed");
  } catch (const std::runtime_error &error) {
    throw ProgramLimitError(error.what());
  }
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

void bindRuntimeQudits(mlir::ModuleOp module,
                       const RuntimeQuditPlacement &placement) {
  auto funcOp = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!funcOp || funcOp.isExternal())
    throw std::runtime_error("specialize: no 'main' function body in module");
  auto &entryBlock = funcOp.getBody().front();
  mlir::OpBuilder builder(module.getContext());
  builder.setInsertionPointToStart(&entryBlock);
  int64_t n = 0;
  if (auto attr = module->getAttrOfType<mlir::IntegerAttr>("pulse.qudit_count"))
    n = attr.getInt();
  // The names each line fetch is given, uniqued once, at the first.
  mlir::StringAttr frequencyName, slotName;
  for (unsigned i = 0; i < entryBlock.getNumArguments(); ++i) {
    auto slot = funcOp.getArgAttrOfType<mlir::IntegerAttr>(i, "pulse.slot");
    if (!slot)
      continue;
    int64_t k = slot.getInt();
    if (k < 0 || static_cast<size_t>(k) >= placement.carriers.size())
      throw std::invalid_argument("specialize: no carrier for slot " +
                                  std::to_string(k));
    int64_t carrier = placement.carriers[k];
    if (carrier < 0 ||
        static_cast<size_t>(carrier) >= placement.driveFrequencies.size())
      throw std::invalid_argument("specialize: carrier " +
                                  std::to_string(carrier) +
                                  " has no frequency");
    n = std::max(n, carrier + 1);
    auto arg = entryBlock.getArgument(i);
    if (!mlir::isa<pulse::QuditType>(arg.getType()))
      throw std::invalid_argument("specialize: pulse.slot must name a qudit");
    if (arg.use_empty())
      continue;
    auto qubit = builder.getI64IntegerAttr(carrier);
    auto frequency =
        builder.getF64FloatAttr(placement.driveFrequencies[carrier]);
    auto readoutFrequency =
        static_cast<size_t>(carrier) < placement.readoutFrequencies.size()
            ? builder.getF64FloatAttr(placement.readoutFrequencies[carrier])
            : frequency;
    for (mlir::Operation *user : arg.getUsers())
      if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(user)) {
        if (!frequencyName) {
          frequencyName = builder.getStringAttr("frequency_hz");
          slotName = builder.getStringAttr("pulse.slot");
        }
        // Both set at once: one dictionary made, not two.
        mlir::NamedAttrList attrs(user->getDiscardableAttrDictionary());
        attrs.set(frequencyName, mlir::isa<pulse::GetReadoutLineOp>(user)
                                     ? readoutFrequency
                                     : frequency);
        attrs.set(slotName, slot);
        user->setDiscardableAttrs(attrs.getDictionary(module.getContext()));
      }
    auto alloc = pulse::QuditAllocOp::create(
        builder, funcOp.getLoc(), pulse::QuditType::get(module.getContext()),
        qubit);
    arg.replaceAllUsesWith(alloc.getResult());
  }
  if (n < 0 || static_cast<size_t>(n) > placement.driveFrequencies.size())
    throw std::invalid_argument("specialize: missing static qudit frequencies");
  module->setAttr("pulse.qudit_count", builder.getI64IntegerAttr(n));
  module->setAttr(pulse::kQuantumSystemAttr,
                  pulse::quantumSystemAt(module.getContext(),
                                         placement.driveFrequencies.take_front(
                                             static_cast<size_t>(n))));
}

mlir::OwningOpRef<mlir::ModuleOp>
specializeModuleArguments(mlir::ModuleOp module, llvm::ArrayRef<double> floats,
                          llvm::ArrayRef<int64_t> integers, bool verify,
                          const RuntimeQuditPlacement *placement) {
  auto copy = mlir::OwningOpRef<mlir::ModuleOp>(module.clone());
  auto main = copy->lookupSymbol<mlir::func::FuncOp>("main");
  if (!main || main.isExternal())
    throw std::invalid_argument("specialize: expected a main function body");

  if (placement)
    bindRuntimeQudits(*copy, *placement);
  auto &entry = main.getBody().front();
  mlir::OpBuilder builder(module.getContext());
  builder.setInsertionPointToStart(&entry);
  size_t floatIndex = 0;
  size_t integerIndex = 0;
  for (auto argument : entry.getArguments()) {
    if (placement && mlir::isa<pulse::QuditType>(argument.getType()) &&
        argument.use_empty())
      continue;
    mlir::Value constant;
    if (argument.getType().isF64() && floatIndex < floats.size()) {
      constant = mlir::arith::ConstantFloatOp::create(
          builder, main.getLoc(), builder.getF64Type(),
          llvm::APFloat(floats[floatIndex++]));
    } else if (argument.getType().isInteger(64) &&
               integerIndex < integers.size()) {
      constant = mlir::arith::ConstantIntOp::create(
          builder, main.getLoc(), integers[integerIndex++], 64);
    } else {
      throw std::invalid_argument(
          "specialize: missing or unsupported argument");
    }
    argument.replaceAllUsesWith(constant);
  }
  if (floatIndex != floats.size() || integerIndex != integers.size())
    throw std::invalid_argument("specialize: too many arguments");

  if (mlir::failed(
          main.eraseArguments(llvm::BitVector(entry.getNumArguments(), true))))
    throw std::runtime_error("specialize: could not remove bound arguments");
  mlir::PassManager canonicalizer(module.getContext());
  canonicalizer.addPass(mlir::createCanonicalizerPass());
  runPipelineVerifyingOnce(canonicalizer, *copy,
                           "specialize: canonicalization failed", verify);
  return copy;
}

} // namespace cudaq_pulse
