// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "Lowering.h"
#include "ContextDialects.h"
#include "Errors.h"
#include "Loader.h"
#include "Module.h"
#include "PassPipeline.h"
#include "cudaq-pulse/Transforms/Passes.h"
#include "llvm/ADT/STLExtras.h"
#ifndef __EMSCRIPTEN__
#include "cudaq-pulse/Dialect/CuDensityMat/CuDensityMatDialect.h.inc"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#endif
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#include "cudaq-pulse/Dialect/QOp/QOpDialect.h.inc"

#include "cudaq-pulse/Analysis/Variant.h"
#include "cudaq-pulse/Dialect/Pulse/CouplingLines.h"

#include <memory>
#include <stdexcept>

namespace cudaq_pulse {

mlir::DialectRegistry loweringDialectRegistry() {
  mlir::DialectRegistry registry;
  registry.insert<pulse::PulseDialect>();
  registry.insert<classical::ClassicalDialect>();
  registry.insert<qop::QOpDialect>();
#ifndef __EMSCRIPTEN__
  registry.insert<cudm::CuDensityMatDialect>();
#endif
  registry.insert<mlir::arith::ArithDialect>();
  registry.insert<mlir::func::FuncDialect>();
  registry.insert<mlir::scf::SCFDialect>();
  registry.insert<mlir::ub::UBDialect>();
#ifndef __EMSCRIPTEN__
  registry.insert<mlir::LLVM::LLVMDialect>();
#endif
  return registry;
}

void registerCouplingLinesFor(const std::string &text,
                              mlir::MLIRContext &context) {
  if (pulse::namesRegisteredApart(text)) [[unlikely]]
    pulse::registerCouplingLines(context);
}

#ifndef __EMSCRIPTEN__
void addPulseLoweringPasses(mlir::PassManager &passes) {
  passes.addPass(pulse::createPulseToQOpPass());
  passes.addPass(qop::createQOpToCuDensityMatPass());
  addCuDensityMatLLVMPasses(passes);
}

void addCuDensityMatLLVMPasses(mlir::PassManager &passes) {
  passes.addPass(cudm::createCuDensityMatToLLVMPass());
  passes.addPass(mlir::createCanonicalizerPass());
  passes.addPass(mlir::createArithToLLVMConversionPass());
  passes.addPass(mlir::createConvertFuncToLLVMPass());
  passes.addPass(mlir::createReconcileUnrealizedCastsPass());
}
#endif

namespace {

std::string lowerText(const std::string &text,
                      const mlir::DialectRegistry &registry,
                      const char *parseError, const char *passError,
                      std::unique_ptr<mlir::Pass> (*createPass)(),
                      bool registerLineOps) {
  // The context is owned by this call. No module or manager survives it.
  mlir::MLIRContext context(mlir::MLIRContext::Threading::DISABLED);
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();
  if (registerLineOps)
    registerCouplingLinesFor(text, context);
  auto module = parseModule(text, &context, parseError);
  mlir::PassManager passes(&context);
  passes.addPass(createPass());
  runPipeline(passes, *module, passError);
  return printModule(*module);
}

} // namespace

std::string lowerPulseToQOpText(const std::string &text,
                                const mlir::DialectRegistry &registry) {
  return lowerText(text, registry, "Failed to parse pulse MLIR text",
                   "pulse-to-qop pass failed", pulse::createPulseToQOpPass,
                   /*registerLineOps=*/true);
}

#ifndef __EMSCRIPTEN__
std::string lowerQOpToCuDensityMatText(const std::string &text,
                                       const mlir::DialectRegistry &registry) {
  return lowerText(text, registry, "Failed to parse qop MLIR text",
                   "qop-to-cudm pass failed", qop::createQOpToCuDensityMatPass,
                   /*registerLineOps=*/false);
}
#endif

[[gnu::noinline,
  gnu::cold]] void refuseSimulatedCouplingLines(mlir::ModuleOp module) {
  if (pulse::holdsCouplingLine(module)) [[unlikely]]
    throw Unsupported(pulse::kNoOperatorProgram);
}

#ifndef __EMSCRIPTEN__
std::string lowerPulseToLLVMText(mlir::ModuleOp module,
                                 bool checkCouplingLines) {
  if (checkCouplingLines) [[unlikely]]
    refuseSimulatedCouplingLines(module);
  auto lowered = copyForLowering(module, loweringDialectRegistry);
  mlir::PassManager passes(lowered->getContext());
  addPulseLoweringPasses(passes);
  runPipeline(passes, *lowered, "MLIR full lowering pipeline failed");
  return printModule(*lowered);
}
#endif

void requireBoundLoweringInputs(mlir::ModuleOp module) {
  auto main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main)
    return; // The lowering's diagnostic names the missing entry.
  if (llvm::any_of(main.getArgumentTypes(), [](mlir::Type type) {
        return !mlir::isa<pulse::QuditType>(type);
      }))
    throw std::invalid_argument(
        "the module has float parameters; give their values before lowering");
  if (main.getNumArguments() != 0)
    throw std::invalid_argument(
        "the module has runtime qudits; lower it with handles first");
}

} // namespace cudaq_pulse
