// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "Jit.h"

#include "llvm/ExecutionEngine/Orc/Mangling.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/BuiltinOps.h"

#include <stdexcept>
#include <utility>

namespace cudaq_pulse {

JITModule::JITModule(std::unique_ptr<RuntimeLibraries> libraries,
                     std::unique_ptr<mlir::ExecutionEngine> engine,
                     std::vector<std::string> unresolved)
    : libraries_(std::move(libraries)), engine_(std::move(engine)),
      unresolved_(std::move(unresolved)) {}

JITModule::JITModule(JITModule &&) noexcept = default;
JITModule::~JITModule() = default;

uintptr_t JITModule::lookup(const std::string &name) {
  auto symbol = engine_->lookup(name);
  if (!symbol) {
    std::string message;
    llvm::raw_string_ostream os(message);
    os << symbol.takeError();
    if (!unresolved_.empty()) {
      os << "; external functions in none of the given libraries:";
      for (const std::string &external : unresolved_)
        os << " " << external;
    }
    throw std::runtime_error("JIT symbol lookup failed for '" + name +
                             "': " + message);
  }
  return reinterpret_cast<uintptr_t>(*symbol);
}

JITModule createJITModule(mlir::ModuleOp module,
                          const std::vector<std::string> &shared_libs) {
  static const bool nativeTargetReady = [] {
    return !llvm::InitializeNativeTarget() &&
           !llvm::InitializeNativeTargetAsmPrinter();
  }();
  if (!nativeTargetReady)
    throw std::runtime_error("LLVM native target initialization failed");

  auto libraries = std::make_unique<RuntimeLibraries>(shared_libs);
  std::vector<std::pair<std::string, void *>> resolved;
  std::vector<std::string> unresolved;
  module.walk([&](mlir::LLVM::LLVMFuncOp function) {
    if (!function.isExternal())
      return;
    std::string name = function.getName().str();
    if (void *address = libraries->lookup(name))
      resolved.emplace_back(std::move(name), address);
    else
      unresolved.push_back(std::move(name));
  });

  // ExecutionEngineOptions::transformer is a function_ref: the
  // std::function it refers to must outlive ExecutionEngine::create.
  auto transformer = mlir::makeOptimizingTransformer(
      /*optLevel=*/2, /*sizeLevel=*/0, /*targetMachine=*/nullptr);
  mlir::ExecutionEngineOptions options;
  options.transformer = transformer;
  auto engine = mlir::ExecutionEngine::create(module, options);
  if (!engine) {
    std::string message;
    llvm::raw_string_ostream os(message);
    os << engine.takeError();
    throw std::runtime_error("JIT compilation failed: " + message);
  }
  (*engine)->registerSymbols([&](llvm::orc::MangleAndInterner interner) {
    llvm::orc::SymbolMap symbols;
    for (const auto &[name, address] : resolved)
      symbols[interner(name)] = {llvm::orc::ExecutorAddr::fromPtr(address),
                                 llvm::JITSymbolFlags::Exported};
    return symbols;
  });
  return JITModule(std::move(libraries), std::move(*engine),
                   std::move(unresolved));
}

} // namespace cudaq_pulse
