// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/gpu.h"

#include "ContextDialects.h"
#include "GpuRuntime.h"
#include "Handle.h"
#include "Jit.h"
#include "Lowering.h"
#include "PassPipeline.h"
#include "SimulationOptions.h"
#include "Status.h"
#include "cudaq-pulse/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

using namespace cudaq_pulse;

namespace {

struct Shape {
  size_t dimension;
  size_t cells;
  int64_t bytes;
};

static_assert(sizeof(cqp_complex_f64) == 2 * sizeof(double));

Shape densityShape(mlir::ModuleOp module) {
  mlir::DenseI64ArrayAttr modes;
  module.walk([&](mlir::Operation *op) {
    if (op->getName().getStringRef() != "cudm.create_state")
      return mlir::WalkResult::advance();
    modes = op->getAttrOfType<mlir::DenseI64ArrayAttr>("mode_extents");
    return mlir::WalkResult::interrupt();
  });
  if (!modes || modes.empty())
    throw InvalidValue("GPU simulation has no lowered mode extents");
  size_t dim = 1;
  constexpr size_t maxBytes = std::numeric_limits<ptrdiff_t>::max();
  for (int64_t levels : modes.asArrayRef()) {
    if (levels <= 0 || static_cast<uint64_t>(levels) > maxBytes / dim)
      throw InvalidValue("GPU simulation mode extents are too large");
    dim *= static_cast<size_t>(levels);
  }
  if (dim > maxBytes / sizeof(cqp_complex_f64) / dim)
    throw InvalidValue("GPU simulation density dimensions are too large");
  return {dim, dim * dim,
          static_cast<int64_t>(dim * dim * sizeof(cqp_complex_f64))};
}

void runGpu(cqp_gpu_runtime_s &runtime, mlir::ModuleOp module,
            const cqp_cpu_program_options &options, cqp_buffer &out,
            size_t &dimension) {
  auto *context = module.getContext();
  module->setAttr("qop.mixed_state", mlir::UnitAttr::get(context));
  mlir::PassManager operators(context);
  operators.addPass(pulse::createPulseToQOpPass());
  operators.addPass(qop::createQOpToCuDensityMatPass());
  runPipeline(operators, module, "GPU operator lowering failed");
  const auto shape = densityShape(module);

  std::vector<cqp_complex_f64> initial;
  const auto &density = options.initial_density;
  if (const auto cells = capi::spanCount(density, "initial density"); cells) {
    if (cells != shape.cells)
      throw InvalidValue(
          "GPU simulation initial density does not match its modes");
    const auto input = capi::inputSpan(density.data, cells, "initial density");
    initial.resize(shape.cells);
    // cuDensityMat stores the ket index first.
    for (size_t row = 0; row < shape.dimension; ++row)
      for (size_t column = 0; column < shape.dimension; ++column) {
        auto value = input[row * shape.dimension + column];
        if (!std::isfinite(value.real) || !std::isfinite(value.imaginary))
          throw InvalidValue("GPU simulation initial density must be finite");
        initial[column * shape.dimension + row] = value;
      }
  }

  mlir::registerBuiltinDialectTranslation(*context);
  mlir::registerLLVMDialectTranslation(*context);
  mlir::PassManager llvmPasses(context);
  addCuDensityMatLLVMPasses(llvmPasses);
  runPipeline(llvmPasses, module, "GPU LLVM lowering failed");
  auto main = module.lookupSymbol<mlir::LLVM::LLVMFuncOp>("main");
  if (!main || main.isExternal() || main.getNumArguments() ||
      !mlir::isa<mlir::LLVM::LLVMVoidType>(
          main.getFunctionType().getReturnType()))
    throw InvalidValue("GPU simulation requires a concrete void main() entry");

  JITModule jit = createJITModule(module, runtime.paths);
  auto run = reinterpret_cast<void (*)()>(jit.lookup("main"));
  // Pass a readable pointer for the zero-byte reset as well.
  const cqp_complex_f64 zero{};
  const auto *data = initial.empty() ? &zero : initial.data();
  if (runtime.setInitial(data, initial.empty() ? 0 : shape.bytes, 1) !=
      CUDM_SUCCESS)
    throw WalkError(runtime.errorMessage());
  run();
  if (const char *error = runtime.lastError(); error && error[0])
    throw WalkError(error);
  if (runtime.resultSize() != shape.bytes)
    throw WalkError("cuDensityMat returned an unexpected density size");

  std::vector<cqp_complex_f64> columnMajor(shape.cells);
  if (runtime.copyResult(columnMajor.data(), shape.bytes) != CUDM_SUCCESS)
    throw WalkError(runtime.errorMessage());
  auto bytes = std::make_unique<char[]>(shape.bytes);
  for (size_t row = 0; row < shape.dimension; ++row)
    for (size_t column = 0; column < shape.dimension; ++column) {
      const auto value = columnMajor[column * shape.dimension + row];
      if (!std::isfinite(value.real) || !std::isfinite(value.imaginary))
        throw WalkError("cuDensityMat returned a non-finite density");
      const size_t offset = (row * shape.dimension + column) * sizeof(value);
      std::memcpy(bytes.get() + offset, &value, sizeof(value));
    }
  out = {bytes.release(), static_cast<size_t>(shape.bytes)};
  dimension = shape.dimension;
}
} // namespace

cqp_status cqp_module_simulate_gpu(cqp_gpu_runtime runtime, cqp_module module,
                                   const cqp_cpu_program_options *inputOptions,
                                   cqp_buffer *result, size_t *dimension) {
  return capi::protect([&] {
    if (!result || !dimension)
      throw InvalidValue(
          "GPU simulation result and dimension must be provided");
    *result = {};
    *dimension = 0;
    if (!runtime || !module || !inputOptions)
      throw InvalidValue("GPU simulation needs a runtime, module and options");
    const auto options = capi::readSimulationOptions(
        inputOptions, "unsupported GPU program simulation input layout");
    if (capi::hasFluxTunings(options))
      throw Unsupported("GPU simulation does not support sampled flux tuning");
    if (capi::hasPairControlCallbacks(options))
      throw Unsupported(
          "GPU simulation does not support coupling control callbacks");
    runtime->checkProcess();
    auto copy = [&] {
      std::lock_guard guard(module->mutex);
      return copyForLowering(*module->decoded.module, loweringDialectRegistry);
    }();
    capi::applySimulationOptions(*copy, options);
    if ((*copy)->hasAttr("pulse.operator_terms"))
      throw Unsupported(
          "GPU simulation does not support custom coupling operators");
    runGpu(*runtime, *copy, options, *result, *dimension);
  });
}
