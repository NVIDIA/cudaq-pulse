// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/module.h"
#include "cudaq-pulse-c/schema.h"

#include "Contexts.h"
#include "Handle.h"
#include "Loader.h"
#include "Lowering.h"
#include "Module.h"
#include "Packed.h"
#include "PassPipeline.h"
#include "Schedule.h"
#include "Status.h"
#include "cudaq-pulse/Dialect/Simulation/Simulation.h"
#include "cudaq-pulse/Transforms/Passes.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

using namespace cudaq_pulse;

struct cqp_context_s {
  std::mutex mutex;
  std::shared_ptr<mlir::MLIRContext> context = SharedContextPool::acquire();
  std::unique_ptr<mlir::OpBuilder> builder =
      std::make_unique<mlir::OpBuilder>(context.get());
};

namespace {

template <typename T>
T &require(T *value, const char *name) {
  if (!value)
    throw std::invalid_argument(std::string(name) + " must be provided");
  return *value;
}

template <typename T>
std::span<const T> inputSpan(const T *data, size_t count, const char *name) {
  if (!count)
    return {};
  return {&require(data, name), count};
}

std::vector<std::string> strings(const char *const *data, size_t count,
                                 const char *name) {
  auto source = inputSpan(data, count, name);
  std::vector<std::string> result;
  result.reserve(source.size());
  for (const char *value : source) {
    require(value, name);
    result.emplace_back(value);
  }
  return result;
}

void giveBuffer(const std::string &text, cqp_buffer &result) {
  auto data = std::make_unique<char[]>(text.size() + 1);
  std::memcpy(data.get(), text.data(), text.size());
  data[text.size()] = '\0';
  result = {data.release(), text.size()};
}

cqp_module derivedModule(cqp_module_s &source,
                         mlir::OwningOpRef<mlir::ModuleOp> module) {
  DecodedModule decoded;
  decoded.module = std::move(module);
  decoded.runTime = source.decoded.runTime;
  decoded.loops = source.decoded.loops;
  decoded.kernelCalls = source.decoded.kernelCalls;
  auto result =
      std::make_unique<cqp_module_s>(source.context, std::move(decoded));
  result->readBytes = source.readBytes;
  result->pendingDefinitions = source.pendingDefinitions;
  result->rewrites = source.rewrites;
  result->rewritePatterns = source.rewritePatterns;
  return result.release();
}

void scheduleDefinitions(cqp_module_s &handle,
                         const cqp_schedule_options &options) {
  const auto &pending = handle.pendingDefinitions;
  if (!pending)
    throw Unsupported("definition calls require their resolved native callees");
  auto candidate =
      mlir::OwningOpRef<mlir::ModuleOp>(handle.decoded.module->clone());
  if (resolveDefinitionsIn(*candidate, pending->definitions, "main",
                           pending->lines))
    loader::retimeCalls(*candidate);
  if (auto main = candidate->lookupSymbol<mlir::func::FuncOp>("main"))
    main->setAttr("pulse.loaded_entry",
                  mlir::StringAttr::get(handle.context.get(), "main"));
  auto limits = (*candidate)->removeAttr("pulse.program_limits");
  scheduleModuleCalls(*candidate, options.policy, options.max_drives,
                      options.max_readouts, options.readout_latency,
                      options.switch_penalty);
  loader::writeCalls(handle.context.get(), *candidate);
  pulse::markFrameUpdates(*candidate);
  mlir::PassManager verify(handle.context.get());
  verify.addPass(pulse::createPulseVerifyPass());
  runPipelineVerifyingOnce(verify, *candidate, "pulse verification failed",
                           false);
  if (limits) {
    (*candidate)->setAttr("pulse.program_limits", limits);
    checkProgramLimits(*candidate, options.readout_latency);
  }
  handle.decoded.module = std::move(candidate);
  handle.decoded.kernelCalls = false;
  handle.pendingDefinitions.reset();
}
} // namespace

cqp_status cqp_context_acquire(cqp_context *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    registerContextForkHandlers();
    result = new cqp_context_s;
  });
}

void cqp_context_release(cqp_context context) {
  capi::resetError();
  delete context;
}

cqp_status cqp_module_build_packed(cqp_context context, const int64_t *words,
                                   size_t word_count,
                                   const cqp_build_inputs *inputs,
                                   cqp_module *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    auto &lease = require(context, "context");
    auto &input = require(inputs, "inputs");
    if (input.size < sizeof(input))
      throw capi::AbiError(
          "cqp_build_inputs is smaller than this ABI requires");
    if (input.schema_major != CQP_PACKED_SCHEMA_MAJOR ||
        input.schema_minor > CQP_PACKED_SCHEMA_MINOR)
      throw capi::AbiError("unsupported packed schema version");
    if (word_count > static_cast<size_t>(std::numeric_limits<int64_t>::max()))
      throw std::invalid_argument("the packed stream is too long");
    if (input.qudit_count < 0 || input.slot_count < 0 ||
        !(input.clock_ghz > 0) || !std::isfinite(input.clock_ghz))
      throw std::invalid_argument(
          "invalid qudit or slot count or program clock");
    if (input.flags & ~CQP_BUILD_DEFINITION_CALLS)
      throw std::invalid_argument("unknown packed build flags");
    const auto stream = inputSpan(words, word_count, "words");
    const auto names =
        strings(input.param_names, input.param_count, "param_names");
    const auto types =
        strings(input.param_types, input.param_count, "param_types");
    auto qubit =
        inputSpan(input.qubit_freqs, input.qubit_freq_count, "qubit_freqs");
    auto readout = inputSpan(input.readout_freqs, input.readout_freq_count,
                             "readout_freqs");
    auto lost =
        inputSpan(input.lost_lines, input.lost_line_count, "lost_lines");
    PackedInputs packed{input.clock_ghz,
                        input.qudit_count,
                        qubit,
                        names,
                        types,
                        input.name ? input.name : "main",
                        input.slot_count,
                        input.readout_freqs ? std::optional{readout}
                                            : std::nullopt,
                        lost,
                        (input.flags & CQP_BUILD_DEFINITION_CALLS) != 0};
    std::lock_guard guard(lease.mutex);
    auto count = static_cast<int64_t>(word_count);
    SharedContextPool::charge(lease.context.get(), count);
    auto decoded = decodePacked(*lease.builder, stream, packed);
    if (decoded.retry == PackedRetry::Simulation) {
      auto simulation = SimulationContextPool::acquire(count);
      auto builder = std::make_unique<mlir::OpBuilder>(simulation.get());
      lease.builder = std::move(builder);
      lease.context = std::move(simulation);
      decoded = decodePacked(*lease.builder, stream, packed);
    }
    auto moduleContext = lease.context;
    if (decoded.retry == PackedRetry::Coupling) {
      if (!pulse::holdsCouplingLines(*moduleContext))
        moduleContext = SharedContextPool::acquireCoupled();
      if (!moduleContext->getLoadedDialect<simulation::SimulationDialect>() &&
          packedHasExpectation(stream))
        moduleContext = SimulationContextPool::acquire(count);
      mlir::OpBuilder builder(moduleContext.get());
      decoded = decodePackedCoupled(builder, stream, packed);
    }
    if (!decoded.module)
      throw std::runtime_error("the packed decoder did not produce a module");
    result = new cqp_module_s(std::move(moduleContext), std::move(decoded));
  });
}

cqp_status cqp_module_set_attributes(cqp_module module, const char *attr_dict) {
  return capi::protect([&] {
    auto &handle = require(module, "module");
    require(attr_dict, "attr_dict");
    std::lock_guard guard(handle.mutex);
    mergeModuleAttributes(
        *handle.decoded.module,
        ContextStore::parsed(handle.context.get(), attr_dict));
  });
}

cqp_status cqp_module_run_passes(cqp_module module, const char *const *passes,
                                 size_t count) {
  return capi::protect([&] {
    auto &handle = require(module, "module");
    auto pipeline = strings(passes, count, "passes");
    std::lock_guard guard(handle.mutex);
    if (handle.decoded.kernelCalls && std::erase(pipeline, "pulse-verify") &&
        pipeline.empty())
      return;
    auto cached = ContextStore::takePipeline(handle.context.get(), pipeline);
    bool build = !cached;
    if (build)
      cached = std::make_unique<mlir::PassManager>(
          handle.context.get(), mlir::ModuleOp::getOperationName(),
          mlir::OpPassManager::Nesting::Implicit);
    configurePassPipeline(*cached, pipeline, build, handle.rewrites,
                          handle.rewritePatterns);
    runPipelineVerifyingOnce(*cached, *handle.decoded.module,
                             "MLIR pass pipeline failed",
                             !handle.decoded.kernelCalls);
    ContextStore::keepPipeline(handle.context.get(), std::move(pipeline),
                               std::move(cached));
  });
}

cqp_status cqp_module_print(cqp_module module, cqp_ir_level level,
                            cqp_buffer *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = {};
    auto &handle = require(module, "module");
    std::lock_guard guard(handle.mutex);
    auto ir = *handle.decoded.module;
    if (level == CQP_IR_PULSE) {
      giveBuffer(printModule(ir), result);
      return;
    }
    requireBoundLoweringInputs(ir);
    switch (level) {
    case CQP_IR_QOP:
    case CQP_IR_CUDM: {
      auto registry = loweringDialectRegistry();
      auto qop = lowerPulseToQOpText(printModule(ir), registry);
      giveBuffer(
          level == CQP_IR_QOP ? qop : lowerQOpToCuDensityMatText(qop, registry),
          result);
      return;
    }
    case CQP_IR_LLVM:
      giveBuffer(lowerPulseToLLVMText(ir), result);
      return;
    case CQP_IR_PULSE:
      break;
    }
    throw std::invalid_argument("unknown IR level");
  });
}

cqp_status cqp_module_lower_selects(cqp_module module, const char *const *kinds,
                                    size_t count, int *kept) {
  return capi::protect([&] {
    auto &result = require(kept, "kept");
    result = 0;
    auto &handle = require(module, "module");
    auto runtime = strings(kinds, count, "kinds");
    std::lock_guard guard(handle.mutex);
    mlir::PassManager manager(handle.context.get());
    addLowerSelectsPass(manager, runtime);
    result = runLowerSelectsPass(manager, *handle.decoded.module,
                                 handle.decoded.runTime);
  });
}

cqp_status cqp_module_schedule(cqp_module module,
                               const cqp_schedule_options *options) {
  return capi::protect([&] {
    auto &handle = require(module, "module");
    auto &opts = require(options, "options");
    if (opts.size < sizeof(opts))
      throw capi::AbiError(
          "cqp_schedule_options is smaller than this ABI requires");
    require(opts.policy, "policy");
    std::lock_guard guard(handle.mutex);
    auto ir = *handle.decoded.module;
    if (handle.decoded.kernelCalls) {
      scheduleDefinitions(handle, opts);
      return;
    }
    auto settings = schedulePipelineOptions(
        ir, opts.policy, opts.max_drives, opts.max_readouts,
        opts.readout_latency, opts.switch_penalty, true);
    auto passes = ContextStore::take(handle.context.get(), settings);
    if (!passes) {
      passes = std::make_unique<mlir::PassManager>(handle.context.get());
      addSchedulePasses(*passes, settings);
    }
    runPipelineVerifyingOnce(*passes, ir, "pulse scheduling failed", true);
    ContextStore::keep(handle.context.get(), std::move(settings),
                       std::move(passes));
  });
}

cqp_status cqp_module_check_program_limits(cqp_module module,
                                           int64_t readout_latency) {
  return capi::protect([&] {
    auto &handle = require(module, "module");
    std::lock_guard guard(handle.mutex);
    checkProgramLimits(*handle.decoded.module, readout_latency);
  });
}

cqp_status cqp_module_serialize(cqp_module module, cqp_buffer *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = {};
    auto &handle = require(module, "module");
    std::lock_guard guard(handle.mutex);
    const bool coupled = pulse::holdsCouplingLines(*handle.context) ||
                         handle.context->getLoadedDialect("complex") != nullptr;
    giveBuffer(writeModuleBytecode(*handle.decoded.module,
                                   coupled ? kCoupledBytecodeProducer
                                           : kBytecodeProducer),
               result);
  });
}

cqp_status cqp_module_bind(cqp_module module, const double *values,
                           size_t count, cqp_module *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    auto &handle = require(module, "module");
    auto span = inputSpan(values, count, "values");
    std::lock_guard guard(handle.mutex);
    result =
        derivedModule(handle, bindModuleValues(*handle.decoded.module,
                                               {span.data(), span.size()}));
  });
}

cqp_status cqp_module_specialize(cqp_module module, cqp_span_f64 floats,
                                 cqp_span_i64 integers, cqp_module *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    auto &handle = require(module, "module");
    const auto real = inputSpan(floats.data, floats.size, "floating values");
    const auto integer =
        inputSpan(integers.data, integers.size, "integer values");
    std::lock_guard guard(handle.mutex);
    result = derivedModule(
        handle, specializeNumericArguments(*handle.decoded.module,
                                           {real.data(), real.size()},
                                           {integer.data(), integer.size()},
                                           !handle.decoded.kernelCalls));
  });
}

void cqp_module_free(cqp_module module) {
  capi::resetError();
  delete module;
}

void cqp_buffer_free(cqp_buffer buffer) {
  capi::resetError();
  delete[] static_cast<const char *>(buffer.data);
}
