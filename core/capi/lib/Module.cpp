// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/module.h"
#include "cudaq-pulse-c/export.h"
#include "cudaq-pulse-c/schema.h"
#include "cudaq-pulse-c/simulate.h"

#include "CheckedArithmetic.h"
#include "Contexts.h"
#include "ControllerExport.h"
#include "ControllerExportClassical.h"
#include "EventTiming.h"
#include "Handle.h"
#include "Loader.h"
#include "Lowering.h"
#include "Module.h"
#include "Packed.h"
#include "PassPipeline.h"
#include "Schedule.h"
#include "SimulationStops.h"
#include "Status.h"
#include "WithoutCouplingLines.h"
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"

#include "cudaq-pulse/Analysis/Variant.h"
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Simulation/Simulation.h"
#include "cudaq-pulse/Transforms/Passes.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/Durations.h"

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

std::optional<controller_export::SampleRatio> exportSampleRatio(double sample,
                                                                double clock) {
  if (!(sample > 0) || !std::isfinite(sample))
    throw InvalidValue("sample_rate_ghz must be positive and finite");
  double error = std::numeric_limits<double>::infinity();
  controller_export::SampleRatio best{};
  for (int64_t den = 1; den <= 10000; ++den) {
    double num = std::round((sample / clock) * static_cast<double>(den));
    if (!(num > 0 && num < 0x1p63))
      continue;
    double difference =
        std::abs((num / static_cast<double>(den)) * clock - sample);
    if (difference < error) {
      error = difference;
      best = {static_cast<int64_t>(num), den};
      if (difference == 0)
        break;
    }
  }
  if (error > 1e-9 * sample)
    throw InvalidValue(
        "sample rate has no whole-cycle ratio to the program clock");
  return best;
}

controller_export::Value::Array exportSegments(mlir::ModuleOp module) {
  using controller_export::Value;
  Value::Array segments;
  std::vector<std::optional<int64_t>> shifts;
  auto add = [&](std::string kind, int64_t line, int64_t start,
                 std::optional<int64_t> shift, int64_t before) {
    const auto index = static_cast<int64_t>(segments.size());
    Value row =
        Value::Object{{"index", Value(index)},
                      {"opened_by", Value(std::move(kind))},
                      {"line", Value(line)},
                      {"start_cycles", Value(start)},
                      {"min_shift_cycles", Value(int64_t{0})},
                      {"max_shift_cycles", shift ? Value(*shift) : Value{}}};
    if (before >= 0 && before != index - 1)
      row.set("after", Value(before));
    segments.push_back(std::move(row));
    shifts.push_back(shift);
  };
  add("start", -1, 0, 0, -1);
  if (!module->hasAttr("pulse.coupling_lines")) {
    for (auto &[kind, line, start, low, high, before] : readSegments(module)) {
      auto shift = shifts.at(static_cast<size_t>(before));
      if (shift && high >= 0)
        shift = checkedAdd(*shift, high - low);
      else
        shift.reset();
      auto actualStart = checkedAdd(start, low);
      if (!actualStart)
        throw InvalidValue("segment start is outside the supported range");
      add(std::move(kind), line, *actualStart, shift, before);
    }
  }
  return segments;
}

controller_export::Value
exportMetadata(mlir::ModuleOp module, const char *systemName,
               const char *schedule, controller_export::Value sampleRate,
               std::span<const double> depletion, bool compact) {
  using controller_export::Value;
  Value metadata = Value::Object{
      {"quantum_system", Value(systemName)},
      {"clock_ghz", Value(pulse::clockGHz(module))},
      {"sample_rate_ghz", std::move(sampleRate)},
      {"schedule", Value(schedule)},
      {"segments", exportSegments(module)},
      {"calls", Value::Array{}},
      {"links", Value::Object{}},
      {"manifest", Value::Object{{"format", "cudaq-pulse.call-manifest/1"},
                                 {"functions", Value::Array{}}}},
      {compact ? "controller" : "limits", Value{}}};
  controller_export::addClassicalData(module, metadata, depletion);
  return metadata;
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

mlir::func::FuncOp flatIdleMain(mlir::ModuleOp module) {
  auto main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main || !main.getBody().hasOneBlock() || main.getNumArguments())
    throw Unsupported("idle fills need a fixed program with one entry block");
  for (auto &op : main.getBody().front())
    if (op.getNumRegions() || mlir::isa<pulse::CallOp>(op))
      throw Unsupported(
          "idle fills need a flat schedule without retained calls");
  return main;
}

/// Linear values in a fixed block have one next consumer. A sync's effective
/// time is the latest end of its inputs, even though sync has no timing fields.
class IdleLineTimes {
public:
  explicit IdleLineTimes(mlir::Block &block) {
    for (auto &op : block) {
      if (auto sync = mlir::dyn_cast<pulse::SyncOp>(op)) {
        int64_t at = 0;
        for (auto input : sync->getOperands())
          at = std::max(at, ends.lookup(input));
        times[&op] = {at, at};
      } else if (auto start = pulse::startCycles(&op)) {
        auto end = checkedAdd(*start, pulse::durationCycles(&op).value_or(0));
        if (!end)
          throw InvalidValue(
              "idle fill encountered a time outside the cycle range");
        times[&op] = {*start, *end};
      }
      for (auto result : op.getResults())
        ends[result] = times.lookup(&op).second;
    }
  }

  std::pair<int64_t, int64_t> operator()(mlir::Operation *op) const {
    auto found = times.find(op);
    if (found == times.end())
      throw Unsupported("idle fill encountered an untimed line or tone use");
    return found->second;
  }

private:
  llvm::DenseMap<mlir::Value, int64_t> ends;
  llvm::DenseMap<mlir::Operation *, std::pair<int64_t, int64_t>> times;
};

mlir::OpOperand *nextIdleUse(mlir::Value value) {
  if (value.use_empty())
    return nullptr;
  if (!value.hasOneUse())
    throw Unsupported("idle fills need linear drive-line and tone values");
  return &*value.use_begin();
}

mlir::Value nextIdleValue(mlir::OpOperand &use) {
  auto *op = use.getOwner();
  if (mlir::isa<pulse::SyncOp>(op))
    return op->getResult(use.getOperandNumber());
  mlir::Value next;
  for (mlir::Value result : op->getResults()) {
    if (result.getType() != use.get().getType())
      continue;
    if (next)
      throw Unsupported("idle fills need a unique updated line and tone");
    next = result;
  }
  if (!next)
    throw Unsupported("idle fill cannot follow this line or tone operation");
  return next;
}

mlir::Value cloneIdleWaveform(mlir::OpBuilder &builder,
                              mlir::IRMapping &mapping, mlir::Value waveform) {
  llvm::SmallVector<mlir::Value> pending{waveform};
  while (!pending.empty()) {
    const auto value = pending.back();
    if (mapping.contains(value)) {
      pending.pop_back();
      continue;
    }
    auto *producer = value.getDefiningOp();
    if (!producer || producer->getNumRegions() || !mlir::isPure(producer))
      throw Unsupported("the idle waveform is not a closed pure expression");
    auto inputs = producer->getOperands();
    auto missing = llvm::find_if(
        inputs, [&](mlir::Value v) { return !mapping.contains(v); });
    if (missing != inputs.end()) {
      pending.push_back(*missing);
      continue;
    }
    builder.clone(*producer, mapping);
    pending.pop_back();
  }
  return mapping.lookup(waveform);
}

mlir::Value idleWait(mlir::OpBuilder &builder, pulse::WaitOp old,
                     mlir::Value line, int64_t start, int64_t end) {
  if (start == end)
    return line;
  auto wait = mlir::cast<pulse::WaitOp>(builder.clone(*old));
  wait->setOperand(0, line);
  wait->setLoc(mlir::UnknownLoc::get(builder.getContext()));
  pulse::setWaitCycles(wait, end - start);
  pulse::setTiming(wait, start, end - start, {});
  return wait.getUpdatedLine();
}

void insertIdleWait(mlir::Block &block, pulse::GetDriveLineOp root,
                    pulse::WaitOp donor, int64_t start, int64_t end) {
  const IdleLineTimes times(block);
  mlir::Value line = root.getLine();
  auto *use = nextIdleUse(line);
  while (use) {
    auto *user = use->getOwner();
    auto [at, until] = times(user);
    if (at >= end)
      break;
    if (until > start) {
      if (!mlir::isa<pulse::SyncOp, pulse::WaitOp>(user))
        throw InvalidValue("an idle wait overlaps an authored line operation");
      if (start < at) {
        mlir::OpBuilder builder(user);
        use->set(idleWait(builder, donor, line, start, at));
      }
      if (until >= end)
        return;
      start = until;
    }
    line = nextIdleValue(*use);
    use = nextIdleUse(line);
  }

  mlir::OpBuilder builder(use ? use->getOwner() : block.getTerminator());
  auto updated = idleWait(builder, donor, line, start, end);
  if (use)
    use->set(updated);
}

void insertIdleDrive(mlir::Block &block, pulse::GetDriveLineOp root,
                     pulse::DriveOp donor, int64_t start, int64_t end) {
  const IdleLineTimes times(block);
  mlir::Value line = root.getLine();
  mlir::OpOperand *lineUse = nextIdleUse(line);
  pulse::WaitOp split;
  while (lineUse) {
    auto *user = lineUse->getOwner();
    auto [at, until] = times(user);
    if (until <= start) {
      line = nextIdleValue(*lineUse);
      lineUse = nextIdleUse(line);
      continue;
    }
    if (at < end) {
      split = mlir::dyn_cast<pulse::WaitOp>(user);
      if (!split || at > start || end > until)
        throw InvalidValue("an idle drive overlaps an authored line operation");
    }
    break;
  }

  auto *anchor = lineUse ? lineUse->getOwner() : block.getTerminator();
  mlir::Value tone = root.getTone();
  auto *toneUse = nextIdleUse(tone);
  while (toneUse && toneUse->getOwner()->isBeforeInBlock(anchor)) {
    if (times(toneUse->getOwner()).first > start)
      throw Unsupported(
          "an authored tone change crosses the idle insertion point");
    tone = nextIdleValue(*toneUse);
    toneUse = nextIdleUse(tone);
  }
  if (toneUse && times(toneUse->getOwner()).first < end)
    throw Unsupported("an authored tone change crosses the filled interval");

  mlir::OpBuilder builder(anchor);
  if (split)
    line = idleWait(builder, split, line, times(anchor).first, start);
  mlir::IRMapping map;
  cloneIdleWaveform(builder, map, donor.getPulse());
  map.map(donor.getLine(), line);
  map.map(donor.getTone(), tone);
  auto drive = mlir::cast<pulse::DriveOp>(builder.clone(*donor, map));
  drive->setLoc(mlir::UnknownLoc::get(builder.getContext()));
  pulse::setTiming(drive, start, end - start, {});
  if (toneUse)
    toneUse->set(drive.getUpdatedTone());
  if (split) {
    auto after = idleWait(builder, split, drive.getUpdatedLine(), end,
                          times(anchor).second);
    split.getUpdatedLine().replaceAllUsesWith(after);
    split.erase();
  } else if (lineUse) {
    lineUse->set(drive.getUpdatedLine());
  }
}

void placeIdleFill(mlir::ModuleOp base, mlir::func::FuncOp main,
                   const cqp_idle_fill &fill) {
  if (fill.size != sizeof(fill))
    throw capi::AbiError("unsupported idle fill input layout");
  if (!fill.bytecode || !fill.bytecode_size || fill.start_cycles < 0 ||
      fill.end_cycles <= fill.start_cycles)
    throw InvalidValue(
        "an idle fill needs bytecode and a positive available window");
  auto donor = loader::read(base.getContext(),
                            {fill.bytecode, fill.bytecode_size}, true);
  if (pulse::clockGHz(base) != pulse::clockGHz(*donor))
    throw InvalidValue(
        "the idle fill's clock differs from the scheduled clock");
  auto from = flatIdleMain(*donor);
  auto &block = main.getBody().front();
  auto carrier = [](pulse::GetDriveLineOp line) -> int64_t {
    auto allocated = line.getQudit().getDefiningOp<pulse::QuditAllocOp>();
    return allocated ? allocated.getQuditAttr().getInt() : -1;
  };
  pulse::GetDriveLineOp root;
  for (auto line : block.getOps<pulse::GetDriveLineOp>()) {
    if (carrier(line) != fill.qudit)
      continue;
    if (root || !line.getOthers().empty())
      throw Unsupported(
          "an idle fill needs one ordinary drive line for its qudit");
    root = line;
  }
  if (!root)
    throw InvalidValue(
        "the idle fill's drive line is absent from the base schedule");

  llvm::DenseMap<mlir::Value, pulse::GetDriveLineOp> lines;
  llvm::DenseMap<mlir::Value, pulse::GetDriveLineOp> tones;
  int64_t previous = fill.start_cycles;
  for (auto &op : from.getBody().front()) {
    if (auto line = mlir::dyn_cast<pulse::GetDriveLineOp>(op)) {
      lines[line.getLine()] = line;
      tones[line.getTone()] = line;
      continue;
    }
    auto wait = mlir::dyn_cast<pulse::WaitOp>(op);
    auto drive = mlir::dyn_cast<pulse::DriveOp>(op);
    if (!wait && !drive) {
      if (!mlir::isPure(&op) && !mlir::isa<mlir::func::ReturnOp>(op))
        throw Unsupported("an idle fill may contain only drives and waits");
      continue;
    }
    auto fetch = lines.lookup(wait ? wait.getLine() : drive.getLine());
    if (!fetch || !fetch.getOthers().empty() || carrier(fetch) != fill.qudit)
      throw Unsupported(
          "an idle fill must use its qudit's ordinary drive line");
    if (drive && (tones.lookup(drive.getTone()) != fetch ||
                  drive->hasAttr("phase_offset") ||
                  drive->hasAttr("frame_phase_offset")))
      throw Unsupported("an idle drive must use its qudit's ordinary tone");
    const auto offset = pulse::startCycles(&op);
    const auto duration = pulse::durationCycles(&op);
    const auto start =
        offset ? checkedAdd(fill.start_cycles, *offset) : std::nullopt;
    const auto end =
        start && duration ? checkedAdd(*start, *duration) : std::nullopt;
    if (!offset || *offset < 0 || !start || !duration || *duration < 0 ||
        (drive && *duration == 0) || !end || *start < previous ||
        *end > fill.end_cycles)
      throw InvalidValue("an idle operation is outside its available window");
    if (wait) {
      if (*duration != 0)
        insertIdleWait(block, root, wait, *start, *end);
      lines[wait.getUpdatedLine()] = fetch;
    } else {
      insertIdleDrive(block, root, drive, *start, *end);
      lines[drive.getUpdatedLine()] = fetch;
      tones[drive.getUpdatedTone()] = fetch;
    }
    previous = *end;
  }
}

void scheduleDefinitions(cqp_module_s &handle,
                         const cqp_schedule_options &options,
                         cqp_module *placed) {
  const auto &pending = handle.pendingDefinitions;
  if (handle.decoded.kernelCalls && !pending)
    throw Unsupported("definition calls require their resolved native callees");
  auto candidate =
      mlir::OwningOpRef<mlir::ModuleOp>(handle.decoded.module->clone());
  // The loader has already resolved its references. Retiming places their
  // callees for the lengths in the loaded program.
  if (!pending || resolveDefinitionsIn(*candidate, pending->definitions, "main",
                                       pending->lines))
    loader::retimeCalls(*candidate);
  if (pending)
    if (auto main = candidate->lookupSymbol<mlir::func::FuncOp>("main"))
      main->setAttr("pulse.loaded_entry",
                    mlir::StringAttr::get(handle.context.get(), "main"));
  auto limits = (*candidate)->removeAttr("pulse.program_limits");
  scheduleModuleCalls(*candidate, options.policy, options.max_drives,
                      options.max_readouts, options.readout_latency,
                      options.switch_penalty);
  std::unique_ptr<cqp_module_s> snapshot;
  if (placed && pulse::moduleHasCalls(*candidate)) {
    auto copy = mlir::OwningOpRef<mlir::ModuleOp>(candidate->clone());
    if (limits)
      (*copy)->setAttr("pulse.program_limits", limits);
    snapshot.reset(derivedModule(handle, std::move(copy)));
    snapshot->decoded.kernelCalls = false;
    snapshot->pendingDefinitions.reset();
  }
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
  if (placed)
    *placed = snapshot.release();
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

cqp_status cqp_module_without_coupling_lines(cqp_module module,
                                             cqp_module *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    auto &handle = require(module, "module");
    std::lock_guard guard(handle.mutex);
    auto ir = *handle.decoded.module;
    if (!pulse::holdsCouplingLine(ir))
      return;
    if (auto main = ir.lookupSymbol<mlir::func::FuncOp>("main");
        !main || main.getNumArguments())
      throw InvalidValue("the coupling projection takes a concrete program");
    std::string why;
    auto copy = withoutCouplingLines(ir, why);
    if (!copy)
      throw Unsupported(why);
    result = derivedModule(handle, std::move(copy));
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

static cqp_status scheduleModule(cqp_module module,
                                 const cqp_schedule_options *options,
                                 cqp_module *placed, bool keepPlaced) {
  return capi::protect([&] {
    if (keepPlaced)
      require(placed, "placed") = nullptr;
    auto &handle = require(module, "module");
    auto &opts = require(options, "options");
    if (opts.size < sizeof(opts))
      throw capi::AbiError(
          "cqp_schedule_options is smaller than this ABI requires");
    require(opts.policy, "policy");
    std::lock_guard guard(handle.mutex);
    auto ir = *handle.decoded.module;
    auto main = ir.lookupSymbol<mlir::func::FuncOp>("main");
    if (handle.decoded.kernelCalls ||
        (main && main->hasAttr("pulse.loaded_entry"))) {
      scheduleDefinitions(handle, opts, placed);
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

cqp_status cqp_module_schedule(cqp_module module,
                               const cqp_schedule_options *options) {
  return scheduleModule(module, options, nullptr, false);
}

cqp_status cqp_module_schedule_with_placed(cqp_module module,
                                           const cqp_schedule_options *options,
                                           cqp_module *placed) {
  return scheduleModule(module, options, placed, true);
}

cqp_status cqp_module_swap_placed(cqp_module placed, cqp_module replacement,
                                  const char *const *names, size_t count,
                                  cqp_module *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    auto &original = require(placed, "placed");
    auto &updated = require(replacement, "replacement");
    const auto wanted = strings(names, count, "names");
    if (&original == &updated || original.context != updated.context)
      return;
    std::scoped_lock guard(original.mutex, updated.mutex);
    auto module = swapPlacedCallCallees(*original.decoded.module,
                                        *updated.decoded.module, wanted);
    if (!module)
      return;
    auto limits = (*module)->removeAttr("pulse.program_limits");
    loader::writeCalls(original.context.get(), *module);
    pulse::markFrameUpdates(*module);
    if (limits)
      (*module)->setAttr("pulse.program_limits", limits);
    result = derivedModule(original, std::move(module));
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

static cqp_status exportControllerV1(cqp_module module,
                                     const cqp_export_options *options,
                                     int64_t controller_index,
                                     const cqp_export_role *role,
                                     cqp_buffer *out) {
  using namespace controller_export;
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = {};
    auto &handle = require(module, "module");
    const auto &input = require(options, "options");
    if (input.size < sizeof(input))
      throw capi::AbiError(
          "cqp_export_options is smaller than this ABI requires");
    const auto *systemName = &require(input.quantum_system, "quantum_system");
    const auto *schedule = &require(input.schedule, "schedule");
    auto qudits = inputSpan(input.qudits.data, input.qudits.size, "qudits");
    auto drive =
        inputSpan(input.drive_frequencies_hz.data,
                  input.drive_frequencies_hz.size, "drive_frequencies_hz");
    auto readout =
        inputSpan(input.readout_frequencies_hz.data,
                  input.readout_frequencies_hz.size, "readout_frequencies_hz");
    auto depletion =
        inputSpan(input.readout_depletion_ns.data,
                  input.readout_depletion_ns.size, "readout_depletion_ns");
    std::unique_lock guard(handle.mutex, std::defer_lock);
    std::unique_lock<std::mutex> symbolicGuard;
    std::optional<FlatRole> provenance;
    std::vector<RoleSymbol> symbols;
    if (role) {
      if (role->size < sizeof(*role))
        throw capi::AbiError("cqp_export_role is too small");
      auto &symbolic = require(role->symbolic_module, "symbolic module");
      if (&handle == &symbolic)
        throw InvalidValue(
            "the concrete and symbolic modules must be distinct");
      symbolicGuard = std::unique_lock(symbolic.mutex, std::defer_lock);
      std::lock(guard, symbolicGuard);
      const char *id = &require(role->program_id, "program ID");
      auto carriers = inputSpan(role->slot_carriers.data,
                                role->slot_carriers.size, "slot carriers");
      if (!*id ||
          llvm::any_of(carriers, [](int64_t carrier) { return carrier < 0; }))
        throw InvalidValue(
            "the export role requires a program ID and valid carriers");
      std::set<std::string_view> names;
      std::set<int64_t> slots;
      for (const auto &symbol :
           inputSpan(role->symbols, role->symbol_count, "symbols")) {
        const char *name = &require(symbol.name, "symbol name");
        const char *parameter = &require(symbol.parameter, "symbol parameter");
        if (!*name || !*parameter || symbol.position < -1 ||
            !names.emplace(name).second)
          throw InvalidValue("invalid or duplicate controller symbol");
        RoleSymbol::Kind kind;
        switch (symbol.kind) {
        case CQP_EXPORT_SYMBOL_SLOT:
          kind = RoleSymbol::Kind::Slot;
          if (static_cast<uint64_t>(symbol.slot) >= carriers.size() ||
              std::string_view(name) != "s" + std::to_string(symbol.slot) ||
              !slots.insert(symbol.slot).second)
            throw InvalidValue("invalid controller carrier symbol");
          break;
        case CQP_EXPORT_SYMBOL_FLOAT:
          kind = RoleSymbol::Kind::Float;
          break;
        case CQP_EXPORT_SYMBOL_VECTOR:
          kind = RoleSymbol::Kind::Vector;
          break;
        default:
          throw InvalidValue("unknown controller symbol type");
        }
        if (kind != RoleSymbol::Kind::Slot && !std::isfinite(symbol.value))
          throw InvalidValue("the controller symbol value must be finite");
        symbols.push_back({name, parameter, kind, symbol.position, symbol.slot,
                           symbol.value});
      }
      if (slots.size() != carriers.size())
        throw InvalidValue(
            "the export role requires a symbol for each carrier slot");
      provenance.emplace(FlatRole{*symbolic.decoded.module,
                                  symbolic.decoded.runTime, id, carriers,
                                  symbols, drive, readout});
    } else {
      guard.lock();
    }
    auto ir = *handle.decoded.module;
    if (auto fn = ir.lookupSymbol<mlir::func::FuncOp>("main");
        !fn || fn.getNumArguments())
      throw InvalidValue(
          "format /1 takes a scheduled module with concrete arguments");
    if (pulse::holdsCouplingLine(ir))
      throw cudaq_pulse::Unsupported(
          "this program holds a coupling line, which is not exported");
    auto control = pulse::controlSystemOf(ir);
    size_t count = control ? control.getControllers().size() : 0;
    if (controller_index < -1 ||
        (controller_index >= 0 &&
         static_cast<uint64_t>(controller_index) >= std::max<size_t>(1, count)))
      throw InvalidValue("controller index is outside the control system");
    if (control && llvm::any_of(control.getLines(), [](auto row) {
          return row.getFineCycles() != 0 || row.getDelayCycles() != 0;
        }))
      throw cudaq_pulse::Unsupported("format /1 does not carry line delays");

    auto metadata =
        exportMetadata(ir, systemName, schedule,
                       input.sample ? Value(input.sample_rate_ghz) : Value(),
                       depletion, false);
    auto program =
        flatFromModule(ir, handle.decoded.runTime, std::move(metadata),
                       provenance ? &*provenance : nullptr);
    selectFlatController(ir, program, controller_index);
    auto &events = std::get<Value::Array>(program.find("events")->data);
    if (input.refused_tone_capabilities)
      for (const auto &event : events) {
        auto kind = std::get<std::string>(event.find("kind")->data);
        if (kind != "drive" && kind != "readout")
          continue;
        if ((input.refused_tone_capabilities &
             CQP_EXPORT_REFUSE_RUNTIME_FREQUENCY) &&
            std::holds_alternative<std::monostate>(
                event.find("frequency_hz")->data))
          throw cudaq_pulse::Unsupported(
              "the controller cannot set tone frequencies at runtime");
        if ((input.refused_tone_capabilities &
             CQP_EXPORT_REFUSE_RUNTIME_PHASE) &&
            std::holds_alternative<std::monostate>(
                event.find("phase_rad")->data))
          throw cudaq_pulse::Unsupported(
              "the controller cannot set tone phases at runtime");
      }
    if (input.sample) {
      if (!(input.sample_rate_ghz > 0) || !std::isfinite(input.sample_rate_ghz))
        throw InvalidValue("sample_rate_ghz must be positive and finite");
      auto clock = std::get<double>(program.find("clock_ghz")->data);
      const double ratio = input.sample_rate_ghz / clock;
      const double rounded = std::round(ratio);
      if (rounded < 1 || rounded >= 0x1p63 || std::abs(ratio - rounded) > 1e-9)
        throw InvalidValue(
            "sample_rate_ghz must be a whole multiple of the clock");
      sampleFlatEvents(events, SampleRatio{static_cast<int64_t>(rounded), 1});
    }
    std::set<int64_t> used;
    for (auto &line : std::get<Value::Array>(program.find("lines")->data)) {
      const auto qudit = std::get<int64_t>(line.find("qudit")->data);
      const auto &role = std::get<std::string>(line.find("role")->data);
      const auto frequencies = role == "drive" ? drive : readout;
      if (qudit < 0 || static_cast<size_t>(qudit) >= frequencies.size())
        throw InvalidValue(
            "native frequency table does not cover a program line");
      if (!provenance || provenance->carriers.empty())
        line.set("native_frequency_hz",
                 Value(frequencies[static_cast<size_t>(qudit)]));
      used.insert(qudit);
    }
    Value::Array carriers;
    if (qudits.empty() || program.find("controller"))
      for (auto qudit : used)
        carriers.emplace_back(qudit);
    else
      for (auto qudit : qudits)
        carriers.emplace_back(qudit);
    program.set("qudits", std::move(carriers));
    giveBuffer(canonicalJson(program), result);
  });
}

cqp_status cqp_export_controller_v1(cqp_module module,
                                    const cqp_export_options *options,
                                    int64_t controller_index, cqp_buffer *out) {
  return exportControllerV1(module, options, controller_index, nullptr, out);
}

cqp_status cqp_export_controller_v1_with_role(cqp_module module,
                                              const cqp_export_options *options,
                                              int64_t controller_index,
                                              const cqp_export_role *role,
                                              cqp_buffer *out) {
  if (!role)
    return capi::protect([&] {
      require(out, "out") = {};
      require(role, "role");
    });
  return exportControllerV1(module, options, controller_index, role, out);
}

cqp_status cqp_export_emulator(cqp_module module,
                               const cqp_export_options *options,
                               int64_t controller_index, cqp_buffer *out) {
  using namespace controller_export;
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = {};
    auto &handle = require(module, "module");
    const auto &input = require(options, "options");
    if (input.size < sizeof(input))
      throw capi::AbiError(
          "cqp_export_options is smaller than this ABI requires");
    auto depletion =
        inputSpan(input.readout_depletion_ns.data,
                  input.readout_depletion_ns.size, "readout_depletion_ns");
    std::lock_guard guard(handle.mutex);
    auto ir = *handle.decoded.module;
    if (auto fn = ir.lookupSymbol<mlir::func::FuncOp>("main");
        !fn || fn.getNumArguments())
      throw InvalidValue(
          "emulator export takes a scheduled module with concrete arguments");
    if (pulse::holdsCouplingLine(ir))
      throw cudaq_pulse::Unsupported(
          "this program holds a coupling line, which is not exported in "
          "cudaq-pulse.emulation/1");
    if (ir->hasAttr("pulse.moves"))
      throw cudaq_pulse::Unsupported(
          "the emulator artifact does not carry qudit moves");
    auto control = pulse::controlSystemOf(ir);
    size_t count = control ? control.getControllers().size() : 0;
    if (controller_index < -1 ||
        (controller_index >= 0 &&
         static_cast<uint64_t>(controller_index) >= std::max<size_t>(1, count)))
      throw InvalidValue("controller index is outside the control system");

    auto metadata = exportMetadata(ir, "", "", Value{}, depletion, false);
    auto program =
        flatFromModule(ir, handle.decoded.runTime, std::move(metadata), nullptr,
                       /*emulator=*/true);
    selectFlatController(ir, program, controller_index);
    giveBuffer(canonicalJson(emulatorArtifact(std::move(program))), result);
  });
}

cqp_status cqp_export_controller_v2(cqp_module module,
                                    const cqp_export_options *options,
                                    cqp_buffer *out, cqp_buffer *line_places) {
  using namespace controller_export;
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = {};
    if (line_places == out)
      throw InvalidValue("controller export outputs must be separate");
    if (line_places)
      *line_places = {};
    auto &handle = require(module, "module");
    const auto &input = require(options, "options");
    if (input.size < sizeof(input))
      throw capi::AbiError(
          "cqp_export_options is smaller than this ABI requires");
    const auto *systemName = &require(input.quantum_system, "quantum_system");
    const auto *schedule = &require(input.schedule, "schedule");
    auto qudits = inputSpan(input.qudits.data, input.qudits.size, "qudits");
    auto drive =
        inputSpan(input.drive_frequencies_hz.data,
                  input.drive_frequencies_hz.size, "drive_frequencies_hz");
    auto readout =
        inputSpan(input.readout_frequencies_hz.data,
                  input.readout_frequencies_hz.size, "readout_frequencies_hz");
    auto depletion =
        inputSpan(input.readout_depletion_ns.data,
                  input.readout_depletion_ns.size, "readout_depletion_ns");
    std::lock_guard guard(handle.mutex);
    auto ir = *handle.decoded.module;
    if (auto fn = ir.lookupSymbol<mlir::func::FuncOp>("main");
        !fn || fn.getNumArguments())
      throw InvalidValue(
          "format /2 takes a scheduled module with concrete arguments");
    if (pulse::holdsCouplingLine(ir)) [[unlikely]]
      throw cudaq_pulse::Unsupported(
          "this program holds a coupling line, which is not exported");
    if (auto control = pulse::controlSystemOf(ir)) {
      if (control.getControllers().size() > 1 ||
          llvm::any_of(control.getControllers(),
                       [](auto controller) {
                         return controller.getClockRatioNumerator() !=
                                controller.getClockRatioDenominator();
                       }) ||
          llvm::any_of(control.getLines(), [](auto line) {
            return line.getFineCycles() != 0 || line.getDelayCycles() != 0;
          }))
        throw cudaq_pulse::Unsupported("format /2 requires one controller on "
                                       "the program clock without line delays");
    }

    const double clock = pulse::clockGHz(ir);
    const auto rate = input.sample
                          ? exportSampleRatio(input.sample_rate_ghz, clock)
                          : std::nullopt;
    auto metadata = exportMetadata(ir, systemName, schedule,
                                   Value(rate ? input.sample_rate_ghz : clock),
                                   depletion, true);
    auto program = fromModule(ir, handle.decoded.runTime, std::move(metadata),
                              rate, input.refused_tone_capabilities);
    std::vector<int64_t> used;
    for (auto &line : std::get<Value::Array>(program.find("lines")->data)) {
      const auto &ids = std::get<Value::Array>(line.find("qudits")->data);
      const auto &role = std::get<std::string>(line.find("role")->data);
      const auto frequencies = role == "drive" ? drive : readout;
      Value::Array hz;
      for (const auto &id : ids) {
        const auto qudit = std::get<int64_t>(id.data);
        if (qudit < 0 || static_cast<size_t>(qudit) >= frequencies.size())
          throw InvalidValue(
              "native frequency table does not cover a program line");
        hz.emplace_back(frequencies[static_cast<size_t>(qudit)]);
        used.push_back(qudit);
      }
      line.set("native_frequencies_hz", std::move(hz));
    }
    if (qudits.empty()) {
      std::sort(used.begin(), used.end());
      used.erase(std::unique(used.begin(), used.end()), used.end());
      qudits = used;
    }
    Value::Array carriers;
    for (auto qudit : qudits)
      carriers.emplace_back(qudit);
    program.set("qudits", std::move(carriers));
    std::unique_ptr<char[]> placesData;
    size_t placesBytes = 0;
    if (line_places) {
      const auto places = readLinePlaces(ir);
      if (!places.empty()) {
        auto count = checkedMul(places.size(), sizeof(int64_t));
        if (!count)
          throw InvalidValue("line places buffer is too large");
        placesBytes = *count;
        placesData = std::make_unique<char[]>(placesBytes);
        std::memcpy(placesData.get(), places.data(), placesBytes);
      }
    }
    giveBuffer(canonicalJson(program), result);
    if (line_places)
      *line_places = {placesData.release(), placesBytes};
  });
}

cqp_status cqp_sample_waveform(const cqp_waveform_input_node *nodes,
                               size_t node_count, int64_t duration,
                               int64_t rate_num, int64_t rate_den,
                               cqp_buffer *out) {
  using namespace controller_export;
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = {};
    const auto source = inputSpan(nodes, node_count, "nodes");
    if (source.empty())
      throw InvalidValue("waveform tree is empty");
    std::vector<Value> trees;
    trees.reserve(source.size());
    auto array = [](cqp_span_f64 slice, const char *name) {
      Value::Array values;
      for (double value : inputSpan(slice.data, slice.size, name))
        values.emplace_back(value);
      return values;
    };
    for (const auto &node : source) {
      Value item = Value::Object{{"shape", &require(node.shape, "shape")}};
      if (node.name)
        item.set("name", Value(node.name));
      if (node.parameter_count) {
        Value::Object parameters;
        for (const auto &parameter :
             inputSpan(node.parameters, node.parameter_count, "parameters"))
          parameters.emplace_back(&require(parameter.name, "parameter name"),
                                  Value(parameter.value));
        item.set("params", std::move(parameters));
      }
      if (node.values.size)
        item.set("values", array(node.values, "values"));
      if (node.samples.size)
        item.set("samples", array(node.samples, "samples"));
      if (node.children.size) {
        Value::Array children;
        for (int64_t child :
             inputSpan(node.children.data, node.children.size, "children")) {
          if (child < 0 || static_cast<size_t>(child) >= trees.size())
            throw InvalidValue("waveform child is not earlier than its parent");
          if (std::holds_alternative<std::monostate>(trees[child].data))
            throw InvalidValue("waveform child is used more than once");
          children.push_back(std::move(trees[child]));
          trees[child] = Value{};
        }
        item.set("of", std::move(children));
      }
      trees.push_back(std::move(item));
    }
    for (const auto &unused : std::span(trees).first(trees.size() - 1))
      if (!std::holds_alternative<std::monostate>(unused.data))
        throw InvalidValue("waveform tree has an unreferenced node");
    Value sampled =
        sampleWaveform(trees.back(), duration, {rate_num, rate_den});
    const auto &re = std::get<Value::Array>(sampled.find("re")->data);
    const auto &im = std::get<Value::Array>(sampled.find("im")->data);
    const auto bytes = checkedMul(re.size(), 2 * sizeof(double));
    if (!bytes)
      throw InvalidValue("waveform sample buffer is too large");
    if (!*bytes)
      return;
    auto storage = std::make_unique<char[]>(*bytes);
    char *next = storage.get();
    for (const auto &channel : {&re, &im}) {
      for (const auto &value : *channel) {
        double sample = std::get<double>(value.data);
        std::memcpy(next, &sample, sizeof(sample));
        next += sizeof(sample);
      }
    }
    result = {storage.release(), *bytes};
  });
}

cqp_status cqp_module_insert_idle_fills(cqp_module module,
                                        const cqp_idle_fill *fills,
                                        size_t fill_count, cqp_module *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    auto &handle = require(module, "module");
    auto inputs = inputSpan(fills, fill_count, "idle fills");
    std::lock_guard guard(handle.mutex);
    auto candidate =
        mlir::OwningOpRef<mlir::ModuleOp>(handle.decoded.module->clone());
    auto main = flatIdleMain(*candidate);
    for (const auto &fill : inputs)
      placeIdleFill(*candidate, main, fill);
    mlir::PassManager verify(handle.context.get());
    verify.addPass(pulse::createPulseVerifyPass());
    runPipelineVerifyingOnce(verify, *candidate,
                             "idle fill verification failed", false);
    result = derivedModule(handle, std::move(candidate));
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

static cqp_status bindClassicalCall(cqp_module module, int64_t index,
                                    cqp_span_f64 values,
                                    std::optional<double> lateNs,
                                    cqp_module *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    auto &handle = require(module, "module");
    const auto numbers =
        inputSpan(values.data, values.size, "classical answers");
    std::lock_guard guard(handle.mutex);
    result = derivedModule(
        handle,
        bindSimulationClassicalCall(*handle.decoded.module, index,
                                    {numbers.data(), numbers.size()}, lateNs));
  });
}

cqp_status cqp_module_bind_classical_call(cqp_module module, int64_t index,
                                          cqp_span_f64 values,
                                          cqp_module *out) {
  return bindClassicalCall(module, index, values, std::nullopt, out);
}

cqp_status cqp_module_bind_emulation_call(cqp_module module, int64_t index,
                                          cqp_span_f64 values, double late_ns,
                                          cqp_module *out) {
  return bindClassicalCall(module, index, values, late_ns, out);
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
        handle, specializeModuleArguments(*handle.decoded.module,
                                          {real.data(), real.size()},
                                          {integer.data(), integer.size()},
                                          !handle.decoded.kernelCalls));
  });
}

static RuntimeQuditPlacement
quditPlacement(const cqp_qudit_placement *placement) {
  const auto &input = require(placement, "placement");
  if (input.size < sizeof(input))
    throw capi::AbiError(
        "cqp_qudit_placement is smaller than the ABI requires");
  const auto carriers =
      inputSpan(input.carriers.data, input.carriers.size, "carriers");
  const auto drive =
      inputSpan(input.drive_frequencies_hz.data,
                input.drive_frequencies_hz.size, "drive frequencies");
  const auto readout =
      inputSpan(input.readout_frequencies_hz.data,
                input.readout_frequencies_hz.size, "readout frequencies");
  return {{carriers.data(), carriers.size()},
          {drive.data(), drive.size()},
          {readout.data(), readout.size()}};
}

cqp_status cqp_module_place_qudits(cqp_module module,
                                   const cqp_qudit_placement *placement,
                                   cqp_module *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    auto &handle = require(module, "module");
    auto slots = quditPlacement(placement);
    std::lock_guard guard(handle.mutex);
    auto placed =
        mlir::OwningOpRef<mlir::ModuleOp>(handle.decoded.module->clone());
    bindRuntimeQudits(*placed, slots);
    auto main = placed->lookupSymbol<mlir::func::FuncOp>("main");
    llvm::BitVector qudits(main.getNumArguments());
    for (auto [index, arg] : llvm::enumerate(main.getArguments())) {
      if (!mlir::isa<pulse::QuditType>(arg.getType()))
        continue;
      if (!arg.use_empty())
        throw std::invalid_argument("place: a qudit argument has no carrier");
      qudits.set(index);
    }
    if (mlir::failed(main.eraseArguments(qudits)))
      throw std::runtime_error("place: could not remove bound qudit arguments");
    result = derivedModule(handle, std::move(placed));
  });
}

cqp_status cqp_module_specialize_placed(cqp_module module, cqp_span_f64 floats,
                                        cqp_span_i64 integers,
                                        const cqp_qudit_placement *placement,
                                        cqp_module *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    auto &handle = require(module, "module");
    const auto real = inputSpan(floats.data, floats.size, "floating values");
    const auto integer =
        inputSpan(integers.data, integers.size, "integer values");
    const auto slots = quditPlacement(placement);
    std::lock_guard guard(handle.mutex);
    result = derivedModule(
        handle, specializeModuleArguments(*handle.decoded.module,
                                          {real.data(), real.size()},
                                          {integer.data(), integer.size()},
                                          !handle.decoded.kernelCalls, &slots));
  });
}

cqp_status
cqp_definition_from_kernel(cqp_module module,
                           const cqp_kernel_definition_options *options,
                           cqp_buffer *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = {};
    auto &source = require(module, "module");
    const auto &input = require(options, "definition options");
    if (input.size < sizeof(input))
      throw capi::AbiError("cqp_kernel_definition_options is too small");
    const auto &schedule = require(input.schedule, "schedule");
    if (schedule.size < sizeof(schedule))
      throw capi::AbiError("cqp_schedule_options is too small");
    const auto *name = &require(input.name, "definition name");
    require(schedule.policy, "schedule policy");

    std::map<std::string, int64_t> defaults;
    for (const auto &row :
         inputSpan(input.length_defaults, input.length_default_count,
                   "length defaults")) {
      if (row.cycles <= 0)
        throw std::invalid_argument("a calibration default must be positive");
      const auto *argument = &require(row.name, "length argument name");
      if (!defaults.emplace(argument, row.cycles).second)
        throw std::invalid_argument("a calibration default was given twice");
    }
    std::vector<int64_t> returned;
    for (int64_t readout :
         inputSpan(input.returned_readouts.data, input.returned_readouts.size,
                   "returned readouts"))
      returned.push_back(readout);

    std::lock_guard guard(source.mutex);
    auto timed =
        mlir::OwningOpRef<mlir::ModuleOp>(source.decoded.module->clone());
    auto main = timed->lookupSymbol<mlir::func::FuncOp>("main");
    if (!main || main.isExternal())
      throw std::invalid_argument(
          "a calibration kernel needs a main function body");
    auto names = (*timed)->getAttrOfType<mlir::ArrayAttr>("pulse.param_names");
    auto &entry = main.getBody().front();
    mlir::OpBuilder builder(&entry, entry.begin());
    std::vector<int64_t> lengths;
    unsigned numeric = 0;
    bool hasQudit = false;
    for (auto [index, argument] : llvm::enumerate(main.getArguments())) {
      if (mlir::isa<pulse::QuditType>(argument.getType())) {
        hasQudit = true;
        continue;
      }
      if (!names || numeric >= names.size())
        throw std::invalid_argument("every calibration value needs a name");
      auto label = mlir::dyn_cast<mlir::StringAttr>(names[numeric++]);
      if (!label)
        throw std::invalid_argument("a calibration value name must be text");
      if (argument.getType().isF64())
        continue;
      if (!argument.getType().isInteger(64))
        throw std::invalid_argument("a calibration value must be f64 or i64");
      auto found = defaults.find(label.getValue().str());
      if (found == defaults.end())
        throw std::invalid_argument(
            "an integer calibration value needs a default length");
      lengths.push_back(static_cast<int64_t>(index));
      auto length = mlir::arith::ConstantIntOp::create(
          builder, argument.getLoc(), found->second, 64);
      argument.replaceAllUsesWith(length.getResult());
    }
    if (!hasQudit)
      throw std::invalid_argument("a calibration kernel needs a runtime qudit");
    if (lengths.size() != defaults.size())
      throw std::invalid_argument(
          "calibration defaults must name integer arguments");

    auto settings = schedulePipelineOptions(
        *timed, schedule.policy, schedule.max_drives, schedule.max_readouts,
        schedule.readout_latency, schedule.switch_penalty, true);
    mlir::PassManager passes(source.context.get());
    addSchedulePasses(passes, settings);
    runPipelineVerifyingOnce(passes, *timed, "calibration scheduling failed",
                             true);
    const std::string timedText = printModule(*timed);
    const std::string text =
        lengths.empty() ? timedText : printModule(*source.decoded.module);
    const std::string definition = definitions::ofKernel(
        text, name, returned, lengths.empty() ? std::string() : timedText,
        lengths, defaults);
    giveBuffer(definition, result);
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
