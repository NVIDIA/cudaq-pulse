// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/module.h"
#include "cudaq-pulse-c/export.h"
#include "cudaq-pulse-c/schema.h"
#include "cudaq-pulse-c/simulate.h"
#include "cudaq-pulse-c/walk.h"

#include "AbiSize.h"
#include "CheckedArithmetic.h"
#include "ContextDialects.h"
#include "Contexts.h"
#include "ControlSystemAttributes.h"
#include "ControllerExport.h"
#include "ControllerExportClassical.h"
#include "EventTiming.h"
#include "Handle.h"
#include "Loader.h"
#include "Lowering.h"
#include "MainFunction.h"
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
#include "cudaq-pulse/Transforms/ProgramWindow.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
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
#include "cudaq-pulse/Analysis/LineTrace.h"

using namespace cudaq_pulse;

static std::shared_ptr<mlir::MLIRContext>
privateCompilerContext(bool simulation, bool coupled) {
  auto context = makeContext(simulation ? simulationContextDialects()
                                        : sharedContextDialects(),
                             CompileThreads::Pool::Load);
  if (simulation)
    context->printOpOnDiagnostic(false);
  context->loadAllAvailableDialects();
  if (coupled)
    pulse::registerCouplingLines(*context);
  return context;
}

struct cqp_context_s {
  explicit cqp_context_s(bool isPrivate = false)
      : isPrivate(isPrivate),
        context(isPrivate ? privateCompilerContext(false, false)
                          : SharedContextPool::acquire()),
        builder(std::make_unique<mlir::OpBuilder>(context.get())) {}

  // Packed retries preserve the lease's isolation and reuse the dialects
  // loaded for an earlier build on this handle.
  std::shared_ptr<mlir::MLIRContext> privateVariant(bool simulation) {
    auto &variant = simulation ? privateSimulation : privateCoupled;
    if (!variant)
      variant = privateCompilerContext(simulation, true);
    return variant;
  }

  std::mutex mutex;
  const bool isPrivate;
  std::shared_ptr<mlir::MLIRContext> context;
  std::unique_ptr<mlir::OpBuilder> builder;
  std::shared_ptr<mlir::MLIRContext> privateSimulation, privateCoupled;
};

namespace {

template <typename T>
T &require(T *value, const char *name) {
  if (!value)
    throw std::invalid_argument(std::string(name) + " must be provided");
  return *value;
}

using capi::inputSpan;

template <typename Span>
auto inputSpan(const Span &span, const char *name) {
  const size_t count = capi::spanCount(span, name);
  return inputSpan(span.data, count, name);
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

void giveBuffer(std::string_view text, cqp_buffer &result) {
  auto data = std::make_unique_for_overwrite<char[]>(text.size() + 1);
  std::memcpy(data.get(), text.data(), text.size());
  data[text.size()] = '\0';
  result = {data.release(), text.size()};
}

std::optional<controller_export::SampleRatio> exportSampleRatio(double sample,
                                                                double clock) {
  if (!(sample > 0) || !std::isfinite(sample))
    throw InvalidValue("sample_rate_ghz must be positive and finite");
  auto ratio = controller_export::controllerSampleRatio(sample, clock);
  if (!ratio)
    throw InvalidValue(
        "sample rate has no whole-cycle ratio to the program clock");
  return ratio;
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
                         mlir::OwningOpRef<mlir::ModuleOp> module,
                         std::shared_ptr<mlir::MLIRContext> context = {}) {
  DecodedModule decoded;
  decoded.module = std::move(module);
  decoded.runTime = source.decoded.runTime;
  decoded.loops = source.decoded.loops;
  decoded.kernelCalls = source.decoded.kernelCalls;
  auto result = std::make_unique<cqp_module_s>(
      context ? std::move(context) : source.context, std::move(decoded));
  result->readBytes = source.readBytes;
  result->pendingDefinitions = source.pendingDefinitions;
  result->rewrites = source.rewrites;
  result->rewritePatterns = source.rewritePatterns;
  return result.release();
}

mlir::func::FuncOp idleMain(mlir::ModuleOp module) {
  auto main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main || !main.getBody().hasOneBlock() || main.getNumArguments())
    throw Unsupported("idle fills need a fixed program with one entry block");
  return main;
}

mlir::func::FuncOp flatIdleMain(mlir::ModuleOp module) {
  auto main = idleMain(module);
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
  explicit IdleLineTimes(mlir::Block &block,
                         std::optional<int64_t> roundEnd = std::nullopt) {
    for (auto &op : block) {
      if (roundEnd && &op == block.getTerminator()) {
        times[&op] = {*roundEnd, *roundEnd};
      } else if (auto sync = mlir::dyn_cast<pulse::SyncOp>(op)) {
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
      } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
        // A reset placed later in the program still determines when its
        // lines are free at a following synchronization.
        int64_t end = 0;
        std::optional<int64_t> first;
        branch->walk([&](mlir::Operation *nested) {
          if (auto at = pulse::startCycles(nested)) {
            auto until =
                checkedAdd(*at, pulse::durationCycles(nested).value_or(0));
            if (!until)
              throw InvalidValue("an idle reset ends outside the cycle range");
            first = std::min(first.value_or(*at), *at);
            end = std::max(end, *until);
          }
        });
        if (first)
          times[&op] = {*first, end};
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

  int64_t endOf(mlir::Value value) const { return ends.lookup(value); }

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
                     mlir::Value line, int64_t start, int64_t end,
                     llvm::ArrayRef<int64_t> periods = {}) {
  if (start == end)
    return line;
  auto wait = mlir::cast<pulse::WaitOp>(builder.clone(*old));
  wait->setOperand(0, line);
  wait->setLoc(mlir::UnknownLoc::get(builder.getContext()));
  pulse::setWaitCycles(wait, end - start);
  pulse::setTiming(wait, start, end - start, periods);
  return wait.getUpdatedLine();
}

mlir::Value idleWait(mlir::OpBuilder &builder, mlir::Value line, int64_t start,
                     int64_t end, llvm::ArrayRef<int64_t> periods = {}) {
  if (start > end)
    throw InvalidValue("an idle fill starts before one of its lines is free");
  if (start == end)
    return line;
  auto loc = mlir::UnknownLoc::get(builder.getContext());
  mlir::Value cycles =
      mlir::arith::ConstantIntOp::create(builder, loc, end - start, 64);
  mlir::Value length = pulse::DurationFromIntOp::create(
      builder, loc, pulse::DurationType::get(builder.getContext()), cycles);
  auto wait = pulse::WaitOp::create(builder, loc, line.getType(), line, length);
  pulse::setTiming(wait, start, end - start, periods);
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

void insertIdleDrive(mlir::Block &block, mlir::Value line, mlir::Value tone,
                     pulse::DriveOp donor, int64_t start, int64_t end,
                     std::optional<int64_t> roundEnd = std::nullopt,
                     llvm::ArrayRef<int64_t> periods = {}) {
  const IdleLineTimes times(block, roundEnd);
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
  if (tone) {
    if (auto *definition = tone.getDefiningOp();
        definition && !definition->isBeforeInBlock(anchor))
      tone = {};
  }
  auto *toneUse = tone ? nextIdleUse(tone) : nullptr;
  while (toneUse && toneUse->getOwner()->isBeforeInBlock(anchor)) {
    if (times(toneUse->getOwner()).first > start)
      throw Unsupported(
          "an authored tone change crosses the idle insertion point");
    tone = nextIdleValue(*toneUse);
    toneUse = nextIdleUse(tone);
  }
  if (mlir::isa<pulse::CouplingLineType>(line.getType()) && toneUse) {
    auto next = mlir::dyn_cast<pulse::DriveOp>(toneUse->getOwner());
    if (next && next->hasAttr("frame_phase_offset"))
      throw Unsupported("an idle pump needs scheduled coupling phase shifts; "
                        "compile the kernel with compile_for_idle");
  }
  if (toneUse && times(toneUse->getOwner()).first < end)
    throw Unsupported("an authored tone change crosses the filled interval");

  mlir::OpBuilder builder(anchor);
  if (split)
    line = idleWait(builder, split, line, times(anchor).first, start, periods);
  else if (roundEnd)
    line = idleWait(builder, line, times.endOf(line), start, periods);
  mlir::IRMapping map;
  if (!tone) {
    auto source = donor.getTone().getDefiningOp<pulse::ToneOp>();
    if (!source)
      throw Unsupported("an idle pump needs a native coupling tone");
    for (auto operand : source->getOperands())
      cloneIdleWaveform(builder, map, operand);
    tone = builder.clone(*source, map)->getResult(0);
  }
  cloneIdleWaveform(builder, map, donor.getPulse());
  map.map(donor.getLine(), line);
  map.map(donor.getTone(), tone);
  auto drive = mlir::cast<pulse::DriveOp>(builder.clone(*donor, map));
  drive->setLoc(mlir::UnknownLoc::get(builder.getContext()));
  pulse::setTiming(drive, start, end - start, periods);
  if (toneUse)
    toneUse->set(drive.getUpdatedTone());
  if (split) {
    auto after = idleWait(builder, split, drive.getUpdatedLine(), end,
                          times(anchor).second, periods);
    split.getUpdatedLine().replaceAllUsesWith(after);
    split.erase();
  } else if (lineUse) {
    auto next = drive.getUpdatedLine();
    if (roundEnd)
      next = idleWait(builder, next, end, times(anchor).first, periods);
    lineUse->set(next);
  }
}

using IdleCouplingPair = std::array<int64_t, 2>;

int64_t idleCarrier(mlir::Value qudit) {
  auto allocated = qudit.getDefiningOp<pulse::QuditAllocOp>();
  return allocated ? allocated.getQuditAttr().getInt() : -1;
}

IdleCouplingPair idleCouplingPair(pulse::GetCouplingLineOp line) {
  auto qudits = line.getQudits();
  if (qudits.size() != 2)
    throw Unsupported("an idle pump needs a two-qudit coupling line");
  IdleCouplingPair pair{idleCarrier(qudits[0]), idleCarrier(qudits[1])};
  if (pair[0] < 0 || pair[1] < 0)
    throw Unsupported("an idle pump needs static coupling-line qudits");
  if (pair[1] < pair[0])
    std::swap(pair[0], pair[1]);
  return pair;
}

mlir::Operation *idleResourceRoot(mlir::Value value) {
  while (auto previous = pulse::linearPredecessor(value))
    value = previous;
  return value.getDefiningOp();
}

bool onIdlePumpCarrier(mlir::Operation *root, IdleCouplingPair pair) {
  if (!root)
    return false;
  return llvm::any_of(root->getOperands(), [&](mlir::Value value) {
    const auto carrier = idleCarrier(value);
    return carrier == pair[0] || carrier == pair[1];
  });
}

mlir::Value idlePumpRoot(mlir::Block &block, mlir::Operation *source) {
  auto coupling = mlir::dyn_cast<pulse::GetCouplingLineOp>(source);
  std::optional<IdleCouplingPair> pair;
  if (coupling)
    pair = idleCouplingPair(coupling);
  mlir::Value found;
  for (auto &op : block) {
    bool matches = false;
    if (pair) {
      if (auto line = mlir::dyn_cast<pulse::GetCouplingLineOp>(op))
        matches =
            line.getQudits().size() == 2 && idleCouplingPair(line) == *pair;
    } else if (auto line = mlir::dyn_cast<pulse::GetDriveLineOp>(op)) {
      matches =
          line.getOthers().empty() &&
          idleCarrier(line.getQudit()) == idleCarrier(source->getOperand(0)) &&
          pulse::lineNumberOf(line) == pulse::lineNumberOf(source);
      if (matches) {
        for (llvm::StringRef attr :
             {"drive_scale_rad_per_ns", "transition", "drives_one_transition"})
          if (line->getAttr(attr) != source->getAttr(attr))
            throw Unsupported("an idle pump drive's line calibration differs "
                              "from the program");
        auto existing = line->getAttr("frequency_hz");
        auto supplied = source->getAttr("frequency_hz");
        if (existing && supplied && existing != supplied)
          throw Unsupported("an idle pump drive's line frequency differs "
                            "from the program");
      }
    }
    if (!matches)
      continue;
    if (found)
      throw Unsupported("an idle pump needs one root for each line");
    found = op.getResult(0);
  }
  if (found)
    return found;

  mlir::OpBuilder builder(block.getTerminator());
  mlir::IRMapping map;
  for (auto qudit : source->getOperands()) {
    const auto carrier = idleCarrier(qudit);
    pulse::QuditAllocOp found;
    for (auto alloc : block.getOps<pulse::QuditAllocOp>())
      if (alloc.getQuditAttr().getInt() == carrier) {
        found = alloc;
        break;
      }
    if (!found)
      found = mlir::cast<pulse::QuditAllocOp>(
          builder.clone(*qudit.getDefiningOp()));
    map.map(qudit, found->getResult(0));
  }
  return builder.clone(*source, map)->getResult(0);
}

mlir::Value idlePumpTone(mlir::Block &block, pulse::ToneOp source) {
  auto sameConstant = [](mlir::Value a, mlir::Value b) {
    auto left = a.getDefiningOp<mlir::arith::ConstantOp>();
    auto right = b.getDefiningOp<mlir::arith::ConstantOp>();
    return left && right && left.getValue() == right.getValue();
  };
  for (auto tone : block.getOps<pulse::ToneOp>())
    if (tone->getAttr(pulse::kCouplingToneAttr) ==
            source->getAttr(pulse::kCouplingToneAttr) &&
        sameConstant(tone.getFrequencyHz(), source.getFrequencyHz()) &&
        sameConstant(tone.getPhaseRad(), source.getPhaseRad()))
      return tone.getTone();
  return {};
}

void extendIdlePumpFrequencies(mlir::ModuleOp base, mlir::ModuleOp donor,
                               IdleCouplingPair pair) {
  auto existing =
      base->getAttrOfType<pulse::QuantumSystemAttr>(pulse::kQuantumSystemAttr);
  auto supplied =
      donor->getAttrOfType<pulse::QuantumSystemAttr>(pulse::kQuantumSystemAttr);
  if (!existing || !existing.getQuditFrequencyHz() || !supplied ||
      !supplied.getQuditFrequencyHz())
    throw InvalidValue("an idle pump needs its two carrier frequencies");
  auto before = existing.getQuditFrequencyHz().asArrayRef();
  auto from = supplied.getQuditFrequencyHz().asArrayRef();
  const auto count = static_cast<size_t>(pair[1]) + 1;
  if (from.size() < count)
    throw InvalidValue("an idle pump has no frequency for one of its carriers");
  for (auto qudit : pair)
    if (static_cast<size_t>(qudit) < before.size() &&
        before[qudit] != from[qudit])
      throw InvalidValue(
          "an idle pump's carrier frequency differs from the program");
  auto *context = base.getContext();
  auto declared = base->getAttrOfType<mlir::IntegerAttr>("pulse.qudit_count");
  if (!declared || declared.getInt() < pair[1] + 1)
    base->setAttr("pulse.qudit_count",
                  mlir::IntegerAttr::get(mlir::IntegerType::get(context, 64),
                                         pair[1] + 1));
  if (before.size() >= count)
    return;
  llvm::SmallVector<double> frequencies(before);
  llvm::append_range(frequencies,
                     from.slice(before.size(), count - before.size()));
  base->setAttr(pulse::kQuantumSystemAttr,
                pulse::QuantumSystemAttr::get(
                    context, mlir::DenseF64ArrayAttr::get(context, frequencies),
                    existing.getLevelCounts(), existing.getAnharmonicityHz(),
                    existing.getT1Ns(), existing.getT2Ns(),
                    existing.getDriveScaleRadPerNs(),
                    existing.getStaticTerms()));
}

void placeIdlePump(mlir::ModuleOp base, mlir::Block &block, mlir::Block &donor,
                   const cqp_idle_fill &fill) {
  std::optional<IdleCouplingPair> pair;
  llvm::SmallVector<pulse::DriveOp> drives;
  for (auto &op : donor) {
    if (auto drive = mlir::dyn_cast<pulse::DriveOp>(op)) {
      drives.push_back(drive);
      auto *root = idleResourceRoot(drive.getLine());
      if (auto coupling =
              mlir::dyn_cast_or_null<pulse::GetCouplingLineOp>(root)) {
        auto members = idleCouplingPair(coupling);
        if ((pair && *pair != members) ||
            (fill.qudit != members[0] && fill.qudit != members[1]))
          throw Unsupported("an idle pump must reach its selected qudit on one "
                            "coupling line");
        pair = members;
      }
    } else if (!mlir::isPure(&op) &&
               !mlir::isa<pulse::ToneOp, mlir::func::ReturnOp>(op)) {
      throw Unsupported("an idle pump may contain only fixed drives");
    }
  }
  if (!pair)
    throw Unsupported("an idle pump has no coupling-line drive");

  // Check both carriers before inserting any of this donor's simultaneous
  // drives.
  const IdleLineTimes times(block);
  for (auto &op : block) {
    if (!mlir::isa<pulse::DriveOp, pulse::DriveBasebandOp, pulse::ReadoutOp,
                   pulse::ProbeOp>(op))
      continue;
    const auto [start, end] = times(&op);
    if (start < fill.end_cycles && fill.start_cycles < end &&
        onIdlePumpCarrier(idleResourceRoot(op.getOperand(0)), *pair))
      throw InvalidValue(
          "an idle pump carrier is busy during its available window");
  }

  base->setAttr(pulse::kCouplingLinesAttr,
                mlir::UnitAttr::get(base.getContext()));
  extendIdlePumpFrequencies(
      base, donor.getParentOp()->getParentOfType<mlir::ModuleOp>(), *pair);
  for (auto drive : drives) {
    auto *root = idleResourceRoot(drive.getLine());
    auto quditLine = mlir::dyn_cast_or_null<pulse::GetDriveLineOp>(root);
    auto coupledLine = mlir::dyn_cast_or_null<pulse::GetCouplingLineOp>(root);
    auto *toneRoot = idleResourceRoot(drive.getTone());
    if (!onIdlePumpCarrier(root, *pair) ||
        (quditLine && (!quditLine.getOthers().empty() || toneRoot != root)) ||
        (!quditLine && !coupledLine))
      throw Unsupported("an idle pump needs the native tones of its own lines");
    const auto offset = pulse::startCycles(drive);
    const auto duration = pulse::durationCycles(drive);
    const auto start =
        offset ? checkedAdd(fill.start_cycles, *offset) : std::nullopt;
    const auto end =
        start && duration ? checkedAdd(*start, *duration) : std::nullopt;
    if (!offset || *offset < 0 || !start || !duration || *duration <= 0 ||
        !end || *end > fill.end_cycles)
      throw InvalidValue("an idle pump drive is outside its available window");
    auto line = idlePumpRoot(block, root);
    mlir::Value tone;
    if (coupledLine) {
      auto source = mlir::dyn_cast_or_null<pulse::ToneOp>(toneRoot);
      if (!source || !source->hasAttr(pulse::kCouplingToneAttr))
        throw Unsupported("an idle pump needs a native coupling tone");
      tone = idlePumpTone(block, source);
    } else {
      tone = line.getDefiningOp<pulse::GetDriveLineOp>().getTone();
    }
    insertIdleDrive(block, line, tone, drive, *start, *end);
  }
}

struct IdleLineCut {
  mlir::Value line;
  mlir::OpOperand *next;
  pulse::WaitOp split;
};

IdleLineCut idleLineCut(const IdleLineTimes &times, mlir::Value line,
                        int64_t start, int64_t end) {
  auto *next = nextIdleUse(line);
  while (next) {
    auto *user = next->getOwner();
    auto [at, until] = times(user);
    if (until <= start) {
      line = nextIdleValue(*next);
      next = nextIdleUse(line);
      continue;
    }
    if (at >= end)
      break;
    auto wait = mlir::dyn_cast<pulse::WaitOp>(user);
    if (!wait || at > start || end > until)
      throw InvalidValue("an idle reset overlaps an authored line operation");
    return {line, next, wait};
  }
  return {line, next, {}};
}

mlir::Value idleToneAt(const IdleLineTimes &times, mlir::Value tone,
                       mlir::Operation *anchor, int64_t start, int64_t end) {
  auto &block = *anchor->getBlock();
  for (;;) {
    // A reset already placed later in the block can consume the tone in
    // both arms. Leave those uses together on the far side of this cut.
    auto uses = tone.getUses();
    auto before = llvm::find_if(uses, [&](mlir::OpOperand &use) {
      auto *owner = use.getOwner();
      while (owner->getBlock() != &block)
        owner = owner->getParentOp();
      return owner->isBeforeInBlock(anchor);
    });
    if (before == uses.end()) {
      for (auto &use : uses)
        if (auto at = pulse::startCycles(use.getOwner()); at && *at < end)
          throw Unsupported("an authored tone change crosses the idle reset");
      return tone;
    }
    auto *owner = before->getOwner();
    if (!tone.hasOneUse() || owner->getBlock() != &block ||
        times(owner).second > start)
      throw Unsupported("an authored tone change crosses the idle reset");
    tone = nextIdleValue(*before);
  }
}

void resumeIdleLine(mlir::OpBuilder &builder, const IdleLineTimes &times,
                    IdleLineCut cut, mlir::Value result, int64_t end) {
  if (cut.split) {
    auto after =
        idleWait(builder, cut.split, result, end, times(cut.split).second);
    cut.split.getUpdatedLine().replaceAllUsesWith(after);
  } else if (cut.next) {
    cut.next->set(result);
  }
}

struct IdleResourceCut {
  mlir::Value value;
  mlir::Operation *next = nullptr;
  llvm::SmallVector<mlir::OpOperand *, 2> uses;
  pulse::WaitOp split;
};

bool continuesIdleResource(mlir::Value result, mlir::Value input,
                           mlir::Operation *branch) {
  while (auto *definition = result.getDefiningOp()) {
    if (result == input)
      return true;
    if (!branch->isProperAncestor(definition))
      break;
    result = pulse::linearPredecessor(result);
    if (!result)
      return false;
  }
  return result == input;
}

IdleResourceCut cutIdleResource(mlir::Block &block, const IdleLineTimes &times,
                                mlir::Value value, int64_t start, int64_t end) {
  for (;;) {
    IdleResourceCut cut{value, nullptr, {}, {}};
    for (auto &use : value.getUses()) {
      auto *owner = block.findAncestorOpInBlock(*use.getOwner());
      if (!owner || (cut.next && owner != cut.next))
        throw Unsupported(
            "an idle fill needs one continuation for each resource");
      cut.next = owner;
      cut.uses.push_back(&use);
    }
    if (!cut.next)
      return cut;
    auto [at, until] = times(cut.next);
    if (at >= end)
      return cut;
    if (until > start) {
      cut.split = mlir::dyn_cast<pulse::WaitOp>(cut.next);
      if (!cut.split || cut.uses.size() != 1 || at > start || end > until)
        throw InvalidValue("an idle fill overlaps an authored resource use");
      return cut;
    }
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(cut.next)) {
      mlir::Value next;
      for (auto result : branch.getResults()) {
        if (result.getType() != value.getType())
          continue;
        const auto index = result.getResultNumber();
        if (continuesIdleResource(branch.thenYield().getOperand(index), value,
                                  branch) &&
            continuesIdleResource(branch.elseYield().getOperand(index), value,
                                  branch)) {
          if (next)
            throw Unsupported(
                "an authored branch duplicates an idle-fill resource");
          next = result;
        }
      }
      if (!next)
        throw InvalidValue(
            "an authored branch ends a resource used by the idle fill");
      value = next;
    } else {
      if (cut.uses.size() != 1)
        throw Unsupported("an idle fill needs linear resource uses");
      value = nextIdleValue(*cut.uses.front());
    }
  }
}

void placeAnchoredReadingFill(mlir::ModuleOp base, mlir::func::FuncOp main,
                              mlir::func::FuncOp donor,
                              const cqp_idle_fill &fill) {
  auto &authored = main.getBody().front();
  auto &source = donor.getBody().front();
  const IdleLineTimes sourceTimes(source), baseTimes(authored);
  auto syncs = source.getOps<pulse::SyncOp>();
  if (syncs.empty())
    throw Unsupported(
        "a reading idle fill must start and end with a synchronization");
  auto first = *syncs.begin();
  auto last = first;
  for (auto sync : syncs)
    last = sync;
  const auto length = sourceTimes(last).second;
  const auto end = checkedAdd(fill.start_cycles, length);
  if (first == last || sourceTimes(first).first != 0 || length <= 0 || !end ||
      *end > fill.end_cycles || donor.getNumResults())
    throw InvalidValue("a reading idle fill is outside its available window");

  using Key = std::pair<int64_t, bool>;
  auto linesOf = [](mlir::Block &block) {
    std::map<Key, mlir::Operation *> roots;
    for (auto &op : block) {
      if (auto drive = mlir::dyn_cast<pulse::GetDriveLineOp>(op);
          drive && !drive.getOthers().empty())
        continue;
      if (!mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op) ||
          pulse::lineNumberOf(&op) != 0)
        continue;
      const Key key{idleCarrier(op.getOperand(0)),
                    mlir::isa<pulse::GetReadoutLineOp>(op)};
      if (key.first < 0 || !roots.emplace(key, &op).second)
        throw Unsupported("a reading idle fill needs ordinary physical lines");
    }
    return roots;
  };
  const auto baseLines = linesOf(authored), sourceLines = linesOf(source);
  if (!sourceLines.contains({fill.qudit, false}) ||
      first->getNumOperands() != sourceLines.size() ||
      last->getNumOperands() != sourceLines.size())
    throw Unsupported(
        "a reading idle fill must synchronize all its lines at both ends");

  pulse::AllocationTracer trace;
  struct Resource {
    mlir::Value initial;
    mlir::Value final;
    IdleResourceCut cut;
    int64_t begin;
    int64_t end;
    bool physicalLine;
  };
  llvm::SmallVector<Resource> resources;
  mlir::IRMapping mapping;
  for (const auto &[key, root] : sourceLines) {
    auto matched = baseLines.find(key);
    if (matched == baseLines.end() || matched->second->getResult(0).use_empty())
      throw InvalidValue("the base schedule must hold every reading-fill line");
    auto *baseRoot = matched->second;
    auto firstLine = llvm::find(first->getOperands(), root->getResult(0));
    if (firstLine == first->operand_end())
      throw Unsupported(
          "a reading idle fill must synchronize all its lines before playing");
    auto lastLine = llvm::find_if(last->getResults(), [&](mlir::Value value) {
      return trace(value) == root;
    });
    if (lastLine == last->result_end() || !(*lastLine).use_empty())
      throw Unsupported(
          "a reading idle fill must synchronize all its lines after playing");
    mapping.map(root->getOperand(0), baseRoot->getOperand(0));
    resources.push_back(
        {root->getResult(0), *lastLine,
         cutIdleResource(authored, baseTimes, baseRoot->getResult(0),
                         fill.start_cycles, *end),
         fill.start_cycles, *end, true});
    auto tone = root->getResult(1);
    for (auto &op : source)
      for (auto result : op.getResults())
        if (result.getType() == tone.getType() && trace(result) == root)
          tone = result;
    resources.push_back(
        {root->getResult(1), tone,
         cutIdleResource(authored, baseTimes, baseRoot->getResult(1),
                         fill.start_cycles, *end),
         fill.start_cycles, *end, false});
  }

  // Splice submissions into each link's existing linear chain. Keep the
  // actual send interval separate from the physical lines' idle window.
  auto sourceModule = donor->getParentOfType<mlir::ModuleOp>();
  for (auto link : source.getOps<classical::GetLinkOp>()) {
    mlir::Value final = link.getLink();
    std::optional<int64_t> firstSend;
    int64_t lastSend = 0;
    for (auto submit : source.getOps<classical::SubmitOp>()) {
      if (submit.getLink() != final)
        continue;
      if (!submit.getFuture().use_empty())
        throw Unsupported("an idle fill cannot take a classical answer");
      auto [at, until] = sourceTimes(submit);
      if (at < 0 || at > length || until < at)
        throw InvalidValue("an idle fill sends a request outside its window");
      firstSend = firstSend.value_or(at);
      lastSend = until;
      final = submit.getUpdatedLink();
      auto callable =
          sourceModule.lookupSymbol<classical::CallableOp>(submit.getCallee());
      if (!callable)
        throw Unsupported(
            "an idle fill needs its classical function declaration");
      if (auto existing = base.lookupSymbol(submit.getCallee())) {
        if (existing->getName() != callable->getName() ||
            existing->getAttrDictionary() != callable->getAttrDictionary())
          throw Unsupported("an idle fill's classical declaration differs from "
                            "the base program");
      } else {
        mlir::OpBuilder::atBlockBegin(base.getBody()).clone(*callable);
      }
    }
    if (!firstSend)
      continue;
    const auto start = checkedAdd(fill.start_cycles, *firstSend);
    const auto stop = checkedAdd(fill.start_cycles, lastSend);
    if (!start || !stop)
      throw InvalidValue("an idle fill's link time overflows");
    auto baseLinks = authored.getOps<classical::GetLinkOp>();
    auto baseLink = llvm::find_if(baseLinks, [&](classical::GetLinkOp other) {
      return other.getDevice() == link.getDevice();
    });
    mlir::Value value;
    if (baseLink == baseLinks.end())
      value =
          mlir::OpBuilder::atBlockBegin(&authored).clone(*link)->getResult(0);
    else
      value = (*baseLink).getLink();
    resources.push_back(
        {link.getLink(), final,
         cutIdleResource(authored, baseTimes, value, *start, *stop), *start,
         *stop, false});
  }

  auto *anchor = authored.getTerminator();
  for (const auto &resource : resources)
    if (auto *next = resource.cut.next; next && next->isBeforeInBlock(anchor))
      anchor = next;
  mlir::OpBuilder builder(anchor);
  for (const auto &resource : resources) {
    const auto &cut = resource.cut;
    if (!cut.value.getDefiningOp()->isBeforeInBlock(anchor))
      throw InvalidValue(
          "the idle fill resources have no common insertion point");
    auto value = cut.value;
    if (cut.split)
      value = idleWait(builder, cut.split, value, baseTimes(cut.split).first,
                       resource.begin);
    else if (resource.physicalLine)
      value = idleWait(builder, value, baseTimes.endOf(value), resource.begin);
    mapping.map(resource.initial, value);
  }
  for (auto &op : source) {
    if (mlir::isa<pulse::QuditAllocOp, pulse::GetDriveLineOp,
                  pulse::GetReadoutLineOp, classical::GetLinkOp,
                  mlir::func::ReturnOp>(op))
      continue;
    op.walk([&](mlir::Operation *nested) {
      const bool timed = mlir::isa<pulse::ReadoutOp, pulse::DriveOp,
                                   pulse::WaitOp, classical::SubmitOp>(nested);
      if (timed) {
        auto start = pulse::startCycles(nested),
             duration = pulse::durationCycles(nested);
        const auto stop =
            start && duration ? checkedAdd(*start, *duration) : std::nullopt;
        if (!stop || *start < 0 || *duration < 0 || *start > length ||
            (!mlir::isa<classical::SubmitOp>(nested) && *stop > length) ||
            nested->hasAttr("classical.variable"))
          throw InvalidValue(
              "a reading idle fill needs fixed operations inside its window");
        if (mlir::isa<classical::SubmitOp>(nested) &&
            nested->getBlock() != &source)
          throw Unsupported(
              "a reading idle fill needs unconditional classical submissions");
      } else if (!mlir::isa<pulse::SyncOp, mlir::scf::IfOp, mlir::scf::YieldOp>(
                     nested) &&
                 (nested->getNumRegions() || !mlir::isPure(nested))) {
        throw Unsupported(
            "a reading idle fill contains an unsupported operation");
      }
      for (auto operand : nested->getOperands()) {
        auto *producer = operand.getDefiningOp();
        if (!mapping.contains(operand) &&
            (!producer || !op.isProperAncestor(producer)))
          throw Unsupported(
              "a reading idle fill refers to an unmapped resource");
      }
    });
    auto *copied = builder.clone(op, mapping);
    copied->walk([&](mlir::Operation *nested) {
      if (auto start = pulse::startCycles(nested)) {
        const auto at = checkedAdd(*start, fill.start_cycles);
        if (!at)
          throw InvalidValue("a reading idle fill's operation time overflows");
        pulse::setTiming(nested, *at, pulse::durationCycles(nested).value_or(0),
                         {});
      }
    });
  }
  for (const auto &resource : resources) {
    auto cut = resource.cut;
    auto result = mapping.lookup(resource.final);
    if (cut.split) {
      auto after = idleWait(builder, cut.split, result, resource.end,
                            baseTimes(cut.split).second);
      cut.split.getUpdatedLine().replaceAllUsesWith(after);
      cut.split.erase();
    } else {
      for (auto *use : cut.uses)
        use->set(result);
    }
  }
}

void placeIdleReset(mlir::func::FuncOp main, mlir::func::FuncOp donor,
                    const cqp_idle_fill &fill) {
  static constexpr char shape[] =
      "an idle reset needs one synchronized readout and a conditional drive";
  auto &source = donor.getBody().front();
  auto drives = source.getOps<pulse::GetDriveLineOp>();
  auto probes = source.getOps<pulse::GetReadoutLineOp>();
  auto readouts = source.getOps<pulse::ReadoutOp>();
  auto branches = source.getOps<mlir::scf::IfOp>();
  auto syncs = source.getOps<pulse::SyncOp>();
  if (!llvm::hasSingleElement(drives) || !llvm::hasSingleElement(probes) ||
      !llvm::hasSingleElement(readouts) || !llvm::hasSingleElement(branches) ||
      llvm::range_size(syncs) != 2)
    throw Unsupported(shape);
  auto driveLine = *drives.begin();
  auto probeLine = *probes.begin();
  auto readout = *readouts.begin();
  auto branch = *branches.begin();
  auto first = *syncs.begin();
  auto last = *std::next(syncs.begin());
  auto condition = branch.getCondition().getDefiningOp<pulse::IsSetOp>();
  if (!condition || condition.getMeasurement() != readout.getResult() ||
      readout.getMode() != pulse::ReadoutMode::IQ ||
      idleCarrier(driveLine.getQudit()) != fill.qudit ||
      idleCarrier(probeLine.getQudit()) != fill.qudit ||
      !driveLine.getOthers().empty() ||
      !llvm::equal(first->getOperands(),
                   std::array<mlir::Value, 2>{driveLine.getLine(),
                                              probeLine.getLine()}) ||
      readout.getLine() != first->getResult(1) ||
      readout.getTone() != probeLine.getTone() ||
      !llvm::equal(last->getOperands(),
                   std::array<mlir::Value, 2>{first->getResult(0),
                                              readout.getUpdatedLine()}) ||
      !branch.getThenRegion().hasOneBlock() ||
      !branch.getElseRegion().hasOneBlock())
    throw Unsupported(shape);
  auto flips = branch.thenBlock()->getOps<pulse::DriveOp>();
  if (!llvm::hasSingleElement(flips))
    throw Unsupported(shape);
  auto flip = *flips.begin();
  auto thenYield =
      mlir::cast<mlir::scf::YieldOp>(branch.thenBlock()->getTerminator());
  auto elseYield =
      mlir::cast<mlir::scf::YieldOp>(branch.elseBlock()->getTerminator());
  if (flip.getLine() != last->getResult(0) ||
      flip.getTone() != driveLine.getTone() ||
      !llvm::equal(thenYield->getOperands(),
                   std::array<mlir::Value, 2>{flip.getUpdatedLine(),
                                              flip.getUpdatedTone()}) ||
      !llvm::equal(
          elseYield->getOperands(),
          std::array<mlir::Value, 2>{last->getResult(0), driveLine.getTone()}))
    throw Unsupported(shape);
  for (auto &op : source)
    op.walk([&](mlir::Operation *nested) {
      if (nested == branch.getOperation() || nested == readout.getOperation() ||
          nested == flip.getOperation() || nested == first.getOperation() ||
          nested == last.getOperation() ||
          mlir::isa<mlir::func::ReturnOp, mlir::scf::YieldOp>(nested))
        return;
      if (nested->getNumRegions() || !mlir::isPure(nested))
        throw Unsupported(shape);
    });

  const auto readoutStart = pulse::startCycles(readout);
  const auto readoutDuration = pulse::durationCycles(readout);
  const auto driveStart = pulse::startCycles(flip);
  const auto driveDuration = pulse::durationCycles(flip);
  const auto length = driveStart && driveDuration
                          ? checkedAdd(*driveStart, *driveDuration)
                          : std::nullopt;
  const auto end =
      length ? checkedAdd(fill.start_cycles, *length) : std::nullopt;
  if (readoutStart != 0 || !readoutDuration || *readoutDuration <= 0 ||
      !driveStart || *driveStart < *readoutDuration || !driveDuration ||
      *driveDuration <= 0 || !end || *end > fill.end_cycles)
    throw InvalidValue("an idle reset is outside its available window");

  auto &block = main.getBody().front();
  pulse::GetDriveLineOp driveRoot;
  pulse::GetReadoutLineOp readoutRoot;
  for (auto line : block.getOps<pulse::GetDriveLineOp>())
    if (idleCarrier(line.getQudit()) == fill.qudit) {
      if (driveRoot || !line.getOthers().empty())
        throw Unsupported("an idle reset needs one ordinary drive line");
      driveRoot = line;
    }
  for (auto line : block.getOps<pulse::GetReadoutLineOp>())
    if (idleCarrier(line.getQudit()) == fill.qudit) {
      if (readoutRoot)
        throw Unsupported("an idle reset needs one ordinary readout line");
      readoutRoot = line;
    }
  if (!driveRoot || !readoutRoot || readoutRoot.getLine().use_empty())
    throw InvalidValue("the base schedule must hold both idle-reset lines");
  const IdleLineTimes times(block);
  auto driveCut =
      idleLineCut(times, driveRoot.getLine(), fill.start_cycles, *end);
  auto readoutCut =
      idleLineCut(times, readoutRoot.getLine(), fill.start_cycles, *end);
  auto *anchor = block.getTerminator();
  for (auto cut : {driveCut, readoutCut}) {
    if (!cut.next)
      continue;
    auto *user = cut.next->getOwner();
    if (user->getBlock() != &block)
      throw Unsupported("an idle reset cannot cut an authored branch");
    if (user->isBeforeInBlock(anchor))
      anchor = user;
  }
  auto driveTone =
      idleToneAt(times, driveRoot.getTone(), anchor, fill.start_cycles, *end);
  auto readoutTone =
      idleToneAt(times, readoutRoot.getTone(), anchor, fill.start_cycles, *end);
  for (auto value : {driveCut.line, readoutCut.line, driveTone, readoutTone})
    if (!value.getDefiningOp()->isBeforeInBlock(anchor))
      throw Unsupported("the idle reset lines have no common insertion point");

  mlir::OpBuilder builder(anchor);
  auto prefix = [&](IdleLineCut cut) -> mlir::Value {
    return cut.split ? idleWait(builder, cut.split, cut.line,
                                times(cut.split).first, fill.start_cycles)
                     : cut.line;
  };
  mlir::IRMapping mapping;
  mapping.map(driveLine.getQudit(), driveRoot.getQudit());
  if (probeLine.getQudit() != driveLine.getQudit())
    mapping.map(probeLine.getQudit(), readoutRoot.getQudit());
  mapping.map(driveLine.getLine(), prefix(driveCut));
  mapping.map(driveLine.getTone(), driveTone);
  mapping.map(probeLine.getLine(), prefix(readoutCut));
  mapping.map(probeLine.getTone(), readoutTone);
  // Redirect only the original successors of the two tones, preserving the
  // captured input in the conditional's two arms.
  llvm::SmallVector<mlir::OpOperand *> driveUses, readoutUses;
  for (auto &use : driveTone.getUses())
    driveUses.push_back(&use);
  for (auto &use : readoutTone.getUses())
    readoutUses.push_back(&use);
  int64_t readoutEnd = *checkedAdd(fill.start_cycles, *readoutDuration);
  for (auto &op : source) {
    if (mlir::isa<pulse::QuditAllocOp, pulse::GetDriveLineOp,
                  pulse::GetReadoutLineOp, mlir::func::ReturnOp>(op))
      continue;
    op.walk([&](mlir::Operation *nested) {
      for (auto operand : nested->getOperands()) {
        auto *producer = operand.getDefiningOp();
        if (!mapping.contains(operand) &&
            (!producer || !op.isProperAncestor(producer)))
          throw Unsupported("an idle reset refers to an unmapped source value");
      }
    });
    auto *copied = builder.clone(op, mapping);
    if (&op == readout.getOperation())
      pulse::setTiming(copied, fill.start_cycles, *readoutDuration, {});
    if (&op == branch.getOperation())
      copied->walk([&](pulse::DriveOp drive) {
        pulse::setTiming(drive, *end - *driveDuration, *driveDuration, {});
      });
  }
  for (auto *use : driveUses)
    use->set(mapping.lookup(branch->getResult(1)));
  for (auto *use : readoutUses)
    use->set(mapping.lookup(readout.getUpdatedTone()));
  resumeIdleLine(builder, times, driveCut, mapping.lookup(branch->getResult(0)),
                 *end);
  resumeIdleLine(builder, times, readoutCut, mapping.lookup(last->getResult(1)),
                 readoutEnd);
  if (driveCut.split)
    driveCut.split.erase();
  if (readoutCut.split)
    readoutCut.split.erase();
}

/// Add the selected line's tone to a loop that previously only waited or
/// synchronized on its line. Every later use resumes from the loop's tone.
mlir::Value carryIdleTone(mlir::scf::ForOp &loop, pulse::GetDriveLineOp host) {
  if (host->getBlock() != loop->getBlock() || !host->isBeforeInBlock(loop))
    throw Unsupported("a retained idle fill needs a tone from before the loop");
  mlir::Value tone = host.getTone();
  auto *after = nextIdleUse(tone);
  while (after) {
    auto *user = after->getOwner();
    if (user == loop.getOperation() || user->getBlock() != loop->getBlock())
      throw Unsupported(
          "a retained idle fill needs a linear tone outside the loop");
    if (!user->isBeforeInBlock(loop))
      break;
    tone = nextIdleValue(*after);
    after = nextIdleUse(tone);
  }
  auto extended = pulse::carryLoopValue(loop, tone);
  if (!extended)
    throw Unsupported(
        "a retained idle fill could not carry its tone through the loop");
  loop = extended;
  if (after)
    after->set(loop.getResults().back());
  return loop.getRegionIterArgs().back();
}

// Candidate helper for Module.cpp. The caller owns a clone of the prepared
// source, has resolved every insertion point on that clone, and will run its
// original scheduler after splicing all the fills.

struct IdleSourcePoint {
  // A negative site names the function's end. Occurrences distinguish
  // several copies of a source site present in the prepared program.
  int64_t site;
  size_t occurrence;
  bool after;
};

mlir::Operation *idleSourceAnchor(mlir::func::FuncOp main,
                                  IdleSourcePoint point) {
  if (point.site < 0)
    return main.getBody().front().getTerminator();
  mlir::Operation *anchor = nullptr;
  main.walk([&](mlir::Operation *op) {
    auto loc = mlir::dyn_cast<mlir::FileLineColLoc>(op->getLoc());
    if (!loc || loc.getFilename().getValue() != "pulse.site" ||
        static_cast<int64_t>(loc.getLine()) != point.site ||
        loc.getColumn() != 0)
      return mlir::WalkResult::advance();
    if (point.occurrence > 0) {
      --point.occurrence;
      return mlir::WalkResult::advance();
    }
    anchor = point.after ? op->getNextNode() : op;
    return mlir::WalkResult::interrupt();
  });
  if (!anchor)
    throw Unsupported(
        "an idle tile has no matching point in the prepared source");
  return anchor;
}

/// The linear line or tone from `root` that is current immediately before
/// `anchor`. A retained loop must explicitly carry any resource used inside.
mlir::Value idleInputAt(mlir::Operation *anchor, pulse::GetDriveLineOp root,
                        mlir::Type type) {
  auto matches = [&](mlir::Value value) {
    return value.getType() == type && idleResourceRoot(value) == root;
  };
  for (auto *before = anchor->getPrevNode(); before;
       before = before->getPrevNode()) {
    auto found = llvm::find_if(before->getResults(), matches);
    if (found != before->getResults().end())
      return *found;
  }
  auto arguments = anchor->getBlock()->getArguments();
  auto found = llvm::find_if(arguments, matches);
  return found != arguments.end() ? *found : mlir::Value();
}

mlir::OpOperand *idleSuccessorAt(mlir::Operation *anchor, mlir::Value input) {
  auto *use = nextIdleUse(input);
  if (use && (use->getOwner()->getBlock() != anchor->getBlock() ||
              use->getOwner()->isBeforeInBlock(anchor)))
    throw Unsupported(
        "an idle tile needs a linear successor at its source point");
  return use;
}

struct IdleSourcePulse {
  pulse::DriveOp drive;
  int64_t start;
  int64_t end;
};

struct IdleSourceDonor {
  pulse::GetDriveLineOp root;
  llvm::SmallVector<IdleSourcePulse> pulses;
  int64_t duration = 0;
};

void spliceIdleDrive(mlir::Operation *anchor, pulse::GetDriveLineOp root,
                     const IdleSourceDonor &donor, int64_t waitBefore,
                     int64_t waitAfter, uint32_t marker) {
  const auto padding = checkedAdd(waitBefore, waitAfter);
  const auto span =
      padding ? checkedAdd(*padding, donor.duration) : std::nullopt;
  if (waitBefore < 0 || waitAfter < 0 || !span ||
      *span > pulse::kScheduleCycleLimit ||
      marker > uint32_t{std::numeric_limits<int32_t>::max()})
    throw InvalidValue("an idle tile has an invalid wait or source number");
  auto loop = mlir::dyn_cast<mlir::scf::ForOp>(anchor->getParentOp());
  if (!mlir::isa<mlir::func::FuncOp>(anchor->getParentOp()) &&
      (!loop || !mlir::isa<mlir::func::FuncOp>(loop->getParentOp())))
    throw Unsupported(
        "a source idle drive needs a fixed entry or top-level loop body");
  const auto lineType = root.getLine().getType();
  const auto toneType = root.getTone().getType();
  auto line = idleInputAt(anchor, root, lineType);
  if (!line)
    throw Unsupported(
        "an idle drive's line is unavailable at its source point");
  auto tone = idleInputAt(anchor, root, toneType);
  if (!tone && loop) {
    tone = carryIdleTone(loop, root);
    line = idleInputAt(anchor, root, lineType);
  }
  if (!tone || !line)
    throw Unsupported(
        "an idle drive's tone cannot be carried at its source point");
  auto *lineUse = idleSuccessorAt(anchor, line);
  auto *toneUse = idleSuccessorAt(anchor, tone);
  mlir::OpBuilder builder(anchor);
  auto loc =
      mlir::FileLineColLoc::get(builder.getContext(), "pulse.site", marker, 1);
  auto written = [&](mlir::Operation *op) {
    pulse::setTiming(op, std::nullopt, std::nullopt, {});
    op->setLoc(loc);
    op->setAttr("pulse.written", builder.getUnitAttr());
  };
  auto wait = [&](mlir::Value input, int64_t cycles) {
    if (!cycles)
      return input;
    auto result = idleWait(builder, input, 0, cycles);
    written(result.getDefiningOp());
    return result;
  };
  mlir::IRMapping map;
  line = wait(line, waitBefore);
  int64_t end = 0;
  for (const auto &event : donor.pulses) {
    auto input = event.drive;
    cloneIdleWaveform(builder, map, input.getPulse());
    map.map(input.getLine(), wait(line, event.start - end));
    map.map(input.getTone(), tone);
    auto drive = mlir::cast<pulse::DriveOp>(builder.clone(*input, map));
    written(drive);
    line = drive.getUpdatedLine();
    tone = drive.getUpdatedTone();
    end = event.end;
  }
  auto last = wait(line, donor.duration - end + waitAfter);
  if (lineUse)
    lineUse->set(last);
  if (toneUse)
    toneUse->set(tone);
}

/// A drive fill with the padding set by the planner. The donor stays live
/// until its waveforms and drives have been cloned into the prepared source.
struct IdleSourceDrive {
  IdleSourcePoint point;
  int64_t qudit;
  IdleSourceDonor donor;
  int64_t waitBefore;
  int64_t waitAfter;
  uint32_t marker;
};

void spliceIdleDrives(mlir::ModuleOp base,
                      llvm::ArrayRef<IdleSourceDrive> drives) {
  auto main = idleMain(base);
  if (pulse::saysCouplingLines(base) ||
      pulse::scheduleStateOf(main) != pulse::ScheduleState::Unscheduled)
    throw Unsupported(
        "source idle drives need ordinary lines in an unscheduled program");
  auto verified = main.walk([](mlir::Operation *op) {
    if (mlir::isa<mlir::scf::IfOp, pulse::CallOp, pulse::ScheduleBlockOp>(op))
      return mlir::WalkResult::interrupt();
    return mlir::WalkResult::advance();
  });
  if (verified.wasInterrupted())
    throw Unsupported("source idle drives need a prepared program without "
                      "retained calls or branches");

  llvm::DenseMap<int64_t, pulse::GetDriveLineOp> roots;
  for (auto root : main.getBody().front().getOps<pulse::GetDriveLineOp>()) {
    auto qudit = idleCarrier(root.getQudit());
    auto [found, unique] = roots.try_emplace(qudit, root);
    if (!unique || !root.getOthers().empty())
      found->second = {};
  }

  llvm::SmallVector<mlir::Operation *> anchors;
  for (const IdleSourceDrive &drive : drives)
    anchors.push_back(idleSourceAnchor(main, drive.point));
  for (auto [drive, anchor] : llvm::zip(drives, anchors)) {
    auto root = roots.lookup(drive.qudit);
    if (!root ||
        pulse::lineNumberOf(root) != pulse::lineNumberOf(drive.donor.root))
      throw Unsupported(
          "an idle tile needs an unshared drive line in the prepared source");
    spliceIdleDrive(anchor, root, drive.donor, drive.waitBefore,
                    drive.waitAfter, drive.marker);
  }
}

/// Read a single ordinary drive line's scheduled drives and waits. The
/// linear chain keeps its own tone and remains available through the donor.
IdleSourceDonor idleSourceDonor(mlir::ModuleOp donor, double clockGHz,
                                int64_t qudit) {
  if (pulse::saysCouplingLines(donor) || pulse::clockGHz(donor) != clockGHz)
    throw Unsupported("a source idle drive needs a donor at the program clock");
  auto main = flatIdleMain(donor);
  IdleSourceDonor result;
  mlir::Value line, tone;
  for (auto &op : main.getBody().front()) {
    auto drive = mlir::dyn_cast<pulse::DriveOp>(op);
    auto wait = mlir::dyn_cast<pulse::WaitOp>(op);
    if (!drive && !wait) {
      if (!mlir::isa<pulse::QuditAllocOp, pulse::GetDriveLineOp,
                     mlir::func::ReturnOp>(&op) &&
          !mlir::isPure(&op))
        throw Unsupported("a source idle tile needs fixed drives and waits");
      continue;
    }
    auto input = drive ? drive.getLine() : wait.getLine();
    if (!result.root) {
      result.root = input.getDefiningOp<pulse::GetDriveLineOp>();
      if (!result.root || !result.root.getOthers().empty() ||
          idleCarrier(result.root.getQudit()) != qudit)
        throw Unsupported("a source idle tile needs its selected drive line");
      line = result.root.getLine();
      tone = result.root.getTone();
    }
    if (input != line)
      throw Unsupported("a source idle tile needs a linear drive line");
    const auto start = pulse::startCycles(&op);
    const auto length = pulse::durationCycles(&op);
    const auto end =
        start && length ? checkedAdd(*start, *length) : std::nullopt;
    if (!end || *start < result.duration || *length < 0 ||
        op.hasAttr("pulse.variable_wait"))
      throw Unsupported("a source idle tile needs fixed drives and waits");
    result.duration = *end;
    if (drive) {
      if (*length == 0 || drive.getTone() != tone ||
          op.hasAttr("phase_offset") || op.hasAttr("frame_phase_offset"))
        throw Unsupported(
            "a source idle tile needs the selected drive line's ordinary tone");
      result.pulses.push_back({drive, *start, *end});
      line = drive.getUpdatedLine();
      tone = drive.getUpdatedTone();
    } else {
      line = wait.getUpdatedLine();
    }
  }
  if (result.pulses.empty())
    throw Unsupported("a source idle tile needs at least one drive");
  return result;
}

void placeRetainedIdleDrive(mlir::ModuleOp base, mlir::scf::ForOp &loop,
                            const cqp_idle_fill &fill) {
  if (pulse::saysCouplingLines(base) ||
      pulse::constantTripCount(loop).value_or(0) < 2)
    throw Unsupported("a retained idle fill needs a fixed ordinary drive loop");
  auto &body = *loop.getBody();
  std::optional<int64_t> first, period;
  int64_t last = 0;
  for (auto &op : body) {
    if (!mlir::isa<pulse::DriveOp, pulse::WaitOp>(&op)) {
      if (!mlir::isa<pulse::SyncOp, mlir::scf::YieldOp>(&op) &&
          !mlir::isPure(&op))
        throw Unsupported("a retained idle fill needs a plain drive loop");
      continue;
    }
    const auto start = pulse::startCycles(&op),
               length = pulse::durationCycles(&op);
    const auto end =
        start && length ? checkedAdd(*start, *length) : std::nullopt;
    auto periods = pulse::periodCycles(&op);
    if (!end || periods.size() != 1 || periods[0] <= 0 ||
        (period && *period != periods[0]))
      throw Unsupported("a retained idle fill needs one fixed loop period");
    first = std::min(first.value_or(*start), *start);
    period = periods[0];
    last = std::max(last, *end);
  }
  const auto roundEnd =
      first && period ? checkedAdd(*first, *period) : std::nullopt;
  if (!roundEnd || last > *roundEnd || fill.qudit < 0 || !fill.bytecode ||
      !fill.bytecode_size || fill.start_cycles < *first ||
      fill.end_cycles <= fill.start_cycles || fill.end_cycles > *roundEnd)
    throw Unsupported(
        "a retained idle fill must fit within the first loop round");

  mlir::Value line, tone;
  pulse::GetDriveLineOp host;
  for (auto argument : loop.getRegionIterArgs()) {
    if (!mlir::isa<pulse::DriveLineType, pulse::ToneType>(argument.getType()))
      continue;
    auto root = mlir::dyn_cast_or_null<pulse::GetDriveLineOp>(
        idleResourceRoot(argument));
    if (!root || idleCarrier(root.getQudit()) != fill.qudit)
      continue;
    if ((host && host != root) || !root.getOthers().empty())
      throw Unsupported("a retained idle fill needs one unshared drive line");
    host = root;
    if (mlir::isa<pulse::DriveLineType>(argument.getType()))
      line = argument;
    else if (mlir::isa<pulse::ToneType>(argument.getType()))
      tone = argument;
  }
  if (!line || !host)
    throw Unsupported(
        "a retained idle fill needs a drive line carried by the loop");

  auto donor = loader::read(base.getContext(),
                            {fill.bytecode, fill.bytecode_size}, true);
  const auto pattern =
      idleSourceDonor(*donor, pulse::clockGHz(base), fill.qudit);
  if (pulse::lineNumberOf(pattern.root) != pulse::lineNumberOf(host))
    throw Unsupported(
        "a retained idle fill must use its selected line's ordinary tone");
  const auto end = checkedAdd(fill.start_cycles, pattern.duration);
  if (!end || *end > fill.end_cycles)
    throw InvalidValue("a retained idle drive is outside its available window");
  if (!tone) {
    const auto argument = mlir::cast<mlir::BlockArgument>(line).getArgNumber();
    tone = carryIdleTone(loop, host);
    line = loop.getBody()->getArgument(argument);
  }
  const auto stride = *period;
  for (const auto &event : pattern.pulses)
    insertIdleDrive(*loop.getBody(), line, tone, event.drive,
                    fill.start_cycles + event.start,
                    fill.start_cycles + event.end, roundEnd,
                    llvm::ArrayRef<int64_t>(stride));
}

bool placeIdleFill(mlir::ModuleOp base, mlir::func::FuncOp main,
                   const cqp_idle_fill &fill, bool authoredBranches,
                   bool &sends, bool &pumps) {
  if (!fill.bytecode || !fill.bytecode_size || fill.start_cycles < 0 ||
      fill.end_cycles <= fill.start_cycles)
    throw InvalidValue(
        "an idle fill needs bytecode and a positive available window");
  auto donor = loader::read(base.getContext(),
                            {fill.bytecode, fill.bytecode_size}, true);
  if (pulse::clockGHz(base) != pulse::clockGHz(*donor))
    throw InvalidValue(
        "the idle fill's clock differs from the scheduled clock");
  auto from = idleMain(*donor);
  auto &source = from.getBody().front();
  auto readouts = source.getOps<pulse::ReadoutOp>();
  if (!readouts.empty()) {
    const bool submits = !source.getOps<classical::SubmitOp>().empty();
    const bool conditional = !source.getOps<mlir::scf::IfOp>().empty();
    if (authoredBranches || submits || !conditional ||
        !llvm::hasSingleElement(readouts) ||
        !llvm::hasSingleElement(source.getOps<pulse::GetDriveLineOp>()) ||
        !llvm::hasSingleElement(source.getOps<pulse::GetReadoutLineOp>()))
      placeAnchoredReadingFill(base, main, from, fill);
    else
      placeIdleReset(main, from, fill);
    sends |= submits;
    return true;
  }
  if (authoredBranches)
    throw Unsupported(
        "a drive-only idle fill needs a schedule without branches");
  flatIdleMain(*donor);
  auto &block = main.getBody().front();
  if (pulse::saysCouplingLines(*donor)) {
    placeIdlePump(base, block, source, fill);
    pumps = true;
    return false;
  }
  auto carrier = [](pulse::GetDriveLineOp line) -> int64_t {
    auto allocated = line.getQudit().getDefiningOp<pulse::QuditAllocOp>();
    return allocated ? allocated.getQuditAttr().getInt() : -1;
  };
  llvm::DenseMap<int64_t, pulse::GetDriveLineOp> roots;
  for (auto line : block.getOps<pulse::GetDriveLineOp>()) {
    if (const auto id = carrier(line); id >= 0) {
      auto [entry, unique] = roots.try_emplace(id, line);
      if (!unique || !line.getOthers().empty())
        entry->second = {};
    }
  }
  if (fill.qudit < 0 || !roots.lookup(fill.qudit))
    throw InvalidValue(
        "the idle fill's drive line is absent from the base schedule");

  llvm::DenseMap<mlir::Value, pulse::GetDriveLineOp> lines;
  llvm::DenseMap<mlir::Value, pulse::GetDriveLineOp> tones;
  llvm::DenseMap<int64_t, int64_t> previousEnds;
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
    if (!fetch || !fetch.getOthers().empty())
      throw Unsupported(
          "an idle fill must use its qudit's ordinary drive line");
    const int64_t id = carrier(fetch);
    auto root = id >= 0 ? roots.lookup(id) : pulse::GetDriveLineOp{};
    if (!root)
      throw InvalidValue(
          "an idle fill uses a drive line absent from the base schedule");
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
    auto previous = previousEnds.try_emplace(id, fill.start_cycles).first;
    if (!offset || *offset < 0 || !start || !duration || *duration < 0 ||
        (drive && *duration == 0) || !end || *start < previous->second ||
        *end > fill.end_cycles)
      throw InvalidValue("an idle operation is outside its available window");
    if (wait) {
      if (*duration != 0)
        insertIdleWait(block, root, wait, *start, *end);
      lines[wait.getUpdatedLine()] = fetch;
    } else {
      insertIdleDrive(block, root.getLine(), root.getTone(), drive, *start,
                      *end);
      lines[drive.getUpdatedLine()] = fetch;
      tones[drive.getUpdatedTone()] = fetch;
    }
    previous->second = *end;
  }
  if (!previousEnds.contains(fill.qudit))
    throw Unsupported(
        "an idle fill must use its selected carrier's drive line");
  return false;
}

void numberIdleReadouts(mlir::func::FuncOp main) {
  llvm::SmallVector<std::pair<int64_t, mlir::Operation *>> readouts;
  main.walk([&](mlir::Operation *op) {
    if (!mlir::isa<pulse::ReadoutOp, pulse::AcquireOp>(op) &&
        op->getName().getStringRef() != "pulse.iq_acquire")
      return;
    const auto start = pulse::startCycles(op),
               length = pulse::durationCycles(op);
    const auto end =
        start && length ? checkedAdd(*start, *length) : std::nullopt;
    if (!end || op->hasAttr(pulse::kReadoutIterationAttr))
      throw Unsupported("idle resets need flat readouts with fixed timing");
    readouts.emplace_back(*end, op);
  });
  std::stable_sort(
      readouts.begin(), readouts.end(),
      [](const auto &a, const auto &b) { return a.first < b.first; });
  int64_t number = 0;
  auto i64 = mlir::IntegerType::get(main.getContext(), 64);
  for (auto [end, op] : readouts)
    op->setAttr(pulse::kReadoutNumberAttr,
                mlir::IntegerAttr::get(i64, number++));
}

// A finite f64 value that feeds only the real amplitude of a square cannot
// change the Pulse verifier's lengths, types, control flow, or realness checks.
// The first rebind still runs both verifiers, and unused-line
// warnings keep their ordinary path.
bool canShareAmplitudeVerification(mlir::ModuleOp module) {
  if (pulse::saysCouplingLines(module) ||
      module->hasAttr("pulse.first_rounds_wanted") ||
      !llvm::hasSingleElement(module.getBody()->getOperations()))
    return false;
  auto main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main || !main.getBody().hasOneBlock() || !main.getNumArguments() ||
      main.getFunctionType().getNumResults())
    return false;
  for (mlir::BlockArgument argument : main.getArguments()) {
    if (!argument.getType().isF64())
      return false;
    for (mlir::OpOperand &use : argument.getUses()) {
      auto square = mlir::dyn_cast<pulse::SquarePulseOp>(use.getOwner());
      if (!square || &square.getAmpRealMutable() != &use)
        return false;
    }
  }
  for (mlir::Operation &op : main.getBody().front()) {
    if (op.getNumRegions() ||
        mlir::isa<pulse::CallOp, simulation::ExpectationOp>(&op))
      return false;
    if (auto drive = mlir::dyn_cast<pulse::GetDriveLineOp>(&op);
        drive && drive.getLine().use_empty())
      return false;
    if (auto readout = mlir::dyn_cast<pulse::GetReadoutLineOp>(&op);
        readout && readout.getLine().use_empty())
      return false;
  }
  return mlir::SymbolTable::symbolKnownUseEmpty(main, module);
}

void scheduleDefinitions(cqp_module_s &handle,
                         const cqp_schedule_options &options,
                         cqp_module *placed, bool owned) {
  const auto &pending = handle.pendingDefinitions;
  if (handle.decoded.kernelCalls && !pending)
    throw Unsupported("definition calls require their resolved native callees");
  auto candidate =
      owned ? std::move(handle.decoded.module)
            : mlir::OwningOpRef<mlir::ModuleOp>(handle.decoded.module->clone());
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
  if (handle.readBytes)
    handle.amplitudeBinding = AmplitudeBinding::Scheduled;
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

cqp_status cqp_context_acquire_private(cqp_context *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    registerContextForkHandlers();
    result = new cqp_context_s(true);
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
    if (input.size < CQP_ABI_SIZE_THROUGH(cqp_build_inputs, lost_line_count))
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
                        (input.flags & CQP_BUILD_DEFINITION_CALLS) != 0,
                        true};
    std::lock_guard guard(lease.mutex);
    auto count = static_cast<int64_t>(word_count);
    if (!lease.isPrivate)
      SharedContextPool::charge(lease.context.get(), count);
    auto decoded = decodePacked(*lease.builder, stream, packed);
    auto moduleContext = lease.context;
    if (decoded.retry == PackedRetry::Simulation) {
      if (lease.isPrivate) {
        moduleContext = lease.privateVariant(true);
        mlir::OpBuilder builder(moduleContext.get());
        decoded = decodePacked(builder, stream, packed);
      } else {
        moduleContext = SimulationContextPool::acquire(count);
        auto builder = std::make_unique<mlir::OpBuilder>(moduleContext.get());
        lease.builder = std::move(builder);
        lease.context = moduleContext;
        decoded = decodePacked(*lease.builder, stream, packed);
      }
    }
    if (decoded.retry == PackedRetry::Coupling) {
      if (!pulse::holdsCouplingLines(*moduleContext))
        moduleContext = lease.isPrivate ? lease.privateVariant(false)
                                        : SharedContextPool::acquireCoupled();
      if (!moduleContext->getLoadedDialect<simulation::SimulationDialect>() &&
          packedHasExpectation(stream))
        moduleContext = lease.isPrivate ? lease.privateVariant(true)
                                        : SimulationContextPool::acquire(count);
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
    handle.clearCachedModuleState();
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
    if (auto main = mainFunction(ir); !main || main.getNumArguments())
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
    std::lock_guard guard(handle.mutex);
    auto *amplitudeVerification =
        handle.amplitudeBinding == AmplitudeBinding::Bound
            ? handle.cache->amplitudeVerification.get()
            : nullptr;
    const bool verifyOnly = count == 1 && passes && passes[0] &&
                            std::strcmp(passes[0], "pulse-verify") == 0;
    if (verifyOnly && amplitudeVerification &&
        amplitudeVerification->load(std::memory_order_relaxed))
      return;
    auto moduleOp = *handle.decoded.module;
    const auto resetVerificationCache = [&] {
      if (handle.cache)
        handle.cache->cpuProgram.reset();
      handle.scheduledIrVerified = false;
    };
    // The loader has already registered the dialects. With no first-round
    // rewrite pending, a standalone Pulse verifier needs no pass manager.
    if (verifyOnly && handle.readBytes && !handle.decoded.kernelCalls &&
        !moduleOp->hasAttr("pulse.first_rounds_wanted")) {
      resetVerificationCache();
      runPulseVerification(moduleOp, "MLIR pass pipeline failed");
    } else {
      auto pipeline = strings(passes, count, "passes");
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
      if (verifyOnly)
        resetVerificationCache();
      else
        handle.clearCachedModuleState();
      runPipelineVerifyingOnce(*cached, moduleOp, "MLIR pass pipeline failed",
                               !handle.decoded.kernelCalls);
      ContextStore::keepPipeline(handle.context.get(), std::move(pipeline),
                                 std::move(cached));
    }
    if (verifyOnly && amplitudeVerification)
      amplitudeVerification->store(true, std::memory_order_relaxed);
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
      if (handle.scheduledIrVerified) {
        llvm::SmallString<2048> text;
        llvm::raw_svector_ostream stream(text);
        printModule(ir, stream, PrintVerification::Verified);
        giveBuffer({text.data(), text.size()}, result);
      } else {
        giveBuffer(printModule(ir), result);
      }
      return;
    }
    requireBoundLoweringInputs(ir);
    switch (level) {
    case CQP_IR_QOP: {
      auto registry = loweringDialectRegistry();
      giveBuffer(lowerPulseToQOpText(printModule(ir), registry), result);
      return;
    }
    case CQP_IR_CUDM:
    case CQP_IR_LLVM:
#ifdef __EMSCRIPTEN__
      throw Unsupported(
          "GPU and LLVM lowering are unavailable in the CPU WebAssembly build");
#else
      if (level == CQP_IR_CUDM) {
        auto registry = loweringDialectRegistry();
        auto qop = lowerPulseToQOpText(printModule(ir), registry);
        giveBuffer(lowerQOpToCuDensityMatText(qop, registry), result);
        return;
      }
      giveBuffer(lowerPulseToLLVMText(ir), result);
      return;
#endif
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
    handle.clearCachedModuleState();
    result = runLowerSelectsPass(manager, *handle.decoded.module,
                                 handle.decoded.runTime);
  });
}

static void scheduleModule(cqp_module module,
                           const cqp_schedule_options *options,
                           cqp_module *placed, bool keepPlaced,
                           bool foldBoundValues = false, bool owned = false) {
  if (keepPlaced)
    require(placed, "placed") = nullptr;
  auto &handle = require(module, "module");
  auto &opts = require(options, "options");
  if (opts.size < CQP_ABI_SIZE_THROUGH(cqp_schedule_options, switch_penalty))
    throw capi::AbiError(
        "cqp_schedule_options is smaller than this ABI requires");
  require(opts.policy, "policy");
  std::lock_guard guard(handle.mutex);
  handle.clearCachedModuleState();
  auto ir = *handle.decoded.module;
  auto hasLoadedEntry = [&] {
    auto main = mainFunction(ir);
    return main && main->hasAttr("pulse.loaded_entry");
  };
  if (handle.decoded.kernelCalls || hasLoadedEntry()) {
    if (foldBoundValues)
      throw InvalidValue("bind and schedule requires a packed entry");
    scheduleDefinitions(handle, opts, placed, owned);
    return;
  }
  auto settings = schedulePipelineOptions(
      ir, opts.policy, opts.max_drives, opts.max_readouts, opts.readout_latency,
      opts.switch_penalty, true, std::nullopt, foldBoundValues);
  auto passes = ContextStore::take(handle.context.get(), settings);
  if (!passes) {
    passes = std::make_unique<mlir::PassManager>(handle.context.get());
    addSchedulePasses(*passes, settings);
  }
  runPipelineVerifyingOnce(*passes, ir, "pulse scheduling failed", true);
  handle.scheduledIrVerified = true;
  ContextStore::keep(handle.context.get(), std::move(settings),
                     std::move(passes));
}

cqp_status cqp_module_schedule(cqp_module module,
                               const cqp_schedule_options *options) {
  return capi::protect(
      [&] { scheduleModule(module, options, nullptr, false); });
}

cqp_status cqp_module_schedule_with_placed(cqp_module module,
                                           const cqp_schedule_options *options,
                                           cqp_module *placed) {
  return capi::protect([&] { scheduleModule(module, options, placed, true); });
}

cqp_status cqp_module_schedule_owned(cqp_module *module,
                                     const cqp_schedule_options *options,
                                     cqp_module *placed) {
  return capi::protect([&] {
    auto &result = require(module, "module");
    auto owned = std::unique_ptr<cqp_module_s>(std::exchange(result, nullptr));
    if (placed == module)
      throw InvalidValue("placed must be a separate output slot");
    scheduleModule(owned.get(), options, placed, placed != nullptr,
                   /*foldBoundValues=*/false, /*owned=*/true);
    result = owned.release();
  });
}

cqp_status cqp_module_with_result_waits(cqp_module module,
                                        const cqp_result_wait *waits,
                                        size_t wait_count, cqp_module *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    auto &handle = require(module, "module");
    std::map<int64_t, std::vector<int64_t>> byReadout;
    for (const auto &wait : inputSpan(waits, wait_count, "waits")) {
      capi::checkFixedLayout(wait, "result wait");
      if (wait.readout_operation < 0 || wait.qudit < -1 || wait.cycles < 0 ||
          wait.cycles > pulse::kScheduleCycleLimit ||
          (wait.line_kind != CQP_RESULT_WAIT_DRIVE &&
           wait.line_kind != CQP_RESULT_WAIT_READOUT &&
           wait.line_kind != CQP_RESULT_WAIT_OTHER))
        throw InvalidValue("invalid readout result wait");
      auto &lineWaits = byReadout[wait.readout_operation];
      lineWaits.insert(lineWaits.end(), {static_cast<int64_t>(wait.line_kind),
                                         wait.qudit, wait.cycles});
    }
    std::lock_guard guard(handle.mutex);
    auto ir = *handle.decoded.module;
    auto main = ir.lookupSymbol<mlir::func::FuncOp>("main");
    if (!main ||
        pulse::scheduleStateOf(main) != pulse::ScheduleState::Unscheduled)
      throw InvalidValue("result waits need an unscheduled main function");
    auto copy = mlir::OwningOpRef<mlir::ModuleOp>(ir.clone());
    annotateResultWaits(*copy, byReadout, true);
    result = derivedModule(handle, std::move(copy));
  });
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

cqp_status cqp_module_program_window(cqp_module module, int64_t start_cycles,
                                     int64_t end_cycles,
                                     const cqp_window_phase *gap_phases,
                                     size_t gap_phase_count, double restart_ns,
                                     cqp_module *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    auto &handle = require(module, "module");
    if (start_cycles < 0 || end_cycles <= start_cycles)
      throw InvalidValue(
          "a program window needs increasing nonnegative cycles");
    if (!std::isnan(restart_ns) &&
        (!std::isfinite(restart_ns) || restart_ns < 0))
      throw InvalidValue(
          "a program window restart must be finite and nonnegative");
    std::map<int64_t, double> phases;
    for (const auto &phase :
         inputSpan(gap_phases, gap_phase_count, "gap_phases")) {
      capi::checkFixedLayout(phase, "program window gap phase");
      if (phase.tone < 0 || !std::isfinite(phase.phase_rad) ||
          !phases.try_emplace(phase.tone, phase.phase_rad).second)
        throw InvalidValue("program window gap phases need distinct tone "
                           "indices and finite phases");
    }
    std::lock_guard guard(handle.mutex);
    auto ir = *handle.decoded.module;
    std::string error;
    auto program = pulse::programWindow(ir, start_cycles, end_cycles, phases,
                                        restart_ns, pulse::clockGHz(ir), error);
    if (!program)
      throw InvalidValue(std::move(error));
    result = derivedModule(handle, std::move(program));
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

cqp_status cqp_module_apply_loaded_line_delays(cqp_module module,
                                               int64_t readout_latency) {
  return capi::protect([&] {
    auto &handle = require(module, "module");
    std::lock_guard guard(handle.mutex);
    auto candidate =
        mlir::OwningOpRef<mlir::ModuleOp>(handle.decoded.module->clone());
    if (loader::applyLineDelays(*candidate, readout_latency)) {
      handle.clearCachedModuleState();
      handle.decoded.module = std::move(candidate);
    }
  });
}

// Keep the concrete and symbolic modules locked while the writer reads them.
class ControllerExportSource {
public:
  ControllerExportSource(cqp_module_s &handle, const cqp_export_role *role,
                         std::span<const double> drive,
                         std::span<const double> readout)
      : concreteGuard(handle.mutex, std::defer_lock) {
    if (!role) {
      concreteGuard.lock();
      return;
    }
    if (role->size < CQP_ABI_SIZE_THROUGH(cqp_export_role, symbol_count))
      throw capi::AbiError("cqp_export_role is too small");
    auto &symbolic = require(role->symbolic_module, "symbolic module");
    if (&handle == &symbolic)
      throw InvalidValue("the concrete and symbolic modules must be distinct");
    symbolicGuard = std::unique_lock(symbolic.mutex, std::defer_lock);
    std::lock(concreteGuard, symbolicGuard);
    const char *id = &require(role->program_id, "program ID");
    auto carriers = inputSpan(role->slot_carriers, "slot carriers");
    if (!*id ||
        llvm::any_of(carriers, [](int64_t carrier) { return carrier < 0; }))
      throw InvalidValue(
          "the export role requires a program ID and valid carriers");
    std::set<std::string_view> names;
    std::set<int64_t> slots;
    for (const auto &symbol :
         inputSpan(role->symbols, role->symbol_count, "symbols")) {
      capi::checkFixedLayout(symbol, "controller export symbol");
      const char *name = &require(symbol.name, "symbol name");
      const char *parameter = &require(symbol.parameter, "symbol parameter");
      if (!*name || !*parameter || symbol.position < -1 ||
          !names.emplace(name).second)
        throw InvalidValue("invalid or duplicate controller symbol");
      using RoleSymbol = controller_export::RoleSymbol;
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
      symbols.push_back(
          {name, parameter, kind, symbol.position, symbol.slot, symbol.value});
    }
    if (slots.size() != carriers.size())
      throw InvalidValue(
          "the export role requires a symbol for each carrier slot");
    provenance.emplace(controller_export::FlatRole{
        *symbolic.decoded.module, symbolic.decoded.runTime, id, carriers,
        symbols, drive, readout});
  }

  const controller_export::FlatRole *role() const {
    return provenance ? &*provenance : nullptr;
  }

private:
  std::unique_lock<std::mutex> concreteGuard;
  std::unique_lock<std::mutex> symbolicGuard;
  std::vector<controller_export::RoleSymbol> symbols;
  std::optional<controller_export::FlatRole> provenance;
};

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
    if (input.size <
        CQP_ABI_SIZE_THROUGH(cqp_export_options, refused_tone_capabilities))
      throw capi::AbiError(
          "cqp_export_options is smaller than this ABI requires");
    const auto *systemName = &require(input.quantum_system, "quantum_system");
    const auto *schedule = &require(input.schedule, "schedule");
    auto qudits = inputSpan(input.qudits, "qudits");
    auto drive = inputSpan(input.drive_frequencies_hz, "drive_frequencies_hz");
    auto readout =
        inputSpan(input.readout_frequencies_hz, "readout_frequencies_hz");
    auto depletion =
        inputSpan(input.readout_depletion_ns, "readout_depletion_ns");
    ControllerExportSource source(handle, role, drive, readout);
    const auto *provenance = source.role();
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
    auto fineDelays = ir->getAttrOfType<mlir::DictionaryAttr>(
        cudaq_pulse::kControllerFineDelaysAttr);
    bool delayedLines = static_cast<bool>(fineDelays);
    if (control && llvm::any_of(control.getLines(), [&](auto row) {
          delayedLines |= row.getDelayCycles() != 0;
          return row.getFineCycles() != 0 &&
                 (!fineDelays ||
                  llvm::any_of(row.getQudits(), [&](int64_t qudit) {
                    return !fineDelays.getAs<mlir::FloatAttr>(
                        cudaq_pulse::controllerFineDelayKey(true, qudit));
                  }));
        }))
      throw cudaq_pulse::Unsupported(
          "format /1 needs exact nanoseconds for fractional line delays");

    auto metadata =
        exportMetadata(ir, systemName, schedule,
                       input.sample ? Value(input.sample_rate_ghz) : Value(),
                       depletion, false);
    auto program = flatFromModule(ir, handle.decoded.runTime,
                                  std::move(metadata), provenance);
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
      const bool isReadout = role == "readout";
      const auto frequencies = role == "drive" ? drive : readout;
      if (qudit < 0 || static_cast<size_t>(qudit) >= frequencies.size())
        throw InvalidValue(
            "native frequency table does not cover a program line");
      if (!provenance || provenance->carriers.empty())
        line.set("native_frequency_hz",
                 Value(frequencies[static_cast<size_t>(qudit)]));
      if (delayedLines) {
        double delay = 0.0;
        if (fineDelays)
          if (auto fine = fineDelays.getAs<mlir::FloatAttr>(
                  cudaq_pulse::controllerFineDelayKey(isReadout, qudit)))
            delay = fine.getValueAsDouble();
        if (delay < 0.0 || !std::isfinite(delay))
          throw InvalidValue(
              "the exported line fine delay must be finite and nonnegative");
        line.set("fine_delay_ns", Value(delay));
      }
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
    if (input.size <
        CQP_ABI_SIZE_THROUGH(cqp_export_options, refused_tone_capabilities))
      throw capi::AbiError(
          "cqp_export_options is smaller than this ABI requires");
    auto depletion =
        inputSpan(input.readout_depletion_ns, "readout_depletion_ns");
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

cqp_status cqp_module_controller_detail(cqp_module module,
                                        int64_t controller_index,
                                        cqp_buffer *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = {};
    auto &handle = require(module, "module");
    std::lock_guard guard(handle.mutex);
    using namespace controller_export;
    auto part = detailPartFromModule(*handle.decoded.module,
                                     handle.decoded.runTime, controller_index);
    giveBuffer(canonicalJson(part), result);
  });
}

cqp_status cqp_module_classical_metadata(cqp_module module, cqp_buffer *out) {
  using namespace controller_export;
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = {};
    auto &handle = require(module, "module");
    std::lock_guard guard(handle.mutex);
    auto ir = *handle.decoded.module;
    if (auto fn = ir.lookupSymbol<mlir::func::FuncOp>("main");
        !fn || fn.getNumArguments())
      throw InvalidValue("classical metadata takes a scheduled module with "
                         "concrete arguments");
    Value metadata = Value::Object{
        {"calls", Value::Array{}},
        {"links", Value::Object{}},
        {"manifest", Value::Object{{"format", "cudaq-pulse.call-manifest/1"},
                                   {"functions", Value::Array{}}}}};
    addClassicalData(ir, metadata, {}, /*includeExposure=*/false);
    giveBuffer(canonicalJson(metadata), result);
  });
}

static cqp_status exportControllerV2(cqp_module module,
                                     const cqp_export_options *options,
                                     const cqp_export_role *role,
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
    if (input.size <
        CQP_ABI_SIZE_THROUGH(cqp_export_options, refused_tone_capabilities))
      throw capi::AbiError(
          "cqp_export_options is smaller than this ABI requires");
    const auto *systemName = &require(input.quantum_system, "quantum_system");
    const auto *schedule = &require(input.schedule, "schedule");
    auto qudits = inputSpan(input.qudits, "qudits");
    auto drive = inputSpan(input.drive_frequencies_hz, "drive_frequencies_hz");
    auto readout =
        inputSpan(input.readout_frequencies_hz, "readout_frequencies_hz");
    auto depletion =
        inputSpan(input.readout_depletion_ns, "readout_depletion_ns");
    ControllerExportSource source(handle, role, drive, readout);
    const auto *provenance = source.role();
    auto ir = *handle.decoded.module;
    if (auto fn = ir.lookupSymbol<mlir::func::FuncOp>("main");
        !fn || fn.getNumArguments())
      throw InvalidValue(
          "format /2 takes a scheduled module with concrete arguments");
    if (pulse::holdsCouplingLine(ir)) [[unlikely]]
      throw cudaq_pulse::Unsupported(
          "this program holds a coupling line, which is not exported");
    if (auto control = pulse::controlSystemOf(ir)) {
      if (ir->hasAttr(cudaq_pulse::kControllerFineDelaysAttr) ||
          control.getControllers().size() > 1 ||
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
    auto program =
        fromModule(ir, handle.decoded.runTime, std::move(metadata), rate,
                   input.refused_tone_capabilities, provenance);
    const bool writeFrequencies = !provenance || provenance->carriers.empty();
    std::vector<int64_t> used;
    for (auto &line : std::get<Value::Array>(program.find("lines")->data)) {
      const auto &ids = std::get<Value::Array>(line.find("qudits")->data);
      const auto &role = std::get<std::string>(line.find("role")->data);
      const auto frequencies = role == "drive" ? drive : readout;
      Value::Array hz;
      for (const auto &id : ids) {
        const auto qudit = std::get<int64_t>(id.data);
        if (writeFrequencies) {
          if (qudit < 0 || static_cast<size_t>(qudit) >= frequencies.size())
            throw InvalidValue(
                "native frequency table does not cover a program line");
          hz.emplace_back(frequencies[static_cast<size_t>(qudit)]);
        }
        used.push_back(qudit);
      }
      if (writeFrequencies)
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

cqp_status cqp_export_controller_v2(cqp_module module,
                                    const cqp_export_options *options,
                                    cqp_buffer *out, cqp_buffer *line_places) {
  return exportControllerV2(module, options, nullptr, out, line_places);
}

cqp_status cqp_export_controller_v2_with_role(cqp_module module,
                                              const cqp_export_options *options,
                                              const cqp_export_role *role,
                                              cqp_buffer *out,
                                              cqp_buffer *line_places) {
  if (!role)
    return capi::protect([&] {
      require(out, "out") = {};
      if (line_places)
        *line_places = {};
      require(role, "role");
    });
  return exportControllerV2(module, options, role, out, line_places);
}

cqp_status cqp_sample_waveform(const cqp_waveform_input_node *nodes,
                               size_t node_count, int64_t duration,
                               int64_t rate_num, int64_t rate_den,
                               cqp_buffer *out) {
  return cqp_sample_waveform_at(nodes, node_count, duration, rate_num, rate_den,
                                0.0, out);
}

cqp_status cqp_sample_waveform_at(const cqp_waveform_input_node *nodes,
                                  size_t node_count, int64_t duration,
                                  int64_t rate_num, int64_t rate_den, double at,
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
    auto array = [](std::span<const double> data) {
      Value::Array values;
      for (double value : data)
        values.emplace_back(value);
      return values;
    };
    for (const auto &node : source) {
      capi::checkFixedLayout(node, "waveform node");
      Value item = Value::Object{{"shape", &require(node.shape, "shape")}};
      if (node.name)
        item.set("name", Value(node.name));
      if (node.parameter_count) {
        Value::Object parameters;
        for (const auto &parameter :
             inputSpan(node.parameters, node.parameter_count, "parameters")) {
          capi::checkFixedLayout(parameter, "waveform parameter");
          parameters.emplace_back(&require(parameter.name, "parameter name"),
                                  Value(parameter.value));
        }
        item.set("params", std::move(parameters));
      }
      if (auto values = inputSpan(node.values, "values"); !values.empty())
        item.set("values", array(values));
      if (auto samples = inputSpan(node.samples, "samples"); !samples.empty())
        item.set("samples", array(samples));
      const auto childIndices = inputSpan(node.children, "children");
      if (!childIndices.empty()) {
        Value::Array children;
        for (int64_t child : childIndices) {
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
        sampleWaveform(trees.back(), duration, {rate_num, rate_den}, at);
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
    llvm::SmallVector<const cqp_idle_fill *> ordered;
    for (const auto &fill : inputSpan(fills, fill_count, "idle fills")) {
      if (fill.size != sizeof(fill))
        throw capi::AbiError("unsupported idle fill input layout");
      ordered.push_back(&fill);
    }
    std::lock_guard guard(handle.mutex);
    auto context = handle.context;
    if (!pulse::holdsCouplingLines(*context) &&
        llvm::any_of(ordered, [](const cqp_idle_fill *fill) {
          return fill->bytecode && writtenWithCouplingLines(
                                       {fill->bytecode, fill->bytecode_size});
        })) {
      context = context->getLoadedDialect<simulation::SimulationDialect>()
                    ? SimulationContextPool::acquire(0)
                    : SharedContextPool::acquireCoupled();
    }
    auto candidate =
        context == handle.context
            ? mlir::OwningOpRef<mlir::ModuleOp>(handle.decoded.module->clone())
            : loader::read(context.get(),
                           writeModuleBytecode(*handle.decoded.module,
                                               kBytecodeProducer),
                           false);
    auto main = idleMain(*candidate);
    bool authoredBranches = false;
    mlir::scf::ForOp retained;
    main.walk([&](mlir::Operation *op) {
      if (mlir::isa<mlir::scf::IfOp>(op))
        authoredBranches = true;
      else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op);
               loop && !retained && op->getBlock() == &main.getBody().front())
        retained = loop;
      else if (op != main.getOperation() &&
               (op->getNumRegions() || mlir::isa<pulse::CallOp>(op)))
        throw Unsupported(
            "idle fills need fixed operations without retained calls or loops");
    });
    if (retained && authoredBranches)
      throw Unsupported(
          "a retained idle fill needs a schedule without branches");
    // Place from the end first so a reset never has to trace linear values
    // across a conditional introduced by an earlier fill.
    std::stable_sort(ordered.begin(), ordered.end(),
                     [](const auto *a, const auto *b) {
                       return a->start_cycles > b->start_cycles;
                     });
    bool reads = false, sends = false, pumps = false;
    for (const auto *fill : ordered) {
      if (retained)
        placeRetainedIdleDrive(*candidate, retained, *fill);
      else
        reads |= placeIdleFill(*candidate, main, *fill, authoredBranches, sends,
                               pumps);
    }
    if (pumps)
      followCouplingTones(*candidate);
    if (reads)
      numberIdleReadouts(main);
    mlir::PassManager verify(context.get());
    verify.addPass(pulse::createPulseVerifyPass());
    if (sends)
      verify.addPass(
          pulse::createPulseClassicalCheckPass(/*readoutLatency=*/0));
    runPipelineVerifyingOnce(verify, *candidate,
                             "idle fill verification failed", false);
    if (sends) {
      auto before = readClassicalCalls(*handle.decoded.module).calls;
      auto after = readClassicalCalls(*candidate).calls;
      llvm::sort(before);
      llvm::sort(after);
      if (!std::includes(after.begin(), after.end(), before.begin(),
                         before.end()))
        throw InvalidValue(
            "an idle fill changed an authored classical request");
    }
    result = derivedModule(handle, std::move(candidate), std::move(context));
    result->decoded.runTime |= sends;
  });
}

cqp_status cqp_module_splice_idle_drives(cqp_module module,
                                         const cqp_idle_source_drive *drives,
                                         size_t count, cqp_module *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    auto &handle = require(module, "module");
    const auto inputs = inputSpan(drives, count, "source idle drives");
    for (const auto &drive : inputs) {
      capi::checkFixedLayout(drive, "source idle drive");
      if (!drive.bytecode || !drive.bytecode_size || drive.qudit < 0 ||
          drive.site < -1 || drive.after > 1 ||
          (drive.site == -1 && (drive.occurrence || drive.after)))
        throw InvalidValue("invalid source idle drive");
    }
    std::lock_guard guard(handle.mutex);
    auto candidate =
        mlir::OwningOpRef<mlir::ModuleOp>(handle.decoded.module->clone());
    llvm::SmallVector<mlir::OwningOpRef<mlir::ModuleOp>> donors;
    llvm::SmallVector<IdleSourceDrive> tiles;
    for (const auto &input : inputs) {
      auto &donor = donors.emplace_back(loader::read(
          handle.context.get(), {input.bytecode, input.bytecode_size}, true));
      tiles.push_back(
          {{input.site, input.occurrence, input.after != 0},
           input.qudit,
           idleSourceDonor(*donor, pulse::clockGHz(*candidate), input.qudit),
           input.wait_before_cycles,
           input.wait_after_cycles,
           input.marker});
    }
    spliceIdleDrives(*candidate, tiles);
    mlir::PassManager verify(handle.context.get());
    verify.addPass(pulse::createPulseVerifyPass());
    runPipelineVerifyingOnce(verify, *candidate,
                             "source idle drive verification failed", false);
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
    auto bound = std::unique_ptr<cqp_module_s>(
        derivedModule(handle, bindModuleValues(*handle.decoded.module,
                                               {span.data(), span.size()})));
    // Check eligibility only when the scheduled source is bound again.
    if (handle.amplitudeBinding == AmplitudeBinding::Scheduled) {
      handle.amplitudeBinding = AmplitudeBinding::FirstBound;
    } else if (handle.amplitudeBinding == AmplitudeBinding::FirstBound) {
      if (canShareAmplitudeVerification(*handle.decoded.module)) {
        handle.ensureCache().amplitudeVerification =
            std::make_shared<std::atomic<bool>>(false);
        handle.amplitudeBinding = AmplitudeBinding::Source;
      } else {
        handle.amplitudeBinding = AmplitudeBinding::Ineligible;
      }
    }
    if (handle.amplitudeBinding == AmplitudeBinding::Source &&
        llvm::all_of(span, [](double value) { return std::isfinite(value); })) {
      bound->ensureCache().amplitudeVerification =
          handle.cache->amplitudeVerification;
      bound->amplitudeBinding = AmplitudeBinding::Bound;
    }
    result = bound.release();
  });
}

cqp_status cqp_module_bind_waveforms(cqp_module module, cqp_span_f64 values,
                                     const cqp_span_f64 *waveforms,
                                     size_t waveform_count, cqp_module *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    auto &handle = require(module, "module");
    const auto numbers = inputSpan(values, "values");
    const auto rows = inputSpan(waveforms, waveform_count, "waveforms");
    std::lock_guard guard(handle.mutex);
    auto source = *handle.decoded.module;
    auto main = mainFunction(source);
    if (!main || main.isExternal() ||
        main.getNumArguments() != numbers.size() ||
        rows.size() != numbers.size())
      throw InvalidValue(
          "binding requires one value and waveform span per argument");
    std::map<int64_t, std::vector<double>> samples;
    for (size_t index = 0; index < rows.size(); ++index) {
      const auto row = inputSpan(rows[index], "waveform samples");
      const auto type = main.getArgumentTypes()[index];
      if (mlir::isa<pulse::WaveformType>(type)) {
        if (row.empty() || !llvm::all_of(row, [](double value) {
              return std::isfinite(value);
            }))
          throw InvalidValue(
              "a waveform argument requires nonempty finite samples");
        samples.try_emplace(index, row.begin(), row.end());
      } else if (!type.isF64() || !row.empty() ||
                 !std::isfinite(numbers[index])) {
        throw InvalidValue("a scalar argument requires a finite number and no "
                           "waveform samples");
      }
    }
    result = derivedModule(
        handle,
        bindModuleValues(source, {numbers.data(), numbers.size()}, samples));
  });
}

cqp_status cqp_module_bind_and_schedule(cqp_module module, cqp_span_f64 values,
                                        const cqp_schedule_options *options,
                                        cqp_module *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    auto &source = require(module, "module");
    auto span = inputSpan(values, "values");
    auto bound = [&] {
      std::lock_guard guard(source.mutex);
      if (source.readBytes || source.decoded.kernelCalls)
        throw InvalidValue("bind and schedule requires a packed entry");
      return std::unique_ptr<cqp_module_s>(
          derivedModule(source, bindModuleValues(*source.decoded.module,
                                                 {span.data(), span.size()})));
    }();
    scheduleModule(bound.get(), options, nullptr, false, true);
    result = bound.release();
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
    const auto numbers = inputSpan(values, "classical answers");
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
    const auto real = inputSpan(floats, "floating values");
    const auto integer = inputSpan(integers, "integer values");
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
  if (input.size <
      CQP_ABI_SIZE_THROUGH(cqp_qudit_placement, readout_frequencies_hz))
    throw capi::AbiError(
        "cqp_qudit_placement is smaller than the ABI requires");
  const auto carriers = inputSpan(input.carriers, "carriers");
  const auto drive = inputSpan(input.drive_frequencies_hz, "drive frequencies");
  const auto readout =
      inputSpan(input.readout_frequencies_hz, "readout frequencies");
  return {{carriers.data(), carriers.size()},
          {drive.data(), drive.size()},
          {readout.data(), readout.size()}};
}

static void placeModuleQudits(mlir::ModuleOp module,
                              const RuntimeQuditPlacement &slots) {
  bindRuntimeQudits(module, slots);
  auto main = module.lookupSymbol<mlir::func::FuncOp>("main");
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
    placeModuleQudits(*placed, slots);
    result = derivedModule(handle, std::move(placed));
  });
}

cqp_status cqp_module_place_qudits_owned(cqp_module *module,
                                         const cqp_qudit_placement *placement) {
  return capi::protect([&] {
    auto &result = require(module, "module");
    auto owned = std::unique_ptr<cqp_module_s>(std::exchange(result, nullptr));
    auto &handle = require(owned.get(), "owned module");
    auto slots = quditPlacement(placement);
    std::lock_guard guard(handle.mutex);
    handle.clearCachedModuleState();
    placeModuleQudits(*handle.decoded.module, slots);
    result = owned.release();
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
    const auto real = inputSpan(floats, "floating values");
    const auto integer = inputSpan(integers, "integer values");
    const auto slots = quditPlacement(placement);
    std::lock_guard guard(handle.mutex);
    result = derivedModule(
        handle, specializeModuleArguments(*handle.decoded.module,
                                          {real.data(), real.size()},
                                          {integer.data(), integer.size()},
                                          !handle.decoded.kernelCalls, &slots));
  });
}

static size_t realAmplitudeUseCount(mlir::Value value) {
  size_t uses = 0;
  for (mlir::OpOperand &use : value.getUses()) {
    auto square = mlir::dyn_cast<pulse::SquarePulseOp>(use.getOwner());
    auto gaussian = mlir::dyn_cast<pulse::GaussianPulseOp>(use.getOwner());
    if (!(square && &square.getAmpRealMutable() == &use) &&
        !(gaussian && &gaussian.getAmplitudeMutable() == &use))
      return 0;
    for (mlir::OpOperand &operand : use.getOwner()->getResult(0).getUses()) {
      auto drive = mlir::dyn_cast<pulse::DriveOp>(operand.getOwner());
      auto readout = mlir::dyn_cast<pulse::ReadoutOp>(operand.getOwner());
      if (!(drive && &drive.getPulseMutable() == &operand) &&
          !(readout && &readout.getPulseMutable() == &operand))
        return 0;
      ++uses;
    }
  }
  return uses;
}

cqp_status cqp_module_amplitude_argument(cqp_module module, int64_t *out_index,
                                         size_t *out_uses) {
  return capi::protect([&] {
    auto &index = require(out_index, "out_index");
    auto &uses = require(out_uses, "out_uses");
    index = -1;
    uses = 0;
    auto &handle = require(module, "module");
    std::lock_guard guard(handle.mutex);
    auto ir = *handle.decoded.module;
    auto main = mainFunction(ir);
    if (!main || !main.getBody().hasOneBlock() ||
        !llvm::hasSingleElement(ir.getBody()->getOperations()) ||
        pulse::saysCouplingLines(ir))
      return;
    if (llvm::any_of(main.getBody().front(), [](mlir::Operation &op) {
          return op.getNumRegions() || mlir::isa<pulse::CallOp>(&op);
        }))
      return;
    for (mlir::BlockArgument argument : main.getArguments()) {
      if (!argument.getType().isF64())
        continue;
      size_t count = realAmplitudeUseCount(argument);
      if (!count)
        continue;
      if (index >= 0) {
        index = -1;
        uses = 0;
        return;
      }
      index = argument.getArgNumber();
      uses = count;
    }
  });
}

cqp_status cqp_module_rebind_amplitude(cqp_module module, double previous,
                                       double replacement, size_t expected_uses,
                                       cqp_module *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = nullptr;
    auto &handle = require(module, "module");
    if (!expected_uses || !std::isfinite(previous) ||
        !std::isfinite(replacement) || previous == 0.0 || replacement == 0.0)
      return;
    std::lock_guard guard(handle.mutex);
    auto ir = *handle.decoded.module;
    auto main = mainFunction(ir);
    if (!handle.scheduledIrVerified || !main || !main.getBody().hasOneBlock() ||
        main.getNumArguments() ||
        !llvm::hasSingleElement(ir.getBody()->getOperations()) ||
        pulse::saysCouplingLines(ir))
      return;

    const llvm::APFloat oldValue(previous);
    const llvm::APFloat newValue(replacement);
    mlir::arith::ConstantOp amplitude;
    bool hasSuccessors = false;
    for (mlir::Operation &op : main.getBody().front()) {
      if (op.getNumRegions() || mlir::isa<pulse::CallOp>(&op))
        return;
      hasSuccessors |= op.getNumSuccessors() != 0;
      auto constant = mlir::dyn_cast<mlir::arith::ConstantOp>(&op);
      if (!constant || !constant.getType().isF64())
        continue;
      const auto &value =
          mlir::cast<mlir::FloatAttr>(constant.getValue()).getValue();
      if (value.bitwiseIsEqual(oldValue)) {
        // This also detects an old amplitude that canonicalization merged
        // with another source value of the same bits.
        if (amplitude ||
            realAmplitudeUseCount(constant.getResult()) != expected_uses)
          return;
        amplitude = constant;
      } else if (value.bitwiseIsEqual(newValue)) {
        // A complete specialization can merge the two constants.
        return;
      }
    }
    if (!amplitude)
      return;
    mlir::IRMapping mapping;
    auto copy = [&] {
      auto genericClone = [&] {
        return mlir::OwningOpRef<mlir::ModuleOp>(
            mlir::cast<mlir::ModuleOp>(ir->clone(mapping)));
      };
      if (hasSuccessors || !ir.getBody()->args_empty() ||
          !main.getBody().front().args_empty())
        return genericClone();

      // The verified entry is one flat SSA block with no arguments. Each
      // operand is available as its operation is cloned in block order.
      mlir::IRMapping flatMapping;
      auto cloned = mlir::OwningOpRef<mlir::ModuleOp>(
          mlir::cast<mlir::ModuleOp>(ir->cloneWithoutRegions(flatMapping)));
      auto *body = new mlir::Block;
      (*cloned)->getRegion(0).push_back(body);
      auto function = mlir::cast<mlir::func::FuncOp>(
          main->cloneWithoutRegions(flatMapping));
      body->push_back(function.getOperation());
      auto *entry = new mlir::Block;
      function.getBody().push_back(entry);
      for (mlir::Operation &op : main.getBody().front()) {
        if (llvm::any_of(op.getOperands(), [&](mlir::Value operand) {
              return !flatMapping.contains(operand);
            }))
          return genericClone();
        entry->push_back(op.clone(flatMapping));
      }
      mapping = std::move(flatMapping);
      return cloned;
    }();
    auto constant = mlir::cast<mlir::arith::ConstantOp>(
        mapping.lookup(amplitude.getOperation()));
    constant.setValueAttr(mlir::FloatAttr::get(constant.getType(), newValue));
    result = derivedModule(handle, std::move(copy));
    result->scheduledIrVerified = true;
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
    if (input.size <
        CQP_ABI_SIZE_THROUGH(cqp_kernel_definition_options, schedule))
      throw capi::AbiError("cqp_kernel_definition_options is too small");
    const auto &schedule = require(input.schedule, "schedule");
    if (schedule.size <
        CQP_ABI_SIZE_THROUGH(cqp_schedule_options, switch_penalty))
      throw capi::AbiError("cqp_schedule_options is too small");
    const auto *name = &require(input.name, "definition name");
    require(schedule.policy, "schedule policy");

    std::map<std::string, int64_t> defaults;
    for (const auto &row :
         inputSpan(input.length_defaults, input.length_default_count,
                   "length defaults")) {
      capi::checkFixedLayout(row, "calibration length default");
      if (row.cycles <= 0)
        throw std::invalid_argument("a calibration default must be positive");
      const auto *argument = &require(row.name, "length argument name");
      if (!defaults.emplace(argument, row.cycles).second)
        throw std::invalid_argument("a calibration default was given twice");
    }
    std::vector<int64_t> returned;
    for (int64_t readout :
         inputSpan(input.returned_readouts, "returned readouts"))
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
    auto scheduleKernel = [&](mlir::ModuleOp candidate) {
      auto *context = source.context.get();
      auto passes = ContextStore::take(context, settings);
      if (!passes) {
        passes = std::make_unique<mlir::PassManager>(context);
        addSchedulePasses(*passes, settings);
      }
      runPipelineVerifyingOnce(*passes, candidate,
                               "calibration scheduling failed", true);
      ContextStore::keep(context, settings, std::move(passes));
    };
    scheduleKernel(*timed);
    // Imported modules and extended contexts keep the parser's acceptance
    // checks. For packed kernels without length arguments, the schedule
    // already owns the copy that becomes the definition.
    if (!source.readBytes && !pulse::holdsCouplingLines(*source.context) &&
        !source.context->getLoadedDialect<simulation::SimulationDialect>()) {
      try {
        if (lengths.empty()) {
          giveBuffer(definitions::ofKernel(*timed, {}, name, returned, lengths,
                                           defaults),
                     result);
        } else {
          auto definition =
              mlir::OwningOpRef<mlir::ModuleOp>(source.decoded.module->clone());
          auto at = mlir::OwningOpRef<mlir::ModuleOp>(timed->clone());
          giveBuffer(definitions::ofKernel(*definition, *at, name, returned,
                                           lengths, defaults),
                     result);
        }
        return;
      } catch (const std::invalid_argument &) {
        // Rebuild the original schedule when the conversion consumed its copy.
        if (lengths.empty()) {
          timed =
              mlir::OwningOpRef<mlir::ModuleOp>(source.decoded.module->clone());
          scheduleKernel(*timed);
        }
      }
    }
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
