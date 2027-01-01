// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ControllerExportClassical.h"
#include "CheckedArithmetic.h"
#include "Errors.h"
#include "EventTiming.h"
#include "EventWalk.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"

#include <algorithm>
#include <map>
#include <set>

// clang-format off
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

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/ClassicalTiming.h"
// clang-format on

namespace cudaq_pulse::controller_export {
namespace {
Value optional(std::optional<int64_t> value) {
  return value ? Value(*value) : Value{};
}

Value optional(llvm::StringRef value) {
  return value.empty() ? Value{} : Value(value.str());
}

Value floating(std::optional<llvm::APFloat> value) {
  return value ? Value(value->convertToDouble()) : Value{};
}

int64_t wireType(classical::Kind kind) {
  using classical::Kind;
  switch (kind) {
  case Kind::U8:
    return wire::kUInt8;
  case Kind::I32:
    return wire::kInt32;
  case Kind::I64:
    return wire::kInt64;
  case Kind::F32:
    return wire::kFloat32;
  case Kind::F64:
    return wire::kFloat64;
  case Kind::Bits:
    return wire::kBitPacked;
  case Kind::Levels:
  case Kind::ArrayU8:
    return wire::kArrayUInt8;
  case Kind::ArrayI32:
    return wire::kArrayInt32;
  case Kind::IQ:
  case Kind::ArrayF32:
    return wire::kArrayFloat32;
  case Kind::ArrayF64:
    return wire::kArrayFloat64;
  }
  throw InvalidValue("unknown classical descriptor type");
}

struct Schema {
  Value::Array descriptors;
  Value::Array fields;

  explicit Schema(mlir::ArrayAttr attrs) {
    for (auto attr : attrs.getAsRange<mlir::StringAttr>()) {
      const auto text = attr.getValue();
      auto desc = classical::parseDescriptor(text);
      if (!desc)
        throw InvalidValue("invalid classical descriptor in scheduled module");
      descriptors.emplace_back(text.str());
      const int64_t count =
          desc->count * (desc->kind == classical::Kind::IQ ? 2 : 1);
      fields.emplace_back(
          Value::Object{{"type_id", Value(wireType(desc->kind))},
                        {"size_bytes", Value(desc->wireBytes())},
                        {"num_elements", Value(count)}});
    }
  }
};

int64_t depletionCycles(int64_t qudit, double clock,
                        std::span<const double> depletion) {
  return qudit >= 0 && static_cast<size_t>(qudit) < depletion.size()
             ? classical::ceilCycles(depletion[qudit], clock)
             : 0;
}

/// Previous line completion and readout depletion at the start of each use.
class Exposure {
public:
  Exposure(mlir::ModuleOp module, std::span<const double> depletion) {
    const double clock = classical::moduleClockGHz(module);
    for (const auto &[kind, line, qudit, start, duration] :
         readFlatEvents(module)) {
      const bool readout = kind == "readout" || kind == "probe";
      if (!start || !duration ||
          (!readout && kind != "drive" && !(kind == "wait" && *duration)))
        continue;
      const int64_t end = *start + *duration;
      endings[line].push_back(end);
      starting[*start].push_back(line);
      if (readout) {
        auto hold = depletionCycles(qudit, clock, depletion);
        readouts.emplace_back(end, checkedAdd(end, hold).value_or(INT64_MAX));
      }
    }
    for (auto &[line, ends] : endings)
      std::sort(ends.begin(), ends.end());
    std::sort(readouts.begin(), readouts.end());
  }

  std::optional<int64_t> at(int64_t submit, int64_t start) const {
    auto lines = starting.find(start);
    if (lines == starting.end())
      return std::nullopt;
    int64_t free = submit;
    for (int64_t line : lines->second) {
      const auto &ends = endings.at(line);
      auto end = std::upper_bound(ends.begin(), ends.end(), start);
      if (end != ends.begin())
        free = std::max(free, *std::prev(end));
    }
    auto readout = std::upper_bound(readouts.begin(), readouts.end(),
                                    std::pair{submit, INT64_MAX});
    if (readout != readouts.begin())
      free = std::max(free, std::prev(readout)->second);
    return free > start ? 0 : start - free;
  }

private:
  std::map<int64_t, std::vector<int64_t>> endings, starting;
  std::vector<std::pair<int64_t, int64_t>> readouts;
};

/// Exposure for an event table whose loops remain rolled.
class LoopExposure {
  using Wide = __int128;

  struct Period {
    int64_t trips;
    Wide shift;
  };

  struct Operation {
    int64_t line, duration, hold;
    bool readout;
    Wide first;
    std::vector<Period> periods;
    std::vector<Wide> remaining;

    // Find the greatest start at or before the query. Entire runs before the
    // query contribute their last start, without visiting their iterations.
    std::optional<Wide> latest(size_t level, Wide start, Wide limit) const {
      if (start > limit)
        return std::nullopt;
      if (start + remaining[level] <= limit)
        return start + remaining[level];
      const auto &[trips, shift] = periods[level];
      std::optional<Wide> best;
      for (Wide round = std::min<Wide>(trips - 1, (limit - start) / shift);
           round >= 0; --round) {
        const Wide next = start + round * shift;
        if (best && next + remaining[level + 1] <= *best)
          break;
        const auto value = latest(level + 1, next, limit);
        if (value && *value == limit)
          return value;
        if (value && (!best || *value > *best))
          best = value;
      }
      return best;
    }
  };

public:
  LoopExposure(EventTable events, double clock,
               std::span<const double> depletion) {
    struct Loop {
      size_t end;
      int64_t trips;
    };
    std::vector<Loop> loops;
    for (size_t index = 0; index < events.rootEnd; ++index) {
      while (!loops.empty() && loops.back().end == index)
        loops.pop_back();
      if (events.nodes[index] == EventNode::Loop) {
        if (events.trips[index] <= 0)
          index = events.subtreeEnd[index] - 1;
        else
          loops.push_back({events.subtreeEnd[index], events.trips[index]});
        continue;
      }
      if (events.nodes[index] != EventNode::Timed)
        continue;
      const auto start = events.starts[index],
                 duration = events.durations[index];
      const auto &name = events.strings[events.names[index]];
      const bool readout = name == "readout" || name == "probe";
      if (!start || !duration ||
          (!readout && name != "drive" && !(name == "wait" && *duration)))
        continue;
      const auto begin = events.shiftOffsets[index];
      if (events.shiftOffsets[index + 1] - begin != loops.size()) {
        complete = false;
        return;
      }
      const auto qudit = events.qudits[index].value_or(-1);
      Operation op{events.lines[index],
                   *duration,
                   readout ? depletionCycles(qudit, clock, depletion) : 0,
                   readout,
                   *start,
                   {},
                   {}};
      for (size_t level = 0; level < loops.size(); ++level) {
        const auto shift = events.shifts[begin + level];
        if (!shift) {
          complete = false;
          return;
        }
        const auto trips = loops[level].trips;
        if (*shift && trips > 1) {
          const Wide step = *shift;
          if (step < 0)
            op.first += step * (trips - 1);
          op.periods.push_back({trips, step < 0 ? -step : step});
        }
      }
      op.remaining.resize(op.periods.size() + 1);
      for (size_t level = op.periods.size(); level > 0; --level) {
        const auto &[trips, shift] = op.periods[level - 1];
        op.remaining[level - 1] = op.remaining[level] + shift * (trips - 1);
      }
      operations.push_back(std::move(op));
    }
  }

  bool hasShifts() const { return complete; }

  std::optional<int64_t> at(int64_t submit, int64_t use) const {
    std::set<int64_t> starting;
    std::map<int64_t, Wide> endings;
    std::optional<std::pair<Wide, Wide>> readout;
    for (const auto &op : operations) {
      if (op.latest(0, op.first, use) == use)
        starting.insert(op.line);
      if (auto start = op.latest(0, op.first, Wide(use) - op.duration)) {
        const Wide end = *start + op.duration;
        auto [at, inserted] = endings.try_emplace(op.line, end);
        if (!inserted)
          at->second = std::max(at->second, end);
      }
      if (op.readout) {
        if (auto start = op.latest(0, op.first, Wide(submit) - op.duration)) {
          const Wide end = *start + op.duration;
          const std::pair candidate{end, end + op.hold};
          if (!readout || candidate > *readout)
            readout = candidate;
        }
      }
    }
    if (starting.empty())
      return std::nullopt;
    Wide free = std::max<int64_t>(0, submit);
    for (auto line : starting)
      if (auto end = endings.find(line); end != endings.end())
        free = std::max(free, end->second);
    if (readout)
      free = std::max(free, readout->second);
    return free >= use ? 0 : static_cast<int64_t>(use - free);
  }

private:
  bool complete = true;
  std::vector<Operation> operations;
};

template <bool Compact = false, typename Visitor>
void visitCalls(mlir::ModuleOp module, std::span<const double> depletion,
                bool includeExposure, Visitor visit) {
  auto found = readClassicalCalls(module);
  std::optional<Exposure> exposure;
  std::optional<LoopExposure> compact;
  if (includeExposure && found.hasFirstUse) {
    if constexpr (Compact) {
      EventWalkOptions options;
      options.limit = std::max<int64_t>(
          10'000,
          checkedMul(static_cast<int64_t>(found.calls.size()), int64_t{1000})
              .value_or(INT64_MAX));
      if (eventLayout(module, options) == EventLayout::Loops) {
        compact.emplace(buildEventTable(module, EventLayout::Loops, options),
                        classical::moduleClockGHz(module), depletion);
        if (!compact->hasShifts())
          compact.reset();
      }
    }
    if (!compact)
      exposure.emplace(module, depletion);
  }
  for (auto &call : found.calls) {
    const auto use = std::get<7>(call);
    std::optional<int64_t> exposed;
    if (use) {
      const auto submit = std::get<3>(call);
      if constexpr (Compact)
        if (compact)
          exposed = compact->at(submit, *use);
      if (exposure)
        exposed = exposure->at(submit, *use);
    }
    visit(call, exposed);
  }
}
} // namespace

std::vector<ReportedClassicalCall>
readClassicalReport(mlir::ModuleOp module, std::span<const double> depletion) {
  std::vector<ReportedClassicalCall> report;
  mlir::SymbolTable symbols(module);
  visitCalls<true>(
      module, depletion, true,
      [&](ClassicalCall &call, std::optional<int64_t> exposed) {
        const auto &name = std::get<0>(call);
        auto declaration = symbols.lookup<classical::CallableOp>(name);
        if (!declaration)
          throw InvalidValue("classical call has no declaration");
        auto link = classical::linkModel(module, std::get<1>(call));
        report.push_back({std::move(call),
                          static_cast<uint32_t>(declaration.getDispatchKey()),
                          llvm::StringRef(link.name).str(), exposed});
      });
  return report;
}

void addClassicalData(mlir::ModuleOp module, Value &program,
                      std::span<const double> depletion, bool includeExposure) {
  if (!classical::declaresClassicalCalls(module))
    return;

  Value::Array functions;
  Value links = Value::Object{};
  for (auto callable : module.getOps<classical::CallableOp>()) {
    auto link = classical::linkModel(module, callable.getDevice());
    auto label = optional(link.name);
    auto id = std::to_string(callable.getDevice());
    Value row = Value::Object{{"fixed_ns", Value(link.fixedNs)},
                              {"bytes_per_ns", Value(link.bytesPerNs)},
                              {"feedback_ns", Value(link.feedbackNs)},
                              {"slots", Value(link.slots)},
                              {"slot_bytes", Value(link.slotBytes)},
                              {"name", label}};
    if (link.perController)
      row.set("per_controller", Value(true));
    links.set(std::move(id), std::move(row));

    auto args = Schema(callable.getArgs());
    auto results = Schema(callable.getResults());
    auto time = Value::Object{
        {"min", Value(callable.getLatencyMinNs().convertToDouble())},
        {"nominal", Value(callable.getLatencyNominalNs().convertToDouble())},
        {"max", Value(callable.getLatencyMaxNs().convertToDouble())},
    };
    functions.emplace_back(Value::Object{
        {"name", Value(callable.getSymName().str())},
        {"dispatch_key",
         Value(static_cast<int64_t>(callable.getDispatchKey()))},
        {"random", Value{}},
        {"link", Value(static_cast<int64_t>(callable.getDevice()))},
        {"link_name", std::move(label)},
        {"schema", Value::Object{{"args", std::move(args.fields)},
                                 {"results", std::move(results.fields)}}},
        {"argument_types", std::move(args.descriptors)},
        {"result_types", std::move(results.descriptors)},
        {"latency_ns", std::move(time)},
        {"latency_mode", Value(callable.getMode().str())},
        {"timeout_ns", floating(callable.getTimeoutNs())},
        {"deadline_ns", floating(callable.getDeadlineNs())},
        {"submit", Value(callable.getSubmit().str())},
        {"request_bytes", Value(classical::requestBytes(callable))},
        {"answer_bytes", Value(classical::answerBytes(callable))},
        {"slot_bytes", Value(link.slotBytes)},
        {"slots", Value(link.slots)},
    });
  }

  Value::Array calls;
  visitCalls(
      module, depletion, includeExposure,
      [&](const ClassicalCall &call, std::optional<int64_t> exposed) {
        const auto &[name, link, iteration, start, duration, due, taken, use,
                     deadline, segment, owner] = call;
        Value::Array at;
        for (auto round : iteration)
          at.emplace_back(round);
        Value row = Value::Object{
            {"function", Value(name)},
            {"link", Value(link)},
            {"iteration", std::move(at)},
            {"submit_cycles", Value(start)},
            {"submit_duration_cycles", Value(duration)},
            {"due_cycles", Value(due)},
            {"taken_cycles", optional(taken)},
            {"first_use_cycles", optional(use)},
            {"deadline_cycles", optional(deadline)},
            {"segment", Value(segment)},
            {"link_name", optional(classical::linkModel(module, link).name)},
            {"exposed_cycles", optional(exposed)},
        };
        if (owner)
          row.set("controller", Value(*owner));
        calls.push_back(std::move(row));
      });
  program.set("calls", std::move(calls));
  program.set("links", std::move(links));
  program.set("manifest",
              Value::Object{{"format", "cudaq-pulse.call-manifest/1"},
                            {"functions", std::move(functions)}});
}

} // namespace cudaq_pulse::controller_export
