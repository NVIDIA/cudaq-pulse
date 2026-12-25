// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0

#include "ControllerExportClassical.h"
#include "CheckedArithmetic.h"
#include "Errors.h"
#include "EventTiming.h"
#include "EventWalk.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"

#include <algorithm>
#include <map>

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
        auto hold = qudit >= 0 && static_cast<size_t>(qudit) < depletion.size()
                        ? classical::ceilCycles(depletion[qudit], clock)
                        : 0;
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
} // namespace

void addClassicalData(mlir::ModuleOp module, Value &program,
                      std::span<const double> depletion) {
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

  auto found = readClassicalCalls(module);
  std::optional<Exposure> exposure;
  if (found.hasFirstUse)
    exposure.emplace(module, depletion);
  Value::Array calls;
  for (const auto &[name, link, iteration, start, duration, due, taken, use,
                    deadline, segment, owner] : found.calls) {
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
        {"exposed_cycles", use ? optional(exposure->at(start, *use)) : Value{}},
    };
    if (owner)
      row.set("controller", Value(*owner));
    calls.push_back(std::move(row));
  }
  program.set("calls", std::move(calls));
  program.set("links", std::move(links));
  program.set("manifest",
              Value::Object{{"format", "cudaq-pulse.call-manifest/1"},
                            {"functions", std::move(functions)}});
}

} // namespace cudaq_pulse::controller_export
