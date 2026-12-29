// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "EventWalk.h"

#include "CheckedArithmetic.h"
#include "Errors.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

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

#include "EventReadout.h"
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIf.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#undef PULSE_COUPLED
#define PULSE_COUPLED 2
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#undef PULSE_COUPLED
#define PULSE_COUPLED 0
#include "cudaq-pulse/Analysis/Variant.h"
#include "cudaq-pulse/Analysis/ClassicalTiming.h"
#include "cudaq-pulse/Transforms/Passes.h"
// clang-format on

namespace cudaq_pulse {

llvm::SmallPtrSet<mlir::Operation *, 8>
eventDefinitions(mlir::ModuleOp module) {
  llvm::SmallPtrSet<mlir::Operation *, 8> called;
  module.walk([&](pulse::CallOp call) {
    if (auto target =
            module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr()))
      called.insert(target);
  });
  for (mlir::Operation &op : *module.getBody())
    if (auto from = op.getAttrOfType<mlir::FlatSymbolRefAttr>(
            pulse::kScheduledFromAttr)) [[unlikely]] {
      called.insert(&op);
      if (auto source = module.lookupSymbol<mlir::func::FuncOp>(from))
        called.insert(source);
    }
  return called;
}

int64_t coupledEventQudit(mlir::Operation *allocation) {
  if (!mlir::isa<pulse::GetCouplingLineOp>(allocation))
    return pulse::coupled::quditOf(allocation);
  llvm::SmallVector<int64_t, 2> qudits =
      pulse::coupled::couplingQudits(allocation);
  return llvm::is_contained(qudits, -1) ? -1 : *llvm::min_element(qudits);
}

namespace {

struct FlatRows {
  static constexpr bool structured = false;
  std::vector<FlatEvent> data;
  void timed(llvm::StringRef name, int64_t line, std::optional<int64_t> qudit,
             std::optional<int64_t> start, std::optional<int64_t> duration,
             llvm::ArrayRef<std::optional<int64_t>>) {
    data.emplace_back(name.str(), line, qudit.value_or(-1), start, duration);
  }
};

struct TableRows {
  static constexpr bool structured = true;
  EventTable data;
  llvm::StringMap<size_t> index;

  size_t nameOf(llvm::StringRef name) {
    auto [item, inserted] = index.try_emplace(name, data.strings.size());
    if (inserted)
      data.strings.push_back(name.str());
    return item->second;
  }

  void append(EventNode kind, size_t name, int64_t line,
              std::optional<int64_t> qudit, std::optional<int64_t> start,
              std::optional<int64_t> duration, int64_t trips,
              llvm::ArrayRef<std::optional<int64_t>> shifts,
              llvm::ArrayRef<int64_t> lines) {
    data.nodes.push_back(kind);
    data.subtreeEnd.push_back(data.nodes.size());
    data.names.push_back(name);
    data.lines.push_back(line);
    data.qudits.push_back(qudit);
    data.starts.push_back(start);
    data.durations.push_back(duration);
    data.trips.push_back(trips);
    if (!shifts.empty())
      data.shifts.insert(data.shifts.end(), shifts.begin(), shifts.end());
    data.shiftOffsets.push_back(data.shifts.size());
    if (!lines.empty())
      data.callLines.insert(data.callLines.end(), lines.begin(), lines.end());
    data.callLineOffsets.push_back(data.callLines.size());
  }

  void timed(llvm::StringRef name, int64_t line, std::optional<int64_t> qudit,
             std::optional<int64_t> start, std::optional<int64_t> duration,
             llvm::ArrayRef<std::optional<int64_t>> shifts) {
    append(EventNode::Timed, nameOf(name), line, qudit, start, duration, 0,
           shifts, {});
  }

  size_t loop(int64_t trips) {
    size_t at = data.nodes.size();
    append(EventNode::Loop, 0, -1, {}, {}, {}, trips, {}, {});
    return at;
  }

  void call(llvm::StringRef callee, std::optional<int64_t> start,
            llvm::ArrayRef<std::optional<int64_t>> periods,
            llvm::ArrayRef<int64_t> lines) {
    append(EventNode::Call, nameOf(callee), -1, {}, start, {}, 0, periods,
           lines);
  }
};

template <bool Coupled>
bool lineOperation(mlir::Operation &op) {
  if constexpr (Coupled)
    if (mlir::isa<pulse::DriveBasebandOp>(op))
      return true;
  return pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                        pulse::WaitOp>(op);
}

template <bool Coupled>
bool lineAcquisition(mlir::Operation *op) {
  if constexpr (Coupled)
    if (mlir::isa<pulse::GetCouplingLineOp>(op))
      return true;
  return mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op);
}

template <bool Coupled, bool RootCount = false>
uint64_t countTimed(mlir::Block &block) {
  uint64_t count = 0;
  auto add = [&](uint64_t n) {
    count = checkedAdd(count, n).value_or(UINT64_MAX);
  };
  for (mlir::Operation &op : block) {
    if (lineOperation<Coupled>(op) ||
        mlir::isa<classical::SubmitOp, classical::WaitOp>(op)) {
      if constexpr (RootCount)
        if (mlir::isa<pulse::WaitOp>(op) &&
            mlir::isa<pulse::MoveLineType>(op.getOperand(0).getType()))
          continue;
      add(1);
    } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
      uint64_t trips = static_cast<uint64_t>(
          std::max<int64_t>(0, pulse::constantTripCount(loop).value_or(0)));
      if constexpr (RootCount)
        if (trips == 0 || !std::in_range<size_t>(trips))
          continue;
      add(checkedMul(trips, countTimed<Coupled, RootCount>(*loop.getBody()))
              .value_or(UINT64_MAX));
    } else {
      for (mlir::Region &region : op.getRegions())
        for (mlir::Block &nested : region)
          add(countTimed<Coupled, RootCount>(nested));
    }
  }
  return count;
}

template <bool Coupled, typename Rows>
class EventCollector {
public:
  EventCollector(mlir::ModuleOp module, EventLayout layout,
                 mlir::StringAttr deviceName,
                 BroadcastEventLines *broadcastLines = nullptr)
      : module(module), layout(layout),
        deviceName(deviceName ? deviceName
                              : mlir::StringAttr::get(module.getContext(),
                                                      "classical.device")),
        broadcastLines(broadcastLines) {}

  Rows run() {
    // Call definitions keep local line arguments. Index only the
    // acquisitions of programs which are not themselves called.
    if constexpr (Rows::structured) {
      if (layout == EventLayout::Calls)
        return callTree();
      rows.data.layout = layout;
    }
    module.walk([&](mlir::Operation *op) { rememberLine(op); });
    collect(*module.getBody(), nullptr);
    if constexpr (Rows::structured)
      rows.data.rootEnd = rows.data.nodes.size();
    return std::move(rows);
  }

private:
  using Trace = std::conditional_t<Coupled, pulse::coupled::AllocationTracer,
                                   pulse::AllocationTracer>;
  mlir::ModuleOp module;
  EventLayout layout;
  mlir::StringAttr deviceName;
  BroadcastEventLines *broadcastLines;
  Rows rows;
  llvm::DenseMap<mlir::Operation *, int64_t> lines;
  Trace trace;
  llvm::SmallVector<int64_t, 2> iteration;
  llvm::SmallVector<std::optional<int64_t>, 2> shifts;
  llvm::SmallVector<int64_t, 4> calledLines;
  llvm::SmallVector<mlir::Value, 4> versions;

  // Keep a separate DenseMap instantiation from the timing passes, as
  // in the former binding walk.
  struct Place {
    int64_t at;
  };
  llvm::DenseMap<mlir::Value, Place> places;

  static bool isLine(mlir::Type type) {
    return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType>(type);
  }

  static int64_t quditOf(mlir::Operation *allocation) {
    if (!allocation)
      return -1;
    if constexpr (Coupled)
      return coupledEventQudit(allocation);
    return pulse::quditOf(allocation);
  }

  void rememberLine(mlir::Operation *op) {
    if (!lineAcquisition<Coupled>(op))
      return;
    [[maybe_unused]] auto [line, inserted] =
        lines.try_emplace(op, static_cast<int64_t>(lines.size()));
    if constexpr (Rows::structured) {
      if (!inserted)
        return;
      if (layout == EventLayout::Calls)
        rows.data.quditsByLine.push_back(quditOf(op));
      if (!broadcastLines)
        return;
      auto drive = mlir::dyn_cast<pulse::GetDriveLineOp>(op);
      if (!drive || drive.getOthers().empty())
        return;
      auto &members = (*broadcastLines)[line->second];
      for (mlir::Value operand : drive->getOperands())
        members.push_back(
            operand.getDefiningOp<pulse::QuditAllocOp>().getQudit());
    }
  }

  int64_t lineOf(mlir::Value value, mlir::Operation *definition) {
    if (!definition) {
      mlir::Operation *allocation = trace(value);
      return allocation ? lines.lookup(allocation) : -1;
    }
    versions.clear();
    int64_t place = -1;
    while (true) {
      if (auto known = places.find(value); known != places.end()) {
        place = known->second.at;
        break;
      }
      versions.push_back(value);
      mlir::Value before = pulse::linearPredecessor(value);
      if (!before) {
        auto function = mlir::cast<mlir::func::FuncOp>(definition);
        if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(value);
            arg && arg.getOwner() == &function.getBody().front()) {
          place = 0;
          for (mlir::BlockArgument earlier :
               function.getArguments().take_front(arg.getArgNumber()))
            place += isLine(earlier.getType());
        }
        break;
      }
      value = before;
    }
    for (mlir::Value version : versions)
      places[version] = Place{place};
    return place;
  }

  std::optional<int64_t> startOf(mlir::Operation *op) const {
    if constexpr (Coupled)
      return pulse::coupled::scheduledStart(op, iteration);
    return pulse::scheduledStart(op, iteration);
  }

  static std::optional<int64_t> durationOf(mlir::Operation *op) {
    if constexpr (Coupled)
      return pulse::coupled::scheduledDuration(op);
    return pulse::scheduledDuration(op);
  }

  void timed(mlir::Operation &op, llvm::StringRef name, int64_t line,
             std::optional<int64_t> qudit) {
    std::optional<int64_t> start = startOf(&op);
    shifts.clear();
    if constexpr (Rows::structured) {
      if (layout != EventLayout::Flat && start) {
        for (int64_t &k : iteration) {
          k = 1;
          auto next = startOf(&op);
          k = 0;
          shifts.push_back(next ? std::optional<int64_t>(*next - *start)
                                : std::nullopt);
        }
      }
    }
    rows.timed(name, line, qudit, start, durationOf(&op), shifts);
  }

  void lineEvent(mlir::Operation &op, mlir::Operation *definition) {
    if (layout == EventLayout::Flat)
      requireExportedMode(&op);
    llvm::StringRef name = op.getName().stripDialect();
    if constexpr (Coupled)
      if (mlir::isa<pulse::DriveBasebandOp>(op))
        name = "drive";
    mlir::Value line = op.getOperand(0);
    if (definition) {
      timed(op, name, lineOf(line, definition), std::nullopt);
      return;
    }
    mlir::Operation *allocation = trace(line);
    if (!allocation && layout != EventLayout::Calls &&
        mlir::isa<pulse::MoveLineType>(line.getType())) [[unlikely]]
      return;
    timed(op, name, allocation ? lines.lookup(allocation) : -1,
          quditOf(allocation));
  }

  void collect(mlir::Block &block, mlir::Operation *definition) {
    for (mlir::Operation &op : block) {
      if (lineOperation<Coupled>(op)) {
        lineEvent(op, definition);
        continue;
      }
      if (mlir::isa<classical::SubmitOp, classical::WaitOp>(op)) {
        timed(op, mlir::isa<classical::SubmitOp>(op) ? "submit" : "answer",
              classical::intAttr(&op, deviceName), -1);
        continue;
      }
      if constexpr (Rows::structured) {
        if (layout == EventLayout::Calls)
          if (auto call = mlir::dyn_cast<pulse::CallOp>(op)) {
            calledLines.clear();
            for (mlir::Value argument : call.getArgs())
              if (isLine(argument.getType()))
                calledLines.push_back(lineOf(argument, definition));
            shifts.clear();
            llvm::ArrayRef<int64_t> periods = call.getPeriodCycles();
            for (size_t k = 0; k < iteration.size(); ++k)
              shifts.push_back(k < periods.size()
                                   ? std::optional<int64_t>(periods[k])
                                   : std::nullopt);
            rows.call(call.getCallee(), call.getStartCycles(), shifts,
                      calledLines);
            continue;
          }
      }
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        int64_t trips = pulse::constantTripCount(loop).value_or(0);
        iteration.push_back(0);
        if constexpr (Rows::structured) {
          if (layout != EventLayout::Flat) {
            size_t at = rows.loop(std::max<int64_t>(trips, 0));
            collect(*loop.getBody(), definition);
            rows.data.subtreeEnd[at] = rows.data.nodes.size();
            iteration.pop_back();
            continue;
          }
        }
        for (int64_t k = 0; k < trips; ++k) {
          iteration.back() = k;
          collect(*loop.getBody(), definition);
        }
        iteration.pop_back();
        continue;
      }
      for (mlir::Region &region : op.getRegions())
        for (mlir::Block &nested : region)
          collect(nested, definition);
    }
  }

  Rows callTree() {
    rows.data.layout = EventLayout::Calls;
    auto definitions = eventDefinitions(module);
    for (mlir::Operation &function : *module.getBody())
      if (!definitions.contains(&function))
        function.walk([&](mlir::Operation *op) { rememberLine(op); });
    for (auto function : module.getOps<mlir::func::FuncOp>())
      if (!function.isExternal() && !definitions.contains(function))
        for (mlir::Block &block : function.getBody())
          collect(block, nullptr);
    rows.data.rootEnd = rows.data.nodes.size();
    for (auto function : module.getOps<mlir::func::FuncOp>()) {
      if (function.isExternal() || !definitions.contains(function))
        continue;
      size_t name = rows.nameOf(function.getSymName());
      size_t start = rows.data.nodes.size();
      for (mlir::Block &block : function.getBody())
        collect(block, function);
      rows.data.definitions.push_back({name, start, rows.data.nodes.size()});
    }
    return std::move(rows);
  }
};

bool coupled(mlir::ModuleOp module, std::optional<bool> cached) {
  return cached ? *cached : pulse::saysCouplingLines(module);
}

template <bool Coupled>
std::vector<AcquisitionWindow> acquisitionWindows(mlir::ModuleOp module) {
  using Trace = std::conditional_t<Coupled, pulse::coupled::AllocationTracer,
                                   pulse::AllocationTracer>;
  const auto scheduledStart = [](mlir::Operation *op,
                                 llvm::ArrayRef<int64_t> iteration) {
    if constexpr (Coupled)
      return pulse::coupled::scheduledStart(op, iteration);
    return pulse::scheduledStart(op, iteration);
  };
  Trace trace;
  std::vector<AcquisitionWindow> out;
  module.walk([&](pulse::AcquireOp acquire) {
    mlir::Operation *probe = acquire.getAnchor();
    std::optional<int64_t> end = acquire.getWindowEndCycles();
    if (!probe || !end)
      return;
    llvm::SmallVector<int64_t, 2> trips;
    for (mlir::Operation *at = probe->getParentOp(); at; at = at->getParentOp())
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(at))
        trips.push_back(
            std::max<int64_t>(0, pulse::constantTripCount(loop).value_or(0)));
    std::reverse(trips.begin(), trips.end());
    llvm::SmallVector<int64_t, 2> iteration(trips.size(), 0);
    std::optional<int64_t> start = scheduledStart(probe, iteration);
    if (!start)
      return;
    std::optional<int64_t> at = checkedAdd(*start, *end);
    if (!at)
      throw std::overflow_error(
          "an acquisition window ends past the cycles a program can count");
    mlir::Operation *allocation = trace(probe->getOperand(0));
    int64_t qudit = allocation ? pulse::quditOf(allocation) : -1;
    AcquisitionWindow window{qudit, *at, {}};
    window.rounds.reserve(trips.size());
    for (auto [round, count] : llvm::zip(iteration, trips)) {
      round = 1;
      auto next = scheduledStart(probe, iteration);
      round = 0;
      std::optional<int64_t> shift;
      if (next) {
        int64_t delta;
        if (__builtin_sub_overflow(*next, *start, &delta))
          throw std::overflow_error(
              "an acquisition loop shift overflows cycles");
        shift = delta;
      }
      window.rounds.push_back({count, shift});
    }
    out.push_back(std::move(window));
  });
  return out;
}

int64_t durationSum(std::optional<int64_t> sum) {
  if (!sum)
    throw InvalidValue("program duration exceeds the supported cycle range");
  return *sum;
}

/// The maximum positive shift of each loop over its iterations.
template <typename Period>
int64_t lastIteration(llvm::ArrayRef<Period> periods,
                      llvm::ArrayRef<int64_t> trips) {
  int64_t latest = 0;
  for (auto [value, count] : llvm::zip(periods, trips)) {
    const std::optional<int64_t> shift = value;
    if (shift && *shift > 0) {
      int64_t delta = durationSum(checkedMul(*shift, count - 1));
      latest = durationSum(checkedAdd(latest, delta));
    }
  }
  return latest;
}

class EventDuration {
public:
  explicit EventDuration(const EventTable &events) : events(events) {
    for (const auto &definition : events.definitions)
      definitions.try_emplace(definition.name, &definition);
  }

  int64_t end() { return blockEnd(0, events.rootEnd); }

private:
  const EventTable &events;
  llvm::DenseMap<size_t, const EventTable::Definition *> definitions;
  llvm::DenseMap<size_t, int64_t> ends;
  llvm::DenseSet<size_t> active;
  llvm::SmallVector<int64_t, 2> trips;

  int64_t definitionEnd(size_t name) {
    if (auto found = ends.find(name); found != ends.end())
      return found->second;
    auto definition = definitions.find(name);
    if (definition == definitions.end())
      throw InvalidValue("program duration requires a resolved call");
    if (!active.insert(name).second)
      throw InvalidValue("program duration cannot follow a recursive call");
    llvm::SmallVector<int64_t, 2> outer;
    outer.swap(trips);
    int64_t end = blockEnd(definition->second->begin, definition->second->end);
    outer.swap(trips);
    active.erase(name);
    ends.try_emplace(name, end);
    return end;
  }

  int64_t blockEnd(size_t begin, size_t end) {
    int64_t latest = 0;
    for (size_t row = begin; row < end; row = events.subtreeEnd[row]) {
      if (events.nodes[row] == EventNode::Loop) {
        int64_t count = events.trips[row];
        if (count > 0) {
          trips.push_back(count);
          latest = std::max(latest, blockEnd(row + 1, events.subtreeEnd[row]));
          trips.pop_back();
        }
        continue;
      }
      auto start = events.starts[row];
      if (!start ||
          (events.nodes[row] == EventNode::Timed && !events.durations[row]))
        throw InvalidValue("program duration requires a concrete schedule");
      auto periods =
          llvm::ArrayRef(events.shifts)
              .slice(events.shiftOffsets[row],
                     events.shiftOffsets[row + 1] - events.shiftOffsets[row]);
      int64_t at =
          durationSum(checkedAdd(*start, lastIteration(periods, trips)));
      int64_t span = events.nodes[row] == EventNode::Call
                         ? definitionEnd(events.names[row])
                         : *events.durations[row];
      latest = std::max(latest, durationSum(checkedAdd(at, span)));
    }
    return latest;
  }
};

int64_t motionEnd(mlir::ModuleOp module) {
  int64_t latest = 0;
  module.walk([&](mlir::Operation *op) {
    if (!mlir::isa<pulse::MoveOp>(op) &&
        !(mlir::isa<pulse::WaitOp>(op) &&
          mlir::isa<pulse::MoveLineType>(op->getOperand(0).getType())))
      return;
    auto start = pulse::startCycles(op);
    auto duration = pulse::scheduledDuration(op);
    if (!start || !duration)
      return;
    llvm::SmallVector<int64_t, 2> trips;
    for (auto *parent = op->getParentOp(); parent;
         parent = parent->getParentOp())
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent)) {
        int64_t count = pulse::constantTripCount(loop).value_or(0);
        if (count <= 0)
          return;
        trips.push_back(count);
      }
    std::reverse(trips.begin(), trips.end());
    int64_t shift = lastIteration(pulse::periodCycles(op), trips);
    int64_t at = durationSum(checkedAdd(*start, shift));
    latest = std::max(latest, durationSum(checkedAdd(at, *duration)));
  });
  return latest;
}

} // namespace

EventLayout eventLayout(mlir::ModuleOp module,
                        const EventWalkOptions &options) {
  if (options.hasCalls ? *options.hasCalls : pulse::moduleHasCalls(module))
    return EventLayout::Calls;
  if (options.limit < 0)
    return EventLayout::Loops;
  if (!options.hasLoops)
    return EventLayout::Flat;
  mlir::Block &body = *module.getBody();
  uint64_t count = coupled(module, options.hasCouplingLines)
                       ? countTimed<true>(body)
                       : countTimed<false>(body);
  return count <= static_cast<uint64_t>(options.limit) ? EventLayout::Flat
                                                       : EventLayout::Loops;
}

static EventTable collectEventTable(mlir::ModuleOp module, EventLayout layout,
                                    const EventWalkOptions &options,
                                    BroadcastEventLines *broadcastLines) {
  if (layout != EventLayout::Calls && coupled(module, options.hasCouplingLines))
    return EventCollector<true, TableRows>(module, layout, options.deviceName,
                                           broadcastLines)
        .run()
        .data;
  return EventCollector<false, TableRows>(module, layout, options.deviceName,
                                          broadcastLines)
      .run()
      .data;
}

EventTable buildEventTable(mlir::ModuleOp module, EventLayout layout,
                           const EventWalkOptions &options) {
  return collectEventTable(module, layout, options, nullptr);
}

EventTable readEventTable(mlir::ModuleOp module,
                          const EventWalkOptions &options) {
  return buildEventTable(module, eventLayout(module, options), options);
}

EventTable readEventTable(mlir::ModuleOp module,
                          const EventWalkOptions &options,
                          BroadcastEventLines &broadcastLines) {
  return collectEventTable(module, eventLayout(module, options), options,
                           &broadcastLines);
}

std::optional<size_t> countRootEventsWithoutCalls(mlir::ModuleOp module) {
  if (pulse::moduleHasCalls(module))
    return std::nullopt;
  mlir::Block &body = *module.getBody();
  const uint64_t count = coupled(module, {}) ? countTimed<true, true>(body)
                                             : countTimed<false, true>(body);
  return static_cast<size_t>(
      std::min<uint64_t>(count, std::numeric_limits<size_t>::max()));
}

std::vector<AcquisitionWindow>
readAcquisitionWindows(mlir::ModuleOp module,
                       std::optional<bool> hasCouplingLines) {
  if (coupled(module, hasCouplingLines)) [[unlikely]]
    return acquisitionWindows<true>(module);
  return acquisitionWindows<false>(module);
}

int64_t readDurationCycles(mlir::ModuleOp module) {
  EventWalkOptions options;
  options.limit = -1;
  auto events = readEventTable(module, options);
  int64_t latest = EventDuration(events).end();
  if (module->hasAttr("pulse.moves")) {
    if (events.layout == EventLayout::Calls || coupled(module, {}))
      throw Unsupported("program duration cannot combine moves with retained "
                        "calls or coupling lines");
    latest = std::max(latest, motionEnd(module));
  }
  return latest;
}

std::vector<FlatEvent> readFlatEvents(mlir::ModuleOp module,
                                      mlir::StringAttr deviceName,
                                      std::optional<bool> hasCouplingLines) {
  if (coupled(module, hasCouplingLines)) [[unlikely]]
    return EventCollector<true, FlatRows>(module, EventLayout::Flat, deviceName)
        .run()
        .data;
  return EventCollector<false, FlatRows>(module, EventLayout::Flat, deviceName)
      .run()
      .data;
}

} // namespace cudaq_pulse
