// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// How the schedule passes place a pulse.call and keep it.
//
// A function a call runs (a definition) is scheduled once, on its own. Its
// footprint is the shape a pulse.schedule_block with its operations has:
// its length, per line and tone it takes the local time that is first
// needed, and per result the local time it is available. A call is placed
// as that block is: for the rounds of a schedule it is wrapped in a block
// that states the footprint and holds the call alone; afterwards the wrapper
// is taken away and the call keeps the block's start. The definition's
// operations are never copied to where it is called, so the work per call
// does not grow with what the definition holds.
//
// A call is placed per line, not as one box: a line the definition first
// uses at its cycle 40 is free for the caller until then, so two calls may
// overlap in time where their lines do not.
//
// The frame changes of a function that calls are placed on a copy of the
// module in which each placed call is stood in for by a drive where its
// definition drives, and by a readout where it reads out a measurement it
// returns (standInForCalls).
//
// A measurement a call returns is usable where its readout's would be with
// the operations in place: the readout's end, plus the feedback latency.
//
// Under resource limits a definition may have more drives or readouts at
// once than may run at once. A call of it runs a copy instead: the
// definition's operations scheduled again, alone and from cycle 0, under
// the limits, each as early as its lines and lanes allow and each readout
// holding its line for the feedback latency, then its phase and frequency
// changes placed. The copy is a private function directly after the
// definition, named after it and the limits (@both.limit1.2: one drive and
// two readouts at once; a switch penalty is a third number, and a latency
// .lat<cycles> where the definition reads out), and
// states the definition it was made of and the limits
// (pulse.scheduled_from, pulse.lane_limits). It is made once per module and
// limits, and every call of the definition shares it. The definition itself
// is never changed, and stays a definition when no call runs it any more
// (calledFunctions).
//
// On lines whose controllers start operations on a grid coarser than one
// cycle, a definition's own schedule need not fit them: its second drive
// may start at its cycle 10 on a line that starts operations every 4. A
// call whose definition does not fit the grids of the lines it is called on
// runs a copy of the definition scheduled again for them (copiesForGrids):
// a private function beside the definition, named after it and the grid of
// each of its lines (@two.grid4), made once per set of grids and shared by
// every call on such lines; under resource limits it is scheduled under
// them too and named after both (@two.grid4.limit1.2). The definition
// itself is never changed, and a call it fits runs it as it is.
//
// Reached by the schedule pass on a module that holds pulse.call ops
// (ScheduleAlap.cpp, scheduleWithCalls) and by the pass that places phase
// and frequency changes (FrameChanges.cpp) on such a module: both run on
// the module, so nothing else changes a definition while it is read.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"

#include <map>
#include <string>
#include <tuple>

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"

#include "cudaq-pulse/Dialect/Pulse/Measurements.h"

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/CallTiming.h"
#include "cudaq-pulse/Analysis/Controllers.h"
#include "cudaq-pulse/Analysis/Durations.h"
#include "cudaq-pulse/Analysis/LineDelay.h"
#include "cudaq-pulse/Analysis/LineGrid.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#include "cudaq-pulse/Transforms/Passes.h"

#include <numeric>

namespace pulse {

/// The attribute of a block that wraps a call for the rounds of a schedule,
/// and the one that lists the drives and readouts of the call's definition
/// for the lanes of resource limits: (0 for a drive or 1 for a readout,
/// local start, cycles) each, in the definition's order.
extern const char kCallProxyAttr[] = "pulse.call_proxy";
extern const char kCallPulsesAttr[] = "pulse.call_pulses";
/// On a call's wrapper: for each result, the wrapper input that is the
/// readout line whose readout makes it (a measurement the function returns),
/// else -1. The controller of that line reads the outcome, as a readout
/// written in place does.
extern const char kCallReadersAttr[] = "pulse.call_readers";
extern const char kCallOwnersAttr[] = "pulse.call_owners";

/// On a wrapper that lasts past its call's definition (syncsOnGrids): the
/// length of the definition, which the call states once it is placed.
constexpr llvm::StringLiteral kCallLengthAttr = "pulse.call_length";

/// The definitions of `module`: the functions its pulse.call ops run, the
/// copies the schedule passes made (pulse.scheduled_from), and the
/// functions those were made of, which stay definitions when no call runs
/// them any more.
llvm::SmallPtrSet<mlir::Operation *, 8> calledFunctions(mlir::ModuleOp module) {
  mlir::SymbolTable symbols(module);
  llvm::SmallPtrSet<mlir::Operation *, 8> called;
  module.walk([&](CallOp call) {
    if (mlir::Operation *target =
            symbols.lookup(call.getCalleeAttr().getAttr()))
      called.insert(target);
  });
  for (mlir::Operation &op : *module.getBody())
    if (auto from = op.getAttrOfType<mlir::FlatSymbolRefAttr>(
            kScheduledFromAttr)) [[unlikely]] {
      called.insert(&op);
      if (mlir::Operation *source = symbols.lookup(from.getValue()))
        called.insert(source);
    }
  return called;
}

namespace {

/// Marks the ops a copy's scratch program adds to the definition's own
/// (scheduledFor): they hold lines and round waits, and are no op of the
/// copy.
constexpr llvm::StringLiteral kCopyFloor = "pulse.copy_floor";

bool isLine(mlir::Type type) {
  return mlir::isa<DriveLineType, ReadoutLineType, MoveLineType,
                   CouplingLineType>(type);
}

/// A drive, a readout, a probe, a wait or a pulse on a coupling line: an op
/// that holds its line for its length.
bool isTimedOnLine(mlir::Operation &op) {
  return pulse::isOneOf<DriveOp, ReadoutOp, ProbeOp, WaitOp, DriveBasebandOp>(
      op);
}

bool isTimedOnLine(mlir::Operation *op) { return isTimedOnLine(*op); }

/// The `pulse.get_coupling_line` a coupling line value is a version of, or
/// null.
mlir::Operation *couplingLineOf(mlir::Value value) {
  while (value) {
    if (auto fetch = value.getDefiningOp<GetCouplingLineOp>())
      return fetch;
    value = linearPredecessor(value);
  }
  return nullptr;
}

bool isLineOrTone(mlir::Type type) {
  return isLine(type) || mlir::isa<ToneType>(type);
}

bool isFrameChange(mlir::Operation *op) {
  return mlir::isa<ShiftPhaseOp, SetPhaseOp, ShiftFrequencyOp, SetFrequencyOp>(
      op);
}

/// Fails, with an error at `call`, unless the schedule passes place a call
/// of `callee`: it takes lines, tones and numbers, returns lines, tones and
/// the measurements its readouts make, is scheduled on its own, and holds
/// drives, readouts, waits of a fixed length, syncs, changes of a tone's
/// phase or frequency and the values they read, in one block.
mlir::LogicalResult checkPlaceable(CallOp call, mlir::func::FuncOp callee) {
  auto refuse = [&]() {
    return call.emitError("calls @") << call.getCallee() << ", which ";
  };
  for (mlir::Type type : callee.getArgumentTypes())
    if (!isLineOrTone(type) && !type.isF64() && !type.isInteger(64) &&
        !mlir::isa<WaveformType>(type))
      return refuse() << "takes a " << type
                      << "; the schedule passes place a call of lines, "
                         "tones, f64, i64 and waveforms";
  for (mlir::Type type : callee.getResultTypes())
    if (!isLineOrTone(type) && !mlir::isa<MeasurementType>(type))
      return refuse() << "returns a " << type
                      << "; the schedule passes place a call whose "
                         "definition returns the lines and tones it takes "
                         "and the measurements its readouts make, and "
                         "nothing else";
  if (scheduleStateOf(callee) == ScheduleState::Unscheduled)
    return refuse() << "is not scheduled (pulse.schedule_state): a function "
                       "a call runs is scheduled before the function that "
                       "calls it";
  if (!callee->hasAttr(kLengthCyclesAttr))
    return refuse() << "is scheduled but does not state its length ("
                    << kLengthCyclesAttr
                    << "): a function a call runs states where its last "
                       "operation ends";
  if (!callee.getBody().hasOneBlock())
    return refuse() << "branches between several blocks";
  for (mlir::Operation &op : callee.getBody().front()) {
    bool timed = isTimedOnLine(op);
    if (op.getNumRegions() || mlir::isa<CallOp, mlir::func::CallOp>(op) ||
        mlir::isa<GetDriveLineOp, GetReadoutLineOp>(op) ||
        op.getName().getDialectNamespace() == "classical" ||
        op.hasAttr("pulse.variable_wait"))
      return refuse() << "holds a '" << op.getName().getStringRef()
                      << "'; the schedule passes place a call whose "
                         "definition holds drives, readouts, waits, syncs "
                         "and changes of a tone's phase or frequency";
    if ((timed || isFrameChange(&op)) && !calls::startCycles(&op))
      return refuse() << "holds a '" << op.getName().getStringRef()
                      << "' that is not placed: a definition is scheduled "
                         "before the function that calls it";
  }
  for (mlir::Value handed :
       callee.getBody().front().getTerminator()->getOperands())
    if (mlir::isa<MeasurementType>(handed.getType()) &&
        !handed.getDefiningOp<MeasurementProducer>())
      return refuse() << "returns a measurement that none of its readouts "
                         "or acquisitions makes; a function a call runs "
                         "returns the measurements its own readouts and "
                         "acquisitions make";
  return mlir::success();
}

bool returnsRecord(mlir::func::FuncOp callee) {
  return llvm::any_of(callee.getResultTypes(), [](mlir::Type type) {
    return mlir::isa<MeasurementType>(type);
  });
}

/// Whether `callee` holds a readout.
static bool holdsReadout(mlir::func::FuncOp callee) {
  return llvm::any_of(callee.getBody().front(), [](mlir::Operation &op) {
    return mlir::isa<ReadoutOp>(op);
  });
}

/// Whether a drive or readout line of `module`'s control system has a
/// delay, read from the control system alone.
static bool linesDelayed(mlir::ModuleOp module) {
  ControlSystemAttr system =
      module ? controlSystemOf(module) : ControlSystemAttr();
  return system && llvm::any_of(system.getLines(), [](LineAttr line) {
           return line.getDelayCycles() != 0;
         });
}

/// What a wrapper states of its call's definition.
struct Footprint {
  mlir::Attribute length, in, out, source, pulses;
  // The attributes a call's block states of it (wrapCalls), made once.
  mlir::DictionaryAttr stated;
};

/// The footprint a block states once `writeShape` has measured it; `inner`
/// is its body, a copy of a definition's operations with their schedule.
Footprint read(ScheduleBlockOp block, mlir::Block *inner,
               llvm::function_ref<void(ScheduleBlockOp)> writeShape) {
  writeShape(block);
  llvm::SmallVector<int64_t> in;
  if (auto stated =
          block->getAttrOfType<mlir::DenseI64ArrayAttr>("in_offset_cycles"))
    in.assign(stated.asArrayRef().begin(), stated.asArrayRef().end());
  auto own = [&](mlir::Value value) {
    auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
    return argument && argument.getOwner() == inner;
  };
  // On delayed lines a tone is needed and handed on as played: a change the
  // definition makes is made its tone's line's delay later, as delayedCopy
  // places it (by the line the tone was fetched with).
  std::optional<ClockAttributes> clocks;
  std::optional<LineDelays> lines;
  if (auto module = block->getParentOfType<mlir::ModuleOp>();
      linesDelayed(module)) [[unlikely]] {
    clocks.emplace(module);
    lines.emplace(*clocks);
  }
  auto delayOf = [&](mlir::Value tone) -> int64_t {
    auto argument = mlir::dyn_cast_if_present<mlir::BlockArgument>(tone);
    if (!lines || !argument || argument.getOwner() != inner)
      return 0;
    return lines->ofLine(block.getInputs()[argument.getArgNumber()]);
  };
  // The input among the block's lines that tone input `number` was fetched
  // with in the caller (the same acquisition), if the call passes it.
  AllocationTracer trace;
  auto lineOfTone = [&](unsigned number) -> std::optional<unsigned> {
    mlir::Operation *acquired = trace(block.getInputs()[number]);
    if (!acquired)
      return std::nullopt;
    for (auto [index, input] : llvm::enumerate(block.getInputs()))
      if (index < in.size() && isLine(input.getType()) &&
          trace(input) == acquired)
        return index;
    return std::nullopt;
  };
  llvm::SmallVector<int64_t> pulses;
  for (mlir::Operation &op : *inner) {
    std::optional<int64_t> start = calls::startCycles(&op);
    if (!start)
      continue;
    // A frame change the definition places needs its tone by then: the
    // tone is free where the pulse before it on that tone ends.
    if (isFrameChange(&op)) {
      // Back to the block's own argument, no further: an argument of a
      // block continues the value the block is given.
      mlir::Value tone = op.getOperand(0);
      while (!own(tone)) {
        mlir::Value before = linearPredecessor(tone);
        if (!before)
          break;
        tone = before;
      }
      auto argument = mlir::dyn_cast<mlir::BlockArgument>(tone);
      if (!argument || argument.getOwner() != inner ||
          argument.getArgNumber() >= in.size())
        continue;
      unsigned number = argument.getArgNumber();
      int64_t &needed = in[number];
      int64_t at = *start + delayOf(argument);
      if (needed < 0 || at < needed)
        needed = at;
      // A change of a tone is made where its line is in the program, after
      // a wait on it too, as the change written out is: the line the call
      // passes that the tone was fetched with is needed then.
      if (std::optional<unsigned> line = lineOfTone(number)) {
        int64_t &need = in[*line];
        if (need < 0 || *start < need)
          need = *start;
      }
      continue;
    }
    bool readout = pulse::isOneOf<ReadoutOp, ProbeOp>(op);
    if (!readout && !mlir::isa<DriveOp>(op))
      continue;
    if (std::optional<int64_t> cycles = calls::durationCycles(&op))
      pulses.append({readout ? 1 : 0, *start, *cycles});
  }
  // A tone the definition changes is handed on where its last change is
  // placed, not where the definition takes it: what follows the call on
  // that tone follows the change, and backward the call is no later than
  // what follows needs the tone.
  auto array = [&](llvm::StringRef name) {
    llvm::SmallVector<int64_t> values;
    if (auto stated = block->getAttrOfType<mlir::DenseI64ArrayAttr>(name))
      values.assign(stated.asArrayRef().begin(), stated.asArrayRef().end());
    return values;
  };
  llvm::SmallVector<int64_t> out = array("out_offset_cycles");
  llvm::SmallVector<int64_t> source = array("out_source");
  int64_t length = 0;
  if (auto stated = block->getAttrOfType<mlir::IntegerAttr>("length_cycles"))
    length = stated.getInt();
  for (auto [index, handed] :
       llvm::enumerate(inner->getTerminator()->getOperands())) {
    if (!mlir::isa<ToneType>(handed.getType()) || index >= out.size())
      continue;
    int64_t changed = -1;
    mlir::Value value = handed;
    for (; value && !own(value); value = linearPredecessor(value))
      if (mlir::Operation *made = value.getDefiningOp();
          made && isFrameChange(made))
        if (std::optional<int64_t> start = calls::startCycles(made))
          changed = std::max(changed, *start);
    if (changed < 0)
      continue;
    out[index] = std::max(out[index], changed + delayOf(value));
    source[index] = -1;
    length = std::max(length, changed);
  }
  mlir::MLIRContext *context = block.getContext();
  return Footprint{
      mlir::IntegerAttr::get(mlir::IntegerType::get(context, 64), length),
      mlir::DenseI64ArrayAttr::get(context, in),
      mlir::DenseI64ArrayAttr::get(context, out),
      mlir::DenseI64ArrayAttr::get(context, source),
      mlir::DenseI64ArrayAttr::get(context, pulses)};
}

/// The footprint of `callee`, measured on a block before `call` that holds a
/// copy of the definition's operations with the schedule they have; the
/// block is taken away again.
Footprint footprintOf(CallOp call, mlir::func::FuncOp callee,
                      llvm::function_ref<void(ScheduleBlockOp)> writeShape) {
  mlir::Location loc = call.getLoc();
  mlir::OpBuilder builder(call);
  llvm::SmallVector<mlir::Value> inputs;
  for (mlir::Value argument : call.getArgs())
    if (isLineOrTone(argument.getType()))
      inputs.push_back(argument);
  mlir::Block &body = callee.getBody().front();
  auto block = ScheduleBlockOp::create(
      builder, loc, callee.getResultTypes(), SchedulePolicy::ASAP, inputs,
      mlir::StringAttr(), /*start_cycles=*/{}, /*duration_cycles=*/{},
      /*period_cycles=*/{});
  auto *inner = new mlir::Block;
  block.getBody().push_back(inner);
  mlir::IRMapping mapping;
  for (auto [parameter, argument] :
       llvm::zip(body.getArguments(), call.getArgs()))
    mapping.map(parameter,
                isLineOrTone(argument.getType())
                    ? mlir::Value(inner->addArgument(argument.getType(), loc))
                    : argument);
  mlir::OpBuilder inside = mlir::OpBuilder::atBlockEnd(inner);
  for (mlir::Operation &op : body.without_terminator())
    inside.clone(op, mapping);
  llvm::SmallVector<mlir::Value> results;
  for (mlir::Value value : body.getTerminator()->getOperands())
    results.push_back(mapping.lookupOrDefault(value));
  YieldOp::create(inside, loc, results);
  Footprint found = read(block, inner, writeShape);
  block->erase();
  return found;
}

/// Whether the drives and readouts a footprint lists (`pulses`) keep
/// `limits`, (drives, readouts, switch penalty, ...): at no instant does the
/// function have more of a kind at once than may run at once, each pulse
/// holding its lane to the end of the penalty. Taken in the order of their
/// starts, each on the lane free first, they then find a lane each.
bool fitsLimits(llvm::ArrayRef<int64_t> pulses,
                llvm::ArrayRef<int64_t> limits) {
  size_t count = pulses.size() / 3;
  for (size_t i = 0; i < count; ++i) {
    bool readout = pulses[3 * i] != 0;
    int64_t at = pulses[3 * i + 1], together = 0;
    for (size_t j = 0; j < count; ++j)
      together += (pulses[3 * j] != 0) == readout && pulses[3 * j + 1] <= at &&
                  at < pulses[3 * j + 1] + pulses[3 * j + 2] + limits[2];
    if (together > limits[readout ? 1 : 0])
      return false;
  }
  return true;
}

/// The name of the copy of `definition` scheduled under `limits`:
/// @x.limit<drives>.<readouts>, the switch penalty after them where it is
/// not 0, and .lat<cycles> where the feedback latency a readout holds its
/// line for is not 0. The same on every run, and readable without a table.
std::string copyName(llvm::StringRef definition,
                     llvm::ArrayRef<int64_t> limits) {
  std::string name = definition.str() + ".limit" + std::to_string(limits[0]) +
                     "." + std::to_string(limits[1]);
  if (limits[2] != 0)
    name += "." + std::to_string(limits[2]);
  if (limits[3] != 0)
    name += ".lat" + std::to_string(limits[3]);
  return name;
}

/// Under resource limits on controllers whose starts are not known exactly
/// (no shared reference clock, or a clock skew): the controller of each line
/// argument of `call`, in their order (-1 for a line no controller lists),
/// and how far apart the starts of the controllers of each two of them may
/// be (each line with itself and with each later one). A copy under the
/// limits is scheduled on those controllers, so its pulses keep these gaps
/// on their lanes as the same pulses written in place do; the spreads key
/// the copy. No spreads where every one is 0: the copy is then the one made
/// for starts known exactly.
struct LaneSpreads {
  llvm::SmallVector<int64_t, 4> owners, spreads;
};

LaneSpreads laneSpreadsOf(CallOp call, const Controllers &controllers,
                          AllocationTracer &trace) {
  LaneSpreads found;
  for (mlir::Value argument : call.getArgs())
    if (isLine(argument.getType()))
      found.owners.push_back(controllers.of(argument, trace));
  for (size_t i = 0; i < found.owners.size(); ++i)
    for (size_t j = i; j < found.owners.size(); ++j)
      found.spreads.push_back(
          i == j && found.owners[i] >= 0
              ? 0
              : controllers.spread(found.owners[i], found.owners[j]));
  if (llvm::all_of(found.spreads, [](int64_t spread) { return spread == 0; }))
    found.spreads.clear();
  return found;
}

/// The part of a copy's name that `spreads` (LaneSpreadsOf) add: none, or
/// .spread and each spread (@x.limit1.1.spread0.2.0).
std::string spreadName(llvm::ArrayRef<int64_t> spreads) {
  if (spreads.empty())
    return {};
  std::string name = ".spread";
  for (auto [index, spread] : llvm::enumerate(spreads))
    name += (index ? "." : "") + std::to_string(spread);
  return name;
}

/// Whether `copy` states `spreads` (none for a copy without them).
bool statesSpreads(mlir::func::FuncOp copy, llvm::ArrayRef<int64_t> spreads) {
  auto stated = copy->getAttrOfType<mlir::DenseI64ArrayAttr>(kLineSpreadsAttr);
  return (stated ? stated.asArrayRef() : llvm::ArrayRef<int64_t>()) == spreads;
}

mlir::func::FuncOp scheduledFor(mlir::func::FuncOp callee,
                                llvm::ArrayRef<int64_t> grids,
                                llvm::StringRef name, mlir::ModuleOp module,
                                llvm::ArrayRef<int64_t> limits,
                                const LaneSpreads *lanes, bool statesGrids);

/// `definition` scheduled again under `limits`, as a function named `name`
/// that is in no module yet: its operations alone in a program of their
/// own, each line on a qudit of its own, scheduled from cycle 0 forward by
/// the schedule pass under the limits (drives, readouts, switch penalty,
/// feedback latency), then its phase and frequency changes
/// placed by pulse-frame-changes; it records where its last operation ends.
/// Each
/// operation keeps every attribute but its place, and each line its order
/// of operations. Null, after the errors of the passes, where that fails.
mlir::func::FuncOp scheduleCopy(mlir::func::FuncOp definition,
                                llvm::ArrayRef<int64_t> limits,
                                llvm::StringRef name) {
  mlir::MLIRContext *context = definition.getContext();
  mlir::Location loc = definition.getLoc();
  mlir::Block &body = definition.getBody().front();
  unsigned count = definition.getNumArguments();

  // A tone stands with the line the definition first drives or reads it
  // out on; any other tone with a line of its own.
  llvm::SmallVector<int, 8> toneOf(count, -1);
  llvm::SmallVector<bool, 8> paired(count, false);
  auto argumentOf = [&](mlir::Value value) {
    while (mlir::Value before = linearPredecessor(value))
      value = before;
    auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
    return argument && argument.getOwner() == &body
               ? static_cast<int>(argument.getArgNumber())
               : -1;
  };
  for (mlir::Operation &op : body) {
    if (!pulse::isOneOf<DriveOp, ReadoutOp, ProbeOp>(op))
      continue;
    int line = argumentOf(op.getOperand(0));
    int tone = argumentOf(op.getOperand(2));
    if (line >= 0 && tone >= 0 && toneOf[line] < 0 && !paired[tone]) {
      toneOf[line] = tone;
      paired[tone] = true;
    }
  }

  // The program: the definition's numbers, then a qudit per line and per
  // tone that stands with none.
  llvm::SmallVector<mlir::Type, 8> inputs;
  for (mlir::Type type : definition.getArgumentTypes())
    if (!isLineOrTone(type))
      inputs.push_back(type);
  size_t numbers = inputs.size();
  for (auto [index, type] : llvm::enumerate(definition.getArgumentTypes()))
    if (isLine(type) || (mlir::isa<ToneType>(type) && !paired[index]))
      inputs.push_back(QuditType::get(context));
  mlir::OwningOpRef<mlir::ModuleOp> scratch(mlir::ModuleOp::create(loc));
  auto host = mlir::func::FuncOp::create(
      loc, name, mlir::FunctionType::get(context, inputs, {}));
  scratch->push_back(host);
  mlir::Block *entry = host.addEntryBlock();
  mlir::OpBuilder builder = mlir::OpBuilder::atBlockEnd(entry);
  mlir::IRMapping mapping;
  size_t number = 0, qudit = numbers;
  auto acquire = [&](bool drive, mlir::Type line) {
    mlir::OperationState state(loc, drive ? "pulse.get_drive_line"
                                          : "pulse.get_readout_line");
    state.addOperands({entry->getArgument(qudit++)});
    state.addTypes({line, ToneType::get(context)});
    return builder.create(state);
  };
  bool coupled = false;
  for (auto [index, parameter] : llvm::enumerate(body.getArguments())) {
    mlir::Type type = parameter.getType();
    if (!isLineOrTone(type)) {
      mapping.map(parameter, entry->getArgument(number++));
    } else if (mlir::isa<CouplingLineType>(type)) [[unlikely]] {
      // A coupling line: fetched for a qudit of its own, scheduled by the
      // variant of the passes that knows its ops (a pulse on it takes no
      // lane).
      mlir::OperationState fetch(loc, GetCouplingLineOp::getOperationName());
      fetch.addOperands({entry->getArgument(qudit++)});
      fetch.addTypes({type});
      mapping.map(parameter, builder.create(fetch)->getResult(0));
      coupled = true;
    } else if (isLine(type)) {
      mlir::Operation *acquired = acquire(mlir::isa<DriveLineType>(type), type);
      mapping.map(parameter, acquired->getResult(0));
      if (toneOf[index] >= 0)
        mapping.map(body.getArgument(toneOf[index]), acquired->getResult(1));
    }
  }
  for (auto [index, parameter] : llvm::enumerate(body.getArguments()))
    if (mlir::isa<ToneType>(parameter.getType()) && !paired[index])
      mapping.map(
          parameter,
          acquire(/*drive=*/true, DriveLineType::get(context))->getResult(1));
  size_t prelude = entry->getOperations().size();
  for (mlir::Operation &op : body.without_terminator())
    calls::setTiming(builder.clone(op, mapping), std::nullopt, std::nullopt,
                     {});
  mlir::func::ReturnOp::create(builder, loc);
  if (coupled) [[unlikely]]
    scratch->getOperation()->setAttr(kCouplingLinesAttr,
                                     mlir::UnitAttr::get(context));

  mlir::PassManager pm(context);
  pm.enableVerifier(false);
  pm.addPass(createPulseScheduleModulePass(
      /*limits=*/true, limits[0], limits[1], /*readoutLatency=*/limits[3],
      limits[2],
      /*isAlap=*/false));
  pm.addPass(createPulseFrameChangesPass());
  if (mlir::failed(pm.run(*scratch)))
    return {};

  // The definition again, each operation with the place it has there.
  auto copy = mlir::cast<mlir::func::FuncOp>(definition->clone());
  copy.setSymName(name);
  copy.setPrivate();
  auto placed = std::next(entry->begin(), static_cast<ptrdiff_t>(prelude));
  int64_t end = 0;
  for (mlir::Operation &op : copy.getBody().front().without_terminator()) {
    if (placed == entry->end() || placed->getName() != op.getName()) {
      copy->destroy();
      return {};
    }
    std::optional<int64_t> start = calls::startCycles(&*placed);
    std::optional<int64_t> duration = calls::durationCycles(&*placed);
    calls::setTiming(&op, start, duration, {});
    if (start)
      end = std::max(end, *start + duration.value_or(0));
    ++placed;
  }
  mlir::Type i64 = mlir::IntegerType::get(context, 64);
  copy->setAttr(kLengthCyclesAttr, mlir::IntegerAttr::get(i64, end));
  copy->setAttr(kScheduleStateAttr,
                ScheduleStateAttr::get(context, ScheduleState::Timed));
  copy->setAttr(kScheduledFromAttr,
                mlir::FlatSymbolRefAttr::get(context, definition.getSymName()));
  copy->setAttr(kLaneLimitsAttr, mlir::DenseI64ArrayAttr::get(context, limits));
  return copy;
}

/// Puts `copy`, made of `definition`, in the module: directly after the
/// definition, its copies in the order of their names, so the module reads
/// the same whichever is made first.
void insertCopy(mlir::func::FuncOp definition, mlir::func::FuncOp copy) {
  mlir::Operation *before = definition->getNextNode();
  for (; before; before = before->getNextNode()) {
    auto function = mlir::dyn_cast<mlir::func::FuncOp>(before);
    auto from =
        before->getAttrOfType<mlir::FlatSymbolRefAttr>(kScheduledFromAttr);
    if (!function || !from || from.getValue() != definition.getSymName() ||
        function.getSymName() > copy.getSymName())
      break;
  }
  mlir::Block *module = definition->getBlock();
  module->getOperations().insert(
      before ? mlir::Block::iterator(before) : module->end(), copy);
}

/// The copy of `callee` scheduled under `limits` that `call` runs, as its
/// own schedule has more pulses at once than may run at once: the one the
/// module holds by its name, or one made now and put after the definition.
/// A copy's own copy is made of the definition it was made of. Fails, with
/// an error at `call`, where the module holds a function of that name that
/// is not such a copy, or the definition cannot be scheduled again.
[[gnu::cold, gnu::noinline]] mlir::FailureOr<mlir::func::FuncOp>
copyUnderLimits(CallOp call, mlir::func::FuncOp callee,
                llvm::ArrayRef<int64_t> limits, const LaneSpreads *lanes) {
  auto module = callee->getParentOfType<mlir::ModuleOp>();
  mlir::func::FuncOp definition = callee;
  if (auto from =
          callee->getAttrOfType<mlir::FlatSymbolRefAttr>(kScheduledFromAttr)) {
    // A copy is made of its definition again, never of itself.
    auto source = module.lookupSymbol<mlir::func::FuncOp>(from);
    if (!source || source.isExternal())
      return call.emitError("calls @")
             << call.getCallee() << ", a copy made of @" << from.getValue()
             << ", which has no body in this module";
    definition = source;
  }
  // A readout holds its line for the feedback latency after it ends; in a
  // definition without one the latency changes nothing, and its copy is
  // the same for every latency.
  int64_t key[] = {limits[0], limits[1], limits[2], limits[3]};
  if (!definition
           .walk([](mlir::Operation *op) {
             return pulse::makesMeasurement(op) ? mlir::WalkResult::interrupt()
                                                : mlir::WalkResult::advance();
           })
           .wasInterrupted())
    key[3] = 0;
  limits = key;
  llvm::ArrayRef<int64_t> spreads =
      lanes ? llvm::ArrayRef<int64_t>(lanes->spreads)
            : llvm::ArrayRef<int64_t>();
  std::string name =
      copyName(definition.getSymName(), limits) + spreadName(spreads);
  auto refuse = [&]() {
    return call.emitError("calls @")
           << call.getCallee()
           << ", which has more pulses at once than may run at once, ";
  };
  if (auto found = module.lookupSymbol<mlir::func::FuncOp>(name)) {
    auto from =
        found->getAttrOfType<mlir::FlatSymbolRefAttr>(kScheduledFromAttr);
    auto stated =
        found->getAttrOfType<mlir::DenseI64ArrayAttr>(kLaneLimitsAttr);
    if (found.isExternal() || !from ||
        from.getValue() != definition.getSymName() || !stated ||
        stated.asArrayRef() != limits || !statesSpreads(found, spreads) ||
        found.getFunctionType() != definition.getFunctionType())
      return refuse() << "and the module holds a @" << name << " that is not @"
                      << definition.getSymName()
                      << " scheduled again under these limits";
    if (mlir::failed(checkPlaceable(call, found)))
      return mlir::failure();
    return found;
  }
  // On controllers whose starts are not known exactly the copy is
  // scheduled on them, every line on the grid of every cycle (a module
  // whose lines start operations on other grids makes its copies under the
  // limits in copiesForGrids).
  llvm::SmallVector<int64_t, 4> everyCycle(lanes ? lanes->owners.size() : 0, 1);
  mlir::func::FuncOp copy =
      lanes ? scheduledFor(definition, everyCycle, name, module, limits, lanes,
                           /*statesGrids=*/false)
            : scheduleCopy(definition, limits, name);
  if (!copy)
    return refuse() << "and @" << definition.getSymName()
                    << " cannot be scheduled again under the limits";
  insertCopy(definition, copy);
  return copy;
}

} // namespace

/// Whether `value`, a line or tone a definition takes, is used by more than
/// changes of a tone and the return: by a pulse, a wait, a sync or a region.
static bool usedBeyondChanges(mlir::Value value) {
  for (mlir::OpOperand &use : value.getUses()) {
    mlir::Operation *user = use.getOwner();
    if (mlir::isa<mlir::func::ReturnOp>(user))
      continue;
    if (isFrameChange(user) && use.getOperandNumber() == 0 &&
        !usedBeyondChanges(user->getResult(0)))
      continue;
    return true;
  }
  return false;
}

/// The tone argument of `body` that `change`, an op of it, changes through
/// the changes before it, or null.
static mlir::BlockArgument changedTone(mlir::Operation *change,
                                       mlir::Block &body) {
  mlir::Value tone = change->getOperand(0);
  while (mlir::Operation *def = tone.getDefiningOp()) {
    if (!isFrameChange(def))
      return {};
    tone = def->getOperand(0);
  }
  auto argument = mlir::dyn_cast<mlir::BlockArgument>(tone);
  return argument && argument.getOwner() == &body ? argument
                                                  : mlir::BlockArgument();
}

/// Whether `tone`, an argument of `body`, is a tone the definition only
/// changes, and its changes reach the return, to be handed on after the
/// call: one whose changes a call may write in place, by the definition
/// alone (tonesWrittenInPlace).
static bool onlyChanged(mlir::BlockArgument tone, mlir::Block &body) {
  if (!mlir::isa<ToneType>(tone.getType()) || tone.use_empty() ||
      usedBeyondChanges(tone))
    return false;
  for (mlir::Value value : body.getTerminator()->getOperands()) {
    if (value == tone)
      continue;
    mlir::Value back = value;
    while (mlir::Operation *def = back.getDefiningOp()) {
      if (!isFrameChange(def))
        break;
      back = def->getOperand(0);
    }
    if (back == tone)
      return true;
  }
  return false;
}

/// The tone arguments of `callee` whose changes `call` writes in place: a
/// tone no pulse of the definition plays, whose line (the one the caller
/// fetched it with) the definition does not use either, or does not take.
/// Such a change is placed as the change written out is, where its line is
/// in the program; inside the call it would wait for the call instead, or
/// hold the call back for its line.
static llvm::SmallVector<unsigned>
tonesWrittenInPlace(CallOp call, mlir::func::FuncOp callee,
                    AllocationTracer &trace) {
  llvm::SmallVector<unsigned> tones;
  mlir::Block &body = callee.getBody().front();
  if (body.getNumArguments() != call.getNumOperands())
    return tones;
  for (mlir::BlockArgument tone : body.getArguments()) {
    if (!onlyChanged(tone, body))
      continue;
    mlir::Operation *acquired = trace(call.getOperand(tone.getArgNumber()));
    if (!acquired)
      continue;
    bool lineUsed = false;
    for (mlir::BlockArgument line : body.getArguments())
      if (isLine(line.getType()) &&
          trace(call.getOperand(line.getArgNumber())) == acquired)
        lineUsed |= usedBeyondChanges(line);
    if (!lineUsed)
      tones.push_back(tone.getArgNumber());
  }
  return tones;
}

/// Writes in place, before the schedule, the changes each call in
/// `function` makes of a tone whose line its definition does not otherwise
/// use (tonesWrittenInPlace): after the call, on the tone it hands on, each
/// then placed as a change written in the program is (pulse-frame-changes),
/// where the tone's line is in the program under every schedule. A call of
/// a definition that makes nothing else is written in place whole. The call
/// of a definition that makes more runs a copy without those changes (the
/// definition itself when each of its calls writes the same ones in place).
/// A call numbered for spacing (pulse.op_id) numbers the changes from it
/// (pulse.op_local), each held back as its pulse.local_holds gives. True
/// when it wrote one.
bool writeChangesInPlace(mlir::func::FuncOp function) {
  auto module = function->getParentOfType<mlir::ModuleOp>();
  if (!module)
    return false;
  // Only a definition that changes a tone it otherwise leaves alone has
  // changes to write in place: a module without one is not walked for its
  // calls, nor are they looked up.
  auto mayWrite = [](mlir::func::FuncOp callee) {
    if (callee.isExternal() || !callee.getBody().hasOneBlock())
      return false;
    mlir::Block &body = callee.getBody().front();
    // The type first, here: most arguments are lines and numbers.
    return llvm::any_of(body.getArguments(), [&](mlir::BlockArgument tone) {
      return mlir::isa<ToneType>(tone.getType()) && onlyChanged(tone, body);
    });
  };
  if (llvm::none_of(module.getOps<mlir::func::FuncOp>(), mayWrite)) [[likely]]
    return false;
  llvm::SmallVector<CallOp> calls;
  function.walk([&](CallOp call) { calls.push_back(call); });
  if (calls.empty())
    return false;
  mlir::SymbolTable symbols(module);
  AllocationTracer trace;
  // Each call with the tones it writes in place; read before any is written,
  // while the tracer may run.
  struct Planned {
    CallOp call;
    mlir::func::FuncOp callee;
    llvm::SmallVector<unsigned> tones;
  };
  llvm::SmallVector<Planned> planned;
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<unsigned>> agreed;
  llvm::DenseSet<mlir::Operation *> disagree;
  for (CallOp call : calls) {
    auto callee =
        symbols.lookup<mlir::func::FuncOp>(call.getCalleeAttr().getAttr());
    if (!callee || callee.isExternal() || !callee.getBody().hasOneBlock())
      continue;
    // A call that states its start, and a call in an arm of a branch, stay
    // calls: the latter waits on each controller for the outcome where it
    // changes a tone, which a change written in place does not. Either runs
    // its definition with every change, so no call of that definition
    // strips it: each call written in place runs a copy.
    if (call.getStartCycles() || call->getParentOfType<mlir::scf::IfOp>())
        [[unlikely]] {
      disagree.insert(callee.getOperation());
      continue;
    }
    llvm::SmallVector<unsigned> tones =
        tonesWrittenInPlace(call, callee, trace);
    auto [known, added] = agreed.try_emplace(callee.getOperation(), tones);
    if (!added && known->second != tones)
      disagree.insert(callee.getOperation());
    if (!tones.empty())
      planned.push_back({call, callee, std::move(tones)});
  }
  if (planned.empty())
    return false;
  // A definition all of whose calls (in the module) write the same changes
  // in place loses them; else each call runs a copy without them.
  auto usesOf = [&](mlir::func::FuncOp callee) {
    size_t count = 0;
    if (auto uses = mlir::SymbolTable::getSymbolUses(callee, module))
      count = std::distance(uses->begin(), uses->end());
    return count;
  };
  llvm::DenseMap<mlir::Operation *, size_t> callsHere;
  for (CallOp call : calls)
    if (auto callee =
            symbols.lookup<mlir::func::FuncOp>(call.getCalleeAttr().getAttr()))
      ++callsHere[callee.getOperation()];
  auto i64 = mlir::IntegerType::get(function.getContext(), 64);
  // Names uniqued once, not at each copy.
  mlir::MLIRContext *context = function.getContext();
  auto idName = mlir::StringAttr::get(context, "pulse.op_id");
  auto localName = mlir::StringAttr::get(context, "pulse.op_local");
  auto holdsName = mlir::StringAttr::get(context, "pulse.local_holds");
  auto holdName = mlir::StringAttr::get(context, "pulse.hold_cycles");
  auto inPlaceName = mlir::StringAttr::get(context, "pulse.in_place");
  std::map<std::pair<mlir::Operation *, llvm::SmallVector<unsigned>>,
           mlir::func::FuncOp>
      copies;
  llvm::DenseSet<mlir::Operation *> stripped;
  llvm::SmallVector<std::pair<mlir::func::FuncOp, llvm::SmallVector<unsigned>>>
      strips;
  // `callee` without the changes of `tones`: each change's uses take the
  // tone it changes.
  auto strip = [](mlir::func::FuncOp callee, llvm::ArrayRef<unsigned> tones) {
    mlir::Block &body = callee.getBody().front();
    llvm::SmallVector<mlir::Operation *> changes;
    for (mlir::Operation &op : body.without_terminator())
      if (isFrameChange(&op))
        if (mlir::BlockArgument tone = changedTone(&op, body);
            tone && llvm::is_contained(tones, tone.getArgNumber()))
          changes.push_back(&op);
    for (mlir::Operation *change : llvm::reverse(changes)) {
      change->getResult(0).replaceAllUsesWith(change->getOperand(0));
      change->erase();
    }
  };
  bool wrote = false;
  for (Planned &plan : planned) {
    CallOp call = plan.call;
    mlir::func::FuncOp callee = plan.callee;
    mlir::Block &body = callee.getBody().front();
    // What to write: the changes of those tones and the values they read
    // that the definition computes, in the definition's order.
    llvm::SetVector<mlir::Operation *> needed;
    llvm::SmallVector<mlir::Operation *> work;
    for (mlir::Operation &op : body.without_terminator())
      if (isFrameChange(&op))
        if (mlir::BlockArgument tone = changedTone(&op, body);
            tone && llvm::is_contained(plan.tones, tone.getArgNumber()))
          work.push_back(&op);
    while (!work.empty()) {
      mlir::Operation *op = work.pop_back_val();
      if (!needed.insert(op))
        continue;
      for (mlir::Value operand : op->getOperands())
        if (mlir::Operation *def = operand.getDefiningOp();
            def && def->getBlock() == &body)
          work.push_back(def);
    }
    // Whole: nothing but these changes and what they read.
    bool whole =
        llvm::all_of(body.without_terminator(), [&](mlir::Operation &op) {
          return needed.contains(&op) ||
                 (!isTimedOnLine(op) && !isFrameChange(&op) &&
                  op.getNumRegions() == 0 &&
                  !mlir::isa<SyncOp, ReadoutOp, CallOp, mlir::func::CallOp>(
                      op));
        });
    auto first = call->getAttrOfType<mlir::IntegerAttr>(idName);
    auto holds = call->getAttrOfType<mlir::DenseI64ArrayAttr>(holdsName);
    mlir::IRMapping mapping;
    for (auto [argument, operand] :
         llvm::zip(body.getArguments(), call.getOperands()))
      mapping.map(argument, operand);
    auto returned = body.getTerminator()->getOperands();
    if (!whole) {
      // The call goes on first, handing the tones on unchanged.
      for (auto [index, value] : llvm::enumerate(returned)) {
        mlir::Value back = value;
        while (mlir::Operation *def = back.getDefiningOp()) {
          if (!isFrameChange(def))
            break;
          back = def->getOperand(0);
        }
        if (auto tone = mlir::dyn_cast<mlir::BlockArgument>(back);
            tone && tone.getOwner() == &body &&
            llvm::is_contained(plan.tones, tone.getArgNumber()))
          mapping.map(tone, call.getResult(index));
      }
    }
    mlir::OpBuilder builder(call);
    if (!whole)
      builder.setInsertionPointAfter(call);
    llvm::SmallPtrSet<mlir::Operation *, 8> made;
    for (mlir::Operation &op : body.without_terminator()) {
      if (!whole && !needed.contains(&op))
        continue;
      mlir::Operation *copy = builder.clone(op, mapping);
      made.insert(copy);
      if (!isFrameChange(copy))
        continue;
      calls::setTiming(copy, std::nullopt, std::nullopt, {});
      copy->removeAttr(holdName);
      auto local = copy->getAttrOfType<mlir::IntegerAttr>(localName);
      copy->removeAttr(localName);
      if (!first || !local)
        continue;
      copy->setAttr(
          idName, mlir::IntegerAttr::get(i64, first.getInt() + local.getInt()));
      // Numbered among the call's operations, though not held with them.
      copy->setAttr(inPlaceName, mlir::UnitAttr::get(context));
      if (holds && local.getInt() < static_cast<int64_t>(holds.size()) &&
          holds[local.getInt()] > 0)
        copy->setAttr(holdName,
                      mlir::IntegerAttr::get(i64, holds[local.getInt()]));
    }
    if (whole) {
      for (auto [result, value] : llvm::zip(call.getResults(), returned))
        result.replaceAllUsesWith(mapping.lookupOrDefault(value));
      call.erase();
      wrote = true;
      continue;
    }
    // The call is held back as far as what it keeps needs, no longer for
    // the changes written out of it.
    if (holds) {
      int64_t kept = 0;
      for (mlir::Operation &op : body.without_terminator())
        if (!needed.contains(&op) || !isFrameChange(&op))
          if (auto local = op.getAttrOfType<mlir::IntegerAttr>(localName);
              local && local.getInt() < static_cast<int64_t>(holds.size()))
            kept = std::max(kept, holds[local.getInt()]);
      if (kept > 0)
        call->setAttr(holdName, mlir::IntegerAttr::get(i64, kept));
      else
        call->removeAttr(holdName);
    }
    // What follows the call takes the changed tones.
    for (auto [index, value] : llvm::enumerate(returned)) {
      mlir::Value changed = mapping.lookupOrNull(value);
      mlir::Value result = call.getResult(index);
      if (!changed || changed == result)
        continue;
      result.replaceUsesWithIf(changed, [&](mlir::OpOperand &use) {
        return !made.contains(use.getOwner());
      });
    }
    // The call runs the definition without those changes.
    mlir::Operation *key = callee.getOperation();
    if (!disagree.contains(key) && usesOf(callee) == callsHere[key]) {
      // Taken out once every call has written them (below).
      if (stripped.insert(key).second)
        strips.push_back({callee, plan.tones});
    } else {
      mlir::func::FuncOp &copy = copies[{key, plan.tones}];
      if (!copy) {
        copy = callee.clone();
        copy.setPrivate();
        symbols.insert(copy, std::next(mlir::Block::iterator(callee)));
        strip(copy, plan.tones);
      }
      call.setCalleeAttr(mlir::FlatSymbolRefAttr::get(copy.getSymNameAttr()));
    }
    wrote = true;
  }
  for (auto &[callee, tones] : strips)
    strip(callee, tones);
  return wrote;
}

/// For each result of `runner`, the place among the line and tone
/// arguments of the readout line whose readout makes it, else -1.
static mlir::DenseI64ArrayAttr readersOf(mlir::func::FuncOp runner) {
  llvm::SmallVector<int64_t> places(runner.getNumArguments(), -1);
  int64_t place = 0;
  for (auto [index, type] : llvm::enumerate(runner.getArgumentTypes()))
    if (isLineOrTone(type))
      places[index] = place++;
  llvm::SmallVector<int64_t> readers;
  for (mlir::Value value :
       runner.getBody().front().getTerminator()->getOperands()) {
    int64_t reader = -1;
    auto producer = value.getDefiningOp<MeasurementProducer>();
    if (mlir::Value line =
            producer ? producer.getReadoutLine() : mlir::Value()) {
      while (mlir::Value before = linearPredecessor(line))
        line = before;
      auto argument = mlir::dyn_cast<mlir::BlockArgument>(line);
      if (argument && argument.getOwner() == &runner.getBody().front())
        reader = places[argument.getArgNumber()];
    }
    readers.push_back(reader);
  }
  return mlir::DenseI64ArrayAttr::get(runner.getContext(), readers);
}

/// Wraps every pulse.call of `function` in a pulse.schedule_block that
/// states its definition's footprint (measured once per definition with
/// `writeShape`, the schedule passes' own, and on a control system with
/// delayed lines once per definition and delays of the lines and tones a
/// call is given, or at each call of one that holds a readout under
/// readout delays) and holds the call alone. Under
/// resource limits, `laneLimits` (drives, readouts, switch penalty), a call
/// whose definition has more pulses at once than may run at once is made
/// to run the definition's copy under the limits (copyUnderLimits). With
/// `readoutDelays` (a readout line's record is ready later than its readout
/// ends, by qudit or by the controller that reads it), the footprint of a
/// function that returns a measurement is measured at each call, on the
/// call's own lines, on the function the call runs, and the wrapper states
/// which of its inputs reads each measurement (kCallReadersAttr). Fails,
/// with an error, at a call the passes do not place. `held` is set when a
/// wrapper is held back whole (pulse.hold_cycles), and left as it is
/// otherwise.
mlir::LogicalResult
wrapCalls(mlir::func::FuncOp function,
          llvm::function_ref<void(ScheduleBlockOp)> writeShape,
          llvm::ArrayRef<int64_t> laneLimits, bool readoutDelays,
          bool uncertain, bool &held) {
  llvm::SmallVector<CallOp> calls;
  function.walk([&](CallOp call) { calls.push_back(call); });
  if (calls.empty())
    return mlir::success();
  auto module = function->getParentOfType<mlir::ModuleOp>();
  // Under the limits on controllers whose starts are not known exactly, a
  // copy under the limits is made for the controllers of each call's lines.
  std::optional<Controllers> controllers;
  AllocationTracer trace;
  if (uncertain && !laneLimits.empty() && module) [[unlikely]]
    controllers.emplace(module);
  llvm::DenseMap<mlir::Operation *, Footprint> footprints;
  // On delayed lines a tone's offsets are as played on the call's own
  // lines. A footprint is kept per function run and per the delays of the
  // call's line and tone arguments (a definition fetches no line of its
  // own, checkPlaceable), and measured again only for delays not seen yet.
  const bool delayed = linesDelayed(module);
  std::optional<ClockAttributes> clocks;
  std::optional<LineDelays> lineDelays;
  if (delayed) [[unlikely]] {
    clocks.emplace(module);
    lineDelays.emplace(*clocks);
  }
  using DelayKey = std::pair<mlir::Operation *, llvm::SmallVector<int64_t, 4>>;
  std::map<DelayKey, Footprint> byDelays;
  llvm::SmallVector<int64_t, 4> argumentDelays;
  // By the function a call runs, the delays of the last call that ran it.
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<int64_t, 4>> lastDelays;
  // By a line or tone a wrapper hands on, its line's delay.
  llvm::DenseMap<mlir::Value, int64_t> handedDelays;
  // By the function a call runs, whether it holds a readout.
  llvm::DenseMap<mlir::Operation *, bool> reads;
  auto reading = [&](mlir::func::FuncOp runner) {
    auto [known, added] = reads.try_emplace(runner.getOperation(), false);
    if (added)
      known->second = holdsReadout(runner);
    return known->second;
  };
  // By the function a call names, the function it runs: that function, or
  // its copy under the limits.
  llvm::DenseMap<mlir::Operation *, mlir::func::FuncOp> runs;
  mlir::UnitAttr unit = mlir::UnitAttr::get(function.getContext());
  mlir::StringAttr lengthName, inName, outName, sourceName, pulsesName,
      proxyName;
  // The functions the calls name, in one table of the module: a lookup in
  // the module itself walks it, for each call.
  std::optional<mlir::SymbolTable> symbols;
  if (module)
    symbols.emplace(module);
  for (CallOp call : calls) {
    if (call.getStartCycles())
      return call.emitError(
                 "this pulse.call states its start already; the schedule "
                 "passes place a call that states none (@")
             << call.getCallee() << ")";
    auto callee = symbols ? symbols->lookup<mlir::func::FuncOp>(
                                call.getCalleeAttr().getAttr())
                          : mlir::func::FuncOp();
    if (!callee || callee.isExternal())
      return call.emitError("calls @")
             << call.getCallee() << ", which has no body in this module";
    auto [known, first] = runs.try_emplace(callee.getOperation(), callee);
    std::optional<LaneSpreads> lanes;
    if (controllers) [[unlikely]]
      if (LaneSpreads found = laneSpreadsOf(call, *controllers, trace);
          !found.spreads.empty())
        lanes = std::move(found);
    // Whether footprints[runner] is measured at this call, on its lines.
    bool measured = first;
    if (first) {
      if (mlir::failed(checkPlaceable(call, callee)))
        return mlir::failure();
      Footprint own = footprintOf(call, callee, writeShape);
      if (!laneLimits.empty() &&
          !fitsLimits(
              mlir::cast<mlir::DenseI64ArrayAttr>(own.pulses).asArrayRef(),
              laneLimits)) [[unlikely]] {
        mlir::FailureOr<mlir::func::FuncOp> copy = copyUnderLimits(
            call, callee, laneLimits, lanes ? &*lanes : nullptr);
        if (mlir::failed(copy))
          return mlir::failure();
        known->second = *copy;
        own = footprintOf(call, *copy, writeShape);
      }
      footprints[known->second] = own;
    }
    mlir::func::FuncOp runner = known->second;
    if (!first && controllers && runner != callee) [[unlikely]] {
      // The copy for this call's controllers, made or found by its name.
      mlir::FailureOr<mlir::func::FuncOp> copy =
          copyUnderLimits(call, callee, laneLimits, lanes ? &*lanes : nullptr);
      if (mlir::failed(copy))
        return mlir::failure();
      runner = *copy;
      if (!footprints.count(runner)) {
        footprints[runner] = footprintOf(call, runner, writeShape);
        measured = true;
      }
    }
    // The delays of the call's line and tone arguments, where its footprint
    // is kept by them.
    argumentDelays.clear();
    if (!first && readoutDelays && returnsRecord(runner)) [[unlikely]] {
      footprints[runner] = footprintOf(call, runner, writeShape);
    } else if (delayed && readoutDelays && reading(runner)) [[unlikely]] {
      // A readout's line is free after the latency of the controller that
      // reads it, which the delays do not tell: measured at each call.
      if (!first)
        footprints[runner] = footprintOf(call, runner, writeShape);
    } else if (delayed) [[unlikely]] {
      for (mlir::Value argument : call.getArgs())
        if (isLineOrTone(argument.getType())) {
          auto handed = handedDelays.find(argument);
          argumentDelays.push_back(handed != handedDelays.end()
                                       ? handed->second
                                       : lineDelays->ofLine(argument));
        }
      // footprints[runner] holds the footprint of the delays of the last
      // call that ran it: the same delays keep it.
      auto [last, firstRun] =
          lastDelays.try_emplace(runner.getOperation(), argumentDelays);
      if (firstRun || measured || last->second != argumentDelays) {
        auto [kept, added] = byDelays.try_emplace(
            DelayKey{runner.getOperation(), argumentDelays});
        if (added)
          kept->second = measured ? footprints[runner]
                                  : footprintOf(call, runner, writeShape);
        footprints[runner] = kept->second;
        last->second = argumentDelays;
      }
    }
    if (runner != callee) [[unlikely]]
      call.setCalleeAttr(mlir::FlatSymbolRefAttr::get(function.getContext(),
                                                      runner.getSymName()));
    Footprint &footprint = footprints.find(runner)->second;

    mlir::Location loc = call.getLoc();
    mlir::OpBuilder builder(call);
    llvm::SmallVector<mlir::Value> inputs;
    llvm::SmallVector<unsigned> places;
    for (auto [index, argument] : llvm::enumerate(call.getArgs()))
      if (isLineOrTone(argument.getType())) {
        inputs.push_back(argument);
        places.push_back(static_cast<unsigned>(index));
      }
    auto block = ScheduleBlockOp::create(
        builder, loc, call.getResultTypes(), SchedulePolicy::ASAP, inputs,
        mlir::StringAttr(), /*start_cycles=*/{}, /*duration_cycles=*/{},
        /*period_cycles=*/{});
    auto *inner = new mlir::Block;
    block.getBody().push_back(inner);
    call->replaceAllUsesWith(block->getResults());
    call->moveBefore(inner, inner->end());
    for (unsigned place : places)
      call->setOperand(
          place, inner->addArgument(call->getOperand(place).getType(), loc));
    mlir::OpBuilder inside = mlir::OpBuilder::atBlockEnd(inner);
    YieldOp::create(inside, loc, call->getResults());
    // A line or tone the wrapper hands on continues one the call is given
    // (linearPredecessor): it has that one's delay, found without tracing
    // it back again at the next call.
    if (!argumentDelays.empty()) [[unlikely]]
      for (auto [result, handed] :
           llvm::zip(call->getResults(), block->getResults()))
        if (isLineOrTone(handed.getType()))
          if (auto given = mlir::dyn_cast_if_present<mlir::BlockArgument>(
                  linearPredecessor(result));
              given && given.getOwner() == inner)
            handedDelays[handed] = argumentDelays[given.getArgNumber()];
    // The block is new: its attributes are the footprint's, stated as one
    // dictionary made once per footprint, its names uniqued once.
    if (!footprint.stated) {
      if (!lengthName) {
        mlir::MLIRContext *context = function.getContext();
        lengthName = mlir::StringAttr::get(context, "length_cycles");
        inName = mlir::StringAttr::get(context, "in_offset_cycles");
        outName = mlir::StringAttr::get(context, "out_offset_cycles");
        sourceName = mlir::StringAttr::get(context, "out_source");
        pulsesName = mlir::StringAttr::get(context, kCallPulsesAttr);
        proxyName = mlir::StringAttr::get(context, kCallProxyAttr);
      }
      footprint.stated = mlir::DictionaryAttr::get(
          function.getContext(), {{lengthName, footprint.length},
                                  {inName, footprint.in},
                                  {outName, footprint.out},
                                  {sourceName, footprint.source},
                                  {pulsesName, footprint.pulses},
                                  {proxyName, unit}});
    }
    block->setDiscardableAttrs(footprint.stated);
    // Held back whole by spacing for an update bus (holdOf). A call that
    // states no attribute of its own (one of a loaded module or a kernel
    // without spacing) is not searched for it by name.
    if (mlir::DictionaryAttr own = call->getDiscardableAttrDictionary();
        !own.empty()) [[unlikely]] {
      if (mlir::Attribute hold = own.get("pulse.hold_cycles")) {
        block->setAttr("pulse.hold_cycles", hold);
        held = true;
      }
    }
    if (readoutDelays && returnsRecord(runner)) [[unlikely]]
      block->setAttr(kCallReadersAttr, readersOf(runner));
  }
  return mlir::success();
}

/// Takes the wrapper `block` away: its call stays where the block was
/// placed, for as long as its definition lasts.
void unwrapCall(ScheduleBlockOp block) {
  mlir::Block &body = block.getBody().front();
  auto call = mlir::cast<CallOp>(body.front());
  if (std::optional<int64_t> start = calls::startCycles(block)) {
    auto length = block->getAttrOfType<mlir::IntegerAttr>(kCallLengthAttr);
    if (!length) [[likely]]
      length = block->getAttrOfType<mlir::IntegerAttr>("length_cycles");
    call.setStartCycles(*start);
    call.setDurationCycles(length.getInt());
    call.setPeriodCycles(calls::periodCycles(block));
  }
  mlir::Operation *yield = body.getTerminator();
  llvm::SmallVector<mlir::Value> results(yield->getOperands());
  yield->erase();
  mlir::IRRewriter rewriter(block.getContext());
  // Its operands are its inputs, the op's one operand group.
  rewriter.inlineBlockBefore(&body, block, block->getOperands());
  rewriter.replaceOp(block, results);
}

namespace {

/// Per line argument of a function a call runs, where the first operation
/// on it starts and where the last ends, in the function's own time (the
/// loops around an operation at their first and last rounds).
using Spans = llvm::DenseMap<unsigned, std::pair<int64_t, int64_t>>;
using SpanCache = llvm::DenseMap<mlir::Operation *, Spans>;

/// The argument of `callee` that `value` continues, or -1.
int rootArgument(mlir::func::FuncOp callee, mlir::Value value) {
  while (mlir::Value before = linearPredecessor(value))
    value = before;
  auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
  return argument && argument.getOwner() == &callee.getBody().front()
             ? static_cast<int>(argument.getArgNumber())
             : -1;
}

const Spans &spansOf(mlir::func::FuncOp callee, mlir::ModuleOp module,
                     SpanCache &known) {
  if (auto found = known.find(callee); found != known.end())
    return found->second;
  // Entered before its calls are followed: a function that runs back into
  // itself (pulse-verify refuses it) finds itself here, with no span.
  known.try_emplace(callee);
  Spans spans;
  auto note = [&](mlir::Value line, int64_t first, int64_t last) {
    int arg = rootArgument(callee, line);
    if (arg < 0)
      return;
    auto [it, fresh] =
        spans.try_emplace(static_cast<unsigned>(arg), first, last);
    if (!fresh) {
      it->second.first = std::min(it->second.first, first);
      it->second.second = std::max(it->second.second, last);
    }
  };
  callee.walk([&](mlir::Operation *op) {
    auto call = mlir::dyn_cast<CallOp>(op);
    if (!call && !isTimedOnLine(op))
      return;
    std::optional<int64_t> start =
        call ? call.getStartCycles() : calls::startCycles(op);
    std::optional<int64_t> duration =
        call ? call.getDurationCycles() : calls::durationCycles(op);
    llvm::ArrayRef<int64_t> periods =
        call ? call.getPeriodCycles() : calls::periodCycles(op);
    if (!start || !duration)
      return;
    int64_t later = 0;
    for (auto [loop, period] : llvm::zip(enclosingLoops(op, callee), periods)) {
      int64_t trips = constantTripCount(loop).value_or(1);
      if (trips <= 0)
        return;
      later += (trips - 1) * period;
    }
    if (!call)
      return note(op->getOperand(0), *start, *start + *duration + later);
    auto target = module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr());
    if (!target || target.isExternal())
      return;
    // A copy: following a call inside may grow the cache.
    Spans below = spansOf(target, module, known);
    for (auto [index, argument] : llvm::enumerate(call.getArgs()))
      if (auto span = below.find(static_cast<unsigned>(index));
          span != below.end())
        note(argument, *start + span->second.first,
             *start + span->second.second + later);
  });
  // A sync holds each of its lines until the latest of them is free, so a
  // line the function only syncs is held from the first sync it is in to
  // the last: the caller's operations on it wait as they would for the
  // sync written where the call is.
  llvm::DenseMap<mlir::Value, int64_t> free;
  for (mlir::Operation &op : callee.getBody().front()) {
    if (isTimedOnLine(op)) {
      std::optional<int64_t> start = calls::startCycles(&op);
      std::optional<int64_t> duration = calls::durationCycles(&op);
      if (start && duration)
        free[op.getResult(0)] = *start + *duration;
    } else if (mlir::isa<SyncOp>(op)) {
      int64_t at = 0;
      for (mlir::Value line : op.getOperands())
        at = std::max(at, free.lookup(line));
      for (mlir::Value line : op.getOperands())
        note(line, at, at);
      for (mlir::Value line : op.getResults())
        free[line] = at;
    }
  }
  return known[callee] = std::move(spans);
}

/// A drive line and tone a function a call runs drives on (the places of
/// its two arguments), and where its first drive on them starts and its
/// last ends.
struct Driven {
  unsigned line, tone;
  int64_t first, last;
};

llvm::SmallVector<Driven, 2> drivenBy(mlir::func::FuncOp callee) {
  llvm::SmallVector<Driven, 2> driven;
  callee.walk([&](DriveOp drive) {
    std::optional<int64_t> start = calls::startCycles(drive);
    std::optional<int64_t> duration = calls::durationCycles(drive);
    int line = rootArgument(callee, drive->getOperand(0));
    int tone = rootArgument(callee, drive->getOperand(2));
    if (!start || !duration || line < 0 || tone < 0)
      return;
    for (Driven &known : driven)
      if (known.line == static_cast<unsigned>(line)) {
        known.first = std::min(known.first, *start);
        known.last = std::max(known.last, *start + *duration);
        return;
      }
    driven.push_back({static_cast<unsigned>(line), static_cast<unsigned>(tone),
                      *start, *start + *duration});
  });
  return driven;
}

/// A readout, or a probe with acquisitions, whose measurements a function
/// a call runs returns: the readout or probe (the anchor), the places of its
/// line and tone arguments, where it starts and ends on its line, and each
/// op that makes a returned measurement (the readout itself, or each
/// acquisition) with the places of the results it is returned as (one
/// measurement may be returned more than once).
struct Read {
  mlir::Operation *op;
  unsigned line, tone;
  llvm::SmallVector<
      std::pair<mlir::Operation *, llvm::SmallVector<unsigned, 1>>, 1>
      made;
  int64_t start, end;
};

/// The readouts whose measurements `callee` returns, by line and start.
llvm::SmallVector<Read, 1> readsOf(mlir::func::FuncOp callee) {
  llvm::SmallVector<Read, 1> reads;
  if (!returnsRecord(callee))
    return reads;
  for (auto [index, handed] : llvm::enumerate(
           callee.getBody().front().getTerminator()->getOperands())) {
    auto producer = handed.getDefiningOp<MeasurementProducer>();
    if (!producer || handed != producer.getMeasurement())
      continue;
    mlir::Operation *anchor = producer.getAnchor();
    auto place = static_cast<unsigned>(index);
    // A readout or probe returned again is stood in for once, for every
    // place.
    if (Read *known = llvm::find_if(
            reads, [&](const Read &read) { return read.op == anchor; });
        known != reads.end()) {
      auto made = llvm::find_if(known->made, [&](const auto &entry) {
        return entry.first == producer.getOperation();
      });
      if (made != known->made.end())
        made->second.push_back(place);
      else
        known->made.push_back({producer.getOperation(), {place}});
      continue;
    }
    std::optional<int64_t> start = calls::startCycles(anchor);
    std::optional<int64_t> duration = calls::durationCycles(anchor);
    int line = rootArgument(callee, anchor->getOperand(0));
    int tone = rootArgument(callee, anchor->getOperand(2));
    if (!start || !duration || line < 0 || tone < 0)
      continue;
    Read read{
        anchor, static_cast<unsigned>(line), static_cast<unsigned>(tone), {},
        *start, *start + *duration};
    read.made.push_back({producer.getOperation(), {place}});
    reads.push_back(std::move(read));
  }
  llvm::sort(reads, [](const Read &a, const Read &b) {
    return std::tie(a.line, a.start) < std::tie(b.line, b.start);
  });
  return reads;
}

/// Replaces `call` by what the pass that places frame changes sees of it: on
/// a line its definition drives on, one drive from its first drive's start
/// to its last one's end at the tone it drives with, and waits where the
/// definition holds the line before and after; on a line it reads out on and
/// returns the measurement of, those readouts at their places, with waits
/// where the definition holds the line between them; a wait on any other
/// line it has operations on; a tone it neither drives with nor reads out
/// at for a returned measurement passes through. A call that states no
/// start passes everything through. Fails, silently, for a call whose
/// results are not the lines and tones it takes and the measurements of
/// its readouts (standInForCalls reports it for a call that returns a
/// measurement).
mlir::LogicalResult standIn(CallOp call, const Spans &spans,
                            llvm::ArrayRef<Driven> driven,
                            llvm::ArrayRef<Read> reads) {
  std::optional<int64_t> start = call.getStartCycles();
  mlir::OpBuilder builder(call);
  mlir::Location loc = call.getLoc();
  mlir::MLIRContext *context = call.getContext();
  auto timed = [&](mlir::Operation *op, int64_t from, int64_t to) {
    calls::setTiming(op, *start + from, to - from, call.getPeriodCycles());
  };
  auto wait = [&](mlir::Value line, int64_t from, int64_t to) {
    mlir::Value count =
        mlir::arith::ConstantIntOp::create(builder, loc, to - from, 64);
    mlir::Value length = DurationFromIntOp::create(
        builder, loc, DurationType::get(context), count);
    auto made = WaitOp::create(builder, loc, line.getType(), line, length);
    timed(made, from, to);
    return made->getResult(0);
  };
  llvm::DenseMap<unsigned, mlir::Value> standing;
  if (start)
    for (const Driven &drive : driven) {
      if (drive.last <= drive.first || drive.line >= call.getArgs().size() ||
          drive.tone >= call.getArgs().size())
        continue;
      mlir::Value line = call.getArgs()[drive.line];
      mlir::Value tone = call.getArgs()[drive.tone];
      auto span = spans.find(drive.line);
      if (span != spans.end() && span->second.first < drive.first)
        line = wait(line, span->second.first, drive.first);
      mlir::Value cycles = mlir::arith::ConstantIntOp::create(
          builder, loc, drive.last - drive.first, 64);
      mlir::Value zero = mlir::arith::ConstantFloatOp::create(
          builder, loc, mlir::Float64Type::get(context), llvm::APFloat(0.0));
      mlir::OperationState shape(loc, "pulse.square");
      shape.addOperands({cycles, zero, zero});
      shape.addTypes({WaveformType::get(context)});
      mlir::Value waveform = builder.create(shape)->getResult(0);
      mlir::OperationState state(loc, "pulse.drive");
      state.addOperands({line, waveform, tone});
      state.addTypes({line.getType(), tone.getType()});
      mlir::Operation *made = builder.create(state);
      timed(made, drive.first, drive.last);
      line = made->getResult(0);
      standing[drive.tone] = made->getResult(1);
      if (span != spans.end() && span->second.second > drive.last)
        line = wait(line, drive.last, span->second.second);
      standing[drive.line] = line;
    }
  llvm::DenseMap<unsigned, mlir::Value> records;
  if (!reads.empty()) [[unlikely]] {
    if (!start)
      return mlir::failure();
    for (size_t first = 0; first < reads.size();) {
      unsigned place = reads[first].line;
      if (place >= call.getArgs().size())
        return mlir::failure();
      mlir::Value line = call.getArgs()[place];
      auto span = spans.find(place);
      int64_t at =
          span != spans.end() ? span->second.first : reads[first].start;
      for (; first < reads.size() && reads[first].line == place; ++first) {
        const Read &read = reads[first];
        if (read.tone >= call.getArgs().size() || read.start < at)
          return mlir::failure();
        if (read.start > at)
          line = wait(line, at, read.start);
        mlir::Value tone = standing.lookup(read.tone);
        if (!tone)
          tone = call.getArgs()[read.tone];
        mlir::Value cycles = mlir::arith::ConstantIntOp::create(
            builder, loc, read.end - read.start, 64);
        mlir::Value zero = mlir::arith::ConstantFloatOp::create(
            builder, loc, mlir::Float64Type::get(context), llvm::APFloat(0.0));
        mlir::OperationState shape(loc, "pulse.square");
        shape.addOperands({cycles, zero, zero});
        shape.addTypes({WaveformType::get(context)});
        mlir::IRMapping mapping;
        mapping.map(read.op->getOperand(0), line);
        mapping.map(read.op->getOperand(1),
                    builder.create(shape)->getResult(0));
        mapping.map(read.op->getOperand(2), tone);
        mlir::Operation *made = builder.clone(*read.op, mapping);
        timed(made, read.start, read.end);
        line = made->getResult(0);
        standing[read.tone] = made->getResult(1);
        for (const auto &[producer, places] : read.made) {
          mlir::Value measurement = made->getResult(2);
          if (auto acquire = mlir::dyn_cast<AcquireOp>(producer)) {
            // The acquisition at its window: its offset and the length of
            // its weights as constants, its discriminator's numbers 0.
            auto window = acquire.getWindowStartCycles();
            auto end = acquire.getWindowEndCycles();
            if (!window || !end)
              return mlir::failure();
            mlir::Value offset =
                mlir::arith::ConstantIntOp::create(builder, loc, *window, 64);
            mlir::Value length = mlir::arith::ConstantIntOp::create(
                builder, loc, std::max<int64_t>(*end - *window, 1), 64);
            mlir::Value zero = mlir::arith::ConstantFloatOp::create(
                builder, loc, mlir::Float64Type::get(context),
                llvm::APFloat(0.0));
            mlir::OperationState weights(loc, "pulse.square");
            weights.addOperands({length, zero, zero});
            weights.addTypes({WaveformType::get(context)});
            llvm::SmallVector<mlir::Value> levels(acquire.getLevels().size(),
                                                  zero);
            measurement =
                AcquireOp::create(builder, loc, MeasurementType::get(context),
                                  made->getResult(2), offset,
                                  builder.create(weights)->getResult(0), levels)
                    .getResult();
          }
          for (unsigned result : places)
            records[result] = measurement;
        }
        at = read.end;
      }
      if (span != spans.end() && span->second.second > at)
        line = wait(line, at, span->second.second);
      standing[place] = line;
    }
  }
  // A call's k-th result of a type continues its k-th operand of that type.
  llvm::DenseMap<mlir::Type, llvm::SmallVector<unsigned, 2>> operandsOf;
  for (auto [index, arg] : llvm::enumerate(call.getArgs()))
    operandsOf[arg.getType()].push_back(static_cast<unsigned>(index));
  llvm::DenseMap<mlir::Type, size_t> rankOf;
  llvm::SmallVector<mlir::Value> results;
  for (mlir::OpResult result : call->getResults()) {
    if (mlir::isa<MeasurementType>(result.getType())) [[unlikely]] {
      mlir::Value record = records.lookup(result.getResultNumber());
      if (!record)
        return mlir::failure();
      results.push_back(record);
      continue;
    }
    auto &operands = operandsOf[result.getType()];
    size_t rank = rankOf[result.getType()]++;
    if (!isLineOrTone(result.getType()) || rank >= operands.size())
      return mlir::failure();
    unsigned arg = operands[rank];
    mlir::Value value = call.getArgs()[arg];
    if (auto made = standing.find(arg); made != standing.end()) {
      results.push_back(made->second);
      continue;
    }
    auto span = spans.find(arg);
    if (start && isLine(value.getType()) && span != spans.end() &&
        span->second.second > span->second.first)
      value = wait(value, span->second.first, span->second.second);
    results.push_back(value);
  }
  call->replaceAllUsesWith(results);
  call->erase();
  return mlir::success();
}

} // namespace

/// In `standing`, a copy of a module with calls: each call of a function
/// that is not itself called is replaced by what stands for it on its lines
/// and tones (standIn), and the definitions are taken out. For the
/// pass that places frame changes, which then sees where each tone is free
/// without the definitions' operations. False where a call cannot be stood
/// in for; a failure, with an error, where that call returns a measurement:
/// without its readout, a phase or frequency change that a branch on the
/// measurement makes would be placed before the measurement exists.
mlir::FailureOr<bool> standInForCalls(mlir::ModuleOp standing) {
  SpanCache spans;
  llvm::SmallVector<CallOp> calls;
  llvm::SetVector<mlir::Operation *> callees;
  standing.walk([&](CallOp call) {
    calls.push_back(call);
    if (auto target =
            standing.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr()))
      callees.insert(target);
  });
  // A copy, and a definition no call runs any more as its copy runs
  // instead, are no programs either.
  for (auto function : standing.getOps<mlir::func::FuncOp>())
    if (auto from = function->getAttrOfType<mlir::FlatSymbolRefAttr>(
            kScheduledFromAttr)) [[unlikely]] {
      callees.insert(function);
      if (auto source = standing.lookupSymbol<mlir::func::FuncOp>(from))
        callees.insert(source);
    }
  struct Pulses {
    llvm::SmallVector<Driven, 2> driven;
    llvm::SmallVector<Read, 1> reads;
  };
  llvm::DenseMap<mlir::Operation *, Pulses> pulses;
  for (CallOp call : calls) {
    auto target =
        standing.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr());
    if (!target || target.isExternal())
      return false;
    if (callees.contains(call->getParentOfType<mlir::func::FuncOp>()))
      continue;
    auto [found, fresh] = pulses.try_emplace(target.getOperation());
    if (fresh)
      found->second = {drivenBy(target), readsOf(target)};
    if (mlir::failed(standIn(call, spansOf(target, standing, spans),
                             found->second.driven, found->second.reads))) {
      // A call that is not placed is refused by pulse-verify.
      if (!returnsRecord(target) || !call.getStartCycles())
        return false;
      return call.emitError("the phase and frequency changes around this "
                            "pulse.call of @")
             << call.getCallee()
             << " cannot be placed: it returns a measurement, and its "
                "readouts cannot be stood in for where it is placed";
    }
  }
  for (mlir::Operation *callee : callees)
    callee->erase();
  return true;
}

namespace {

/// Per line argument of a definition, in their order, the grid of the line
/// a call gives for it.
using Grids = llvm::SmallVector<int64_t, 4>;

/// The place of each argument of `callee` among its line arguments; -1 for
/// an argument that is not a line.
llvm::SmallVector<int, 8> lineRanks(mlir::func::FuncOp callee) {
  llvm::SmallVector<int, 8> ranks;
  int rank = 0;
  for (mlir::Type type : callee.getArgumentTypes())
    ranks.push_back(isLine(type) ? rank++ : -1);
  return ranks;
}

/// The grid of the line `line` of `callee` is a version of, on lines on
/// `grids` (by line argument); 0 for a value that continues no line
/// argument.
int64_t gridOfLine(mlir::func::FuncOp callee, llvm::ArrayRef<int> ranks,
                   llvm::ArrayRef<int64_t> grids, mlir::Value line) {
  int argument = rootArgument(callee, line);
  if (argument < 0 || ranks[argument] < 0 ||
      static_cast<size_t>(ranks[argument]) >= grids.size())
    return 0;
  return grids[ranks[argument]];
}

/// The instant of each sync of `callee` on lines on `grids`, in the
/// function's own time: where the latest of its lines is free, on the least
/// common multiple of their grids, as a sync written in place is placed.
/// Also, by sync, the instant without that rounding.
void syncInstants(
    mlir::func::FuncOp callee, llvm::ArrayRef<int64_t> grids,
    llvm::DenseMap<mlir::Operation *, std::pair<int64_t, int64_t>> &instants) {
  llvm::SmallVector<int, 8> ranks = lineRanks(callee);
  llvm::DenseMap<mlir::Value, int64_t> free;
  for (mlir::Operation &op : callee.getBody().front()) {
    if (isTimedOnLine(op)) {
      std::optional<int64_t> start = calls::startCycles(&op);
      std::optional<int64_t> duration = calls::durationCycles(&op);
      if (start && duration)
        free[op.getResult(0)] = *start + *duration;
    } else if (auto sync = mlir::dyn_cast<SyncOp>(op)) {
      int64_t at = 0, step = 1;
      for (mlir::Value line : sync.getLines()) {
        at = std::max(at, free.lookup(line));
        if (int64_t each = gridOfLine(callee, ranks, grids, line))
          step = std::lcm(step, each);
      }
      int64_t placed = LineGrid::roundUp(at, step);
      instants[sync] = {placed, at};
      for (mlir::Value line : sync.getResults())
        free[line] = placed;
    }
  }
}

/// Whether the schedule `callee` has fits lines on `grids`: each of its
/// drives, readouts and waits starts, in the function's own time, on a
/// multiple of the grid of its line, and each sync that an operation of the
/// function follows is where it would be on those lines. A call that starts
/// on the grid of every line it has an operation on then has each
/// operation on its line's grid.
bool fitsGrids(mlir::func::FuncOp callee, llvm::ArrayRef<int64_t> grids) {
  llvm::SmallVector<int, 8> ranks = lineRanks(callee);
  bool synced = false;
  for (mlir::Operation &op : callee.getBody().front()) {
    synced |= mlir::isa<SyncOp>(op);
    if (!isTimedOnLine(op))
      continue;
    std::optional<int64_t> start = calls::startCycles(&op);
    int64_t grid = gridOfLine(callee, ranks, grids, op.getOperand(0));
    if (!start || grid == 0 || *start % grid != 0)
      return false;
    // A wait lasts whole timesteps of its line (the schedule passes round
    // one up): a shorter one is scheduled again.
    if (auto wait = mlir::dyn_cast<WaitOp>(op))
      if (std::optional<int64_t> length = waitCycles(wait);
          length && *length % grid != 0 &&
          !wait->hasAttr("classical.variable") &&
          !wait->hasAttr("pulse.variable_wait"))
        return false;
  }
  if (!synced)
    return true;
  llvm::DenseMap<mlir::Operation *, std::pair<int64_t, int64_t>> instants;
  syncInstants(callee, grids, instants);
  mlir::Operation *end = callee.getBody().front().getTerminator();
  for (auto [sync, instant] : instants)
    if (instant.first != instant.second)
      for (mlir::Operation *user : sync->getUsers())
        if (user != end)
          return false;
  return true;
}

/// The name of the copy of `definition` scheduled for lines on `grids`
/// under `limits` (none, or as copyName takes them): the definition's name,
/// then the grid of each of its lines, then the limits' part (@two.grid4,
/// @cx.grid4.3, @cx.grid4.3.limit2.1).
std::string gridCopyName(mlir::func::FuncOp definition,
                         llvm::ArrayRef<int64_t> grids,
                         llvm::ArrayRef<int64_t> limits) {
  std::string name = (definition.getSymName() + ".grid").str();
  for (auto [index, grid] : llvm::enumerate(grids)) {
    if (index)
      name += '.';
    name += std::to_string(grid);
  }
  return limits.empty() ? name : copyName(name, limits);
}

/// The copy of `callee` scheduled for lines on `grids`, named `name`, not in
/// a module yet. Its operations are scheduled as they would be alone in a
/// program, from cycle 0, on lines of controllers with those grids, each as
/// early as its lines allow (and its lanes, under `limits`: none, or
/// drives, readouts, the switch penalty and the feedback latency a readout
/// holds its line for); then its phase and frequency changes are placed and
/// it records where its last operation ends. With `lanes` (under the
/// limits on controllers whose starts are not known exactly), each line is
/// on the controller of the call's line instead, with that controller's
/// grid, clock and start uncertainty, so a pulse takes a lane another
/// controller held last only as long after it as their starts may be apart,
/// as in place; the copy states the spreads. `statesGrids`: the copy states
/// `grids`. Null where that fails, with the errors of the passes.
mlir::func::FuncOp scheduledFor(mlir::func::FuncOp callee,
                                llvm::ArrayRef<int64_t> grids,
                                llvm::StringRef name, mlir::ModuleOp module,
                                llvm::ArrayRef<int64_t> limits,
                                const LaneSpreads *lanes, bool statesGrids) {
  mlir::MLIRContext *context = callee.getContext();
  mlir::Location loc = callee.getLoc();
  mlir::Block &body = callee.getBody().front();
  unsigned count = callee.getNumArguments();

  // A tone stands with the line the definition first plays it on.
  llvm::SmallVector<int, 8> toneOf(count, -1);
  llvm::SmallVector<bool, 8> paired(count, false);
  for (mlir::Operation &op : body) {
    if (!pulse::isOneOf<DriveOp, ReadoutOp, ProbeOp>(op))
      continue;
    int line = rootArgument(callee, op.getOperand(0));
    int tone = rootArgument(callee, op.getOperand(2));
    if (line >= 0 && tone >= 0 && toneOf[line] < 0 && !paired[tone]) {
      toneOf[line] = tone;
      paired[tone] = true;
    }
  }

  // The argument each line value continues, found in one pass forward.
  llvm::DenseMap<mlir::Value, int> roots;
  auto rootOf = [&](mlir::Value value) {
    llvm::SmallVector<mlir::Value, 4> chain;
    int root = -1;
    for (;;) {
      if (auto found = roots.find(value); found != roots.end()) {
        root = found->second;
        break;
      }
      chain.push_back(value);
      mlir::Value before = linearPredecessor(value);
      if (!before) {
        auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
        if (argument && argument.getOwner() == &body)
          root = static_cast<int>(argument.getArgNumber());
        break;
      }
      value = before;
    }
    for (mlir::Value link : chain)
      roots[link] = root;
    return root;
  };

  // Where a timed definition first uses each line: an operation may start
  // there past cycle 0 with nothing before it to say so. The copy starts
  // each line no earlier than that, held until the written start. A gap
  // between two operations of a line with no wait in it may close, as it
  // does where the definition's operations are written out in place. (A
  // definition a copy is made of holds no region: checkPlaceable refuses
  // loops and branches in it.)
  llvm::DenseMap<mlir::Operation *,
                 llvm::SmallVector<std::pair<int, int64_t>, 2>>
      floors;
  {
    llvm::SmallVector<bool, 8> seen(count, false);
    for (mlir::Operation &op : body.without_terminator()) {
      std::optional<int64_t> start;
      if (!mlir::isa<SyncOp>(op)) {
        if (auto call = mlir::dyn_cast<CallOp>(op))
          start = call.getStartCycles();
        else
          start = calls::startCycles(&op);
      }
      for (mlir::Value operand : op.getOperands()) {
        if (!isLine(operand.getType()))
          continue;
        int line = rootOf(operand);
        if (line < 0 || seen[line])
          continue;
        seen[line] = true;
        if (start && *start > 0)
          floors[&op].push_back({line, *start});
      }
    }
  }

  // A program of its own: the definition's operations on lines it
  // acquires, each line on a controller of its own with its grid.
  mlir::OwningOpRef<mlir::ModuleOp> scratch(mlir::ModuleOp::create(loc));
  llvm::SmallVector<mlir::Type, 4> numbers;
  for (mlir::Type type : callee.getArgumentTypes())
    if (!isLineOrTone(type))
      numbers.push_back(type);
  auto host = mlir::func::FuncOp::create(
      loc, "host", mlir::FunctionType::get(context, numbers, {}));
  scratch->push_back(host);
  mlir::Block *entry = host.addEntryBlock();
  mlir::OpBuilder builder = mlir::OpBuilder::atBlockEnd(entry);
  mlir::Type i64 = mlir::IntegerType::get(context, 64);
  int64_t qudits = 0;
  auto acquire = [&](bool drive, mlir::Type line) {
    mlir::OperationState qudit(loc, "pulse.qudit_alloc");
    qudit.addAttribute("qudit", mlir::IntegerAttr::get(i64, qudits++));
    qudit.addTypes({QuditType::get(context)});
    mlir::OperationState acquired(loc, drive ? "pulse.get_drive_line"
                                             : "pulse.get_readout_line");
    acquired.addOperands({builder.create(qudit)->getResult(0)});
    acquired.addTypes({line, ToneType::get(context)});
    return builder.create(acquired);
  };
  ControlSystemAttr system = controlSystemOf(module);
  bool persistent = persistentFrames(module);
  llvm::SmallVector<LineAttr, 4> lines;
  llvm::SmallVector<ControllerAttr, 4> controllers;
  if (lanes && system) [[unlikely]]
    for (ControllerAttr controller : system.getControllers())
      controllers.push_back(ControllerAttr::get(
          context, controller.getGridCycles(),
          controller.getClockRatioNumerator(),
          controller.getClockRatioDenominator(),
          /*feedback_latency_cycles=*/0, /*peer_latency_cycles=*/0,
          llvm::ArrayRef<std::pair<int64_t, int64_t>>(),
          /*peer_latency_stated=*/false, controller.getStartUncertaintyCycles(),
          persistent,
          /*blocks_on_calls=*/false, /*max_duration_cycles=*/0));
  size_t rank = 0;
  mlir::IRMapping mapping;
  unsigned number = 0;
  bool coupledLines = false;
  size_t lineIndex = 0;
  // The controller of each line argument, -1 where none is listed: a line
  // held until its first operation waits on a line of the same controller.
  llvm::SmallVector<int64_t, 8> ownerOf(count, -1);
  for (auto [index, parameter] : llvm::enumerate(body.getArguments())) {
    mlir::Type type = parameter.getType();
    if (!isLineOrTone(type)) {
      mapping.map(parameter, entry->getArgument(number++));
      continue;
    }
    if (!isLine(type))
      continue;
    if (mlir::isa<CouplingLineType>(type)) [[unlikely]] {
      // A coupling line names its controller and grid on its fetch, for a
      // qudit of its own, and is scheduled by the variant of the passes
      // that knows its ops.
      // Its grid, by its place among the line arguments, on either path.
      int64_t grid = lineIndex < grids.size() ? grids[lineIndex] : 0;
      ++lineIndex;
      int64_t owner = -1;
      if (lanes && system) {
        owner = lanes->owners[rank++];
      } else {
        owner = static_cast<int64_t>(controllers.size());
        controllers.push_back(ControllerAttr::get(
            context, grid, /*clock_ratio_numerator=*/1,
            /*clock_ratio_denominator=*/1, /*feedback_latency_cycles=*/0,
            /*peer_latency_cycles=*/0,
            llvm::ArrayRef<std::pair<int64_t, int64_t>>(),
            /*peer_latency_stated=*/false, /*start_uncertainty_cycles=*/0,
            persistent, /*blocks_on_calls=*/false, /*max_duration_cycles=*/0));
      }
      mlir::OperationState qudit(loc, "pulse.qudit_alloc");
      qudit.addAttribute("qudit", mlir::IntegerAttr::get(i64, qudits++));
      qudit.addTypes({QuditType::get(context)});
      mlir::OperationState fetch(loc, GetCouplingLineOp::getOperationName());
      fetch.addOperands({builder.create(qudit)->getResult(0)});
      fetch.addTypes({type});
      ownerOf[index] = owner;
      if (owner >= 0)
        fetch.addAttribute("controller", mlir::IntegerAttr::get(i64, owner));
      if (grid > 1)
        fetch.addAttribute("grid_cycles", mlir::IntegerAttr::get(i64, grid));
      mapping.map(parameter, builder.create(fetch)->getResult(0));
      coupledLines = true;
      continue;
    }
    ++lineIndex;
    bool drive = mlir::isa<DriveLineType>(type);
    const int64_t reached[] = {qudits};
    if (lanes && system) [[unlikely]] {
      // A line of no listed controller stays unlisted: on every grid, and
      // as far from every controller as in place.
      int64_t owner = lanes->owners[rank++];
      ownerOf[index] = owner;
      if (owner >= 0)
        lines.push_back(LineAttr::get(
            context, drive ? LineKind::Drive : LineKind::Readout, reached,
            /*max_concurrent_tones=*/1, /*delay_cycles=*/0, owner,
            /*fine_cycles=*/0));
    } else {
      auto place = static_cast<int64_t>(controllers.size());
      ownerOf[index] = place;
      lines.push_back(LineAttr::get(
          context, drive ? LineKind::Drive : LineKind::Readout, reached,
          /*max_concurrent_tones=*/1, /*delay_cycles=*/0, /*controller=*/place,
          /*fine_cycles=*/0));
      controllers.push_back(ControllerAttr::get(
          context, grids[place], /*clock_ratio_numerator=*/1,
          /*clock_ratio_denominator=*/1, /*feedback_latency_cycles=*/0,
          /*peer_latency_cycles=*/0,
          llvm::ArrayRef<std::pair<int64_t, int64_t>>(),
          /*peer_latency_stated=*/false, /*start_uncertainty_cycles=*/0,
          persistent, /*blocks_on_calls=*/false, /*max_duration_cycles=*/0));
    }
    mlir::Operation *acquired = acquire(drive, type);
    mapping.map(parameter, acquired->getResult(0));
    if (toneOf[index] >= 0)
      mapping.map(body.getArgument(toneOf[index]), acquired->getResult(1));
  }
  for (auto [index, parameter] : llvm::enumerate(body.getArguments()))
    if (mlir::isa<ToneType>(parameter.getType()) && !paired[index])
      mapping.map(
          parameter,
          acquire(/*drive=*/true, DriveLineType::get(context))->getResult(1));
  size_t prelude = entry->getOperations().size();
  // The version of each line argument the definition has reached.
  llvm::SmallVector<mlir::Value, 8> current(body.getArguments().begin(),
                                            body.getArguments().end());
  auto marked = [&](mlir::Operation *op) {
    op->setAttr(kCopyFloor, builder.getUnitAttr());
    return op;
  };
  for (mlir::Operation &op : body.without_terminator()) {
    if (auto found = floors.find(&op); found != floors.end())
      for (auto [line, cycles] : found->second) {
        // A line of its own on the held line's controller, so on its grid,
        // that waits `cycles` from cycle 0, synced with the held line: the
        // held line goes on no earlier than `cycles`, rounded up to its
        // grid.
        if (ownerOf[line] >= 0) {
          const int64_t reached[] = {qudits};
          lines.push_back(LineAttr::get(
              context, LineKind::Drive, reached, /*max_concurrent_tones=*/1,
              /*delay_cycles=*/0, ownerOf[line], /*fine_cycles=*/0));
        }
        mlir::Operation *clock =
            marked(acquire(/*drive=*/true, DriveLineType::get(context)));
        marked(clock->getOperand(0).getDefiningOp());
        mlir::Value length =
            marked(DurationFromIntOp::create(
                       builder, loc, DurationType::get(context),
                       marked(mlir::arith::ConstantIntOp::create(builder, loc,
                                                                 cycles, 64))
                           ->getResult(0)))
                ->getResult(0);
        mlir::Value waited =
            marked(WaitOp::create(builder, loc, clock->getResult(0).getType(),
                                  clock->getResult(0), length))
                ->getResult(0);
        mlir::Value held = mapping.lookup(current[line]);
        mlir::OperationState sync(loc, SyncOp::getOperationName());
        sync.addOperands({waited, held});
        sync.addTypes({waited.getType(), held.getType()});
        mapping.map(current[line], marked(builder.create(sync))->getResult(1));
      }
    mlir::Operation *made = builder.clone(op, mapping);
    made->removeAttr("pulse.unconsumed");
    calls::setTiming(made, std::nullopt, std::nullopt, {});
    if (!floors.empty())
      for (mlir::Value result : op.getResults())
        if (isLine(result.getType()))
          if (int line = rootOf(result); line >= 0)
            current[line] = result;
  }
  mlir::func::ReturnOp::create(builder, loc);
  scratch->getOperation()->setAttr(
      kControlSystemAttr,
      ControlSystemAttr::get(
          context, system ? system.getClockPeriodFsNumerator() : 1000000,
          system ? system.getClockPeriodFsDenominator() : 1, lines,
          controllers));
  if (coupledLines) [[unlikely]]
    scratch->getOperation()->setAttr(kCouplingLinesAttr,
                                     mlir::UnitAttr::get(context));

  mlir::PassManager pm(context);
  pm.enableVerifier(false);
  pm.addPass(createPulseScheduleModulePass(
      /*limits=*/!limits.empty(), limits.empty() ? 0 : limits[0],
      limits.empty() ? 0 : limits[1],
      /*readoutLatency=*/limits.empty() ? 0 : limits[3],
      limits.empty() ? 0 : limits[2], /*isAlap=*/false));
  pm.addPass(createPulseFrameChangesPass());
  if (mlir::failed(pm.run(*scratch)))
    return {};

  // The definition again, each operation with the place it has there.
  auto made = mlir::cast<mlir::func::FuncOp>(callee->clone());
  made.setSymName(name);
  made.setPrivate();
  auto from = std::next(entry->begin(), static_cast<ptrdiff_t>(prelude));
  int64_t end = 0;
  llvm::SmallVector<std::pair<WaitOp, int64_t>> lengthened;
  for (mlir::Operation &op : made.getBody().front().without_terminator()) {
    // The ops the passes or the floors above added: no op of the copy.
    while (from != entry->end() &&
           (from->hasAttr(kCopyFloor) ||
            (from->getName() != op.getName() &&
             mlir::isa<mlir::arith::ConstantOp, DurationFromIntOp>(*from))))
      ++from;
    if (from == entry->end() || from->getName() != op.getName()) {
      made->destroy();
      return {};
    }
    // An op without properties (a waveform, a constant) has no storage to
    // copy from: copyProperties would read through a null pointer.
    if (op.getPropertiesStorageSize() != 0)
      op.copyProperties(from->getPropertiesStorage());
    // A wait the passes rounded up to its line's grid states that length,
    // as the scheduled wait does.
    if (auto wait = mlir::dyn_cast<WaitOp>(op))
      if (std::optional<int64_t> length = waitCycles(mlir::cast<WaitOp>(*from));
          length && waitCycles(wait) != length)
        lengthened.push_back({wait, *length});

    op.setDiscardableAttrs(from->getDiscardableAttrDictionary());
    if (std::optional<int64_t> start = calls::startCycles(&op))
      end = std::max(end, *start + calls::durationCycles(&op).value_or(0));
    ++from;
  }
  for (auto [wait, length] : lengthened)
    setWaitCycles(wait, length);
  made->setAttr(kLengthCyclesAttr, mlir::IntegerAttr::get(i64, end));
  made->setAttr(kScheduleStateAttr, host->getAttr(kScheduleStateAttr));
  made->setAttr(kScheduledFromAttr,
                mlir::FlatSymbolRefAttr::get(context, callee.getSymName()));
  if (statesGrids)
    made->setAttr(kLineGridsAttr, mlir::DenseI64ArrayAttr::get(context, grids));
  if (!limits.empty())
    made->setAttr(kLaneLimitsAttr,
                  mlir::DenseI64ArrayAttr::get(context, limits));
  if (lanes) [[unlikely]]
    made->setAttr(kLineSpreadsAttr,
                  mlir::DenseI64ArrayAttr::get(context, lanes->spreads));
  return made;
}

/// The drives and readouts of `callee`, as a footprint lists them for the
/// lanes (fitsLimits): (0 for a drive or 1 for a readout, start, cycles).
llvm::SmallVector<int64_t> pulsesOf(mlir::func::FuncOp callee) {
  llvm::SmallVector<int64_t> pulses;
  for (mlir::Operation &op : callee.getBody().front()) {
    bool readout = pulse::isOneOf<ReadoutOp, ProbeOp>(op);
    if (!readout && !mlir::isa<DriveOp>(op))
      continue;
    std::optional<int64_t> start = calls::startCycles(&op);
    std::optional<int64_t> cycles = calls::durationCycles(&op);
    if (start && cycles)
      pulses.append({readout ? 1 : 0, *start, *cycles});
  }
  return pulses;
}

} // namespace

/// On lines whose controllers start operations on different grids: the
/// shape each wrapper of a call in `function` states (wrapCalls) for a line
/// the function it runs takes or hands on at a sync is the sync's instant
/// on the least common multiple of its lines' grids at this call, as a sync
/// written in place is placed, not where the latest of its lines is free.
void syncsOnGrids(mlir::func::FuncOp function) {
  auto module = function->getParentOfType<mlir::ModuleOp>();
  if (!module)
    return;
  const LineGrid grid(module);
  if (!grid.perLine())
    return;
  AllocationTracer trace;
  mlir::MLIRContext *context = function.getContext();
  // The names set on each call's block, uniqued once, at the first.
  mlir::StringAttr inOffset, outOffset, lengthCycles, callLength;
  function.walk([&](ScheduleBlockOp block) {
    if (!block->hasAttr(kCallProxyAttr))
      return;
    auto call = mlir::dyn_cast<CallOp>(block.getBody().front().front());
    auto callee =
        call ? module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr())
             : mlir::func::FuncOp();
    if (!callee || callee.isExternal())
      return;
    Grids grids;
    for (mlir::Value input : block.getInputs())
      if (isLine(input.getType()))
        grids.push_back(grid.of(input, trace));
    llvm::DenseMap<mlir::Operation *, std::pair<int64_t, int64_t>> instants;
    syncInstants(callee, grids, instants);
    auto later = [&](mlir::Operation *op) -> std::optional<int64_t> {
      auto found = instants.find(op);
      if (found == instants.end() ||
          found->second.first == found->second.second)
        return std::nullopt;
      return found->second.first;
    };
    auto array = [&](llvm::StringRef name) {
      llvm::SmallVector<int64_t> values;
      if (auto stated = block->getAttrOfType<mlir::DenseI64ArrayAttr>(name))
        values.assign(stated.asArrayRef().begin(), stated.asArrayRef().end());
      return values;
    };
    llvm::SmallVector<int64_t> in = array("in_offset_cycles");
    llvm::SmallVector<int64_t> out = array("out_offset_cycles");
    bool changed = false;
    size_t input = 0;
    for (mlir::BlockArgument parameter : callee.getArguments()) {
      if (!isLineOrTone(parameter.getType()))
        continue;
      size_t place = input++;
      if (!isLine(parameter.getType()) || place >= in.size() || in[place] < 0)
        continue;
      for (mlir::Operation *user : parameter.getUsers())
        if (std::optional<int64_t> at = later(user); at && *at > in[place]) {
          in[place] = *at;
          changed = true;
        }
    }
    for (auto [place, handed] : llvm::enumerate(
             callee.getBody().front().getTerminator()->getOperands())) {
      if (place >= out.size() || out[place] < 0 || !isLine(handed.getType()))
        continue;
      if (mlir::Operation *made = handed.getDefiningOp())
        if (std::optional<int64_t> at = later(made); at && *at > out[place]) {
          out[place] = *at;
          changed = true;
        }
    }
    if (!changed)
      return;
    if (!inOffset) {
      inOffset = mlir::StringAttr::get(context, "in_offset_cycles");
      outOffset = mlir::StringAttr::get(context, "out_offset_cycles");
      lengthCycles = mlir::StringAttr::get(context, "length_cycles");
      callLength = mlir::StringAttr::get(context, kCallLengthAttr);
    }
    block->setAttr(inOffset, mlir::DenseI64ArrayAttr::get(context, in));
    block->setAttr(outOffset, mlir::DenseI64ArrayAttr::get(context, out));
    // A sync placed after the function's last operation ends the program no
    // earlier than its instant, as one written in place does; the call
    // itself lasts as long as its function.
    auto length = block->getAttrOfType<mlir::IntegerAttr>(lengthCycles);
    int64_t until = length ? length.getInt() : 0;
    for (int64_t at : out)
      until = std::max(until, at);
    if (length && until > length.getInt()) {
      block->setAttr(callLength, length);
      block->setAttr(lengthCycles,
                     mlir::IntegerAttr::get(length.getType(), until));
    }
  });
}

/// On each wrapper of a call in `function`, by the pulses its footprint
/// lists (kCallPulsesAttr, in their order), the controller of the line the
/// call gives for the pulse's line; -1 where none is known. The scheduler
/// then holds a lane another controller held last as long after as the two
/// starts may be apart, as it does for the pulses written in place.
void callLaneOwners(mlir::func::FuncOp function) {
  auto module = function->getParentOfType<mlir::ModuleOp>();
  if (!module)
    return;
  const Controllers controllers(module);
  AllocationTracer trace;
  mlir::MLIRContext *context = function.getContext();
  mlir::StringAttr ownersName;
  function.walk([&](ScheduleBlockOp block) {
    if (!block->hasAttr(kCallProxyAttr))
      return;
    mlir::Block &inner = block.getBody().front();
    auto call = mlir::dyn_cast<CallOp>(inner.front());
    auto callee =
        call ? module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr())
             : mlir::func::FuncOp();
    if (!callee || callee.isExternal())
      return;
    llvm::SmallVector<int64_t, 8> owners;
    for (mlir::Operation &op : callee.getBody().front()) {
      if (!pulse::isOneOf<ReadoutOp, ProbeOp, DriveOp>(op) ||
          !calls::startCycles(&op) || !calls::durationCycles(&op))
        continue;
      int64_t owner = -1;
      int argument = rootArgument(callee, op.getOperand(0));
      if (argument >= 0 &&
          static_cast<unsigned>(argument) < call.getArgs().size()) {
        mlir::Value given = call.getArgs()[argument];
        if (auto place = mlir::dyn_cast<mlir::BlockArgument>(given);
            place && place.getOwner() == &inner)
          given = block.getInputs()[place.getArgNumber()];
        owner = controllers.of(given, trace);
      }
      owners.push_back(owner);
    }
    if (!ownersName)
      ownersName = mlir::StringAttr::get(context, kCallOwnersAttr);
    block->setAttr(ownersName, mlir::DenseI64ArrayAttr::get(context, owners));
  });
}

/// Makes each pulse.call of `function` whose definition's schedule does not
/// fit the grids of the lines it is called on, or under resource limits
/// `limits` (drives, readouts, switch penalty, feedback latency) has more
/// pulses at once than may run at once, run a copy of the definition
/// scheduled for those grids under the limits (scheduledFor): one copy per
/// definition and set of grids, shared by every call that needs it, found
/// in the module or made there. Calls the definition fits, and modules
/// whose lines start operations on every cycle (wrapCalls makes a copy
/// under the limits there), are left as they are. Fails, with an error at
/// the call, where a copy cannot be made or the module holds a function of
/// that name that is not one.
mlir::LogicalResult copiesForGrids(mlir::func::FuncOp function,
                                   llvm::ArrayRef<int64_t> limits,
                                   bool uncertain) {
  auto module = function->getParentOfType<mlir::ModuleOp>();
  if (!module)
    return mlir::success();
  const LineGrid grid(module);
  // A coupling line states its grid where it is fetched, which this
  // variant's LineGrid does not read: its own timestep, else its
  // controller's grid.
  const bool coupled = saysCouplingLines(module);
  if (!grid.enabled() && !coupled)
    return mlir::success();
  ControlSystemAttr system =
      coupled ? controlSystemOf(module) : ControlSystemAttr();
  auto couplingGrid = [&](mlir::Value line) -> int64_t {
    mlir::Operation *fetch = couplingLineOf(line);
    if (!fetch)
      return grid.lcm();
    if (auto own = fetch->getAttrOfType<mlir::IntegerAttr>("grid_cycles");
        own && own.getInt() > 0)
      return own.getInt();
    auto owner = fetch->getAttrOfType<mlir::IntegerAttr>("controller");
    if (owner && system && owner.getInt() >= 0 &&
        owner.getInt() < static_cast<int64_t>(system.getControllers().size()))
      return system.getControllers()[owner.getInt()].getGridCycles();
    return grid.lcm();
  };
  llvm::SmallVector<CallOp> calls;
  function.walk([&](CallOp call) { calls.push_back(call); });
  // The grids of each call's lines, read before any function is added.
  llvm::SmallVector<Grids, 0> gridsOf;
  AllocationTracer trace;
  bool gridded = grid.enabled();
  for (CallOp call : calls) {
    Grids &grids = gridsOf.emplace_back();
    for (mlir::Value argument : call.getArgs())
      if (isLine(argument.getType())) {
        if (coupled && mlir::isa<CouplingLineType>(argument.getType()))
            [[unlikely]] {
          grids.push_back(couplingGrid(argument));
          gridded |= grids.back() > 1;
          continue;
        }
        grids.push_back(grid.of(argument, trace));
      }
  }
  if (!gridded)
    return mlir::success();
  // Under the limits on controllers whose starts are not known exactly: the
  // controllers of each call's lines and their spreads (laneSpreadsOf).
  llvm::SmallVector<LaneSpreads, 0> lanesOf;
  if (uncertain && !limits.empty()) [[unlikely]] {
    const Controllers controllers(module);
    for (CallOp call : calls)
      lanesOf.push_back(laneSpreadsOf(call, controllers, trace));
  }
  // Per definition, what runs for each set of grids (and spreads) met so
  // far.
  llvm::DenseMap<
      mlir::Operation *,
      llvm::SmallVector<std::tuple<Grids, Grids, mlir::func::FuncOp>, 2>>
      runs;
  llvm::SmallPtrSet<mlir::Operation *, 8> checked;
  for (auto [nth, call] : llvm::enumerate(calls)) {
    // wrapCalls refuses a call that states a start or runs no body.
    if (call.getStartCycles())
      continue;
    auto callee = module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr());
    if (!callee || callee.isExternal())
      continue;
    if (checked.insert(callee.getOperation()).second &&
        mlir::failed(checkPlaceable(call, callee)))
      return mlir::failure();
    const Grids &grids = gridsOf[nth];
    const LaneSpreads *lanes = lanesOf.empty() || lanesOf[nth].spreads.empty()
                                   ? nullptr
                                   : &lanesOf[nth];
    Grids spreads;
    if (lanes) [[unlikely]]
      spreads.assign(lanes->spreads.begin(), lanes->spreads.end());
    auto &known = runs[callee.getOperation()];
    auto found = llvm::find_if(known, [&](const auto &entry) {
      return std::get<0>(entry) == grids && std::get<1>(entry) == spreads;
    });
    if (found == known.end()) {
      mlir::func::FuncOp chosen = callee;
      if (!fitsGrids(callee, grids) ||
          (!limits.empty() && !fitsLimits(pulsesOf(callee), limits))) {
        // A copy's copy is made of the definition it was made of.
        mlir::func::FuncOp definition = callee;
        if (auto from = callee->getAttrOfType<mlir::FlatSymbolRefAttr>(
                kScheduledFromAttr))
          if (auto source = module.lookupSymbol<mlir::func::FuncOp>(from))
            definition = source;
        // As copyUnderLimits keys them: in a definition that reads nothing
        // out the latency changes nothing.
        int64_t key[4] = {};
        if (!limits.empty()) {
          llvm::copy(limits.take_front(4), key);
          if (!definition
                   .walk([](mlir::Operation *op) {
                     return pulse::makesMeasurement(op)
                                ? mlir::WalkResult::interrupt()
                                : mlir::WalkResult::advance();
                   })
                   .wasInterrupted())
            key[3] = 0;
        }
        llvm::ArrayRef<int64_t> keyed = limits.empty()
                                            ? llvm::ArrayRef<int64_t>()
                                            : llvm::ArrayRef<int64_t>(key);
        std::string name =
            gridCopyName(definition, grids, keyed) + spreadName(spreads);
        chosen = module.lookupSymbol<mlir::func::FuncOp>(name);
        if (chosen) {
          auto from = chosen->getAttrOfType<mlir::FlatSymbolRefAttr>(
              kScheduledFromAttr);
          auto stated =
              chosen->getAttrOfType<mlir::DenseI64ArrayAttr>(kLineGridsAttr);
          auto lanes =
              chosen->getAttrOfType<mlir::DenseI64ArrayAttr>(kLaneLimitsAttr);
          if (chosen.isExternal() || !from ||
              from.getValue() != definition.getSymName() || !stated ||
              stated.asArrayRef() != llvm::ArrayRef<int64_t>(grids) ||
              (lanes ? lanes.asArrayRef() : llvm::ArrayRef<int64_t>()) !=
                  keyed ||
              !statesSpreads(chosen, spreads) ||
              chosen.getFunctionType() != definition.getFunctionType() ||
              !fitsGrids(chosen, grids))
            return call.emitError("calls @")
                   << callee.getSymName()
                   << " on lines its schedule does not fit, and the module "
                      "holds a @"
                   << name << " that is not @" << definition.getSymName()
                   << " scheduled again for them";
          if (mlir::failed(checkPlaceable(call, chosen)))
            return mlir::failure();
        } else {
          chosen = scheduledFor(definition, grids, name, module, keyed, lanes,
                                /*statesGrids=*/true);
          if (!chosen)
            return call.emitError("calls @")
                   << callee.getSymName()
                   << ", whose schedule does not fit the grids of the lines "
                      "of this call and which cannot be scheduled again for "
                      "them";
          insertCopy(definition, chosen);
        }
      }
      known.push_back({grids, spreads, chosen});
      found = std::prev(known.end());
    }
    mlir::func::FuncOp runner = std::get<2>(*found);
    if (runner != callee)
      call.setCalleeAttr(mlir::FlatSymbolRefAttr::get(function.getContext(),
                                                      runner.getSymName()));
  }
  return mlir::success();
}

namespace {

/// A copy of `callee` named `name` whose drives, readouts and waits on each
/// line argument start later by that line's delay (`delays`, by line and
/// tone argument; a tone's is the delay of the line it was fetched with), as
/// applyLineDelays moves the pulses written in place, and whose changes of
/// a tone are placed by pulse-frame-changes' rule, so each falls in the same
/// gap of its tone as written in place: no earlier than the tone's last
/// pulse before it ends and its
/// own line (`own`, by tone argument: the line argument it was fetched
/// with, or -1) reaches it on that line's delayed timeline, and no later
/// than the drive or readout that plays with it starts. What the definition
/// does not show (the tone and its line before the call) stands where the
/// call starts, on the tone's line's timeline; a change the definition
/// places later than all it shows keeps its place, moved by that delay. It
/// states where its last operation now ends, the definition it was made of
/// and the delays, and is placed.
mlir::func::FuncOp delayedCopy(mlir::func::FuncOp callee,
                               llvm::ArrayRef<int64_t> delays,
                               llvm::ArrayRef<int> own, llvm::StringRef name) {
  auto copy = mlir::cast<mlir::func::FuncOp>(callee->clone());
  copy.setSymName(name);
  copy.setPrivate();
  llvm::SmallVector<int, 8> ranks;
  int rank = 0;
  for (mlir::Type type : copy.getArgumentTypes())
    ranks.push_back(isLineOrTone(type) ? rank++ : -1);
  auto rankOf = [&](mlir::Value value) {
    int argument = rootArgument(copy, value);
    return argument < 0 ? -1 : ranks[argument];
  };
  int64_t length = 0;
  if (auto stated = callee->getAttrOfType<mlir::IntegerAttr>(kLengthCyclesAttr))
    length = stated.getInt();
  mlir::Block &body = copy.getBody().front();
  // Each line's or tone's latest end in the definition and in the copy, by
  // rank: where the tone is free, where a line reaches.
  struct Mark {
    int64_t was = 0, now = 0;
    bool known = false;
  };
  llvm::SmallVector<Mark, 8> marks(rank);
  auto mark = [&](int at, int64_t was, int64_t now) {
    if (at < 0)
      return;
    Mark &m = marks[at];
    m = {m.known ? std::max(m.was, was) : was,
         m.known ? std::max(m.now, now) : now, true};
  };
  // A pulse's tone operand (a drive's or a readout's third operand).
  auto toneRankOf = [&](mlir::Operation *op) {
    return pulse::isOneOf<DriveOp, ReadoutOp, ProbeOp>(op)
               ? rankOf(op->getOperand(2))
               : -1;
  };
  // The first drive or readout after `from` that plays with tone `tone`.
  auto nextPulse = [&](mlir::Block::iterator from, int tone) {
    for (auto it = std::next(from); it != body.end(); ++it)
      if (toneRankOf(&*it) == tone && calls::startCycles(&*it))
        return &*it;
    return static_cast<mlir::Operation *>(nullptr);
  };
  // The drives, readouts and waits first, each by its line's delay.
  for (mlir::Operation &op : body) {
    std::optional<int64_t> start = calls::startCycles(&op);
    if (!start || !isTimedOnLine(op) || op.hasAttr("classical.variable"))
      continue;
    int line = rankOf(op.getOperand(0));
    if (line < 0 || delays[line] == 0)
      continue;
    calls::setStartCycles(&op, *start + delays[line]);
    length = std::max(length, *start + delays[line] +
                                  calls::durationCycles(&op).value_or(0));
  }
  // Then the changes, in the order of the definition, as placed in place.
  for (auto it = body.begin(); it != body.end(); ++it) {
    mlir::Operation &op = *it;
    std::optional<int64_t> start = calls::startCycles(&op);
    if (auto sync = mlir::dyn_cast<SyncOp>(op)) {
      // A sync is where its latest line is as scheduled, and each line
      // reaches it its own delay later.
      int64_t was = 0, at = 0;
      for (mlir::Value line : sync.getLines())
        if (int r = rankOf(line); r >= 0 && marks[r].known) {
          was = std::max(was, marks[r].was);
          at = std::max(at, marks[r].now - delays[r]);
        }
      for (mlir::Value line : sync.getLines())
        if (int r = rankOf(line); r >= 0)
          mark(r, was, at + delays[r]);
      continue;
    }
    if (!start)
      continue;
    if (!isFrameChange(&op)) {
      if (!isTimedOnLine(op))
        continue;
      int64_t cycles = calls::durationCycles(&op).value_or(0);
      int line = rankOf(op.getOperand(0));
      int64_t delay = line < 0 ? 0 : delays[line];
      mark(line, *start - delay + cycles, *start + cycles);
      mark(toneRankOf(&op), *start - delay + cycles, *start + cycles);
      continue;
    }
    int tone = rankOf(op.getOperand(0));
    if (tone < 0)
      continue;
    int line = static_cast<size_t>(tone) < own.size() ? own[tone] : -1;
    // Before the call: the tone and its line stand where the call starts,
    // on the timeline of the line the tone was fetched with.
    int64_t was = 0, now = delays[tone];
    for (int r : {tone, line})
      if (r >= 0 && marks[r].known) {
        was = std::max(was, marks[r].was);
        now = std::max(now, marks[r].now);
      }
    // Placed where the latest of these was: where the latest of them now
    // is; placed elsewhere by the definition: as far from there as before.
    int64_t placed = *start == was ? now : *start + delays[tone];
    if (mlir::Operation *next = nextPulse(it, tone))
      placed = std::min(placed, *calls::startCycles(next));
    calls::setStartCycles(&op, placed);
    mark(tone, *start, placed);
    length = std::max(length, placed);
  }
  mlir::MLIRContext *context = copy.getContext();
  auto from =
      callee->getAttrOfType<mlir::FlatSymbolRefAttr>(kScheduledFromAttr);
  // The four set at once: one dictionary made, not four.
  mlir::NamedAttrList attrs(copy->getDiscardableAttrDictionary());
  attrs.set(kScheduledFromAttr,
            from ? from
                 : mlir::FlatSymbolRefAttr::get(callee.getSymNameAttr()));
  attrs.set(kLineDelaysAttr, mlir::DenseI64ArrayAttr::get(context, delays));
  attrs.set(
      kLengthCyclesAttr,
      mlir::IntegerAttr::get(mlir::IntegerType::get(context, 64), length));
  attrs.set(kScheduleStateAttr,
            ScheduleStateAttr::get(context, ScheduleState::Placed));
  copy->setDiscardableAttrs(attrs.getDictionary(context));
  return copy;
}

} // namespace

/// After `function` is scheduled, on a control system whose lines have
/// delays: makes each pulse.call of it on a line with a delay run a copy
/// of the function it runs whose operations on each line start that line's
/// delay later and whose tone changes fall in the same gap of their tone as
/// the same changes written in place (delayedCopy). The call keeps its
/// start and lasts
/// until the copy ends. One copy per function and set of delays, named
/// after the function and the delay of the line of each line and tone
/// argument (`@x.delay3.3.0.0`; then `.own` and the line argument each tone
/// argument was fetched with, `n` for none, where that is not the line
/// argument just before it) and shared by every call that needs it. Whether
/// some call runs a copy; fails, with an error at the call, on a line with
/// a delay below 0 or where the module holds a function of that name that
/// is not such a copy.
mlir::FailureOr<bool> copiesForDelays(mlir::func::FuncOp function) {
  auto module = function->getParentOfType<mlir::ModuleOp>();
  if (!module)
    return false;
  const ClockAttributes clocks(module);
  LineDelays lines(clocks);
  AllocationTracer trace;
  llvm::SmallVector<CallOp> calls;
  function.walk([&](CallOp call) { calls.push_back(call); });
  bool made = false;
  for (CallOp call : calls) {
    auto callee = module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr());
    if (!callee || callee.isExternal() || !call.getStartCycles())
      continue;
    llvm::SmallVector<int64_t, 4> delays;
    bool delayed = false;
    for (mlir::Value argument : call.getArgs())
      if (isLineOrTone(argument.getType())) {
        int64_t delay = 0;
        if (mlir::isa<CouplingLineType>(argument.getType())) [[unlikely]] {
          // A coupling line's delay is on its fetch, which the control
          // system's facts were written on (loader::placeCouplingLines).
          if (mlir::Operation *fetch = couplingLineOf(argument))
            if (auto stated =
                    fetch->getAttrOfType<mlir::IntegerAttr>("delay_cycles"))
              delay = stated.getInt();
        } else {
          delay = lines.ofLine(argument);
        }
        if (delay < 0)
          return call.emitError("calls @")
                 << callee.getSymName() << " on a line with a delay of "
                 << delay
                 << " cycles; a call runs on lines whose delays are at "
                    "least 0";
        delays.push_back(delay);
        delayed |= delay != 0;
      }
    if (!delayed)
      continue;
    // The line argument each tone argument was fetched with, by rank (-1:
    // none, and for a line); named where it is not the line argument just
    // before the tone.
    llvm::SmallVector<int, 4> own, before;
    llvm::SmallVector<mlir::Operation *, 4> fetched;
    llvm::SmallVector<bool, 4> lineRank;
    for (mlir::Value argument : call.getArgs()) {
      if (!isLineOrTone(argument.getType()))
        continue;
      bool line = isLine(argument.getType());
      mlir::Operation *allocation = trace(argument);
      int found = -1;
      if (!line && allocation)
        for (auto [r, other] : llvm::enumerate(fetched))
          if (lineRank[r] && other == allocation) {
            found = static_cast<int>(r);
            break;
          }
      own.push_back(found);
      before.push_back(!line && !lineRank.empty() && lineRank.back()
                           ? static_cast<int>(lineRank.size()) - 1
                           : -1);
      fetched.push_back(allocation);
      lineRank.push_back(line);
    }
    std::string name = (callee.getSymName() + ".delay").str();
    for (auto [index, delay] : llvm::enumerate(delays))
      name += (index ? "." : "") + std::to_string(delay);
    if (own != before) {
      name += ".own";
      for (auto [index, r] : llvm::enumerate(own))
        name +=
            (index ? "." : "") + (r < 0 ? std::string("n") : std::to_string(r));
    }
    mlir::func::FuncOp copy = module.lookupSymbol<mlir::func::FuncOp>(name);
    auto source =
        callee->getAttrOfType<mlir::FlatSymbolRefAttr>(kScheduledFromAttr);
    llvm::StringRef definition =
        source ? source.getValue() : callee.getSymName();
    if (copy) {
      auto from =
          copy->getAttrOfType<mlir::FlatSymbolRefAttr>(kScheduledFromAttr);
      auto stated =
          copy->getAttrOfType<mlir::DenseI64ArrayAttr>(kLineDelaysAttr);
      if (copy.isExternal() || !from || from.getValue() != definition ||
          !stated || stated.asArrayRef() != llvm::ArrayRef<int64_t>(delays) ||
          copy.getFunctionType() != callee.getFunctionType())
        return call.emitError("calls @")
               << callee.getSymName()
               << " on lines with a delay, and the module holds a @" << name
               << " that is not @" << callee.getSymName()
               << " with those delays";
    } else {
      copy = delayedCopy(callee, delays, own, name);
      insertCopy(callee, copy);
    }
    call.setCalleeAttr(
        mlir::FlatSymbolRefAttr::get(function.getContext(), copy.getSymName()));
    if (auto length = copy->getAttrOfType<mlir::IntegerAttr>(kLengthCyclesAttr))
      call.setDurationCycles(
          std::max(*call.getDurationCycles(), length.getInt()));
    made = true;
  }
  return made;
}

} // namespace pulse
