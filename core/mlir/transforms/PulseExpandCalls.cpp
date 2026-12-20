// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Writing placed pulse.call ops out (pulse-expand-calls, pulse::expandCalls).
// Apart from the schedule passes, whose code it does not share.

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

#include <algorithm>
#include <functional>
#include <memory>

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

#include "cudaq-pulse/Analysis/Affine.h"
#include "cudaq-pulse/Analysis/CallTiming.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#include "cudaq-pulse/Analysis/Variant.h"
#include "cudaq-pulse/Transforms/Passes.h"

namespace {

static bool isLineType(mlir::Type type) {
  return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                   pulse::MoveLineType, pulse::CouplingLineType>(type);
}

/// For each line argument of `callee`, a function a pulse.call runs, the
/// local end of the last drive, readout or wait on it (in the last iteration
/// of the loops around it), where any plays on it.
static llvm::DenseMap<unsigned, int64_t> lineEnds(mlir::func::FuncOp callee) {
  llvm::DenseMap<unsigned, int64_t> ends;
  mlir::Block &entry = callee.getBody().front();
  llvm::DenseMap<mlir::Value, int> argOf;
  auto rootArg = [&](mlir::Value line) -> int {
    llvm::SmallVector<mlir::Value, 8> chain;
    int found = -1;
    for (mlir::Value value = line; value;
         value = pulse::linearPredecessor(value)) {
      if (auto known = argOf.find(value); known != argOf.end()) {
        found = known->second;
        break;
      }
      chain.push_back(value);
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
          argument && argument.getOwner() == &entry) {
        found = static_cast<int>(argument.getArgNumber());
        break;
      }
    }
    for (mlir::Value value : chain)
      argOf[value] = found;
    return found;
  };
  callee.walk([&](mlir::Operation *op) {
    if (!pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                        pulse::WaitOp, pulse::DriveBasebandOp>(op))
      return;
    llvm::SmallVector<int64_t, 2> last;
    for (mlir::scf::ForOp loop : pulse::enclosingLoops(op, callee)) {
      int64_t trips = pulse::constantTripCount(loop).value_or(1);
      if (trips <= 0)
        return;
      last.push_back(trips - 1);
    }
    std::optional<int64_t> start = pulse::scheduledStart(op, last);
    std::optional<int64_t> duration = pulse::calls::durationCycles(op);
    int arg = rootArg(op->getOperand(0));
    if (!start || !duration || arg < 0)
      return;
    int64_t end = *start + *duration;
    auto [it, inserted] = ends.try_emplace(static_cast<unsigned>(arg), end);
    if (!inserted)
      it->second = std::max(it->second, end);
  });
  return ends;
}

/// Write the placed `call` out: a copy of its callee's ops at the call's
/// start and periods, as a placed schedule block is inlined. A call that lasts
/// longer than its callee holds each line the callee plays on until its end: a
/// wait after the line's last op. With `callSites`, each copied op's location
/// names the call. With a `mark`, each pulse.drive_baseband copied (also one
/// a call in the callee wrote there) holds it as pulse.from_call.
static mlir::LogicalResult expandCall(pulse::CallOp call,
                                      mlir::func::FuncOp callee, bool callSites,
                                      mlir::ArrayAttr mark = {}) {
  std::optional<int64_t> start = call.getStartCycles();
  if (!start)
    return call.emitOpError("is not placed; schedule it before writing it "
                            "out");
  if (callee
          .walk([](mlir::Operation *made) {
            return pulse::makesMeasurement(made) &&
                           (made->hasAttr(pulse::kReadoutNumberAttr) ||
                            made->hasAttr(pulse::kReadoutIterationAttr))
                       ? mlir::WalkResult::interrupt()
                       : mlir::WalkResult::advance();
          })
          .wasInterrupted())
    return call.emitOpError("calls @")
           << call.getCallee()
           << ", whose readouts are numbered in the kernel "
              "(pulse.readout_number); such a call cannot be written out";
  if (callee
          .walk([](pulse::ScheduleBlockOp) {
            return mlir::WalkResult::interrupt();
          })
          .wasInterrupted())
    return call.emitOpError("calls @")
           << call.getCallee()
           << ", which holds a pulse.schedule_block; write its blocks out "
              "first";
  llvm::ArrayRef<int64_t> outer = call.getPeriodCycles();
  mlir::Block &body = callee.getBody().front();
  mlir::IRMapping mapping;
  mapping.map(body.getArguments(), call.getArgs());
  mlir::OpBuilder builder(call);
  auto shift = [&](mlir::Operation *op) {
    std::optional<int64_t> local = pulse::calls::startCycles(op);
    if (!local)
      return;
    pulse::calls::setStartCycles(op, *start + *local);
    llvm::SmallVector<int64_t> periods(outer);
    llvm::append_range(periods, pulse::calls::periodCycles(op));
    pulse::calls::setPeriodCycles(op, periods);
  };
  // A kernel's call of a definition numbers the readouts it writes out
  // among the kernel's (pulse.readout_numbers), in the callee's order.
  // A discardable attribute: read without the op's inherent ones, which a
  // call that states none never holds. A call without any (one of a loaded
  // module) is not read by name.
  mlir::DictionaryAttr discardable = call->getDiscardableAttrDictionary();
  const bool stated = !discardable.empty();
  auto numbers = stated ? mlir::dyn_cast_or_null<mlir::DenseI64ArrayAttr>(
                              discardable.get("pulse.readout_numbers"))
                        : mlir::DenseI64ArrayAttr();
  // The loop iterations the kernel gave the call, where the passes copied
  // it out of or within a loop: its readouts take them.
  mlir::Attribute iterations =
      numbers ? discardable.get(pulse::kReadoutIterationAttr)
              : mlir::Attribute();
  size_t numbered = 0;
  // Spacing for an update bus numbers the operations a call writes out
  // from the call's first number (pulse.op_id), each by its place in the
  // function (pulse.op_local).
  auto firstId = stated ? mlir::dyn_cast_or_null<mlir::IntegerAttr>(
                              discardable.get("pulse.op_id"))
                        : mlir::IntegerAttr();
  mlir::StringAttr fromCall;
  for (mlir::Operation &op : body.without_terminator()) {
    mlir::Operation *copy = builder.clone(op, mapping);
    copy->walk(shift);
    if (firstId) [[unlikely]]
      copy->walk([&](mlir::Operation *inner) {
        if (auto local = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
                inner->getDiscardableAttr("pulse.op_local"))) {
          inner->setAttr("pulse.op_id", mlir::IntegerAttr::get(
                                            firstId.getType(),
                                            firstId.getInt() + local.getInt()));
          inner->removeAttr("pulse.op_local");
        }
      });
    if (numbers) [[unlikely]]
      copy->walk([&](pulse::ReadoutOp readout) {
        if (numbered < static_cast<size_t>(numbers.size())) {
          readout->setAttr(pulse::kReadoutNumberAttr,
                           mlir::IntegerAttr::get(
                               mlir::IntegerType::get(call.getContext(), 64),
                               numbers[numbered++]));
          if (iterations)
            readout->setAttr(pulse::kReadoutIterationAttr, iterations);
        }
      });
    if (callSites)
      copy->walk([&](mlir::Operation *inner) {
        inner->setLoc(mlir::CallSiteLoc::get(inner->getLoc(), call.getLoc()));
      });
    if (mark) [[unlikely]]
      copy->walk([&](pulse::DriveBasebandOp baseband) {
        if (!fromCall)
          fromCall = mlir::StringAttr::get(baseband->getContext(),
                                           pulse::kFromCallAttr);
        baseband->setAttr(fromCall, mark);
      });
  }
  llvm::SmallVector<mlir::Value> results;
  for (mlir::Value value : body.getTerminator()->getOperands())
    results.push_back(mapping.lookupOrDefault(value));
  // The k-th line result continues the k-th line operand (pulse-verify).
  int64_t duration = call.getDurationCycles().value_or(0);
  auto length =
      callee->getAttrOfType<mlir::IntegerAttr>(pulse::kLengthCyclesAttr);
  if (length && duration > length.getInt()) {
    llvm::DenseMap<unsigned, int64_t> ends = lineEnds(callee);
    // Of each line type, the operands in order: the k-th result of a type
    // continues the k-th operand of it.
    llvm::DenseMap<mlir::Type, llvm::SmallVector<unsigned, 2>> operandsOf;
    for (auto [index, arg] : llvm::enumerate(call.getArgs()))
      if (isLineType(arg.getType()))
        operandsOf[arg.getType()].push_back(static_cast<unsigned>(index));
    llvm::DenseMap<mlir::Type, size_t> rankOf;
    for (mlir::Value &result : results) {
      if (!isLineType(result.getType()))
        continue;
      auto &operands = operandsOf[result.getType()];
      size_t rank = rankOf[result.getType()]++;
      if (rank >= operands.size())
        return call.emitOpError("calls @")
               << call.getCallee() << ", which returns a line it does not take";
      unsigned arg = operands[rank];
      auto end = ends.find(arg);
      if (end == ends.end() || end->second >= duration)
        continue;
      mlir::Location loc = call.getLoc();
      mlir::Value cycles = mlir::arith::ConstantIntOp::create(
          builder, loc, duration - end->second, 64);
      mlir::Value span = pulse::DurationFromIntOp::create(
          builder, loc, pulse::DurationType::get(call.getContext()), cycles);
      auto wait =
          pulse::WaitOp::create(builder, loc, result.getType(), result, span);
      // Its own setters: the generic setTiming has its hot callers.
      wait.setStartCycles(*start + end->second);
      wait.setDurationCycles(duration - end->second);
      wait.setPeriodCycles(outer);
      result = wait->getResult(0);
    }
  }
  call->replaceAllUsesWith(results);
  call->erase();
  return mlir::success();
}

/// Write out every pulse.call of `module` (pulse::expandCalls).
static mlir::LogicalResult expandAllCalls(
    mlir::ModuleOp module, bool callSites,
    const llvm::DenseMap<mlir::Operation *, mlir::ArrayAttr> *marks = nullptr) {
  mlir::SymbolTable symbols(module);
  llvm::DenseSet<mlir::Operation *> done, active, called;
  bool failed = false;
  std::function<void(mlir::func::FuncOp)> expandIn =
      [&](mlir::func::FuncOp function) {
        if (done.contains(function) || failed)
          return;
        if (!active.insert(function).second) {
          function.emitError("calls itself through pulse.call");
          failed = true;
          return;
        }
        llvm::SmallVector<pulse::CallOp> calls;
        function.walk([&](pulse::CallOp call) { calls.push_back(call); });
        for (pulse::CallOp call : calls) {
          auto callee = symbols.lookup<mlir::func::FuncOp>(
              call.getCalleeAttr().getAttr());
          if (!callee || callee.isExternal()) {
            call.emitOpError("calls '")
                << call.getCallee() << "', which has no body here";
            failed = true;
            return;
          }
          called.insert(callee);
          expandIn(callee);
          mlir::ArrayAttr mark =
              marks ? marks->lookup(call.getOperation()) : mlir::ArrayAttr();
          if (failed ||
              mlir::failed(expandCall(call, callee, callSites, mark))) {
            failed = true;
            return;
          }
        }
        active.erase(function);
        done.insert(function);
      };
  for (auto function :
       llvm::make_early_inc_range(module.getOps<mlir::func::FuncOp>()))
    expandIn(function);
  if (failed)
    return mlir::failure();
  // A function a call ran plays on the lines it is given, so it is no
  // program of its own: once no call runs it, it is taken out. So are the
  // copies of definitions the schedule passes made, and the definitions
  // they were made of, once their copies are gone: a copy names its
  // definition, so the copies go first.
  llvm::SetVector<mlir::Operation *> order;
  llvm::SmallVector<mlir::Operation *> sources;
  for (auto function : module.getOps<mlir::func::FuncOp>())
    if (auto from = function->getAttrOfType<mlir::FlatSymbolRefAttr>(
            pulse::kScheduledFromAttr)) [[unlikely]] {
      order.insert(function);
      if (mlir::Operation *source = symbols.lookup(from.getValue()))
        sources.push_back(source);
    }
  order.insert(called.begin(), called.end());
  order.insert(sources.begin(), sources.end());
  // The uses of each symbol are counted in one walk of the module, and a
  // function taken out gives up the uses it held: asking the module about
  // each function would walk all of it for each.
  std::optional<mlir::SymbolTable::UseRange> uses =
      mlir::SymbolTable::getSymbolUses(module.getOperation());
  if (!uses) {
    for (mlir::Operation *function : order)
      if (mlir::SymbolTable::symbolKnownUseEmpty(function, module))
        function->erase();
    return mlir::success();
  }
  llvm::DenseMap<mlir::StringAttr, int64_t> count;
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<mlir::StringAttr, 1>>
      heldBy;
  for (const mlir::SymbolTable::SymbolUse &use : *uses) {
    mlir::StringAttr root = use.getSymbolRef().getRootReference();
    ++count[root];
    if (mlir::Operation *top =
            module.getBody()->findAncestorOpInBlock(*use.getUser()))
      heldBy[top].push_back(root);
  }
  for (mlir::Operation *function : order) {
    if (count.lookup(mlir::SymbolTable::getSymbolName(function)) != 0)
      continue;
    for (mlir::StringAttr root : heldBy.lookup(function))
      --count[root];
    function->erase();
  }
  return mlir::success();
}

/// Write out every pulse.call of the module (pulse::expandCalls).
struct PulseExpandCallsPass
    : public mlir::PassWrapper<PulseExpandCallsPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseExpandCallsPass)

  llvm::StringRef getArgument() const override { return "pulse-expand-calls"; }
  llvm::StringRef getDescription() const override {
    return "Write out placed pulse.call ops at their starts";
  }
  void runOnOperation() override {
    if (mlir::failed(expandAllCalls(getOperation(), false)))
      signalPassFailure();
  }
};

} // namespace

namespace pulse {
std::unique_ptr<mlir::Pass> createPulseExpandCallsPass() {
  return std::make_unique<PulseExpandCallsPass>();
}

mlir::LogicalResult expandCalls(mlir::ModuleOp module, bool callSites) {
  return expandAllCalls(module, callSites);
}

mlir::LogicalResult expandCallsMarked(mlir::ModuleOp module,
                                      mlir::Operation *entry) {
  // Only a pulse on a coupling line is marked: a module without one is
  // written out as expandCalls writes it.
  if (!pulse::saysCouplingLines(module)) [[likely]]
    return expandAllCalls(module, false);
  // Each call of the entry, by the definition it runs (a copy the schedule
  // passes made names the one it was made of) and its rank among the
  // entry's calls of that definition, in program order.
  llvm::DenseMap<mlir::Operation *, mlir::ArrayAttr> marks;
  llvm::StringMap<int64_t> counts;
  llvm::StringMap<llvm::StringRef> names;
  mlir::MLIRContext *context = module.getContext();
  mlir::IntegerType i64 = mlir::IntegerType::get(context, 64);
  entry->walk([&](pulse::CallOp call) {
    auto [known, fresh] = names.try_emplace(call.getCallee());
    if (fresh)
      known->second = pulse::definitionName(module, call.getCallee());
    llvm::StringRef name = known->second;
    int64_t index = counts[name]++;
    marks[call.getOperation()] =
        mlir::ArrayAttr::get(context, {mlir::StringAttr::get(context, name),
                                       mlir::IntegerAttr::get(i64, index)});
  });
  return expandAllCalls(module, false, &marks);
}
} // namespace pulse
