//===- WithoutCouplingLines.cpp - A program without its coupling lines ----===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// PulseModule::without_coupling_lines (WithoutCouplingLines.h): the
// scheduled module of a program that holds coupling lines, copied, with
// every op on a coupling line erased, so that the walks and the exports of
// a program without one read the rest (backends._without_coupling_lines).
//
// A coupling line is a value of type !pulse.coupling_line. The tone of one
// (a pump) is a !pulse.tone, told apart from the drive and readout tones by
// where it comes from: a pulse.tone marked pulse.coupling_tone, then each
// value it continues as (the tone a drive or a phase or frequency change
// gives back, a loop's round argument and result, a branch's result, a
// called function's argument and the call's result). Both are "coupling
// values" here.
//
// Each op that acts on a coupling value alone is erased: it fetches the
// line, drives it, waits on it, makes or changes its tone. Each op that
// carries coupling values among others loses them: a sync its coupling
// lines (a sync left with one line is erased: it holds nothing back), a
// loop the round arguments and results that carry them, a branch its
// results, a call its arguments and results, a function its arguments and
// results. The ops that only fed an erased op (its waveform, its length)
// go as well. Every other op stays where it is, with its times: nothing is
// scheduled again. The lines left keep the order they were fetched in.
//
//===----------------------------------------------------------------------===//

#include "WithoutCouplingLines.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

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

#include "cudaq-pulse/Analysis/Variant.h"
// clang-format on

#include <string>

namespace {

using mlir::Operation;
using mlir::Value;

/// A phase or frequency change of a tone.
bool changesTone(Operation *op) {
  return mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                   pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op);
}

/// A pulse.leave_if (PulseLeaveIf.h): a flag, then the values it carries,
/// each given back as one of its results.
bool leavesIf(Operation *op) {
  return op->getName().getStringRef() == "pulse.leave_if";
}

class Eraser {
public:
  explicit Eraser(mlir::ModuleOp module) : module_(module) {}

  /// Erase every coupling value of the module and what acts on it; false,
  /// with why(), where one reaches an op this does not cut.
  bool run() {
    module_.walk([&](pulse::CallOp call) {
      if (auto function = mlir::dyn_cast_or_null<mlir::func::FuncOp>(
              call.getCalledFunction()))
        callsOf_[function].push_back(call);
    });
    if (!findTones() || !plan())
      return false;
    cut();
    module_->removeAttr(pulse::kCouplingLinesAttr);
    // The names uniqued once, not once per op.
    mlir::MLIRContext *context = module_.getContext();
    auto followed = mlir::StringAttr::get(context, pulse::kFollowedAttr);
    auto unplaced = mlir::StringAttr::get(context, pulse::kUnplacedAttr);
    module_.walk([&](Operation *op) {
      op->removeAttr(followed);
      op->removeAttr(unplaced);
    });
    if (mlir::failed(mlir::verify(module_)))
      return refuse("the program without its coupling lines is not a valid "
                    "module");
    return true;
  }

  const std::string &why() const { return why_; }

private:
  bool refuse(const std::string &what) {
    if (why_.empty())
      why_ = what;
    return false;
  }

  bool refuse(Operation *op, const char *what) {
    return refuse("a coupling line or its tone " + std::string(what) + " " +
                  op->getName().getStringRef().str() +
                  ", which the program without its coupling lines does not "
                  "cut yet");
  }

  bool coupling(Value value) const {
    return mlir::isa<pulse::CouplingLineType>(value.getType()) ||
           tones_.contains(value);
  }

  void addTone(Value value) {
    if (tones_.insert(value).second)
      pending_.push_back(value);
  }

  /// The tones of coupling lines: each pulse.tone marked
  /// pulse.coupling_tone, and every value it continues as.
  bool findTones() {
    module_.walk([&](pulse::ToneOp tone) {
      if (tone->hasAttr(pulse::kCouplingToneAttr))
        addTone(tone.getResult());
    });
    while (!pending_.empty()) {
      Value tone = pending_.pop_back_val();
      for (mlir::OpOperand &use : tone.getUses()) {
        Operation *user = use.getOwner();
        unsigned at = use.getOperandNumber();
        if (mlir::isa<pulse::DriveOp>(user) || changesTone(user)) {
          for (Value result : user->getResults())
            if (mlir::isa<pulse::ToneType>(result.getType()))
              addTone(result);
        } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(user)) {
          unsigned k = at - loop.getNumControlOperands();
          addTone(loop.getRegionIterArgs()[k]);
          addTone(loop->getResult(k));
        } else if (mlir::isa<mlir::scf::YieldOp>(user)) {
          Operation *parent = user->getParentOp();
          if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent)) {
            addTone(loop.getRegionIterArgs()[at]);
            addTone(loop->getResult(at));
          } else if (mlir::isa<mlir::scf::IfOp>(parent)) {
            addTone(parent->getResult(at));
          } else {
            return refuse(parent, "is carried by");
          }
        } else if (auto call = mlir::dyn_cast<pulse::CallOp>(user)) {
          auto function = mlir::dyn_cast_or_null<mlir::func::FuncOp>(
              call.getCalledFunction());
          if (!function || function.isExternal())
            return refuse(user, "is passed to");
          addTone(function.getArgument(at));
        } else if (mlir::isa<mlir::func::ReturnOp>(user)) {
          auto function = user->getParentOfType<mlir::func::FuncOp>();
          for (pulse::CallOp call : callsOf_.lookup(function))
            addTone(call->getResult(at));
        } else if (leavesIf(user)) {
          addTone(user->getResult(at - 1));
        } else {
          return refuse(user, "is read by");
        }
      }
    }
    return true;
  }

  /// Whether `op` acts on coupling values alone, and goes whole.
  bool alone(Operation *op) const {
    if (mlir::isa<pulse::GetCouplingLineOp, pulse::DriveBasebandOp>(op))
      return true;
    if (mlir::isa<pulse::ToneOp>(op))
      return op->hasAttr(pulse::kCouplingToneAttr);
    if (mlir::isa<pulse::DriveOp, pulse::WaitOp, pulse::GetCurrentTimeOp>(op) ||
        changesTone(op))
      return coupling(op->getOperand(0));
    return false;
  }

  /// The places among `values` that are not coupling values.
  llvm::BitVector cutFrom(mlir::ValueRange values) const {
    llvm::BitVector cut(values.size());
    for (auto [k, value] : llvm::enumerate(values))
      if (coupling(value))
        cut.set(k);
    return cut;
  }

  static llvm::SmallVector<Value> kept(mlir::ValueRange values,
                                       const llvm::BitVector &cut) {
    llvm::SmallVector<Value> out;
    for (auto [k, value] : llvm::enumerate(values))
      if (!cut.test(k))
        out.push_back(value);
    return out;
  }

  /// What is cut from each op, found before anything is cut; false where a
  /// coupling value reaches an op this does not cut, or where what a loop,
  /// branch, call or function takes and gives back do not agree.
  bool plan() {
    bool known = true;
    module_.walk([&](Operation *op) {
      if (!known)
        return;
      if (alone(op)) {
        for (Value result : op->getResults())
          if (!coupling(result) && !result.use_empty()) {
            known = refuse(*result.getUsers().begin(), "has its time read by");
            return;
          }
        alone_.push_back(op);
        return;
      }
      if (auto function = mlir::dyn_cast<mlir::func::FuncOp>(op)) {
        if (function.isExternal())
          return;
        llvm::BitVector arguments = cutFrom(function.getArguments());
        llvm::BitVector results(function.getNumResults());
        function.walk([&](mlir::func::ReturnOp ret) {
          if (ret->getParentOp() == function)
            results |= cutFrom(ret.getOperands());
        });
        for (auto [k, type] : llvm::enumerate(function.getResultTypes()))
          if (mlir::isa<pulse::CouplingLineType>(type))
            results.set(k);
        for (pulse::CallOp call : callsOf_.lookup(function))
          if (cutFrom(call->getOperands()) != arguments ||
              cutFrom(call->getResults()) != results) {
            known = refuse(call, "is taken and given back unlike the "
                                 "function it calls by");
            return;
          }
        if (arguments.any() || results.any())
          functions_.push_back({function, arguments, results});
        return;
      }
      llvm::BitVector operands = cutFrom(op->getOperands());
      llvm::BitVector results = cutFrom(op->getResults());
      if (operands.none() && results.none())
        return;
      if (mlir::isa<mlir::scf::YieldOp, mlir::func::ReturnOp>(op)) {
        terminators_.push_back({op, operands});
      } else if (mlir::isa<pulse::SyncOp>(op)) {
        rebuilt_.push_back({op, operands, results});
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        llvm::BitVector rounds = cutFrom(loop.getRegionIterArgs());
        llvm::BitVector yielded =
            cutFrom(loop.getBody()->getTerminator()->getOperands());
        llvm::BitVector inits = cutFrom(loop.getInitArgs());
        if (rounds != results || yielded != results || inits != results) {
          known = refuse(op, "is taken and given back unequally by");
          return;
        }
        rebuilt_.push_back({op, operands, results});
      } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
        for (mlir::Region *arm :
             {&branch.getThenRegion(), &branch.getElseRegion()})
          if (!arm->empty() &&
              cutFrom(arm->front().getTerminator()->getOperands()) != results) {
            known = refuse(op, "is given unequally by the arms of");
            return;
          }
        rebuilt_.push_back({op, operands, results});
      } else if (mlir::isa<pulse::CallOp>(op)) {
        rebuilt_.push_back({op, operands, results});
      } else if (leavesIf(op)) {
        llvm::BitVector values = operands;
        values >>= 1;
        values.resize(results.size());
        if (operands.test(0) || values != results) {
          known = refuse(op, "is taken and given back unequally by");
          return;
        }
        rebuilt_.push_back({op, operands, results});
      } else {
        known = refuse(op, operands.any() ? "is read by" : "is made by");
      }
    });
    if (!known)
      return false;
    // A coupling value is made by an op cut here, or is a round argument
    // of a loop or an argument of a function cut here.
    bool made = true;
    module_.walk([&](mlir::Block *block) {
      Operation *owner = block->getParentOp();
      if (mlir::isa<mlir::scf::ForOp, mlir::func::FuncOp>(owner))
        return;
      for (Value argument : block->getArguments())
        if (coupling(argument))
          made = refuse(owner, "is an argument of a region of");
    });
    return made;
  }

  /// A copy of `op` before it, with the operands `operands` and the
  /// results of types `types`, its attributes and properties, and its
  /// regions moved in.
  static Operation *rebuild(Operation *op, mlir::ValueRange operands,
                            mlir::TypeRange types) {
    mlir::OpBuilder builder(op);
    mlir::OperationState state(op->getLoc(), op->getName());
    state.addOperands(operands);
    state.addTypes(types);
    state.addAttributes(llvm::to_vector(op->getDiscardableAttrs()));
    for (unsigned k = 0; k < op->getNumRegions(); ++k)
      state.addRegion();
    Operation *made = builder.create(state);
    // An op without properties has no storage to copy from.
    if (op->getPropertiesStorageSize() != 0)
      made->copyProperties(op->getPropertiesStorage());
    for (unsigned k = 0; k < op->getNumRegions(); ++k)
      made->getRegion(k).takeBody(op->getRegion(k));
    return made;
  }

  void cut() {
    // What feeds the ops erased whole, found before any operand is dropped:
    // their waveforms, lengths and values, erased below where nothing else
    // reads them.
    llvm::SetVector<Operation *> fed;
    for (Operation *op : alone_)
      for (Value operand : op->getOperands())
        if (Operation *from = operand.getDefiningOp())
          fed.insert(from);
    // The values a terminator gives back, without the coupling ones.
    for (auto &[op, operands] : terminators_)
      op->setOperands(kept(op->getOperands(), operands));
    // Each op that carries coupling values among others, again without
    // them; the op it replaces is erased below with the ops that act on
    // coupling values alone.
    llvm::SmallVector<Operation *> erased(alone_.begin(), alone_.end());
    for (auto &[op, operands, results] : rebuilt_) {
      llvm::SmallVector<Value> given = kept(op->getOperands(), operands);
      llvm::SmallVector<Value> before = kept(op->getResults(), results);
      erased.push_back(op);
      if (mlir::isa<pulse::SyncOp>(op) && given.size() < 2) {
        // A sync of one line holds nothing back.
        if (!given.empty())
          before.front().replaceAllUsesWith(given.front());
        continue;
      }
      llvm::SmallVector<mlir::Type> types;
      for (Value value : before)
        types.push_back(value.getType());
      Operation *made = rebuild(op, given, types);
      for (auto [was, now] : llvm::zip(before, made->getResults()))
        was.replaceAllUsesWith(now);
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(made)) {
        // Its round arguments: the induction variable, then one per result.
        llvm::BitVector rounds = results;
        rounds.resize(results.size() + 1);
        rounds <<= 1;
        mlir::Block *body = loop.getBody();
        for (unsigned k : rounds.set_bits())
          body->getArgument(k).dropAllUses();
        body->eraseArguments(rounds);
      }
    }
    for (auto &[function, arguments, results] : functions_) {
      for (unsigned k : arguments.set_bits())
        function.getArgument(k).dropAllUses();
      (void)function.eraseArguments(arguments);
      (void)function.eraseResults(results);
      // What a definition's callee states of its coupling-line arguments
      // (pulse.coupling_qudits, Definitions.h), all of them cut.
      function->removeAttr("pulse.coupling_qudits");
    }
    for (Operation *op : erased)
      op->dropAllUses();
    for (Operation *op : erased)
      op->dropAllReferences();
    llvm::SmallPtrSet<Operation *, 16> gone;
    for (Operation *op : erased) {
      gone.insert(op);
      fed.remove(op);
      op->erase();
    }
    while (!fed.empty()) {
      Operation *op = fed.pop_back_val();
      if (gone.contains(op) || !mlir::isOpTriviallyDead(op))
        continue;
      for (Value operand : op->getOperands())
        if (Operation *from = operand.getDefiningOp())
          if (!gone.contains(from))
            fed.insert(from);
      gone.insert(op);
      op->erase();
    }
  }

  struct Terminator {
    Operation *op;
    llvm::BitVector operands;
  };
  struct Carrier {
    Operation *op;
    llvm::BitVector operands, results;
  };
  struct Function {
    mlir::func::FuncOp function;
    llvm::BitVector arguments, results;
  };

  mlir::ModuleOp module_;
  llvm::DenseMap<mlir::func::FuncOp, llvm::SmallVector<pulse::CallOp>> callsOf_;
  llvm::DenseSet<Value> tones_;
  llvm::SmallVector<Value> pending_;
  llvm::SmallVector<Operation *> alone_;
  llvm::SmallVector<Terminator> terminators_;
  llvm::SmallVector<Carrier> rebuilt_;
  llvm::SmallVector<Function> functions_;
  std::string why_;
};

} // namespace

namespace cudaq_pulse {

mlir::OwningOpRef<mlir::ModuleOp> withoutCouplingLines(mlir::ModuleOp module,
                                                       std::string &why) {
  mlir::OwningOpRef<mlir::ModuleOp> copy(module.clone());
  Eraser eraser(*copy);
  if (!eraser.run()) {
    why = eraser.why();
    return {};
  }
  return copy;
}

} // namespace cudaq_pulse
