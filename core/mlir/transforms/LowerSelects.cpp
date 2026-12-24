// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Lower the values a condition selects while the program runs: each
// `arith.select` of numbers or waveforms, as a measurement-conditioned if
// leaves on a name the arms set differently.
//
// A use of a select stays where the target takes that parameter at run time:
// the amplitude of a waveform or the factor of `pulse.scale` ("amplitude"),
// the phase of `pulse.shift_phase` and `pulse.set_phase` ("phase"), and the
// frequency of `pulse.shift_frequency` and `pulse.set_frequency`
// ("frequency"), for the kinds the `runtime` option lists. Arithmetic between
// the select and the op is looked through.
//
// Every other op a select reaches (a duration, a waveform's shape, a waveform
// chosen whole, anything that moves ops in time) runs in both arms of an
// `scf.if` on the select's condition instead: the first op with effects the
// select's value reaches is copied into each arm, with the pure ops between
// them, the select replaced by that arm's value. That op is the one a
// program writing the op in both arms of the if would have; a value that
// leaves a region copies the op that holds the region. Selects that are
// left without uses are erased.
//
// The copies in each arm read that arm's value of every select on the same
// condition, the same value or a `pulse.is_set` of the same measurement: an
// op that reads several values one if chose runs once in each arm.
//
// An op that sends a request to a classical function is copied with the ops
// after it, up to the last that takes the answer or computes from it: a
// call's future and answers stay in the arm that makes the call, as in a
// program that writes the call in both arms. Ops among them that read
// nothing the copies make, such as a drive or readout on another line, move
// before the if instead and run once, unconditionally.
//
// A function with a select carries `pulse.selected_values`: scheduling then
// starts every op once all its operands are available, so an op that reads a
// selected value, kept or copied into the arms, waits for the condition's
// measurement either way.
//
// A select of an i1 is a condition on measurement results a kernel kept in a
// value: an if on it becomes ifs on the measurements, in the order the
// condition reads them. Each copy of the if folds the condition with the
// arm's value, and takes its arm where that decides it, so a measurement is
// tested only where the condition still depends on it: the ifs a kernel
// that writes the condition in the if itself gets. Those selects alone do
// not mark the function.

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/FoldUtils.h"

#include "cudaq-pulse/Transforms/Passes.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include <string>
#include <vector>

namespace {

constexpr llvm::StringLiteral kSelectedValues = "pulse.selected_values";

/// The run-time parameter `use` sets, or "" for one that only a copy of its
/// op in each arm can take.
llvm::StringRef kindOf(mlir::OpOperand &use) {
  mlir::Operation *op = use.getOwner();
  auto amplitudeIf = [&](mlir::OpOperand &amplitude) {
    return &use == &amplitude ? llvm::StringRef("amplitude") : "";
  };
  if (auto square = mlir::dyn_cast<pulse::SquarePulseOp>(op))
    return &use == &square.getDurationMutable() ? "" : "amplitude";
  if (auto wf = mlir::dyn_cast<pulse::GaussianPulseOp>(op))
    return amplitudeIf(wf.getAmplitudeMutable());
  if (auto wf = mlir::dyn_cast<pulse::GaussianSquarePulseOp>(op))
    return amplitudeIf(wf.getAmplitudeMutable());
  if (auto wf = mlir::dyn_cast<pulse::DRAGPulseOp>(op))
    return amplitudeIf(wf.getAmplitudeMutable());
  if (auto wf = mlir::dyn_cast<pulse::CosinePulseOp>(op))
    return amplitudeIf(wf.getAmplitudeMutable());
  if (auto wf = mlir::dyn_cast<pulse::TanhRampOp>(op))
    return amplitudeIf(wf.getAmplitudeMutable());
  if (auto scale = mlir::dyn_cast<pulse::PulseScaleOp>(op))
    return amplitudeIf(scale.getScaleMutable());
  if (auto frame = mlir::dyn_cast<pulse::ShiftPhaseOp>(op))
    return &use == &frame.getPhaseRadMutable() ? "phase" : "";
  if (auto frame = mlir::dyn_cast<pulse::SetPhaseOp>(op))
    return &use == &frame.getPhaseRadMutable() ? "phase" : "";
  if (auto frame = mlir::dyn_cast<pulse::ShiftFrequencyOp>(op))
    return &use == &frame.getFrequencyHzMutable() ? "frequency" : "";
  if (auto frame = mlir::dyn_cast<pulse::SetFrequencyOp>(op))
    return &use == &frame.getFrequencyHzMutable() ? "frequency" : "";
  return "";
}

/// Arithmetic a selected number passes through on its way to the op that
/// takes it.
bool isArithmetic(mlir::Operation *op) {
  return op->getDialect() && op->getDialect()->getNamespace() == "arith" &&
         op->getNumRegions() == 0 && mlir::isMemoryEffectFree(op);
}

/// An op that reading a selected value only computes from it: one without
/// effects, or that only allocates its result (a new tone).
bool computesOnly(mlir::Operation *op) {
  return op->getNumRegions() == 0 &&
         !op->hasTrait<mlir::OpTrait::IsTerminator>() &&
         (mlir::isMemoryEffectFree(op) ||
          mlir::hasSingleEffect<mlir::MemoryEffects::Allocate>(op));
}

class Lowering {
public:
  Lowering(mlir::func::FuncOp function, llvm::ArrayRef<std::string> kinds)
      : function(function) {
    for (const std::string &kind : kinds)
      runtime.insert(kind);
  }

  mlir::LogicalResult run() {
    bool selects = false, conditions = false;
    function.walk([&](mlir::arith::SelectOp select) {
      if (!select.getType().isInteger(1)) {
        selects = true;
        return mlir::WalkResult::interrupt();
      }
      conditions = true;
      return mlir::WalkResult::advance();
    });
    if (conditions) {
      // The true and false a condition is built from, as constants that
      // fold with it in each copy.
      mlir::OperationFolder folder(function.getContext());
      function.walk([&](mlir::arith::CmpIOp compare) {
        if (mlir::matchPattern(compare.getLhs(), mlir::m_Constant()) &&
            mlir::matchPattern(compare.getRhs(), mlir::m_Constant()))
          (void)folder.tryToFold(compare);
      });
    }
    if (selects)
      function->setAttr(kSelectedValues,
                        mlir::UnitAttr::get(function.getContext()));
    // Whether an op can lose a use other than with the dead op that has it:
    // in the arms folded for a select of an i1, or with the ops in a
    // condition's own branch.
    bool folds = false;
    function.walk([&](mlir::arith::SelectOp select) {
      mlir::Operation *def = select.getCondition().getDefiningOp();
      folds |= select.getType().isInteger(1) || (def && def->getNumRegions());
    });
    // The op of the body that the search for the next select to lower
    // starts after. The selects up to it reach no op to copy, and copying
    // ops for other selects keeps what each use takes, so they never will.
    mlir::Operation *settled = nullptr;
    while (true) {
      mlir::arith::SelectOp select;
      mlir::Operation *anchor = nullptr;
      bool deferred = false;
      auto visit = [&](mlir::arith::SelectOp candidate) {
        // A select an elif nests in another is copied after it, into the
        // arm that reads it only.
        if (llvm::any_of(candidate->getUses(), [&](mlir::OpOperand &use) {
              auto outer =
                  mlir::dyn_cast<mlir::arith::SelectOp>(use.getOwner());
              return outer && use.getOperandNumber() != 0 && firstAnchor(outer);
            })) {
          deferred = true;
          return mlir::WalkResult::advance();
        }
        if (mlir::Operation *found = firstAnchor(candidate)) {
          select = candidate;
          anchor = found;
          return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
      };
      mlir::Region &body = function.getBody();
      mlir::Operation *next = settled;
      for (mlir::Block &block : body) {
        for (mlir::Operation &op : llvm::make_range(
                 settled ? std::next(settled->getIterator()) : block.begin(),
                 block.end())) {
          if (op.walk(visit).wasInterrupted())
            break;
          // In a body of one block, lowering erases an op with effects
          // only after the select it lowers, or when the op makes a
          // condition: the next search can start after this one, unless a
          // select up to here waits for the one an elif nests it in.
          if (body.hasOneBlock() && !deferred && !computesOnly(&op) &&
              llvm::none_of(op.getResultTypes(),
                            [](mlir::Type type) { return type.isInteger(1); }))
            next = &op;
        }
        if (anchor)
          break;
      }
      if (failed)
        return mlir::failure();
      if (!anchor)
        break;
      settled = next;
      if (mlir::failed(duplicate(anchor, select)))
        return mlir::failure();
      eraseDead();
      // Unless arms fold, an op without effects that is still read loses a
      // read only when eraseDead erases the op that reads it, and then
      // looks at it again: it need not wait in `dead`.
      if (!folds)
        dead.remove_if([](mlir::Operation *op) { return computesOnly(op); });
    }
    eraseDead();
    return mlir::success();
  }

private:
  /// The ops `value` reaches through arithmetic, as the uses that take it.
  void takers(mlir::Value value, llvm::SmallVectorImpl<mlir::OpOperand *> &out,
              llvm::DenseSet<mlir::Value> &seen) {
    // The values being followed, the innermost last, each with the use it
    // is at: a value's uses in their order, and what an arithmetic use
    // computes followed to its end before the next use.
    struct Following {
      mlir::Value::use_iterator at, end;
    };
    llvm::SmallVector<Following, 16> following;
    auto follow = [&](mlir::Value next) {
      if (seen.insert(next).second)
        following.push_back({next.use_begin(), next.use_end()});
    };
    follow(value);
    while (!following.empty()) {
      Following &last = following.back();
      if (last.at == last.end) {
        following.pop_back();
        continue;
      }
      mlir::OpOperand &use = *last.at++;
      mlir::Operation *owner = use.getOwner();
      if (isArithmetic(owner) && !(mlir::isa<mlir::arith::SelectOp>(owner) &&
                                   use.getOperandNumber() == 0)) {
        // The first result is followed first: it is pushed last.
        for (mlir::Value result : llvm::reverse(owner->getResults()))
          follow(result);
        continue;
      }
      out.push_back(&use);
    }
  }

  /// The first op that must run in both arms of an if on `select`'s
  /// condition: the first op with effects that a use the target cannot take
  /// at run time reaches.
  mlir::Operation *firstAnchor(mlir::arith::SelectOp select) {
    llvm::SmallVector<mlir::OpOperand *> uses;
    llvm::DenseSet<mlir::Value> seen;
    takers(select.getResult(), uses, seen);
    for (mlir::OpOperand *use : uses) {
      if (runtime.contains(kindOf(*use)))
        continue;
      if (mlir::Operation *anchor = anchorOf(use->getOwner()))
        return anchor;
    }
    return nullptr;
  }

  /// The op with effects that the value of `op` reaches first.
  mlir::Operation *anchorOf(mlir::Operation *op) {
    llvm::SmallVector<mlir::Operation *> work{op};
    llvm::DenseSet<mlir::Operation *> seen;
    while (!work.empty()) {
      mlir::Operation *current = work.pop_back_val();
      if (!seen.insert(current).second)
        continue;
      if (computesOnly(current)) {
        for (mlir::Value result : current->getResults())
          for (mlir::Operation *user : result.getUsers())
            work.push_back(user);
        continue;
      }
      if (current->hasTrait<mlir::OpTrait::IsTerminator>()) {
        mlir::Operation *parent = current->getParentOp();
        if (!parent || mlir::isa<mlir::func::FuncOp>(parent)) {
          current->emitError("a value a measurement selects is returned; "
                             "use it in the program instead");
          failed = true;
          return nullptr;
        }
        return parent;
      }
      return current;
    }
    return nullptr;
  }

  /// The condition of `select`, where `anchor` is: a measurement's
  /// `pulse.is_set` made inside the anchor is made again before it.
  mlir::Value conditionAt(mlir::Operation *anchor,
                          mlir::arith::SelectOp select) {
    mlir::Value condition = select.getCondition();
    mlir::Operation *def = condition.getDefiningOp();
    if (!def || !anchor->isAncestor(def))
      return condition;
    auto isSet = mlir::dyn_cast<pulse::IsSetOp>(def);
    if (isSet) {
      mlir::Operation *measured = isSet.getMeasurement().getDefiningOp();
      if (!measured || !anchor->isAncestor(measured)) {
        mlir::OpBuilder builder(anchor);
        return pulse::IsSetOp::create(builder, isSet.getLoc(),
                                      builder.getI1Type(),
                                      isSet.getMeasurement())
            .getResult();
      }
    }
    anchor->emitError("a value a measurement selects reaches this op, "
                      "which also makes the measurement; use the value "
                      "inside the branch where it is chosen");
    failed = true;
    return {};
  }

  /// The ops that go into the arms with `anchor`, in their order, and the
  /// values they make that stay there.
  struct Copied {
    llvm::SmallVector<mlir::Operation *, 1> ops;
    llvm::DenseSet<mlir::Value> kept;
  };

  /// `anchor`, and when it makes a call's future, the ops after it in its
  /// block up to the last that reads the future, an answer taken from it,
  /// or what pure ops compute from those. Ops in that run that read
  /// nothing the copied ops make, pure or not, are moved before `anchor`:
  /// they do not depend on the call, so they stay one unconditional op.
  Copied copiedWith(mlir::Operation *anchor) {
    Copied copied;
    copied.ops.push_back(anchor);
    mlir::Block *block = anchor->getBlock();
    mlir::Operation *last = anchor;
    llvm::DenseSet<mlir::Value> made;
    auto note = [&](mlir::Operation *op) {
      bool computes = computesOnly(op) || mlir::isa<classical::WaitOp>(op);
      for (mlir::Value result : op->getResults()) {
        made.insert(result);
        if (!computes && !mlir::isa<classical::FutureType>(result.getType()))
          continue;
        copied.kept.insert(result);
        for (mlir::Operation *user : result.getUsers())
          if (mlir::Operation *at = block->findAncestorOpInBlock(*user);
              at && !at->hasTrait<mlir::OpTrait::IsTerminator>() &&
              last->isBeforeInBlock(at))
            last = at;
      }
    };
    note(anchor);
    llvm::SmallVector<mlir::Operation *> moved;
    for (mlir::Operation *op = anchor->getNextNode();
         op && last != anchor && !last->isBeforeInBlock(op);
         op = op->getNextNode()) {
      bool reads = false;
      op->walk([&](mlir::Operation *inner) {
        reads = llvm::any_of(inner->getOperands(), [&](mlir::Value operand) {
          return made.contains(operand);
        });
        return reads ? mlir::WalkResult::interrupt()
                     : mlir::WalkResult::advance();
      });
      if (!reads) {
        moved.push_back(op);
        continue;
      }
      copied.ops.push_back(op);
      note(op);
    }
    for (mlir::Operation *op : moved)
      op->moveBefore(anchor);
    return copied;
  }

  /// Copy `anchor` into both arms of an if on `select`'s condition, with
  /// the pure ops between them; each arm reads that arm's value instead.
  mlir::LogicalResult duplicate(mlir::Operation *anchor,
                                mlir::arith::SelectOp select) {
    mlir::Value condition = conditionAt(anchor, select);
    if (!condition)
      return mlir::failure();
    bool inside = anchor->isAncestor(select);
    Copied copies = copiedWith(anchor);
    llvm::SmallVector<mlir::arith::SelectOp> selects{select};
    if (!inside)
      sameCondition(select, copies.ops, selects);
    llvm::SetVector<mlir::Operation *> between;
    if (!inside)
      collectBetween(copies.ops, selects, between);

    // What the arms yield: the results an op after the copies reads, and
    // those nothing reads but values that stay in the arms.
    mlir::Block *block = anchor->getBlock();
    llvm::SmallPtrSet<mlir::Operation *, 4> isCopy(copies.ops.begin(),
                                                   copies.ops.end());
    auto outside = [&](mlir::OpOperand &use) {
      return !isCopy.contains(block->findAncestorOpInBlock(*use.getOwner()));
    };
    llvm::SmallVector<mlir::Value> leaving;
    for (mlir::Operation *op : copies.ops)
      for (mlir::Value result : op->getResults())
        if (result.use_empty() ? !copies.kept.contains(result)
                               : llvm::any_of(result.getUses(), outside))
          leaving.push_back(result);

    mlir::OpBuilder builder(anchor);
    // A condition's measurement is tested where its if is, as an if on it
    // tests it.
    if (auto isSet = condition.getDefiningOp<pulse::IsSetOp>();
        isSet && select.getType().isInteger(1))
      condition = pulse::IsSetOp::create(
          builder, isSet.getLoc(), builder.getI1Type(), isSet.getMeasurement());
    auto branch = mlir::scf::IfOp::create(builder, anchor->getLoc(),
                                          mlir::ValueRange(leaving).getTypes(),
                                          condition, /*withElseRegion=*/true);
    for (bool taken : {true, false}) {
      mlir::Block *arm = taken ? branch.thenBlock() : branch.elseBlock();
      if (!arm->empty())
        arm->getTerminator()->erase();
      mlir::OpBuilder inArm = mlir::OpBuilder::atBlockEnd(arm);
      mlir::Value chosen =
          taken ? select.getTrueValue() : select.getFalseValue();
      mlir::IRMapping mapping;
      if (!inside)
        mapping.map(select.getResult(), chosen);
      auto take = [&](mlir::arith::SelectOp each) {
        mapping.map(each.getResult(),
                    mapping.lookupOrDefault(taken ? each.getTrueValue()
                                                  : each.getFalseValue()));
      };
      for (mlir::arith::SelectOp other : llvm::drop_begin(selects))
        take(other);
      // A select computed from another on the condition takes its arm's
      // value where it is, after what that value is computed from.
      llvm::SmallVector<mlir::Operation *> computed;
      for (mlir::Operation *op : between) {
        auto each = mlir::dyn_cast<mlir::arith::SelectOp>(op);
        if (each && llvm::is_contained(selects, each))
          take(each);
        else
          computed.push_back(inArm.clone(*op, mapping));
      }
      for (mlir::Operation *op : copies.ops)
        inArm.clone(*op, mapping);
      // What only the other arm's value of such a select reads.
      for (mlir::Operation *op : llvm::reverse(computed))
        if (op->use_empty())
          op->erase();
      if (inside) {
        mlir::Value copied = mapping.lookup(select.getResult());
        copied.replaceAllUsesWith(mapping.lookupOrDefault(chosen));
        copied.getDefiningOp()->erase();
      }
      llvm::SmallVector<mlir::Value> yielded;
      for (mlir::Value value : leaving)
        yielded.push_back(mapping.lookup(value));
      mlir::scf::YieldOp::create(inArm, anchor->getLoc(), yielded);
      if (llvm::any_of(selects, [](mlir::arith::SelectOp each) {
            return each.getType().isInteger(1);
          }))
        decide(arm);
    }
    for (auto [value, result] : llvm::zip_equal(leaving, branch.getResults()))
      value.replaceUsesWithIf(result, outside);
    for (mlir::Operation *op : between)
      dead.insert(op);
    for (mlir::arith::SelectOp each : selects)
      dead.insert(each);
    if (mlir::Operation *def = select.getCondition().getDefiningOp())
      if (!anchor->isAncestor(def))
        dead.insert(def);
    dead.remove_if([&](mlir::Operation *op) {
      return llvm::any_of(copies.ops, [&](mlir::Operation *copy) {
        return copy->isAncestor(op);
      });
    });
    for (mlir::Operation *op : llvm::reverse(copies.ops))
      op->erase();
    return mlir::success();
  }

  /// Fold the pure ops of `arm`, a copy for one value of a condition's
  /// select, and replace an if they decide with the arm it takes.
  void decide(mlir::Block *arm) {
    mlir::OperationFolder folder(function.getContext());
    for (mlir::Operation &op : llvm::make_early_inc_range(*arm))
      if (isArithmetic(&op))
        (void)folder.tryToFold(&op);
    for (mlir::Operation &op : llvm::make_early_inc_range(*arm)) {
      auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op);
      llvm::APInt taken;
      if (!branch || !mlir::matchPattern(branch.getCondition(),
                                         mlir::m_ConstantInt(&taken)))
        continue;
      mlir::Block *body =
          taken.isZero() ? branch.elseBlock() : branch.thenBlock();
      if (!body) {
        branch.erase();
        continue;
      }
      auto yield = mlir::cast<mlir::scf::YieldOp>(body->getTerminator());
      branch->replaceAllUsesWith(yield.getOperands());
      arm->getOperations().splice(mlir::Block::iterator(branch),
                                  body->getOperations(), body->begin(),
                                  mlir::Block::iterator(yield));
      branch.erase();
    }
  }

  /// The other selects on the condition of `select` that `copies` read
  /// through pure ops outside them: on the same value, or on another
  /// `pulse.is_set` of the same measurement, as a kernel makes one for
  /// each select.
  void sameCondition(mlir::arith::SelectOp select,
                     llvm::ArrayRef<mlir::Operation *> copies,
                     llvm::SmallVectorImpl<mlir::arith::SelectOp> &out) {
    auto isSet = select.getCondition().getDefiningOp<pulse::IsSetOp>();
    auto same = [&](mlir::Value condition) {
      if (condition == select.getCondition())
        return true;
      auto other = condition.getDefiningOp<pulse::IsSetOp>();
      return isSet && other && other.getMeasurement() == isSet.getMeasurement();
    };
    llvm::SmallVector<mlir::Value> work;
    for (mlir::Operation *copy : copies)
      copy->walk([&](mlir::Operation *op) {
        llvm::append_range(work, op->getOperands());
      });
    llvm::DenseSet<mlir::Operation *> seen;
    while (!work.empty()) {
      mlir::Operation *def = work.pop_back_val().getDefiningOp();
      if (!def || !computesOnly(def) || !seen.insert(def).second ||
          llvm::any_of(copies, [&](mlir::Operation *copy) {
            return copy->isAncestor(def);
          }))
        continue;
      if (auto other = mlir::dyn_cast<mlir::arith::SelectOp>(def);
          other && other != select && same(other.getCondition()))
        out.push_back(other);
      llvm::append_range(work, def->getOperands());
    }
  }

  /// The pure ops outside `copies` that compute what they read from
  /// `selects`, in an order that defines each before its uses.
  void collectBetween(llvm::ArrayRef<mlir::Operation *> copies,
                      llvm::ArrayRef<mlir::arith::SelectOp> selects,
                      llvm::SetVector<mlir::Operation *> &between) {
    auto inCopies = [&](mlir::Operation *op) {
      return llvm::any_of(
          copies, [&](mlir::Operation *copy) { return copy->isAncestor(op); });
    };
    // What the selects' values reach through pure ops.
    llvm::DenseSet<mlir::Operation *> reached;
    llvm::SmallVector<mlir::Operation *> work;
    for (mlir::arith::SelectOp select : selects)
      for (mlir::Operation *user : select->getUsers())
        work.push_back(user);
    while (!work.empty()) {
      mlir::Operation *op = work.pop_back_val();
      if (!computesOnly(op) || inCopies(op) || !reached.insert(op).second)
        continue;
      for (mlir::Value result : op->getResults())
        for (mlir::Operation *user : result.getUsers())
          work.push_back(user);
    }
    // Of those, the ones the copies read, operands first.
    // The ops being placed, the innermost last, each with the operand it
    // is at: an op goes in once those its operands need are in.
    llvm::SmallVector<std::pair<mlir::Operation *, unsigned>, 16> placing;
    auto visit = [&](mlir::Value value) {
      auto open = [&](mlir::Value read) {
        mlir::Operation *def = read.getDefiningOp();
        if (def && reached.contains(def) && !between.contains(def))
          placing.emplace_back(def, 0);
      };
      open(value);
      while (!placing.empty()) {
        auto &[def, at] = placing.back();
        if (between.contains(def)) {
          placing.pop_back();
        } else if (at < def->getNumOperands()) {
          open(def->getOperand(at++));
        } else {
          between.insert(def);
          placing.pop_back();
        }
      }
    };
    for (mlir::Operation *copy : copies)
      copy->walk([&](mlir::Operation *op) {
        for (mlir::Value operand : op->getOperands())
          visit(operand);
      });
  }

  /// Erase the ops copied into arms, the selects they read and their
  /// conditions, once nothing uses them.
  void eraseDead() {
    // The ops still to look at, and those erased: an op is looked at again
    // when one that used it goes, so each is looked at once per use.
    llvm::SmallVector<mlir::Operation *, 16> todo(dead.begin(), dead.end());
    llvm::DenseSet<mlir::Operation *> erased;
    while (!todo.empty()) {
      mlir::Operation *op = todo.pop_back_val();
      if (erased.contains(op) || !op->use_empty())
        continue;
      for (mlir::Value operand : op->getOperands())
        if (mlir::Operation *def = operand.getDefiningOp())
          if (computesOnly(def) &&
              !mlir::isa<pulse::QuditAllocOp, pulse::GetDriveLineOp,
                         pulse::GetReadoutLineOp>(def)) {
            dead.insert(def);
            todo.push_back(def);
          } else if (dead.contains(def)) {
            // A condition's op, dead whatever it is: looked at again too.
            todo.push_back(def);
          }
      // An op with regions (a condition's own branch) takes the uses of
      // the ops in them with it: every dead op is looked at again.
      if (op->getNumRegions())
        todo.append(dead.begin(), dead.end());
      erased.insert(op);
      op->erase();
    }
    dead.remove_if([&](mlir::Operation *op) { return erased.contains(op); });
  }

  mlir::func::FuncOp function;
  llvm::StringSet<> runtime;
  llvm::SetVector<mlir::Operation *> dead;
  bool failed = false;
};

struct PulseLowerSelectsPass
    : public mlir::PassWrapper<PulseLowerSelectsPass,
                               mlir::OperationPass<mlir::func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseLowerSelectsPass)

  PulseLowerSelectsPass() = default;
  PulseLowerSelectsPass(const PulseLowerSelectsPass &other)
      : PassWrapper(other) {}
  explicit PulseLowerSelectsPass(llvm::ArrayRef<std::string> kinds) {
    runtime = kinds;
  }

  llvm::StringRef getArgument() const override { return "pulse-lower-selects"; }
  llvm::StringRef getDescription() const override {
    return "Keep the selected values a target takes at run time; run every "
           "other op that reads one in both arms of an if";
  }
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::scf::SCFDialect>();
  }

  void runOnOperation() override {
    for (const std::string &kind : runtime)
      if (kind != "amplitude" && kind != "phase" && kind != "frequency") {
        getOperation().emitError("unknown run-time parameter '")
            << kind << "'; choose amplitude, phase or frequency";
        return signalPassFailure();
      }
    std::vector<std::string> kinds(runtime.begin(), runtime.end());
    if (mlir::failed(Lowering(getOperation(), kinds).run()))
      signalPassFailure();
  }

  ListOption<std::string> runtime{
      *this, "runtime",
      llvm::cl::desc("Parameters the target takes at run time: amplitude, "
                     "phase, frequency")};
};

} // namespace

namespace pulse {
std::unique_ptr<mlir::Pass> createPulseLowerSelectsPass() {
  return std::make_unique<PulseLowerSelectsPass>();
}

std::unique_ptr<mlir::Pass>
createPulseLowerSelectsPass(llvm::ArrayRef<std::string> runtime) {
  return std::make_unique<PulseLowerSelectsPass>(runtime);
}
} // namespace pulse
