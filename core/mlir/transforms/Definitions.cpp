// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The step from a calibration definition to the function a pulse.call runs
// (cudaq-pulse/Transforms/Definitions.h), and pulse-make-callees.
//
// The definition's body is copied into a new function; each line it gets
// from a qudit becomes an argument, each qudit argument goes, and the
// function returns the lines and tones it takes. Nothing of the schedule
// moves: the callee's operations start where the definition's do.

#include "cudaq-pulse/Transforms/Definitions.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <optional>
#include <set>
#include <string>
#include <vector>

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

#include "cudaq-pulse/Analysis/CallTiming.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"

namespace pulse {
namespace {

/// The name a callee is printed under for its digest.
constexpr llvm::StringLiteral kUnnamed = "callee";

bool isToneChange(mlir::Operation *op) {
  return mlir::isa<ShiftPhaseOp, SetPhaseOp, ShiftFrequencyOp, SetFrequencyOp>(
      op);
}

bool isTimed(mlir::Operation *op) {
  return pulse::isOneOf<DriveOp, ReadoutOp, ProbeOp, WaitOp, DriveBasebandOp>(
      op);
}

/// A line's type, a coupling line's included: what a callee takes and
/// returns the last version of.
bool isLineOfCallee(mlir::Type type) {
  return isLinearPulseType(type) || mlir::isa<CouplingLineType>(type);
}

/// The argument of `entry` that `value` continues, or null.
mlir::BlockArgument rootOf(mlir::Value value, mlir::Block &entry) {
  while (mlir::Value before = linearPredecessor(value))
    value = before;
  auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
  return argument && argument.getOwner() == &entry ? argument
                                                   : mlir::BlockArgument();
}

/// `op` as printed, for its digest and to compare two callees.
std::string printed(mlir::Operation *op) {
  std::string text;
  llvm::raw_string_ostream os(text);
  op->print(os, mlir::OpPrintingFlags().useLocalScope());
  return text;
}

/// The first 8 hex digits of the SHA-256 of `text`.
std::string digestOf(llvm::StringRef text) {
  llvm::SHA256 hash;
  hash.update(text);
  std::array<uint8_t, 32> sum = hash.final();
  return llvm::toHex(llvm::ArrayRef<uint8_t>(sum).take_front(4),
                     /*LowerCase=*/true);
}

/// The lines of one qudit of a definition: where it gets them, and the
/// callee's arguments for them.
struct Qudit {
  mlir::Operation *drive = nullptr, *readout = nullptr;
  mlir::BlockArgument driveLine, driveTone, readoutLine, readoutTone;
  /// The drive line is only synced with the qudit's other lines, and its
  /// controller has none: the callee leaves it out.
  bool dropDrive = false;
  /// A coupling line the definition gets reaches the qudit.
  bool coupled = false;
};

/// The drive line `acquisition` gets and each version of it the syncs make,
/// with those syncs in block order; empty where a version is used by
/// anything but a sync, or the tone is used: a drive line that is only
/// synced with other lines.
llvm::SmallVector<mlir::Operation *> onlySynced(mlir::Operation *acquisition) {
  llvm::SmallVector<mlir::Operation *> syncs;
  if (!acquisition->getResult(1).use_empty())
    return {};
  llvm::SmallVector<mlir::Value> versions{acquisition->getResult(0)};
  while (!versions.empty()) {
    mlir::Value version = versions.pop_back_val();
    for (mlir::OpOperand &use : version.getUses()) {
      if (!mlir::isa<SyncOp>(use.getOwner()))
        return {};
      syncs.push_back(use.getOwner());
      versions.push_back(use.getOwner()->getResult(use.getOperandNumber()));
    }
  }
  llvm::sort(syncs, [](mlir::Operation *a, mlir::Operation *b) {
    return a->isBeforeInBlock(b);
  });
  syncs.erase(std::unique(syncs.begin(), syncs.end()), syncs.end());
  syncs.insert(syncs.begin(), acquisition);
  return syncs;
}

/// The value `value` is a version of: the result of its line's acquisition.
mlir::Value lineOf(mlir::Value value) {
  while (mlir::Value before = linearPredecessor(value))
    value = before;
  return value;
}

/// Takes the drive line of `synced` (onlySynced: its acquisition, then its
/// syncs) out, keeping the order it gave: each sync keeps its other lines
/// and takes those of the sync before it on the drive line, at the
/// versions that sync left (what followed the drive line at a sync followed
/// the lines it was synced with before); a sync left with one line goes,
/// and the acquisition goes. "" where done; otherwise why the order cannot
/// be kept, and nothing is changed: a line carried to a later sync is used
/// by something between the two, which that sync would then wait for too.
std::string dropSynced(llvm::ArrayRef<mlir::Operation *> synced) {
  llvm::DenseSet<mlir::Operation *> old(synced.begin(), synced.end());
  // First the check, on the syncs as they are: each line of a sync carried
  // to a later one keeps its version until then.
  {
    llvm::DenseSet<mlir::Value> versions{synced.front()->getResult(0)};
    llvm::SmallVector<mlir::Value> pending;
    for (mlir::Operation *sync : synced.drop_front()) {
      llvm::DenseSet<mlir::Value> here;
      llvm::SmallVector<mlir::Value> left;
      for (auto [operand, result] :
           llvm::zip(sync->getOperands(), sync->getResults())) {
        if (versions.contains(operand)) {
          versions.insert(result);
          continue;
        }
        here.insert(lineOf(operand));
        left.push_back(result);
      }
      for (mlir::Value version : pending) {
        if (here.contains(lineOf(version)))
          continue;
        for (mlir::Operation *user : version.getUsers())
          if (!old.contains(user) && user->isBeforeInBlock(sync))
            return "syncs it with other lines, and a '" +
                   user->getName().getStringRef().str() +
                   "' between two of those syncs plays on one of them: "
                   "without the drive line the order cannot be kept";
        left.push_back(version);
      }
      pending = std::move(left);
    }
  }
  llvm::DenseSet<mlir::Value> versions{synced.front()->getResult(0)};
  llvm::SmallVector<mlir::Value> pending;
  for (mlir::Operation *sync : synced.drop_front()) {
    llvm::DenseSet<mlir::Value> here;
    for (mlir::Value operand : sync->getOperands())
      if (!versions.contains(operand))
        here.insert(lineOf(operand));
    // The lines of the sync before on the drive line that this one does not
    // hold: carried, each from its version there, in the drive line's place.
    llvm::SmallVector<mlir::Value> carried;
    for (mlir::Value version : pending)
      if (here.insert(lineOf(version)).second)
        carried.push_back(version);
    pending.clear();
    llvm::SmallVector<mlir::Value> kept, replaced;
    for (auto [operand, result] :
         llvm::zip(sync->getOperands(), sync->getResults())) {
      if (versions.contains(operand)) {
        versions.insert(result);
        kept.append(carried);
        replaced.append(carried);
        carried.clear();
        continue;
      }
      kept.push_back(operand);
      replaced.push_back(result);
    }
    if (kept.size() <= 1) {
      if (!kept.empty()) {
        if (replaced.front() != kept.front())
          replaced.front().replaceAllUsesWith(kept.front());
        pending.push_back(kept.front());
      }
      continue;
    }
    mlir::OpBuilder builder(sync);
    mlir::OperationState state(sync->getLoc(), SyncOp::getOperationName());
    state.addOperands(kept);
    for (mlir::Value line : kept)
      state.addTypes(line.getType());
    mlir::Operation *fewer = builder.create(state);
    for (auto [before, was, now] :
         llvm::zip(kept, replaced, fewer->getResults())) {
      if (was == before)
        before.replaceAllUsesExcept(now, fewer);
      else
        was.replaceAllUsesWith(now);
      pending.push_back(now);
    }
  }
  for (mlir::Operation *op : llvm::reverse(synced))
    op->erase();
  return {};
}

} // namespace

mlir::FailureOr<mlir::func::FuncOp> makeCallee(mlir::func::FuncOp definition,
                                               llvm::StringRef name,
                                               llvm::ArrayRef<QuditLines> lines,
                                               mlir::ModuleOp module) {
  mlir::SymbolTable symbols(module);
  return makeCallee(definition, name, lines, symbols);
}

mlir::FailureOr<mlir::func::FuncOp> makeCallee(mlir::func::FuncOp definition,
                                               llvm::StringRef name,
                                               llvm::ArrayRef<QuditLines> lines,
                                               mlir::SymbolTable &symbols) {
  auto refuse = [&]() {
    return definition.emitError("the definition ") << name << " ";
  };
  if (name.empty())
    return definition.emitError(
        "a callee is named after its definition, and no name is given");
  if (definition.isExternal())
    return refuse() << "has no body";
  if (!definition.getBody().hasOneBlock())
    return refuse() << "branches between several blocks";
  if (scheduleStateOf(definition) != ScheduleState::Timed)
    return refuse() << "is not scheduled (" << kScheduleStateAttr
                    << " = #pulse.schedule_state<timed>): a definition is "
                       "scheduled on its own";
  size_t qudits = 0;
  for (mlir::Type type : definition.getArgumentTypes()) {
    if (mlir::isa<QuditType>(type))
      ++qudits;
    else if (!type.isF64() && !type.isInteger(64) &&
             !mlir::isa<WaveformType>(type))
      return refuse() << "takes a " << type
                      << "; a definition takes qudits, f64, i64 and waveforms";
  }
  if (!qudits)
    return refuse() << "takes no qudit; a definition is a function of the "
                       "qudits it plays on";
  if (!lines.empty() && lines.size() != qudits)
    return refuse() << "takes " << qudits << " qudit(s), and the lines of "
                    << lines.size() << " are given";
  for (mlir::Type type : definition.getResultTypes())
    if (!mlir::isa<MeasurementType>(type))
      return refuse() << "returns a " << type
                      << "; a definition returns nothing, or the "
                         "measurements its readouts make";

  mlir::Block &body = definition.getBody().front();
  for (mlir::Operation &op : body) {
    if (op.getNumRegions() || mlir::isa<CallOp, mlir::func::CallOp>(op) ||
        mlir::isa<QuditAllocOp>(op) ||
        op.getName().getDialectNamespace() == "classical" ||
        op.hasAttr("pulse.variable_wait"))
      return refuse() << "holds a '" << op.getName().getStringRef()
                      << "'; a definition holds drives, readouts, waits, "
                         "syncs, changes of a tone's phase or frequency, "
                         "pulses on coupling lines and the values they read";
    if (auto drive = mlir::dyn_cast<DriveOp>(op);
        drive && mlir::isa<CouplingLineType>(drive->getOperand(0).getType()))
      return refuse() << "drives a coupling line at a tone; a definition "
                         "drives a coupling line at baseband "
                         "(pulse.drive_baseband) only, yet";
    if ((isTimed(&op) || isToneChange(&op)) && !calls::startCycles(&op))
      return refuse() << "holds a '" << op.getName().getStringRef()
                      << "' that is not placed: a definition is scheduled on "
                         "its own";
  }

  // Per qudit, in argument order, where the definition gets its lines.
  llvm::SmallVector<Qudit, 2> found(qudits);
  size_t place = 0;
  for (mlir::BlockArgument argument : body.getArguments()) {
    if (!mlir::isa<QuditType>(argument.getType()))
      continue;
    Qudit &qudit = found[place];
    for (mlir::Operation *user : argument.getUsers()) {
      if (mlir::isa<GetCouplingLineOp>(user)) {
        qudit.coupled = true;
        continue;
      }
      bool drive = mlir::isa<GetDriveLineOp>(user);
      if (!drive && !mlir::isa<GetReadoutLineOp>(user))
        return refuse() << "uses its qudit " << place
                        << " for more than its lines (a '"
                        << user->getName().getStringRef() << "')";
      mlir::Operation *&got = drive ? qudit.drive : qudit.readout;
      if (got)
        return refuse() << "gets the " << (drive ? "drive" : "readout")
                        << " line of its qudit " << place << " twice";
      got = user;
    }
    QuditLines has = lines.empty() ? QuditLines{} : lines[place];
    if (!qudit.drive && !qudit.readout && !qudit.coupled)
      return refuse() << "gets no line of its qudit " << place
                      << "; a definition plays on each qudit it takes";
    if (qudit.drive && !has.drive) {
      // A drive line the definition only syncs with the qudit's readout
      // line: left out where the qudit has none, as a readout written in
      // place has no drive line to sync with.
      if (!qudit.readout || onlySynced(qudit.drive).empty())
        return refuse() << "drives its qudit " << place
                        << ", whose controller has no drive line for it";
      qudit.dropDrive = true;
    }
    if (qudit.readout && !has.readout)
      return refuse() << "reads out its qudit " << place
                      << ", whose controller has no readout line for it";
    ++place;
  }

  // The callee: the definition's body, its lines as arguments. Not in the
  // module until it is named.
  mlir::MLIRContext *context = definition.getContext();
  mlir::OwningOpRef<mlir::func::FuncOp> made(mlir::func::FuncOp::create(
      definition.getLoc(), kUnnamed, definition.getFunctionType()));
  mlir::IRMapping mapping;
  definition.getBody().cloneInto(&made->getBody(), mapping);
  mlir::Block &entry = made->getBody().front();
  for (size_t at = 0; at < found.size(); ++at)
    if (Qudit &qudit = found[at]; qudit.dropDrive) {
      std::string why = dropSynced(onlySynced(mapping.lookup(qudit.drive)));
      if (!why.empty())
        return refuse() << "gets the drive line of its qudit " << at
                        << ", whose controller has none, and " << why;
      qudit.drive = nullptr;
    }
  auto take = [&](mlir::Operation *acquisition, mlir::Type line,
                  mlir::BlockArgument &lineArgument,
                  mlir::BlockArgument &toneArgument) {
    lineArgument = entry.addArgument(line, definition.getLoc());
    toneArgument =
        entry.addArgument(ToneType::get(context), definition.getLoc());
    if (!acquisition)
      return;
    mlir::Operation *copy = mapping.lookup(acquisition);
    copy->getResult(0).replaceAllUsesWith(lineArgument);
    copy->getResult(1).replaceAllUsesWith(toneArgument);
    copy->erase();
  };
  place = 0;
  for (Qudit &qudit : found) {
    QuditLines has = lines.empty() ? QuditLines{} : lines[place++];
    // A drive line the definition gets, or one to sync with a readout; a
    // qudit reached through coupling lines alone takes none.
    if (qudit.drive || (has.drive && qudit.readout))
      take(qudit.drive, DriveLineType::get(context), qudit.driveLine,
           qudit.driveTone);
    if (qudit.readout)
      take(qudit.readout, ReadoutLineType::get(context), qudit.readoutLine,
           qudit.readoutTone);
  }
  // Then each coupling line the definition gets, in the order it gets
  // them: an argument of the callee, which states the places of the qudits
  // each reaches (pulse.coupling_qudits), so that a call can be checked to
  // hand it the line of the qudits it passes the other lines of.
  llvm::SmallVector<mlir::Attribute> reached;
  // Only a definition that gets a coupling line looks for its fetches.
  if (llvm::any_of(found, [](const Qudit &qudit) { return qudit.coupled; }))
      [[unlikely]] {
    llvm::DenseMap<mlir::Value, int64_t> places;
    int64_t at = 0;
    for (mlir::BlockArgument argument : entry.getArguments())
      if (mlir::isa<QuditType>(argument.getType()))
        places[argument] = at++;
    llvm::SmallVector<GetCouplingLineOp> fetches(
        entry.getOps<GetCouplingLineOp>());
    std::set<std::vector<int64_t>> seen;
    for (GetCouplingLineOp fetch : fetches) {
      std::vector<int64_t> qudits;
      for (mlir::Value qudit : fetch.getQudits()) {
        auto found = places.find(qudit);
        if (found == places.end())
          return refuse() << "gets a coupling line of a qudit it does not take";
        qudits.push_back(found->second);
      }
      std::vector<int64_t> key = qudits;
      llvm::sort(key);
      if (!seen.insert(key).second)
        return refuse() << "gets the coupling line of its qudits "
                        << llvm::join(llvm::map_range(key,
                                                      [](int64_t place) {
                                                        return std::to_string(
                                                            place);
                                                      }),
                                      ", ")
                        << " twice";
      mlir::BlockArgument line = entry.addArgument(
          CouplingLineType::get(context), definition.getLoc());
      fetch.getLine().replaceAllUsesWith(line);
      fetch.erase();
      reached.push_back(mlir::DenseI64ArrayAttr::get(context, qudits));
    }
  }
  for (unsigned index = entry.getNumArguments(); index-- > 0;)
    if (mlir::isa<QuditType>(entry.getArgument(index).getType()))
      entry.eraseArgument(index);

  // Each line's time after each operation, in the block's order.
  llvm::DenseMap<mlir::Value, int64_t> free;
  auto timeOf = [&](mlir::Operation &op) {
    if (isTimed(&op)) {
      free[op.getResult(0)] =
          *calls::startCycles(&op) + *calls::durationCycles(&op);
    } else if (mlir::isa<SyncOp>(op)) {
      int64_t at = 0;
      for (mlir::Value line : op.getOperands())
        at = std::max(at, free.lookup(line));
      for (mlir::Value line : op.getResults())
        free[line] = at;
    }
  };
  // A qudit read out by a callee that takes its drive line: the drive line
  // and the readout line synced before its first readout.
  place = 0;
  for (Qudit &qudit : found) {
    size_t at = place++;
    if (!qudit.readoutLine || !qudit.driveLine)
      continue;
    free.clear();
    // The first readout or probe: a probe plays what its acquisitions
    // measure.
    mlir::Operation *first = nullptr;
    mlir::Value latest = qudit.driveLine;
    for (mlir::Operation &op : entry) {
      if (pulse::isOneOf<ReadoutOp, ProbeOp>(op) &&
          rootOf(op.getOperand(0), entry) == qudit.readoutLine) {
        first = &op;
        break;
      }
      timeOf(op);
      for (mlir::Value result : op.getResults())
        if (mlir::isa<DriveLineType>(result.getType()) &&
            rootOf(result, entry) == qudit.driveLine)
          latest = result;
    }
    if (!first)
      continue;
    auto synced = first->getOperand(0).getDefiningOp<SyncOp>();
    if (synced && llvm::any_of(synced->getOperands(), [&](mlir::Value line) {
          return rootOf(line, entry) == qudit.driveLine;
        }))
      continue;
    int64_t start = *calls::startCycles(first);
    int64_t driven = free.lookup(latest);
    if (driven > start)
      return refuse() << "reads out its qudit " << at << " at cycle " << start
                      << ", and its drive line is busy until cycle " << driven
                      << ": a readout of a qudit follows its gates (the "
                         "callee syncs the qudit's drive line and readout "
                         "line before its first readout)";
    mlir::Value line = first->getOperand(0);
    int64_t held = std::max(driven, free.lookup(line));
    mlir::OpBuilder builder(first);
    mlir::OperationState state(first->getLoc(), SyncOp::getOperationName());
    state.addOperands({latest, line});
    state.addTypes({latest.getType(), line.getType()});
    mlir::Operation *sync = builder.create(state);
    latest.replaceAllUsesExcept(sync->getResult(0), sync);
    line.replaceAllUsesExcept(sync->getResult(1), sync);
    for (mlir::Operation *op = sync->getNextNode(); op; op = op->getNextNode())
      if (isTimed(op) && rootOf(op->getOperand(0), entry) == qudit.driveLine &&
          *calls::startCycles(op) < held)
        return refuse() << "has a '" << op->getName().getStringRef()
                        << "' on the drive line of its qudit " << at
                        << " at cycle " << *calls::startCycles(op)
                        << ", which the sync before the qudit's first "
                           "readout holds until cycle "
                        << held;
  }

  // It returns the last version of each line and tone it takes, then what
  // the definition returns.
  llvm::DenseMap<mlir::Value, mlir::Value> last;
  for (mlir::BlockArgument argument : entry.getArguments())
    last[argument] = argument;
  int64_t length = 0;
  for (mlir::Operation &op : entry) {
    if (std::optional<int64_t> start = calls::startCycles(&op))
      length =
          std::max(length, *start + calls::durationCycles(&op).value_or(0));
    for (mlir::Value result : op.getResults())
      if (isLineOfCallee(result.getType()))
        if (mlir::BlockArgument root = rootOf(result, entry))
          last[root] = result;
  }
  mlir::Operation *terminator = entry.getTerminator();
  llvm::SmallVector<mlir::Value> results;
  llvm::SmallVector<mlir::Type> resultTypes;
  for (mlir::BlockArgument argument : entry.getArguments())
    if (isLineOfCallee(argument.getType())) {
      results.push_back(last[argument]);
      resultTypes.push_back(argument.getType());
    }
  for (mlir::Value value : terminator->getOperands()) {
    results.push_back(value);
    resultTypes.push_back(value.getType());
  }
  terminator->setOperands(results);
  made->setFunctionType(
      mlir::FunctionType::get(context, entry.getArgumentTypes(), resultTypes));
  made->setPrivate();
  (*made)->setAttr(
      kLengthCyclesAttr,
      mlir::IntegerAttr::get(mlir::IntegerType::get(context, 64), length));
  (*made)->setAttr(kScheduleStateAttr,
                   ScheduleStateAttr::get(context, ScheduleState::Timed));
  if (!reached.empty())
    (*made)->setAttr(kCouplingQuditsAttr,
                     mlir::ArrayAttr::get(context, reached));

  std::string symbol = (name + "." + digestOf(printed(*made))).str();
  // The definition it is made of, for pulse.from_call on its pulses on
  // coupling lines: not in the digest.
  if (!reached.empty())
    (*made)->setAttr(kMadeFromAttr, mlir::StringAttr::get(context, name));
  made->setSymName(symbol);
  if (mlir::Operation *existing = symbols.lookup(symbol)) {
    auto same = mlir::dyn_cast<mlir::func::FuncOp>(existing);
    if (same && printed(same) == printed(*made))
      return same;
    return refuse() << "makes @" << symbol << ", and the module holds another @"
                    << symbol;
  }
  mlir::func::FuncOp callee = made.release();
  // At the end of the module: the name is free, so the table keeps it.
  symbols.insert(callee);
  return callee;
}

namespace {

struct MakeCalleesPass
    : public mlir::PassWrapper<MakeCalleesPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MakeCalleesPass)

  llvm::StringRef getArgument() const override { return "pulse-make-callees"; }
  llvm::StringRef getDescription() const override {
    return "Make the function a pulse.call runs of each private function of "
           "qudits";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    llvm::SmallVector<mlir::func::FuncOp> definitions;
    for (auto function : module.getOps<mlir::func::FuncOp>())
      if (function.isPrivate() &&
          llvm::any_of(function.getArgumentTypes(), [](mlir::Type type) {
            return mlir::isa<QuditType>(type);
          }))
        definitions.push_back(function);
    // One table for the module: each callee is looked up and added in it.
    mlir::SymbolTable symbols(module);
    for (mlir::func::FuncOp definition : definitions)
      if (mlir::failed(
              makeCallee(definition, definition.getSymName(), {}, symbols)))
        return signalPassFailure();
  }
};

// Registered where it is defined, as a source of each binary that runs it
// (BroadcastLines.cpp).
mlir::PassRegistration<MakeCalleesPass> registration;

} // namespace

std::unique_ptr<mlir::Pass> createPulseMakeCalleesPass() {
  return std::make_unique<MakeCalleesPass>();
}

} // namespace pulse
