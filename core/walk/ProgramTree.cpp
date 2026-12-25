//===- ProgramTree.cpp - A scheduled program as one tree ------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Compiled twice (cudaq-pulse/Analysis/Variant.h): as itself, and with
// PULSE_COUPLED 1 by ProgramTreeCoupled.cpp, the variant that knows the ops
// of a coupling line and of a move line. What only that variant has is
// under `#if PULSE_COUPLED`, so the tree of a module with neither is made by
// the code that made it before coupling lines were read.
//
// Both are compiled once more with PULSE_EXITS 1 (ProgramTreeExits.cpp,
// ProgramTreeCoupledExits.cpp), the variants that read the places a loop is
// left at run time. What only they have is under `#if PULSE_EXITS`, so the
// tree of a program that leaves no loop is made by the code that made it
// before loops were left.
//
//===----------------------------------------------------------------------===//

#include "ProgramTree.h"
#ifndef PULSE_EXITS
#define PULSE_EXITS 0
#endif

#include "llvm/ADT/DenseMap.h"
#if PULSE_EXITS
#include "llvm/ADT/SmallPtrSet.h"
#endif
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/bit.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

// The dialects' generated classes, in the order their definitions need,
// and after them the headers that read a program's lines and times.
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
#if PULSE_EXITS
#include "cudaq-pulse/Dialect/Pulse/PulseTimingFormat.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIfOp.h.inc"
#endif

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#if PULSE_EXITS
#include "cudaq-pulse/Analysis/RunOutLeave.h"
#endif
// clang-format on

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

namespace {

/// The cycles from its probe's start to the start and to the end of the
/// window of `acquire` once the program's values are bound, as the
/// controller walk lists them (ControllerExpressions::windowCycles, which
/// this follows): the op's own constants, else the whole number `whole`
/// gives for its offset and for its weights' length.
template <typename Whole>
std::pair<std::optional<int64_t>, std::optional<int64_t>>
windowPlace(pulse::AcquireOp acquire, Whole whole) {
  std::optional<int64_t> from = acquire.getWindowStartCycles();
  if (std::optional<int64_t> to = acquire.getWindowEndCycles(); from && to)
    return {from, to};
  if (!from)
    from = whole(acquire.getOffset());
  std::optional<int64_t> length;
  for (mlir::Operation *op = acquire.getWeights().getDefiningOp(); op;
       op = op->getOperand(0).getDefiningOp()) {
    if (auto samples = mlir::dyn_cast<pulse::CustomSamplesOp>(op)) {
      length = samples.getDurationCycles();
      break;
    }
    if (op->getName().getDialectNamespace() != "pulse" ||
        op->getNumOperands() == 0 || op->getNumResults() != 1 ||
        !mlir::isa<pulse::WaveformType>(op->getResult(0).getType()))
      break;
    if (!mlir::isa<pulse::WaveformType>(op->getOperand(0).getType())) {
      length = whole(op->getOperand(0));
      break;
    }
  }
  if (!from || !length)
    return {from, std::nullopt};
  return {from, *from + *length};
}

/// Python failed while the tree was made; its exception is set.
struct PythonFailed {};

/// A reference this scope owns. One made from null is a Python failure.
class Ref {
public:
  explicit Ref(PyObject *object) : object(object) {
    if (!object)
      throw PythonFailed();
  }
  Ref(Ref &&other) noexcept : object(other.object) { other.object = nullptr; }
  Ref(const Ref &) = delete;
  Ref &operator=(const Ref &) = delete;
  ~Ref() { Py_XDECREF(object); }
  PyObject *get() const { return object; }
  PyObject *release() {
    PyObject *given = object;
    object = nullptr;
    return given;
  }

private:
  PyObject *object;
};

Ref number(int64_t value) { return Ref(PyLong_FromLongLong(value)); }

Ref none() {
  Py_INCREF(Py_None);
  return Ref(Py_None);
}

Ref number(std::optional<int64_t> value) {
  return value ? number(*value) : none();
}

Ref truth(bool value) {
  PyObject *object = value ? Py_True : Py_False;
  Py_INCREF(object);
  return Ref(object);
}

Ref text(llvm::StringRef value) {
  return Ref(PyUnicode_FromStringAndSize(
      value.data(), static_cast<Py_ssize_t>(value.size())));
}

Ref list() { return Ref(PyList_New(0)); }

void append(Ref &to, Ref item) {
  if (PyList_Append(to.get(), item.get()) != 0)
    throw PythonFailed();
}

/// A new tuple of `items`, which it takes.
template <typename... Items>
Ref tuple(Items... items) {
  Ref made(PyTuple_New(static_cast<Py_ssize_t>(sizeof...(Items))));
  Py_ssize_t index = 0;
  // PyTuple_SetItem takes the reference, also when it fails.
  bool set =
      ((PyTuple_SetItem(made.get(), index++, items.release()) == 0) && ...);
  if (!set)
    throw PythonFailed();
  return made;
}

/// A number kept per op or value. A type of this file's own: the maps
/// below are then instances that nothing else in the extension shares.
struct Number {
  int64_t at = 0;
};

/// What the walk knows of a value where the program is specialised: that it
/// is known only when the program runs (Unknown), an f64 number (Real), or
/// a constant of another type (Other: an integer of any width, or a float
/// of another width), kept as its attribute so that it folds exactly.
struct Amount {
  enum State : uint8_t { Unknown, Real, Other };
  State state = Unknown;
  double real = 0.0;
  mlir::Attribute other;
};

/// A node kind's Python str (Tree::word()), and the length of its text.
struct Word {
  PyObject *object = nullptr;
  size_t size = 0;
};

/// The Amount of a constant attribute.
Amount amountOfAttribute(mlir::Attribute attribute) {
  if (auto real = mlir::dyn_cast_if_present<mlir::FloatAttr>(attribute))
    if (real.getType().isF64())
      return Amount{Amount::Real, real.getValueAsDouble(), {}};
  if (mlir::isa_and_present<mlir::FloatAttr, mlir::IntegerAttr>(attribute))
    return Amount{Amount::Other, 0.0, attribute};
  return {};
}

/// The number of the operation `op` that a packed site record (a
/// "pulse.site" location) gave it, if any, as PulseModule::siteOf reads it.
Ref opNumberOf(mlir::Operation &op) {
  auto loc = mlir::dyn_cast<mlir::FileLineColLoc>(op.getLoc());
  if (!loc || loc.getFilename().getValue() != "pulse.site")
    return none();
  int64_t line = loc.getLine();
  return number(loc.getColumn() ? -line - 1 : line);
}

bool isLine(mlir::Type type) {
#if PULSE_COUPLED
  return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                   pulse::CouplingLineType, pulse::MoveLineType>(type);
#else
  return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType>(type);
#endif
}

bool isTone(mlir::Type type) { return mlir::isa<pulse::ToneType>(type); }

class Tree {
public:
  Tree(mlir::ModuleOp module, bool calls, llvm::ArrayRef<double> values)
      : module(module), values(values),
        variable(
            mlir::StringAttr::get(module->getContext(), "classical.variable")),
        device(
            mlir::StringAttr::get(module->getContext(), "classical.device")) {
#if PULSE_EXITS
    runsOutLoops = module->hasAttr(pulse::kRunsOutLoopsAttr);
#endif
    if (!calls)
      return;
    module.walk([&](pulse::CallOp call) {
      if (auto target =
              module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr()))
        called.try_emplace(target.getOperation());
    });
    // A copy the schedule passes made under the limits, and the function it
    // was made of, are definitions too, also where no call runs that
    // function any more (its calls run the copy).
    for (mlir::Operation &top : *module.getBody())
      if (auto from = top.getAttrOfType<mlir::FlatSymbolRefAttr>(
              pulse::kScheduledFromAttr)) [[unlikely]] {
        called.try_emplace(&top);
        if (auto source = module.lookupSymbol<mlir::func::FuncOp>(from))
          called.try_emplace(source.getOperation());
      }
  }

  Tree(const Tree &) = delete;
  Tree &operator=(const Tree &) = delete;
  ~Tree() {
    for (auto &entry : floats)
      Py_DECREF(entry.second);
    for (auto &entry : words)
      Py_XDECREF(entry.second.object);
  }

  Ref read() {
    // The lines, in allocation order. Python is asked for nothing inside
    // a walk: a failure there would be thrown through the walk.
    llvm::SmallVector<mlir::Operation *, 8> acquired;
    for (mlir::Operation &top : *module.getBody())
      if (!called.contains(&top))
        top.walk([&](mlir::Operation *op) {
#if PULSE_COUPLED
          if (mlir::isa<pulse::GetCouplingLineOp, pulse::GetMoveLineOp>(op))
            acquired.push_back(op);
#endif
          if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
            acquired.push_back(op);
        });
    Ref lines = list();
    for (mlir::Operation *op : acquired) {
      lineIndex.try_emplace(op, Number{static_cast<int64_t>(lineIndex.size())});
#if PULSE_COUPLED
      // A coupling line is named by every qudit it acts on, in the order
      // its fetch gives them, as lines() lists it: ("coupling", qudits).
      if (mlir::isa<pulse::GetCouplingLineOp>(op)) {
        Ref qudits = list();
        for (int64_t qudit : pulse::couplingQudits(op))
          append(qudits, number(qudit));
        append(lines,
               tuple(text("coupling"), Ref(PyList_AsTuple(qudits.get()))));
        continue;
      }
      // A move line belongs to no qudit: ("move", (), its index among the
      // control system's move lines).
      if (auto move = mlir::dyn_cast<pulse::GetMoveLineOp>(op)) {
        append(lines, tuple(text("move"), Ref(PyTuple_New(0)),
                            number(static_cast<int64_t>(move.getLine()))));
        continue;
      }
#endif
      append(lines,
             tuple(text(mlir::isa<pulse::GetDriveLineOp>(op) ? "drive"
                                                             : "readout"),
                   number(pulse::quditOf(op))));
    }
    Ref root = list();
    Ref definitions(PyDict_New());
    for (mlir::Operation &top : *module.getBody()) {
      if (!called.contains(&top)) {
        bind(top);
        for (mlir::Region &region : top.getRegions())
          for (mlir::Block &block : region)
            build(block, root);
        continue;
      }
      auto function = mlir::cast<mlir::func::FuncOp>(top);
      if (function.isExternal())
        continue;
      Ref nodes = list();
      inside = &top;
      for (mlir::Block &block : function.getBody())
        build(block, nodes);
      inside = nullptr;
      Ref name = text(function.getSymName());
      if (PyDict_SetItem(definitions.get(), name.get(), nodes.get()) != 0)
        throw PythonFailed();
    }
    if (!values.empty() && !bound) {
      PyErr_SetString(PyExc_ValueError,
                      "tree() was given values, and the program has no main "
                      "function to bind them to");
      throw PythonFailed();
    }
    return tuple(std::move(lines), std::move(root), std::move(definitions));
  }

private:
  /// The values a call binds to the arguments of `top`, the kernel's main
  /// function, in the order in which ScheduledKernel._concrete() gives them
  /// to it: one per argument that is neither a qudit nor an integer.
  void bind(mlir::Operation &top) {
    auto function = mlir::dyn_cast<mlir::func::FuncOp>(top);
    if (values.empty() || !function || function.isExternal() ||
        function.getSymName() != "main")
      return;
    llvm::SmallVector<mlir::BlockArgument, 4> taking;
    for (mlir::BlockArgument argument : function.getArguments()) {
      mlir::Type type = argument.getType();
      if (!mlir::isa<pulse::QuditType>(type) && !type.isInteger(64))
        taking.push_back(argument);
    }
    if (taking.size() != values.size()) {
      std::string message =
          "tree() takes a value for each argument of main that is neither a "
          "qudit nor an integer: " +
          std::to_string(taking.size()) + ", not " +
          std::to_string(values.size());
      PyErr_SetString(PyExc_ValueError, message.c_str());
      throw PythonFailed();
    }
    // specialize() binds each as an f64 constant.
    for (size_t k = 0; k < taking.size(); ++k)
      if (taking[k].getType().isF64())
        amounts[taking[k]] = Amount{Amount::Real, values[k], {}};
    bound = true;
  }

  /// What `value` is where the program is specialised: a constant, a
  /// value the call binds (bind()), or what an op without side effects
  /// computes or folds from such values; Unknown where it is known only
  /// when the program runs: computed from a readout or an answer, carried
  /// from one round of a loop to the next, or changing with a loop's round.
  /// Each value is evaluated once.
  Amount amountOf(mlir::Value value, unsigned depth = 0) {
    mlir::Operation *op = value.getDefiningOp();
    if (!op) {
      // An argument: known only where bind() bound it.
      if (!bound)
        return {};
      auto found = amounts.find(value);
      return found == amounts.end() ? Amount{} : found->second;
    }
    if (auto constant = mlir::dyn_cast<mlir::arith::ConstantOp>(op)) {
      // Read once per constant: few, and used by many changes.
      mlir::Attribute attribute = constant.getValue();
      auto [at, added] = constants.try_emplace(attribute);
      if (added)
        at->second = amountOfAttribute(attribute);
      return at->second;
    }
    // A value of one use is asked for by that use alone, once: only one
    // that several ops use is kept.
    if (value.hasOneUse())
      return evaluate(value, depth);
    if (auto found = amounts.find(value); found != amounts.end())
      return found->second;
    Amount amount = evaluate(value, depth);
    amounts[value] = amount;
    return amount;
  }

  Amount evaluate(mlir::Value value, unsigned depth) {
    mlir::Operation *op = value.getDefiningOp();
    if (!op || depth > 64)
      return {};
    // The common arithmetic on f64 numbers, as its folds compute it.
    if (mlir::isa<mlir::arith::AddFOp, mlir::arith::SubFOp, mlir::arith::MulFOp,
                  mlir::arith::DivFOp>(op)) {
      // Known only at run time if an operand is: no fold of these gives a
      // number from an unknown operand.
      Amount a = amountOf(op->getOperand(0), depth + 1);
      if (a.state == Amount::Unknown)
        return {};
      Amount b = amountOf(op->getOperand(1), depth + 1);
      if (b.state == Amount::Unknown)
        return {};
      if (a.state == Amount::Real && b.state == Amount::Real) {
        double r = mlir::isa<mlir::arith::AddFOp>(op)   ? a.real + b.real
                   : mlir::isa<mlir::arith::SubFOp>(op) ? a.real - b.real
                   : mlir::isa<mlir::arith::MulFOp>(op) ? a.real * b.real
                                                        : a.real / b.real;
        return Amount{Amount::Real, r, {}};
      }
    } else if (mlir::isa<mlir::arith::NegFOp>(op)) {
      Amount a = amountOf(op->getOperand(0), depth + 1);
      if (a.state == Amount::Unknown)
        return {};
      if (a.state == Amount::Real)
        return Amount{Amount::Real, -a.real, {}};
    }
    // Any other op without side effects: its fold, with the constants known
    // for its operands (null for the others, which some folds need not
    // know: a select on a known condition). A fold to one of its operands is
    // that operand's value. An op that may reorder its operands when it
    // folds (a commutative one) is folded only when all are known.
    if (op->getNumResults() != 1 || op->getNumRegions() != 0 ||
        !mlir::isPure(op))
      return {};
    llvm::SmallVector<mlir::Attribute, 3> operands;
    bool all = true;
    for (mlir::Value operand : op->getOperands()) {
      Amount known = amountOf(operand, depth + 1);
      if (known.state == Amount::Real)
        operands.push_back(mlir::FloatAttr::get(operand.getType(), known.real));
      else
        operands.push_back(known.other);
      all &= known.state != Amount::Unknown;
    }
    if (!all && op->hasTrait<mlir::OpTrait::IsCommutative>())
      return {};
    llvm::SmallVector<mlir::OpFoldResult, 1> folded;
    if (mlir::failed(op->fold(operands, folded)) || folded.size() != 1)
      return {};
    if (auto same = mlir::dyn_cast_if_present<mlir::Value>(folded[0]))
      return same == value ? Amount{} : amountOf(same, depth + 1);
    return amountOfAttribute(
        mlir::dyn_cast_if_present<mlir::Attribute>(folded[0]));
  }

  /// The Python str of a node's kind, one per kind: every node of a kind
  /// shares it. `value` is a literal or an operation's name, whose text
  /// stays where it is while the tree is made.
  Ref word(llvm::StringRef value) {
    Word &known = words[value.data()];
    if (!known.object || known.size != value.size()) [[unlikely]] {
      Ref made = text(value);
      Py_XDECREF(known.object);
      known = Word{made.release(), value.size()};
    }
    Py_INCREF(known.object);
    return Ref(known.object);
  }

  /// A tone change's amount as a Python number: a float, or None.
  Ref amountNode(mlir::Value value) {
    Amount amount = amountOf(value);
    if (amount.state == Amount::Real)
      return floatOf(amount.real);
    if (auto real = mlir::dyn_cast_if_present<mlir::FloatAttr>(amount.other))
      return floatOf(real.getValueAsDouble());
    return none();
  }

  /// A Python float of `value`, one per number: a program changes its tones
  /// by few numbers, many times.
  Ref floatOf(double value) {
    uint64_t bits = llvm::bit_cast<uint64_t>(value);
    // The two keys DenseMap keeps for itself are NaNs.
    if (bits >= llvm::DenseMapInfo<uint64_t>::getTombstoneKey()) [[unlikely]]
      return Ref(PyFloat_FromDouble(value));
    PyObject *&object = floats[bits];
    if (!object)
      object = Ref(PyFloat_FromDouble(value)).release();
    Py_INCREF(object);
    return Ref(object);
  }

  /// In `inside`: the place of the argument a line or tone value is a
  /// version of, among the function's arguments of its kind, or -1. Each
  /// value is traced once.
  int64_t placeOf(mlir::Value value) {
    llvm::SmallVector<mlir::Value, 16> chain;
    int64_t place = -1;
    for (;;) {
      auto known = places.find(value);
      if (known != places.end()) {
        place = known->second.at;
        break;
      }
      chain.push_back(value);
      if (mlir::Value before = pulse::linearPredecessor(value)) {
        value = before;
        continue;
      }
      auto function = mlir::cast<mlir::func::FuncOp>(inside);
      auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
      if (!argument || argument.getOwner() != &function.getBody().front())
        break;
      bool line = isLine(argument.getType());
      if (!line && !isTone(argument.getType()))
        break;
      place = 0;
      for (mlir::BlockArgument earlier :
           function.getArguments().take_front(argument.getArgNumber()))
        place += line ? isLine(earlier.getType()) : isTone(earlier.getType());
      break;
    }
    for (mlir::Value traced : chain)
      places[traced] = Number{place};
    return place;
  }

  /// The number of the line a line or tone value is a version of: where
  /// it was acquired, or in a function a call runs its place (placeOf);
  /// -1 for neither.
  int64_t indexOf(mlir::Value value) {
    if (inside)
      return placeOf(value);
    mlir::Operation *allocation = trace(value);
#if PULSE_COUPLED
    // A move line belongs to no qudit: the tracer gives none.
    if (!allocation)
      allocation = pulse::moveLineOf(value);
#endif
    if (!allocation)
      return -1;
    auto found = lineIndex.find(allocation);
    return found == lineIndex.end() ? -1 : found->second.at;
  }

#if PULSE_EXITS
  /// The node of a place `op` where a loop is left at run time, at `start`
  /// with `shifts` per round: the lines among `carried`, the readouts
  /// `flag` is computed from, and whether the loop runs its budget out
  /// instead of leaving.
  [[gnu::cold, gnu::noinline]] void leave(mlir::Operation &op, Ref start,
                                          Ref shifts, mlir::ValueRange carried,
                                          mlir::Value flag, bool runsOut,
                                          Ref &out) {
    Ref joined = list(), readouts = list();
    for (mlir::Value value : carried)
      if (isLine(value.getType()))
        append(joined, number(indexOf(value)));
    llvm::SmallVector<mlir::Value, 4> work{flag};
    llvm::SmallPtrSet<mlir::Operation *, 4> seen;
    while (!work.empty()) {
      mlir::Operation *def = work.pop_back_val().getDefiningOp();
      if (!def || def->getNumRegions() != 0 || !seen.insert(def).second)
        continue;
      if (pulse::isOneOf<pulse::ReadoutOp, pulse::AcquireOp>(def)) {
        append(readouts, opNumberOf(*def));
        continue;
      }
      work.append(def->getOperands().begin(), def->getOperands().end());
    }
    append(out, tuple(word("leave"), opNumberOf(op), std::move(start),
                      std::move(shifts), Ref(PyList_AsTuple(joined.get())),
                      Ref(PyList_AsTuple(readouts.get())), truth(runsOut)));
  }
#endif

  /// An op's start at the first iteration of the loops around it and that
  /// start's shift per iteration of each, outermost first.
  std::pair<Ref, Ref> timing(mlir::Operation &op) {
    std::optional<int64_t> start = pulse::scheduledStart(&op, iteration);
    Ref shifts = list();
    if (start)
      for (int64_t &k : iteration) {
        k = 1;
        std::optional<int64_t> next = pulse::scheduledStart(&op, iteration);
        k = 0;
        append(shifts, next ? number(*next - *start) : none());
      }
    return {number(start), std::move(shifts)};
  }

  /// How a classical wait takes its answer, as the controller export
  /// names it: "blocking"; "timeout" with a timeout of its own or of its
  /// function in timeout mode; else "bounded".
  llvm::StringRef waitMode(mlir::Operation &op) {
    if (op.hasAttr("classical.blocking"))
      return "blocking";
    if (op.getAttrOfType<mlir::FloatAttr>("timeout_ns"))
      return "timeout";
    auto callee = op.getAttrOfType<mlir::FlatSymbolRefAttr>("callee");
    if (!callee)
      return "bounded";
    auto callable =
        mlir::SymbolTable::lookupNearestSymbolFrom<classical::CallableOp>(
            &op, callee);
    if (callable && callable.getMode() == "timeout" && callable.getTimeoutNs())
      return "timeout";
    return "bounded";
  }

  int64_t linkOf(mlir::Operation &op) {
    auto link = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
        op.getDiscardableAttr(device));
    return link ? link.getInt() : 0;
  }

  void build(mlir::Block &block, Ref &out) {
    for (mlir::Operation &op : block) {
      bool pulsed =
          pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp>(op);
      bool wait = mlir::isa<pulse::WaitOp>(op);
#if PULSE_COUPLED
      // A pulse on a coupling line with no tone (pulse.drive_baseband): a
      // drive on its line, of no tone (-1). A drive at a tone of a coupling
      // line is a pulse.drive, and its node names that tone as any drive's.
      if (mlir::isa<pulse::DriveBasebandOp>(op)) {
        auto [start, shifts] = timing(op);
        append(
            out,
            tuple(word("drive"), opNumberOf(op),
                  number(indexOf(op.getOperand(0))), number(int64_t{-1}),
                  std::move(start), number(pulse::scheduledDuration(&op)),
                  std::move(shifts),
                  truth(static_cast<bool>(op.getDiscardableAttr(variable)))));
        continue;
      }
      // A move: the timed fields of any timed op (no tone: -1), then the
      // qudits it carries (-1 for a run-time one), the sites they leave
      // (-1 where that depends on the path the program took) and the sites
      // they reach.
      if (auto move = mlir::dyn_cast<pulse::MoveOp>(op)) {
        auto [start, shifts] = timing(op);
        Ref qudits = list(), from = list(), to = list();
        for (mlir::Value qudit : move.getQudits()) {
          auto alloc = qudit.getDefiningOp<pulse::QuditAllocOp>();
          append(qudits,
                 number(alloc ? alloc.getQuditAttr().getInt() : int64_t{-1}));
        }
        for (int64_t site : move.getFromSites())
          append(from, number(site));
        for (int64_t site : move.getToSites())
          append(to, number(site));
        append(out,
               tuple(word("move"), opNumberOf(op),
                     number(indexOf(op.getOperand(0))), number(int64_t{-1}),
                     std::move(start), number(pulse::scheduledDuration(&op)),
                     std::move(shifts),
                     truth(static_cast<bool>(op.getDiscardableAttr(variable))),
                     Ref(PyList_AsTuple(qudits.get())),
                     Ref(PyList_AsTuple(from.get())),
                     Ref(PyList_AsTuple(to.get()))));
        continue;
      }
#endif
      if (pulsed || wait ||
          mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                    pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op)) {
        auto [start, shifts] = timing(op);
        Ref kind = word(op.getName().stripDialect());
        Ref line =
            number(pulsed || wait ? indexOf(op.getOperand(0)) : int64_t{-1});
        Ref tone =
            number(wait ? int64_t{-1} : indexOf(op.getOperand(pulsed ? 2 : 0)));
        Ref duration = number(pulse::scheduledDuration(&op));
        Ref varying = truth(static_cast<bool>(op.getDiscardableAttr(variable)));
        // A tone change has a 9th element: its amount, in rad or Hz
        // (amountNode()), or None.
        append(out,
               pulsed || wait
                   ? tuple(std::move(kind), opNumberOf(op), std::move(line),
                           std::move(tone), std::move(start),
                           std::move(duration), std::move(shifts),
                           std::move(varying))
                   : tuple(std::move(kind), opNumberOf(op), std::move(line),
                           std::move(tone), std::move(start),
                           std::move(duration), std::move(shifts),
                           std::move(varying), amountNode(op.getOperand(1))));
      } else if (auto acquire = mlir::dyn_cast<pulse::AcquireOp>(op)) {
        // A window, on no line's timeline: its probe's line and tone, its
        // start (the probe's at the first iteration, plus the offset) and
        // its length; it moves with the probe.
        mlir::Operation *probe = acquire.getAnchor();
        // The call's values place it (amountOf() binds them).
        auto [from, to] =
            windowPlace(acquire, [&](mlir::Value v) -> std::optional<int64_t> {
              Amount amount = amountOf(v);
              if (amount.state == Amount::Real) {
                double x = amount.real;
                if (!std::isfinite(x) || x != std::trunc(x) ||
                    std::fabs(x) > 9.0e15)
                  return std::nullopt;
                return static_cast<int64_t>(x);
              }
              if (auto integer = mlir::dyn_cast_if_present<mlir::IntegerAttr>(
                      amount.other))
                return integer.getValue().getSExtValue();
              return std::nullopt;
            });
        std::optional<int64_t> start =
            probe ? pulse::scheduledStart(probe, iteration) : std::nullopt;
        Ref shifts = list();
        if (start)
          for (int64_t &k : iteration) {
            k = 1;
            std::optional<int64_t> next =
                pulse::scheduledStart(probe, iteration);
            k = 0;
            append(shifts, next ? number(*next - *start) : none());
          }
        append(
            out,
            tuple(word("acquire"), opNumberOf(op),
                  number(probe ? indexOf(probe->getOperand(0)) : -1),
                  number(probe ? indexOf(probe->getOperand(2)) : -1),
                  number(start && from ? std::optional<int64_t>(*start + *from)
                                       : std::nullopt),
                  number(from && to ? std::optional<int64_t>(*to - *from)
                                    : std::nullopt),
                  std::move(shifts), truth(false)));
      } else if (mlir::isa<pulse::SyncOp>(op)) {
        Ref joined = list();
        for (mlir::Value line : op.getOperands())
          append(joined, number(indexOf(line)));
        append(out, tuple(word("sync"), opNumberOf(op), std::move(joined)));
      } else if (mlir::isa<classical::SubmitOp>(op)) {
        auto [start, shifts] = timing(op);
        append(out,
               tuple(word("submit"), opNumberOf(op), number(linkOf(op)),
                     std::move(start), number(pulse::scheduledDuration(&op)),
                     std::move(shifts)));
      } else if (mlir::isa<classical::WaitOp>(op)) {
        auto [start, shifts] = timing(op);
        append(out,
               tuple(word("answer"), opNumberOf(op), number(linkOf(op)),
                     std::move(start), std::move(shifts), text(waitMode(op))));
      } else if (auto call = mlir::dyn_cast<pulse::CallOp>(op)) {
        Ref taken = list(), shifts = list();
        for (mlir::Value argument : call.getArgs())
          if (isLine(argument.getType()))
            append(taken, number(indexOf(argument)));
        llvm::ArrayRef<int64_t> periods = call.getPeriodCycles();
        for (size_t k = 0; k < iteration.size(); ++k)
          append(shifts, k < periods.size() ? number(periods[k]) : none());
        append(out, tuple(word("call"), text(call.getCallee()),
                          number(call.getStartCycles()), std::move(shifts),
                          Ref(PyList_AsTuple(taken.get()))));
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        // None for a number of rounds known only when the program runs.
        std::optional<int64_t> trips = pulse::constantTripCount(loop);
        Ref body = list();
        iteration.push_back(0);
        build(*loop.getBody(), body);
        iteration.pop_back();
        append(out, tuple(word("for"), number(trips), std::move(body)));
      } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
#if PULSE_EXITS
        if (runsOutLoops && runOutIf(branch, out))
          continue;
#endif
        Ref then = list(), other = list();
        build(branch.getThenRegion().front(), then);
        if (!branch.getElseRegion().empty())
          build(branch.getElseRegion().front(), other);
        append(out, tuple(word("if"), std::move(then), std::move(other)));
#if PULSE_EXITS
      } else if (mlir::isa<pulse::LeaveIfOp>(op)) {
        // By its class, not by pulse::isLeaveIf: that asks whether a
        // pulse.leave_if has been verified in this library, and the walk
        // parses its module without verifying it (readProgram), so the
        // walk's flag stays unset even where the module holds one. This
        // variant runs only for a module that leaves a loop (exits).
        leaveIf(op, out);
#endif
      } else {
        for (mlir::Region &region : op.getRegions())
          for (mlir::Block &nested : region)
            build(nested, out);
      }
    }
  }

#if PULSE_EXITS
  /// The node of a pulse.leave_if `op`, the place a loop is left at run
  /// time: its start and shifts, the lines it carries, the readouts its
  /// flag is computed from, and whether the loop runs its budget out
  /// instead of leaving.
  [[gnu::cold, gnu::noinline]] void leaveIf(mlir::Operation &op, Ref &out) {
    std::optional<int64_t> start = pulse::leaveStart(&op, iteration);
    Ref shifts = list();
    if (start)
      for (int64_t &k : iteration) {
        k = 1;
        std::optional<int64_t> next = pulse::leaveStart(&op, iteration);
        k = 0;
        append(shifts, next ? number(*next - *start) : none());
      }
    leave(op, number(start), std::move(shifts), op.getOperands().drop_front(),
          op.getOperand(0), op.hasAttr(pulse::kRunOutAttr), out);
  }

  /// `branch` in a loop compiled with loop_exit="run_out", built here where
  /// it is the round (isRunOutGuard: only the round does anything) or the
  /// place the loop is left (runOutRestArm: a leave point that runs the
  /// budget out, then the rest of the round); false for any other if.
  [[gnu::cold, gnu::noinline]] bool runOutIf(mlir::scf::IfOp branch, Ref &out) {
    if (pulse::isRunOutGuard(branch)) {
      build(*branch.elseBlock(), out);
      return true;
    }
    int rest = pulse::runOutRestArm(branch);
    if (rest < 0)
      return false;
    auto [at, periods] = pulse::runOutLeaveTiming(branch);
    Ref shifts = list();
    if (at)
      for (size_t k = 0; k < iteration.size(); ++k)
        append(shifts, k < periods.size() ? number(periods[k]) : none());
    leave(*branch, number(at), std::move(shifts), branch->getResults(),
          branch.getCondition(), /*runsOut=*/true, out);
    build(rest ? *branch.elseBlock() : *branch.thenBlock(), out);
    return true;
  }
#endif

  mlir::ModuleOp module;
  /// The values a call binds to the main function's arguments (bind()).
  llvm::ArrayRef<double> values;
  mlir::StringAttr variable, device;
#if PULSE_EXITS
  /// Whether the module holds a loop compiled with loop_exit="run_out"
  /// (runOutIf).
  bool runsOutLoops;
#endif
  /// The functions a call runs.
  llvm::DenseMap<mlir::Operation *, Number> called;
  llvm::DenseMap<mlir::Operation *, Number> lineIndex;
  llvm::DenseMap<mlir::Value, Number> places;
  llvm::DenseMap<mlir::Value, Amount> amounts;
  /// The kinds' Python strs, by their text's address (word()).
  llvm::DenseMap<const char *, Word> words;
  /// The Amount of each constant attribute read (amountOf()).
  llvm::DenseMap<mlir::Attribute, Amount> constants;
  /// The Python float of each amount given, by its bits (floatOf()).
  llvm::DenseMap<uint64_t, PyObject *> floats;
  /// Whether `values` were bound to main's arguments.
  bool bound = false;
  llvm::SmallVector<int64_t, 2> iteration;
  pulse::AllocationTracer trace;
  /// The function a call runs whose nodes are being made, or null.
  mlir::Operation *inside = nullptr;
};

} // namespace

#if PULSE_EXITS && PULSE_COUPLED
PyObject *cudaq_pulse::coupledExitsProgramTree(mlir::ModuleOp module,
                                               bool calls,
                                               llvm::ArrayRef<double> values) {
  try {
    return Tree(module, calls, values).read().release();
  } catch (const PythonFailed &) {
    return nullptr;
  }
}
#elif PULSE_EXITS
PyObject *cudaq_pulse::exitsProgramTree(mlir::ModuleOp module, bool calls,
                                        llvm::ArrayRef<double> values) {
  try {
    return Tree(module, calls, values).read().release();
  } catch (const PythonFailed &) {
    return nullptr;
  }
}
#elif PULSE_COUPLED
PyObject *cudaq_pulse::coupledProgramTree(mlir::ModuleOp module, bool calls,
                                          llvm::ArrayRef<double> values) {
  try {
    return Tree(module, calls, values).read().release();
  } catch (const PythonFailed &) {
    return nullptr;
  }
}
#else
PyObject *cudaq_pulse::programTree(mlir::ModuleOp module, bool calls,
                                   llvm::ArrayRef<double> values, bool exits) {
  // A program that leaves a loop at run time is read by the variants that
  // know where.
  if (exits) [[unlikely]]
    return pulse::saysCouplingLines(module) || pulse::saysMoveLines(module)
               ? coupledExitsProgramTree(module, calls, values)
               : exitsProgramTree(module, calls, values);
  // A module that holds a coupling line or takes a move line is read by the
  // variant that knows their ops; the attributes are asked only once a
  // context has registered them.
  if (pulse::saysCouplingLines(module) || pulse::saysMoveLines(module))
      [[unlikely]]
    return coupledProgramTree(module, calls, values);
  try {
    return Tree(module, calls, values).read().release();
  } catch (const PythonFailed &) {
    return nullptr;
  }
}
#endif
