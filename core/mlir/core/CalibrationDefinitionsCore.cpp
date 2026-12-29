//===- CalibrationDefinitions.cpp - A system file's definitions -----------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "CalibrationDefinitionsCore.h"
#include "ContextDialects.h"
#include "Contexts.h"
#include "Loader.h"
#include "Module.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/AsmParser/AsmParserState.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// clang-format off
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"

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

#include "cudaq-pulse/Analysis/Timing.h"
#include "cudaq-pulse/Analysis/CallTiming.h"
// clang-format on

#include "cudaq-pulse/Dialect/Pulse/CouplingLines.h"
#include "cudaq-pulse/Dialect/Pulse/OneLineSyncs.h"
#include "cudaq-pulse/Dialect/Simulation/Simulation.h"
#include "cudaq-pulse/Transforms/Definitions.h"

namespace cudaq_pulse {
namespace {

using Definitions = DefinitionTexts;

/// A context of the calling thread's own, with the dialects a module of a
/// compiled kernel has, and the errors emitted in it, each with where it is.
/// Made for `text`, a module that load() reads, it has what the context
/// load() reads that module in has (bindings.cpp, foreignContext): the
/// simulation dialect for a module that takes an expectation, and the ops
/// of coupling lines and move lines for one that names them.
struct Scratch {
  explicit Scratch(llvm::StringRef text = {}, bool coupled = false)
      : context(simulation::named(text) ? simulationContextDialects()
                                        : sharedContextDialects(),
                mlir::MLIRContext::Threading::DISABLED),
        handler(&context, [this](mlir::Diagnostic &diagnostic) {
          if (diagnostic.getSeverity() != mlir::DiagnosticSeverity::Error)
            return mlir::success();
          llvm::raw_string_ostream os(errors);
          os << "\n  " << diagnostic.getLocation() << ": " << diagnostic.str();
          for (mlir::Diagnostic &note : diagnostic.getNotes())
            os << "\n    note: " << note.str();
          return mlir::success();
        }) {
    context.loadAllAvailableDialects();
    if (coupled || simulation::named(text) || text.contains("coupling_line") ||
        text.contains("move_line")) [[unlikely]]
      pulse::registerCouplingLines(context);
  }
  /// Ready to read `text` again after it failed to parse: a text that names
  /// a probe, an acquisition, a derivative or a complex number, in a context
  /// that does not register them yet, is read again with them registered;
  /// whether one is read again.
  bool takes(llvm::StringRef text) {
    if (pulse::holdsCouplingLines(context) ||
        !pulse::namesRegisteredApart(text))
      return false;
    pulse::registerCouplingLines(context);
    return true;
  }
  /// The errors emitted since the last call, and none kept.
  std::string taken() { return std::exchange(errors, std::string()); }

  mlir::MLIRContext context;
  std::string errors;
  mlir::ScopedDiagnosticHandler handler;
};

/// The errors this thread emits in a context other threads may use, each
/// with where it is; what it emits besides errors is dropped, as Scratch
/// drops it, and another thread's diagnostics go on to its own handler.
class ThreadErrors {
public:
  explicit ThreadErrors(mlir::MLIRContext *context)
      : owner(std::this_thread::get_id()),
        handler(context, [this](mlir::Diagnostic &diagnostic) {
          if (std::this_thread::get_id() != owner)
            return mlir::failure();
          if (diagnostic.getSeverity() != mlir::DiagnosticSeverity::Error)
            return mlir::success();
          llvm::raw_string_ostream os(errors);
          os << "\n  " << diagnostic.getLocation() << ": " << diagnostic.str();
          for (mlir::Diagnostic &note : diagnostic.getNotes())
            os << "\n    note: " << note.str();
          return mlir::success();
        }) {}
  /// The errors emitted since the last call, and none kept.
  std::string taken() { return std::exchange(errors, std::string()); }

private:
  std::thread::id owner;
  std::string errors;
  mlir::ScopedDiagnosticHandler handler;
};

/// The name a definition's text is read under: its place in the file.
std::string sourceOf(const std::string &name) {
  return "calibrations.definitions." + name;
}

std::string shown(double value) {
  char text[32];
  std::snprintf(text, sizeof text, "%.15g", value);
  return text;
}

std::string printed(mlir::TypeRange types) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "(";
  llvm::interleaveComma(types, os);
  os << ")";
  return text;
}

std::string printed(mlir::Operation *op) {
  std::string text;
  llvm::raw_string_ostream os(text);
  op->print(os, mlir::OpPrintingFlags().useLocalScope());
  return text;
}

/// The function of the module of a definition's text, or the reason there
/// is none.
mlir::func::FuncOp definitionOf(mlir::ModuleOp module, std::string &why) {
  mlir::func::FuncOp found;
  for (mlir::Operation &op : *module.getBody()) {
    auto function = mlir::dyn_cast<mlir::func::FuncOp>(op);
    if (!function) {
      why = "holds a '" + op.getName().getStringRef().str() +
            "'; the module of a definition holds its one function";
      return {};
    }
    if (found) {
      why = "holds two functions; the module of a definition holds its one "
            "function";
      return {};
    }
    found = function;
  }
  if (!found)
    why = "holds no function; the module of a definition holds its one "
          "function";
  return found;
}

/// Per definition, by name, why it is not a definition the callee step
/// takes, or "" for one it takes: its text parses and verifies as a module
/// that holds one function, which states no other clock than `clockGHz`
/// and which makeCallee takes with both lines of each of its qudits.
std::map<std::string, std::string> checkDefinitions(const Definitions &given,
                                                    double clockGHz) {
  // A context with the ops of coupling lines where a definition names them.
  bool coupled = false;
  for (const auto &item : given)
    coupled |= llvm::StringRef(item.second).contains("coupling_line");
  Scratch scratch({}, coupled);
  std::map<std::string, std::string> found;
  for (const auto &[name, text] : given) {
    std::string &why = found[name];
    mlir::ParserConfig config(&scratch.context);
    auto module =
        mlir::parseSourceString<mlir::ModuleOp>(text, config, sourceOf(name));
    if (!module && scratch.takes(text)) [[unlikely]] {
      scratch.taken();
      module =
          mlir::parseSourceString<mlir::ModuleOp>(text, config, sourceOf(name));
    }
    pulse::eraseOneLineSyncs(module.get(), text);
    if (!module) {
      why = "is not a module of the Pulse dialect:" + scratch.taken();
      continue;
    }
    mlir::func::FuncOp definition = definitionOf(*module, why);
    if (!definition)
      continue;
    if (auto system = pulse::controlSystemOf(*module);
        system && system.clockGHz() != clockGHz) {
      why = "is scheduled on a clock of " + shown(system.clockGHz()) +
            " GHz, and the quantum system's program clock is " +
            shown(clockGHz) + " GHz";
      continue;
    }
    mlir::OwningOpRef<mlir::ModuleOp> into =
        mlir::ModuleOp::create(mlir::UnknownLoc::get(&scratch.context));
    // The ops of a coupling line verify only in a module that says so.
    if (mlir::Attribute says = (*module)->getAttr("pulse.coupling_lines"))
      (*into)->setAttr("pulse.coupling_lines", says);
    if (mlir::failed(pulse::makeCallee(definition, name, {}, *into))) {
      why = "is not a definition:" + scratch.taken();
      continue;
    }
    if (mlir::failed(mlir::verify(*into)))
      why = "makes a callee that does not verify:" + scratch.taken();
  }
  return found;
}

/// Whether `value` is a whole number whatever lengths a call gives: one of
/// `whole` (a length, as the float the kernel computed with), a constant
/// whole number, or the sum, difference, product or negation of such.
bool isWhole(mlir::Value value, const llvm::DenseSet<mlir::Value> &whole,
             int depth = 0) {
  if (whole.contains(value))
    return true;
  mlir::FloatAttr number;
  if (mlir::matchPattern(value, mlir::m_Constant(&number)))
    return number.getValue().isInteger();
  mlir::Operation *made = value.getDefiningOp();
  if (!made || depth > 64 ||
      !mlir::isa<mlir::arith::AddFOp, mlir::arith::SubFOp, mlir::arith::MulFOp,
                 mlir::arith::NegFOp>(made))
    return false;
  return llvm::all_of(made->getOperands(), [&](mlir::Value operand) {
    return isWhole(operand, whole, depth + 1);
  });
}

/// A length a kernel computes from its int lengths is a whole number: the
/// rounding its trace gives a float length (x + 0.5, truncated toward 0) is
/// left out of `definition`, so that a length computed below 0 stays below
/// 0 (-1 would round to 0) and the call that gives it is refused, as the
/// kernel written with those lengths is.
void unroundWholeLengths(mlir::func::FuncOp definition,
                         const llvm::DenseSet<mlir::Value> &whole) {
  llvm::SmallVector<mlir::arith::FPToSIOp> casts;
  definition.walk([&](mlir::arith::FPToSIOp cast) { casts.push_back(cast); });
  for (mlir::arith::FPToSIOp cast : casts) {
    auto add = cast.getIn().getDefiningOp<mlir::arith::AddFOp>();
    if (!add)
      continue;
    mlir::FloatAttr half;
    mlir::Value rounded;
    if (mlir::matchPattern(add.getRhs(), mlir::m_Constant(&half)))
      rounded = add.getLhs();
    else if (mlir::matchPattern(add.getLhs(), mlir::m_Constant(&half)))
      rounded = add.getRhs();
    if (!rounded || half.getValueAsDouble() != 0.5 || !isWhole(rounded, whole))
      continue;
    cast.getInMutable().assign(rounded);
    if (add->use_empty())
      add->erase();
  }
}

/// `definition`, the function of a kernel whose lengths are float values
/// (the arguments numbered `lengths`), timed as `timed`, the same kernel's
/// function compiled with its lengths as numbers: each op `timed` places
/// gets its times, in order, and each length becomes an i64 argument that a
/// call gives as a length (the function converts it to the float the kernel
/// computed with). A call with other lengths runs a copy timed for them
/// (ModuleLoader's retime), as a definition written as text.
void timeLengths(mlir::func::FuncOp definition, mlir::func::FuncOp timed,
                 const std::vector<int64_t> &lengths) {
  auto placed = [](mlir::Operation *op) { return pulse::calls::hasStart(op); };
  llvm::SmallVector<mlir::Operation *> times;
  timed.walk([&](mlir::Operation *op) {
    if (placed(op))
      times.push_back(op);
  });
  llvm::StringSet<> kinds;
  for (mlir::Operation *op : times)
    kinds.insert(op->getName().getStringRef());
  llvm::SmallVector<mlir::Operation *> ops;
  definition.walk([&](mlir::Operation *op) {
    if (kinds.contains(op->getName().getStringRef()))
      ops.push_back(op);
  });
  bool same = ops.size() == times.size();
  for (size_t k = 0; same && k < ops.size(); ++k)
    same = ops[k]->getName() == times[k]->getName();
  if (!same)
    throw std::invalid_argument(
        "its operations at the lengths it is written at are not those it has "
        "with its lengths as values, so it cannot be timed for them");
  // Its times, and the marks the schedule left (none of a wait of a
  // run-time length: a length is a number of each call).
  for (auto [op, time] : llvm::zip(ops, times)) {
    op->setDiscardableAttrs(time->getDiscardableAttrDictionary());
    pulse::calls::setTiming(op, pulse::calls::startCycles(time),
                            pulse::calls::durationCycles(time),
                            pulse::calls::periodCycles(time));
  }
  if (mlir::Attribute state = timed->getAttr("pulse.schedule_state"))
    definition->setAttr("pulse.schedule_state", state);
  mlir::Block &body = definition.getBody().front();
  mlir::OpBuilder builder(&body, body.begin());
  llvm::DenseSet<mlir::Value> whole;
  for (int64_t index : lengths) {
    if (index < 0 || index >= static_cast<int64_t>(body.getNumArguments()))
      throw std::invalid_argument("no argument " + std::to_string(index));
    mlir::BlockArgument length = body.getArgument(index);
    if (length.getType().isInteger(64))
      continue;
    if (!length.getType().isF64())
      throw std::invalid_argument("a calibration length must be i64 or f64");
    length.setType(builder.getI64Type());
    auto number = mlir::arith::SIToFPOp::create(builder, length.getLoc(),
                                                builder.getF64Type(), length);
    length.replaceAllUsesExcept(number.getResult(), number);
    whole.insert(number.getResult());
  }
  unroundWholeLengths(definition, whole);
  definition.setFunctionType(
      mlir::FunctionType::get(definition.getContext(), body.getArgumentTypes(),
                              definition.getResultTypes()));
}

mlir::func::FuncOp kernelFunction(mlir::ModuleOp module) {
  std::string why;
  mlir::func::FuncOp definition = definitionOf(module, why);
  if (!definition)
    throw std::invalid_argument("the kernel's module " + why);
  if (definition.isExternal())
    throw std::invalid_argument("the kernel's function has no body");
  return definition;
}

void timeKernelLengths(mlir::func::FuncOp definition, mlir::ModuleOp timed,
                       const std::vector<int64_t> &lengths) {
  std::string why;
  mlir::func::FuncOp written = definitionOf(timed, why);
  if (!written || written.isExternal())
    throw std::invalid_argument("the kernel's module at its lengths " + why);
  timeLengths(definition, written, lengths);
}

// The text reader erases one-line syncs at import. A native kernel has no
// source text to scan, so apply that same normalization to the verified IR.
void normalizeKernelSyncs(mlir::ModuleOp module) {
  module.walk([](pulse::SyncOp sync) {
    if (sync->getNumOperands() == 1 && sync->getNumResults() == 1) {
      sync->getResult(0).replaceAllUsesWith(sync->getOperand(0));
      sync.erase();
    }
  });
}

/// Keep the kernel's function as a definition named `name` returning its
/// readouts in `returned` order. Of the module's attributes, keep only its
/// program clock, the names of its values and whether it gets coupling lines,
/// and record the default length of each argument named in `defaults`.
void makeKernelDefinition(mlir::ModuleOp module, mlir::func::FuncOp definition,
                          const std::string &name,
                          const std::vector<int64_t> &returned,
                          const std::map<std::string, int64_t> &defaults) {
  mlir::MLIRContext *context = module.getContext();
  // A definition holds a few readouts and acquisitions: each found by a
  // scan of them.
  llvm::SmallVector<std::pair<int64_t, mlir::Value>> measured;
  definition.walk([&](mlir::Operation *op) {
    if (!pulse::isOneOf<pulse::ReadoutOp, pulse::AcquireOp>(op))
      return;
    // As cudaq-pulse/Analysis/Timing.h numbers them (kReadoutNumberAttr).
    auto number = op->getAttrOfType<mlir::IntegerAttr>("pulse.readout_number");
    int64_t place = static_cast<int64_t>(measured.size());
    measured.emplace_back(number ? number.getInt() : place,
                          op->getResult(op->getNumResults() - 1));
  });
  llvm::SmallVector<mlir::Value> results;
  for (int64_t number : returned) {
    mlir::Value found;
    for (const auto &[at, value] : measured)
      if (at == number)
        found = value;
    if (!found)
      throw std::invalid_argument("the kernel returns readout " +
                                  std::to_string(number) +
                                  ", which its function does not hold");
    results.push_back(found);
  }
  mlir::Operation *end = definition.getBody().back().getTerminator();
  end->setOperands(results);
  definition.setFunctionType(
      mlir::FunctionType::get(context, definition.getArgumentTypes(),
                              mlir::ValueRange(results).getTypes()));
  definition.removeArgAttrsAttr();
  definition.removeResAttrsAttr();
  definition.setSymName(name);

  mlir::NamedAttrList kept;
  if (auto system = pulse::controlSystemOf(module)) {
    auto clock = pulse::controlSystemAt(context, system.clockGHz());
    kept.set(pulse::kControlSystemAttr, clock ? clock : system);
  }
  if (mlir::Attribute names = module->getAttr("pulse.param_names"))
    kept.set("pulse.param_names", names);
  if (mlir::Attribute coupled = module->getAttr("pulse.coupling_lines"))
    kept.set("pulse.coupling_lines", coupled);
  if (!defaults.empty()) {
    // The length each int length is written at, which a call that leaves
    // it out gives.
    mlir::Builder build(context);
    llvm::SmallVector<mlir::NamedAttribute> written;
    for (const auto &[length, cycles] : defaults)
      written.push_back(
          build.getNamedAttr(length, build.getI64IntegerAttr(cycles)));
    kept.set("pulse.length_defaults", build.getDictionaryAttr(written));
  }
  module.setSymNameAttr({});
  module->setDiscardableAttrs(kept.getDictionary(context));
}

std::string definitionOfKernel(const std::string &text, const std::string &name,
                               const std::vector<int64_t> &returned,
                               const std::string &timed,
                               const std::vector<int64_t> &lengths,
                               const std::map<std::string, int64_t> &defaults) {
  Scratch scratch;
  mlir::ParserConfig config(&scratch.context);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text, config, name);
  if (!module && scratch.takes(text)) [[unlikely]] {
    // A kernel that probes, say: read again with those ops registered.
    scratch.taken();
    module = mlir::parseSourceString<mlir::ModuleOp>(text, config, name);
  }
  if (!module)
    throw std::invalid_argument("the kernel's module does not parse:" +
                                scratch.taken());
  pulse::eraseOneLineSyncs(module.get(), text);
  mlir::func::FuncOp definition = kernelFunction(*module);
  if (!timed.empty()) {
    auto at = mlir::parseSourceString<mlir::ModuleOp>(timed, config, name);
    if (!at)
      throw std::invalid_argument("the kernel's module at its lengths does "
                                  "not parse:" +
                                  scratch.taken());
    pulse::eraseOneLineSyncs(at.get(), timed);
    timeKernelLengths(definition, *at, lengths);
  }
  makeKernelDefinition(*module, definition, name, returned, defaults);
  if (mlir::failed(mlir::verify(*module)))
    throw std::invalid_argument("the kernel's definition does not verify:" +
                                scratch.taken());
  std::string out;
  llvm::raw_string_ostream os(out);
  module->print(os);
  return out;
}

/// The value `value` is the next version of, or null: through a loop's
/// iteration argument and result, an if's result (its `then` arm), a sync,
/// and any other op's result of a line's type (its operand of that type in
/// the same place among them), as the schedule passes trace a line.
mlir::Value before(mlir::Value value) {
  if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
    auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
        argument.getOwner()->getParentOp());
    if (!loop || argument.getArgNumber() == 0)
      return {};
    return loop.getInitArgs()[argument.getArgNumber() - 1];
  }
  auto result = mlir::cast<mlir::OpResult>(value);
  mlir::Operation *op = result.getOwner();
  unsigned index = result.getResultNumber();
  if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op))
    return loop.getInitArgs()[index];
  if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op))
    return branch.thenYield().getOperand(index);
  if (mlir::isa<pulse::SyncOp>(op))
    return op->getOperand(index);
  if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
    return {};
  mlir::Type type = value.getType();
  unsigned rank = 0;
  for (mlir::OpResult earlier : op->getResults().take_front(index))
    rank += earlier.getType() == type;
  for (mlir::Value operand : op->getOperands())
    if (operand.getType() == type && rank-- == 0)
      return operand;
  return {};
}

/// The qudits of a loaded module's entry, by the lines its values are
/// versions of: each line value's qudit, the place of a qudit argument of
/// the entry among them, found once for each value it passes through.
class QuditsOfLines {
public:
  explicit QuditsOfLines(mlir::func::FuncOp entry) {
    if (!entry || entry.isExternal())
      return;
    block = &entry.getBody().front();
    int64_t place = 0;
    for (mlir::BlockArgument argument : block->getArguments())
      if (mlir::isa<pulse::QuditType>(argument.getType()))
        places[argument] = place++;
    // A kernel's module takes no qudits: its qudits are allocated, and each
    // is found by its number (pulse.qudit_alloc).
    allocated = places.empty();
  }

  /// The place of `qudit`: that of the entry's argument, or a kernel's
  /// allocated qudit's number; -1 for any other.
  int64_t placeOf(mlir::Value qudit) {
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(qudit))
      return argument.getOwner() == block ? places.lookup_or(argument, -1) : -1;
    if (allocated)
      if (auto alloc = qudit.getDefiningOp<pulse::QuditAllocOp>())
        return static_cast<int64_t>(alloc.getQudit());
    return -1;
  }

  /// The places of the entry's qudit arguments whose coupling line `line`
  /// is a version of, sorted; empty where it is not traced to one.
  std::vector<int64_t> coupled(mlir::Value line) {
    for (mlir::Value value = line; value; value = before(value)) {
      auto fetch = value.getDefiningOp<pulse::GetCouplingLineOp>();
      if (!fetch)
        continue;
      std::vector<int64_t> found;
      for (mlir::Value qudit : fetch.getQudits()) {
        int64_t place = placeOf(qudit);
        if (place < 0)
          return {};
        found.push_back(place);
      }
      llvm::sort(found);
      return found;
    }
    return {};
  }

  /// The place of the entry's qudit argument whose line `line` is a
  /// version of, or -1.
  int64_t operator()(mlir::Value line) {
    llvm::SmallVector<mlir::Value> path;
    int64_t found = -1;
    for (mlir::Value value = line; value; value = before(value)) {
      if (auto known = seen.find(value); known != seen.end()) {
        found = known->second;
        break;
      }
      path.push_back(value);
      mlir::Operation *op = value.getDefiningOp();
      if (op && mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op)) {
        found = placeOf(op->getOperand(0));
        break;
      }
    }
    for (mlir::Value value : path)
      seen[value] = found;
    return found;
  }

private:
  mlir::Block *block = nullptr;
  bool allocated = false;
  llvm::DenseMap<mlir::Value, int64_t> places;
  llvm::DenseMap<mlir::Value, int64_t> seen;
};

/// The lines each qudit of `definition` has on its controller, as `call`
/// passes them: the qudit of the first line it passes for each (its drive
/// line, or its readout line where it passes no drive line), looked up in
/// `lines` (by the place of the entry's qudit argument). Empty, both lines
/// for each, where a qudit is not found.
llvm::SmallVector<pulse::QuditLines>
linesOf(pulse::CallOp call, mlir::func::FuncOp definition,
        const std::vector<std::pair<bool, bool>> &lines,
        QuditsOfLines &qudits) {
  llvm::SmallVector<pulse::QuditLines> found;
  if (lines.empty())
    return found;
  mlir::OperandRange args = call.getArgs();
  size_t at = 0;
  for (mlir::Type type : definition.getArgumentTypes())
    at += !mlir::isa<pulse::QuditType>(type);
  auto lineAt = [&](size_t place) -> mlir::Value {
    return place < args.size() ? args[place] : mlir::Value();
  };
  for (mlir::BlockArgument qudit : definition.getArguments()) {
    if (!mlir::isa<pulse::QuditType>(qudit.getType()))
      continue;
    bool readsOut = false, gets = false;
    for (mlir::Operation *user : qudit.getUsers()) {
      readsOut |= mlir::isa<pulse::GetReadoutLineOp>(user);
      gets |= mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(user);
    }
    if (!gets) {
      // A qudit the definition reaches through coupling lines alone: the
      // call passes no line of its own for it.
      found.push_back({});
      continue;
    }
    mlir::Value first = lineAt(at);
    if (!first)
      return {};
    // The drive line where the call passes one, then the readout line where
    // the definition reads the qudit out: the qudit is that of the first.
    at += 2 * (mlir::isa<pulse::DriveLineType>(first.getType()) + readsOut);
    int64_t place = qudits(first);
    if (place < 0 || static_cast<size_t>(place) >= lines.size())
      return {};
    found.push_back({lines[place].first, lines[place].second});
  }
  return found;
}

/// Refuses `call` of a callee made of `definition` with the lines `has`,
/// where it hands a coupling line of other qudits than those the callee's
/// coupling line reaches (pulse.coupling_qudits): the qudits of the call
/// are those whose drive and readout lines it passes, and a qudit the
/// definition reaches only through coupling lines is the one its first
/// such line is fetched for.
void checkCoupledCall(pulse::CallOp call, mlir::ArrayAttr reached,
                      mlir::func::FuncOp definition,
                      llvm::ArrayRef<pulse::QuditLines> has,
                      QuditsOfLines &qudits, const std::string &caller) {
  mlir::OperandRange args = call.getArgs();
  size_t at = 0;
  for (mlir::Type type : definition.getArgumentTypes())
    at += !mlir::isa<pulse::QuditType>(type);
  std::vector<int64_t> entryOf;
  size_t place = 0;
  for (mlir::BlockArgument qudit : definition.getArguments()) {
    if (!mlir::isa<pulse::QuditType>(qudit.getType()))
      continue;
    bool drives = false, readsOut = false;
    for (mlir::Operation *user : qudit.getUsers()) {
      drives |= mlir::isa<pulse::GetDriveLineOp>(user);
      readsOut |= mlir::isa<pulse::GetReadoutLineOp>(user);
    }
    bool hasDrive = has.empty() || has[place].drive;
    int64_t found = -1;
    if (hasDrive && (drives || readsOut)) {
      if (at < args.size())
        found = qudits(args[at]);
      at += 2;
    }
    if (readsOut) {
      if (found < 0 && at < args.size())
        found = qudits(args[at]);
      at += 2;
    }
    entryOf.push_back(found);
    ++place;
  }
  auto listed = [](llvm::ArrayRef<int64_t> places) {
    std::string text;
    for (int64_t place : places)
      text += (text.empty() ? "" : ", ") + std::to_string(place);
    return text;
  };
  // Each coupling line the call hands: the qudits of the caller it was
  // fetched for (empty where they are not traced), and the places among
  // the definition's qudits of those it stands for.
  struct Handed {
    std::vector<int64_t> passed;
    llvm::ArrayRef<int64_t> own;
  };
  std::vector<Handed> handed;
  for (auto [k, attribute] : llvm::enumerate(reached)) {
    if (at + k >= args.size())
      return;
    std::vector<int64_t> passed = qudits.coupled(args[at + k]);
    if (!passed.empty())
      handed.push_back(
          {std::move(passed),
           mlir::cast<mlir::DenseI64ArrayAttr>(attribute).asArrayRef()});
  }
  if (handed.empty())
    return;
  // The definition's qudits the call's other lines bind, by place.
  auto boundTo = [&](int64_t q) {
    return q < static_cast<int64_t>(entryOf.size()) ? entryOf[q] : -1;
  };
  // Whether the qudits of the first `count` handed lines can stand for the
  // caller's qudits so that each line is the line of the qudits it is
  // handed for: each qudit of the definition takes a qudit of the caller
  // every line it is on reaches (its domain), no two take one, and a qudit
  // the other lines bind keeps that one. With the domains and no qudit
  // taken twice, any choice of all of them fits every line, so the search
  // only chooses: the qudit with the fewest choices first, and after each
  // choice no other may be left with none. `steps` counts the choices.
  int64_t steps = 0;
  constexpr int64_t kMostSteps = 100000;
  auto solvable = [&](size_t count) {
    llvm::SmallVector<int64_t, 8> qudits;
    llvm::DenseMap<int64_t, llvm::SmallVector<int64_t, 4>> domain;
    for (const Handed &line :
         llvm::ArrayRef<Handed>(handed).take_front(count)) {
      if (line.own.size() != line.passed.size())
        return false;
      for (int64_t q : line.own) {
        auto [at, fresh] = domain.try_emplace(q);
        if (fresh) {
          qudits.push_back(q);
          if (int64_t bound = boundTo(q); bound >= 0)
            at->second.push_back(bound);
          else
            at->second.assign(line.passed.begin(), line.passed.end());
        }
        llvm::erase_if(at->second, [&](int64_t candidate) {
          return !llvm::is_contained(line.passed, candidate);
        });
        if (at->second.empty())
          return false;
      }
    }
    // The caller's qudits the other lines bind are not free for another.
    llvm::SmallDenseSet<int64_t, 8> taken;
    for (int64_t bound : entryOf)
      if (bound >= 0)
        taken.insert(bound);
    llvm::SmallVector<int64_t, 8> open;
    for (int64_t q : qudits)
      if (boundTo(q) < 0)
        open.push_back(q);
    llvm::sort(open, [&](int64_t a, int64_t b) {
      return domain[a].size() < domain[b].size();
    });
    std::function<bool(size_t)> choose = [&](size_t next) {
      if (next == open.size())
        return true;
      for (int64_t candidate : domain[open[next]]) {
        if (taken.contains(candidate))
          continue;
        if (++steps > kMostSteps)
          return false;
        taken.insert(candidate);
        bool left =
            std::all_of(open.begin() + next + 1, open.end(), [&](int64_t q) {
              return llvm::any_of(
                  domain[q], [&](int64_t c) { return !taken.contains(c); });
            });
        if (left && choose(next + 1))
          return true;
        taken.erase(candidate);
      }
      return false;
    };
    return choose(0);
  };
  auto tooMany = [&] {
    if (steps > kMostSteps)
      throw std::invalid_argument(
          "load: " + caller + " calls @" + call.getCallee().str() +
          ", and which of its qudits the coupling lines it hands stand for "
          "is not settled in " +
          std::to_string(kMostSteps) +
          " choices; hand it the drive or readout lines of its qudits too");
  };
  if (solvable(handed.size()))
    return;
  tooMany();
  // None fits: the line that first makes the handed lines, in their order,
  // fit no choice, with the qudits of the caller the call's other lines
  // bind (? for one they do not).
  const Handed *wrong = &handed.back();
  for (size_t count = 1; count <= handed.size(); ++count) {
    if (!solvable(count)) {
      tooMany();
      wrong = &handed[count - 1];
      break;
    }
  }
  std::string expected;
  for (int64_t q : wrong->own) {
    int64_t at = boundTo(q);
    expected += (expected.empty() ? "" : ", ") +
                (at < 0 ? std::string("?") : std::to_string(at));
  }
  throw std::invalid_argument(
      "load: " + caller + " calls @" + call.getCallee().str() +
      " and hands it, in place of the coupling line of its qudits " +
      listed(wrong->own) + " (qudits " + expected + " of " + caller +
      " here, ? where no other line of the call says which), the coupling "
      "line of qudits " +
      listed(wrong->passed) + " of " + caller);
}

struct DefinitionSource {
  mlir::OwningOpRef<mlir::ModuleOp> owned;
  ContextStore::ParsedDefinition cached;

  mlir::ModuleOp get() const { return cached ? cached->get() : owned.get(); }
};
using ParsedDefinitions = std::map<std::string, DefinitionSource>;

/// `text`, a module whose pulse.call ops may name definitions of `given`
/// that it does not hold, with the callee of each such definition in it and
/// those calls running it; "" for a module that has no such call. `lines`
/// gives, for each qudit argument of `entry` in order, whether its
/// controller has a drive line and a readout line for it (empty: both).
/// `symbols` also records each callee added or declaration erased, and
/// `scratch` collects errors in the module's context.
template <typename Errors>
bool resolveIn(mlir::ModuleOp module, mlir::SymbolTable &symbols,
               const Definitions &given, const std::string &entry,
               const std::vector<std::pair<bool, bool>> &lines, Errors &scratch,
               bool verifyAll = true, ParsedDefinitions *parsed = nullptr,
               bool keepParsed = false) {
  mlir::MLIRContext *context = module.getContext();
  std::vector<pulse::CallOp> calls;
  module->walk([&](pulse::CallOp call) {
    auto held =
        symbols.lookup<mlir::func::FuncOp>(call.getCalleeAttr().getAttr());
    if (!held || held.isExternal() || given.count(call.getCallee().str()))
      calls.push_back(call);
  });
  if (calls.empty())
    return false;
  const bool hasCouplingLines = pulse::holdsCouplingLines(*context);

  auto callerOf = [](pulse::CallOp call) {
    return call->getParentOfType<mlir::func::FuncOp>().getSymName().str();
  };
  // Each definition read once, and each callee made once for the lines of
  // its qudits.
  ParsedDefinitions read;
  if (parsed)
    read = std::move(*parsed);
  std::map<std::pair<std::string, std::string>, mlir::func::FuncOp> made;
  std::set<std::pair<std::string, std::string>> own;
  QuditsOfLines qudits(symbols.lookup<mlir::func::FuncOp>(entry));
  bool resolved = false;
  for (pulse::CallOp call : calls) {
    std::string name = call.getCallee().str();
    auto found = given.find(name);
    if (found == given.end()) {
      std::string names;
      for (const auto &item : given)
        names += (names.empty() ? "" : ", ") + item.first;
      throw std::invalid_argument(
          "load: " + callerOf(call) + " calls @" + name +
          ", which is neither a function of the module nor a definition of "
          "the quantum system (its definitions: " +
          names + ")");
    }
    auto &definitionSource = read[name];
    mlir::ModuleOp source = definitionSource.get();
    if (!source) {
      // A definition that gets coupling lines is called with them: a module
      // read into a context without their ops holds none to hand it.
      if (!hasCouplingLines &&
          llvm::StringRef(found->second).contains("coupling_line")) [[unlikely]]
        throw std::invalid_argument(
            "load: " + callerOf(call) + " calls @" + name +
            ", whose definition gets coupling lines, and holds none to hand "
            "it; fetch the coupling lines of its qudits "
            "(pulse.get_coupling_line) and pass them to the call");
      auto parse = [&] {
        mlir::ParserConfig definitionConfig(context);
        auto parsedDefinition = mlir::parseSourceString<mlir::ModuleOp>(
            found->second, definitionConfig, sourceOf(name));
        // A definition that names a probe in a context that does not
        // register it is read again in one that does.
        if (!parsedDefinition) [[unlikely]]
          requireRegisteredApart(found->second, context);
        pulse::eraseOneLineSyncs(parsedDefinition.get(), found->second);
        return parsedDefinition;
      };
      if (keepParsed)
        definitionSource.cached =
            ContextStore::parsedDefinition(context, name, found->second, parse);
      else
        definitionSource.owned = parse();
      source = definitionSource.get();
    }
    std::string why;
    mlir::func::FuncOp definition =
        source ? definitionOf(source, why) : mlir::func::FuncOp();
    llvm::SmallVector<pulse::QuditLines> has;
    std::string key;
    if (definition) {
      has = linesOf(call, definition, lines, qudits);
      for (const pulse::QuditLines &qudit : has)
        key +=
            std::string(qudit.drive ? "d" : "-") + (qudit.readout ? "r" : "-");
    }
    mlir::func::FuncOp &callee = made[{name, key}];
    auto held = symbols.lookup<mlir::func::FuncOp>(name);
    if (held && !held.isExternal()) {
      // The module's own function of the definition's name: run as it is
      // only where it is the function the definition makes, for each set
      // of lines it is called with.
      if (own.count({name, key}))
        continue;
      bool same = false;
      if (definition) {
        mlir::OwningOpRef<mlir::ModuleOp> aside =
            mlir::ModuleOp::create(mlir::UnknownLoc::get(context));
        mlir::FailureOr<mlir::func::FuncOp> expected =
            pulse::makeCallee(definition, name, has, *aside);
        if (mlir::succeeded(expected)) {
          mlir::OwningOpRef<mlir::func::FuncOp> copy = held.clone();
          copy->setSymName(expected->getSymName());
          copy->setPrivate();
          // The definition a callee was made of is no part of what it
          // runs (pulse.made_from, for pulse.from_call).
          (*expected)->removeAttr(pulse::kMadeFromAttr);
          (*copy)->removeAttr(pulse::kMadeFromAttr);
          same = printed(*copy) == printed(*expected);
        }
        scratch.taken();
      }
      if (!same)
        throw std::invalid_argument(
            "load: the module holds its own @" + name +
            ", and the quantum system defines " + name +
            " as another function; " + callerOf(call) + " calls @" + name +
            ": rename the module's function, or leave it out to run the "
            "definition");
      own.insert({name, key});
      continue;
    }
    if (!callee) {
      mlir::FailureOr<mlir::func::FuncOp> fresh = mlir::failure();
      if (definition)
        fresh = pulse::makeCallee(definition, name, has, symbols);
      if (mlir::failed(fresh))
        throw std::invalid_argument("load: the definition " + name + " " +
                                    (why.empty() ? "is not one:" : why) +
                                    scratch.taken());
      callee = *fresh;
    }
    mlir::FunctionType type = callee.getFunctionType();
    if (mlir::TypeRange(type.getInputs()) != call.getArgs().getTypes() ||
        mlir::TypeRange(type.getResults()) != call->getResultTypes())
      throw std::invalid_argument(
          "load: " + callerOf(call) + " calls @" + name + " with " +
          printed(call.getArgs().getTypes()) + " and takes " +
          printed(call->getResultTypes()) +
          " from it; its definition runs as @" + callee.getSymName().str() +
          ", which takes " + printed(type.getInputs()) + " and returns " +
          printed(type.getResults()));
    if (hasCouplingLines && definition) [[unlikely]] {
      if (auto reached = callee->getAttrOfType<mlir::ArrayAttr>(
              pulse::kCouplingQuditsAttr))
        checkCoupledCall(call, reached, definition, has, qudits,
                         callerOf(call));
    }
    call.setCalleeAttr(
        mlir::FlatSymbolRefAttr::get(context, callee.getSymName()));
    resolved = true;
  }
  if (!resolved)
    return false;
  // The declarations of the definitions the module called, now called by
  // no op: the uses of every symbol, found in one walk.
  // Where an op's uses of symbols are not known, every declaration stays.
  llvm::StringSet<> used;
  if (auto uses = mlir::SymbolTable::getSymbolUses(module)) {
    for (const mlir::SymbolTable::SymbolUse &use : *uses)
      used.insert(use.getSymbolRef().getRootReference().getValue());
    for (const auto &item : read)
      if (auto declared = symbols.lookup<mlir::func::FuncOp>(item.first);
          declared && declared.isExternal() && !used.contains(item.first))
        symbols.erase(declared);
  }
  if (!verifyAll)
    return true;
  if (mlir::failed(mlir::verify(module)))
    throw std::invalid_argument(
        "load: the module with the definitions it calls does not verify:" +
        scratch.taken());
  return true;
}

/// resolveDefinitions in a context that registers what a context registers
/// apart (pulse/CouplingLines.h) when `coupled`.
static std::string resolveDefinitionsWith(
    const std::string &text, const Definitions &given, const std::string &entry,
    const std::vector<std::pair<bool, bool>> &lines, bool coupled) {
  // The definitions are parsed in this context too.
  Scratch scratch(text, coupled);
  mlir::ParserConfig config(&scratch.context, /*verifyAfterParse=*/false);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text, config, "-");
  if (!module) {
    requireRegisteredApart(text, &scratch.context);
    throw std::invalid_argument("load: cannot read the module" +
                                scratch.taken());
  }
  pulse::eraseOneLineSyncs(module.get(), text);
  mlir::SymbolTable symbols(*module);
  if (!resolveIn(*module, symbols, given, entry, lines, scratch))
    return {};
  // Printed with the locations of the module's text and of each
  // definition's, so that what is found wrong later says where.
  std::string out;
  llvm::raw_string_ostream os(out);
  module->print(os, mlir::OpPrintingFlags().assumeVerified().enableDebugInfo(
                        /*enable=*/true, /*prettyForm=*/false));
  return out;
}

std::string
resolveDefinitions(const std::string &text, const Definitions &given,
                   const std::string &entry,
                   const std::vector<std::pair<bool, bool>> &lines) {
  try {
    return resolveDefinitionsWith(text, given, entry, lines, false);
  } catch (const NeedsRegisteredApart &) {
    // A module or a definition that names a probe, say: read again in a
    // context that registers it.
    return resolveDefinitionsWith(text, given, entry, lines, true);
  }
}

/// What a kernel's call of the definition `name` (its text `text`) passes
/// and takes, with `lines` giving for each of its qudits whether the
/// control system has a drive line and a readout line for it (empty: both),
/// as makeCallee makes the function the call runs:
///   - per value argument, in order: (its name, "f64" or "i64", whether it
///     sets a length in the function);
///   - per qudit, in order: whether the call passes its drive line and
///     tone, and whether it passes its readout line and tone;
///   - per coupling line, in order: the places among the qudits of the
///     qudits it reaches;
///   - how many readouts the function makes, and for each measurement it
///     returns, the place of its readout among them.
/// A value's name is the one the module's pulse.param_names gives it, else
/// the one its text writes (`%amplitude`). Throws with the reason where the
/// definition is not one, or does not run on qudits with those lines.
LoadedDefinitionSignature
definitionSignature(const std::string &name, const std::string &text,
                    const std::vector<std::pair<bool, bool>> &lines) {
  bool coupled = pulse::namesRegisteredApart(text);
  Scratch scratch({}, coupled);
  mlir::ParserConfig config(&scratch.context);
  llvm::SourceMgr sources;
  sources.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(text, sourceOf(name)),
      llvm::SMLoc());
  mlir::AsmParserState state;
  mlir::Block top;
  if (mlir::failed(mlir::parseAsmSourceFile(sources, &top, config, &state)) ||
      top.empty() || !mlir::isa<mlir::ModuleOp>(top.front()))
    throw std::invalid_argument(
        "the definition " + name +
        " is not a module of the Pulse dialect:" + scratch.taken());
  auto module = mlir::cast<mlir::ModuleOp>(top.front());
  std::string why;
  mlir::func::FuncOp definition = definitionOf(module, why);
  if (!definition)
    throw std::invalid_argument("the definition " + name + " " + why);
  // The names the module gives its values, where it gives them.
  llvm::SmallVector<std::string> stated;
  if (auto names = module->getAttrOfType<mlir::ArrayAttr>("pulse.param_names"))
    for (mlir::Attribute item : names)
      if (auto given = mlir::dyn_cast<mlir::StringAttr>(item))
        stated.push_back(given.str());
  const mlir::AsmParserState::BlockDefinition *written =
      state.getBlockDef(&definition.getBody().front());
  size_t quditCount = 0;
  for (mlir::Type type : definition.getArgumentTypes())
    quditCount += mlir::isa<pulse::QuditType>(type);
  llvm::SmallVector<pulse::QuditLines> has;
  if (lines.size() == quditCount)
    for (const auto &[drive, readout] : lines)
      has.push_back({drive, readout});
  mlir::OwningOpRef<mlir::ModuleOp> into =
      mlir::ModuleOp::create(mlir::UnknownLoc::get(&scratch.context));
  if (mlir::Attribute says = module->getAttr("pulse.coupling_lines"))
    (*into)->setAttr("pulse.coupling_lines", says);
  mlir::FailureOr<mlir::func::FuncOp> callee =
      pulse::makeCallee(definition, name, has, *into);
  if (mlir::failed(callee))
    throw std::invalid_argument(
        "the definition " + name +
        " does not run on these qudits:" + scratch.taken());
  LoadedDefinitionSignature signature;
  if (auto defaults =
          module->getAttrOfType<mlir::DictionaryAttr>("pulse.length_defaults"))
    for (mlir::NamedAttribute entry : defaults)
      if (auto value = mlir::dyn_cast<mlir::IntegerAttr>(entry.getValue());
          value && value.getType().isInteger(64))
        signature.lengthDefaults.emplace(entry.getName().str(), value.getInt());
  unsigned valueIndex = 0, quditIndex = 0;
  for (mlir::BlockArgument argument : definition.getArguments()) {
    mlir::Type type = argument.getType();
    if (mlir::isa<pulse::QuditType>(type)) {
      bool drives = false, readsOut = false;
      for (mlir::Operation *user : argument.getUsers()) {
        drives |= mlir::isa<pulse::GetDriveLineOp>(user);
        readsOut |= mlir::isa<pulse::GetReadoutLineOp>(user);
      }
      bool hasDrive = has.empty() || has[quditIndex].drive;
      signature.qudits.emplace_back(hasDrive && (drives || readsOut), readsOut);
      ++quditIndex;
      continue;
    }
    if (!type.isF64() && !type.isInteger(64))
      throw std::invalid_argument("the definition " + name +
                                  " takes a value that is neither f64 nor i64");
    std::string valueName;
    if (stated.size() > valueIndex) {
      valueName = stated[valueIndex];
    } else if (written && argument.getArgNumber() < written->arguments.size()) {
      llvm::SMRange range = written->arguments[argument.getArgNumber()].loc;
      if (range.isValid())
        valueName =
            llvm::StringRef(range.Start.getPointer(),
                            range.End.getPointer() - range.Start.getPointer())
                .ltrim('%')
                .str();
    }
    if (valueName.empty())
      throw std::invalid_argument("the definition " + name +
                                  " does not name its value " +
                                  std::to_string(valueIndex + 1));
    // 0: no length; 1: a wait's, from 0 cycles; 2: a waveform's, from 1.
    mlir::Value taken = callee->getArgument(valueIndex);
    int length = 0;
    if (loader::setsLength(taken, *into))
      length = loader::setsLength(taken, *into, /*widthOnly=*/true) ? 2 : 1;
    signature.values.emplace_back(std::move(valueName),
                                  type.isF64() ? "f64" : "i64", length);
    ++valueIndex;
  }
  if (auto reached =
          (*callee)->getAttrOfType<mlir::ArrayAttr>(pulse::kCouplingQuditsAttr))
    for (mlir::Attribute places : reached) {
      auto listed = mlir::cast<mlir::DenseI64ArrayAttr>(places).asArrayRef();
      signature.coupling.emplace_back(listed.begin(), listed.end());
    }
  // The readouts in the order the function makes them, and the readout of
  // each measurement it returns.
  llvm::DenseMap<mlir::Operation *, int64_t> readouts;
  definition.walk([&](pulse::ReadoutOp readout) {
    readouts.try_emplace(readout, static_cast<int64_t>(readouts.size()));
  });
  definition.walk([&](mlir::func::ReturnOp done) {
    for (mlir::Value measured : done.getOperands()) {
      mlir::Operation *made = measured.getDefiningOp();
      auto found = made ? readouts.find(made) : readouts.end();
      signature.returned.push_back(found == readouts.end() ? int64_t{-1}
                                                           : found->second);
    }
  });
  signature.readouts = static_cast<int64_t>(readouts.size());
  return signature;
}

} // namespace

/// Whether `symbol` is the name makeCallee gives a callee of the definition
/// `name`: the name, a dot and eight hex digits.
static bool calleeOf(llvm::StringRef symbol, llvm::StringRef name) {
  if (symbol.size() != name.size() + 9 || !symbol.starts_with(name) ||
      symbol[name.size()] != '.')
    return false;
  return llvm::all_of(symbol.drop_front(name.size() + 1), [](char c) {
    return llvm::isDigit(c) || (c >= 'a' && c <= 'f');
  });
}

bool swapDefinitionsIn(mlir::ModuleOp module, const Definitions &changed,
                       const std::string &entry,
                       const std::vector<std::pair<bool, bool>> &lines,
                       double clockGHz) {
  mlir::MLIRContext *context = module.getContext();
  ThreadErrors errors(context);
  // Each new definition read as the system file's are checked
  // (checkDefinitions), in the module's context, and read once.
  ParsedDefinitions parsed;
  for (const auto &[name, text] : changed) {
    mlir::ParserConfig config(context);
    auto &source = parsed[name].owned;
    source =
        mlir::parseSourceString<mlir::ModuleOp>(text, config, sourceOf(name));
    pulse::eraseOneLineSyncs(source.get(), text);
    std::string why;
    if (!source)
      why = "is not a module of the Pulse dialect:" + errors.taken();
    else if (auto system = pulse::controlSystemOf(*source);
             definitionOf(*source, why) && system &&
             system.clockGHz() != clockGHz)
      why = "is scheduled on a clock of " + shown(system.clockGHz()) +
            " GHz, and the quantum system's program clock is " +
            shown(clockGHz) + " GHz";
    if (!why.empty())
      throw std::invalid_argument("the new definition of '" + name + "' " +
                                  why);
  }
  mlir::SymbolTable symbols(module);
  // Each call of a callee of a changed definition names the definition
  // again, as the module wrote it, and its callee is noted.
  llvm::SmallVector<std::pair<pulse::CallOp, mlir::func::FuncOp>> calls;
  module->walk([&](pulse::CallOp call) {
    llvm::StringRef callee = call.getCallee();
    auto dot = callee.rfind('.');
    if (dot == llvm::StringRef::npos)
      return;
    auto found = changed.find(callee.take_front(dot).str());
    if (found == changed.end() || !calleeOf(callee, found->first))
      return;
    auto function = symbols.lookup<mlir::func::FuncOp>(callee);
    if (!function || function.isExternal())
      return;
    calls.push_back({call, function});
    call.setCalleeAttr(mlir::FlatSymbolRefAttr::get(context, found->first));
  });
  if (calls.empty())
    return false;
  resolveIn(module, symbols, changed, entry, lines, errors, /*verifyAll=*/false,
            &parsed);
  // Each new callee takes the place of the one it replaces, so that the
  // module holds its functions in the order a load with the new definitions
  // gives them; the old ones, called by no op now, go.
  llvm::SmallPtrSet<mlir::Operation *, 4> moved;
  llvm::SetVector<mlir::Operation *> old;
  for (auto [call, before] : calls) {
    old.insert(before);
    auto now =
        symbols.lookup<mlir::func::FuncOp>(call.getCalleeAttr().getAttr());
    if (now && now != before && moved.insert(now).second) {
      now->moveBefore(before);
      // The rest of the module was verified when it was read, and the
      // calls' types are checked as they are resolved: the new callees
      // alone are verified.
      if (mlir::failed(mlir::verify(now)))
        throw std::invalid_argument(
            "the new definition of '" +
            call.getCallee().rsplit('.').first.str() +
            "' makes a callee that does not verify:" + errors.taken());
    }
  }
  for (mlir::Operation *function : old)
    if (mlir::SymbolTable::symbolKnownUseEmpty(function, module))
      symbols.erase(function);
  return true;
}

bool resolveDefinitionsIn(mlir::ModuleOp module, const Definitions &given,
                          const std::string &entry,
                          const std::vector<std::pair<bool, bool>> &lines,
                          bool keepParsed) {
  ThreadErrors errors(module.getContext());
  mlir::SymbolTable symbols(module);
  return resolveIn(module, symbols, given, entry, lines, errors,
                   /*verifyAll=*/true,
                   /*parsed=*/nullptr, keepParsed);
}

struct OperationTiming {
  mlir::OperationName name;
  std::array<mlir::Attribute, 3> times;
  llvm::SmallVector<int64_t, 4> operands;

  bool operator==(const OperationTiming &) const = default;
};

/// Record starts, durations and the order of the timed values each operation
/// reads. SSA IDs come from the same traversal in both versions of a callee.
static llvm::SmallVector<OperationTiming, 8>
timedOperations(mlir::func::FuncOp function) {
  constexpr llvm::StringLiteral start = "start_cycles";
  constexpr llvm::StringLiteral attributes[] = {start, "duration_cycles",
                                                "pulse.min_cycles"};
  llvm::SmallVector<OperationTiming, 8> operations;
  llvm::DenseMap<mlir::Value, int64_t> ids;
  auto timed = [](mlir::Type type) {
    return &type.getDialect() ==
               type.getContext()->getLoadedDialect<pulse::PulseDialect>() &&
           !mlir::isa<pulse::WaveformType>(type);
  };
  for (mlir::BlockArgument argument : function.getArguments())
    ids[argument] = static_cast<int64_t>(ids.size());
  function.walk([&](mlir::Operation *op) {
    bool held = op->hasAttr(start) ||
                llvm::any_of(op->getOperandTypes(), timed) ||
                llvm::any_of(op->getResultTypes(), timed);
    if (!held)
      return;
    OperationTiming &timing =
        operations.emplace_back(OperationTiming{op->getName(), {}, {}});
    for (auto [index, attribute] : llvm::enumerate(attributes))
      timing.times[index] = op->getAttr(attribute);
    for (mlir::Value operand : op->getOperands())
      if (timed(operand.getType()))
        timing.operands.push_back(ids.lookup_or(operand, -1));
    for (mlir::Value result : op->getResults())
      ids[result] = static_cast<int64_t>(ids.size());
  });
  return operations;
}

/// The callees share a context, so their types and timing attributes are
/// uniqued. A different duration or signature rules out reusing placement
/// before walking either body.
static bool sameTiming(mlir::func::FuncOp before, mlir::func::FuncOp after) {
  constexpr llvm::StringLiteral length = "pulse.length_cycles";
  return before.getFunctionType() == after.getFunctionType() &&
         before->getAttr(length) == after->getAttr(length) &&
         timedOperations(before) == timedOperations(after);
}

mlir::OwningOpRef<mlir::ModuleOp>
swapPlacedCallCallees(mlir::ModuleOp placed, mlir::ModuleOp replacement,
                      const std::vector<std::string> &names) {
  if (placed.getContext() != replacement.getContext())
    return {};
  bool blocks = false;
  placed.walk([&](pulse::ScheduleBlockOp) {
    blocks = true;
    return mlir::WalkResult::interrupt();
  });
  if (blocks)
    return {};
  // The callee of `name` a module holds: one function named
  // <name>.<8 hex digits>, and no copy of it.
  auto calleeIn = [](mlir::ModuleOp module, llvm::StringRef name,
                     bool copies) -> mlir::func::FuncOp {
    mlir::func::FuncOp found;
    for (auto function : module.getOps<mlir::func::FuncOp>()) {
      llvm::StringRef symbol = function.getSymName();
      if (!symbol.starts_with(name) || symbol.size() <= name.size() ||
          symbol[name.size()] != '.')
        continue;
      llvm::StringRef rest = symbol.drop_front(name.size() + 1);
      bool digest = rest.size() == 8 && llvm::all_of(rest, [](char c) {
                      return llvm::isDigit(c) || (c >= 'a' && c <= 'f');
                    });
      if (digest && !found && !function.isExternal()) {
        found = function;
        continue;
      }
      // Another callee of the name (other lines), or a copy of one.
      if (digest || copies || rest.size() > 8)
        return {};
    }
    return found;
  };
  llvm::SmallVector<std::pair<std::string, mlir::func::FuncOp>> swaps;
  for (const std::string &name : names) {
    mlir::func::FuncOp was = calleeIn(placed, name, true);
    mlir::func::FuncOp now = calleeIn(replacement, name, false);
    if (!was || !now || !sameTiming(was, now))
      return {};
    if (was.getSymName() != now.getSymName())
      swaps.push_back({was.getSymName().str(), now});
  }
  mlir::OwningOpRef<mlir::ModuleOp> module(placed.clone());
  mlir::SymbolTable symbols(*module);
  for (auto &swap : swaps) {
    // Named references, not a structured binding: clang before 16 refuses
    // a lambda that refers to a structured binding.
    const auto &was = swap.first;
    auto &now = swap.second;
    auto old = symbols.lookup<mlir::func::FuncOp>(was);
    auto fresh = mlir::cast<mlir::func::FuncOp>(now->clone());
    symbols.insert(fresh, mlir::Block::iterator(old));
    auto name =
        mlir::FlatSymbolRefAttr::get(placed.getContext(), fresh.getSymName());
    module->walk([&](pulse::CallOp call) {
      if (call.getCallee() == was)
        call.setCalleeAttr(name);
    });
    symbols.erase(old);
  }
  return module;
}

namespace definitions {

std::map<std::string, std::string> check(const DefinitionTexts &given,
                                         double clockGHz) {
  return checkDefinitions(given, clockGHz);
}

std::string ofKernel(const std::string &text, const std::string &name,
                     const std::vector<int64_t> &returned,
                     const std::string &timed,
                     const std::vector<int64_t> &lengths,
                     const std::map<std::string, int64_t> &defaults) {
  return definitionOfKernel(text, name, returned, timed, lengths, defaults);
}

std::string ofKernel(mlir::ModuleOp module, mlir::ModuleOp timed,
                     const std::string &name,
                     const std::vector<int64_t> &returned,
                     const std::vector<int64_t> &lengths,
                     const std::map<std::string, int64_t> &defaults) {
  ThreadErrors errors(module.getContext());
  if (timed && mlir::failed(mlir::verify(module)))
    throw std::invalid_argument("the kernel's module does not verify:" +
                                errors.taken());
  normalizeKernelSyncs(module);
  mlir::func::FuncOp definition = kernelFunction(module);
  if (timed) {
    normalizeKernelSyncs(timed);
    timeKernelLengths(definition, timed, lengths);
  }
  makeKernelDefinition(module, definition, name, returned, defaults);
  if (mlir::failed(mlir::verify(module)))
    throw std::invalid_argument("the kernel's definition does not verify:" +
                                errors.taken());
  return printModule(module, PrintVerification::Verified);
}

LoadedDefinitionSignature
signature(const std::string &name, const std::string &text,
          const std::vector<std::pair<bool, bool>> &lines) {
  return definitionSignature(name, text, lines);
}

std::string resolve(const std::string &text, const DefinitionTexts &given,
                    const std::string &entry,
                    const std::vector<std::pair<bool, bool>> &lines) {
  return resolveDefinitions(text, given, entry, lines);
}

} // namespace definitions
} // namespace cudaq_pulse
