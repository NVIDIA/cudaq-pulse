//===- CalibrationDefinitions.cpp - A system file's definitions -----------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "CalibrationDefinitions.h"
#include "ContextDialects.h"

#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdio>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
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
// clang-format on

#include "cudaq-pulse/Analysis/Timing.h"
#include "cudaq-pulse/Transforms/Definitions.h"

namespace nb = nanobind;

namespace cudaq_pulse {
namespace {

using Definitions = std::map<std::string, std::string>;

/// A context of the calling thread's own, with the dialects a module of a
/// compiled kernel has, and the errors emitted in it, each with where it is.
struct Scratch {
  Scratch()
      : context(sharedContextDialects(),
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
  }
  /// The errors emitted since the last call, and none kept.
  std::string taken() { return std::exchange(errors, std::string()); }

  mlir::MLIRContext context;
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
  Scratch scratch;
  std::map<std::string, std::string> found;
  for (const auto &[name, text] : given) {
    std::string &why = found[name];
    mlir::ParserConfig config(&scratch.context);
    auto module =
        mlir::parseSourceString<mlir::ModuleOp>(text, config, sourceOf(name));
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
    if (mlir::failed(pulse::makeCallee(definition, name, {}, *into))) {
      why = "is not a definition:" + scratch.taken();
      continue;
    }
    if (mlir::failed(mlir::verify(*into)))
      why = "makes a callee that does not verify:" + scratch.taken();
  }
  return found;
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
        auto argument = mlir::dyn_cast<mlir::BlockArgument>(op->getOperand(0));
        if (argument && argument.getOwner() == block)
          found = places.lookup_or(argument, -1);
        break;
      }
    }
    for (mlir::Value value : path)
      seen[value] = found;
    return found;
  }

private:
  mlir::Block *block = nullptr;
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
    bool readsOut = false;
    for (mlir::Operation *user : qudit.getUsers())
      readsOut |= mlir::isa<pulse::GetReadoutLineOp>(user);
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

/// Where a loop states its period: the place of the scf.for in the module's
/// text (file, line, column), and the period in cycles.
using StatedPeriods =
    std::vector<std::tuple<std::string, int64_t, int64_t, int64_t>>;

/// Gives each loop of `module` at a place of `periods` that period.
void statePeriods(mlir::ModuleOp module, const StatedPeriods &periods) {
  for (const auto &[file, line, column, period] : periods) {
    bool found = false;
    module->walk([&](mlir::scf::ForOp loop) {
      auto place = loop->getLoc()->findInstanceOf<mlir::FileLineColLoc>();
      if (!place || place.getFilename() != file ||
          place.getLine() != static_cast<unsigned>(line) ||
          place.getColumn() != static_cast<unsigned>(column))
        return;
      loop->setAttr(
          "pulse.period_cycles",
          mlir::IntegerAttr::get(
              mlir::IntegerType::get(module.getContext(), 64), period));
      found = true;
    });
    if (!found)
      throw std::invalid_argument("load: the module has no loop at " + file +
                                  ":" + std::to_string(line) + ":" +
                                  std::to_string(column));
  }
}

/// `text`, a module whose pulse.call ops may name definitions of `given`
/// that it does not hold, with the callee of each such definition in it and
/// those calls running it, and each loop at a place of `periods` stating
/// that period; "" for a module that has no such call and is given no
/// period. `lines` gives, for each qudit argument of `entry` in order,
/// whether its controller has a drive line and a readout line for it
/// (empty: both).
std::string resolveDefinitions(const std::string &text,
                               const Definitions &given,
                               const std::string &entry,
                               const std::vector<std::pair<bool, bool>> &lines,
                               const StatedPeriods &periods) {
  Scratch scratch;
  mlir::ParserConfig config(&scratch.context, /*verifyAfterParse=*/false);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text, config, "-");
  if (!module)
    throw std::invalid_argument("load: cannot read the module" +
                                scratch.taken());
  statePeriods(*module, periods);
  // One table for the module: each lookup, and each callee added, takes the
  // time of its own name.
  mlir::SymbolTable symbols(*module);
  std::vector<pulse::CallOp> calls;
  module->walk([&](pulse::CallOp call) {
    auto held = symbols.lookup<mlir::func::FuncOp>(call.getCallee());
    if (!held || held.isExternal() || given.count(call.getCallee().str()))
      calls.push_back(call);
  });
  if (calls.empty() && periods.empty())
    return {};

  auto callerOf = [](pulse::CallOp call) {
    return call->getParentOfType<mlir::func::FuncOp>().getSymName().str();
  };
  // Each definition read once, and each callee made once for the lines of
  // its qudits.
  std::map<std::string, mlir::OwningOpRef<mlir::ModuleOp>> read;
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
    auto &source = read[name];
    if (!source) {
      mlir::ParserConfig definitionConfig(&scratch.context);
      source = mlir::parseSourceString<mlir::ModuleOp>(
          found->second, definitionConfig, sourceOf(name));
    }
    std::string why;
    mlir::func::FuncOp definition =
        source ? definitionOf(*source, why) : mlir::func::FuncOp();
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
            mlir::ModuleOp::create(mlir::UnknownLoc::get(&scratch.context));
        mlir::FailureOr<mlir::func::FuncOp> expected =
            pulse::makeCallee(definition, name, has, *aside);
        if (mlir::succeeded(expected)) {
          mlir::OwningOpRef<mlir::func::FuncOp> copy = held.clone();
          copy->setSymName(expected->getSymName());
          copy->setPrivate();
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
    call.setCalleeAttr(
        mlir::FlatSymbolRefAttr::get(&scratch.context, callee.getSymName()));
    resolved = true;
  }
  if (!resolved && periods.empty())
    return {};
  // The declarations of the definitions the module called, now called by
  // no op: the uses of every symbol, found in one walk.
  // Where an op's uses of symbols are not known, every declaration stays.
  llvm::StringSet<> used;
  if (auto uses = mlir::SymbolTable::getSymbolUses(*module)) {
    for (const mlir::SymbolTable::SymbolUse &use : *uses)
      used.insert(use.getSymbolRef().getRootReference().getValue());
    for (const auto &item : read)
      if (auto declared = symbols.lookup<mlir::func::FuncOp>(item.first);
          declared && declared.isExternal() && !used.contains(item.first))
        symbols.erase(declared);
  }
  if (mlir::failed(mlir::verify(*module)))
    throw std::invalid_argument(
        "load: the module with the definitions it calls does not verify:" +
        scratch.taken());
  // Printed with the locations of the module's text and of each
  // definition's, so that what is found wrong later says where.
  std::string out;
  llvm::raw_string_ostream os(out);
  module->print(os, mlir::OpPrintingFlags().assumeVerified().enableDebugInfo(
                        /*enable=*/true, /*prettyForm=*/false));
  return out;
}

/// The names the pulse.call ops of `text` call, each once, in order, each
/// with whether the module holds a function of that name with a body.
std::vector<std::pair<std::string, bool>> calledNames(const std::string &text) {
  Scratch scratch;
  mlir::ParserConfig config(&scratch.context, /*verifyAfterParse=*/false);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text, config, "-");
  if (!module)
    throw std::invalid_argument("cannot read the module" + scratch.taken());
  mlir::SymbolTable symbols(*module);
  std::map<std::string, bool> names;
  module->walk([&](pulse::CallOp call) {
    auto held = symbols.lookup<mlir::func::FuncOp>(call.getCallee());
    names[call.getCallee().str()] = held && !held.isExternal();
  });
  return {names.begin(), names.end()};
}

/// Where a loop is and what it repeats at: (file, line, column) of the
/// scf.for, the period it states (0: none), and the periods its operations
/// repeat at from round to round, each once, smallest first.
using LoopPeriod =
    std::tuple<std::string, int64_t, int64_t, int64_t, std::vector<int64_t>>;

/// One row per scf.for of `bytes`, a scheduled module (as PulseModule
/// writes it), that has a place in the text it was read from. Each loop's
/// body is read once.
std::vector<LoopPeriod> loopPeriods(const std::string &bytes) {
  Scratch scratch;
  mlir::ParserConfig config(&scratch.context, /*verifyAfterParse=*/false);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(bytes, config, "-");
  if (!module)
    throw std::invalid_argument("cannot read the module" + scratch.taken());
  std::vector<LoopPeriod> rows;
  module->walk([&](mlir::scf::ForOp loop) {
    auto place = loop->getLoc()->findInstanceOf<mlir::FileLineColLoc>();
    if (!place)
      return;
    int64_t stated = 0;
    if (auto attr =
            loop->getAttrOfType<mlir::IntegerAttr>("pulse.period_cycles"))
      stated = attr.getInt();
    size_t level = pulse::enclosingLoops(loop).size();
    std::set<int64_t> periods;
    loop.getBody()->walk([&](mlir::Operation *op) {
      auto call = mlir::dyn_cast<pulse::CallOp>(op);
      llvm::ArrayRef<int64_t> repeats =
          call ? call.getPeriodCycles() : pulse::periodCycles(op);
      if (level < repeats.size())
        periods.insert(repeats[level]);
    });
    rows.emplace_back(place.getFilename().str(), place.getLine(),
                      place.getColumn(), stated,
                      std::vector<int64_t>(periods.begin(), periods.end()));
  });
  return rows;
}

} // namespace

void registerCalibrationDefinitions(nb::module_ &m) {
  m.def(
      "check_definitions",
      [](const Definitions &given, double clockGHz) {
        nb::gil_scoped_release release;
        return checkDefinitions(given, clockGHz);
      },
      nb::arg("definitions"), nb::arg("clock_ghz"),
      "Per definition of a system file's calibrations, by name, why the "
      "callee step does not take it, or an empty string");
  m.def(
      "resolve_definitions",
      [](nb::bytes module, const Definitions &given, const std::string &entry,
         const std::vector<std::pair<bool, bool>> &lines,
         const StatedPeriods &periods) {
        std::string text(module.c_str(), module.size());
        std::string out;
        {
          nb::gil_scoped_release release;
          out = resolveDefinitions(text, given, entry, lines, periods);
        }
        return nb::bytes(out.data(), out.size());
      },
      nb::arg("module"), nb::arg("definitions"), nb::arg("entry") = "",
      nb::arg("lines") = std::vector<std::pair<bool, bool>>(),
      nb::arg("periods") = StatedPeriods(),
      "The module with the callee of each definition it calls by name and "
      "does not hold, and the periods `periods` states on its loops; empty "
      "for a module that calls none and is given no period");
  m.def(
      "called_names",
      [](nb::bytes module) {
        std::string text(module.c_str(), module.size());
        nb::gil_scoped_release release;
        return calledNames(text);
      },
      nb::arg("module"),
      "(name, whether the module holds a function of it) of each name the "
      "module's pulse.call ops call");
  m.def(
      "loop_periods",
      [](nb::bytes module) {
        std::string bytes(module.c_str(), module.size());
        nb::gil_scoped_release release;
        return loopPeriods(bytes);
      },
      nb::arg("module"),
      "(file, line, column, stated period or 0, the periods its operations "
      "repeat at) of each scf.for of a scheduled module's bytecode that has "
      "a place");
}

} // namespace cudaq_pulse
