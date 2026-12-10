//===- DriveTones.cpp - The drives off their own line's tone --------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// PulseModule::drive_tones (DriveTones.h): the drive nodes of
// Program.tree() whose tone (element 3) is not their line (element 2),
// read in place from the scheduled module, with no copy of it. The walk is
// that of Program.tree() (core/walk/ProgramTree.cpp), with the mapping of
// a call's operands to its function's arguments, so that a drive in a
// function a kept call runs is given in the caller's numbers.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/SymbolTable.h"

#include "DriveTones.h"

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

#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
// clang-format on

#include <cstdint>
#include <memory>
#include <optional>

namespace nb = nanobind;

namespace {

using Cycles = std::optional<int64_t>;

bool isLine(mlir::Type type) {
  return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType>(type);
}
bool isTone(mlir::Type type) { return mlir::isa<pulse::ToneType>(type); }

nb::object number(Cycles value) {
  return value ? nb::cast(*value) : nb::none();
}

class Reader {
public:
  explicit Reader(mlir::ModuleOp module)
      : module(module), variable(mlir::StringAttr::get(module->getContext(),
                                                       "classical.variable")) {}

  nb::tuple read(bool calls) {
    if (calls) {
      module.walk([&](pulse::CallOp call) {
        if (auto target =
                module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr()))
          called.insert(target.getOperation());
      });
      for (mlir::Operation &top : *module.getBody())
        if (auto from = top.getAttrOfType<mlir::FlatSymbolRefAttr>(
                pulse::kScheduledFromAttr)) {
          called.insert(&top);
          if (auto source = module.lookupSymbol<mlir::func::FuncOp>(from))
            called.insert(source.getOperation());
        }
    }
    // The lines as Program.tree() gives them: (role, qudit), in
    // allocation order.
    nb::list lines;
    for (mlir::Operation &top : *module.getBody())
      if (!called.contains(&top))
        top.walk([&](mlir::Operation *op) {
          if (!mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
            return;
          lineIndex.try_emplace(op, static_cast<int64_t>(lineIndex.size()));
          lines.append(nb::make_tuple(
              mlir::isa<pulse::GetDriveLineOp>(op) ? "drive" : "readout",
              pulse::quditOf(op)));
        });
    for (mlir::Operation &op : *module.getBody())
      if (!called.contains(&op))
        for (mlir::Region &region : op.getRegions())
          for (mlir::Block &block : region)
            build(block);
    return nb::make_tuple(lines, found);
  }

private:
  struct Definition;
  /// A drive or a call of a function a call runs, read once in the
  /// function's own numbers: its lines and tones by their place among the
  /// function's line and tone arguments (-1 for none), its start and
  /// shifts in the function's loops, and the rounds and arms of the loops
  /// and branches around it there.
  struct Item {
    mlir::Operation *op = nullptr;
    /// The function a call runs; null for a drive.
    Definition *callee = nullptr;
    llvm::SmallVector<int64_t, 4> lines, tones;
    Cycles start;
    /// A drive: its shift per round of each loop around it. A call: its
    /// periods, one per loop around it.
    llvm::SmallVector<Cycles, 2> shifts;
    llvm::SmallVector<Cycles, 2> trips;
    llvm::SmallVector<bool, 2> arms;
  };
  struct Definition {
    llvm::SmallVector<Item, 8> items;
  };

  /// What a call gives the function it runs, in the caller's numbers.
  struct Given {
    llvm::ArrayRef<int64_t> lines, tones;
    Cycles base;
    llvm::ArrayRef<Cycles> outerShifts;
  };

  int64_t indexOf(mlir::Value value) {
    mlir::Operation *allocation = trace(value);
    if (!allocation)
      return -1;
    auto known = lineIndex.find(allocation);
    return known == lineIndex.end() ? -1 : known->second;
  }

  /// In `function`: the place of the argument a line or tone value is a
  /// version of, among the function's arguments of its kind, or -1. Each
  /// value is traced once.
  int64_t placeOf(mlir::Value value, mlir::func::FuncOp function) {
    llvm::SmallVector<mlir::Value, 16> chain;
    int64_t place = -1;
    for (;;) {
      auto known = places.find(value);
      if (known != places.end()) {
        place = known->second;
        break;
      }
      chain.push_back(value);
      if (mlir::Value before = pulse::linearPredecessor(value)) {
        value = before;
        continue;
      }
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
      places[traced] = place;
    return place;
  }

  /// The definition of `function`, read once.
  Definition *definitionOf(mlir::func::FuncOp function) {
    auto known = definitions.find(function.getOperation());
    if (known != definitions.end())
      return known->second.get();
    auto made = std::make_unique<Definition>();
    Definition *definition = made.get();
    definitions[function.getOperation()] = std::move(made);
    Inside inside{function, definition};
    for (mlir::Block &body : function.getBody())
      read(body, inside);
    return definition;
  }

  /// The walk of a function's body into its definition.
  struct Inside {
    mlir::func::FuncOp function;
    Definition *definition;
    llvm::SmallVector<int64_t, 2> iteration;
    llvm::SmallVector<Cycles, 2> trips;
    llvm::SmallVector<bool, 2> arms;
  };

  void read(mlir::Block &block, Inside &in) {
    for (mlir::Operation &op : block) {
      if (mlir::isa<pulse::DriveOp>(op)) {
        Item item;
        item.op = &op;
        item.lines.push_back(placeOf(op.getOperand(0), in.function));
        item.tones.push_back(placeOf(op.getOperand(2), in.function));
        item.start = pulse::scheduledStart(&op, in.iteration);
        if (item.start)
          for (int64_t &k : in.iteration) {
            k = 1;
            Cycles next = pulse::scheduledStart(&op, in.iteration);
            k = 0;
            item.shifts.push_back(next ? Cycles(*next - *item.start)
                                       : std::nullopt);
          }
        item.trips = in.trips;
        item.arms = in.arms;
        in.definition->items.push_back(std::move(item));
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        in.trips.push_back(pulse::constantTripCount(loop));
        in.iteration.push_back(0);
        read(*loop.getBody(), in);
        in.iteration.pop_back();
        in.trips.pop_back();
      } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
        in.arms.push_back(true);
        read(branch.getThenRegion().front(), in);
        in.arms.back() = false;
        if (!branch.getElseRegion().empty())
          read(branch.getElseRegion().front(), in);
        in.arms.pop_back();
      } else if (auto call = mlir::dyn_cast<pulse::CallOp>(op)) {
        auto target =
            module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr());
        // A function that runs itself is not followed.
        if (!target || target.isExternal() || target == in.function)
          continue;
        Item item;
        item.op = &op;
        for (mlir::Value argument : call.getArgs()) {
          if (isLine(argument.getType()))
            item.lines.push_back(placeOf(argument, in.function));
          else if (isTone(argument.getType()))
            item.tones.push_back(placeOf(argument, in.function));
        }
        if (auto at = call.getStartCycles())
          item.start = static_cast<int64_t>(*at);
        item.shifts = periodsOf(call, in.iteration.size());
        item.trips = in.trips;
        item.arms = in.arms;
        item.callee = definitionOf(target);
        in.definition->items.push_back(std::move(item));
      } else {
        for (mlir::Region &region : op.getRegions())
          for (mlir::Block &nested : region)
            read(nested, in);
      }
    }
  }

  static llvm::SmallVector<Cycles, 2> periodsOf(pulse::CallOp call,
                                                size_t loops) {
    llvm::SmallVector<Cycles, 2> out;
    llvm::ArrayRef<int64_t> periods = call.getPeriodCycles();
    for (size_t k = 0; k < loops; ++k)
      out.push_back(k < periods.size() ? Cycles(periods[k]) : std::nullopt);
    return out;
  }

  /// The program's own ops.
  void build(mlir::Block &block) {
    for (mlir::Operation &op : block) {
      if (mlir::isa<pulse::DriveOp>(op)) {
        int64_t line = indexOf(op.getOperand(0));
        int64_t tone = indexOf(op.getOperand(2));
        if (tone == line && line >= 0) [[likely]]
          continue;
        Cycles start = pulse::scheduledStart(&op, iteration);
        llvm::SmallVector<Cycles, 2> shifts;
        if (start)
          for (int64_t &k : iteration) {
            k = 1;
            Cycles next = pulse::scheduledStart(&op, iteration);
            k = 0;
            shifts.push_back(next ? Cycles(*next - *start) : std::nullopt);
          }
        add(op, line, tone, start, shifts, {}, {});
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        trips.push_back(pulse::constantTripCount(loop));
        iteration.push_back(0);
        build(*loop.getBody());
        iteration.pop_back();
        trips.pop_back();
      } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
        arms.push_back(true);
        build(branch.getThenRegion().front());
        arms.back() = false;
        if (!branch.getElseRegion().empty())
          build(branch.getElseRegion().front());
        arms.pop_back();
      } else if (auto call = mlir::dyn_cast<pulse::CallOp>(op)) {
        auto target =
            module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr());
        if (!target || target.isExternal())
          continue;
        llvm::SmallVector<int64_t, 4> lines, tones;
        for (mlir::Value argument : call.getArgs()) {
          if (isLine(argument.getType()))
            lines.push_back(indexOf(argument));
          else if (isTone(argument.getType()))
            tones.push_back(indexOf(argument));
        }
        Cycles base;
        if (auto at = call.getStartCycles())
          base = static_cast<int64_t>(*at);
        llvm::SmallVector<Cycles, 2> outer = periodsOf(call, iteration.size());
        expand(*definitionOf(target), Given{lines, tones, base, outer});
      } else {
        for (mlir::Region &region : op.getRegions())
          for (mlir::Block &nested : region)
            build(nested);
      }
    }
  }

  static int64_t given(int64_t place, llvm::ArrayRef<int64_t> numbers) {
    return place >= 0 && static_cast<size_t>(place) < numbers.size()
               ? numbers[place]
               : -1;
  }

  /// A function's definition as a call that gives it `with` runs it: its
  /// drives in the caller's numbers.
  void expand(const Definition &definition, const Given &with) {
    // Functions that run each other are followed no deeper than there
    // are functions.
    if (depth > definitions.size())
      return;
    ++depth;
    for (const Item &item : definition.items) {
      if (!item.callee) {
        int64_t line = given(item.lines[0], with.lines);
        int64_t tone = given(item.tones[0], with.tones);
        if (tone == line && line >= 0) [[likely]]
          continue;
        Cycles start;
        llvm::SmallVector<Cycles, 4> shifts;
        if (item.start && with.base) {
          start = *with.base + *item.start;
          shifts.append(with.outerShifts.begin(), with.outerShifts.end());
          shifts.append(item.shifts.begin(), item.shifts.end());
        }
        add(*item.op, line, tone, start, shifts, item.trips, item.arms);
        continue;
      }
      llvm::SmallVector<int64_t, 4> lines, tones;
      for (int64_t place : item.lines)
        lines.push_back(given(place, with.lines));
      for (int64_t place : item.tones)
        tones.push_back(given(place, with.tones));
      Cycles base;
      if (item.start && with.base)
        base = *with.base + *item.start;
      llvm::SmallVector<Cycles, 4> outer(with.outerShifts.begin(),
                                         with.outerShifts.end());
      outer.append(item.shifts.begin(), item.shifts.end());
      size_t heldTrips = trips.size(), heldArms = arms.size();
      trips.append(item.trips.begin(), item.trips.end());
      arms.append(item.arms.begin(), item.arms.end());
      expand(*item.callee, Given{lines, tones, base, outer});
      trips.resize(heldTrips);
      arms.resize(heldArms);
    }
    --depth;
  }

  /// The drive's node as Program.tree() gives it, with the caller's
  /// numbers, and the rounds and arms around it: the program's, then
  /// `ownTrips` and `ownArms` in the function it lies in.
  void add(mlir::Operation &op, int64_t line, int64_t tone, Cycles start,
           llvm::ArrayRef<Cycles> shifts, llvm::ArrayRef<Cycles> ownTrips,
           llvm::ArrayRef<bool> ownArms) {
    nb::list shifted;
    for (const Cycles &shift : shifts)
      shifted.append(number(shift));
    auto loc = mlir::dyn_cast<mlir::FileLineColLoc>(op.getLoc());
    nb::object site = nb::none();
    if (loc && loc.getFilename().getValue() == "pulse.site")
      site = nb::cast(loc.getColumn() ? -int64_t(loc.getLine()) - 1
                                      : int64_t(loc.getLine()));
    nb::tuple node =
        nb::make_tuple("drive", site, line, tone, number(start),
                       number(pulse::scheduledDuration(&op)), shifted,
                       static_cast<bool>(op.getDiscardableAttr(variable)));
    nb::list round, branch;
    for (const Cycles &t : trips)
      round.append(number(t));
    for (const Cycles &t : ownTrips)
      round.append(number(t));
    for (bool arm : arms)
      branch.append(arm);
    for (bool arm : ownArms)
      branch.append(arm);
    found.append(nb::make_tuple(node, nb::tuple(round), nb::tuple(branch)));
  }

  mlir::ModuleOp module;
  mlir::StringAttr variable;
  llvm::SmallPtrSet<mlir::Operation *, 8> called;
  llvm::DenseMap<mlir::Operation *, int64_t> lineIndex;
  llvm::DenseMap<mlir::Value, int64_t> places;
  llvm::DenseMap<mlir::Operation *, std::unique_ptr<Definition>> definitions;
  pulse::AllocationTracer trace;
  /// The loops and branches around the op being read, in the program and
  /// in the functions the calls being read run.
  llvm::SmallVector<int64_t, 2> iteration;
  llvm::SmallVector<Cycles, 2> trips;
  llvm::SmallVector<bool, 2> arms;
  size_t depth = 0;
  nb::list found;
};

} // namespace

namespace cudaq_pulse {
nb::tuple driveTones(mlir::ModuleOp module, bool calls) {
  return Reader(module).read(calls);
}
} // namespace cudaq_pulse
