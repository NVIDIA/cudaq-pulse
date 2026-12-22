// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The time grid of each line: the program cycles between instants its
// controller's own clock can start an operation.
//
// A module's control system (`pulse.control_system`) gives each controller's
// grid (`grid_cycles`, 1 by default) and the controller of each line it
// lists. With one controller every line is on its grid; with several, a line
// it does not list (a runtime qudit's) is on the least common multiple of
// theirs. A module whose lines all start on every program cycle pays one
// attribute lookup to find out.
//
// Include after the Pulse dialect op and type headers and LineTrace.h.

#pragma once

#include "cudaq-pulse/Analysis/Variant.h"

#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinOps.h"
#include <numeric>

namespace pulse {
PULSE_VARIANT_OPEN

/// What a module's control system says of its lines, by qudit, read once.
struct ClockAttributes {
  ControlSystemAttr system;
  /// The least common multiple of the controllers' grids.
  int64_t grid = 1;
  /// Whether that least common multiple passes kMostGrid, where a start
  /// rounded to it could pass what an int64_t holds: `grid` is then 1, and
  /// the schedule passes refuse the module.
  bool gridTooLarge = false;
  /// The largest least common multiple of the controllers' grids, in
  /// program cycles, the schedule passes take.
  static constexpr int64_t kMostGrid = int64_t(1) << 40;
  /// By qudit, the grid of its drive and readout line (0: `grid`), only
  /// when the lines are on several controllers' grids.
  llvm::SmallVector<int64_t> driveGrid, readoutGrid;
  /// By qudit, the delay of its drive and readout line; empty without one.
  llvm::SmallVector<int64_t> driveDelay, readoutDelay;
  /// By qudit, how much later than scheduled a readout on its line ends as
  /// played: the delay and the fine delay rounded up; empty without one.
  llvm::SmallVector<int64_t> readoutReady;
  /// By qudit, the controller of its drive and readout line (-1: none), on
  /// several controllers.
  llvm::SmallVector<int64_t> driveOwner, readoutOwner;
#if PULSE_COUPLED
  /// By controller, its grid, when the lines are on several controllers'
  /// grids: a coupling line names its controller on its acquisition.
  llvm::SmallVector<int64_t> controllerGrid;
  /// Whether some coupling line of the module has a delay.
  bool couplingDelayed = false;
  /// The least common multiple of the timesteps coupling lines state for
  /// themselves (their acquisitions' `grid_cycles`); 0 for none.
  int64_t couplingGrid = 0;
#endif

  ClockAttributes() = default;

  explicit ClockAttributes(mlir::ModuleOp module)
      : system(module ? controlSystemOf(module) : ControlSystemAttr()) {
#if PULSE_COUPLED
    if (module)
      module->walk([&](GetCouplingLineOp line) {
        couplingDelayed |=
            couplingFact(line.getOperation(), "delay_cycles", 0) != 0;
        if (int64_t own = couplingFact(line.getOperation(), "grid_cycles", 0);
            own > 0)
          couplingGrid = couplingGrid ? std::lcm(couplingGrid, own) : own;
      });
#endif
    if (!system)
      return;
    llvm::ArrayRef<ControllerAttr> controllers = system.getControllers();
    for (ControllerAttr controller : controllers) {
      int64_t own = controller.getGridCycles();
      if (own <= 0 || own > kMostGrid) {
        gridTooLarge = true;
        break;
      }
      // Both at most kMostGrid: grid / gcd * own fits an unsigned 128-bit
      // product, and the check keeps the result at most kMostGrid.
      unsigned __int128 both =
          static_cast<unsigned __int128>(grid / std::gcd(grid, own)) * own;
      if (both > static_cast<unsigned __int128>(kMostGrid)) {
        gridTooLarge = true;
        break;
      }
      grid = static_cast<int64_t>(both);
    }
    if (gridTooLarge) {
      grid = 1;
      return;
    }
    bool several = controllers.size() > 1;
    bool gridded = several && grid > 1;
#if PULSE_COUPLED
    if (gridded)
      for (ControllerAttr controller : controllers)
        controllerGrid.push_back(controller.getGridCycles());
#endif
    for (LineAttr line : system.getLines()) {
      bool drive = line.getKind() == LineKind::Drive;
      int64_t controller = line.getController();
      for (int64_t qudit : line.getQudits()) {
        if (line.getDelayCycles() != 0)
          set(drive ? driveDelay : readoutDelay, qudit, line.getDelayCycles(),
              0);
        int64_t ready = line.getDelayCycles() + line.getFineCycles();
        if (!drive && ready != 0)
          set(readoutReady, qudit, ready, 0);
        if (gridded)
          set(drive ? driveGrid : readoutGrid, qudit,
              controllers[controller].getGridCycles(), 0);
        if (several)
          set(drive ? driveOwner : readoutOwner, qudit, controller, -1);
      }
    }
  }

  /// Whether some line has a delay.
  bool delayed() const {
#if PULSE_COUPLED
    if (couplingDelayed)
      return true;
#endif
    return !driveDelay.empty() || !readoutDelay.empty();
  }

private:
  static void set(llvm::SmallVector<int64_t> &table, int64_t qudit,
                  int64_t value, int64_t fill) {
    if (table.size() <= static_cast<size_t>(qudit))
      table.resize(qudit + 1, fill);
    table[qudit] = value;
  }
};

class LineGrid {
public:
  LineGrid() = default;

  explicit LineGrid(mlir::ModuleOp module)
      : LineGrid(ClockAttributes(module)) {}

  explicit LineGrid(const ClockAttributes &attrs)
      : fallback(attrs.grid), common(attrs.grid), drive(attrs.driveGrid),
        readout(attrs.readoutGrid) {
#if PULSE_COUPLED
    controllers = attrs.controllerGrid;
    if (attrs.couplingGrid) {
      common = std::lcm(common, attrs.couplingGrid);
      ownGrids = true;
    }
#endif
  }

  /// Whether some line has a grid coarser than one program cycle.
  bool enabled() const { return common > 1; }

  /// The least common multiple of every line's grid: where all can meet.
  int64_t lcm() const { return common; }

  /// The least common multiple of the controllers' grids: a request starts
  /// there, on a timestep of every controller that issues it, so that each
  /// controller's export starts it at the same instant.
  int64_t requests() const { return fallback; }

#if PULSE_COUPLED
  /// Whether some coupling line states a timestep of its own.
  bool couplingTimesteps() const { return ownGrids; }
#endif

  /// Whether lines have different grids, so `of` traces them.
  bool perLine() const {
#if PULSE_COUPLED
    if (!controllers.empty() || ownGrids)
      return true;
#endif
    return !drive.empty() || !readout.empty();
  }

  /// The grid of the line `line` is a version of; `trace` must not outlive
  /// a change to the IR.
  int64_t of(mlir::Value line, AllocationTracer &trace) const {
    if (!perLine())
      return fallback;
    mlir::Operation *allocation = trace(line);
    if (!allocation)
      return fallback;
#if PULSE_COUPLED
    if (mlir::isa<GetCouplingLineOp>(allocation)) {
      // The timestep it states for itself; else the grid of the controller
      // that drives it; of no known one, every controller's.
      if (int64_t own = couplingFact(allocation, "grid_cycles", 0); own > 0)
        return own;
      int64_t owner = couplingFact(allocation, "controller", -1);
      return owner >= 0 && owner < static_cast<int64_t>(controllers.size())
                 ? controllers[owner]
                 : fallback;
    }
#endif
    int64_t qudit = quditOf(allocation);
    const llvm::SmallVector<int64_t> &grids =
        mlir::isa<GetDriveLineOp>(allocation) ? drive : readout;
    if (qudit < 0 || qudit >= static_cast<int64_t>(grids.size()))
      return fallback;
    int64_t g = grids[qudit];
    return g > 0 ? g : fallback;
  }

  static int64_t roundUp(int64_t time, int64_t grid) {
    int64_t r = time % grid;
    return r == 0 ? time : time + (r > 0 ? grid - r : -r);
  }

  static int64_t roundDown(int64_t time, int64_t grid) {
    int64_t r = time % grid;
    return r == 0 ? time : time - (r > 0 ? r : grid + r);
  }

private:
  int64_t fallback = 1;
  int64_t common = 1;
  llvm::SmallVector<int64_t> drive, readout;
#if PULSE_COUPLED
  llvm::SmallVector<int64_t> controllers;
  /// Whether some coupling line states a timestep of its own.
  bool ownGrids = false;
#endif
};

PULSE_VARIANT_CLOSE
} // namespace pulse
