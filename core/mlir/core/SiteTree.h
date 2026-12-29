// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_SITE_TREE_H
#define CUDAQ_PULSE_CORE_SITE_TREE_H

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mlir {
class ModuleOp;
}

namespace cudaq_pulse {

enum class SiteLineRole : uint8_t { Drive, Readout, Coupling, Move };

struct SiteLine {
  SiteLineRole role;
  // The qudit, or -1 for an unbound qudit. A move line holds its index.
  int64_t carrier;
};

enum class SiteKind : uint8_t { Timed, Sync, Barrier, Loop, Branch, Move };

/// A scheduled operation with its source site and timing in the first
/// iteration of each enclosing loop. The loop shifts run outermost first.
struct SiteNode {
  SiteNode(SiteKind kind, std::string operation,
           std::optional<int64_t> site = std::nullopt)
      : kind(kind), operation(std::move(operation)), site(site) {}

  SiteKind kind;
  std::string operation;
  std::optional<int64_t> site;
  int64_t line = -1;
  int64_t tone = -1;
  std::optional<int64_t> start;
  std::optional<int64_t> duration;
  std::optional<double> toneAmount;
  std::vector<std::optional<int64_t>> shifts;
  bool variable = false;
  int64_t trips = 0;
  // A sync's line indices or a move or coupling pulse's carriers.
  std::vector<int64_t> operands;
  std::vector<int64_t> fromSites;
  std::vector<int64_t> toSites;
  // The body of a loop or the two arms of a branch.
  std::vector<SiteNode> body;
  std::vector<SiteNode> otherwise;
};

struct SiteTree {
  std::vector<SiteLine> lines;
  std::vector<SiteNode> root;
};

/// Read a scheduled module for idle-window and exposure analysis. Loops stay
/// rolled, and branch arms stay distinct. The caller holds the module stable.
SiteTree readSiteTree(mlir::ModuleOp module);

/// Read the scheduled sites and the known amounts of their tone changes.
SiteTree readSiteTreeWithTones(mlir::ModuleOp module);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_SITE_TREE_H
