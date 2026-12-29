// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CONTROLLERUNROLL_H
#define CUDAQ_PULSE_CORE_CONTROLLERUNROLL_H

#include "ControllerExportValue.h"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <vector>

namespace cudaq_pulse::controller_export {

struct UnrollEvent {
  const Value *source;
  // Index immediately after this event and its loop descendants.
  std::size_t subtreeEnd;
  // Occurrences contributed by the subtree, including its own loop trips.
  // An empty optional represents a count above the requested limit. A
  // zero-trip ancestor may keep such a subtree out of the expansion.
  std::optional<std::size_t> occurrences;
};

struct UnrollPlan {
  bool passthrough = false;
  std::size_t occurrences = 0;
  // The index of each event is its /2 reference number in preorder.
  std::vector<UnrollEvent> events;
};

class UnrollEventLimit : public std::length_error {
public:
  using std::length_error::length_error;
};

class UnrollUnsupported : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/// Prepare a canonical controller document for standalone unrolling.
/// The plan borrows the input, which must outlive it. A /1 input is marked
/// as passthrough. A /2 input is checked before any flat occurrences are
/// materialized. Throw UnrollEventLimit if its expansion exceeds maxEvents.
UnrollPlan planUnroll(const Value &document, std::size_t maxEvents);

/// Flatten a standalone program with fixed-period loops on drive and readout
/// lines, including shared lines. Event IDs refer to concrete occurrences.
/// Unsupported export features report UnrollUnsupported.
Value unrollController(const Value &document, std::size_t maxEvents);

} // namespace cudaq_pulse::controller_export

#endif // CUDAQ_PULSE_CORE_CONTROLLERUNROLL_H
