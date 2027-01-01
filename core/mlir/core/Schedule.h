// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_SCHEDULE_H
#define CUDAQ_PULSE_CORE_SCHEDULE_H

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace mlir {
class ModuleOp;
class PassManager;
} // namespace mlir

namespace cudaq_pulse {

/// The policy, four resource settings, and whether to check classical calls,
/// place tone changes, and fold a new numeric binding before scheduling.
/// Non-RCP policies use only the readout latency.
using SchedulePipelineOptions = std::tuple<std::string, int64_t, int64_t,
                                           int64_t, int64_t, bool, bool, bool>;

SchedulePipelineOptions schedulePipelineOptions(
    mlir::ModuleOp module, const std::string &policy, int64_t maxDrives,
    int64_t maxReadouts, int64_t readoutLatency, int64_t switchPenalty,
    bool checkCalls, std::optional<bool> hasToneChanges = std::nullopt,
    bool foldBoundValues = false);

void addSchedulePasses(mlir::PassManager &pm,
                       const SchedulePipelineOptions &options);

/// Number drive, readout and frame operations in walk order and attach the
/// requested (line kind, qudit, cycles after readout end) triples by readout
/// operation ID. Replace any previous result waits.
void annotateResultWaits(mlir::ModuleOp module,
                         const std::map<int64_t, std::vector<int64_t>> &waits,
                         bool requireAllReadouts = false);

void scheduleModuleCalls(mlir::ModuleOp module, const std::string &policy,
                         int64_t maxDrives, int64_t maxReadouts,
                         int64_t readoutLatency, int64_t switchPenalty);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_SCHEDULE_H
