// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_PACKED_H
#define CUDAQ_PULSE_CORE_PACKED_H

#include "llvm/ADT/StringRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace mlir {
class OpBuilder;
}

namespace cudaq_pulse {

inline constexpr llvm::StringLiteral kStatedPeriodAttr = "pulse.period_cycles";

/// Inputs borrowed for one packed build. The decoded module keeps no spans.
struct PackedInputs {
  double clockGHz;
  int64_t quditCount;
  std::span<const double> qubitFrequencies;
  std::span<const std::string> paramNames;
  std::span<const std::string> paramTypes;
  llvm::StringRef name;
  int64_t slotCount;
  std::optional<std::span<const double>> readoutFrequencies;
  std::span<const int64_t> lostLines;
  bool definitionCalls;
  bool trackClassicalTimingOrigins = false;
};

/// A requested context upgrade. Retry the original stream in the selected
/// context to preserve the order in which the records are checked.
enum class PackedRetry { None, Coupling, Simulation };

struct DecodedModule {
  mlir::OwningOpRef<mlir::ModuleOp> module;
  PackedRetry retry = PackedRetry::None;
  bool runTime = false;
  bool loops = false;
  bool kernelCalls = false;
  /// Of a module with waits whose length floats set.
  int64_t cycles = 0, most = 0, controller = 0;
  std::vector<int64_t> repeats, excess;
};

DecodedModule decodePacked(mlir::OpBuilder &builder,
                           std::span<const int64_t> words,
                           const PackedInputs &inputs);
DecodedModule decodePackedCoupled(mlir::OpBuilder &builder,
                                  std::span<const int64_t> words,
                                  const PackedInputs &inputs);
bool packedHasExpectation(std::span<const int64_t> words);
bool yieldsValue(mlir::Type type);

/// Mark changes to tones followed by coupling lines, or throw KernelRefused
/// if a change cannot be followed. Also used when a loaded module binds
/// its coupling lines.
void followCouplingTones(mlir::ModuleOp module);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_PACKED_H
