// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_ERRORS_H
#define CUDAQ_PULSE_CORE_ERRORS_H

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace cudaq_pulse {

enum class PassFailure;

// Internal MLIR location carrying a packed record's 64-bit word offset.
inline constexpr char kPackedTimingOrigin[] = "pulse.packed_timing";

enum class PackedFailure {
  WrongArgument,
  InvalidWaveform,
  Calibration,
  LimitExceeded
};

/// A literal in a packed program that its op cannot take. The frontend maps
/// the record's word offset back to the kernel line that wrote it.
struct PackedValueError : std::invalid_argument {
  PackedValueError(const std::string &what, size_t word,
                   PackedFailure failure = PackedFailure::WrongArgument)
      : std::invalid_argument(what), word(word), failure(failure) {}
  size_t word;
  PackedFailure failure;
};

/// A coded pass failure or a failure with an authored packed source record.
struct PassError : std::runtime_error {
  PassError(const std::string &what, PassFailure failure, int64_t word)
      : std::runtime_error(what), failure(failure), word(word) {}
  PassFailure failure;
  int64_t word;
};

/// What the exports cannot say yet.
struct NotSupportedYet : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// A program the walk along a measurement path cannot follow.
struct WalkError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// A value the simulation call gave that the program cannot run with.
struct InvalidValue : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// A program that takes expectations, met by a walk that does not take them.
struct ExpectationsHeld : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// A program the compiler refuses as written.
struct Refused : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// The scheduled program exceeds a stated timing limit.
struct ProgramLimitError : Refused {
  using Refused::Refused;
};

/// A scheduled operation exceeds a controller's hardware limits.
struct ControllerLimitError : Refused {
  using Refused::Refused;
};

/// Controllers with separate clocks cannot meet the requested alignment.
struct ControlSystemAlignmentError : ControllerLimitError {
  using ControllerLimitError::ControllerLimitError;
};

/// What a program asks that is not available yet.
struct Unsupported : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// What a kernel asks that the compiler refuses.
struct KernelRefused : std::runtime_error {
  using std::runtime_error::runtime_error;
};

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_ERRORS_H
