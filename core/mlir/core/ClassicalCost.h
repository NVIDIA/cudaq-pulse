// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace cudaq_pulse::classical_cost {

inline constexpr std::size_t numOperations = 12;
inline constexpr std::size_t add = 0;
inline constexpr std::size_t branch = 4;
inline constexpr std::size_t loop = numOperations;

// Frontends supply the longest-path counts and both stored sizes after
// analyzing their source. Payload sizes exclude the request and answer headers.
struct Input {
  std::span<const uint64_t, numOperations> counts;
  std::span<const uint64_t, numOperations + 1> cycles;
  uint64_t iterations;
  uint64_t size;
  uint64_t unrolledSize;
  uint64_t locals;
  uint64_t argumentBytes;
  uint64_t resultBytes;
  bool hasLoops;
  bool supportsLoops;
};

using Wide = unsigned __int128;

constexpr uint64_t low(Wide value) noexcept {
  return static_cast<uint64_t>(value);
}
constexpr uint64_t high(Wide value) noexcept { return low(value >> 64); }

struct Metrics {
  uint64_t operations;
  Wide stateBytes;
  Wide cycles;
  bool unrolled;
};

enum class Status { Ok, InconsistentLoopCounts, CycleOverflow };

constexpr Status evaluate(const Input &input, Metrics &out) noexcept {
  const auto iterations = input.iterations;
  if (input.counts[add] < iterations || input.counts[branch] < iterations)
    return Status::InconsistentLoopCounts;

  // Each iteration includes one counted add and branch. Charge the
  // processor's distinct loop cost for those two operations if it rolls loops.
  Wide cycles = input.supportsLoops ? Wide{iterations} * input.cycles[loop] : 0;
  for (std::size_t index = 0; index < numOperations; ++index) {
    const auto overhead = index == add || index == branch ? iterations : 0;
    const auto cost =
        Wide{input.counts[index] - overhead} * input.cycles[index];
    if (cost > ~Wide{0} - cycles)
      return Status::CycleOverflow;
    cycles += cost;
  }
  const bool unrolled = input.hasLoops && !input.supportsLoops;
  out = {unrolled ? input.unrolledSize : input.size,
         Wide{input.argumentBytes} + input.resultBytes + Wide{8} * input.locals,
         cycles, unrolled};
  return Status::Ok;
}

} // namespace cudaq_pulse::classical_cost
