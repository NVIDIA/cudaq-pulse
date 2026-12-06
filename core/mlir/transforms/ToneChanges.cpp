// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The exact frequencies and the repeated transforms of
// cudaq-pulse/Analysis/ToneChanges.h.

#include "cudaq-pulse/Analysis/ToneChanges.h"

#include <cmath>
#include <limits>

namespace pulse {

ToneFrequency ToneFrequency::ofHertz(double hertz) {
  // TurnGrid::fixed counts 2^62 Hz or more as 0: such a value, and one
  // not finite, is no frequency the walks can count.
  if (!std::isfinite(hertz) || std::fabs(hertz) >= 0x1p62)
    return unknown();
  return {TurnGrid::fixed(hertz)};
}

double ToneFrequency::hertz() const {
  if (!known())
    return std::numeric_limits<double>::quiet_NaN();
  // The conversion rounds once to 53 bits; the scaling by 2^-64 is exact.
  return std::ldexp(static_cast<double>(units), -64);
}

ToneFrequency ToneFrequency::times(int64_t count) const {
  if (!known())
    return unknown();
  __int128 product = 0;
  if (__builtin_mul_overflow(units, static_cast<__int128>(count), &product))
    return unknown();
  return {product};
}

ToneChange ToneChange::power(int64_t count) const {
  if (count <= 0)
    return {};
  ToneChange result = *this;
  // A set part is the same after any number of rounds: a round sets it
  // and its shifts follow. A part that only shifts adds its shift once a
  // round.
  if (!setsFrequency)
    result.frequency = frequency.times(count);
  if (!setsPhase && phase.known())
    result.phase.value =
        phase.value * static_cast<Turns::Wide>(static_cast<__int128>(count));
  return result;
}

} // namespace pulse
