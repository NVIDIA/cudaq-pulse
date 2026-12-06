// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A tone's changes, and the state a pulse of the tone takes from them.
//
// A change (shift_phase, set_phase, shift_frequency, set_frequency) takes
// effect at the start of the next drive or readout of its tone. All the
// changes written between two pulses of a tone are one transform:
//
//   frequency <- (the frequency set, if one is) + the frequency shifts
//   phase     <- (the phase set, if one is)     + the phase shifts
//
// Transforms compose in closed form, in program order, and so does one
// repeated n times: the changes a loop makes to a tone are one transform
// whatever the trip count. The state at a pulse is the state at the tone's
// previous pulse, run forward between the two starts at that pulse's
// frequency, then the transform of the changes written between them.
//
// A frequency is a whole number of 2^-64 Hz. Each set or shift is rounded
// once to it (TurnGrid::fixed), so n shifts of d are one shift of n * d,
// exactly, and the frequency in hertz is made once, from the sum. A phase
// is counted in turns, as Turns.h counts it.

#pragma once

#include "cudaq-pulse/Analysis/Turns.h"

#include <cstdint>

namespace pulse {

/// A frequency in whole 2^-64 Hz, or one known only at run time.
struct ToneFrequency {
  __int128 units = 0;

  /// The frequency of a value known only at run time, which stays so
  /// whatever is added: the one count no finite frequency reaches.
  static constexpr __int128 kUnknown =
      static_cast<__int128>(static_cast<unsigned __int128>(1) << 127);
  static ToneFrequency unknown() { return {kUnknown}; }
  bool known() const { return units != kUnknown; }
  bool operator==(const ToneFrequency &other) const {
    return units == other.units;
  }

  /// `hertz` rounded once to 2^-64 Hz; not finite, or 2^62 Hz or more in
  /// size: unknown.
  static ToneFrequency ofHertz(double hertz);
  /// The frequency in hertz, rounded once; unknown: not a number.
  double hertz() const;

  /// The sum; unknown when either is, or when it leaves the range.
  ToneFrequency plus(ToneFrequency other) const {
    if (!known() || !other.known())
      return unknown();
    __int128 sum = 0;
    if (__builtin_add_overflow(units, other.units, &sum))
      return unknown();
    return {sum};
  }
  /// `count` times this; unknown when it leaves the range.
  ToneFrequency times(int64_t count) const;
};

/// What the changes written between two pulses of a tone do to it.
struct ToneChange {
  /// Whether a set_frequency (set_phase) is among the changes. When one
  /// is, `frequency` (`phase`) is the value set plus the shifts after it;
  /// when none is, it is the sum of the shifts.
  bool setsFrequency = false;
  bool setsPhase = false;
  ToneFrequency frequency;
  Turns phase;

  static ToneChange shiftPhase(const Turns &value) {
    return {false, false, {}, value};
  }
  static ToneChange setPhase(const Turns &value) {
    return {false, true, {}, value};
  }
  static ToneChange shiftFrequency(double hertz) {
    return {false, false, ToneFrequency::ofHertz(hertz), {}};
  }
  static ToneChange setFrequency(double hertz) {
    return {true, false, ToneFrequency::ofHertz(hertz), {}};
  }

  /// Whether it changes nothing.
  bool none() const {
    return !setsFrequency && !setsPhase && frequency.units == 0 && phase.zero();
  }

  /// This, then `next`.
  void then(const ToneChange &next) {
    if (next.setsFrequency) {
      setsFrequency = true;
      frequency = next.frequency;
    } else {
      frequency = frequency.plus(next.frequency);
    }
    if (next.setsPhase) {
      setsPhase = true;
      phase = next.phase;
    } else {
      phase = sum(phase, next.phase);
    }
  }

  /// This `count` times in a row (no change for a count of 0).
  ToneChange power(int64_t count) const;

  /// A tone's frequency and phase after it.
  void apply(ToneFrequency &toneFrequency, Turns &tonePhase) const {
    toneFrequency = setsFrequency ? frequency : toneFrequency.plus(frequency);
    tonePhase = setsPhase ? phase : sum(tonePhase, phase);
  }

private:
  /// Two phases, the second with no time part (a change's value).
  static Turns sum(Turns x, const Turns &value) {
    if (!x.known() || !value.known())
      return Turns::unknown();
    x.value += value.value;
    return x;
  }
};

/// A tone's frequency and phase at the start of one of its pulses.
struct ToneAtPulse {
  ToneFrequency frequency;
  Turns phase;

  /// The state of a tone that starts at `native`, phase 0.
  static ToneAtPulse reset(ToneFrequency native) { return {native, {}}; }

  /// The state `cycles` later: the phase turns at the tone's frequency,
  /// counted from `from` (the frequency its phase is counted against).
  ToneAtPulse after(int64_t cycles, ToneFrequency from,
                    const TurnGrid &grid) const {
    if (!frequency.known() || !from.known())
      return cycles == 0 ? *this : ToneAtPulse{frequency, Turns::unknown()};
    if (cycles == 0 || frequency == from)
      return *this;
    __int128 difference = 0;
    if (__builtin_sub_overflow(frequency.units, from.units, &difference))
      return {frequency, Turns::unknown()};
    return {frequency, grid.after(phase, grid.rateOf(difference), cycles)};
  }

  /// The state at a pulse `cycles` after this pulse's start, which takes
  /// `pending`, the changes written between the two.
  ToneAtPulse atPulse(int64_t cycles, const ToneChange &pending,
                      ToneFrequency from, const TurnGrid &grid) const {
    ToneAtPulse next = after(cycles, from, grid);
    pending.apply(next.frequency, next.phase);
    return next;
  }
};

} // namespace pulse
