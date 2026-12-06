// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A tone's phase, counted in turns with integers.
//
// A program runs on a grid of cycles, each lasting exactly a / b seconds.
// A tone's phase is the sum of the phase values given to it, plus one turn
// for every period of the difference between its frequency and the one its
// phase is counted from. The two parts are kept apart:
//
//   time  / (b * 2^64)  turns: frequency times time. A cycle at f against f0
//                       adds ((f - f0) * 2^64) * a, an integer when f - f0
//                       is a whole number of 2^-64 Hz.
//   value / 2^128       turns: the phase values. A value v adds
//                       round(v / 2 pi * 2^128): one rounding per value.
//
// Everything a walk then does to a phase is an addition, a subtraction or a
// multiplication by a whole number, modulo fixed numbers, so the order and
// the grouping of the steps do not matter: a loop walked round by round and
// one multiplied out reach the same pair. Radians are made once, from the
// pair, in (-pi, pi].

#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace pulse {

struct Turns {
  using Wide = unsigned __int128;
  Wide time = 0;
  Wide value = 0;

  /// A phase that is not a number: one computed from a value known only at
  /// run time, which stays so whatever is added. It is the one time part
  /// no grid reaches (a time part is below b * 2^64), with value 0.
  static constexpr Wide kUnknown = ~Wide{0};
  static Turns unknown() { return {kUnknown, 0}; }
  bool known() const { return time != kUnknown; }
  bool zero() const { return time == 0 && value == 0; }
  bool operator==(const Turns &other) const {
    return time == other.time && value == other.value;
  }

  /// `radians` as a phase value: rounded once to 2^-128 turn. A value of
  /// 2^40 rad or more is first reduced in double. Not a number: unknown.
  static Turns ofRadians(double radians) {
    if (radians == 0.0)
      return {};
    if (!std::isfinite(radians))
      return unknown();
    if (std::fabs(radians) >= 0x1p40)
      radians = std::remainder(radians, 2.0 * 3.14159265358979323846);
    bool negative = radians < 0.0;
    int exponent = 0;
    double fraction = std::frexp(std::fabs(radians), &exponent);
    auto mantissa = static_cast<uint64_t>(std::ldexp(fraction, 53));
    // 1 / (2 pi) * 2^256, most significant limb first.
    static constexpr uint64_t kInverse[4] = {
        0x28be60db9391054aULL, 0x7f09d5f47d4d3770ULL, 0x36d8a5664f10e410ULL,
        0x7f9458eaf7aef158ULL};
    // mantissa * kInverse, least significant limb first.
    uint64_t product[5];
    Wide carry = 0;
    for (int i = 0; i < 4; ++i) {
      carry += static_cast<Wide>(mantissa) * kInverse[3 - i];
      product[i] = static_cast<uint64_t>(carry);
      carry >>= 64;
    }
    product[4] = static_cast<uint64_t>(carry);
    // radians / 2 pi * 2^128 = product * 2^(exponent - 53 + 128 - 256).
    int shift = 181 - exponent;
    auto limb = [&](int i) { return i < 5 ? product[i] : uint64_t{0}; };
    auto bits = [&](int from) {
      int at = from / 64, by = from % 64;
      uint64_t low = limb(at) >> by;
      return by ? low | (limb(at + 1) << (64 - by)) : low;
    };
    Wide rounded = 0;
    if (shift <= 320) {
      rounded = (static_cast<Wide>(bits(shift + 64)) << 64) | bits(shift);
      rounded += (limb((shift - 1) / 64) >> ((shift - 1) % 64)) & 1;
    }
    return {0, negative ? Wide{0} - rounded : rounded};
  }
};

/// The arithmetic of one program's phases: its cycle lasts a / b seconds.
class TurnGrid {
public:
  using Wide = Turns::Wide;

  TurnGrid() : TurnGrid(1000000, 1) {}
  /// A grid whose cycle lasts numerator / denominator femtoseconds. A
  /// period whose denominator in seconds does not fit 64 bits is rounded
  /// once to a whole number of 2^-63 s.
  TurnGrid(int64_t numerator, int64_t denominator) {
    Wide over = static_cast<Wide>(denominator) * 1000000000000000ULL;
    Wide top = static_cast<Wide>(numerator);
    Wide x = top, y = over;
    while (y) {
      Wide r = x % y;
      x = y;
      y = r;
    }
    top /= x;
    over /= x;
    if (over >> 64 || top >> 64) {
      top = ((top << 63) + over / 2) / over;
      over = Wide{1} << 63;
    }
    a = static_cast<uint64_t>(top);
    b = static_cast<uint64_t>(over);
    modulus = static_cast<Wide>(b) << 64;
    shift = __builtin_clzll(b);
    inverse = static_cast<uint64_t>(~Wide{0} / (b << shift));
  }

  /// `radians` as a phase value (Turns::ofRadians). A program gives the
  /// same few values again and again, so the grid keeps the latest value in
  /// each of 16 places chosen by the value's bits: it never grows, and a
  /// value that shares a place with another is worked out again.
  [[gnu::always_inline]] const Turns &value(double radians) const {
    uint64_t bits = std::bit_cast<uint64_t>(radians);
    Slot &slot = slots[(bits * 0x9e3779b97f4a7c15ULL) >> 60];
    if (slot.bits != bits) {
      slot.bits = bits;
      slot.turns = Turns::ofRadians(radians);
    }
    return slot.turns;
  }

  /// `hertz` * 2^64, rounded to a whole number; a frequency of 2^62 Hz or
  /// more counts as 0.
  static __int128 fixed(double hertz) {
    if (hertz == 0.0 || !std::isfinite(hertz))
      return 0;
    int exponent = 0;
    double fraction = std::frexp(hertz, &exponent);
    auto mantissa = static_cast<__int128>(std::ldexp(fraction, 53));
    int shift = exponent - 53 + 64;
    if (shift >= 0)
      return shift > 73 ? 0 : mantissa * (__int128{1} << shift);
    if (shift < -60)
      return 0;
    return (mantissa + (__int128{1} << (-shift - 1))) >> -shift;
  }

  /// What a tone gains per cycle at `difference` 2^-64 Hz above the
  /// frequency its phase is counted from.
  Wide rateOf(__int128 difference) const {
    Wide size = difference < 0 ? static_cast<Wide>(-difference)
                               : static_cast<Wide>(difference);
    Wide rate = size % modulus;
    if (difference < 0 && rate)
      rate = modulus - rate;
    return scaled(rate, a);
  }

  /// A tone frequency counted exactly (ToneChanges.h) is `units` 2^-64 Hz,
  /// listed as `hertz`, which rounds it: the rates of a tone at `hertz`
  /// count `units`. Two exact frequencies listed as one double count the
  /// later. A frequency a tone's phase is counted from is a line's or a
  /// tone's own, given as a double: it counts as given, even where a tone
  /// changed to a nearby frequency is listed as the same double.
  void exact(double hertz, __int128 units) const {
    if (units == fixed(hertz) && exactUnits.empty())
      return;
    for (auto &[h, u] : exactUnits)
      if (h == hertz) {
        if (u == units)
          return;
        u = units;
        forget();
        return;
      }
    exactUnits.emplace_back(hertz, units);
    forget();
  }

  /// What a tone at `frequencyHz`, counted from `fromHz` (as given, see
  /// exact()), gains per cycle.
  Wide perCycle(double frequencyHz, double fromHz) const {
    if (frequencyHz == lastFrequency && fromHz == lastFrom)
      return lastRate;
    Wide rate = rateOf(unitsOf(frequencyHz) - fixed(fromHz));
    lastFrequency = frequencyHz;
    lastFrom = fromHz;
    lastRate = rate;
    return rate;
  }

  /// `x` after `cycles` more cycles at `rate` per cycle.
  [[gnu::always_inline]] Turns after(Turns x, Wide rate, int64_t cycles) const {
    if (!x.known() || rate == 0 || cycles == 0)
      return x;
    x.time = sum(x.time, scaledBy(rate, cycles));
    return x;
  }
  [[gnu::always_inline]] Turns plus(Turns x, const Turns &y) const {
    if (!x.known() || !y.known())
      return Turns::unknown();
    x.time = sum(x.time, y.time);
    x.value += y.value;
    return x;
  }
  Turns minus(Turns x, const Turns &y) const {
    if (!x.known() || !y.known())
      return Turns::unknown();
    x.time = sum(x.time, y.time ? modulus - y.time : Wide{0});
    x.value -= y.value;
    return x;
  }
  Turns times(Turns x, int64_t count) const {
    if (!x.known())
      return x;
    x.time = scaledBy(x.time, count);
    x.value *= static_cast<Wide>(static_cast<__int128>(count));
    return x;
  }

  /// A time part in 2^-128 turn: `fraction` whole ones and `rest` / b of
  /// one more, so that time * 2^64 = fraction * b + rest. Two time parts
  /// are added by adding both, with a carry from the rests: a phase read
  /// again a fixed number of cycles later needs no division.
  struct Reduced {
    Wide fraction = 0;
    uint64_t rest = 0;
  };
  [[gnu::always_inline]] Reduced reduce(Wide time) const {
    // Two steps of long division by b.
    uint64_t left = 0;
    uint64_t whole = divide(static_cast<uint64_t>(time >> 64),
                            static_cast<uint64_t>(time), left);
    uint64_t rest = divide(left, 0, left);
    return {(static_cast<Wide>(whole) << 64) | rest, left};
  }

  /// `x` in radians, in (-pi, pi], rounded once; not a number if unknown.
  double radians(const Turns &x) const {
    if (!x.known())
      return std::numeric_limits<double>::quiet_NaN();
    return radiansOf(x.time ? x.value + reduce(x.time).fraction : x.value);
  }

  /// `turns` / 2^128 of a turn in radians, in (-pi, pi], rounded once.
  [[gnu::always_inline]] static double radiansOf(Wide turns) {
    if (turns == 0)
      return 0.0;
    const Wide half = Wide{1} << 127;
    bool negative = turns > half;
    if (negative)
      turns = Wide{0} - turns;
    // The turns with their leading bit at the top, times 2 pi * 2^189
    // (three limbs): the leading 64 bits of the product, with a last bit
    // set for the bits below them, which are never all zero (pi is not a
    // fraction). The conversion to double then rounds once. Three limbs
    // decide a sum of values that lies halfway between two doubles (three
    // times 0.1) by its turns, as an exact product would.
    auto high = static_cast<uint64_t>(turns >> 64);
    auto low = static_cast<uint64_t>(turns);
    int lead = 0;
    if (high) {
      lead = __builtin_clzll(high);
      if (lead) {
        high = (high << lead) | (low >> (64 - lead));
        low <<= lead;
      }
    } else {
      lead = __builtin_clzll(low);
      high = low << lead;
      low = 0;
      lead += 64;
    }
    Wide h2 = static_cast<Wide>(high) * kTwoPi[0];
    // The three products that reach the leading bits, added in 64 bits
    // with their carries. The others add at most 4 to this sum: unless it
    // is within 4 of carrying, they change no leading bit and are not made.
    uint64_t third = static_cast<uint64_t>(h2);
    auto add =
        static_cast<uint64_t>((static_cast<Wide>(high) * kTwoPi[1]) >> 64);
    third += add;
    uint64_t carry = third < add;
    add = static_cast<uint64_t>((static_cast<Wide>(low) * kTwoPi[0]) >> 64);
    third += add;
    carry += third < add;
    if (third > ~uint64_t{0} - 4) [[unlikely]]
      carry += carryFromBelow(high, low, third);
    uint64_t leading = static_cast<uint64_t>(h2 >> 64) + carry;
    // turns * 2^lead * 2 pi * 2^189 is about leading * 2^256, and the
    // turns are counted in 2^-128: radians = (leading | 1) * 2^-(61 +
    // lead). leading is 2^62 or more, so halving it before the conversion
    // keeps the bits that decide the rounding, and a signed conversion
    // needs no branch.
    double radians =
        static_cast<double>(static_cast<int64_t>((leading >> 1) | 1)) *
        std::bit_cast<double>(static_cast<uint64_t>(1023 - 60 - lead) << 52);
    return negative ? -radians : radians;
  }

  /// The phase of a tone at `frequencyHz`, counted from `fromHz`, `cycles`
  /// cycles after it held the time part `anchor`: its time part and that
  /// in 2^-128 turn. A program reads such a phase drive after drive, often
  /// a fixed number of cycles apart: the grid keeps the latest read of
  /// four tones with the stride to it, and the next read one stride on is
  /// two additions. Any other read multiplies and divides once and is
  /// kept in turn. `anchor` is a known time part and neither frequency is
  /// NaN.
  struct Run {
    double frequency = std::numeric_limits<double>::quiet_NaN();
    double from = 0.0;
    Wide rate = 0;
    Wide anchor = 0;
    int64_t cycles = 0, step = 0;
    // `time` is kept current only in a walk that moves runs on with their
    // time part (nextStride<true>, the rolled walk, whose exactRecord alone
    // reads it): nextStride<false> leaves it stale, and a later detuned()
    // adds to the stale value, so no other walk may read it.
    Wide time = 0, stepTime = 0;
    Reduced turns, stepTurns;
  };
  [[gnu::always_inline]] const Run &detuned(double frequencyHz, double fromHz,
                                            Wide anchor, int64_t cycles) const {
    Run &run = runOf(frequencyHz);
    if (oneStrideOn(run, frequencyHz, fromHz, anchor, cycles)) [[likely]]
      advance(run);
    else
      restart(run, frequencyHz, fromHz, anchor, cycles);
    return run;
  }
  /// The run of detuned() when this read is one stride on from the latest
  /// read of its place, moved on; else null, and nothing changes. A NaN
  /// frequency is no run's: it gives null. With `Time` false the run's
  /// time part is not moved on: a walk that reads only the turns
  /// (Run::turns) of its runs saves that addition.
  template <bool Time = true>
  [[gnu::always_inline]] const Run *nextStride(double frequencyHz,
                                               double fromHz, Wide anchor,
                                               int64_t cycles) const {
    Run &run = runOf(frequencyHz);
    if (!oneStrideOn(run, frequencyHz, fromHz, anchor, cycles))
      return nullptr;
    advance<Time>(run);
    return &run;
  }

  uint64_t a = 1, b = 1;
  /// For a walk: the phase value it last shifted a tone by, as the bits of
  /// the double and in turns (0.0 and no turns at first).
  mutable uint64_t shiftBits = 0;
  mutable Wide shiftValue = 0;

private:
  /// 2 pi * 2^189 in three limbs, most significant first.
  static constexpr uint64_t kTwoPi[3] = {
      0xc90fdaa22168c234ULL, 0xc4c6628b80dc1cd1ULL, 0x29024e088a67cc74ULL};
  /// The carry into the leading bits of radiansOf's product from the
  /// products it leaves out, whose sum with `third` is that carry.
  [[gnu::noinline]] static uint64_t carryFromBelow(uint64_t high, uint64_t low,
                                                   uint64_t third) {
    auto lower = [](Wide x) {
      return static_cast<Wide>(static_cast<uint64_t>(x));
    };
    Wide h0 = static_cast<Wide>(high) * kTwoPi[2];
    Wide h1 = static_cast<Wide>(high) * kTwoPi[1];
    Wide l0 = static_cast<Wide>(low) * kTwoPi[2];
    Wide l1 = static_cast<Wide>(low) * kTwoPi[1];
    Wide l2 = static_cast<Wide>(low) * kTwoPi[0];
    Wide first = lower(h0) + lower(l1) + (l0 >> 64);
    Wide second =
        lower(h1) + lower(l2) + (h0 >> 64) + (l1 >> 64) + (first >> 64);
    uint64_t sum = third + static_cast<uint64_t>(second >> 64);
    return sum < third;
  }
  [[gnu::always_inline]] Wide sum(Wide x, Wide y) const {
    Wide s = x + y;
    return s < x || s >= modulus ? s - modulus : s;
  }
  /// x * k modulo b * 2^64, for x below it.
  [[gnu::always_inline]] Wide scaled(Wide x, uint64_t k) const {
    Wide low = static_cast<Wide>(static_cast<uint64_t>(x)) * k;
    Wide high = (x >> 64) * k + (low >> 64);
    uint64_t rest = 0;
    divide(static_cast<uint64_t>(high >> 64), static_cast<uint64_t>(high),
           rest);
    return (static_cast<Wide>(rest) << 64) | static_cast<uint64_t>(low);
  }
  /// (high * 2^64 + low) / b for high below b: the quotient, which is
  /// below 2^64, and in `rest` the remainder. b is the same for a whole
  /// walk, so its reciprocal is made once (Moeller and Granlund, "Improved
  /// division by invariant integers", 2011) and a division is two
  /// multiplications.
  [[gnu::always_inline]] uint64_t divide(uint64_t high, uint64_t low,
                                         uint64_t &rest) const {
    uint64_t d = b << shift;
    uint64_t u1 = shift ? (high << shift) | (low >> (64 - shift)) : high;
    uint64_t u0 = low << shift;
    Wide q =
        static_cast<Wide>(inverse) * u1 + ((static_cast<Wide>(u1) << 64) | u0);
    uint64_t q1 = static_cast<uint64_t>(q >> 64) + 1;
    uint64_t r = u0 - q1 * d;
    if (r > static_cast<uint64_t>(q)) {
      --q1;
      r += d;
    }
    if (r >= d) {
      ++q1;
      r -= d;
    }
    rest = r >> shift;
    return q1;
  }
  [[gnu::always_inline]] Wide scaledBy(Wide x, int64_t k) const {
    if (k >= 0)
      return scaled(x, static_cast<uint64_t>(k));
    return scaled(x ? modulus - x : Wide{0},
                  uint64_t{0} - static_cast<uint64_t>(k));
  }
  [[gnu::always_inline]] Run &runOf(double frequencyHz) const {
    return runs[(std::bit_cast<uint64_t>(frequencyHz) *
                 0x9e3779b97f4a7c15ULL) >>
                62];
  }
  [[gnu::always_inline]] static bool oneStrideOn(const Run &run,
                                                 double frequencyHz,
                                                 double fromHz, Wide anchor,
                                                 int64_t cycles) {
    return frequencyHz == run.frequency && fromHz == run.from &&
           anchor == run.anchor && cycles - run.cycles == run.step;
  }
  /// `run` one stride on.
  template <bool Time = true>
  [[gnu::always_inline]] void advance(Run &run) const {
    run.cycles += run.step;
    if constexpr (Time)
      run.time = sum(run.time, run.stepTime);
    uint64_t rest = run.turns.rest + run.stepTurns.rest;
    bool carry = rest < run.turns.rest || rest >= b;
    if (carry)
      rest -= b;
    run.turns.rest = rest;
    run.turns.fraction += run.stepTurns.fraction + carry;
  }
  /// `run` at another stride, or begun again for another tone or anchor.
  [[gnu::noinline]] void restart(Run &run, double frequencyHz, double fromHz,
                                 Wide anchor, int64_t cycles) const {
    if (frequencyHz == run.frequency && fromHz == run.from &&
        anchor == run.anchor) {
      run.step = cycles - run.cycles;
      run.stepTime = scaledBy(run.rate, run.step);
      run.stepTurns = reduce(run.stepTime);
      advance(run);
      return;
    }
    if (!(frequencyHz == run.frequency && fromHz == run.from))
      run.rate = perCycle(frequencyHz, fromHz);
    run.frequency = frequencyHz;
    run.from = fromHz;
    run.anchor = anchor;
    run.cycles = cycles;
    run.time = sum(anchor, scaledBy(run.rate, cycles));
    run.turns = reduce(run.time);
    run.step = 0;
    run.stepTime = 0;
    run.stepTurns = {};
  }

  Wide modulus = 0;
  // b << shift has its top bit set; inverse is 2^128 / (b << shift) - 2^64,
  // rounded down.
  int shift = 0;
  uint64_t inverse = 0;
  // The bits of 0.0 and its turns: every place starts as that value.
  struct Slot {
    uint64_t bits = 0;
    Turns turns;
  };
  /// The exact frequencies (exact()), and `hertz`'s.
  mutable std::vector<std::pair<double, __int128>> exactUnits;
  __int128 unitsOf(double hertz) const {
    if (!exactUnits.empty()) [[unlikely]]
      for (const auto &[h, u] : exactUnits)
        if (h == hertz)
          return u;
    return fixed(hertz);
  }
  /// Drops the rates worked out before an exact frequency was listed.
  void forget() const {
    lastFrequency = std::numeric_limits<double>::quiet_NaN();
    for (Run &run : runs)
      run.frequency = std::numeric_limits<double>::quiet_NaN();
  }
  mutable Slot slots[16];
  mutable double lastFrequency = 0.0, lastFrom = 0.0;
  mutable Wide lastRate = 0;
  mutable Run runs[4];
};

} // namespace pulse
