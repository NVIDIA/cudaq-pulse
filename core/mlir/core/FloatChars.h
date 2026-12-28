// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_FLOAT_CHARS_H
#define CUDAQ_PULSE_CORE_FLOAT_CHARS_H

#include <charconv>

// libc++'s floating-point to_chars needs macOS 13.3 at runtime. Wheels also
// target earlier versions, using libc's explicit C locale on those builds.
#if defined(__APPLE__) && __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ < 130300
#define CUDAQ_PULSE_LEGACY_MACOS_FLOAT_CHARS
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <xlocale.h>
#endif

namespace cudaq_pulse {
#ifdef CUDAQ_PULSE_LEGACY_MACOS_FLOAT_CHARS
namespace float_chars_detail {

struct DecimalLocale {
  locale_t locale = newlocale(LC_NUMERIC_MASK, "C", nullptr);
  ~DecimalLocale() {
    if (locale)
      freelocale(locale);
  }
};

inline locale_t decimalLocale() {
  static const DecimalLocale locale;
  return locale.locale;
}

struct NearestRounding {
  std::fenv_t environment;
  bool held = std::feholdexcept(&environment) == 0;
  NearestRounding() { std::fesetround(FE_TONEAREST); }
  ~NearestRounding() {
    if (held)
      std::fesetenv(&environment);
  }
};

inline std::to_chars_result copyDecimal(char *first, char *last,
                                        const char *buffer, int length) {
  if (length < 0 || length > last - first)
    return {last, std::errc::value_too_large};
  std::memcpy(first, buffer, static_cast<size_t>(length));
  return {first + length, {}};
}

inline std::to_chars_result fixedPrecision(char *first, char *last,
                                           double value,
                                           std::chars_format format,
                                           int precision) {
  locale_t locale = decimalLocale();
  if (!locale)
    return {last, std::errc::not_enough_memory};
  const NearestRounding rounding;
  char buffer[64];
  const char *pattern = format == std::chars_format::fixed ? "%.*f" : "%.*g";
  const int length =
      snprintf_l(buffer, sizeof(buffer), locale, pattern, precision, value);
  if (length >= static_cast<int>(sizeof(buffer)))
    return {last, std::errc::value_too_large};
  return copyDecimal(first, last, buffer, length);
}

inline std::to_chars_result shortestScientific(char *first, char *last,
                                               double value) {
  locale_t locale = decimalLocale();
  if (!locale)
    return {last, std::errc::not_enough_memory};
  const NearestRounding rounding;
  int exponent;
  const bool uneven = std::frexp(value, &exponent) == 0.5 &&
                      value > std::numeric_limits<double>::min();
  char buffer[32];
  for (int places = 0; places < std::numeric_limits<double>::max_digits10;
       ++places) {
    int length =
        snprintf_l(buffer, sizeof(buffer), locale, "%.*e", places, value);
    if (length < 0)
      return {last, std::errc::invalid_argument};
    const double nearest = strtod_l(buffer, nullptr, locale);
    if (nearest == value)
      return copyDecimal(first, last, buffer, length);
    // At powers of two with unequal neighbor spacing, the nearest decimal
    // may miss on the narrower side while the next higher one round-trips.
    if (uneven && nearest < value) {
      std::fesetround(FE_UPWARD);
      length =
          snprintf_l(buffer, sizeof(buffer), locale, "%.*e", places, value);
      std::fesetround(FE_TONEAREST);
      if (length > 0 && strtod_l(buffer, nullptr, locale) == value)
        return copyDecimal(first, last, buffer, length);
    }
  }
  return {last, std::errc::invalid_argument};
}

} // namespace float_chars_detail
#endif

/// Write a double in fixed or general format at the specified precision.
inline std::to_chars_result decimalChars(char *first, char *last, double value,
                                         std::chars_format format,
                                         int precision) {
#ifdef CUDAQ_PULSE_LEGACY_MACOS_FLOAT_CHARS
  return float_chars_detail::fixedPrecision(first, last, value, format,
                                            precision);
#else
  return std::to_chars(first, last, value, format, precision);
#endif
}

/// Write the shortest scientific decimal for a positive finite double.
inline std::to_chars_result scientificChars(char *first, char *last,
                                            double value) {
#ifdef CUDAQ_PULSE_LEGACY_MACOS_FLOAT_CHARS
  return float_chars_detail::shortestScientific(first, last, value);
#else
  return std::to_chars(first, last, value, std::chars_format::scientific);
#endif
}

#undef CUDAQ_PULSE_LEGACY_MACOS_FLOAT_CHARS
} // namespace cudaq_pulse

#endif
