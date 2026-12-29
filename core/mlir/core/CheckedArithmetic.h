// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CHECKEDARITHMETIC_H
#define CUDAQ_PULSE_CORE_CHECKEDARITHMETIC_H

#include <optional>

namespace cudaq_pulse {

/// a + b and a * b, or nothing where they overflow. Each builtin is the
/// condition of its own if: a call's arguments run in no fixed order, so
/// one argument must not read what another writes.
template <typename T>
std::optional<T> checkedAdd(T a, T b) {
  T r{};
  if (__builtin_add_overflow(a, b, &r))
    return std::nullopt;
  return r;
}

template <typename T>
std::optional<T> checkedMul(T a, T b) {
  T r{};
  if (__builtin_mul_overflow(a, b, &r))
    return std::nullopt;
  return r;
}

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_CHECKEDARITHMETIC_H
