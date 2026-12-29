// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_ABI_SIZE_H
#define CUDAQ_PULSE_C_ABI_SIZE_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace cudaq_pulse::capi {

// Size of a released prefix, including the existing struct's tail padding.
// Later fields must preserve the alignment and start after that padding.
template <typename T>
constexpr std::size_t prefixSize(std::size_t end) noexcept {
  return (end + alignof(T) - 1) / alignof(T) * alignof(T);
}

// The caller's capacity has already been checked against the released prefix.
template <std::size_t Minimum, typename T>
void storeSizedOutput(T *out, const T &value, std::size_t capacity) noexcept {
  static_assert(std::is_trivially_copyable_v<T>);
  static_assert(Minimum <= sizeof(T));
  if constexpr (Minimum == sizeof(T))
    *out = value;
  else
    std::memcpy(out, &value, std::min(capacity, sizeof(T)));
}

template <typename T>
std::span<const T> inputSpan(const T *data, std::size_t count,
                             const char *name) {
  if (!count)
    return {};
  if (!data)
    throw std::invalid_argument(std::string(name) + " must be provided");
  auto maxCount = std::numeric_limits<std::ptrdiff_t>::max() / sizeof(T);
  if (count > maxCount || reinterpret_cast<std::uintptr_t>(data) % alignof(T))
    throw std::invalid_argument(std::string(name) +
                                " must be an aligned input span of valid size");
  return {data, count};
}

} // namespace cudaq_pulse::capi

#define CQP_ABI_SIZE_THROUGH(Type, Field)                                      \
  (::cudaq_pulse::capi::prefixSize<Type>(offsetof(Type, Field) +               \
                                         sizeof(Type::Field)))

#endif // CUDAQ_PULSE_C_ABI_SIZE_H
