// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CONTROLLEREXPORTVALUE_H
#define CUDAQ_PULSE_CORE_CONTROLLEREXPORTVALUE_H

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace cudaq_pulse::controller_export {

/// Format /2 distinguishes integral, floating-point and Boolean values.
/// Object order is also retained for the waveform content IDs.
struct Value {
  using Array = std::vector<Value>;
  using Object = std::vector<std::pair<std::string, Value>>;
  using Data = std::variant<std::monostate, bool, int64_t, double, std::string,
                            Array, Object>;

  Value() = default;
  explicit Value(bool value) : data(value) {}
  explicit Value(int64_t value) : data(value) {}
  explicit Value(double value) : data(value) {}
  Value(std::string value) : data(std::move(value)) {}
  Value(const char *value) : data(std::string(value)) {}
  Value(Array value) : data(std::move(value)) {}
  Value(Object value) : data(std::move(value)) {}

  const Value *find(std::string_view key) const;
  Value *find(std::string_view key);
  void set(std::string key, Value value);

  Data data;
};

/// JSON with sorted keys, ASCII escapes, no whitespace and Python's shortest
/// round-trip spelling of floats.
std::string canonicalJson(const Value &value);

/// Python's representation of an export value, retaining object insertion
/// order and numeric types. Format /2 incorporates this into waveform IDs.
std::string pythonRepr(const Value &value);

std::string pythonFloat(double value);
std::string contentDigest(std::string_view value);

} // namespace cudaq_pulse::controller_export

#endif // CUDAQ_PULSE_CORE_CONTROLLEREXPORTVALUE_H
