// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_RUNTIMELIBRARIES_H
#define CUDAQ_PULSE_CORE_RUNTIMELIBRARIES_H

#include <string>
#include <vector>

namespace cudaq_pulse {

/// Keep JIT dependencies private to the caller's process scope.
class RuntimeLibraries {
public:
  explicit RuntimeLibraries(const std::vector<std::string> &paths);
  ~RuntimeLibraries();
  RuntimeLibraries(const RuntimeLibraries &) = delete;
  RuntimeLibraries &operator=(const RuntimeLibraries &) = delete;

  void *lookup(const std::string &name) const;
  /// Resolve a symbol in the final library's loader scope.
  void *lookupLast(const char *name) const noexcept;

private:
  void close();
  std::vector<void *> handles_;
};

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_RUNTIMELIBRARIES_H
