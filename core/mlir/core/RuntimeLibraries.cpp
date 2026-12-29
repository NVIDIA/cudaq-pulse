// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "RuntimeLibraries.h"

#include <dlfcn.h>
#include <stdexcept>

namespace cudaq_pulse {

RuntimeLibraries::RuntimeLibraries(const std::vector<std::string> &paths) {
  handles_.reserve(paths.size());
  for (const auto &path : paths) {
    void *handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
      const char *error = dlerror();
      const std::string reason = error ? error : "unknown error";
      close();
      throw std::runtime_error("JIT could not load " + path + ": " + reason);
    }
    handles_.push_back(handle);
  }
}

RuntimeLibraries::~RuntimeLibraries() { close(); }

void *RuntimeLibraries::lookup(const std::string &name) const {
  for (void *handle : handles_)
    if (void *symbol = dlsym(handle, name.c_str()))
      return symbol;
  return nullptr;
}

void *RuntimeLibraries::lookupLast(const char *name) const noexcept {
  return handles_.empty() ? nullptr : dlsym(handles_.back(), name);
}

void RuntimeLibraries::close() {
  for (auto it = handles_.rbegin(); it != handles_.rend(); ++it)
    dlclose(*it);
  handles_.clear();
}

} // namespace cudaq_pulse
