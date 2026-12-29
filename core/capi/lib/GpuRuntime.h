// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_GPU_RUNTIME_INTERNAL_H
#define CUDAQ_PULSE_C_GPU_RUNTIME_INTERNAL_H

#include "RuntimeLibraries.h"
#include "cudm_runtime.h"

#include <sys/types.h>

struct cqp_gpu_runtime_s {
  explicit cqp_gpu_runtime_s(std::vector<std::string> paths);

  bool inOwnerProcess() const noexcept;
  void checkProcess() const;
  std::string errorMessage() const;

  const std::vector<std::string> paths;
  const cudaq_pulse::RuntimeLibraries libraries;
  const pid_t owner;
  decltype(&cudm_runtime_version) version;
  decltype(&cudm_set_initial_state) setInitial;
  decltype(&cudm_last_result_size) resultSize;
  decltype(&cudm_last_result_copy) copyResult;
  decltype(&cudm_last_error_message) lastError;
};

#endif // CUDAQ_PULSE_C_GPU_RUNTIME_INTERNAL_H
