// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/cudaq_pulse.h"

#include "Status.h"

extern const char *const cudaqPulseBuildStamp;

uint32_t cqp_abi_version(void) {
  cudaq_pulse::capi::resetError();
  return (uint32_t{CQP_ABI_MAJOR} << 16) | uint32_t{CQP_ABI_MINOR};
}

const char *cqp_build_stamp(void) {
  cudaq_pulse::capi::resetError();
  return cudaqPulseBuildStamp;
}

const cqp_error *cqp_last_error(void) { return cudaq_pulse::capi::lastError(); }
