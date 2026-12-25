// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/cudaq_pulse.h"

extern const char *const cudaqPulseBuildStamp;

namespace {
thread_local cqp_error lastError{sizeof(cqp_error), CQP_OK, CQP_CODE_NONE, -1,
                                 nullptr};
}

uint32_t cqp_abi_version(void) {
  return (uint32_t{CQP_ABI_MAJOR} << 16) | uint32_t{CQP_ABI_MINOR};
}

const char *cqp_build_stamp(void) { return cudaqPulseBuildStamp; }

const cqp_error *cqp_last_error(void) { return &lastError; }
