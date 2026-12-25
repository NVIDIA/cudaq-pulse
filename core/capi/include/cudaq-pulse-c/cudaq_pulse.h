// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_CUDAQ_PULSE_H
#define CUDAQ_PULSE_C_CUDAQ_PULSE_H

#include "types.h"

#define CQP_ABI_MAJOR 0
#define CQP_ABI_MINOR 21

#ifdef __cplusplus
extern "C" {
#endif

/* The upper 16 bits hold the ABI major, and the lower 16 bits the minor. */
CQP_API uint32_t cqp_abi_version(void);

/* The library owns this NUL-terminated build stamp. */
CQP_API const char *cqp_build_stamp(void);

/*
 * Returns the calling thread's error record, with CQP_OK before any failure.
 * The record and its message are valid until the next C API operation on
 * that thread. Repeated calls to cqp_last_error itself preserve the record.
 */
CQP_API const cqp_error *cqp_last_error(void);

#ifdef __cplusplus
}
#endif

#include "classical.h"
#include "export.h"
#include "gpu.h"
#include "limits.h"
#include "load.h"
#include "module.h"
#include "schema.h"
#include "simulate.h"
#include "target.h"
#include "walk.h"

#include "capabilities.h"

#endif /* CUDAQ_PULSE_C_CUDAQ_PULSE_H */
