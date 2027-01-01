// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_TYPES_H
#define CUDAQ_PULSE_C_TYPES_H

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define CQP_API __attribute__((visibility("default")))
#else
#define CQP_API
#endif

#include "errors.h"

typedef struct cqp_context_s *cqp_context;
typedef struct cqp_module_s *cqp_module;

typedef struct {
  const void *data;
  size_t size;
} cqp_buffer;

typedef struct {
  const int64_t *data;
  size_t size;
} cqp_span_i64;

typedef struct {
  const double *data;
  size_t size;
} cqp_span_f64;

typedef enum {
  CQP_OK = 0,
  CQP_ERR_INVALID_VALUE,
  CQP_ERR_INVALID_TYPE,
  CQP_ERR_NOT_FOUND,
  CQP_ERR_INDEX_OUT_OF_RANGE,
  CQP_ERR_PACKED,
  CQP_ERR_COMPILATION,
  CQP_ERR_TIMING,
  CQP_ERR_CONTROLLER_LIMIT,
  CQP_ERR_UNSUPPORTED,
  CQP_ERR_EXECUTION,
  CQP_ERR_INTERNAL,
  CQP_ERR_ABI
} cqp_status;

typedef struct {
  size_t size;
  cqp_status status;
  cqp_error_code code;
  int64_t packed_word; /* -1 if there is no associated word. */
  const char *message; /* NUL-terminated UTF-8, or NULL on success. */
} cqp_error;

#endif /* CUDAQ_PULSE_C_TYPES_H */
