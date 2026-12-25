// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_TARGET_H
#define CUDAQ_PULSE_C_TARGET_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CQP_CONTROL_SYSTEM_INPUT_VERSION 1U
#define CQP_CONTROL_LINE_DRIVE 0
#define CQP_CONTROL_LINE_READOUT 1
#define CQP_CONTROL_PEER_LATENCY_STATED 1U
#define CQP_CONTROL_PERSISTENT_FRAMES 2U
#define CQP_CONTROL_BLOCKS_ON_CALLS 4U
#define CQP_CONTROL_PER_CONTROLLER_LINK 1U

typedef struct {
  const char *data;
  size_t size;
} cqp_control_text;

typedef struct {
  uint8_t kind;
  int64_t qudit;
  int64_t owner;
  int64_t delay_cycles;
  double fine_delay_ns;
} cqp_control_line_input;

typedef struct {
  int64_t controller;
  int64_t latency_cycles;
} cqp_control_peer_input;

typedef struct {
  int64_t grid_cycles;
  int64_t clock_ratio_numerator;
  int64_t clock_ratio_denominator;
  int64_t feedback_latency_cycles;
  int64_t peer_latency_cycles;
  const cqp_control_peer_input *peers;
  size_t peer_count;
  int64_t start_uncertainty_cycles;
  uint32_t flags;
} cqp_control_controller_input;

typedef struct {
  int64_t controller;
  double duration_ns;
  cqp_control_text name;
} cqp_control_program_limit_input;

typedef struct {
  int64_t id;
  double fixed_ns;
  double bytes_per_ns;
  double feedback_ns;
  double start_uncertainty_ns;
  int64_t slots;
  int64_t slot_bytes;
  uint32_t flags;
  cqp_control_text name;
} cqp_control_link_input;

typedef struct {
  size_t size;
  uint32_t version;
  double clock_ghz;
  /* -1 for no kernel budget. */
  int64_t max_duration_cycles;
  const cqp_control_line_input *lines;
  size_t line_count;
  /* In controller index order. Include default rows to state their indices. */
  const cqp_control_controller_input *controllers;
  size_t controller_count;
  const cqp_control_program_limit_input *program_limits;
  size_t program_limit_count;
  const int64_t *used_links;
  size_t used_link_count;
  const cqp_control_link_input *links;
  size_t link_count;
  /* Optional ABI 0.10 field. For an unclocked system, one nonnegative
   * alignment tolerance in each controller's own cycles, in index order.
   * An empty span disables the unclocked alignment check. */
  cqp_span_i64 unclocked_alignment_tolerances;
} cqp_control_system_input;

/* Set size and version. The input carries derived scheduler facts, with
 * clocks and delays in the units of the named field. The library derives
 * the exact MLIR program clock period from clock_ghz and commits the Pulse
 * and Classical attributes together. Unlisted used links take native
 * default costs. Input buffers are borrowed only for this call. */
CQP_API cqp_status cqp_control_system_attributes(
    cqp_module module, const cqp_control_system_input *input);

#ifdef __cplusplus
}
#endif

#endif /* CUDAQ_PULSE_C_TARGET_H */
