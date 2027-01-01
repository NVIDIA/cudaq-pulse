// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_CAPABILITIES_H
#define CUDAQ_PULSE_C_CAPABILITIES_H

#include "target.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  int64_t controller;
  cqp_control_text name;
} cqp_control_outcome_forwarding_refusal_input;

typedef struct {
  size_t size;
  /* One row per controller that cannot forward readout outcomes. An empty
   * list clears this restriction. Names are optional diagnostic labels. */
  const cqp_control_outcome_forwarding_refusal_input
      *outcome_forwarding_refusals;
  size_t outcome_forwarding_refusal_count;
} cqp_control_capabilities_input;

/* Apply the control system and capability restrictions together. All input
 * buffers are borrowed only for this call. */
CQP_API cqp_status cqp_control_system_attributes_with_capabilities(
    cqp_module module, const cqp_control_system_input *control,
    const cqp_control_capabilities_input *capabilities);

#ifdef __cplusplus
}
#endif

#endif /* CUDAQ_PULSE_C_CAPABILITIES_H */
