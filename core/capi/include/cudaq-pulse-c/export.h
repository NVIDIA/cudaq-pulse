// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_EXPORT_H
#define CUDAQ_PULSE_C_EXPORT_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  size_t size;
  const char *quantum_system;
  const char *schedule;
  cqp_span_i64 qudits; /* Empty uses the carriers reached by program lines. */
  cqp_span_f64 drive_frequencies_hz;
  cqp_span_f64 readout_frequencies_hz;
  cqp_span_f64 readout_depletion_ns;
  uint8_t sample; /* Zero omits the sample table. */
  double sample_rate_ghz;
  uint8_t refused_tone_capabilities;
} cqp_export_options;

#define CQP_EXPORT_REFUSE_RUNTIME_FREQUENCY 1U
#define CQP_EXPORT_REFUSE_RUNTIME_PHASE 2U

/* Write canonical controller /1 JSON, expanding every loop iteration.
 * A controller index of -1 leaves the selection implicit. Free the output
 * with cqp_buffer_free. */
CQP_API cqp_status cqp_export_controller_v1(cqp_module module,
                                            const cqp_export_options *options,
                                            int64_t controller_index,
                                            cqp_buffer *out);

typedef enum {
  CQP_EXPORT_SYMBOL_SLOT = 0,
  CQP_EXPORT_SYMBOL_FLOAT = 1,
  CQP_EXPORT_SYMBOL_VECTOR = 2
} cqp_export_symbol_kind;

typedef struct {
  const char *name;
  const char *parameter;
  cqp_export_symbol_kind kind;
  int64_t position; /* -1 when this symbol is scalar. */
  int64_t slot;     /* Only read for a carrier slot. */
  double value;     /* Only read for floating-point symbols. */
} cqp_export_symbol;

typedef struct {
  size_t size;
  cqp_module symbolic_module;
  const char *program_id;
  cqp_span_i64 slot_carriers;
  const cqp_export_symbol *symbols;
  size_t symbol_count;
} cqp_export_role;

/* Write /1 and resolve symbols against a distinct, unbound symbolic module.
 * Both modules and all role inputs are borrowed through the call. */
CQP_API cqp_status cqp_export_controller_v1_with_role(
    cqp_module module, const cqp_export_options *options,
    int64_t controller_index, const cqp_export_role *role, cqp_buffer *out);

/* Write canonical controller /2 JSON from a concrete scheduled module.
 * If line_places is provided, it receives the native int64 line places in
 * walk order. Inputs are borrowed for the call. Free both output buffers
 * with cqp_buffer_free. */
CQP_API cqp_status cqp_export_controller_v2(cqp_module module,
                                            const cqp_export_options *options,
                                            cqp_buffer *out,
                                            cqp_buffer *line_places);

/* Write /2 with the bindings of a distinct symbolic module. Both modules
 * and role inputs are borrowed for the call. The output rules are the same
 * as for cqp_export_controller_v2. */
CQP_API cqp_status cqp_export_controller_v2_with_role(
    cqp_module module, const cqp_export_options *options,
    const cqp_export_role *role, cqp_buffer *out, cqp_buffer *line_places);

typedef struct {
  const char *name;
  double value;
} cqp_waveform_parameter;

/* Write canonical cudaq-pulse.emulation/1 JSON from a concrete schedule.
 * A controller index of -1 leaves the selection implicit. Of the export
 * options, only size and readout_depletion_ns are read. Free the output
 * with cqp_buffer_free. */
CQP_API cqp_status cqp_export_emulator(cqp_module module,
                                       const cqp_export_options *options,
                                       int64_t controller_index,
                                       cqp_buffer *out);

/* Write the calls, link metadata, and dispatcher manifest of the whole
 * concrete schedule as canonical JSON. Call timing includes the assigned
 * controller when known. Exposed wait time is left null. Free the output
 * with cqp_buffer_free. */
CQP_API cqp_status cqp_module_classical_metadata(cqp_module module,
                                                 cqp_buffer *out);

typedef struct {
  const char *shape;
  const char *name;
  const cqp_waveform_parameter *parameters;
  size_t parameter_count;
  cqp_span_f64 values;
  cqp_span_f64 samples;
  cqp_span_i64 children;
} cqp_waveform_input_node;

/* Sample a postorder waveform tree. The output buffer contains first the
 * real samples then the imaginary samples as native doubles. Call
 * cqp_buffer_free to release it. */
CQP_API cqp_status cqp_sample_waveform(const cqp_waveform_input_node *nodes,
                                       size_t node_count, int64_t duration,
                                       int64_t rate_num, int64_t rate_den,
                                       cqp_buffer *out);

/* As cqp_sample_waveform, sampling at (k + at) * rate_den / rate_num
 * cycles from the start. The offset at is in [0, 1). */
CQP_API cqp_status cqp_sample_waveform_at(const cqp_waveform_input_node *nodes,
                                          size_t node_count, int64_t duration,
                                          int64_t rate_num, int64_t rate_den,
                                          double at, cqp_buffer *out);

#ifdef __cplusplus
}
#endif

#endif /* CUDAQ_PULSE_C_EXPORT_H */
