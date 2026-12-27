// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_MODULE_H
#define CUDAQ_PULSE_C_MODULE_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CQP_BUILD_DEFINITION_CALLS 1U

typedef struct {
  size_t size;
  uint32_t schema_major;
  uint32_t schema_minor;
  double clock_ghz;
  int64_t qudit_count;
  const double *qubit_freqs;
  size_t qubit_freq_count;
  const double *readout_freqs;
  size_t readout_freq_count;
  const char *const *param_names;
  const char *const *param_types;
  size_t param_count;
  const char *name;
  int64_t slot_count;
  uint32_t flags;
  const int64_t *lost_lines;
  size_t lost_line_count;
} cqp_build_inputs;

typedef enum {
  CQP_IR_PULSE = 0,
  CQP_IR_QOP = 1,
  CQP_IR_CUDM = 2,
  CQP_IR_LLVM = 3
} cqp_ir_level;

typedef struct {
  size_t size;
  const char *policy;
  int64_t max_drives;
  int64_t max_readouts;
  int64_t readout_latency;
  int64_t switch_penalty;
} cqp_schedule_options;

typedef struct {
  size_t size;
  /* Bytecode of a fixed drive fill or a synchronized reading fill. */
  const char *bytecode;
  size_t bytecode_size;
  int64_t qudit;
  /* Absolute placement and end of the available window, in program cycles. */
  int64_t start_cycles;
  int64_t end_cycles;
} cqp_idle_fill;

/* Caller owns each acquired handle. Calls on one handle are serialized.
 * Release and free require all prior uses of that handle to have finished. */
CQP_API cqp_status cqp_context_acquire(cqp_context *out);
CQP_API void cqp_context_release(cqp_context context);

/* Input buffers are borrowed for the call. The module keeps its context
 * alive and can outlive the context handle. */
CQP_API cqp_status cqp_module_build_packed(cqp_context context,
                                           const int64_t *words,
                                           size_t word_count,
                                           const cqp_build_inputs *inputs,
                                           cqp_module *out);
CQP_API cqp_status cqp_module_set_attributes(cqp_module module,
                                             const char *attr_dict);
CQP_API cqp_status cqp_module_run_passes(cqp_module module,
                                         const char *const *passes,
                                         size_t count);
CQP_API cqp_status cqp_module_print(cqp_module module, cqp_ir_level level,
                                    cqp_buffer *out);
/* Copy the scheduled program with its coupling lines, tones and operations
 * removed. Retains the timing of the remaining operations. On success with
 * no coupling lines, *out is NULL. The caller owns any returned module. */
CQP_API cqp_status cqp_module_without_coupling_lines(cqp_module module,
                                                     cqp_module *out);
CQP_API cqp_status cqp_module_lower_selects(cqp_module module,
                                            const char *const *kinds,
                                            size_t count, int *kept);
CQP_API cqp_status cqp_module_schedule(cqp_module module,
                                       const cqp_schedule_options *options);
/* Schedule the loaded function and optionally retain its placed calls
 * for same-timing definition swaps. The caller owns a non-NULL snapshot. */
CQP_API cqp_status cqp_module_schedule_with_placed(
    cqp_module module, const cqp_schedule_options *options, cqp_module *placed);

/* Apply named replacements to a placed snapshot with unchanged timing.
 * Success with *out == NULL means the replacement needs rescheduling.
 * Both input modules must belong to the same loader context. */
CQP_API cqp_status cqp_module_swap_placed(cqp_module placed,
                                          cqp_module replacement,
                                          const char *const *names,
                                          size_t count, cqp_module *out);

CQP_API cqp_status cqp_module_check_program_limits(cqp_module module,
                                                   int64_t readout_latency);
/* Apply attached line delays to a timed loaded entry and place its frame
 * changes again. An entry already placed is left as is. On failure the
 * module is unchanged. Readout latency is in program cycles. */
CQP_API cqp_status cqp_module_apply_loaded_line_delays(cqp_module module,
                                                       int64_t readout_latency);
/* Clone a fixed schedule and place the recorded fills at their absolute
 * times. Reading fills require the base to hold their synchronized lines.
 * A reading fill can submit classical requests without taking the answers.
 * The caller owns the result. */
CQP_API cqp_status cqp_module_insert_idle_fills(cqp_module module,
                                                const cqp_idle_fill *fills,
                                                size_t fill_count,
                                                cqp_module *out);
CQP_API cqp_status cqp_module_serialize(cqp_module module, cqp_buffer *out);
CQP_API cqp_status cqp_module_bind(cqp_module module, const double *values,
                                   size_t count, cqp_module *out);
/* Bind and fold a copy before scheduling its now-concrete durations. */
CQP_API cqp_status cqp_module_specialize(cqp_module module, cqp_span_f64 floats,
                                         cqp_span_i64 integers,
                                         cqp_module *out);
typedef struct {
  size_t size;
  /* Physical carrier IDs indexed by the runtime qudit's slot. */
  cqp_span_i64 carriers;
  /* Frequency tables indexed by physical carrier. A missing readout entry
   * uses its drive value. The drive table also covers the static carriers. */
  cqp_span_f64 drive_frequencies_hz;
  cqp_span_f64 readout_frequencies_hz;
} cqp_qudit_placement;

/* Place a copy's runtime qudits while retaining its numeric arguments. */
CQP_API cqp_status cqp_module_place_qudits(cqp_module module,
                                           const cqp_qudit_placement *placement,
                                           cqp_module *out);

/* Bind runtime qudits and numeric arguments on a copy before scheduling.
 * The input module and all spans are borrowed for the call. */
CQP_API cqp_status cqp_module_specialize_placed(
    cqp_module module, cqp_span_f64 floats, cqp_span_i64 integers,
    const cqp_qudit_placement *placement, cqp_module *out);

/* Find the single f64 main argument used only as a real amplitude of square
 * or Gaussian pulses in a flat function. The index counts all main arguments
 * and is -1 when no such candidate exists. The use count gives the number
 * of drives and readouts using a waveform with that amplitude. */
CQP_API cqp_status cqp_module_amplitude_argument(cqp_module module,
                                                 int64_t *out_index,
                                                 size_t *out_uses);

/* Clone a verified concrete schedule and replace the unique f64 constant
 * whose value matches previous and whose real-amplitude uses reach the
 * expected count of drives and readouts. The schedule is retained. Return
 * a null handle on a successful call when substitution is inapplicable.
 * A non-null result is independently owned. Run any hardware-specific
 * amplitude checks on the returned module. */
CQP_API cqp_status cqp_module_rebind_amplitude(cqp_module module,
                                               double previous,
                                               double replacement,
                                               size_t expected_uses,
                                               cqp_module *out);

typedef struct {
  const char *name;
  int64_t cycles;
} cqp_calibration_length;

typedef struct {
  size_t size;
  const char *name;
  /* The zero-based readout numbers returned by the definition. */
  cqp_span_i64 returned_readouts;
  const cqp_calibration_length *length_defaults;
  size_t length_default_count;
  const cqp_schedule_options *schedule;
} cqp_kernel_definition_options;

/* Make validated calibration MLIR from a generic kernel module. The source
 * stays borrowed for the call. Free the returned text with cqp_buffer_free. */
CQP_API cqp_status cqp_definition_from_kernel(
    cqp_module module, const cqp_kernel_definition_options *options,
    cqp_buffer *out);

CQP_API void cqp_module_free(cqp_module module);
CQP_API void cqp_buffer_free(cqp_buffer buffer);

#ifdef __cplusplus
}
#endif

#endif /* CUDAQ_PULSE_C_MODULE_H */
