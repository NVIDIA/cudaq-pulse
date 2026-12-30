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

typedef struct {
  size_t size;
  const char *bytecode;
  size_t bytecode_size;
  int64_t qudit;
  /* The traced source site. -1 means the end of the entry function. */
  int64_t site;
  /* Zero-based occurrence of that site in the prepared source. */
  size_t occurrence;
  uint32_t after;
  /* A marker n is exported by the site table as site -n-1. */
  uint32_t marker;
  int64_t wait_before_cycles;
  int64_t wait_after_cycles;
} cqp_idle_source_drive;

/* Caller owns each acquired handle. Calls on one handle are serialized.
 * Release and free require all prior uses of that handle to have finished. */
CQP_API cqp_status cqp_context_acquire(cqp_context *out);
/* Create one independent compiler context per parallel worker. Passes
 * execute on the calling thread. Release with cqp_context_release. */
CQP_API cqp_status cqp_context_acquire_private(cqp_context *out);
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
/* Consume an exclusively owned handle in *module and schedule it. On success,
 * ownership returns through *module. On failure, *module is NULL and the old
 * handle is freed. A separate placed output can retain a loaded call snapshot.
 */
CQP_API cqp_status cqp_module_schedule_owned(
    cqp_module *module, const cqp_schedule_options *options,
    cqp_module *placed);

typedef enum {
  CQP_RESULT_WAIT_DRIVE = 0,
  CQP_RESULT_WAIT_READOUT = 1,
  CQP_RESULT_WAIT_OTHER = 2
} cqp_result_wait_line_kind;

typedef struct {
  size_t size;
  int64_t readout_operation;
  /* One cqp_result_wait_line_kind, validated even for foreign callers. */
  uint32_t line_kind;
  int64_t qudit;
  int64_t cycles;
} cqp_result_wait;

/* Clone an unscheduled module, assign transport operation IDs and replace
 * its per-line result waits. A wait's cycles are relative to readout end,
 * in program cycles. The qudit is -1 for other lines without a carrier.
 * Set size to sizeof(cqp_result_wait) on each wait. Pass zero waits to assign
 * IDs for the first scheduled export. The caller owns the returned
 * unscheduled module. */
CQP_API cqp_status cqp_module_with_result_waits(cqp_module module,
                                                const cqp_result_wait *waits,
                                                size_t wait_count,
                                                cqp_module *out);

/* Apply named replacements to a placed snapshot with unchanged timing.
 * Success with *out == NULL means the replacement needs rescheduling.
 * Both input modules must belong to the same loader context. */
CQP_API cqp_status cqp_module_swap_placed(cqp_module placed,
                                          cqp_module replacement,
                                          const char *const *names,
                                          size_t count, cqp_module *out);

CQP_API cqp_status cqp_module_check_program_limits(cqp_module module,
                                                   int64_t readout_latency);
/* Apply attached line delays to a timed loaded entry and place its tone-state
 * changes again. An entry already placed is left as is. On failure the
 * module is unchanged. Readout latency is in program cycles. */
CQP_API cqp_status cqp_module_apply_loaded_line_delays(cqp_module module,
                                                       int64_t readout_latency);
/* Clone a fixed schedule and place the recorded fills at their absolute
 * times. Reading fills require the base to hold their synchronized lines.
 * A reading fill can submit classical requests without taking the answers.
 * In a single fixed-period drive loop, a same-round window in the first
 * round places its ordinary drives in the retained body for every round.
 * Set size to sizeof(cqp_idle_fill) on each fill. The caller owns the result.
 */
CQP_API cqp_status cqp_module_insert_idle_fills(cqp_module module,
                                                const cqp_idle_fill *fills,
                                                size_t fill_count,
                                                cqp_module *out);
/* Copy a prepared program and insert fixed drives and waits on one ordinary
 * drive line per fill, with their padding.
 * Apply the program's scheduling policy to the returned module separately.
 * Set size to sizeof(cqp_idle_source_drive) on each drive. All input buffers
 * are borrowed for this call. Release *out with cqp_module_free on success. */
CQP_API cqp_status cqp_module_splice_idle_drives(
    cqp_module module, const cqp_idle_source_drive *drives, size_t count,
    cqp_module *out);

CQP_API cqp_status cqp_module_serialize(cqp_module module, cqp_buffer *out);
CQP_API cqp_status cqp_module_bind(cqp_module module, const double *values,
                                   size_t count, cqp_module *out);
/* Bind a copy of the entry with scalar values and sampled waveforms (ABI 1.1).
 * Both arrays follow entry argument order. Use an empty waveform span for a
 * scalar argument and a nonempty span of finite samples for a waveform.
 * A waveform's corresponding scalar is ignored. Inputs are borrowed for
 * this call. Release *out with cqp_module_free on success. */
CQP_API cqp_status cqp_module_bind_waveforms(cqp_module module,
                                             cqp_span_f64 values,
                                             const cqp_span_f64 *waveforms,
                                             size_t waveform_count,
                                             cqp_module *out);
/* Bind, fold and schedule a copy of a packed kernel entry whose qudits are
 * already placed. Values and options are borrowed. Release *out with
 * cqp_module_free on success. */
CQP_API cqp_status cqp_module_bind_and_schedule(
    cqp_module module, cqp_span_f64 values, const cqp_schedule_options *options,
    cqp_module *out);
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

/* Place runtime qudits on an exclusively owned module. On success, *module
 * retains ownership. On failure the module is freed and *module is NULL.
 * Placement spans are borrowed for the duration of the call. */
CQP_API cqp_status cqp_module_place_qudits_owned(
    cqp_module *module, const cqp_qudit_placement *placement);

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
  size_t size;
  int64_t tone;
  double phase_rad;
} cqp_window_phase;

/* Cut a scheduled module to [start_cycles, end_cycles) and move its origin
 * to cycle zero. Each gap phase is applied to the named tone. Set size to
 * sizeof(cqp_window_phase) on each phase. A NaN restart_ns preserves
 * oscillators between programs. Otherwise their phase restarts after this
 * much time from the shot's beginning. Release the independently owned
 * result with cqp_module_free. */
CQP_API cqp_status cqp_module_program_window(
    cqp_module module, int64_t start_cycles, int64_t end_cycles,
    const cqp_window_phase *gap_phases, size_t gap_phase_count,
    double restart_ns, cqp_module *out);

typedef struct {
  size_t size;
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

/* Make validated calibration MLIR from a generic kernel module. Set size to
 * sizeof(record) for the options, schedule and each length default. The
 * source stays borrowed for the call. Free the returned text with
 * cqp_buffer_free. */
CQP_API cqp_status cqp_definition_from_kernel(
    cqp_module module, const cqp_kernel_definition_options *options,
    cqp_buffer *out);

CQP_API void cqp_module_free(cqp_module module);
CQP_API void cqp_buffer_free(cqp_buffer buffer);

#ifdef __cplusplus
}
#endif

#endif /* CUDAQ_PULSE_C_MODULE_H */
