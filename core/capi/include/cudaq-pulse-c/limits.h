// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_LIMITS_H
#define CUDAQ_PULSE_C_LIMITS_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CQP_LIMIT_SHARED_MEMORY 1U
#define CQP_LIMIT_NO_SCALING 2U
#define CQP_LIMIT_SYNTHESIZES_HOLD 4U
#define CQP_LIMIT_NO_ANSWER_TIMEOUTS 8U
#define CQP_LIMIT_RESOLVE 16U
#define CQP_LIMIT_MEMORY_ONLY 32U
#define CQP_LIMIT_MAX_AMPLITUDE 64U

typedef struct {
  size_t size;
  int64_t qudit;
  /* Zero for a drive line, one for a readout line. */
  uint8_t readout;
} cqp_pulse_memory_line;

typedef struct {
  size_t size;
  int64_t qudit;
  int64_t value;
} cqp_qudit_limit;

typedef struct {
  size_t size;
  /* 1 for unconstrained issue and gap; both in program cycles. */
  int64_t issue_cycles;
  int64_t gap_cycles;
  /* Positive waveform-memory ratio and granule. */
  int64_t samples_num;
  int64_t samples_den;
  int64_t granule;
  /* -1 disables these limits. */
  int64_t waveform_samples;
  int64_t max_frequencies_per_line;
  int64_t max_events;
  int64_t detector_recovery_cycles;
  int64_t feedback_latency_cycles;
  uint32_t flags;
  const cqp_qudit_limit *detectors;
  size_t detector_count;
  const cqp_qudit_limit *detector_late;
  size_t detector_late_count;
  const char *const *synthesized;
  size_t synthesized_count;
  const char *const *timeout_functions;
  size_t timeout_function_count;
  /* CQP_LIMIT_MEMORY_ONLY checks waveform and oscillator limits on these
   * lines. Zero lines selects the whole program. All other limit fields
   * are ignored in that mode. */
  const cqp_pulse_memory_line *memory_lines;
  size_t memory_line_count;
  /* Positive finite envelope limit when CQP_LIMIT_MAX_AMPLITUDE is set. In
   * memory-only mode, memory_lines also selects the lines to check. */
  double max_amplitude;
} cqp_controller_limits;

typedef struct {
  size_t size;
  size_t violation_count;
  size_t unresolved_count;
  int needs_summary;
  /* NUL-terminated UTF-8 messages, violations followed by unresolved.
   * Release the buffer with cqp_buffer_free. */
  cqp_buffer messages;
} cqp_controller_limit_result;

/* Set size to sizeof(record) for the request, result, and each supplied
 * detector or memory line row. Points on the schedule that exceed the limits
 * are returned as data. A mixed-period loop may require a summary pass,
 * reported by needs_summary. */
CQP_API cqp_status cqp_module_controller_check(
    cqp_module module, const cqp_controller_limits *limits,
    cqp_controller_limit_result *out);

typedef struct {
  size_t size;
  int64_t qudit;
  int64_t place;
  /* Records that reach the same physical output share an output index.
   * A negative index identifies a dedicated output. */
  int64_t output;
  double max_slew_per_ns;
  const char *name;
  /* One when the limit is set by the drive line, zero for an inherited limit.
   */
  uint8_t line_override;
} cqp_drive_slew_line;

typedef struct {
  size_t size;
  int64_t samples_num;
  int64_t samples_den;
  double sample_rate_ghz;
  /* Positive, or infinity to disable the default. A line may use infinity
   * to disable its inherited limit. */
  double max_slew_per_ns;
  const cqp_drive_slew_line *lines;
  size_t line_count;
} cqp_drive_slew_limits;

/* Check the drive lines and the summed steps of tones on shared physical
 * outputs. Set size to sizeof(record) for the request, result and each line. */
CQP_API cqp_status cqp_module_check_drive_slew(
    cqp_module module, const cqp_drive_slew_limits *limits,
    cqp_controller_limit_result *out);

typedef struct {
  size_t size;
  int64_t qudit;
  int64_t place;
  double max_frequency_offset_hz;
  /* NaN takes the acquisition's frequency or the qudit's reference. */
  double reference_hz;
  const char *name;
  /* One when the limit is set by the drive line, zero for an inherited limit.
   */
  uint8_t line_override;
} cqp_drive_frequency_offset_line;

typedef struct {
  size_t size;
  /* Nonnegative, or infinity to disable the default. A line may use infinity
   * to disable its inherited limit. */
  double max_frequency_offset_hz;
  /* Optional dense fallback reference frequencies indexed by physical qudit. */
  cqp_span_f64 reference_hz_by_qudit;
  const cqp_drive_frequency_offset_line *lines;
  size_t line_count;
} cqp_drive_frequency_offset_limits;

/* Check each drive of a concrete schedule against its own line's frequency
 * reference. Set size to sizeof(record) for the request, result and each
 * line. */
CQP_API cqp_status cqp_module_check_drive_frequency_offset(
    cqp_module module, const cqp_drive_frequency_offset_limits *limits,
    cqp_controller_limit_result *out);

typedef struct {
  size_t size;
  cqp_span_i64 qudits;
  double amplitude_per_volt;
  /* Positive, or infinity to disable the limit. */
  double max_volts;
  double max_volts_per_ns;
  /* Waveform samples and controller cycles per program cycle. */
  int64_t samples_num;
  int64_t samples_den;
  int64_t clock_num;
  int64_t clock_den;
  /* Optional controller label for diagnostics. */
  const char *controller;
} cqp_coupling_voltage_line;

typedef struct {
  size_t size;
  const cqp_coupling_voltage_line *lines;
  size_t line_count;
} cqp_coupling_voltage_limits;

/* Check voltage and slew on the selected coupling outputs of a concrete
 * schedule. Set size to sizeof(record) for the request, result and each
 * line. */
CQP_API cqp_status cqp_module_check_coupling_voltage(
    cqp_module module, const cqp_coupling_voltage_limits *limits,
    cqp_controller_limit_result *out);

typedef struct {
  size_t size;
  int64_t max_pulses;
  /* Controller cycles per program cycle, for diagnostic times. */
  int64_t clock_num;
  int64_t clock_den;
  uint8_t runs_loops;
  /* A null pointer with zero lines selects the whole program. */
  const cqp_pulse_memory_line *lines;
  size_t line_count;
} cqp_pulse_memory_limits;

/* Count timed drives, readouts and probes. A loop-capable controller counts
 * its first body occurrence. Otherwise every execution counts. Set size to
 * sizeof(record) for the request, result and each line. The result contains
 * at most one violation. */
CQP_API cqp_status cqp_module_check_pulse_memory(
    cqp_module module, const cqp_pulse_memory_limits *limits,
    cqp_controller_limit_result *out);

CQP_API cqp_status cqp_module_check_program_limits(cqp_module module,
                                                   int64_t readout_latency);

#ifdef __cplusplus
}
#endif

#endif /* CUDAQ_PULSE_C_LIMITS_H */
