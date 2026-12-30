// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_SIMULATE_H
#define CUDAQ_PULSE_C_SIMULATE_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CQP_CPU_SIMULATION_VERSION 1U
#define CQP_CPU_MAX_DIMENSION 4U
#define CQP_CPU_PROGRAM_MAX_DIMENSION 512U
#define CQP_CPU_TRAJECTORY_MAX_DIMENSION 2147483647U

typedef struct {
  double real;
  double imaginary;
} cqp_complex_f64;

typedef struct {
  const cqp_complex_f64 *data;
  size_t size;
} cqp_span_complex_f64;

typedef enum {
  CQP_CPU_CONSTANT = 0,
  CQP_CPU_SAMPLED = 1
} cqp_cpu_interval_kind;

typedef struct {
  cqp_cpu_interval_kind kind;
  /* Total duration for a constant interval, step size for sampled RK4. */
  double time_ns;
  size_t step_count;
  /* Constant: one coefficient per drive, or empty for the static part.
   * Sampled: drive count by step count by 3, in row-major order. */
  cqp_span_f64 coefficients;
} cqp_cpu_interval;

typedef struct {
  size_t size;
  uint32_t version;
  size_t dimension;
  /* Each operator and the initial state have dimension squared elements.
   * Collapse and drive operators are consecutive matrices in row-major order.
   * Hamiltonian operators are in radians per ns, jumps in reciprocal sqrt ns.
   */
  cqp_span_complex_f64 hamiltonian;
  cqp_span_complex_f64 collapse_operators;
  cqp_span_complex_f64 drive_operators;
  cqp_span_complex_f64 initial_density;
  const cqp_cpu_interval *intervals;
  size_t interval_count;
} cqp_cpu_simulation;

/* Propagate one density matrix through the supplied dense intervals.
 * The caller owns all inputs and a result span of at least dimension squared
 * elements. The library writes the final row-major density on success. */
CQP_API cqp_status cqp_simulate_cpu(const cqp_cpu_simulation *inputs,
                                    cqp_complex_f64 *result,
                                    size_t result_count);

typedef struct {
  double start_ns;
  double end_ns;
} cqp_cpu_window;

typedef struct {
  size_t size;
  int64_t row;
  int64_t column;
  double amplitude;
} cqp_collapse_entry;

typedef struct {
  size_t size;
  int64_t carrier;
  /* Sparse real matrix entries in reciprocal square-root nanoseconds.
   * Repeated entries at one coordinate add. */
  const cqp_collapse_entry *entries;
  size_t entry_count;
} cqp_collapse_operator;

typedef struct {
  size_t size;
  int64_t carriers[2];
  /* Empty chooses the product of the two number operators. Otherwise give
   * one level per carrier to shift only that pair state. */
  cqp_span_i64 levels;
  double rate_hz;
} cqp_static_zz;

typedef struct {
  size_t size;
  int64_t carriers[2];
  /* Exchange strength g / (2 pi) in Hz. */
  double strength_hz;
} cqp_exchange_coupling;

typedef struct {
  double amplitude;
  double frequency_hz;
  double anharmonicity_hz;
} cqp_flux_tuning_point;

typedef struct {
  size_t size;
  int64_t carrier;
  /* Strictly increasing finite amplitude samples spanning zero and every
   * played amplitude. Values are linearly interpolated and referred to zero. */
  const cqp_flux_tuning_point *points;
  size_t point_count;
} cqp_flux_tuning;

typedef struct {
  size_t size;
  /* Two storage photons are exchanged for one buffer photon. */
  int64_t storage;
  int64_t buffer;
  double strength_hz;
  /* Linear response of the coupling to complex pump amplitude. */
  double pump_hz_per_amplitude;
} cqp_two_photon_coupling;

/* Synchronously evaluate one waveform's amplitudes in order. Pump samples
 * are complex. Baseband samples have zero imaginary part and require real
 * rates. Write amplitudes.size rates and the rate at real amplitude zero.
 * The buffers are borrowed only for this call. Return CQP_OK on success. */
typedef cqp_status (*cqp_pair_control_evaluator)(
    void *context, uint8_t pumped, cqp_span_complex_f64 amplitudes,
    cqp_complex_f64 *rates_hz, cqp_complex_f64 *idle_hz);

typedef struct {
  size_t size;
  int64_t carriers[2];
  cqp_pair_control_evaluator evaluate;
  void *context;
} cqp_pair_control_callback;

typedef struct {
  size_t size;
  uint32_t version;
  /* Physical carrier order. Omit to use the program's own modes. */
  cqp_span_i64 modes;
  /* Per-carrier overrides indexed by physical ID. Omit to use the
   * values already on the program. */
  cqp_span_i64 level_counts;
  cqp_span_f64 anharmonicity_hz;
  cqp_span_f64 t1_ns;
  cqp_span_f64 t2_ns;
  cqp_span_f64 drive_scale_rad_per_ns;
  /* An optional interval. If absent, use the lowered schedule bounds. */
  const cqp_cpu_window *window;
  /* A path entry is [readout index, loop iterations..., outcome]. */
  const cqp_span_i64 *path;
  size_t path_count;
  /* Zero uses the step count chosen during lowering. */
  size_t step_count;
  /* Omit for the ground-state density matrix. */
  cqp_span_complex_f64 initial_density;
  /* Optional equilibrium excited-state probabilities by physical ID. */
  cqp_span_f64 thermal_populations;
  /* Optional local Lindblad operators. When supplied they replace the
   * program's explicit operators, while scalar T1 and T2 still apply. */
  const cqp_collapse_operator *collapse_operators;
  size_t collapse_operator_count;
  /* Optional ZZ terms that replace the program's static terms when supplied. */
  const cqp_static_zz *static_zz;
  size_t static_zz_count;
  /* Optional couplings that replace the program's exchange terms. */
  const cqp_exchange_coupling *exchange_couplings;
  size_t exchange_coupling_count;
  /* Optional simulation reference frequencies indexed by physical carrier.
   * Drive tones keep their frequencies from compilation. */
  cqp_span_f64 qudit_frequency_hz;
  /* Optional CPU tuning for individual carriers driven at baseband on their
   * coupling lines. Each carrier with a flux pulse needs its own table. */
  const cqp_flux_tuning *flux_tunings;
  size_t flux_tuning_count;
  /* A concrete window may end at a fixed-time classical submit before
   * its answer is bound. Use with cqp_module_next_classical_call. */
  uint8_t bounded_classical_window;
  /* Optional modeled storage-buffer couplings for CPU simulation. */
  const cqp_two_photon_coupling *two_photon_couplings;
  size_t two_photon_coupling_count;
  /* ABI 0.54. Callbacks and contexts are caller-owned, synchronous, and
   * never retained. Each pair may supply one evaluator. */
  const cqp_pair_control_callback *pair_control_callbacks;
  size_t pair_control_callback_count;
  /* ABI 0.59. One record per modeled physical carrier: carrier ID,
   * number of levels d, d rotating-frame offsets in Hz replacing scalar
   * anharmonicity for this carrier, then d-1 adjacent drive elements
   * normalized to the 0-to-1 element. Omit to keep records already on
   * the module. */
  cqp_span_f64 qudit_spectra;
} cqp_cpu_program_options;

/* Evolve one interval of a concrete scheduled module along the given path.
 * The combined register dimension may be up to CQP_CPU_PROGRAM_MAX_DIMENSION.
 * Inputs and result are caller-owned. The number of simulated levels is
 * written to dimension alongside the density on success. */
CQP_API cqp_status cqp_module_simulate_cpu(
    cqp_module module, const cqp_cpu_program_options *options,
    cqp_complex_f64 *result, size_t result_count, size_t *dimension);

/* Evolve one CPU trajectory through a concrete schedule interval of up to
 * CQP_CPU_TRAJECTORY_MAX_DIMENSION register levels. State is a caller-owned
 * ket with one element per register level. Its squared norm
 * evolves without normalization between jumps. Start with a unit vector,
 * a threshold in (0, 1), and an independent random state. On success all
 * three inputs are updated for the next interval. Leave initial_density
 * empty, since the initial state is the supplied ket. */
CQP_API cqp_status cqp_module_evolve_cpu_trajectory(
    cqp_module module, const cqp_cpu_program_options *options,
    cqp_complex_f64 *state, size_t state_count, double *threshold,
    uint64_t *random_state);

typedef enum {
  CQP_CPU_JUMP_OTHER = 0,
  CQP_CPU_JUMP_DECAY,
  CQP_CPU_JUMP_EXCITATION,
  CQP_CPU_JUMP_DEPHASING
} cqp_cpu_jump_kind;

typedef struct {
  double probability;
  /* Index in the simulation's mode order, or -1 for a multi-mode jump. */
  int64_t mode;
  cqp_cpu_jump_kind kind;
} cqp_cpu_first_jump;

typedef struct {
  size_t size;
  /* The channel records borrow storage. Free it with cqp_buffer_free. */
  cqp_buffer storage;
  const cqp_cpu_first_jump *channels;
  size_t count;
} cqp_cpu_first_jumps;

/* Integrate the probability of the first jump by each channel from the
 * supplied initial ket. Use the same schedule interval and options as
 * cqp_module_evolve_cpu_trajectory. Initialize result->size before calling. */
CQP_API cqp_status cqp_module_cpu_trajectory_first_jumps(
    cqp_module module, const cqp_cpu_program_options *options,
    cqp_span_complex_f64 state, cqp_cpu_first_jumps *result);

typedef struct {
  size_t size;
  /* Both iteration spans point into storage. Free it with cqp_buffer_free. */
  cqp_buffer storage;
  uint8_t found;
  /* The readout's position and loop iterations identify it in a path. */
  int64_t index;
  int64_t qudit;
  cqp_span_i64 iteration;
  /* The original kernel identity, accounting for loop peeling and unrolling. */
  int64_t kernel_number;
  cqp_span_i64 kernel_iteration;
  double start_ns;
  double end_ns;
} cqp_measurement_stop;

/* Find the earliest measurement completion without an outcome. A path entry
 * is [readout index, loop iterations..., outcome]. Expectations do not stop the
 * walk. Initialize out->size; found == 0 means the path has no next
 * measurement. A qudit of -1 denotes a readout whose qudit is unbound. */
CQP_API cqp_status cqp_module_next_measurement(cqp_module module,
                                               const cqp_span_i64 *path,
                                               size_t path_count,
                                               cqp_measurement_stop *out);

typedef struct {
  size_t size;
  /* All views point into storage. Free it with cqp_buffer_free. */
  cqp_buffer storage;
  uint8_t found;
  int64_t index;
  double start_ns;
  const char *function;
  const char *const *input_types;
  size_t input_count;
  const char *const *result_types;
  size_t result_count;
  /* Input fields flattened per descriptor. The host interprets bits
   * from measurements as zero or nonzero. */
  cqp_span_f64 input_values;
} cqp_classical_call_stop;

/* Find the earliest unbound, bounded call on this schedule and
 * reported path. At a tie, a measurement completes before a submit.
 * Variable waits on replies must have an upper bound. */
CQP_API cqp_status cqp_module_next_classical_call(cqp_module module,
                                                  const cqp_span_i64 *path,
                                                  size_t path_count,
                                                  cqp_classical_call_stop *out);

typedef struct {
  /* Two consecutive placeholders, I then Q, in call.input_values. */
  size_t value_offset;
  int64_t readout_index;
  cqp_span_i64 iteration;
} cqp_classical_iq_input;

typedef struct {
  double minimum_ns;
  double nominal_ns;
  double maximum_ns;
  /* Negative when the wait has no timeout. */
  double timeout_ns;
  double due_ns;
  /* Negative when the program does not take the answer. */
  double taken_ns;
} cqp_classical_call_timing;

typedef struct {
  size_t size;
  /* All views, including iq_inputs, live in call.storage. */
  cqp_classical_call_stop call;
  const cqp_classical_iq_input *iq_inputs;
  size_t iq_count;
  /* ABI 0.20. Also reports calls that have a timeout if provided. */
  cqp_classical_call_timing timing;
} cqp_classical_call_iq_stop;

/* Discover a bounded call, with IQ operands identified by readout and loop
 * occurrence. Each IQ point reserves two zero placeholders in input_values.
 * The host supplies the interleaved I and Q components before invoking the
 * callable. Release call.storage with cqp_buffer_free. */
CQP_API cqp_status cqp_module_next_classical_call_iq(
    cqp_module module, const cqp_span_i64 *path, size_t path_count,
    cqp_classical_call_iq_stop *out);

/* Find the earliest unbound call on a scheduled path for virtual-time
 * emulation, including blocking and send-only calls at distinct submit sites.
 * The caller initializes out->size with the full size of the result. The
 * caller frees out->call.storage with cqp_buffer_free. */
CQP_API cqp_status cqp_module_next_emulation_call(
    cqp_module module, const cqp_span_i64 *path, size_t path_count,
    cqp_classical_call_iq_stop *out);

/* Bind a timely answer to a distinct submit site, on a copy. Results are
 * flattened per declared descriptor. The magnitude of each integer must be
 * less than 2^53. IQ results are interleaved I and Q components in f32 range.
 * A wait with a timeout takes an initial in-time flag of zero or one before
 * the flattened results. Late answers bind zero for each result.
 * The module keeps its schedule and readout identities.
 * Schedule the copy again if the reply changes a variable wait, and
 * validate that the new schedule preserves any interval already evolved. */
CQP_API cqp_status cqp_module_bind_classical_call(cqp_module module,
                                                  int64_t index,
                                                  cqp_span_f64 values,
                                                  cqp_module *out);

/* Bind a call on a copy of the schedule, then schedule that copy to apply
 * a variable or blocking wait. A send-only call takes an empty values span.
 * late_ns is finite and nonnegative and delays only blocking waits. */
CQP_API cqp_status cqp_module_bind_emulation_call(cqp_module module,
                                                  int64_t index,
                                                  cqp_span_f64 values,
                                                  double late_ns,
                                                  cqp_module *out);

typedef struct {
  int64_t readout_index;
  cqp_span_i64 iteration;
  int64_t qudit;
  int64_t start_cycles;
  double frequency_hz;
  double peak_amplitude;
  double initial_frequency_hz;
  cqp_span_complex_f64 envelope;
  int64_t offset_cycles;
  int64_t window_cycles;
  cqp_span_complex_f64 weights;
  uint8_t acquisition;
} cqp_readout_signal;

typedef struct {
  size_t size;
  cqp_buffer storage;
  const cqp_readout_signal *signals;
  size_t count;
} cqp_readout_signal_table;

/* Read each signal on the scheduled path. Tone values that cannot be
 * resolved are NaN. Envelopes and acquisition weights are at cycle
 * midpoints, or empty if a sample cannot be resolved. A regular readout
 * has unit weights, represented by an empty weights span. An acquisition
 * offset is measured from the probe start. All views live in storage. */
CQP_API cqp_status cqp_module_readout_signals(cqp_module module,
                                              const cqp_span_i64 *path,
                                              size_t path_count,
                                              cqp_readout_signal_table *out);

typedef struct {
  int64_t qudit;
  double frequency_hz;
  double phase_rad;
  double at_ns;
} cqp_final_drive_tone;

typedef struct {
  size_t size;
  /* All views point into storage. Free it with cqp_buffer_free. */
  cqp_buffer storage;
  const cqp_final_drive_tone *tones;
  size_t count;
  /* Set on an empty path when a branch may change the final tone. */
  uint8_t tones_on_branches;
} cqp_final_drive_tone_table;

/* Read the last tone of each drive line on the scheduled path. A missing
 * readout outcome is zero. Runtime-only tone values are NaN. Initialize
 * out->size before calling. */
CQP_API cqp_status cqp_module_final_drive_tones(
    cqp_module module, const cqp_span_i64 *path, size_t path_count,
    cqp_final_drive_tone_table *out);

typedef struct {
  int64_t number;
  const char *operator_name;
  /* The size excludes the terminating NUL. */
  size_t operator_name_size;
  cqp_span_i64 qudits;
  /* Start is -1 until placed. Any unbound qudit is represented by -1. */
  int64_t start_cycles;
  int64_t readouts_before;
} cqp_expectation_stop;

typedef struct {
  size_t size;
  /* All views point into storage. Free it with cqp_buffer_free. */
  cqp_buffer storage;
  double clock_ghz;
  const cqp_expectation_stop *stops;
  size_t count;
} cqp_expectation_stop_table;

/* Read the program's expectation statements in program order.
 * Initialize out->size before calling. */
CQP_API cqp_status cqp_module_expectation_stops(
    cqp_module module, cqp_expectation_stop_table *out);

#ifdef __cplusplus
}
#endif

#endif /* CUDAQ_PULSE_C_SIMULATE_H */
