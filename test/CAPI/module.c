// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: %cqp_capi_module_test | FileCheck %s

#include "cudaq-pulse-c/cudaq_pulse.h"

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct reads {
  cqp_module first;
  cqp_module second;
};

static void *copy_input_prefix(const void *record, size_t size) {
  void *prefix = malloc(size);
  assert(prefix);
  memcpy(prefix, record, size);
  return prefix;
}

static void read_ir(cqp_module module) {
  cqp_buffer ir = {0};
  assert(cqp_module_print(module, CQP_IR_PULSE, &ir) == CQP_OK);
  assert(ir.data != NULL && ir.size > 0);
  assert(strstr((const char *)ir.data, "func.func") != NULL);
  cqp_buffer_free(ir);
}

static void *read_modules(void *data) {
  const struct reads *modules = data;
  for (int i = 0; i < 8; ++i) {
    read_ir(modules->first);
    read_ir(modules->second);
  }
  return NULL;
}

struct compile_gate {
  pthread_mutex_t mutex;
  pthread_cond_t condition;
  unsigned ready;
};

struct compile_worker {
  struct compile_gate *gate;
  cqp_status (*acquire)(cqp_context *);
  int64_t cycles;
};

static void *build_and_schedule(void *data) {
  const struct compile_worker *worker = data;
  cqp_context context = NULL;
  assert(worker->acquire(&context) == CQP_OK);

  // Both leases exist before either worker can enter the compiler.
  struct compile_gate *gate = worker->gate;
  assert(pthread_mutex_lock(&gate->mutex) == 0);
  ++gate->ready;
  assert(pthread_cond_broadcast(&gate->condition) == 0);
  while (gate->ready < 2)
    assert(pthread_cond_wait(&gate->condition, &gate->mutex) == 0);
  assert(pthread_mutex_unlock(&gate->mutex) == 0);

  const double frequency = 5.0e9;
  const cqp_build_inputs inputs = {.size = sizeof(inputs),
                                   .schema_major = CQP_PACKED_SCHEMA_MAJOR,
                                   .schema_minor = CQP_PACKED_SCHEMA_MINOR,
                                   .clock_ghz = 2.0,
                                   .qudit_count = 1,
                                   .qubit_freqs = &frequency,
                                   .qubit_freq_count = 1};
  const cqp_schedule_options schedule = {.size = sizeof(schedule),
                                         .policy = "asap",
                                         .max_drives = 4,
                                         .max_readouts = 2};
  const int64_t words[] = {
      // Allocate qudit 0's drive line and tone.
      (3 << CQP_PACKED_PAYLOAD_LEN_SHIFT) | CQP_OP_ALLOC_DRIVE, 0, 1, 2,
      // Record a square with the worker's duration and amplitude 0.5.
      (4 << CQP_PACKED_PAYLOAD_LEN_SHIFT) | CQP_OP_WF_SQUARE, 3, worker->cycles,
      INT64_C(0x3fe0000000000000), 0,
      // Drive the square on the allocated line and tone.
      (7 << CQP_PACKED_PAYLOAD_LEN_SHIFT) | CQP_OP_DRIVE, 1, 3, 2, 4, 5,
      CQP_PACKED_UNSCHEDULED, CQP_PACKED_UNSCHEDULED};
  const int64_t invalid_derivative[] = {
      (4 << CQP_PACKED_PAYLOAD_LEN_SHIFT) | CQP_OP_WF_CUSTOM_SAMPLES,
      1,
      2,
      0,
      INT64_C(0x3fe0000000000000),
      (2 << CQP_PACKED_PAYLOAD_LEN_SHIFT) | CQP_OP_WF_DERIVATIVE,
      2,
      1};
  for (int i = 0; i < 8; ++i) {
    cqp_module module = NULL;
    assert(cqp_module_build_packed(context, invalid_derivative,
                                   sizeof(invalid_derivative) /
                                       sizeof(*invalid_derivative),
                                   &inputs, &module) == CQP_ERR_COMPILATION);
    assert(!module);
    const cqp_error *diagnostic = cqp_last_error();
    assert(diagnostic->message);
    assert(
        strstr(diagnostic->message, "derivative() takes an analytic waveform"));
    assert(strstr(diagnostic->message, "custom_samples()"));
    assert(cqp_module_build_packed(context, words,
                                   sizeof(words) / sizeof(*words), &inputs,
                                   &module) == CQP_OK);
    assert(cqp_module_schedule(module, &schedule) == CQP_OK);
    int64_t duration = -1;
    assert(cqp_module_duration_cycles(module, &duration) == CQP_OK);
    assert(duration == worker->cycles);
    read_ir(module);
    cqp_module_free(module);
  }
  cqp_context_release(context);
  return NULL;
}

static void check_concurrent_builds(cqp_status (*acquire)(cqp_context *)) {
  struct compile_gate gate = {PTHREAD_MUTEX_INITIALIZER,
                              PTHREAD_COND_INITIALIZER, 0};
  struct compile_worker left = {&gate, acquire, 32};
  struct compile_worker right = {&gate, acquire, 64};
  pthread_t threads[2];
  assert(pthread_create(&threads[0], NULL, build_and_schedule, &left) == 0);
  assert(pthread_create(&threads[1], NULL, build_and_schedule, &right) == 0);
  assert(pthread_join(threads[0], NULL) == 0);
  assert(pthread_join(threads[1], NULL) == 0);
  assert(pthread_cond_destroy(&gate.condition) == 0);
  assert(pthread_mutex_destroy(&gate.mutex) == 0);
}

static void check_dense_cpu_simulation(void) {
  const cqp_complex_f64 initial[] = {
      {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}};
  const cqp_complex_f64 hamiltonian[] = {
      {0.0, 0.0}, {0.5, 0.0}, {0.5, 0.0}, {0.0, 0.0}};
  const cqp_cpu_interval interval = {
      .size = sizeof(interval),
      .kind = CQP_CPU_CONSTANT,
      .time_ns = 1.5707963267948966,
  };
  const cqp_cpu_simulation inputs = {
      .size = sizeof(inputs),
      .version = CQP_CPU_SIMULATION_VERSION,
      .dimension = 2,
      .hamiltonian = {sizeof(cqp_span_complex_f64), hamiltonian, 4},
      .initial_density = {sizeof(cqp_span_complex_f64), initial, 4},
      .intervals = &interval,
      .interval_count = 1,
  };
  cqp_complex_f64 density[4] = {{0}};
  assert(cqp_simulate_cpu(&inputs, density, 3) == CQP_ERR_INVALID_VALUE);
  assert(cqp_simulate_cpu(&inputs, density, 4) == CQP_OK);
  assert(fabs(density[0].real - 0.5) < 1e-12);
  assert(fabs(density[3].real - 0.5) < 1e-12);
  assert(fabs(density[1].imaginary - 0.5) < 1e-12);
  assert(fabs(density[2].imaginary + 0.5) < 1e-12);
}

static void check_scheduled_cpu_simulation(void) {
  const double frequency = 5.0e9;
  const cqp_build_inputs inputs = {
      .size = sizeof(inputs),
      .schema_major = CQP_PACKED_SCHEMA_MAJOR,
      .schema_minor = CQP_PACKED_SCHEMA_MINOR,
      .clock_ghz = 2.0,
      .qudit_count = 1,
      .qubit_freqs = &frequency,
      .qubit_freq_count = 1,
  };
  const int64_t words[] = {
      (3 << CQP_PACKED_PAYLOAD_LEN_SHIFT) | CQP_OP_ALLOC_DRIVE,
      0,
      1,
      2,
      // A 20 ns resonant square with amplitude pi / 40 rotates by pi / 2.
      (4 << CQP_PACKED_PAYLOAD_LEN_SHIFT) | CQP_OP_WF_SQUARE,
      3,
      40,
      INT64_C(0x3fb41b2f769cf0e0),
      0,
      (7 << CQP_PACKED_PAYLOAD_LEN_SHIFT) | CQP_OP_DRIVE,
      1,
      3,
      2,
      4,
      5,
      CQP_PACKED_UNSCHEDULED,
      CQP_PACKED_UNSCHEDULED,
  };
  const cqp_schedule_options schedule = {.size = sizeof(schedule),
                                         .policy = "asap",
                                         .max_drives = 1,
                                         .max_readouts = 1};
  cqp_context context = NULL;
  cqp_module module = NULL;
  assert(cqp_context_acquire_private(&context) == CQP_OK);
  assert(cqp_module_build_packed(context, words, sizeof(words) / sizeof(*words),
                                 &inputs, &module) == CQP_OK);
  cqp_context_release(context);
  assert(cqp_module_schedule(module, &schedule) == CQP_OK);

  const int64_t mode = 0;
  const int64_t levels = 2;
  const double scale = 1.0;
  cqp_cpu_program_options options = {
      .size = sizeof(options),
      .version = CQP_CPU_SIMULATION_VERSION,
      .modes = {sizeof(cqp_span_i64), &mode, 1},
      .level_counts = {sizeof(cqp_span_i64), &levels, 1},
      .drive_scale_rad_per_ns = {sizeof(cqp_span_f64), &scale, 1},
  };
  cqp_complex_f64 density[4] = {{0}};
  size_t dimension = 0;
  _Alignas(int64_t) char unaligned_mode[sizeof(mode) + 1];
  memcpy(unaligned_mode + 1, &mode, sizeof(mode));
  options.modes.data = (const int64_t *)((uintptr_t)unaligned_mode + 1);
  assert(cqp_module_simulate_cpu(module, &options, density, 4, &dimension) ==
         CQP_ERR_INVALID_VALUE);
  assert(dimension == 0 && strstr(cqp_last_error()->message, "modes"));
  options.modes.data = &mode;
  assert(cqp_module_simulate_cpu(module, &options, density, 3, &dimension) ==
         CQP_ERR_INVALID_VALUE);
  assert(dimension == 0);
  _Alignas(cqp_complex_f64) char unaligned_density[sizeof(density) + 1] = {0};
  cqp_complex_f64 *misaligned_density =
      (cqp_complex_f64 *)((uintptr_t)unaligned_density + 1);
  assert(cqp_module_simulate_cpu(module, &options, misaligned_density, 4,
                                 &dimension) == CQP_ERR_INVALID_VALUE);
  assert(dimension == 0 &&
         strstr(cqp_last_error()->message, "CPU simulation result"));
  assert(cqp_module_simulate_cpu(module, &options, density, 4, &dimension) ==
         CQP_OK);
  assert(dimension == 2 && fabs(density[3].real - 0.5) < 1e-9);

  cqp_final_drive_tone_table tones = {0};
  assert(cqp_module_final_drive_tones(module, NULL, 0, &tones) == CQP_ERR_ABI);
  tones.size = sizeof(tones);
  assert(cqp_module_final_drive_tones(module, NULL, 0, &tones) == CQP_OK);
  assert(tones.count == 1 && !tones.tones_on_branches);
  assert(tones.tones[0].qudit == 0 && tones.tones[0].frequency_hz == frequency);
  cqp_buffer_free(tones.storage);

  cqp_complex_f64 ket[] = {{1.0, 0.0}, {0.0, 0.0}};
  double threshold = 0.25;
  uint64_t random = 42;
  assert(cqp_module_evolve_cpu_trajectory(module, &options, ket, 1, &threshold,
                                          &random) == CQP_ERR_INVALID_VALUE);
  assert(ket[0].real == 1.0 && threshold == 0.25 && random == 42);
  assert(cqp_module_evolve_cpu_trajectory(module, &options, ket, 2, &threshold,
                                          &random) == CQP_OK);
  const double excited =
      ket[1].real * ket[1].real + ket[1].imaginary * ket[1].imaginary;
  assert(fabs(excited - density[3].real) < 1e-8);
  assert(threshold == 0.25 && random == 42);

  const double t1_ns = 40.0;
  const cqp_complex_f64 ground[] = {{1.0, 0.0}, {0.0, 0.0}};
  const cqp_span_complex_f64 initial = {sizeof(initial), ground, 2};
  options.t1_ns = (cqp_span_f64){sizeof(cqp_span_f64), &t1_ns, 1};
  cqp_cpu_first_jumps jumps = {0};
  assert(cqp_module_cpu_trajectory_first_jumps(module, &options, initial,
                                               &jumps) == CQP_ERR_ABI);
  jumps.size = sizeof(jumps);
  assert(cqp_module_cpu_trajectory_first_jumps(module, &options, initial,
                                               &jumps) == CQP_OK);
  assert(jumps.count == 1 && jumps.channels[0].mode == 0);
  assert(jumps.channels[0].kind == CQP_CPU_JUMP_DECAY);
  assert(jumps.channels[0].probability > 0.0 &&
         jumps.channels[0].probability < 1.0);
  cqp_buffer_free(jumps.storage);
  cqp_module_free(module);
}

static void check_gpu_runtime_bounds(void) {
  cqp_gpu_runtime runtime = NULL;
  cqp_buffer result = {.size = SIZE_MAX};
  size_t dimension = SIZE_MAX;
  assert(cqp_module_simulate_gpu(runtime, NULL, NULL, &result, &dimension) ==
         CQP_ERR_INVALID_VALUE);
  assert(result.data == NULL && result.size == 0 && dimension == 0);
  const char marker[] = "caller data";
  const size_t prefix = offsetof(cqp_gpu_runtime_info, path);
  cqp_gpu_runtime_info info = {
      .size = prefix, .path = marker, .cuda_major = INT32_MIN};
  cqp_gpu_runtime_options options = {
      .size = sizeof(options),
      .version = CQP_GPU_RUNTIME_OPTIONS_VERSION,
      .library = "not-opened",
      .dependency_count = 1,
  };

  assert(cqp_gpu_runtime_load(&options, NULL, &info) == CQP_ERR_INVALID_VALUE);
  assert(cqp_gpu_runtime_load(&options, &runtime, NULL) ==
         CQP_ERR_INVALID_VALUE);
  assert(cqp_gpu_runtime_load(&options, &runtime, &info) ==
         CQP_ERR_INVALID_VALUE);
  assert(runtime == NULL && info.problem == CQP_GPU_RUNTIME_LOAD_FAILED);
  assert(info.size == prefix && info.device_count == 0);
  assert(info.path == marker && info.cuda_major == INT32_MIN);

  info.size = prefix - 1;
  assert(cqp_gpu_runtime_load(&options, &runtime, &info) == CQP_ERR_ABI);
  assert(info.size == prefix - 1 && info.path == marker);

  info.size = sizeof(info);
  options.size = offsetof(cqp_gpu_runtime_options, expected_cudensitymat_abi);
  assert(cqp_gpu_runtime_load(&options, &runtime, &info) == CQP_ERR_ABI);
  assert(runtime == NULL && info.problem == CQP_GPU_RUNTIME_OK);
  assert(info.path == NULL && info.cuda_major == 0);

  void *symbol = &options;
  assert(cqp_gpu_runtime_lookup_symbol(NULL, "cudaGetDeviceCount", &symbol) ==
         CQP_ERR_INVALID_VALUE);
  assert(symbol == NULL);
  assert(cqp_gpu_runtime_lookup_symbol(NULL, "cudaGetDeviceCount", NULL) ==
         CQP_ERR_INVALID_VALUE);
  cqp_gpu_runtime_free(runtime);
  cqp_module_free(NULL);
  cqp_buffer_free((cqp_buffer){0});
  assert(cqp_last_error()->status == CQP_OK);
}

static void check_limit_layouts(cqp_module module) {
  cqp_controller_limit_result out = {.size = sizeof(out)};
  const cqp_pulse_memory_line memory_line = {
      .size = sizeof(memory_line) - 1,
      .readout = 2,
  };
  cqp_controller_limits limits = {
      .size = sizeof(limits),
      .samples_num = 1,
      .samples_den = 1,
      .granule = 1,
      .flags = CQP_LIMIT_MEMORY_ONLY,
      .memory_lines = &memory_line,
      .memory_line_count = 1,
  };
  assert(cqp_module_controller_check(module, &limits, &out) == CQP_ERR_ABI);

  cqp_qudit_limit detector = {.size = sizeof(detector) - 1, .qudit = -1};
  limits.flags = 0;
  limits.memory_line_count = 0;
  limits.detectors = &detector;
  limits.detector_count = 1;
  assert(cqp_module_controller_check(module, &limits, &out) == CQP_ERR_ABI);
  detector.size = sizeof(detector) + 1;
  limits.detector_count = 0;
  limits.detector_late = &detector;
  limits.detector_late_count = 1;
  assert(cqp_module_controller_check(module, &limits, &out) == CQP_ERR_ABI);

  const cqp_pulse_memory_limits memory = {
      .size = sizeof(memory),
      .clock_num = 1,
      .clock_den = 1,
      .lines = &memory_line,
      .line_count = 1,
  };
  assert(cqp_module_check_pulse_memory(module, &memory, &out) == CQP_ERR_ABI);

  const cqp_drive_slew_line slew_line = {.size = sizeof(slew_line) + 1};
  const cqp_drive_slew_limits slew = {
      .size = sizeof(slew),
      .samples_num = 1,
      .samples_den = 1,
      .sample_rate_ghz = 1.0,
      .max_slew_per_ns = 1.0,
      .lines = &slew_line,
      .line_count = 1,
  };
  assert(cqp_module_check_drive_slew(module, &slew, &out) == CQP_ERR_ABI);

  const cqp_drive_frequency_offset_line offset_line = {
      .size = sizeof(offset_line) - 1, .max_frequency_offset_hz = -1.0};
  const cqp_drive_frequency_offset_limits offset = {
      .size = sizeof(offset), .lines = &offset_line, .line_count = 1};
  assert(cqp_module_check_drive_frequency_offset(module, &offset, &out) ==
         CQP_ERR_ABI);

  const cqp_coupling_voltage_line voltage_line = {
      .size = sizeof(voltage_line) + 1,
  };
  const cqp_coupling_voltage_limits voltage = {
      .size = sizeof(voltage), .lines = &voltage_line, .line_count = 1};
  assert(cqp_module_check_coupling_voltage(module, &voltage, &out) ==
         CQP_ERR_ABI);
  assert(out.violation_count == 0 && out.messages.data == NULL);
}

static void check_cpu_program_row_layouts(cqp_module module) {
  const cqp_cpu_window window = {
      .size = sizeof(window) - 1,
      .start_ns = NAN,
      .end_ns = 1.0,
  };
  cqp_cpu_program_options options = {
      .size = sizeof(options),
      .version = CQP_CPU_SIMULATION_VERSION,
      .window = &window,
  };
  cqp_complex_f64 result = {0};
  size_t dimension = 0;
  assert(cqp_module_simulate_cpu(module, &options, &result, 1, &dimension) ==
         CQP_ERR_ABI);
  options.window = NULL;

  cqp_flux_tuning_point points[] = {
      {sizeof(cqp_flux_tuning_point) + 1, 1.0, 5.0e9, -2.0e8},
      {sizeof(cqp_flux_tuning_point), 0.0, 5.0e9, -2.0e8},
      {sizeof(cqp_flux_tuning_point), 1.0, 5.0e9, -2.0e8},
  };
  const cqp_flux_tuning tuning = {
      .size = sizeof(tuning),
      .points = points,
      .point_count = sizeof(points) / sizeof(points[0]),
  };
  options.flux_tunings = &tuning;
  options.flux_tuning_count = 1;
  assert(cqp_module_simulate_cpu(module, &options, &result, 1, &dimension) ==
         CQP_ERR_ABI);
  points[0].size = sizeof(points[0]);
  points[0].amplitude = -1.0;
  points[1].size = sizeof(points[1]) - 1;
  assert(cqp_module_simulate_cpu(module, &options, &result, 1, &dimension) ==
         CQP_ERR_ABI);
  assert(dimension == 0);

  const cqp_cpu_window invalid_window = {
      .size = sizeof(invalid_window), .start_ns = 2.0, .end_ns = 1.0};
  const cqp_pair_control_callback bad_callback = {0};
  options.window = &invalid_window;
  options.flux_tunings = NULL;
  options.flux_tuning_count = 0;
  options.pair_control_callbacks = &bad_callback;
  options.pair_control_callback_count = 1;
  const size_t callbacks_end =
      offsetof(cqp_cpu_program_options, pair_control_callback_count) +
      sizeof(options.pair_control_callback_count);
  options.size = offsetof(cqp_cpu_program_options, pair_control_callbacks);
  cqp_cpu_program_options *prefix = copy_input_prefix(&options, options.size);
  assert(cqp_module_simulate_cpu(module, prefix, &result, 1, &dimension) ==
         CQP_ERR_INVALID_VALUE);
  free(prefix);
  options.size = callbacks_end - 1;
  prefix = copy_input_prefix(&options, options.size);
  assert(cqp_module_simulate_cpu(module, prefix, &result, 1, &dimension) ==
         CQP_ERR_INVALID_VALUE);
  free(prefix);
  options.size = callbacks_end;
  assert(cqp_module_simulate_cpu(module, &options, &result, 1, &dimension) ==
         CQP_ERR_ABI);
  assert(dimension == 0);
}

static void check_modules(void) {
  cqp_context context = NULL;
  cqp_module first = NULL, second = NULL, loaded = NULL;
  assert(cqp_context_acquire(&context) == CQP_OK);

  cqp_build_inputs inputs = {0};
  inputs.size = sizeof(inputs);
  inputs.schema_major = CQP_PACKED_SCHEMA_MAJOR + 1;
  inputs.schema_minor = CQP_PACKED_SCHEMA_MINOR;
  inputs.clock_ghz = 2.0;
  assert(cqp_module_build_packed(context, NULL, 0, &inputs, &first) ==
         CQP_ERR_ABI);
  assert(first == NULL && cqp_last_error()->status == CQP_ERR_ABI);
  assert(cqp_last_error()->message != NULL);

  size_t short_input = sizeof(short_input);
  assert(cqp_module_build_packed(context, NULL, 0,
                                 (const cqp_build_inputs *)&short_input,
                                 &first) == CQP_ERR_ABI);
  assert(first == NULL);

  inputs.schema_major = CQP_PACKED_SCHEMA_MAJOR;
  assert(cqp_module_build_packed(context, NULL, 0, &inputs, &first) == CQP_OK);
  struct {
    cqp_build_inputs inputs;
    uint64_t extension;
  } extended = {inputs, UINT64_MAX};
  extended.inputs.size = sizeof(extended);
  extended.inputs.name = "second";
  assert(cqp_module_build_packed(context, NULL, 0, &extended.inputs, &second) ==
         CQP_OK);
  cqp_context_release(context);

  struct reads left = {first, second};
  struct reads right = {second, first};
  pthread_t threads[2];
  assert(pthread_create(&threads[0], NULL, read_modules, &left) == 0);
  assert(pthread_create(&threads[1], NULL, read_modules, &right) == 0);
  assert(pthread_join(threads[0], NULL) == 0);
  assert(pthread_join(threads[1], NULL) == 0);

  cqp_schedule_options schedule = {0};
  schedule.size = sizeof(schedule);
  schedule.policy = "asap";
  schedule.max_drives = 4;
  schedule.max_readouts = 2;
  assert(cqp_module_schedule(first, &schedule) == CQP_OK);
  check_limit_layouts(first);
  check_cpu_program_row_layouts(first);

  const char *verify_passes[] = {"pulse-verify"};
  assert(cqp_module_run_passes(first, verify_passes, 1) == CQP_OK);
  cqp_module projected = first;
  assert(cqp_module_without_coupling_lines(first, &projected) == CQP_OK);
  assert(projected == NULL);

  int64_t amplitude_index = 0;
  size_t amplitude_uses = 1;
  assert(cqp_module_amplitude_argument(first, &amplitude_index,
                                       &amplitude_uses) == CQP_OK);
  assert(amplitude_index == -1 && amplitude_uses == 0);
  projected = first;
  assert(cqp_module_rebind_amplitude(first, 0.25, 0.5, 1, &projected) ==
         CQP_OK);
  assert(projected == NULL);
  assert(cqp_module_apply_loaded_line_delays(first, 0) == CQP_OK);
  projected = first;
  assert(cqp_module_swap_placed(first, first, NULL, 0, &projected) == CQP_OK);
  assert(projected == NULL);

  assert(cqp_module_set_attributes(second, "{}") == CQP_OK);
  int kept = -1;
  assert(cqp_module_lower_selects(second, NULL, 0, &kept) == CQP_OK);
  assert(kept == 0);
  cqp_module plain_bound = NULL;
  assert(cqp_module_bind(second, NULL, 0, &plain_bound) == CQP_OK);
  assert(plain_bound != NULL && plain_bound != second);
  cqp_module snapshot = plain_bound;
  assert(cqp_module_schedule_with_placed(plain_bound, &schedule, &snapshot) ==
         CQP_OK);
  assert(snapshot == NULL);
  cqp_module_free(plain_bound);

  cqp_buffer source_ir = {0};
  assert(cqp_module_print(second, CQP_IR_PULSE, &source_ir) == CQP_OK);

  cqp_module bound = second;
  const cqp_span_f64 bad_values = {.size = sizeof(bad_values) - 1};
  assert(cqp_module_bind_and_schedule(second, bad_values, &schedule, &bound) ==
         CQP_ERR_ABI);
  assert(bound == NULL);
  bound = second;
  assert(cqp_module_specialize(second, bad_values, (cqp_span_i64){0}, &bound) ==
         CQP_ERR_ABI);
  assert(bound == NULL);

  cqp_qudit_placement short_placement = {.size = sizeof(size_t)};
  bound = second;
  assert(cqp_module_specialize_placed(second, (cqp_span_f64){0},
                                      (cqp_span_i64){0}, &short_placement,
                                      &bound) == CQP_ERR_ABI);
  assert(bound == NULL);

  bound = second;
  const cqp_span_f64 values = {.size = sizeof(values)};
  cqp_schedule_options short_schedule = schedule;
  short_schedule.size = offsetof(cqp_schedule_options, switch_penalty);
  assert(cqp_module_bind_and_schedule(second, values, &short_schedule,
                                      &bound) == CQP_ERR_ABI);
  assert(bound == NULL);
  read_ir(second);

  struct {
    cqp_schedule_options options;
    uint64_t extension;
  } extended_schedule = {schedule, UINT64_MAX};
  extended_schedule.options.size = sizeof(extended_schedule);
  assert(cqp_module_bind_and_schedule(
             second, values, &extended_schedule.options, &bound) == CQP_OK);
  assert(bound != NULL && bound != second);
  assert(extended_schedule.extension == UINT64_MAX);
  read_ir(bound);
  cqp_module_free(bound);

  cqp_buffer source_after = {0};
  assert(cqp_module_print(second, CQP_IR_PULSE, &source_after) == CQP_OK);
  assert(source_ir.size == source_after.size);
  assert(memcmp(source_ir.data, source_after.data, source_ir.size) == 0);
  cqp_buffer_free(source_after);
  cqp_buffer_free(source_ir);

  cqp_module window = NULL;
  cqp_window_tone_table tones = {.size = sizeof(tones) - 1};
  assert(cqp_module_window_tones(first, 0, &tones) == CQP_ERR_ABI);
  tones.size = sizeof(tones);
  assert(cqp_module_window_tones(first, -1, &tones) == CQP_ERR_INVALID_VALUE);
  assert(cqp_module_window_tones(first, 0, &tones) == CQP_OK);
  assert(tones.count == 0);
  cqp_buffer_free(tones.storage);
  assert(cqp_module_program_window(first, 4, 4, NULL, 0, NAN, &window) ==
         CQP_ERR_INVALID_VALUE);
  assert(window == NULL);
  const cqp_window_phase phase = {.size = sizeof(phase) + 1, .tone = -1};
  assert(cqp_module_program_window(first, 0, 4, &phase, 1, NAN, &window) ==
         CQP_ERR_ABI);
  assert(window == NULL);
  assert(cqp_module_program_window(first, 0, 4, NULL, 0, NAN, &window) ==
         CQP_OK);
  int64_t duration = -1;
  assert(cqp_module_duration_cycles(window, &duration) == CQP_OK);
  assert(duration == 0);
  cqp_module_free(window);

  // Validate every row's layout before reading its placement or bytecode.
  // The later-starting fill has an invalid payload and would be placed first.
  cqp_idle_fill fills[] = {
      {.size = sizeof(cqp_idle_fill), .start_cycles = 2},
      {.size = sizeof(cqp_idle_fill) - 1, .start_cycles = 1},
  };
  cqp_module filled = first;
  assert(cqp_module_insert_idle_fills(first, fills, 2, &filled) == CQP_ERR_ABI);
  assert(filled == NULL);
  fills[1].size = sizeof(cqp_idle_fill) + 1;
  assert(cqp_module_insert_idle_fills(first, fills, 2, &filled) == CQP_ERR_ABI);
  assert(filled == NULL);

  const cqp_calibration_length length = {.size = sizeof(length) - 1};
  const cqp_kernel_definition_options definition = {
      .size = sizeof(definition),
      .name = "calibration",
      .length_defaults = &length,
      .length_default_count = 1,
      .schedule = &schedule,
  };
  cqp_buffer definition_text = {0};
  assert(cqp_definition_from_kernel(first, &definition, &definition_text) ==
         CQP_ERR_ABI);
  assert(!definition_text.data && !definition_text.size);

  cqp_export_options export = {0};
  export.size = sizeof(export);
  export.quantum_system = "empty";
  export.schedule = schedule.policy;
  cqp_buffer controller = {0};
  const cqp_export_symbol symbol = {.size = sizeof(symbol) + 1};
  const cqp_export_role role = {
      .size = sizeof(role),
      .symbolic_module = second,
      .program_id = "symbolic",
      .symbols = &symbol,
      .symbol_count = 1,
  };
  assert(cqp_export_controller_v1_with_role(first, &export, 0, &role,
                                            &controller) == CQP_ERR_ABI);
  assert(cqp_export_controller_v2_with_role(first, &export, &role, &controller,
                                            NULL) == CQP_ERR_ABI);
  assert(!controller.data && !controller.size);
  assert(cqp_export_controller_v1(first, &export, -2, &controller) ==
         CQP_ERR_INVALID_VALUE);
  assert(controller.data == NULL && controller.size == 0);
  assert(cqp_export_controller_v1(first, &export, 0, &controller) == CQP_OK);
  assert(strstr((const char *)controller.data, "cudaq-pulse.controller/1"));
  cqp_buffer_free(controller);

  assert(cqp_export_controller_v2(first, &export, &controller, &controller) ==
         CQP_ERR_INVALID_VALUE);
  assert(controller.data == NULL && controller.size == 0);
  cqp_buffer places = {0};
  assert(cqp_export_controller_v2(first, &export, &controller, &places) ==
         CQP_OK);
  assert(strstr((const char *)controller.data, "cudaq-pulse.controller/2"));
  assert(strstr((const char *)controller.data, "\"events\":[]"));
  assert(places.data == NULL && places.size == 0);
  cqp_buffer_free(controller);
  cqp_buffer_free(places);

  cqp_buffer emulator = {0};
  assert(cqp_export_emulator(first, &export, -2, &emulator) ==
         CQP_ERR_INVALID_VALUE);
  assert(emulator.data == NULL && emulator.size == 0);
  assert(cqp_export_emulator(first, &export, 0, &emulator) == CQP_OK);
  assert(strstr((const char *)emulator.data, "cudaq-pulse.emulation/1"));
  assert(strstr((const char *)emulator.data, "\"events\":[]"));
  cqp_buffer_free(emulator);

  cqp_buffer classical = {0};
  assert(cqp_module_classical_metadata(first, &classical) == CQP_OK);
  assert(strstr((const char *)classical.data, "\"calls\":[]"));
  assert(strstr((const char *)classical.data, "\"links\":{}"));
  assert(strstr((const char *)classical.data, "\"functions\":[]"));
  cqp_buffer_free(classical);

  cqp_event_table events = {0};
  events.size = sizeof(events);
  assert(cqp_module_events(first, 100, &events) == CQP_OK);
  assert(events.root_end == 0);
  cqp_buffer_free(events.storage);
  size_t op_count = 1;
  uint8_t count_available = 0;
  assert(cqp_module_root_event_count(first, &op_count, &count_available) ==
         CQP_OK);
  assert(count_available == 1 && op_count == 0);

  cqp_program_line_table lines = {.size = sizeof(lines) - 1};
  assert(cqp_module_lines(first, &lines) == CQP_ERR_ABI);
  lines.size = sizeof(lines);
  assert(cqp_module_lines(first, &lines) == CQP_OK);
  assert(lines.qudits.size == sizeof(cqp_span_i64));
  assert(lines.line_count == 0 && lines.qudits.count == 0);
  cqp_buffer_free(lines.storage);

  // An old library can fill the known prefix of a newer caller's result.
  struct {
    cqp_program_line_table view;
    uint64_t extension;
  } extended_lines = {{.size = sizeof(extended_lines)}, UINT64_MAX};
  assert(cqp_module_lines(first, &extended_lines.view) == CQP_OK);
  assert(extended_lines.view.size == sizeof(extended_lines));
  assert(extended_lines.view.line_count == 0);
  assert(extended_lines.extension == UINT64_MAX);
  cqp_buffer_free(extended_lines.view.storage);

  // The error path can only rely on the caller supplying the size field.
  size_t small_result = sizeof(small_result);
  assert(cqp_module_lines(first, (cqp_program_line_table *)&small_result) ==
         CQP_ERR_ABI);
  assert(small_result == sizeof(small_result));
  assert(cqp_module_lines(first, NULL) == CQP_ERR_INVALID_VALUE);
  assert(cqp_module_lines(NULL, &lines) == CQP_ERR_INVALID_VALUE);
  assert(lines.size == sizeof(lines) && lines.storage.data == NULL);

  cqp_site_table sites = {.size = sizeof(sites) - 1};
  assert(cqp_module_site_tree(first, &sites) == CQP_ERR_ABI);
  sites.size = sizeof(sites);
  assert(cqp_module_site_tree(first, &sites) == CQP_OK);
  assert(sites.row_count == 0 && sites.line_count == 0);
  cqp_buffer_free(sites.storage);

  cqp_buffer bytecode = {0};
  assert(cqp_module_serialize(first, &bytecode) == CQP_OK);
  assert(cqp_module_read(bytecode.data, bytecode.size, NULL, &loaded) ==
         CQP_OK);
  cqp_buffer_free(bytecode);
  read_ir(loaded);
  cqp_module_free(loaded);
  cqp_module original = second, placed = NULL;
  assert(cqp_module_schedule_owned(&second, &schedule, &placed) == CQP_OK);
  assert(second == original && placed == NULL);
  cqp_schedule_options bad_policy = schedule;
  bad_policy.policy = "unknown";
  assert(cqp_module_schedule_owned(&second, &bad_policy, &placed) != CQP_OK);
  assert(second == NULL && placed == NULL);
  cqp_module_free(first);
}

static void check_waveform_layouts(void) {
  cqp_waveform_parameter parameters[] = {
      {sizeof(cqp_waveform_parameter), "duration", 2.0},
      {sizeof(cqp_waveform_parameter), "amplitude", 0.25},
      {sizeof(cqp_waveform_parameter) + 1, "amplitude_imag", -0.5},
  };
  cqp_waveform_input_node node = {
      .size = sizeof(node) - 1,
      .shape = "square",
      .parameters = parameters,
      .parameter_count = sizeof(parameters) / sizeof(parameters[0]),
  };
  cqp_buffer output = {0};
  assert(cqp_sample_waveform(&node, 1, 2, 1, 1, &output) == CQP_ERR_ABI);
  node.size = sizeof(node);
  assert(cqp_sample_waveform(&node, 1, 2, 1, 1, &output) == CQP_ERR_ABI);
  assert(!output.data && !output.size);
  parameters[2].size = sizeof(parameters[2]);
  assert(cqp_sample_waveform(&node, 1, 2, 1, 1, &output) == CQP_OK);
  double values[4];
  assert(output.size == sizeof(values));
  memcpy(values, output.data, sizeof(values));
  assert(values[0] == 0.25 && values[1] == 0.25);
  assert(values[2] == -0.5 && values[3] == -0.5);
  cqp_buffer_free(output);
}

static void check_cpu_span_layouts(void) {
  const cqp_complex_f64 hamiltonian[] = {{0}};
  const cqp_complex_f64 initial[] = {{.real = 1.0}};
  cqp_cpu_interval interval = {
      .size = sizeof(interval) - 1,
      .kind = CQP_CPU_CONSTANT,
      .time_ns = 1.0,
      .coefficients = {.size = sizeof(cqp_span_f64) + 1},
  };
  cqp_cpu_simulation input = {
      .size = sizeof(input),
      .version = CQP_CPU_SIMULATION_VERSION,
      .dimension = 1,
      .hamiltonian = {sizeof(cqp_span_complex_f64), hamiltonian, 1},
      .initial_density = {sizeof(cqp_span_complex_f64) - 1, initial, 1},
      .intervals = &interval,
      .interval_count = 1,
  };
  cqp_complex_f64 result = {0};
  assert(cqp_simulate_cpu(&input, &result, 1) == CQP_ERR_ABI);
  input.initial_density.size = sizeof(cqp_span_complex_f64);
  assert(cqp_simulate_cpu(&input, &result, 1) == CQP_ERR_ABI);
  interval.size = sizeof(interval);
  assert(cqp_simulate_cpu(&input, &result, 1) == CQP_ERR_ABI);
  interval.coefficients.size = sizeof(cqp_span_f64);
  assert(cqp_simulate_cpu(&input, &result, 1) == CQP_OK);
  assert(fabs(result.real - 1.0) < 1e-12 && fabs(result.imaginary) < 1e-12);

  _Alignas(cqp_complex_f64) char unaligned[sizeof(cqp_complex_f64) + 1];
  memcpy(unaligned + 1, initial, sizeof(initial));
  cqp_complex_f64 *misaligned = (cqp_complex_f64 *)((uintptr_t)unaligned + 1);
  input.initial_density.data = misaligned;
  assert(cqp_simulate_cpu(&input, &result, 1) == CQP_ERR_INVALID_VALUE);
  assert(strstr(cqp_last_error()->message, "initial density"));

  input.initial_density.data = initial;
  assert(cqp_simulate_cpu(&input, misaligned, 1) == CQP_ERR_INVALID_VALUE);
  assert(strstr(cqp_last_error()->message, "CPU simulation result"));
}

static void check_simulation_stops(void) {
  const char ir[] =
      "module attributes {pulse.control_system = "
      "#pulse.control_system<clock_period_fs = 500000>, "
      "pulse.qudit_count = 4 : i64} {"
      "  func.func @main() {"
      "    %q = pulse.qudit_alloc {qudit = 3 : i64} : !pulse.qudit"
      "    %line, %tone = pulse.get_readout_line %q "
      "      {frequency_hz = 7.0e9 : f64} : "
      "      (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)"
      "    %duration = arith.constant 20 : i64"
      "    %amp = arith.constant 5.0e-2 : f64"
      "    %zero = arith.constant 0.0 : f64"
      "    %wave = pulse.square %duration, %amp, %zero : "
      "      i64, f64, f64 -> !pulse.waveform"
      "    %line2, %tone2, %read = pulse.readout %line, %wave, %tone, iq "
      "      <{duration_cycles = 20 : i64, start_cycles = 10 : i64}> "
      "      {pulse.readout_number = 7 : i64, "
      "       pulse.readout_iteration = array<i64: -1, 0, 3>} : "
      "      !pulse.readout_line, !pulse.waveform, !pulse.tone -> "
      "      !pulse.readout_line, !pulse.tone, !pulse.measurement"
      "    simulation.expectation "
      "      <{duration_cycles = 0 : i64, start_cycles = 30 : i64}> "
      "      {number = 4 : i64, operator_name = \"number\", "
      "       simulation.qudits = array<i64: 3>}"
      "    return"
      "  }"
      "}";
  cqp_module module = NULL;
  assert(cqp_module_read(ir, sizeof(ir) - 1, NULL, &module) == CQP_OK);

  size_t op_count = 0;
  uint8_t count_available = 0;
  assert(cqp_module_root_event_count(module, &op_count, &count_available) ==
         CQP_OK);
  assert(count_available == 1 && op_count == 1);

  cqp_site_table sites = {.size = sizeof(sites)};
  assert(cqp_module_site_tree(module, &sites) == CQP_OK);
  assert(sites.row_count == 1 && sites.line_count == 1);
  assert(sites.lines[0].role == CQP_SITE_READOUT_LINE &&
         sites.lines[0].carrier == 3);
  cqp_program_line_table lines = {.size = sizeof(lines)};
  assert(cqp_module_lines(module, &lines) == CQP_OK);
  assert(lines.line_count == 1 && lines.qudits.count == 1);
  assert(lines.lines[0].role == CQP_SITE_READOUT_LINE &&
         lines.lines[0].place == 0 && lines.lines[0].qudits.begin == 0 &&
         lines.lines[0].qudits.count == 1 && lines.qudits.data[0] == 3);
  cqp_buffer_free(lines.storage);
  assert(sites.rows[0].kind == CQP_SITE_TIMED && sites.rows[0].flags == 6 &&
         sites.rows[0].line == 0 && sites.rows[0].tone == 0 &&
         sites.rows[0].start == 10 && sites.rows[0].duration == 20 &&
         sites.rows[0].body_end == 1 && sites.rows[0].subtree_end == 1);
  cqp_buffer_free(sites.storage);

  cqp_site_tone_table tones = {.size =
                                   offsetof(cqp_site_tone_table, tone_amounts)};
  assert(cqp_module_site_tree_with_tones(module, &tones) == CQP_ERR_ABI);
  tones.size = sizeof(tones);
  assert(cqp_module_site_tree_with_tones(module, &tones) == CQP_OK);
  assert(tones.sites.row_count == 1 && tones.sites.rows[0].tone == 0);
  assert(isnan(tones.tone_amounts[0]));
  cqp_buffer_free(tones.sites.storage);

  cqp_timing_table timing = {.size = offsetof(cqp_timing_table, line_lists)};
  assert(cqp_module_timing(module, &timing) == CQP_ERR_ABI);
  timing.size = sizeof(timing);
  assert(cqp_module_timing(module, &timing) == CQP_OK);
  assert(timing.line_count == 1 && timing.lines[0].qudit == 3 &&
         timing.lines[0].latest_end == 30);
  assert(timing.break_count == 0 && timing.loop_count == 0 &&
         timing.reserved_count == 0);
  cqp_buffer_free(timing.storage);

  cqp_buffer places = {0};
  assert(cqp_module_line_places(module, NULL) == CQP_ERR_INVALID_VALUE);
  assert(cqp_module_line_places(module, &places) == CQP_OK);
  assert(places.size == sizeof(int64_t) && places.data);
  assert(((const int64_t *)places.data)[0] == 0);
  cqp_buffer_free(places);

  cqp_buffer detail = {0};
  assert(cqp_module_controller_detail(module, 1, &detail) ==
         CQP_ERR_INVALID_VALUE);
  assert(detail.data == NULL && detail.size == 0);
  assert(cqp_module_controller_detail(module, 0, &detail) == CQP_OK);
  assert(strstr(detail.data, "\"qudit\":3"));
  assert(strstr(detail.data, "\"role\":\"readout\""));
  assert(strstr(detail.data, "\"start_cycles\":10"));
  assert(strstr(detail.data, "\"duration_cycles\":20"));
  cqp_buffer_free(detail);

  cqp_controller_limits limits = {
      .size = offsetof(cqp_controller_limits, max_amplitude),
      .samples_num = 1,
      .samples_den = 1,
      .granule = 1,
      .waveform_samples = -1,
      .max_frequencies_per_line = -1,
      .flags = CQP_LIMIT_MEMORY_ONLY,
  };
  cqp_controller_limit_result report = {.size = sizeof(report)};
  assert(cqp_module_controller_check(module, &limits, &report) == CQP_OK);
  assert(report.violation_count == 0 && report.unresolved_count == 0);
  limits.flags |= CQP_LIMIT_MAX_AMPLITUDE;
  assert(cqp_module_controller_check(module, &limits, &report) == CQP_ERR_ABI);
  limits.size = sizeof(limits);
  limits.max_amplitude = 0.01;
  assert(cqp_module_controller_check(module, &limits, &report) == CQP_OK);
  assert(report.violation_count == 1 && report.unresolved_count == 0);
  assert(strcmp(report.messages.data,
                "line 0 (readout of qudit 3): the readout at 10 peaks at "
                "amplitude 0.05; the controller plays at most 0.01 "
                "(Controller.max_amplitude)") == 0);
  cqp_buffer_free(report.messages);

  cqp_measurement_stop measurement = {.size = sizeof(measurement)};
  assert(cqp_module_next_measurement(module, NULL, 0, &measurement) == CQP_OK);
  assert(measurement.found == 1 && measurement.index == 0 &&
         measurement.qudit == 3);
  assert(measurement.iteration.size == sizeof(cqp_span_i64));
  assert(measurement.iteration.count == 0 && measurement.kernel_number == 7);
  assert(measurement.kernel_iteration.count == 1 &&
         measurement.kernel_iteration.data[0] == 3);
  assert(measurement.start_ns == 5.0 && measurement.end_ns == 15.0);
  cqp_buffer_free(measurement.storage);

  const int64_t bad[] = {1, 0};
  const cqp_span_i64 bad_entry = {sizeof(bad_entry), bad, 2};
  assert(cqp_module_next_measurement(module, &bad_entry, 1, &measurement) ==
         CQP_ERR_INVALID_VALUE);
  assert(!measurement.found && !measurement.storage.data);
  const int64_t answered[] = {0, 1};
  cqp_span_i64 path = {sizeof(path) - 1, answered, 2};
  assert(cqp_module_next_measurement(module, &path, 1, &measurement) ==
         CQP_ERR_ABI);
  path.size = sizeof(path);
  assert(cqp_module_next_measurement(module, &path, 1, &measurement) == CQP_OK);
  assert(!measurement.found && !measurement.storage.data);

  cqp_readout_signal_table signals = {.size = sizeof(signals)};
  assert(cqp_module_readout_signals(module, &path, 1, &signals) == CQP_OK);
  assert(signals.count == 1);
  const cqp_readout_signal *signal = signals.signals;
  assert(signal->readout_index == 0 && signal->qudit == 3);
  assert(signal->start_cycles == 10 && signal->window_cycles == 20);
  assert(signal->frequency_hz == 7.0e9 &&
         signal->initial_frequency_hz == 7.0e9);
  assert(signal->peak_amplitude == 0.05 && !signal->acquisition);
  assert(signal->weights.size == sizeof(cqp_span_complex_f64));
  assert(signal->offset_cycles == 0 && signal->weights.count == 0);
  assert(signal->envelope.count == 20);
  assert(signal->envelope.data[0].real == 0.05 &&
         signal->envelope.data[19].imaginary == 0.0);
  cqp_buffer_free(signals.storage);

  cqp_classical_call_iq_stop call = {.size = sizeof(call)};
  cqp_classical_call_stop plain_call = {.size = sizeof(plain_call)};
  assert(cqp_module_next_classical_call(module, &path, 1, &plain_call) ==
         CQP_OK);
  assert(!plain_call.found && plain_call.storage.data == NULL);
  assert(cqp_module_next_classical_call_iq(module, &path, 1, &call) == CQP_OK);
  assert(!call.call.found && !call.call.storage.data && !call.iq_count);

  const size_t legacy = offsetof(cqp_classical_call_iq_stop, timing);
  unsigned char timing_canary[sizeof(call.timing)];
  memset(timing_canary, 0x5a, sizeof(timing_canary));
  memcpy(&call.timing, timing_canary, sizeof(timing_canary));
  call.size = legacy + 1;
  assert(cqp_module_next_classical_call_iq(module, &path, 1, &call) == CQP_OK);
  assert(call.size == legacy + 1 && !call.call.found && !call.iq_count);
  assert(memcmp(&call.timing, timing_canary, sizeof(timing_canary)) == 0);

  call.size = legacy;
  assert(cqp_module_next_emulation_call(module, &path, 1, &call) ==
         CQP_ERR_ABI);
  assert(memcmp(&call.timing, timing_canary, sizeof(timing_canary)) == 0);
  struct {
    cqp_classical_call_iq_stop call;
    unsigned char tail[8];
  } extended = {.call = {.size = sizeof(extended)}};
  memset(extended.tail, 0x5a, sizeof(extended.tail));
  assert(cqp_module_next_emulation_call(module, &path, 1, &extended.call) ==
         CQP_OK);
  assert(extended.call.size == sizeof(extended) && !extended.call.call.found);
  assert(!extended.call.call.storage.data && !extended.call.iq_count);
  assert(memcmp(extended.tail, timing_canary, sizeof(extended.tail)) == 0);
  cqp_module bound = NULL;
  cqp_span_f64 empty = {0};
  assert(cqp_module_bind_emulation_call(module, 0, empty, -1.0, &bound) ==
         CQP_ERR_INVALID_VALUE);
  assert(!bound);

  cqp_classical_report classical = {.size = 0};
  assert(cqp_module_classical_report(module, empty, &classical) == CQP_ERR_ABI);
  classical.size = sizeof(classical);
  assert(cqp_module_classical_report(module, empty, &classical) == CQP_OK);
  assert(!classical.count && !classical.storage.data);
  assert(classical.iterations.size == sizeof(cqp_span_i64));
  const double invalid_depletion = -1.0;
  cqp_span_f64 depletion = {sizeof(depletion) + 1, &invalid_depletion, 1};
  assert(cqp_module_classical_report(module, depletion, &classical) ==
         CQP_ERR_ABI);
  depletion.size = sizeof(depletion);
  assert(cqp_module_classical_report(module, depletion, &classical) ==
         CQP_ERR_INVALID_VALUE);
  assert(cqp_module_classical_report(module,
                                     (cqp_span_f64){sizeof(depletion), NULL, 1},
                                     &classical) == CQP_ERR_INVALID_VALUE);
  assert(cqp_module_classical_report(
             module,
             (cqp_span_f64){sizeof(depletion), &invalid_depletion, SIZE_MAX},
             &classical) == CQP_ERR_INVALID_VALUE);
  const double *unaligned = (const double *)((uintptr_t)&invalid_depletion + 1);
  assert(cqp_module_classical_report(
             module, (cqp_span_f64){sizeof(depletion), unaligned, 1},
             &classical) == CQP_ERR_INVALID_VALUE);

  cqp_expectation_stop_table expectations = {.size = sizeof(expectations)};
  assert(cqp_module_expectation_stops(module, &expectations) == CQP_OK);
  cqp_module_free(module);
  assert(expectations.clock_ghz == 2.0 && expectations.count == 1);
  const cqp_expectation_stop *expectation = expectations.stops;
  assert(expectation->number == 4 && expectation->readouts_before == 1);
  assert(expectation->operator_name_size == 6 &&
         strcmp(expectation->operator_name, "number") == 0);
  assert(expectation->qudits.count == 1 && expectation->qudits.data[0] == 3);
  assert(expectation->start_cycles == 30);
  cqp_buffer_free(expectations.storage);
}

static void check_acquisition_windows(void) {
  const char ir[] =
      "module attributes {pulse.qudit_count = 4 : i64} {"
      "  func.func @main() {"
      "    %q = pulse.qudit_alloc {qudit = 3 : i64} : !pulse.qudit"
      "    %line, %tone = pulse.get_readout_line %q {frequency_hz = 7.0e9 : "
      "f64}"
      "      : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)"
      "    %duration = arith.constant 16 : i64"
      "    %length = arith.constant 8 : i64"
      "    %early = arith.constant 4 : i64"
      "    %late = arith.constant 20 : i64"
      "    %zero = arith.constant 0.0 : f64"
      "    %one = arith.constant 1.0 : f64"
      "    %amp = arith.constant 0.1 : f64"
      "    %wave = pulse.square %duration, %amp, %zero :"
      "      i64, f64, f64 -> !pulse.waveform"
      "    %weights = pulse.square %length, %one, %zero :"
      "      i64, f64, f64 -> !pulse.waveform"
      "    %line2, %tone2, %probe = pulse.probe %line, %wave, %tone"
      "      <{duration_cycles = 16 : i64, start_cycles = 10 : i64}> :"
      "      !pulse.readout_line, !pulse.waveform, !pulse.tone ->"
      "      !pulse.readout_line, !pulse.tone, !pulse.probe"
      "    %m1 = pulse.acquire %probe, %early, %weights,"
      "      levels(%zero, %zero, %zero, %one, %zero, %zero) :"
      "      i64 -> !pulse.measurement"
      "    %m2 = pulse.acquire %probe, %late, %weights,"
      "      levels(%zero, %zero, %zero, %one, %zero, %zero) :"
      "      i64 -> !pulse.measurement"
      "    return"
      "  }"
      "}";
  cqp_module module = NULL;
  assert(cqp_module_read(ir, sizeof(ir) - 1, NULL, &module) == CQP_OK);
  cqp_acquisition_window_table windows = {0};
  assert(cqp_module_acquisition_windows(module, &windows) == CQP_ERR_ABI);
  windows.size = sizeof(windows);
  assert(cqp_module_acquisition_windows(module, &windows) == CQP_OK);
  cqp_module_free(module);

  assert(windows.window_count == 2 && windows.round_count == 0);
  assert(windows.windows[0].qudit == 3 && windows.windows[0].end == 22);
  assert(windows.windows[1].qudit == 3 && windows.windows[1].end == 38);
  cqp_buffer_free(windows.storage);
}

static void check_unclocked_alignment(void) {
  const char ir[] =
      "module attributes {pulse.qudit_count = 1 : i64} {"
      "  func.func @main() {"
      "    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit"
      "    %d, %td = pulse.get_drive_line %q {frequency_hz = 5.0e9 : f64} : "
      "      (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)"
      "    %r, %tr = pulse.get_readout_line %q {frequency_hz = 7.0e9 : f64} : "
      "      (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)"
      "    %sync:2 = pulse.sync %d, %r : !pulse.drive_line, !pulse.readout_line"
      "      -> !pulse.drive_line, !pulse.readout_line"
      "    %duration = arith.constant 20 : i64"
      "    %amp = arith.constant 5.0e-2 : f64"
      "    %zero = arith.constant 0.0 : f64"
      "    %wave = pulse.square %duration, %amp, %zero : "
      "      i64, f64, f64 -> !pulse.waveform"
      "    %d2, %td2 = pulse.drive %sync#0, %wave, %td : "
      "      !pulse.drive_line, !pulse.waveform, !pulse.tone -> "
      "      !pulse.drive_line, !pulse.tone"
      "    %r2, %tr2, %read = pulse.readout %sync#1, %wave, %tr, iq : "
      "      !pulse.readout_line, !pulse.waveform, !pulse.tone -> "
      "      !pulse.readout_line, !pulse.tone, !pulse.measurement"
      "    return"
      "  }"
      "}";
  cqp_module module = NULL;
  assert(cqp_module_read(ir, sizeof(ir) - 1, NULL, &module) == CQP_OK);
  cqp_control_line_input lines[] = {
      {.size = sizeof(cqp_control_line_input),
       .kind = CQP_CONTROL_LINE_DRIVE,
       .qudit = 0,
       .owner = 0},
      {.size = sizeof(cqp_control_line_input),
       .kind = CQP_CONTROL_LINE_READOUT,
       .qudit = 0,
       .owner = 1},
  };
  const cqp_control_controller_input controller = {
      .size = sizeof(controller),
      .grid_cycles = 1,
      .clock_ratio_numerator = 1,
      .clock_ratio_denominator = 1,
      .start_uncertainty_cycles = 1,
  };
  cqp_control_controller_input controllers[] = {controller, controller};
  const int64_t strict[] = {0, 0};
  cqp_control_system_input facts = {
      .size =
          offsetof(cqp_control_system_input, unclocked_alignment_tolerances),
      .version = CQP_CONTROL_SYSTEM_INPUT_VERSION,
      .clock_ghz = 2.0,
      .max_duration_cycles = -1,
      .lines = lines,
      .line_count = 2,
      .controllers = controllers,
      .controller_count = 2,
      .unclocked_alignment_tolerances = {sizeof(cqp_span_i64), strict, 2},
  };
  lines[1].size--;
  assert(cqp_control_system_attributes(module, &facts) == CQP_ERR_ABI);
  lines[1].size = sizeof(lines[1]);
  controllers[1].size++;
  assert(cqp_control_system_attributes(module, &facts) == CQP_ERR_ABI);
  controllers[1].size = sizeof(controllers[1]);
  const cqp_control_peer_input peer = {.size = sizeof(peer) - 1,
                                       .controller = 1};
  controllers[0].peers = &peer;
  controllers[0].peer_count = 1;
  assert(cqp_control_system_attributes(module, &facts) == CQP_ERR_ABI);
  controllers[0].peer_count = 0;

  const cqp_control_program_limit_input limit = {.size = sizeof(limit) - 1};
  facts.program_limits = &limit;
  facts.program_limit_count = 1;
  assert(cqp_control_system_attributes(module, &facts) == CQP_ERR_ABI);
  facts.program_limit_count = 0;
  cqp_control_link_input link = {.size = sizeof(link) + 1};
  facts.links = &link;
  facts.link_count = 1;
  assert(cqp_control_system_attributes(module, &facts) == CQP_ERR_ABI);
  link.size = sizeof(link);
  link.name.length = 1;
  assert(cqp_control_system_attributes(module, &facts) == CQP_ERR_ABI);
  facts.link_count = 0;

  cqp_control_system_input *prefix = copy_input_prefix(&facts, facts.size);
  assert(cqp_control_system_attributes(module, prefix) == CQP_OK);
  free(prefix);
  cqp_schedule_options schedule = {.size = sizeof(schedule),
                                   .policy = "alap",
                                   .max_drives = 2,
                                   .max_readouts = 2};
  assert(cqp_module_schedule(module, &schedule) == CQP_OK);
  // A caller with the older input size has no alignment policy.
  assert(cqp_module_check_program_limits(module, 0) == CQP_OK);

  // A partial optional span does not enable alignment checking.
  facts.unclocked_alignment_tolerances.size--;
  facts.size += sizeof(facts.unclocked_alignment_tolerances) - 1;
  prefix = copy_input_prefix(&facts, facts.size);
  assert(cqp_control_system_attributes(module, prefix) == CQP_OK);
  free(prefix);
  assert(cqp_module_check_program_limits(module, 0) == CQP_OK);

  facts.size = sizeof(facts);
  assert(cqp_control_system_attributes(module, &facts) == CQP_ERR_ABI);
  facts.unclocked_alignment_tolerances.size = sizeof(cqp_span_i64);
  assert(cqp_control_system_attributes(module, &facts) == CQP_OK);
  assert(cqp_module_check_program_limits(module, 0) ==
         CQP_ERR_CONTROLLER_LIMIT);
  assert(cqp_last_error()->code == CQP_CODE_CONTROL_SYSTEM);
  assert(strstr(cqp_last_error()->message, "controllers[0]: the sync at 0") !=
         NULL);
  assert(strstr(cqp_last_error()->message, "\ncontrollers[1]: the sync at 0") !=
         NULL);
  assert(strstr(cqp_last_error()->message, "reference_clock_ghz") != NULL);
  assert(strstr(cqp_last_error()->message, "alignment_tolerance_cycles to 1") !=
         NULL);
  const int64_t tolerant[] = {1, 1};
  facts.unclocked_alignment_tolerances =
      (cqp_span_i64){sizeof(cqp_span_i64), tolerant, 2};
  assert(cqp_control_system_attributes(module, &facts) == CQP_OK);
  assert(cqp_module_check_program_limits(module, 0) == CQP_OK);
  facts.unclocked_alignment_tolerances = (cqp_span_i64){0};
  assert(cqp_control_system_attributes(module, &facts) == CQP_OK);
  assert(cqp_module_check_program_limits(module, 0) == CQP_OK);
  cqp_module_free(module);
}

static void check_readout_result_starts(cqp_module module,
                                        int64_t expected_drive_start) {
  cqp_detail_table detail = {.size = sizeof(detail)};
  assert(cqp_module_detail(module, 0, &detail) == CQP_OK);
  int64_t starts[] = {-1, -1};
  for (size_t event = 0; event < detail.count; ++event) {
    int64_t id = detail.operation_ids[event];
    if (id >= 0) {
      assert(id < 2 && starts[id] == -1 && (detail.present[event] & 1));
      starts[id] = detail.starts[event];
    }
  }
  assert(starts[0] == 0 && starts[1] == expected_drive_start);
  cqp_buffer_free(detail.storage);
}

static void check_readout_result_waits(cqp_module source) {
  const cqp_schedule_options schedule = {.size = sizeof(schedule),
                                         .policy = "asap"};
  cqp_module numbered = NULL, delayed = NULL;
  assert(cqp_module_with_result_waits(source, NULL, 0, &numbered) == CQP_OK);
  assert(cqp_module_schedule(numbered, &schedule) == CQP_OK);
  check_readout_result_starts(numbered, 20);

  cqp_result_wait wait = {.size = sizeof(wait) - 1,
                          .readout_operation = 1,
                          .line_kind = CQP_RESULT_WAIT_DRIVE,
                          .qudit = 1,
                          .cycles = 105};
  assert(cqp_module_with_result_waits(source, &wait, 1, &delayed) ==
         CQP_ERR_ABI);
  wait.size = sizeof(wait);
  assert(cqp_module_with_result_waits(source, &wait, 1, &delayed) ==
         CQP_ERR_INVALID_VALUE);
  assert(delayed == NULL);
  wait.readout_operation = 0;
  wait.cycles = INT64_MAX;
  assert(cqp_module_with_result_waits(source, &wait, 1, &delayed) ==
         CQP_ERR_INVALID_VALUE);
  assert(delayed == NULL);
  wait.cycles = 105;
  assert(cqp_module_with_result_waits(source, &wait, 1, &delayed) == CQP_OK);
  assert(cqp_module_schedule(delayed, &schedule) == CQP_OK);
  check_readout_result_starts(delayed, 125);
  cqp_module_free(delayed);
  cqp_module_free(numbered);
}

static void check_instruction_detail(void) {
  const char ir[] =
      "module attributes {pulse.qudit_count = 1 : i64} {"
      "  func.func @main() {"
      "    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit"
      "    %d, %t = pulse.get_drive_line %q {frequency_hz = 5.0e9 : f64} :"
      "      (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)"
      "    %zero = arith.constant 0 : index"
      "    %one = arith.constant 1 : index"
      "    %trips = arith.constant 66 : index"
      "    %duration = arith.constant 8 : i64"
      "    %amp = arith.constant 1.0e-1 : f64"
      "    %imag = arith.constant 0.0 : f64"
      "    %wave = pulse.square %duration, %amp, %imag :"
      "      i64, f64, f64 -> !pulse.waveform"
      "    %final:2 = scf.for %i = %zero to %trips step %one"
      "      iter_args(%line = %d, %tone = %t) -> (!pulse.drive_line, "
      "!pulse.tone) {"
      "      %next, %tone2 = pulse.drive %line, %wave, %tone :"
      "        !pulse.drive_line, !pulse.waveform, !pulse.tone ->"
      "        !pulse.drive_line, !pulse.tone"
      "      scf.yield %next, %tone2 : !pulse.drive_line, !pulse.tone"
      "    }"
      "    return"
      "  }"
      "}";
  cqp_module module = NULL;
  assert(cqp_module_read(ir, sizeof(ir) - 1, NULL, &module) == CQP_OK);
  const cqp_schedule_options schedule = {.size = sizeof(schedule),
                                         .policy = "alap",
                                         .max_drives = 1,
                                         .max_readouts = 1};
  assert(cqp_module_schedule(module, &schedule) == CQP_OK);

  cqp_detail_table detail = {.size = sizeof(detail)};
  assert(cqp_module_detail(module, CQP_DETAIL_INSTRUCTIONS, &detail) == CQP_OK);
  assert(detail.count == 2 && detail.loop_count == 1);
  assert(detail.loops[0].event == 0 && detail.loops[0].trips == 66);
  assert(detail.loops[0].first_iteration == 0 &&
         detail.loops[0].body_count == 1);
  assert(detail.waveform_count == 0 && detail.acquisition_count == 0);
  cqp_buffer_free(detail.storage);

  const cqp_detail_loop canary = {0};
  detail.size = offsetof(cqp_detail_table, loops);
  detail.loops = &canary;
  detail.loop_count = SIZE_MAX;
  assert(cqp_module_detail(module, CQP_DETAIL_ROLLED_LOOPS, &detail) == CQP_OK);
  assert(detail.count == 2 && detail.waveform_count == 1);
  assert(detail.loops == &canary && detail.loop_count == SIZE_MAX);
  cqp_buffer_free(detail.storage);
  assert(cqp_module_detail(module, CQP_DETAIL_INSTRUCTIONS, &detail) ==
         CQP_ERR_ABI);
  assert(detail.storage.data == NULL);
  assert(detail.loops == &canary && detail.loop_count == SIZE_MAX);

  const size_t loops_end =
      offsetof(cqp_detail_table, loop_count) + sizeof(detail.loop_count);
  unsigned char *bytes = (unsigned char *)&detail;
  detail.size = loops_end - 1;
  bytes[detail.size] = 0x5a;
  assert(cqp_module_detail(module, CQP_DETAIL_ROLLED_LOOPS, &detail) == CQP_OK);
  assert(bytes[loops_end - 1] == 0x5a);
  cqp_buffer_free(detail.storage);
  assert(cqp_module_detail(module, CQP_DETAIL_INSTRUCTIONS, &detail) ==
         CQP_ERR_ABI);
  assert(detail.storage.data == NULL && bytes[loops_end - 1] == 0x5a);

  const cqp_detail_timed_repeat repeat_canary = {0};
  detail.size = offsetof(cqp_detail_table, timed_repeats);
  detail.timed_repeats = &repeat_canary;
  detail.timed_repeat_count = SIZE_MAX;
  assert(cqp_module_detail(module, CQP_DETAIL_INSTRUCTIONS, &detail) == CQP_OK);
  assert(detail.loop_count == 1);
  cqp_buffer_free(detail.storage);
  assert(cqp_module_detail(module, CQP_DETAIL_TIMED_CHECK, &detail) ==
         CQP_ERR_ABI);
  assert(detail.storage.data == NULL);
  assert(detail.timed_repeats == &repeat_canary &&
         detail.timed_repeat_count == SIZE_MAX);

  detail.size = sizeof(detail);
  assert(cqp_module_detail(module, CQP_DETAIL_TIMED_REPEATS, &detail) ==
         CQP_ERR_INVALID_VALUE);
  assert(cqp_module_detail(
             module, CQP_DETAIL_TIMED_CHECK | CQP_DETAIL_TIMED_LINE_PERIODS,
             &detail) == CQP_ERR_INVALID_VALUE);
  assert(cqp_module_detail(module,
                           CQP_DETAIL_TIMED_CHECK | CQP_DETAIL_INSTRUCTIONS,
                           &detail) == CQP_ERR_INVALID_VALUE);
  assert(cqp_module_detail(module, CQP_DETAIL_TIMED_CHECK, &detail) == CQP_OK);
  assert(detail.count == 66 && detail.timed_repeat_count == 0);
  cqp_buffer_free(detail.storage);

  assert(cqp_module_detail(module,
                           CQP_DETAIL_TIMED_CHECK | CQP_DETAIL_TIMED_REPEATS,
                           &detail) == CQP_OK);
  cqp_module_free(module);
  assert(detail.count == 3 && detail.timed_repeat_count == 1);
  assert(detail.timed_repeats[0].begin == 2 &&
         detail.timed_repeats[0].end == 3);
  assert(detail.timed_repeats[0].copies == 64 &&
         detail.timed_repeats[0].period_cycles == 8);
  assert(detail.timed_repeats[0].iteration_depth == 0 &&
         detail.timed_repeats[0].branch_stride == 0);
  assert(detail.timed_line_period_count == 0 && detail.waveform_count == 0);
  cqp_buffer_free(detail.storage);
}

static void check_outcome_forwarding(void) {
  const char ir[] =
      "module attributes {pulse.qudit_count = 2 : i64} {"
      "  func.func @main() {"
      "    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit"
      "    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit"
      "    %r, %tr = pulse.get_readout_line %q0 {frequency_hz = 7.0e9 : f64} : "
      "      (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)"
      "    %d, %td = pulse.get_drive_line %q1 {frequency_hz = 5.0e9 : f64} : "
      "      (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)"
      "    %duration = arith.constant 20 : i64"
      "    %amp = arith.constant 5.0e-2 : f64"
      "    %zero = arith.constant 0.0 : f64"
      "    %wave = pulse.square %duration, %amp, %zero : "
      "      i64, f64, f64 -> !pulse.waveform"
      "    %r2, %tr2, %read = pulse.readout %r, %wave, %tr, iq : "
      "      !pulse.readout_line, !pulse.waveform, !pulse.tone -> "
      "      !pulse.readout_line, !pulse.tone, !pulse.measurement"
      "    %sync:2 = pulse.sync %r2, %d : !pulse.readout_line, "
      "!pulse.drive_line"
      "      -> !pulse.readout_line, !pulse.drive_line"
      "    %set = pulse.is_set %read : !pulse.measurement -> i1"
      "    %out:2 = scf.if %set -> (!pulse.drive_line, !pulse.tone) {"
      "      %d2, %td2 = pulse.drive %sync#1, %wave, %td : "
      "        !pulse.drive_line, !pulse.waveform, !pulse.tone -> "
      "        !pulse.drive_line, !pulse.tone"
      "      scf.yield %d2, %td2 : !pulse.drive_line, !pulse.tone"
      "    } else {"
      "      scf.yield %sync#1, %td : !pulse.drive_line, !pulse.tone"
      "    }"
      "    return"
      "  }"
      "}";
  cqp_module module = NULL;
  assert(cqp_module_read(ir, sizeof(ir) - 1, NULL, &module) == CQP_OK);
  check_readout_result_waits(module);
  cqp_control_line_input lines[] = {
      {.size = sizeof(cqp_control_line_input),
       .kind = CQP_CONTROL_LINE_READOUT,
       .qudit = 0,
       .owner = 0},
      {.size = sizeof(cqp_control_line_input),
       .kind = CQP_CONTROL_LINE_DRIVE,
       .qudit = 1,
       .owner = 1},
  };
  const cqp_control_controller_input controller = {
      .size = sizeof(controller),
      .grid_cycles = 1,
      .clock_ratio_numerator = 1,
      .clock_ratio_denominator = 1,
      .feedback_latency_cycles = 80,
      .peer_latency_cycles = 40,
      .flags = CQP_CONTROL_PEER_LATENCY_STATED,
  };
  const cqp_control_controller_input controllers[] = {controller, controller};
  const cqp_control_system_input target = {
      .size = sizeof(target),
      .version = CQP_CONTROL_SYSTEM_INPUT_VERSION,
      .clock_ghz = 1.0,
      .max_duration_cycles = -1,
      .lines = lines,
      .line_count = 2,
      .controllers = controllers,
      .controller_count = 2,
  };
  assert(cqp_control_system_attributes(module, &target) == CQP_OK);
  const cqp_schedule_options schedule = {.size = sizeof(schedule),
                                         .policy = "alap",
                                         .max_drives = 2,
                                         .max_readouts = 2};
  assert(cqp_module_schedule(module, &schedule) == CQP_OK);
  assert(cqp_module_check_program_limits(module, 0) == CQP_OK);

  const char reader[] = "controllers[0] (reader)";
  cqp_control_outcome_forwarding_refusal_input row = {
      .size = sizeof(row),
      .controller = 0,
      .name = {sizeof(cqp_control_text), reader, sizeof(reader) - 1},
  };
  cqp_control_capabilities_input capabilities = {
      .size = sizeof(capabilities),
      .outcome_forwarding_refusals = &row,
      .outcome_forwarding_refusal_count = 1,
  };
  row.size--;
  assert(cqp_control_system_attributes_with_capabilities(
             module, &target, &capabilities) == CQP_ERR_ABI);
  assert(cqp_module_check_program_limits(module, 0) == CQP_OK);
  row.size = sizeof(row);
  assert(cqp_control_system_attributes_with_capabilities(
             module, &target, &capabilities) == CQP_OK);
  assert(cqp_module_check_program_limits(module, 0) ==
         CQP_ERR_CONTROLLER_LIMIT);
  const cqp_error *error = cqp_last_error();
  assert(error->code == CQP_CODE_CONTROLLER_LIMIT);
  assert(strstr(error->message, "controllers[0] (reader): the readout") !=
         NULL);
  assert(strstr(error->message, "at cycle 0 needs 'forward_outcome'") != NULL);

  // A receiving controller can act on a remote outcome without forwarding it.
  row.controller = 1;
  assert(cqp_control_system_attributes_with_capabilities(
             module, &target, &capabilities) == CQP_OK);
  assert(cqp_module_check_program_limits(module, 0) == CQP_OK);

  // An invalid replacement leaves the current control system intact.
  row.controller = 2;
  assert(cqp_control_system_attributes_with_capabilities(
             module, &target, &capabilities) == CQP_ERR_INVALID_VALUE);
  assert(cqp_module_check_program_limits(module, 0) == CQP_OK);

  // The source needs no forwarding capability when the branch stays local.
  row.controller = 0;
  row.name = (cqp_control_text){0};
  lines[1].owner = 0;
  assert(cqp_control_system_attributes_with_capabilities(
             module, &target, &capabilities) == CQP_OK);
  assert(cqp_module_check_program_limits(module, 0) == CQP_OK);
  cqp_module_free(module);
}

static void check_loaded_arguments(void) {
  const char input[] = "module attributes {pulse.param_names = [\"alpha\", "
                       "\"width\", \"shape\"]} { "
                       "func.func @pick(%a: f64, %q: !pulse.qudit, %n: i64, "
                       "%shape: !pulse.waveform) { return } }";
  const double samples[] = {0.25, 0.5};
  cqp_load_value values[] = {
      {.size = sizeof(cqp_load_value),
       .name = {sizeof(cqp_load_text), "shape", 5},
       .kind = CQP_LOAD_WAVEFORM,
       .samples = {sizeof(cqp_span_f64), samples, 2}},
      {.size = sizeof(cqp_load_value),
       .name = {sizeof(cqp_load_text), "width", 5},
       .kind = CQP_LOAD_INTEGER,
       .integer = 16},
      {.size = sizeof(cqp_load_value),
       .name = {sizeof(cqp_load_text), "alpha", 5},
       .kind = CQP_LOAD_FLOAT,
       .floating = 0.25},
  };
  cqp_load_options options = {
      .size = sizeof(options),
      .version = CQP_LOAD_OPTIONS_VERSION,
      .entry = {sizeof(cqp_load_text), "pick", 4},
      .clock_ghz = 2.0,
      .qudit_count = 1,
      .schedule = {sizeof(cqp_load_text), "asap", 4},
      .values = values,
      .value_count = 3,
  };
  cqp_module source = NULL, loaded = NULL, rejected = NULL;
  cqp_module rejected_span = NULL;
  cqp_load_definition definition = {.size = sizeof(definition) - 1};
  const cqp_load_qudit_lines line = {.size = sizeof(line) + 1, .drive = 2};
  cqp_read_options read = {
      .size = sizeof(read),
      .version = CQP_LOAD_OPTIONS_VERSION,
      .definitions = &definition,
      .definition_count = 1,
      .lines = &line,
  };
  assert(cqp_module_read(input, sizeof(input) - 1, &read, &source) ==
         CQP_ERR_ABI);
  assert(cqp_check_calibration_definition(&definition, 2.0) == CQP_ERR_ABI);
  cqp_buffer signature = {0};
  assert(cqp_calibration_definition_signature(&definition, NULL, 0,
                                              &signature) == CQP_ERR_ABI);
  definition.size = sizeof(definition);
  assert(cqp_calibration_definition_signature(&definition, &line, 1,
                                              &signature) == CQP_ERR_ABI);
  assert(!signature.data && !signature.size);
  read.definition_count = 0;
  read.line_count = 1;
  assert(cqp_module_read(input, sizeof(input) - 1, &read, &source) ==
         CQP_ERR_ABI);
  assert(source == NULL);

  assert(cqp_module_read(input, sizeof(input) - 1, NULL, &source) == CQP_OK);
  const cqp_read_options short_replacement = {.size = sizeof(size_t)};
  assert(cqp_module_resolve_definitions(source, &short_replacement) ==
         CQP_ERR_ABI);
  loaded = source;
  assert(cqp_module_swap_definitions(source, &short_replacement, 2.0,
                                     &loaded) == CQP_ERR_ABI);
  assert(loaded == NULL);
  options.entry.size--;
  assert(cqp_module_load_function(source, &options, &loaded, NULL) ==
         CQP_ERR_ABI);
  options.entry.size = sizeof(options.entry);
  values[2].size++;
  assert(cqp_module_load_function(source, &options, &loaded, NULL) ==
         CQP_ERR_ABI);
  values[2].size = sizeof(values[2]);
  const cqp_load_latency latency = {.size = sizeof(latency) - 1};
  options.latencies = &latency;
  options.latency_count = 1;
  assert(cqp_module_load_function(source, &options, &loaded, NULL) ==
         CQP_ERR_ABI);
  options.latency_count = 0;
  const cqp_load_dispatch_key key = {.size = sizeof(key) + 1};
  options.dispatch_keys = &key;
  options.dispatch_key_count = 1;
  assert(cqp_module_load_function(source, &options, &loaded, NULL) ==
         CQP_ERR_ABI);
  options.dispatch_key_count = 0;
  const cqp_load_link_id link = {.size = sizeof(link) - 1};
  options.link_ids = &link;
  options.link_id_count = 1;
  assert(cqp_module_load_function(source, &options, &loaded, NULL) ==
         CQP_ERR_ABI);
  assert(loaded == NULL);
  options.link_id_count = 0;
  _Alignas(double) char unaligned_samples[sizeof(samples) + 1] = {0};
  const double *misaligned_samples =
      (const double *)((uintptr_t)unaligned_samples + 1);
  values[0].samples.data = misaligned_samples;
  assert(cqp_module_load_function(source, &options, &loaded, NULL) ==
         CQP_ERR_INVALID_VALUE);
  assert(loaded == NULL && strstr(cqp_last_error()->message, "samples"));
  values[0].samples.data = samples;
  assert(cqp_module_load_function(source, &options, &loaded, NULL) == CQP_OK);
  assert(cqp_module_load_function(source, &options, &rejected, NULL) == CQP_OK);
  assert(cqp_module_load_function(source, &options, &rejected_span, NULL) ==
         CQP_OK);
  cqp_module_free(source);

  cqp_loaded_argument_table arguments = {0};
  assert(cqp_module_loaded_arguments(loaded, &arguments) == CQP_ERR_ABI);
  arguments.size = sizeof(arguments);
  assert(cqp_module_loaded_arguments(loaded, &arguments) == CQP_OK);
  const int64_t carriers[] = {0};
  const double frequencies[] = {5.0e9};
  cqp_qudit_placement placement = {
      .size = sizeof(placement) - 1,
      .carriers = {sizeof(cqp_span_i64), carriers, 1},
      .drive_frequencies_hz = {sizeof(cqp_span_f64), frequencies, 1},
  };
  cqp_module placed = NULL;
  assert(cqp_module_place_qudits(loaded, &placement, &placed) == CQP_ERR_ABI);
  assert(placed == NULL);
  assert(cqp_module_place_qudits_owned(&rejected, &placement) == CQP_ERR_ABI);
  assert(rejected == NULL);
  placement.size = sizeof(placement);
  placement.carriers.size++;
  assert(cqp_module_place_qudits_owned(&rejected_span, &placement) ==
         CQP_ERR_ABI);
  assert(rejected_span == NULL);
  placement.carriers.size--;
  assert(cqp_module_place_qudits(loaded, &placement, &placed) == CQP_OK);
  struct {
    cqp_qudit_placement prefix;
    uint64_t tail;
  } extended = {.prefix = placement, .tail = UINT64_MAX};
  extended.prefix.size = sizeof(extended);
  assert(cqp_module_place_qudits_owned(&loaded, &extended.prefix) == CQP_OK);
  assert(extended.tail == UINT64_MAX);
  cqp_buffer borrowed_ir = {0}, owned_ir = {0};
  assert(cqp_module_print(placed, CQP_IR_PULSE, &borrowed_ir) == CQP_OK);
  assert(cqp_module_print(loaded, CQP_IR_PULSE, &owned_ir) == CQP_OK);
  assert(borrowed_ir.size == owned_ir.size);
  assert(memcmp(borrowed_ir.data, owned_ir.data, owned_ir.size) == 0);
  cqp_buffer_free(borrowed_ir);
  cqp_buffer_free(owned_ir);
  cqp_module_free(loaded);
  assert(arguments.count == 2);
  assert(arguments.names[0].kind == CQP_LOAD_FLOAT);
  assert(arguments.names[0].name.size == sizeof(cqp_load_text));
  assert(arguments.names[0].name.length == 5);
  assert(memcmp(arguments.names[0].name.data, "alpha", 5) == 0);
  assert(arguments.names[1].kind == CQP_LOAD_WAVEFORM);
  assert(arguments.names[1].name.size == sizeof(cqp_load_text));
  assert(arguments.names[1].name.length == 5);
  assert(memcmp(arguments.names[1].name.data, "shape", 5) == 0);
  cqp_buffer_free(arguments.storage);
  assert(cqp_module_loaded_arguments(placed, &arguments) == CQP_OK);
  assert(arguments.count == 2 && arguments.names[0].kind == CQP_LOAD_FLOAT);
  cqp_buffer_free(arguments.storage);

  const double numbers[] = {0.75, 0.0};
  const cqp_span_f64 scalars = {sizeof(scalars), numbers, 2};
  const cqp_span_f64 samples_row = {sizeof(samples_row), samples, 2};
  cqp_span_f64 waves[] = {{0}, samples_row};
  cqp_module bound = NULL;
  assert(cqp_module_bind_waveforms(placed, scalars, waves, 1, &bound) ==
         CQP_ERR_INVALID_VALUE);
  waves[1].size--;
  assert(cqp_module_bind_waveforms(placed, scalars, waves, 2, &bound) ==
         CQP_ERR_ABI);
  waves[1] = samples_row;
  waves[1].data = misaligned_samples;
  assert(cqp_module_bind_waveforms(placed, scalars, waves, 2, &bound) ==
         CQP_ERR_INVALID_VALUE);
  assert(bound == NULL &&
         strstr(cqp_last_error()->message, "waveform samples"));
  waves[1] = samples_row;
  waves[0] = samples_row;
  assert(cqp_module_bind_waveforms(placed, scalars, waves, 2, &bound) ==
         CQP_ERR_INVALID_VALUE);
  waves[0] = (cqp_span_f64){0};
  const double invalid[] = {0.25, INFINITY};
  waves[1].data = invalid;
  assert(cqp_module_bind_waveforms(placed, scalars, waves, 2, &bound) ==
         CQP_ERR_INVALID_VALUE);
  waves[1] = (cqp_span_f64){0};
  assert(cqp_module_bind_waveforms(placed, scalars, waves, 2, &bound) ==
         CQP_ERR_INVALID_VALUE);
  assert(bound == NULL);
  waves[1] = samples_row;
  assert(cqp_module_bind_waveforms(placed, scalars, waves, 2, &bound) ==
         CQP_OK);
  assert(cqp_module_print(bound, CQP_IR_PULSE, &owned_ir) == CQP_OK);
  assert(strstr(owned_ir.data, "pulse.custom_samples"));
  assert(strstr(owned_ir.data, "7.500000e-01"));
  cqp_buffer_free(owned_ir);
  cqp_module_free(bound);
  cqp_module_free(placed);
}

static void check_calibration_definitions(void) {
  const char ir[] =
      "module {"
      "  func.func @x(%amp: f64, %q: !pulse.qudit) attributes "
      "      {pulse.schedule_state = #pulse.schedule_state<timed>} {"
      "    %n = arith.constant 40 : i64"
      "    %zero = arith.constant 0.0 : f64"
      "    %d, %t = pulse.get_drive_line %q :"
      "      (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)"
      "    %w = pulse.square %n, %amp, %zero :"
      "      i64, f64, f64 -> !pulse.waveform"
      "    %d1, %t1 = pulse.drive %d, %w, %t"
      "      <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> :"
      "      !pulse.drive_line, !pulse.waveform, !pulse.tone ->"
      "      !pulse.drive_line, !pulse.tone"
      "    return"
      "  }"
      "}";
  const cqp_load_definition definition = {
      .size = sizeof(definition),
      .name = {sizeof(cqp_load_text), "x", 1},
      .module = {sizeof(cqp_load_text), ir, sizeof(ir) - 1},
  };
  assert(cqp_check_calibration_definition(&definition, 0.0) ==
         CQP_ERR_INVALID_VALUE);
  assert(cqp_check_calibration_definition(&definition, 2.0) == CQP_OK);

  cqp_buffer signature = {0};
  cqp_load_qudit_lines lines = {.size = sizeof(lines), .drive = 2};
  assert(cqp_calibration_definition_signature(
             &definition, &lines, 1, &signature) == CQP_ERR_INVALID_VALUE);
  assert(signature.data == NULL && signature.size == 0);
  lines.drive = 1;
  assert(cqp_calibration_definition_signature(&definition, &lines, 1,
                                              &signature) == CQP_OK);
  // The returned byte span is not NUL-terminated.
  char json[256];
  assert(signature.size < sizeof(json));
  memcpy(json, signature.data, signature.size);
  json[signature.size] = '\0';
  cqp_buffer_free(signature);
  assert(strstr(json, "\"values\":[[\"amp\",\"f64\",0]]"));
  assert(strstr(json, "\"qudits\":[[true,false]]"));
  assert(strstr(json, "\"readouts\":0"));
}

static void check_loaded_names(void) {
  const char ir[] =
      "!d = !pulse.drive_line\n"
      "!t = !pulse.tone\n"
      "module attributes {classical.links = {"
      "  \"10\" = {name = \"slow\"}, \"2\" = {name = \"fast\"}}} {"
      "  func.func private @alpha(%d: !d, %t: !t) -> (!d, !t) {"
      "    return %d, %t : !d, !t"
      "  }"
      "  func.func private @beta(%d: !d, %t: !t) -> (!d, !t) {"
      "    return %d, %t : !d, !t"
      "  }"
      "  func.func @main(%q: !pulse.qudit) {"
      "    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)"
      "    %d1, %t1 = pulse.call @beta(%d, %t) : (!d, !t) -> (!d, !t)"
      "    %d2, %t2 = pulse.call @alpha(%d1, %t1) : (!d, !t) -> (!d, !t)"
      "    %d3, %t3 = pulse.call @beta(%d2, %t2) : (!d, !t) -> (!d, !t)"
      "    return"
      "  }"
      "}";
  cqp_module source = NULL;
  assert(cqp_module_read(ir, sizeof(ir) - 1, NULL, &source) == CQP_OK);

  cqp_held_call_table calls = {0};
  assert(cqp_module_held_calls(source, &calls) == CQP_ERR_ABI);
  calls.size = sizeof(calls);
  assert(cqp_module_held_calls(source, &calls) == CQP_OK);
  cqp_link_name_table links = {.size = sizeof(links)};
  assert(cqp_module_link_names(NULL, &links) == CQP_ERR_INVALID_VALUE);
  assert(links.count == 0 && links.storage.data == NULL);
  assert(cqp_module_link_names(source, &links) == CQP_OK);
  cqp_module_free(source);

  assert(calls.count == 2 && calls.names[0].length == 4 &&
         strcmp(calls.names[0].data, "beta") == 0 &&
         calls.names[1].length == 5 &&
         strcmp(calls.names[1].data, "alpha") == 0);
  assert(links.count == 2 && links.names[0].id == 2 && links.names[1].id == 10);
  assert(links.names[0].name.length == 4 &&
         strcmp(links.names[0].name.data, "fast") == 0);
  assert(links.names[1].name.length == 4 &&
         strcmp(links.names[1].name.data, "slow") == 0);
  cqp_buffer_free(calls.storage);
  cqp_buffer_free(links.storage);
}

static void check_classical_declarations(void) {
  const char ir[] =
      "module attributes {pulse.coupling_lines} {"
      "  classical.callable @estimate {"
      "    dispatch_key = 2591041079 : i64, device = 1 : i64,"
      "    args = [\"levels:1\", \"f64\"], results = [\"f64\"],"
      "    latency_min_ns = 200.0 : f64, latency_nominal_ns = 400.0 : f64,"
      "    latency_max_ns = 800.0 : f64, mode = \"timeout\","
      "    timeout_ns = 1000.0 : f64, submit = \"lazy\"}"
      "  classical.callable @random_index {"
      "    dispatch_key = 2231547981 : i64, device = 0 : i64,"
      "    args = [], results = [\"i64\"],"
      "    latency_min_ns = 0.0 : f64, latency_nominal_ns = 0.0 : f64,"
      "    latency_max_ns = 0.0 : f64, mode = \"bounded\", submit = \"eager\"}"
      "  func.func @main(%a: !pulse.qudit, %b: !pulse.qudit) {"
      "    %line = pulse.get_coupling_line %a, %b :"
      "      (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line"
      "    return"
      "  }"
      "}";
  cqp_module source = NULL;
  assert(cqp_module_read(ir, sizeof(ir) - 1, NULL, &source) == CQP_OK);
  cqp_export_options options = {.size = sizeof(options)};
  cqp_buffer emulator = {0};
  assert(cqp_export_emulator(source, &options, -1, &emulator) ==
         CQP_ERR_INVALID_VALUE);
  assert(!emulator.data && !emulator.size);

  cqp_buffer metadata = {0};
  assert(cqp_module_classical_metadata(source, &metadata) ==
         CQP_ERR_INVALID_VALUE);
  assert(!metadata.data && !metadata.size);

  cqp_segment_table segments = {.size = sizeof(segments)};
  assert(cqp_module_segments(source, &segments) == CQP_ERR_UNSUPPORTED);
  assert(segments.count == 0 && segments.storage.data == NULL);

  cqp_classical_declaration_table view = {0};
  assert(cqp_module_classical_declarations(source, &view) == CQP_ERR_ABI);
  view.size = sizeof(view);
  assert(cqp_module_classical_declarations(source, &view) == CQP_OK);
  cqp_module_free(source);

  assert(view.count == 2);
  const cqp_classical_declaration *estimate = &view.declarations[0];
  assert(estimate->name.size == sizeof(cqp_load_text) &&
         estimate->name.length == 8 &&
         strcmp(estimate->name.data, "estimate") == 0);
  assert(estimate->arguments.size == sizeof(cqp_load_text_span));
  assert(estimate->arguments.count == 2 &&
         estimate->arguments.data[0].size == sizeof(cqp_load_text) &&
         strcmp(estimate->arguments.data[0].data, "levels:1") == 0 &&
         strcmp(estimate->arguments.data[1].data, "f64") == 0);
  assert(estimate->results.count == 1 &&
         strcmp(estimate->results.data[0].data, "f64") == 0);
  assert(strcmp(estimate->latency_mode.data, "timeout") == 0 &&
         strcmp(estimate->submission_policy.data, "lazy") == 0);
  const cqp_classical_declaration *random = &view.declarations[1];
  assert(strcmp(random->name.data, "random_index") == 0);
  assert(random->arguments.size == sizeof(cqp_load_text_span));
  assert(random->arguments.count == 0 && !random->arguments.data);
  assert(random->results.count == 1 &&
         strcmp(random->results.data[0].data, "i64") == 0);
  assert(strcmp(random->latency_mode.data, "bounded") == 0 &&
         strcmp(random->submission_policy.data, "eager") == 0);
  cqp_buffer_free(view.storage);
}

static void check_classical_segments(void) {
  const char ir[] =
      "module attributes {pulse.control_system ="
      "    #pulse.control_system<clock_period_fs = 500000>,"
      "  pulse.qudit_count = 2 : i64} {"
      "  classical.callable @waited {args = [\"bits:1\"], device = 0 : i64,"
      "    dispatch_key = 2283663265 : i64, latency_max_ns = 200.0 : f64,"
      "    latency_min_ns = 0.0 : f64, latency_nominal_ns = 200.0 : f64,"
      "    mode = \"blocking\", results = [\"bits:1\"], submit = \"eager\"}"
      "  func.func @main() attributes {"
      "      pulse.schedule_state = #pulse.schedule_state<timed>} {"
      "    %q = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit"
      "    %r, %t = pulse.get_readout_line %q {frequency_hz = 5.1e9 : f64} :"
      "      (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)"
      "    %n = arith.constant 400 : i64"
      "    %a = arith.constant 0.05 : f64"
      "    %z = arith.constant 0.0 : f64"
      "    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform"
      "    %r1, %t1, %m = pulse.readout %r, %w, %t, iq"
      "      <{duration_cycles = 400 : i64, start_cycles = 0 : i64}> :"
      "      !pulse.readout_line, !pulse.waveform, !pulse.tone ->"
      "      !pulse.readout_line, !pulse.tone, !pulse.measurement"
      "    %l = classical.get_link {device = 0 : i64} : !classical.link"
      "    %l1, %f = classical.submit %l, @waited(%m)"
      "      <{duration_cycles = 8 : i64, start_cycles = 400 : i64}>"
      "      {classical.budget_cycles = 416 : i64, classical.device = 0 : i64,"
      "       classical.eager, classical.slots = 64 : i64,"
      "       classical.submit_cycles = 8 : i64} :"
      "      (!pulse.measurement) -> (!classical.link, !classical.future)"
      "    %answer = classical.wait %f, @waited"
      "      <{duration_cycles = 0 : i64, start_cycles = 824 : i64}>"
      "      {classical.blocking, classical.device = 0 : i64} : i1"
      "    return"
      "  }"
      "}";
  cqp_module module = NULL;
  assert(cqp_module_read(ir, sizeof(ir) - 1, NULL, &module) == CQP_OK);
  const cqp_span_f64 short_answer = {.size = sizeof(short_answer) - 1};
  cqp_module bound = module;
  assert(cqp_module_bind_classical_call(module, 0, short_answer, &bound) ==
         CQP_ERR_ABI);
  assert(bound == NULL);
  cqp_segment_table table = {.size = sizeof(table)};
  assert(cqp_module_segments(module, &table) == CQP_OK);

  const cqp_segment canary = {0};
  cqp_detail_table detail = {.size =
                                 offsetof(cqp_detail_table, segment_boundaries),
                             .segment_boundaries = &canary,
                             .segment_boundary_count = SIZE_MAX};
  assert(cqp_module_detail(module, CQP_DETAIL_BOUNDED_REPLAY, &detail) ==
         CQP_ERR_ABI);
  assert(detail.storage.data == NULL && detail.segment_boundaries == &canary &&
         detail.segment_boundary_count == SIZE_MAX);
  assert(cqp_module_detail(module, 0, &detail) == CQP_OK);
  assert(detail.segment_boundaries == &canary &&
         detail.segment_boundary_count == SIZE_MAX);
  cqp_buffer_free(detail.storage);
  detail.size = sizeof(detail);
  assert(cqp_module_detail(module,
                           CQP_DETAIL_BOUNDED_REPLAY | CQP_DETAIL_INSTRUCTIONS,
                           &detail) == CQP_ERR_INVALID_VALUE);
  assert(cqp_module_detail(module, CQP_DETAIL_BOUNDED_REPLAY, &detail) ==
         CQP_OK);

  const cqp_detail_timed_segment_skip skip_canary = {0};
  cqp_detail_table timed = {.size =
                                offsetof(cqp_detail_table, timed_segment_skips),
                            .timed_segment_skips = &skip_canary,
                            .timed_segment_skip_count = SIZE_MAX};
  const uint32_t timed_segments =
      CQP_DETAIL_TIMED_CHECK | CQP_DETAIL_TIMED_SEGMENTS;
  assert(cqp_module_detail(module, timed_segments, &timed) == CQP_ERR_ABI);
  assert(timed.storage.data == NULL &&
         timed.timed_segment_skips == &skip_canary &&
         timed.timed_segment_skip_count == SIZE_MAX);
  assert(cqp_module_detail(module, CQP_DETAIL_TIMED_CHECK, &timed) == CQP_OK);
  assert(timed.segment_boundary_count == 0 &&
         timed.timed_segment_skips == &skip_canary &&
         timed.timed_segment_skip_count == SIZE_MAX);
  cqp_buffer_free(timed.storage);
  // Apply the same checks to an allocation that ends at the old ABI prefix.
  cqp_detail_table *prefix = copy_input_prefix(&timed, timed.size);
  assert(cqp_module_detail(module, timed_segments, prefix) == CQP_ERR_ABI);
  assert(prefix->storage.data == NULL);
  assert(cqp_module_detail(module, CQP_DETAIL_TIMED_CHECK, prefix) == CQP_OK);
  assert(prefix->segment_boundary_count == 0);
  cqp_buffer_free(prefix->storage);
  free(prefix);
  timed.size = sizeof(timed);
  assert(cqp_module_detail(module, CQP_DETAIL_TIMED_SEGMENTS, &timed) ==
         CQP_ERR_INVALID_VALUE);
  assert(cqp_module_detail(module, timed_segments, &timed) == CQP_OK);
  cqp_module_free(module);
  assert(table.count == 1 && table.strings.count == 1);
  const cqp_segment *segment = &table.segments[0];
  assert(segment->kind == 0 && strcmp(table.strings.bytes, "answer") == 0);
  assert(segment->start == 824 && segment->line_or_link == 0 &&
         segment->previous == 0 && segment->lowest == 0 &&
         segment->highest == -1);
  assert(detail.segment_boundary_count == 1 && detail.waveform_count == 0);
  const cqp_segment *replayed = &detail.segment_boundaries[0];
  assert(strcmp(detail.strings.bytes + detail.strings.offsets[replayed->kind],
                "answer") == 0);
  assert(replayed->start == segment->start &&
         replayed->line_or_link == segment->line_or_link &&
         replayed->previous == segment->previous &&
         replayed->lowest == segment->lowest &&
         replayed->highest == segment->highest);
  assert(timed.segment_boundary_count == 1 &&
         timed.timed_segment_skip_count == 0);
  const cqp_segment *timed_boundary = &timed.segment_boundaries[0];
  assert(
      strcmp(timed.strings.bytes + timed.strings.offsets[timed_boundary->kind],
             "answer") == 0);
  assert(timed_boundary->start == segment->start &&
         timed_boundary->line_or_link == segment->line_or_link &&
         timed_boundary->previous == segment->previous &&
         timed_boundary->lowest == segment->lowest &&
         timed_boundary->highest == segment->highest);
  cqp_buffer_free(timed.storage);
  cqp_buffer_free(detail.storage);
  cqp_buffer_free(table.storage);
}

static void check_wire(void) {
  cqp_wire_descriptor arg = {sizeof(arg) - 1, NULL, 3};
  cqp_classical_schema schema = {0};
  schema.size = sizeof(schema);
  assert(cqp_classical_schema_build(&arg, 1, NULL, 0, &schema) == CQP_ERR_ABI);
  arg.size = sizeof(arg);
  arg.data = "f64";
  assert(cqp_classical_schema_build(&arg, 1, &arg, 1, &schema) == CQP_OK);
  assert(schema.args[0].size == sizeof(cqp_wire_type));
  assert(schema.results[0].size == sizeof(cqp_wire_type));
  uint32_t key = 0;
  assert(cqp_dispatch_key("verify", 6, &key) == CQP_OK);

  double value = 1.25, unpacked = 0.0;
  cqp_wire_value field = {sizeof(field), &value, 1};
  cqp_buffer payload = {0};
  schema.args[0].size--;
  assert(cqp_wire_pack_payload(&schema, CQP_WIRE_ARGUMENTS, &field, 1,
                               &payload) == CQP_ERR_ABI);
  schema.args[0].size = sizeof(cqp_wire_type);
  field.size--;
  assert(cqp_wire_pack_payload(&schema, CQP_WIRE_ARGUMENTS, &field, 1,
                               &payload) == CQP_ERR_ABI);
  assert(!payload.data && payload.size == 0);
  field.size = sizeof(field) + 1;
  assert(cqp_wire_pack_payload(&schema, CQP_WIRE_ARGUMENTS, &field, 1,
                               &payload) == CQP_ERR_ABI);
  field.size = sizeof(field);
  assert(cqp_wire_pack_payload(&schema, CQP_WIRE_ARGUMENTS, &field, 1,
                               &payload) == CQP_OK);
  const unsigned char exact[] = {0, 0, 0, 0, 0, 0, 0xf4, 0x3f};
  assert(payload.size == sizeof(exact));
  assert(memcmp(payload.data, exact, sizeof(exact)) == 0);

  cqp_wire_packet request = {0};
  request.size = sizeof(request);
  request.dispatch_key = key;
  request.request_id = 42;
  request.payload = payload.data;
  request.payload_size = payload.size;
  cqp_buffer encoded = {0};
  assert(cqp_wire_encode_request(&request, &encoded) == CQP_OK);
  struct {
    cqp_wire_packet packet;
    uint64_t extension;
  } decoded = {{.size = sizeof(decoded)}, UINT64_MAX};
  assert(cqp_wire_decode_request(encoded.data, encoded.size, &key,
                                 &decoded.packet) == CQP_OK);
  assert(decoded.packet.size == sizeof(decoded));
  assert(decoded.packet.request_id == 42 && decoded.packet.dispatch_key == key);
  assert(decoded.extension == UINT64_MAX);
  cqp_wire_output destination = {sizeof(destination) + 1, &unpacked, 1};
  assert(cqp_wire_unpack_payload(
             &schema, CQP_WIRE_ARGUMENTS, decoded.packet.payload,
             decoded.packet.payload_size, &destination, 1) == CQP_ERR_ABI);
  assert(unpacked == 0.0);
  destination.size = sizeof(destination);
  assert(cqp_wire_unpack_payload(
             &schema, CQP_WIRE_ARGUMENTS, decoded.packet.payload,
             decoded.packet.payload_size, &destination, 1) == CQP_OK);
  assert(unpacked == value);
  cqp_buffer_free(encoded);

  const cqp_wire_packet reply = {.size = sizeof(reply),
                                 .status = 7,
                                 .request_id = request.request_id,
                                 .timestamp = 23,
                                 .payload = payload.data,
                                 .payload_size = payload.size};
  assert(cqp_wire_encode_response(&reply, &encoded) == CQP_OK);
  assert(cqp_wire_decode_request(encoded.data, encoded.size, NULL,
                                 &decoded.packet) == CQP_ERR_INVALID_VALUE);
  assert(cqp_wire_decode_response(encoded.data, encoded.size,
                                  &decoded.packet) == CQP_OK);
  assert(decoded.packet.status == 7 && decoded.packet.request_id == 42);
  assert(decoded.packet.timestamp == 23 && decoded.extension == UINT64_MAX);
  assert(decoded.packet.payload_size == sizeof(exact));
  assert(memcmp(decoded.packet.payload, exact, sizeof(exact)) == 0);
  assert(cqp_wire_decode_response(encoded.data, encoded.size - 1,
                                  &decoded.packet) == CQP_ERR_INVALID_VALUE);
  cqp_buffer_free(encoded);
  cqp_buffer_free(payload);
}

static void check_classical_cost(void) {
  cqp_classical_cost_input input = {.size = sizeof(input),
                                    .counts = {3},
                                    .cycles = {7},
                                    .stored_ops = 3,
                                    .locals = 2,
                                    .argument_bytes = 8,
                                    .result_bytes = 4};
  cqp_classical_cost_metrics metrics = {.size = sizeof(metrics)};
  assert(cqp_evaluate_classical_cost(&input, &metrics) == CQP_OK);
  assert(metrics.operations == 3 && !metrics.unrolled);
  assert(metrics.cycles_low == 21 && metrics.cycles_high == 0);
  assert(metrics.state_bytes_low == 28 && metrics.state_bytes_high == 0);
  input.has_loops = 2;
  assert(cqp_evaluate_classical_cost(&input, &metrics) ==
         CQP_ERR_INVALID_VALUE);
}

static void check_waveform_sample_offset(void) {
  const cqp_waveform_parameter parameters[] = {
      {sizeof(cqp_waveform_parameter), "duration", 4},
      {sizeof(cqp_waveform_parameter), "amplitude", 0.5},
      {sizeof(cqp_waveform_parameter), "sigma", 1}};
  const cqp_waveform_input_node node = {
      .size = sizeof(cqp_waveform_input_node),
      .shape = "gaussian",
      .parameters = parameters,
      .parameter_count = 3,
      .values = {.size = sizeof(cqp_span_f64)},
      .samples = {.size = sizeof(cqp_span_f64)},
      .children = {.size = sizeof(cqp_span_i64)}};
  cqp_buffer legacy = {0}, leading = {0}, midpoint = {0}, rejected = {0};
  assert(cqp_sample_waveform(&node, 1, 4, 3, 2, &legacy) == CQP_OK);
  assert(cqp_sample_waveform_at(&node, 1, 4, 3, 2, 0.0, &leading) == CQP_OK);
  assert(cqp_sample_waveform_at(&node, 1, 4, 3, 2, 0.5, &midpoint) == CQP_OK);
  assert(legacy.size == 12 * sizeof(double));
  assert(leading.size == legacy.size && midpoint.size == legacy.size);
  assert(memcmp(legacy.data, leading.data, legacy.size) == 0);
  assert(memcmp(legacy.data, midpoint.data, legacy.size) != 0);
  assert(cqp_sample_waveform_at(&node, 1, 4, 3, 2, 1.0, &rejected) ==
         CQP_ERR_INVALID_VALUE);
  assert(rejected.data == NULL && rejected.size == 0);
  cqp_buffer_free(legacy);
  cqp_buffer_free(leading);
  cqp_buffer_free(midpoint);
}

static void check_idle_pump_carrier_and_line_identity(void) {
  const char program[] =
      "module attributes {"
      "pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,"
      "pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = "
      "[4.0e9, 7.0e9]>, pulse.qudit_count = 1 : i64} {"
      "  func.func @main() attributes {"
      "      pulse.schedule_state = #pulse.schedule_state<timed>} {"
      "    %q = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit"
      "    %alternate, %tone = pulse.get_drive_line %q {line = 1 : i64, "
      "        frequency_hz = 7.1e9 : f64}"
      "        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)"
      "    %duration = arith.constant 32 : i64"
      "    %amp = arith.constant 1.0 : f64"
      "    %zero = arith.constant 0.0 : f64"
      "    %wave = pulse.square %duration, %amp, %zero"
      "        : i64, f64, f64 -> !pulse.waveform"
      "    %d, %t = pulse.drive %alternate, %wave, %tone"
      "        <{duration_cycles = 32 : i64, start_cycles = 32 : i64}>"
      "        : !pulse.drive_line, !pulse.waveform, !pulse.tone"
      "        -> !pulse.drive_line, !pulse.tone"
      "    return"
      "  }"
      "}";
  const char pump[] =
      "module attributes {pulse.coupling_lines,"
      "pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,"
      "pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = "
      "[4.0e9, 7.0e9]>, pulse.qudit_count = 2 : i64} {"
      "  func.func @main() attributes {"
      "      pulse.schedule_state = #pulse.schedule_state<timed>} {"
      "    %s = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit"
      "    %b = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit"
      "    %buffer, %bt = pulse.get_drive_line %b {frequency_hz = 7.0e9 : f64}"
      "        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)"
      "    %line = pulse.get_coupling_line %s, %b"
      "        : (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line"
      "    %hz = arith.constant 1.0e9 : f64"
      "    %duration = arith.constant 32 : i64"
      "    %amp = arith.constant 0.5 : f64"
      "    %zero = arith.constant 0.0 : f64"
      "    %tone = pulse.tone %hz, %zero"
      "        {pulse.coupling_tone = array<i64: 0, 2, 1, -1>}"
      "        : f64, f64 -> !pulse.tone"
      "    %wave = pulse.square %duration, %amp, %zero"
      "        : i64, f64, f64 -> !pulse.waveform"
      "    %cd, %ct = pulse.drive %line, %wave, %tone"
      "        <{duration_cycles = 32 : i64, start_cycles = 0 : i64}>"
      "        : !pulse.coupling_line, !pulse.waveform, !pulse.tone"
      "        -> !pulse.coupling_line, !pulse.tone"
      "    %bd, %bt1 = pulse.drive %buffer, %wave, %bt"
      "        <{duration_cycles = 32 : i64, start_cycles = 0 : i64}>"
      "        : !pulse.drive_line, !pulse.waveform, !pulse.tone"
      "        -> !pulse.drive_line, !pulse.tone"
      "    return"
      "  }"
      "}";
  cqp_module source = NULL;
  cqp_module donor = NULL;
  assert(cqp_module_read(program, sizeof(program) - 1, NULL, &source) ==
         CQP_OK);
  assert(cqp_module_read(pump, sizeof(pump) - 1, NULL, &donor) == CQP_OK);
  cqp_buffer bytecode = {0};
  assert(cqp_module_serialize(donor, &bytecode) == CQP_OK);
  cqp_idle_fill fill = {.size = sizeof(fill),
                        .qudit = 0,
                        .start_cycles = 0,
                        .end_cycles = 32,
                        .bytecode = bytecode.data,
                        .bytecode_size = bytecode.size};
  cqp_module result = NULL;
  assert(cqp_module_insert_idle_fills(source, &fill, 1, &result) == CQP_OK);
  cqp_buffer ir = {0};
  assert(cqp_module_print(result, CQP_IR_PULSE, &ir) == CQP_OK);
  assert(strstr((const char *)ir.data, "pulse.qudit_count = 2 : i64"));

  cqp_program_line_table lines = {.size = sizeof(lines)};
  assert(cqp_module_lines(result, &lines) == CQP_OK);
  assert(lines.line_count == 3);
  assert(lines.lines[0].role == CQP_SITE_DRIVE_LINE &&
         lines.lines[0].place == 1);
  assert(lines.lines[1].role == CQP_SITE_COUPLING_LINE);
  assert(lines.lines[2].role == CQP_SITE_DRIVE_LINE &&
         lines.lines[2].place == 0);
  assert(lines.qudits.data[lines.lines[2].qudits.begin] == 1);

  cqp_buffer_free(lines.storage);
  cqp_buffer_free(ir);
  cqp_module_free(result);
  cqp_buffer_free(bytecode);
  cqp_module_free(donor);
  cqp_module_free(source);
}

static void check_source_idle_drive_splice(void) {
  const char ir[] =
      "module attributes {pulse.qudit_count = 1 : i64, "
      "pulse.control_system = "
      "#pulse.control_system<clock_period_fs = 500000>} {"
      "  func.func @main() {"
      "    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit"
      "    %line, %tone = pulse.get_drive_line %q"
      "        {frequency_hz = 5.0e9 : f64}"
      "        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)"
      "    %cycles = arith.constant 8 : i64"
      "    %amp = arith.constant 0.5 : f64"
      "    %zero = arith.constant 0.0 : f64"
      "    %wave = pulse.square %cycles, %amp, %zero"
      "        : i64, f64, f64 -> !pulse.waveform"
      "    %next, %updated = pulse.drive %line, %wave, %tone"
      "        : !pulse.drive_line, !pulse.waveform, !pulse.tone"
      "        -> !pulse.drive_line, !pulse.tone loc(\"pulse.site\":17:0)"
      "    return"
      "  }"
      "}";
  const cqp_schedule_options schedule = {.size = sizeof(schedule),
                                         .policy = "asap",
                                         .max_drives = 1,
                                         .max_readouts = 1};
  cqp_module source = NULL, donor = NULL, candidate = NULL;
  assert(cqp_module_read(ir, sizeof(ir) - 1, NULL, &source) == CQP_OK);
  assert(cqp_module_read(ir, sizeof(ir) - 1, NULL, &donor) == CQP_OK);
  assert(cqp_module_schedule(donor, &schedule) == CQP_OK);
  cqp_buffer bytecode = {0};
  assert(cqp_module_serialize(donor, &bytecode) == CQP_OK);
  cqp_module_free(donor);

  cqp_idle_source_drive drive = {.size = sizeof(drive) - 1,
                                 .bytecode = bytecode.data,
                                 .bytecode_size = bytecode.size,
                                 .qudit = 0,
                                 .site = 17,
                                 .marker = 5,
                                 .wait_before_cycles = 3,
                                 .wait_after_cycles = 5};
  assert(cqp_module_splice_idle_drives(source, &drive, 1, &candidate) ==
         CQP_ERR_ABI);
  assert(candidate == NULL);
  drive.size = sizeof(drive);
  drive.occurrence = 1;
  assert(cqp_module_splice_idle_drives(source, &drive, 1, &candidate) ==
         CQP_ERR_UNSUPPORTED);
  assert(candidate == NULL);
  drive.occurrence = 0;
  assert(cqp_module_splice_idle_drives(source, &drive, 1, &candidate) ==
         CQP_OK);
  cqp_buffer_free(bytecode);

  // The source and the new clone can be scheduled independently.
  assert(cqp_module_schedule(source, &schedule) == CQP_OK);
  int64_t duration = -1;
  assert(cqp_module_duration_cycles(source, &duration) == CQP_OK);
  assert(duration == 8);
  cqp_module_free(source);
  assert(cqp_module_schedule(candidate, &schedule) == CQP_OK);
  assert(cqp_module_duration_cycles(candidate, &duration) == CQP_OK);
  assert(duration == 24);

  cqp_site_table sites = {.size = sizeof(sites)};
  assert(cqp_module_site_tree(candidate, &sites) == CQP_OK);
  size_t original_drives = 0, inserted_drives = 0;
  for (size_t i = 0; i < sites.row_count; ++i) {
    const cqp_site_row *row = &sites.rows[i];
    if (row->kind != CQP_SITE_TIMED || row->tone < 0)
      continue;
    assert(row->flags == 7 && row->duration == 8);
    if (row->site == 17) {
      assert(row->start == 16);
      ++original_drives;
    } else {
      assert(row->site == -6 && row->start == 3);
      ++inserted_drives;
    }
  }
  assert(original_drives == 1 && inserted_drives == 1);
  cqp_buffer_free(sites.storage);
  cqp_module_free(candidate);
}

static void check_gpu_runtime_info_prefix(void) {
  const char sentinel[] = "untouched";
  const cqp_gpu_runtime_options options = {.size = sizeof(options)};
  const size_t prefix_size = offsetof(cqp_gpu_runtime_info, path);
  cqp_gpu_runtime_info info = {.size = prefix_size,
                               .problem = CQP_GPU_RUNTIME_LOAD_FAILED,
                               .device_count = -1,
                               .cudensitymat_version = -1,
                               .path = sentinel,
                               .cuda_major = -1};
  cqp_gpu_runtime runtime = NULL;
  assert(cqp_gpu_runtime_load(&options, &runtime, &info) == CQP_ERR_ABI);
  assert(runtime == NULL && info.size == prefix_size);
  assert(info.problem == CQP_GPU_RUNTIME_OK && info.device_count == 0);
  assert(info.cudensitymat_version == 0);
  assert(info.path == sentinel && info.cuda_major == -1);
}

int main(void) {
  check_modules();
  check_concurrent_builds(cqp_context_acquire);
  check_concurrent_builds(cqp_context_acquire_private);
  check_dense_cpu_simulation();
  check_scheduled_cpu_simulation();
  check_gpu_runtime_bounds();
  check_waveform_layouts();
  check_cpu_span_layouts();
  check_simulation_stops();
  check_acquisition_windows();
  check_unclocked_alignment();
  check_instruction_detail();
  check_outcome_forwarding();
  check_loaded_arguments();
  check_calibration_definitions();
  check_loaded_names();
  check_classical_declarations();
  check_classical_segments();
  check_waveform_sample_offset();
  check_gpu_runtime_info_prefix();
  check_wire();
  check_classical_cost();
  check_idle_pump_carrier_and_line_identity();
  check_source_idle_drive_splice();
  puts("Module and classical wire checks passed");
  // CHECK: Module and classical wire checks passed
  return 0;
}
