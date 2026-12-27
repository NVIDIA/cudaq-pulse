// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: %cqp_capi_module_test | FileCheck %s

#include "cudaq-pulse-c/cudaq_pulse.h"

#include <assert.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

struct reads {
  cqp_module first;
  cqp_module second;
};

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

  inputs.schema_major = CQP_PACKED_SCHEMA_MAJOR;
  assert(cqp_module_build_packed(context, NULL, 0, &inputs, &first) == CQP_OK);
  inputs.name = "second";
  assert(cqp_module_build_packed(context, NULL, 0, &inputs, &second) == CQP_OK);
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
  cqp_export_options export = {0};
  export.size = sizeof(export);
  export.quantum_system = "empty";
  export.schedule = schedule.policy;
  cqp_buffer controller = {0};
  assert(cqp_export_controller_v1(first, &export, -2, &controller) ==
         CQP_ERR_INVALID_VALUE);
  assert(controller.data == NULL && controller.size == 0);
  assert(cqp_export_controller_v1(first, &export, 0, &controller) == CQP_OK);
  assert(strstr((const char *)controller.data, "cudaq-pulse.controller/1"));
  cqp_buffer_free(controller);

  cqp_buffer emulator = {0};
  assert(cqp_export_emulator(first, &export, -2, &emulator) ==
         CQP_ERR_INVALID_VALUE);
  assert(emulator.data == NULL && emulator.size == 0);
  assert(cqp_export_emulator(first, &export, 0, &emulator) == CQP_OK);
  assert(strstr((const char *)emulator.data, "cudaq-pulse.emulation/1"));
  assert(strstr((const char *)emulator.data, "\"events\":[]"));
  cqp_buffer_free(emulator);

  cqp_event_table events = {0};
  events.size = sizeof(events);
  assert(cqp_module_events(first, 100, &events) == CQP_OK);
  assert(events.root_end == 0);
  cqp_buffer_free(events.storage);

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
  cqp_module_free(second);
  cqp_module_free(first);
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

  cqp_site_table sites = {.size = sizeof(sites)};
  assert(cqp_module_site_tree(module, &sites) == CQP_OK);
  assert(sites.row_count == 1 && sites.line_count == 1);
  assert(sites.lines[0].role == CQP_SITE_READOUT_LINE &&
         sites.lines[0].carrier == 3);
  assert(sites.rows[0].kind == CQP_SITE_TIMED && sites.rows[0].flags == 6 &&
         sites.rows[0].line == 0 && sites.rows[0].tone == 0 &&
         sites.rows[0].start == 10 && sites.rows[0].duration == 20 &&
         sites.rows[0].body_end == 1 && sites.rows[0].subtree_end == 1);
  cqp_buffer_free(sites.storage);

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
  assert(measurement.iteration.size == 0 && measurement.kernel_number == 7);
  assert(measurement.kernel_iteration.size == 1 &&
         measurement.kernel_iteration.data[0] == 3);
  assert(measurement.start_ns == 5.0 && measurement.end_ns == 15.0);
  cqp_buffer_free(measurement.storage);

  const int64_t bad[] = {1, 0};
  const cqp_span_i64 bad_entry = {bad, 2};
  assert(cqp_module_next_measurement(module, &bad_entry, 1, &measurement) ==
         CQP_ERR_INVALID_VALUE);
  assert(!measurement.found && !measurement.storage.data);
  const int64_t answered[] = {0, 1};
  const cqp_span_i64 path = {answered, 2};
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
  assert(signal->offset_cycles == 0 && signal->weights.size == 0);
  assert(signal->envelope.size == 20);
  assert(signal->envelope.data[0].real == 0.05 &&
         signal->envelope.data[19].imaginary == 0.0);
  cqp_buffer_free(signals.storage);

  cqp_classical_call_iq_stop call = {.size = sizeof(call)};
  assert(cqp_module_next_classical_call_iq(module, &path, 1, &call) == CQP_OK);
  assert(!call.call.found && !call.call.storage.data && !call.iq_count);

  call.size = offsetof(cqp_classical_call_iq_stop, timing);
  assert(cqp_module_next_emulation_call(module, &path, 1, &call) ==
         CQP_ERR_ABI);
  call.size = sizeof(call);
  assert(cqp_module_next_emulation_call(module, &path, 1, &call) == CQP_OK);
  assert(!call.call.found && !call.call.storage.data && !call.iq_count);
  cqp_module bound = NULL;
  cqp_span_f64 empty = {0};
  assert(cqp_module_bind_emulation_call(module, 0, empty, -1.0, &bound) ==
         CQP_ERR_INVALID_VALUE);
  assert(!bound);

  cqp_expectation_stop_table expectations = {.size = sizeof(expectations)};
  assert(cqp_module_expectation_stops(module, &expectations) == CQP_OK);
  cqp_module_free(module);
  assert(expectations.clock_ghz == 2.0 && expectations.count == 1);
  const cqp_expectation_stop *expectation = expectations.stops;
  assert(expectation->number == 4 && expectation->readouts_before == 1);
  assert(expectation->operator_name_size == 6 &&
         strcmp(expectation->operator_name, "number") == 0);
  assert(expectation->qudits.size == 1 && expectation->qudits.data[0] == 3);
  assert(expectation->start_cycles == 30);
  cqp_buffer_free(expectations.storage);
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
  const cqp_control_line_input lines[] = {
      {.kind = CQP_CONTROL_LINE_DRIVE, .qudit = 0, .owner = 0},
      {.kind = CQP_CONTROL_LINE_READOUT, .qudit = 0, .owner = 1},
  };
  const cqp_control_controller_input controller = {
      .grid_cycles = 1,
      .clock_ratio_numerator = 1,
      .clock_ratio_denominator = 1,
      .start_uncertainty_cycles = 1,
  };
  const cqp_control_controller_input controllers[] = {controller, controller};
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
      .unclocked_alignment_tolerances = {strict, 2},
  };
  assert(cqp_control_system_attributes(module, &facts) == CQP_OK);
  cqp_schedule_options schedule = {.size = sizeof(schedule),
                                   .policy = "alap",
                                   .max_drives = 2,
                                   .max_readouts = 2};
  assert(cqp_module_schedule(module, &schedule) == CQP_OK);
  // A caller with the older input size has no alignment policy.
  assert(cqp_module_check_program_limits(module, 0) == CQP_OK);

  facts.size = sizeof(facts);
  assert(cqp_control_system_attributes(module, &facts) == CQP_OK);
  assert(cqp_module_check_program_limits(module, 0) ==
         CQP_ERR_CONTROLLER_LIMIT);
  assert(cqp_last_error()->code == CQP_CODE_LIMIT_EXCEEDED);
  assert(strstr(cqp_last_error()->message, "the sync at 0") != NULL);
  assert(strstr(cqp_last_error()->message, "reference_clock_ghz") != NULL);
  assert(strstr(cqp_last_error()->message, "alignment_tolerance_cycles to 1") !=
         NULL);
  const int64_t tolerant[] = {1, 1};
  facts.unclocked_alignment_tolerances = (cqp_span_i64){tolerant, 2};
  assert(cqp_control_system_attributes(module, &facts) == CQP_OK);
  assert(cqp_module_check_program_limits(module, 0) == CQP_OK);
  facts.unclocked_alignment_tolerances = (cqp_span_i64){0};
  assert(cqp_control_system_attributes(module, &facts) == CQP_OK);
  assert(cqp_module_check_program_limits(module, 0) == CQP_OK);
  cqp_module_free(module);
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
  cqp_control_line_input lines[] = {
      {.kind = CQP_CONTROL_LINE_READOUT, .qudit = 0, .owner = 0},
      {.kind = CQP_CONTROL_LINE_DRIVE, .qudit = 1, .owner = 1},
  };
  const cqp_control_controller_input controller = {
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
      .controller = 0, .name = {reader, sizeof(reader) - 1}};
  cqp_control_capabilities_input capabilities = {
      .size = sizeof(capabilities),
      .outcome_forwarding_refusals = &row,
      .outcome_forwarding_refusal_count = 1,
  };
  assert(cqp_control_system_attributes_with_capabilities(
             module, &target, &capabilities) == CQP_OK);
  assert(cqp_module_check_program_limits(module, 0) ==
         CQP_ERR_CONTROLLER_LIMIT);
  const cqp_error *error = cqp_last_error();
  assert(error->code == CQP_CODE_LIMIT_EXCEEDED);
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
      {.name = {"shape", 5},
       .kind = CQP_LOAD_WAVEFORM,
       .samples = {samples, 2}},
      {.name = {"width", 5}, .kind = CQP_LOAD_INTEGER, .integer = 16},
      {.name = {"alpha", 5}, .kind = CQP_LOAD_FLOAT, .floating = 0.25},
  };
  cqp_load_options options = {
      .size = sizeof(options),
      .version = CQP_LOAD_OPTIONS_VERSION,
      .entry = {"pick", 4},
      .clock_ghz = 2.0,
      .qudit_count = 1,
      .schedule = {"asap", 4},
      .values = values,
      .value_count = 3,
  };
  cqp_module source = NULL, loaded = NULL;
  assert(cqp_module_read(input, sizeof(input) - 1, NULL, &source) == CQP_OK);
  assert(cqp_module_load_function(source, &options, &loaded, NULL) == CQP_OK);
  cqp_module_free(source);

  cqp_loaded_argument_table arguments = {0};
  assert(cqp_module_loaded_arguments(loaded, &arguments) == CQP_ERR_ABI);
  arguments.size = sizeof(arguments);
  assert(cqp_module_loaded_arguments(loaded, &arguments) == CQP_OK);
  const int64_t carriers[] = {0};
  const double frequencies[] = {5.0e9};
  cqp_qudit_placement placement = {
      .carriers = {carriers, 1},
      .drive_frequencies_hz = {frequencies, 1},
  };
  cqp_module placed = NULL;
  assert(cqp_module_place_qudits(loaded, &placement, &placed) == CQP_ERR_ABI);
  assert(placed == NULL);
  placement.size = sizeof(placement);
  assert(cqp_module_place_qudits(loaded, &placement, &placed) == CQP_OK);
  cqp_module_free(loaded);
  assert(arguments.count == 2);
  assert(arguments.names[0].kind == CQP_LOAD_FLOAT);
  assert(arguments.names[0].name.size == 5);
  assert(memcmp(arguments.names[0].name.data, "alpha", 5) == 0);
  assert(arguments.names[1].kind == CQP_LOAD_WAVEFORM);
  assert(arguments.names[1].name.size == 5);
  assert(memcmp(arguments.names[1].name.data, "shape", 5) == 0);
  cqp_buffer_free(arguments.storage);
  assert(cqp_module_loaded_arguments(placed, &arguments) == CQP_OK);
  assert(arguments.count == 2 && arguments.names[0].kind == CQP_LOAD_FLOAT);
  cqp_buffer_free(arguments.storage);
  cqp_module_free(placed);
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

  cqp_classical_declaration_table view = {0};
  assert(cqp_module_classical_declarations(source, &view) == CQP_ERR_ABI);
  view.size = sizeof(view);
  assert(cqp_module_classical_declarations(source, &view) == CQP_OK);
  cqp_module_free(source);

  assert(view.count == 2);
  const cqp_classical_declaration *estimate = &view.declarations[0];
  assert(estimate->name.size == 8 &&
         strcmp(estimate->name.data, "estimate") == 0);
  assert(estimate->arguments.size == 2 &&
         strcmp(estimate->arguments.data[0].data, "levels:1") == 0 &&
         strcmp(estimate->arguments.data[1].data, "f64") == 0);
  assert(estimate->results.size == 1 &&
         strcmp(estimate->results.data[0].data, "f64") == 0);
  assert(strcmp(estimate->latency_mode.data, "timeout") == 0 &&
         strcmp(estimate->submission_policy.data, "lazy") == 0);
  const cqp_classical_declaration *random = &view.declarations[1];
  assert(strcmp(random->name.data, "random_index") == 0);
  assert(random->arguments.size == 0 && !random->arguments.data);
  assert(random->results.size == 1 &&
         strcmp(random->results.data[0].data, "i64") == 0);
  assert(strcmp(random->latency_mode.data, "bounded") == 0 &&
         strcmp(random->submission_policy.data, "eager") == 0);
  cqp_buffer_free(view.storage);
}

static void check_wire(void) {
  cqp_wire_descriptor arg = {"f64", 3};
  cqp_classical_schema schema = {0};
  schema.size = sizeof(schema);
  assert(cqp_classical_schema_build(&arg, 1, NULL, 0, &schema) == CQP_OK);
  uint32_t key = 0;
  assert(cqp_dispatch_key("verify", 6, &key) == CQP_OK);

  double value = 1.25, unpacked = 0.0;
  cqp_wire_value field = {&value, 1};
  cqp_buffer payload = {0};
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
  cqp_wire_packet decoded = {0};
  decoded.size = sizeof(decoded);
  assert(cqp_wire_decode_request(encoded.data, encoded.size, &key, &decoded) ==
         CQP_OK);
  assert(decoded.request_id == 42 && decoded.dispatch_key == key);
  cqp_wire_output destination = {&unpacked, 1};
  assert(cqp_wire_unpack_payload(&schema, CQP_WIRE_ARGUMENTS, decoded.payload,
                                 decoded.payload_size, &destination,
                                 1) == CQP_OK);
  assert(unpacked == value);
  cqp_buffer_free(encoded);
  cqp_buffer_free(payload);
}

int main(void) {
  check_modules();
  check_simulation_stops();
  check_unclocked_alignment();
  check_outcome_forwarding();
  check_loaded_arguments();
  check_classical_declarations();
  check_wire();
  puts("Module and classical wire checks passed");
  // CHECK: Module and classical wire checks passed
  return 0;
}
