// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Automatically generated from bindings.rs by tools/gen-rust-bindings.py.

pub use super::bindings::*;

counted_functions! {
    pub fn cqp_error_code_name(code: u32) -> *const ::std::os::raw::c_char;
    pub fn cqp_abi_version() -> u32;
    pub fn cqp_build_stamp() -> *const ::std::os::raw::c_char;
    pub fn cqp_last_error() -> *const cqp_error;
    pub fn cqp_evaluate_classical_cost(
        input: *const cqp_classical_cost_input,
        out: *mut cqp_classical_cost_metrics,
    ) -> cqp_status;
    pub fn cqp_dispatch_key(
        name: *const ::std::os::raw::c_char,
        name_size: usize,
        out: *mut u32,
    ) -> cqp_status;
    pub fn cqp_classical_schema_build(
        args: *const cqp_wire_descriptor,
        arg_count: usize,
        results: *const cqp_wire_descriptor,
        result_count: usize,
        out: *mut cqp_classical_schema,
    ) -> cqp_status;
    pub fn cqp_wire_pack_payload(
        schema: *const cqp_classical_schema,
        part: u8,
        fields: *const cqp_wire_value,
        field_count: usize,
        out: *mut cqp_buffer,
    ) -> cqp_status;
    pub fn cqp_wire_unpack_payload(
        schema: *const cqp_classical_schema,
        part: u8,
        payload: *const ::std::os::raw::c_void,
        payload_size: usize,
        fields: *const cqp_wire_output,
        field_count: usize,
    ) -> cqp_status;
    pub fn cqp_wire_encode_request(
        packet: *const cqp_wire_packet,
        out: *mut cqp_buffer,
    ) -> cqp_status;
    pub fn cqp_wire_encode_response(
        packet: *const cqp_wire_packet,
        out: *mut cqp_buffer,
    ) -> cqp_status;
    pub fn cqp_wire_decode_request(
        slot: *const ::std::os::raw::c_void,
        slot_size: usize,
        expected_key: *const u32,
        out: *mut cqp_wire_packet,
    ) -> cqp_status;
    pub fn cqp_wire_decode_response(
        slot: *const ::std::os::raw::c_void,
        slot_size: usize,
        out: *mut cqp_wire_packet,
    ) -> cqp_status;
    pub fn cqp_export_controller_v1(
        module: cqp_module,
        options: *const cqp_export_options,
        controller_index: i64,
        out: *mut cqp_buffer,
    ) -> cqp_status;
    pub fn cqp_export_controller_v1_with_role(
        module: cqp_module,
        options: *const cqp_export_options,
        controller_index: i64,
        role: *const cqp_export_role,
        out: *mut cqp_buffer,
    ) -> cqp_status;
    pub fn cqp_export_controller_v2(
        module: cqp_module,
        options: *const cqp_export_options,
        out: *mut cqp_buffer,
        line_places: *mut cqp_buffer,
    ) -> cqp_status;
    pub fn cqp_export_controller_v2_with_role(
        module: cqp_module,
        options: *const cqp_export_options,
        role: *const cqp_export_role,
        out: *mut cqp_buffer,
        line_places: *mut cqp_buffer,
    ) -> cqp_status;
    pub fn cqp_export_emulator(
        module: cqp_module,
        options: *const cqp_export_options,
        controller_index: i64,
        out: *mut cqp_buffer,
    ) -> cqp_status;
    pub fn cqp_module_classical_metadata(module: cqp_module, out: *mut cqp_buffer) -> cqp_status;
    pub fn cqp_sample_waveform(
        nodes: *const cqp_waveform_input_node,
        node_count: usize,
        duration: i64,
        rate_num: i64,
        rate_den: i64,
        out: *mut cqp_buffer,
    ) -> cqp_status;
    pub fn cqp_sample_waveform_at(
        nodes: *const cqp_waveform_input_node,
        node_count: usize,
        duration: i64,
        rate_num: i64,
        rate_den: i64,
        at: f64,
        out: *mut cqp_buffer,
    ) -> cqp_status;
    pub fn cqp_simulate_cpu(
        inputs: *const cqp_cpu_simulation,
        result: *mut cqp_complex_f64,
        result_count: usize,
    ) -> cqp_status;
    pub fn cqp_module_simulate_cpu(
        module: cqp_module,
        options: *const cqp_cpu_program_options,
        result: *mut cqp_complex_f64,
        result_count: usize,
        dimension: *mut usize,
    ) -> cqp_status;
    pub fn cqp_module_evolve_cpu_trajectory(
        module: cqp_module,
        options: *const cqp_cpu_program_options,
        state: *mut cqp_complex_f64,
        state_count: usize,
        threshold: *mut f64,
        random_state: *mut u64,
    ) -> cqp_status;
    pub fn cqp_module_cpu_trajectory_first_jumps(
        module: cqp_module,
        options: *const cqp_cpu_program_options,
        state: cqp_span_complex_f64,
        result: *mut cqp_cpu_first_jumps,
    ) -> cqp_status;
    pub fn cqp_module_next_measurement(
        module: cqp_module,
        path: *const cqp_span_i64,
        path_count: usize,
        out: *mut cqp_measurement_stop,
    ) -> cqp_status;
    pub fn cqp_module_next_classical_call(
        module: cqp_module,
        path: *const cqp_span_i64,
        path_count: usize,
        out: *mut cqp_classical_call_stop,
    ) -> cqp_status;
    pub fn cqp_module_next_classical_call_iq(
        module: cqp_module,
        path: *const cqp_span_i64,
        path_count: usize,
        out: *mut cqp_classical_call_iq_stop,
    ) -> cqp_status;
    pub fn cqp_module_next_emulation_call(
        module: cqp_module,
        path: *const cqp_span_i64,
        path_count: usize,
        out: *mut cqp_classical_call_iq_stop,
    ) -> cqp_status;
    pub fn cqp_module_bind_classical_call(
        module: cqp_module,
        index: i64,
        values: cqp_span_f64,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_bind_emulation_call(
        module: cqp_module,
        index: i64,
        values: cqp_span_f64,
        late_ns: f64,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_readout_signals(
        module: cqp_module,
        path: *const cqp_span_i64,
        path_count: usize,
        out: *mut cqp_readout_signal_table,
    ) -> cqp_status;
    pub fn cqp_module_final_drive_tones(
        module: cqp_module,
        path: *const cqp_span_i64,
        path_count: usize,
        out: *mut cqp_final_drive_tone_table,
    ) -> cqp_status;
    pub fn cqp_module_expectation_stops(
        module: cqp_module,
        out: *mut cqp_expectation_stop_table,
    ) -> cqp_status;
    pub fn cqp_gpu_runtime_load(
        options: *const cqp_gpu_runtime_options,
        out: *mut cqp_gpu_runtime,
        info: *mut cqp_gpu_runtime_info,
    ) -> cqp_status;
    pub fn cqp_gpu_runtime_free(runtime: cqp_gpu_runtime);
    pub fn cqp_gpu_runtime_lookup_symbol(
        runtime: cqp_gpu_runtime,
        name: *const ::std::os::raw::c_char,
        out: *mut *mut ::std::os::raw::c_void,
    ) -> cqp_status;
    pub fn cqp_module_simulate_gpu(
        runtime: cqp_gpu_runtime,
        module: cqp_module,
        options: *const cqp_cpu_program_options,
        result: *mut cqp_buffer,
        dimension: *mut usize,
    ) -> cqp_status;
    pub fn cqp_module_controller_check(
        module: cqp_module,
        limits: *const cqp_controller_limits,
        out: *mut cqp_controller_limit_result,
    ) -> cqp_status;
    pub fn cqp_module_check_drive_slew(
        module: cqp_module,
        limits: *const cqp_drive_slew_limits,
        out: *mut cqp_controller_limit_result,
    ) -> cqp_status;
    pub fn cqp_module_check_drive_frequency_offset(
        module: cqp_module,
        limits: *const cqp_drive_frequency_offset_limits,
        out: *mut cqp_controller_limit_result,
    ) -> cqp_status;
    pub fn cqp_module_check_coupling_voltage(
        module: cqp_module,
        limits: *const cqp_coupling_voltage_limits,
        out: *mut cqp_controller_limit_result,
    ) -> cqp_status;
    pub fn cqp_module_check_pulse_memory(
        module: cqp_module,
        limits: *const cqp_pulse_memory_limits,
        out: *mut cqp_controller_limit_result,
    ) -> cqp_status;
    pub fn cqp_module_check_program_limits(module: cqp_module, readout_latency: i64) -> cqp_status;
    pub fn cqp_module_read(
        data: *const ::std::os::raw::c_void,
        byte_count: usize,
        options: *const cqp_read_options,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_resolve_definitions(
        module: cqp_module,
        options: *const cqp_read_options,
    ) -> cqp_status;
    pub fn cqp_module_swap_definitions(
        source: cqp_module,
        replacement: *const cqp_read_options,
        clock_ghz: f64,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_load_function(
        source: cqp_module,
        options: *const cqp_load_options,
        out: *mut cqp_module,
        bytecode: *mut cqp_buffer,
    ) -> cqp_status;
    pub fn cqp_module_loaded_arguments(
        loaded: cqp_module,
        out: *mut cqp_loaded_argument_table,
    ) -> cqp_status;
    pub fn cqp_check_calibration_definition(
        definition: *const cqp_load_definition,
        clock_ghz: f64,
    ) -> cqp_status;
    pub fn cqp_calibration_definition_signature(
        definition: *const cqp_load_definition,
        lines: *const cqp_load_qudit_lines,
        line_count: usize,
        out: *mut cqp_buffer,
    ) -> cqp_status;
    pub fn cqp_module_held_calls(source: cqp_module, out: *mut cqp_held_call_table) -> cqp_status;
    pub fn cqp_module_classical_declarations(
        source: cqp_module,
        out: *mut cqp_classical_declaration_table,
    ) -> cqp_status;
    pub fn cqp_module_link_names(source: cqp_module, out: *mut cqp_link_name_table) -> cqp_status;
    pub fn cqp_context_acquire(out: *mut cqp_context) -> cqp_status;
    pub fn cqp_context_acquire_private(out: *mut cqp_context) -> cqp_status;
    pub fn cqp_context_release(context: cqp_context);
    pub fn cqp_module_build_packed(
        context: cqp_context,
        words: *const i64,
        word_count: usize,
        inputs: *const cqp_build_inputs,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_set_attributes(
        module: cqp_module,
        attr_dict: *const ::std::os::raw::c_char,
    ) -> cqp_status;
    pub fn cqp_module_run_passes(
        module: cqp_module,
        passes: *const *const ::std::os::raw::c_char,
        count: usize,
    ) -> cqp_status;
    pub fn cqp_module_print(
        module: cqp_module,
        level: cqp_ir_level,
        out: *mut cqp_buffer,
    ) -> cqp_status;
    pub fn cqp_module_without_coupling_lines(
        module: cqp_module,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_lower_selects(
        module: cqp_module,
        kinds: *const *const ::std::os::raw::c_char,
        count: usize,
        kept: *mut ::std::os::raw::c_int,
    ) -> cqp_status;
    pub fn cqp_module_schedule(
        module: cqp_module,
        options: *const cqp_schedule_options,
    ) -> cqp_status;
    pub fn cqp_module_schedule_with_placed(
        module: cqp_module,
        options: *const cqp_schedule_options,
        placed: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_schedule_owned(
        module: *mut cqp_module,
        options: *const cqp_schedule_options,
        placed: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_with_result_waits(
        module: cqp_module,
        waits: *const cqp_result_wait,
        wait_count: usize,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_swap_placed(
        placed: cqp_module,
        replacement: cqp_module,
        names: *const *const ::std::os::raw::c_char,
        count: usize,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_apply_loaded_line_delays(
        module: cqp_module,
        readout_latency: i64,
    ) -> cqp_status;
    pub fn cqp_module_insert_idle_fills(
        module: cqp_module,
        fills: *const cqp_idle_fill,
        fill_count: usize,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_splice_idle_drives(
        module: cqp_module,
        drives: *const cqp_idle_source_drive,
        count: usize,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_serialize(module: cqp_module, out: *mut cqp_buffer) -> cqp_status;
    pub fn cqp_module_bind(
        module: cqp_module,
        values: *const f64,
        count: usize,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_bind_waveforms(
        module: cqp_module,
        values: cqp_span_f64,
        waveforms: *const cqp_span_f64,
        waveform_count: usize,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_bind_and_schedule(
        module: cqp_module,
        values: cqp_span_f64,
        options: *const cqp_schedule_options,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_specialize(
        module: cqp_module,
        floats: cqp_span_f64,
        integers: cqp_span_i64,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_place_qudits(
        module: cqp_module,
        placement: *const cqp_qudit_placement,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_place_qudits_owned(
        module: *mut cqp_module,
        placement: *const cqp_qudit_placement,
    ) -> cqp_status;
    pub fn cqp_module_specialize_placed(
        module: cqp_module,
        floats: cqp_span_f64,
        integers: cqp_span_i64,
        placement: *const cqp_qudit_placement,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_amplitude_argument(
        module: cqp_module,
        out_index: *mut i64,
        out_uses: *mut usize,
    ) -> cqp_status;
    pub fn cqp_module_rebind_amplitude(
        module: cqp_module,
        previous: f64,
        replacement: f64,
        expected_uses: usize,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_module_program_window(
        module: cqp_module,
        start_cycles: i64,
        end_cycles: i64,
        gap_phases: *const cqp_window_phase,
        gap_phase_count: usize,
        restart_ns: f64,
        out: *mut cqp_module,
    ) -> cqp_status;
    pub fn cqp_definition_from_kernel(
        module: cqp_module,
        options: *const cqp_kernel_definition_options,
        out: *mut cqp_buffer,
    ) -> cqp_status;
    pub fn cqp_module_free(module: cqp_module);
    pub fn cqp_buffer_free(buffer: cqp_buffer);
    pub fn cqp_control_system_attributes(
        module: cqp_module,
        input: *const cqp_control_system_input,
    ) -> cqp_status;
    pub fn cqp_module_duration_cycles(module: cqp_module, out: *mut i64) -> cqp_status;
    pub fn cqp_module_events(
        module: cqp_module,
        inline_limit: i64,
        out: *mut cqp_event_table,
    ) -> cqp_status;
    pub fn cqp_module_lines(module: cqp_module, out: *mut cqp_program_line_table) -> cqp_status;
    pub fn cqp_module_root_event_count(
        module: cqp_module,
        out: *mut usize,
        available: *mut u8,
    ) -> cqp_status;
    pub fn cqp_module_acquisition_windows(
        module: cqp_module,
        out: *mut cqp_acquisition_window_table,
    ) -> cqp_status;
    pub fn cqp_module_window_tones(
        module: cqp_module,
        start_cycles: i64,
        out: *mut cqp_window_tone_table,
    ) -> cqp_status;
    pub fn cqp_module_site_tree(module: cqp_module, out: *mut cqp_site_table) -> cqp_status;
    pub fn cqp_module_site_tree_with_tones(
        module: cqp_module,
        out: *mut cqp_site_tone_table,
    ) -> cqp_status;
    pub fn cqp_module_detail(
        module: cqp_module,
        flags: u32,
        out: *mut cqp_detail_table,
    ) -> cqp_status;
    pub fn cqp_module_controller_detail(
        module: cqp_module,
        controller_index: i64,
        out: *mut cqp_buffer,
    ) -> cqp_status;
    pub fn cqp_module_timing(module: cqp_module, out: *mut cqp_timing_table) -> cqp_status;
    pub fn cqp_module_classical_report(
        module: cqp_module,
        depletion: cqp_span_f64,
        out: *mut cqp_classical_report,
    ) -> cqp_status;
    pub fn cqp_module_segments(module: cqp_module, out: *mut cqp_segment_table) -> cqp_status;
    pub fn cqp_module_line_places(module: cqp_module, out: *mut cqp_buffer) -> cqp_status;
    pub fn cqp_control_system_attributes_with_capabilities(
        module: cqp_module,
        control: *const cqp_control_system_input,
        capabilities: *const cqp_control_capabilities_input,
    ) -> cqp_status;
}
