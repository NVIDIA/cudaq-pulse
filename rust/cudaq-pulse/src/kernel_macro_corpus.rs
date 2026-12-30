// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{self as pulse, BuildResult, Chosen, Cond, builder::KernelBuilder};

use crate::packed_opcodes;

fn words(record: impl FnOnce(&mut KernelBuilder<'_>) -> BuildResult<()>) -> BuildResult<Vec<i64>> {
    let mut builder = KernelBuilder::new(2.0)?;
    record(&mut builder)?;
    Ok(builder.words()?.to_vec())
}

fn python_oracle() -> serde_json::Value {
    serde_json::from_str(include_str!("../tests/builder_oracle.json")).unwrap()
}

fn python_words(case: &str) -> Vec<i64> {
    python_oracle()[case]["packed_words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| word.as_i64().unwrap())
        .collect()
}

fn surface_target() -> pulse::Target {
    pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap()
}

#[test]
fn rebuilding_uses_current_host_values_and_preserves_the_existing_kernel() -> BuildResult<()> {
    use std::cell::Cell;

    #[pulse::kernel]
    fn driven(amplitude: f64) {
        let mut control = drive_line(&qudit(0)?)?;
        drive(&mut control, square(40, amplitude)?)?;
    }

    let target_file = include_str!("../../../tests/parity/targets/transmon_surface17.json");
    let target = pulse::Target::from_json(target_file).unwrap();
    let another_target = pulse::Target::from_json(target_file).unwrap();
    let amplitude = Cell::new(0.125);
    let record = |target| driven(target, amplitude.get());
    let initial = record(&target)?;
    amplitude.set(0.25);
    let replacement = initial.rebuild(record)?;

    assert_eq!(
        initial.packed_words(),
        python_words("captured_amplitude_initial")
    );
    assert_eq!(
        replacement.packed_words(),
        python_words("captured_amplitude_changed")
    );
    let error = initial.rebuild(|_| record(&another_target));
    assert_eq!(
        error.err(),
        Some(pulse::BuildError::InvalidInput(
            "replacement kernel uses a different target"
        ))
    );
    Ok(())
}

#[test]
fn static_inputs_reuse_compiles_and_keep_runtime_parameters()
-> Result<(), Box<dyn std::error::Error>> {
    use std::{cell::Cell, num::NonZeroUsize};

    use pulse::compiler::{Static, StaticKernelCache};
    use pulse::{Argument, CompileOptions, Param};

    #[pulse::kernel]
    fn driven(length: i64) {
        let mut control = drive_line(&qudit(0)?)?;
        let gain = Param::<f64>::new(0, "gain");
        drive(&mut control, square(length, gain.expr())?)?;
    }

    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))?;
    let recordings = Cell::new(0);
    let mut programs = StaticKernelCache::new(
        &target,
        CompileOptions::default(),
        NonZeroUsize::new(2).unwrap(),
        |target, &length| {
            recordings.set(recordings.get() + 1);
            driven(target, length)
        },
    );
    for (length, records) in [(40, 1), (32, 2), (40, 2), (28, 3), (40, 3), (32, 4)] {
        let compiled = programs.compile(Static::new(length))?;
        for gain in [0.125, 0.25] {
            let schedule = compiled.lower(&[Argument::Float(gain)])?;
            assert_eq!(schedule.duration_cycles()?, length);
        }
        assert_eq!(recordings.get(), records);
    }

    assert!(programs.compile(Static::new(0)).is_err());
    let scheduled = programs
        .compile(Static::new(40))?
        .lower(&[Argument::Float(0.125)])?;
    assert_eq!(scheduled.duration_cycles()?, 40);
    assert_eq!(recordings.get(), 5);
    Ok(())
}

#[test]
fn host_helpers_preserve_recorded_and_expanded_loop_semantics() -> BuildResult<()> {
    use std::cell::Cell;

    fn fixed_amplitude(scale: f64) -> f64 {
        0.125 * scale * 0.0_f64.cos()
    }

    #[pulse::kernel]
    fn recorded_train() {
        let mut line = drive_line(&qudit(0)?)?;
        let amplitude = fixed_amplitude(2.0);
        for _ in 0..12 {
            drive(&mut line, square(40, amplitude)?)?;
        }
    }

    #[pulse::kernel]
    fn expanded_train(calls: &Cell<i64>) {
        let next_amplitude = || {
            let next = calls.get() + 1;
            calls.set(next);
            next as f64 / 32.0
        };
        let mut line = drive_line(&qudit(0)?)?;
        for _ in 0..12 {
            drive(&mut line, square(40, next_amplitude())?)?;
        }
    }

    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let calls = Cell::new(0);
    let recorded = recorded_train(&target)?;
    let expanded = expanded_train(&target, &calls)?;
    assert_eq!(calls.get(), 12);
    for (name, kernel) in [
        ("train_with_pure_helper", recorded),
        ("train_with_stateful_helper", expanded),
    ] {
        assert_eq!(kernel.packed_words(), python_words(name));
        packed_opcodes::report(name, kernel.packed_words());
    }
    Ok(())
}

#[test]
fn kernel_returns_follow_authored_readouts_with_out_of_order_measurements() -> BuildResult<()> {
    use pulse::simulation::{Complex64, CpuProgramOptions};

    type Readouts = ([pulse::Measurement; 2], Chosen<i64>, &'static str);

    #[pulse::kernel]
    fn measure() -> BuildResult<Readouts> {
        let mut later = readout_line(&qudit(0)?)?;
        let mut earlier = readout_line(&qudit(1)?)?;
        wait(&mut later, 40)?;
        let first = readout(&mut later, square(40, 0.05)?)?;
        let second = readout(&mut earlier, square(20, 0.05)?)?;
        let ones = ((if first { 1_i64 } else { 0 }) + (if second { 1_i64 } else { 0 }))?;
        Ok(([first, second], ones, "two readouts"))
    }

    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let kernel = measure(&target)?;
    let compiler = pulse::CompileOptions {
        schedule: pulse::Schedule::Asap,
        ..Default::default()
    };
    let mut initial = [Complex64::default(); 4];
    initial[2].real = 1.0;
    let simulation = pulse::SimOptions {
        initial_state_vector: Some(&initial),
        program: CpuProgramOptions {
            modes: &[0, 1],
            level_counts: &[2, 2],
            qudit_frequency_hz: &target.qudit_frequencies_hz()[..2],
            ..Default::default()
        },
        shots_count: Some(3),
        seed: Some(7),
        ..Default::default()
    };
    let result = kernel
        .simulate_returned(&compiler, &[], &[], &simulation)
        .unwrap();
    assert_eq!(
        result
            .simulation
            .measurements
            .iter()
            .map(|m| m.qudit)
            .collect::<Vec<_>>(),
        [1, 0]
    );
    assert_eq!(result.returned, [([0, 1], 1, "two readouts"); 3]);
    assert_eq!(
        kernel.run_shot(&compiler, &[], &[], &simulation).unwrap(),
        ([0, 1], 1, "two readouts")
    );
    let truncated = pulse::SimOptions {
        program: CpuProgramOptions {
            window_ns: Some([0.0, 15.0]),
            ..simulation.program
        },
        ..simulation
    };
    let missing = kernel
        .simulate_returned(&compiler, &[], &[], &truncated)
        .err()
        .expect("the authored first measurement is outside the window");
    let pulse::KernelRunError::Simulation(error) = missing else {
        panic!("expected a simulation error, got {missing}");
    };
    assert_eq!(error.kind(), pulse::ErrorKind::Execution);
    assert_eq!(error, pulse::Error::MissingReturnMeasurement(0));
    #[pulse::kernel]
    fn returns_nothing() {
        let mut line = readout_line(&qudit(0)?)?;
        readout(&mut line, square(40, 0.05)?)?;
    }
    returns_nothing(&target)?
        .run_shot(&compiler, &[], &[], &simulation)
        .unwrap();
    Ok(())
}

#[test]
fn returning_a_condition_refuses_nested_readouts_and_classical_answers() {
    #[pulse::kernel]
    fn nested_condition() -> BuildResult<Cond> {
        let mut line = readout_line(&qudit(0)?)?;
        let mut result = Cond::from(false);
        repeat(0..2, pulse::LoopMode::Recorded, {
            result = Cond::from(readout(&mut line, square(40, 0.05)?)?);
        })?;
        Ok(result)
    }

    #[pulse::kernel]
    fn classical_condition() -> BuildResult<Cond> {
        let mut report = pulse::ClassicalFunction::new("report_bit__1", 100.0);
        report.results = vec![pulse::ClassicalType::Bits(1)];
        let mut call = submit_classical(&report, &[])?;
        let reply = wait_classical(&mut call, None)?;
        let [pulse::ClassicalAnswer::Bit(answer)] = reply.answers.as_slice() else {
            panic!("the declaration returns one bit");
        };
        Ok(!*answer)
    }

    let target = surface_target();
    assert!(matches!(
        nested_condition(&target),
        Err(pulse::BuildError::InvalidInput(
            "a kernel can return only measurements made at its top level"
        ))
    ));
    assert!(matches!(
        classical_condition(&target),
        Err(pulse::BuildError::InvalidInput(
            "a returned condition can use only top-level measurements"
        ))
    ));
}

#[test]
fn returning_recorded_loop_refuses_an_overflowing_trip_count() {
    let mut builder = KernelBuilder::new(2.0).unwrap();
    let result = builder.repeat_named_measurement(i64::MIN, i64::MAX, 1, "", |_| {
        panic!("the loop body ran before validating its trip count")
    });
    assert!(matches!(
        result,
        Err(pulse::BuildError::LimitExceeded(
            "a pulse loop may have at most i64::MAX trips"
        ))
    ));
}

#[test]
fn a_recorded_loop_readout_cannot_escape_in_a_kernel_return() {
    #[pulse::kernel]
    fn nested_readout() -> BuildResult<pulse::Measurement> {
        let mut line = readout_line(&qudit(0)?)?;
        let mut result = None;
        repeat(0..2, pulse::LoopMode::Recorded, {
            result = Some(readout(&mut line, square(40, 0.05)?)?);
        })?;
        Ok(result.expect("the loop body recorded a measurement"))
    }
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    assert!(matches!(
        nested_readout(&target),
        Err(pulse::BuildError::InvalidInput(
            "a kernel can return only measurements made at its top level"
        ))
    ));
}

#[pulse::kernel]
fn first_pulse(first: bool) {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    if first {
        drive(&mut control, square(40, 0.25)?)?;
    }
}

#[test]
fn first_pulse_host_condition_matches_builder() -> BuildResult<()> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    for first in [false, true] {
        let expected = words(|k| {
            let qudit = k.qudit(0)?;
            let mut drive = k.drive_line(&qudit)?;
            if first {
                let waveform = k.square(40, 0.25)?;
                k.drive(&mut drive, waveform)?;
            }
            Ok(())
        })?;
        let observed = first_pulse(&target, first)?;
        assert_eq!(observed.packed_words(), expected);
        packed_opcodes::report(
            if first {
                "first_pulse"
            } else {
                "first_pulse_skip"
            },
            observed.packed_words(),
        );
    }
    Ok(())
}

struct RegisterPulses {
    head_cycles: i64,
    first_cycles: i64,
    cycle_step: i64,
}

#[pulse::kernel(helper)]
fn register_placement(
    head: pulse::Qudit,
    register: &[pulse::Qudit],
    options: &RegisterPulses,
) -> BuildResult<()> {
    let mut control = drive_line(&head)?;
    drive(&mut control, square(options.head_cycles, 0.25)?)?;
    for (offset, qudit) in (0..).zip(register) {
        let mut control = drive_line(qudit)?;
        let cycles = options.first_cycles + options.cycle_step * offset;
        drive(&mut control, square(cycles, 0.125)?)?;
    }
    Ok(())
}

#[pulse::kernel]
fn fixed_register(carriers: &[i64], options: &RegisterPulses) -> BuildResult<()> {
    let head = qudit(0)?;
    let mut register = Vec::with_capacity(carriers.len());
    for &carrier in carriers {
        register.push(qudit(carrier)?);
    }
    inline(register_placement(head, &register, options))
}

#[pulse::kernel]
fn runtime_register(slots: i64, options: &RegisterPulses) -> BuildResult<()> {
    let head = runtime_qudit(0)?;
    let mut register = Vec::new();
    for slot in 1..=slots {
        register.push(runtime_qudit(slot)?);
    }
    inline(register_placement(head, &register, options))
}

#[test]
fn fixed_and_runtime_registers_match_python_in_carrier_order() -> BuildResult<()> {
    let document = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/surface17-inline.json"
    ))
    .unwrap();
    let system = pulse::system::QuantumSystem::from_dict(&document).unwrap();
    let target = system.target().unwrap();
    let range = system.register(&(0..2).collect::<Vec<_>>()).unwrap();
    assert_eq!(range.carriers(), [0, 1]);
    let selection = system.register(&[3, 1]).unwrap();
    let options = RegisterPulses {
        head_cycles: 24,
        first_cycles: 40,
        cycle_step: 8,
    };
    let fixed = fixed_register(&target, selection.carriers(), &options)?;
    assert_eq!(fixed.packed_words(), python_words("register_physical"));

    let runtime = runtime_register(&target, 2, &options)?;
    assert_eq!(runtime.packed_words(), python_words("register_runtime"));
    let compiled = pulse::compile(&runtime, &pulse::CompileOptions::default()).unwrap();
    for [head, first, second] in [[0, 3, 1], [1, 0, 2]] {
        let scheduled = compiled.lower_placed(&[], &[head, first, second]).unwrap();
        let events = scheduled.events(10).unwrap();
        let durations = events
            .root_events()
            .iter()
            .filter_map(|event| match event.kind {
                pulse::EventKind::Timed {
                    qudit: Some(qudit),
                    duration_cycles: Some(cycles),
                    ..
                } => Some((qudit, cycles)),
                _ => None,
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        assert_eq!(durations, [(head, 24), (first, 40), (second, 48)].into());
    }
    Ok(())
}

#[pulse::kernel]
fn measure_and_react() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    let waveform = square(40, 0.05)?;
    if readout(&mut acquisition, waveform)? {
        let correction = square(20, 0.5)?;
        drive(&mut control, correction)?;
    }
    Ok(())
}

#[test]
fn feedback_measurement_matches_builder() -> BuildResult<()> {
    let expected = words(|k| {
        let qudit = k.qudit(0)?;
        let mut drive = k.drive_line(&qudit)?;
        let mut readout = k.readout_line(&qudit)?;
        let waveform = k.square(40, 0.05)?;
        let condition = k.readout(&mut readout, waveform)?;
        k.if_(condition, |k, taken| {
            if taken {
                let correction = k.square(20, 0.5)?;
                k.drive(&mut drive, correction)?;
            }
            Ok(())
        })
    })?;
    let target = surface_target();
    let program = measure_and_react(&target)?;
    let observed = program.packed_words();
    assert_eq!(observed, expected);
    packed_opcodes::report("measure_and_react", observed);
    Ok(())
}

#[pulse::kernel]
fn bare_feedback(carrier: i64, probe_cycles: &[i64]) {
    let __pulse_builder = "ordinary Rust local";
    let qudit = qudit(carrier)?;
    let mut drive_line = get_drive_line(&qudit)?;
    let mut readout_line = get_readout_line(&qudit)?;
    assert_eq!(__pulse_builder, "ordinary Rust local");
    for &cycles in probe_cycles {
        if readout(&mut readout_line, square(cycles, 0.05)?)? {
            drive(&mut drive_line, square(20, 0.5)?)?;
        }
    }
}

#[pulse::kernel(helper)]
fn measure_carrier(carrier: pulse::Qudit) -> BuildResult<pulse::Measurement> {
    let mut acquisition = readout_line(&carrier)?;
    readout(&mut acquisition, square(40, 0.05)?)
}

#[pulse::kernel(helper)]
fn correct(line: &mut pulse::DriveLine) {
    drive(line, square(20, 0.5)?)?;
}

#[pulse::kernel]
fn feedback_with_helpers() {
    let outcome = inline(measure_carrier(qudit(0)?))?;
    let carrier = qudit(0)?;
    let mut control = drive_line(&carrier)?;
    if outcome {
        inline(correct(&mut control))?;
    }
}

#[test]
fn bare_helpers_record_on_the_callers_lines_and_return_measurements() -> BuildResult<()> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let expected = pulse::Kernel::new("feedback_with_helpers", &target, |k| {
        let carrier = k.qudit(0)?;
        let mut acquisition = k.readout_line(&carrier)?;
        let probe = k.square(40, 0.05)?;
        let outcome = k.readout(&mut acquisition, probe)?;
        let mut control = k.drive_line(&carrier)?;
        k.if_(outcome, |k, excited| {
            if excited {
                let pulse = k.square(20, 0.5)?;
                k.drive(&mut control, pulse)?;
            }
            Ok(())
        })
    })?;
    let observed = feedback_with_helpers(&target)?;
    assert_eq!(observed.packed_words(), expected.packed_words());
    assert_eq!(
        observed.packed_words(),
        python_words("feedback_with_helpers")
    );
    Ok(())
}

struct Feedback {
    correction_amplitude: f64,
    probes: usize,
}

impl Feedback {
    #[pulse::kernel(helper)]
    fn measure(&mut self, carrier: pulse::Qudit) -> BuildResult<pulse::Measurement> {
        self.probes += 1;
        inline(measure_carrier(carrier))
    }

    #[pulse::kernel(helper)]
    fn apply(&self, line: &mut pulse::DriveLine, cycles: i64) {
        drive(line, square(cycles, self.correction_amplitude)?)?;
    }
}

#[pulse::kernel]
fn feedback_with_helper_methods(correction_amplitude: f64) {
    let mut feedback = Feedback {
        correction_amplitude,
        probes: 0,
    };
    let outcome = inline(feedback.measure(qudit(0)?))?;
    assert_eq!(feedback.probes, 1);
    let carrier = qudit(0)?;
    let mut control = drive_line(&carrier)?;
    if outcome {
        inline(feedback.apply(&mut control, 20))?;
    }
}

#[test]
fn bare_helper_methods_match_python() -> BuildResult<()> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let observed = feedback_with_helper_methods(&target, 0.5)?;
    assert_eq!(
        observed.packed_words(),
        python_words("feedback_with_helpers")
    );
    packed_opcodes::report("feedback_with_helper_methods", observed.packed_words());
    Ok(())
}

#[pulse::kernel]
fn bare_repetition(order: &mut Vec<&'static str>, rounds: i64) -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let line_ref = &mut line;
    drive(
        {
            order.push("line");
            &mut *line_ref
        },
        square(
            {
                order.push("shape");
                20
            },
            0.25,
        )?,
    )?;
    for _ in 0..rounds {
        drive(line_ref, square(40, 0.25)?)?;
        wait(&mut *line_ref, 16)?;
    }
    Ok(())
}

#[test]
fn bare_kernel_records_branches_and_nested_operations() -> BuildResult<()> {
    let target = surface_target();
    assert_eq!(
        bare_feedback(&target, 0, &[40])?.packed_words(),
        measure_and_react(&target)?.packed_words()
    );

    let mut order = Vec::new();
    let observed = bare_repetition(&target, &mut order, 8)?;
    assert_eq!(order, ["line", "shape"]);
    let expected = pulse::Kernel::new("bare_repetition", &target, |k| {
        let qudit = k.qudit(0)?;
        let mut line = k.drive_line(&qudit)?;
        let pulse = k.square(20, 0.25)?;
        k.drive(&mut line, pulse)?;
        k.repeat(0, 8, 1, |k| {
            let pulse = k.square(40, 0.25)?;
            k.drive(&mut line, pulse)?;
            k.wait(&mut line, 16)
        })
    })?;
    assert_eq!(observed.packed_words(), expected.packed_words());
    Ok(())
}

#[pulse::kernel]
fn conditional_calibration() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    let probe = square(40, 0.05)?;
    let first = readout(&mut acquisition, probe)?;
    let second = readout(&mut acquisition, probe)?;
    let low = Chosen::select(first, Chosen::value(1), Chosen::value(0))?;
    let high = Chosen::select(second, Chosen::value(2), Chosen::value(0))?;
    let __pulse_taken = true;
    if (low + high)?.eq(2) {
        if __pulse_taken {
            let correction = square(20, 0.5)?;
            drive(&mut control, correction)?;
        }
    } else if first {
        wait(&mut control, 20)?;
    }
    Ok(())
}

#[test]
fn chosen_calibration_matches_builder() -> BuildResult<()> {
    let expected = words(|k| {
        let qudit = k.qudit(0)?;
        let mut drive = k.drive_line(&qudit)?;
        let mut readout = k.readout_line(&qudit)?;
        let probe = k.square(40, 0.05)?;
        let first = k.readout(&mut readout, probe)?;
        let second = k.readout(&mut readout, probe)?;
        let condition = !Cond::from(first) & second;
        k.if_short_circuit(&condition, |k, taken| {
            if taken {
                let correction = k.square(20, 0.5)?;
                k.drive(&mut drive, correction)?;
            } else {
                k.if_(first, |k, taken| {
                    if taken {
                        k.wait(&mut drive, 20)?;
                    }
                    Ok(())
                })?;
            }
            Ok(())
        })
    })?;
    let target = surface_target();
    let program = conditional_calibration(&target)?;
    let observed = program.packed_words();
    assert_eq!(observed, expected);
    packed_opcodes::report("conditional_calibration", observed);
    Ok(())
}

#[pulse::kernel]
fn selected_amplitude() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    let probe = square(40, 0.05)?;
    let measured = readout(&mut acquisition, probe)?;
    let amplitude = if measured { 0.3 } else { 0.1 };
    let waveform = square(20, amplitude)?;
    drive(&mut control, waveform)
}

#[test]
fn expression_choices_match_python() -> BuildResult<()> {
    let target = surface_target();
    let program = selected_amplitude(&target)?;
    let observed = program.packed_words();
    assert_eq!(observed, python_words("selected_amplitude"));
    packed_opcodes::report("selected_amplitude", observed);
    Ok(())
}

#[pulse::kernel]
fn joined_amplitude() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    let probe = square(40, 0.05)?;
    let measured = readout(&mut acquisition, probe)?;
    let amplitude;
    if measured {
        amplitude = 0.3;
    } else {
        amplitude = 0.1;
    }
    let pulse = square(20, amplitude)?;
    drive(&mut control, pulse)
}

#[pulse::kernel]
fn joined_amplitude_and_phase() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    let probe = square(40, 0.05)?;
    let measured = readout(&mut acquisition, probe)?;
    let values = if measured { (0.3, 0.25) } else { (0.1, 0.125) };
    set_phase(control.tone(), values.map(|value| value.1))?;
    let pulse = square(20, values.map(|value| value.0))?;
    drive(&mut control, pulse)
}

#[test]
fn joins_a_local_assigned_in_both_recorded_arms() -> BuildResult<()> {
    let target = surface_target();
    for (case, program) in [
        ("joined_amplitude", joined_amplitude(&target)?),
        (
            "joined_amplitude_and_phase",
            joined_amplitude_and_phase(&target)?,
        ),
    ] {
        let observed = program.packed_words();
        assert_eq!(observed, python_words(case), "{case}");
        packed_opcodes::report(case, observed);
    }
    Ok(())
}

#[pulse::kernel]
fn chosen_match() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    let probe = square(40, 0.05)?;
    let first = readout(&mut acquisition, probe)?;
    let second = readout(&mut acquisition, probe)?;
    let low = if first { 1 } else { 0 };
    let high = if second { 2 } else { 0 };
    match (low + high)? {
        1 | 2 => {
            let pulse = square(20, 0.25)?;
            drive(&mut control, pulse)?;
        }
        2 | 3 => wait(&mut control, 20)?,
        _ => {
            let pulse = square(20, 0.125)?;
            drive(&mut control, pulse)?;
        }
    }
    Ok(())
}

#[test]
fn literal_match_uses_first_arm_and_matches_python() -> BuildResult<()> {
    let expected = words(|k| {
        let qudit = k.qudit(0)?;
        let mut drive = k.drive_line(&qudit)?;
        let mut readout = k.readout_line(&qudit)?;
        let probe = k.square(40, 0.05)?;
        let first = k.readout(&mut readout, probe)?;
        let second = k.readout(&mut readout, probe)?;
        k.if_(first, |_, _| Ok(()))?;
        let low = Chosen::select(first, Chosen::value(1), Chosen::value(0))?;
        k.if_(second, |_, _| Ok(()))?;
        let high = Chosen::select(second, Chosen::value(2), Chosen::value(0))?;
        k.match_(&(low + high)?, &[&[1, 2], &[2, 3]], |k, arm| {
            if arm == 1 {
                return k.wait(&mut drive, 20);
            }
            let pulse = k.square(20, if arm == 0 { 0.25 } else { 0.125 })?;
            k.drive(&mut drive, pulse)
        })
    })?;
    let target = surface_target();
    let program = chosen_match(&target)?;
    let observed = program.packed_words();
    assert_eq!(observed, expected);
    assert_eq!(observed, python_words("match_chosen"));
    packed_opcodes::report("match_chosen", observed);
    Ok(())
}

#[pulse::kernel]
fn host_match(mode: u8) {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    match mode {
        1 | 2 => wait(&mut control, 20)?,
        3 => wait(&mut control, 40)?,
        _ => wait(&mut control, 60)?,
    }
}

#[test]
fn literal_host_match_traces_only_the_selected_arm() -> BuildResult<()> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    for (mode, duration) in [(0, 60), (1, 20), (2, 20), (3, 40)] {
        let expected = words(|k| {
            let qudit = k.qudit(0)?;
            let mut drive = k.drive_line(&qudit)?;
            k.wait(&mut drive, duration)
        })?;
        assert_eq!(host_match(&target, mode)?.packed_words(), expected);
    }
    Ok(())
}

#[pulse::kernel]
fn host_iterators(early: bool) {
    let q = qudit(0)?;
    let mut control = drive_line(&q)?;
    let amplitudes = [0.125, 0.25, 0.375, 0.5];
    let durations = [20, 40, 60, 80];
    let mut completed = true;
    for (index, (duration, amplitude)) in durations.into_iter().rev().zip(amplitudes).enumerate() {
        if index == 1 {
            continue;
        }
        if early && index == 3 {
            completed = false;
            break;
        }
        drive(&mut control, square(duration, amplitude)?)?;
    }
    if completed {
        wait(&mut control, 12)?;
    }
}

#[pulse::kernel]
fn host_collections() {
    let q = qudit(0)?;
    let mut control = drive_line(&q)?;
    let selected: Vec<_> = [10, 20, 30, 40]
        .into_iter()
        .filter(|&cycles| cycles > 10)
        .map(|cycles| cycles * 2)
        .collect();
    let [first, remaining @ ..] = selected.as_slice() else {
        unreachable!("the filter leaves three durations");
    };
    let mut remaining = remaining.to_vec();
    remaining.splice(1.., [90, 100]);
    for duration in std::iter::once(*first).chain(remaining) {
        drive(&mut control, square(duration, 0.25)?)?;
    }
}

#[test]
fn host_iterators_and_collections_match_python() -> BuildResult<()> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    for (case, observed) in [
        ("host_iteration_complete", host_iterators(&target, false)?),
        ("host_iteration_break", host_iterators(&target, true)?),
        ("host_comprehension", host_collections(&target)?),
    ] {
        assert_eq!(observed.packed_words(), python_words(case), "{case}");
        packed_opcodes::report(case, observed.packed_words());
    }
    Ok(())
}

#[pulse::kernel]
fn tracing_assertion(duration: i64, formatted: &mut bool) {
    let () = assert!(duration >= 20, "{duration} cycles, need {}", {
        *formatted = true;
        20
    });
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    drive(&mut control, square(duration, 0.25)?)?;
}

#[test]
fn tracing_assertions_preserve_the_python_diagnostic_and_success_words() -> BuildResult<()> {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../tests/builder_oracle.json")).unwrap();
    let expected = oracle["tracing_assertion_passes"]["packed_words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| word.as_i64().unwrap())
        .collect::<Vec<_>>();
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let mut formatted = false;
    let observed = tracing_assertion(&target, 40, &mut formatted)?;
    assert!(!formatted);
    assert_eq!(observed.packed_words(), expected);
    packed_opcodes::report("tracing_assertion", observed.packed_words());

    let error = tracing_assertion(&target, 10, &mut formatted)
        .err()
        .expect("a failed recording assertion");
    assert!(formatted);
    assert_eq!(
        error.to_string(),
        "assertion failed in kernel: 10 cycles, need 20"
    );
    assert_eq!(
        oracle["tracing_assertion_fails"]["error"]["kind"],
        "CompilationError"
    );
    assert_eq!(
        oracle["tracing_assertion_fails"]["error"]["code"],
        "kernel_raised"
    );
    assert_eq!(error.error_code(), Some(pulse::ErrorCode::KernelRaised));

    let line = line!() + 3;
    #[pulse::kernel]
    fn failed_assertion() {
        assert!(false);
    }
    let bare = failed_assertion(&target)
        .err()
        .expect("a failed recording assertion");
    assert_eq!(bare.to_string(), "assertion failed in kernel");
    let pulse::BuildError::AssertionFailed { location, .. } = bare else {
        panic!("expected a recording assertion");
    };
    assert_eq!((location.file(), location.line()), (file!(), line));
    Ok(())
}

#[test]
fn kernel_waveform_diagnostics_point_to_the_operation() -> BuildResult<()> {
    let gaussian_line = line!() + 4;
    #[pulse::kernel]
    fn gaussian_probe(sigma: f64) {
        let mut control = drive_line(&qudit(0)?)?;
        let pulse = gaussian(40, 0.1, sigma)?;
        drive(&mut control, pulse)?;
    }

    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let options = pulse::CompileOptions::default();
    let accepted = gaussian_probe(&target, 10.0)?;
    pulse::compile(&accepted, &options).expect("a positive Gaussian sigma compiles");

    let rejected = gaussian_probe(&target, 0.0)?;
    let error = pulse::compile(&rejected, &options)
        .expect_err("the native decoder rejects a zero Gaussian sigma");
    let pulse::CompileError::Native {
        location: Some(location),
        ..
    } = &error
    else {
        panic!("expected a diagnostic at the Gaussian operation, received {error}");
    };
    assert_eq!((location.file(), location.line()), (file!(), gaussian_line));
    assert!(
        error
            .to_string()
            .contains("gaussian sigma must be positive")
    );
    Ok(())
}

#[pulse::kernel]
fn nested_sync() -> BuildResult<()> {
    let q0 = qudit(0)?;
    let q1 = qudit(1)?;
    let mut d0 = drive_line(&q0)?;
    let mut d1 = drive_line(&q1)?;
    let mut r0 = readout_line(&q0)?;
    wait(&mut d1, 12)?;
    sync(&mut pulse::lines![([&mut d0, (&mut d1,)],), [&mut r0]])?;
    sync(&mut pulse::lines![(&mut d0,)])?;
    drive(&mut d0, square(20, 0.25)?)
}

#[test]
fn nested_lines_sync_in_python_order() -> BuildResult<()> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let observed = nested_sync(&target)?;
    assert_eq!(observed.packed_words(), python_words("nested_sync"));
    packed_opcodes::report("nested_sync", observed.packed_words());
    Ok(())
}

#[pulse::kernel]
fn runtime_lengths(length: pulse::Param<f64>) -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut drive_line = drive_line(&qudit)?;
    variable_wait(&mut drive_line, length.expr() + 3.0, 2, Some(48))?;
    let duration = (length.expr() * 2.0 + 0.5).cast(pulse::NumericType::I64);
    drive(&mut drive_line, square(duration, 0.25)?)
}

#[test]
fn dynamic_wait_and_waveform_lengths_match_python() -> BuildResult<()> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let observed = runtime_lengths(&target, pulse::Param::<f64>::new(0, "length"))?;
    assert_eq!(observed.packed_words(), python_words("runtime_lengths"));
    packed_opcodes::report("runtime_lengths", observed.packed_words());
    Ok(())
}

#[pulse::kernel]
fn numeric_parameter_math() {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let amplitude = pulse::Param::<f64>::new(0, "amplitude");
    let gain = -(amplitude.expr() + 0.125) * 0.5 / 2.0 - 0.0625;
    drive(&mut control, square(40, gain)?)?;
}

#[pulse::kernel]
fn specialized_amplitude(amplitude: f64) {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    drive(&mut control, square(40, amplitude.abs().min(0.5))?)?;
}

#[test]
fn numeric_runtime_and_host_parameters_match_python() -> BuildResult<()> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let runtime = numeric_parameter_math(&target)?;
    let specialized = specialized_amplitude(&target, -0.25)?;
    assert_eq!(runtime.parameters().len(), 1);
    assert!(specialized.parameters().is_empty());
    assert!(runtime.warnings().is_empty());
    assert!(specialized.warnings().is_empty());
    for (case, observed) in [
        ("numeric_parameter_math", runtime.packed_words()),
        ("specialized_amplitude", specialized.packed_words()),
    ] {
        assert_eq!(observed, python_words(case));
        packed_opcodes::report(case, observed);
    }
    Ok(())
}

#[test]
fn explicit_specialization_warning_matches_python_text_and_reports_its_rust_location()
-> BuildResult<()> {
    let expected_line = line!() + 3;
    #[pulse::kernel]
    fn warned_amplitude(amplitude: f64, check_units: bool) {
        let value = pulse::Param::<f64>::static_value(amplitude, "abs()");
        use pulse::Param;
        let _ = Param::static_value(amplitude, "min()");
        if check_units {
            enable_unit_warnings();
        }
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        drive(&mut control, square(40, value.abs().min(0.5))?)?;
    }

    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let recorded = warned_amplitude(&target, -0.25, false)?;
    assert!(recorded.parameters().is_empty());
    assert_eq!(
        recorded.packed_words(),
        python_words("specialized_amplitude")
    );
    let variant = warned_amplitude(&target, -0.375, false)?;
    assert_ne!(recorded.packed_words(), variant.packed_words());

    let expected: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/specialization_warning.json"
    ))
    .unwrap();
    let [warning] = recorded.warnings() else {
        panic!("expected a single specialization warning");
    };
    assert_eq!(warning.location.file(), file!());
    assert_eq!(warning.location.line(), expected_line);
    assert_eq!(warning.parameter, "amplitude");
    assert_eq!(warning.operation, "abs()");
    let python_line = expected["line"].as_u64().unwrap();
    let expected_text = expected["message"].as_str().unwrap().replace(
        &format!("at line {python_line},"),
        &format!("at line {expected_line},"),
    );
    assert!(recorded.unit_warnings().is_empty());
    let with_units = warned_amplitude(&target, -0.25, true)?;
    assert_eq!(with_units.packed_words(), recorded.packed_words());
    assert_eq!(with_units.warnings(), recorded.warnings());
    assert_eq!(with_units.unit_warnings().len(), 1);
    let warnings: [&dyn pulse::PulseWarning; 2] =
        [&with_units.warnings()[0], &with_units.unit_warnings()[0]];
    assert_eq!(warnings[0].to_string(), expected_text);
    assert!(
        warnings[1]
            .to_string()
            .starts_with("square(): duration 40 has no units")
    );
    let compiled = pulse::compile(&recorded, &pulse::CompileOptions::default()).unwrap();
    assert_eq!(compiled.warnings(), recorded.warnings());
    assert!(compiled.parameters().is_empty());
    compiled.lower(&[]).unwrap();
    Ok(())
}

#[pulse::kernel]
fn bare_boolean_conditions() {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    let first = readout(&mut acquisition, square(40, 0.05)?)?;
    let second = readout(&mut acquisition, square(40, 0.06)?)?;
    if first {
        if !second {
            drive(&mut control, square(20, 0.1)?)?;
        }
    }
    if !first {
        drive(&mut control, square(20, 0.2)?)?;
    } else if second {
        drive(&mut control, square(20, 0.2)?)?;
    }
    let both = Cond::all([Cond::from(first), !Cond::from(second)]);
    if &both {
        if first {
            if !second {
                drive(&mut control, square(20, 0.3)?)?;
            }
        }
        if !both.clone() {
            panic!("the retained condition already holds in this arm");
        }
    }
    let neither_first = !Cond::from(first);
    let neither_second = !Cond::from(second);
    for (condition, amplitude) in [
        (both, 0.4),
        (Cond::any([first, second]), 0.5),
        (neither_first.clone() & neither_second.clone(), 0.6),
        (neither_first.clone() | neither_second.clone(), 0.7),
        (neither_first ^ neither_second, 0.8),
    ] {
        if condition {
            drive(&mut control, square(20, amplitude)?)?;
        }
    }
}

#[test]
fn bare_measurement_boolean_conditions_match_python() -> BuildResult<()> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let recorded = bare_boolean_conditions(&target)?;
    assert_eq!(recorded.packed_words(), python_words("boolean_conditions"));
    packed_opcodes::report("boolean_conditions", recorded.packed_words());
    Ok(())
}

#[pulse::kernel]
fn measurement_parity() {
    let q = qudit(0)?;
    let mut control = drive_line(&q)?;
    let mut acquisition = readout_line(&q)?;
    let first = readout(&mut acquisition, square(40, 0.05)?)?;
    let second = readout(&mut acquisition, square(40, 0.06)?)?;
    if Cond::from(is_set(first)?) ^ is_set(second)? {
        drive(&mut control, square(20, 0.5)?)?;
    }
}

#[test]
fn bare_measurement_parity_matches_python() -> Result<(), Box<dyn std::error::Error>> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))?;
    let recorded = measurement_parity(&target)?;
    assert_eq!(recorded.packed_words(), python_words("measurement_parity"));
    packed_opcodes::report("measurement_parity", recorded.packed_words());
    pulse::compile(&recorded, &pulse::CompileOptions::default())?.lower(&[])?;
    Ok(())
}

#[pulse::kernel]
fn negated_classical_bit() {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    let outcome = readout(&mut acquisition, square(40, 0.05)?)?;
    let mut report = pulse::ClassicalFunction::new("report_bit__1", 100.0);
    report.args = vec![pulse::ClassicalType::Bits(1)];
    report.results = vec![pulse::ClassicalType::Bits(1)];
    let mut call = submit_classical(
        &report,
        &[pulse::ClassicalArgument::Measurements(&[outcome])],
    )?;
    let reply = wait_classical(&mut call, None)?;
    let [pulse::ClassicalAnswer::Bit(answer)] = reply.answers.as_slice() else {
        panic!("the decoder should return one bit");
    };
    if !*answer {
        drive(&mut control, square(20, 0.4)?)?;
    }
}

#[test]
fn bare_negated_classical_bit_matches_python() -> BuildResult<()> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let recorded = negated_classical_bit(&target)?;
    assert_eq!(
        recorded.packed_words(),
        python_words("negated_classical_bit")
    );
    Ok(())
}

#[pulse::kernel]
fn arm_local_lines() -> BuildResult<()> {
    let q0 = qudit(0)?;
    let q1 = qudit(1)?;
    let q2 = qudit(2)?;
    let mut acquisition = readout_line(&q0)?;
    let measured = readout(&mut acquisition, square(40, 0.05)?)?;
    let mut control = drive_line(&q1)?;
    if measured {
        set_phase(control.tone(), 0.25)?;
        drive(&mut control, square(20, 0.25)?)?;
        let mut spare = drive_line(&q2)?;
        drive(&mut spare, square(20, 0.0625)?)?;
    } else {
        shift_frequency(control.tone(), 1e6)?;
        wait(&mut control, 20)?;
    }
    drive(&mut control, square(20, 0.125)?)
}

#[pulse::kernel]
fn line_containers() -> BuildResult<()> {
    let q0 = qudit(0)?;
    let q1 = qudit(1)?;
    let d0 = drive_line(&q0)?;
    let d1 = drive_line(&q1)?;
    let mut lines = vec![d0];
    lines.push(d1);
    let mut first = lines.remove(0);
    drive(&mut first, square(20, 0.25)?)?;
    lines.insert(0, first);
    shift_phase(lines[0].tone(), 0.25)?;
    drive(&mut lines[0], square(20, 0.125)?)?;
    lines.remove(0);
    drive(&mut lines[0], square(20, 0.375)?)
}

#[test]
fn branch_local_and_contained_lines_match_python() -> BuildResult<()> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    for (case, observed) in [
        ("arm_local_lines", arm_local_lines(&target)?),
        ("line_containers", line_containers(&target)?),
    ] {
        assert_eq!(observed.packed_words(), python_words(case), "{case}");
        packed_opcodes::report(case, observed.packed_words());
    }
    Ok(())
}

#[pulse::kernel]
fn time_arithmetic() -> BuildResult<()> {
    let offset = pulse::NS.checked_scale(10.0)?;
    let length = offset
        .checked_add(&pulse::US.checked_scale(0.05)?)?
        .checked_sub(&offset)?
        .checked_div(2.0)?;
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    drive(&mut control, square(length, 0.25)?)
}

#[test]
fn arithmetic_on_rust_times_matches_python_cycles() -> BuildResult<()> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let observed = time_arithmetic(&target)?;
    assert_eq!(observed.packed_words(), python_words("time_arithmetic"));
    packed_opcodes::report("time_arithmetic", observed.packed_words());
    Ok(())
}

#[pulse::kernel]
fn shaped_waveforms() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut drive = drive_line(&qudit)?;
    let a = gaussian_square(20, 0.2, 2.0, 12)?;
    let b = tanh_ramp(20, 0.1, 3.0)?;
    let product = wf_mul(a, b)?;
    let derivative = derivative(product)?;
    let difference = wf_sub(derivative, a)?;
    let pulse = wf_scale_complex(difference, 0.5, 0.125)?;
    drive(&mut drive, pulse)
}

#[pulse::kernel]
fn waveform_samples_and_tones() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut drive = drive_line(&qudit)?;
    set_frequency(drive.tone(), 5.01e9)?;
    let gaussian = gaussian(24, 0.25, 4.0)?;
    let drag = drag(24, 0.125, 4.0, 0.5)?;
    let inverted = wf_neg(drag)?;
    let combined = wf_add(gaussian, inverted)?;
    drive(&mut drive, combined)?;
    let cosine = cosine(24, 0.2)?;
    let gain = pulse::Param::<f64>::new(0, "gain");
    let scaled = wf_scale(cosine, -gain.expr())?;
    drive(&mut drive, scaled)?;
    let sampled = custom_samples(&[0.125, 0.25, 0.5, 0.25])?;
    drive(&mut drive, sampled)
}

#[pulse::kernel]
fn expectation_paths() -> BuildResult<()> {
    let q0 = qudit(0)?;
    let q1 = qudit(1)?;
    let mut drive = drive_line(&q0)?;
    let mut readout = readout_line(&q0)?;
    let pulse = square(12, 0.2)?;
    drive(&mut drive, pulse)?;
    expectation(&[q0], "photon_number")?;
    expectation(&[q0, q1], "photon_number")?;
    wait(&mut readout, 2)
}

#[pulse::kernel]
fn probe_block() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut line = readout_line(&qudit)?;
    block(pulse::BlockPolicy::Asap, "scheduled_probe", None, {
        let envelope = square(80, 0.05)?;
        let probe = probe(&mut line, envelope)?;
        let weights = square(48, 1.0)?;
        acquire(probe, weights, 12, &[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])?;
    })
}

#[test]
fn bare_timing_blocks_record_nested_conditions_and_match_explicit_words() -> BuildResult<()> {
    #[pulse::kernel]
    fn timed_reset() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        block(pulse::BlockPolicy::Asap, "outer", None, {
            if readout(&mut acquisition, square(40, 0.05)?)? {
                block(pulse::BlockPolicy::Alap, "inner", Some(24), {
                    drive(&mut control, square(20, 0.5)?)?;
                })?;
            }
        })
    }

    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let mut builder = KernelBuilder::for_target(&target);
    let qudit = builder.qudit(0)?;
    let mut control = builder.drive_line(&qudit)?;
    let mut acquisition = builder.readout_line(&qudit)?;
    builder.block(pulse::BlockPolicy::Asap, "outer", None, |builder| {
        let probe = builder.square(40, 0.05)?;
        let measured = builder.readout(&mut acquisition, probe)?;
        builder.if_(measured, |builder, taken| {
            if taken {
                builder.block(pulse::BlockPolicy::Alap, "inner", Some(24), |builder| {
                    let flip = builder.square(20, 0.5)?;
                    builder.drive(&mut control, flip)
                })?;
            }
            Ok(())
        })
    })?;
    assert_eq!(timed_reset(&target)?.packed_words(), builder.words()?);
    Ok(())
}

#[pulse::kernel]
fn classical_feedback() -> BuildResult<()> {
    use pulse::{ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType, Comparison};

    let qudit = qudit(0)?;
    let mut drive = drive_line(&qudit)?;
    let mut readout = readout_line(&qudit)?;
    let probe = square(40, 0.05)?;
    let measurement = readout(&mut readout, probe)?;
    let mut score = ClassicalFunction::new("score__1", 100.0);
    score.minimum_ns = 60.0;
    score.nominal_ns = 80.0;
    score.args = vec![ClassicalType::Bits(1), ClassicalType::F64];
    score.results = vec![ClassicalType::F64];
    let mut call = submit_classical(
        &score,
        &[
            ClassicalArgument::Measurements(&[measurement]),
            ClassicalArgument::Numbers(&[0.5.into()]),
        ],
    )?;
    let reply = wait_classical(&mut call, None)?;
    let [ClassicalAnswer::Number(answer)] = reply.answers.as_slice() else {
        panic!("score returns one number");
    };
    if compare_classical(
        Comparison::Greater,
        answer.clone(),
        0.25,
        pulse::NumericType::F64,
    )? {
        let correction = square(20, 0.2)?;
        drive(&mut drive, correction)?;
    }
    Ok(())
}

#[test]
fn explicit_probe_tone_matches_python() -> BuildResult<()> {
    #[pulse::kernel]
    fn explicit_probe_tone() {
        let first = qudit(0)?;
        let second = qudit(1)?;
        let mut line = readout_line(&first)?;
        let shared = readout_line(&second)?;
        let signal = probe_with_tone(&mut line, square(60, 0.03)?, shared.tone())?;
        let weights = square(40, 1.0)?;
        acquire(signal, weights, 8, &[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])?;
    }

    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let kernel = explicit_probe_tone(&target)?;
    assert_eq!(kernel.packed_words(), python_words("explicit_probe_tone"));
    Ok(())
}

#[test]
fn waveform_expectation_acquisition_and_classical_examples_match_python() -> BuildResult<()> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    for (case, recorded) in [
        ("waveform_shapes", shaped_waveforms(&target)?),
        (
            "waveform_samples_and_tones",
            waveform_samples_and_tones(&target)?,
        ),
        ("expectation_paths", expectation_paths(&target)?),
        ("probe_block", probe_block(&target)?),
        ("classical_answer", classical_feedback(&target)?),
    ] {
        assert_eq!(recorded.packed_words(), python_words(case), "{case}");
        packed_opcodes::report(case, recorded.packed_words());
    }
    Ok(())
}

#[pulse::kernel]
fn timed_rounds() -> BuildResult<()> {
    limit_cycles(120)?;
    let q0 = qudit(0)?;
    let q1 = qudit(1)?;
    let mut d0 = drive_line(&q0)?;
    let mut d1 = drive_line(&q1)?;
    let pulse = square(40, 0.1)?;
    for _ in 0..3 {
        drive(&mut d0, pulse)?;
        sync(&mut d0, &mut d1)?;
        round_period_at(60, "m3_builder_oracle.py", 9)?;
    }
    Ok(())
}

#[pulse::kernel]
fn baseband_coupling() -> BuildResult<()> {
    let qudit = qudit(14)?;
    limit_cycles(120)?;
    let mut flux = coupling_line(&[qudit])?;
    let mut control = drive_line(&qudit)?;
    name_line(&mut flux, "flux")?;
    name_line(&mut control, "d")?;
    for _ in 0..3 {
        let pulse = square(20, 0.25)?;
        drive_coupling(&mut flux, pulse)?;
        wait(&mut control, 4)?;
        sync(&mut flux, &mut control)?;
    }
    Ok(())
}

#[test]
fn line_synchronization_keeps_fixed_rounds_rolled() -> BuildResult<()> {
    let target = surface_target();
    for (case, program) in [
        ("timed_period", timed_rounds(&target)?),
        ("baseband_coupling", baseband_coupling(&target)?),
    ] {
        let observed = program.packed_words();
        assert_eq!(observed, python_words(case), "{case}");
        packed_opcodes::report(case, observed);
    }
    Ok(())
}

#[pulse::kernel]
fn move_sites() -> BuildResult<()> {
    use pulse::SiteMove;

    let q0 = qudit(0)?;
    let q1 = qudit(1)?;
    let mut mover = move_line(0)?;
    let mut control = drive_line(&q0)?;
    move_qudits(
        &mut mover,
        &[
            SiteMove {
                qudit: q1,
                source: Some(1),
                destination: 3,
            },
            SiteMove {
                qudit: q0,
                source: Some(0),
                destination: 2,
            },
        ],
        6,
    )?;
    sync(&mut mover, &mut control)?;
    move_qudits(
        &mut mover,
        &[
            SiteMove {
                qudit: q0,
                source: Some(2),
                destination: 0,
            },
            SiteMove {
                qudit: q1,
                source: Some(3),
                destination: 1,
            },
        ],
        8,
    )
}

#[pulse::kernel]
fn numbered_sites() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let pulse = square(20, 0.25)?;
    drive(&mut control, pulse)?;
    record_site(0)?;
    wait(&mut control, 4)?;
    record_site(1)?;
    shift_phase(control.tone(), 0.5)?;
    record_site(2)
}

#[pulse::kernel]
fn named_envelope() -> BuildResult<()> {
    named_custom(12, "legacy_envelope")?;
    Ok(())
}

#[test]
fn motion_site_and_named_envelope_records_survive_macro_lowering() -> BuildResult<()> {
    let atoms = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/atom_array.json"
    ))
    .unwrap();
    let transmons = surface_target();
    for (case, program) in [
        ("motion", move_sites(&atoms)?),
        ("numbered_sites", numbered_sites(&transmons)?),
        ("legacy_callback", named_envelope(&transmons)?),
    ] {
        let observed = program.packed_words();
        assert_eq!(observed, python_words(case), "{case}");
        packed_opcodes::report(case, observed);
    }
    Ok(())
}

#[pulse::kernel]
fn rounded_wait() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    set_phase(control.tone(), 0.25)?;
    set_frequency(control.tone(), 5.05e9)?;
    let gap = pulse::Param::<f64>::new(0, "gap");
    variable_wait(&mut control, gap.expr().ceil().max(1.0), 0, Some(40))?;
    let pulse = square(20, 0.2)?;
    drive(&mut control, pulse)
}

#[pulse::kernel]
fn alternate_tone(frequency: f64) -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let pulse = square(20, 0.2)?;
    let tone = tone(frequency, 0.0)?;
    drive_with_tone(&mut line, pulse, tone)
}

#[pulse::kernel]
fn cat_coupling() -> BuildResult<()> {
    let storage = qudit(0)?;
    let buffer = qudit(1)?;
    let mut line = coupling_line(&[buffer, storage])?;
    let mut control = drive_line(&buffer)?;
    sync(&mut line, &mut control)?;
    let pump = pulse::Param::<f64>::new(0, "pump");
    let waveform = gaussian_square(
        pulse::NS.checked_scale(200.0)?,
        &pump,
        pulse::NS.checked_scale(8.0)?,
        pulse::NS.checked_scale(160.0)?,
    )?;
    let tone = coupling_tone(
        &line,
        pulse::CouplingPump {
            frequency_hz: 1e9,
            followers: [(0, 2), (1, -1)],
        },
    )?;
    drive_coupling_with_tone(&mut line, waveform, tone)?;
    let waveform = square(pulse::NS.checked_scale(200.0)?, 0.1)?;
    drive(&mut control, waveform)
}

#[pulse::kernel]
fn call_definition() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let definition = pulse::Definition {
        name: "oracle_measure",
        value_types: &[pulse::NumericType::F64],
        qudit_lines: &[pulse::DefinitionLines {
            drive: true,
            readout: true,
        }],
        coupling_lines: &[],
        measurements: 1,
        readouts: 1,
    };
    let amplitude = pulse::Param::<f64>::new(0, "amplitude");
    let measurements = call(&definition, &[qudit], &[amplitude.expr()])?;
    if measurements[0] {
        let pulse = square(20, 0.25)?;
        drive(&mut control, pulse)?;
    }
    Ok(())
}

#[test]
fn timed_tones_and_calibration_calls_match_python() -> BuildResult<()> {
    let transmons = surface_target();
    let cats =
        pulse::Target::from_json(include_str!("../../../tests/parity/targets/cat_chain.json"))
            .unwrap();
    let mut calibrated: serde_json::Value =
        serde_json::from_str(&transmons.canonical_json()).unwrap();
    calibrated["calibration_definitions"] =
        python_oracle()["definition_call"]["calibration_definitions"].clone();
    let calibrated = pulse::Target::from_json(calibrated.to_string()).unwrap();
    let tones = transmons.line_tones(0, pulse::LineRole::Drive).unwrap();
    for (case, program) in [
        ("retune_and_wait", rounded_wait(&transmons)?),
        (
            "alternate_transition",
            alternate_tone(&transmons, tones.frequencies_hz[&[1, 2]])?,
        ),
        ("coupling_lines_cat_qubits", cat_coupling(&cats)?),
        ("definition_call", call_definition(&calibrated)?),
    ] {
        let observed = program.packed_words();
        assert_eq!(observed, python_words(case), "{case}");
        packed_opcodes::report(case, observed);
    }
    Ok(())
}

#[pulse::kernel]
fn bare_early_exit() {
    let qudit = qudit(0)?;
    let mut drive_port = drive_line(&qudit)?;
    let mut readout_port = readout_line(&qudit)?;
    name_line(&mut drive_port, "d")?;
    name_line(&mut readout_port, "r")?;
    for _ in 0..3 {
        let measured = readout(&mut readout_port, square(40, 0.05)?)?;
        if !measured {
            break;
        }
        drive(&mut drive_port, square(20, 0.2)?)?;
        sync(&mut drive_port, &mut readout_port)?;
    }
}

#[pulse::kernel]
fn aliased_condition() {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    name_line(&mut control, "d")?;
    name_line(&mut acquisition, "r")?;
    let saved = readout(&mut acquisition, square(40, 0.05)?)?;
    let last = repeat_condition(0..3, "first", saved, {
        let measured = readout(&mut acquisition, square(40, 0.05)?)?;
        if saved {
            drive(&mut control, square(20, 0.2)?)?;
        }
        measured
    })?;
    if last {
        drive(&mut control, square(20, 0.3)?)?;
    }
}

#[test]
fn loop_exit_and_saved_condition_records_match_python() -> BuildResult<()> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    for (case, observed) in [
        ("loop_leave", bare_early_exit(&target)?),
        ("aliased_condition", aliased_condition(&target)?),
    ] {
        assert_eq!(observed.packed_words(), python_words(case), "{case}");
        packed_opcodes::report(case, observed.packed_words());
    }
    Ok(())
}

fn tracer_diagnostics_oracle() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/kernel_tracer_diagnostics.json"
    ))
    .unwrap()
}

#[pulse::kernel]
fn crossed_line_slots() -> BuildResult<()> {
    let mut lines = [drive_line(&qudit(0)?)?, drive_line(&qudit(1)?)?];
    let mut slots = [0, 1];
    for _ in 0..3 {
        drive(&mut lines[slots[0]], square(20, 0.125)?)?;
        wait(&mut lines[slots[0]], 12)?;
        let [first, second] = &mut lines;
        sync(first, second)?;
        slots[0] = slots[1];
    }
    drive(&mut lines[slots[0]], square(28, 0.25)?)
}

#[test]
fn crossed_line_slots_preserve_python_channels_and_durations()
-> Result<(), Box<dyn std::error::Error>> {
    let target = surface_target();
    let kernel = crossed_line_slots(&target)?;
    let options = pulse::CompileOptions {
        schedule: pulse::Schedule::Asap,
        ..Default::default()
    };
    let scheduled = pulse::compile(&kernel, &options)?.lower(&[])?;
    let expected: Vec<(i64, i64)> =
        serde_json::from_value(tracer_diagnostics_oracle()["crossed_line_slots"].clone())?;
    let mut observed: Vec<_> = scheduled
        .detail()?
        .pulses
        .iter()
        .filter(|event| event.kind == pulse::PulseKind::Drive)
        .map(|event| (event.qudit.unwrap(), event.duration_cycles.unwrap()))
        .collect();
    observed.sort_unstable();
    assert_eq!(observed, expected);
    Ok(())
}

#[pulse::kernel]
fn settled_rebound_aliases() -> BuildResult<()> {
    let mut readout_line = readout_line(&qudit(4)?)?;
    let mut settled = drive_line(&qudit(0)?)?;
    let mut round = drive_line(&qudit(1)?)?;
    let mut last_alias = drive_line(&qudit(2)?)?;
    let mut last_carried = drive_line(&qudit(3)?)?;
    let readout_waveform = square(40, 0.05)?;
    let marker = square(40, 0.125)?;
    let m0 = readout(&mut readout_line, readout_waveform)?;
    let m1 = readout(&mut readout_line, readout_waveform)?;
    let m2 = readout(&mut readout_line, readout_waveform)?;
    let mut alias = m1;
    let mut carried = m1;
    if m2 {
        if m2 {
            drive(&mut settled, marker)?;
        }
    }
    for _ in 0..2 {
        if alias {
            drive(&mut round, marker)?;
            wait(&mut round, 12)?;
        }
        carried = m0;
        alias = m2;
    }
    if alias {
        drive(&mut last_alias, marker)?;
    }
    if carried {
        drive(&mut last_carried, marker)?;
    }
    Ok(())
}

#[test]
fn settled_rebound_aliases_match_python_for_every_readout_outcome()
-> Result<(), Box<dyn std::error::Error>> {
    let target = surface_target();
    let kernel = settled_rebound_aliases(&target)?;
    let schedule = pulse::compile(&kernel, &pulse::CompileOptions::default())?.lower(&[])?;
    let detail = schedule.detail()?;
    let readouts = detail
        .pulses
        .iter()
        .filter(|event| event.kind == pulse::PulseKind::Readout)
        .map(|event| i64::try_from(event.index))
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(readouts.len(), 3);
    let expected: Vec<Vec<i64>> =
        serde_json::from_value(tracer_diagnostics_oracle()["settled_rebound_aliases"].clone())?;
    assert_eq!(expected.len(), 1 << readouts.len());
    for (mask, expected) in expected.into_iter().enumerate() {
        let mut observed: Vec<_> = detail
            .pulses
            .iter()
            .filter(|event| event.kind == pulse::PulseKind::Drive)
            .filter(|event| {
                event.conditions.iter().all(|condition| {
                    let [readout] = condition.readouts.as_slice() else {
                        panic!("expected a condition on one readout: {condition:?}");
                    };
                    let bit = readouts.iter().position(|index| index == readout).unwrap();
                    let measured = (mask >> (readouts.len() - bit - 1)) & 1 == 1;
                    measured == condition.arm
                })
            })
            .map(|event| event.qudit.unwrap())
            .collect();
        observed.sort_unstable();
        assert_eq!(observed, expected, "readout outcomes {mask:03b}");
    }
    Ok(())
}

#[test]
fn empty_condition_repeat_retains_its_initial_value() -> BuildResult<()> {
    #[pulse::kernel]
    fn empty_condition_repeat(end: i64) {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let initial = readout(&mut acquisition, square(40, 0.05)?)?;
        let mut recorded = false;
        let last = repeat_condition(3..end, "first", initial, {
            recorded = true;
            initial
        })?;
        assert!(!recorded);
        if last {
            drive(&mut control, square(20, 0.3)?)?;
        }
    }

    #[pulse::kernel]
    fn measure_once() {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let initial = readout(&mut acquisition, square(40, 0.05)?)?;
        if initial {
            drive(&mut control, square(20, 0.3)?)?;
        }
    }

    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    assert_eq!(
        empty_condition_repeat(&target, 3)?.packed_words(),
        measure_once(&target)?.packed_words()
    );
    Ok(())
}

#[pulse::kernel]
fn refocus(rounds: usize) -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let waveform = square(40, 0.047)?;
    wait(&mut control, 100)?;
    for _ in 0..rounds {
        drive(&mut control, waveform)?;
        wait(&mut control, 200)?;
    }
    Ok(())
}

fn refocus_unrolled(k: &mut KernelBuilder<'_>, rounds: usize) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let waveform = k.square(40, 0.047)?;
    k.wait(&mut drive, 100)?;
    for _ in 0..rounds {
        k.drive(&mut drive, waveform)?;
        k.wait(&mut drive, 200)?;
    }
    Ok(())
}

#[test]
fn bare_nested_measurement_loops_retain_the_last_result() -> BuildResult<()> {
    #[pulse::kernel]
    fn nested() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let envelope = square(40, 0.05)?;
        let flip = square(20, 0.5)?;
        let empty = repeat_measurement(0..0, "m", { readout(&mut acquisition, envelope)? })?;
        assert!(empty.is_none());
        let final_measurement = repeat_measurement(0..3, "m", {
            let last = repeat_measurement(0..5, "m", { readout(&mut acquisition, envelope)? })?;
            last.expect("the inner loop runs")
        })?;
        if final_measurement.expect("the outer loop runs") {
            drive(&mut control, flip)?;
        }
        Ok(())
    }

    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let mut builder = KernelBuilder::for_target(&target);
    let qudit = builder.qudit(0)?;
    let mut control = builder.drive_line(&qudit)?;
    let mut acquisition = builder.readout_line(&qudit)?;
    let envelope = builder.square(40, 0.05)?;
    let flip = builder.square(20, 0.5)?;
    let final_measurement = builder.repeat_named_measurement(0, 3, 1, "m", |builder| {
        Ok(builder
            .repeat_named_measurement(0, 5, 1, "m", |builder| {
                builder.readout(&mut acquisition, envelope)
            })?
            .expect("the inner loop runs"))
    })?;
    builder.if_(
        final_measurement.expect("the outer loop runs"),
        |builder, taken| {
            if taken {
                builder.drive(&mut control, flip)?;
            }
            Ok(())
        },
    )?;
    assert_eq!(nested(&target)?.packed_words(), builder.words()?);
    Ok(())
}

#[test]
fn explicit_loop_modes_match_recorded_and_expanded_measured_bodies() -> BuildResult<()> {
    #[pulse::kernel]
    fn reset_rounds(
        rounds: std::ops::Range<i64>,
        mode: pulse::LoopMode,
        recordings: &mut usize,
    ) -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        repeat(rounds, mode, {
            *recordings += 1;
            if readout(&mut acquisition, square(40, 0.05)?)? {
                drive(&mut control, square(20, 0.5)?)?;
            }
        })
    }

    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    for (rounds, mode, expected_recordings) in [
        (3..5, pulse::LoopMode::Recorded, 1),
        (3..5, pulse::LoopMode::Expanded, 2),
        (3..3, pulse::LoopMode::Recorded, 0),
        (3..3, pulse::LoopMode::Expanded, 0),
    ] {
        let mut recordings = 0;
        let observed = reset_rounds(&target, rounds.clone(), mode, &mut recordings)?;
        assert_eq!(recordings, expected_recordings);
        let expected = words(|builder| {
            let qudit = builder.qudit(0)?;
            let mut control = builder.drive_line(&qudit)?;
            let mut acquisition = builder.readout_line(&qudit)?;
            let mut body = |builder: &mut KernelBuilder<'_>| {
                let envelope = builder.square(40, 0.05)?;
                let measured = builder.readout(&mut acquisition, envelope)?;
                builder.if_(measured, |builder, excited| {
                    if excited {
                        let flip = builder.square(20, 0.5)?;
                        builder.drive(&mut control, flip)?;
                    }
                    Ok(())
                })
            };
            match mode {
                pulse::LoopMode::Recorded => builder.repeat(rounds.start, rounds.end, 1, body),
                pulse::LoopMode::Expanded => rounds.clone().try_for_each(|_| body(builder)),
            }
        })?;
        assert_eq!(observed.packed_words(), expected);
    }
    Ok(())
}

#[test]
fn counted_loops_follow_the_python_trace_threshold() -> BuildResult<()> {
    let target = surface_target();
    for rounds in [0, 4] {
        assert_eq!(
            refocus(&target, rounds)?.packed_words(),
            words(|k| refocus_unrolled(k, rounds))?
        );
    }
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/golden/workload_dd_cpmg8.json"
    ))
    .unwrap();
    let expected = oracle["packed_words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| word.as_i64().unwrap())
        .collect::<Vec<_>>();
    let program = refocus(&target, 8)?;
    let observed = program.packed_words();
    assert_eq!(observed, expected);
    packed_opcodes::report("cpmg", observed);
    Ok(())
}

#[pulse::kernel(helper)]
fn refocus_rounds(line: &mut pulse::DriveLine, waveform: pulse::Waveform, rounds: usize) {
    for _ in 0..rounds {
        drive(line, waveform)?;
        wait(&mut *line, 200)?;
    }
}

#[test]
fn explicit_kernel_unroll_threshold_matches_python_and_applies_in_helpers() -> BuildResult<()> {
    #[pulse::kernel(unroll_threshold = 0, max_traced_operations = 12)]
    fn recorded(rounds: usize) {
        let mut line = drive_line(&qudit(0)?)?;
        let waveform = square(40, 0.047)?;
        wait(&mut line, 100)?;
        inline(refocus_rounds(&mut line, waveform, rounds))?;
    }

    #[pulse::kernel(unroll_threshold = 16)]
    fn expanded(rounds: usize) {
        let mut line = drive_line(&qudit(0)?)?;
        let waveform = square(40, 0.047)?;
        wait(&mut line, 100)?;
        inline(refocus_rounds(&mut line, waveform, rounds))?;
    }

    let target = surface_target();
    assert_eq!(
        recorded(&target, 4)?.packed_words(),
        python_words("threshold_refocus_recorded")
    );
    assert_eq!(
        expanded(&target, 8)?.packed_words(),
        python_words("threshold_refocus_expanded")
    );
    Ok(())
}

#[test]
fn trace_budget_refuses_expansion_before_recording_an_extra_operation() {
    #[pulse::kernel(unroll_threshold = 16, max_traced_operations = 11)]
    fn limited(rounds: usize) {
        let mut line = drive_line(&qudit(0)?)?;
        let waveform = square(40, 0.047)?;
        wait(&mut line, 100)?;
        inline(refocus_rounds(&mut line, waveform, rounds))?;
    }

    let target = surface_target();
    let Err(error) = limited(&target, 8) else {
        panic!("an expanded kernel exceeded its trace budget");
    };
    assert!(matches!(
        error,
        pulse::BuildError::TraceLimitExceeded { limit: 11, .. }
    ));
    assert_eq!(error.error_code(), Some(pulse::ErrorCode::LimitExceeded));
    let location = error.location().unwrap();
    assert!(location.file().ends_with("kernel_macro_corpus.rs"));
    assert!(
        include_str!("kernel_macro_corpus.rs")
            .lines()
            .nth(location.line() as usize - 1)
            .unwrap()
            .contains("drive(line, waveform)")
    );
    assert!(limited(&target, 4).is_ok());
}

#[pulse::kernel]
fn indexed_and_carried_loops() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    for index in 0..9 {
        if index == 2 {
            continue;
        }
        if index == 5 {
            break;
        }
        wait(&mut control, index + 1)?;
    }
    let mut duration = 30;
    for _ in 0..9 {
        wait(&mut control, duration)?;
        duration *= 2;
    }
    Ok(())
}

#[test]
fn counted_loops_keep_index_and_carried_state_in_rust() -> BuildResult<()> {
    let target = surface_target();
    let program = indexed_and_carried_loops(&target)?;
    let observed = program.packed_words();
    let expected = words(|k| {
        let qudit = k.qudit(0)?;
        let mut drive = k.drive_line(&qudit)?;
        for duration in [1, 2, 4, 5]
            .into_iter()
            .chain((0..9).map(|index| 30 << index))
        {
            k.wait(&mut drive, duration)?;
        }
        Ok(())
    })?;
    assert_eq!(observed, expected);
    Ok(())
}
