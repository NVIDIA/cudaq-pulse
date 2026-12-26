// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use cudaq_pulse::{self as pulse, BuildResult, Chosen, Cond, KernelBuilder};

#[path = "support/packed_opcodes.rs"]
mod packed_opcodes;

fn words(record: impl FnOnce(&mut KernelBuilder<'_>) -> BuildResult<()>) -> BuildResult<Vec<i64>> {
    let mut builder = KernelBuilder::new(2.0)?;
    record(&mut builder)?;
    Ok(builder.words()?.to_vec())
}

fn python_words(case: &str) -> Vec<i64> {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("builder_oracle.json")).unwrap();
    oracle[case]["packed_words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| word.as_i64().unwrap())
        .collect()
}

#[pulse::kernel]
fn first_pulse(k: &mut KernelBuilder<'_>, first: bool) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    if first {
        let waveform = k.square(40, 0.25)?;
        k.drive(&mut drive, waveform)?;
    }
    Ok(())
}

#[test]
fn first_pulse_host_condition_matches_builder() -> BuildResult<()> {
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
        let observed = words(|k| first_pulse(k, first))?;
        assert_eq!(observed, expected);
        packed_opcodes::report(
            if first {
                "first_pulse"
            } else {
                "first_pulse_skip"
            },
            &observed,
        );
    }
    Ok(())
}

#[pulse::kernel]
fn register_placement(
    k: &mut KernelBuilder<'_>,
    head: pulse::Qudit,
    register: &[pulse::Qudit],
) -> BuildResult<()> {
    let mut drive = k.drive_line(&head)?;
    let waveform = k.square(24, 0.25)?;
    k.drive(&mut drive, waveform)?;
    for (offset, qudit) in (0..).zip(register) {
        let mut drive = k.drive_line(qudit)?;
        let waveform = k.square(40 + 8 * offset, 0.125)?;
        k.drive(&mut drive, waveform)?;
    }
    Ok(())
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
    let &[first, second] = selection.carriers() else {
        panic!("the selection contains exactly two carriers");
    };
    let mut fixed = KernelBuilder::for_target(&target);
    let head = fixed.qudit(0)?;
    let register = [fixed.qudit(first)?, fixed.qudit(second)?];
    register_placement(&mut fixed, head, &register)?;
    assert_eq!(fixed.words()?, python_words("register_physical"));

    let runtime = pulse::Kernel::new("register_placement", &target, |k| {
        let head = k.runtime_qudit(0)?;
        let register = [k.runtime_qudit(1)?, k.runtime_qudit(2)?];
        register_placement(k, head, &register)
    })?;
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
fn measure_and_react(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let mut readout = k.readout_line(&qudit)?;
    let waveform = k.square(40, 0.05)?;
    if k.readout(&mut readout, waveform)? {
        let correction = k.square(20, 0.5)?;
        k.drive(&mut drive, correction)?;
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
    let observed = words(measure_and_react)?;
    assert_eq!(observed, expected);
    packed_opcodes::report("measure_and_react", &observed);
    Ok(())
}

#[pulse::kernel]
fn bare_feedback(carrier: i64) {
    let __pulse_builder = "ordinary Rust local";
    let qudit = qudit(carrier)?;
    let mut drive_line = get_drive_line(&qudit)?;
    let mut readout_line = get_readout_line(&qudit)?;
    assert_eq!(__pulse_builder, "ordinary Rust local");
    if readout(&mut readout_line, square(40, 0.05)?)? {
        drive(&mut drive_line, square(20, 0.5)?)?;
    }
}

#[pulse::kernel(implicit)]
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
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let mut legacy = KernelBuilder::for_target(&target);
    measure_and_react(&mut legacy)?;
    assert_eq!(bare_feedback(&target, 0)?.packed_words(), legacy.words()?);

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
fn conditional_calibration(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let mut readout = k.readout_line(&qudit)?;
    let probe = k.square(40, 0.05)?;
    let first = k.readout(&mut readout, probe)?;
    let second = k.readout(&mut readout, probe)?;
    let low = Chosen::select(first, Chosen::value(1), Chosen::value(0))?;
    let high = Chosen::select(second, Chosen::value(2), Chosen::value(0))?;
    let __pulse_taken = true;
    if (low + high)?.eq(2) {
        if __pulse_taken {
            let correction = k.square(20, 0.5)?;
            k.drive(&mut drive, correction)?;
        }
    } else if first {
        k.wait(&mut drive, 20)?;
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
    let observed = words(conditional_calibration)?;
    assert_eq!(observed, expected);
    packed_opcodes::report("conditional_calibration", &observed);
    Ok(())
}

#[pulse::kernel]
fn selected_amplitude(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let mut readout = k.readout_line(&qudit)?;
    let probe = k.square(40, 0.05)?;
    let measured = k.readout(&mut readout, probe)?;
    let amplitude = if measured { 0.3 } else { 0.1 };
    let waveform = k.square(20, amplitude)?;
    k.drive(&mut drive, waveform)
}

#[test]
fn expression_choices_match_python() -> BuildResult<()> {
    let observed = words(selected_amplitude)?;
    assert_eq!(observed, python_words("selected_amplitude"));
    packed_opcodes::report("selected_amplitude", &observed);
    Ok(())
}

#[pulse::kernel]
fn joined_amplitude(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let mut readout = k.readout_line(&qudit)?;
    let probe = k.square(40, 0.05)?;
    let measured = k.readout(&mut readout, probe)?;
    let amplitude;
    if measured {
        amplitude = 0.3;
    } else {
        amplitude = 0.1;
    }
    let pulse = k.square(20, amplitude)?;
    k.drive(&mut drive, pulse)
}

#[pulse::kernel]
fn joined_amplitude_and_phase(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let mut readout = k.readout_line(&qudit)?;
    let probe = k.square(40, 0.05)?;
    let measured = k.readout(&mut readout, probe)?;
    let values = if measured { (0.3, 0.25) } else { (0.1, 0.125) };
    k.set_phase(drive.tone(), values.map(|value| value.1))?;
    let pulse = k.square(20, values.map(|value| value.0))?;
    k.drive(&mut drive, pulse)
}

#[test]
fn joins_a_local_assigned_in_both_recorded_arms() -> BuildResult<()> {
    for (case, observed) in [
        ("joined_amplitude", words(joined_amplitude)?),
        (
            "joined_amplitude_and_phase",
            words(joined_amplitude_and_phase)?,
        ),
    ] {
        assert_eq!(observed, python_words(case), "{case}");
        packed_opcodes::report(case, &observed);
    }
    Ok(())
}

#[pulse::kernel]
fn chosen_match(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let mut readout = k.readout_line(&qudit)?;
    let probe = k.square(40, 0.05)?;
    let first = k.readout(&mut readout, probe)?;
    let second = k.readout(&mut readout, probe)?;
    let low = if first { 1 } else { 0 };
    let high = if second { 2 } else { 0 };
    match (low + high)? {
        1 | 2 => {
            let pulse = k.square(20, 0.25)?;
            k.drive(&mut drive, pulse)?;
        }
        2 | 3 => k.wait(&mut drive, 20)?,
        _ => {
            let pulse = k.square(20, 0.125)?;
            k.drive(&mut drive, pulse)?;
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
    let observed = words(chosen_match)?;
    assert_eq!(observed, expected);
    assert_eq!(observed, python_words("match_chosen"));
    packed_opcodes::report("match_chosen", &observed);
    Ok(())
}

#[pulse::kernel]
fn host_match(k: &mut KernelBuilder<'_>, mode: u8) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    match mode {
        1 | 2 => k.wait(&mut drive, 20)?,
        3 => k.wait(&mut drive, 40)?,
        _ => k.wait(&mut drive, 60)?,
    }
    Ok(())
}

#[test]
fn literal_host_match_traces_only_the_selected_arm() -> BuildResult<()> {
    for (mode, duration) in [(0, 60), (1, 20), (2, 20), (3, 40)] {
        let expected = words(|k| {
            let qudit = k.qudit(0)?;
            let mut drive = k.drive_line(&qudit)?;
            k.wait(&mut drive, duration)
        })?;
        assert_eq!(words(|k| host_match(k, mode))?, expected);
    }
    Ok(())
}

#[pulse::kernel]
fn host_iterators(k: &mut KernelBuilder<'_>, early: bool) -> BuildResult<()> {
    let q = k.qudit(0)?;
    let mut drive = k.drive_line(&q)?;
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
        let pulse = k.square(duration, amplitude)?;
        k.drive(&mut drive, pulse)?;
    }
    if completed {
        k.wait(&mut drive, 12)?;
    }
    Ok(())
}

#[pulse::kernel]
fn host_collections(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let q = k.qudit(0)?;
    let mut drive = k.drive_line(&q)?;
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
        let pulse = k.square(duration, 0.25)?;
        k.drive(&mut drive, pulse)?;
    }
    Ok(())
}

#[test]
fn host_iterators_and_collections_match_python() -> BuildResult<()> {
    for (case, observed) in [
        (
            "host_iteration_complete",
            words(|k| host_iterators(k, false))?,
        ),
        ("host_iteration_break", words(|k| host_iterators(k, true))?),
        ("host_comprehension", words(host_collections)?),
    ] {
        assert_eq!(observed, python_words(case), "{case}");
        packed_opcodes::report(case, &observed);
    }
    Ok(())
}

#[pulse::kernel]
fn tracing_assertion(k: &mut KernelBuilder<'_>, duration: i64) -> BuildResult<()> {
    pulse::ensure!(k, duration >= 20, "{duration} cycles, need 20")?;
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let pulse = k.square(duration, 0.25)?;
    k.drive(&mut drive, pulse)
}

#[test]
fn tracing_assertions_preserve_the_python_diagnostic_and_success_words() -> BuildResult<()> {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("builder_oracle.json")).unwrap();
    let expected = oracle["tracing_assertion_passes"]["packed_words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| word.as_i64().unwrap())
        .collect::<Vec<_>>();
    let observed = words(|k| tracing_assertion(k, 40))?;
    assert_eq!(observed, expected);
    packed_opcodes::report("tracing_assertion", &observed);

    let error = words(|k| tracing_assertion(k, 10)).unwrap_err();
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

    let builder = KernelBuilder::new(2.0)?;
    let line = line!() + 1;
    let bare = pulse::ensure!(builder, false).unwrap_err();
    assert_eq!(bare.to_string(), "assertion failed in kernel");
    let pulse::BuildError::AssertionFailed { location, .. } = bare else {
        panic!("expected a recording assertion");
    };
    assert_eq!((location.file(), location.line()), (file!(), line));
    let mut formatted = false;
    pulse::ensure!(builder, true, "{}", {
        formatted = true;
        "evaluated"
    })?;
    assert!(!formatted);
    Ok(())
}

#[pulse::kernel]
fn nested_sync(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let q0 = k.qudit(0)?;
    let q1 = k.qudit(1)?;
    let mut d0 = k.drive_line(&q0)?;
    let mut d1 = k.drive_line(&q1)?;
    let mut r0 = k.readout_line(&q0)?;
    k.wait(&mut d1, 12)?;
    k.sync(&mut pulse::lines![([&mut d0, (&mut d1,)],), [&mut r0]])?;
    k.sync(&mut pulse::lines![(&mut d0,)])?;
    let pulse = k.square(20, 0.25)?;
    k.drive(&mut d0, pulse)
}

#[test]
fn nested_lines_sync_in_python_order() -> BuildResult<()> {
    let observed = words(nested_sync)?;
    assert_eq!(observed, python_words("nested_sync"));
    packed_opcodes::report("nested_sync", &observed);
    Ok(())
}

#[pulse::kernel]
fn runtime_lengths(k: &mut KernelBuilder<'_>, length: pulse::Param<f64>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    k.variable_wait(&mut drive, length.expr() + 3.0, 2, Some(48))?;
    let duration = (length.expr() * 2.0 + 0.5).cast(pulse::NumericType::I64);
    let pulse = k.square(duration, 0.25)?;
    k.drive(&mut drive, pulse)
}

#[test]
fn dynamic_wait_and_waveform_lengths_match_python() -> BuildResult<()> {
    let observed = words(|k| runtime_lengths(k, pulse::Param::<f64>::new(0, "length")))?;
    assert_eq!(observed, python_words("runtime_lengths"));
    packed_opcodes::report("runtime_lengths", &observed);
    Ok(())
}

#[pulse::kernel]
fn arm_local_lines(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let q0 = k.qudit(0)?;
    let q1 = k.qudit(1)?;
    let q2 = k.qudit(2)?;
    let mut readout = k.readout_line(&q0)?;
    let probe = k.square(40, 0.05)?;
    let measured = k.readout(&mut readout, probe)?;
    let mut drive = k.drive_line(&q1)?;
    if measured {
        k.set_phase(drive.tone(), 0.25)?;
        let pulse = k.square(20, 0.25)?;
        k.drive(&mut drive, pulse)?;
        let mut spare = k.drive_line(&q2)?;
        let pulse = k.square(20, 0.0625)?;
        k.drive(&mut spare, pulse)?;
    } else {
        k.shift_frequency(drive.tone(), 1e6)?;
        k.wait(&mut drive, 20)?;
    }
    let pulse = k.square(20, 0.125)?;
    k.drive(&mut drive, pulse)
}

#[pulse::kernel]
fn line_containers(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let q0 = k.qudit(0)?;
    let q1 = k.qudit(1)?;
    let d0 = k.drive_line(&q0)?;
    let d1 = k.drive_line(&q1)?;
    let mut lines = vec![d0];
    lines.push(d1);
    let mut first = lines.remove(0);
    let pulse = k.square(20, 0.25)?;
    k.drive(&mut first, pulse)?;
    lines.insert(0, first);
    k.shift_phase(lines[0].tone(), 0.25)?;
    let pulse = k.square(20, 0.125)?;
    k.drive(&mut lines[0], pulse)?;
    lines.remove(0);
    let pulse = k.square(20, 0.375)?;
    k.drive(&mut lines[0], pulse)
}

#[test]
fn branch_local_and_contained_lines_match_python() -> BuildResult<()> {
    for (case, observed) in [
        ("arm_local_lines", words(arm_local_lines)?),
        ("line_containers", words(line_containers)?),
    ] {
        assert_eq!(observed, python_words(case), "{case}");
        packed_opcodes::report(case, &observed);
    }
    Ok(())
}

#[pulse::kernel]
fn time_arithmetic(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let offset = pulse::NS.checked_scale(10.0)?;
    let length = offset
        .checked_add(&pulse::US.checked_scale(0.05)?)?
        .checked_sub(&offset)?
        .checked_div(2.0)?;
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let pulse = k.square(length, 0.25)?;
    k.drive(&mut drive, pulse)
}

#[test]
fn arithmetic_on_rust_times_matches_python_cycles() -> BuildResult<()> {
    let observed = words(time_arithmetic)?;
    assert_eq!(observed, python_words("time_arithmetic"));
    packed_opcodes::report("time_arithmetic", &observed);
    Ok(())
}

#[pulse::kernel]
fn shaped_waveforms(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let a = k.gaussian_square(20, 0.2, 2.0, 12)?;
    let b = k.tanh_ramp(20, 0.1, 3.0)?;
    let product = k.wf_mul(a, b)?;
    let derivative = k.derivative(product)?;
    let difference = k.wf_sub(derivative, a)?;
    let pulse = k.wf_scale_complex(difference, 0.5, 0.125)?;
    k.drive(&mut drive, pulse)
}

#[pulse::kernel]
fn waveform_samples_and_tones(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    k.set_frequency(drive.tone(), 5.01e9)?;
    let gaussian = k.gaussian(24, 0.25, 4.0)?;
    let drag = k.drag(24, 0.125, 4.0, 0.5)?;
    let inverted = k.wf_neg(drag)?;
    let combined = k.wf_add(gaussian, inverted)?;
    k.drive(&mut drive, combined)?;
    let cosine = k.cosine(24, 0.2)?;
    let gain = pulse::Param::<f64>::new(0, "gain");
    let scaled = k.wf_scale(cosine, -gain.expr())?;
    k.drive(&mut drive, scaled)?;
    let sampled = k.custom_samples(&[0.125, 0.25, 0.5, 0.25])?;
    k.drive(&mut drive, sampled)
}

#[pulse::kernel]
fn expectation_paths(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let q0 = k.qudit(0)?;
    let q1 = k.qudit(1)?;
    let mut drive = k.drive_line(&q0)?;
    let mut readout = k.readout_line(&q0)?;
    let pulse = k.square(12, 0.2)?;
    k.drive(&mut drive, pulse)?;
    k.expectation(&[q0], "photon_number")?;
    k.expectation(&[q0, q1], "photon_number")?;
    k.wait(&mut readout, 2)
}

#[pulse::kernel]
fn probe_block(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut line = k.readout_line(&qudit)?;
    k.block(pulse::BlockPolicy::Asap, "scheduled_probe", None, |k| {
        let envelope = k.square(80, 0.05)?;
        let probe = k.probe(&mut line, envelope)?;
        let weights = k.square(48, 1.0)?;
        k.acquire(probe, weights, 12, &[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])?;
        Ok(())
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
fn classical_feedback(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    use pulse::{ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType, Comparison};

    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let mut readout = k.readout_line(&qudit)?;
    let probe = k.square(40, 0.05)?;
    let measurement = k.readout(&mut readout, probe)?;
    let mut score = ClassicalFunction::new("score__1", 100.0);
    score.minimum_ns = 60.0;
    score.nominal_ns = 80.0;
    score.args = vec![ClassicalType::Bits(1), ClassicalType::F64];
    score.results = vec![ClassicalType::F64];
    let mut call = k.submit_classical(
        &score,
        &[
            ClassicalArgument::Measurements(&[measurement]),
            ClassicalArgument::Numbers(&[0.5.into()]),
        ],
    )?;
    let reply = k.wait_classical(&mut call, None)?;
    let [ClassicalAnswer::Number(answer)] = reply.answers.as_slice() else {
        panic!("score returns one number");
    };
    if k.compare_classical(
        Comparison::Greater,
        answer.clone(),
        0.25,
        pulse::NumericType::F64,
    )? {
        let correction = k.square(20, 0.2)?;
        k.drive(&mut drive, correction)?;
    }
    Ok(())
}

#[test]
fn waveform_expectation_acquisition_and_classical_examples_match_python() -> BuildResult<()> {
    for (case, observed) in [
        ("waveform_shapes", words(shaped_waveforms)?),
        (
            "waveform_samples_and_tones",
            words(waveform_samples_and_tones)?,
        ),
        ("expectation_paths", words(expectation_paths)?),
        ("probe_block", words(probe_block)?),
        ("classical_answer", words(classical_feedback)?),
    ] {
        assert_eq!(observed, python_words(case), "{case}");
        packed_opcodes::report(case, &observed);
    }
    Ok(())
}

#[pulse::kernel]
fn timed_rounds(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    k.limit_cycles(120)?;
    let q0 = k.qudit(0)?;
    let q1 = k.qudit(1)?;
    let mut d0 = k.drive_line(&q0)?;
    let mut d1 = k.drive_line(&q1)?;
    let pulse = k.square(40, 0.1)?;
    for _ in 0..3 {
        k.drive(&mut d0, pulse)?;
        k.sync(&mut [(&mut d0).into(), (&mut d1).into()])?;
        k.round_period_at(60, "m3_builder_oracle.py", 9)?;
    }
    Ok(())
}

#[pulse::kernel]
fn baseband_coupling(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(14)?;
    k.limit_cycles(120)?;
    let mut flux = k.coupling_line(&[qudit])?;
    let mut drive = k.drive_line(&qudit)?;
    k.name_line(&mut flux, "flux")?;
    k.name_line(&mut drive, "d")?;
    for _ in 0..3 {
        let pulse = k.square(20, 0.25)?;
        k.drive_coupling(&mut flux, pulse)?;
        k.wait(&mut drive, 4)?;
        k.sync(&mut [(&mut flux).into(), (&mut drive).into()])?;
    }
    Ok(())
}

#[test]
fn line_synchronization_keeps_fixed_rounds_rolled() -> BuildResult<()> {
    for (case, observed) in [
        ("timed_period", words(timed_rounds)?),
        ("baseband_coupling", words(baseband_coupling)?),
    ] {
        assert_eq!(observed, python_words(case), "{case}");
        packed_opcodes::report(case, &observed);
    }
    Ok(())
}

#[pulse::kernel]
fn move_sites(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    use pulse::SiteMove;

    let q0 = k.qudit(0)?;
    let q1 = k.qudit(1)?;
    let mut mover = k.move_line(0)?;
    let mut drive = k.drive_line(&q0)?;
    k.move_qudits(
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
    k.sync(&mut pulse::lines![&mut mover, &mut drive])?;
    k.move_qudits(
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
fn numbered_sites(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let pulse = k.square(20, 0.25)?;
    k.drive(&mut drive, pulse)?;
    k.record_site(0)?;
    k.wait(&mut drive, 4)?;
    k.record_site(1)?;
    k.shift_phase(drive.tone(), 0.5)?;
    k.record_site(2)
}

#[pulse::kernel]
fn named_envelope(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    k.named_custom(12, "legacy_envelope")?;
    Ok(())
}

#[test]
fn motion_site_and_named_envelope_records_survive_macro_lowering() -> BuildResult<()> {
    let mut moving = KernelBuilder::new(1.0)?;
    move_sites(&mut moving)?;
    for (case, observed) in [
        ("motion", moving.words()?.to_vec()),
        ("numbered_sites", words(numbered_sites)?),
        ("legacy_callback", words(named_envelope)?),
    ] {
        assert_eq!(observed, python_words(case), "{case}");
        packed_opcodes::report(case, &observed);
    }
    Ok(())
}

#[pulse::kernel]
fn rounded_wait(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    k.set_phase(drive.tone(), 0.25)?;
    k.set_frequency(drive.tone(), 5.05e9)?;
    let gap = pulse::Param::<f64>::new(0, "gap");
    k.variable_wait(&mut drive, gap.expr().ceil().max(1.0), 0, Some(40))?;
    let pulse = k.square(20, 0.2)?;
    k.drive(&mut drive, pulse)
}

#[pulse::kernel]
fn alternate_tone(k: &mut KernelBuilder<'_>, frequency: f64) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut line = k.drive_line(&qudit)?;
    let pulse = k.square(20, 0.2)?;
    let tone = k.tone(frequency, 0.0)?;
    k.drive_with_tone(&mut line, pulse, tone)
}

#[pulse::kernel]
fn cat_coupling(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let storage = k.qudit(0)?;
    let buffer = k.qudit(1)?;
    let mut line = k.coupling_line(&[buffer, storage])?;
    let mut drive = k.drive_line(&buffer)?;
    k.sync(&mut pulse::lines![&mut line, &mut drive])?;
    let pump = pulse::Param::<f64>::new(0, "pump");
    let waveform = k.gaussian_square(
        pulse::NS.checked_scale(200.0)?,
        &pump,
        pulse::NS.checked_scale(8.0)?,
        pulse::NS.checked_scale(160.0)?,
    )?;
    let tone = k.coupling_tone(
        &line,
        pulse::CouplingPump {
            frequency_hz: 1e9,
            followers: [(0, 2), (1, -1)],
        },
    )?;
    k.drive_coupling_with_tone(&mut line, waveform, tone)?;
    let waveform = k.square(pulse::NS.checked_scale(200.0)?, 0.1)?;
    k.drive(&mut drive, waveform)
}

#[pulse::kernel]
fn call_definition(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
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
    let measurements = k.call(&definition, &[qudit], &[amplitude.expr()])?;
    if measurements[0] {
        let pulse = k.square(20, 0.25)?;
        k.drive(&mut drive, pulse)?;
    }
    Ok(())
}

#[test]
fn timed_tones_and_calibration_calls_match_python() -> BuildResult<()> {
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let tones = target.line_tones(0, pulse::LineRole::Drive).unwrap();
    let mut transmon = KernelBuilder::for_target(&target);
    alternate_tone(&mut transmon, tones.frequencies_hz[&[1, 2]])?;
    let mut cat = KernelBuilder::new(1.0)?;
    cat_coupling(&mut cat)?;
    for (case, observed) in [
        ("retune_and_wait", words(rounded_wait)?),
        ("alternate_transition", transmon.words()?.to_vec()),
        ("coupling_lines_cat_qubits", cat.words()?.to_vec()),
        ("definition_call", words(call_definition)?),
    ] {
        assert_eq!(observed, python_words(case), "{case}");
        packed_opcodes::report(case, &observed);
    }
    Ok(())
}

#[pulse::kernel]
fn early_exit_records(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let mut readout = k.readout_line(&qudit)?;
    k.name_line(&mut drive, "d")?;
    k.name_line(&mut readout, "r")?;
    for _ in 0..3 {
        let probe = k.square(40, 0.05)?;
        let measured = k.readout(&mut readout, probe)?;
        if !measured {
            break;
        }
        let pulse = k.square(20, 0.2)?;
        k.drive(&mut drive, pulse)?;
        k.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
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
fn aliased_condition(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let mut readout = k.readout_line(&qudit)?;
    k.name_line(&mut drive, "d")?;
    k.name_line(&mut readout, "r")?;
    let probe = k.square(40, 0.05)?;
    let saved = k.readout(&mut readout, probe)?;
    let first = k.stand_in_condition(saved)?;
    let last = k.repeat_condition(0, 3, 1, first.condition(), Some("first"), |k, _| {
        let probe = k.square(40, 0.05)?;
        let measured = k.readout(&mut readout, probe)?;
        k.if_(saved, |k, reached| {
            if reached {
                let pulse = k.square(20, 0.2)?;
                k.drive(&mut drive, pulse)?;
            }
            Ok(())
        })?;
        Ok(measured.into())
    })?;
    k.serve_condition_stand_in(first, None)?;
    if last {
        let pulse = k.square(20, 0.3)?;
        k.drive(&mut drive, pulse)?;
    }
    Ok(())
}

#[test]
fn loop_exit_and_saved_condition_records_match_python() -> BuildResult<()> {
    for (case, observed) in [
        ("loop_leave", words(early_exit_records)?),
        ("aliased_condition", words(aliased_condition)?),
    ] {
        assert_eq!(observed, python_words(case), "{case}");
        packed_opcodes::report(case, &observed);
    }
    let target = pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    assert_eq!(
        bare_early_exit(&target)?.packed_words(),
        python_words("loop_leave")
    );
    Ok(())
}

#[pulse::kernel]
fn refocus(k: &mut KernelBuilder<'_>, rounds: usize) -> BuildResult<()> {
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
    for rounds in [0, 4] {
        assert_eq!(
            words(|k| refocus(k, rounds))?,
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
    let observed = words(|k| refocus(k, 8))?;
    assert_eq!(observed, expected);
    packed_opcodes::report("cpmg", &observed);
    Ok(())
}

#[pulse::kernel]
fn indexed_and_carried_loops(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    for index in 0..9 {
        if index == 2 {
            continue;
        }
        if index == 5 {
            break;
        }
        k.wait(&mut drive, index + 1)?;
    }
    let mut duration = 30;
    for _ in 0..9 {
        k.wait(&mut drive, duration)?;
        duration *= 2;
    }
    Ok(())
}

#[test]
fn counted_loops_keep_index_and_carried_state_in_rust() -> BuildResult<()> {
    let observed = words(indexed_and_carried_loops)?;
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
