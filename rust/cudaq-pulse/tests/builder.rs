// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeSet,
    f64::consts::{FRAC_PI_2, PI},
};

use cudaq_pulse::{
    BlockPolicy, BuildError, BuildResult, Chosen, ClassicalAnswer, ClassicalArgument,
    ClassicalFunction, ClassicalType, Comparison, Cond, CouplingPump, Definition, DefinitionLines,
    ExitWhen, Expr, Gate, GateCalibration, KernelBuilder, Line, LineRole, LoopExit, NumericType,
    Param, SiteMove, Target, units::NS,
};
use serde_json::Value;

#[test]
fn recording_assertions_match_python_diagnostics() -> BuildResult<()> {
    let builder = KernelBuilder::new(2.0)?;
    let line = line!() + 1;
    let error = builder.check(false, "boom").unwrap_err();
    assert_eq!(error.to_string(), "assertion failed in kernel: boom");
    assert_eq!(
        error.error_code(),
        Some(cudaq_pulse::ErrorCode::KernelRaised)
    );
    let BuildError::AssertionFailed { location, .. } = error else {
        panic!("expected a recording assertion");
    };
    assert_eq!(location.file(), file!());
    assert_eq!(location.line(), line);
    assert_eq!(
        builder.check(false, "").unwrap_err().to_string(),
        "assertion failed in kernel"
    );
    assert_eq!(
        builder
            .check(false, format!("{} rounds, need 2", 0))
            .unwrap_err()
            .to_string(),
        "assertion failed in kernel: 0 rounds, need 2"
    );
    builder.check(true, "")?;
    assert!(builder.words()?.is_empty());
    Ok(())
}

#[test]
fn decoder_messages_match_python_packed_words() -> BuildResult<()> {
    use cudaq_pulse::classical::qec::{
        DecoderEndpoint, enqueue_syndromes, enqueue_syndromes_mapped, get_corrections,
        get_logical_measurements, reset_decoder,
    };

    let mut builder = KernelBuilder::new(2.0)?;
    let qudit = builder.qudit(0)?;
    let mut readout = builder.readout_line(&qudit)?;
    let pulse = builder.square(100, 0.05)?;
    let measurement = builder.readout(&mut readout, pulse)?;
    let first = DecoderEndpoint::new(0, 0)?;
    let second = DecoderEndpoint::new(1, 0)?;
    enqueue_syndromes(&mut builder, first, &[measurement], 5)?;
    enqueue_syndromes_mapped(&mut builder, second, &[measurement, measurement], 4, 9)?;
    let mut corrections = get_corrections(&mut builder, first, 1, false, 100.0)?;
    builder.wait_classical(&mut corrections, Some(70.0))?;
    let mut logical = get_logical_measurements(&mut builder, second, 4, 2, true, 100.0)?;
    builder.wait_classical(&mut logical, None)?;
    reset_decoder(&mut builder, first)?;
    check_additional("decoder_messages", builder);
    Ok(())
}

#[test]
fn decoder_keys_are_reserved_for_matching_message_versions() -> BuildResult<()> {
    let mut builder = KernelBuilder::new(2.0)?;
    let mut corrections = ClassicalFunction::new("user_function", 100.0);
    corrections.fixed_dispatch_key = Some(0x882d5ba1);
    corrections.args = vec![ClassicalType::I64, ClassicalType::I64, ClassicalType::U8];
    corrections.results = vec![ClassicalType::Bits(1)];
    assert_eq!(
        builder.declare_classical(&corrections).unwrap_err(),
        BuildError::InvalidInput("the classical dispatch key is reserved")
    );

    corrections.name = "get_corrections__3_1".into();
    let call = builder.submit_classical(
        &corrections,
        &[
            ClassicalArgument::Numbers(&[4.into()]),
            ClassicalArgument::Numbers(&[1.into()]),
            ClassicalArgument::Numbers(&[0.into()]),
        ],
    );
    assert_eq!(
        call.err(),
        Some(BuildError::InvalidInput(
            "decoder ID or width differs from its message version"
        ))
    );
    assert!(builder.words()?.is_empty());
    Ok(())
}

fn report_opcodes(case: &str, mut words: &[i64]) {
    use cudaq_pulse_sys::packed_schema::{
        EXTENDED_PAYLOAD, OPCODE_MASK, PAYLOAD_LEN_MASK, PAYLOAD_LEN_SHIFT,
    };

    let mut opcodes = BTreeSet::new();
    while let Some((&header, payload)) = words.split_first() {
        opcodes.insert(header & OPCODE_MASK);
        let length = ((header >> PAYLOAD_LEN_SHIFT) & PAYLOAD_LEN_MASK) as usize;
        words = if length == EXTENDED_PAYLOAD {
            let (&extended, payload) = payload.split_first().expect("extended record size");
            &payload[usize::try_from(extended).expect("nonnegative record size")..]
        } else {
            &payload[length..]
        };
    }
    println!(
        "packed-opcodes {case} {}",
        serde_json::to_string(&opcodes).unwrap()
    );
}

fn check(case: &str, builder: KernelBuilder<'_>) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/golden")
        .join(format!("{case}.json"));
    let text = std::fs::read_to_string(path).unwrap();
    let reference: Value = serde_json::from_str(&text).unwrap();
    compare(case, &reference, builder);
}

fn compare(case: &str, reference: &Value, builder: KernelBuilder<'_>) {
    let expected = reference["packed_words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| word.as_i64().unwrap())
        .collect::<Vec<_>>();
    let actual = builder.words().unwrap();
    let mismatch = actual.iter().zip(&expected).position(|(a, b)| a != b);
    assert!(
        mismatch.is_none(),
        "{case} word {} differs: got {:?}, expected {:?}",
        mismatch.unwrap_or_default(),
        mismatch.map(|i| actual[i]),
        mismatch.map(|i| expected[i])
    );
    assert_eq!(actual.len(), expected.len(), "{case} packed word count");
    assert_eq!(
        builder.op_count(),
        reference["op_count"].as_u64().unwrap() as usize,
        "{case} operation count"
    );
    let qudit_count = reference.get("build_inputs").unwrap_or(reference)["qudit_count"]
        .as_i64()
        .unwrap();
    assert_eq!(builder.qudit_count(), qudit_count, "{case} qudit count");
    if std::env::var_os("CUDAQ_PULSE_REPORT_PACKED_OPCODES").is_some() {
        report_opcodes(case, actual);
    }
}

fn check_additional(case: &str, builder: KernelBuilder<'_>) {
    let reference: Value = serde_json::from_str(include_str!("builder_oracle.json")).unwrap();
    compare(case, &reference[case], builder);
}

fn check_refusal<T>(case: &str, result: BuildResult<T>) {
    let reference: Value = serde_json::from_str(include_str!("builder_oracle.json")).unwrap();
    let code = match result {
        Err(BuildError::InvalidInput(_)) => "wrong_argument",
        Err(BuildError::InvalidDuration(_)) => "invalid_duration",
        Err(BuildError::InvalidWaveform(_)) => "invalid_waveform",
        Err(BuildError::LimitExceeded(_)) => "limit_exceeded",
        Err(other) => panic!("{case} returned unexpected error {other}"),
        Ok(_) => panic!("{case} unexpectedly succeeded"),
    };
    assert_eq!(code, reference[case]["error"]["code"]);
    assert_eq!(reference[case]["error"]["kind"], "CompilationError");
}

#[test]
fn rounded_runtime_wait_and_tone_updates_match_python_words() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let qudit = k.qudit(0)?;
    let mut line = k.drive_line(&qudit)?;
    k.set_phase(line.tone(), 0.25)?;
    k.set_frequency(line.tone(), 5.05e9)?;
    let gap = Param::<f64>::new(0, "gap");
    k.variable_wait(&mut line, gap.expr().ceil().max(1.0), 0, Some(40))?;
    let shape = k.square(20, 0.2)?;
    k.drive(&mut line, shape)?;
    check_additional("retune_and_wait", k);
    Ok(())
}

#[test]
fn acquisition_inside_a_schedule_block_matches_python_words() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let qudit = k.qudit(0)?;
    let mut line = k.readout_line(&qudit)?;
    k.block(BlockPolicy::Asap, "scheduled_probe", None, |k| {
        let envelope = k.square(80, 0.05)?;
        let probe = k.probe(&mut line, envelope)?;
        let weights = k.square(48, 1.0)?;
        k.acquire(probe, weights, 12, &[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])?;
        Ok(())
    })?;
    check_additional("probe_block", k);
    Ok(())
}

#[test]
fn explicit_tone_at_a_ladder_transition_matches_python_words() -> BuildResult<()> {
    let target = Target::from_json(SURFACE_TARGET).unwrap();
    let mut k = KernelBuilder::for_target(&target);
    let qudit = k.qudit(0)?;
    let mut line = k.drive_line(&qudit)?;
    let shape = k.square(20, 0.2)?;
    let line_tones = target.line_tones(0, LineRole::Drive).unwrap();
    let tone = k.tone(line_tones.frequencies_hz[&[1, 2]], 0.0)?;
    k.drive_with_tone(&mut line, shape, tone)?;
    check_additional("alternate_transition", k);
    Ok(())
}

const SURFACE_TARGET: &str = include_str!("../../../tests/parity/targets/transmon_surface17.json");
const DEFAULT_TRANSITION: [i64; 2] = [0, 1];

#[test]
fn named_drive_lines_reuse_their_own_acquisition() -> BuildResult<()> {
    let target = Target::from_json(include_bytes!(
        "../../../examples/rust/targets/qutrit_second_line.json"
    ))
    .unwrap();
    let mut builder = KernelBuilder::for_target(&target);
    let carrier = builder.qudit(0)?;
    builder.drive_line(&carrier)?;
    let plain = builder.words()?.to_vec();
    builder.drive_line_named(&carrier, "ge")?;
    assert_eq!(builder.words()?, plain);

    builder.drive_line_named(&carrier, "ef")?;
    let named = builder.words()?.to_vec();
    assert_eq!(named.len() - plain.len(), 8);
    builder.drive_line_named(&carrier, "ef")?;
    assert_eq!(builder.words()?, named);
    assert!(builder.drive_line_named(&carrier, "missing").is_err());
    let other = builder.qudit(1)?;
    assert!(builder.drive_line_named(&other, "ef").is_err());
    assert_eq!(builder.words()?, named);
    Ok(())
}

#[test]
fn gate_catalogs_preserve_the_python_target_bytes() {
    for raw in [
        include_str!("../../../tests/parity/targets/atom_array.json"),
        include_str!("../../../tests/parity/targets/cat_chain.json"),
        include_str!("../../../tests/parity/targets/transmon_lattice.json"),
        SURFACE_TARGET,
    ] {
        let target = Target::from_json(raw).unwrap();
        assert_eq!(target.canonical_json(), raw);
    }
    let target = Target::from_json(SURFACE_TARGET).unwrap();
    assert_eq!(
        target.gate_calibration(0, Gate::S, [1, 2]),
        Some(GateCalibration::VirtualZ {
            phase_rad: FRAC_PI_2,
        })
    );
    let mut invalid: Value = serde_json::from_str(SURFACE_TARGET).unwrap();
    let rows = invalid["gate_calibrations"].as_array_mut().unwrap();
    rows.push(rows[0].clone());
    assert!(Target::from_json(invalid.to_string()).is_err());
}

#[test]
fn several_qubits_plays_each_carriers_calibrated_flip() -> BuildResult<()> {
    let target = Target::from_json(SURFACE_TARGET).unwrap();
    let mut k = KernelBuilder::for_target(&target);
    let carriers = [k.qudit(0)?, k.qudit(1)?, k.qudit(2)?];
    for qudit in carriers {
        let mut d = k.drive_line(&qudit)?;
        let flip = d.calibration(&k, Gate::X, DEFAULT_TRANSITION)?;
        k.drive_calibrated(&mut d, flip)?;
    }
    check_additional("several_qubits", k);
    Ok(())
}

#[test]
fn measure_and_react_uses_the_published_reset_calibrations() -> BuildResult<()> {
    let target = Target::from_json(SURFACE_TARGET).unwrap();
    let mut k = KernelBuilder::for_target(&target);
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    let flip = d.calibration(&k, Gate::X, DEFAULT_TRANSITION)?;
    let half_flip = d.calibration(&k, Gate::X90, DEFAULT_TRANSITION)?;
    let measurement = r.calibration(&k, DEFAULT_TRANSITION)?;
    k.drive_calibrated(&mut d, half_flip)?;
    k.sync(&mut [(&mut d).into(), (&mut r).into()])?;
    let outcome = k.readout_calibrated(&mut r, measurement)?;
    k.sync(&mut [(&mut d).into(), (&mut r).into()])?;
    k.if_(outcome, |k, reached| {
        if reached {
            k.drive_calibrated(&mut d, flip)?;
        }
        Ok(())
    })?;
    k.sync(&mut [(&mut d).into(), (&mut r).into()])?;
    k.readout_calibrated(&mut r, measurement)?;
    check_additional("measure_and_react", k);
    Ok(())
}

#[test]
fn many_rounds_carries_both_lines_and_tones() -> BuildResult<()> {
    let reference: Value = serde_json::from_str(include_str!("builder_oracle.json")).unwrap();
    let rate = reference["many_rounds"]["rate"].as_f64().unwrap();
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(14)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    k.repeat(0, 1_000, 1, |k| {
        let x = k.square(NS.checked_scale(20.0)?, rate)?;
        k.drive(&mut d, x)?;
        k.sync(&mut [(&mut d).into(), (&mut r).into()])?;
        let probe = k.square(NS.checked_scale(400.0)?, 0.05)?;
        let outcome = k.readout(&mut r, probe)?;
        k.if_(outcome, |k, reached| {
            if reached {
                let x = k.square(NS.checked_scale(40.0)?, rate)?;
                k.drive(&mut d, x)?;
            }
            Ok(())
        })?;
        k.sync(&mut [(&mut d).into(), (&mut r).into()])
    })?;
    check_additional("many_rounds", k);
    Ok(())
}

#[test]
fn controller_tutorial_builds_the_export_input() -> BuildResult<()> {
    let mut k = KernelBuilder::new(1.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    let pulse = k.gaussian(NS.checked_scale(40.0)?, 0.5, NS.checked_scale(10.0)?)?;
    k.drive(&mut d, pulse)?;
    k.sync(&mut [(&mut d).into(), (&mut r).into()])?;
    let readout = k.square(NS.checked_scale(200.0)?, 0.05)?;
    k.readout(&mut r, readout)?;
    check_additional("kernel_to_controller", k);
    Ok(())
}

#[test]
fn isa_limits_tutorial_records_feedback_on_distinct_carriers() -> BuildResult<()> {
    let mut k = KernelBuilder::new(1.0)?;
    let measured = k.qudit(0)?;
    let other = k.qudit(2)?;
    let mut r = k.readout_line(&measured)?;
    let mut d = k.drive_line(&other)?;
    let probe = k.square(200, 0.05)?;
    let flip = k.gaussian(40, 0.5, 10.0)?;
    let outcome = k.readout(&mut r, probe)?;
    k.sync(&mut [(&mut r).into(), (&mut d).into()])?;
    k.if_(outcome, |k, reached| {
        if reached {
            k.drive(&mut d, flip)?;
        }
        Ok(())
    })?;
    check_additional("isa_limits", k);
    Ok(())
}

#[test]
fn transmon_coupling_tutorial_uses_the_same_calibration_twice() -> BuildResult<()> {
    let target = Target::from_json(SURFACE_TARGET).unwrap();
    let mut k = KernelBuilder::for_target(&target);
    let q = k.qudit(14)?;
    let mut flux_line = k.coupling_line(&[q])?;
    let mut d = k.drive_line(&q)?;
    let half_flip = d.calibration(&k, Gate::X90, DEFAULT_TRANSITION)?;
    k.drive_calibrated(&mut d, half_flip)?;
    k.sync(&mut [(&mut flux_line).into(), (&mut d).into()])?;
    let flux = Param::<f64>::new(0, "flux");
    let wave = k.gaussian_square(
        NS.checked_scale(80.0)?,
        &flux,
        NS.checked_scale(8.0)?,
        NS.checked_scale(40.0)?,
    )?;
    k.drive_coupling(&mut flux_line, wave)?;
    k.sync(&mut [(&mut flux_line).into(), (&mut d).into()])?;
    k.drive_calibrated(&mut d, half_flip)?;
    check_additional("coupling_lines_transmons", k);
    Ok(())
}

#[test]
fn calibrated_xy_weight_and_virtual_z_follow_the_python_trace() -> BuildResult<()> {
    let target = Target::from_json(SURFACE_TARGET).unwrap();
    let mut k = KernelBuilder::for_target(&target);
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let y = d.calibration(&k, Gate::Y, DEFAULT_TRANSITION)?;
    let s = d.calibration(&k, Gate::S, DEFAULT_TRANSITION)?;
    k.drive_calibrated(&mut d, y)?;
    k.drive_calibrated(&mut d, s)?;
    check_additional("rotated_calibrations", k);
    Ok(())
}

#[test]
fn classical_tutorial_declares_the_specialized_decoder() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let mut decoder = ClassicalFunction::new("decode__1", 4_500.0);
    decoder.minimum_ns = 2_900.0;
    decoder.nominal_ns = 3_800.0;
    decoder.args = vec![ClassicalType::Bits(1)];
    decoder.results = vec![ClassicalType::Bits(1)];
    assert_eq!(decoder.dispatch_key()?, 2_227_868_772);
    k.declare_classical(&decoder)?;
    k.declare_classical(&decoder)?;
    check_additional("classical_calls_declaration", k);
    Ok(())
}

#[test]
fn classical_submission_and_numeric_answer_match_python_words() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    let envelope = k.square(40, 0.05)?;
    let measurement = k.readout(&mut r, envelope)?;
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
    assert!(reply.in_time.is_none());
    let [ClassicalAnswer::Number(answer)] = reply.answers.as_slice() else {
        panic!("score returns one number");
    };
    let test = k.compare_classical(Comparison::Greater, answer.clone(), 0.25, NumericType::F64)?;
    k.if_(test, |k, reached| {
        if reached {
            let x = k.square(20, 0.2)?;
            k.drive(&mut d, x)?;
        }
        Ok(())
    })?;
    check_additional("classical_answer", k);
    Ok(())
}

#[test]
fn selected_numeric_expression_is_emitted_on_first_use() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    let envelope = k.square(40, 0.05)?;
    let measurement = k.readout(&mut r, envelope)?;
    // The Python conditional expression emits empty control-flow arms before its select.
    k.if_(measurement, |_, _| Ok(()))?;
    let amplitude = Expr::select(measurement, 0.3, 0.1);
    let x = k.square(20, amplitude)?;
    k.drive(&mut d, x)?;
    check_additional("selected_amplitude", k);
    Ok(())
}

#[test]
fn chosen_numbers_match_python_packed_words() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    let probe = k.square(40, 0.05)?;
    let first = k.readout(&mut r, probe)?;
    let probe = k.square(40, 0.06)?;
    let second = k.readout(&mut r, probe)?;
    k.if_(first, |_, _| Ok(()))?;
    let low = Chosen::select(first, Chosen::value(0.25), Chosen::value(0.125))?;
    k.if_(second, |_, _| Ok(()))?;
    let high = Chosen::select(second, Chosen::value(0.5), Chosen::value(0.25))?;
    let amplitude = (low + high)?.map(|value| value * 0.5);
    let pulse = k.square(20, amplitude.clone())?;
    k.drive(&mut d, pulse)?;
    let condition = Cond::from(&amplitude.contains(&[0.25, 0.3125]));
    k.if_short_circuit(&condition, |k, reached| {
        let pulse = k.square(20, if reached { 0.2 } else { 0.4 })?;
        k.drive(&mut d, pulse)
    })?;
    check_additional("chosen_numeric_outcomes", k);
    Ok(())
}

#[test]
fn chosen_numbers_limit_distinct_outcomes() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut r = k.readout_line(&q)?;
    let mut value = Chosen::value(0);
    for offset in 0..6 {
        let probe = k.square(40, 0.05)?;
        let measurement = k.readout(&mut r, probe)?;
        let bit = Chosen::select(measurement, Chosen::value(1 << offset), Chosen::value(0))?;
        value = (value + bit.clone())?;
        // Reusing a measurement does not increase the number of possible outcomes.
        value = (value - bit.clone())?;
        value = (value + bit)?;
    }
    let probe = k.square(40, 0.05)?;
    let measurement = k.readout(&mut r, probe)?;
    let bit = Chosen::select(measurement, Chosen::value(64), Chosen::value(0))?;
    assert_eq!(
        (value + bit).unwrap_err(),
        BuildError::LimitExceeded("a chosen value may have at most 64 outcome paths")
    );
    Ok(())
}

#[test]
fn a_definition_call_rebinds_lines_and_returns_its_measurement() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let definition = Definition {
        name: "oracle_measure",
        value_types: &[NumericType::F64],
        qudit_lines: &[DefinitionLines {
            drive: true,
            readout: true,
        }],
        coupling_lines: &[],
        measurements: 1,
        readouts: 1,
    };
    let amplitude = Param::<f64>::new(0, "amplitude");
    let measurements = k.call(&definition, &[q], &[amplitude.expr()])?;
    assert!(k.has_definition_calls());
    k.if_(measurements[0], |k, reached| {
        if reached {
            let x = k.square(20, 0.25)?;
            k.drive(&mut d, x)?;
        }
        Ok(())
    })?;
    check_additional("definition_call", k);
    Ok(())
}

#[test]
fn loop_exit_keeps_the_states_at_the_break_point() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    k.name_line(&mut d, "d")?;
    k.name_line(&mut r, "r")?;
    k.repeat_named_measurement(0, 3, 1, "measured", |k| {
        let ro = k.square(40, 0.05)?;
        let measured = k.readout(&mut r, ro)?;
        k.leave_if(measured, ExitWhen::False, LoopExit::Leave)?;
        let x = k.square(20, 0.2)?;
        k.drive(&mut d, x)?;
        k.sync(&mut [(&mut d).into(), (&mut r).into()])?;
        Ok(measured)
    })?;
    check_additional("loop_leave", k);
    Ok(())
}

#[test]
fn an_aliased_condition_keeps_its_distinct_loop_entry() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    k.name_line(&mut d, "d")?;
    k.name_line(&mut r, "r")?;
    let ro = k.square(40, 0.05)?;
    let saved = k.readout(&mut r, ro)?;
    let first = k.stand_in_condition(saved)?;
    let last = k.repeat_condition(0, 3, 1, first.condition(), Some("first"), |k, _| {
        let ro = k.square(40, 0.05)?;
        let readout = k.readout(&mut r, ro)?;
        k.if_(saved, |k, reached| {
            if reached {
                let x = k.square(20, 0.2)?;
                k.drive(&mut d, x)?;
            }
            Ok(())
        })?;
        Ok(readout.into())
    })?;
    k.serve_condition_stand_in(first, None)?;
    k.if_(last, |k, reached| {
        if reached {
            let x = k.square(20, 0.3)?;
            k.drive(&mut d, x)?;
        }
        Ok(())
    })?;
    check_additional("aliased_condition", k);
    Ok(())
}

#[test]
fn settled_measurement_arms_match_python_words() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    let probe = k.square(40, 0.05)?;
    let first = k.readout(&mut r, probe)?;
    let probe = k.square(40, 0.06)?;
    let second = k.readout(&mut r, probe)?;

    k.if_(first, |k, first_arm| {
        if first_arm {
            k.if_(first, |k, reached| {
                assert!(reached, "the first outcome is true in this arm");
                let x = k.square(20, 0.1)?;
                k.drive(&mut d, x)
            })?;
            k.if_(second, |k, second_arm| {
                if second_arm {
                    let x = k.square(20, 0.2)?;
                    k.drive(&mut d, x)
                } else {
                    k.if_(first, |k, reached| {
                        assert!(reached, "the first outcome is still true");
                        k.if_(second, |k, reached| {
                            assert!(!reached, "the second outcome is false in this arm");
                            let x = k.square(20, 0.3)?;
                            k.drive(&mut d, x)
                        })
                    })
                }
            })
        } else {
            k.if_(first, |k, reached| {
                assert!(!reached, "the first outcome is false in this arm");
                let x = k.square(20, 0.4)?;
                k.drive(&mut d, x)
            })
        }
    })?;
    for amplitude in [0.5, 0.6] {
        k.if_(first, |k, reached| {
            if reached {
                let x = k.square(20, amplitude)?;
                k.drive(&mut d, x)?;
            }
            Ok(())
        })?;
    }
    check_additional("settled_arms", k);
    Ok(())
}

#[test]
fn measurement_boolean_conditions_match_python_words() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    let probe = k.square(40, 0.05)?;
    let first = k.readout(&mut r, probe)?;
    let probe = k.square(40, 0.06)?;
    let second = k.readout(&mut r, probe)?;

    for (condition, amplitude) in [
        (Cond::from(first) & !Cond::from(second), 0.1),
        (!Cond::from(first) | Cond::from(second), 0.2),
    ] {
        k.if_short_circuit(&condition, |k, reached| {
            if reached {
                let x = k.square(20, amplitude)?;
                k.drive(&mut d, x)?;
            }
            Ok(())
        })?;
    }
    let both = Cond::all([Cond::from(first), !Cond::from(second)]);
    k.if_cond(&both, |k, reached| {
        if reached {
            k.if_(first, |k, first| {
                assert!(first);
                k.if_(second, |k, second| {
                    assert!(!second);
                    let x = k.square(20, 0.3)?;
                    k.drive(&mut d, x)
                })
            })?;
            k.if_cond(&!both.clone(), |_, reached| {
                assert!(!reached);
                Ok(())
            })?;
        }
        Ok(())
    })?;

    let neither_first = !Cond::from(first);
    let neither_second = !Cond::from(second);
    for (condition, amplitude) in [
        (both, 0.4),
        (Cond::any([first, second]), 0.5),
        (neither_first.clone() & neither_second.clone(), 0.6),
        (neither_first.clone() | neither_second.clone(), 0.7),
        (neither_first ^ neither_second, 0.8),
    ] {
        k.if_cond(&condition, |k, reached| {
            if reached {
                let x = k.square(20, amplitude)?;
                k.drive(&mut d, x)?;
            }
            Ok(())
        })?;
    }
    check_additional("boolean_conditions", k);
    Ok(())
}

#[test]
fn classical_boolean_conditions_match_python_words() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    let probe = k.square(40, 0.05)?;
    let first = k.readout(&mut r, probe)?;
    let probe = k.square(40, 0.06)?;
    let second = k.readout(&mut r, probe)?;

    let mut report = ClassicalFunction::new("report_bit__1", 100.0);
    report.args = vec![ClassicalType::Bits(1)];
    report.results = vec![ClassicalType::Bits(1)];
    let mut bits = Vec::new();
    for input in [first, second] {
        let mut call = k.submit_classical(&report, &[ClassicalArgument::Measurements(&[input])])?;
        let reply = k.wait_classical(&mut call, None)?;
        let [ClassicalAnswer::Bit(bit)] = reply.answers.as_slice() else {
            panic!("report_bit returns one bit");
        };
        bits.push(Cond::from(*bit));
    }
    let [a, b] = bits.try_into().expect("one bit per measurement");
    let either = a.clone() | b.clone();
    let condition = (a.clone() & !b.clone()) ^ either;
    for (condition, amplitude) in [(condition, 0.2), (Cond::all([a, b.clone()]), 0.3)] {
        k.if_cond(&condition, |k, reached| {
            if reached {
                let x = k.square(20, amplitude)?;
                k.drive(&mut d, x)?;
            }
            Ok(())
        })?;
    }
    k.if_short_circuit(&(Cond::from(first) & b), |k, reached| {
        if reached {
            let x = k.square(20, 0.4)?;
            k.drive(&mut d, x)?;
        }
        Ok(())
    })?;
    check_additional("classical_boolean_conditions", k);
    Ok(())
}

#[test]
fn retained_measurement_conditions_match_pythons_outcome_limit() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut r = k.readout_line(&q)?;
    let mut parity = Cond::from(false);
    for _ in 0..7 {
        let probe = k.square(40, 0.05)?;
        parity = parity ^ !Cond::from(k.readout(&mut r, probe)?);
    }
    let before = k.words()?.len();
    check_refusal(
        "boolean_outcome_limit",
        k.if_cond(&parity, |_, _| panic!("condition has too many outcomes")),
    );
    assert_eq!(k.words()?.len(), before);
    Ok(())
}

#[test]
fn loop_facts_exclude_the_condition_carried_between_iterations() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    let probe = k.square(40, 0.05)?;
    let fixed = k.readout(&mut r, probe)?;
    let probe = k.square(40, 0.06)?;
    let carried = k.readout(&mut r, probe)?;
    let mut loop_arms = Vec::new();
    k.if_(fixed, |k, reached| {
        if !reached {
            return Ok(());
        }
        k.if_(carried, |k, reached| {
            if !reached {
                return Ok(());
            }
            k.repeat_condition(0, 3, 1, carried.into(), None, |k, carried| {
                k.if_(carried, |k, reached| {
                    loop_arms.push(reached);
                    if reached {
                        let x = k.square(20, 0.1)?;
                        k.drive(&mut d, x)?;
                    }
                    Ok(())
                })?;
                k.if_(fixed, |k, reached| {
                    assert!(reached, "the loop never changes the fixed outcome");
                    let x = k.square(20, 0.2)?;
                    k.drive(&mut d, x)
                })?;
                let probe = k.square(40, 0.07)?;
                k.readout(&mut r, probe).map(Into::into)
            })?;
            k.if_(carried, |_, reached| {
                assert!(
                    reached,
                    "the loop restores the fact about its entering outcome"
                );
                Ok(())
            })
        })
    })?;
    assert_eq!(loop_arms, [true, false]);
    k.words()?;
    Ok(())
}

#[test]
fn settled_arms_validate_conditions_and_propagate_recording_failure() -> BuildResult<()> {
    fn measurement(k: &mut KernelBuilder<'_>) -> BuildResult<cudaq_pulse::Measurement> {
        let q = k.qudit(0)?;
        let mut r = k.readout_line(&q)?;
        let probe = k.square(40, 0.05)?;
        k.readout(&mut r, probe)
    }

    let mut other = KernelBuilder::new(2.0)?;
    let foreign = measurement(&mut other)?;
    let mut k = KernelBuilder::new(2.0)?;
    let local = measurement(&mut k)?;
    assert!(matches!(
        k.if_(local, |k, reached| {
            assert!(reached);
            assert!(matches!(
                k.if_(foreign, |_, _| panic!(
                    "a foreign condition passed validation"
                )),
                Err(BuildError::WrongBuilder)
            ));
            assert!(matches!(
                k.if_(local, |_, _| Err(BuildError::InvalidInput("failed arm"))),
                Err(BuildError::InvalidInput("failed arm"))
            ));
            Ok(())
        }),
        Err(BuildError::Aborted)
    ));
    assert!(matches!(k.words(), Err(BuildError::Aborted)));
    Ok(())
}

#[test]
fn trace_sites_and_legacy_callback_keep_their_packed_layout() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let x = k.square(20, 0.25)?;
    k.drive(&mut d, x)?;
    k.record_site(0)?;
    k.wait(&mut d, 4)?;
    k.record_site(1)?;
    k.shift_phase(d.tone(), 0.5)?;
    k.record_site(2)?;
    check_additional("numbered_sites", k);

    let mut k = KernelBuilder::new(2.0)?;
    k.named_custom(12, "legacy_envelope")?;
    check_additional("legacy_callback", k);
    Ok(())
}

#[test]
fn baseband_coupling_carries_line_state_in_python_source_order() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(14)?;
    k.limit_cycles(120)?;
    let mut flux = k.coupling_line(&[q])?;
    let mut d = k.drive_line(&q)?;
    k.name_line(&mut flux, "flux")?;
    k.name_line(&mut d, "d")?;
    k.repeat(0, 3, 1, |k| {
        let x = k.square(20, 0.25)?;
        k.drive_coupling(&mut flux, x)?;
        k.wait(&mut d, 4)?;
        k.sync(&mut [(&mut flux).into(), (&mut d).into()])
    })?;
    check_additional("baseband_coupling", k);
    Ok(())
}

#[test]
fn cat_tutorial_drive_follows_the_coupling_tone() -> BuildResult<()> {
    let mut k = KernelBuilder::new(1.0)?;
    let storage = k.qudit(0)?;
    let buffer = k.qudit(1)?;
    let mut line = k.coupling_line(&[buffer, storage])?;
    let mut drive = k.drive_line(&buffer)?;
    k.sync(&mut [(&mut line).into(), (&mut drive).into()])?;
    let pump = Param::<f64>::new(0, "pump");
    let waveform = k.gaussian_square(
        NS.checked_scale(200.0)?,
        &pump,
        NS.checked_scale(8.0)?,
        NS.checked_scale(160.0)?,
    )?;
    let tone = k.coupling_tone(
        &line,
        CouplingPump {
            frequency_hz: 1e9,
            followers: [(0, 2), (1, -1)],
        },
    )?;
    k.drive_coupling_with_tone(&mut line, waveform, tone)?;
    let waveform = k.square(NS.checked_scale(200.0)?, 0.1)?;
    k.drive(&mut drive, waveform)?;
    check_additional("coupling_lines_cat_qubits", k);
    Ok(())
}

#[test]
fn move_records_preserve_caller_carrier_order_and_sync() -> BuildResult<()> {
    let mut k = KernelBuilder::new(1.0)?;
    let q0 = k.qudit(0)?;
    let q1 = k.qudit(1)?;
    let mut mover = k.move_line(0)?;
    let mut d = k.drive_line(&q0)?;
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
    k.sync(&mut [(&mut mover).into(), (&mut d).into()])?;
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
    )?;
    check_additional("motion", k);
    Ok(())
}

#[test]
fn runtime_refusals_match_python_categories() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    check_refusal("invalid_duration", k.square(0, 0.5));
    check_refusal("oversized_samples", k.custom_samples(&[0.0; 253]));
    let q = k.qudit(14)?;
    check_refusal("duplicate_carriers", k.coupling_line(&[q, q]));
    assert!(k.words()?.is_empty());
    let mut line = k.coupling_line(&[q])?;
    let waveform = k.square_complex(20, 0.25, 0.125)?;
    let waveform = k.wf_neg(waveform)?;
    let before = k.words()?.len();
    check_refusal("complex_baseband", k.drive_coupling(&mut line, waveform));
    assert_eq!(k.words()?.len(), before);
    Ok(())
}

#[test]
fn first_pulse_uses_symbolic_amplitude_and_time_units() -> BuildResult<()> {
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let mut k = KernelBuilder::for_target(&target);
    let q = k.qudit(0)?;
    let mut drive = k.drive_line(&q)?;
    let mut readout = k.readout_line(&q)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    let flip = k.gaussian(NS.checked_scale(32.0)?, &amplitude, NS.checked_scale(8.0)?)?;
    k.drive(&mut drive, flip)?;
    k.sync(&mut [Line::Drive(&mut drive), Line::Readout(&mut readout)])?;
    let envelope = k.square(NS.checked_scale(300.0)?, 0.05)?;
    k.readout(&mut readout, envelope)?;
    assert_eq!(k.parameters().next().unwrap().name.as_ref(), "amplitude");
    check_additional("first_pulse_transmons", k);
    Ok(())
}

#[test]
fn cross_tones_follow_their_own_state() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q0 = k.qudit(0)?;
    let q1 = k.qudit(1)?;
    let mut d0 = k.drive_line(&q0)?;
    let mut d1 = k.drive_line(&q1)?;
    let tone1 = d1.tone();
    k.sync(&mut [Line::Drive(&mut d0), Line::Drive(&mut d1)])?;
    let sx = k.drag(40, 0.025, 10.0, 0.5)?;
    let cr = k.gaussian(200, 0.10, 50.0)?;
    let cr_negative = k.gaussian(200, -0.10, 50.0)?;
    let x_ctrl = k.square(40, 0.047)?;
    k.drive(&mut d1, sx)?;
    k.drive_with_tone(&mut d0, cr, tone1)?;
    k.drive(&mut d0, x_ctrl)?;
    k.drive_with_tone(&mut d0, cr_negative, tone1)?;
    k.drive(&mut d1, sx)?;
    check("workload_cnot_cr", k);
    Ok(())
}

#[test]
fn bell_workload() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q0 = k.qudit(0)?;
    let q1 = k.qudit(1)?;
    let mut d0 = k.drive_line(&q0)?;
    let mut d1 = k.drive_line(&q1)?;
    let mut r0 = k.readout_line(&q0)?;
    let mut r1 = k.readout_line(&q1)?;
    let tone0 = d0.tone();
    let tone1 = d1.tone();
    k.shift_phase(tone0, FRAC_PI_2)?;
    let sx = k.drag(40, 0.25, 10.0, 0.5)?;
    k.drive(&mut d0, sx)?;
    k.shift_phase(tone0, FRAC_PI_2)?;
    k.sync(&mut [(&mut d0).into(), (&mut d1).into()])?;
    k.drive(&mut d1, sx)?;
    let cr = k.gaussian(200, 0.1, 50.0)?;
    k.drive_with_tone(&mut d0, cr, tone1)?;
    let x = k.square(40, 0.047)?;
    k.drive(&mut d0, x)?;
    let cr = k.gaussian(200, -0.1, 50.0)?;
    k.drive_with_tone(&mut d0, cr, tone1)?;
    k.drive(&mut d1, sx)?;
    k.sync(&mut [
        (&mut d0).into(),
        (&mut d1).into(),
        (&mut r0).into(),
        (&mut r1).into(),
    ])?;
    let envelope = k.square(1000, 0.05)?;
    k.readout(&mut r0, envelope)?;
    k.readout(&mut r1, envelope)?;
    check("workload_bell", k);
    Ok(())
}

fn readout_algebra() -> BuildResult<KernelBuilder<'static>> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    let a = k.cosine(16, 0.2)?;
    let b = k.custom_samples(&[0.0, 0.1, 0.2, 0.1].repeat(4))?;
    let b = k.wf_add(a, b)?;
    let b = k.wf_scale(b, 1.5)?;
    let inverted = k.wf_neg(b)?;
    k.drive(&mut d, inverted)?;
    k.sync(&mut [(&mut d).into(), (&mut r).into()])?;
    let envelope = k.square(200, 0.05)?;
    k.readout(&mut r, envelope)?;
    Ok(k)
}

#[test]
fn sampled_waveforms_and_algebra() -> BuildResult<()> {
    for case in ["readout_and_algebra", "readout_and_algebra_packed"] {
        check(case, readout_algebra()?);
    }
    Ok(())
}

#[test]
fn repeated_state_matches_python_loop_carries() -> BuildResult<()> {
    for (case, count) in [
        ("dd_loop_n8", 8),
        ("dd_loop_n8_packed", 8),
        ("dd_loop_n32", 32),
        ("dd_loop_n128", 128),
        ("dd_loop_n512", 512),
    ] {
        let mut k = KernelBuilder::new(2.0)?;
        let q = k.qudit(0)?;
        let mut line = k.drive_line(&q)?;
        let x = k.square(40, 0.047)?;
        k.repeat(0, count, 1, |k| k.drive(&mut line, x))?;
        check(case, k);
    }

    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut line = k.drive_line(&q)?;
    let y = k.drag(40, 0.2, 10.0, 0.5)?;
    k.wait(&mut line, 50)?;
    k.repeat(0, 6, 1, |k| {
        k.wait(&mut line, 100)?;
        k.drive(&mut line, y)?;
        k.wait(&mut line, 100)
    })?;
    check("cpmg_with_waits", k);
    Ok(())
}

#[test]
fn parametric_masks_and_lazy_numeric_ids() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut line = k.drive_line(&q)?;
    let amplitude = Param::<f64>::new(0, "amp");
    let steps = Param::<i64>::new(1, "n");
    k.repeat(0, 3, 1, |k| {
        let envelope = k.gaussian(40, amplitude.expr() * 0.5, 10.0)?;
        k.drive(&mut line, envelope)?;
        k.wait(&mut line, steps.expr() * 2)
    })?;
    k.shift_phase(line.tone(), -amplitude.expr())?;
    check("parametric", k);
    Ok(())
}

#[test]
fn measurements_join_line_and_tone_state() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut r = k.readout_line(&q)?;
    let envelope = k.square(10, 0.2)?;
    let bit = k.readout(&mut r, envelope)?;
    k.if_(
        bit,
        |k, then_arm| if then_arm { k.wait(&mut r, 10) } else { Ok(()) },
    )?;
    check("measurement_branch", k);

    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    let x = k.square(40, 0.1)?;
    k.sync(&mut [(&mut d).into(), (&mut r).into()])?;
    let envelope = k.square(300, 0.05)?;
    let bit = k.readout(&mut r, envelope)?;
    k.if_(
        bit,
        |k, then_arm| if then_arm { k.drive(&mut d, x) } else { Ok(()) },
    )?;
    k.wait(&mut d, 10)?;
    check("active_reset", k);
    Ok(())
}

#[test]
fn feedback_can_update_the_same_line_in_both_arms() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    let envelope = k.square(300, 0.05)?;
    let bit = k.readout(&mut r, envelope)?;
    k.if_(bit, |k, then_arm| {
        if then_arm {
            let x = k.square(40, 0.1)?;
            k.drive(&mut d, x)
        } else {
            k.wait(&mut d, 40)
        }
    })?;
    check("feedback_both_return", k);

    let mut k = KernelBuilder::new(2.0)?;
    let q0 = k.qudit(0)?;
    let q1 = k.qudit(1)?;
    let mut d0 = k.drive_line(&q0)?;
    let mut d1 = k.drive_line(&q1)?;
    let mut r0 = k.readout_line(&q0)?;
    let envelope = k.square(300, 0.05)?;
    let bit = k.readout(&mut r0, envelope)?;
    k.sync(&mut [(&mut d0).into(), (&mut d1).into(), (&mut r0).into()])?;
    k.if_(bit, |k, then_arm| {
        if then_arm {
            k.wait(&mut d0, 40)
        } else {
            k.shift_phase(d1.tone(), PI)?;
            let x = k.square(40, 0.1)?;
            k.drive(&mut d1, x)
        }
    })?;
    let x = k.square(20, 0.2)?;
    k.drive(&mut d0, x)?;
    check("negated_feedback", k);
    Ok(())
}

#[test]
fn feedback_inside_a_loop_retains_the_last_measurement() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let mut r = k.readout_line(&q)?;
    let retained = k.repeat_measurement(0, 5, 1, |k| {
        let envelope = k.square(300, 0.05)?;
        let bit = k.readout(&mut r, envelope)?;
        k.sync(&mut [(&mut d).into(), (&mut r).into()])?;
        k.if_(bit, |k, then_arm| {
            if then_arm {
                let x = k.square(40, 0.1)?;
                k.drive(&mut d, x)?;
            }
            Ok(())
        })?;
        Ok(bit)
    })?;
    assert!(retained.is_some());
    check("feedback_in_loop", k);
    Ok(())
}

#[test]
fn loop_period_source_and_maximum_program_duration_match_python() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    k.limit_cycles(121)?;
    k.limit_cycles(120)?;
    let q0 = k.qudit(0)?;
    let q1 = k.qudit(1)?;
    let mut d0 = k.drive_line(&q0)?;
    let mut d1 = k.drive_line(&q1)?;
    let x = k.square(40, 0.1)?;
    k.repeat(0, 3, 1, |k| {
        k.drive(&mut d0, x)?;
        k.sync(&mut [(&mut d0).into(), (&mut d1).into()])?;
        k.round_period_at(60, "m3_builder_oracle.py", 9)
    })?;
    check_additional("timed_period", k);
    Ok(())
}

fn drive_lines(k: &mut KernelBuilder<'_>, qudits: i64) -> BuildResult<Vec<cudaq_pulse::DriveLine>> {
    let qudits = (0..qudits)
        .map(|index| k.qudit(index))
        .collect::<BuildResult<Vec<_>>>()?;
    qudits.iter().map(|qudit| k.drive_line(qudit)).collect()
}

fn pair<T>(items: &mut [T], first: usize, second: usize) -> (&mut T, &mut T) {
    if first < second {
        let (left, right) = items.split_at_mut(second);
        (&mut left[first], &mut right[0])
    } else {
        let (left, right) = items.split_at_mut(first);
        (&mut right[0], &mut left[second])
    }
}

fn controlled_not(
    k: &mut KernelBuilder<'_>,
    control: &mut cudaq_pulse::DriveLine,
    target: &mut cudaq_pulse::DriveLine,
) -> BuildResult<()> {
    let sx = k.drag(40, 0.025, 10.0, 0.5)?;
    let cr = k.gaussian(200, 0.1, 50.0)?;
    let cr_negative = k.gaussian(200, -0.1, 50.0)?;
    let x = k.square(40, 0.047)?;
    let tone = target.tone();
    k.drive(target, sx)?;
    k.drive_with_tone(control, cr, tone)?;
    k.drive(control, x)?;
    k.drive_with_tone(control, cr_negative, tone)?;
    k.drive(target, sx)
}

#[test]
fn qaoa_and_vqe_workloads() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let mut lines = drive_lines(&mut k, 4)?;
    for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
        let (control, target) = pair(&mut lines, a, b);
        k.sync(&mut [(&mut *control).into(), (&mut *target).into()])?;
        controlled_not(&mut k, control, target)?;
        k.shift_phase(target.tone(), 2.0 * 0.3)?;
        controlled_not(&mut k, control, target)?;
    }
    let sx = k.drag(40, 0.25, 10.0, 0.5)?;
    for line in &mut lines {
        let tone = line.tone();
        k.shift_phase(tone, FRAC_PI_2)?;
        k.drive(line, sx)?;
        k.shift_phase(tone, 2.0 * 0.7)?;
        k.drive(line, sx)?;
        k.shift_phase(tone, FRAC_PI_2)?;
    }
    check("workload_qaoa4", k);

    let mut k = KernelBuilder::new(2.0)?;
    let mut lines = drive_lines(&mut k, 4)?;
    let sx = k.drag(40, 0.25, 10.0, 0.5)?;
    for (line, theta) in lines.iter_mut().zip([0.3, 0.5, 0.7, 0.9]) {
        let tone = line.tone();
        k.shift_phase(tone, -FRAC_PI_2)?;
        k.drive(line, sx)?;
        k.shift_phase(tone, theta)?;
        k.drive(line, sx)?;
        k.shift_phase(tone, FRAC_PI_2)?;
    }
    for (a, b) in [(0, 1), (1, 2), (2, 3)] {
        let (control, target) = pair(&mut lines, a, b);
        k.sync(&mut [(&mut *control).into(), (&mut *target).into()])?;
        controlled_not(&mut k, control, target)?;
    }
    check("workload_vqe_hea", k);
    Ok(())
}

#[test]
fn syndrome_and_dynamical_decoupling_workloads() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q0 = k.qudit(0)?;
    let mut lines = drive_lines(&mut k, 5)?;
    let mut readout = k.readout_line(&q0)?;
    let sx = k.drag(40, 0.25, 10.0, 0.5)?;
    let tone = lines[0].tone();
    k.shift_phase(tone, FRAC_PI_2)?;
    k.drive(&mut lines[0], sx)?;
    k.shift_phase(tone, FRAC_PI_2)?;
    for i in 1..5 {
        let (control, target) = pair(&mut lines, 0, i);
        k.sync(&mut [(&mut *control).into(), (&mut *target).into()])?;
        controlled_not(&mut k, control, target)?;
    }
    k.shift_phase(tone, FRAC_PI_2)?;
    k.drive(&mut lines[0], sx)?;
    k.shift_phase(tone, FRAC_PI_2)?;
    k.sync(&mut [(&mut lines[0]).into(), (&mut readout).into()])?;
    let envelope = k.square(1000, 0.05)?;
    k.readout(&mut readout, envelope)?;
    check("workload_syndrome", k);

    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut line = k.drive_line(&q)?;
    let x = k.square(40, 0.047)?;
    k.wait(&mut line, 100)?;
    k.repeat(0, 8, 1, |k| {
        k.drive(&mut line, x)?;
        k.wait(&mut line, 200)
    })?;
    check("workload_dd_cpmg8", k);
    Ok(())
}

fn surface_syndrome(distance: usize) -> BuildResult<KernelBuilder<'static>> {
    let data = distance * distance;
    let interior = (distance - 1) * (distance - 1);
    let ancillas = interior + 2 * (distance - 1);
    let mut k = KernelBuilder::new(2.0)?;
    let mut lines = drive_lines(&mut k, (data + ancillas) as i64)?;
    let h = k.drag(40, 0.25, 10.0, 0.5)?;
    let cr_positive = k.gaussian(160, 0.12, 40.0)?;
    let cr_negative = k.gaussian(160, -0.12, 40.0)?;
    for a in 0..ancillas {
        let ancilla = data + a;
        let (row, col) = if a < interior {
            ((a / (distance - 1)) as isize, a % (distance - 1))
        } else {
            (-1, a - interior)
        };
        k.drive(&mut lines[ancilla], h)?;
        for dr in 0..2 {
            for dc in 0..2 {
                let r = row + dr;
                let c = col + dc;
                if (0..distance as isize).contains(&r) && c < distance {
                    let q = r as usize * distance + c;
                    let (source, target) = pair(&mut lines, ancilla, q);
                    let tone = target.tone();
                    k.sync(&mut [(&mut *source).into(), target.into()])?;
                    k.drive_with_tone(source, cr_positive, tone)?;
                    k.drive_with_tone(source, cr_negative, tone)?;
                }
            }
        }
    }
    Ok(k)
}

#[test]
fn surface_and_bicycle_corpus() -> BuildResult<()> {
    check("surface_d3", surface_syndrome(3)?);
    check("surface_d3_python", surface_syndrome(3)?);
    check("surface_d5", surface_syndrome(5)?);

    let (rows, cols) = (3, 3);
    let checks = rows * cols;
    let data = 2 * checks;
    let mut k = KernelBuilder::new(2.0)?;
    let mut lines = drive_lines(&mut k, (data + 2 * checks) as i64)?;
    let sx = k.drag(40, 0.025, 10.0, 0.5)?;
    let cr = k.gaussian(200, 0.1, 50.0)?;
    let shifts_r = [0, 0, 3, 0, 1, 2];
    let shifts_c = [0, 1, 0, 2, 0, 2];
    for kind in 0..2 {
        for ci in 0..checks {
            let ancilla = data + kind * checks + ci;
            let (base_row, base_col) = (ci / cols, ci % cols);
            for (dr, dc) in shifts_r.into_iter().zip(shifts_c) {
                let q = ((base_row + dr) % rows) * cols + (base_col + dc) % cols;
                let q = if kind == 1 && q + checks < data {
                    q + checks
                } else {
                    q
                };
                let (source, target) = pair(&mut lines, ancilla, q);
                let tone = target.tone();
                k.sync(&mut [(&mut *source).into(), (&mut *target).into()])?;
                k.drive(target, sx)?;
                k.drive_with_tone(source, cr, tone)?;
            }
        }
    }
    check("bicycle_3x3", k);
    Ok(())
}

#[test]
fn rust_host_control_flow_matches_python_straight_line_trace() -> BuildResult<()> {
    for case in ["python_expressions", "python_expressions_packed"] {
        let mut k = KernelBuilder::new(2.0)?;
        let q = k.qudit(0)?;
        let mut d = k.drive_line(&q)?;
        let amplitudes = [0.1, 0.2, 0.3, 0.4];
        let mut total = 0;
        for (index, amplitude) in amplitudes.into_iter().enumerate() {
            if index == 1 {
                continue;
            }
            if (0 < index && index < 3) || index == amplitudes.len() - 1 {
                total += index as i64;
            }
            let amplitude = if index % 2 == 0 {
                amplitude
            } else {
                -amplitude
            };
            let waveform = k.square(20 + 4 * index as i64, amplitude)?;
            k.drive(&mut d, waveform)?;
            if total > 4 {
                break;
            }
        }
        k.wait(
            &mut d,
            if total >= 4 && amplitudes.len() == 4 {
                total * 10
            } else {
                10
            },
        )?;
        let waveform = k.custom(16, |time| 0.01 * time)?;
        k.drive(&mut d, waveform)?;
        k.shift_frequency(d.tone(), 1e6)?;
        check(case, k);
    }
    Ok(())
}

#[test]
fn host_helpers_and_closures() -> BuildResult<()> {
    fn pi_pulse(
        k: &mut KernelBuilder<'_>,
        line: &mut cudaq_pulse::DriveLine,
        amplitude: f64,
        sigma: f64,
    ) -> BuildResult<()> {
        let waveform = k.gaussian((4.0 * sigma) as i64, amplitude * 0.5, sigma)?;
        k.drive(line, waveform)
    }
    let mut k = KernelBuilder::new(2.0)?;
    let q0 = k.qudit(0)?;
    let q1 = k.qudit(1)?;
    let mut d0 = k.drive_line(&q0)?;
    let mut d1 = k.drive_line(&q1)?;
    for offset in [0.0, PI / 2.0] {
        k.shift_phase(d0.tone(), offset * 0.8)?;
        pi_pulse(&mut k, &mut d0, 0.3, 10.0)?;
    }
    pi_pulse(&mut k, &mut d1, 0.3, 8.0)?;
    pi_pulse(&mut k, &mut d1, 0.8, 10.0)?;
    k.sync(&mut [(&mut d0).into(), (&mut d1).into()])?;
    check("closures_and_helpers", k);
    Ok(())
}

#[test]
fn records_expectations_with_and_without_existing_lines() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q0 = k.qudit(0)?;
    let q1 = k.qudit(1)?;
    let mut d0 = k.drive_line(&q0)?;
    let mut r0 = k.readout_line(&q0)?;
    let x = k.square(12, 0.2)?;
    k.drive(&mut d0, x)?;
    k.expectation(&[q0], "photon_number")?;
    k.expectation(&[q0, q1], "photon_number")?;
    k.wait(&mut r0, 2)?;
    check_additional("expectation_paths", k);
    Ok(())
}

#[test]
fn gaussian_square_derivative_and_complex_scale() -> BuildResult<()> {
    let mut k = KernelBuilder::new(2.0)?;
    let q = k.qudit(0)?;
    let mut d = k.drive_line(&q)?;
    let a = k.gaussian_square(20, 0.2, 2.0, 12)?;
    let b = k.tanh_ramp(20, 0.1, 3.0)?;
    let c = k.wf_mul(a, b)?;
    let c = k.derivative(c)?;
    let d_waveform = k.wf_sub(c, a)?;
    let d_waveform = k.wf_scale_complex(d_waveform, 0.5, 0.125)?;
    k.drive(&mut d, d_waveform)?;
    check_additional("waveform_shapes", k);
    Ok(())
}

#[test]
fn rejects_foreign_and_escaped_values() -> BuildResult<()> {
    let mut first = KernelBuilder::new(2.0)?;
    let mut second = KernelBuilder::new(2.0)?;
    let q = first.qudit(0)?;
    assert!(matches!(
        second.drive_line(&q),
        Err(BuildError::WrongBuilder)
    ));
    let mut line = first.drive_line(&q)?;
    let mut escaped = None;
    first.repeat(0, 2, 1, |k| {
        escaped = Some(k.square(20, 0.1)?);
        Ok(())
    })?;
    assert!(matches!(
        first.drive(&mut line, escaped.unwrap()),
        Err(BuildError::OutOfScope)
    ));
    Ok(())
}
