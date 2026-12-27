// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{CompileError, CompileOptions, Error, ErrorKind, NS, Schedule, Target, compile};
use cudaq_pulse_examples::{
    ExampleResult,
    control_systems_compared::{Fixture, Physics, idle_error, reset_ground},
};
use serde_json::Value;

fn main() -> ExampleResult {
    // [docs:base]
    docs_snippets::region("base"); // docs:hide
    use cudaq_pulse_examples::transmon_target;

    let base = transmon_target()?;
    let document: Value = serde_json::from_str(&base.canonical_json())?;
    let controllers = document["control_system"]["controllers"]
        .as_array()
        .unwrap();
    println!("controllers: {}", controllers.len()); // controllers: 0
    // [/docs:base]
    assert!(controllers.is_empty());

    // [docs:cycles]
    docs_snippets::region("cycles"); // docs:hide
    let cycles = |ns| NS.checked_scale(ns)?.to_cycles(base.clock_ghz());
    println!("{}", cycles(100.0)?); // 200
    // [/docs:cycles]

    // [docs:reset]
    docs_snippets::region("reset"); // docs:hide
    use cudaq_pulse_examples::control_systems_compared::active_reset;

    let fixture = Fixture::load()?;
    let z4 = fixture.z4;
    let reset = active_reset(&base, z4)?;
    // [/docs:reset]
    assert!(!reset.packed_words().is_empty());

    // [docs:reset_on]
    docs_snippets::region("reset_on"); // docs:hide
    fn reset_on(
        target: &Target,
        fixture: &Fixture,
        physics: &Physics,
        schedule: Schedule,
    ) -> ExampleResult<(f64, f64)> {
        let reset = active_reset(target, fixture.z4)?;
        let options = CompileOptions {
            schedule,
            ..Default::default()
        };
        let scheduled = compile(&reset, &options)?.lower(&[])?;
        let ground = reset_ground(&scheduled, fixture, physics)?;
        Ok((scheduled.duration()?.as_nanoseconds(), ground))
    }

    let physics = Physics::new(&fixture);
    // [/docs:reset_on]

    // [docs:fast_slow]
    docs_snippets::region("fast_slow"); // docs:hide
    let [fast, slow, feedline, modules, limited] = fixture.setups.as_slice() else {
        return Err("expected five control systems".into());
    };
    let fast_target = fast.target(&document)?;
    let slow_target = slow.target(&document)?;
    let mut resets = Vec::new();
    for (setup, target) in [(fast, &fast_target), (slow, &slow_target)] {
        let (duration, ground) = reset_on(target, &fixture, &physics, setup.schedule()?)?;
        println!("{}: {duration:.0} ns, P(0) = {ground:.4}", setup.name);
        resets.push((duration, ground));
    }
    // [/docs:fast_slow]

    // [docs:feedlines]
    docs_snippets::region("feedlines"); // docs:hide
    let calibration: Value = serde_json::from_str(include_str!(
        "../../../core/frontend/cudaq_pulse/quantum_systems/calibrations/transmon_surface17.json"
    ))?;
    let groups = calibration["readout"]["feedlines"]["groups"]
        .as_object()
        .unwrap();
    for group in groups.values() {
        let labels = serde_json::from_value::<Vec<String>>(group["qudits"].clone())?;
        println!("{}", labels.join(" "));
    }
    // [/docs:feedlines]

    // [docs:feedline_reset]
    docs_snippets::region("feedline_reset"); // docs:hide
    let feedline_target = feedline.target(&document)?;
    let (duration, ground) = reset_on(&feedline_target, &fixture, &physics, feedline.schedule()?)?;
    println!("{duration:.0} ns, P(0) = {ground:.4}");
    resets.push((duration, ground));
    // [/docs:feedline_reset]

    // [docs:unclocked]
    docs_snippets::region("unclocked"); // docs:hide
    let unclocked = fixture.unclocked_target(&document)?;
    let error = reset_on(&unclocked, &fixture, &physics, Schedule::Alap).unwrap_err();
    let Some(CompileError::Native {
        error: Error::Native(native),
        ..
    }) = error.downcast_ref::<CompileError>()
    else {
        return Err(error);
    };
    assert_eq!(native.kind(), ErrorKind::ControllerLimit);
    println!("{}", native.message.as_deref().unwrap());
    // [/docs:unclocked]

    // [docs:clocked]
    docs_snippets::region("clocked"); // docs:hide
    let modules_target = modules.target(&document)?;
    let (duration, ground) = reset_on(&modules_target, &fixture, &physics, modules.schedule()?)?;
    println!("{duration:.0} ns, P(0) = {ground:.4}");
    resets.push((duration, ground));
    // [/docs:clocked]

    // [docs:limited]
    docs_snippets::region("limited"); // docs:hide
    let limited_target = limited.target(&document)?;
    let (duration, ground) = reset_on(&limited_target, &fixture, &physics, limited.schedule()?)?;
    println!("{duration:.0} ns, P(0) = {ground:.4}");
    resets.push((duration, ground));
    // [/docs:limited]

    // [docs:round]
    docs_snippets::region("round"); // docs:hide
    use cudaq_pulse_examples::control_systems_compared::qec_round;

    let round = qec_round(&base, &fixture)?;
    // [/docs:round]
    assert!(!round.packed_words().is_empty());

    // [docs:round_on]
    docs_snippets::region("round_on"); // docs:hide
    fn round_on(target: &Target, fixture: &Fixture, schedule: Schedule) -> ExampleResult<f64> {
        let round = qec_round(target, fixture)?;
        let options = CompileOptions {
            schedule,
            ..Default::default()
        };
        let scheduled = compile(&round, &options)?.lower(&[])?;
        Ok(scheduled.duration()?.as_nanoseconds())
    }

    let setups = [
        (fast, fast_target),
        (slow, slow_target),
        (feedline, feedline_target),
        (modules, modules_target),
        (limited, limited_target),
    ];
    let mut round_times = Vec::new();
    for (setup, target) in &setups {
        let duration = round_on(target, &fixture, setup.schedule()?)?;
        println!("{}: {duration:.0} ns", setup.name);
        round_times.push(duration);
    }
    // [/docs:round_on]

    // [docs:hold]
    docs_snippets::region("hold"); // docs:hide
    use cudaq_pulse_examples::control_systems_compared::hold;

    let d1 = 0;
    let pulse_only = hold(&base, d1, NS.checked_scale(0.0)?)?;
    let scheduled = compile(&pulse_only, &CompileOptions::default())?.lower(&[])?;
    // [/docs:hold]
    assert_eq!(scheduled.duration()?, NS.checked_scale(120.0)?);

    // [docs:idle]
    docs_snippets::region("idle"); // docs:hide
    let error = idle_error(&base, &fixture, &physics, 0.0)?;
    println!("{:.2}%", 100.0 * error); // 0.10%
    // [/docs:idle]
    assert!((error - fixture.bare_idle_error).abs() < 1e-9);

    // [docs:comparison]
    docs_snippets::region("comparison"); // docs:hide
    println!(
        "{:31}  {:>6}  {:>6}  {:>7}  {:>5}",
        "", "reset", "P(0)", "round", "idle"
    );
    for (((setup, _), (reset, ground)), round) in setups.iter().zip(resets).zip(round_times) {
        let error = idle_error(&base, &fixture, &physics, round)?;
        println!(
            "{:31}  {reset:3.0} ns  {ground:.4}  {round:4.0} ns  {:.2}%",
            setup.name,
            100.0 * error,
        );
        for (actual, expected) in [reset, ground, round, error]
            .into_iter()
            .zip(setup.expected)
        {
            assert!((actual - expected).abs() < 1e-9);
        }
    }
    // [/docs:comparison]
    Ok(())
}
