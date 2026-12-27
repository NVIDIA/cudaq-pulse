// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compare active reset and a surface-code round across five control systems.

use cudaq_pulse::Schedule;
use cudaq_pulse_examples::{
    ExampleResult,
    control_systems_compared::{
        Fixture, Physics, compile_reset, compile_round, idle_error, reset_ground,
    },
    transmon_target,
};

fn main() -> ExampleResult {
    let base = transmon_target()?;
    let document = serde_json::from_str(&base.canonical_json())?;
    let fixture = Fixture::load()?;
    let physics = Physics::new(&fixture);
    println!(
        "{:31}  {:>6}  {:>6}  {:>7}  {:>5}",
        "", "reset", "P(0)", "round", "idle"
    );
    for setup in &fixture.setups {
        let target = setup.target(&document)?;
        let schedule = setup.schedule()?;
        let reset = compile_reset(&target, fixture.z4, schedule)?;
        let cycle = compile_round(&target, &fixture, schedule)?;
        let reset_ns = reset.duration_cycles()? as f64 / target.clock_ghz();
        let round_ns = cycle.duration_cycles()? as f64 / target.clock_ghz();
        let ground = reset_ground(&reset, &fixture, &physics)?;
        let idle = idle_error(&base, &fixture, &physics, round_ns)?;
        println!(
            "{:31}  {reset_ns:3.0} ns  {ground:.4}  {round_ns:4.0} ns  {:.2}%",
            setup.name,
            100.0 * idle
        );
        for (actual, expected) in [reset_ns, ground, round_ns, idle]
            .into_iter()
            .zip(setup.expected)
        {
            assert!(
                (actual - expected).abs() < 1e-9,
                "{}: {actual:.12} vs {expected:.12}",
                setup.name
            );
        }
    }
    let bare_idle = idle_error(&base, &fixture, &physics, 0.0)?;
    assert!((bare_idle - fixture.bare_idle_error).abs() < 1e-9);
    println!(
        "the three pulses of the hold alone, with no wait: {:.2}%",
        bare_idle * 100.0
    );

    let unclocked = fixture.unclocked_target(&document)?;
    let error = compile_reset(&unclocked, fixture.z4, Schedule::Alap).unwrap_err();
    assert!(error.to_string().contains("reference_clock_ghz"), "{error}");
    println!("without a reference clock, the drive and readout modules are refused: {error}");
    Ok(())
}
