// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, NS, ShotReset, ShotTimingOptions, Target, US, compile,
    controller::{Shot, ShotOptions},
    kernel,
    system::QuantumSystem,
};
use serde_json::json;

// [docs:follow]
#[kernel]
fn follow(clock: f64) -> BuildResult<()> {
    let mut next_gap = ClassicalFunction::new("next_gap", 212.0);
    next_gap.args = vec![ClassicalType::Bits(1)];
    next_gap.results = vec![ClassicalType::F64];
    let a = qudit(0)?;
    let b = qudit(1)?;
    let mut drive_a = drive_line(&a)?;
    let mut drive_b = drive_line(&b)?;
    let mut readout_b = readout_line(&b)?;
    let probe = square(NS.checked_scale(400.0)?, 0.05)?;
    let outcome = readout(&mut readout_b, probe)?;
    let mut request = submit_classical(&next_gap, &[ClassicalArgument::Measurements(&[outcome])])?;
    let reply = wait_classical(&mut request, None)?;
    let [ClassicalAnswer::Number(gap_ns)] = reply.answers.as_slice() else {
        unreachable!("next_gap returns one number");
    };
    let lower = NS.checked_scale(20.0)?.to_cycles(clock)?;
    let upper = NS.checked_scale(100.0)?.to_cycles(clock)?;
    variable_wait(&mut drive_b, gap_ns.clone() * clock, lower, Some(upper))?;
    drive(&mut drive_b, square(NS.checked_scale(40.0)?, 0.2)?)?;
    sync(&mut drive_a, &mut drive_b)?;
    drive(&mut drive_a, square(NS.checked_scale(20.0)?, 0.2)?)
}
// [/docs:follow]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    docs_snippets::region("follow"); // docs:hide
    let chip = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let kernel = follow(&chip, chip.clock_ghz())?;

    // [docs:timing]
    docs_snippets::region("timing"); // docs:hide
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let timing = scheduled.timing()?;
    println!("exact: {}", timing.exact());
    for point in &timing.breaks {
        println!(
            "{} from {} at cycle {}: {} to {} cycles",
            point.cause,
            point.function,
            point.first_start_cycles.unwrap(),
            point.min_duration_cycles,
            point.max_duration_cycles.unwrap(),
        );
        for &index in &point.held_lines {
            let line = &timing.lines[usize::try_from(index)?];
            println!("held back: q{}.{}", line.qudit.unwrap(), line.role);
        }
    }
    println!(
        "latest end: cycle {}",
        scheduled.latest_end_cycles()?.unwrap()
    );
    for answer in &timing.reserved {
        println!("{}: {} reserved cycles", answer.function, answer.cycles);
    }
    // [/docs:timing]

    // [docs:segments]
    docs_snippets::region("segments"); // docs:hide
    for segment in scheduled.segments()? {
        println!(
            "{} {} {} {} {:?}",
            segment.index,
            segment.opened_by,
            segment.start_cycles,
            segment.min_shift_cycles,
            segment.max_shift_cycles
        );
    }
    // [/docs:segments]

    // [docs:shot_duration]
    docs_snippets::region("shot_duration"); // docs:hide
    #[kernel]
    fn probe() {
        let carrier = qudit(0)?;
        let mut acquisition = readout_line(&carrier)?;
        readout(&mut acquisition, square(NS.checked_scale(400.0)?, 0.05)?)?;
    }

    let shot = Shot::new(ShotOptions {
        overhead: 2_000.0,
        result_transfer: 50.0,
        period: Some(1_000.0),
        ..Default::default()
    })?;
    let mut specification = cudaq_pulse_examples::surface17::physical_system()?.as_dict();
    specification["control_system"] = json!({"controllers": [{
        "feedback_latency_cycles": 200,
        "shot": shot.as_dict(),
    }]});
    let target = QuantumSystem::from_dict(&specification)?.target()?;
    let schedule = compile(&probe(&target)?, &CompileOptions::default())?.lower(&[])?;
    let self_reset = schedule.shot_duration(&ShotTimingOptions::default())?;
    let fixed_reset = schedule.shot_duration(&ShotTimingOptions {
        reset: ShotReset::Wait(US.checked_scale(200.0)?),
        ..Default::default()
    })?;
    let relax = schedule.shot_duration(&ShotTimingOptions {
        reset: ShotReset::Relax { residual: 1e-3 },
        ..Default::default()
    })?;
    // [/docs:shot_duration]
    assert_eq!(self_reset.as_nanoseconds(), 3_000.0);
    assert_eq!(fixed_reset.as_nanoseconds(), 203_000.0);
    assert_eq!(relax.as_nanoseconds(), 203_000.0);
    Ok(())
}
