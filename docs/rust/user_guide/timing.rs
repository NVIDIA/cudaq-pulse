// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, Kernel, NS, Target, compile,
};

// [docs:follow]
fn follow(chip: &Target) -> BuildResult<Kernel<'_>> {
    let mut next_gap = ClassicalFunction::new("next_gap", 212.0);
    next_gap.args = vec![ClassicalType::Bits(1)];
    next_gap.results = vec![ClassicalType::F64];
    Kernel::new("follow", chip, |kernel| {
        let a = kernel.qudit(0)?;
        let b = kernel.qudit(1)?;
        let mut drive_a = kernel.drive_line(&a)?;
        let mut drive_b = kernel.drive_line(&b)?;
        let mut readout_b = kernel.readout_line(&b)?;
        let probe = kernel.square(NS.checked_scale(400.0)?, 0.05)?;
        let outcome = kernel.readout(&mut readout_b, probe)?;
        let mut request =
            kernel.submit_classical(&next_gap, &[ClassicalArgument::Measurements(&[outcome])])?;
        let reply = kernel.wait_classical(&mut request, None)?;
        let [ClassicalAnswer::Number(gap_ns)] = reply.answers.as_slice() else {
            unreachable!("next_gap returns one number");
        };
        let clock = chip.clock_ghz();
        let lower = NS.checked_scale(20.0)?.to_cycles(clock)?;
        let upper = NS.checked_scale(100.0)?.to_cycles(clock)?;
        kernel.variable_wait(&mut drive_b, gap_ns.clone() * clock, lower, Some(upper))?;
        let pulse_b = kernel.square(NS.checked_scale(40.0)?, 0.2)?;
        kernel.drive(&mut drive_b, pulse_b)?;
        kernel.sync(&mut [(&mut drive_a).into(), (&mut drive_b).into()])?;
        let pulse_a = kernel.square(NS.checked_scale(20.0)?, 0.2)?;
        kernel.drive(&mut drive_a, pulse_a)
    })
}
// [/docs:follow]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    docs_snippets::region("follow"); // docs:hide
    let chip = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let kernel = follow(&chip)?;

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
    Ok(())
}
