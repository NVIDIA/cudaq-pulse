// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::FRAC_PI_2;

use cudaq_pulse::{
    BuildResult, CompileError, CompileOptions, Error, ExitWhen, Kernel, LoopExit, NS, Scheduled,
    Target, Time, US, compile,
};

struct Round<'a> {
    target: &'a Target,
    qudit: i64,
    turn_ns: f64,
    probe_ns: f64,
    probe_amplitude: f64,
    drive_scale: f64,
}

// [docs:rounds]
fn rounds<'a>(chip: &Round<'a>, period: Option<Time>, correct: bool) -> BuildResult<Kernel<'a>> {
    let rate = FRAC_PI_2 / chip.turn_ns / chip.drive_scale;
    Kernel::new("rounds", chip.target, |kernel| {
        let qudit = kernel.qudit(chip.qudit)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let turn = kernel.square(NS.checked_scale(chip.turn_ns)?, rate)?;
        let flip = kernel.square(NS.checked_scale(2.0 * chip.turn_ns)?, rate)?;
        let probe = kernel.square(NS.checked_scale(chip.probe_ns)?, chip.probe_amplitude)?;
        kernel.repeat(0, 1000, 1, |kernel| {
            if let Some(period) = period {
                kernel.round_period(period)?;
            }
            kernel.drive(&mut drive, turn)?;
            kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            let outcome = kernel.readout(&mut readout, probe)?;
            if correct {
                kernel.if_(outcome, |kernel, excited| {
                    if excited {
                        kernel.drive(&mut drive, flip)?;
                    }
                    Ok(())
                })?;
            }
            kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])
        })
    })
}
// [/docs:rounds]

fn show_rounds(program: &Scheduled, show_period: bool) -> Result<(), Error> {
    let timing = program.timing()?;
    let round = &timing.loops[0];
    let trips = round
        .trips
        .expect("a concrete counted loop has a trip count");
    if show_period {
        let period = round
            .period_cycles
            .map_or_else(|| "None".to_owned(), |cycles| cycles.to_string());
        println!("{trips} {} {period}", round.held_cycles);
    } else {
        println!("{trips} {}", round.held_cycles);
    }
    let ns = program.duration()?.as_nanoseconds();
    if ns >= 1_000_000.0 {
        println!("{} ms", ns / 1_000_000.0);
    } else {
        println!("{} us", ns / 1000.0);
    }
    Ok(())
}

// [docs:until_one]
fn until_one<'a>(chip: &Round<'a>, mode: LoopExit) -> BuildResult<Kernel<'a>> {
    let rate = FRAC_PI_2 / chip.turn_ns / chip.drive_scale;
    Kernel::new("until_one", chip.target, |kernel| {
        let qudit = kernel.qudit(chip.qudit)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let turn = kernel.square(NS.checked_scale(chip.turn_ns)?, rate)?;
        let probe = kernel.square(NS.checked_scale(chip.probe_ns)?, chip.probe_amplitude)?;
        kernel.repeat(0, 1000, 1, |kernel| {
            kernel.drive(&mut drive, turn)?;
            kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            let outcome = kernel.readout(&mut readout, probe)?;
            kernel.leave_if(outcome, ExitWhen::True, mode)?;
            kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])
        })
    })
}
// [/docs:until_one]

fn native_message(error: &CompileError) -> &str {
    match error {
        CompileError::Native {
            error: Error::Native(error),
            ..
        } => error.message.as_deref().unwrap(),
        _ => panic!("expected a native diagnostic: {error}"),
    }
}

fn show_period_error(kernel: &Kernel<'_>, options: &CompileOptions<'_>) {
    let error = compile(kernel, options).unwrap_err();
    let message = native_message(&error);
    let start = message
        .find("this loop")
        .expect("the diagnostic names the loop");
    let detail = message[start..].lines().next().unwrap();
    println!("{detail}");
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let options = CompileOptions::default();
    // [docs:transmon_target]
    docs_snippets::region("transmon_target"); // docs:hide
    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let transmons = Round {
        target: &target,
        qudit: 14, // Z2
        turn_ns: 20.0,
        probe_ns: 400.0,
        probe_amplitude: 0.05,
        drive_scale: 1.0,
    };
    println!("transmon_surface17 {:.1}", target.clock_ghz());
    // [/docs:transmon_target]

    // [docs:cat_target]
    docs_snippets::region("cat_target"); // docs:hide
    let target = Target::from_json(include_str!("../targets/cat_chain_2.json"))?;
    let cats = Round {
        target: &target,
        qudit: 4, // A01
        turn_ns: 20.0,
        probe_ns: 200.0,
        probe_amplitude: 0.05,
        drive_scale: 0.12566370614359174,
    };
    println!("cat_chain:2 {:.1}", target.clock_ghz());
    // [/docs:cat_target]

    // [docs:atom_target]
    docs_snippets::region("atom_target"); // docs:hide
    let target = Target::from_json(include_str!("../targets/two_atoms.json"))?;
    let atoms = Round {
        target: &target,
        qudit: 0,
        turn_ns: 125.0,
        probe_ns: 10_000.0,
        probe_amplitude: 0.1,
        drive_scale: 0.012566370614359173,
    };
    println!("atom_array:2 {:.1}", target.clock_ghz());
    // [/docs:atom_target]

    docs_snippets::region("rounds"); // docs:hide

    // [docs:transmon_free]
    docs_snippets::region("transmon_free"); // docs:hide
    let kernel = rounds(&transmons, None, true)?;
    let program = compile(&kernel, &options)?.lower(&[])?;
    show_rounds(&program, true)?;
    // [/docs:transmon_free]

    // [docs:cat_free]
    docs_snippets::region("cat_free"); // docs:hide
    let kernel = rounds(&cats, None, true)?;
    let program = compile(&kernel, &options)?.lower(&[])?;
    show_rounds(&program, true)?;
    // [/docs:cat_free]

    // [docs:atom_free]
    docs_snippets::region("atom_free"); // docs:hide
    let kernel = rounds(&atoms, None, true)?;
    let program = compile(&kernel, &options)?.lower(&[])?;
    show_rounds(&program, true)?;
    // [/docs:atom_free]

    // [docs:held]
    docs_snippets::region("held"); // docs:hide
    let transmon_period = US;
    let cat_period = US;
    let atom_period = US.checked_scale(20.0)?;
    // [/docs:held]

    // [docs:transmon_held]
    docs_snippets::region("transmon_held"); // docs:hide
    let kernel = rounds(&transmons, Some(transmon_period), true)?;
    let program = compile(&kernel, &options)?.lower(&[])?;
    show_rounds(&program, true)?;
    // [/docs:transmon_held]

    // [docs:cat_held]
    docs_snippets::region("cat_held"); // docs:hide
    let kernel = rounds(&cats, Some(cat_period), true)?;
    let program = compile(&kernel, &options)?.lower(&[])?;
    show_rounds(&program, true)?;
    // [/docs:cat_held]

    // [docs:atom_held]
    docs_snippets::region("atom_held"); // docs:hide
    let kernel = rounds(&atoms, Some(atom_period), true)?;
    let program = compile(&kernel, &options)?.lower(&[])?;
    show_rounds(&program, true)?;
    // [/docs:atom_held]

    // [docs:transmon_short]
    docs_snippets::region("transmon_short"); // docs:hide
    let period = NS.checked_scale(transmons.probe_ns / 2.0)?;
    let kernel = rounds(&transmons, Some(period), false)?;
    show_period_error(&kernel, &options);
    // [/docs:transmon_short]

    // [docs:cat_short]
    docs_snippets::region("cat_short"); // docs:hide
    let period = NS.checked_scale(cats.probe_ns / 2.0)?;
    let kernel = rounds(&cats, Some(period), false)?;
    show_period_error(&kernel, &options);
    // [/docs:cat_short]

    // [docs:atom_short]
    docs_snippets::region("atom_short"); // docs:hide
    let period = NS.checked_scale(atoms.probe_ns / 2.0)?;
    let kernel = rounds(&atoms, Some(period), false)?;
    show_period_error(&kernel, &options);
    // [/docs:atom_short]

    docs_snippets::region("until_one"); // docs:hide

    // [docs:leave_refused]
    docs_snippets::region("leave_refused"); // docs:hide
    let kernel = until_one(&transmons, LoopExit::Leave)?;
    let error = compile(&kernel, &options).unwrap_err();
    let message = native_message(&error);
    let reason = message
        .lines()
        .find_map(|line| line.split_once("a loop that is left"))
        .expect("the diagnostic names the early exit")
        .1;
    println!("a loop that is left{reason}");
    // [/docs:leave_refused]

    // [docs:transmon_run_out]
    docs_snippets::region("transmon_run_out"); // docs:hide
    let kernel = until_one(&transmons, LoopExit::RunOut)?;
    let program = compile(&kernel, &options)?.lower(&[])?;
    show_rounds(&program, false)?;
    // [/docs:transmon_run_out]

    // [docs:cat_run_out]
    docs_snippets::region("cat_run_out"); // docs:hide
    let kernel = until_one(&cats, LoopExit::RunOut)?;
    let program = compile(&kernel, &options)?.lower(&[])?;
    show_rounds(&program, false)?;
    // [/docs:cat_run_out]

    // [docs:atom_run_out]
    docs_snippets::region("atom_run_out"); // docs:hide
    let kernel = until_one(&atoms, LoopExit::RunOut)?;
    let program = compile(&kernel, &options)?.lower(&[])?;
    show_rounds(&program, false)?;
    // [/docs:atom_run_out]
    Ok(())
}
