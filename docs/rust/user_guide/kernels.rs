// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// [docs:imports]
use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, NS, Param, Target, Time, compile, kernel, lines,
};
// [/docs:imports]
use cudaq_pulse::{
    Chosen, Cond, Error, EventKind, ExitWhen, Expr, Gate, Line, LoopExit, LoopMode, NumericType,
    Scheduled,
    simulation::{CpuProgramOptions, SimOptions, simulate},
};

fn windows(program: &Scheduled) -> Result<Vec<(i64, i64)>, Error> {
    Ok(program
        .events(10_000)?
        .root_events()
        .iter()
        .filter_map(|event| {
            let EventKind::Timed {
                duration_cycles, ..
            } = event.kind
            else {
                return None;
            };
            Some((event.start_cycles?, duration_cycles?))
        })
        .collect())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    docs_snippets::region("imports"); // docs:hide

    // [docs:rabi]
    docs_snippets::region("rabi"); // docs:hide
    let options = CompileOptions::default();
    let target = Target::from_json(include_bytes!("../targets/transmon_surface17.json"))?;
    #[kernel]
    fn rabi_oscillation(carrier: i64) -> BuildResult<()> {
        let qudit = qudit(carrier)?;
        let mut line = drive_line(&qudit)?;
        drive(
            &mut line,
            gaussian(NS.checked_scale(32.0)?, 0.5, NS.checked_scale(8.0)?)?,
        )
    }

    let oscillation = rabi_oscillation(&target, 0)?;
    let program = compile(&oscillation, &options)?.lower(&[])?;
    assert_eq!(program.duration_cycles()?, 64);
    // [/docs:rabi]

    // [docs:define]
    docs_snippets::region("define"); // docs:hide
    #[kernel]
    fn my_kernel(carrier: i64, duration: Time, sigma: Time) -> BuildResult<()> {
        let qudit = qudit(carrier)?;
        let mut line = drive_line(&qudit)?;
        drive(&mut line, gaussian(duration, 0.3, sigma)?)
    }

    let rotation = my_kernel(&target, 0, NS.checked_scale(20.0)?, NS.checked_scale(5.0)?)?;
    let program = compile(&rotation, &options)?.lower(&[])?;
    assert_eq!(program.duration_cycles()?, 40);
    // [/docs:define]

    // [docs:two]
    docs_snippets::region("two"); // docs:hide
    #[kernel]
    fn two() {
        let amplitude = Param::<f64>::new(0, "amplitude");
        let pulse = square(40, &amplitude)?;
        for id in 0..2 {
            let qudit = runtime_qudit(id)?;
            let mut line = drive_line(&qudit)?;
            drive(&mut line, pulse)?;
        }
    }
    let two = two(&target)?;
    let program = compile(&two, &options)?.lower_placed(&[Argument::Float(0.3)], &[0, 1])?;
    assert_eq!(windows(&program)?, [(0, 40), (0, 40)]);
    // [/docs:two]

    // [docs:placement_width]
    docs_snippets::region("placement_width"); // docs:hide
    #[kernel]
    fn x_all() {
        let amplitude = Param::<f64>::new(0, "amplitude");
        let pulse = gaussian(NS.checked_scale(20.0)?, &amplitude, NS.checked_scale(5.0)?)?;
        for slot in 0..2 {
            let qudit = runtime_qudit(slot)?;
            let mut control = drive_line(&qudit)?;
            drive(&mut control, pulse)?;
        }
    }
    let x_all = x_all(&target)?;
    let flipped = compile(&x_all, &options)?.lower_placed(&[Argument::Float(0.3)], &[0, 2])?;
    assert_eq!(windows(&flipped)?, [(0, 40), (0, 40)]);

    #[kernel]
    fn x_then_measure_first() {
        let pulse = gaussian(NS.checked_scale(20.0)?, 0.5, NS.checked_scale(5.0)?)?;
        let first = runtime_qudit(0)?;
        let mut acquisition = readout_line(&first)?;
        let mut drives = Vec::new();
        for slot in 0..4 {
            let qudit = runtime_qudit(slot)?;
            let mut control = drive_line(&qudit)?;
            drive(&mut control, pulse)?;
            drives.push(control);
        }
        let mut lines: Vec<Line<'_>> = drives.iter_mut().map(Into::into).collect();
        lines.push((&mut acquisition).into());
        sync(&mut lines)?;
        readout(&mut acquisition, square(NS.checked_scale(500.0)?, 0.05)?)?;
    }
    let x_then_measure_first = x_then_measure_first(&target)?;
    let measured = compile(&x_then_measure_first, &options)?.lower_placed(&[], &[0, 1, 2, 3])?;
    assert_eq!(windows(&measured)?.last(), Some(&(40, 1000)));
    // [/docs:placement_width]

    // [docs:target]
    docs_snippets::region("target"); // docs:hide
    use cudaq_pulse::system::{QuantumSystem, QuditHandle, Register};

    let system = QuantumSystem::from_spec("transmon_surface17")?;
    let first = system.qudit_handle(0)?;

    #[kernel]
    fn rabi(first: QuditHandle<'_>) {
        let qudit = bound_qudit(first)?;
        let mut control = drive_line(&qudit)?;
        drive(&mut control, square(NS.checked_scale(40.0)?, 0.3)?)?;
    }

    let register = Register::from_qudits([first])?;
    let program = register
        .compile(|target| rabi(target, first), &options)?
        .lower(&[])?;
    assert_eq!(program.duration_cycles()?, 80);
    // [/docs:target]

    // [docs:lookup]
    docs_snippets::region("lookup"); // docs:hide
    let buffers = [(0, 1), (2, 3)];
    let source = 2;
    let buffer = buffers
        .iter()
        .find_map(|&(from, to)| (from == source).then_some(to))
        .unwrap();
    #[kernel]
    fn pump(buffer: i64) {
        let qudit = qudit(buffer)?;
        let mut control = drive_line(&qudit)?;
        drive(&mut control, square(NS.checked_scale(20.0)?, 0.2)?)?;
    }
    let pump = pump(&target, buffer)?;
    let program = compile(&pump, &options)?.lower(&[])?;
    assert!(matches!(
        program.events(10)?.root_events()[0].kind,
        EventKind::Timed { qudit: Some(3), .. }
    ));
    // [/docs:lookup]

    // [docs:clock]
    docs_snippets::region("clock"); // docs:hide
    let slow = Target::from_json(include_bytes!("../targets/transmon_surface17_clock_1.json"))?;
    #[kernel]
    fn x_then_wait() {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let pulse = gaussian(NS.checked_scale(20.0)?, 0.2, NS.checked_scale(5.0)?)?;
        drive(&mut control, pulse)?;
        wait(&mut control, NS.checked_scale(100.0)?)?;
        drive(&mut control, pulse)?;
    }
    for (target, width, gap) in [(&target, 40, 200), (&slow, 20, 100)] {
        let sequence = x_then_wait(target)?;
        let lowered = compile(&sequence, &options)?.lower(&[])?;
        assert_eq!(
            windows(&lowered)?,
            [(0, width), (width, gap), (width + gap, width)]
        );
    }
    // [/docs:clock]

    // [docs:echo_loop]
    docs_snippets::region("echo_loop"); // docs:hide
    #[kernel]
    fn echo_sequence() {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let pulse = gaussian(NS.checked_scale(20.0)?, 0.3, NS.checked_scale(5.0)?)?;
        repeat(0..5, LoopMode::Recorded, {
            drive(&mut control, pulse)?;
            wait(&mut control, NS.checked_scale(100.0)?)?;
        })?;
    }
    let sequence = echo_sequence(&target)?;
    let program = compile(&sequence, &options)?.lower(&[])?;
    assert_eq!(program.timing()?.loops[0].trips, Some(5));
    // [/docs:echo_loop]

    // [docs:loop_exit]
    docs_snippets::region("loop_exit"); // docs:hide
    #[kernel]
    fn reset_until_zero() {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let flip = drive_calibration(&control, Gate::X, [0, 1])?;
        let measure = readout_calibration(&acquisition, [0, 1])?;
        repeat(0..6, LoopMode::Recorded, {
            let level = readout_calibrated(&mut acquisition, measure)?;
            sync(&mut control, &mut acquisition)?;
            leave_if(level, ExitWhen::False, LoopExit::RunOut)?;
            drive_calibrated(&mut control, flip)?;
            sync(&mut control, &mut acquisition)?;
        })?;
    }
    let reset = reset_until_zero(&target)?;
    let reset_program = compile(&reset, &options)?.lower(&[])?;
    assert_eq!(reset_program.timing()?.loops[0].trips, Some(6));
    // [/docs:loop_exit]

    // [docs:loop_records]
    docs_snippets::region("loop_records"); // docs:hide
    #[kernel]
    fn until_zero() {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let half = drive_calibration(&control, Gate::X90, [0, 1])?;
        let measure = readout_calibration(&acquisition, [0, 1])?;
        repeat(0..6, LoopMode::Recorded, {
            drive_calibrated(&mut control, half)?;
            sync(&mut control, &mut acquisition)?;
            let level = readout_calibrated(&mut acquisition, measure)?;
            sync(&mut control, &mut acquisition)?;
            leave_if(level, ExitWhen::False, LoopExit::RunOut)?;
        })?;
    }
    let until_zero = until_zero(&target)?;
    let program = compile(&until_zero, &options)?.lower(&[])?;
    let result = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[2],
                anharmonicity_hz: &[-184.0e6],
                t1_ns: &[29_100.0],
                t2_ns: &[35_000.0],
                thermal_populations: &[0.021],
                ..CpuProgramOptions::default()
            },
            shots_count: Some(2000),
            seed: Some(7),
            ..SimOptions::default()
        },
    )?;
    let records = result.records.unwrap();
    assert!(records.iter().all(|row| row.len() == 6));
    for row in &records[..3] {
        println!("{row:?}");
    }
    // [/docs:loop_records]

    // [docs:mask_records]
    docs_snippets::region("mask_records"); // docs:hide
    for column in 0..6 {
        let measured: Vec<_> = records
            .iter()
            .map(|row| row[column])
            .filter(|&level| level >= 0)
            .collect();
        let using_padding =
            records.iter().map(|row| row[column]).sum::<i64>() as f64 / records.len() as f64;
        let mean = measured.iter().sum::<i64>() as f64 / measured.len() as f64;
        println!("{} {using_padding:.3} {mean:.3}", measured.len());
    }
    for row in &records[..3] {
        let outcomes: Vec<_> = row.iter().copied().filter(|&level| level >= 0).collect();
        println!("{outcomes:?}");
    }
    // [/docs:mask_records]

    // [docs:host_math]
    docs_snippets::region("host_math"); // docs:hide
    #[kernel]
    fn train() {
        let levels = [("low", 0.1), ("high", 0.3)];
        let amplitude = |name, scale| {
            let level = levels
                .iter()
                .find_map(|&(label, level)| (label == name).then_some(level))
                .unwrap();
            level * scale * 0.0_f64.cos()
        };
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let pulse = square(40, amplitude("low", 1.0))?;
        repeat(0..1000, LoopMode::Recorded, {
            drive(&mut control, pulse)?;
        })?;
    }
    let train = train(&target)?;
    assert_eq!(
        compile(&train, &options)?.lower(&[])?.timing()?.loops[0].trips,
        Some(1000)
    );
    // [/docs:host_math]

    // [docs:lines]
    docs_snippets::region("lines"); // docs:hide
    #[kernel]
    fn sweep() {
        let a = qudit(0)?;
        let b = qudit(1)?;
        let mut lines = [drive_line(&a)?, drive_line(&b)?];
        for amplitude in [0.1, 0.2, 0.3] {
            let pulse = square(40, amplitude)?;
            for line in &mut lines {
                drive(line, pulse)?;
            }
        }
    }
    let sweep = sweep(&target)?;
    assert_eq!(windows(&compile(&sweep, &options)?.lower(&[])?)?.len(), 6);
    // [/docs:lines]

    // [docs:host_branch]
    docs_snippets::region("host_branch"); // docs:hide
    #[kernel]
    fn conditional_pulse(use_drag: bool) {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let waveform = if use_drag {
            drag(40, 0.3, 10, 0.5)?
        } else {
            gaussian(40, 0.3, 10)?
        };
        drive(&mut control, waveform)?;
    }
    let conditional = conditional_pulse(&target, true)?;
    assert_eq!(
        compile(&conditional, &options)?
            .lower(&[])?
            .duration_cycles()?,
        40
    );
    // [/docs:host_branch]

    // [docs:runtime_branch]
    docs_snippets::region("runtime_branch"); // docs:hide
    #[kernel]
    fn active_reset(carrier: i64) -> BuildResult<()> {
        let qudit = qudit(carrier)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let excited = readout(&mut acquisition, square(1000, 0.05)?)?;
        sync(&mut lines![&mut control, &mut acquisition])?;
        if excited {
            drive(&mut control, drag(40, 0.5, 10, 0.5)?)?;
        }
        Ok(())
    }

    let reset = active_reset(&target, 0)?;
    assert_eq!(
        windows(&compile(&reset, &options)?.lower(&[])?)?,
        [(0, 1000), (1000, 40)]
    );
    // [/docs:runtime_branch]

    // [docs:select_amplitude]
    docs_snippets::region("select_amplitude"); // docs:hide
    #[kernel]
    fn flip_on_one() {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let outcome = readout(&mut acquisition, square(1000, 0.05)?)?;
        sync(&mut control, &mut acquisition)?;
        let amplitude = Expr::select(outcome, 0.5, 0.0);
        drive(&mut control, square(40, amplitude)?)?;
    }
    let flip_on_one = flip_on_one(&target)?;
    assert_eq!(
        compile(&flip_on_one, &options)?
            .lower(&[])?
            .duration_cycles()?,
        1040
    );
    // [/docs:select_amplitude]

    // [docs:both_conditions]
    docs_snippets::region("both_conditions"); // docs:hide
    #[kernel]
    fn both_conditions() {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let probe = square(1000, 0.05)?;
        let s0 = readout(&mut acquisition, probe)?;
        let s1 = readout(&mut acquisition, probe)?;
        sync(&mut control, &mut acquisition)?;
        let x = square(40, 0.5)?;
        let flip = Cond::all([Cond::from(s0), !Cond::from(s1)]);
        if flip {
            drive(&mut control, x)?;
        }
    }
    let conditional = both_conditions(&target)?;
    let program = compile(&conditional, &options)?.lower(&[])?;
    assert_eq!(program.duration_cycles()?, 2040);
    // [/docs:both_conditions]

    // [docs:composed_conditions]
    docs_snippets::region("composed_conditions"); // docs:hide
    #[kernel]
    fn composed_conditions() {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let probe = square(1000, 0.05)?;
        let s0 = readout(&mut acquisition, probe)?;
        let s1 = readout(&mut acquisition, probe)?;
        sync(&mut control, &mut acquisition)?;
        let x = square(40, 0.5)?;
        let any_set = Cond::any([s0, s1]);
        let both_set = Cond::all([s0, s1]);
        let exactly_one = any_set ^ both_set;
        if exactly_one {
            drive(&mut control, x)?;
        }
    }
    let conditional = composed_conditions(&target)?;
    let program = compile(&conditional, &options)?.lower(&[])?;
    assert_eq!(program.duration_cycles()?, 2040);
    // [/docs:composed_conditions]

    // [docs:exhaustive_conditions]
    docs_snippets::region("exhaustive_conditions"); // docs:hide
    #[kernel]
    fn exhaustive_conditions() {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let probe = square(1000, 0.05)?;
        let s0 = readout(&mut acquisition, probe)?;
        let s1 = readout(&mut acquisition, probe)?;
        sync(&mut control, &mut acquisition)?;
        let x = square(40, 0.5)?;
        let y = square_complex(40, 0.0, 0.5)?;
        if s0 {
            if s1 {
                drive(&mut control, x)?;
            } else if s1 {
                // No outcome reaches this arm.
                drive(&mut control, square(4000, 0.5)?)?;
            } else {
                drive(&mut control, y)?;
            }
        }
    }
    let conditional = exhaustive_conditions(&target)?;
    assert_eq!(
        compile(&conditional, &options)?
            .lower(&[])?
            .duration_cycles()?,
        2040
    );
    // [/docs:exhaustive_conditions]

    // [docs:measurement_math]
    docs_snippets::region("measurement_math"); // docs:hide
    #[kernel]
    fn measurement_math() {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let probe = square(1000, 0.05)?;
        let s0 = readout(&mut acquisition, probe)?;
        let s1 = readout(&mut acquisition, probe)?;
        sync(&mut control, &mut acquisition)?;
        let lo = Chosen::select(s0, Chosen::value(1), Chosen::value(0))?;
        let hi = Chosen::select(s1, Chosen::value(2), Chosen::value(0))?;
        let condition = (lo + hi)?.eq(2);
        let pulse = square(40, 0.5)?;
        if condition {
            drive(&mut control, pulse)?;
        }
    }
    let conditional = measurement_math(&target)?;
    assert_eq!(
        compile(&conditional, &options)?
            .lower(&[])?
            .duration_cycles()?,
        2040
    );
    // [/docs:measurement_math]

    // [docs:parametric_wait]
    docs_snippets::region("parametric_wait"); // docs:hide
    #[kernel]
    fn echo(clock_ghz: f64) {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let tau = Param::<f64>::new(0, "tau");
        let half_gap = tau.expr() * (clock_ghz / 2.0);
        let half_flip = drag(40, 0.25, 10, 0.5)?;
        let flip = drag(40, 0.5, 10, 0.5)?;
        drive(&mut control, half_flip)?;
        variable_wait(&mut control, half_gap.clone(), 0, None)?;
        drive(&mut control, flip)?;
        variable_wait(&mut control, half_gap, 0, None)?;
        drive(&mut control, half_flip)?;
        sync(&mut control, &mut acquisition)?;
        readout(&mut acquisition, square(1000, 0.05)?)?;
    }
    let echo = echo(&target, target.clock_ghz())?;
    let compiled = compile(&echo, &options)?;
    for step in 0..1000 {
        let tau_ns = f64::from(step) * 10_000.0 / 999.0;
        let program = compiled.lower(&[Argument::Float(tau_ns)])?;
        let expected = 1120 + 2 * tau_ns.round() as i64;
        assert_eq!(program.duration_cycles()?, expected);
    }
    // [/docs:parametric_wait]

    // [docs:parametric_pulse]
    docs_snippets::region("parametric_pulse"); // docs:hide
    #[kernel]
    fn flux_step(clock_ghz: f64) {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut tuning = coupling_line(&[qudit])?;
        let length = Param::<f64>::new(0, "length");
        let amplitude = Param::<f64>::new(1, "amplitude");
        let edge = drag(40, 0.3, 10, 0.0)?;
        let width = (length.expr() * clock_ghz).cast(NumericType::I64);
        let plateau = square(width, &amplitude)?;
        drive(&mut control, edge)?;
        sync(&mut control, &mut tuning)?;
        drive_coupling(&mut tuning, plateau)?;
        sync(&mut control, &mut tuning)?;
        drive(&mut control, edge)?;
    }
    let flux_step = flux_step(&target, target.clock_ghz())?;
    let compiled = compile(&flux_step, &options)?;
    let first = compiled.lower(&[Argument::Float(60.0), Argument::Float(0.1)])?;
    let longer = compiled.lower(&[Argument::Float(68.0), Argument::Float(0.1)])?;
    assert_eq!(windows(&first)?, [(0, 40), (40, 120), (160, 40)]);
    println!("{:?}", windows(&longer)?);
    // [/docs:parametric_pulse]
    Ok(())
}
