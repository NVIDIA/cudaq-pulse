// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// [docs:imports]
use cudaq_pulse::{Argument, CompileOptions, Kernel, NS, Param, Target, compile};
// [/docs:imports]
use cudaq_pulse::{
    Comparison, Cond, Error, EventKind, ExitWhen, Expr, Gate, Line, LoopExit, NumericType,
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
    let rabi = Kernel::new("rabi_oscillation", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let waveform = kernel.gaussian(NS.checked_scale(32.0)?, 0.5, NS.checked_scale(8.0)?)?;
        kernel.drive(&mut drive, waveform)
    })?;
    let program = compile(&rabi, &options)?.lower(&[])?;
    assert_eq!(program.duration_cycles()?, 64);
    // [/docs:rabi]

    // [docs:define]
    docs_snippets::region("define"); // docs:hide
    let my_kernel = Kernel::new("my_kernel", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let waveform = kernel.gaussian(NS.checked_scale(20.0)?, 0.3, NS.checked_scale(5.0)?)?;
        kernel.drive(&mut drive, waveform)
    })?;
    let program = compile(&my_kernel, &options)?.lower(&[])?;
    assert_eq!(program.duration_cycles()?, 40);
    // [/docs:define]

    // [docs:two]
    docs_snippets::region("two"); // docs:hide
    let two = Kernel::new("two", &target, |kernel| {
        let amplitude = Param::<f64>::new(0, "amplitude");
        let pulse = kernel.square(40, &amplitude)?;
        for id in 0..2 {
            let qudit = kernel.runtime_qudit(id)?;
            let mut line = kernel.drive_line(&qudit)?;
            kernel.drive(&mut line, pulse)?;
        }
        Ok(())
    })?;
    let program = compile(&two, &options)?.lower_placed(&[Argument::Float(0.3)], &[0, 1])?;
    assert_eq!(windows(&program)?, [(0, 40), (0, 40)]);
    // [/docs:two]

    // [docs:placement_width]
    docs_snippets::region("placement_width"); // docs:hide
    let x_all = Kernel::new("x_all", &target, |kernel| {
        let amplitude = Param::<f64>::new(0, "amplitude");
        let pulse = kernel.gaussian(NS.checked_scale(20.0)?, &amplitude, NS.checked_scale(5.0)?)?;
        for slot in 0..2 {
            let qudit = kernel.runtime_qudit(slot)?;
            let mut drive = kernel.drive_line(&qudit)?;
            kernel.drive(&mut drive, pulse)?;
        }
        Ok(())
    })?;
    let flipped = compile(&x_all, &options)?.lower_placed(&[Argument::Float(0.3)], &[0, 2])?;
    assert_eq!(windows(&flipped)?, [(0, 40), (0, 40)]);

    let x_then_measure_first = Kernel::new("x_then_measure_first", &target, |kernel| {
        let pulse = kernel.gaussian(NS.checked_scale(20.0)?, 0.5, NS.checked_scale(5.0)?)?;
        let first = kernel.runtime_qudit(0)?;
        let mut readout_line = kernel.readout_line(&first)?;
        let mut drives = Vec::new();
        for slot in 0..4 {
            let qudit = kernel.runtime_qudit(slot)?;
            let mut drive = kernel.drive_line(&qudit)?;
            kernel.drive(&mut drive, pulse)?;
            drives.push(drive);
        }
        let mut lines: Vec<Line<'_>> = drives.iter_mut().map(Into::into).collect();
        lines.push((&mut readout_line).into());
        kernel.sync(&mut lines)?;
        let probe = kernel.square(NS.checked_scale(500.0)?, 0.05)?;
        kernel.readout(&mut readout_line, probe)?;
        Ok(())
    })?;
    let measured = compile(&x_then_measure_first, &options)?.lower_placed(&[], &[0, 1, 2, 3])?;
    assert_eq!(windows(&measured)?.last(), Some(&(40, 1000)));
    // [/docs:placement_width]

    // [docs:target]
    docs_snippets::region("target"); // docs:hide
    let rabi = Kernel::new("rabi", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let pulse = kernel.square(NS.checked_scale(40.0)?, 0.3)?;
        kernel.drive(&mut drive, pulse)
    })?;
    let program = compile(&rabi, &options)?.lower(&[])?;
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
    let pump = Kernel::new("pump", &target, |kernel| {
        let qudit = kernel.qudit(buffer)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let pulse = kernel.square(NS.checked_scale(20.0)?, 0.2)?;
        kernel.drive(&mut drive, pulse)
    })?;
    let program = compile(&pump, &options)?.lower(&[])?;
    assert!(matches!(
        program.events(10)?.root_events()[0].kind,
        EventKind::Timed { qudit: Some(3), .. }
    ));
    // [/docs:lookup]

    // [docs:clock]
    docs_snippets::region("clock"); // docs:hide
    let slow = Target::from_json(include_bytes!("../targets/transmon_surface17_clock_1.json"))?;
    for (target, width, gap) in [(&target, 40, 200), (&slow, 20, 100)] {
        let sequence = Kernel::new("x_then_wait", target, |kernel| {
            let qudit = kernel.qudit(0)?;
            let mut drive = kernel.drive_line(&qudit)?;
            let pulse = kernel.gaussian(NS.checked_scale(20.0)?, 0.2, NS.checked_scale(5.0)?)?;
            kernel.drive(&mut drive, pulse)?;
            kernel.wait(&mut drive, NS.checked_scale(100.0)?)?;
            kernel.drive(&mut drive, pulse)
        })?;
        let lowered = compile(&sequence, &options)?.lower(&[])?;
        assert_eq!(
            windows(&lowered)?,
            [(0, width), (width, gap), (width + gap, width)]
        );
    }
    // [/docs:clock]

    // [docs:echo_loop]
    docs_snippets::region("echo_loop"); // docs:hide
    let echo = Kernel::new("echo_sequence", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let pulse = kernel.gaussian(NS.checked_scale(20.0)?, 0.3, NS.checked_scale(5.0)?)?;
        kernel.repeat(0, 5, 1, |kernel| {
            kernel.drive(&mut drive, pulse)?;
            kernel.wait(&mut drive, NS.checked_scale(100.0)?)
        })
    })?;
    let program = compile(&echo, &options)?.lower(&[])?;
    assert_eq!(program.timing()?.loops[0].trips, Some(5));
    // [/docs:echo_loop]

    // [docs:loop_exit]
    docs_snippets::region("loop_exit"); // docs:hide
    let reset = Kernel::new("reset_until_zero", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let flip = drive.calibration(kernel, Gate::X, [0, 1])?;
        let measure = readout.calibration(kernel, [0, 1])?;
        kernel.repeat(0, 6, 1, |kernel| {
            let level = kernel.readout_calibrated(&mut readout, measure)?;
            kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            kernel.leave_if(level, ExitWhen::False, LoopExit::RunOut)?;
            kernel.drive_calibrated(&mut drive, flip)?;
            kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])
        })
    })?;
    let reset_program = compile(&reset, &options)?.lower(&[])?;
    assert_eq!(reset_program.timing()?.loops[0].trips, Some(6));
    // [/docs:loop_exit]

    // [docs:loop_records]
    docs_snippets::region("loop_records"); // docs:hide
    let until_zero = Kernel::new("until_zero", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let half = drive.calibration(kernel, Gate::X90, [0, 1])?;
        let measure = readout.calibration(kernel, [0, 1])?;
        kernel.repeat(0, 6, 1, |kernel| {
            kernel.drive_calibrated(&mut drive, half)?;
            kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            let level = kernel.readout_calibrated(&mut readout, measure)?;
            kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            kernel.leave_if(level, ExitWhen::False, LoopExit::RunOut)
        })
    })?;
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
    let levels = [("low", 0.1), ("high", 0.3)];
    let amplitude = |name, scale| {
        let level = levels
            .iter()
            .find_map(|&(label, level)| (label == name).then_some(level))
            .unwrap();
        level * scale * 0.0_f64.cos()
    };
    let train = Kernel::new("train", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let pulse = kernel.square(40, amplitude("low", 1.0))?;
        kernel.repeat(0, 1000, 1, |kernel| kernel.drive(&mut drive, pulse))
    })?;
    assert_eq!(
        compile(&train, &options)?.lower(&[])?.timing()?.loops[0].trips,
        Some(1000)
    );
    // [/docs:host_math]

    // [docs:lines]
    docs_snippets::region("lines"); // docs:hide
    let sweep = Kernel::new("sweep", &target, |kernel| {
        let a = kernel.qudit(0)?;
        let b = kernel.qudit(1)?;
        let mut lines = [kernel.drive_line(&a)?, kernel.drive_line(&b)?];
        for amplitude in [0.1, 0.2, 0.3] {
            let pulse = kernel.square(40, amplitude)?;
            for line in &mut lines {
                kernel.drive(line, pulse)?;
            }
        }
        Ok(())
    })?;
    assert_eq!(windows(&compile(&sweep, &options)?.lower(&[])?)?.len(), 6);
    // [/docs:lines]

    // [docs:host_branch]
    docs_snippets::region("host_branch"); // docs:hide
    let use_drag = true;
    let conditional = Kernel::new("conditional_pulse", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let waveform = if use_drag {
            kernel.drag(40, 0.3, 10, 0.5)?
        } else {
            kernel.gaussian(40, 0.3, 10)?
        };
        kernel.drive(&mut drive, waveform)
    })?;
    assert_eq!(
        compile(&conditional, &options)?
            .lower(&[])?
            .duration_cycles()?,
        40
    );
    // [/docs:host_branch]

    // [docs:runtime_branch]
    docs_snippets::region("runtime_branch"); // docs:hide
    let reset = Kernel::new("active_reset", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let probe = kernel.square(1000, 0.05)?;
        let outcome = kernel.readout(&mut readout, probe)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        kernel.if_(outcome, |kernel, excited| {
            if excited {
                let pulse = kernel.drag(40, 0.5, 10, 0.5)?;
                kernel.drive(&mut drive, pulse)?;
            }
            Ok(())
        })
    })?;
    assert_eq!(
        windows(&compile(&reset, &options)?.lower(&[])?)?,
        [(0, 1000), (1000, 40)]
    );
    // [/docs:runtime_branch]

    // [docs:select_amplitude]
    docs_snippets::region("select_amplitude"); // docs:hide
    let flip_on_one = Kernel::new("flip_on_one", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let probe = kernel.square(1000, 0.05)?;
        let outcome = kernel.readout(&mut readout, probe)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let amplitude = Expr::select(outcome, 0.5, 0.0);
        let pulse = kernel.square(40, amplitude)?;
        kernel.drive(&mut drive, pulse)
    })?;
    assert_eq!(
        compile(&flip_on_one, &options)?
            .lower(&[])?
            .duration_cycles()?,
        1040
    );
    // [/docs:select_amplitude]

    // [docs:both_conditions]
    docs_snippets::region("both_conditions"); // docs:hide
    let conditional = Kernel::new("both_conditions", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let probe = kernel.square(1000, 0.05)?;
        let s0 = kernel.readout(&mut readout, probe)?;
        let s1 = kernel.readout(&mut readout, probe)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let x = kernel.square(40, 0.5)?;
        let flip = Cond::all([Cond::from(s0), !Cond::from(s1)]);
        kernel.if_cond(&flip, |kernel, reached| {
            if reached {
                kernel.drive(&mut drive, x)?;
            }
            Ok(())
        })
    })?;
    let program = compile(&conditional, &options)?.lower(&[])?;
    assert_eq!(program.duration_cycles()?, 2040);
    // [/docs:both_conditions]

    // [docs:composed_conditions]
    docs_snippets::region("composed_conditions"); // docs:hide
    let conditional = Kernel::new("composed_conditions", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let probe = kernel.square(1000, 0.05)?;
        let s0 = kernel.readout(&mut readout, probe)?;
        let s1 = kernel.readout(&mut readout, probe)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let x = kernel.square(40, 0.5)?;
        let any_set = Cond::any([s0, s1]);
        let both_set = Cond::all([s0, s1]);
        let exactly_one = any_set ^ both_set;
        kernel.if_cond(&exactly_one, |kernel, reached| {
            if reached {
                kernel.drive(&mut drive, x)?;
            }
            Ok(())
        })
    })?;
    let program = compile(&conditional, &options)?.lower(&[])?;
    assert_eq!(program.duration_cycles()?, 2040);
    // [/docs:composed_conditions]

    // [docs:exhaustive_conditions]
    docs_snippets::region("exhaustive_conditions"); // docs:hide
    let conditional = Kernel::new("exhaustive_conditions", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let probe = kernel.square(1000, 0.05)?;
        let s0 = kernel.readout(&mut readout, probe)?;
        let s1 = kernel.readout(&mut readout, probe)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let x = kernel.square(40, 0.5)?;
        let y = kernel.square_complex(40, 0.0, 0.5)?;
        kernel.if_(s0, |kernel, first| {
            if first {
                kernel.if_(s1, |kernel, second| {
                    if second {
                        kernel.drive(&mut drive, x)
                    } else {
                        kernel.if_(s1, |kernel, second_again| {
                            if second_again {
                                // No outcome reaches this arm.
                                let z = kernel.square(4000, 0.5)?;
                                kernel.drive(&mut drive, z)
                            } else {
                                kernel.drive(&mut drive, y)
                            }
                        })
                    }
                })?;
            }
            Ok(())
        })
    })?;
    assert_eq!(
        compile(&conditional, &options)?
            .lower(&[])?
            .duration_cycles()?,
        2040
    );
    // [/docs:exhaustive_conditions]

    // [docs:measurement_math]
    docs_snippets::region("measurement_math"); // docs:hide
    let conditional = Kernel::new("measurement_math", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let probe = kernel.square(1000, 0.05)?;
        let s0 = kernel.readout(&mut readout, probe)?;
        let s1 = kernel.readout(&mut readout, probe)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let lo = Expr::select(s0, 1_i64, 0_i64);
        let hi = Expr::select(s1, 2_i64, 0_i64);
        let condition =
            kernel.compare_classical(Comparison::Equal, lo + hi, 2, NumericType::I64)?;
        let pulse = kernel.square(40, 0.5)?;
        kernel.if_(condition, |kernel, play| {
            if play {
                kernel.drive(&mut drive, pulse)?;
            }
            Ok(())
        })
    })?;
    assert_eq!(
        compile(&conditional, &options)?
            .lower(&[])?
            .duration_cycles()?,
        2040
    );
    // [/docs:measurement_math]

    // [docs:parametric_wait]
    docs_snippets::region("parametric_wait"); // docs:hide
    let echo = Kernel::new("echo", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let tau = Param::<f64>::new(0, "tau");
        let half_gap = tau.expr() * (target.clock_ghz() / 2.0);
        let half_flip = kernel.drag(40, 0.25, 10, 0.5)?;
        let flip = kernel.drag(40, 0.5, 10, 0.5)?;
        kernel.drive(&mut drive, half_flip)?;
        kernel.variable_wait(&mut drive, half_gap.clone(), 0, None)?;
        kernel.drive(&mut drive, flip)?;
        kernel.variable_wait(&mut drive, half_gap, 0, None)?;
        kernel.drive(&mut drive, half_flip)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let probe = kernel.square(1000, 0.05)?;
        kernel.readout(&mut readout, probe)?;
        Ok(())
    })?;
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
    let flux_step = Kernel::new("flux_step", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut tuning = kernel.coupling_line(&[qudit])?;
        let length = Param::<f64>::new(0, "length");
        let amplitude = Param::<f64>::new(1, "amplitude");
        let edge = kernel.drag(40, 0.3, 10, 0.0)?;
        let width = (length.expr() * target.clock_ghz()).cast(NumericType::I64);
        let plateau = kernel.square(width, &amplitude)?;
        kernel.drive(&mut drive, edge)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut tuning).into()])?;
        kernel.drive_coupling(&mut tuning, plateau)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut tuning).into()])?;
        kernel.drive(&mut drive, edge)
    })?;
    let compiled = compile(&flux_step, &options)?;
    let first = compiled.lower(&[Argument::Float(60.0), Argument::Float(0.1)])?;
    let longer = compiled.lower(&[Argument::Float(68.0), Argument::Float(0.1)])?;
    assert_eq!(windows(&first)?, [(0, 40), (40, 120), (160, 40)]);
    println!("{:?}", windows(&longer)?);
    // [/docs:parametric_pulse]
    Ok(())
}
