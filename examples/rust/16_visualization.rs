// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compare terminal timelines and optionally save the ALAP schedule as SVG.

use std::path::PathBuf;

use cudaq_pulse::{
    BuildResult, CompileOptions, Kernel, NS, Schedule, Target, compile,
    viz::{Timeline, TimelineMarkKind},
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};

fn vis_demo(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("vis_demo", target, |builder| {
        let q0 = builder.qudit(0)?;
        let q1 = builder.qudit(1)?;
        let q2 = builder.qudit(2)?;
        let mut d0 = builder.drive_line(&q0)?;
        let mut d1 = builder.drive_line(&q1)?;
        let mut d2 = builder.drive_line(&q2)?;
        let mut r0 = builder.readout_line(&q0)?;
        let sigma = NS.checked_scale(5.0)?;
        let short = builder.drag(
            NS.checked_scale(20.0)?,
            0.25,
            sigma.clone(),
            NS.checked_scale(0.25)?,
        )?;
        builder.drive(&mut d0, short)?;
        builder.drive(&mut d1, short)?;
        builder.drive(&mut d2, short)?;
        builder.sync(&mut [(&mut d0).into(), (&mut d1).into(), (&mut d2).into()])?;
        let long = builder.gaussian_square(
            NS.checked_scale(150.0)?,
            0.05,
            sigma,
            NS.checked_scale(130.0)?,
        )?;
        builder.drive_with_tone(&mut d0, long, d1.tone())?;
        builder.wait(&mut d2, NS.checked_scale(100.0)?)?;
        builder.drive(&mut d1, short)?;
        builder.sync(&mut [
            (&mut d0).into(),
            (&mut d1).into(),
            (&mut d2).into(),
            (&mut r0).into(),
        ])?;
        let probe = builder.square(NS.checked_scale(500.0)?, 0.05)?;
        builder.readout(&mut r0, probe)?;
        Ok(())
    })
}

fn print_ascii(timeline: &Timeline, cycles: i64) {
    const WIDTH: usize = 70;
    let column = |cycle: i64| (cycle as f64 / cycles as f64 * (WIDTH - 1) as f64) as usize;
    for (index, row) in timeline.rows().iter().enumerate() {
        let mut cells = [' '; WIDTH];
        for mark in timeline.marks().iter().filter(|mark| mark.row == index) {
            let start = column(mark.start_cycles);
            let end = column(mark.start_cycles + mark.width_cycles).min(WIDTH - 1);
            let ch = match mark.kind {
                TimelineMarkKind::Drive => 'D',
                TimelineMarkKind::Readout => 'R',
                _ => '.',
            };
            cells[start..=end].fill(ch);
        }
        println!(
            "  {:>10}: |{}|",
            row.label,
            cells.iter().collect::<String>()
        );
    }
    println!(
        "  {:>10}  0{:width$}{cycles} cycles",
        "",
        "",
        width = WIDTH - 8
    );
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let kernel = vis_demo(&target)?;
    let output = std::env::args_os().nth(1).map(PathBuf::from);
    for (label, schedule) in [("ASAP", Schedule::Asap), ("ALAP", Schedule::Alap)] {
        let compiled = compile(
            &kernel,
            &CompileOptions {
                schedule,
                ..Default::default()
            },
        )?;
        let scheduled = compiled.lower(&[])?;
        let timeline = Timeline::from_schedule(&scheduled, 1_000)?;
        let cycles = scheduled.duration_cycles()?;
        assert_eq!(cycles, 1_380);
        let marks = timeline.marks();
        assert_eq!(marks.len(), 7);
        assert_eq!(
            marks
                .iter()
                .filter(|mark| mark.kind == TimelineMarkKind::Wait)
                .count(),
            1
        );
        println!("\n=== {label} schedule ===");
        print_ascii(&timeline, cycles);

        if schedule == Schedule::Alap {
            let title = "ALAP schedule (3 qudits)";
            if let Some(path) = &output {
                timeline.save_schedule(path, title)?;
                println!("  Wrote {}", path.display());
            } else {
                let svg = timeline.to_svg(title);
                assert!(svg.contains("ALAP schedule (3 qudits)"));
                println!("  Rendered {} bytes of SVG", svg.len());
            }
        }
    }
    println!("\n  Legend: D drive, R readout, . wait");
    Ok(())
}
