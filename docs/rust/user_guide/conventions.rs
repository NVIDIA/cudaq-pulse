// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use cudaq_pulse::{
    BuildInputs, CompileOptions, Error, EventKind, Kernel, KernelBuilder, Module, NS, Schedule,
    ScheduleOptions, Target, compile,
    export::{ControllerProgram, EventKind as ExportEvent, ExportOptions},
    simulation::CpuProgramOptions,
};

// [docs:setup]
fn schedule(kernel: &KernelBuilder<'_>) -> Result<Module, Box<dyn std::error::Error>> {
    let inputs = BuildInputs::new(kernel.clock_ghz(), kernel.qudit_count(), &[5.0e9]);
    let module = Module::from_packed(kernel.words()?, &inputs)?;
    module.schedule(&ScheduleOptions::default())?;
    Ok(module)
}

fn bloch(module: &Module) -> Result<[f64; 3], Error> {
    let state = module.propagate_cpu(&CpuProgramOptions {
        modes: &[0],
        level_counts: &[2],
        drive_scale_rad_per_ns: &[1.0],
        steps: 25_400,
        ..CpuProgramOptions::default()
    })?;
    let rho = state.density();
    let xyz = [
        2.0 * rho[1].real,
        -2.0 * rho[1].imaginary,
        rho[0].real - rho[3].real,
    ];
    Ok(xyz.map(|value| (1000.0 * value).round() / 1000.0 + 0.0))
}
// [/docs:setup]

fn drive_windows(module: &Module) -> Result<Vec<(i64, i64)>, Error> {
    let events = module.events(10_000)?;
    Ok(events
        .root_events()
        .iter()
        .filter_map(|event| match (&event.kind, event.start_cycles) {
            (
                EventKind::Timed {
                    kind,
                    duration_cycles: Some(duration),
                    ..
                },
                Some(start),
            ) if kind == "drive" => Some((start, *duration)),
            _ => None,
        })
        .collect())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    docs_snippets::region("setup");
    // [docs:units]
    docs_snippets::region("units"); // docs:hide
    let mut kernel = KernelBuilder::new(2.0)?;
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;

    let cycles = kernel.square(20, 0.1)?;
    kernel.drive(&mut line, cycles)?;
    let nanoseconds = kernel.square(NS.checked_scale(20.0)?, 0.1)?;
    kernel.drive(&mut line, nanoseconds)?;

    let module = schedule(&kernel)?;
    println!("{:.1}", kernel.clock_ghz());
    for (_, duration) in drive_windows(&module)? {
        println!("{duration}");
    }
    // [/docs:units]

    // [docs:unit_warnings]
    docs_snippets::region("unit_warnings"); // docs:hide
    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let bare = Kernel::new("bare", &target, |builder| {
        builder.enable_unit_warnings();
        let qudit = builder.qudit(0)?;
        let mut line = builder.drive_line(&qudit)?;
        let waveform = builder.square(20, 0.1)?;
        builder.drive(&mut line, waveform)
    })?;
    let compiled = compile(&bare, &CompileOptions::default())?;
    let [warning] = compiled.unit_warnings() else {
        return Err("expected one unit warning".into());
    };
    println!("UnitWarning: {warning}");
    // [/docs:unit_warnings]

    // [docs:frequencies]
    docs_snippets::region("frequencies"); // docs:hide
    let mut kernel = KernelBuilder::new(2.0)?;
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let tone = line.tone();
    let wave = kernel.square(8, 0.1)?;
    kernel.set_frequency(tone, 5.1e9)?;
    kernel.drive(&mut line, wave)?;
    kernel.shift_frequency(tone, 2e6)?;
    kernel.drive(&mut line, wave)?;
    let detail = schedule(&kernel)?.detail()?;
    let frequencies: Vec<_> = detail
        .pulses
        .iter()
        .map(|pulse| pulse.frequency_hz.unwrap() / 1e9)
        .collect();
    assert_eq!(frequencies, [5.1, 5.102]);
    println!("{frequencies:?}");
    // [/docs:frequencies]

    // [docs:amplitudes]
    docs_snippets::region("amplitudes"); // docs:hide
    for (amplitude, expected) in [(PI / 20.0, [0.0, 0.0, -1.0]), (PI / 40.0, [0.0, -1.0, 0.0])] {
        let mut kernel = KernelBuilder::new(2.0)?;
        let qudit = kernel.qudit(0)?;
        let mut line = kernel.drive_line(&qudit)?;
        let wave = kernel.square(NS.checked_scale(20.0)?, amplitude)?;
        kernel.drive(&mut line, wave)?;
        let vector = bloch(&schedule(&kernel)?)?;
        assert_eq!(vector, expected);
        println!("{vector:?}");
    }
    // [/docs:amplitudes]

    // [docs:target_clocks]
    docs_snippets::region("target_clocks"); // docs:hide
    let transmon = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let cat = Target::from_json(include_str!("../targets/cat_chain_1.json"))?;
    println!("{:.1}", transmon.clock_ghz());
    println!("{:.1}", cat.clock_ghz());
    // [/docs:target_clocks]

    // [docs:cycle_offsets]
    docs_snippets::region("cycle_offsets"); // docs:hide
    let mut kernel = KernelBuilder::new(2.0)?;
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let waveform = kernel.square(NS.checked_scale(10.0)?, 0.1)?;
    kernel.drive(&mut line, waveform)?;
    kernel.wait(&mut line, NS.checked_scale(5.0)?)?;
    kernel.drive(&mut line, waveform)?;

    let module = schedule(&kernel)?;
    for (start, duration) in drive_windows(&module)? {
        println!("{start} {duration} {}", start + duration);
    }
    // [/docs:cycle_offsets]

    // [docs:drive_axis]
    docs_snippets::region("drive_axis"); // docs:hide
    for (re, im, expected) in [
        (FRAC_PI_4, 0.0, [0.0, -1.0, 0.0]),
        (0.0, FRAC_PI_4, [1.0, 0.0, 0.0]),
    ] {
        let mut kernel = KernelBuilder::new(2.0)?;
        let qudit = kernel.qudit(0)?;
        let mut line = kernel.drive_line(&qudit)?;
        let wave = kernel.square_complex(NS.checked_scale(2.0)?, re, im)?;
        kernel.drive(&mut line, wave)?;
        let vector = bloch(&schedule(&kernel)?)?;
        assert_eq!(vector, expected);
        println!("{vector:?}");
    }
    // [/docs:drive_axis]

    // [docs:frame_phase]
    docs_snippets::region("frame_phase"); // docs:hide
    let mut kernel = KernelBuilder::new(2.0)?;
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let tone = line.tone();
    kernel.shift_phase(tone, FRAC_PI_2)?;
    let wave = kernel.square(NS.checked_scale(2.0)?, FRAC_PI_4)?;
    kernel.drive(&mut line, wave)?;
    let vector = bloch(&schedule(&kernel)?)?;
    assert_eq!(vector, [-1.0, 0.0, 0.0]);
    println!("{vector:?}");
    // [/docs:frame_phase]

    // [docs:qudit_frame]
    docs_snippets::region("qudit_frame"); // docs:hide
    let mut kernel = KernelBuilder::new(2.0)?;
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let tone = line.tone();
    let wave = kernel.square(NS.checked_scale(2.0)?, FRAC_PI_4)?;
    kernel.drive(&mut line, wave)?;
    kernel.shift_phase(tone, FRAC_PI_2)?;
    let vector = bloch(&schedule(&kernel)?)?;
    assert_eq!(vector, [0.0, -1.0, 0.0]);
    println!("{vector:?}");
    // [/docs:qudit_frame]

    // [docs:virtual_detuning]
    docs_snippets::region("virtual_detuning"); // docs:hide
    for (virtual_hz, expected) in [(1e6, -1.0), (-1e6, 1.0)] {
        let mut kernel = KernelBuilder::new(2.0)?;
        let qudit = kernel.qudit(0)?;
        let mut line = kernel.drive_line(&qudit)?;
        let tone = line.tone();
        let wave = kernel.square(NS.checked_scale(2.0)?, FRAC_PI_4)?;
        kernel.set_frequency(tone, 5.0e9 - 1e6)?;
        kernel.drive(&mut line, wave)?;
        kernel.wait(&mut line, NS.checked_scale(248.0)?)?;
        kernel.shift_phase(tone, TAU * virtual_hz * 250e-9)?;
        kernel.drive(&mut line, wave)?;
        let z = bloch(&schedule(&kernel)?)?[2];
        assert_eq!(z, expected);
        println!("{z:.1}");
    }
    // [/docs:virtual_detuning]

    // [docs:frequency_excursion]
    docs_snippets::region("frequency_excursion"); // docs:hide
    for (delta, expected) in [(1e6, [0.0, -1.0, 0.0]), (0.0, [0.0, 0.0, -1.0])] {
        let mut kernel = KernelBuilder::new(2.0)?;
        let qudit = kernel.qudit(0)?;
        let mut line = kernel.drive_line(&qudit)?;
        let tone = line.tone();
        let wave = kernel.square(NS.checked_scale(2.0)?, FRAC_PI_4)?;
        kernel.drive(&mut line, wave)?;
        kernel.shift_frequency(tone, delta)?;
        kernel.wait(&mut line, NS.checked_scale(250.0)?)?;
        kernel.shift_frequency(tone, -delta)?;
        kernel.drive(&mut line, wave)?;
        let scheduled = schedule(&kernel)?;
        if delta != 0.0 {
            let phase = scheduled.detail()?.pulses[1].phase_rad.unwrap();
            assert!((phase - FRAC_PI_2).abs() < 1e-9);
            println!("{phase:.4}");
        }
        let vector = bloch(&scheduled)?;
        assert_eq!(vector, expected);
        println!("{vector:?}");
    }
    // [/docs:frequency_excursion]

    // [docs:export_phase]
    docs_snippets::region("export_phase"); // docs:hide
    let mut kernel = KernelBuilder::new(2.0)?;
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let tone = line.tone();
    kernel.shift_phase(tone, 0.7)?;
    let wave = kernel.square(8, 0.3)?;
    kernel.drive(&mut line, wave)?;
    let options = ExportOptions {
        quantum_system: "conventions",
        drive_frequencies_hz: &[5.0e9],
        readout_frequencies_hz: &[],
        readout_depletion_ns: &[],
        target: None,
        qudits: &[0],
        sample_rate_ghz: Some(2.0),
        schedule: Schedule::Asap,
    };
    let program = ControllerProgram::from_bytes(&schedule(&kernel)?.export_v2(&options)?)?;
    let drive = program
        .events
        .iter()
        .find(|event| event.kind == ExportEvent::Drive)
        .unwrap();
    let phase = drive.tones[0].phase_rad.unwrap();
    assert!((phase - 0.7).abs() < 1e-9);
    let samples = program.samples.unwrap();
    let envelope = samples[drive.waveform.unwrap()].as_ref().unwrap();
    let (sample_re, sample_im) = (envelope.re[0], envelope.im[0]);
    assert!((sample_re - 0.3).abs() < 1e-12 && sample_im.abs() < 1e-12);
    let (sin, cos) = phase.sin_cos();
    let (re, im) = (
        sample_re * cos + sample_im * sin,
        sample_im * cos - sample_re * sin,
    );
    assert!((re - 0.229_452_656).abs() < 1e-9 && (im + 0.193_265_306).abs() < 1e-9);
    println!("{phase:.3}: ({re:.3}{im:+.3}i)");
    // [/docs:export_phase]
    Ok(())
}
