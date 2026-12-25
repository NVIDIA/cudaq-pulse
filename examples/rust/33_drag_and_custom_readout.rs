// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Build a DRAG pulse from a raised cosine and inspect a custom readout.

use std::f64::consts::{PI, TAU};

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, Kernel, KernelBuilder, Param, PulseKind, SimOptions,
    Target, Waveform, compile, export::sample_waveform, simulate, simulation::CpuProgramOptions,
    system::QuantumSystem,
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};
use serde_json::json;

const X90_CYCLES: i64 = 40;

fn x90(builder: &mut KernelBuilder<'_>) -> BuildResult<Waveform> {
    let amplitude = Param::<f64>::new(0, "amp");
    let beta = Param::<f64>::new(1, "beta");
    let envelope = builder.cosine(X90_CYCLES, 1.0)?;
    let in_phase = builder.wf_scale(envelope, &amplitude)?;
    let slope = builder.derivative(envelope)?;
    let quadrature = builder.wf_scale_complex(slope, 0.0, &beta)?;
    builder.wf_add(in_phase, quadrature)
}

fn x90_then_measure(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("x90_then_measure", target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let pulse = x90(builder)?;
        builder.drive(&mut drive, pulse)?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let pulse = builder.square(400, 0.05)?;
        let probe = builder.probe(&mut readout, pulse)?;
        let weights = builder.square_complex(320, 1.0, 0.0)?;
        let threshold = Param::<f64>::new(2, "threshold");
        let levels = [
            [0.0.into(), 0.0.into(), threshold.expr()],
            [1.0.into(), 0.0.into(), 0.0.into()],
        ];
        builder.acquire_with_level_expressions(probe, weights, 64, &levels)?;
        Ok(())
    })
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let alpha = TAU * -184e6 * 1e-9 / target.clock_ghz();
    let amplitude = 0.1575;
    let beta = -amplitude / alpha;
    let threshold = 0.002;
    let build = CompileOptions::default();

    let rotation = Kernel::new("x90", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let pulse = x90(builder)?;
        builder.drive(&mut drive, pulse)
    })?;
    let rotation = compile(&rotation, &build)?;
    let simulation = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[3],
            // D1 keeps the anharmonicity shift from its omitted neighbours.
            anharmonicity_hz: &[-183_995_398.735_497_47],
            t1_ns: &[29_100.0],
            t2_ns: &[35_000.0],
            thermal_populations: &[0.021],
            ..CpuProgramOptions::default()
        },
        dt_ns: Some(0.05),
        ..SimOptions::default()
    };
    let with_drag = rotation.lower(&[Argument::Float(amplitude), Argument::Float(beta)])?;
    let without_drag = rotation.lower(&[Argument::Float(amplitude), Argument::Float(0.0)])?;
    let with_drag = simulate(&with_drag, &simulation)?
        .level_populations(0)
        .unwrap();
    let without_drag = simulate(&without_drag, &simulation)?
        .level_populations(0)
        .unwrap();
    println!("x90 on D1: amp {amplitude}, beta {beta:.4} = -amp / alpha, alpha {alpha:.4}");
    println!(
        "  P1 {:.4}, P2 {:.3e} with DRAG, {:.3e} without",
        with_drag[1], with_drag[2], without_drag[2],
    );
    assert!((with_drag[1] - 0.5).abs() < 1e-2);
    assert!(with_drag[2] < without_drag[2]);

    let measurement = x90_then_measure(&target)?;
    let measurement = compile(&measurement, &build)?;
    let settings = [
        Argument::Float(amplitude),
        Argument::Float(beta),
        Argument::Float(threshold),
    ];
    let scheduled = measurement.lower(&settings)?;
    let detail = scheduled.detail()?;
    let [drive, probe] = detail.pulses.as_slice() else {
        return Err("expected a drive followed by its readout probe".into());
    };
    let [window] = detail.acquisitions.as_slice() else {
        return Err("expected one acquisition window".into());
    };
    assert_eq!(drive.kind, PulseKind::Drive);
    assert_eq!(drive.start_cycles, Some(0));
    assert_eq!(drive.duration_cycles, Some(X90_CYCLES));
    let envelope = drive
        .waveform
        .and_then(|index| detail.waveform(index))
        .unwrap();
    // Take the samples halfway through each program cycle.
    let samples = sample_waveform(envelope, X90_CYCLES, 2, 1)?;
    let midpoints: Vec<_> = samples
        .re
        .iter()
        .zip(&samples.im)
        .skip(1)
        .step_by(2)
        .collect();
    assert_eq!(midpoints.len(), X90_CYCLES as usize);
    for (index, (&re, &im)) in midpoints.iter().copied().enumerate() {
        let phase = TAU * (index as f64 + 0.5) / X90_CYCLES as f64;
        assert!((re - amplitude * 0.5 * (1.0 - phase.cos())).abs() < 1e-12);
        assert!((im - beta * (PI / X90_CYCLES as f64) * phase.sin()).abs() < 1e-12);
    }
    println!("x90: {X90_CYCLES} cycles from cycle 0");
    for index in [0, 10, 20, 30, 39] {
        let (i, q) = midpoints[index];
        println!("  sample {index:2}: I {i:+.6}  Q {q:+.6}");
    }

    assert_eq!(probe.kind, PulseKind::Probe);
    assert_eq!(probe.start_cycles, Some(40));
    assert_eq!(probe.duration_cycles, Some(400));
    assert_eq!(probe.qudit, Some(0));
    assert_eq!(window.probe, 1);
    assert_eq!(window.index, 0);
    assert_eq!(window.detector, None);
    assert_eq!(window.offset_cycles, Some(64));
    assert_eq!(window.window_cycles, Some(320));
    assert_eq!(window.window_start_cycles, Some(104));
    assert_eq!(window.levels, [[0.0, 0.0, threshold], [1.0, 0.0, 0.0]]);
    let weights = sample_waveform(detail.waveform(window.weights).unwrap(), 320, 1, 1)?;
    assert_eq!(weights.re, vec![1.0; 320]);
    assert_eq!(weights.im, vec![0.0; 320]);
    let line = probe.line.unwrap();
    assert_eq!(detail.lines[line].role, "readout");
    println!(
        "probe: 400 cycles from cycle 40 on line {line} ({}), at {:.4} GHz",
        detail.lines[line].role,
        probe.frequency_hz.unwrap() / 1e9,
    );
    println!(
        "window: 320 cycles from cycle 104 (64 after the probe starts), levels {:?}",
        window.levels
    );

    let controller_system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "one-transmon",
        "clock_ghz": target.clock_ghz(),
        "model": {"kind": "transmon"},
        "qudits": [{
            "index": 0,
            "frequency_hz": target.qudit_frequencies_hz()[0],
            "anharmonicity_hz": -184e6,
            "t1_us": 29.1,
            "t2_star_us": 35.0,
            "readout": {"kind": "dispersive", "frequency_hz": target.readout_frequencies_hz()[0]},
        }],
        "control_system": {"controllers": [{"detectors": {"0": 0}}]},
    }))?;
    let controller_target = controller_system.target()?;
    let controlled = compile(&x90_then_measure(&controller_target)?, &build)?.lower(&settings)?;
    let controlled = controlled.detail()?;
    let recorded = &controlled.acquisitions[0];
    assert_eq!(recorded.window_start_cycles, window.window_start_cycles);
    assert_eq!(recorded.detector, Some(0));
    assert_eq!(recorded.index, 0);
    let line = controlled.pulses[recorded.probe].line.unwrap();
    println!(
        "window on line {line}: detector 0, outcome {}",
        recorded.index
    );

    let again = measurement.lower(&[
        Argument::Float(amplitude),
        Argument::Float(0.1),
        Argument::Float(-0.004),
    ])?;
    let again = again.detail()?;
    assert_eq!(again.acquisitions[0].levels[0], [0.0, 0.0, -0.004]);
    assert_eq!(
        again.acquisitions[0].window_start_cycles,
        window.window_start_cycles
    );
    println!("rebound threshold: {}", again.acquisitions[0].levels[0][2]);
    Ok(())
}
