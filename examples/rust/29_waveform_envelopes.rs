// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sample all eight compiled envelopes. Pass an output path to save the SVG.

use std::{f64::consts::PI, fmt::Write, path::PathBuf};

use cudaq_pulse::{
    BuildResult, CompileOptions, Kernel, NS, Target, compile,
    export::{ControllerProgram, EventKind, ExportOptions, WaveformSamples, sample_waveform},
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};
use serde::Deserialize;

const NAMES: [&str; 8] = [
    "gaussian",
    "square",
    "drag",
    "cosine",
    "tanh_ramp",
    "gaussian_square",
    "custom",
    "custom_samples",
];
const I_COLOR: &str = "#16699e";
const Q_COLOR: &str = "#9a4700";

#[derive(Deserialize)]
struct Reference {
    name: String,
    shape: String,
    start_cycles: i64,
    duration_cycles: i64,
    samples: WaveformSamples,
}

struct Envelope {
    name: &'static str,
    duration_cycles: i64,
    samples: WaveformSamples,
}

fn every_envelope(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("every_envelope", target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let duration = NS.checked_scale(20.0)?;
        let sigma = NS.checked_scale(5.0)?;
        let gaussian = builder.gaussian(duration.clone(), 0.3, sigma.clone())?;
        let square = builder.square_complex(duration.clone(), 0.2, 0.1)?;
        let drag = builder.drag(
            duration.clone(),
            0.3,
            sigma.clone(),
            NS.checked_scale(0.25)?,
        )?;
        let cosine = builder.cosine(duration.clone(), 0.3)?;
        let tanh_ramp = builder.tanh_ramp(duration.clone(), 0.3, NS.checked_scale(2.0)?)?;
        let gaussian_square = builder.gaussian_square(
            NS.checked_scale(60.0)?,
            0.3,
            sigma,
            NS.checked_scale(40.0)?,
        )?;
        let custom = builder.custom(duration, |cycle| 0.3 * (PI * cycle / 40.0).sin())?;
        let custom_samples = builder.custom_samples(&[0.0, 0.1, 0.2, 0.3, 0.2, 0.1, 0.0, -0.1])?;

        for pulse in [
            gaussian,
            square,
            drag,
            cosine,
            tanh_ramp,
            gaussian_square,
            custom,
            custom_samples,
        ] {
            builder.drive(&mut drive, pulse)?;
        }
        Ok(())
    })
}

fn sample_envelopes(target: &Target) -> ExampleResult<Vec<Envelope>> {
    let kernel = every_envelope(target)?;
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let bytes = scheduled.export_v2(&ExportOptions::new("transmon_surface17", target))?;
    let program = ControllerProgram::from_bytes(&bytes)?;
    let expected: Vec<Reference> =
        serde_json::from_str(include_str!("../../tests/parity/waveform_envelopes.json"))?;

    let drives: Vec<_> = program
        .events
        .iter()
        .filter(|event| event.kind == EventKind::Drive)
        .collect();
    assert_eq!(drives.len(), NAMES.len());
    assert_eq!(expected.len(), NAMES.len());
    let mut envelopes = Vec::new();
    for ((event, name), reference) in drives.into_iter().zip(NAMES).zip(expected) {
        let index = event.waveform.ok_or("drive has no waveform")?;
        let waveform = &program.waveforms[index];
        let duration_cycles = event.duration_cycles.ok_or("drive has no duration")?;
        assert_eq!(reference.name, name);
        assert_eq!(waveform.shape, reference.shape);
        assert_eq!(event.start_cycles, Some(reference.start_cycles));
        assert_eq!(duration_cycles, reference.duration_cycles);

        let samples = sample_waveform(waveform, duration_cycles, 1, 1)?;
        for (quadrature, actual, golden) in [
            ("I", &samples.re, &reference.samples.re),
            ("Q", &samples.im, &reference.samples.im),
        ] {
            assert_eq!(actual.len() as i64, duration_cycles, "{name} {quadrature}");
            assert_eq!(actual.len(), golden.len(), "{name} {quadrature}");
            for (cycle, (&played, &python)) in actual.iter().zip(golden).enumerate() {
                assert!(
                    (played - python).abs() <= 1e-12,
                    "{name} {quadrature} at cycle {cycle}: Rust {played}, Python {python}",
                );
            }
        }
        envelopes.push(Envelope {
            name,
            duration_cycles,
            samples,
        });
    }
    Ok(envelopes)
}

fn peak(samples: &[f64]) -> f64 {
    samples.iter().map(|value| value.abs()).fold(0.0, f64::max)
}

fn render_svg(envelopes: &[Envelope], clock_ghz: f64) -> String {
    let mut svg = String::from(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 520" role="img" aria-labelledby="title">
<title id="title">Waveform envelopes</title>
<g font-family="sans-serif" font-size="13" fill="#1a1a1a">
<text x="24" y="34" font-size="21">Waveform envelopes</text>
"##,
    );
    writeln!(
        svg,
        r#"<path d="M920 27h23" stroke="{I_COLOR}" stroke-width="2"/>
<text x="949" y="32">I (real)</text>
<path d="M1004 27h23" stroke="{Q_COLOR}" stroke-width="2" stroke-dasharray="4 3"/>
<text x="1033" y="32">Q (imag)</text>"#,
    )
    .unwrap();

    let max_amplitude = envelopes
        .iter()
        .map(|trace| peak(&trace.samples.re).max(peak(&trace.samples.im)))
        .fold(0.0, f64::max);
    let scale = max_amplitude.max(0.1) * 1.1;
    for (index, envelope) in envelopes.iter().enumerate() {
        let x = 24 + 272 * (index % 4);
        let y = 58 + 224 * (index / 4);
        let name = envelope.name;
        let cycles = envelope.duration_cycles;
        writeln!(
            svg,
            r##"<g class="envelope" transform="translate({x} {y})">
<text x="34" y="19" font-weight="bold">{name}</text>
<path d="M37 34h220M37 105h220M37 176h220" stroke="#d8dde2"/>
<path d="M37 34v142h220" fill="none" stroke="#9ba2a9"/>
<text x="31" y="39" text-anchor="end">{scale:.2}</text>
<text x="31" y="110" text-anchor="end">0</text>
<text x="31" y="181" text-anchor="end">-{scale:.2}</text>
<text x="37" y="195">0</text>
<text x="257" y="195" text-anchor="end">{cycles}</text>
<text x="147" y="213" text-anchor="middle">Clock cycles ({clock_ghz} GHz)</text>"##,
        )
        .unwrap();
        trace(
            &mut svg,
            "in-phase",
            I_COLOR,
            None,
            &envelope.samples.re,
            scale,
        );
        trace(
            &mut svg,
            "quadrature",
            Q_COLOR,
            Some("4 3"),
            &envelope.samples.im,
            scale,
        );
        svg.push_str("</g>\n");
    }
    svg.push_str("</g>\n</svg>\n");
    svg
}

fn trace(
    svg: &mut String,
    class: &str,
    stroke: &str,
    dash: Option<&str>,
    samples: &[f64],
    scale: f64,
) {
    write!(
        svg,
        r#"<polyline class="{class}" fill="none" stroke="{stroke}" stroke-width="1.6""#
    )
    .unwrap();
    if let Some(dash) = dash {
        write!(svg, r#" stroke-dasharray="{dash}""#).unwrap();
    }
    svg.push_str(" points=\"");
    let dx = 220.0 / samples.len() as f64;
    for (index, &sample) in samples.iter().enumerate() {
        let x = 37.0 + (index as f64 + 0.5) * dx;
        let y = 105.0 - 71.0 * sample / scale;
        write!(svg, "{x:.2},{y:.2} ").unwrap();
    }
    svg.push_str("\"/>\n");
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let envelopes = sample_envelopes(&target)?;
    println!(
        "{:<16} {:>6} {:>6} {:>9} {:>9}",
        "waveform", "cycles", "ns", "peak |I|", "peak |Q|"
    );
    for envelope in &envelopes {
        let ns = envelope.duration_cycles as f64 / target.clock_ghz();
        let i = peak(&envelope.samples.re);
        let q = peak(&envelope.samples.im);
        println!(
            "{:<16} {:>6} {ns:>6} {i:>9.4} {q:>9.4}",
            envelope.name, envelope.duration_cycles
        );
    }

    let svg = render_svg(&envelopes, target.clock_ghz());
    assert_eq!(svg.matches(r#"class="envelope""#).count(), envelopes.len());
    assert_eq!(svg.matches(r#"class="in-phase""#).count(), envelopes.len());
    assert_eq!(
        svg.matches(r#"class="quadrature""#).count(),
        envelopes.len()
    );
    if let Some(path) = std::env::args_os().nth(1).map(PathBuf::from) {
        std::fs::write(&path, svg)?;
        println!("\n  Wrote {}", path.display());
    } else {
        println!("\n  Rendered {} bytes of SVG", svg.len());
    }
    Ok(())
}
