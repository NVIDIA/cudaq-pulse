// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileOptions, ErrorKind, Scheduled, Target, compile, kernel,
    simulation::{Complex64, CpuProgramOptions, FluxTuningPoint, SampledFluxTuning},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    probe: Probe,
}

#[derive(Deserialize)]
struct Probe {
    target: serde_json::Value,
    points: Vec<[f64; 3]>,
    drives: Vec<(i64, f64)>,
    anharmonicity_hz: f64,
    coherences: [[f64; 2]; 2],
}

fn program(probe: &Probe) -> Scheduled {
    let target = Target::from_json(probe.target.to_string()).unwrap();
    #[kernel]
    fn flux_probe(drives: &[(i64, f64)]) -> BuildResult<()> {
        let q = qudit(0)?;
        let mut flux = coupling_line(&[q])?;
        for &(cycles, amplitude) in drives {
            let pulse = square(cycles, amplitude)?;
            drive_coupling(&mut flux, pulse)?;
        }
        Ok(())
    }
    let kernel = flux_probe(&target, &probe.drives).unwrap();
    compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap()
}

#[test]
fn sampled_flux_matches_python_coherences() {
    let reference: Reference = serde_json::from_str(include_str!(
        "../../../tests/parity/transmon_surface17_flux_cz.json"
    ))
    .unwrap();
    let probe = reference.probe;
    let program = program(&probe);
    let points: Vec<_> = probe
        .points
        .iter()
        .map(
            |&[amplitude, frequency_hz, anharmonicity_hz]| FluxTuningPoint {
                amplitude,
                frequency_hz,
                anharmonicity_hz,
            },
        )
        .collect();
    let tuning = [SampledFluxTuning {
        carrier: 0,
        points: &points,
    }];
    let options = CpuProgramOptions {
        modes: &[0],
        level_counts: &[3],
        anharmonicity_hz: &[probe.anharmonicity_hz],
        initial_density: &[Complex64::new(1.0 / 3.0, 0.0); 9],
        flux_tunings: &tuning,
        ..CpuProgramOptions::default()
    };
    let result = program
        .propagate_cpu(&CpuProgramOptions {
            steps: 5120,
            ..options
        })
        .unwrap();
    assert_eq!(result.dimension(), 3);
    for (level, [real, imaginary]) in probe.coherences.into_iter().enumerate() {
        let actual = result.density()[(level + 1) * 3];
        assert!(
            (actual.real - real).abs() < 1e-9,
            "{actual:?} vs {real}+{imaginary}i"
        );
        assert!(
            (actual.imaginary - imaginary).abs() < 1e-9,
            "{actual:?} vs {real}+{imaginary}i"
        );
    }
    // The default native subdivision also resolves the fluxed phase.
    let automatic = program.propagate_cpu(&options).unwrap();
    for (fixed, automatic) in result.density().iter().zip(automatic.density()) {
        assert!((fixed.real - automatic.real).abs() < 1e-6);
        assert!((fixed.imaginary - automatic.imaginary).abs() < 1e-6);
    }

    let missing = CpuProgramOptions {
        flux_tunings: &[],
        ..options
    };
    assert_eq!(
        program.propagate_cpu(&missing).unwrap_err().kind(),
        ErrorKind::Unsupported
    );
    let outside = [SampledFluxTuning {
        carrier: 0,
        points: &points[..2],
    }];
    let options = CpuProgramOptions {
        flux_tunings: &outside,
        ..options
    };
    assert_eq!(
        program.propagate_cpu(&options).unwrap_err().kind(),
        ErrorKind::InvalidValue
    );
}
