// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{env, fs};

use cudaq_pulse::{
    Argument, BuildError, BuildResult, CompileOptions, Gate, GateCalibration, Kernel, NS, Param,
    Scheduled, Target, compile,
    export::{ControllerProgram, EventKind, ExportOptions},
    simulation::{CpuProgramOptions, SimOptions, simulate},
    system::QuantumSystem,
};
use serde_json::json;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn excited(system: &QuantumSystem, carrier: i64, program: &Scheduled) -> Result<f64> {
    let qudit = system.qudit(carrier).ok_or("missing physical qudit")?;
    let index = usize::try_from(carrier)?;
    let per_carrier = |value| {
        let mut values = [0.0; 2];
        values[index] = value;
        values
    };
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[carrier],
            level_counts: &[3; 2],
            qudit_frequency_hz: &per_carrier(
                system
                    .carrier_frequency(carrier)
                    .ok_or("missing drive frequency")?,
            ),
            anharmonicity_hz: &per_carrier(qudit.anharmonicity_hz.ok_or("missing anharmonicity")?),
            t1_ns: &per_carrier(qudit.t1_us.as_f64().ok_or("missing scalar T1")? * 1000.0),
            t2_ns: &per_carrier(qudit.t2_star_us.as_f64().ok_or("missing scalar T2*")? * 1000.0),
            ..Default::default()
        },
        dt_ns: Some(0.05),
        ..Default::default()
    };
    Ok(simulate(program, &options)?
        .level_population(carrier, 1)
        .ok_or("missing level 1")?)
}

fn main() -> Result {
    // [docs:qudits]
    docs_snippets::region("qudits"); // docs:hide
    let x_pulse = json!({
        "gate": "x",
        "duration_ns": 40.0,
        "sigma_ns": 10.0,
        "amplitude": null,
    });
    let qudit_0 = json!({
        "index": 0,
        "frequency_hz": 5.1e9,
        "t1_us": 60.0,
        "t2_star_us": 40.0,
        "anharmonicity_hz": -2.2e8,
        "calibrations": [x_pulse],
    });
    let qudit_1 = json!({
        "index": 1,
        "frequency_hz": 5.3e9,
        "t1_us": 45.0,
        "t2_star_us": 30.0,
        "anharmonicity_hz": -2.1e8,
        "calibrations": [x_pulse],
    });
    // [/docs:qudits]

    // [docs:pair]
    docs_snippets::region("pair"); // docs:hide
    let pair = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "my_pair",
        "model": {"kind": "transmon"},
        "clock_ghz": 2.0,
        "qudits": [qudit_0, qudit_1],
        "couplings": [{"qudits": [0, 1], "strength_hz": 3.0e6}],
    }))?;
    println!(
        "<QuantumSystem {} ({} qudits)>",
        pair.name(),
        pair.qudits().len()
    );
    // [/docs:pair]

    // [docs:calibrated]
    docs_snippets::region("calibrated"); // docs:hide
    let target = pair.target()?;
    let Some(GateCalibration::Drag(x_cal)) = target.gate_calibration(0, Gate::X, [0, 1]) else {
        panic!("qudit 0 needs an X calibration");
    };
    println!(
        "{:.1} ns DRAG, amplitude {:.4}",
        x_cal.duration_ns, x_cal.amplitude
    );
    // [/docs:calibrated]

    // [docs:excite]
    docs_snippets::region("excite"); // docs:hide
    fn excite(target: &Target, carrier: i64) -> BuildResult<Kernel<'_>> {
        Kernel::new("excite", target, |builder| {
            let qudit = builder.qudit(carrier)?;
            let mut drive = builder.drive_line(&qudit)?;
            let mut readout = builder.readout_line(&qudit)?;
            let flip = drive.calibration(builder, Gate::X, [0, 1])?;
            builder.drive_calibrated(&mut drive, flip)?;
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            let probe = builder.square(NS.checked_scale(300.0)?, 0.05)?;
            builder.readout(&mut readout, probe)?;
            Ok(())
        })
    }
    let options = CompileOptions::default();
    let mut compilations = 0;
    for &carrier in pair.layout() {
        let compiled = compile(&excite(&target, carrier)?, &options)?;
        compilations += 1;
        let result = excited(&pair, carrier, &compiled.lower(&[])?)?;
        println!("qudit {carrier} excited: {result:.3}");
    }
    println!("compilations: {compilations}");
    // [/docs:excite]

    // [docs:excite_any]
    docs_snippets::region("excite_any"); // docs:hide
    let amplitude = Param::<f64>::new(0, "amplitude");
    let excite_any = Kernel::new("excite_any", &target, |builder| {
        let qudit = builder.runtime_qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let flip = builder.gaussian(
            NS.checked_scale(40.0)?,
            amplitude.expr(),
            NS.checked_scale(10.0)?,
        )?;
        builder.drive(&mut drive, flip)?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let probe = builder.square(NS.checked_scale(300.0)?, 0.05)?;
        builder.readout(&mut readout, probe)?;
        Ok(())
    })?;
    let compiled = compile(&excite_any, &options)?;
    for &carrier in pair.layout() {
        let Some(GateCalibration::Drag(flip)) = target.gate_calibration(carrier, Gate::X, [0, 1])
        else {
            return Err(BuildError::Calibration("the qudit needs an X calibration").into());
        };
        let scheduled = compiled.lower_placed(&[Argument::Float(flip.amplitude)], &[carrier])?;
        let result = excited(&pair, carrier, &scheduled)?;
        println!("qudit {carrier} excited: {result:.3}");
    }
    println!("compilations: 1");
    // [/docs:excite_any]

    // [docs:recalibrated]
    docs_snippets::region("recalibrated"); // docs:hide
    let mut updated = pair.as_dict();
    updated["qudits"][0]["frequency_hz"] = json!(5.102e9);
    let recalibrated = QuantumSystem::from_dict(&updated)?;
    for (label, system) in [("before", &pair), ("after", &recalibrated)] {
        let target = system.target()?;
        let scheduled = compile(&excite(&target, 0)?, &options)?.lower(&[])?;
        let bytes = scheduled.export_v2(&ExportOptions::new(system.name(), &target))?;
        let program = ControllerProgram::from_bytes(&bytes)?;
        for event in program
            .events
            .iter()
            .filter(|event| event.kind == EventKind::Drive)
        {
            let frequency_hz = event.tones[0]
                .frequency_hz
                .ok_or("drive needs a frequency")?;
            println!("{label:6} drive at {:.3} GHz", frequency_hz / 1e9);
        }
    }
    // [/docs:recalibrated]

    // [docs:save]
    docs_snippets::region("save"); // docs:hide
    let path = env::temp_dir().join(format!("cudaq-pulse-my-pair-{}.json", std::process::id()));
    let text = serde_json::to_string_pretty(&pair.as_dict())?;
    fs::write(&path, text)?;
    let loaded = QuantumSystem::load(&path)?;
    fs::remove_file(&path)?;
    println!("same system: {}", loaded.as_dict() == pair.as_dict());
    println!("format: {}", loaded.as_dict()["format"].as_str().unwrap());
    // [/docs:save]

    // [docs:validation]
    docs_snippets::region("validation"); // docs:hide
    let mut input = pair.as_dict();
    input["layout"] = json!([0, 99, 99]);
    let Err(error) = QuantumSystem::from_dict(&input) else {
        panic!("the system must reject nonexistent carriers");
    };
    for problem in error.problems() {
        println!("{}: {}", problem.path, problem.message);
    }
    // [/docs:validation]
    Ok(())
}
