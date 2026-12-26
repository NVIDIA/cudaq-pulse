// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, CompileOptions, Gate, IdleReplacement, Kernel, Param, compile, export::ExportOptions,
    system::QuantumSystem,
};
use serde_json::json;

/// Run the first idle replacement, including system construction and export.
pub fn first_idle_replacement() -> Vec<u8> {
    let qudits: Vec<_> = [5.0e9, 5.1e9]
        .into_iter()
        .enumerate()
        .map(|(index, frequency_hz)| {
            json!({
                "index": index,
                "frequency_hz": frequency_hz,
                "t1_us": 50.0,
                "t2_star_us": 30.0,
                "calibrations": [
                    {"gate": "x", "duration_ns": 32.0, "sigma_ns": 8.0, "beta_ns": 0.0}
                ],
            })
        })
        .collect();
    let system = QuantumSystem::from_dict(&json!({
        "name": "perf-gate-idle",
        // The benchmark exercises only the 0–1 transitions. The target's
        // full tone table needs an explicit two-level model with these inputs.
        "model": {"kind": "transmon", "levels": {"0": 2, "1": 2}},
        "qudits": qudits,
    }))
    .expect("build the idle benchmark system");
    let target = system.target().expect("load the idle benchmark target");
    let cycles = Param::<i64>::new(0, "cycles");
    let held = Kernel::new("held", &target, |builder| {
        let a = builder.runtime_qudit(0)?;
        let b = builder.runtime_qudit(1)?;
        let mut da = builder.drive_line(&a)?;
        let mut db = builder.drive_line(&b)?;
        let mut readout = builder.readout_line(&a)?;
        builder.sync(&mut [(&mut da).into(), (&mut db).into(), (&mut readout).into()])?;
        builder.wait(&mut readout, cycles.expr())?;
        builder.sync(&mut [(&mut da).into(), (&mut db).into(), (&mut readout).into()])
    })
    .expect("record the held program");
    let scheduled = compile(&held, &CompileOptions::default())
        .expect("compile the held program")
        .lower_placed(&[Argument::Integer(4000)], &[0, 1])
        .expect("place the held program");
    let length = (32.0 * target.clock_ghz()).round() as i64;
    let fill = |builder: &mut cudaq_pulse::KernelBuilder<'_>, qudit, window| {
        let mut line = builder.drive_line(&qudit)?;
        let flip = line.calibration(builder, Gate::X, [0, 1])?;
        let gap = (window - 4 * length) / 4;
        builder.wait(&mut line, gap / 2)?;
        for _ in 0..3 {
            builder.drive_calibrated(&mut line, flip)?;
            builder.wait(&mut line, gap)?;
        }
        builder.drive_calibrated(&mut line, flip)?;
        builder.wait(&mut line, window - 4 * length - 3 * gap - gap / 2)
    };
    let replaced = scheduled
        .replace_idle(
            &target,
            &IdleReplacement {
                threshold_cycles: 8 * length,
                leading: true,
                trailing: true,
                fill: Some(&fill),
                ..Default::default()
            },
        )
        .expect("replace the idle windows");
    let mut options = ExportOptions::new(system.name(), &target);
    options.qudits = &[0, 1];
    replaced
        .schedule
        .export_v1(&options, None)
        .expect("export the filled program")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn first_idle_replacement_matches_the_python_controller() {
        let actual = first_idle_replacement();
        let observed: Value = serde_json::from_slice(&actual).unwrap();
        let expected: Value =
            serde_json::from_str(include_str!("../fixtures/first_idle_replacement.json")).unwrap();
        assert_eq!(
            observed["events"].as_array().unwrap().len(),
            expected["events"].as_array().unwrap().len(),
        );
        assert_eq!(
            actual,
            include_bytes!("../fixtures/first_idle_replacement.json").trim_ascii_end(),
        );
    }
}
