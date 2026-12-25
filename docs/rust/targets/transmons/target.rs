// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::FRAC_PI_2;

use cudaq_pulse::{CompileOptions, EventKind, Gate, Kernel, Time, compile, system::ModelKind};
use cudaq_pulse_examples::{
    ExampleResult, control_systems_compared::Fixture, surface17::x1_d2_cz, transmon_target,
};

fn main() -> ExampleResult {
    // [docs:model]
    docs_snippets::region("model"); // docs:hide
    use cudaq_pulse_examples::surface17::{physical_system, qudit_by_label};

    let system = physical_system()?;
    let d5 = qudit_by_label(&system, "D5")?;
    let model = system.model();
    let kind = model.kind.ok_or("missing model kind")?;
    println!("{kind:?}");
    println!("{} levels simulated", model.levels_of(d5.index));
    // [/docs:model]
    assert_eq!(kind, ModelKind::Transmon);
    assert_eq!(model.levels_of(d5.index), 3);

    // [docs:transitions]
    docs_snippets::region("transitions"); // docs:hide
    let f01 = d5.frequency.compiler_hz();
    let anharmonicity = d5.anharmonicity_hz.ok_or("missing D5 anharmonicity")?;
    for n in 0..3 {
        let transition = f01 + f64::from(n) * anharmonicity;
        println!("{n}-{}: {:.3} GHz", n + 1, transition / 1e9);
    }
    // [/docs:transitions]

    // [docs:gate_set]
    docs_snippets::region("gate_set"); // docs:hide
    let target = transmon_target()?;
    let x1 = qudit_by_label(&system, "X1")?.index;
    let d2 = qudit_by_label(&system, "D2")?.index;
    let cz_ns = x1_d2_cz(&system)?.fields()["duration_ns"]
        .as_f64()
        .ok_or("missing calibrated CZ duration")?;
    let cz_slot = Time::from_nanoseconds(cz_ns)?;

    let gate_set = Kernel::new("gate_set", &target, |builder| {
        let aux = builder.qudit(x1)?;
        let data = builder.qudit(d2)?;
        let mut a = builder.drive_line(&aux)?;
        let mut d = builder.drive_line(&data)?;
        let mut r = builder.readout_line(&aux)?;
        let flip = d.calibration(builder, Gate::X, [0, 1])?;
        let quarter = a.calibration(builder, Gate::X90, [0, 1])?;
        let probe = r.calibration(builder, [0, 1])?;

        builder.drive_calibrated(&mut d, flip)?;
        builder.drive_calibrated(&mut a, quarter)?;
        builder.shift_phase(a.tone(), FRAC_PI_2)?;
        builder.sync(&mut [(&mut a).into(), (&mut d).into()])?;
        builder.wait(&mut a, cz_slot.clone())?;
        builder.wait(&mut d, cz_slot.clone())?;
        builder.sync(&mut [(&mut a).into(), (&mut d).into(), (&mut r).into()])?;
        builder.readout_calibrated(&mut r, probe)?;
        Ok(())
    })?;
    let pair_schedule = compile(&gate_set, &CompileOptions::default())?.lower(&[])?;
    for event in pair_schedule.events(1_000)?.root_events() {
        if let (
            EventKind::Timed {
                kind,
                duration_cycles: Some(duration),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            println!("{kind} {start} {duration}");
        }
    }
    println!("{:.0} ns", pair_schedule.duration()?.as_nanoseconds());
    // [/docs:gate_set]
    assert_eq!(pair_schedule.duration_cycles()?, 676);

    // [docs:definition]
    docs_snippets::region("definition"); // docs:hide
    use cudaq_pulse::Target;

    let with_cz = Target::from_json(include_str!(
        "../../../../examples/rust/targets/flux_cz_authored.json"
    ))?;
    let names: Vec<_> = with_cz.calibration_definitions().keys().collect();
    println!("{names:?}");
    // [/docs:definition]
    assert_eq!(names, ["cz"]);
    assert!(with_cz.calibration_definitions()["cz"].contains("func.func @cz"));

    // [docs:z_check]
    docs_snippets::region("z_check"); // docs:hide
    let fixture = Fixture::load()?;
    let z2 = qudit_by_label(&system, "Z2")?.index;
    let partners: Vec<_> = fixture
        .cz_layers
        .iter()
        .flatten()
        .filter_map(|&(aux, data)| (aux as i64 == z2).then_some(data as i64))
        .collect();
    let labels: Vec<_> = partners
        .iter()
        .map(|id| &system.qudits()[id].label)
        .collect();
    println!("{labels:?}");

    let z_check = Kernel::new("z_check", &target, |builder| {
        let aux = builder.qudit(z2)?;
        let mut a = builder.drive_line(&aux)?;
        let mut r = builder.readout_line(&aux)?;
        let quarter = a.calibration(builder, Gate::X90, [0, 1])?;
        let probe = r.calibration(builder, [0, 1])?;
        builder.drive_calibrated(&mut a, quarter)?;
        for &id in &partners {
            let data = builder.qudit(id)?;
            let mut d = builder.drive_line(&data)?;
            builder.sync(&mut [(&mut a).into(), (&mut d).into()])?;
            builder.wait(&mut a, cz_slot.clone())?;
            builder.wait(&mut d, cz_slot.clone())?;
            builder.sync(&mut [(&mut a).into(), (&mut d).into()])?;
        }
        builder.drive_calibrated(&mut a, quarter)?;
        builder.sync(&mut [(&mut a).into(), (&mut r).into()])?;
        builder.readout_calibrated(&mut r, probe)?;
        Ok(())
    })?;
    let check_schedule = compile(&z_check, &CompileOptions::default())?.lower(&[])?;
    println!("{:.0} ns", check_schedule.duration()?.as_nanoseconds());
    // [/docs:z_check]
    assert_eq!(check_schedule.duration_cycles()?, 1_344);
    Ok(())
}
