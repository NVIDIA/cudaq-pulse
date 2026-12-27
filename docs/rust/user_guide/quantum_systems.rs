// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{f64::consts::TAU, path::Path};

use cudaq_pulse::{
    CompileOptions, DriveCalibration, EventKind, Gate, GateCalibration, LineRole, compile, kernel,
    simulation::{
        Complex64, CpuInterval, CpuProgramOptions, CpuSimulation, FluxTuningPoint,
        SampledFluxTuning, simulate_cpu,
    },
    system::QuantumSystem,
};
use serde_json::{Value, json};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:layout]
    docs_snippets::region("layout"); // docs:hide
    let shipped = QuantumSystem::from_dict(&json!({"name": "transmon_surface17"}))?;
    assert_eq!(shipped.target()?.carrier_count(), 17);
    let selected = QuantumSystem::from_dict(&json!({
        "name": "transmon_surface17",
        "layout": [4, 5, 6],
    }))?;
    assert_eq!(selected.register(&[0, 2]).unwrap().carriers(), [4, 6]);

    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("targets/quantum_system_chip.json");
    let chip = QuantumSystem::load(file)?;
    assert_eq!(chip.layout(), [4, 5, 6]);
    let q = chip.qudit(chip.layout()[0]).unwrap();
    let pair = chip.register(&[0, 1]).unwrap();
    let some = chip.register(&[0, 2]).unwrap();
    assert_eq!(q.index, 4);
    assert_eq!(pair.carriers(), [4, 5]);
    assert_eq!(some.carriers(), [4, 6]);

    let start = chip.qudit_freq()[0];
    let next = chip.line_tones(q.index)?[&[1, 2]];
    assert_eq!(start, 3.895e9);
    assert_eq!(next, 3.709e9);
    // [/docs:layout]

    // [docs:pair]
    docs_snippets::region("pair"); // docs:hide
    let qpu = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "pair",
        "model": {"kind": "transmon"},
        "qudits": [
            {"index": 0, "frequency_hz": 4.8e9, "t1_us": 50.0, "t2_star_us": 30.0,
             "anharmonicity_hz": -2.0e8},
            {"index": 1, "frequency_hz": 6.9e9, "t1_us": 50.0, "t2_star_us": 30.0,
             "anharmonicity_hz": -2.0e8},
        ],
        "couplings": [{
            "qudits": [0, 1],
            "strength_hz": 5.7e6,
            "calibrations": [{"gate": "cz", "duration_ns": 98.0}],
        }],
    }))?;
    let coupling = qpu.coupling(0, 1).unwrap();
    assert_eq!(coupling.strength_hz, Some(5.7e6));
    assert_eq!(coupling.calibrations[0].fields()["duration_ns"], 98.0);
    assert_eq!(qpu.target()?.carrier_count(), 2);
    // [/docs:pair]

    // [docs:change_description]
    docs_snippets::region("change_description"); // docs:hide
    let mut detuned = chip.as_dict();
    detuned["qudits"][0]["frequency_hz"] = json!(chip.qudit_freq()[0] + 1.0e6);
    let detuned = QuantumSystem::from_dict(&detuned)?;

    let mut first_two = chip.as_dict();
    first_two["layout"] = json!([4, 5]);
    let first_two = QuantumSystem::from_dict(&first_two)?;
    assert_eq!(detuned.qudit_freq()[0], 3.896e9);
    assert_eq!(first_two.layout(), [4, 5]);
    assert_eq!(chip.layout(), [4, 5, 6]);
    // [/docs:change_description]

    // [docs:transition_decay]
    docs_snippets::region("transition_decay"); // docs:hide
    let per_transition = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "transition_decay",
        "model": {"kind": "transmon"},
        "qudits": [{
            "index": 0,
            "frequency_hz": null,
            "t1_us": {"(1, 0)": 50.0, "(2, 1)": 100.0},
            "t2_star_us": {"(0, 1)": 30.0, "(1, 2)": 20.0},
        }],
    }))?;
    let q = per_transition.qudit(0).unwrap();
    assert_eq!(q.t1_us["(2, 1)"], 100.0);
    assert_eq!(q.t2_star_us["(0, 1)"], 30.0);
    // [/docs:transition_decay]

    // [docs:sites]
    docs_snippets::region("sites"); // docs:hide
    let sites: Vec<_> = [0.0, 20.0]
        .into_iter()
        .flat_map(|y| (0..16).map(move |i| [4.0 * f64::from(i), y]))
        .collect();
    let qudits: Vec<_> = (0..16)
        .map(|i| {
            json!({
                "index": i, "frequency_hz": null, "t1_us": 0.0, "t2_star_us": 0.0, "site": i
            })
        })
        .collect();
    let qs = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "zoned_16",
        "qudits": qudits,
        "sites": sites,
        "zones": {
            "storage": (0..16).collect::<Vec<_>>(),
            "entangling": (16..32).collect::<Vec<_>>(),
        },
    }))?;
    assert_eq!(qs.sites()[17], [4.0, 20.0]);
    assert_eq!(
        qs.zones()["entangling"].iter().copied().collect::<Vec<_>>(),
        (16..32).collect::<Vec<_>>()
    );
    assert_eq!(qs.qudit(3).unwrap().site, Some(3));
    // [/docs:sites]

    // [docs:gates]
    docs_snippets::region("gates"); // docs:hide
    let target = chip.target()?;
    #[kernel]
    fn x_then_measure() {
        let qudit = qudit(4)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let DriveCalibration::Drag(x) = drive_calibration(&control, Gate::X, [0, 1])? else {
            unreachable!("X on this target is a DRAG pulse");
        };
        let smaller = DriveCalibration::Drag(cudaq_pulse::DragCalibration {
            amplitude: x.amplitude / 4.0,
            ..x
        });
        let probe = readout_calibration(&acquisition, [0, 1])?;
        drive_calibrated(&mut control, DriveCalibration::Drag(x))?;
        drive_calibrated(&mut control, smaller)?;
        sync(&mut control, &mut acquisition)?;
        readout_calibrated(&mut acquisition, probe)?;
    }
    let options = CompileOptions::default();
    let program = compile(&x_then_measure(&target)?, &options)?.lower(&[])?;
    let events = program.events(20)?;
    let windows: Vec<_> = events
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
        .collect();
    assert_eq!(windows, [(0, 80), (80, 80), (160, 600)]);
    let Some(GateCalibration::Drag(x)) = target.gate_calibration(4, Gate::X, [0, 1]) else {
        unreachable!("X on this target is a DRAG pulse");
    };
    assert!((x.amplitude - 0.1313).abs() < 0.0001);
    let cz = &qpu.coupling(0, 1).unwrap().calibrations[0];
    assert_eq!(cz.fields()["duration_ns"], 98.0);
    // [/docs:gates]

    // [docs:transition_gate]
    docs_snippets::region("transition_gate"); // docs:hide
    #[kernel]
    fn repair_leakage() {
        let q = qudit(4)?;
        let mut control = drive_line(&q)?;
        let transition = [1, 2];
        let pulse = drive_calibration(&control, Gate::X, transition)?;
        let tone = transition_tone(&q, LineRole::Drive, transition)?;
        drive_calibrated_with_tone(&mut control, pulse, tone)?;
    }
    let repair = compile(&repair_leakage(&target)?, &options)?.lower(&[])?;
    assert_eq!(repair.duration_cycles()?, 40);
    assert!(matches!(
        repair.events(10)?.root_events()[0].kind,
        EventKind::Timed { qudit: Some(4), .. }
    ));
    // [/docs:transition_gate]

    // [docs:retune]
    docs_snippets::region("retune"); // docs:hide
    let mut updated = chip.as_dict();
    let calibration = updated["qudits"][0]["calibrations"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|row| row["gate"] == "x" && row.get("transition").is_none())
        .unwrap();
    calibration["amplitude"] = json!(0.13);
    let retuned = QuantumSystem::from_dict(&updated)?;
    let retuned_target = retuned.target()?;
    let Some(GateCalibration::Drag(tuned)) = retuned_target.gate_calibration(4, Gate::X, [0, 1])
    else {
        unreachable!("X on this target is a DRAG pulse");
    };
    assert_eq!(tuned.amplitude, 0.13);
    assert!((x.amplitude - 0.1313).abs() < 0.0001);
    // [/docs:retune]

    // [docs:tuning_tables]
    docs_snippets::region("tuning_tables"); // docs:hide
    let calibration_samples: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/transmon_surface17_flux_cz.json"
    ))?;
    let d4_points: Vec<_> = calibration_samples["tuning"][0]
        .as_array()
        .ok_or("missing D4 tuning samples")?
        .iter()
        .map(|row| FluxTuningPoint {
            amplitude: row[0].as_f64().unwrap(),
            frequency_hz: row[1].as_f64().unwrap(),
            anharmonicity_hz: row[2].as_f64().unwrap(),
        })
        .collect();
    let tunings = [SampledFluxTuning {
        carrier: 3, // D4
        points: &d4_points,
    }];
    let flux_options = CpuProgramOptions {
        flux_tunings: &tunings,
        ..CpuProgramOptions::default()
    };
    assert_eq!(flux_options.flux_tunings[0].carrier, 3);

    let exchange_hz = |amplitude: f64| {
        let [low, high] = [0.0, 0.2];
        let [idle_hz, high_hz] = [4.0e6, 2.4e7];
        (low..=high)
            .contains(&amplitude)
            .then_some(idle_hz + (high_hz - idle_hz) * (amplitude - low) / (high - low))
    };
    assert_eq!(exchange_hz(0.1), Some(1.4e7));
    // [/docs:tuning_tables]

    // [docs:exchange_control]
    docs_snippets::region("exchange_control"); // docs:hide
    // In the resonant |01>, |10> sector, the exchange operator swaps the basis states.
    let zero = Complex64::default();
    let one = Complex64::new(1.0, 0.0);
    let exchange = [zero, one, one, zero];
    let initial = [one, zero, zero, zero]; // |01><01|
    let step_ns = 5.0;
    let coefficients = [0.0, 0.1, 0.2].map(|sample| [TAU * exchange_hz(sample).unwrap() / 1e9]);
    let intervals = coefficients
        .each_ref()
        .map(|amplitudes| CpuInterval::Constant {
            duration_ns: step_ns,
            amplitudes,
        });
    let result = simulate_cpu(&CpuSimulation {
        dimension: 2,
        hamiltonian: &[zero; 4],
        collapse_operators: &[],
        drive_operators: &exchange,
        initial_density: &initial,
        intervals: &intervals,
    })?;
    let angle = step_ns * coefficients.iter().map(|row| row[0]).sum::<f64>();
    assert!((result.probability(1).unwrap() - angle.sin().powi(2)).abs() < 1e-12);
    // [/docs:exchange_control]

    // [docs:flux_operating_point]
    docs_snippets::region("flux_operating_point"); // docs:hide
    let calibrated = QuantumSystem::from_dict(&json!({
        "name": "transmon_surface17",
        "calibration": "transmon_surface17",
    }))?;
    let calibration = calibrated
        .measurement_calibration()
        .ok_or("missing calibration")?;
    let idle = d4_points
        .iter()
        .find(|point| point.amplitude == 0.0)
        .ok_or("missing D4 idle point")?;
    assert!((idle.frequency_hz - 3.878e9).abs() < 1.0);
    let idle_flux = 0.5; // D4 idles at its lower sweet spot.
    let below = calibration.detuning_for_flux("D4", idle_flux - 0.3)?;
    let above = calibration.detuning_for_flux("D4", idle_flux + 0.3)?;
    assert!((below - above).abs() < 1.0);
    let at = calibration.flux_for_detuning("D4", 5.276e9 - idle.frequency_hz)? - idle_flux;
    assert!((at - calibration_samples["values"]["amplitude"].as_f64().unwrap()).abs() < 1e-6);
    // [/docs:flux_operating_point]

    // [docs:embedded]
    docs_snippets::region("embedded"); // docs:hide
    for name in [
        "transmon_surface17",
        "transmon_lattice:4",
        "cat_chain:2",
        "atom_array:4:grid",
    ] {
        let system = QuantumSystem::from_dict(&json!({"name": name}))?;
        let target = system.target()?;
        println!("{} {}", system.name(), target.carrier_count());
    }
    // [/docs:embedded]

    // [docs:measurement_calibration]
    docs_snippets::region("measurement_calibration"); // docs:hide
    let calibrated = QuantumSystem::from_dict(&json!({
        "name": "transmon_surface17",
        "calibration": "transmon_surface17",
        "measurement_run": "2022-main",
    }))?;
    let calibration = calibrated
        .measurement_calibration()
        .ok_or("missing calibration")?;
    let charging_energy = calibration
        .entry(&["qudits", "D4", "ec"])
        .and_then(|entry| entry["value"].as_f64())
        .ok_or("missing charging energy")?;
    let idle_exchange = calibration.exchange_hz("X2-D4", None, None)?;
    let tuned_exchange = calibration.exchange_hz("X2-D4", None, 4.4e9)?;
    let idle_zz = calibration.idle_zz_hz("X2-D4")?;
    let flux = calibration.flux_for_detuning("D4", 500e6)?;
    let detuning = calibration.detuning_for_flux("X2", 0.25)?;
    println!("D4 charging energy: {:.3} MHz", charging_energy / 1e6);
    println!(
        "X2-D4 exchange: {:.3} MHz at idle, {:.3} MHz with D4 at 4.4 GHz",
        idle_exchange / 1e6,
        tuned_exchange / 1e6
    );
    println!("X2-D4 idle ZZ: {:.3} kHz", idle_zz / 1e3);
    println!("D4 flux for +500 MHz: {flux:.6}");
    println!("X2 detuning at 0.25 flux quanta: {:.3} MHz", detuning / 1e6);
    // [/docs:measurement_calibration]
    Ok(())
}
