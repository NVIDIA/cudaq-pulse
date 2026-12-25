// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Time one surface-code cycle using calibrated transmon pulses and CZ slots.

use cudaq_pulse::{BuildResult, DriveLine, EventKind, Gate, KernelBuilder, NS};
use cudaq_pulse_examples::{ExampleResult, schedule, transmon_target};

const LABELS: [&str; 17] = [
    "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "X1", "X2", "X3", "X4", "Z1", "Z2", "Z3",
    "Z4",
];

// Auxiliary, data pairs from the transmon_surface17 CZ schedule.
const CZ_LAYERS: [[(usize, usize); 3]; 8] = [
    [(13, 0), (14, 4), (15, 2)],
    [(13, 3), (14, 7), (15, 4)],
    [(14, 3), (15, 1), (16, 5)],
    [(14, 6), (15, 5), (16, 8)],
    [(10, 0), (11, 4), (12, 6)],
    [(10, 1), (11, 5), (12, 7)],
    [(9, 2), (10, 4), (11, 8)],
    [(9, 1), (10, 3), (11, 7)],
];

fn barrier(kernel: &mut KernelBuilder<'_>, drives: &mut [DriveLine]) -> BuildResult<()> {
    let mut lines: Vec<_> = drives.iter_mut().map(Into::into).collect();
    kernel.sync(&mut lines)
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let mut kernel = KernelBuilder::for_target(&target);
    let mut lines = Vec::new();
    let mut pi = Vec::new();
    let mut half_pi = Vec::new();
    for index in 0..17 {
        let qudit = kernel.qudit(index)?;
        let line = kernel.drive_line(&qudit)?;
        pi.push(line.calibration(&kernel, Gate::X, [0, 1])?);
        half_pi.push(line.calibration(&kernel, Gate::X90, [0, 1])?);
        lines.push(line);
    }

    for (index, layer) in CZ_LAYERS.iter().enumerate() {
        let pairs: Vec<_> = layer
            .iter()
            .map(|&(aux, data)| format!("{}-{}", LABELS[aux], LABELS[data]))
            .collect();
        println!("CZ step {}: {}", index + 1, pairs.join(", "));
    }

    let cz_slot = NS.checked_scale(98.0)?;
    let data = 0..9;
    for (auxiliaries, basis_change, steps) in [(13..17, 0..0, 0..4), (9..13, 0..9, 4..8)] {
        for index in auxiliaries.clone().chain(basis_change.clone()) {
            kernel.drive_calibrated(&mut lines[index], half_pi[index])?;
        }
        for (slot, layer) in CZ_LAYERS[steps].iter().enumerate() {
            barrier(&mut kernel, &mut lines)?;
            // The calibration reserves each flux CZ's 98 ns slot.
            for &(aux, data) in layer {
                kernel.wait(&mut lines[aux], cz_slot.clone())?;
                kernel.wait(&mut lines[data], cz_slot.clone())?;
            }
            if slot == 1 {
                barrier(&mut kernel, &mut lines)?;
                for index in data.clone() {
                    kernel.drive_calibrated(&mut lines[index], pi[index])?;
                }
            }
        }
        barrier(&mut kernel, &mut lines)?;
        for index in auxiliaries.chain(basis_change) {
            kernel.drive_calibrated(&mut lines[index], half_pi[index])?;
        }
        barrier(&mut kernel, &mut lines)?;
    }

    let module = schedule(&target, &kernel, "surface_code_cycle", &[])?;
    let events = module.events(10_000)?;
    let mut makespan = 0;
    let mut calibrated_drives = 0;
    let mut cz_waits = 0;
    for event in events.root_events() {
        if let (
            EventKind::Timed {
                kind,
                duration_cycles: Some(duration),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            makespan = makespan.max(start + duration);
            if kind == "drive" {
                assert_eq!(*duration, 80);
                calibrated_drives += 1;
            }
            if kind == "wait" {
                assert_eq!(*duration, 196);
                cz_waits += 1;
            }
        }
    }
    assert_eq!(calibrated_drives, 52);
    assert_eq!(cz_waits, 48);
    assert_eq!(makespan, 2_048);
    println!(
        "\nCompiled and verified: total = {} ns, with 8 CZ steps of 98 ns and 6 single-qubit slots of 40 ns",
        makespan as f64 / target.clock_ghz(),
    );
    Ok(())
}
