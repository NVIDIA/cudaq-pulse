// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Schedule prepare-zero, syndrome extraction and final measurement gadgets.

use std::f64::consts::FRAC_PI_2;

use cudaq_pulse::{
    BuildResult, DriveCalibration, DriveLine, EventKind, Gate, KernelBuilder, Line, Measurement,
    NS, ReadoutCalibration, ReadoutLine, Target, Time,
};
use cudaq_pulse_examples::{ExampleResult, schedule, transmon_target};

const LABELS: [&str; 17] = [
    "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "X1", "X2", "X3", "X4", "Z1", "Z2", "Z3",
    "Z4",
];
const DATA: std::ops::Range<usize> = 0..9;
const AUXILIARIES: std::ops::Range<usize> = 9..17;
const X_AUXILIARIES: std::ops::Range<usize> = 9..13;

struct Layer {
    pairs: [(usize, usize); 6],
    turn_in: &'static [usize],
    turn_out: &'static [usize],
}

// Interleave the X and Z checks on the transmon_surface17 lattice.
const LAYERS: [Layer; 4] = [
    Layer {
        pairs: [(9, 1), (10, 3), (11, 7), (14, 6), (15, 4), (16, 8)],
        turn_in: &[1, 3, 7],
        turn_out: &[1, 3, 7],
    },
    Layer {
        pairs: [(9, 2), (10, 4), (11, 8), (14, 3), (15, 1), (16, 5)],
        turn_in: &[2, 4, 8],
        turn_out: &[2, 8],
    },
    Layer {
        pairs: [(10, 0), (11, 4), (12, 6), (13, 3), (14, 7), (15, 5)],
        turn_in: &[0, 6],
        turn_out: &[0, 4, 6],
    },
    Layer {
        pairs: [(10, 1), (11, 5), (12, 7), (13, 0), (14, 4), (15, 2)],
        turn_in: &[1, 5, 7],
        turn_out: &[1, 5, 7],
    },
];

struct QuditControl {
    drive: DriveLine,
    readout: ReadoutLine,
    flip: DriveCalibration,
    half: DriveCalibration,
    measure: ReadoutCalibration,
}

impl QuditControl {
    fn new(kernel: &mut KernelBuilder<'_>, index: i64) -> BuildResult<Self> {
        let qudit = kernel.qudit(index)?;
        let drive = kernel.drive_line(&qudit)?;
        let readout = kernel.readout_line(&qudit)?;
        Ok(Self {
            flip: drive.calibration(kernel, Gate::X, [0, 1])?,
            half: drive.calibration(kernel, Gate::X90, [0, 1])?,
            measure: readout.calibration(kernel, [0, 1])?,
            drive,
            readout,
        })
    }

    fn quarter_turn(&mut self, kernel: &mut KernelBuilder<'_>, sign: f64) -> BuildResult<()> {
        let tone = self.drive.tone();
        kernel.shift_phase(tone, -sign * FRAC_PI_2)?;
        kernel.drive_calibrated(&mut self.drive, self.half)?;
        kernel.shift_phase(tone, sign * FRAC_PI_2)
    }

    fn measure(&mut self, kernel: &mut KernelBuilder<'_>) -> BuildResult<Measurement> {
        kernel.sync(&mut [(&mut self.drive).into(), (&mut self.readout).into()])?;
        let outcome = kernel.readout_calibrated(&mut self.readout, self.measure)?;
        kernel.sync(&mut [(&mut self.drive).into(), (&mut self.readout).into()])?;
        Ok(outcome)
    }

    fn reset(&mut self, kernel: &mut KernelBuilder<'_>) -> BuildResult<()> {
        let outcome = self.measure(kernel)?;
        kernel.if_(outcome, |kernel, excited| {
            if excited {
                kernel.drive_calibrated(&mut self.drive, self.flip)?;
            }
            Ok(())
        })
    }
}

fn barrier(kernel: &mut KernelBuilder<'_>, controls: &mut [QuditControl]) -> BuildResult<()> {
    let mut lines = Vec::with_capacity(controls.len() * 2);
    for control in controls {
        lines.push(Line::from(&mut control.drive));
        lines.push(Line::from(&mut control.readout));
    }
    kernel.sync(&mut lines)
}

fn reset_all(
    kernel: &mut KernelBuilder<'_>,
    controls: &mut [QuditControl],
    which: std::ops::Range<usize>,
) -> BuildResult<()> {
    for index in which {
        controls[index].reset(kernel)?;
    }
    barrier(kernel, controls)
}

fn extract(
    kernel: &mut KernelBuilder<'_>,
    controls: &mut [QuditControl],
    cz_slot: &Time,
) -> BuildResult<()> {
    for index in AUXILIARIES {
        let sign = if X_AUXILIARIES.contains(&index) {
            1.0
        } else {
            -1.0
        };
        controls[index].quarter_turn(kernel, sign)?;
    }
    for layer in &LAYERS {
        for &index in layer.turn_in {
            controls[index].quarter_turn(kernel, -1.0)?;
        }
        barrier(kernel, controls)?;
        for (auxiliary, data) in layer.pairs {
            let (first, second) = controls.split_at_mut(auxiliary);
            let auxiliary_line = &mut second[0].drive;
            let data_line = &mut first[data].drive;
            kernel.sync(&mut [(&mut *auxiliary_line).into(), (&mut *data_line).into()])?;
            kernel.wait(auxiliary_line, cz_slot.clone())?;
            kernel.wait(data_line, cz_slot.clone())?;
        }
        barrier(kernel, controls)?;
        for &index in layer.turn_out {
            controls[index].quarter_turn(kernel, 1.0)?;
        }
    }
    for index in AUXILIARIES {
        let sign = if X_AUXILIARIES.contains(&index) {
            -1.0
        } else {
            1.0
        };
        controls[index].quarter_turn(kernel, sign)?;
    }
    barrier(kernel, controls)?;
    for index in AUXILIARIES {
        controls[index].measure(kernel)?;
    }
    barrier(kernel, controls)
}

fn syndrome_extraction(
    kernel: &mut KernelBuilder<'_>,
    controls: &mut [QuditControl],
    cz_slot: &Time,
) -> BuildResult<()> {
    reset_all(kernel, controls, AUXILIARIES)?;
    extract(kernel, controls, cz_slot)
}

fn memory(target: &Target, rounds: i64, expected_ns: i64) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let mut controls = (0..17)
        .map(|index| QuditControl::new(&mut kernel, index))
        .collect::<BuildResult<Vec<_>>>()?;
    let cz_slot = NS.checked_scale(98.0)?;

    // Prepare zero, then extract the first syndrome.
    reset_all(&mut kernel, &mut controls, 0..17)?;
    extract(&mut kernel, &mut controls, &cz_slot)?;
    if rounds > 2 {
        kernel.repeat(0, rounds - 2, 1, |kernel| {
            syndrome_extraction(kernel, &mut controls, &cz_slot)
        })?;
    }
    // Extract the final syndrome before reading out the data in Z.
    syndrome_extraction(&mut kernel, &mut controls, &cz_slot)?;
    for index in DATA {
        controls[index].measure(&mut kernel)?;
    }

    let module = schedule(target, &kernel, "memory", &[])?;
    let events = module.events(10_000)?;
    let mut makespan = 0;
    let mut measurements = 0;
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
            if kind == "readout" {
                measurements += 1;
            }
        }
    }
    assert_eq!(makespan, expected_ns * 2);
    assert_eq!(measurements, 50 + (rounds - 2) * 16);
    println!("rounds = {rounds}: {expected_ns} ns, {measurements} measurements");
    Ok(())
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    for (index, layer) in LAYERS.iter().enumerate() {
        let pairs: Vec<_> = layer
            .pairs
            .iter()
            .map(|&(auxiliary, data)| format!("{}-{}", LABELS[auxiliary], LABELS[data]))
            .collect();
        println!("layer {}: {}", index + 1, pairs.join(", "));
    }
    for (rounds, duration_ns) in [(2, 2_464), (3, 3_496), (10, 10_720)] {
        memory(&target, rounds, duration_ns)?;
    }
    Ok(())
}
