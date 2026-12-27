// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Schedule prepare-zero, syndrome extraction and final measurement gadgets.

use std::f64::consts::FRAC_PI_2;

use cudaq_pulse::{
    BuildResult, CompileOptions, DriveCalibration, DriveLine, EventKind, Gate, Line, LoopMode,
    Measurement, NS, ReadoutCalibration, ReadoutLine, Target, Time, compile, kernel,
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};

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

#[kernel(helper)]
fn qudit_control(index: i64) -> BuildResult<QuditControl> {
    let qudit = qudit(index)?;
    let drive = drive_line(&qudit)?;
    let readout = readout_line(&qudit)?;
    Ok(QuditControl {
        flip: drive_calibration(&drive, Gate::X, [0, 1])?,
        half: drive_calibration(&drive, Gate::X90, [0, 1])?,
        measure: readout_calibration(&readout, [0, 1])?,
        drive,
        readout,
    })
}

#[kernel(helper)]
fn quarter_turn(control: &mut QuditControl, sign: f64) -> BuildResult<()> {
    let tone = control.drive.tone();
    shift_phase(tone, -sign * FRAC_PI_2)?;
    drive_calibrated(&mut control.drive, control.half)?;
    shift_phase(tone, sign * FRAC_PI_2)
}

#[kernel(helper)]
fn measure(control: &mut QuditControl) -> BuildResult<Measurement> {
    sync(&mut control.drive, &mut control.readout)?;
    let outcome = readout_calibrated(&mut control.readout, control.measure)?;
    sync(&mut control.drive, &mut control.readout)?;
    Ok(outcome)
}

#[kernel(helper)]
fn reset(control: &mut QuditControl) -> BuildResult<()> {
    let excited = inline(measure(control))?;
    if excited {
        drive_calibrated(&mut control.drive, control.flip)?;
    }
    Ok(())
}

#[kernel(helper)]
fn barrier(controls: &mut [QuditControl]) -> BuildResult<()> {
    let mut lines = Vec::with_capacity(controls.len() * 2);
    for control in controls {
        lines.push(Line::from(&mut control.drive));
        lines.push(Line::from(&mut control.readout));
    }
    sync(&mut lines)
}

#[kernel(helper)]
fn reset_all(controls: &mut [QuditControl], which: std::ops::Range<usize>) -> BuildResult<()> {
    for index in which {
        inline(reset(&mut controls[index]))?;
    }
    inline(barrier(controls))
}

#[kernel(helper)]
fn extract(controls: &mut [QuditControl], cz_slot: &Time) -> BuildResult<()> {
    for index in AUXILIARIES {
        let sign = if X_AUXILIARIES.contains(&index) {
            1.0
        } else {
            -1.0
        };
        inline(quarter_turn(&mut controls[index], sign))?;
    }
    for layer in &LAYERS {
        for &index in layer.turn_in {
            inline(quarter_turn(&mut controls[index], -1.0))?;
        }
        inline(barrier(controls))?;
        for (auxiliary, data) in layer.pairs {
            let (first, second) = controls.split_at_mut(auxiliary);
            let auxiliary_line = &mut second[0].drive;
            let data_line = &mut first[data].drive;
            sync(&mut *auxiliary_line, &mut *data_line)?;
            wait(auxiliary_line, cz_slot.clone())?;
            wait(data_line, cz_slot.clone())?;
        }
        inline(barrier(controls))?;
        for &index in layer.turn_out {
            inline(quarter_turn(&mut controls[index], 1.0))?;
        }
    }
    for index in AUXILIARIES {
        let sign = if X_AUXILIARIES.contains(&index) {
            -1.0
        } else {
            1.0
        };
        inline(quarter_turn(&mut controls[index], sign))?;
    }
    inline(barrier(controls))?;
    for index in AUXILIARIES {
        inline(measure(&mut controls[index]))?;
    }
    inline(barrier(controls))
}

#[kernel(helper)]
fn syndrome_extraction(controls: &mut [QuditControl], cz_slot: &Time) -> BuildResult<()> {
    inline(reset_all(controls, AUXILIARIES))?;
    inline(extract(controls, cz_slot))
}

#[kernel]
fn memory(rounds: i64) -> BuildResult<()> {
    let mut controls = Vec::with_capacity(LABELS.len());
    for index in 0..LABELS.len() {
        controls.push(inline(qudit_control(index as i64))?);
    }
    let cz_slot = NS.checked_scale(98.0)?;

    // Prepare zero, then extract the first syndrome.
    inline(reset_all(&mut controls, 0..17))?;
    inline(extract(&mut controls, &cz_slot))?;
    if rounds > 2 {
        repeat(0..rounds - 2, LoopMode::Recorded, {
            inline(syndrome_extraction(&mut controls, &cz_slot))?;
        })?;
    }
    // Extract the final syndrome before reading out the data in Z.
    inline(syndrome_extraction(&mut controls, &cz_slot))?;
    for index in DATA {
        inline(measure(&mut controls[index]))?;
    }
    Ok(())
}

fn check_memory(target: &Target, rounds: i64, expected_ns: i64) -> ExampleResult {
    let options = CompileOptions {
        passes: &[],
        check_program_limits: false,
        ..CompileOptions::default()
    };
    let scheduled = compile(&memory(target, rounds)?, &options)?.lower(&[])?;
    let events = scheduled.events(10_000)?;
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
        check_memory(&target, rounds, duration_ns)?;
    }
    Ok(())
}
