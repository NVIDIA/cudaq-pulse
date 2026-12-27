// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-cycle Surface-17 patch kernels for verifying idle placement.

use cudaq_pulse::{
    BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    DriveLine, Line, Measurement, ReadoutLine, Target, kernel, system::QuantumSystem,
};
use serde_json::json;

const AUXILIARIES: std::ops::Range<usize> = 9..17;
const LAYERS: [[(usize, usize); 6]; 4] = [
    [(9, 1), (10, 3), (11, 7), (14, 6), (15, 4), (16, 8)],
    [(9, 2), (10, 4), (11, 8), (14, 3), (15, 1), (16, 5)],
    [(10, 0), (11, 4), (12, 6), (13, 3), (14, 7), (15, 5)],
    [(10, 1), (11, 5), (12, 7), (13, 0), (14, 4), (15, 2)],
];
pub const ROUND: i64 = 1824;
pub const HOLD: i64 = 2 * ROUND + 1000;

pub fn target() -> Result<Target, Box<dyn std::error::Error>> {
    let qudits: Vec<_> = (0..18)
        .map(|index| {
            json!({
                "index": index,
                "frequency_hz": 5.0e9 + 1.0e8 * f64::from(index),
                "anharmonicity_hz": -300e6,
                "t1_us": 50.0,
                "t2_star_us": 30.0,
            })
        })
        .collect();
    Ok(QuantumSystem::from_dict(&json!({
        "name": "ladder:18",
        "model": {"kind": "transmon"},
        "clock_ghz": 2.0,
        "qudits": qudits,
        "control_system": {"links": {"decoder": {"fixed_ns": 100, "feedback_ns": 50}}},
    }))?
    .target()?)
}

#[kernel(helper)]
pub fn patch_lines() -> BuildResult<(Vec<DriveLine>, Vec<ReadoutLine>)> {
    let mut drives = Vec::with_capacity(17);
    let mut readouts = Vec::with_capacity(17);
    for index in 0..17 {
        let qudit = qudit(index)?;
        drives.push(drive_line(&qudit)?);
        readouts.push(readout_line(&qudit)?);
    }
    Ok((drives, readouts))
}

#[kernel(helper)]
pub fn patch_barrier(drives: &mut [DriveLine], readouts: &mut [ReadoutLine]) -> BuildResult<()> {
    let mut lines: Vec<_> = drives.iter_mut().map(Line::from).collect();
    lines.extend(readouts.iter_mut().map(Line::from));
    sync(&mut lines)
}

#[kernel(helper)]
fn extract(
    drives: &mut [DriveLine],
    readouts: &mut [ReadoutLine],
) -> BuildResult<Vec<Measurement>> {
    let probe = square(400, 0.05)?;
    let flip = square(80, 0.2)?;
    let turn = square(80, 0.1)?;
    for index in AUXILIARIES {
        sync(&mut drives[index], &mut readouts[index])?;
        let excited = readout(&mut readouts[index], probe)?;
        sync(&mut drives[index], &mut readouts[index])?;
        if excited {
            drive(&mut drives[index], flip)?;
        }
    }
    inline(patch_barrier(drives, readouts))?;
    for index in AUXILIARIES {
        drive(&mut drives[index], turn)?;
    }
    for layer in LAYERS {
        inline(patch_barrier(drives, readouts))?;
        for (auxiliary, data) in layer {
            let (before_auxiliary, from_auxiliary) = drives.split_at_mut(auxiliary);
            let data_line = &mut before_auxiliary[data];
            let auxiliary_line = &mut from_auxiliary[0];
            sync(&mut *auxiliary_line, &mut *data_line)?;
            wait(&mut *auxiliary_line, 196)?;
            wait(&mut *data_line, 196)?;
        }
    }
    inline(patch_barrier(drives, readouts))?;
    for index in AUXILIARIES {
        drive(&mut drives[index], turn)?;
    }
    inline(patch_barrier(drives, readouts))?;
    let mut syndrome = Vec::with_capacity(8);
    for line in &mut readouts[AUXILIARIES] {
        syndrome.push(readout(line, probe)?);
    }
    inline(patch_barrier(drives, readouts))?;
    Ok(syndrome)
}

#[kernel(helper)]
pub fn enqueue_round(
    drives: &mut [DriveLine],
    readouts: &mut [ReadoutLine],
    enqueue: &ClassicalFunction,
) -> BuildResult<()> {
    let syndrome = inline(extract(drives, readouts))?;
    submit_classical(enqueue, &[ClassicalArgument::Measurements(&syndrome)])?;
    Ok(())
}

#[kernel]
pub fn held_by_neighbour(enqueue: &ClassicalFunction, inserted_rounds: i64) -> BuildResult<()> {
    let (mut drives, mut readouts) = inline(patch_lines())?;
    let other = qudit(17)?;
    let mut neighbour = drive_line(&other)?;
    inline(patch_barrier(&mut drives, &mut readouts))?;
    inline(enqueue_round(&mut drives, &mut readouts, enqueue))?;
    sync(&mut drives[0], &mut neighbour)?;
    for _ in 0..inserted_rounds {
        inline(enqueue_round(&mut drives, &mut readouts, enqueue))?;
    }
    drive(&mut neighbour, square(HOLD, 0.01)?)?;
    {
        let mut lines: Vec<_> = drives.iter_mut().map(Line::from).collect();
        lines.extend(readouts.iter_mut().map(Line::from));
        lines.push(Line::from(&mut neighbour));
        sync(&mut lines)?;
    }
    inline(enqueue_round(&mut drives, &mut readouts, enqueue))
}

#[kernel]
pub fn held_by_answer(
    decode: &ClassicalFunction,
    enqueue: &ClassicalFunction,
    inserted_rounds: i64,
) -> BuildResult<()> {
    let (mut drives, mut readouts) = inline(patch_lines())?;
    inline(patch_barrier(&mut drives, &mut readouts))?;
    let syndrome = inline(extract(&mut drives, &mut readouts))?;
    let mut pending = submit_classical(decode, &[ClassicalArgument::Measurements(&syndrome)])?;
    let fix = wait_classical(&mut pending, None)?;
    inline(patch_barrier(&mut drives, &mut readouts))?;
    for _ in 0..inserted_rounds {
        inline(enqueue_round(&mut drives, &mut readouts, enqueue))?;
    }
    let [ClassicalAnswer::Bit(correction)] = fix.answers.as_slice() else {
        return Err(BuildError::InvalidInput(
            "the decoder must return one correction bit",
        ));
    };
    let correction = *correction;
    if correction {
        drive(&mut drives[0], square(80, 0.2)?)?;
    }
    inline(patch_barrier(&mut drives, &mut readouts))?;
    inline(enqueue_round(&mut drives, &mut readouts, enqueue))
}

#[kernel]
pub fn extraction_fill(enqueue: &ClassicalFunction, carrier: i64, window: i64) -> BuildResult<()> {
    assert_eq!(carrier, 0);
    let (mut drives, mut readouts) = inline(patch_lines())?;
    inline(patch_barrier(&mut drives, &mut readouts))?;
    for _ in 0..window / ROUND {
        inline(enqueue_round(&mut drives, &mut readouts, enqueue))?;
    }
    Ok(())
}

pub fn enqueue_function() -> ClassicalFunction {
    let mut enqueue = ClassicalFunction::new("enqueue", 0.0);
    enqueue.args = vec![ClassicalType::Bits(8)];
    enqueue
}
