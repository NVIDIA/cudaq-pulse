// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Example src/lib.rs for a precompiled browser recorder.

use std::cell::RefCell;

use cudaq_pulse::{self as pulse, Param};
use serde_json::{Value, json};

#[pulse::kernel]
fn recorded(duration: i64) {
    let amplitude = Param::<f64>::new(0, "amplitude");
    let width = Param::<i64>::new(1, "width_cycles");
    let mut first = drive_line(&runtime_qudit(0)?)?;
    let mut second = drive_line(&runtime_qudit(1)?)?;
    drive(&mut first, square(duration, amplitude.expr())?)?;
    wait(&mut second, 8)?;
    drive(&mut second, square(width.expr(), 0.25)?)?;
}

fn capture(duration: i32) -> Result<Value, String> {
    if !(1..=1024).contains(&duration) {
        return Err("Choose a pulse length of 1 to 1,024 cycles.".into());
    }
    let target = pulse::Target::from_json(include_str!("../target.json"))
        .map_err(|error| error.to_string())?;
    let kernel = recorded(&target, duration.into()).map_err(|error| error.to_string())?;
    let carriers: Vec<_> = (0..2)
        .map(|carrier| {
            json!({
                "frequency_hz": target.qudit_frequencies_hz()[carrier],
                "readout_frequency_hz": target.readout_frequencies_hz()[carrier],
                "drive_scale_rad_per_ns": 1.0,
                "level_count": 2,
            })
        })
        .collect();
    Ok(json!({
        "format": "cudaq-pulse.lab.rust-recorder/2",
        "schema_major": 1,
        "schema_minor": 1,
        "clock_ghz": target.clock_ghz(),
        "carriers": carriers,
        "qudit_count": kernel.qudit_count(),
        "slot_count": 2,
        "population_index": 3,
        "parameter_names": kernel.parameters().iter().map(|p| p.name.as_ref()).collect::<Vec<_>>(),
        "parameter_types": kernel.parameters().iter().map(|p| p.dtype.name()).collect::<Vec<_>>(),
        "parameter_defaults": [0.125, 6],
        "words": kernel.packed_words().iter().map(i64::to_string).collect::<Vec<_>>(),
    }))
}

thread_local! {
    static OUTPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Return the address in the high 32 bits and the byte length in the low 32 bits.
#[unsafe(no_mangle)]
pub extern "C" fn record_pulse(duration: i32) -> u64 {
    let response = match capture(duration) {
        Ok(recording) => json!({"result": recording}),
        Err(error) => json!({"error": error}),
    };
    OUTPUT.with_borrow_mut(|bytes| {
        bytes.clear();
        serde_json::to_writer(&mut *bytes, &response).expect("a JSON recording");
        ((bytes.as_ptr() as u64) << 32) | bytes.len() as u64
    })
}
