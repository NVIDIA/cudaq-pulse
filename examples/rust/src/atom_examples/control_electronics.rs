// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Schedule tweezers, two steered spots, a global laser, and a shared camera.

use std::fmt::Write;

use crate::{ExampleResult, electronics::scheduled_events};
use cudaq_pulse::{
    CompileError, CompileOptions, Error, Kernel, NS, Scheduled, SiteMove, Target, US, compile,
    export::ExportOptions,
};
use serde_json::Value;

const SPEED_UM_PER_US: f64 = 0.5;
const C6_HZ_UM6: f64 = 862.69e9;
const RABI_HZ: f64 = 1.0e6;

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

// [docs:electronics_program]
fn park_and_drive(target: &Target, sites: &[[f64; 2]]) -> ExampleResult<Scheduled> {
    let duration = distance(sites[0], sites[4]).max(distance(sites[1], sites[5])) / SPEED_UM_PER_US;
    let kernel = Kernel::new("park_and_drive", target, |builder| {
        let [a, b, c, d] = [
            builder.qudit(0)?,
            builder.qudit(1)?,
            builder.qudit(2)?,
            builder.qudit(3)?,
        ];
        let mut tweezers = builder.move_line(0)?;
        builder.move_qudits(
            &mut tweezers,
            &[
                SiteMove {
                    qudit: a,
                    source: Some(0),
                    destination: 4,
                },
                SiteMove {
                    qudit: b,
                    source: Some(1),
                    destination: 5,
                },
            ],
            US.checked_scale(duration)?,
        )?;

        let mut c_spot = builder.drive_line_named(&c, "steered2")?;
        let mut d_spot = builder.drive_line_named(&d, "steered3")?;
        builder.sync(&mut [
            (&mut tweezers).into(),
            (&mut c_spot).into(),
            (&mut d_spot).into(),
        ])?;
        let wave = builder.gaussian(800, 1.0, NS.checked_scale(100.0)?)?;
        builder.drive(&mut c_spot, wave)?;
        builder.drive(&mut d_spot, wave)?;

        let mut laser = builder.broadcast_drive_line(&[a, b, c, d])?;
        builder.sync(&mut [
            (&mut c_spot).into(),
            (&mut d_spot).into(),
            (&mut laser).into(),
        ])?;
        builder.drive(&mut laser, wave)?;
        let [mut a, mut b, mut c, mut d] = [
            builder.readout_line(&a)?,
            builder.readout_line(&b)?,
            builder.readout_line(&c)?,
            builder.readout_line(&d)?,
        ];
        builder.sync(&mut [
            (&mut laser).into(),
            (&mut a).into(),
            (&mut b).into(),
            (&mut c).into(),
            (&mut d).into(),
        ])?;
        let exposure = builder.square(10_000, 0.1)?;
        for line in [&mut a, &mut b, &mut c, &mut d] {
            builder.readout(line, exposure)?;
        }
        Ok(())
    })?;
    Ok(compile(&kernel, &CompileOptions::default())?.lower(&[])?)
}

// [/docs:electronics_program]

// [docs:electronics_limits]
pub fn reject_steep_pulse(target: &Target) -> ExampleResult<String> {
    let kernel = Kernel::new("too_steep", target, |builder| {
        let atoms = [
            builder.qudit(0)?,
            builder.qudit(1)?,
            builder.qudit(2)?,
            builder.qudit(3)?,
        ];
        let mut laser = builder.broadcast_drive_line(&atoms)?;
        let pulse = builder.square(500, 1.0)?;
        builder.drive(&mut laser, pulse)
    })?;
    let Err(CompileError::Native {
        error: Error::ControllerLimit { violations },
        ..
    }) = compile(&kernel, &CompileOptions::default())
    else {
        return Err("the square should exceed the laser's slew limit".into());
    };
    let mut output = String::from("the program does not fit the control system:\n");
    for message in violations {
        writeln!(output, "  {message}")?;
    }
    Ok(output)
}
// [/docs:electronics_limits]

// [docs:electronics_export]
fn spots_then_laser(target: &Target) -> ExampleResult<Value> {
    let kernel = Kernel::new("spots_then_laser", target, |builder| {
        let [a, b, c, d] = [
            builder.qudit(0)?,
            builder.qudit(1)?,
            builder.qudit(2)?,
            builder.qudit(3)?,
        ];
        let mut spot = builder.drive_line_named(&c, "steered2")?;
        let wave = builder.gaussian(800, 1.0, NS.checked_scale(100.0)?)?;
        builder.drive(&mut spot, wave)?;
        let mut laser = builder.broadcast_drive_line(&[a, b, c, d])?;
        builder.sync(&mut [(&mut spot).into(), (&mut laser).into()])?;
        builder.drive(&mut laser, wave)?;
        let [mut a, mut b, mut c, mut d] = [
            builder.readout_line(&a)?,
            builder.readout_line(&b)?,
            builder.readout_line(&c)?,
            builder.readout_line(&d)?,
        ];
        builder.sync(&mut [
            (&mut laser).into(),
            (&mut a).into(),
            (&mut b).into(),
            (&mut c).into(),
            (&mut d).into(),
        ])?;
        let exposure = builder.square(10_000, 0.1)?;
        for line in [&mut a, &mut b, &mut c, &mut d] {
            builder.readout(line, exposure)?;
        }
        Ok(())
    })?;
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let exported = scheduled.export_v1(&ExportOptions::new("atom-row", target), None)?;
    Ok(serde_json::from_slice(&exported)?)
}

// [/docs:electronics_export]

pub fn load() -> ExampleResult<(Target, Value)> {
    let source = include_str!("../../targets/neutral_atom_control_electronics.json");
    Ok((Target::from_json(source)?, serde_json::from_str(source)?))
}

pub fn wiring(fixture: &Value) -> ExampleResult<String> {
    let controller = &fixture["control_system"]["controllers"][0]["limits"];
    let drives = controller["drive_lines"]
        .as_array()
        .ok_or("missing drive lines")?;
    let limit = drives[0]["max_slew_per_ns"]
        .as_f64()
        .ok_or("missing laser slew limit")?;
    assert_eq!(drives[0]["qudits"], serde_json::json!([0, 1, 2, 3]));
    assert_eq!(drives[0]["broadcast"], true);
    assert_eq!(controller["feedback_latency_cycles"], 1_000_000);
    let mut output = String::new();
    write!(
        output,
        "(DriveLine({:?}, broadcast=True, name='rydberg', max_slew_per_ns={limit})",
        [0, 1, 2, 3]
    )?;
    for entry in &drives[1..] {
        let name = entry["name"].as_str().ok_or("unnamed spot")?;
        writeln!(output, ", DriveLine({}, name='{name}')", entry["qudit"])?;
    }
    output.retain(|ch| ch != '\n');
    writeln!(output, ")")?;

    Ok(output)
}

pub fn scheduled_program(target: &Target, fixture: &Value) -> ExampleResult<String> {
    let sites: Vec<[f64; 2]> = serde_json::from_value(fixture["sites"].clone())?;
    let scheduled = park_and_drive(target, &sites)?;
    let events = scheduled_events(&scheduled)?;
    assert_eq!(events[0].start, 40_000);
    assert_eq!(scheduled.duration_cycles()?, 51_600);
    let mut output = String::new();
    writeln!(
        output,
        "{:8} {:>5} {:>7} {:>7}",
        "kind", "qudit", "start", "length"
    )?;
    for event in events {
        writeln!(
            output,
            "{:8} {:>5} {:>7} {:>7}",
            event.kind,
            event.qudit,
            event.start,
            event.end - event.start
        )?;
    }
    writeln!(
        output,
        "total: {:.1} us",
        scheduled.duration()?.as_nanoseconds() / 1000.0
    )?;
    let interaction = |left, right| C6_HZ_UM6 / distance(sites[left], sites[right]).powi(6);
    let before = interaction(1, 2);
    let after = interaction(5, 2);
    let parked = interaction(4, 5);
    assert!(after < 0.1 * RABI_HZ && before > RABI_HZ && parked > RABI_HZ);
    writeln!(
        output,
        "b and c: {:.1} MHz in the row, {:.1} kHz parked",
        before / 1e6,
        after / 1e3
    )?;
    writeln!(output, "a and b, parked: {:.1} MHz", parked / 1e6)?;
    Ok(output)
}

pub fn exported_program(target: &Target) -> ExampleResult<String> {
    let flat = spots_then_laser(target)?;
    let mut output = String::new();
    let lines = flat["lines"].as_array().ok_or("missing exported lines")?;
    assert_eq!(lines[1]["qudits"], serde_json::json!([0, 1, 2, 3]));
    assert_eq!(lines[1]["broadcast"], true);
    for line in lines {
        let role = line["role"].as_str().ok_or("missing exported role")?;
        let members = line.get("qudits").and_then(Value::as_array).map_or_else(
            || vec![line["qudit"].as_i64().unwrap()],
            |members| members.iter().map(|v| v.as_i64().unwrap()).collect(),
        );
        write!(
            output,
            "line {}: {role:7} reaches {members:?}",
            line["line"]
        )?;
        if line["broadcast"] == true {
            write!(output, ", broadcast")?;
        } else if role == "readout" {
            write!(output, ", the tone of atom {}", line["qudit"])?;
        }
        writeln!(output)?;
    }
    writeln!(
        output,
        "{:8} {:>4} {:>6} {:>6}",
        "kind", "line", "start", "length"
    )?;
    let events = flat["events"].as_array().ok_or("missing exported events")?;
    for event in events {
        let kind = event["kind"].as_str().ok_or("missing event kind")?;
        if matches!(kind, "drive" | "readout") {
            let line = event["line"].as_i64().ok_or("missing event line")?;
            let start = event["start_cycles"]
                .as_i64()
                .ok_or("missing event start")?;
            let duration = event["duration_cycles"]
                .as_i64()
                .ok_or("missing event duration")?;
            writeln!(output, "{kind:8} {line:>4} {start:>6} {duration:>6}")?;
        }
    }
    Ok(output)
}
