// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildError, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, IrLevel, Kernel, KernelBuilder, NS, compile, system::QuantumSystem,
};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut declarations = KernelBuilder::new(2.0)?;

    // [docs:declare]
    docs_snippets::region("declare"); // docs:hide
    let mut decode = ClassicalFunction::new("decode__1", 4500.0);
    decode.minimum_ns = 3000.0;
    decode.nominal_ns = 3500.0;
    decode.link = 0; // gpu
    decode.args = vec![ClassicalType::Bits(1)];
    decode.results = vec![ClassicalType::Bits(1)];
    declarations.declare_classical(&decode)?;
    // [/docs:declare]

    // [docs:variable_signature]
    docs_snippets::region("variable_signature"); // docs:hide
    for length in [1, 3] {
        let mut flip = ClassicalFunction::new(format!("flip__{length}"), 100.0);
        flip.args = vec![ClassicalType::Bits(length)];
        flip.results = vec![ClassicalType::Bits(length)];
        declarations.declare_classical(&flip)?;
    }
    // [/docs:variable_signature]

    // [docs:fixed_signature]
    docs_snippets::region("fixed_signature"); // docs:hide
    let mut frozen = ClassicalFunction::new("frozen", 4500.0);
    frozen.link = 0; // gpu
    frozen.args = vec![ClassicalType::Bits(24), ClassicalType::I32Array(4)];
    frozen.results = vec![ClassicalType::Bits(4)];
    declarations.declare_classical(&frozen)?;
    // [/docs:fixed_signature]

    // [docs:external]
    docs_snippets::region("external"); // docs:hide
    let mut table = ClassicalFunction::new("table", 50.0);
    table.link = 2; // feedback
    table.args = vec![ClassicalType::Bits(3)];
    table.results = vec![ClassicalType::F64];
    declarations.declare_classical(&table)?;

    let mut decode_six = ClassicalFunction::new("decode__6", 4500.0);
    decode_six.link = 0; // gpu
    decode_six.args = vec![ClassicalType::Bits(6)];
    decode_six.results = vec![ClassicalType::F64, ClassicalType::Bits(2)];
    declarations.declare_classical(&decode_six)?;

    let mut echo = ClassicalFunction::new("echo__6", 4500.0);
    echo.link = 0; // gpu
    echo.args = vec![ClassicalType::Bits(6)];
    echo.results = vec![ClassicalType::Bits(6)];
    declarations.declare_classical(&echo)?;
    // [/docs:external]

    // [docs:deadline]
    docs_snippets::region("deadline"); // docs:hide
    let mut correct = ClassicalFunction::new("correct", 800.0);
    correct.reaction_deadline_ns = Some(1500.0);
    correct.link = 2; // feedback
    correct.args = vec![ClassicalType::Bits(8)];
    correct.results = vec![ClassicalType::Bits(8)];
    declarations.declare_classical(&correct)?;
    // [/docs:deadline]
    assert!(!declarations.words()?.is_empty());

    // [docs:links]
    docs_snippets::region("links"); // docs:hide
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "classical-links",
        "clock_ghz": 2.0,
        "qudits": [{
            "index": 0, "frequency_hz": 5.0e9, "anharmonicity_hz": -200.0e6,
            "t1_us": 0.0, "t2_star_us": 0.0,
        }],
        "control_system": {
            "links": {
                "gpu": {"fixed_ns": 100.0, "bytes_per_ns": 10.0, "feedback_ns": 50.0},
                "controller": {"fixed_ns": 4.0, "feedback_ns": 8.0, "slots": 4},
            },
        },
    }))?;
    let target = system.target()?;
    // [/docs:links]
    // The target assigns indices to its named links.
    let target_json: serde_json::Value = serde_json::from_str(&target.canonical_json())?;
    let links = target_json["control_system"]["links"]
        .as_array()
        .ok_or("no links")?;
    decode.link = u32::try_from(
        links
            .iter()
            .position(|link| link["name"] == "gpu")
            .ok_or("no gpu link")?,
    )?;

    // [docs:feed_forward]
    docs_snippets::region("feed_forward"); // docs:hide
    let kernel = Kernel::new("feed_forward", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let probe = builder.square(NS.checked_scale(500.0)?, 0.05)?;
        let measurement = builder.readout(&mut readout, probe)?;
        let mut submitted = builder
            .submit_classical(&decode, &[ClassicalArgument::Measurements(&[measurement])])?;
        let reply = builder.wait_classical(&mut submitted, Some(4000.0))?;
        let (Some(in_time), [ClassicalAnswer::Bit(correction)]) =
            (reply.in_time, reply.answers.as_slice())
        else {
            return Err(BuildError::InvalidInput(
                "expected one correction and a timeout flag",
            ));
        };
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let flip = builder.square(NS.checked_scale(20.0)?, 0.16)?;
        builder.if_(in_time, |builder, arrived| {
            if arrived {
                builder.if_(*correction, |builder, flip_needed| {
                    if flip_needed {
                        builder.drive(&mut drive, flip)?;
                    }
                    Ok(())
                })
            } else {
                builder.if_(measurement, |builder, excited| {
                    if excited {
                        builder.drive(&mut drive, flip)?;
                    }
                    Ok(())
                })
            }
        })
    })?;
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    // [/docs:feed_forward]
    let ir = scheduled.mlir(IrLevel::Pulse)?;
    assert!(ir.contains("classical.submit"));
    assert!(ir.contains("classical.wait"));

    // [docs:variable_wait]
    docs_snippets::region("variable_wait"); // docs:hide
    let mut update = ClassicalFunction::new("update_t1__1", 200.0);
    update.args = vec![
        ClassicalType::Bits(1),
        ClassicalType::F64,
        ClassicalType::F64,
        ClassicalType::F64,
    ];
    update.results = vec![ClassicalType::F64; 3];
    let wait = Kernel::new("bounded_wait", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let probe = builder.square(NS.checked_scale(500.0)?, 0.05)?;
        let measurement = builder.readout(&mut readout, probe)?;
        let mut submitted = builder.submit_classical(
            &update,
            &[
                ClassicalArgument::Measurements(&[measurement]),
                ClassicalArgument::Numbers(&[1.0.into()]),
                ClassicalArgument::Numbers(&[1.0.into()]),
                ClassicalArgument::Numbers(&[2000.0.into()]),
            ],
        )?;
        let reply = builder.wait_classical(&mut submitted, None)?;
        let [_, _, ClassicalAnswer::Number(tau_ns)] = reply.answers.as_slice() else {
            return Err(BuildError::InvalidInput("expected a wait duration"));
        };
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let clock = target.clock_ghz();
        builder.variable_wait(&mut drive, tau_ns.clone() * clock, 200, Some(40_000))
    })?;
    let scheduled = compile(&wait, &CompileOptions::default())?.lower(&[])?;
    // [/docs:variable_wait]
    assert!(
        scheduled
            .mlir(IrLevel::Pulse)?
            .contains("pulse.variable_wait")
    );
    Ok(())
}
