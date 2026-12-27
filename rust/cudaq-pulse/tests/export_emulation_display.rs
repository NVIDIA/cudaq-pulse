// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, time::Duration};

use cudaq_pulse::{
    ClassicalFunction, ClassicalType, IrLevel,
    classical::emulation::{
        CallTrace, EmulationResult, InProcess, LinkSelector, Transport, UdpChannel,
    },
    controller::LinkUsage,
    export::{ControllerCall, EventKind},
    simulation::ClassicalHandler,
};
use serde_json::{Value, json};

fn golden() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/parity/export_emulation_display.json"
    ))
    .unwrap()
}

#[test]
fn exported_classical_call_timing_matches_python() {
    let expected = golden();
    for (name, row) in expected["classical call timing"].as_object().unwrap() {
        let call: ControllerCall = serde_json::from_value(row["call"].clone()).unwrap();
        assert_eq!(json!(call.hidden_cycles()), row["hidden_cycles"], "{name}");
        assert_eq!(json!(call.slack_cycles()), row["slack_cycles"], "{name}");
        assert_eq!(
            json!(call.deadline_slack_cycles()),
            row["deadline_slack_cycles"],
            "{name}"
        );
    }
}

#[test]
fn resolved_classical_function_display_matches_python() {
    let notify = ClassicalFunction::new("notify", 8.0);
    let mut mixed = ClassicalFunction::new("mix_µ", 100.0);
    mixed.link = 7;
    mixed.args = vec![
        ClassicalType::Bits(3),
        ClassicalType::I32Array(2),
        ClassicalType::Iq(1),
        ClassicalType::F64,
        ClassicalType::I64,
        ClassicalType::F64Array(2),
    ];
    mixed.results = vec![
        ClassicalType::F64,
        ClassicalType::I64,
        ClassicalType::Bits(1),
    ];

    let expected = golden();
    for (name, function) in [
        ("no request or response fields", notify),
        ("mixed fixed wire fields", mixed),
    ] {
        assert_eq!(
            function.to_string(),
            expected["classical declarations"][name].as_str().unwrap(),
            "{name}",
        );
    }
}

#[test]
fn export_names_match_python() {
    let expected = golden();
    let events = [
        ("PLAY", EventKind::Drive),
        ("READOUT", EventKind::Readout),
        ("WAIT", EventKind::Wait),
        ("SYNC", EventKind::Sync),
        ("LOOP", EventKind::Loop),
        ("CALL", EventKind::Call),
        ("ANSWER", EventKind::Answer),
        ("FRAME_UPDATE", EventKind::ToneUpdate),
    ];
    let event_names = expected["controller events"].as_object().unwrap();
    assert_eq!(events.len(), event_names.len());
    for (name, kind) in events {
        assert_eq!(kind.to_string(), event_names[name].as_str().unwrap());
        assert_eq!(
            serde_json::from_value::<EventKind>(event_names[name].clone()).unwrap(),
            kind
        );
    }

    let levels = [
        ("PULSE", IrLevel::Pulse),
        ("QOP", IrLevel::Qop),
        ("CUDM", IrLevel::Cudm),
        ("LLVM", IrLevel::Llvm),
    ];
    let level_names = expected["IR levels"].as_object().unwrap();
    assert_eq!(levels.len(), level_names.len());
    for (name, level) in levels {
        assert_eq!(level.to_string(), level_names[name].as_str().unwrap());
    }
}

#[test]
fn report_and_channel_display_match_python() {
    let numbered = LinkUsage {
        link: 3,
        name: None,
        controller: None,
        calls_per_shot: 0,
        busy_cycles: 0,
        peak_slots_used: 0,
        slots: 4,
        largest_message_bytes: 0,
        slot_bytes: 64,
        bytes_per_shot: 0,
        min_slack_cycles: None,
    };
    let named = LinkUsage {
        name: Some("log \"écho's\"\\\t".into()),
        controller: Some(1),
        calls_per_shot: 2,
        busy_cycles: 16,
        peak_slots_used: 1,
        largest_message_bytes: 64,
        slot_bytes: 128,
        bytes_per_shot: 110,
        min_slack_cycles: Some(12),
        ..numbered.clone()
    };
    assert_eq!(numbered.selector(), LinkSelector::Id(3));
    assert_eq!(named.selector(), LinkSelector::Name("log \"écho's\"\\\t"));
    assert_eq!(numbered.controller, None);
    assert_eq!(named.controller, Some(1));
    let late = CallTrace {
        function: "decode".into(),
        submit_ns: 0.0,
        latency_ns: 4.0,
        budget_ns: 3.0,
        in_time: false,
        inputs: Vec::new(),
        answer: Vec::new(),
        waited: true,
    };
    let ready = CallTrace {
        submit_ns: 6.0,
        latency_ns: 1.0,
        in_time: true,
        ..late.clone()
    };
    let nowait = CallTrace {
        waited: false,
        ..late.clone()
    };
    let single = EmulationResult {
        calls: vec![vec![late.clone()]],
        wall_s: 0.125,
        ..EmulationResult::default()
    };
    let several = EmulationResult {
        calls: vec![vec![late, nowait], vec![ready]],
        wall_s: 1.23456789e-5,
        ..EmulationResult::default()
    };
    let callback = |_: &[cudaq_pulse::wire::Value]| Ok(Vec::new());
    let handlers = ["zeta", "Alpha", "écho's"].map(|function| ClassicalHandler {
        function,
        handle: &callback,
    });
    let actual = BTreeMap::from([
        ("numbered link", numbered.to_string()),
        ("named link", named.to_string()),
        ("empty emulation", EmulationResult::default().to_string()),
        ("single call", single.to_string()),
        ("several calls", several.to_string()),
        ("empty channel", InProcess::new(&[]).unwrap().to_string()),
        (
            "named handlers",
            InProcess::new(&handlers).unwrap().to_string(),
        ),
        ("unlimited transport", Transport::default().to_string()),
        (
            "configured transport",
            Transport {
                fixed_ns: 125.25,
                bytes_per_ns: 64.0,
                jitter_ns: 0.3,
            }
            .to_string(),
        ),
    ]);
    let expected = golden();
    let expected = expected["reports and channels"].as_object().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (case, observed) in actual {
        assert_eq!(observed, expected[case].as_str().unwrap(), "{case}");
    }
}

#[test]
#[ignore = "requires permission to bind a UDP loopback socket"]
fn udp_channel_display_matches_python() {
    let expected = golden();
    for (name, address, slot_bytes, timeout) in [
        (
            "default UDP settings",
            "127.0.0.1:53907",
            65536,
            Duration::from_secs(2),
        ),
        (
            "custom UDP settings",
            "127.0.0.1:54001",
            256,
            Duration::from_millis(125),
        ),
    ] {
        let channel = UdpChannel::connect(address.parse().unwrap(), slot_bytes, timeout).unwrap();
        assert_eq!(
            channel.to_string(),
            expected["UDP channels"][name].as_str().unwrap()
        );
    }
}
