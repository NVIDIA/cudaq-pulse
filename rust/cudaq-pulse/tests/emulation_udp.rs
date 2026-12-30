// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    net::{Ipv4Addr, SocketAddr, UdpSocket},
    time::Duration,
};

use cudaq_pulse::{
    Error,
    classical::emulation::{
        CallTrace, Channel, EmulationResult, InProcess, UdpChannel, UdpHandler, serve_udp,
    },
    export::ManifestFunction,
    simulation::ClassicalHandler,
    wire::{Field, Part, Request, Response, Schema, Value, dispatch_key},
};
use serde::Deserialize;
use serde_json::json;

const LOOPBACK: SocketAddr = SocketAddr::new(std::net::IpAddr::V4(Ipv4Addr::LOCALHOST), 0);

#[derive(Deserialize)]
struct Reference {
    functions: Vec<ManifestFunction>,
    exchanges: Vec<Exchange>,
    wall_times: Vec<WallTime>,
}

#[derive(Deserialize)]
struct Exchange {
    case: String,
    request: String,
    response: Option<String>,
    timed: bool,
}

#[derive(Deserialize)]
struct WallTime {
    call_counts: Vec<usize>,
    wall_s: f64,
    calls_per_second: Option<f64>,
}

fn reference() -> Reference {
    serde_json::from_str(include_str!("../../../tests/parity/emulation_udp.json")).unwrap()
}

fn bytes(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&hex[index..index + 2], 16).unwrap())
        .collect()
}

#[test]
fn server_matches_python_packets_and_releases_the_socket() {
    let reference = reference();
    let one_bit_wait = |args: &[Value]| {
        let [Value::U8(bits)] = args else {
            panic!("expected syndrome bits")
        };
        if bits.as_slice() == [0] {
            return Err(Error::ClassicalExecution("handler failed".into()));
        }
        Ok(vec![Value::F64(vec![400.0])])
    };
    let handlers = [
        UdpHandler::new("next_wait__1", one_bit_wait),
        UdpHandler::new("next_wait", |args| {
            let [Value::U8(bits)] = args else {
                panic!("expected syndrome bits")
            };
            let count: f64 = bits.iter().copied().map(f64::from).sum();
            if count == 0.0 {
                return Err(Error::ClassicalNotReady);
            }
            Ok(vec![Value::F64(vec![count])])
        }),
    ];
    let mut server = serve_udp(&reference.functions, handlers, LOOPBACK, 128).unwrap();
    assert!(server.is_running());
    let address = server.local_addr();
    let client = UdpSocket::bind(LOOPBACK).unwrap();
    client.connect(address).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut packet = [0; 128];
    for exchange in &reference.exchanges {
        client.send(&bytes(&exchange.request)).unwrap();
        let Some(expected) = exchange.response.as_deref() else {
            continue;
        };
        let expected = bytes(expected);
        let len = client.recv(&mut packet).unwrap();
        let footer_len = if exchange.timed { 12 } else { 0 };
        assert_eq!(len, expected.len() + footer_len, "{}", exchange.case);
        assert_eq!(&packet[..expected.len()], expected, "{}", exchange.case);
        if exchange.timed {
            assert_eq!(
                &packet[expected.len()..expected.len() + 4],
                &0x4355_5154u32.to_le_bytes()
            );
        }
    }

    let mut udp = UdpChannel::connect(address, 128, Duration::from_secs(2)).unwrap();
    let function = &reference.functions[0];
    let mut in_process = InProcess::new(&[ClassicalHandler {
        function: &function.name,
        handle: &one_bit_wait,
    }])
    .unwrap();
    let exchange = reference
        .exchanges
        .iter()
        .find(|exchange| exchange.case == "compiled_name")
        .unwrap();
    assert_ne!(function.dispatch_key, dispatch_key(&function.name).unwrap());
    let request = bytes(&exchange.request);
    let answer = bytes(exchange.response.as_deref().unwrap());
    let header = Request::decode(&request, None).unwrap();
    let mut oversized = request.clone();
    oversized.resize(packet.len() + 1, 0);
    client.send(&oversized).unwrap();
    let len = client.recv(&mut packet).unwrap();
    let rejected = Response::decode(&packet[..len]).unwrap();
    assert_eq!(rejected.status, 2);
    assert_eq!(rejected.request_id, header.request_id);
    assert_eq!(rejected.timestamp, header.timestamp);
    assert!(rejected.payload.is_empty());

    let schema = Schema::new(&["bits:1"], &["f64"]).unwrap();
    for channel in [&mut in_process as &mut dyn Channel, &mut udp] {
        let reply = channel.call(function, &schema, &request, &[]).unwrap();
        assert_eq!(reply.bytes, answer);
        assert!(reply.service_ns >= 0.0);
    }
    in_process.close();
    in_process.close();
    assert_eq!(
        in_process
            .call(function, &schema, &request, &[])
            .unwrap()
            .bytes,
        answer
    );
    udp.close();
    udp.close();
    assert!(matches!(
        udp.call(function, &schema, &request, &[]),
        Err(Error::ClassicalExecution(reason)) if reason.ends_with("is closed")
    ));
    client.send(&request).unwrap();
    let len = client.recv(&mut packet).unwrap();
    assert_eq!(len, answer.len() + 12);
    assert_eq!(&packet[..answer.len()], answer);

    server.stop().unwrap();
    assert!(!server.is_running());
    server.stop().unwrap();
    assert!(UdpSocket::bind(address).is_ok());
}

#[test]
fn emulation_result_uses_the_shared_explicit_wall_times() {
    let call = CallTrace {
        function: "next_wait__1".into(),
        submit_ns: 0.0,
        latency_ns: 10.0,
        budget_ns: 20.0,
        in_time: true,
        inputs: vec![Value::U8(vec![1])],
        answer: vec![Value::F64(vec![400.0])],
        waited: true,
    };
    for case in reference().wall_times {
        let result = EmulationResult {
            calls: case
                .call_counts
                .into_iter()
                .map(|count| vec![call.clone(); count])
                .collect(),
            wall_s: case.wall_s,
            ..Default::default()
        };
        assert_eq!(result.wall_s, case.wall_s);
        assert_eq!(
            result.calls_per_second(),
            case.calls_per_second.unwrap_or(f64::INFINITY)
        );
    }
}

#[test]
fn server_routes_shared_decoder_keys_by_id_and_width() {
    let first = reference().functions.remove(0);
    let mut functions = Vec::new();
    for id in [3, 7] {
        let mut function = first.clone();
        function.name = format!("get_corrections__{id}_1");
        function.dispatch_key = 0x882d_5ba1;
        function.argument_types = vec![json!("i64"), json!("i64"), json!("u8")];
        function.result_types = vec![json!("bits:1")];
        function.request_bytes = 41;
        function.answer_bytes = 25;
        functions.push(function);
    }
    let handlers = [
        UdpHandler::new("get_corrections__3_1", |_| Ok(vec![Value::U8(vec![0])])),
        UdpHandler::new("get_corrections__7_1", |_| Ok(vec![Value::U8(vec![1])])),
    ];
    let mut server = serve_udp(&functions, handlers, LOOPBACK, 128).unwrap();
    let mut client = UdpChannel::connect(server.local_addr(), 128, Duration::from_secs(2)).unwrap();
    let schema = Schema::new(&["i64", "i64", "u8"], &["bits:1"]).unwrap();
    for (id, width, expected) in [(3, 1, Some(0)), (7, 1, Some(1)), (5, 1, None), (7, 2, None)] {
        let payload = schema
            .pack(
                Part::Arguments,
                &[Field::I64(&[id]), Field::I64(&[width]), Field::U8(&[0])],
            )
            .unwrap();
        let request = Request {
            dispatch_key: functions[0].dispatch_key,
            request_id: 42,
            timestamp: 8,
            payload: &payload,
        }
        .encode()
        .unwrap();
        let reply = client.call(&functions[0], &schema, &request, &[]).unwrap();
        let response = Response::decode(&reply.bytes).unwrap();
        assert_eq!((response.request_id, response.timestamp), (42, 8));
        if let Some(bit) = expected {
            assert_eq!(response.status, 0);
            assert_eq!(response.payload, &[bit]);
        } else {
            assert_eq!(response.status, 2);
            assert!(response.payload.is_empty());
        }
    }
    server.stop().unwrap();
}

#[test]
fn missing_handlers_and_ambiguous_dispatch_are_refused() {
    let mut functions = reference().functions;
    assert!(matches!(
        serve_udp(&functions, [], LOOPBACK, 128),
        Err(Error::NotFound(_))
    ));
    functions[1].argument_types = functions[0].argument_types.clone();
    let handlers = [UdpHandler::new("next_wait", |_| {
        Ok(vec![Value::F64(vec![1.0])])
    })];
    assert!(matches!(
        serve_udp(&functions, handlers, LOOPBACK, 128),
        Err(Error::InvalidWireInput(
            "UDP functions share a dispatch key and argument length"
        ))
    ));
}
