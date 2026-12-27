// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{net::UdpSocket, time::Duration};

use cudaq_pulse::{
    Error, ErrorKind,
    classical::emulation::{Channel, UdpChannel},
    export::ManifestFunction,
    wire::{Request, Response, Schema},
};
use serde_json::json;

#[test]
#[ignore = "requires permission to bind a UDP loopback socket"]
fn a_udp_timeout_matches_the_python_execution_error() {
    let silent = UdpSocket::bind("127.0.0.1:0").unwrap();
    let address = silent.local_addr().unwrap();
    let timeout = Duration::from_millis(50);
    let schema = Schema::new(&["bits:1"], &[]).unwrap();
    let request = Request {
        dispatch_key: 1,
        request_id: 0,
        timestamp: 0,
        payload: &[1],
    }
    .encode()
    .unwrap();
    let response = Response {
        status: 0,
        request_id: 0,
        timestamp: 0,
        payload: &[],
    }
    .encode()
    .unwrap();
    let function: ManifestFunction = serde_json::from_value(json!({
        "name": "f",
        "dispatch_key": 1,
        "link": 0,
        "argument_types": ["bits:1"],
        "result_types": [],
        "request_bytes": request.len(),
        "answer_bytes": response.len(),
        "slot_bytes": 128,
        "slots": 1,
    }))
    .unwrap();
    let mut channel = UdpChannel::connect(address, 128, timeout).unwrap();
    let error = channel.call(&function, &schema, &request, &[]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Execution);
    assert_eq!(error.error_code(), None);
    assert_eq!(
        error,
        Error::ClassicalCallTimeout {
            function: "f".into(),
            address,
            timeout,
        }
    );
    assert_eq!(
        error.to_string(),
        format!(
            "classical function 'f' got no answer from {address} within 0.05 s; check that \
             serve_udp is running there, or raise UdpChannel(timeout_s=...)"
        )
    );
}
