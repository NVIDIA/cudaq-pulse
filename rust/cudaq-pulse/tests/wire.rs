// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::wire::{Field, Part, Request, Response, Schema, Value, dispatch_key};

#[test]
fn requests_and_responses_match_python_wire_bytes() {
    // Python classical.wire encoded rust_wire_oracle(i32, f32, bits:9) -> u8, i64.
    let expected_request = [
        82, 81, 85, 67, 156, 248, 239, 186, 10, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 244,
        255, 255, 255, 0, 0, 128, 62, 173, 1,
    ];
    let expected_response = [
        83, 81, 85, 67, 253, 255, 255, 255, 9, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 255,
        112, 254, 255, 255, 255, 255, 255, 255,
    ];
    let schema = Schema::new(&["i32", "f32", "bits:9"], &["u8", "i64"]).unwrap();
    let bits = [1, 0, 1, 1, 0, 1, 0, 1, 1];
    let args = schema
        .pack(
            Part::Arguments,
            &[Field::I32(&[-12]), Field::F32(&[0.25]), Field::U8(&bits)],
        )
        .unwrap();
    let key = dispatch_key("rust_wire_oracle").unwrap();
    let request = Request {
        dispatch_key: key,
        request_id: 7,
        timestamp: 1 << 40,
        payload: &args,
    };
    let bytes = request.encode().unwrap();
    assert_eq!(bytes, expected_request);
    let decoded = Request::decode(&bytes, Some(key)).unwrap();
    assert_eq!(decoded, request);
    assert_eq!(
        schema.unpack(Part::Arguments, decoded.payload).unwrap(),
        [
            Value::I32(vec![-12]),
            Value::F32(vec![0.25]),
            Value::U8(bits.to_vec())
        ]
    );
    assert!(Request::decode(&bytes, Some(key + 1)).is_err());
    assert!(Request::decode(&bytes[..bytes.len() - 1], None).is_err());

    let values = schema
        .pack(Part::Results, &[Field::U8(&[255]), Field::I64(&[-400])])
        .unwrap();
    let response = Response {
        status: -3,
        request_id: 7,
        timestamp: 1 << 40,
        payload: &values,
    };
    let bytes = response.encode().unwrap();
    assert_eq!(bytes, expected_response);
    let decoded = Response::decode(&bytes).unwrap();
    assert_eq!(decoded, response);
    assert_eq!(
        schema.unpack(Part::Results, decoded.payload).unwrap(),
        [Value::U8(vec![255]), Value::I64(vec![-400])]
    );
    assert!(
        schema
            .pack(Part::Results, &[Field::I64(&[255]), Field::I64(&[-400])])
            .is_err()
    );
}
