// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    ClassicalFunction, ClassicalType, Error,
    wire::{
        Field, FunctionCodec, HEADER_BYTES, Part, REQUEST_MAGIC, RESPONSE_MAGIC, Request, Response,
        Schema, Value, dispatch_key,
    },
};

#[test]
fn successful_void_answers_require_empty_payloads() {
    let function = ClassicalFunction::new("notify", 0.0);
    let codec = FunctionCodec::new(&function).unwrap();
    let mut padded = codec.encode_answer(&[], 7, 0, 0).unwrap();
    padded.resize(128, 0);
    let (response, values) = codec.decode_answer(&padded).unwrap();
    assert!(response.payload.is_empty());
    assert!(values.is_none());

    let malformed = Response {
        status: 0,
        request_id: 7,
        timestamp: 0,
        payload: &[1],
    }
    .encode()
    .unwrap();
    assert!(matches!(
        codec.decode_answer(&malformed),
        Err(Error::InvalidWireInput(
            "payload size does not match the schema"
        ))
    ));
}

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
    for end in 0..bytes.len() {
        assert!(
            Request::decode(&bytes[..end], None).is_err(),
            "request prefix {end}"
        );
    }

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
    for end in 0..bytes.len() {
        assert!(
            Response::decode(&bytes[..end]).is_err(),
            "response prefix {end}"
        );
    }
    assert_eq!(
        schema.unpack(Part::Results, decoded.payload).unwrap(),
        [Value::U8(vec![255]), Value::I64(vec![-400])]
    );
    assert!(
        schema
            .pack(Part::Results, &[Field::I64(&[255]), Field::I64(&[-400])])
            .is_err()
    );

    assert_eq!(HEADER_BYTES, expected_request.len() - args.len());
    assert_eq!(REQUEST_MAGIC.to_le_bytes(), expected_request[..4]);
    assert_eq!(RESPONSE_MAGIC.to_le_bytes(), expected_response[..4]);

    let mut function = ClassicalFunction::new("rust_wire_oracle", 0.0);
    function.args = vec![
        ClassicalType::I32,
        ClassicalType::F32,
        ClassicalType::Bits(9),
    ];
    function.results = vec![ClassicalType::U8, ClassicalType::I64];
    let typed_schema = Schema::for_function(&function).unwrap();
    for part in [Part::Arguments, Part::Results] {
        assert_eq!(typed_schema.fields(part), schema.fields(part));
    }
    let codec = FunctionCodec::new(&function).unwrap();
    let arguments = [Field::I32(&[-12]), Field::F32(&[0.25]), Field::U8(&bits)];
    assert_eq!(
        codec.encode_request(&arguments, 7, 1 << 40, None).unwrap(),
        expected_request
    );
    let (decoded, args) = codec.decode_request(&expected_request, None).unwrap();
    assert_eq!(decoded, request);
    assert_eq!(
        args,
        [
            Value::I32(vec![-12]),
            Value::F32(vec![0.25]),
            Value::U8(bits.to_vec())
        ]
    );
    assert!(
        codec
            .decode_request(&expected_request, Some(key + 1))
            .is_err()
    );
    let alternate = codec
        .encode_request(&arguments, 7, 1 << 40, Some(key + 1))
        .unwrap();
    assert_eq!(
        codec
            .decode_request(&alternate, Some(key + 1))
            .unwrap()
            .0
            .dispatch_key,
        key + 1
    );
    assert!(codec.decode_request(&alternate, None).is_err());

    let answer = [Field::U8(&[255]), Field::I64(&[-400])];
    assert_eq!(
        codec.encode_answer(&answer, 7, 1 << 40, -3).unwrap(),
        expected_response
    );
    let (failure, values) = codec.decode_answer(&expected_response).unwrap();
    assert_eq!(failure, response);
    assert_eq!(values, None);
    let success = codec.encode_answer(&answer, 7, 1 << 40, 0).unwrap();
    let (header, values) = codec.decode_answer(&success).unwrap();
    assert_eq!(header.status, 0);
    assert_eq!(header.request_id, 7);
    assert_eq!(header.timestamp, 1 << 40);
    assert_eq!(
        values.unwrap(),
        [Value::U8(vec![255]), Value::I64(vec![-400])]
    );
}
