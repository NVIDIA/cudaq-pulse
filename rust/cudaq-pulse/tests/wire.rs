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

#[test]
fn mixed_wire_scalars_round_trip_at_numeric_boundaries() {
    let schema = Schema::new(&["u8[2]", "i32[2]", "i64", "i64", "f32[4]", "f64[4]"], &[]).unwrap();
    let bytes = [u8::MIN, u8::MAX];
    let signed = [i32::MIN, i32::MAX];
    let narrow = [-0.0, f32::from_bits(1), f32::MIN, f32::MAX];
    let wide = [-0.0, f64::from_bits(1), f64::MIN, f64::MAX];
    let fields = [
        Field::U8(&bytes),
        Field::I32(&signed),
        Field::I64(&[i64::MIN]),
        Field::I64(&[i64::MAX]),
        Field::F32(&narrow),
        Field::F64(&wide),
    ];
    let mut expected = bytes.to_vec();
    expected.extend(signed.into_iter().flat_map(i32::to_le_bytes));
    expected.extend(i64::MIN.to_le_bytes());
    expected.extend(i64::MAX.to_le_bytes());
    expected.extend(narrow.into_iter().flat_map(f32::to_le_bytes));
    expected.extend(wide.into_iter().flat_map(f64::to_le_bytes));

    let payload = schema.pack(Part::Arguments, &fields).unwrap();
    assert_eq!(payload, expected);
    let decoded = schema.unpack(Part::Arguments, &payload).unwrap();
    let [
        Value::U8(bytes),
        Value::I32(signed),
        Value::I64(low),
        Value::I64(high),
        Value::F32(narrow),
        Value::F64(wide),
    ] = decoded.as_slice()
    else {
        panic!("expected the original scalar kinds in schema order");
    };
    let fields = [
        Field::U8(bytes),
        Field::I32(signed),
        Field::I64(low),
        Field::I64(high),
        Field::F32(narrow),
        Field::F64(wide),
    ];
    assert_eq!(schema.pack(Part::Arguments, &fields).unwrap(), expected);
}

#[test]
fn packed_bits_round_trip_across_byte_boundaries() {
    for width in [1_usize, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
        let descriptor = format!("bits:{width}");
        let schema = Schema::new(&[], &[&descriptor, "u8"]).unwrap();
        let bytes = width.div_ceil(8);
        let last_byte_mask = u8::MAX >> (bytes * 8 - width);
        for pattern in [0_u8, 0xa5, 0x5a, u8::MAX] {
            let bits: Vec<_> = (0..width).map(|bit| (pattern >> (bit % 8)) & 1).collect();
            let fields = [Field::U8(&bits), Field::U8(&[0x3c])];
            let payload = schema.pack(Part::Results, &fields).unwrap();
            let mut expected = vec![pattern; bytes];
            expected[bytes - 1] &= last_byte_mask;
            expected.push(0x3c);
            assert_eq!(
                payload, expected,
                "bit width {width}, pattern {pattern:#04x}"
            );

            let values = [Value::U8(bits), Value::U8(vec![0x3c])];
            assert_eq!(schema.unpack(Part::Results, &payload).unwrap(), values);
            // High bits outside the declared width and the following field
            // are independent, even when the slot supplies nonzero padding.
            expected[bytes - 1] |= !last_byte_mask;
            assert_eq!(schema.unpack(Part::Results, &expected).unwrap(), values);
        }
    }
}

#[test]
fn frame_decoding_distinguishes_padding_from_declared_payload_length() {
    const PAYLOAD_LENGTH: std::ops::Range<usize> = 8..12;
    let mut function = ClassicalFunction::new("frame_boundary", 0.0);
    function.args = vec![ClassicalType::I32];
    function.results = vec![ClassicalType::I32];
    let codec = FunctionCodec::new(&function).unwrap();
    let fields = [Field::I32(&[i32::MIN])];
    let mut request = codec
        .encode_request(&fields, u32::MAX, u64::MAX, None)
        .unwrap();
    let mut response = codec.encode_answer(&fields, u32::MAX, u64::MAX, 0).unwrap();

    assert!(Request::decode(&response, None).is_err());
    assert!(Response::decode(&request).is_err());
    for length in [5_u32, u32::MAX] {
        let mut oversized_request = request.clone();
        let mut oversized_response = response.clone();
        for frame in [&mut oversized_request, &mut oversized_response] {
            frame[PAYLOAD_LENGTH].copy_from_slice(&length.to_le_bytes());
        }
        assert!(Request::decode(&oversized_request, None).is_err());
        assert!(Response::decode(&oversized_response).is_err());
    }

    request.extend([0xa5, 0x5a, 0xff]);
    response.extend([0x5a, 0xa5, 0xff]);
    let (decoded_request, args) = codec.decode_request(&request, None).unwrap();
    assert_eq!(decoded_request.request_id, u32::MAX);
    assert_eq!(decoded_request.timestamp, u64::MAX);
    assert_eq!(decoded_request.payload, i32::MIN.to_le_bytes());
    assert_eq!(args, [Value::I32(vec![i32::MIN])]);
    let (decoded_response, answer) = codec.decode_answer(&response).unwrap();
    assert_eq!(decoded_response.request_id, u32::MAX);
    assert_eq!(decoded_response.timestamp, u64::MAX);
    assert_eq!(decoded_response.payload, i32::MIN.to_le_bytes());
    assert_eq!(answer.unwrap(), [Value::I32(vec![i32::MIN])]);

    for length in [0_u32, 3] {
        for frame in [&mut request, &mut response] {
            frame[PAYLOAD_LENGTH].copy_from_slice(&length.to_le_bytes());
        }
        assert_eq!(
            Request::decode(&request, None).unwrap().payload.len(),
            length as usize
        );
        assert_eq!(
            Response::decode(&response).unwrap().payload.len(),
            length as usize
        );
        for error in [
            codec.decode_request(&request, None).unwrap_err(),
            codec.decode_answer(&response).unwrap_err(),
        ] {
            assert!(matches!(
                error,
                Error::InvalidWireInput("payload size does not match the schema")
            ));
        }
    }
}
