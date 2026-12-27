// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed access to the native CUDA-Q Realtime classical wire format.

use std::{ffi::c_void, mem, ptr};

use cudaq_pulse_sys as sys;

use crate::{
    Error, check_abi,
    module::{Buffer, check_status},
};

pub(crate) const HEADER_BYTES: usize = 24;

/// Compute the dispatch key of a compiled classical function name.
#[doc = include_str!("python_links/wire/dispatch_key.md")]
pub fn dispatch_key(name: &str) -> Result<u32, Error> {
    check_abi()?;
    let mut key = 0;
    // SAFETY: The UTF-8 name is borrowed for its full byte length and `key`
    // is a writable output slot.
    check_status(unsafe { sys::cqp_dispatch_key(name.as_ptr().cast(), name.len(), &mut key) })?;
    Ok(key)
}

/// Which fields of the function signature a payload carries.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Part {
    /// Fields in a request's argument payload.
    Arguments,
    /// Fields in a response's result payload.
    Results,
}

impl Part {
    fn raw(self) -> u8 {
        match self {
            Self::Arguments => sys::CQP_WIRE_ARGUMENTS as u8,
            Self::Results => sys::CQP_WIRE_RESULTS as u8,
        }
    }
}

/// Type of the host-side elements used to pack or unpack a wire field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Scalar {
    /// Unsigned 8-bit elements, also used as one byte per bit for packed fields.
    U8,
    /// Signed 32-bit integer elements.
    I32,
    /// Signed 64-bit integer elements.
    I64,
    /// 32-bit floating-point elements.
    F32,
    /// 64-bit floating-point elements.
    F64,
}

/// Borrowed values for encoding. Bit fields use one byte per bit.
#[derive(Clone, Copy, Debug)]
pub enum Field<'a> {
    /// Bytes, or one byte per bit for a bit-packed field.
    U8(&'a [u8]),
    /// Signed 32-bit integer elements.
    I32(&'a [i32]),
    /// Signed 64-bit integer elements.
    I64(&'a [i64]),
    /// 32-bit floating-point elements.
    F32(&'a [f32]),
    /// 64-bit floating-point elements.
    F64(&'a [f64]),
}

/// Owned values read from an encoded payload.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// Bytes, with bit-packed values expanded to one byte per bit.
    U8(Vec<u8>),
    /// Signed 32-bit integer elements.
    I32(Vec<i32>),
    /// Signed 64-bit integer elements.
    I64(Vec<i64>),
    /// 32-bit floating-point elements.
    F32(Vec<f32>),
    /// 64-bit floating-point elements.
    F64(Vec<f64>),
}

/// The native type and bounds of one field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FieldType {
    /// Native wire type ID, which distinguishes scalar, array, and packed types.
    pub type_id: u8,
    /// Type of the host-side elements accepted or returned by this schema.
    pub scalar: Scalar,
    /// Encoded payload bytes occupied by this field, after bit packing.
    pub size_bytes: u32,
    /// Element count passed to pack or unpack, counting each bit individually.
    pub num_elements: u32,
}

pub(crate) fn answer_length_message(
    function: &str,
    result: usize,
    field: FieldType,
    actual: usize,
) -> String {
    let unit = match (u32::from(field.type_id) == sys::CQP_WIRE_BIT_PACKED, actual) {
        (true, 1) => "bit",
        (true, _) => "bits",
        (false, 1) => "element",
        (false, _) => "elements",
    };
    format!(
        "{function} returned {actual} {unit} for result {result}. Its declared length is {}",
        field.num_elements
    )
}

impl Field<'_> {
    fn raw(self) -> (Scalar, sys::cqp_wire_value) {
        fn view<T>(values: &[T]) -> sys::cqp_wire_value {
            sys::cqp_wire_value {
                data: values.as_ptr().cast(),
                count: values.len(),
            }
        }
        match self {
            Self::U8(values) => (Scalar::U8, view(values)),
            Self::I32(values) => (Scalar::I32, view(values)),
            Self::I64(values) => (Scalar::I64, view(values)),
            Self::F32(values) => (Scalar::F32, view(values)),
            Self::F64(values) => (Scalar::F64, view(values)),
        }
    }
}

impl Value {
    pub(crate) fn as_field(&self) -> Field<'_> {
        match self {
            Self::U8(values) => Field::U8(values),
            Self::I32(values) => Field::I32(values),
            Self::I64(values) => Field::I64(values),
            Self::F32(values) => Field::F32(values),
            Self::F64(values) => Field::F64(values),
        }
    }

    fn zeroes(kind: Scalar, count: usize) -> Self {
        match kind {
            Scalar::U8 => Self::U8(vec![0; count]),
            Scalar::I32 => Self::I32(vec![0; count]),
            Scalar::I64 => Self::I64(vec![0; count]),
            Scalar::F32 => Self::F32(vec![0.0; count]),
            Scalar::F64 => Self::F64(vec![0.0; count]),
        }
    }

    fn as_output(&mut self) -> sys::cqp_wire_output {
        fn view<T>(values: &mut [T]) -> sys::cqp_wire_output {
            sys::cqp_wire_output {
                data: values.as_mut_ptr().cast(),
                count: values.len(),
            }
        }
        match self {
            Self::U8(values) => view(values),
            Self::I32(values) => view(values),
            Self::I64(values) => view(values),
            Self::F32(values) => view(values),
            Self::F64(values) => view(values),
        }
    }
}

fn unexpected(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: "classical wire format",
        reason,
    }
}

fn field_type(raw: &sys::cqp_wire_type) -> Result<FieldType, Error> {
    use sys::*;
    let scalar = match u32::from(raw.type_id) {
        CQP_WIRE_UINT8 | CQP_WIRE_ARRAY_UINT8 | CQP_WIRE_BIT_PACKED => Scalar::U8,
        CQP_WIRE_INT32 | CQP_WIRE_ARRAY_INT32 => Scalar::I32,
        CQP_WIRE_INT64 => Scalar::I64,
        CQP_WIRE_FLOAT32 | CQP_WIRE_ARRAY_FLOAT32 => Scalar::F32,
        CQP_WIRE_FLOAT64 | CQP_WIRE_ARRAY_FLOAT64 => Scalar::F64,
        _ => return Err(unexpected("unknown scalar type")),
    };
    Ok(FieldType {
        type_id: raw.type_id,
        scalar,
        size_bytes: raw.size_bytes,
        num_elements: raw.num_elements,
    })
}

/// The native wire schema of a compiled classical function.
#[derive(Clone, Debug)]
pub struct Schema {
    raw: sys::cqp_classical_schema,
    arguments: Vec<FieldType>,
    results: Vec<FieldType>,
}

impl Schema {
    /// Build a schema from native descriptors, such as `f64`, `i32[6]`, and `bits:128`.
    #[doc = include_str!("python_links/wire/Schema/new.md")]
    pub fn new(arguments: &[&str], results: &[&str]) -> Result<Self, Error> {
        check_abi()?;
        let descriptors = |names: &[&str]| {
            names
                .iter()
                .map(|name| sys::cqp_wire_descriptor {
                    data: name.as_ptr().cast(),
                    size: name.len(),
                })
                .collect::<Vec<_>>()
        };
        let args = descriptors(arguments);
        let results = descriptors(results);
        // SAFETY: This output record consists only of integer fields and arrays.
        let mut raw: sys::cqp_classical_schema = unsafe { mem::zeroed() };
        raw.size = mem::size_of::<sys::cqp_classical_schema>();
        // SAFETY: Arrays and descriptor strings remain live through the call,
        // and the record size bounds the writable output.
        check_status(unsafe {
            sys::cqp_classical_schema_build(
                args.as_ptr(),
                args.len(),
                results.as_ptr(),
                results.len(),
                &mut raw,
            )
        })?;
        let arguments = raw
            .args
            .get(..usize::from(raw.arg_count))
            .ok_or_else(|| unexpected("argument count outside schema"))?
            .iter()
            .map(field_type)
            .collect::<Result<Vec<_>, _>>()?;
        let results = raw
            .results
            .get(..usize::from(raw.result_count))
            .ok_or_else(|| unexpected("result count outside schema"))?
            .iter()
            .map(field_type)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            raw,
            arguments,
            results,
        })
    }

    /// Return the selected argument or result field types in signature order.
    pub fn fields(&self, part: Part) -> &[FieldType] {
        match part {
            Part::Arguments => &self.arguments,
            Part::Results => &self.results,
        }
    }

    pub(crate) fn answer_length_mismatch(
        &self,
        function: &str,
        values: &[Value],
    ) -> Option<String> {
        if values.len() != self.results.len() {
            return None;
        }
        values
            .iter()
            .zip(&self.results)
            .enumerate()
            .find_map(|(index, (value, field))| {
                let (scalar, raw) = value.as_field().raw();
                (scalar == field.scalar && raw.count != field.num_elements as usize)
                    .then(|| answer_length_message(function, index + 1, *field, raw.count))
            })
    }

    /// Encode fields using the native wire layout and bit packing.
    pub fn pack(&self, part: Part, fields: &[Field<'_>]) -> Result<Vec<u8>, Error> {
        let expected = self.fields(part);
        if fields.len() != expected.len() {
            return Err(Error::InvalidWireInput(
                "field count does not match the schema",
            ));
        }
        let values = fields
            .iter()
            .zip(expected)
            .map(|(field, expected)| {
                let (kind, raw) = field.raw();
                if kind != expected.scalar || raw.count != expected.num_elements as usize {
                    return Err(Error::InvalidWireInput(
                        "field type or length does not match the schema",
                    ));
                }
                Ok(raw)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut out = Buffer(sys::cqp_buffer {
            data: ptr::null(),
            size: 0,
        });
        // SAFETY: Each native field borrows storage of the checked scalar type
        // and count, and the output buffer is writable and initially empty.
        check_status(unsafe {
            sys::cqp_wire_pack_payload(
                &self.raw,
                part.raw(),
                values.as_ptr(),
                values.len(),
                &mut out.0,
            )
        })?;
        Ok(out.bytes()?.to_vec())
    }

    /// Decode a payload into correctly sized, disjoint scalar buffers.
    pub fn unpack(&self, part: Part, payload: &[u8]) -> Result<Vec<Value>, Error> {
        let expected = self.fields(part);
        let size = expected.iter().try_fold(0usize, |total, field| {
            total.checked_add(field.size_bytes as usize)
        });
        if size != Some(payload.len()) {
            return Err(Error::InvalidWireInput(
                "payload size does not match the schema",
            ));
        }
        let mut values = expected
            .iter()
            .map(|field| Value::zeroes(field.scalar, field.num_elements as usize))
            .collect::<Vec<_>>();
        let output = values.iter_mut().map(Value::as_output).collect::<Vec<_>>();
        // SAFETY: Every output buffer is separately allocated with the schema's
        // scalar type and element count. None overlap each other or the payload.
        check_status(unsafe {
            sys::cqp_wire_unpack_payload(
                &self.raw,
                part.raw(),
                payload.as_ptr().cast(),
                payload.len(),
                output.as_ptr(),
                output.len(),
            )
        })?;
        Ok(values)
    }
}

/// A request header and its already packed payload.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Request<'a> {
    /// Dispatch key identifying the classical function.
    pub dispatch_key: u32,
    /// Request identifier used to correlate the response.
    pub request_id: u32,
    /// Timestamp carried in the request header.
    pub timestamp: u64,
    /// Encoded argument payload following the header.
    pub payload: &'a [u8],
}

/// A response header and its already packed payload.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Response<'a> {
    /// Handler status code, with zero indicating success.
    pub status: i32,
    /// Identifier of the request this response answers.
    pub request_id: u32,
    /// Timestamp carried in the response header.
    pub timestamp: u64,
    /// Encoded result payload following the header, when present.
    pub payload: &'a [u8],
}

fn packet(
    dispatch_key: u32,
    status: i32,
    request_id: u32,
    timestamp: u64,
    payload: &[u8],
) -> sys::cqp_wire_packet {
    sys::cqp_wire_packet {
        size: mem::size_of::<sys::cqp_wire_packet>(),
        dispatch_key,
        status,
        request_id,
        timestamp,
        payload: payload.as_ptr().cast(),
        payload_size: payload.len(),
    }
}

fn encode(
    raw: sys::cqp_wire_packet,
    call: unsafe extern "C" fn(
        *const sys::cqp_wire_packet,
        *mut sys::cqp_buffer,
    ) -> sys::cqp_status,
) -> Result<Vec<u8>, Error> {
    check_abi()?;
    let mut out = Buffer(sys::cqp_buffer {
        data: ptr::null(),
        size: 0,
    });
    // SAFETY: Callers construct `raw` from a payload borrowed until this call
    // returns. Both native encoding functions accept the same records.
    check_status(unsafe { call(&raw, &mut out.0) })?;
    Ok(out.bytes()?.to_vec())
}

fn payload_at(slot: &[u8], data: *const c_void, size: usize) -> Result<&[u8], Error> {
    if size == 0 {
        return Ok(&[]);
    }
    let start = data
        .addr()
        .checked_sub(slot.as_ptr().addr())
        .ok_or_else(|| unexpected("payload precedes the slot"))?;
    let end = start
        .checked_add(size)
        .ok_or_else(|| unexpected("payload length overflows"))?;
    slot.get(start..end)
        .ok_or_else(|| unexpected("payload exceeds the slot"))
}

impl Request<'_> {
    #[doc = include_str!("python_links/wire/Request/encode.md")]
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        encode(
            packet(
                self.dispatch_key,
                0,
                self.request_id,
                self.timestamp,
                self.payload,
            ),
            sys::cqp_wire_encode_request,
        )
    }

    #[doc = include_str!("python_links/wire/Request/decode.md")]
    pub fn decode(slot: &[u8], expected_key: Option<u32>) -> Result<Request<'_>, Error> {
        check_abi()?;
        let mut raw = packet(0, 0, 0, 0, &[]);
        let key = expected_key.as_ref().map_or(ptr::null(), ptr::from_ref);
        // SAFETY: The slot and optional key are borrowed for the call. `raw`
        // is writable and initialized with its size.
        check_status(unsafe {
            sys::cqp_wire_decode_request(slot.as_ptr().cast(), slot.len(), key, &mut raw)
        })?;
        Ok(Request {
            dispatch_key: raw.dispatch_key,
            request_id: raw.request_id,
            timestamp: raw.timestamp,
            payload: payload_at(slot, raw.payload, raw.payload_size)?,
        })
    }
}

impl Response<'_> {
    #[doc = include_str!("python_links/wire/Response/encode.md")]
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        encode(
            packet(
                0,
                self.status,
                self.request_id,
                self.timestamp,
                self.payload,
            ),
            sys::cqp_wire_encode_response,
        )
    }

    #[doc = include_str!("python_links/wire/Response/decode.md")]
    pub fn decode(slot: &[u8]) -> Result<Response<'_>, Error> {
        check_abi()?;
        let mut raw = packet(0, 0, 0, 0, &[]);
        // SAFETY: The slot is borrowed for the call. `raw` is writable and
        // initialized with its size.
        check_status(unsafe {
            sys::cqp_wire_decode_response(slot.as_ptr().cast(), slot.len(), &mut raw)
        })?;
        Ok(Response {
            status: raw.status,
            request_id: raw.request_id,
            timestamp: raw.timestamp,
            payload: payload_at(slot, raw.payload, raw.payload_size)?,
        })
    }
}
