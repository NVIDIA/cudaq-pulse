// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{ffi::CStr, mem, slice};

use cudaq_pulse_sys as sys;

use crate::{
    Error,
    module::{Buffer, check_status},
    wire::{FieldType, Part, Scalar, Schema, Value},
};

/// A host function for a bounded classical call, with values in wire order.
pub type CallHandler<'a> = dyn Fn(&[Value]) -> Result<Vec<Value>, Error> + 'a;

/// Match a callback to the exact name declared by a scheduled program.
#[derive(Clone, Copy)]
pub struct ClassicalHandler<'a> {
    pub function: &'a str,
    pub handle: &'a CallHandler<'a>,
}

pub(crate) struct ClassicalStop {
    pub index: i64,
    pub start_ns: f64,
    pub function: String,
    pub arguments: Vec<Value>,
    answer_types: Vec<FieldType>,
}

fn invalid(reason: impl Into<String>) -> Error {
    Error::InvalidSimulationInput(reason.into())
}

fn native(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: "read next classical call",
        reason,
    }
}

// SAFETY: The native call record owns the descriptor pointers and their
// zero-terminated strings, and the caller retains its buffer.
unsafe fn types(
    names: *const *const std::os::raw::c_char,
    count: usize,
) -> Result<Vec<String>, Error> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if names.is_null() || count > isize::MAX as usize / mem::size_of::<*const u8>() {
        return Err(native("invalid type array"));
    }
    // SAFETY: The caller guarantees this array is valid for the count.
    unsafe { slice::from_raw_parts(names, count) }
        .iter()
        .map(|&name| {
            if name.is_null() {
                return Err(native("null classical type"));
            }
            // SAFETY: Each non-null descriptor is a terminated string.
            unsafe { CStr::from_ptr(name) }
                .to_str()
                .map(str::to_owned)
                .map_err(|_| native("classical type is not UTF-8"))
        })
        .collect()
}

fn integer(number: f64) -> Result<i64, Error> {
    if !number.is_finite() || number.fract() != 0.0 || number.abs() >= (1_u64 << 53) as f64 {
        return Err(invalid(
            "classical integer argument must fit exactly in f64",
        ));
    }
    Ok(number as i64)
}

fn argument(field: FieldType, values: &[f64]) -> Result<Value, Error> {
    Ok(match field.scalar {
        Scalar::U8 if u32::from(field.type_id) == sys::CQP_WIRE_BIT_PACKED => {
            Value::U8(values.iter().map(|&value| u8::from(value != 0.0)).collect())
        }
        Scalar::U8 => Value::U8(
            values
                .iter()
                .map(|&value| {
                    u8::try_from(integer(value)?).map_err(|_| invalid("classical byte overflow"))
                })
                .collect::<Result<_, _>>()?,
        ),
        Scalar::I32 => Value::I32(
            values
                .iter()
                .map(|&value| {
                    i32::try_from(integer(value)?).map_err(|_| invalid("classical i32 overflow"))
                })
                .collect::<Result<_, _>>()?,
        ),
        Scalar::I64 => Value::I64(
            values
                .iter()
                .map(|&value| integer(value))
                .collect::<Result<_, _>>()?,
        ),
        Scalar::F32 => Value::F32(
            values
                .iter()
                .map(|&value| {
                    let value = value as f32;
                    if value.is_finite() {
                        Ok(value)
                    } else {
                        Err(invalid("classical f32 overflow"))
                    }
                })
                .collect::<Result<_, _>>()?,
        ),
        Scalar::F64 => Value::F64(values.to_vec()),
    })
}

impl ClassicalStop {
    pub(crate) fn answer(&self, values: &[Value]) -> Result<Vec<f64>, Error> {
        if values.len() != self.answer_types.len() {
            return Err(invalid(
                "classical answer field count differs from the schema",
            ));
        }
        let mut output = Vec::new();
        for (answer, field) in values.iter().zip(&self.answer_types) {
            let start = output.len();
            match (answer, field.scalar) {
                (Value::U8(values), Scalar::U8) => {
                    output.extend(values.iter().copied().map(f64::from));
                }
                (Value::I32(values), Scalar::I32) => {
                    output.extend(values.iter().copied().map(f64::from));
                }
                (Value::I64(values), Scalar::I64) => {
                    for &value in values {
                        if value.unsigned_abs() >= 1_u64 << 53 {
                            return Err(invalid(
                                "classical answer exceeds the safe f64 integer range",
                            ));
                        }
                        output.push(value as f64);
                    }
                }
                (Value::F32(values), Scalar::F32) => {
                    output.extend(values.iter().copied().map(f64::from));
                }
                (Value::F64(values), Scalar::F64) => output.extend(values),
                _ => {
                    return Err(invalid(
                        "classical answer field type differs from the schema",
                    ));
                }
            }
            if output.len() - start != field.num_elements as usize {
                return Err(invalid(
                    "classical answer field length differs from the schema",
                ));
            }
        }
        Ok(output)
    }
}

/// The caller must keep the native module live through the discovery call.
pub(crate) unsafe fn next_classical_call(
    module: sys::cqp_module,
    path: &[&[i64]],
) -> Result<Option<ClassicalStop>, Error> {
    let entries: Vec<_> = path
        .iter()
        .map(|entry| sys::cqp_span_i64 {
            data: entry.as_ptr(),
            size: entry.len(),
        })
        .collect();
    // SAFETY: All zero fields are valid empty views.
    let mut raw: sys::cqp_classical_call_stop = unsafe { mem::zeroed() };
    raw.size = mem::size_of::<sys::cqp_classical_call_stop>();
    // SAFETY: The caller owns the module and the path views and output stay live.
    let status = unsafe {
        sys::cqp_module_next_classical_call(module, entries.as_ptr(), entries.len(), &mut raw)
    };
    let _storage = Buffer(raw.storage);
    check_status(status)?;
    if raw.found == 0 {
        return Ok(None);
    }
    if raw.function.is_null() || raw.index < 0 || !raw.start_ns.is_finite() {
        return Err(native("invalid classical call stop"));
    }
    // SAFETY: The native buffer owns the terminated function name.
    let function = unsafe { CStr::from_ptr(raw.function) }
        .to_str()
        .map_err(|_| native("callable name is not UTF-8"))?
        .to_owned();
    // SAFETY: The native buffer owns both arrays of terminated strings.
    let (inputs, results) = unsafe {
        (
            types(raw.input_types, raw.input_count)?,
            types(raw.result_types, raw.result_count)?,
        )
    };
    let schema = Schema::new(
        &inputs.iter().map(String::as_str).collect::<Vec<_>>(),
        &results.iter().map(String::as_str).collect::<Vec<_>>(),
    )?;
    let numbers = if raw.input_values.size == 0 {
        &[][..]
    } else {
        if raw.input_values.data.is_null()
            || raw.input_values.size > isize::MAX as usize / mem::size_of::<f64>()
        {
            return Err(native("invalid classical values array"));
        }
        // SAFETY: The native buffer owns these flattened argument values.
        unsafe { slice::from_raw_parts(raw.input_values.data, raw.input_values.size) }
    };
    let mut offset = 0;
    let arguments = schema
        .fields(Part::Arguments)
        .iter()
        .map(|field| {
            let end = offset + field.num_elements as usize;
            let values = numbers
                .get(offset..end)
                .ok_or_else(|| native("classical values do not match their types"))?;
            offset = end;
            argument(*field, values)
        })
        .collect::<Result<Vec<_>, _>>()?;
    if offset != numbers.len() {
        return Err(native("classical call has extra argument values"));
    }
    Ok(Some(ClassicalStop {
        index: raw.index,
        start_ns: raw.start_ns,
        function,
        arguments,
        answer_types: schema.fields(Part::Results).to_vec(),
    }))
}
