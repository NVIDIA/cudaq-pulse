// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse_sys as sys;

use super::CallRecord;
use crate::{
    ClassicalIqCall, Error,
    wire::{FieldType, Part, Scalar, Schema, Value, answer_length_message},
};

/// A host function for a bounded classical call, with values in wire order.
pub type CallHandler<'a> = dyn Fn(&[Value]) -> Result<Vec<Value>, Error> + 'a;

/// Match a callback to the exact name declared by a scheduled program.
#[derive(Clone, Copy)]
pub struct ClassicalHandler<'a> {
    /// Classical function name as declared in the scheduled program.
    pub function: &'a str,
    /// Callback taking decoded arguments and returning values in wire order.
    pub handle: &'a CallHandler<'a>,
}

/// A host function that also reads calls already made on the current branch.
pub type CallHandlerWithHistory<'a> =
    dyn Fn(&[Value], &[CallRecord]) -> Result<Vec<Value>, Error> + 'a;

/// Match a branch-history callback to a declared classical function.
#[derive(Clone, Copy)]
pub struct ClassicalHandlerWithHistory<'a> {
    /// Classical function name as declared in the scheduled program.
    pub function: &'a str,
    /// Callback taking decoded arguments and previous calls on the current branch.
    pub handle: &'a CallHandlerWithHistory<'a>,
}

#[derive(Clone, Copy)]
pub(super) enum Handler<'a> {
    Plain(&'a CallHandler<'a>),
    WithHistory(&'a CallHandlerWithHistory<'a>),
}

impl Handler<'_> {
    pub(super) fn call(
        self,
        arguments: &[Value],
        history: &[CallRecord],
    ) -> Result<Vec<Value>, Error> {
        match self {
            Self::Plain(handle) => handle(arguments),
            Self::WithHistory(handle) => handle(arguments, history),
        }
    }
}

pub(crate) struct ClassicalStop {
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
    pub(crate) fn schema(call: &ClassicalIqCall) -> Result<Schema, Error> {
        Schema::new(
            &call
                .input_types
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            &call
                .result_types
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
        )
    }

    pub(crate) fn decode(schema: &Schema, input: &[f64]) -> Result<Self, Error> {
        let mut offset = 0;
        let arguments = schema
            .fields(Part::Arguments)
            .iter()
            .map(|field| {
                let end = offset + field.num_elements as usize;
                let values = input
                    .get(offset..end)
                    .ok_or_else(|| native("classical values do not match their types"))?;
                offset = end;
                argument(*field, values)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if offset != input.len() {
            return Err(native("classical call has extra argument values"));
        }
        Ok(Self {
            arguments,
            answer_types: schema.fields(Part::Results).to_vec(),
        })
    }

    pub(crate) fn answer(&self, function: &str, values: &[Value]) -> Result<Vec<f64>, Error> {
        if values.len() != self.answer_types.len() {
            return Err(invalid(
                "classical answer field count differs from the schema",
            ));
        }
        let mut output = Vec::new();
        for (index, (answer, field)) in values.iter().zip(&self.answer_types).enumerate() {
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
                return Err(invalid(answer_length_message(
                    function,
                    index + 1,
                    *field,
                    output.len() - start,
                )));
            }
        }
        Ok(output)
    }
}
