// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    marker::PhantomData,
    ops::{Add, Div, Mul, Neg, Sub},
    sync::Arc,
};

use super::{BuildError, BuildResult, Condition, KernelBuilder, Value, bits, float_bits, word};
use crate::packed_schema as packed;

/// Scalar types supported by recorded numeric expressions.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum NumericType {
    /// Signed 64-bit integer.
    I64,
    /// 64-bit floating-point number.
    F64,
}

impl NumericType {
    fn word(self) -> i64 {
        match self {
            Self::I64 => packed::NUMERIC_TYPE_I64,
            Self::F64 => packed::NUMERIC_TYPE_F64,
        }
    }

    /// Return the Rust type spelling used in diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            Self::I64 => "i64",
            Self::F64 => "f64",
        }
    }
}

/// A callable argument used inside a recorded numeric expression.
#[derive(Clone, Debug)]
pub struct Param<T> {
    index: usize,
    name: Arc<str>,
    dtype: NumericType,
    marker: PhantomData<T>,
}

impl<T> Param<T> {
    /// Make a recorded expression that reads this parameter.
    pub fn expr(&self) -> Expr {
        Expr::parameter(self.index, self.name.clone(), self.dtype)
    }
}

impl Param<f64> {
    /// Describe a floating-point argument by its position and name.
    pub fn new(index: usize, name: impl Into<Arc<str>>) -> Self {
        Self {
            index,
            name: name.into(),
            dtype: NumericType::F64,
            marker: PhantomData,
        }
    }
}

impl Param<i64> {
    /// Describe a signed integer argument by its position and name.
    pub fn new(index: usize, name: impl Into<Arc<str>>) -> Self {
        Self {
            index,
            name: name.into(),
            dtype: NumericType::I64,
            marker: PhantomData,
        }
    }
}

impl<T> From<&Param<T>> for Expr {
    fn from(parameter: &Param<T>) -> Self {
        parameter.expr()
    }
}

/// Recorded numeric expression over constants, parameters, and runtime values.
///
/// An expression is evaluated by the program. Host code can compose it
/// and supply it to a pulse operation.
///
/// ```compile_fail,E0277
/// # // parity: symbolic_float
/// use cudaq_pulse::Param;
///
/// let theta = Param::<f64>::new(0, "theta").expr();
/// let _concrete: f64 = theta.into();
/// ```
#[derive(Clone, Debug)]
#[doc = include_str!("../python_links/Expr.md")]
pub struct Expr(Arc<Node>);

#[derive(Debug)]
enum Node {
    Integer(i64),
    Float(f64),
    Parameter {
        index: usize,
        name: Arc<str>,
        dtype: NumericType,
    },
    Cast(Expr, NumericType),
    Binary(Operator, Expr, Expr),
    Neg(Expr),
    Ceil(Expr),
    Max(Expr, Expr),
    Select(Condition, Expr, Expr),
    Answer(Value, NumericType),
}

#[derive(Clone, Copy, Debug)]
enum Operator {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
}

impl Operator {
    fn word(self) -> i64 {
        match self {
            Self::Add => packed::BINARY_OP_ADD,
            Self::Sub => packed::BINARY_OP_SUB,
            Self::Mul => packed::BINARY_OP_MUL,
            Self::Div => packed::BINARY_OP_DIV,
            Self::FloorDiv => packed::BINARY_OP_FLOORDIV,
            Self::Mod => packed::BINARY_OP_MOD,
        }
    }
}

impl Expr {
    fn parameter(index: usize, name: impl Into<Arc<str>>, dtype: NumericType) -> Self {
        Self(Arc::new(Node::Parameter {
            index,
            name: name.into(),
            dtype,
        }))
    }

    pub(crate) fn literal_integer(&self) -> Option<i64> {
        match self.0.as_ref() {
            Node::Integer(value) => Some(*value),
            _ => None,
        }
    }

    /// Choose between two expressions when a recorded condition runs.
    pub fn select(
        condition: impl Into<Condition>,
        then: impl Into<Self>,
        other: impl Into<Self>,
    ) -> Self {
        Self(Arc::new(Node::Select(
            condition.into(),
            then.into(),
            other.into(),
        )))
    }

    pub(super) fn answer(value: Value, dtype: NumericType) -> Self {
        Self(Arc::new(Node::Answer(value, dtype)))
    }

    pub(super) fn contains_runtime_choice(&self) -> bool {
        let mut pending = vec![self];
        while let Some(expression) = pending.pop() {
            match expression.0.as_ref() {
                Node::Answer(..) | Node::Select(..) => return true,
                Node::Binary(_, lhs, rhs) | Node::Max(lhs, rhs) => pending.extend([lhs, rhs]),
                Node::Cast(value, _) | Node::Neg(value) | Node::Ceil(value) => pending.push(value),
                _ => {}
            }
        }
        false
    }

    pub(super) fn uses_float_parameter(&self) -> bool {
        let mut pending = vec![self];
        while let Some(expression) = pending.pop() {
            match expression.0.as_ref() {
                Node::Parameter {
                    dtype: NumericType::F64,
                    ..
                } => return true,
                Node::Binary(_, lhs, rhs) | Node::Max(lhs, rhs) | Node::Select(_, lhs, rhs) => {
                    pending.extend([lhs, rhs]);
                }
                Node::Cast(value, _) | Node::Neg(value) | Node::Ceil(value) => pending.push(value),
                _ => {}
            }
        }
        false
    }

    /// Explicitly convert this expression to the requested numeric type.
    pub fn cast(self, dtype: NumericType) -> Self {
        Self(Arc::new(Node::Cast(self, dtype)))
    }

    /// Record integer division with the quotient rounded down.
    pub fn floor_div(self, other: impl Into<Self>) -> Self {
        self.binary(Operator::FloorDiv, other)
    }

    /// Record a signed integer remainder with the dividend's sign.
    pub fn modulo(self, other: impl Into<Self>) -> Self {
        self.binary(Operator::Mod, other)
    }

    /// Record the smallest integral floating-point value at or above the operand.
    pub fn ceil(self) -> Self {
        Self(Arc::new(Node::Ceil(self)))
    }

    /// Record the larger of two operands after floating-point conversion.
    pub fn max(self, other: impl Into<Self>) -> Self {
        Self(Arc::new(Node::Max(self, other.into())))
    }

    fn binary(self, op: Operator, other: impl Into<Self>) -> Self {
        Self(Arc::new(Node::Binary(op, self, other.into())))
    }

    fn intrinsic_type(&self) -> Option<NumericType> {
        match self.0.as_ref() {
            Node::Integer(_) => Some(NumericType::I64),
            Node::Float(_) | Node::Ceil(_) | Node::Max(_, _) => Some(NumericType::F64),
            Node::Parameter { dtype, .. } | Node::Cast(_, dtype) | Node::Answer(_, dtype) => {
                Some(*dtype)
            }
            Node::Binary(Operator::Div, ..) => Some(NumericType::F64),
            Node::Binary(Operator::FloorDiv | Operator::Mod, ..) => Some(NumericType::I64),
            _ => None,
        }
    }

    pub(super) fn literal_float(&self) -> BuildResult<Option<f64>> {
        match self.0.as_ref() {
            Node::Integer(value) => Ok(Some(*value as f64)),
            Node::Float(value) => float_bits(*value).map(|_| Some(*value)),
            _ => Ok(None),
        }
    }
}

impl From<i64> for Expr {
    fn from(value: i64) -> Self {
        Self(Arc::new(Node::Integer(value)))
    }
}

impl From<i32> for Expr {
    fn from(value: i32) -> Self {
        Self::from(i64::from(value))
    }
}

impl From<f64> for Expr {
    fn from(value: f64) -> Self {
        Self(Arc::new(Node::Float(value)))
    }
}

impl<T: Into<Expr>> Add<T> for Expr {
    type Output = Self;

    fn add(self, rhs: T) -> Self {
        self.binary(Operator::Add, rhs)
    }
}

impl<T: Into<Expr>> Sub<T> for Expr {
    type Output = Self;

    fn sub(self, rhs: T) -> Self {
        self.binary(Operator::Sub, rhs)
    }
}

impl<T: Into<Expr>> Mul<T> for Expr {
    type Output = Self;

    fn mul(self, rhs: T) -> Self {
        self.binary(Operator::Mul, rhs)
    }
}

impl<T: Into<Expr>> Div<T> for Expr {
    type Output = Self;

    fn div(self, rhs: T) -> Self {
        self.binary(Operator::Div, rhs)
    }
}

impl Neg for Expr {
    type Output = Self;

    fn neg(self) -> Self {
        Self(Arc::new(Node::Neg(self)))
    }
}

/// Position, name, and type of a recorded numeric parameter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParameterInfo {
    /// Argument position assigned when recording the kernel.
    pub index: usize,
    /// Parameter name used in diagnostics and metadata.
    pub name: Arc<str>,
    /// Numeric type required by the parameter.
    pub dtype: NumericType,
}

#[cfg(feature = "macros")]
pub(crate) fn float_array_element_name(name: &str, index: usize) -> String {
    format!("{name}[{index}]")
}

pub(super) type NumericKey = (usize, NumericType);

impl KernelBuilder<'_> {
    /// Iterate over the numeric parameters recorded so far.
    #[cfg(test)]
    pub(crate) fn parameters(&self) -> impl Iterator<Item = &ParameterInfo> {
        self.parameters.values().map(|(info, _)| info)
    }

    /// Declare a numeric argument before recording its uses.
    #[cfg(feature = "macros")]
    #[track_caller]
    pub(crate) fn declare_numeric_parameter(
        &mut self,
        index: usize,
        name: &'static str,
        dtype: NumericType,
    ) -> BuildResult<Expr> {
        let expression = Expr::parameter(index, name, dtype);
        self.numeric(&expression, dtype)?;
        Ok(expression)
    }

    /// Declare the contiguous numeric slots of a runtime float array.
    #[cfg(feature = "macros")]
    #[track_caller]
    pub(crate) fn declare_float_array<const N: usize>(
        &mut self,
        first: usize,
        name: &'static str,
    ) -> BuildResult<[Expr; N]> {
        first.checked_add(N).ok_or(BuildError::ValueOverflow)?;
        let expressions = std::array::from_fn(|index| {
            Expr::parameter(
                first + index,
                float_array_element_name(name, index),
                NumericType::F64,
            )
        });
        for expression in &expressions {
            self.numeric(expression, NumericType::F64)?;
        }
        Ok(expressions)
    }

    #[track_caller]
    pub(super) fn float_operand(
        &mut self,
        expression: &Expr,
        slot: usize,
        mask: &mut u16,
    ) -> BuildResult<i64> {
        if let Some(value) = expression.literal_float()? {
            return Ok(bits(value));
        }
        *mask |= 1 << slot;
        self.numeric(expression, NumericType::F64)
    }

    #[track_caller]
    pub(super) fn numeric(&mut self, expr: &Expr, expected: NumericType) -> BuildResult<i64> {
        let result = self.numeric_inner(expr, expected);
        if result.is_err() {
            self.aborted = true;
        }
        result
    }

    #[track_caller]
    fn numeric_inner(&mut self, expr: &Expr, expected: NumericType) -> BuildResult<i64> {
        let key = (Arc::as_ptr(&expr.0) as usize, expected);
        if let Some((_, id)) = self.numeric_values.get(&key) {
            return Ok(*id);
        }

        let (id, dtype) = match expr.0.as_ref() {
            Node::Integer(value) => {
                let raw = match expected {
                    NumericType::I64 => *value,
                    NumericType::F64 => bits(*value as f64),
                };
                let result = self.reserve(1)?;
                self.emit(packed::write_num_const, &[result, expected.word(), raw], 0)?;
                return Ok(result);
            }
            Node::Float(value) => {
                if expected != NumericType::F64 {
                    return Err(BuildError::InvalidInput(
                        "integer expression needs an explicit cast",
                    ));
                }
                let raw = float_bits(*value)?;
                let result = self.reserve(1)?;
                self.emit(packed::write_num_const, &[result, expected.word(), raw], 0)?;
                return Ok(result);
            }
            Node::Parameter { index, name, dtype } => {
                let id = if let Some((previous, id)) = self.parameters.get(index) {
                    if previous.dtype != *dtype || previous.name != *name {
                        return Err(BuildError::InvalidInput(
                            "parameter index has another declaration",
                        ));
                    }
                    *id
                } else {
                    let id = self.reserve(1)?;
                    self.emit(packed::write_param, &[id, word(*index)?], 0)?;
                    self.parameters.insert(
                        *index,
                        (
                            ParameterInfo {
                                index: *index,
                                name: name.clone(),
                                dtype: *dtype,
                            },
                            id,
                        ),
                    );
                    id
                };
                return self.numeric_cast(id, *dtype, expected);
            }
            Node::Cast(inner, dtype) => {
                let source = inner.intrinsic_type().unwrap_or(match dtype {
                    NumericType::I64 => NumericType::F64,
                    NumericType::F64 => NumericType::I64,
                });
                let original = self.numeric(inner, source)?;
                let cast = self.numeric_cast(original, source, *dtype)?;
                let final_id = self.numeric_cast(cast, *dtype, expected)?;
                if final_id != original {
                    self.cache_numeric(key, expr, final_id);
                }
                return Ok(final_id);
            }
            Node::Binary(operator, lhs, rhs) => {
                let dtype = match operator {
                    Operator::Div => NumericType::F64,
                    Operator::FloorDiv | Operator::Mod => NumericType::I64,
                    _ => expected,
                };
                let left = self.numeric(lhs, dtype)?;
                let right = self.numeric(rhs, dtype)?;
                let id = self.reserve(1)?;
                self.emit(
                    packed::write_num_binary,
                    &[id, dtype.word(), operator.word(), left, right],
                    0,
                )?;
                (id, dtype)
            }
            Node::Neg(operand) => {
                let source = self.numeric(operand, expected)?;
                let id = self.reserve(1)?;
                self.emit(packed::write_num_neg, &[id, expected.word(), source], 0)?;
                (id, expected)
            }
            Node::Ceil(operand) => {
                let source = self.numeric(operand, NumericType::F64)?;
                let id = self.reserve(1)?;
                self.emit(packed::write_num_ceil, &[id, source], 0)?;
                (id, NumericType::F64)
            }
            Node::Max(lhs, rhs) => {
                let left = self.numeric(lhs, NumericType::F64)?;
                let right = self.numeric(rhs, NumericType::F64)?;
                let id = self.reserve(1)?;
                self.emit(packed::write_num_max, &[id, left, right], 0)?;
                (id, NumericType::F64)
            }
            Node::Select(condition, then, other) => {
                let condition = self.condition_id(*condition)?;
                let then = self.numeric(then, expected)?;
                let other = self.numeric(other, expected)?;
                (self.select_id(condition, then, other)?, expected)
            }
            Node::Answer(value, dtype) => {
                let id = self.value_id(*value)?;
                return self.numeric_cast(id, *dtype, expected);
            }
        };
        let result = self.numeric_cast(id, dtype, expected)?;
        self.cache_numeric(key, expr, result);
        Ok(result)
    }

    #[track_caller]
    fn cache_numeric(&mut self, key: NumericKey, expr: &Expr, id: i64) {
        self.numeric_values.insert(key, (expr.clone(), id));
        self.numeric_order.push(key);
    }

    #[track_caller]
    pub(super) fn forget_numeric(&mut self, from: usize) {
        for key in self.numeric_order.drain(from..) {
            self.numeric_values.remove(&key);
        }
    }

    #[track_caller]
    fn numeric_cast(
        &mut self,
        id: i64,
        source: NumericType,
        target: NumericType,
    ) -> BuildResult<i64> {
        if source == target {
            return Ok(id);
        }
        let result = self.reserve(1)?;
        self.emit(
            packed::write_num_cast,
            &[result, source.word(), target.word(), id],
            0,
        )?;
        Ok(result)
    }

    #[track_caller]
    pub(super) fn select_id(&mut self, condition: i64, then: i64, other: i64) -> BuildResult<i64> {
        let result = self.reserve(1)?;
        self.emit(packed::write_select, &[result, condition, then, other], 0)?;
        Ok(result)
    }
}
