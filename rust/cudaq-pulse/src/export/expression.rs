// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, fmt};

use serde::{Deserialize, Deserializer, de};
use serde_json::Value;

/// A scalar from an exported runtime expression.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    /// Boolean value.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// 64-bit floating-point value.
    Float(f64),
}

impl Scalar {
    fn from_value(value: &Value) -> Option<Self> {
        match value {
            Value::Bool(value) => Some(Self::Bool(*value)),
            Value::Number(value) if value.is_f64() => value.as_f64().map(Self::Float),
            Value::Number(value) => value.as_i64().map(Self::Int),
            _ => None,
        }
    }

    fn truth(self) -> bool {
        match self {
            Self::Bool(value) => value,
            Self::Int(value) => value != 0,
            Self::Float(value) => value != 0.0,
        }
    }

    pub(crate) fn real(self) -> f64 {
        match self {
            Self::Bool(value) => f64::from(u8::from(value)),
            Self::Int(value) => value as f64,
            Self::Float(value) => value,
        }
    }

    fn integer(self) -> Result<i64, ExpressionError> {
        match self {
            Self::Bool(value) => Ok(i64::from(value)),
            Self::Int(value) => Ok(value),
            Self::Float(value)
                if (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0)
                    .contains(&value.trunc()) =>
            {
                Ok(value as i64)
            }
            Self::Float(value) => Err(ExpressionError::Execution(format!(
                "{value} cannot be converted to a signed 64-bit integer"
            ))),
        }
    }

    fn cast(self, kind: ScalarKind) -> Result<Self, ExpressionError> {
        Ok(match kind {
            ScalarKind::Bool => Self::Bool(self.truth()),
            ScalarKind::Int => Self::Int(self.integer()?),
            ScalarKind::Float => Self::Float(self.real()),
        })
    }
}

impl<'de> Deserialize<'de> for Scalar {
    fn deserialize<D: Deserializer<'de>>(decoder: D) -> Result<Self, D::Error> {
        Self::from_value(&Value::deserialize(decoder)?)
            .ok_or_else(|| de::Error::custom("expected a controller scalar"))
    }
}

/// Scalar type used to interpret expression operands.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ScalarKind {
    /// Boolean values, using truth conversion for numeric operands.
    Bool,
    /// Signed 64-bit integer values.
    Int,
    /// 64-bit floating-point values.
    Float,
}

/// Opcode of a runtime expression term in a controller program.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ExpressionOp {
    /// Add two operands.
    Add,
    /// Subtract the second operand from the first.
    Sub,
    /// Multiply two operands.
    Mul,
    /// Divide two operands, truncating toward zero for signed integers.
    Div,
    /// Negate the operand.
    Neg,
    /// Take the larger of two operands.
    Max,
    /// Take the smaller of two operands.
    Min,
    /// Test whether the operands are equal.
    Eq,
    /// Test whether the operands differ.
    Ne,
    /// Test whether the first operand is smaller.
    Lt,
    /// Test whether the first operand is smaller or equal.
    Le,
    /// Test whether the first operand is larger.
    Gt,
    /// Test whether the first operand is larger or equal.
    Ge,
    /// Divide signed integers, rounding the quotient down.
    FloorDiv,
    /// Take the signed integer remainder from truncated division.
    Rem,
    /// Convert an integer operand to a floating-point value.
    ToFloat,
    /// Convert the operand to an integer, truncating fractional parts toward zero.
    ToInt,
    /// Convert program cycles to controller cycles using the term's ratio.
    ControllerCycles,
    /// Choose between the second and third operands using the first as a condition.
    Select,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[doc = include_str!("../python_links/export/ExpressionTerm.md")]
pub struct ExpressionTerm {
    /// Operation applied to the term's operands.
    pub op: ExpressionOp,
    /// Declared scalar type used to interpret the operands.
    #[serde(rename = "type")]
    pub kind: ScalarKind,
    /// Ordered operands of the operation.
    pub of: Vec<Expression>,
    /// Shared terms of a whole expression, indexed by references in its body.
    #[serde(default)]
    pub terms: Vec<Self>,
    /// Numerator of the controller-clock conversion ratio.
    pub num: Option<i64>,
    /// Denominator of the controller-clock conversion ratio.
    pub den: Option<i64>,
    /// Required alignment of the input time in program clock cycles.
    pub timestep: Option<i64>,
}

/// Runtime value or operation encoded in a controller document.
#[derive(Clone, Debug, PartialEq)]
pub enum Expression {
    /// An inline scalar operand.
    Scalar(Scalar),
    /// An explicitly tagged scalar constant.
    Constant {
        /// Scalar stored by the constant.
        value: Scalar,
    },
    /// A reference to a measured level.
    Readout {
        /// Exported readout event index.
        readout: usize,
    },
    /// A reference to an element of a classical reply.
    Answer {
        /// Exported classical reply event index.
        answer: usize,
        /// Zero-based result index within the reply.
        result: usize,
    },
    /// A reference to an earlier shared term.
    Shared {
        /// Index of the earlier term in the whole expression's term table.
        term: usize,
    },
    /// An operation with one or more operands.
    Operation(Box<ExpressionTerm>),
}

impl<'de> Deserialize<'de> for Expression {
    fn deserialize<D: Deserializer<'de>>(decoder: D) -> Result<Self, D::Error> {
        let mut value = Value::deserialize(decoder)?;
        let Some(object) = value.as_object_mut() else {
            return Scalar::from_value(&value)
                .map(Self::Scalar)
                .ok_or_else(|| de::Error::custom("expected a controller expression or scalar"));
        };
        let index = |value| serde_json::from_value(value).map_err(de::Error::custom);
        if let Some(value) = object.remove("const") {
            let value = Scalar::from_value(&value)
                .ok_or_else(|| de::Error::custom("expected a scalar expression constant"))?;
            return Ok(Self::Constant { value });
        }
        if let Some(value) = object.remove("readout") {
            return Ok(Self::Readout {
                readout: index(value)?,
            });
        }
        if let Some(value) = object.remove("answer") {
            let result = object
                .remove("result")
                .ok_or_else(|| de::Error::missing_field("result"))?;
            return Ok(Self::Answer {
                answer: index(value)?,
                result: index(result)?,
            });
        }
        if let Some(value) = object.remove("term") {
            return Ok(Self::Shared {
                term: index(value)?,
            });
        }
        let term = serde_json::from_value(value).map_err(de::Error::custom)?;
        Ok(Self::Operation(Box::new(term)))
    }
}

/// Failure encountered when evaluating a controller expression.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExpressionError {
    /// Malformed expression or unsupported operation.
    Invalid(&'static str),
    /// No measured level supplied for the given readout event.
    MissingReadout(usize),
    /// No value supplied for an element of a classical reply.
    MissingAnswer {
        /// Exported classical reply event index.
        event: usize,
        /// Zero-based result index within the reply.
        result: usize,
    },
    /// An evaluation error that causes the controller to fail the run.
    Execution(String),
}

impl fmt::Display for ExpressionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::MissingReadout(index) => write!(f, "no level given for readout event {index}"),
            Self::MissingAnswer { event, result } => {
                write!(f, "no result {result} given for answer event {event}")
            }
            Self::Execution(message) => write!(f, "the controller fails the run: {message}"),
        }
    }
}

impl std::error::Error for ExpressionError {}

/// Evaluate a runtime expression with given readout levels and host answers.
#[doc = include_str!("../python_links/export/evaluate_expression.md")]
pub fn evaluate_expression(
    expression: &Expression,
    readouts: &BTreeMap<usize, i64>,
    answers: &BTreeMap<usize, Vec<Scalar>>,
) -> Result<Scalar, ExpressionError> {
    enum Work<'a> {
        Evaluate(&'a Expression, usize),
        Begin(&'a ExpressionTerm, usize),
        Apply(&'a ExpressionTerm),
        Remember(usize),
    }

    let (terms, mut work) = match expression {
        Expression::Operation(node) => (&node.terms[..], vec![Work::Begin(node, node.terms.len())]),
        _ => (&[][..], vec![Work::Evaluate(expression, 0)]),
    };
    let mut values = Vec::new();
    let mut known = vec![None; terms.len()];
    while let Some(next) = work.pop() {
        match next {
            Work::Evaluate(operand, earlier) => match operand {
                Expression::Scalar(value) | Expression::Constant { value } => values.push(*value),
                Expression::Readout { readout } => values.push(Scalar::Int(
                    *readouts
                        .get(readout)
                        .ok_or(ExpressionError::MissingReadout(*readout))?,
                )),
                Expression::Answer { answer, result } => values.push(
                    *answers
                        .get(answer)
                        .and_then(|reply| reply.get(*result))
                        .ok_or(ExpressionError::MissingAnswer {
                            event: *answer,
                            result: *result,
                        })?,
                ),
                Expression::Shared { term } if *term < earlier => {
                    if let Some(value) = known[*term] {
                        values.push(value);
                    } else {
                        if !terms[*term].terms.is_empty() {
                            return Err(ExpressionError::Invalid(
                                "only a whole expression can have terms",
                            ));
                        }
                        work.push(Work::Remember(*term));
                        work.push(Work::Begin(&terms[*term], *term));
                    }
                }
                Expression::Shared { .. } => {
                    return Err(ExpressionError::Invalid(
                        "expression must refer to an earlier term",
                    ));
                }
                Expression::Operation(term) if term.terms.is_empty() => {
                    work.push(Work::Begin(term, earlier));
                }
                Expression::Operation(_) => {
                    return Err(ExpressionError::Invalid(
                        "only a whole expression can have terms",
                    ));
                }
            },
            Work::Remember(index) => known[index] = values.last().copied(),
            Work::Begin(term, earlier) => {
                work.push(Work::Apply(term));
                work.extend(
                    term.of
                        .iter()
                        .rev()
                        .map(|value| Work::Evaluate(value, earlier)),
                );
            }
            Work::Apply(term) => {
                let start = values.len() - term.of.len();
                let result = compute(term, &values[start..])?;
                values.truncate(start);
                values.push(result);
            }
        }
    }
    values
        .pop()
        .ok_or(ExpressionError::Invalid("empty expression"))
}

fn compare<T: PartialOrd>(op: ExpressionOp, a: T, b: T) -> Option<bool> {
    use ExpressionOp as Op;
    Some(match op {
        Op::Eq => a == b,
        Op::Ne => a != b,
        Op::Lt => a < b,
        Op::Le => a <= b,
        Op::Gt => a > b,
        Op::Ge => a >= b,
        _ => return None,
    })
}

fn compute(term: &ExpressionTerm, values: &[Scalar]) -> Result<Scalar, ExpressionError> {
    use ExpressionOp as Op;
    let op = term.op;
    let kind = term.kind;
    match (op, values) {
        (Op::Select, [condition, yes, no]) => {
            return if condition.truth() { *yes } else { *no }.cast(kind);
        }
        (Op::ToFloat, [a]) => return Ok(Scalar::Float(a.integer()? as f64)),
        (Op::ToInt, [a]) => return Ok(Scalar::Int(a.integer()?)),
        (Op::ControllerCycles, [a]) => {
            let cycles = a.integer()?;
            let (Some(num), Some(den), Some(step)) = (term.num, term.den, term.timestep) else {
                return Err(ExpressionError::Invalid(
                    "controller cycles needs num, den, and timestep",
                ));
            };
            if num <= 0 || den <= 0 || step <= 0 || cycles % step != 0 {
                return Err(ExpressionError::Execution(format!(
                    "cannot convert {cycles} program cycles on timestep {step}"
                )));
            }
            let own = (i128::from(cycles) * i128::from(num)).div_euclid(i128::from(den));
            return i64::try_from(own).map(Scalar::Int).map_err(|_| {
                ExpressionError::Execution("controller cycle count is out of range".into())
            });
        }
        (Op::Neg, [a]) => {
            return match a.cast(kind)? {
                Scalar::Float(value) => Ok(Scalar::Float(-value)),
                value => Ok(Scalar::Int(value.integer()?.wrapping_neg())),
            };
        }
        (Op::Select | Op::ToFloat | Op::ToInt | Op::ControllerCycles | Op::Neg, _) => {
            return Err(ExpressionError::Invalid(
                "incorrect number of expression operands",
            ));
        }
        _ => {}
    }
    let [a, b] = values else {
        return Err(ExpressionError::Invalid(
            "binary expression needs two operands",
        ));
    };
    if kind == ScalarKind::Float {
        let (a, b) = (a.real(), b.real());
        if let Some(value) = compare(op, a, b) {
            return Ok(Scalar::Bool(value));
        }
        return Ok(Scalar::Float(match op {
            Op::Add => a + b,
            Op::Sub => a - b,
            Op::Mul => a * b,
            Op::Div => a / b,
            Op::Max => {
                if a > b {
                    a
                } else {
                    b
                }
            }
            Op::Min => {
                if a < b {
                    a
                } else {
                    b
                }
            }
            _ => return Err(ExpressionError::Invalid("invalid floating-point operation")),
        }));
    }

    let a = a.cast(kind)?;
    let b = b.cast(kind)?;
    let (x, y) = (a.integer()?, b.integer()?);
    if let Some(value) = compare(op, x, y) {
        return Ok(Scalar::Bool(value));
    }
    Ok(Scalar::Int(match op {
        Op::Add => x.wrapping_add(y),
        Op::Sub => x.wrapping_sub(y),
        Op::Mul => x.wrapping_mul(y),
        Op::Max => return Ok(if x > y { a } else { b }),
        Op::Min => return Ok(if x < y { a } else { b }),
        Op::Div | Op::Rem | Op::FloorDiv => {
            let quotient = x
                .checked_div(y)
                .ok_or_else(|| ExpressionError::Execution(format!("{op:?} of {x} by {y}")))?;
            let remainder = x % y;
            match op {
                Op::Rem => remainder,
                Op::FloorDiv if remainder != 0 && (x < 0) != (y < 0) => quotient - 1,
                _ => quotient,
            }
        }
        _ => return Err(ExpressionError::Invalid("invalid integer operation")),
    }))
}
