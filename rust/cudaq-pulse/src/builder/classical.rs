// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::borrow::Cow;

use super::{
    BuildError, BuildResult, Condition, ConditionKind, Expr, KernelBuilder, Measurement,
    NumericType, Value, bits, regions::text_words, word,
};
use crate::classical::qec;
use crate::packed_schema as packed;

/// A fixed classical wire descriptor used by the native compiler.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClassicalType {
    Bits(usize),
    Levels(usize),
    Iq(usize),
    U8,
    I32,
    I64,
    F32,
    F64,
    U8Array(usize),
    I32Array(usize),
    F32Array(usize),
    F64Array(usize),
}

impl ClassicalType {
    fn descriptor(self) -> String {
        match self {
            Self::Bits(count) => format!("bits:{count}"),
            Self::Levels(count) => format!("levels:{count}"),
            Self::Iq(count) => format!("iq:{count}"),
            Self::U8 => "u8".into(),
            Self::I32 => "i32".into(),
            Self::I64 => "i64".into(),
            Self::F32 => "f32".into(),
            Self::F64 => "f64".into(),
            Self::U8Array(count) => format!("u8[{count}]"),
            Self::I32Array(count) => format!("i32[{count}]"),
            Self::F32Array(count) => format!("f32[{count}]"),
            Self::F64Array(count) => format!("f64[{count}]"),
        }
    }

    fn count(self) -> usize {
        match self {
            Self::Bits(count)
            | Self::Levels(count)
            | Self::Iq(count)
            | Self::U8Array(count)
            | Self::I32Array(count)
            | Self::F32Array(count)
            | Self::F64Array(count) => count,
            _ => 1,
        }
    }

    fn input_type(self) -> Option<NumericType> {
        match self {
            Self::Bits(_) | Self::Levels(_) | Self::Iq(_) => None,
            Self::F32 | Self::F64 | Self::F32Array(_) | Self::F64Array(_) => Some(NumericType::F64),
            _ => Some(NumericType::I64),
        }
    }

    fn answer_type(self) -> Option<NumericType> {
        match self {
            Self::Bits(_) => None,
            Self::Levels(_) => Some(NumericType::I64),
            Self::Iq(_) => Some(NumericType::F64),
            ty => ty.input_type(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum LatencyMode {
    #[default]
    Bounded,
    Timeout(f64),
    Blocking,
}

/// A declaration with a resolved wire signature and link index.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/builder/ClassicalFunction.md")]
pub struct ClassicalFunction {
    pub name: String,
    pub args: Vec<ClassicalType>,
    pub results: Vec<ClassicalType>,
    pub link: u32,
    pub minimum_ns: f64,
    pub nominal_ns: f64,
    pub maximum_ns: f64,
    pub mode: LatencyMode,
    pub lazy_submit: bool,
    pub deadline_ns: Option<f64>,
    pub reaction_deadline_ns: Option<f64>,
    pub fixed_dispatch_key: Option<u32>,
}

impl ClassicalFunction {
    pub fn new(name: impl Into<String>, maximum_ns: f64) -> Self {
        Self {
            name: name.into(),
            args: Vec::new(),
            results: Vec::new(),
            link: 0,
            minimum_ns: 0.0,
            nominal_ns: maximum_ns,
            maximum_ns,
            mode: LatencyMode::Bounded,
            lazy_submit: false,
            deadline_ns: None,
            reaction_deadline_ns: None,
            fixed_dispatch_key: None,
        }
    }

    pub fn dispatch_key(&self) -> Result<u32, crate::Error> {
        self.fixed_dispatch_key
            .map_or_else(|| crate::wire::dispatch_key(&self.name), Ok)
    }

    fn declaration(&self, index: usize) -> BuildResult<Vec<i64>> {
        if !self
            .name
            .chars()
            .next()
            .is_some_and(|ch| ch == '_' || ch.is_alphabetic())
            || !self
                .name
                .chars()
                .all(|ch| ch == '_' || ch.is_alphanumeric())
        {
            return Err(BuildError::InvalidInput(
                "a classical function needs an identifier",
            ));
        }
        if self
            .args
            .iter()
            .chain(&self.results)
            .any(|ty| ty.count() == 0)
        {
            return Err(BuildError::InvalidInput(
                "classical arrays must have a positive count",
            ));
        }
        for ty in self.args.iter().chain(&self.results) {
            word(ty.count())?;
        }
        if !self.minimum_ns.is_finite()
            || !self.nominal_ns.is_finite()
            || !self.maximum_ns.is_finite()
            || self.minimum_ns < 0.0
            || self.minimum_ns > self.nominal_ns
            || self.nominal_ns > self.maximum_ns
        {
            return Err(BuildError::InvalidInput(
                "classical latencies must satisfy 0 <= min <= nominal <= max",
            ));
        }
        let (mode, timeout) = match self.mode {
            LatencyMode::Bounded => (packed::LATENCY_MODE_BOUNDED, None),
            LatencyMode::Timeout(timeout) => (packed::LATENCY_MODE_TIMEOUT, Some(timeout)),
            LatencyMode::Blocking => (packed::LATENCY_MODE_BLOCKING, None),
        };
        for time in [timeout, self.deadline_ns, self.reaction_deadline_ns]
            .into_iter()
            .flatten()
        {
            if !time.is_finite() || time <= 0.0 {
                return Err(BuildError::InvalidDuration(
                    "classical time limits must be positive and finite",
                ));
            }
        }
        let default_key = crate::wire::dispatch_key(&self.name)?;
        let key = self.fixed_dispatch_key.unwrap_or(default_key);
        if [0x7ed8be82, 0x882d5ba1, 0x3056a149, 0x977a59cf].contains(&key)
            && !qec::is_decoder_function(self)
        {
            return Err(BuildError::InvalidInput(
                "the classical dispatch key is reserved",
            ));
        }
        let flags = mode
            | (i64::from(self.lazy_submit) << 2)
            | (i64::from(key != default_key) << 3)
            | (i64::from(timeout.is_some()) << 4)
            | (i64::from(self.deadline_ns.is_some()) << 5)
            | (i64::from(self.reaction_deadline_ns.is_some()) << 6);
        let descriptors = |types: &[ClassicalType]| {
            types
                .iter()
                .copied()
                .map(ClassicalType::descriptor)
                .collect::<Vec<_>>()
                .join(",")
        };
        let args = descriptors(&self.args);
        let results = descriptors(&self.results);
        let mut payload = vec![
            word(index)?,
            i64::from(key),
            i64::from(self.link),
            flags,
            bits(self.minimum_ns),
            bits(self.nominal_ns),
            bits(self.maximum_ns),
            bits(timeout.unwrap_or(0.0)),
            bits(self.deadline_ns.unwrap_or(0.0)),
            word(self.name.len())?,
            word(args.len())?,
            word(results.len())?,
        ];
        let text = format!("{}{args}{results}", self.name);
        payload.extend(text_words(&text));
        payload.extend(self.reaction_deadline_ns.map(bits));
        Ok(payload)
    }
}

pub enum ClassicalArgument<'a> {
    Measurements(&'a [Measurement]),
    Numbers(&'a [Expr]),
}

/// An unresolved submission. Wait for it in the loop iteration that submitted it.
#[doc = include_str!("../python_links/builder/ClassicalCall.md")]
pub struct ClassicalCall {
    value: Value,
    index: usize,
    loop_scope: Option<usize>,
    reply: Option<(Option<f64>, ClassicalReply)>,
}

#[derive(Clone, Copy, Debug)]
pub struct ClassicalBit(Value);

impl From<ClassicalBit> for Condition {
    fn from(value: ClassicalBit) -> Self {
        Self::new(value.0, ConditionKind::Bit)
    }
}

#[derive(Clone, Debug)]
pub enum ClassicalAnswer {
    Bit(ClassicalBit),
    Number(Expr),
}

#[derive(Clone, Debug)]
pub struct ClassicalReply {
    pub in_time: Option<ClassicalBit>,
    /// The flattened answer values. Each IQ point is two numbers in I, Q order.
    pub answers: Vec<ClassicalAnswer>,
}

#[derive(Clone, Copy, Debug)]
pub enum Comparison {
    Equal = packed::COMPARE_EQ as isize,
    NotEqual = packed::COMPARE_NE as isize,
    Less = packed::COMPARE_LT as isize,
    LessEqual = packed::COMPARE_LE as isize,
    Greater = packed::COMPARE_GT as isize,
    GreaterEqual = packed::COMPARE_GE as isize,
}

impl KernelBuilder<'_> {
    #[track_caller]
    pub fn declare_classical(&mut self, function: &ClassicalFunction) -> BuildResult<()> {
        let function = self.resolve_classical_function(function)?;
        let function = function.as_ref();
        let (_, payload) = self.classical_declaration(function)?;
        self.record_classical_function(function, payload)
    }

    #[track_caller]
    pub fn submit_classical(
        &mut self,
        function: &ClassicalFunction,
        arguments: &[ClassicalArgument<'_>],
    ) -> BuildResult<ClassicalCall> {
        let function = self.resolve_classical_function(function)?;
        let function = function.as_ref();
        let (index, declaration) = self.classical_declaration(function)?;
        if arguments.len() != function.args.len() {
            return Err(BuildError::InvalidInput(
                "classical call has the wrong number of arguments",
            ));
        }
        if function.fixed_dispatch_key.is_some() {
            qec::verify_arguments(function, arguments)?;
        }
        let mut operands = Vec::new();
        for (argument, descriptor) in arguments.iter().zip(&function.args) {
            let valid = match (argument, descriptor.input_type()) {
                (ClassicalArgument::Measurements(items), None) => {
                    for item in *items {
                        self.value_id(item.0)?;
                    }
                    items.len() == descriptor.count()
                }
                (ClassicalArgument::Numbers(items), Some(_)) => items.len() == descriptor.count(),
                _ => false,
            };
            if !valid {
                return Err(BuildError::InvalidInput(
                    "classical argument does not match its declaration",
                ));
            }
        }
        for (argument, descriptor) in arguments.iter().zip(&function.args) {
            match argument {
                ClassicalArgument::Measurements(items) => {
                    operands.extend(items.iter().map(|item| item.0.id))
                }
                ClassicalArgument::Numbers(items) => {
                    let dtype = descriptor.input_type().expect("validated numeric argument");
                    for item in *items {
                        operands.push(self.numeric(item, dtype)?);
                    }
                }
            }
        }
        self.record_classical_function(function, declaration)?;
        let id = self.reserve(1)?;
        let mut payload = vec![word(index)?, id, word(operands.len())?];
        payload.extend(operands);
        self.op(packed::write_classical_submit, &payload, 0)?;
        let loop_scope = self.loops.last().map(|entry| entry.scope);
        Ok(ClassicalCall {
            value: self.value(id),
            index,
            loop_scope,
            reply: None,
        })
    }

    #[track_caller]
    pub fn wait_classical(
        &mut self,
        call: &mut ClassicalCall,
        timeout_ns: Option<f64>,
    ) -> BuildResult<ClassicalReply> {
        let call_id = self.value_id(call.value)?;
        if call.loop_scope != self.loops.last().map(|entry| entry.scope) {
            return Err(BuildError::OutOfScope);
        }
        let function = &self.classical_functions[call.index];
        if timeout_ns.is_some_and(|time| !time.is_finite() || time <= 0.0) {
            return Err(BuildError::InvalidDuration(
                "classical call timeout must be positive and finite",
            ));
        }
        if timeout_ns.is_some() && function.mode == LatencyMode::Blocking {
            return Err(BuildError::InvalidInput(
                "a blocking classical call has no timeout",
            ));
        }
        if function.results.is_empty() {
            return Err(BuildError::InvalidInput("classical call has no result"));
        }
        if let Some((previous, reply)) = &call.reply {
            if *previous != timeout_ns {
                return Err(BuildError::InvalidInput(
                    "a classical call is waited on with one timeout",
                ));
            }
            return Ok(reply.clone());
        }
        let has_time = timeout_ns.is_some() || matches!(function.mode, LatencyMode::Timeout(_));
        let mut answer_count = usize::from(has_time);
        for ty in &function.results {
            let copies = if matches!(ty, ClassicalType::Iq(_)) {
                2
            } else {
                1
            };
            answer_count = ty
                .count()
                .checked_mul(copies)
                .and_then(|count| answer_count.checked_add(count))
                .ok_or(BuildError::ValueOverflow)?;
        }
        let types = function.results.clone();
        let start = self.reserve(answer_count)?;
        let mut ids = start..start + word(answer_count)?;
        let in_time =
            has_time.then(|| ClassicalBit(self.value(ids.next().expect("timeout result"))));
        let mut answers = Vec::new();
        for ty in types {
            let count = if matches!(ty, ClassicalType::Iq(_)) {
                ty.count() * 2
            } else {
                ty.count()
            };
            for id in ids.by_ref().take(count) {
                let value = self.value(id);
                let answer = match ty.answer_type() {
                    Some(dtype) => ClassicalAnswer::Number(Expr::answer(value, dtype)),
                    None => ClassicalAnswer::Bit(ClassicalBit(value)),
                };
                answers.push(answer);
            }
        }
        let mut payload = vec![
            word(call.index)?,
            call_id,
            i64::from(timeout_ns.is_some()),
            bits(timeout_ns.unwrap_or(0.0)),
            word(answer_count)?,
        ];
        payload.extend(start..start + word(answer_count)?);
        self.op(packed::write_classical_wait, &payload, 0)?;
        let reply = ClassicalReply { in_time, answers };
        call.reply = Some((timeout_ns, reply.clone()));
        Ok(reply)
    }

    #[track_caller]
    pub fn compare_classical(
        &mut self,
        comparison: Comparison,
        lhs: impl Into<Expr>,
        rhs: impl Into<Expr>,
        dtype: NumericType,
    ) -> BuildResult<ClassicalBit> {
        let lhs = self.numeric(&lhs.into(), dtype)?;
        let rhs = self.numeric(&rhs.into(), dtype)?;
        self.classical_compare(comparison as i64, dtype == NumericType::F64, lhs, rhs)
    }

    #[track_caller]
    pub(super) fn classical_compare(
        &mut self,
        op: i64,
        is_float: bool,
        lhs: i64,
        rhs: i64,
    ) -> BuildResult<ClassicalBit> {
        let result = self.reserve(1)?;
        self.emit(
            packed::write_classical_compare,
            &[result, op, i64::from(is_float), lhs, rhs],
            0,
        )?;
        Ok(ClassicalBit(self.value(result)))
    }

    fn resolve_classical_function<'a>(
        &self,
        function: &'a ClassicalFunction,
    ) -> BuildResult<Cow<'a, ClassicalFunction>> {
        let key = self
            .target
            .and_then(|target| target.processor_dispatch_key(function.link, &function.name));
        let Some(key) = key else {
            return Ok(Cow::Borrowed(function));
        };
        if let Some(current) = function.fixed_dispatch_key {
            if current != key {
                return Err(BuildError::InvalidInput(
                    "the classical dispatch key conflicts with its processor",
                ));
            }
            return Ok(Cow::Borrowed(function));
        }
        let mut resolved = function.clone();
        resolved.fixed_dispatch_key = Some(key);
        Ok(Cow::Owned(resolved))
    }

    fn classical_declaration(
        &self,
        function: &ClassicalFunction,
    ) -> BuildResult<(usize, Option<Vec<i64>>)> {
        self.ready()?;
        for (index, other) in self.classical_functions.iter().enumerate() {
            if function == other {
                return Ok((index, None));
            }
            if function.name == other.name {
                return Err(BuildError::InvalidInput(
                    "two classical functions have the same name",
                ));
            }
            if function.link == other.link
                && function.dispatch_key()? == other.dispatch_key()?
                && !(qec::is_decoder_function(function) && qec::is_decoder_function(other))
            {
                return Err(BuildError::InvalidInput(
                    "two classical functions have the same route",
                ));
            }
        }
        let index = self.classical_functions.len();
        Ok((index, Some(function.declaration(index)?)))
    }

    #[track_caller]
    fn record_classical_function(
        &mut self,
        function: &ClassicalFunction,
        payload: Option<Vec<i64>>,
    ) -> BuildResult<()> {
        if let Some(payload) = payload {
            self.emit(packed::write_classical_declare, &payload, 0)?;
            self.classical_functions.push(function.clone());
        }
        Ok(())
    }
}
