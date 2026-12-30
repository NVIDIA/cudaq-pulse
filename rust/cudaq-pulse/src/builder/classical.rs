// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{borrow::Cow, fmt};

use super::{
    BuildError, BuildResult, Condition, ConditionKind, Expr, KernelBuilder, Measurement,
    NumericType, Value, bits, regions::text_words, word,
};
use crate::classical::qec;
use crate::packed_schema as packed;

/// A fixed classical wire descriptor used by the native compiler.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClassicalType {
    /// Fixed number of bits, packed on the wire.
    #[doc = include_str!("../python_links/ClassicalType/Bits.md")]
    Bits(usize),
    /// Fixed number of measured levels, with one unsigned byte per level.
    Levels(usize),
    /// Fixed number of readout IQ points, with two 32-bit floats per point.
    Iq(usize),
    /// Unsigned 8-bit integer.
    U8,
    /// Signed 32-bit integer.
    I32,
    /// Signed 64-bit integer.
    I64,
    /// 32-bit floating-point number.
    F32,
    /// 64-bit floating-point number.
    F64,
    /// Fixed-length array of unsigned 8-bit integers.
    U8Array(usize),
    /// Fixed-length array of signed 32-bit integers.
    I32Array(usize),
    /// Fixed-length array of 32-bit floating-point numbers.
    F32Array(usize),
    /// Fixed-length array of 64-bit floating-point numbers.
    F64Array(usize),
}

impl ClassicalType {
    pub(crate) fn descriptor(self) -> String {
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

    pub(crate) fn count(self) -> usize {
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

    pub(super) fn element_name(self) -> &'static str {
        match self {
            Self::Bits(1) => "bit",
            Self::Bits(_) => "bits",
            Self::Levels(1) => "level",
            Self::Levels(_) => "levels",
            Self::Iq(1) => "IQ point",
            Self::Iq(_) => "IQ points",
            other if other.count() == 1 => "element",
            _ => "elements",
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

/// How the schedule waits for a classical answer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum LatencyMode {
    /// Schedule the answer using the declared maximum latency.
    #[default]
    Bounded,
    /// Give up after the specified number of nanoseconds.
    Timeout(f64),
    /// Suspend the waiting lines until the answer arrives.
    Blocking,
}

/// A declaration with a resolved wire signature and link index.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/ClassicalFunction.md")]
pub struct ClassicalFunction {
    /// Compiled function identifier.
    pub name: String,
    /// Wire descriptors in argument order.
    pub args: Vec<ClassicalType>,
    /// Wire descriptors in result order.
    pub results: Vec<ClassicalType>,
    /// ID of the classical link that carries calls.
    pub link: u32,
    /// Lower bound of the declared service latency, in nanoseconds.
    pub minimum_ns: f64,
    /// Typical service latency and mode of the simulated latency distribution.
    pub nominal_ns: f64,
    /// Upper bound of the declared service latency, in nanoseconds.
    pub maximum_ns: f64,
    /// Strategy for waiting for the answer.
    pub mode: LatencyMode,
    /// Schedule submission as late as the answer budget allows.
    pub lazy_submit: bool,
    /// Maximum time in nanoseconds from submission until the answer is due.
    pub deadline_ns: Option<f64>,
    /// Maximum time in nanoseconds from the source measurement to the usable answer.
    /// A call carrying no measurements uses its submission time.
    #[doc = include_str!("../python_links/ClassicalFunction/reaction_deadline_ns.md")]
    pub reaction_deadline_ns: Option<f64>,
    /// Dispatch key assigned explicitly by the service, when supplied.
    pub fixed_dispatch_key: Option<u32>,
    pub(crate) random_count: Option<i64>,
}

impl fmt::Display for ClassicalFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let descriptors = |types: &[ClassicalType]| {
            types
                .iter()
                .map(|ty| ty.descriptor())
                .collect::<Vec<_>>()
                .join(", ")
        };
        write!(
            f,
            "<classical function {}({}) -> ({}) on link {}>",
            self.name,
            descriptors(&self.args),
            descriptors(&self.results),
            self.link,
        )
    }
}

impl ClassicalFunction {
    /// Create a bounded declaration on link zero with an empty wire signature.
    /// The nominal latency equals the given maximum and the minimum is zero.
    #[doc = include_str!("../python_links/ClassicalFunction/new.md")]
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
            random_count: None,
        }
    }

    /// Return the fixed dispatch key or calculate it from the function name.
    pub fn dispatch_key(&self) -> Result<u32, crate::Error> {
        self.fixed_dispatch_key
            .map_or_else(|| crate::wire::dispatch_key(&self.name), Ok)
    }

    /// Create a wire version with new lengths for selected array arguments.
    ///
    /// Each pair specifies a zero-based argument index and a positive length.
    /// The version's name uses the lengths in declaration order. Supply new
    /// `results` if the result shape depends on the specialized lengths.
    /// The dispatch key is derived from the version's name.
    ///
    /// A Rust service can declare a fixed result array before converting it
    /// into the wire reply. Rust checks that every path returns that length.
    ///
    /// ```compile_fail,E0308
    /// # // parity: fixed_result_length
    /// use cudaq_pulse::classical::Bits;
    ///
    /// fn dependent_result(bits: Bits<4>) -> Bits<4> {
    ///     if bits[0] {
    ///         return bits;
    ///     }
    ///     [bits[1], bits[2], bits[3]]
    /// }
    /// ```
    ///
    /// # Errors
    /// Returns an error for an unknown or repeated index, a scalar argument,
    /// or an invalid length. An unchanged version keeps the original schema.
    #[doc = include_str!("../python_links/ClassicalFunction/specialize.md")]
    pub fn specialize(
        &self,
        lengths: &[(usize, usize)],
        results: Option<&[ClassicalType]>,
    ) -> BuildResult<Self> {
        let mut version = self.clone();
        if lengths.is_empty() {
            if results.is_some() {
                return Err(BuildError::InvalidInput(
                    "a classical function with no specialized lengths keeps its result schema",
                ));
            }
            return Ok(version);
        }
        let mut lengths = lengths.to_vec();
        lengths.sort_unstable_by_key(|&(index, _)| index);
        if lengths.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(BuildError::InvalidInput(
                "an array argument can only be specialized once",
            ));
        }
        version.name.push('_');
        for (index, count) in lengths {
            if count == 0 {
                return Err(BuildError::InvalidInput(
                    "classical arrays must have a positive count",
                ));
            }
            word(count)?;
            let argument = version.args.get_mut(index).ok_or(BuildError::InvalidInput(
                "a classical specialization names an unknown argument index",
            ))?;
            version.name.push('_');
            *argument = match argument {
                ClassicalType::Bits(_) => ClassicalType::Bits(count),
                ClassicalType::Levels(_) => ClassicalType::Levels(count),
                ClassicalType::Iq(_) => ClassicalType::Iq(count),
                ClassicalType::U8Array(_) => ClassicalType::U8Array(count),
                ClassicalType::I32Array(_) => {
                    version.name.push('i');
                    ClassicalType::I32Array(count)
                }
                ClassicalType::F32Array(_) => ClassicalType::F32Array(count),
                ClassicalType::F64Array(_) => ClassicalType::F64Array(count),
                _ => {
                    return Err(BuildError::InvalidInput(
                        "only classical array arguments have lengths to specialize",
                    ));
                }
            };
            version.name.push_str(&count.to_string());
        }
        if let Some(results) = results {
            for &result in results {
                if result.count() == 0 {
                    return Err(BuildError::InvalidInput(
                        "classical arrays must have a positive count",
                    ));
                }
                word(result.count())?;
            }
            version.results = results.to_vec();
        }
        version.fixed_dispatch_key = None;
        Ok(version)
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
        if self.random_count.is_some()
            && (!self.args.is_empty() || self.results.as_slice() != [ClassicalType::I64])
        {
            return Err(BuildError::InvalidInput(
                "a random index takes no arguments and returns one i64",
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

/// Values supplying one declared argument field of a classical call.
pub enum ClassicalArgument<'a> {
    /// Readouts passed as bits, levels, or IQ points according to the signature.
    Measurements(&'a [Measurement]),
    /// Scalar or array elements passed as numeric expressions.
    Numbers(&'a [Expr]),
}

/// An unresolved submission. Wait for it in the loop iteration that submitted it.
#[doc = include_str!("../python_links/ClassicalCall.md")]
pub struct ClassicalCall {
    value: Value,
    index: usize,
    loop_scope: Option<usize>,
    reply: Option<(Option<f64>, CachedReply)>,
}

/// Boolean value recorded from a measurement, comparison, or classical answer.
#[derive(Clone, Copy, Debug)]
pub struct ClassicalBit(Value);

impl From<ClassicalBit> for Condition {
    fn from(value: ClassicalBit) -> Self {
        Self::new(value.0, ConditionKind::Bit)
    }
}

/// One scalar from the flattened reply of a classical call.
#[derive(Clone, Debug)]
pub enum ClassicalAnswer {
    /// A bit that can be used as a branch condition.
    Bit(ClassicalBit),
    /// A numeric value that can be used in a recorded expression.
    Number(Expr),
}

/// Values produced by waiting for a classical call.
#[derive(Clone, Debug)]
pub struct ClassicalReply {
    /// Whether the answer arrived in time, available for calls with a timeout.
    pub in_time: Option<ClassicalBit>,
    /// The flattened answer values. Each IQ point is two numbers in I, Q order.
    pub answers: Vec<ClassicalAnswer>,
}

enum CachedReply {
    Scalar(Option<ClassicalBit>, Expr),
    General(ClassicalReply),
}

impl CachedReply {
    fn reply(&self) -> ClassicalReply {
        match self {
            Self::Scalar(in_time, answer) => ClassicalReply {
                in_time: *in_time,
                answers: vec![ClassicalAnswer::Number(answer.clone())],
            },
            Self::General(reply) => reply.clone(),
        }
    }
}

/// Predicate to record when comparing two classical numeric expressions.
#[derive(Clone, Copy, Debug)]
pub enum Comparison {
    /// Left operand equals the right operand.
    Equal = packed::COMPARE_EQ as isize,
    /// Left operand differs from the right operand.
    NotEqual = packed::COMPARE_NE as isize,
    /// Left operand is strictly smaller.
    Less = packed::COMPARE_LT as isize,
    /// Left operand is smaller or equal.
    LessEqual = packed::COMPARE_LE as isize,
    /// Left operand is strictly larger.
    Greater = packed::COMPARE_GT as isize,
    /// Left operand is larger or equal.
    GreaterEqual = packed::COMPARE_GE as isize,
}

impl KernelBuilder<'_> {
    /// Read the truth of a measurement as a bit for classical comparisons.
    #[track_caller]
    pub fn is_set(&mut self, measurement: Measurement) -> BuildResult<ClassicalBit> {
        let measurement = self.value_id(measurement.0)?;
        let result = self.reserve(1)?;
        self.emit(packed::write_is_set, &[result, measurement], 0)?;
        Ok(ClassicalBit(self.value(result)))
    }

    /// Record the classical function's route and signature without scheduling a call.
    #[track_caller]
    pub fn declare_classical(&mut self, function: &ClassicalFunction) -> BuildResult<()> {
        let function = self.resolve_classical_function(function)?;
        let function = function.as_ref();
        let (_, payload) = self.classical_declaration(function)?;
        self.record_classical_function(function, payload)
    }

    /// Record a submission with one argument group per declared wire field.
    #[track_caller]
    pub fn submit_classical(
        &mut self,
        function: &ClassicalFunction,
        arguments: &[ClassicalArgument<'_>],
    ) -> BuildResult<ClassicalCall> {
        let scalar = match (arguments, function.args.as_slice()) {
            ([ClassicalArgument::Numbers([value])], [field]) if field.count() == 1 => {
                field.input_type().map(|dtype| (value, dtype))
            }
            _ => None,
        };
        let cached = scalar.and_then(|_| {
            self.classical_functions
                .iter()
                .position(|other| other.name == function.name && other == function)
        });
        let (function, (index, declaration)) = if let Some(index) = cached {
            // An identical declaration already resolved its immutable target route.
            self.ready()?;
            (Cow::Borrowed(function), (index, None))
        } else {
            let resolved = self.resolve_classical_function(function)?;
            let declaration = self.classical_declaration(resolved.as_ref())?;
            (resolved, declaration)
        };
        let function = function.as_ref();
        if arguments.len() != function.args.len() {
            return Err(BuildError::InvalidInput(
                "classical call has the wrong number of arguments",
            ));
        }
        if function.fixed_dispatch_key.is_some() {
            qec::verify_arguments(function, arguments)?;
        }
        let scalar = scalar
            .map(|(value, dtype)| self.numeric(value, dtype))
            .transpose()?;
        let operands = if scalar.is_none() {
            self.call_operands(function, arguments)?
        } else {
            Vec::new()
        };
        self.record_classical_function(function, declaration)?;
        let id = self.reserve(1)?;
        if let Some(operand) = scalar {
            self.op(
                packed::write_classical_submit,
                &[word(index)?, id, 1, operand],
                0,
            )?;
        } else {
            let mut payload = vec![word(index)?, id, word(operands.len())?];
            payload.extend(operands);
            self.op(packed::write_classical_submit, &payload, 0)?;
        }
        let loop_scope = self.loops.last().map(|entry| entry.scope);
        self.has_rolled_classical_calls |= loop_scope.is_some();
        Ok(ClassicalCall {
            value: self.value(id),
            index,
            loop_scope,
            reply: None,
        })
    }

    #[track_caller]
    fn call_operands(
        &mut self,
        function: &ClassicalFunction,
        arguments: &[ClassicalArgument<'_>],
    ) -> BuildResult<Vec<i64>> {
        let mut operands = Vec::new();
        for (position, (argument, descriptor)) in arguments.iter().zip(&function.args).enumerate() {
            let count = match (argument, descriptor.input_type()) {
                (ClassicalArgument::Measurements(items), None) => {
                    for item in *items {
                        self.value_id(item.0)?;
                    }
                    items.len()
                }
                (ClassicalArgument::Numbers(items), Some(_)) => items.len(),
                _ => {
                    return Err(BuildError::InvalidInput(
                        "classical argument does not match its declaration",
                    ));
                }
            };
            if count != descriptor.count() {
                return Err(BuildError::ClassicalArgumentLength {
                    function: function.name.clone(),
                    argument: position + 1,
                    expected: *descriptor,
                    actual: count,
                });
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
        Ok(operands)
    }

    /// Record the wait in the loop iteration that submitted the call,
    /// optionally overriding the timeout.
    /// Repeated waits with the same timeout reuse the reply.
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
            return Ok(reply.reply());
        }
        let has_time = timeout_ns.is_some() || matches!(function.mode, LatencyMode::Timeout(_));
        if let ([input], [result]) = (function.args.as_slice(), function.results.as_slice())
            && input.count() == 1
            && input.input_type().is_some()
            && result.count() == 1
            && let Some(dtype) = result.input_type()
        {
            return self.wait_for_scalar(call, call_id, timeout_ns, has_time, dtype);
        }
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
        call.reply = Some((timeout_ns, CachedReply::General(reply.clone())));
        Ok(reply)
    }

    #[track_caller]
    fn wait_for_scalar(
        &mut self,
        call: &mut ClassicalCall,
        call_id: i64,
        timeout_ns: Option<f64>,
        has_time: bool,
        dtype: NumericType,
    ) -> BuildResult<ClassicalReply> {
        let count = 1 + usize::from(has_time);
        let start = self.reserve(count)?;
        let answer_id = start + i64::from(has_time);
        let in_time = has_time.then(|| ClassicalBit(self.value(start)));
        let answer = Expr::answer(self.value(answer_id), dtype);
        let payload = [
            word(call.index)?,
            call_id,
            i64::from(timeout_ns.is_some()),
            bits(timeout_ns.unwrap_or(0.0)),
            word(count)?,
            start,
            answer_id,
        ];
        self.op(packed::write_classical_wait, &payload[..5 + count], 0)?;
        let reply = ClassicalReply {
            in_time,
            answers: vec![ClassicalAnswer::Number(answer.clone())],
        };
        call.reply = Some((timeout_ns, CachedReply::Scalar(in_time, answer)));
        Ok(reply)
    }

    /// Record a comparison after lowering both operands to the requested numeric type.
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
            if function.name == other.name {
                if function == other {
                    return Ok((index, None));
                }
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
