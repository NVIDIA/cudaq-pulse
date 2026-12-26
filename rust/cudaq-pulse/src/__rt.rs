// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ops::Range;

use crate::{
    BlockPolicy, BuildError, BuildResult, Chosen, ClassicalBit, Cond, KernelBuilder, LoopMode,
    Measurement,
};

const DEFAULT_UNROLL_THRESHOLD: usize = 8;

/// Use the default tracing threshold to record or unroll a fixed-shape range.
#[track_caller]
pub fn repeat<'a>(
    builder: &mut KernelBuilder<'a>,
    range: Range<impl TryInto<i64>>,
    calls: usize,
    mut body: impl FnMut(&mut KernelBuilder<'a>) -> BuildResult<()>,
) -> BuildResult<()> {
    let out_of_range = |_| BuildError::LimitExceeded("a pulse loop bound must fit in i64");
    let start = range.start.try_into().map_err(out_of_range)?;
    let end = range.end.try_into().map_err(out_of_range)?;
    if end <= start {
        return Ok(());
    }
    let trips = end.checked_sub(start).ok_or(BuildError::LimitExceeded(
        "a pulse loop may have at most i64::MAX trips",
    ))?;
    if trips > (DEFAULT_UNROLL_THRESHOLD / calls.max(1)) as i64 {
        return builder.repeat(start, end, 1, body);
    }
    for _ in start..end {
        body(builder)?;
    }
    Ok(())
}

/// Apply an explicit loop mode to a fixed-shape pulse body.
#[track_caller]
pub fn repeat_with_mode<'a>(
    range: Range<impl TryInto<i64>>,
    mode: LoopMode,
    mut body: impl FnMut(&mut KernelBuilder<'a>) -> BuildResult<()>,
    builder: &mut KernelBuilder<'a>,
) -> BuildResult<()> {
    let out_of_range = |_| BuildError::LimitExceeded("a pulse loop bound must fit in i64");
    let start = range.start.try_into().map_err(out_of_range)?;
    let end = range.end.try_into().map_err(out_of_range)?;
    if start < end && end.checked_sub(start).is_none() {
        return Err(BuildError::LimitExceeded(
            "a pulse loop may have at most i64::MAX trips",
        ));
    }
    match mode {
        LoopMode::Recorded => builder.repeat(start, end, 1, body),
        LoopMode::Expanded => (start..end).try_for_each(|_| body(builder)),
    }
}

/// Record a fixed-shape range whose body can exit on a measurement.
#[track_caller]
pub fn repeat_measurement<'a>(
    builder: &mut KernelBuilder<'a>,
    range: Range<impl TryInto<i64>>,
    name: &str,
    body: impl FnMut(&mut KernelBuilder<'a>) -> BuildResult<Measurement>,
) -> BuildResult<()> {
    let out_of_range = |_| BuildError::LimitExceeded("a pulse loop bound must fit in i64");
    let start = range.start.try_into().map_err(out_of_range)?;
    let end = range.end.try_into().map_err(out_of_range)?;
    if end > start {
        builder.repeat_named_measurement(start, end, 1, name, body)?;
    }
    Ok(())
}

/// Record a scoped body with its own scheduling policy.
#[track_caller]
pub fn timing_block<'a>(
    policy: BlockPolicy,
    name: &str,
    max_duration_cycles: Option<i64>,
    body: impl FnOnce(&mut KernelBuilder<'a>) -> BuildResult<()>,
    builder: &mut KernelBuilder<'a>,
) -> BuildResult<()> {
    builder.block(policy, name, max_duration_cycles, body)
}

/// A host decision or a recorded condition accepted by the kernel attribute.
#[diagnostic::on_unimplemented(
    message = "a pulse branch needs a bool, measurement, classical answer bit, or Cond"
)]
pub trait Condition {
    /// Run a host arm or record every reachable runtime arm.
    fn branch<'a>(
        self,
        builder: &mut KernelBuilder<'a>,
        arm: impl FnMut(&mut KernelBuilder<'a>, bool) -> BuildResult<()>,
    ) -> BuildResult<()>;
}

/// Lower a statement branch using the condition's kernel semantics.
#[track_caller]
pub fn if_<'a>(
    builder: &mut KernelBuilder<'a>,
    condition: impl Condition,
    arm: impl FnMut(&mut KernelBuilder<'a>, bool) -> BuildResult<()>,
) -> BuildResult<()> {
    condition.branch(builder, arm)
}

/// A host or chosen match subject accepted by a literal-pattern match statement.
pub trait MatchSubject<T> {
    /// Run the first matching arm, or record the match over reachable outcomes.
    fn match_<'a>(
        &self,
        builder: &mut KernelBuilder<'a>,
        patterns: &[&[T]],
        arm: impl FnMut(&mut KernelBuilder<'a>, usize) -> BuildResult<()>,
    ) -> BuildResult<()>;
}

impl<T: PartialEq> MatchSubject<T> for T {
    fn match_<'a>(
        &self,
        builder: &mut KernelBuilder<'a>,
        patterns: &[&[T]],
        mut arm: impl FnMut(&mut KernelBuilder<'a>, usize) -> BuildResult<()>,
    ) -> BuildResult<()> {
        let index = patterns
            .iter()
            .position(|pattern| pattern.contains(self))
            .unwrap_or(patterns.len());
        arm(builder, index)
    }
}

impl<T: PartialEq> MatchSubject<T> for Chosen<T> {
    #[track_caller]
    fn match_<'a>(
        &self,
        builder: &mut KernelBuilder<'a>,
        patterns: &[&[T]],
        arm: impl FnMut(&mut KernelBuilder<'a>, usize) -> BuildResult<()>,
    ) -> BuildResult<()> {
        builder.match_(self, patterns, arm)
    }
}

/// A condition that can select a value from two branch outputs.
#[diagnostic::on_unimplemented(
    message = "a pulse value branch needs a bool, measurement, or classical answer bit"
)]
pub trait ValueCondition<T> {
    /// The host value or a recorded choice between values.
    type Output;

    /// Run the selected host arm or record the possible runtime values.
    fn choose<'a>(
        self,
        builder: &mut KernelBuilder<'a>,
        arm: impl FnMut(&mut KernelBuilder<'a>, bool) -> BuildResult<T>,
    ) -> BuildResult<Self::Output>;
}

/// Lower a value branch using the condition's kernel semantics.
#[track_caller]
pub fn choose<'a, C, T>(
    builder: &mut KernelBuilder<'a>,
    condition: C,
    arm: impl FnMut(&mut KernelBuilder<'a>, bool) -> BuildResult<T>,
) -> BuildResult<C::Output>
where
    C: ValueCondition<T>,
{
    condition.choose(builder, arm)
}

impl<T> ValueCondition<T> for bool {
    type Output = T;

    #[track_caller]
    fn choose<'a>(
        self,
        builder: &mut KernelBuilder<'a>,
        mut arm: impl FnMut(&mut KernelBuilder<'a>, bool) -> BuildResult<T>,
    ) -> BuildResult<T> {
        arm(builder, self)
    }
}

impl Condition for bool {
    #[track_caller]
    fn branch<'a>(
        self,
        builder: &mut KernelBuilder<'a>,
        mut arm: impl FnMut(&mut KernelBuilder<'a>, bool) -> BuildResult<()>,
    ) -> BuildResult<()> {
        arm(builder, self)
    }
}

macro_rules! direct_condition {
    ($($ty:ty),+) => {$(
        impl Condition for $ty {
            #[track_caller]
            fn branch<'a>(
                self,
                builder: &mut KernelBuilder<'a>,
                arm: impl FnMut(&mut KernelBuilder<'a>, bool) -> BuildResult<()>,
            ) -> BuildResult<()> {
                builder.if_(self, arm)
            }
        }

        impl<T> ValueCondition<T> for $ty {
            type Output = Chosen<T>;

            #[track_caller]
            fn choose<'a>(
                self,
                builder: &mut KernelBuilder<'a>,
                mut arm: impl FnMut(&mut KernelBuilder<'a>, bool) -> BuildResult<T>,
            ) -> BuildResult<Self::Output> {
                let (mut yes, mut no) = (None, None);
                let condition = crate::Condition::from(self);
                builder.if_(condition, |builder, taken| {
                    let value = Chosen::value(arm(builder, taken)?);
                    if taken {
                        yes = Some(value);
                    } else {
                        no = Some(value);
                    }
                    Ok(())
                })?;
                match (yes, no) {
                    (Some(yes), Some(no)) => Chosen::select(condition, yes, no),
                    (Some(value), None) | (None, Some(value)) => Ok(value),
                    (None, None) => unreachable!("at least one pulse branch is reachable"),
                }
            }
        }
    )+};
}

direct_condition!(crate::Condition, Measurement, ClassicalBit);

impl Condition for &Cond {
    #[track_caller]
    fn branch<'a>(
        self,
        builder: &mut KernelBuilder<'a>,
        arm: impl FnMut(&mut KernelBuilder<'a>, bool) -> BuildResult<()>,
    ) -> BuildResult<()> {
        builder.if_cond(self, arm)
    }
}

impl Condition for Cond {
    #[track_caller]
    fn branch<'a>(
        self,
        builder: &mut KernelBuilder<'a>,
        arm: impl FnMut(&mut KernelBuilder<'a>, bool) -> BuildResult<()>,
    ) -> BuildResult<()> {
        (&self).branch(builder, arm)
    }
}

impl Condition for Chosen<bool> {
    #[track_caller]
    fn branch<'a>(
        self,
        builder: &mut KernelBuilder<'a>,
        arm: impl FnMut(&mut KernelBuilder<'a>, bool) -> BuildResult<()>,
    ) -> BuildResult<()> {
        builder.if_short_circuit(&Cond::from(&self), arm)
    }
}
