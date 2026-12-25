// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{BuildResult, Chosen, ClassicalBit, Cond, KernelBuilder, Measurement};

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
