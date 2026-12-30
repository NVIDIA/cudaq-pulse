// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    ops::{Add, Div, Mul, Neg, Sub},
    sync::Arc,
};

use super::{
    BuildError, BuildResult, Cond, Condition, ConditionKind, Expr, KernelReturn, Measurement,
    ReturnSources, ShotRecord,
};

const MAX_OUTCOMES: usize = 64;

/// A recorded choice between host values. Arithmetic is evaluated separately
/// for each possible outcome, before the chosen value is read by an operation.
/// Use [`Chosen::map`] to apply a method available on the value type.
///
/// ```compile_fail,E0599
/// # // parity: missing_chosen_method
/// use cudaq_pulse::Chosen;
///
/// let choice = Chosen::value(1.0_f64);
/// let _ = choice.map(|value| value.missing_method());
/// ```
#[derive(Debug)]
#[doc = include_str!("../python_links/Chosen.md")]
pub struct Chosen<T> {
    node: Arc<Choice<T>>,
    outcomes: usize,
}

#[derive(Debug)]
enum Choice<T> {
    Value(T),
    Select {
        condition: Condition,
        yes: Chosen<T>,
        no: Chosen<T>,
    },
}

impl<T> Clone for Chosen<T> {
    fn clone(&self) -> Self {
        Self {
            node: Arc::clone(&self.node),
            outcomes: self.outcomes,
        }
    }
}

impl<T: KernelReturn> KernelReturn for Chosen<T> {
    type Shot = T::Shot;

    fn validate(&self, sources: &ReturnSources) -> BuildResult<()> {
        match self.node.as_ref() {
            Choice::Value(value) => value.validate(sources),
            Choice::Select { condition, yes, no } => {
                if condition.kind != ConditionKind::Measurement || condition.stand_in {
                    return Err(BuildError::InvalidInput(
                        "a kernel return can choose values only from top-level measurements",
                    ));
                }
                sources.measurement(Measurement(condition.value))?;
                yes.validate(sources)?;
                no.validate(sources)
            }
        }
    }

    fn resolve(&self, shot: &ShotRecord<'_>) -> Self::Shot {
        match self.node.as_ref() {
            Choice::Value(value) => value.resolve(shot),
            Choice::Select { condition, yes, no } => {
                let arm = if shot.measurement(Measurement(condition.value)) != 0 {
                    yes
                } else {
                    no
                };
                arm.resolve(shot)
            }
        }
    }
}

impl<T> Chosen<T> {
    /// A value independent of any recorded condition.
    pub fn value(value: T) -> Self {
        Self {
            node: Arc::new(Choice::Value(value)),
            outcomes: 1,
        }
    }

    /// Choose a value on a measurement or a classical answer condition.
    /// At most 64 outcome paths may determine a chosen value.
    pub fn select(condition: impl Into<Condition>, yes: Self, no: Self) -> BuildResult<Self> {
        let condition = condition.into();
        Self::branch(
            condition,
            yes.restrict(condition, true),
            no.restrict(condition, false),
        )
    }

    fn branch(condition: Condition, yes: Self, no: Self) -> BuildResult<Self> {
        let outcomes = yes.outcomes + no.outcomes;
        if outcomes > MAX_OUTCOMES {
            return Err(BuildError::LimitExceeded(
                "a chosen value may have at most 64 outcome paths",
            ));
        }
        Ok(Self {
            node: Arc::new(Choice::Select { condition, yes, no }),
            outcomes,
        })
    }

    fn restrict(&self, test: Condition, outcome: bool) -> Self {
        match self.node.as_ref() {
            Choice::Value(_) => self.clone(),
            Choice::Select { condition, yes, no }
                if condition.value.owner == test.value.owner
                    && condition.value.id == test.value.id =>
            {
                (if outcome { yes } else { no }).restrict(test, outcome)
            }
            Choice::Select { condition, yes, no } => {
                let restricted_yes = yes.restrict(test, outcome);
                let restricted_no = no.restrict(test, outcome);
                if Arc::ptr_eq(&yes.node, &restricted_yes.node)
                    && Arc::ptr_eq(&no.node, &restricted_no.node)
                {
                    return self.clone();
                }
                Self {
                    outcomes: restricted_yes.outcomes + restricted_no.outcomes,
                    node: Arc::new(Choice::Select {
                        condition: *condition,
                        yes: restricted_yes,
                        no: restricted_no,
                    }),
                }
            }
        }
    }

    /// Apply a host function to every possible value.
    pub fn map<U>(&self, function: impl Fn(&T) -> U) -> Chosen<U> {
        self.map_with(&function)
    }

    fn map_with<U>(&self, function: &impl Fn(&T) -> U) -> Chosen<U> {
        let node = match self.node.as_ref() {
            Choice::Value(value) => Choice::Value(function(value)),
            Choice::Select { condition, yes, no } => Choice::Select {
                condition: *condition,
                yes: yes.map_with(function),
                no: no.map_with(function),
            },
        };
        Chosen {
            node: Arc::new(node),
            outcomes: self.outcomes,
        }
    }

    /// Combine the values of two choices under the same recorded outcomes.
    pub fn zip_with<U, V>(
        &self,
        other: &Chosen<U>,
        function: impl Fn(&T, &U) -> V,
    ) -> BuildResult<Chosen<V>> {
        self.zip(other, &function)
    }

    fn zip<U, V>(
        &self,
        other: &Chosen<U>,
        function: &impl Fn(&T, &U) -> V,
    ) -> BuildResult<Chosen<V>> {
        match self.node.as_ref() {
            Choice::Value(value) => Ok(other.map(|other| function(value, other))),
            Choice::Select { condition, yes, no } => Chosen::branch(
                *condition,
                yes.zip(&other.restrict(*condition, true), function)?,
                no.zip(&other.restrict(*condition, false), function)?,
            ),
        }
    }

    /// Test each possible value for equality with a host value.
    pub fn eq(&self, value: T) -> Chosen<bool>
    where
        T: PartialEq,
    {
        self.map(|choice| choice == &value)
    }

    /// Test each possible value for membership in a host collection.
    pub fn contains(&self, values: &[T]) -> Chosen<bool>
    where
        T: PartialEq,
    {
        self.map(|choice| values.contains(choice))
    }
}

impl<'target> super::KernelBuilder<'target> {
    /// Record a match on a chosen value. Each pattern lists its alternatives.
    /// The first matching pattern wins, and `patterns.len()` selects the default arm.
    #[track_caller]
    pub fn match_<T: PartialEq>(
        &mut self,
        value: &Chosen<T>,
        patterns: &[&[T]],
        mut arm: impl FnMut(&mut Self, usize) -> BuildResult<()>,
    ) -> BuildResult<()> {
        let index = value.map(|value| {
            patterns
                .iter()
                .position(|pattern| pattern.contains(value))
                .unwrap_or(patterns.len())
        });
        let mut reachable = std::collections::BTreeSet::new();
        index.collect_arms(&mut reachable);
        let reachable = reachable.into_iter().collect::<Vec<_>>();
        self.trace_match(&index, &reachable, &mut arm)
    }

    #[track_caller]
    fn trace_match(
        &mut self,
        index: &Chosen<usize>,
        remaining: &[usize],
        arm: &mut impl FnMut(&mut Self, usize) -> BuildResult<()>,
    ) -> BuildResult<()> {
        let (&candidate, later) = remaining.split_first().expect("a choice has a value");
        if later.is_empty() {
            return arm(self, candidate);
        };
        self.if_short_circuit(&Cond::from(&index.eq(candidate)), |builder, matches| {
            if matches {
                arm(builder, candidate)
            } else {
                builder.trace_match(index, later, arm)
            }
        })
    }
}

impl Chosen<usize> {
    fn collect_arms(&self, indices: &mut std::collections::BTreeSet<usize>) {
        match self.node.as_ref() {
            Choice::Value(value) => {
                indices.insert(*value);
            }
            Choice::Select { yes, no, .. } => {
                yes.collect_arms(indices);
                no.collect_arms(indices);
            }
        }
    }
}

impl From<&Chosen<bool>> for Cond {
    fn from(chosen: &Chosen<bool>) -> Self {
        match chosen.node.as_ref() {
            Choice::Value(value) => (*value).into(),
            Choice::Select { condition, yes, no } => {
                let test = Self::from(*condition);
                (test.clone() & Self::from(yes)) | (!test & Self::from(no))
            }
        }
    }
}

impl<T: Clone + Into<Expr>> From<Chosen<T>> for Expr {
    fn from(chosen: Chosen<T>) -> Self {
        match chosen.node.as_ref() {
            Choice::Value(value) => value.clone().into(),
            Choice::Select { condition, yes, no } => {
                Self::select(*condition, yes.clone(), no.clone())
            }
        }
    }
}

macro_rules! chosen_operator {
    ($trait:ident, $method:ident) => {
        impl<T: Copy + $trait<U>, U: Copy> $trait<Chosen<U>> for Chosen<T> {
            type Output = BuildResult<Chosen<T::Output>>;

            fn $method(self, rhs: Chosen<U>) -> Self::Output {
                self.zip_with(&rhs, |lhs, rhs| (*lhs).$method(*rhs))
            }
        }
    };
}

chosen_operator!(Add, add);
chosen_operator!(Sub, sub);
chosen_operator!(Mul, mul);
chosen_operator!(Div, div);

impl<T: Copy + Neg> Neg for Chosen<T> {
    type Output = Chosen<T::Output>;

    fn neg(self) -> Self::Output {
        self.map(|value| -*value)
    }
}
