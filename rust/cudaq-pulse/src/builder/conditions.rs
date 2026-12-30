// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    ops::{BitAnd, BitOr, BitXor, Not},
    sync::Arc,
};

use super::{
    BuildError, BuildResult, ClassicalBit, Condition, ConditionKind, Expr, KernelBuilder,
    KernelReturn, Measurement, NumericType, ReturnSources, ShotRecord,
};
use crate::packed_schema as packed;

const MAX_CONDITION_OUTCOMES: usize = 64;

/// A reusable Boolean expression over measured outcomes and classical answer bits.
/// Convert a measurement to a `Cond` to use its truth (whether its observed level is nonzero).
/// A returned `Cond` produces one Boolean per shot and can use top-level measurements.
#[derive(Clone, Debug)]
pub struct Cond(Arc<Expression>);

#[derive(Debug)]
enum Expression {
    Constant(bool),
    Value(Condition),
    Not(Cond),
    Binary(Operator, Cond, Cond),
}

#[derive(Clone, Copy, Debug)]
enum Operator {
    And,
    Or,
    Xor,
}

impl Operator {
    fn word(self) -> i64 {
        match self {
            Self::And => packed::COMPARE_AND,
            Self::Or => packed::COMPARE_OR,
            Self::Xor => packed::COMPARE_NE,
        }
    }

    fn apply(self, lhs: bool, rhs: bool) -> bool {
        match self {
            Self::And => lhs && rhs,
            Self::Or => lhs || rhs,
            Self::Xor => lhs != rhs,
        }
    }
}

impl Cond {
    /// True when at least one input is true. The empty collection is false.
    pub fn any<T: Into<Self>>(conditions: impl IntoIterator<Item = T>) -> Self {
        Self::combine(Operator::Or, false, conditions)
    }

    /// True when every input is true. The empty collection is true.
    pub fn all<T: Into<Self>>(conditions: impl IntoIterator<Item = T>) -> Self {
        Self::combine(Operator::And, true, conditions)
    }

    fn combine<T: Into<Self>>(
        op: Operator,
        identity: bool,
        conditions: impl IntoIterator<Item = T>,
    ) -> Self {
        conditions
            .into_iter()
            .map(Into::into)
            .reduce(|lhs, rhs| lhs.binary(op, rhs))
            .unwrap_or_else(|| identity.into())
    }

    fn binary(self, op: Operator, rhs: Self) -> Self {
        match (self.0.as_ref(), rhs.0.as_ref()) {
            (Expression::Constant(lhs), Expression::Constant(rhs)) => op.apply(*lhs, *rhs).into(),
            (Expression::Constant(value), _) if matches!(op, Operator::And | Operator::Or) => {
                if op.apply(*value, false) == op.apply(*value, true) {
                    self
                } else {
                    rhs
                }
            }
            (_, Expression::Constant(value)) if matches!(op, Operator::And | Operator::Or) => {
                if op.apply(false, *value) == op.apply(true, *value) {
                    rhs
                } else {
                    self
                }
            }
            _ => Self(Arc::new(Expression::Binary(op, self, rhs))),
        }
    }

    fn validate(&self, builder: &KernelBuilder<'_>) -> BuildResult<bool> {
        match self.0.as_ref() {
            Expression::Constant(_) => Ok(false),
            Expression::Value(condition) => {
                builder.condition_id(*condition)?;
                Ok(condition.kind == ConditionKind::Measurement)
            }
            Expression::Not(inner) => inner.validate(builder),
            Expression::Binary(_, lhs, rhs) => Ok(lhs.validate(builder)? | rhs.validate(builder)?),
        }
    }

    fn truth(
        &self,
        known: &impl Fn(i64) -> Option<bool>,
        max_outcomes: usize,
    ) -> BuildResult<Truth> {
        match self.0.as_ref() {
            Expression::Constant(value) => Ok(Truth::constant(*value)),
            Expression::Value(condition) => {
                let id = condition.value.id;
                Ok(match known(id) {
                    Some(held) => Truth::constant(held),
                    None => Truth::test(id, Truth::constant(true), Truth::constant(false)),
                })
            }
            Expression::Not(inner) => Ok(inner.truth(known, max_outcomes)?.negate()),
            Expression::Binary(op, lhs, rhs) => lhs.truth(known, max_outcomes)?.combine(
                *op,
                &rhs.truth(known, max_outcomes)?,
                max_outcomes,
            ),
        }
    }
}

impl KernelReturn for Cond {
    type Shot = bool;

    fn validate(&self, sources: &ReturnSources) -> BuildResult<()> {
        match self.0.as_ref() {
            Expression::Constant(_) => Ok(()),
            Expression::Value(condition) => {
                if condition.kind != ConditionKind::Measurement || condition.stand_in {
                    return Err(BuildError::InvalidInput(
                        "a returned condition can use only top-level measurements",
                    ));
                }
                sources.measurement(Measurement(condition.value))
            }
            Expression::Not(inner) => KernelReturn::validate(inner, sources),
            Expression::Binary(_, lhs, rhs) => {
                KernelReturn::validate(lhs, sources)?;
                KernelReturn::validate(rhs, sources)
            }
        }
    }

    fn resolve(&self, shot: &ShotRecord<'_>) -> Self::Shot {
        match self.0.as_ref() {
            Expression::Constant(value) => *value,
            Expression::Value(condition) => shot.measurement_truth(Measurement(condition.value)),
            Expression::Not(inner) => !inner.resolve(shot),
            Expression::Binary(op, lhs, rhs) => op.apply(lhs.resolve(shot), rhs.resolve(shot)),
        }
    }
}

impl From<Condition> for Cond {
    fn from(condition: Condition) -> Self {
        Self(Arc::new(Expression::Value(condition)))
    }
}

impl From<Measurement> for Cond {
    fn from(measurement: Measurement) -> Self {
        Self::from(Condition::from(measurement))
    }
}

impl From<ClassicalBit> for Cond {
    fn from(bit: ClassicalBit) -> Self {
        Self::from(Condition::from(bit))
    }
}

impl From<bool> for Cond {
    fn from(value: bool) -> Self {
        Self(Arc::new(Expression::Constant(value)))
    }
}

impl Not for Measurement {
    type Output = Cond;

    fn not(self) -> Cond {
        !Cond::from(self)
    }
}

impl Not for ClassicalBit {
    type Output = Cond;

    fn not(self) -> Cond {
        !Cond::from(self)
    }
}

impl Not for Cond {
    type Output = Self;

    fn not(self) -> Self {
        match self.0.as_ref() {
            Expression::Constant(value) => (!value).into(),
            Expression::Not(inner) => inner.clone(),
            _ => Self(Arc::new(Expression::Not(self))),
        }
    }
}

macro_rules! boolean_operator {
    ($trait:ident, $method:ident, $operator:ident) => {
        impl<T: Into<Self>> $trait<T> for Cond {
            type Output = Self;

            fn $method(self, rhs: T) -> Self {
                self.binary(Operator::$operator, rhs.into())
            }
        }
    };
}

boolean_operator!(BitAnd, bitand, And);
boolean_operator!(BitOr, bitor, Or);
boolean_operator!(BitXor, bitxor, Xor);

#[derive(Clone, Eq, PartialEq)]
struct Truth {
    node: Arc<TruthNode>,
    outcomes: usize,
}

#[derive(Eq, PartialEq)]
enum TruthNode {
    Constant(bool),
    Test { id: i64, yes: Truth, no: Truth },
}

impl Truth {
    fn constant(value: bool) -> Self {
        Self {
            node: Arc::new(TruthNode::Constant(value)),
            outcomes: 1,
        }
    }

    fn test(id: i64, yes: Self, no: Self) -> Self {
        if yes == no {
            return yes;
        }
        Self {
            outcomes: yes.outcomes.saturating_add(no.outcomes),
            node: Arc::new(TruthNode::Test { id, yes, no }),
        }
    }

    fn negate(&self) -> Self {
        match self.node.as_ref() {
            TruthNode::Constant(value) => Self::constant(!value),
            TruthNode::Test { id, yes, no } => Self::test(*id, yes.negate(), no.negate()),
        }
    }

    fn restrict(&self, condition: i64, value: bool) -> Self {
        match self.node.as_ref() {
            TruthNode::Constant(_) => self.clone(),
            TruthNode::Test { id, yes, no } if *id == condition => {
                if value {
                    yes.clone()
                } else {
                    no.clone()
                }
            }
            TruthNode::Test { id, yes, no } => Self::test(
                *id,
                yes.restrict(condition, value),
                no.restrict(condition, value),
            ),
        }
    }

    fn combine(&self, op: Operator, rhs: &Self, max_outcomes: usize) -> BuildResult<Self> {
        let result = match self.node.as_ref() {
            TruthNode::Constant(lhs) => match (op.apply(*lhs, false), op.apply(*lhs, true)) {
                (false, true) => rhs.clone(),
                (true, false) => rhs.negate(),
                (value, _) => Self::constant(value),
            },
            TruthNode::Test { id, yes, no } => Self::test(
                *id,
                yes.combine(op, &rhs.restrict(*id, true), max_outcomes)?,
                no.combine(op, &rhs.restrict(*id, false), max_outcomes)?,
            ),
        };
        if result.outcomes > max_outcomes {
            return Err(BuildError::LimitExceeded(
                "a retained condition may have at most 64 outcome paths",
            ));
        }
        Ok(result)
    }

    fn agrees_with(&self, other: &Self) -> Option<bool> {
        match (self.node.as_ref(), other.node.as_ref()) {
            (TruthNode::Constant(a), TruthNode::Constant(b)) => Some(a == b),
            (
                TruthNode::Test { id: a, yes, no },
                TruthNode::Test {
                    id: b,
                    yes: other_yes,
                    no: other_no,
                },
            ) if a == b => {
                let agrees = yes.agrees_with(other_yes)?;
                (no.agrees_with(other_no) == Some(agrees)).then_some(agrees)
            }
            _ => None,
        }
    }

    fn forced(&self, outcome: bool) -> Option<BTreeMap<i64, bool>> {
        match self.node.as_ref() {
            TruthNode::Constant(value) => (*value == outcome).then(BTreeMap::new),
            TruthNode::Test { id, yes, no } => match (yes.forced(outcome), no.forced(outcome)) {
                (Some(mut yes), Some(no)) => {
                    yes.retain(|id, value| no.get(id) == Some(value));
                    Some(yes)
                }
                (Some(mut yes), None) => {
                    yes.insert(*id, true);
                    Some(yes)
                }
                (None, Some(mut no)) => {
                    no.insert(*id, false);
                    Some(no)
                }
                (None, None) => None,
            },
        }
    }
}

pub(super) struct CompoundFact {
    truth: Truth,
    outcome: bool,
    forced: BTreeMap<i64, bool>,
    loop_depth: usize,
}

impl KernelBuilder<'_> {
    /// Branch once on a retained Boolean expression. A measurement
    /// expression uses the packed selects for up to 64 outcome paths.
    #[track_caller]
    pub fn if_cond(
        &mut self,
        condition: &Cond,
        mut arm: impl FnMut(&mut Self, bool) -> BuildResult<()>,
    ) -> BuildResult<()> {
        self.ready()?;
        if !condition.validate(self)? {
            let (test, negated) = match condition.0.as_ref() {
                Expression::Not(inner) => (inner, true),
                _ => (condition, false),
            };
            if let Expression::Constant(value) = test.0.as_ref() {
                return self.in_scope(|k| arm(k, *value != negated));
            }
            let id = self.expression_bit(test)?;
            return self.if_test(id, |k, reached| arm(k, reached != negated));
        }
        let truth = condition.truth(&|_| None, MAX_CONDITION_OUTCOMES)?;
        if let Some(outcome) = self.compound_outcome(&truth) {
            return self.in_scope(|k| arm(k, outcome));
        }
        let reduced = condition.truth(&|id| self.known_branch(id), MAX_CONDITION_OUTCOMES)?;
        match reduced.node.as_ref() {
            TruthNode::Constant(value) => return self.in_scope(|k| arm(k, *value)),
            TruthNode::Test { id, yes, no } => {
                if let (TruthNode::Constant(value), TruthNode::Constant(_)) =
                    (yes.node.as_ref(), no.node.as_ref())
                {
                    return self.if_test(*id, |k, reached| arm(k, reached == *value));
                }
            }
        }
        let id = self.truth_bit(&reduced)?;
        self.if_test(id, |k, reached| {
            k.compound_facts.push(CompoundFact {
                truth: truth.clone(),
                outcome: reached,
                forced: reduced.forced(reached).unwrap_or_default(),
                loop_depth: k.loops.len(),
            });
            let result = arm(k, reached);
            k.compound_facts.pop();
            result
        })
    }

    /// Branch on an expression one test at a time in operand order.
    /// The closure runs for each reachable outcome path of the expression.
    #[track_caller]
    pub fn if_short_circuit(
        &mut self,
        condition: &Cond,
        mut arm: impl FnMut(&mut Self, bool) -> BuildResult<()>,
    ) -> BuildResult<()> {
        self.ready()?;
        condition.validate(self)?;
        let truth = condition.truth(&|id| self.known_branch(id), usize::MAX)?;
        self.in_scope(|k| k.trace_condition(&truth, &mut arm))
    }

    #[track_caller]
    fn trace_condition(
        &mut self,
        truth: &Truth,
        arm: &mut impl FnMut(&mut Self, bool) -> BuildResult<()>,
    ) -> BuildResult<()> {
        match truth.node.as_ref() {
            TruthNode::Constant(value) => arm(self, *value),
            TruthNode::Test { id, yes, no } => self.if_test(*id, |k, reached| {
                k.trace_condition(if reached { yes } else { no }, arm)
            }),
        }
    }

    pub(super) fn known_branch(&self, id: i64) -> Option<bool> {
        self.branch_facts.get(&id).copied().or_else(|| {
            self.compound_facts
                .iter()
                .rev()
                .filter(|fact| fact.loop_depth == self.loops.len())
                .find_map(|fact| fact.forced.get(&id).copied())
        })
    }

    fn compound_outcome(&self, truth: &Truth) -> Option<bool> {
        self.compound_facts
            .iter()
            .rev()
            .filter(|fact| fact.loop_depth == self.loops.len())
            .find_map(|fact| {
                fact.truth
                    .agrees_with(truth)
                    .map(|agrees| agrees == fact.outcome)
            })
    }

    #[track_caller]
    fn truth_bit(&mut self, truth: &Truth) -> BuildResult<i64> {
        match truth.node.as_ref() {
            TruthNode::Constant(value) => self.bit_constant(*value),
            TruthNode::Test { id, yes, no } => {
                let yes = self.truth_bit(yes)?;
                let no = self.truth_bit(no)?;
                self.select_id(*id, yes, no)
            }
        }
    }

    #[track_caller]
    fn expression_bit(&mut self, condition: &Cond) -> BuildResult<i64> {
        match condition.0.as_ref() {
            Expression::Constant(value) => self.bit_constant(*value),
            Expression::Value(condition) => self.condition_id(*condition),
            Expression::Not(inner) => {
                let value = self.expression_bit(inner)?;
                let unset = self.bit_constant(false)?;
                self.compare_condition_bits(packed::COMPARE_EQ, value, unset)
            }
            Expression::Binary(op, lhs, rhs) => {
                let lhs = self.expression_bit(lhs)?;
                let rhs = self.expression_bit(rhs)?;
                self.compare_condition_bits(op.word(), lhs, rhs)
            }
        }
    }

    #[track_caller]
    fn bit_constant(&mut self, value: bool) -> BuildResult<i64> {
        let zero = Expr::from(0);
        let comparison = if value {
            packed::COMPARE_EQ
        } else {
            packed::COMPARE_NE
        };
        let lhs = self.numeric(&zero, NumericType::I64)?;
        let rhs = self.numeric(&zero, NumericType::I64)?;
        self.compare_condition_bits(comparison, lhs, rhs)
    }

    #[track_caller]
    fn compare_condition_bits(&mut self, op: i64, lhs: i64, rhs: i64) -> BuildResult<i64> {
        self.classical_compare(op, false, lhs, rhs)
            .map(|bit| Condition::from(bit).value.id)
    }
}
