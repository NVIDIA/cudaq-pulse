// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

/// One class of operation used by controller-side classical functions.
#[doc = include_str!("../python_links/controller/OpClass.md")]
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(usize)]
pub enum OpClass {
    /// Addition or subtraction.
    Add,
    /// Multiplication.
    Mul,
    /// Division or remainder.
    Div,
    /// Comparison.
    Compare,
    /// Conditional branch.
    Branch,
    /// Data load.
    Load,
    /// Type conversion.
    Convert,
    /// Population count.
    Popcount,
    /// Square root.
    Sqrt,
    /// Exponential function.
    Exp,
    /// Logarithm.
    Log,
    /// Trigonometric function.
    Trig,
    /// A recorded loop's counter and jump per iteration.
    Loop,
}

impl OpClass {
    /// The operation classes in controller report order.
    pub const ALL: [Self; 13] = [
        Self::Add,
        Self::Mul,
        Self::Div,
        Self::Compare,
        Self::Branch,
        Self::Load,
        Self::Convert,
        Self::Popcount,
        Self::Sqrt,
        Self::Exp,
        Self::Log,
        Self::Trig,
        Self::Loop,
    ];

    /// The name used in a control system dictionary.
    pub const fn name(self) -> &'static str {
        [
            "add", "mul", "div", "compare", "branch", "load", "convert", "popcount", "sqrt", "exp",
            "log", "trig", "loop",
        ][self as usize]
    }

    /// Find an operation class by its control system name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|class| class.name() == name)
    }
}

impl fmt::Display for OpClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Operation counts along a classical function's longest path.
#[doc = include_str!("../python_links/controller/OpCounts.md")]
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct OpCounts([u64; OpClass::Loop as usize]);

impl OpCounts {
    #[cfg(feature = "macros")]
    pub(crate) fn record(&mut self, class: OpClass) {
        self.0[class as usize] += 1;
    }

    /// Count of an operation class. Loop bookkeeping is costed separately.
    #[doc = include_str!("../python_links/controller/OpCounts/get.md")]
    pub fn get(&self, class: OpClass) -> Option<u64> {
        self.0.get(class as usize).copied()
    }

    /// Copy the table with one count changed. `Loop` has no operation count.
    #[doc = include_str!("../python_links/controller/OpCounts/replace.md")]
    pub fn replace(mut self, class: OpClass, count: u64) -> Option<Self> {
        *self.0.get_mut(class as usize)? = count;
        Some(self)
    }

    /// The sum over the counted classes.
    #[doc = include_str!("../python_links/controller/OpCounts/total.md")]
    pub fn total(&self) -> u128 {
        self.0.into_iter().map(u128::from).sum()
    }
}

impl fmt::Display for OpCounts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        format_table(f, "OpCounts", &self.0, 0)
    }
}

/// Processor clock cycles for each operation class. Defaults to one per class.
#[doc = include_str!("../python_links/controller/OpCycles.md")]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct OpCycles([u64; OpClass::ALL.len()]);

impl Default for OpCycles {
    fn default() -> Self {
        Self([1; OpClass::ALL.len()])
    }
}

impl OpCycles {
    /// Convert an observed operation path into modeled processor cycles.
    pub fn cycles_for(&self, operations: &OpCounts) -> Option<u128> {
        operations
            .0
            .iter()
            .zip(self.0)
            .try_fold(0_u128, |total, (&count, cycles)| {
                total.checked_add(u128::from(count) * u128::from(cycles))
            })
    }

    /// Cost of this operation in processor cycles.
    #[doc = include_str!("../python_links/controller/OpCycles/get.md")]
    pub fn get(&self, class: OpClass) -> u64 {
        self.0[class as usize]
    }

    /// Copy the table with one cycle cost changed.
    #[doc = include_str!("../python_links/controller/OpCycles/replace.md")]
    pub fn replace(mut self, class: OpClass, cycles: u64) -> Self {
        self.0[class as usize] = cycles;
        self
    }
}

impl fmt::Display for OpCycles {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        format_table(f, "OpCycles", &self.0, 1)
    }
}

fn format_table(
    f: &mut fmt::Formatter<'_>,
    name: &str,
    values: &[u64],
    default: u64,
) -> fmt::Result {
    write!(f, "{name}(")?;
    let mut separator = "";
    for (class, &value) in OpClass::ALL.iter().zip(values) {
        if value != default {
            write!(f, "{separator}{class}={value}")?;
            separator = ", ";
        }
    }
    f.write_str(")")
}
