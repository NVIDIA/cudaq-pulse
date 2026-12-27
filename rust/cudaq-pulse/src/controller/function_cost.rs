// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use super::{OpClass, OpCounts, OpCycles, usage::OVERFLOW};
use crate::Error;

/// Static resource summary supplied by the language that implements a classical function.
#[derive(Clone, Debug, Eq, PartialEq)]
#[doc = include_str!("../python_links/controller/FunctionCost.md")]
pub struct FunctionCost {
    /// Function identifier in the scheduled call manifest.
    #[doc = include_str!("../python_links/controller/FunctionCost/name.md")]
    pub name: String,
    /// Longest-path counts, including an addition and a branch per loop iteration.
    #[doc = include_str!("../python_links/controller/FunctionCost/ops.md")]
    pub ops: OpCounts,
    /// Operations stored when loops are rolled, including both arms of branches.
    #[doc = include_str!("../python_links/controller/FunctionCost/size.md")]
    pub size: u64,
    /// Maximum number of scalar locals held in addition to arguments and results.
    #[doc = include_str!("../python_links/controller/FunctionCost/local_count.md")]
    pub local_count: u64,
    /// Number of loops in the function body and its inlined helpers.
    #[doc = include_str!("../python_links/controller/FunctionCost/loop_count.md")]
    pub loop_count: u64,
    /// Functions whose helper bodies were included in the counts.
    #[doc = include_str!("../python_links/controller/FunctionCost/helpers.md")]
    pub helpers: Vec<String>,
    /// Source diagnostics that prevent static evaluation of the function.
    #[doc = include_str!("../python_links/controller/FunctionCost/violations.md")]
    pub violations: Vec<String>,
    /// Loop iterations on the longest path.
    #[doc = include_str!("../python_links/controller/FunctionCost/iteration_count.md")]
    pub iteration_count: u64,
    /// Operations stored when all loops are unrolled.
    #[doc = include_str!("../python_links/controller/FunctionCost/unrolled_size.md")]
    pub unrolled_size: u64,
    /// First use of each operation class, including classes used off the longest path.
    #[doc = include_str!("../python_links/controller/FunctionCost/uses.md")]
    pub uses: BTreeMap<OpClass, String>,
}

impl FunctionCost {
    /// Total counted operations on the longest path.
    #[doc = include_str!("../python_links/controller/FunctionCost/total.md")]
    pub fn total(&self) -> u128 {
        self.ops.total()
    }

    /// Whether the function body satisfies the frontend's static cost rules.
    #[doc = include_str!("../python_links/controller/FunctionCost/runs_on_processor.md")]
    pub fn runs_on_processor(&self) -> bool {
        self.violations.is_empty()
    }

    /// Clock cycles on the longest path with the supplied processor costs.
    /// Rolled loops pay the processor's loop cost once per iteration.
    #[doc = include_str!("../python_links/controller/FunctionCost/processor_cycles.md")]
    pub fn processor_cycles(&self, cycles_per_op: &OpCycles, loops: bool) -> Result<u128, Error> {
        let mut operations = self.ops;
        for class in [OpClass::Add, OpClass::Branch] {
            let adjusted = operations
                .get(class)
                .and_then(|count| count.checked_sub(self.iteration_count))
                .ok_or(Error::UnsupportedControllerReport(
                    "static function costs must include one add and branch for every loop iteration",
                ))?;
            operations = operations
                .replace(class, adjusted)
                .expect("add and branch are counted operation classes");
        }
        let overhead = if loops {
            u128::from(self.iteration_count) * u128::from(cycles_per_op.get(OpClass::Loop))
        } else {
            0
        };
        cycles_per_op
            .cycles_for(&operations)
            .and_then(|base| base.checked_add(overhead))
            .ok_or(OVERFLOW)
    }
}
