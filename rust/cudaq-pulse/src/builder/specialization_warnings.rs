// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{fmt, panic::Location, sync::Arc};

#[cfg(feature = "macros")]
use super::KernelBuilder;
use crate::formatting::PythonString;

/// Diagnostic for a float argument explicitly used during kernel recording.
#[derive(Clone, Debug, Eq, PartialEq)]
#[doc = include_str!("../python_links/SpecializationWarning.md")]
pub struct SpecializationWarning {
    /// Name of the host argument whose value was needed.
    pub parameter: &'static str,
    /// Operation that needs the concrete argument.
    pub operation: &'static str,
    /// Source of the explicit specialization request.
    pub location: &'static Location<'static>,
    kernel: Arc<str>,
}

impl fmt::Display for SpecializationWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let parameter = PythonString(self.parameter);
        write!(
            f,
            "pulse kernel {}(): float argument {parameter} is used in {} at line {}, which needs \
             its value while tracing, so the kernel is compiled again for every new value of \
             {parameter}. To keep it a runtime parameter, compute that value on the host and \
             pass it in; otherwise annotate it as int, or give it a fixed value, to make the \
             specialization explicit.",
            self.kernel,
            self.operation,
            self.location.line(),
        )
    }
}

pub(super) struct StaticParameterUse {
    parameter: &'static str,
    operation: &'static str,
    location: &'static Location<'static>,
}

pub(super) fn warnings_for(
    kernel: &str,
    uses: Vec<StaticParameterUse>,
) -> Option<Arc<[SpecializationWarning]>> {
    if uses.is_empty() {
        return None;
    }
    let kernel = Arc::<str>::from(kernel);
    Some(
        uses.into_iter()
            .map(|entry| SpecializationWarning {
                parameter: entry.parameter,
                operation: entry.operation,
                location: entry.location,
                kernel: Arc::clone(&kernel),
            })
            .collect(),
    )
}

#[cfg(feature = "macros")]
impl KernelBuilder<'_> {
    #[track_caller]
    pub(crate) fn warn_specialization(&mut self, parameter: &'static str, operation: &'static str) {
        let uses = &mut self
            .diagnostics
            .get_or_insert_with(Default::default)
            .static_parameter_uses;
        if uses.iter().all(|entry| entry.parameter != parameter) {
            uses.push(StaticParameterUse {
                parameter,
                operation,
                location: Location::caller(),
            });
        }
    }
}
