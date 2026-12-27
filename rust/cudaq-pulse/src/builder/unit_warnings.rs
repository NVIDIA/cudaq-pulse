// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeSet, fmt, panic::Location, sync::Mutex};

use num_traits::ToPrimitive;

use super::{Duration, Expr, KernelBuilder, ShapeTime};

/// An opt-in warning about a bare time or a frequency unlikely to be in hertz.
#[derive(Clone, Debug, Eq, PartialEq)]
#[doc = include_str!("../python_links/UnitWarning.md")]
pub struct UnitWarning {
    /// Explanation of the value that may use unintended units.
    pub message: String,
    /// Recorded source location of the kernel operation that uses the value.
    pub location: &'static Location<'static>,
}

impl fmt::Display for UnitWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

pub(super) struct UnitDiagnostics {
    carrier_hz: f64,
    rounded: Mutex<BTreeSet<i64>>,
    pub(super) warnings: Vec<UnitWarning>,
}

impl UnitDiagnostics {
    pub(super) fn remember_rounded(&self, cycles: i64) {
        self.rounded.lock().unwrap().insert(cycles);
    }
}

enum Number {
    Integer(i64),
    Float(f64),
}

impl Number {
    fn from_expr(expr: &Expr) -> Option<Self> {
        if let Some(value) = expr.literal_integer() {
            Some(Self::Integer(value))
        } else {
            expr.literal_float().ok().flatten().map(Self::Float)
        }
    }

    fn value(&self) -> f64 {
        match self {
            Self::Integer(value) => *value as f64,
            Self::Float(value) => *value,
        }
    }

    fn integer(&self) -> Option<i64> {
        match self {
            Self::Integer(value) => Some(*value),
            Self::Float(value) => value.to_i64().filter(|&integer| integer as f64 == *value),
        }
    }
}

impl fmt::Display for Number {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Integer(value) => value.fmt(f),
            Self::Float(value) => {
                let text = format!("{value:?}");
                if let Some((mantissa, exponent)) = text.split_once('e') {
                    let exponent: i32 = exponent.parse().unwrap();
                    return write!(f, "{mantissa}e{exponent:+03}");
                }
                f.write_str(&text)
            }
        }
    }
}

impl KernelBuilder<'_> {
    /// Capture unit warnings for subsequent operations recorded by this builder.
    pub fn enable_unit_warnings(&mut self) {
        self.diagnostics
            .get_or_insert_with(Default::default)
            .unit
            .get_or_insert_with(|| UnitDiagnostics {
                carrier_hz: self.target.map_or(self.clock_ghz * 1e9, |target| {
                    target.unit_warning_carrier_hz()
                }),
                rounded: Mutex::default(),
                warnings: Vec::new(),
            });
    }

    /// Read the warnings captured so far in recording order.
    pub fn unit_warnings(&self) -> &[UnitWarning] {
        self.diagnostics
            .as_ref()
            .and_then(|state| state.unit.as_ref())
            .map_or(&[], |checks| checks.warnings.as_slice())
    }

    #[track_caller]
    pub(super) fn warn_duration(&mut self, op: &str, name: &str, duration: &Duration) {
        let Some(checks) = self
            .diagnostics
            .as_mut()
            .and_then(|state| state.unit.as_mut())
        else {
            return;
        };
        let number = match duration {
            Duration::Cycles(value) => Some(Number::Integer(*value)),
            Duration::Expression(expr) => Number::from_expr(expr),
            Duration::Time(_) => None,
        };
        checks.warn_time(op, name, number, self.clock_ghz);
    }

    #[track_caller]
    pub(super) fn warn_shape(&mut self, op: &str, name: &str, time: &ShapeTime) {
        let unit = self
            .diagnostics
            .as_mut()
            .and_then(|state| state.unit.as_mut());
        if let (Some(checks), ShapeTime::Cycles(expr)) = (unit, time) {
            checks.warn_time(op, name, Number::from_expr(expr), self.clock_ghz);
        }
    }

    #[track_caller]
    pub(super) fn warn_frequency(&mut self, op: &str, value: &Expr, fractional_cutoff: f64) {
        let Some(checks) = self
            .diagnostics
            .as_mut()
            .and_then(|state| state.unit.as_mut())
        else {
            return;
        };
        let Some(number) = Number::from_expr(value) else {
            return;
        };
        let value = number.value();
        if value == 0.0 || value.abs() >= fractional_cutoff * checks.carrier_hz {
            return;
        }
        let what = if op == "shift_frequency" {
            "a shift"
        } else {
            "a frequency"
        };
        checks.warnings.push(UnitWarning {
            message: format!(
                "{op}(): {number} is {what} of {}, far below the quantum system's carriers \
                 (the lowest is {}), so it is probably not in Hz; frequencies are in Hz, as \
                 {number}e6 for {number} MHz",
                hz(value),
                hz(checks.carrier_hz),
            ),
            location: Location::caller(),
        });
    }
}

impl UnitDiagnostics {
    #[track_caller]
    fn warn_time(&mut self, op: &str, name: &str, number: Option<Number>, clock_ghz: f64) {
        let Some(number) = number else { return };
        if number.value() == 0.0
            || number
                .integer()
                .is_some_and(|cycles| self.rounded.get_mut().unwrap().contains(&cycles))
        {
            return;
        }
        let clock = if clock_ghz >= 1.0 {
            format!("{} GHz", general(clock_ghz))
        } else {
            format!("{} MHz", general(clock_ghz * 1e3))
        };
        self.warnings.push(UnitWarning {
            message: format!(
                "{op}(): {name} {number} has no units, so it is {number} clock cycles \
                 ({} ns at the {clock} clock); write it with units, as {number} * pulse.ns",
                general(number.value() / clock_ghz),
            ),
            location: Location::caller(),
        });
    }
}

fn hz(value: f64) -> String {
    for (scale, unit) in [(1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz")] {
        if value.abs() >= scale {
            return format!("{} {unit}", general(value / scale));
        }
    }
    format!("{} Hz", general(value))
}

// Python's default general format uses six significant digits.
fn general(value: f64) -> String {
    let scientific = format!("{value:.5e}");
    let Some((mantissa, exponent)) = scientific.split_once('e') else {
        return scientific;
    };
    let exponent: i32 = exponent.parse().unwrap();
    if (-4..6).contains(&exponent) {
        let decimals = usize::try_from(5 - exponent).unwrap();
        let fixed = format!("{value:.decimals$}");
        if fixed.contains('.') {
            return fixed.trim_end_matches('0').trim_end_matches('.').to_owned();
        }
        return fixed;
    }
    let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
    format!("{mantissa}e{exponent:+03}")
}
