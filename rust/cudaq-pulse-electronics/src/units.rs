// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact wall-clock times and program-clock rounding.

use std::{borrow::Cow, cmp::Ordering, f64::consts::PI, fmt, ops::Neg};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{FromPrimitive, Signed, ToPrimitive, Zero};
use serde_json::Number;

const MAX_DURATION_CYCLES: i64 = 1 << 53;
const GRID_TOLERANCE: f64 = 1e-9;

#[cfg_attr(target_os = "linux", link(name = "m"))]
unsafe extern "C" {
    #[link_name = "erf"]
    fn c_erf(value: f64) -> f64;
}

#[doc(hidden)]
pub fn gaussian_area_ns(duration_ns: f64, sigma_ns: f64) -> f64 {
    let scaled = duration_ns / (2.0 * 2.0_f64.sqrt() * sigma_ns);
    // SAFETY: erf takes and returns one f64 and has no pointer preconditions.
    sigma_ns * (2.0 * PI).sqrt() * unsafe { c_erf(scaled) }
}

/// One nanosecond.
#[doc = include_str!("python_links/units/NS.md")]
pub const NS: Time = Time(Nanoseconds::Whole(1));
/// One microsecond.
#[doc = include_str!("python_links/units/US.md")]
pub const US: Time = Time(Nanoseconds::Whole(1_000));
/// One millisecond.
#[doc = include_str!("python_links/units/MS.md")]
pub const MS: Time = Time(Nanoseconds::Whole(1_000_000));
/// One second.
#[doc = include_str!("python_links/units/S.md")]
pub const S: Time = Time(Nanoseconds::Whole(1_000_000_000));

/// A time or duration conversion error.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum UnitError {
    /// A time or scalar must be finite.
    NonFinite,
    /// The exact time is outside the range of a finite `f64` in nanoseconds.
    TimeOverflow,
    /// A time ratio has a zero denominator or an operation divides by zero.
    DivisionByZero,
    /// The program clock must be finite and positive.
    InvalidClock,
    /// A line grid must span at least one program cycle.
    InvalidGrid,
    /// A duration has a nonintegral number of program cycles.
    FractionalCycles,
    /// A duration has a negative number of program cycles.
    NegativeCycles,
    /// The result exceeds the supported cycle count.
    CycleOverflow,
}

impl fmt::Display for UnitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NonFinite => "a time and its scalars must be finite",
            Self::TimeOverflow => "time is too large to represent in nanoseconds",
            Self::DivisionByZero => "cannot divide a time by zero",
            Self::InvalidClock => "the program clock must be finite and positive",
            Self::InvalidGrid => "the line grid must span at least one program cycle",
            Self::FractionalCycles => "a duration must span whole program cycles",
            Self::NegativeCycles => "a duration cannot be negative",
            Self::CycleOverflow => "duration exceeds the supported cycle count",
        })
    }
}

impl std::error::Error for UnitError {}

/// Which way a duration rounds to a line's cycle grid.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[doc = include_str!("python_links/units/RoundDirection.md")]
pub enum RoundDirection {
    /// The next grid point, with tolerance at a whole cycle.
    #[default]
    Up,
    /// The previous grid point, with tolerance at a whole cycle.
    Down,
    /// The nearer grid point, with ties rounded up.
    Nearest,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum Nanoseconds {
    Whole(i64),
    Ratio(BigRational),
}

/// A wall-clock time as an exact fraction of a nanosecond.
///
/// A floating-point input contributes its shortest decimal spelling. For
/// example, `US.checked_scale(0.1)` is exactly 100 nanoseconds.
/// Use `checked_add`, `checked_sub`, `checked_scale`, and `checked_div`
/// to keep wall-clock time distinct from cycle counts.
/// Width, fill, and alignment alone pad the displayed value and its unit.
/// Format `as_nanoseconds()` to use numeric format options.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
#[doc = include_str!("python_links/units/Time.md")]
pub struct Time(Nanoseconds);

impl Time {
    /// Construct a time from a finite number of nanoseconds.
    pub fn from_nanoseconds(nanoseconds: f64) -> Result<Self, UnitError> {
        Self::from_exact(decimal_ratio(nanoseconds)?)
    }

    /// Construct a time from an exact ratio of nanoseconds.
    pub fn from_ratio(numerator: BigInt, denominator: BigInt) -> Result<Self, UnitError> {
        if denominator.is_zero() {
            return Err(UnitError::DivisionByZero);
        }
        Self::from_exact(BigRational::new(numerator, denominator))
    }

    /// Return the exact number of nanoseconds.
    #[doc = include_str!("python_links/units/Time/exact_ns.md")]
    pub fn exact_ns(&self) -> BigRational {
        self.ratio().into_owned()
    }

    /// Return the nearest `f64` number of nanoseconds.
    pub fn as_nanoseconds(&self) -> f64 {
        match &self.0 {
            Nanoseconds::Whole(value) => *value as f64,
            Nanoseconds::Ratio(value) => value.to_f64().expect("time is finite"),
        }
    }

    /// Add two times exactly.
    pub fn checked_add(&self, other: &Self) -> Result<Self, UnitError> {
        Self::from_exact(self.ratio().as_ref() + other.ratio().as_ref())
    }

    /// Subtract two times exactly.
    pub fn checked_sub(&self, other: &Self) -> Result<Self, UnitError> {
        Self::from_exact(self.ratio().as_ref() - other.ratio().as_ref())
    }

    /// Multiply this time by the shortest decimal spelling of a finite scalar.
    pub fn checked_scale(&self, scalar: f64) -> Result<Self, UnitError> {
        Self::from_exact(self.ratio().as_ref() * decimal_ratio(scalar)?)
    }

    /// Divide this time by the shortest decimal spelling of a finite scalar.
    pub fn checked_div(&self, scalar: f64) -> Result<Self, UnitError> {
        let scalar = decimal_ratio(scalar)?;
        if scalar.is_zero() {
            return Err(UnitError::DivisionByZero);
        }
        Self::from_exact(self.ratio().as_ref() / scalar)
    }

    /// Convert a duration exactly to whole program cycles in `0..=2^53`.
    pub fn to_cycles(&self, clock_ghz: f64) -> Result<i64, UnitError> {
        let cycles = self.cycles_ratio(clock_ghz)?;
        if !cycles.is_integer() {
            return Err(UnitError::FractionalCycles);
        }
        if cycles.numer() < &BigInt::ZERO {
            return Err(UnitError::NegativeCycles);
        }
        cycles
            .numer()
            .to_i64()
            .filter(|count| *count <= MAX_DURATION_CYCLES)
            .ok_or(UnitError::CycleOverflow)
    }

    /// Round this duration onto a grid of program cycles.
    #[doc = include_str!("python_links/units/Time/round_cycles.md")]
    pub fn round_cycles(
        &self,
        clock_ghz: f64,
        grid_cycles: u64,
        direction: RoundDirection,
    ) -> Result<i64, UnitError> {
        // The Python tracer converts its exact cycle ratio to a float before
        // line-grid rounding. It uses the exact ratio for whole durations.
        let cycles = self
            .cycles_ratio(clock_ghz)?
            .to_f64()
            .filter(|value| value.is_finite())
            .ok_or(UnitError::CycleOverflow)?;
        round_on_grid(cycles, grid_cycles, direction)
    }

    fn from_exact(nanoseconds: BigRational) -> Result<Self, UnitError> {
        if let Some(whole) = nanoseconds
            .numer()
            .to_i64()
            .filter(|_| nanoseconds.is_integer())
        {
            return Ok(Self(Nanoseconds::Whole(whole)));
        }
        if !nanoseconds.to_f64().is_some_and(f64::is_finite) {
            return Err(UnitError::TimeOverflow);
        }
        Ok(Self(Nanoseconds::Ratio(nanoseconds)))
    }

    fn ratio(&self) -> Cow<'_, BigRational> {
        match &self.0 {
            Nanoseconds::Whole(value) => Cow::Owned(BigRational::from_integer((*value).into())),
            Nanoseconds::Ratio(value) => Cow::Borrowed(value),
        }
    }

    fn cycles_ratio(&self, clock_ghz: f64) -> Result<BigRational, UnitError> {
        if !clock_ghz.is_finite() || clock_ghz <= 0.0 {
            return Err(UnitError::InvalidClock);
        }
        let cycles = self.ratio().as_ref() * decimal_ratio(clock_ghz)?;
        // As Python's in_cycles: a float may be off by 4 units in its last
        // place, up to 2**-10 cycles, so 7 / 2.4 ns at 2.4 GHz is 7 cycles.
        if !cycles.is_integer() {
            let whole = (&cycles + BigRational::new(1.into(), 2.into())).floor();
            let (numerator, denominator) = (cycles.numer(), cycles.denom());
            let off = (numerator - whole.numer() * denominator).abs() << 50usize;
            if off <= numerator.abs().min(denominator << 40usize) {
                return Ok(whole);
            }
        }
        Ok(cycles)
    }
}

/// Convert compiled cycle counts with the program clock's period as
/// `#pulse.control_system` writes it: 2400 cycles at 2.4 GHz are 1000 ns.
#[doc(hidden)]
pub fn time_from_program_cycles(cycles: i64, clock_ghz: f64) -> Result<Time, UnitError> {
    let clock = program_clock(clock_ghz)?;
    Time::from_exact(BigRational::from_integer(cycles.into()) / clock)
}

/// The fraction of smallest denominator whose float is the clock, as
/// Python's clock_period_fs finds it: the first convergent of the float's
/// continued fraction that is exactly the clock, 12/5 for 2.4 GHz.
fn program_clock(clock_ghz: f64) -> Result<BigRational, UnitError> {
    let exact = BigRational::from_float(clock_ghz)
        .filter(|clock| clock.numer() > &BigInt::ZERO)
        .ok_or(UnitError::InvalidClock)?;
    let (mut x, mut y) = (exact.numer().clone(), exact.denom().clone());
    let (mut p0, mut p1) = (BigInt::ZERO, BigInt::from(1));
    let (mut q0, mut q1) = (BigInt::from(1), BigInt::ZERO);
    while !y.is_zero() {
        let term = &x / &y;
        (p0, p1) = (p1.clone(), &term * &p1 + p0);
        (q0, q1) = (q1.clone(), &term * &q1 + q0);
        let (p, q) = (p1.to_f64(), q1.to_f64());
        if p.zip(q).is_some_and(|(p, q)| p / q == clock_ghz) {
            break;
        }
        (x, y) = (y.clone(), x - term * y);
    }
    Ok(BigRational::new(p1, q1))
}

#[doc(hidden)]
pub fn time_from_exact_nanoseconds(nanoseconds: BigRational) -> Result<Time, UnitError> {
    Time::from_exact(nanoseconds)
}

impl From<i64> for Time {
    fn from(nanoseconds: i64) -> Self {
        Self(Nanoseconds::Whole(nanoseconds))
    }
}

impl fmt::Display for Time {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let nanoseconds = self.ratio();
        let magnitude = nanoseconds.numer().abs();
        let (unit, scale) = [("s", 1_000_000_000), ("ms", 1_000_000), ("us", 1_000)]
            .into_iter()
            .find(|&(_, scale)| magnitude >= nanoseconds.denom() * scale)
            .unwrap_or(("ns", 1));
        let value = nanoseconds.as_ref() / BigRational::from_integer(scale.into());
        let mut text = time_decimal(&value);
        if f.width().is_none() || f.precision().is_some() {
            return write!(f, "{text} {unit}");
        }
        text.push(' ');
        text.push_str(unit);
        f.pad(&text)
    }
}

fn time_decimal(value: &BigRational) -> String {
    let nearest = value.to_f64().expect("time is finite");
    let scientific = format!("{nearest:e}");
    let (mantissa, exponent) = scientific.split_once('e').expect("scientific notation");
    let exponent: i32 = exponent.parse().expect("a decimal exponent");
    let approximate = if (-4..16).contains(&exponent) {
        let mut fixed = nearest.to_string();
        if !fixed.contains('.') {
            fixed.push_str(".0");
        }
        fixed
    } else {
        format!("{mantissa}e{exponent:+03}")
    };

    let mut remaining = value.denom().clone();
    let mut places = 0_u32;
    for factor in [2_u8, 5] {
        let mut count = 0;
        while (&remaining % factor).is_zero() {
            remaining /= factor;
            count += 1;
        }
        places = places.max(count);
    }
    if remaining != BigInt::from(1) {
        return approximate;
    }

    let digits = value.numer().abs() * BigInt::from(10_u8).pow(places) / value.denom();
    let places = places as usize;
    let digits = format!("{digits:0>width$}", width = places + 1);
    let (whole, fraction) = digits.split_at(digits.len() - places);
    let sign = if value.is_negative() { "-" } else { "" };
    let exact = if fraction.is_empty() {
        format!("{sign}{whole}")
    } else {
        format!("{sign}{whole}.{fraction}")
    };
    if approximate.len() < exact.len()
        && decimal_ratio(nearest)
            .as_ref()
            .is_ok_and(|rounded| rounded == value)
    {
        return approximate;
    }
    exact
}

impl Ord for Time {
    fn cmp(&self, other: &Self) -> Ordering {
        match (&self.0, &other.0) {
            (Nanoseconds::Whole(left), Nanoseconds::Whole(right)) => left.cmp(right),
            _ => self.ratio().cmp(&other.ratio()),
        }
    }
}

impl PartialOrd for Time {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Neg for Time {
    type Output = Self;

    fn neg(self) -> Self {
        match self.0 {
            Nanoseconds::Whole(whole) if whole != i64::MIN => Self::from(-whole),
            value => {
                Self::from_exact(-Self(value).ratio().into_owned()).expect("negation is finite")
            }
        }
    }
}

fn decimal_ratio(value: f64) -> Result<BigRational, UnitError> {
    let number = Number::from_f64(value).ok_or(UnitError::NonFinite)?;
    let text = number.as_str();
    let (mantissa, exponent) = text.split_once('e').map_or((text, 0), |(mantissa, exp)| {
        (mantissa, exp.parse::<i32>().expect("JSON exponent"))
    });
    let (integer, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let significand = format!("{integer}{fraction}")
        .parse::<BigInt>()
        .expect("JSON significand");
    let shift = exponent - fraction.len() as i32;
    let scale = BigInt::from(10).pow(shift.unsigned_abs());
    if shift < 0 {
        Ok(BigRational::new(significand, scale))
    } else {
        Ok(BigRational::from_integer(significand * scale))
    }
}

#[doc(hidden)]
pub fn round_on_grid(
    cycles: f64,
    grid_cycles: u64,
    direction: RoundDirection,
) -> Result<i64, UnitError> {
    if grid_cycles == 0 {
        return Err(UnitError::InvalidGrid);
    }
    if !cycles.is_finite() {
        return Err(UnitError::NonFinite);
    }
    if cycles < 0.0 {
        return Err(UnitError::NegativeCycles);
    }
    let grid = BigInt::from(grid_cycles);
    let rounded = match direction {
        RoundDirection::Up => {
            let whole = BigInt::from_f64((cycles - GRID_TOLERANCE).ceil())
                .ok_or(UnitError::CycleOverflow)?;
            ((whole + &grid - 1) / &grid) * grid
        }
        RoundDirection::Down => {
            let whole = BigInt::from_f64((cycles + GRID_TOLERANCE).floor())
                .ok_or(UnitError::CycleOverflow)?;
            (whole / &grid) * grid
        }
        RoundDirection::Nearest => {
            let timesteps = BigInt::from_f64((cycles / grid_cycles as f64 + 0.5).floor())
                .ok_or(UnitError::CycleOverflow)?;
            timesteps * grid
        }
    };
    rounded.to_i64().ok_or(UnitError::CycleOverflow)
}
