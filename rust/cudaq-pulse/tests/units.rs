// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::units::{MS, NS, RoundDirection, S, Time, US, UnitError};
use num_rational::BigRational;
use serde_json::Value;

const ROUNDING: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/parity/rounding.json"
));

fn time(value: &Value) -> Time {
    if let Some(ratio) = value.as_array() {
        Time::from_ratio(
            ratio[0].as_str().unwrap().parse().unwrap(),
            ratio[1].as_str().unwrap().parse().unwrap(),
        )
        .unwrap()
    } else if let Some(nanoseconds) = value.as_i64() {
        Time::from(nanoseconds)
    } else {
        Time::from_nanoseconds(value.as_f64().unwrap()).unwrap()
    }
}

fn expected(case: &Value) -> Result<i64, UnitError> {
    if let Some(cycles) = case["cycles"].as_str() {
        return cycles.parse().map_err(|_| UnitError::CycleOverflow);
    }
    Err(match case["error"].as_str().unwrap() {
        "fractional" => UnitError::FractionalCycles,
        "negative" => UnitError::NegativeCycles,
        "overflow" => UnitError::CycleOverflow,
        error => panic!("unknown Python error {error}"),
    })
}

#[test]
fn exact_cycles_match_python_oracle() {
    let table: Value = serde_json::from_str(ROUNDING).unwrap();
    for case in table["exact"].as_array().unwrap() {
        let clock = case["clock_ghz"].as_f64().unwrap();
        assert_eq!(
            time(&case["nanoseconds"]).to_cycles(clock),
            expected(case),
            "{}",
            case["name"]
        );
    }
}

#[test]
fn line_grid_rounding_matches_python_oracle() {
    let table: Value = serde_json::from_str(ROUNDING).unwrap();
    for case in table["rounded"].as_array().unwrap() {
        let clock = case["clock_ghz"].as_f64().unwrap();
        let grid = case["grid"].as_u64().unwrap();
        let direction = match case["direction"].as_str().unwrap() {
            "up" => RoundDirection::Up,
            "down" => RoundDirection::Down,
            "nearest" => RoundDirection::Nearest,
            direction => panic!("unknown direction {direction}"),
        };
        assert_eq!(
            time(&case["nanoseconds"]).round_cycles(clock, grid, direction),
            expected(case),
            "{}",
            case["name"]
        );
    }
}

#[test]
fn time_arithmetic_preserves_exact_nanoseconds() {
    assert_eq!(NS, Time::from(1));
    assert_eq!(US, Time::from(1_000));
    assert_eq!(MS, Time::from(1_000_000));
    assert_eq!(S, Time::from(1_000_000_000));
    assert_eq!(US.checked_scale(0.1), Ok(Time::from(100)));
    let third = NS.checked_div(3.0).unwrap();
    assert_eq!(third.exact_ns(), BigRational::new(1.into(), 3.into()));
    assert_eq!(third.as_nanoseconds(), 1.0 / 3.0);
    assert_ne!(Time::from_nanoseconds(1.0 / 3.0).unwrap(), third);
    let sum = third.checked_add(&third).unwrap().checked_add(&third);
    assert_eq!(sum, Ok(NS));
    assert_eq!(
        third.checked_sub(&NS).unwrap(),
        -(third.checked_scale(2.0).unwrap())
    );
    assert_eq!(
        Time::from_ratio(1.into(), (-2).into())
            .unwrap()
            .as_nanoseconds(),
        -0.5
    );
    assert_eq!(
        (-Time::from(i64::MIN)).exact_ns(),
        BigRational::from_integer((1_u64 << 63).into())
    );
    assert!(Time::from(0) < third && third < NS);
    let huge = Time::from_nanoseconds(1e300).unwrap();
    assert_eq!(huge.checked_scale(1e-300), Ok(NS));
    assert_eq!(huge.checked_scale(1e20), Err(UnitError::TimeOverflow));
}

#[test]
fn time_display_matches_python() {
    for (numerator, denominator, expected) in [
        ("0", "1", "0 ns"),
        ("15", "1", "15 ns"),
        ("1250", "1", "1.25 us"),
        ("-250125000", "1", "-250.125 ms"),
        ("2000000000", "1", "2 s"),
        ("1", "3", "0.3333333333333333 ns"),
        ("1", "6", "0.16666666666666666 ns"),
        ("1", "1000000000", "1e-09 ns"),
        ("1", "400000", "2.5e-06 ns"),
        ("1", "10000", "0.0001 ns"),
        ("9999999999999999", "1000000000", "9.999999999999999 ms"),
        ("1000000000000000000000000000000", "1", "1e+21 s"),
        (
            "1000000000000000000000000000001",
            "1",
            "1000000000000000000000.000000001 s",
        ),
    ] {
        let duration =
            Time::from_ratio(numerator.parse().unwrap(), denominator.parse().unwrap()).unwrap();
        assert_eq!(duration.to_string(), expected, "{numerator}/{denominator}");
    }
}

#[test]
fn invalid_times_and_grids_return_errors() {
    assert_eq!(Time::from_nanoseconds(f64::NAN), Err(UnitError::NonFinite));
    assert_eq!(
        Time::from_nanoseconds(f64::INFINITY),
        Err(UnitError::NonFinite)
    );
    assert_eq!(
        Time::from_ratio(1.into(), 0.into()),
        Err(UnitError::DivisionByZero)
    );
    assert_eq!(NS.checked_div(-0.0), Err(UnitError::DivisionByZero));
    assert_eq!(NS.to_cycles(0.0), Err(UnitError::InvalidClock));
    assert_eq!(NS.to_cycles(f64::NAN), Err(UnitError::InvalidClock));
    assert_eq!(
        NS.round_cycles(1.0, 0, RoundDirection::Up),
        Err(UnitError::InvalidGrid)
    );
}
