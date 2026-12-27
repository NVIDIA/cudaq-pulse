// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    simulation::Complex64,
    system::tuning::{ExchangeControl, Table, TuningError},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Oracle {
    amplitudes: Vec<f64>,
    samples: Vec<f64>,
    source: String,
    unit: String,
    display: [String; 2],
    without_source: [String; 2],
    real: Vec<[f64; 3]>,
    phased: Vec<[f64; 4]>,
}

#[test]
fn tuning_curves_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let oracle: Oracle =
        serde_json::from_str(include_str!("../../../tests/parity/tuning_curves.json"))?;
    let table = Table::new(
        oracle.amplitudes.clone(),
        oracle.samples.clone(),
        &oracle.source,
    )?;
    let exchange = ExchangeControl::new(
        &oracle.unit,
        oracle.amplitudes.clone(),
        oracle.samples.clone(),
        &oracle.source,
    )?;
    assert_eq!(table.amplitudes(), oracle.amplitudes);
    assert_eq!(table.values(), oracle.samples);
    assert_eq!(table.source(), oracle.source);
    assert_eq!(exchange.unit(), oracle.unit);
    assert_eq!(exchange.amplitudes(), oracle.amplitudes);
    assert_eq!(exchange.exchange_hz(), oracle.samples);
    assert_eq!(exchange.source(), oracle.source);
    assert_eq!([table.to_string(), exchange.to_string()], oracle.display);
    let table_bare = Table::new(oracle.amplitudes.clone(), oracle.samples.clone(), "")?;
    let exchange_bare = ExchangeControl::new(&oracle.unit, oracle.amplitudes, oracle.samples, "")?;
    assert_eq!(
        [table_bare.to_string(), exchange_bare.to_string()],
        oracle.without_source
    );

    for [amplitude, value, strength] in oracle.real {
        assert_eq!(table.at(amplitude)?, value, "{amplitude}");
        let point = exchange.at(amplitude)?;
        assert!(point.frequencies_hz.is_empty());
        assert!(point.anharmonicities_hz.is_empty());
        assert_eq!(point.exchange_hz, strength, "{amplitude}");
        assert_eq!(point.exchanges_hz.len(), 1);
        assert_eq!(point.exchanges_hz[&([0, 1], [1, 0])], strength);
    }
    for [re, im, expected_re, expected_im] in oracle.phased {
        let amplitude = Complex64::new(re, im);
        let actual = table.at_complex(amplitude)?;
        assert!((actual.real - expected_re).abs() < 1e-8);
        assert!((actual.imaginary - expected_im).abs() < 1e-8);
        let point = exchange.at_complex(amplitude)?;
        assert_eq!(point.exchange_hz, actual);
        assert_eq!(point.exchanges_hz[&([0, 1], [1, 0])], actual);
    }
    assert!(table.at(f64::NAN)?.is_nan());
    for outside in [-1.5, 1.5, f64::INFINITY] {
        assert!(matches!(
            table.at(outside),
            Err(TuningError::OutsideTable { .. })
        ));
    }
    assert!(matches!(
        exchange.at_complex(Complex64::new(1.0, 1.0)),
        Err(TuningError::OutsideTable { .. })
    ));
    Ok(())
}

#[test]
fn invalid_tuning_data_are_refused() {
    use TuningError::{
        InvalidAmplitudes, MissingIdlePoint, MissingUnit, NonfiniteValues, SizeMismatch,
    };

    assert_eq!(
        Table::new(vec![0.0], vec![1.0], ""),
        Err(SizeMismatch {
            amplitudes: 1,
            values: 1
        })
    );
    assert_eq!(
        Table::new(vec![0.0, 0.0], vec![1.0, 2.0], ""),
        Err(InvalidAmplitudes)
    );
    assert_eq!(
        Table::new(vec![0.0, f64::INFINITY], vec![1.0, 2.0], ""),
        Err(InvalidAmplitudes)
    );
    assert_eq!(
        Table::new(vec![1.0, 2.0], vec![1.0, 2.0], ""),
        Err(MissingIdlePoint)
    );
    assert_eq!(
        Table::new(vec![0.0, 1.0], vec![1.0, f64::NAN], ""),
        Err(NonfiniteValues)
    );
    assert_eq!(
        ExchangeControl::new("", vec![0.0, 1.0], vec![1.0, 2.0], ""),
        Err(MissingUnit)
    );
}
