// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    simulation::Complex64,
    system::{
        QuantumSystem, SystemError,
        tuning::{
            ChargeCoupledPair, CouplingControl, ExchangeControl, FluxTuning, Table,
            TransmonCircuit, TuningError, anchored_charge_coupling_hz,
        },
    },
};
use serde::Deserialize;
use serde_json::Value;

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
    system: SystemOracle,
    flux: FluxOracle,
    circuit: CircuitOracle,
    pair: PairOracle,
}

#[derive(Deserialize)]
struct SystemOracle {
    definition: Value,
    serialized: Value,
    tuning_hz: f64,
    flux_hz: f64,
    control_hz: [f64; 2],
    failures: Vec<InvalidSystemCase>,
}

#[derive(Deserialize)]
struct InvalidSystemCase {
    name: String,
    input: Value,
    problems: Vec<(String, String)>,
}

#[derive(Deserialize)]
struct ChargeCouplingOracle {
    definition: Value,
    serialized: Value,
    failures: Vec<ChargeCouplingFailure>,
}

#[derive(Deserialize)]
struct ChargeCouplingFailure {
    name: String,
    overrides: serde_json::Map<String, Value>,
    problems: Vec<(String, String)>,
}

#[test]
fn explicit_charge_coupling_matches_python() -> Result<(), Box<dyn std::error::Error>> {
    let corpus: ChargeCouplingOracle =
        serde_json::from_str(include_str!("../../../tests/parity/charge_coupling.json"))?;
    let charged = QuantumSystem::from_dict(&corpus.definition)?;
    let mut definition = corpus.definition.clone();
    definition["interactions"][0]["charge_coupling_hz"] = Value::Null;
    let bare = QuantumSystem::from_dict(&definition)?;
    let charge_hz = corpus.serialized[0]["charge_coupling_hz"].as_f64().unwrap();
    assert_eq!(charged.charge_coupling_hz(0, 2), Some(charge_hz));
    assert_eq!(charged.charge_coupling_hz(2, 0), Some(charge_hz));
    assert_eq!(charged.charge_coupling_hz(0, 1), None);
    assert_eq!(charged.measured_charge_coupling_hz(0, 2), None);
    assert_eq!(bare.charge_coupling_hz(0, 2), None);
    assert_eq!(
        charged.coupling(0, 2).unwrap().strength_hz,
        corpus.definition["couplings"][0]["strength_hz"].as_f64(),
    );
    assert!(bare.as_dict().get("interactions").is_none());
    assert_eq!(charged.as_dict()["interactions"], corpus.serialized);
    let updated = bare.with_charge_coupling_hz([2, 0], charge_hz)?;
    assert_eq!(updated.as_dict(), charged.as_dict());
    assert_eq!(
        QuantumSystem::from_dict(&updated.as_dict())?.as_dict(),
        updated.as_dict()
    );
    assert_eq!(
        updated.target()?.canonical_json(),
        bare.target()?.canonical_json(),
    );
    assert!(bare.with_charge_coupling_hz([2, 0], f64::NAN).is_err());

    for case in corpus.failures {
        let mut invalid = corpus.definition.clone();
        invalid.as_object_mut().unwrap().extend(case.overrides);
        let SystemError::Definition(problems) =
            QuantumSystem::from_dict(&invalid).err().expect(&case.name)
        else {
            panic!("{} must be a definition error", case.name);
        };
        let observed: Vec<_> = problems.into_iter().map(|p| (p.path, p.message)).collect();
        assert_eq!(observed, case.problems, "{}", case.name);
    }
    Ok(())
}

#[derive(Deserialize)]
struct FluxOracle {
    fields: FluxFields,
    display: String,
    points: Vec<[f64; 4]>,
}

#[derive(Deserialize)]
struct FluxFields {
    ec_hz: f64,
    ej_max_hz: f64,
    asymmetry: f64,
    idle_flux: f64,
}

#[derive(Deserialize)]
struct CircuitOracle {
    display: String,
    flux: f64,
    energies: Vec<f64>,
    charge: Vec<Vec<f64>>,
    ej_hz: f64,
    f01_hz: f64,
    f12_hz: f64,
    anharmonicity_hz: f64,
    curvature: f64,
    inverse: [f64; 2],
}

#[derive(Deserialize)]
struct PairOracle {
    display: String,
    flux: [f64; 2],
    frequency: [f64; 2],
    hamiltonian: Vec<Vec<f64>>,
    spectrum: Vec<(usize, usize, f64)>,
    exchange: f64,
    j_qq: f64,
    zz: f64,
    gap: f64,
    splitting: f64,
    avoided: [[f64; 2]; 2],
    fit: [f64; 3],
}

#[test]
fn avoided_crossing_and_charge_fit_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let oracle: Oracle =
        serde_json::from_str(include_str!("../../../tests/parity/tuning_curves.json"))?;
    let expected = oracle.pair;
    let a = TransmonCircuit::new(1.65e8, 2.6e10, 0.47, "D4")?;
    let b = TransmonCircuit::new(1.8e8, 2.8e10, 0.54, "X2")?;
    let pair = ChargeCoupledPair::new(a.clone(), b.clone(), 4.2e6, 3)?;
    for [frequency, value] in expected.avoided {
        let observed = pair.j2_hz(frequency, 0.02)?;
        assert!(
            (observed - value).abs() < 0.1,
            "{frequency}: {observed} vs {value}"
        );
    }
    let [frequency, measured, charge] = expected.fit;
    let fitted = anchored_charge_coupling_hz(a, b, measured, frequency, 3)?;
    assert!((fitted - charge).abs() < 0.1, "{fitted} vs {charge}");
    assert_eq!(
        pair.j2_hz(frequency, -0.2),
        Err(TuningError::InvalidFluxParameter("span"))
    );
    Ok(())
}

#[test]
fn charge_coupled_transmon_pair_matches_python() -> Result<(), Box<dyn std::error::Error>> {
    let oracle: Oracle =
        serde_json::from_str(include_str!("../../../tests/parity/tuning_curves.json"))?;
    let expected = oracle.pair;
    let a = TransmonCircuit::new(1.65e8, 2.6e10, 0.47, "D4")?;
    let b = TransmonCircuit::new(1.8e8, 2.8e10, 0.54, "X2")?;
    for level_count in 0..2 {
        assert_eq!(
            ChargeCoupledPair::new(a.clone(), b.clone(), 4.2e6, level_count),
            Err(TuningError::InvalidLevelCount(level_count))
        );
    }
    let pair = ChargeCoupledPair::new(a.clone(), b.clone(), 4.2e6, 3)?;
    assert_eq!(pair.a(), &a);
    assert_eq!(pair.b(), &b);
    assert_eq!(pair.g_c_hz(), 4.2e6);
    assert_eq!(pair.level_count(), 3);
    assert_eq!(pair.to_string(), expected.display);

    let [a_flux, b_flux] = expected.flux;
    let matrix = pair.hamiltonian(a_flux, b_flux)?;
    assert_eq!(matrix.len(), expected.hamiltonian.len());
    for (row, reference) in matrix.iter().zip(expected.hamiltonian) {
        assert_eq!(row.len(), reference.len());
        for (&value, reference) in row.iter().zip(reference) {
            assert!((value - reference).abs() < 0.01, "{value} vs {reference}");
        }
    }
    let spectrum = pair.dressed_spectrum(a_flux, b_flux)?;
    assert_eq!(spectrum.len(), expected.spectrum.len());
    for (i, j, energy) in expected.spectrum {
        assert!((spectrum[&(i, j)] - energy).abs() < 0.01);
    }
    let [a_freq, b_freq] = expected.frequency;
    assert!((pair.exchange_hz(a_freq, b_freq)? - expected.exchange).abs() < 0.01);
    assert!((pair.j_qq_hz(a_flux, b_flux)? - expected.j_qq).abs() < 0.01);
    assert!((pair.idle_zz_hz(a_flux, b_flux)? - expected.zz).abs() < 0.01);
    assert!((pair.gap_11_02_hz(a_flux, b_flux)? - expected.gap).abs() < 0.01);
    assert!((pair.splitting_11_02_hz(a_flux, b_flux)? - expected.splitting).abs() < 0.01);
    let truncated = ChargeCoupledPair::new(a, b, 4.2e6, 2)?;
    assert_eq!(
        truncated.gap_11_02_hz(a_flux, b_flux),
        Err(TuningError::InvalidLevelCount(2))
    );
    Ok(())
}

#[test]
fn transmon_charge_basis_matches_python() -> Result<(), Box<dyn std::error::Error>> {
    let oracle: Oracle =
        serde_json::from_str(include_str!("../../../tests/parity/tuning_curves.json"))?;
    let fields = oracle.flux.fields;
    let expected = oracle.circuit;
    let circuit = TransmonCircuit::new(fields.ec_hz, fields.ej_max_hz, fields.asymmetry, "D4")?;
    assert_eq!(circuit.ec_hz(), fields.ec_hz);
    assert_eq!(circuit.ej_max_hz(), fields.ej_max_hz);
    assert_eq!(circuit.asymmetry(), fields.asymmetry);
    assert_eq!(circuit.label(), "D4");
    assert_eq!(circuit.to_string(), expected.display);
    let flux = expected.flux;
    let (energies, charge) = circuit.eigensystem(flux, 5)?;
    assert_eq!(energies.len(), expected.energies.len());
    assert_eq!(charge.len(), expected.charge.len());
    for (observed, expected) in energies.into_iter().zip(expected.energies) {
        assert!((observed - expected).abs() < 0.01);
    }
    for (observed, expected) in charge.iter().zip(expected.charge) {
        assert_eq!(observed.len(), expected.len());
        for (observed, expected) in observed.iter().zip(expected) {
            assert!((observed - expected).abs() < 1e-9);
        }
    }
    assert_eq!(circuit.charge_matrix(flux, 5)?, charge);
    assert!((circuit.ej_hz(flux)? - expected.ej_hz).abs() < 0.01);
    assert!((circuit.f01_hz(flux)? - expected.f01_hz).abs() < 0.01);
    assert!((circuit.f12_hz(flux)? - expected.f12_hz).abs() < 0.01);
    assert!((circuit.anharmonicity_hz(flux)? - expected.anharmonicity_hz).abs() < 0.01);
    let curvature = circuit.flux_curvature_hz(flux, 1e-3)?;
    // Taking the second difference magnifies eigensolver rounding by 1/step².
    assert!(
        (curvature - expected.curvature).abs() < expected.curvature.abs() * 1e-8,
        "curvature {curvature} vs {}",
        expected.curvature
    );
    assert!((circuit.flux_for_f01(expected.f01_hz, 1e-9)? - expected.inverse[0]).abs() < 1e-9);
    assert!((circuit.flux_for_f12(expected.f12_hz, 1e-9)? - expected.inverse[1]).abs() < 1e-9);
    assert_eq!(
        circuit.eigensystem(flux, 0),
        Err(TuningError::InvalidLevelCount(0))
    );
    assert_eq!(
        circuit.flux_for_f01(5e9, 0.0),
        Err(TuningError::InvalidFluxParameter("tol"))
    );
    Ok(())
}

#[test]
fn circuit_flux_tuning_matches_python() -> Result<(), Box<dyn std::error::Error>> {
    let oracle: Oracle =
        serde_json::from_str(include_str!("../../../tests/parity/tuning_curves.json"))?;
    let expected = oracle.flux;
    let fields = expected.fields;
    let flux = FluxTuning::new(
        fields.ec_hz,
        fields.ej_max_hz,
        fields.asymmetry,
        fields.idle_flux,
        "fit",
    )?;
    assert_eq!(flux.ec_hz(), fields.ec_hz);
    assert_eq!(flux.ej_max_hz(), fields.ej_max_hz);
    assert_eq!(flux.asymmetry(), fields.asymmetry);
    assert_eq!(flux.idle_flux(), fields.idle_flux);
    assert_eq!(flux.source(), "fit");
    assert_eq!(flux.to_string(), expected.display);
    for [offset, frequency, anharmonicity, inverse] in expected.points {
        let (observed, delta) = flux.at(offset)?;
        assert!(
            (observed - frequency).abs() < 0.01,
            "{offset}: {observed} vs {frequency}"
        );
        assert!(
            (delta - anharmonicity).abs() < 0.01,
            "{offset}: {delta} vs {anharmonicity}"
        );
        assert_eq!(flux.frequency_at(offset)?, observed);
        assert_eq!(flux.anharmonicity_at(offset)?, delta);
        assert!((flux.amplitude_for(frequency)? - inverse).abs() < 1e-9);
    }
    assert!(matches!(
        flux.amplitude_for(1e3),
        Err(TuningError::FrequencyOutsideRange(_))
    ));
    assert_eq!(
        FluxTuning::new(0.0, 2e10, 0.5, 0.5, ""),
        Err(TuningError::InvalidFluxParameter("ec_hz"))
    );
    assert_eq!(
        FluxTuning::new(1e8, 2e10, 1.2, 0.5, ""),
        Err(TuningError::InvalidFluxParameter("asymmetry"))
    );
    Ok(())
}

#[test]
fn tuning_components_round_trip_python_system_files() -> Result<(), Box<dyn std::error::Error>> {
    let oracle: Oracle =
        serde_json::from_str(include_str!("../../../tests/parity/tuning_curves.json"))?;
    let expected = oracle.system;
    let system = QuantumSystem::from_dict(&expected.definition)?;
    let table = system.qudit_tuning(0).unwrap();
    assert_eq!(table.at(-0.25)?, expected.tuning_hz);
    assert!(system.qudit_tuning(2).is_none());
    assert!(system.qudit_flux_tuning(0).is_none());
    let flux = system.qudit_flux_tuning(2).unwrap();
    assert!((flux.frequency_at(-0.25)? - expected.flux_hz).abs() < 0.01);
    let exchange = system.coupling_control(2, 0).unwrap();
    assert!(matches!(exchange, CouplingControl::Exchange(_)));
    assert_eq!(exchange, system.coupling_control(0, 2).unwrap());
    assert_eq!(exchange.exchange_at(-0.25)?, expected.control_hz[0]);
    let control = system.coupling_control(2, 3).unwrap();
    assert!(matches!(control, CouplingControl::Table(_)));
    assert_eq!(control.exchange_at(-0.25)?, expected.control_hz[1]);
    assert!(system.coupling_control(0, 3).is_none());

    let saved = system.as_dict();
    assert_eq!(saved["tunings"], expected.serialized["tunings"]);
    assert_eq!(saved["controls"], expected.serialized["controls"]);
    let loaded = QuantumSystem::from_dict(&saved)?;
    assert_eq!(loaded.as_dict(), saved);
    assert_eq!(
        loaded.target()?.canonical_json(),
        system.target()?.canonical_json()
    );

    for InvalidSystemCase {
        name,
        input,
        problems,
    } in expected.failures
    {
        let SystemError::Definition(actual) = QuantumSystem::from_dict(&input).err().expect(&name)
        else {
            panic!("{name} must be a definition problem");
        };
        let observed: Vec<_> = actual.into_iter().map(|p| (p.path, p.message)).collect();
        assert_eq!(observed, problems, "{name}");
    }
    Ok(())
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
