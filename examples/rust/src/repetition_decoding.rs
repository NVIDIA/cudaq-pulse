// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The coupled repetition-code round shared by example 27 and its tutorial.

use std::{cell::Cell, collections::BTreeMap};

use cudaq_pulse::{
    BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalReply,
    ClassicalType, Cond, DriveLine, Error, Gate, Kernel, KernelBuilder, Measurement, NS, Scheduled,
    Target,
    classical::qec::{self, DecoderEndpoint},
    simulation::{
        CallRecord, ClassicalHandler, ClassicalHandlerWithHistory, CpuProgramOptions, SimOptions,
        SimulationResult, simulate,
    },
    system::{Coupling, QuantumSystem},
    wire::Value,
};
use serde::Deserialize;
use serde_json::json;

use crate::ExampleResult;

const CHAIN: [i64; 5] = [0, 3, 1, 4, 2];
pub const MODES: [i64; 5] = [0, 1, 2, 3, 4];

#[derive(Deserialize)]
pub struct Summary {
    pub syndrome: [i64; 2],
    pub probability: f64,
    pub decoder_used: f64,
    pub restored: f64,
}

pub fn exchange_couplings() -> Vec<Coupling> {
    CHAIN
        .windows(2)
        .map(|pair| Coupling {
            qudits: [pair[0], pair[1]],
            strength_hz: Some(4.0e6),
            calibrations: Vec::new(),
        })
        .collect()
}

// [docs:lookup]
pub fn lookup([s0, s1]: [u8; 2]) -> [u8; 3] {
    [s0 & (1 - s1), s0 & s1, s1 & (1 - s0)]
}

pub fn decode_payload(args: &[Value]) -> Result<Vec<Value>, Error> {
    let [Value::U8(bits)] = args else {
        return Err(Error::InvalidWireInput("expected a packed syndrome"));
    };
    let [s0, s1] = bits.as_slice() else {
        return Err(Error::InvalidWireInput("expected two syndrome bits"));
    };
    Ok(vec![Value::U8(lookup([*s0, *s1]).to_vec())])
}
// [/docs:lookup]

// [docs:declare]
pub fn decoder(nominal_ns: f64, maximum_ns: f64) -> ClassicalFunction {
    let mut decode = ClassicalFunction::new("lookup__2_3", maximum_ns);
    decode.link = 0; // gpu
    decode.nominal_ns = nominal_ns;
    decode.args = vec![ClassicalType::Bits(2)];
    decode.results = vec![ClassicalType::Bits(3)];
    decode
}
// [/docs:declare]

// [docs:chain]
pub fn repetition_chain() -> ExampleResult<QuantumSystem> {
    let qudits: Vec<_> = CHAIN
        .iter()
        .enumerate()
        .map(|(position, &index)| {
            json!({
                "index": index,
                "frequency_hz": 5.0e9 + position as f64 * 50e6,
                "t1_us": 60.0,
                "t2_star_us": 40.0,
                "anharmonicity_hz": -330e6,
                "calibrations": [{"gate": "x", "duration_ns": 40.0, "sigma_ns": 10.0}],
            })
        })
        .collect();
    let couplings: Vec<_> = CHAIN
        .windows(2)
        .map(|pair| json!({"qudits": pair, "strength_hz": 4.0e6}))
        .collect();
    Ok(QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "repetition_chain",
        "model": {"kind": "transmon"},
        "qudits": qudits,
        "couplings": couplings,
        "control_system": {"links": {"gpu": {"feedback_ns": 50}}},
    }))?)
}
// [/docs:chain]

// [docs:extract]
fn extract(
    builder: &mut KernelBuilder<'_>,
    drives: &mut [DriveLine; 3],
    ancillas: &[DriveLine; 2],
) -> BuildResult<()> {
    let cross = builder.gaussian_square(
        NS.checked_scale(190.0)?,
        0.12,
        NS.checked_scale(10.0)?,
        NS.checked_scale(150.0)?,
    )?;
    for step in 0..2 {
        for (check, ancilla) in ancillas.iter().enumerate() {
            builder.drive_with_tone(&mut drives[check + step], cross, ancilla.tone())?;
        }
        let [left, middle, right] = drives;
        builder.sync(&mut [left.into(), middle.into(), right.into()])?;
    }
    Ok(())
}
// [/docs:extract]

// [docs:deadline]
fn apply_corrections(
    builder: &mut KernelBuilder<'_>,
    drives: &mut [DriveLine; 3],
    syndrome: [Measurement; 2],
    reply: ClassicalReply,
) -> BuildResult<()> {
    let (
        Some(in_time),
        [
            ClassicalAnswer::Bit(a),
            ClassicalAnswer::Bit(b),
            ClassicalAnswer::Bit(c),
        ],
    ) = (reply.in_time, reply.answers.as_slice())
    else {
        return Err(BuildError::InvalidInput(
            "expected a timeout flag and three correction bits",
        ));
    };
    let [s0, s1] = syndrome.map(Cond::from);
    let table = [s0.clone() & !s1.clone(), s0.clone() & s1.clone(), s1 & !s0];
    let ready = Cond::from(in_time);
    for ((line, answer), fallback) in drives.iter_mut().zip([*a, *b, *c]).zip(table) {
        let flip = (ready.clone() & answer) | (!ready.clone() & fallback);
        let x = line.calibration(builder, Gate::X, [0, 1])?;
        builder.if_cond(&flip, |builder, correct| {
            if correct {
                builder.drive_calibrated(line, x)?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn recorded_round<'target>(
    target: &'target Target,
    error: Option<usize>,
    after_readouts: impl FnOnce(
        &mut KernelBuilder<'_>,
        &mut [DriveLine; 3],
        [Measurement; 2],
    ) -> BuildResult<()>,
) -> BuildResult<Kernel<'target>> {
    Kernel::new("qec_round", target, |builder| {
        let [d0, d1, d2, a0, a1] = [
            builder.qudit(0)?,
            builder.qudit(1)?,
            builder.qudit(2)?,
            builder.qudit(3)?,
            builder.qudit(4)?,
        ];
        let mut drives = [
            builder.drive_line(&d0)?,
            builder.drive_line(&d1)?,
            builder.drive_line(&d2)?,
        ];
        let ancillas = [builder.drive_line(&a0)?, builder.drive_line(&a1)?];
        let mut left = builder.readout_line(&a0)?;
        let mut right = builder.readout_line(&a1)?;
        if let Some(index) = error {
            let drive = drives
                .get_mut(index)
                .ok_or(BuildError::InvalidInput("a flip must name a data qubit"))?;
            let flip = drive.calibration(builder, Gate::X, [0, 1])?;
            builder.drive_calibrated(drive, flip)?;
        }
        extract(builder, &mut drives, &ancillas)?;
        builder.sync(&mut [
            (&mut drives[0]).into(),
            (&mut left).into(),
            (&mut right).into(),
        ])?;
        let pulse = builder.square(NS.checked_scale(400.0)?, 0.05)?;
        let syndrome = [
            builder.readout(&mut left, pulse)?,
            builder.readout(&mut right, pulse)?,
        ];
        after_readouts(builder, &mut drives, syndrome)
    })
}

pub fn round<'target>(
    target: &'target Target,
    decode: &ClassicalFunction,
    error: Option<usize>,
    deadline_ns: f64,
) -> BuildResult<Kernel<'target>> {
    recorded_round(target, error, |builder, drives, syndrome| {
        let mut request =
            builder.submit_classical(decode, &[ClassicalArgument::Measurements(&syndrome)])?;
        let reply = builder.wait_classical(&mut request, Some(deadline_ns))?;
        apply_corrections(builder, drives, syndrome, reply)
    })
}
// [/docs:deadline]

// [docs:simulate]
pub fn simulate_round(
    scheduled: &Scheduled,
    decode: &ClassicalFunction,
    couplings: &[Coupling],
    frequency_hz: &[f64],
    drive_scale: &[f64],
) -> ExampleResult<SimulationResult> {
    let handlers = [ClassicalHandler {
        function: &decode.name,
        handle: &decode_payload,
    }];
    simulate_chain(
        scheduled,
        couplings,
        frequency_hz,
        drive_scale,
        &handlers,
        &[],
    )
}

pub fn summarize(result: &SimulationResult) -> Summary {
    let mut shares = BTreeMap::<[i64; 2], f64>::new();
    let mut decoder_used = 0.0;
    for branch in &result.branches {
        let pair = [branch.levels[0], branch.levels[1]];
        *shares.entry(pair).or_default() += branch.probability;
        if branch.calls.last().is_some_and(|call| call.in_time) {
            decoder_used += branch.probability;
        }
    }
    let (syndrome, probability) = shares
        .into_iter()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .expect("the round must report a syndrome");
    let dim = result.density.dimension();
    let restored = (0..dim)
        .step_by(8) // the three lowest bits are the data qubits
        .map(|index| result.density.density()[index * dim + index].real)
        .sum();
    Summary {
        syndrome,
        probability,
        decoder_used,
        restored,
    }
}
// [/docs:simulate]

// [docs:server_requests]
pub fn server_round(target: &Target, endpoint: DecoderEndpoint) -> BuildResult<Kernel<'_>> {
    recorded_round(target, Some(1), |builder, drives, syndrome| {
        qec::reset_decoder(builder, endpoint)?;
        qec::enqueue_syndromes(builder, endpoint, &syndrome, 0)?;
        let mut request = qec::get_corrections(builder, endpoint, 3, true, 500.0)?;
        let reply = builder.wait_classical(&mut request, Some(1000.0))?;
        apply_corrections(builder, drives, syndrome, reply)
    })
}
// [/docs:server_requests]

pub fn read_syndrome_round(
    target: &Target,
    error: Option<usize>,
    wait_ns: f64,
) -> BuildResult<Kernel<'_>> {
    recorded_round(target, error, |builder, drives, _syndrome| {
        if wait_ns > 0.0 {
            let duration = NS.checked_scale(wait_ns)?;
            for drive in drives {
                builder.wait(drive, duration.clone())?;
            }
        }
        Ok(())
    })
}

pub fn qec_round(
    target: &Target,
    endpoint: DecoderEndpoint,
    error: Option<usize>,
    deadline_ns: f64,
    nominal_ns: f64,
    maximum_ns: f64,
) -> BuildResult<Kernel<'_>> {
    recorded_round(target, error, |builder, drives, syndrome| {
        qec::enqueue_syndromes(builder, endpoint, &syndrome, 0)?;
        let mut request =
            qec::get_corrections_with_latency(builder, endpoint, 3, false, nominal_ns, maximum_ns)?;
        let reply = builder.wait_classical(&mut request, Some(deadline_ns))?;
        apply_corrections(builder, drives, syndrome, reply)
    })
}

fn syndrome(arguments: &[Value]) -> Result<[u8; 2], Error> {
    let [
        Value::I64(id),
        Value::I64(tag),
        Value::I64(mapping),
        Value::I64(width),
        Value::U8(syndrome),
    ] = arguments
    else {
        return Err(Error::InvalidWireInput("unexpected decoder enqueue fields"));
    };
    let [s0, s1] = syndrome.as_slice() else {
        return Err(Error::InvalidWireInput("expected two syndrome bits"));
    };
    if id != &[0] || tag != &[0] || mapping != &[0] || width != &[2] {
        return Err(Error::InvalidWireInput(
            "unexpected decoder endpoint or syndrome layout",
        ));
    }
    Ok([*s0, *s1])
}

/// The in-process service used when no external QEC decoder is configured.
#[derive(Default)]
pub struct RepetitionDecoder(Cell<Option<[u8; 2]>>);

impl RepetitionDecoder {
    pub fn reset(&self, _arguments: &[Value]) -> Result<Vec<Value>, Error> {
        self.0.set(None);
        Ok(Vec::new())
    }

    pub fn enqueue(&self, arguments: &[Value]) -> Result<Vec<Value>, Error> {
        self.0.set(Some(syndrome(arguments)?));
        Ok(Vec::new())
    }

    pub fn corrections(&self, _arguments: &[Value]) -> Result<Vec<Value>, Error> {
        let bits = self.0.take().ok_or(Error::ClassicalNotReady)?;
        Ok(vec![Value::U8(lookup(bits).to_vec())])
    }
}

impl qec::Decoder for RepetitionDecoder {
    fn reset(&mut self, id: u64) -> Result<(), Error> {
        if id != 0 {
            return Err(Error::InvalidWireInput("expected repetition decoder 0"));
        }
        self.0.set(None);
        Ok(())
    }

    fn enqueue(&mut self, id: u64, syndrome: &[u8], tag: u64, mapping: u64) -> Result<(), Error> {
        let [s0, s1] = syndrome else {
            return Err(Error::InvalidWireInput("expected two syndrome bits"));
        };
        if id != 0 || tag != 0 || mapping != 0 || *s0 > 1 || *s1 > 1 {
            return Err(Error::InvalidWireInput(
                "unexpected repetition decoder request",
            ));
        }
        self.0.set(Some([*s0, *s1]));
        Ok(())
    }

    fn corrections(&mut self, id: u64, width: usize, reset: bool) -> Result<Vec<u8>, Error> {
        if id != 0 || width != 3 {
            return Err(Error::InvalidWireInput(
                "expected three bits from repetition decoder 0",
            ));
        }
        let syndrome = self.0.get().ok_or(Error::ClassicalNotReady)?;
        if reset {
            self.0.set(None);
        }
        Ok(lookup(syndrome).to_vec())
    }

    fn logical_measurements(
        &mut self,
        _id: u64,
        _first: u64,
        _width: usize,
        _reset: bool,
    ) -> Result<Vec<u8>, Error> {
        Err(Error::InvalidWireInput(
            "the repetition example only returns correction bits",
        ))
    }
}

pub fn corrections_from_branch(
    arguments: &[Value],
    history: &[CallRecord],
) -> Result<Vec<Value>, Error> {
    qec::answer_from_history(
        &mut RepetitionDecoder::default(),
        "get_corrections__0_3",
        arguments,
        history,
    )
}

pub fn simulate_chain(
    scheduled: &Scheduled,
    couplings: &[Coupling],
    frequency_hz: &[f64],
    drive_scale: &[f64],
    handlers: &[ClassicalHandler<'_>],
    handlers_with_history: &[ClassicalHandlerWithHistory<'_>],
) -> ExampleResult<SimulationResult> {
    Ok(simulate(
        scheduled,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &MODES,
                level_counts: &[2; 5],
                qudit_frequency_hz: frequency_hz,
                drive_scale_rad_per_ns: drive_scale,
                t1_ns: &[60_000.0; 5],
                t2_ns: &[40_000.0; 5],
                anharmonicity_hz: &[-330e6; 5],
                couplings,
                ..CpuProgramOptions::default()
            },
            handlers,
            handlers_with_history,
            dt_ns: Some(1.0),
            latency_branching: true,
            ..SimOptions::default()
        },
    )?)
}
