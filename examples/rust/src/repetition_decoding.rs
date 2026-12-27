// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The coupled repetition-code round shared by example 27 and its tutorial.

use std::{cell::Cell, collections::BTreeMap};

use cudaq_pulse::{
    BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalReply,
    ClassicalType, Cond, DriveLine, Error, Gate, Kernel, Measurement, NS, Scheduled, Target,
    classical::qec::{self, DecoderEndpoint},
    kernel,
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
#[kernel(helper)]
fn extract(drives: &mut [DriveLine; 3], ancillas: &[DriveLine; 2]) -> BuildResult<()> {
    let cross = gaussian_square(
        NS.checked_scale(190.0)?,
        0.12,
        NS.checked_scale(10.0)?,
        NS.checked_scale(150.0)?,
    )?;
    for step in [0, 1] {
        for (check, ancilla) in ancillas.iter().enumerate() {
            drive_with_tone(&mut drives[check + step], cross, ancilla.tone())?;
        }
        let [left, middle, right] = drives;
        sync(left, middle, right)?;
    }
    Ok(())
}
// [/docs:extract]

// [docs:deadline]
#[kernel(helper)]
fn apply_corrections(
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
        let x = drive_calibration(line, Gate::X, [0, 1])?;
        if &flip {
            drive_calibrated(line, x)?;
        }
    }
    Ok(())
}

enum RoundTail<'a> {
    Lookup {
        decode: &'a ClassicalFunction,
        deadline_ns: f64,
    },
    Server(DecoderEndpoint),
    Timed {
        endpoint: DecoderEndpoint,
        deadline_ns: f64,
        nominal_ns: f64,
        maximum_ns: f64,
    },
    ReadSyndrome {
        wait_ns: f64,
    },
}

fn recorded_round<'target>(
    target: &'target Target,
    error: Option<usize>,
    tail: RoundTail<'_>,
) -> BuildResult<Kernel<'target>> {
    #[kernel]
    fn qec_round(error: Option<usize>, tail: RoundTail<'_>) -> BuildResult<()> {
        let [d0, d1, d2, a0, a1] = [qudit(0)?, qudit(1)?, qudit(2)?, qudit(3)?, qudit(4)?];
        let mut drives = [drive_line(&d0)?, drive_line(&d1)?, drive_line(&d2)?];
        let ancillas = [drive_line(&a0)?, drive_line(&a1)?];
        let mut left = readout_line(&a0)?;
        let mut right = readout_line(&a1)?;
        if let Some(index) = error {
            let drive = drives
                .get_mut(index)
                .ok_or(BuildError::InvalidInput("a flip must name a data qubit"))?;
            let flip = drive_calibration(drive, Gate::X, [0, 1])?;
            drive_calibrated(drive, flip)?;
        }
        inline(extract(&mut drives, &ancillas))?;
        sync(&mut drives[0], &mut left, &mut right)?;
        let pulse = square(NS.checked_scale(400.0)?, 0.05)?;
        let syndrome = [readout(&mut left, pulse)?, readout(&mut right, pulse)?];
        match tail {
            RoundTail::Lookup {
                decode,
                deadline_ns,
            } => {
                let mut request =
                    submit_classical(decode, &[ClassicalArgument::Measurements(&syndrome)])?;
                let reply = wait_classical(&mut request, Some(deadline_ns))?;
                inline(apply_corrections(&mut drives, syndrome, reply))
            }
            RoundTail::Server(endpoint) => {
                inline(server_corrections(endpoint, &mut drives, syndrome))
            }
            RoundTail::Timed {
                endpoint,
                deadline_ns,
                nominal_ns,
                maximum_ns,
            } => {
                // [docs:enqueue_syndrome]
                qec_enqueue_syndromes(endpoint, &syndrome, 0)?;
                // [/docs:enqueue_syndrome]
                // [docs:wait_for_corrections]
                let mut request =
                    qec_get_corrections_with_latency(endpoint, 3, false, nominal_ns, maximum_ns)?;
                let reply = wait_classical(&mut request, Some(deadline_ns))?;
                inline(apply_corrections(&mut drives, syndrome, reply))
                // [/docs:wait_for_corrections]
            }
            RoundTail::ReadSyndrome { wait_ns } => {
                if wait_ns > 0.0 {
                    let duration = NS.checked_scale(wait_ns)?;
                    for drive in &mut drives {
                        wait(drive, duration.clone())?;
                    }
                }
                Ok(())
            }
        }
    }
    qec_round(target, error, tail)
}

pub fn round<'target>(
    target: &'target Target,
    decode: &ClassicalFunction,
    error: Option<usize>,
    deadline_ns: f64,
) -> BuildResult<Kernel<'target>> {
    recorded_round(
        target,
        error,
        RoundTail::Lookup {
            decode,
            deadline_ns,
        },
    )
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
#[kernel(helper)]
fn server_corrections(
    endpoint: DecoderEndpoint,
    drives: &mut [DriveLine; 3],
    syndrome: [Measurement; 2],
) -> BuildResult<()> {
    qec_reset_decoder(endpoint)?;
    qec_enqueue_syndromes(endpoint, &syndrome, 0)?;
    let mut request = qec_get_corrections(endpoint, 3, true, 500.0)?;
    let reply = wait_classical(&mut request, Some(1000.0))?;
    inline(apply_corrections(drives, syndrome, reply))
}

pub fn server_round(target: &Target, endpoint: DecoderEndpoint) -> BuildResult<Kernel<'_>> {
    recorded_round(target, Some(1), RoundTail::Server(endpoint))
}
// [/docs:server_requests]

pub fn read_syndrome_round(
    target: &Target,
    error: Option<usize>,
    wait_ns: f64,
) -> BuildResult<Kernel<'_>> {
    recorded_round(target, error, RoundTail::ReadSyndrome { wait_ns })
}

pub fn qec_round(
    target: &Target,
    endpoint: DecoderEndpoint,
    error: Option<usize>,
    deadline_ns: f64,
    nominal_ns: f64,
    maximum_ns: f64,
) -> BuildResult<Kernel<'_>> {
    recorded_round(
        target,
        error,
        RoundTail::Timed {
            endpoint,
            deadline_ns,
            nominal_ns,
            maximum_ns,
        },
    )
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
