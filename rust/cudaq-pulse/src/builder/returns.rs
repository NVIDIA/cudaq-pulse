// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    fmt,
    ops::Deref,
};

#[cfg(feature = "macros")]
use super::KernelBuilder;
use super::{BuildError, BuildResult, Kernel, Measurement};
use crate::{
    Argument, CompileError, CompileOptions, Error, SimOptions, SimulationResult, compile, simulate,
    simulation::{Complex64, ExpectationStatistics, ExpectationWeight},
};
#[cfg(feature = "macros")]
use crate::{Target, packed_schema as packed};

/// A value a kernel can materialize from a shot's measured levels.
pub trait KernelReturn {
    /// The ordinary Rust value returned for one shot.
    type Shot;

    #[doc(hidden)]
    fn validate(&self, sources: &ReturnSources) -> BuildResult<()>;

    #[doc(hidden)]
    fn resolve(&self, shot: &ShotRecord<'_>) -> Self::Shot;
}

#[doc(hidden)]
pub struct ReturnSources {
    owner: u64,
    readouts: BTreeMap<i64, i64>,
    expectations: usize,
}

impl ReturnSources {
    #[cfg(feature = "macros")]
    fn from_recording(builder: &KernelBuilder<'_>) -> BuildResult<Self> {
        let mut readouts = BTreeMap::new();
        let mut number = 0_i64;
        // The packed reader numbers readouts and acquisitions in record order.
        // A definition call reserves its readouts at the call site.
        for &(position, _) in &builder.sources {
            let header = builder.words[position];
            let length = (header >> packed::PAYLOAD_LEN_SHIFT) & packed::PAYLOAD_LEN_MASK;
            let payload = position + 1 + usize::from(length == packed::EXTENDED_PAYLOAD as i64);
            let readout = match header & packed::OPCODE_MASK {
                packed::OP_READOUT => builder.words[payload + 5],
                packed::OP_ACQUIRE => builder.words[payload],
                packed::OP_CALL_DEFINITION => {
                    number = number
                        .checked_add(builder.words[payload + 4])
                        .ok_or(BuildError::ValueOverflow)?;
                    continue;
                }
                _ => continue,
            };
            readouts.insert(readout, number);
            number = number.checked_add(1).ok_or(BuildError::ValueOverflow)?;
        }
        Ok(Self {
            owner: builder.owner,
            readouts,
            expectations: builder.expectation_count,
        })
    }

    pub(super) fn measurement(&self, measurement: Measurement) -> BuildResult<()> {
        let value = measurement.0;
        if value.owner != self.owner {
            return Err(BuildError::WrongBuilder);
        }
        if value.scope != 0 || !self.readouts.contains_key(&value.id) {
            return Err(BuildError::InvalidInput(
                "a kernel can return only measurements made at its top level",
            ));
        }
        Ok(())
    }
}

#[doc(hidden)]
pub struct ShotRecord<'a> {
    sources: &'a ReturnSources,
    columns: &'a BTreeMap<i64, usize>,
    simulation: &'a SimulationResult,
    expectations: &'a RefCell<BTreeMap<i64, Option<ExpectationStatistics>>>,
    row: Option<&'a [i64]>,
    missing: Cell<Option<MissingReturn>>,
}

#[derive(Clone, Copy)]
enum MissingReturn {
    Measurement(i64),
    Expectation(i64),
    Shots,
}

impl ShotRecord<'_> {
    pub(super) fn measurement(&self, measurement: Measurement) -> i64 {
        let Some(&number) = self.sources.readouts.get(&measurement.0.id) else {
            return -1;
        };
        let Some(row) = self.row else {
            self.record_missing(MissingReturn::Shots);
            return -1;
        };
        self.columns
            .get(&number)
            .and_then(|&column| row.get(column))
            .copied()
            .unwrap_or_else(|| {
                self.record_missing(MissingReturn::Measurement(number));
                -1
            })
    }

    pub(super) fn measurement_truth(&self, measurement: Measurement) -> bool {
        let level = self.measurement(measurement);
        // The ensemble can retain a column even when this shot skipped it.
        if level < 0
            && let Some(&number) = self.sources.readouts.get(&measurement.0.id)
        {
            self.record_missing(MissingReturn::Measurement(number));
        }
        level > 0
    }

    fn record_missing(&self, missing: MissingReturn) {
        if self.missing.get().is_none() {
            self.missing.set(Some(missing));
        }
    }

    fn checked<R: KernelReturn>(&self, result: &R) -> Result<R::Shot, KernelRunError> {
        let value = result.resolve(self);
        let error = match self.missing.get() {
            Some(MissingReturn::Measurement(number)) => Error::MissingReturnMeasurement(number),
            Some(MissingReturn::Expectation(number)) => Error::MissingReturnExpectation(number),
            Some(MissingReturn::Shots) => Error::InvalidSimulationInput(
                "the kernel returned a measurement alongside an expectation; simulate with shots_count"
                    .into(),
            ),
            None => return Ok(value),
        };
        Err(KernelRunError::Simulation(error))
    }
}

/// A recorded expectation that can be returned with its ensemble statistics.
#[derive(Clone, Copy, Debug)]
pub struct Expectation {
    owner: u64,
    number: i64,
}

impl Expectation {
    pub(super) fn new(owner: u64, number: i64) -> Self {
        Self { owner, number }
    }
}

impl KernelReturn for Expectation {
    type Shot = ExpectationStatistics;

    fn validate(&self, sources: &ReturnSources) -> BuildResult<()> {
        if sources.owner != self.owner {
            return Err(BuildError::WrongBuilder);
        }
        if usize::try_from(self.number).is_ok_and(|number| number < sources.expectations) {
            return Ok(());
        }
        Err(BuildError::InvalidInput(
            "the kernel did not record this expectation",
        ))
    }

    fn resolve(&self, shot: &ShotRecord<'_>) -> Self::Shot {
        let statistics = *shot
            .expectations
            .borrow_mut()
            .entry(self.number)
            .or_insert_with(|| shot.simulation.expectation_statistics(self.number));
        statistics.unwrap_or_else(|| {
            shot.record_missing(MissingReturn::Expectation(self.number));
            ExpectationStatistics {
                value: Complex64::default(),
                error: 0.0,
                weight: ExpectationWeight::Probability(0.0),
            }
        })
    }
}

impl KernelReturn for Measurement {
    type Shot = i64;

    fn validate(&self, sources: &ReturnSources) -> BuildResult<()> {
        sources.measurement(*self)
    }

    fn resolve(&self, shot: &ShotRecord<'_>) -> i64 {
        shot.measurement(*self)
    }
}

macro_rules! constant_returns {
    ($($value:ty),+ $(,)?) => {$ (
        impl KernelReturn for $value {
            type Shot = Self;

            fn validate(&self, _: &ReturnSources) -> BuildResult<()> { Ok(()) }

            fn resolve(&self, _: &ShotRecord<'_>) -> Self::Shot { *self }
        }
    )+ };
}

constant_returns!(
    (),
    bool,
    char,
    &str,
    i8,
    i16,
    i32,
    i64,
    i128,
    isize,
    u8,
    u16,
    u32,
    u64,
    u128,
    usize,
    f32,
    f64
);

impl KernelReturn for String {
    type Shot = String;

    fn validate(&self, _: &ReturnSources) -> BuildResult<()> {
        Ok(())
    }

    fn resolve(&self, _: &ShotRecord<'_>) -> String {
        self.clone()
    }
}

impl<R: KernelReturn> KernelReturn for Vec<R> {
    type Shot = Vec<R::Shot>;

    fn validate(&self, sources: &ReturnSources) -> BuildResult<()> {
        self.iter().try_for_each(|value| value.validate(sources))
    }

    fn resolve(&self, shot: &ShotRecord<'_>) -> Self::Shot {
        self.iter().map(|value| value.resolve(shot)).collect()
    }
}

impl<R: KernelReturn, const N: usize> KernelReturn for [R; N] {
    type Shot = [R::Shot; N];

    fn validate(&self, sources: &ReturnSources) -> BuildResult<()> {
        self.iter().try_for_each(|value| value.validate(sources))
    }

    fn resolve(&self, shot: &ShotRecord<'_>) -> Self::Shot {
        self.each_ref().map(|value| value.resolve(shot))
    }
}

impl<K: Clone + Ord, R: KernelReturn> KernelReturn for BTreeMap<K, R> {
    type Shot = BTreeMap<K, R::Shot>;

    fn validate(&self, sources: &ReturnSources) -> BuildResult<()> {
        self.values().try_for_each(|value| value.validate(sources))
    }

    fn resolve(&self, shot: &ShotRecord<'_>) -> Self::Shot {
        self.iter()
            .map(|(key, value)| (key.clone(), value.resolve(shot)))
            .collect()
    }
}

macro_rules! tuple_return {
    ($($value:ident $index:tt),+) => {
        impl<$($value: KernelReturn),+> KernelReturn for ($($value,)+) {
            type Shot = ($($value::Shot,)+);

            fn validate(&self, sources: &ReturnSources) -> BuildResult<()> {
                $(self.$index.validate(sources)?;)+
                Ok(())
            }

            fn resolve(&self, shot: &ShotRecord<'_>) -> Self::Shot {
                ($(self.$index.resolve(shot),)+)
            }
        }
    };
}

tuple_return!(A 0);
tuple_return!(A 0, B 1);
tuple_return!(A 0, B 1, C 2);
tuple_return!(A 0, B 1, C 2, D 3);
tuple_return!(A 0, B 1, C 2, D 3, E 4);
tuple_return!(A 0, B 1, C 2, D 3, E 4, F 5);

/// A recorded kernel with a Rust value to resolve for each shot.
pub struct ReturningKernel<'a, R> {
    kernel: Kernel<'a>,
    result: R,
    sources: ReturnSources,
}

impl<'a, R> Deref for ReturningKernel<'a, R> {
    type Target = Kernel<'a>;

    fn deref(&self) -> &Self::Target {
        &self.kernel
    }
}

impl<R> fmt::Display for ReturningKernel<'_, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.kernel.fmt(f)
    }
}

/// The saved simulation and one typed kernel return per sampled shot.
pub struct ReturnedSimulation<R = ()> {
    /// Density, branches, and measurement records from the simulator.
    pub simulation: SimulationResult,
    /// Kernel values in the same order as the sampled records.
    #[doc = include_str!("../python_links/ReturnedSimulation/returned.md")]
    pub returned: Vec<R>,
}

/// The saved ensemble simulation and the kernel's decoded return value.
pub struct EnsembleReturn<R> {
    /// Density and exact branch probabilities from the simulator.
    pub simulation: SimulationResult,
    /// Returned constants and expectations in the kernel's Rust return type.
    pub returned: R,
}

/// Failure while compiling or simulating a kernel with returned values.
#[derive(Debug)]
#[non_exhaustive]
pub enum KernelRunError {
    /// Kernel compilation or argument binding failed.
    Compile(CompileError),
    /// The simulator could not produce the requested shot records.
    Simulation(Error),
}

impl fmt::Display for KernelRunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compile(error) => error.fmt(f),
            Self::Simulation(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for KernelRunError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Compile(error) => Some(error),
            Self::Simulation(error) => Some(error),
        }
    }
}

impl Kernel<'_> {
    /// Compile, bind, and simulate a single shot of a kernel with no return value.
    pub fn run_shot(
        &self,
        options: &CompileOptions,
        values: &[Argument],
        carriers: &[i64],
        simulation: &SimOptions<'_>,
    ) -> Result<(), KernelRunError> {
        execute(
            self,
            options,
            values,
            carriers,
            &SimOptions {
                shots_count: Some(1),
                ..*simulation
            },
        )?;
        Ok(())
    }
}

impl<'a, R: KernelReturn> ReturningKernel<'a, R> {
    #[cfg(feature = "macros")]
    pub(crate) fn record(
        name: &'static str,
        arguments: &'static str,
        target: &'a Target,
        body: impl FnOnce(&mut KernelBuilder<'a>) -> BuildResult<R>,
    ) -> BuildResult<Self> {
        let mut returned = None;
        let mut kernel = Kernel::new(name, target, |builder| {
            let result = body(builder)?;
            let sources = ReturnSources::from_recording(builder)?;
            result.validate(&sources)?;
            returned = Some((result, sources));
            Ok(())
        })?;
        kernel.signature.arguments = arguments;
        let (result, sources) = returned.expect("the kernel recorded its return value");
        Ok(Self {
            kernel,
            result,
            sources,
        })
    }

    /// Compile, bind, and simulate the kernel with a positive requested shot count.
    ///
    /// The simulation window must reach measurements used in the returned value.
    pub fn simulate_returned(
        &self,
        options: &CompileOptions,
        values: &[Argument],
        carriers: &[i64],
        simulation: &SimOptions<'_>,
    ) -> Result<ReturnedSimulation<R::Shot>, KernelRunError> {
        if simulation.shots_count.unwrap_or_default() == 0 {
            return Err(shots_required());
        }
        let simulation = execute(&self.kernel, options, values, carriers, simulation)?;
        let columns = simulation
            .measurements
            .iter()
            .enumerate()
            .filter(|(_, measurement)| measurement.iteration.is_empty())
            .map(|(column, measurement)| (measurement.readout, column))
            .collect();
        let expectations = RefCell::new(BTreeMap::new());
        let returned = simulation
            .records
            .as_ref()
            .ok_or_else(shots_required)?
            .iter()
            .map(|row| {
                let shot = ShotRecord {
                    sources: &self.sources,
                    columns: &columns,
                    simulation: &simulation,
                    expectations: &expectations,
                    row: Some(row),
                    missing: Cell::new(None),
                };
                shot.checked(&self.result)
            })
            .collect::<Result<_, _>>()?;
        Ok(ReturnedSimulation {
            simulation,
            returned,
        })
    }

    /// Compile and simulate without sampling, resolving expectations and constants.
    ///
    /// A return containing a measurement or a value selected by one needs
    /// [`Self::simulate_returned`] with a positive shot count instead.
    pub fn evaluate_returned(
        &self,
        options: &CompileOptions,
        values: &[Argument],
        carriers: &[i64],
        simulation: &SimOptions<'_>,
    ) -> Result<EnsembleReturn<R::Shot>, KernelRunError> {
        let simulation = execute(
            &self.kernel,
            options,
            values,
            carriers,
            &SimOptions {
                shots_count: None,
                ..*simulation
            },
        )?;
        let shot = ShotRecord {
            sources: &self.sources,
            columns: &BTreeMap::new(),
            simulation: &simulation,
            expectations: &RefCell::new(BTreeMap::new()),
            row: None,
            missing: Cell::new(None),
        };
        let returned = shot.checked(&self.result)?;
        Ok(EnsembleReturn {
            simulation,
            returned,
        })
    }

    /// Compile, bind, and return the value of a single simulated shot.
    pub fn run_shot(
        &self,
        options: &CompileOptions,
        values: &[Argument],
        carriers: &[i64],
        simulation: &SimOptions<'_>,
    ) -> Result<R::Shot, KernelRunError> {
        let simulation = SimOptions {
            shots_count: Some(1),
            ..*simulation
        };
        self.simulate_returned(options, values, carriers, &simulation)?
            .returned
            .pop()
            .ok_or_else(shots_required)
    }
}

fn execute(
    kernel: &Kernel<'_>,
    options: &CompileOptions,
    values: &[Argument],
    carriers: &[i64],
    simulation: &SimOptions<'_>,
) -> Result<SimulationResult, KernelRunError> {
    let schedule = compile(kernel, options)
        .and_then(|kernel| kernel.lower_placed(values, carriers))
        .map_err(KernelRunError::Compile)?;
    simulate(&schedule, simulation).map_err(KernelRunError::Simulation)
}

fn shots_required() -> KernelRunError {
    KernelRunError::Simulation(Error::InvalidSimulationInput(
        "returning kernels need at least one simulated shot".into(),
    ))
}

#[cfg(all(test, feature = "macros"))]
mod tests {
    use crate::{self as pulse, Cond};

    use super::*;

    #[test]
    fn a_kernel_can_return_measurement_parity_as_a_boolean() -> BuildResult<()> {
        use pulse::{
            Measurement,
            simulation::{Complex64, CpuProgramOptions},
        };

        #[pulse::kernel]
        fn parity() -> BuildResult<([Measurement; 2], Cond, Cond)> {
            let mut first = readout_line(&qudit(0)?)?;
            let mut second = readout_line(&qudit(1)?)?;
            let first = readout(&mut first, square(40, 0.05)?)?;
            let second = readout(&mut second, square(40, 0.05)?)?;
            let differ = Cond::from(first) ^ second;
            Ok(([first, second], differ.clone(), !differ))
        }

        let target = Target::from_json(include_str!(
            "../../../../tests/parity/targets/transmon_surface17.json"
        ))
        .unwrap();
        let kernel = parity(&target)?;
        let compiler = pulse::CompileOptions::default();
        let program = CpuProgramOptions {
            modes: &[0, 1],
            level_counts: &[3, 3],
            qudit_frequency_hz: &target.qudit_frequencies_hz()[..2],
            ..Default::default()
        };
        for (basis, levels, differ) in [(3, [0, 1], true), (7, [1, 2], false)] {
            let mut initial = [Complex64::default(); 9];
            initial[basis].real = 1.0;
            let simulation = pulse::SimOptions {
                initial_state_vector: Some(&initial),
                program,
                shots_count: Some(3),
                seed: Some(7),
                ..Default::default()
            };
            let result = kernel
                .simulate_returned(&compiler, &[], &[], &simulation)
                .unwrap();
            assert_eq!(result.returned, [(levels, differ, !differ); 3]);

            let shot = ShotRecord {
                sources: &kernel.sources,
                columns: &BTreeMap::from([(0, 0), (1, 1)]),
                simulation: &result.simulation,
                expectations: &RefCell::new(BTreeMap::new()),
                row: Some(&[-1, 1]),
                missing: Cell::new(None),
            };
            assert_eq!(shot.checked(&kernel.result.0).unwrap(), [-1, 1]);
            assert!(matches!(
                shot.checked(&kernel.result.1),
                Err(KernelRunError::Simulation(Error::MissingReturnMeasurement(
                    0
                )))
            ));
        }
        Ok(())
    }
}
