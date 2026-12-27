// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, fmt, ops::Deref};

#[cfg(feature = "macros")]
use super::KernelBuilder;
use super::{BuildError, BuildResult, Kernel, Measurement};
use crate::{
    Argument, CompileError, CompileOptions, Error, SimOptions, SimulationResult, compile, simulate,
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
    row: &'a [i64],
}

impl ShotRecord<'_> {
    pub(super) fn measurement(&self, measurement: Measurement) -> i64 {
        self.sources
            .readouts
            .get(&measurement.0.id)
            .and_then(|number| self.columns.get(number))
            .and_then(|&column| self.row.get(column))
            .copied()
            .unwrap_or(-1)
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

/// The saved simulation and one typed kernel return per sampled shot.
pub struct ReturnedSimulation<R> {
    /// Density, branches, and measurement records from the simulator.
    pub simulation: SimulationResult,
    /// Kernel values in the same order as the sampled records.
    pub returned: Vec<R>,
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
        name: &str,
        target: &'a Target,
        body: impl FnOnce(&mut KernelBuilder<'a>) -> BuildResult<R>,
    ) -> BuildResult<Self> {
        let mut returned = None;
        let kernel = Kernel::new(name, target, |builder| {
            let result = body(builder)?;
            let sources = ReturnSources::from_recording(builder)?;
            result.validate(&sources)?;
            returned = Some((result, sources));
            Ok(())
        })?;
        let (result, sources) = returned.expect("the kernel recorded its return value");
        Ok(Self {
            kernel,
            result,
            sources,
        })
    }

    /// Compile, bind, and simulate the kernel with a positive requested shot count.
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
        let returned = simulation
            .records
            .as_ref()
            .ok_or_else(shots_required)?
            .iter()
            .map(|row| {
                self.result.resolve(&ShotRecord {
                    sources: &self.sources,
                    columns: &columns,
                    row,
                })
            })
            .collect();
        Ok(ReturnedSimulation {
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
