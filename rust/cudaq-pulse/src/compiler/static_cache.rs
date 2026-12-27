// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::VecDeque, fmt, hash::Hash, num::NonZeroUsize};

use super::{CacheInfo, CompileError, CompileOptions, CompiledKernel, compile};
use crate::{BuildError, BuildResult, Kernel, Target};

/// Host inputs that specialize a Rust kernel at recording time.
///
/// Use a key that includes every host value that can change its recording.
/// Use float bits for floating-point inputs that must distinguish signed zero.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Static<T: Eq + Hash>(T);

impl<T: Eq + Hash> Static<T> {
    /// Mark a value as a static kernel cache key.
    pub const fn new(value: T) -> Self {
        Self(value)
    }

    /// Borrow the input used to record the kernel.
    pub const fn value(&self) -> &T {
        &self.0
    }
}

/// Failure when recording or compiling static kernel inputs.
#[derive(Debug)]
pub enum StaticCompileError {
    /// Recording the bare Rust kernel failed.
    Record(BuildError),
    /// Compiling the recorded kernel failed.
    Compile(CompileError),
}

impl fmt::Display for StaticCompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Record(error) => error.fmt(f),
            Self::Compile(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for StaticCompileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Record(error) => Some(error),
            Self::Compile(error) => Some(error),
        }
    }
}

/// Bounded cache of compilations of one bare kernel for one target and options.
pub struct StaticKernelCache<'a, T: Eq + Hash, F> {
    target: &'a Target,
    options: CompileOptions<'a>,
    capacity: NonZeroUsize,
    record: F,
    calls: VecDeque<(Static<T>, CompiledKernel)>,
    hits: usize,
    misses: usize,
    evictions: usize,
}

impl<'a, T, F> StaticKernelCache<'a, T, F>
where
    T: Eq + Hash,
    F: Fn(&'a Target, &T) -> BuildResult<Kernel<'a>>,
{
    /// Construct a cache whose oldest entry is evicted after a successful miss
    /// when it has reached its capacity. The recorder receives the cache's target.
    pub fn new(
        target: &'a Target,
        options: CompileOptions<'a>,
        capacity: NonZeroUsize,
        record: F,
    ) -> Self {
        Self {
            target,
            options,
            capacity,
            record,
            calls: VecDeque::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Return the number of cached programs and the cumulative activity of this cache.
    pub fn cache_info(&self) -> CacheInfo {
        CacheInfo {
            size: self.calls.len(),
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            capacity: self.capacity.get(),
        }
    }

    /// Drop cached compilations and preserve the cumulative counters.
    pub fn cache_clear(&mut self) {
        self.calls.clear();
    }

    /// Reuse a compiled kernel or record and compile the new host inputs.
    ///
    /// Runtime parameters in the compiled kernel are still bound by its caller.
    /// Failed recordings and compiles leave the existing cache entries available.
    pub fn compile(&mut self, inputs: Static<T>) -> Result<&CompiledKernel, StaticCompileError> {
        if let Some(index) = self.calls.iter().position(|(key, _)| key == &inputs) {
            self.hits += 1;
            if index != 0 {
                let retained = self.calls.remove(index).expect("a matching index exists");
                self.calls.push_front(retained);
            }
        } else {
            let kernel =
                (self.record)(self.target, inputs.value()).map_err(StaticCompileError::Record)?;
            if !std::ptr::eq(self.target, kernel.target) {
                return Err(StaticCompileError::Record(BuildError::InvalidInput(
                    "static kernel recording uses a different target",
                )));
            }
            let compiled = compile(&kernel, &self.options).map_err(StaticCompileError::Compile)?;
            self.misses += 1;
            if self.calls.len() == self.capacity.get() {
                self.calls.pop_back();
                self.evictions += 1;
            }
            self.calls.push_front((inputs, compiled));
        }
        Ok(&self.calls[0].1)
    }
}
