// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    fmt,
    hash::{Hash, Hasher},
};

use super::{Frequency, QuantumSystem, Register, SystemError};
use crate::{
    Argument, BuildError, BuildResult, CompileError, CompileOptions, CompiledKernel, Kernel,
    Scheduled, Target, compile,
};

/// A fixed physical carrier together with the quantum system that defines it.
///
/// Equality compares the carrier and the immutable system definition.
#[doc = include_str!("../python_links/system/QuditHandle.md")]
#[derive(Clone, Copy)]
pub struct QuditHandle<'a> {
    system: &'a QuantumSystem,
    carrier: i64,
}

impl<'a> QuditHandle<'a> {
    /// The quantum system that defines this carrier.
    #[doc = include_str!("../python_links/system/QuditHandle/system.md")]
    pub const fn system(self) -> &'a QuantumSystem {
        self.system
    }

    /// The physical carrier ID.
    #[doc = include_str!("../python_links/system/QuditHandle/carrier.md")]
    pub const fn carrier(self) -> i64 {
        self.carrier
    }

    /// The position of this carrier in the system's logical layout.
    #[doc = include_str!("../python_links/system/QuditHandle/logical.md")]
    pub fn logical(self) -> usize {
        self.system
            .layout()
            .iter()
            .position(|&candidate| candidate == self.carrier)
            .expect("a qudit handle is created from its system's layout")
    }

    /// The kind of carrier named by this handle.
    #[doc = include_str!("../python_links/system/QuditHandle/carrier_kind.md")]
    pub const fn carrier_kind(self) -> &'static str {
        "qudit"
    }

    /// The 0–1 frequency used by the drive tone, in the system's frequency frame.
    #[doc = include_str!("../python_links/system/QuditHandle/dressed_frequency.md")]
    pub fn dressed_frequency(self) -> Frequency {
        let Some(hz) = self.system.carrier_frequency(self.carrier) else {
            return Frequency::OwnCarrier;
        };
        match self.system.qudits()[&self.carrier].frequency {
            Frequency::Absolute(_) => Frequency::Absolute(hz),
            Frequency::Offset(_) => Frequency::Offset(hz),
            Frequency::OwnCarrier => Frequency::OwnCarrier,
        }
    }

    fn same_system(self, other: Self) -> bool {
        std::ptr::eq(self.system, other.system)
            || (self
                .system
                .rabi_responses()
                .same_as(other.system.rabi_responses())
                && self.system.as_dict() == other.system.as_dict())
    }
}

impl fmt::Debug for QuditHandle<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuditHandle")
            .field("system", &self.system.name())
            .field("carrier", &self.carrier)
            .finish()
    }
}

impl PartialEq for QuditHandle<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.carrier == other.carrier && self.same_system(*other)
    }
}

impl Eq for QuditHandle<'_> {}

impl Hash for QuditHandle<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.system.name().hash(state);
        self.carrier.hash(state);
    }
}

impl QuantumSystem {
    /// Look up a logical qudit and retain its owning system for kernel recording.
    ///
    /// Negative indices count from the end of the layout.
    pub fn qudit_handle(&self, index: isize) -> Result<QuditHandle<'_>, crate::Error> {
        let carrier = self.qudit_at(index)?.index;
        Ok(QuditHandle {
            system: self,
            carrier,
        })
    }
}

/// A failure while compiling a kernel for a logical register.
#[derive(Debug)]
#[non_exhaustive]
pub enum RegisterCompileError {
    /// Target inference needs at least one qudit handle.
    NoQudits,
    /// A selected qudit comes from a different system.
    MixedSystems {
        /// The first system in the selection.
        expected: String,
        /// The system of a later selected qudit.
        found: String,
    },
    /// The register's quantum system could not supply a target.
    Target(SystemError),
    /// The bare kernel failed while recording operations.
    Record(BuildError),
    /// The recording used a target other than the one supplied to the callback.
    TargetMismatch,
    /// The kernel could not be compiled with this register's placement.
    Compile(CompileError),
}

impl fmt::Display for RegisterCompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoQudits => f.write_str("target inference needs at least one qudit handle"),
            Self::MixedSystems { expected, found } => {
                write!(
                    f,
                    "the selected qudits come from quantum systems {expected:?} and {found:?}"
                )
            }
            Self::Target(error) => {
                write!(f, "could not derive the register's compile target: {error}")
            }
            Self::Record(error) => {
                write!(f, "could not record the kernel for the register: {error}")
            }
            Self::TargetMismatch => {
                f.write_str("the kernel was recorded against a different target")
            }
            Self::Compile(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for RegisterCompileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Target(error) => Some(error),
            Self::Record(error) => Some(error),
            Self::NoQudits | Self::MixedSystems { .. } | Self::TargetMismatch => None,
            Self::Compile(error) => Some(error),
        }
    }
}

/// A compiled kernel with the physical placement selected by a logical register.
#[derive(Debug)]
pub struct RegisterKernel {
    compiled: CompiledKernel,
    carriers: Box<[i64]>,
}

impl RegisterKernel {
    /// Access diagnostics, numeric parameters, and explicit placement APIs.
    pub fn compiled(&self) -> &CompiledKernel {
        &self.compiled
    }

    /// Bind numeric arguments and schedule the kernel with the saved placement.
    pub fn lower(&self, arguments: &[Argument]) -> Result<Scheduled, CompileError> {
        self.compiled.lower_placed(arguments, &self.carriers)
    }
}

impl<'a> Register<'a> {
    /// Infer the quantum system from selected handles, in carrier binding order.
    ///
    /// Handles may be passed by the host or taken from its captured inputs.
    /// Include the handles the kernel uses as qudits. An empty selection
    /// requires an explicit target, and mixed systems are rejected.
    pub fn from_qudits(
        selected: impl IntoIterator<Item = QuditHandle<'a>>,
    ) -> Result<Self, RegisterCompileError> {
        let mut selected = selected.into_iter();
        let first = selected.next().ok_or(RegisterCompileError::NoQudits)?;
        let mut carriers = vec![first.carrier()];
        for qudit in selected {
            if !first.same_system(qudit) {
                return Err(RegisterCompileError::MixedSystems {
                    expected: first.system().name().into(),
                    found: qudit.system().name().into(),
                });
            }
            carriers.push(qudit.carrier());
        }
        Ok(Self {
            system: first.system(),
            carriers,
        })
    }

    /// Record and compile a bare kernel using this register's quantum system.
    ///
    /// The callback receives the inferred target. A kernel that allocates
    /// runtime qudit slots must allocate one per register entry. Its slots bind
    /// to physical carriers in register order when [RegisterKernel::lower]
    /// is called. A kernel with fixed carriers uses the inferred target and
    /// keeps the carriers it recorded.
    ///
    /// ```no_run
    /// # #[cfg(feature = "macros")]
    /// # fn run() -> Result<(), Box<dyn std::error::Error>> {
    /// use cudaq_pulse::{BuildResult, CompileOptions, kernel, system::QuantumSystem};
    ///
    /// #[kernel]
    /// fn first_pulse() -> BuildResult<()> {
    ///     let qubit = runtime_qudit(0)?;
    ///     let mut output = drive_line(&qubit)?;
    ///     drive(&mut output, square(40, 0.2)?)
    /// }
    ///
    /// let system = QuantumSystem::from_spec("transmon_surface17")?;
    /// let register = system.register(&[2]).unwrap();
    /// let compiled = register.compile(first_pulse, &CompileOptions::default())?;
    /// let scheduled = compiled.lower(&[])?;
    /// # let _ = scheduled;
    /// # Ok(())
    /// # }
    /// ```
    pub fn compile(
        &self,
        record: impl for<'target> FnOnce(&'target Target) -> BuildResult<Kernel<'target>>,
        options: &CompileOptions<'_>,
    ) -> Result<RegisterKernel, RegisterCompileError> {
        let target = self.system.target().map_err(RegisterCompileError::Target)?;
        let kernel = record(&target).map_err(RegisterCompileError::Record)?;
        if !std::ptr::eq(kernel.target, &target) {
            return Err(RegisterCompileError::TargetMismatch);
        }

        let slots = kernel.slot_count as usize;
        let carriers: &[i64] = if slots == 0 { &[] } else { self.carriers() };
        if slots != carriers.len() {
            return Err(RegisterCompileError::Compile(CompileError::CarrierCount {
                expected: slots,
                found: carriers.len(),
            }));
        }
        let compiled = compile(&kernel, options).map_err(RegisterCompileError::Compile)?;
        Ok(RegisterKernel {
            compiled,
            carriers: carriers.into(),
        })
    }
}
