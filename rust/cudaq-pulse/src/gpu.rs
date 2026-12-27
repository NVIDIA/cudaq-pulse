// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A device-backed cuDensityMat runtime and GPU propagation for Pulse modules.

use std::{
    ffi::CString,
    fmt, mem,
    os::unix::ffi::OsStrExt,
    path::Path,
    ptr::{self, NonNull},
};

use cudaq_pulse_sys as sys;

use crate::{
    Error, check_abi,
    module::{Buffer, check_status},
    simulation::{Complex64, CpuProgramOptions, DensityResult, with_program_options},
};

/// Why a usable GPU runtime could not be obtained.
#[derive(Debug)]
#[non_exhaustive]
#[doc = include_str!("python_links/gpu/GpuRuntimeError.md")]
pub enum GpuRuntimeError {
    #[doc = include_str!("python_links/gpu/GpuRuntimeError/SupportNotBuilt.md")]
    SupportNotBuilt(Error),
    /// The runtime or one of its dependencies could not be loaded, or the cuDensityMat ABI differed.
    #[doc = include_str!("python_links/gpu/GpuRuntimeError/Load.md")]
    Load(Error),
    /// The runtime reported no usable NVIDIA device.
    #[doc = include_str!("python_links/gpu/GpuRuntimeError/DeviceUnavailable.md")]
    DeviceUnavailable(Error),
    /// Another error returned by the native GPU runtime interface.
    Native(Error),
}

impl fmt::Display for GpuRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SupportNotBuilt(error)
            | Self::Load(error)
            | Self::DeviceUnavailable(error)
            | Self::Native(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for GpuRuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::SupportNotBuilt(error)
            | Self::Load(error)
            | Self::DeviceUnavailable(error)
            | Self::Native(error) => Some(error),
        }
    }
}

/// Optional runtime and its dynamically loaded dependencies.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuRuntimeOptions<'a> {
    /// Override the runtime selected by the build and environment.
    pub library: Option<&'a Path>,
    /// Libraries to load before the CUDA-Q Pulse runtime, in dependency order.
    pub dependencies: &'a [&'a Path],
    /// Expected cuDensityMat ABI version, encoded as major × 10000 + minor × 100.
    pub expected_cudensitymat_abi: Option<i64>,
}

/// An owned runtime that reported at least one usable device.
#[derive(Debug)]
#[doc = include_str!("python_links/gpu/GpuRuntime.md")]
pub struct GpuRuntime {
    raw: NonNull<sys::cqp_gpu_runtime_s>,
    device_count: i32,
    cudensitymat_version: i64,
}

// SAFETY: The native runtime handle owns immutable library references. Each
// call uses its own JIT module and the cuDensityMat runtime's thread-local state.
unsafe impl Send for GpuRuntime {}
// SAFETY: Shared use does not change the handle's library references.
unsafe impl Sync for GpuRuntime {}

fn path_string(path: &Path) -> Result<CString, GpuRuntimeError> {
    CString::new(path.as_os_str().as_bytes()).map_err(|error| {
        GpuRuntimeError::Load(Error::InteriorNul {
            argument: "GPU library path",
            position: error.nul_position(),
        })
    })
}

impl GpuRuntime {
    /// Load the built runtime or the one identified by CUDM_RUNTIME_LIB.
    pub fn load() -> Result<Self, GpuRuntimeError> {
        Self::load_with(&GpuRuntimeOptions::default())
    }

    /// Load the configured runtime and check its ABI and device availability.
    pub fn load_with(options: &GpuRuntimeOptions<'_>) -> Result<Self, GpuRuntimeError> {
        check_abi().map_err(GpuRuntimeError::Native)?;
        let library = options.library.map(path_string).transpose()?;
        let dependencies = options
            .dependencies
            .iter()
            .map(|path| path_string(path))
            .collect::<Result<Vec<_>, _>>()?;
        let names: Vec<_> = dependencies.iter().map(|path| path.as_ptr()).collect();
        let options = sys::cqp_gpu_runtime_options {
            size: mem::size_of::<sys::cqp_gpu_runtime_options>(),
            version: sys::CQP_GPU_RUNTIME_OPTIONS_VERSION,
            library: library.as_ref().map_or(ptr::null(), |path| path.as_ptr()),
            dependencies: names.as_ptr(),
            dependency_count: names.len(),
            expected_cudensitymat_abi: options.expected_cudensitymat_abi.unwrap_or(0),
        };
        let mut info = sys::cqp_gpu_runtime_info {
            size: mem::size_of::<sys::cqp_gpu_runtime_info>(),
            problem: sys::CQP_GPU_RUNTIME_OK,
            device_count: 0,
            cudensitymat_version: 0,
        };
        let mut handle = ptr::null_mut();
        // SAFETY: The options, dependency list and strings remain live, and
        // both outputs point to writable storage for the requested ABI.
        let status = unsafe { sys::cqp_gpu_runtime_load(&options, &mut handle, &mut info) };
        check_status(status).map_err(|error| match info.problem {
            sys::CQP_GPU_SUPPORT_NOT_BUILT => GpuRuntimeError::SupportNotBuilt(error),
            sys::CQP_GPU_RUNTIME_LOAD_FAILED => GpuRuntimeError::Load(error),
            sys::CQP_GPU_DEVICE_UNAVAILABLE => GpuRuntimeError::DeviceUnavailable(error),
            _ => GpuRuntimeError::Native(error),
        })?;
        let raw = NonNull::new(handle).ok_or({
            GpuRuntimeError::Native(Error::InvalidNativeOutput {
                operation: "load GPU runtime",
                reason: "missing runtime handle",
            })
        })?;
        let runtime = Self {
            raw,
            device_count: info.device_count,
            cudensitymat_version: info.cudensitymat_version,
        };
        if runtime.device_count <= 0 || runtime.cudensitymat_version <= 0 {
            return Err(GpuRuntimeError::Native(Error::InvalidNativeOutput {
                operation: "load GPU runtime",
                reason: "invalid version or device count",
            }));
        }
        Ok(runtime)
    }

    /// Number of NVIDIA devices detected when the runtime was loaded.
    pub fn device_count(&self) -> i32 {
        self.device_count
    }

    /// Encoded version of the loaded cuDensityMat library.
    pub fn cudensitymat_version(&self) -> i64 {
        self.cudensitymat_version
    }

    /// The caller keeps the borrowed module alive while the JIT copies it.
    pub(crate) unsafe fn propagate_raw(
        &self,
        module: sys::cqp_module,
        options: &CpuProgramOptions<'_>,
    ) -> Result<DensityResult, Error> {
        let mut dimension = 0;
        let mut result = Buffer(sys::cqp_buffer {
            data: ptr::null(),
            size: 0,
        });
        let status = with_program_options(options, false, |inputs| {
            // SAFETY: The marshaller keeps nested inputs live, both handles
            // are borrowed, and the result slots are writable.
            unsafe {
                sys::cqp_module_simulate_gpu(
                    self.raw.as_ptr(),
                    module,
                    inputs,
                    &mut result.0,
                    &mut dimension,
                )
            }
        });
        check_status(status)?;
        let bytes = result.bytes()?;
        if dimension == 0
            || dimension
                .checked_mul(dimension)
                .and_then(|cells| cells.checked_mul(16))
                != Some(bytes.len())
        {
            return Err(Error::InvalidNativeOutput {
                operation: "GPU propagation",
                reason: "invalid density dimensions",
            });
        }
        let density = bytes
            .chunks_exact(16)
            .map(|value| {
                Complex64::new(
                    f64::from_ne_bytes(value[..8].try_into().unwrap()),
                    f64::from_ne_bytes(value[8..].try_into().unwrap()),
                )
            })
            .collect();
        Ok(DensityResult { dimension, density })
    }
}

impl Drop for GpuRuntime {
    fn drop(&mut self) {
        // SAFETY: This object exclusively owns the handle.
        unsafe { sys::cqp_gpu_runtime_free(self.raw.as_ptr()) }
    }
}
