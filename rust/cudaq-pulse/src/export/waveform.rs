// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, ffi::CString, fmt, ptr};

use cudaq_pulse_sys as sys;
use serde::Deserialize;

use super::Expression;
use crate::module::{Buffer, c_string, check_status};

/// A decoded format /2 waveform tree.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Waveform {
    /// Shape or composition operator in the controller format.
    pub shape: String,
    /// Optional waveform name.
    pub name: Option<String>,
    /// Named shape parameters, each with an optional expression value.
    pub params: Option<BTreeMap<String, Option<Expression>>>,
    /// Child waveforms in operand order.
    #[serde(default)]
    pub of: Vec<Self>,
    /// Literal samples for a custom sampled shape.
    #[serde(default)]
    pub samples: Vec<f64>,
    /// Extra positional expression values for the composition operator.
    #[serde(default)]
    pub values: Vec<Option<Expression>>,
    /// Optional waveform identifier.
    pub id: Option<String>,
    /// Optional identifier for the shape shared by waveforms.
    pub shape_id: Option<String>,
}

/// The sampled real and imaginary envelopes of a waveform.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct WaveformSamples {
    /// Real envelope samples in time order.
    pub re: Vec<f64>,
    /// Imaginary envelope samples in time order.
    pub im: Vec<f64>,
}

/// An equality key for a waveform's shape, independent of its overall amplitude.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeKey {
    shape: String,
    name: Option<String>,
    params: BTreeMap<String, f64>,
    values: Vec<f64>,
    samples: Vec<f64>,
    children: Vec<Self>,
}

/// Calculate a shape key when the waveform's shape is known before execution.
#[doc = include_str!("../python_links/export/shape_key.md")]
pub fn shape_key(node: Option<&Waveform>) -> Option<ShapeKey> {
    key(node?, false)
}

/// Whether the waveform has a shape known before execution.
#[doc = include_str!("../python_links/export/shape_known.md")]
pub fn shape_known(node: Option<&Waveform>) -> bool {
    shape_key(node).is_some()
}

fn literal(value: Option<&Expression>) -> Option<f64> {
    if let Expression::Scalar(value) = value? {
        Some(value.real())
    } else {
        None
    }
}

fn key(node: &Waveform, exact: bool) -> Option<ShapeKey> {
    let shape = node.shape.as_str();
    if !exact && matches!(shape, "scale" | "neg") {
        return key(node.of.first()?, false);
    }
    if shape == "derivative" && node.of.len() != 1 {
        return None;
    }
    let params = if let Some(params) = &node.params {
        params
            .iter()
            .filter(|(name, _)| exact || !is_amplitude(shape, name))
            .map(|(name, value)| Some((name.clone(), literal(value.as_ref())?)))
            .collect::<Option<_>>()?
    } else {
        BTreeMap::new()
    };
    let children = node
        .of
        .iter()
        .map(|child| key(child, exact || shape != "mul"))
        .collect::<Option<_>>()?;
    let values = node
        .values
        .iter()
        .map(|value| literal(value.as_ref()))
        .collect::<Option<_>>()?;
    let samples = if !exact && shape == "custom_samples" {
        let peak = node
            .samples
            .iter()
            .fold(0.0_f64, |peak, x| peak.max(x.abs()));
        let peak = if peak == 0.0 { 1.0 } else { peak };
        node.samples
            .iter()
            .map(|x| {
                // Python's round(x, 12) rounds the binary value to decimal places.
                format!("{:.12}", x / peak)
                    .parse()
                    .expect("formatted finite sample")
            })
            .collect()
    } else {
        node.samples.clone()
    };
    Some(ShapeKey {
        shape: node.shape.clone(),
        name: node.name.clone(),
        params,
        values,
        samples,
        children,
    })
}

fn is_amplitude(shape: &str, name: &str) -> bool {
    matches!(
        (shape, name),
        ("square", "amplitude" | "amplitude_imag")
            | (
                "gaussian" | "drag" | "cosine" | "tanh_ramp" | "gaussian_square",
                "amplitude"
            )
    )
}

/// Failure to prepare or sample an exported waveform.
#[derive(Debug)]
pub enum WaveformError {
    /// The native sampler or ABI check returned an error.
    Native(crate::Error),
    /// A required parameter or operand is only known at runtime.
    RuntimeValue,
}

impl fmt::Display for WaveformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native(error) => error.fmt(f),
            Self::RuntimeValue => f.write_str("the waveform has a value known only at runtime"),
        }
    }
}

impl std::error::Error for WaveformError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Native(error) => Some(error),
            Self::RuntimeValue => None,
        }
    }
}

impl From<crate::Error> for WaveformError {
    fn from(error: crate::Error) -> Self {
        Self::Native(error)
    }
}

struct NativeNode<'a> {
    shape: CString,
    name: Option<CString>,
    parameters: Vec<(CString, f64)>,
    values: Vec<f64>,
    samples: &'a [f64],
    children: Vec<i64>,
}

fn flatten<'a>(
    waveform: &'a Waveform,
    nodes: &mut Vec<NativeNode<'a>>,
) -> Result<i64, WaveformError> {
    let children = waveform
        .of
        .iter()
        .map(|child| flatten(child, nodes))
        .collect::<Result<_, _>>()?;
    let parameters = waveform
        .params
        .iter()
        .flatten()
        .map(|(name, value)| {
            let value = literal(value.as_ref()).ok_or(WaveformError::RuntimeValue)?;
            Ok::<_, WaveformError>((c_string(name, "waveform parameter")?, value))
        })
        .collect::<Result<_, _>>()?;
    let values = waveform
        .values
        .iter()
        .map(|value| literal(value.as_ref()).ok_or(WaveformError::RuntimeValue))
        .collect::<Result<_, _>>()?;
    let index = nodes.len() as i64;
    nodes.push(NativeNode {
        shape: c_string(&waveform.shape, "waveform shape")?,
        name: waveform
            .name
            .as_deref()
            .map(|name| c_string(name, "waveform name"))
            .transpose()?,
        parameters,
        values,
        samples: &waveform.samples,
        children,
    });
    Ok(index)
}

fn f64_span(values: &[f64]) -> sys::cqp_span_f64 {
    sys::cqp_span_f64 {
        data: values.as_ptr(),
        size: values.len(),
    }
}

/// Sample the specified duration at `rate_num` samples every `rate_den` cycles.
#[doc = include_str!("../python_links/export/sample_waveform.md")]
pub fn sample_waveform(
    waveform: &Waveform,
    duration_cycles: i64,
    rate_num: i64,
    rate_den: i64,
) -> Result<WaveformSamples, WaveformError> {
    crate::check_abi()?;
    let mut nodes = Vec::new();
    flatten(waveform, &mut nodes)?;
    let params: Vec<Vec<_>> = nodes
        .iter()
        .map(|node| {
            node.parameters
                .iter()
                .map(|(name, value)| sys::cqp_waveform_parameter {
                    name: name.as_ptr(),
                    value: *value,
                })
                .collect()
        })
        .collect();
    let views: Vec<_> = nodes
        .iter()
        .zip(&params)
        .map(|(node, params)| sys::cqp_waveform_input_node {
            shape: node.shape.as_ptr(),
            name: node.name.as_ref().map_or(ptr::null(), |name| name.as_ptr()),
            parameters: params.as_ptr(),
            parameter_count: params.len(),
            values: f64_span(&node.values),
            samples: f64_span(node.samples),
            children: sys::cqp_span_i64 {
                data: node.children.as_ptr(),
                size: node.children.len(),
            },
        })
        .collect();
    let mut out = Buffer(sys::cqp_buffer {
        data: ptr::null(),
        size: 0,
    });
    // SAFETY: The views, all borrowed arrays and C strings outlive the call.
    // `out` is a writable buffer descriptor freed by its guard.
    check_status(unsafe {
        sys::cqp_sample_waveform(
            views.as_ptr(),
            views.len(),
            duration_cycles,
            rate_num,
            rate_den,
            &mut out.0,
        )
    })?;
    let bytes = out.bytes()?;
    if bytes.len() % 16 != 0 {
        return Err(crate::Error::InvalidNativeOutput {
            operation: "sample_waveform",
            reason: "unequal quadrature sample counts",
        }
        .into());
    }
    let (re, im) = bytes.split_at(bytes.len() / 2);
    fn unpack(channel: &[u8]) -> Vec<f64> {
        channel
            .chunks_exact(8)
            .map(|sample| f64::from_ne_bytes(sample.try_into().expect("native double width")))
            .collect()
    }
    Ok(WaveformSamples {
        re: unpack(re),
        im: unpack(im),
    })
}
