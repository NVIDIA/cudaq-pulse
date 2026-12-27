// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{DecoderEndpoint, Message};
use crate::{
    BuildError, BuildResult, ClassicalArgument, ClassicalCall, Expr, Measurement,
    builder::KernelBuilder,
};

/// Send a round of syndrome bits with the default syndrome mapping.
#[track_caller]
pub fn enqueue_syndromes(
    builder: &mut KernelBuilder<'_>,
    endpoint: DecoderEndpoint,
    syndromes: &[Measurement],
    tag: impl Into<Expr>,
) -> BuildResult<ClassicalCall> {
    enqueue(
        builder,
        endpoint,
        syndromes,
        tag.into(),
        0.into(),
        Message::Enqueue,
    )
}

/// Send a round using the decoder's specified syndrome mapping row.
#[track_caller]
pub fn enqueue_syndromes_mapped(
    builder: &mut KernelBuilder<'_>,
    endpoint: DecoderEndpoint,
    syndromes: &[Measurement],
    tag: impl Into<Expr>,
    mapping: impl Into<Expr>,
) -> BuildResult<ClassicalCall> {
    enqueue(
        builder,
        endpoint,
        syndromes,
        tag.into(),
        mapping.into(),
        Message::EnqueueMapped,
    )
}

#[track_caller]
fn enqueue(
    builder: &mut KernelBuilder<'_>,
    endpoint: DecoderEndpoint,
    syndromes: &[Measurement],
    tag: Expr,
    mapping: Expr,
    message: Message,
) -> BuildResult<ClassicalCall> {
    let width = i64::try_from(syndromes.len()).map_err(|_| BuildError::ValueOverflow)?;
    let function = message.function(endpoint, syndromes.len(), 0.0);
    use ClassicalArgument::{Measurements, Numbers};
    builder.submit_classical(
        &function,
        &[
            Numbers(&[endpoint.decoder_id.into()]),
            Numbers(&[tag]),
            Numbers(&[mapping]),
            Numbers(&[width.into()]),
            Measurements(syndromes),
        ],
    )
}

/// Ask the server for correction bits, optionally clearing the decoded shot.
#[track_caller]
pub fn get_corrections(
    builder: &mut KernelBuilder<'_>,
    endpoint: DecoderEndpoint,
    count: usize,
    reset: bool,
    maximum_ns: f64,
) -> BuildResult<ClassicalCall> {
    get_corrections_with_latency(builder, endpoint, count, reset, maximum_ns, maximum_ns)
}

/// Ask for corrections with distinct nominal and maximum service latencies.
#[track_caller]
pub fn get_corrections_with_latency(
    builder: &mut KernelBuilder<'_>,
    endpoint: DecoderEndpoint,
    count: usize,
    reset: bool,
    nominal_ns: f64,
    maximum_ns: f64,
) -> BuildResult<ClassicalCall> {
    let mut function = Message::Corrections.function(endpoint, count, maximum_ns);
    function.nominal_ns = nominal_ns;
    let count = i64::try_from(count).map_err(|_| BuildError::ValueOverflow)?;
    use ClassicalArgument::Numbers;
    builder.submit_classical(
        &function,
        &[
            Numbers(&[endpoint.decoder_id.into()]),
            Numbers(&[count.into()]),
            Numbers(&[i64::from(reset).into()]),
        ],
    )
}

/// Ask for a range of logical measurements, optionally clearing the decoded shot.
#[track_caller]
pub fn get_logical_measurements(
    builder: &mut KernelBuilder<'_>,
    endpoint: DecoderEndpoint,
    first: impl Into<Expr>,
    count: usize,
    reset: bool,
    maximum_ns: f64,
) -> BuildResult<ClassicalCall> {
    let function = Message::Logical.function(endpoint, count, maximum_ns);
    let count = i64::try_from(count).map_err(|_| BuildError::ValueOverflow)?;
    use ClassicalArgument::Numbers;
    builder.submit_classical(
        &function,
        &[
            Numbers(&[endpoint.decoder_id.into()]),
            Numbers(&[first.into()]),
            Numbers(&[count.into()]),
            Numbers(&[i64::from(reset).into()]),
        ],
    )
}

/// Tell the server to clear the decoder's state before the next shot.
#[track_caller]
pub fn reset_decoder(
    builder: &mut KernelBuilder<'_>,
    endpoint: DecoderEndpoint,
) -> BuildResult<ClassicalCall> {
    let function = Message::Reset.function(endpoint, 0, 0.0);
    builder.submit_classical(
        &function,
        &[ClassicalArgument::Numbers(&[endpoint.decoder_id.into()])],
    )
}
