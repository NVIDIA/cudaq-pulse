// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-time messages understood by the CUDA-Q QEC decoding server.
//!
//! A `#[kernel]` can send syndrome bits with `qec_enqueue_syndromes` or
//! `qec_enqueue_syndromes_mapped`, ask for corrections with `qec_get_corrections`
//! or `qec_get_corrections_with_latency`, and read or reset the decoder with
//! `qec_get_logical_measurements` or `qec_reset_decoder`. Each operation takes a
//! [`DecoderEndpoint`] that identifies the controller link and decoder.

use crate::{BuildError, BuildResult, ClassicalArgument, ClassicalFunction, ClassicalType};

mod decoder;
#[cfg(any(test, feature = "macros"))]
pub(crate) mod recording;

pub use decoder::{Decoder, answer_from_history};

/// A controller link and the decoder ID on its server.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecoderEndpoint {
    decoder_id: i64,
    link: u32,
}

impl DecoderEndpoint {
    /// Address a nonnegative decoder ID on the given control-system link.
    pub fn new(decoder_id: i64, link: u32) -> BuildResult<Self> {
        if decoder_id < 0 {
            return Err(BuildError::InvalidInput("decoder ID must be nonnegative"));
        }
        Ok(Self { decoder_id, link })
    }
}

#[derive(Clone, Copy)]
enum Message {
    Enqueue,
    EnqueueMapped,
    Corrections,
    Logical,
    Reset,
}

impl Message {
    fn name(self) -> &'static str {
        match self {
            Self::Enqueue => "enqueue_syndromes",
            Self::EnqueueMapped => "enqueue_syndromes_mapped",
            Self::Corrections => "get_corrections",
            Self::Logical => "get_logical_measurements",
            Self::Reset => "reset_decoder",
        }
    }

    fn key(self) -> u32 {
        match self {
            Self::Enqueue | Self::EnqueueMapped => 0x7ed8be82,
            Self::Corrections => 0x882d5ba1,
            Self::Logical => 0x3056a149,
            Self::Reset => 0x977a59cf,
        }
    }

    fn schema(self, width: usize) -> (Vec<ClassicalType>, Vec<ClassicalType>) {
        use ClassicalType::{Bits, I64, U8};
        match self {
            Self::Enqueue | Self::EnqueueMapped => (vec![I64, I64, I64, I64, Bits(width)], vec![]),
            Self::Corrections => (vec![I64, I64, U8], vec![Bits(width)]),
            Self::Logical => (vec![I64, I64, I64, U8], vec![Bits(width)]),
            Self::Reset => (vec![I64], vec![]),
        }
    }

    fn version(self, id: i64, width: usize) -> String {
        let name = self.name();
        if matches!(self, Self::Reset) {
            format!("{name}__{id}")
        } else {
            format!("{name}__{id}_{width}")
        }
    }

    #[cfg(any(test, feature = "macros"))]
    fn function(
        self,
        endpoint: DecoderEndpoint,
        width: usize,
        maximum_ns: f64,
    ) -> ClassicalFunction {
        let mut function =
            ClassicalFunction::new(self.version(endpoint.decoder_id, width), maximum_ns);
        function.link = endpoint.link;
        function.fixed_dispatch_key = Some(self.key());
        (function.args, function.results) = self.schema(width);
        function
    }
}

pub(crate) fn is_decoder_dispatch_key(key: u32) -> bool {
    [
        Message::Enqueue,
        Message::Corrections,
        Message::Logical,
        Message::Reset,
    ]
    .iter()
    .any(|message| message.key() == key)
}

fn message_version(function: &str) -> Option<(Message, u64, usize)> {
    let (name, version) = function.split_once("__")?;
    let message = match name {
        "enqueue_syndromes" => Message::Enqueue,
        "enqueue_syndromes_mapped" => Message::EnqueueMapped,
        "get_corrections" => Message::Corrections,
        "get_logical_measurements" => Message::Logical,
        "reset_decoder" => Message::Reset,
        _ => return None,
    };
    let (id, width) = if matches!(message, Message::Reset) {
        (version.parse::<u64>().ok()?, 0)
    } else {
        let (id, width) = version.split_once('_')?;
        let width = width.parse::<usize>().ok()?;
        if width == 0 || width > i64::MAX as usize {
            return None;
        }
        (id.parse::<u64>().ok()?, width)
    };
    let wire_id = i64::try_from(id).ok()?;
    (function == message.version(wire_id, width)).then_some((message, id, width))
}

fn version(function: &ClassicalFunction) -> Option<(Message, i64, i64)> {
    let (message, id, width) = message_version(&function.name)?;
    let (args, results) = message.schema(width);
    (function.fixed_dispatch_key == Some(message.key())
        && function.args == args
        && function.results == results)
        .then_some((message, id as i64, width as i64))
}

pub(crate) fn is_decoder_function(function: &ClassicalFunction) -> bool {
    version(function).is_some()
}

pub(crate) fn verify_arguments(
    function: &ClassicalFunction,
    args: &[ClassicalArgument<'_>],
) -> BuildResult<()> {
    let Some((message, id, width)) = version(function) else {
        return Ok(());
    };
    let equals = |index: usize, expected| match args.get(index) {
        Some(ClassicalArgument::Numbers([value])) => value.literal_integer() == Some(expected),
        _ => false,
    };
    let matches_width = match message {
        Message::Enqueue => equals(2, 0) && equals(3, width),
        Message::EnqueueMapped => equals(3, width),
        Message::Corrections => equals(1, width),
        Message::Logical => equals(2, width),
        Message::Reset => true,
    };
    if !equals(0, id) || !matches_width {
        return Err(BuildError::InvalidInput(
            "decoder ID or width differs from its message version",
        ));
    }
    Ok(())
}
