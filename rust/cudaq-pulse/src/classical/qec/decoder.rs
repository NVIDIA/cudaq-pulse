// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, simulation::CallRecord, wire::Value};

use super::{Message, message_version};

/// A host implementation of the CUDA-Q QEC decoder operations.
pub trait Decoder {
    /// Clear a decoder before a new shot or before replaying a simulation path.
    fn reset(&mut self, id: u64) -> Result<(), Error>;

    /// Submit one syndrome. Mapping zero selects the decoder's default row.
    fn enqueue(&mut self, id: u64, syndrome: &[u8], tag: u64, mapping: u64) -> Result<(), Error>;

    /// Read exactly `width` correction bits, optionally consuming the shot.
    fn corrections(&mut self, id: u64, width: usize, reset: bool) -> Result<Vec<u8>, Error>;

    /// Read a range of logical measurements, optionally consuming the shot.
    fn logical_measurements(
        &mut self,
        id: u64,
        first: u64,
        width: usize,
        reset: bool,
    ) -> Result<Vec<u8>, Error>;
}

enum Read {
    Corrections,
    Logical(u64),
}

impl Read {
    fn pull(
        self,
        decoder: &mut (impl Decoder + ?Sized),
        id: u64,
        width: usize,
        reset: bool,
    ) -> Result<Vec<u8>, Error> {
        let bits = match self {
            Self::Corrections => decoder.corrections(id, width, reset),
            Self::Logical(first) => decoder.logical_measurements(id, first, width, reset),
        }?;
        if bits.len() != width || bits.iter().any(|&bit| bit > 1) {
            return Err(Error::InvalidWireInput(
                "decoder returned the wrong number or value of bits",
            ));
        }
        Ok(bits)
    }
}

enum Request<'a> {
    Reset,
    Enqueue {
        syndrome: &'a [u8],
        tag: u64,
        mapping: u64,
    },
    Read {
        read: Read,
        reset: bool,
    },
}

fn unsigned(value: &Value) -> Option<u64> {
    match value {
        Value::I64(values) => match values.as_slice() {
            [value] => u64::try_from(*value).ok(),
            _ => None,
        },
        _ => None,
    }
}

fn reset_flag(value: &Value) -> Option<bool> {
    match value {
        Value::U8(values) => match values.as_slice() {
            [0] => Some(false),
            [1] => Some(true),
            _ => None,
        },
        _ => None,
    }
}

fn request(message: Message, id: u64, width: usize, args: &[Value]) -> Option<Request<'_>> {
    let (address, args) = args.split_first()?;
    if unsigned(address)? != id {
        return None;
    }
    let matches_width = |value| unsigned(value) == Some(width as u64);
    match (message, args) {
        (Message::Reset, []) => Some(Request::Reset),
        (Message::Enqueue | Message::EnqueueMapped, [tag, mapping, size, Value::U8(bits)])
            if matches_width(size) && bits.len() == width && bits.iter().all(|&bit| bit <= 1) =>
        {
            let mapping = unsigned(mapping)?;
            if matches!(message, Message::Enqueue) && mapping != 0 {
                return None;
            }
            Some(Request::Enqueue {
                syndrome: bits,
                tag: unsigned(tag)?,
                mapping,
            })
        }
        (Message::Corrections, [size, reset]) if matches_width(size) => Some(Request::Read {
            read: Read::Corrections,
            reset: reset_flag(reset)?,
        }),
        (Message::Logical, [first, size, reset]) if matches_width(size) => Some(Request::Read {
            read: Read::Logical(unsigned(first)?),
            reset: reset_flag(reset)?,
        }),
        _ => None,
    }
}

/// Answer a versioned QEC callback using calls from its own simulation branch.
///
/// Enqueues and resets are retained in the history. Before a read, the
/// decoder is reset and this branch's earlier calls are replayed in order.
/// The result does not depend on the order in which simulation visits branches.
pub fn answer_from_history(
    decoder: &mut (impl Decoder + ?Sized),
    function: &str,
    arguments: &[Value],
    history: &[CallRecord],
) -> Result<Vec<Value>, Error> {
    let invalid = || Error::InvalidWireInput("arguments do not match the decoder message version");
    let (message, id, width) = message_version(function).ok_or_else(invalid)?;
    let Request::Read { read, reset } =
        request(message, id, width, arguments).ok_or_else(invalid)?
    else {
        return Ok(Vec::new());
    };
    decoder.reset(id)?;
    let mut pending = false;
    for call in history {
        let Some((message, previous_id, previous_width)) = message_version(&call.function) else {
            continue;
        };
        if previous_id != id {
            continue;
        }
        match request(message, id, previous_width, &call.arguments).ok_or_else(invalid)? {
            Request::Reset => {
                decoder.reset(id)?;
                pending = false;
            }
            Request::Enqueue {
                syndrome,
                tag,
                mapping,
            } => {
                decoder.enqueue(id, syndrome, tag, mapping)?;
                pending = true;
            }
            Request::Read { read, reset: true } if pending => {
                read.pull(decoder, id, previous_width, true)?;
                pending = false;
            }
            Request::Read { .. } => {}
        }
    }
    if !pending {
        return Err(Error::ClassicalNotReady);
    }
    Ok(vec![Value::U8(read.pull(decoder, id, width, reset)?)])
}
