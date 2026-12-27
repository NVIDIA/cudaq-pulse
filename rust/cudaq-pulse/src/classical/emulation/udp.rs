// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    fmt,
    io::ErrorKind,
    net::{Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket},
    time::{Duration, Instant},
};

use super::{CallTrace, Channel, ChannelReply};
use crate::{
    Error,
    export::ManifestFunction,
    formatting::{PythonFloat, PythonString},
    wire::{HEADER_BYTES, Response, Schema},
};

const TIMING_TAG: u32 = 0x4355_5154;

/// Reach an already configured CUDA-Q Realtime service, one UDP packet per request.
#[doc = include_str!("../../python_links/classical/emulation/UdpChannel.md")]
pub struct UdpChannel {
    socket: UdpSocket,
    address: SocketAddr,
    timeout: Duration,
    slot: Vec<u8>,
}

impl UdpChannel {
    /// Connect a UDP socket with a maximum packet size and a read timeout.
    ///
    /// The socket only accepts replies from the selected server address.
    pub fn connect(
        address: SocketAddr,
        slot_bytes: usize,
        timeout: Duration,
    ) -> Result<Self, Error> {
        if !(HEADER_BYTES..=65_536).contains(&slot_bytes) || timeout.is_zero() {
            return Err(Error::InvalidWireInput(
                "UDP needs a packet-sized slot and a positive timeout",
            ));
        }
        let local = if address.is_ipv4() {
            SocketAddr::from((Ipv4Addr::UNSPECIFIED, 0))
        } else {
            SocketAddr::from((Ipv6Addr::UNSPECIFIED, 0))
        };
        let socket = UdpSocket::bind(local)
            .and_then(|socket| {
                socket.connect(address)?;
                socket.set_read_timeout(Some(timeout))?;
                socket.set_write_timeout(Some(timeout))?;
                Ok(socket)
            })
            .map_err(|error| {
                Error::ClassicalExecution(format!("UDP channel to {address}: {error}"))
            })?;
        Ok(Self {
            socket,
            address,
            timeout,
            slot: vec![0; slot_bytes],
        })
    }
}

impl fmt::Display for UdpChannel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let host = self.address.ip().to_string();
        write!(
            f,
            "UdpChannel(({}, {}), slot_bytes={}, timeout_s={})",
            PythonString(&host),
            self.address.port(),
            self.slot.len(),
            PythonFloat(self.timeout.as_secs_f64()),
        )
    }
}

impl Channel for UdpChannel {
    fn call(
        &mut self,
        function: &ManifestFunction,
        _schema: &Schema,
        request: &[u8],
        _history: &[CallTrace],
    ) -> Result<ChannelReply, Error> {
        let problem = |error| {
            Error::ClassicalExecution(format!(
                "UDP call {:?} to {}: {error}",
                function.name, self.address
            ))
        };
        let start = Instant::now();
        self.socket.send(request).map_err(problem)?;
        let count = self.socket.recv(&mut self.slot).map_err(|error| {
            if matches!(error.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) {
                Error::ClassicalCallTimeout {
                    function: function.name.clone(),
                    address: self.address,
                    timeout: self.timeout,
                }
            } else {
                problem(error)
            }
        })?;
        let round_trip_ns = start.elapsed().as_secs_f64() * 1e9;
        packet_reply(&self.slot[..count], round_trip_ns)
    }
}

fn packet_reply(data: &[u8], round_trip_ns: f64) -> Result<ChannelReply, Error> {
    let response = Response::decode(data)?;
    let end = HEADER_BYTES + response.payload.len();
    // The Python UDP service appends a timing record. Hardware services
    // can pad the answer to a whole wire slot and report no server time.
    let service_ns = match data.get(end..end + 12) {
        Some(timing) if timing[..4] == TIMING_TAG.to_le_bytes() => u64::from_le_bytes(
            timing[4..]
                .try_into()
                .expect("the timing record has fixed width"),
        ) as f64,
        _ => round_trip_ns,
    };
    Ok(ChannelReply {
        bytes: data[..end].to_vec(),
        service_ns,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_padded_slot_uses_only_the_answer_and_optional_service_time() {
        let response = Response {
            status: 0,
            request_id: 42,
            timestamp: 9,
            payload: &[1],
        };
        let expected = response.encode().unwrap();
        let mut answer = expected.clone();
        answer.resize(128, 0);
        let measured = packet_reply(&answer, 1000.0).unwrap();
        assert_eq!(measured.bytes, expected);
        assert_eq!(measured.service_ns, 1000.0);

        let start = expected.len();
        answer[start..start + 4].copy_from_slice(&TIMING_TAG.to_le_bytes());
        answer[start + 4..start + 12].copy_from_slice(&25u64.to_le_bytes());
        let timed = packet_reply(&answer, 1000.0).unwrap();
        assert_eq!(timed.bytes, expected);
        assert_eq!(timed.service_ns, 25.0);
    }
}
