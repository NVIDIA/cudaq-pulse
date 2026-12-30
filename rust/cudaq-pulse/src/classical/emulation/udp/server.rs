// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    io::{self, ErrorKind},
    net::{SocketAddr, UdpSocket},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use super::{SLOT_BYTES, TIMING_BYTES, TIMING_TAG};
use crate::{
    Error,
    classical::{
        base_name,
        emulation::{NOT_READY, pack},
        qec::wire_routing_words,
    },
    export::ManifestFunction,
    wire::{Part, Request, Response, Schema, Value, request_correlation},
};

const BAD_REQUEST: i32 = 2;
const INTERNAL_ERROR: i32 = 3;
const POLL_INTERVAL: Duration = Duration::from_millis(50);

type Callback = dyn Fn(&[Value]) -> Result<Vec<Value>, Error> + Send;

/// A named classical callback owned by a UDP server.
pub struct UdpHandler {
    name: String,
    handle: Box<Callback>,
}

impl UdpHandler {
    /// Bind a callback to a compiled name or to the base name of a function's versions.
    pub fn new(
        name: impl Into<String>,
        handle: impl Fn(&[Value]) -> Result<Vec<Value>, Error> + Send + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            handle: Box::new(handle),
        }
    }
}

/// The address and worker of a classical UDP server.
#[derive(Debug)]
pub struct UdpServer {
    address: SocketAddr,
    running: Arc<AtomicBool>,
    worker: Option<JoinHandle<Result<(), Error>>>,
}

impl UdpServer {
    /// Return the bound address, including the port assigned by the operating system.
    pub const fn local_addr(&self) -> SocketAddr {
        self.address
    }

    /// Report whether the worker is still serving.
    pub fn is_running(&self) -> bool {
        self.worker
            .as_ref()
            .is_some_and(|worker| !worker.is_finished())
    }

    /// Stop receiving requests and join the worker, waiting for any active callback to finish.
    /// Calling this again succeeds.
    pub fn stop(&mut self) -> Result<(), Error> {
        self.running.store(false, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| Error::ClassicalExecution("UDP server worker panicked".into()))?
        } else {
            Ok(())
        }
    }
}

impl Drop for UdpServer {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

/// Serve compiled manifest functions over UDP, with one datagram per request and answer.
/// Use a loopback address with port zero to let the operating system choose a free port.
///
/// Every function needs a callback. A handler for the compiled name takes precedence
/// over a handler for the base name. The server sends measured callback time after
/// successful and `NOT_READY` responses. Malformed requests and failed callbacks
/// receive wire statuses and the worker continues serving.
#[doc = include_str!("../../../python_links/classical/emulation/serve_udp.md")]
pub fn serve_udp(
    functions: &[ManifestFunction],
    handlers: impl IntoIterator<Item = UdpHandler>,
    address: SocketAddr,
    slot_bytes: usize,
) -> Result<UdpServer, Error> {
    if !SLOT_BYTES.contains(&slot_bytes) {
        return Err(Error::InvalidWireInput(
            "UDP server needs a packet-sized slot",
        ));
    }
    let dispatch = Dispatch::new(functions, handlers)?;
    let socket = UdpSocket::bind(address).map_err(|error| io_error(address, error))?;
    let address = socket
        .local_addr()
        .map_err(|error| io_error(address, error))?;
    socket
        .set_read_timeout(Some(POLL_INTERVAL))
        .and_then(|()| socket.set_write_timeout(Some(POLL_INTERVAL)))
        .map_err(|error| io_error(address, error))?;
    let running = Arc::new(AtomicBool::new(true));
    let worker_running = Arc::clone(&running);
    let worker = thread::Builder::new()
        .name("cudaq-pulse-udp".into())
        .spawn(move || run(socket, address, &dispatch, &worker_running, slot_bytes))
        .map_err(|error| io_error(address, error))?;
    Ok(UdpServer {
        address,
        running,
        worker: Some(worker),
    })
}

fn io_error(address: SocketAddr, error: io::Error) -> Error {
    Error::ClassicalExecution(format!("UDP server at {address}: {error}"))
}

fn run(
    socket: UdpSocket,
    address: SocketAddr,
    dispatch: &Dispatch,
    running: &AtomicBool,
    slot_bytes: usize,
) -> Result<(), Error> {
    // Read one extra byte so a datagram larger than the slot cannot be
    // truncated to a packet that looks valid.
    let mut slot = vec![0; slot_bytes + 1];
    while running.load(Ordering::Relaxed) {
        let (count, peer) = match socket.recv_from(&mut slot) {
            Ok(request) => request,
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::TimedOut | ErrorKind::WouldBlock | ErrorKind::Interrupted
                ) =>
            {
                continue;
            }
            Err(error) => return Err(io_error(address, error)),
        };
        if !running.load(Ordering::Relaxed) {
            break;
        }
        if let Some(reply) = dispatch.reply(&slot[..count], slot_bytes)? {
            socket
                .send_to(&reply, peer)
                .map_err(|error| io_error(address, error))?;
        }
    }
    Ok(())
}

struct Service {
    schema: Schema,
    handler: usize,
    words: Option<[Option<i64>; 4]>,
}

impl Service {
    fn matches(&self, payload: &[u8]) -> bool {
        self.words.is_none_or(|words| {
            words.into_iter().enumerate().all(|(index, word)| {
                word.is_none_or(|value| {
                    payload.get(index * 8..(index + 1) * 8) == Some(value.to_le_bytes().as_slice())
                })
            })
        })
    }
}

struct Dispatch {
    services: BTreeMap<(u32, usize), Vec<Service>>,
    callbacks: Vec<Box<Callback>>,
}

impl Dispatch {
    fn new(
        functions: &[ManifestFunction],
        handlers: impl IntoIterator<Item = UdpHandler>,
    ) -> Result<Self, Error> {
        let mut named = BTreeMap::new();
        let mut callbacks = Vec::new();
        for UdpHandler { name, handle } in handlers {
            if name.is_empty() || named.insert(name, callbacks.len()).is_some() {
                return Err(Error::InvalidWireInput(
                    "handler names must be nonempty and distinct",
                ));
            }
            callbacks.push(handle);
        }

        let mut services: BTreeMap<_, Vec<Service>> = BTreeMap::new();
        for function in functions {
            let handler = *named
                .get(&function.name)
                .or_else(|| named.get(base_name(&function.name)))
                .ok_or_else(|| {
                    Error::NotFound(format!("no UDP service for {:?}", function.name))
                })?;
            let arguments = descriptors(&function.argument_types)?;
            let results = descriptors(&function.result_types)?;
            let schema = Schema::new(&arguments, &results)?;
            let length = schema
                .fields(Part::Arguments)
                .iter()
                .map(|field| field.size_bytes as usize)
                .sum();
            let words =
                wire_routing_words(&function.name, function.dispatch_key, &arguments, &results);
            let routes = services.entry((function.dispatch_key, length)).or_default();
            if !routes.is_empty() && (words.is_none() || routes[0].words.is_none()) {
                return Err(Error::InvalidWireInput(
                    "UDP functions share a dispatch key and argument length",
                ));
            }
            routes.push(Service {
                schema,
                handler,
                words,
            });
        }
        Ok(Self {
            services,
            callbacks,
        })
    }

    fn reply(&self, data: &[u8], slot_bytes: usize) -> Result<Option<Vec<u8>>, Error> {
        let Some((request_id, timestamp)) = request_correlation(data) else {
            return Ok(None);
        };
        let response = |status, payload: &[u8]| {
            Response {
                status,
                request_id,
                timestamp,
                payload,
            }
            .encode()
        };
        if data.len() > slot_bytes {
            return response(BAD_REQUEST, &[]).map(Some);
        }
        let decoded = Request::decode(data, None).ok().and_then(|request| {
            let service = self
                .services
                .get(&(request.dispatch_key, request.payload.len()))?
                .iter()
                .find(|service| service.matches(request.payload))?;
            let inputs = service
                .schema
                .unpack(Part::Arguments, request.payload)
                .ok()?;
            Some((service, inputs))
        });
        let Some((service, inputs)) = decoded else {
            return response(BAD_REQUEST, &[]).map(Some);
        };

        let start = Instant::now();
        let answer = (self.callbacks[service.handler])(&inputs);
        let elapsed = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let mut reply = match answer {
            Ok(answer) => match pack(&service.schema, Part::Results, &answer) {
                Ok(payload) => response(0, &payload)?,
                Err(_) => return response(INTERNAL_ERROR, &[]).map(Some),
            },
            Err(Error::ClassicalNotReady) => response(NOT_READY, &[])?,
            Err(_) => return response(INTERNAL_ERROR, &[]).map(Some),
        };
        reply.reserve(TIMING_BYTES);
        reply.extend_from_slice(&TIMING_TAG);
        reply.extend_from_slice(&elapsed.to_le_bytes());
        Ok(Some(reply))
    }
}

fn descriptors(values: &[serde_json::Value]) -> Result<Vec<&str>, Error> {
    values
        .iter()
        .map(|value| {
            value.as_str().ok_or(Error::InvalidWireInput(
                "manifest wire descriptors must be strings",
            ))
        })
        .collect()
}
