#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Round trip of a decoder call from a host process, over UDP loopback.

What it measures: the time from the moment a host process sends one round's
requests of a distance-3 repetition code to the moment the corrections are
back, with the decoder served by another process on the same machine. That
is the kind of figure ``docs/targets/transmons/tutorials/realtime_decoding.rst`` and
``examples/27_realtime_decoding.py`` declare as their decoder's latency
budget. It is not the latency of a quantum controller's link: there the
request leaves the controller's logic and does not pass through a host's
network stack and Python.

How: a second Python process serves the decoder with
``cudaq_pulse.classical.emulation.serve_udp``. This process compiles the
round, and ``emulation.emulate`` sends the compiled program's own wire
bytes for every shot through a ``UdpChannel``; the script times each call
from before the request is sent until the answer is read. One shot is one
round: an enqueue of the syndrome and a get of the corrections with
``--decoder qec``, one call with ``--decoder table``.

- ``--decoder qec`` (needs ``pip install cudaq-qec-cu12``, or
  ``cudaq-qec-cu13`` next to ``cudaq-pulse[cu13]``; Linux and an NVIDIA
  GPU): CUDA-Q QEC's ``nv-qldpc-decoder`` (BP+OSD), configured as in
  example 27, called through ``cudaq_qec.qec.enqueue_syndromes`` and
  ``get_corrections``.
- ``--decoder table`` (runs anywhere): the tutorial's lookup table as a
  Python function. It measures the transport and the server loop alone.

Usage:
  python benchmarks/classical/decoder_round_trip.py [--decoder qec|table]
      [--rounds N] [--warmup N]

Prints the median, the 99th percentile and the maximum of the round trips in
microseconds, and the server's own time per call.
"""

from __future__ import annotations

import argparse
import platform
import statistics
import subprocess
import sys
import time

import cudaq_pulse as pulse
from cudaq_pulse.classical import emulation

DECODER = """
decoders:
  - id: 0
    type: nv-qldpc-decoder
    block_size: 3
    syndrome_size: 2
    H_sparse: [0, 1, -1, 1, 2, -1]
    O_sparse: [0, -1, 1, -1, 2, -1]
    D_sparse: [0, -1, 1, -1]
    decoder_custom_args:
      error_rate_vec: [0.1, 0.1, 0.1]
      use_sparsity: true
      max_iterations: 50
      use_osd: true
      osd_method: 3
      osd_order: 7
"""


def lookup(syndrome: pulse.Bits) -> pulse.Bits:
    s0, s1 = syndrome[0], syndrome[1]
    return [s0 & (1 - s1), s0 & s1, s1 & (1 - s0)]


def compiled_round(decoder: str):
    """One round's readouts and decoder calls, compiled: what a host sends."""
    system = pulse.quantum_system("transmon_lattice:5")
    control_system = pulse.ControlSystem(links={"gpu": pulse.Link(feedback_ns=50)})
    if decoder == "qec":
        import cudaq_qec

        cudaq_qec.configure_decoders_from_str(DECODER)
        enqueue_syndromes = pulse.classical(cudaq_qec.qec.enqueue_syndromes, link="gpu")
        get_corrections = pulse.classical(
            cudaq_qec.qec.get_corrections, link="gpu", max_latency_ns=75_000
        )

        @pulse.kernel
        def qec_round(ancillas):
            measurement = square(400 * pulse.ns, 0.05)
            s0 = readout(get_readout_line(ancillas[0]), measurement)
            s1 = readout(get_readout_line(ancillas[1]), measurement)
            enqueue_syndromes.submit(0, [s0, s1], 0)
            # reset=True: each round's corrections are read once and cleared.
            get_corrections.submit(0, 3, True).result()

    else:
        decode = pulse.classical(lookup, link="gpu", max_latency_ns=75_000)

        @pulse.kernel
        def qec_round(ancillas):
            measurement = square(400 * pulse.ns, 0.05)
            s0 = readout(get_readout_line(ancillas[0]), measurement)
            s1 = readout(get_readout_line(ancillas[1]), measurement)
            decode.submit([s0, s1]).result()

    compiled = pulse.compile(qec_round, quantum_system=system, control_system=control_system)
    return compiled.lower(system.qudits[3:5])


def serve(decoder: str) -> None:
    """The decoding server: serves the round's functions until stdin closes."""
    lowered = compiled_round(decoder)
    functions = lowered.classical
    handlers = {fn.name: fn.implementation for fn in functions}
    _, address, stop = emulation.serve_udp(functions, handlers)
    print(address[1], flush=True)
    try:
        sys.stdin.read()
    finally:
        stop()


class TimedChannel:
    """A channel that records, per call, the round trip seen by this process
    and the server's own time."""

    def __init__(self, channel):
        self._channel = channel
        self.round_trips_ns: list[tuple[str, int, float]] = []

    def call(self, function, request):
        start = time.perf_counter_ns()
        answer, service_ns = self._channel.call(function, request)
        self.round_trips_ns.append((function.base_name, time.perf_counter_ns() - start, service_ns))
        return answer, service_ns

    def close(self):
        self._channel.close()


def _row(label: str, values_ns: list[float]) -> str:
    ordered = sorted(values_ns)
    p99 = ordered[min(len(ordered) - 1, int(0.99 * len(ordered)))]
    return (
        f"{label:34} {statistics.median(ordered) / 1e3:9.1f} {p99 / 1e3:9.1f} "
        f"{ordered[-1] / 1e3:9.1f}"
    )


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _non_negative_int(raw: str) -> int:
    value = int(raw)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be at least 0, got {value}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--decoder",
        choices=("qec", "table"),
        default="qec",
        help="Decoder served over the UDP loopback.",
    )
    parser.add_argument(
        "--rounds",
        type=_positive_int,
        default=2000,
        help="Number of timed rounds after the warm-up rounds.",
    )
    parser.add_argument(
        "--warmup",
        type=_non_negative_int,
        default=200,
        help="Number of warm-up rounds run first and left out of the timings.",
    )
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.serve:
        serve(args.decoder)
        return

    lowered = compiled_round(args.decoder)
    calls_per_round = len(lowered.classical_report())
    server = subprocess.Popen(
        [sys.executable, __file__, "--serve", "--decoder", args.decoder],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert server.stdout is not None
        port = int(server.stdout.readline())
        channel = TimedChannel(emulation.UdpChannel(("127.0.0.1", port)))
        emulation.emulate(lowered, shots_count=args.warmup + args.rounds, channel=channel, seed=1)
        channel.close()
    finally:
        assert server.stdin is not None
        server.stdin.close()
        server.wait(timeout=10)

    calls = channel.round_trips_ns[args.warmup * calls_per_round :]
    rounds = [calls[i : i + calls_per_round] for i in range(0, len(calls), calls_per_round)]
    what = (
        "CUDA-Q QEC nv-qldpc-decoder (BP+OSD)"
        if args.decoder == "qec"
        else "lookup table in Python"
    )
    print(f"decoder: {what}, distance-3 repetition code")
    print(f"host: {platform.system()} {platform.machine()}, Python {platform.python_version()}")
    print(f"{args.rounds} rounds after {args.warmup} warm-up rounds, UDP loopback")
    print(f"{'microseconds':34} {'median':>9} {'p99':>9} {'max':>9}")
    print(_row("round trip of one round", [sum(c[1] for c in r) for r in rounds]))
    for position in range(calls_per_round):
        name = rounds[0][position][0]
        print(_row(f"  {name}: round trip", [r[position][1] for r in rounds]))
        print(_row(f"  {name}: server's own time", [r[position][2] for r in rounds]))


if __name__ == "__main__":
    main()
