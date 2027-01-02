# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exporting for, and running in, a virtual-time controller emulation."""

from __future__ import annotations

import dataclasses
import json
import math
import re
import struct
import time
from contextlib import closing
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import ControlSystem, classical
from cudaq_pulse.classical import Link, emulation, wire

from tests._handles import Q
from tests.classical.fake_cudaq_qec import Decoders, answering, qec


@pulse.classical(max_latency_ns=1000)
def decode(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


@pulse.classical(max_latency_ns=10)
def next_wait(bits: pulse.Bits) -> float:
    return 400.0 * bits[0]


@pulse.kernel
def feedback(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(300, 0.05))
    ok, fix = decode.submit([m]).result(timeout=500 * pulse.ns)
    if ok:
        if fix[0]:
            drive(d, square(40, 0.1))


@pulse.kernel
def adaptive(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(300, 0.05))
    w = next_wait.submit([m]).result()
    drive(d, square(40, 0.1))
    wait(d, w, bounds=(0, 1000))
    sync(d, r)
    readout(r, square(300, 0.05))


def test_a_handler_naming_no_function_of_the_program_is_an_error():
    low = pulse.compile(feedback).lower(Q[0])
    with pytest.raises(pulse.NotFoundError, match=r"handlers names 'dcod'.*did you mean 'decode'"):
        emulation.emulate(low, handlers={"dcod": lambda bits: bits})


@pytest.mark.parametrize("takes_history", [False, True])
def test_an_empty_handler_for_a_version_takes_precedence_over_the_template(takes_history):
    class Service(list):
        def __call__(self, bits, **kwargs):
            self.append(bits)
            return 25.0

    low = pulse.compile(adaptive).lower(Q[0])
    (fn,) = low.classical
    handler = Service()
    handler.takes_history = takes_history
    result = emulation.emulate(
        low, handlers={fn.name: handler, fn.base_name: lambda bits: 50.0}, service_time="none"
    )
    assert result.calls[0][0].answer == 25.0


def test_udp_calls_a_handler_that_tests_false_instead_of_the_body():
    class Service:
        def __bool__(self):
            return False

        def __call__(self, bits):
            return 25.0

    fn = next_wait.specialize(bits=1)
    _, address, stop = emulation.serve_udp([fn], {fn.base_name: Service()})
    channel = emulation.UdpChannel(address)
    try:
        answer, _ = channel.call(fn, wire.encode_request(fn, [[1]]))
        assert wire.decode_answer(fn, answer)[2] == 25.0
    finally:
        channel.close()
        stop()


def test_export_and_manifest_are_json():
    machine = ControlSystem(links={"host": Link(slot_bytes=256, slots=8)})
    low = pulse.compile(adaptive, control_system=machine).lower(Q[0])
    artifact = json.loads(json.dumps(low.export_to_emulator()))
    assert artifact["format"] == emulation.FORMAT
    assert [e["opened_by"] for e in artifact["segments"]] == ["start", "wait"]
    after = [e for e in artifact["events"] if e["segment"] == 1]
    assert after and all(e["start_cycles"] >= e["segment_start_cycles"] for e in after)
    (entry,) = artifact["manifest"]["functions"]
    version = next_wait.specialize(bits=1)
    assert version.name == "next_wait__1"
    assert entry["dispatch_key"] == classical.dispatch_key("next_wait__1")
    assert entry["slot_bytes"] == 256
    assert entry["schema"] == wire.schema(version)
    assert entry["request_bytes"] == 25 and entry["answer_bytes"] == 32
    assert artifact["links"]["0"]["slots"] == 8


def test_a_call_exports_its_fields_in_order():
    (call,) = pulse.compile(adaptive).lower(Q[0]).classical_report()
    fields = {**dataclasses.asdict(call), "iteration": list(call.iteration)}
    # An emulator serves the compiled name, and the manifest gives the key.
    fields["function"] = fields.pop("compiled_name")
    del fields["dispatch_key"], fields["controller"]
    assert list(wire._call_data(call).items()) == list(fields.items())
    placed = dataclasses.replace(call, controller=1)
    assert list(wire._call_data(placed).items()) == list({**fields, "controller": 1}.items())


@pytest.mark.level0
def test_a_segment_exports_its_fields_in_order():
    low = pulse.compile(adaptive).lower(Q[0])
    segments = low.segments()
    assert [s.opened_by for s in segments] == ["start", "wait"]
    fields = [list(dataclasses.asdict(s).items()) for s in segments]
    assert [list(wire._segment_data(s).items()) for s in segments] == fields
    assert [list(e.items()) for e in low.export_to_emulator()["segments"]] == fields


def test_variable_waits_take_their_emulated_lengths():
    low = pulse.compile(adaptive).lower(Q[0])
    result = emulation.emulate(
        low, shots_count=20, seed=1, outcomes=lambda q, _, rng: int(rng.integers(0, 2))
    )
    clock = low.quantum_system.clock_ghz
    for outcomes, _end in zip(result.outcomes, result.ends_ns, strict=True):
        # A 1 waits 400 cycles longer before the second readout.
        assert outcomes[0] in (0, 1)
    ends = {o[0]: e for o, e in zip(result.outcomes, result.ends_ns, strict=True)}
    assert ends[1] - ends[0] == pytest.approx(400 / clock)


def test_late_answers_take_the_timeout_arm_at_the_modelled_rate():
    low = pulse.compile(feedback).lower(Q[0])
    # Each direction: 200 ns fixed plus exponential jitter of mean 100 ns.
    # Late when the sum of two jitters exceeds 100 ns: P = (1 + 1) e^-1.
    transport = emulation.Transport(fixed_ns=200, jitter_ns=100)
    result = emulation.emulate(
        low, shots_count=4000, transport=transport, service_time="none", seed=5
    )
    expected = 2 * math.exp(-1)
    assert result.late_fraction == pytest.approx(
        expected, abs=4 * math.sqrt(expected * (1 - expected) / 4000)
    )
    assert all(len(shot) == 1 for shot in result.calls)
    # The timeout, and the cycle the request takes on the link.
    (call,) = low.classical_report()
    due_ns = (call.due_cycles - call.submit_cycles) / low.quantum_system.clock_ghz
    assert due_ns == 500 + 1 / low.quantum_system.clock_ghz
    assert all(c.budget_ns == due_ns for shot in result.calls for c in shot)


def test_late_answer_skips_the_second_readout():
    @pulse.kernel
    def conditional(q, other):
        m = readout(get_readout_line(q), square(300, 0.05))
        ok, _ = decode.submit([m]).result(timeout=500 * pulse.ns)
        if ok:
            readout(get_readout_line(other), square(300, 0.05))

    low = pulse.compile(conditional).lower(Q[0], Q[3])
    seen = []

    def outcome(qudit, _, rng):
        seen.append(qudit)
        return 0

    emulation.emulate(low, outcomes=outcome, service_time="none")
    assert seen == [0, 3]
    seen.clear()
    slow = emulation.Transport(fixed_ns=1000)
    emulation.emulate(low, outcomes=outcome, transport=slow, service_time="none")
    assert seen == [0]


def test_a_late_blocking_answer_holds_back_the_lines_that_wait_for_it():
    @pulse.classical(max_latency_ns=200, latency_mode="blocking", link="slow")
    def decide(bits: pulse.Bits) -> bool:
        return bool(bits[0])

    @pulse.classical(max_latency_ns=200, link="fast")
    def log(bits: pulse.Bits) -> bool:
        return bool(bits[0])

    @pulse.kernel
    def blocking(q, other):
        d = get_drive_line(q)
        r = get_readout_line(q)
        flip = decide.submit([readout(r, square(300, 0.05))]).result()
        sync(d, r)
        if flip:
            drive(d, square(40, 0.1))
        sync(d, r)
        log.submit([readout(r, square(300, 0.05))]).result()
        log.submit([readout(get_readout_line(other), square(300, 0.05))]).result()

    machine = ControlSystem(links={"slow": Link(), "fast": Link()})
    low = pulse.compile(blocking, control_system=machine).lower(Q[0], Q[3])
    clock = low.quantum_system.clock_ghz
    static = sorted(c.submit_cycles / clock for c in low.classical_report())
    in_time, late = (
        emulation.emulate(
            low,
            transport={"slow": emulation.Transport(fixed_ns=delay_ns)},
            outcomes=lambda q, _, rng: 1,
            service_time="none",
        )
        for delay_ns in (0, 5000)
    )
    assert [c.submit_ns for c in in_time.calls[0]] == static
    decided = late.calls[0][0]
    excess = decided.latency_ns - decided.budget_ns
    assert decided.function == "decide__1" and excess > 9000
    # Only the lines that wait for the answer move, by how late it came.
    shifted = [static[0], static[1], pytest.approx(static[2] + excess)]
    assert [c.submit_ns for c in late.calls[0]] == shifted
    assert late.ends_ns[0] == pytest.approx(in_time.ends_ns[0] + excess)


def test_latency_includes_both_transfers_and_the_measured_service_time():
    class Timed(emulation.InProcess):
        def call(self, function, request):
            answer, _ = super().call(function, request)
            return answer, 400.0

    low = pulse.compile(feedback).lower(Q[0])
    channel = Timed(low.classical, {"decode": decode.implementation})
    transport = emulation.Transport(fixed_ns=10, bytes_per_ns=0.5)
    measured = emulation.emulate(low, channel=channel, transport=transport)
    skipped = emulation.emulate(low, channel=channel, transport=transport, service_time="none")
    # Both the request and the answer carry one bit in a 25-byte message.
    transfer = 2 * (10 + 25 / 0.5)
    assert measured.calls[0][0].latency_ns == transfer + 400
    assert skipped.calls[0][0].latency_ns == transfer
    assert measured.late_fraction == 1.0 and skipped.late_fraction == 0.0


@pytest.mark.parametrize(
    ("service_time", "error", "message"),
    [
        (
            "Measured",
            pulse.InvalidValueError,
            "unknown service_time 'Measured'; did you mean 'measured'? choose 'measured' or 'none'",
        ),
        (
            "wall",
            pulse.InvalidValueError,
            "unknown service_time 'wall'; choose 'measured' or 'none'",
        ),
        (
            None,
            pulse.InvalidTypeError,
            "service_time must be 'measured' or 'none', got None",
        ),
    ],
)
def test_an_unknown_service_time_is_refused(service_time, error, message):
    low = pulse.compile(feedback).lower(Q[0])
    with pytest.raises(error) as raised:
        emulation.emulate(low, service_time=service_time)
    assert str(raised.value) == message


def test_a_transport_takes_times():
    transport = emulation.Transport(fixed_ns=1.5 * pulse.us, jitter_ns=300 * pulse.ns)
    assert transport == emulation.Transport(fixed_ns=1500.0, jitter_ns=300.0)
    low = pulse.compile(feedback).lower(Q[0])
    timed = emulation.Transport(fixed_ns=200 * pulse.ns)
    result = emulation.emulate(low, transport=timed, service_time="none", seed=1)
    assert result.calls[0][0].latency_ns == 400


@pytest.mark.parametrize("name", ["fixed_ns", "bytes_per_ns", "jitter_ns"])
@pytest.mark.parametrize(
    ("value", "error"),
    [
        (-1, pulse.InvalidValueError),
        (math.nan, pulse.InvalidValueError),
        (math.inf, pulse.InvalidValueError),
        (True, pulse.InvalidTypeError),
        ("5", pulse.InvalidTypeError),
        (None, pulse.InvalidTypeError),
    ],
)
def test_a_transport_refuses_what_is_not_a_finite_number(name, value, error):
    with pytest.raises(error) as raised:
        emulation.Transport(**{name: value})
    assert str(raised.value) == f"Transport.{name} must be a finite number >= 0, got {value!r}"


def test_a_transport_for_a_link_the_control_system_lacks_is_refused():
    system = ControlSystem(links={"decoder": Link(fixed_ns=100)})
    low = pulse.compile(feedback, control_system=system).lower(Q[0])
    fast = emulation.Transport(fixed_ns=1)
    emulation.emulate(low, transport={"decoder": fast, 0: fast}, service_time="none", seed=1)
    with pytest.raises(pulse.InvalidValueError) as raised:
        emulation.emulate(low, transport={"decodr": fast})
    assert str(raised.value) == (
        "transport names the link 'decodr', which the control system does not have; "
        "did you mean 'decoder'? its links are decoder"
    )
    with pytest.raises(pulse.InvalidTypeError, match=r"transport\['decoder'\] must be a Transport"):
        emulation.emulate(low, transport={"decoder": 100.0})
    with pytest.raises(pulse.InvalidValueError) as raised:
        emulation.emulate(low, transport={1: fast})
    assert str(raised.value) == (
        "transport names the link 1, which the control system does not have; its link ids are 0"
    )


def test_a_transport_for_an_unlisted_link_the_program_uses_is_taken():
    @pulse.classical(max_latency_ns=1000, link=3)
    def far(bits: pulse.Bits) -> pulse.Bits:
        return [bits[0]]

    @pulse.kernel
    def asks_far(q):
        m = readout(get_readout_line(q), square(300, 0.05))
        if far.submit([m]).result()[0]:
            drive(get_drive_line(q), square(40, 0.1))

    low = pulse.compile(asks_far).lower(Q[0])
    slow = emulation.Transport(fixed_ns=700)
    result = emulation.emulate(low, transport={3: slow}, service_time="none", seed=1)
    assert result.calls[0][0].latency_ns == 1400
    with pytest.raises(pulse.InvalidValueError, match="its link ids are 0, 3"):
        emulation.emulate(low, transport={2: slow})


@pytest.mark.parametrize("arrival_ns", [602, 603])
def test_an_answer_is_in_time_when_the_compiled_program_can_use_it(arrival_ns):
    # The request holds the link 100 + 25 / 10 ns, then the 500 ns timeout and
    # the feedback: due 652.5 ns after the submission, usable if it arrives by 602.5.
    machine = ControlSystem(links={"host": Link(fixed_ns=100, bytes_per_ns=10, feedback_ns=50)})
    low = pulse.compile(feedback, control_system=machine).lower(Q[0])
    (call,) = low.classical_report()
    assert (call.due_cycles - call.submit_cycles) / low.quantum_system.clock_ghz == 652.5
    transport = emulation.Transport(fixed_ns=arrival_ns / 2)
    result = emulation.emulate(low, shots_count=4, transport=transport, service_time="none", seed=1)
    for (trace,) in result.calls:
        assert trace.latency_ns == arrival_ns and trace.budget_ns == 602.5
        assert trace.in_time is (arrival_ns <= 602.5)


class _Status:
    """A channel to *inner* that answers *names* with *status* and no result."""

    def __init__(self, inner, names, status):
        self.inner, self.names, self.status = inner, names, status

    def call(self, function, request):
        if function.name not in self.names:
            return self.inner.call(function, request)
        request_id = wire.decode_request(function, request, struct.unpack_from("<I", request, 4)[0])
        answer = wire.encode_answer(function, [0] * function.results[0].count, request_id[0])
        return answer[:4] + struct.pack("<i", self.status) + answer[8:], 0.0


@pytest.fixture
def one_bit_decoder():
    with answering(Decoders(d0=lambda bits: [1])):
        yield


def _decoded(timeout):
    enqueue_syndromes = pulse.classical(qec.enqueue_syndromes)
    get_corrections = pulse.classical(qec.get_corrections, max_latency_ns=300)

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(300, 0.05))
        enqueue_syndromes.submit(0, [m], 0)
        if timeout:
            ok, fix = get_corrections.submit(0, 1, False).result(timeout=200 * pulse.ns)
            sync(d, r)
            if ok:
                drive(d, square(400, 0.1))
        else:
            fix = get_corrections.submit(0, 1, False).result()
            sync(d, r)
            if fix[0]:
                drive(d, square(400, 0.1))

    low = pulse.compile(k).lower(Q[0])
    functions = low.classical
    inner = emulation.InProcess(functions, {fn.name: fn.implementation for fn in functions})
    return low, inner, "get_corrections__0_1"


@pytest.mark.usefixtures("one_bit_decoder")
def test_late_fraction_excludes_calls_sent_without_waiting():
    low, inner, _ = _decoded(timeout=True)
    transport = emulation.Transport(fixed_ns=50)
    result = emulation.emulate(low, channel=inner, transport=transport, service_time="none")
    assert [call.in_time for call in result.calls[0]] == [False, True]
    assert result.late_fraction == 0.0


@pytest.mark.usefixtures("one_bit_decoder")
def test_a_decoder_not_ready_takes_the_timeout_arm():
    low, inner, name = _decoded(timeout=True)
    ready = emulation.emulate(low, shots_count=3, channel=inner, service_time="none", seed=2)
    late = emulation.emulate(
        low, shots_count=3, channel=_Status(inner, {name}, 4), service_time="none", seed=2
    )
    for fast, slow in zip(ready.calls, late.calls, strict=True):
        assert [c.in_time for c in fast] == [True, True] and fast[1].answer == [1]
        assert [c.in_time for c in slow] == [True, False] and slow[1].answer is None


@pytest.mark.usefixtures("one_bit_decoder")
def test_a_decoder_not_ready_without_a_timeout_is_an_error():
    low, inner, name = _decoded(timeout=False)
    with pytest.raises(pulse.ExecutionError, match=r"answered NOT_READY \(status 4\).*timeout="):
        emulation.emulate(low, channel=_Status(inner, {name}, 4), service_time="none")
    # Another status, or status 4 from another function, is a failure.
    with pytest.raises(pulse.ExecutionError, match="with status 5"):
        emulation.emulate(low, channel=_Status(inner, {name}, 5), service_time="none")
    low = pulse.compile(feedback).lower(Q[0])
    inner = emulation.InProcess(low.classical, {"decode": decode.implementation})
    with pytest.raises(pulse.ExecutionError, match="with status 4"):
        emulation.emulate(low, channel=_Status(inner, {"decode__1"}, 4))


def test_in_process_repr_lists_all_handler_names_in_order():
    def estimate(bits, *, history=None):
        return bits

    estimate.takes_history = True
    channel = emulation.InProcess(
        [],
        {"update": next_wait.implementation, "estimate": estimate, "decode": decode.implementation},
    )
    expected = "<InProcess serving decode, estimate, update>"
    assert repr(channel) == expected
    channel.close()
    assert repr(channel) == expected


def test_in_process_repr_without_handlers():
    assert repr(emulation.InProcess([], {})) == "<InProcess serving nothing>"


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, "UdpChannel(('127.0.0.1', 50123), slot_bytes=65536, timeout_s=2.0)"),
        (
            {"slot_bytes": 256, "timeout_s": 0.25},
            "UdpChannel(('127.0.0.1', 50123), slot_bytes=256, timeout_s=0.25)",
        ),
    ],
)
def test_udp_channel_repr_includes_its_configuration_after_close(options, expected):
    channel = emulation.UdpChannel(("127.0.0.1", 50123), **options)
    try:
        assert repr(channel) == expected
    finally:
        channel.close()
    assert repr(channel) == expected


def test_emulation_result_repr_when_empty():
    assert repr(emulation.EmulationResult()) == (
        "<EmulationResult 0 shots, 0 calls, 0 late, 0 s wall>"
    )


def test_emulation_result_repr_uses_singular_counts():
    trace = emulation.CallTrace("decode", 100.0, 300.0, 500.0, False, (3,), 2)
    result = emulation.EmulationResult(calls=[[trace]], wall_s=0.25)
    assert repr(result) == "<EmulationResult 1 shot, 1 call, 1 late, 0.25 s wall>"
    result._sent.append((0, 0))
    assert repr(result) == "<EmulationResult 1 shot, 1 call, 0 late, 0.25 s wall>"


def test_emulation_result_repr_is_one_line_and_constant_size():
    trace = emulation.CallTrace("decode", 100.0, 300.0, 500.0, True, (3,), 2)
    result = emulation.EmulationResult(calls=[[trace] for _ in range(1000)], wall_s=0.25)
    actual = repr(result)
    assert actual == "<EmulationResult 1000 shots, 1000 calls, 0 late, 0.25 s wall>"
    assert "\n" not in actual

    larger = emulation.EmulationResult(calls=[[trace] for _ in range(9999)], wall_s=0.25)
    assert len(actual) == len(repr(larger))


def test_empty_emulation_result_metrics():
    result = emulation.EmulationResult()
    assert result.late_fraction == 0.0
    assert result.calls_per_second == math.inf


def test_udp_gives_the_same_answers_as_in_process():
    low = pulse.compile(adaptive).lower(Q[0])
    functions = low.classical
    handlers = {fn.name: fn.implementation for fn in functions}
    _, address, stop = emulation.serve_udp(functions, handlers)
    try:
        udp = emulation.emulate(low, shots_count=10, seed=3, channel=emulation.UdpChannel(address))
    finally:
        stop()
    local = emulation.emulate(low, shots_count=10, seed=3)
    assert udp.outcomes == local.outcomes
    assert [[c.answer for c in s] for s in udp.calls] == [
        [c.answer for c in s] for s in local.calls
    ]
    assert udp.ends_ns == local.ends_ns


def test_serve_udp_answers_with_the_bodies_when_given_no_handlers():
    low = pulse.compile(adaptive).lower(Q[0])
    _, address, stop = emulation.serve_udp(low.classical, {})
    try:
        udp = emulation.emulate(low, shots_count=4, seed=3, channel=emulation.UdpChannel(address))
    finally:
        stop()
    local = emulation.emulate(low, shots_count=4, seed=3)
    assert [[c.answer for c in s] for s in udp.calls] == [
        [c.answer for c in s] for s in local.calls
    ]


def test_serve_udp_answers_a_request_it_cannot_serve_and_keeps_serving(capsys):
    low = pulse.compile(adaptive).lower(Q[0])
    (fn,) = low.classical
    calls = []

    def fails_once(bits):
        calls.append(bits)
        if len(calls) == 1:
            raise RuntimeError("one bad request")
        return 400.0 * bits[0]

    thread, address, stop = emulation.serve_udp(low.classical, {fn.name: fails_once})
    channel = emulation.UdpChannel(address)
    requests = [
        wire.encode_request(fn, [[1]], 0),
        wire.encode_request(fn, [[1]], 1, dispatch_key=0x7B),
        wire.encode_request(fn, [[1]], 2),
    ]
    try:
        answers = [wire.decode_answer(fn, channel.call(fn, r)[0]) for r in requests]
        assert thread.is_alive()
    finally:
        channel.close()
        stop()
    # The handler's failure, then a request at no served key, then an answer.
    assert answers == [(3, 0, None), (2, 1, None), (0, 2, 400.0)]
    assert "one bad request" in capsys.readouterr().err


def test_serve_udp_matches_the_shared_loopback_packets_and_stops():
    import socket

    reference = Path(__file__).parents[1] / "parity" / "emulation_udp.json"
    fixture = json.loads(reference.read_bytes())
    one = next_wait.specialize(bits=1)
    wide = next_wait.specialize(bits=9)
    keys = {function["name"]: function["dispatch_key"] for function in fixture["functions"]}

    def exact(bits):
        if not bits[0]:
            raise RuntimeError("handler failed")
        return 400.0

    def by_base(bits):
        if not any(bits):
            raise classical._NotReadyError()
        return float(sum(bits))

    handlers = {one.name: exact, next_wait.name: by_base}
    exchange = next(case for case in fixture["exchanges"] if case["case"] == "compiled_name")
    request = bytes.fromhex(exchange["request"])
    answer = bytes.fromhex(exchange["response"])
    assert keys[one.name] != classical.dispatch_key(one.name)
    in_process = emulation.InProcess([one, wide], handlers, dispatch_keys=keys)
    reply, service_ns = in_process.call(function=one, request=request)
    assert reply == answer
    assert service_ns >= 0.0
    in_process.close()
    in_process.close()
    assert in_process.call(function=one, request=request)[0] == answer

    thread, address, stop = emulation.serve_udp(
        [one, wide], handlers, slot_bytes=128, dispatch_keys=keys
    )
    try:
        with closing(emulation.UdpChannel(address, slot_bytes=128)) as channel:
            reply, service_ns = channel.call(function=one, request=request)
            assert reply == answer
            assert service_ns >= 0.0
            local = channel._sock.getsockname()
            channel.close()
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as released:
                released.bind(local)
            with pytest.raises(OSError):
                channel.call(function=one, request=request)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
            client.settimeout(2.0)
            for case in fixture["exchanges"]:
                client.sendto(bytes.fromhex(case["request"]), address)
                if case["response"] is None:
                    continue
                received, peer = client.recvfrom(128)
                assert peer == address
                expected = bytes.fromhex(case["response"])
                assert received[: len(expected)] == expected, case["case"]
                footer = received[len(expected) :]
                if case["timed"]:
                    assert len(footer) == 12
                    assert struct.unpack("<IQ", footer)[0] == 0x43555154
                else:
                    assert not footer
    finally:
        stop()
    assert not thread.is_alive()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as released:
        released.bind(address)


def test_emulation_result_uses_the_shared_explicit_wall_times():
    reference = Path(__file__).parents[1] / "parity" / "emulation_udp.json"
    fixture = json.loads(reference.read_bytes())
    call = emulation.CallTrace("next_wait__1", 0.0, 10.0, 20.0, True, ([1],), 400.0)
    for case in fixture["wall_times"]:
        result = emulation.EmulationResult(
            calls=[[call] * count for count in case["call_counts"]], wall_s=case["wall_s"]
        )
        assert result.wall_s == case["wall_s"]
        expected = case["calls_per_second"]
        assert result.calls_per_second == (math.inf if expected is None else expected)


def _slot_server(function, handler, slot_bytes=256, service_ns=None):
    """A server that answers *function* as a CUDA-QX decoding server does:
    each answer a whole zero-padded slot. With *service_ns*, the answer is
    followed by serve_udp's tag and that time instead."""
    import socket
    import threading

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(0.05)
    running = threading.Event()
    running.set()

    def loop():
        while running.is_set():
            try:
                data, peer = sock.recvfrom(slot_bytes)
            except TimeoutError:
                continue
            request_id, timestamp, args = wire.decode_request(function, data)
            reply = wire.encode_answer(function, handler(*args), request_id, timestamp)
            if service_ns is None:
                reply += bytes(slot_bytes - len(reply))
            else:
                reply += struct.pack("<IQ", 0x43555154, service_ns)
            sock.sendto(reply, peer)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()

    def stop():
        running.clear()
        thread.join(timeout=1.0)
        sock.close()

    return sock.getsockname(), stop


def test_udp_reads_a_server_that_sends_no_time():
    low = pulse.compile(adaptive).lower(Q[0])
    (fn,) = low.classical
    request = wire.encode_request(fn, [[1]], 7)
    exact = wire.encode_answer(fn, 400.0, 7)
    for service_ns in (None, 12345):
        address, stop = _slot_server(fn, fn.implementation, service_ns=service_ns)
        channel = emulation.UdpChannel(address)
        try:
            answer, service = channel.call(fn, request)
            # From a server that sends no time, the round trip measured here.
            assert answer == exact
            assert service == 12345 if service_ns else service > 0
            udp = emulation.emulate(low, shots_count=10, seed=3, channel=channel)
        finally:
            channel.close()
            stop()
        local = emulation.emulate(low, shots_count=10, seed=3)
        assert [[c.answer for c in s] for s in udp.calls] == [
            [c.answer for c in s] for s in local.calls
        ]


def test_udp_takes_the_time_serve_udp_sends():
    low = pulse.compile(adaptive).lower(Q[0])
    (fn,) = low.classical

    def slow(bits):
        time.sleep(0.002)
        return 400.0 * bits[0]

    _, address, stop = emulation.serve_udp(low.classical, {fn.name: slow})
    channel = emulation.UdpChannel(address)
    try:
        t0 = time.perf_counter_ns()
        answer, service = channel.call(fn, wire.encode_request(fn, [[1]], 3))
        round_trip = time.perf_counter_ns() - t0
    finally:
        channel.close()
        stop()
    assert answer == wire.encode_answer(fn, 400.0, 3)
    assert 2e6 <= service < round_trip


def test_an_answer_of_the_wrong_length_is_an_error():
    @pulse.classical(max_latency_ns=0)
    def flip(outcomes: pulse.Bits) -> pulse.Bits:
        return [1 - b for b in outcomes]

    version = flip.specialize(outcomes=2)
    assert wire.decode_answer(version, wire.encode_answer(version, [1, 0]))[2] == [1, 0]
    message = "flip__2 returned 3 bits; its result is pulse.Length[pulse.Bits, 2]"
    with pytest.raises(ValueError, match=re.escape(message)):
        wire.encode_answer(version, [1, 0, 1])
    channel = emulation.InProcess([version], {"flip": lambda o: [0]})
    with pytest.raises(ValueError, match="flip__2 returned 1 bit; its result"):
        channel.call(version, wire.encode_request(version, [[1, 0]]))


def test_a_list_int_answer_holds_whole_numbers():
    @pulse.classical(max_latency_ns=0)
    def pair(x: float) -> tuple[float, pulse.Length[list[int], 2]]:
        return x, [1, 2]

    answer = wire.encode_answer(pair, (0.5, [1.0, True]))
    assert answer == wire.encode_answer(pair, (0.5, [1, 1]))
    message = (
        "pair returned a list with 2.5 in it as result 1; its result is pulse.Length[list[int], 2]"
    )
    with pytest.raises(pulse.InvalidTypeError, match=re.escape(message)):
        wire.encode_answer(pair, (0.5, [1, 2.5]))


class _Replayed:
    """A channel that answers each request with an answer it gave before:
    the one *back* requests earlier, once there is one."""

    def __init__(self, inner, back):
        self.inner, self.back, self.answers, self.sent = inner, back, [], []

    def call(self, function, request):
        self.sent.append(wire.decode_request(function, request, function._dispatch_key)[0])
        self.answers.append(self.inner.call(function, request))
        if len(self.answers) <= self.back:
            return self.answers[-1]
        return self.answers[-1 - self.back]


def test_an_answer_to_another_request_is_an_error():
    @pulse.classical(max_latency_ns=1000)
    def echo(bits: pulse.Bits) -> pulse.Bits:
        return [bits[0]]

    @pulse.kernel
    def twice(q):
        r = get_readout_line(q)
        echo.submit([readout(r, square(300, 0.05))]).result()
        echo.submit([readout(r, square(300, 0.05))]).result()

    low = pulse.compile(twice).lower(Q[0])
    functions = low.classical
    fresh = emulation.InProcess(functions, {"echo": echo.implementation})
    recorded = _Replayed(fresh, 0)
    emulation.emulate(low, shots_count=3, seed=1, channel=recorded)
    # Request ids run on over shots.
    assert recorded.sent == list(range(6))
    # The second request gets the first's answer, as a late or repeated one.
    message = r"'echo__1' sent request 1 and got the answer to request 0: a late or repeated"
    with pytest.raises(pulse.ExecutionError, match=message):
        emulation.emulate(low, shots_count=1, seed=1, channel=_Replayed(fresh, 1))

    @pulse.kernel
    def once(q):
        r = get_readout_line(q)
        echo.submit([readout(r, square(300, 0.05))]).result()

    # The next shot's request gets the answer to the last shot's.
    low = pulse.compile(once).lower(Q[0])
    with pytest.raises(
        pulse.ExecutionError, match=r"sent request 1 and got the answer to request 0"
    ):
        emulation.emulate(low, shots_count=2, seed=1, channel=_Replayed(fresh, 1))


def test_throughput_is_reported():
    low = pulse.compile(feedback).lower(Q[0])
    result = emulation.emulate(low, shots_count=50, seed=1)
    assert result.calls_per_second > 0


def test_the_realtime_channel_and_device_call_export_are_seams():
    with pytest.raises(NotImplementedError, match="InProcess"):
        emulation.RealtimeChannel("libcudaq-realtime.so")
    low = pulse.compile(feedback).lower(Q[0])
    with pytest.raises(NotImplementedError, match="export_to_emulator"):
        emulation.device_call_text(low)


def test_exports_with_calls_in_loops_are_json_data():
    import json

    @pulse.classical(max_latency_ns=100, name="json_decode")
    def json_decode(bits: pulse.Bits) -> pulse.Bits:
        return [bits[0]]

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        for _ in range(2):
            if json_decode.submit([readout(r, square(100, 0.05))]).result()[0]:
                drive(d, square(40, 0.1))

    low = pulse.compile(k, unroll_threshold=0).lower(Q[0])
    for program in (low.export_to_emulator(), low.export_to_controller()):
        assert json.loads(json.dumps(program)) == program
        assert [c["iteration"] for c in program["calls"]] == [[0], [1]]
