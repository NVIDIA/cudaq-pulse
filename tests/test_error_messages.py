# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Error messages say what is wrong, where, and what to write instead."""

from __future__ import annotations

import inspect
import socket

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import ops
from cudaq_pulse.classical import emulation, wire
from cudaq_pulse.kernel.ir_builder import Parameter, SymbolicValueError

from tests._handles import Q

NOT_CALLABLE = object()


def test_coupling_rejects_the_same_qudit_twice():
    qs = pulse.quantum_system("transmon_surface17")

    with pytest.raises(pulse.InvalidValueError) as info:
        qs.coupling(qs.qudits[0], qs.qudits[0])

    assert str(info.value) == (
        "QuantumSystem.coupling takes two different qudits, got qudit 0 twice; "
        "qudit 0 couples to 10, 13"
    )


def test_coupling_suggests_handles_for_labels():
    qs = pulse.quantum_system("transmon_surface17")

    with pytest.raises(pulse.InvalidTypeError) as info:
        qs.coupling("D1", "Z1")

    assert str(info.value) == (
        "QuantumSystem.coupling takes two qudit handles, as qs.qudits[i]; got 'D1'; "
        "for a label, use qs.coupling(qs.qudit('D1'), qs.qudit('Z1'))"
    )


def test_coupling_label_suggestion_preserves_an_existing_handle():
    qs = pulse.quantum_system("transmon_surface17")

    with pytest.raises(pulse.InvalidTypeError) as info:
        qs.coupling(qs.qudits[0], "Z1")

    assert str(info.value) == (
        "QuantumSystem.coupling takes two qudit handles, as qs.qudits[i]; got 'Z1'; "
        "for a label, use qs.coupling(qs.qudits[0], qs.qudit('Z1'))"
    )


def test_coupling_label_suggestion_converts_a_handle_argument():
    qs = pulse.quantum_system("transmon_surface17")

    with pytest.raises(pulse.InvalidTypeError) as info:
        qs.coupling("D1", qs.qudits[13])

    assert str(info.value) == (
        "QuantumSystem.coupling takes two qudit handles, as qs.qudits[i]; got 'D1'; "
        "for a label, use qs.coupling(qs.qudit('D1'), qs.qudits[13])"
    )


def test_coupling_label_suggestion_converts_an_index_argument():
    qs = pulse.quantum_system("transmon_surface17")

    with pytest.raises(pulse.InvalidTypeError) as info:
        qs.coupling("D1", 13)

    assert str(info.value) == (
        "QuantumSystem.coupling takes two qudit handles, as qs.qudits[i]; got 'D1'; "
        "for a label, use qs.coupling(qs.qudit('D1'), qs.qudits[13])"
    )


def test_coupling_omits_label_suggestion_for_an_unsupported_argument():
    qs = pulse.quantum_system("transmon_surface17")

    with pytest.raises(pulse.InvalidTypeError) as info:
        qs.coupling("D1", object())

    assert str(info.value) == (
        "QuantumSystem.coupling takes two qudit handles, as qs.qudits[i]; got 'D1'"
    )


def test_coupling_suggests_handles_for_indexes():
    qs = pulse.quantum_system("transmon_surface17")

    with pytest.raises(pulse.InvalidTypeError) as info:
        qs.coupling(0, 13)

    assert str(info.value) == (
        "QuantumSystem.coupling takes two qudit handles, as qs.qudits[i]; got 0; "
        "for an index, use qs.qudits[0]"
    )


@pytest.mark.parametrize("value", [True, False])
def test_coupling_does_not_suggest_indexes_for_booleans(value):
    qs = pulse.quantum_system("transmon_surface17")

    with pytest.raises(pulse.InvalidTypeError) as info:
        qs.coupling(value, qs.qudits[0])

    assert str(info.value) == (
        f"QuantumSystem.coupling takes two qudit handles, as qs.qudits[i]; got {value!r}"
    )


@pytest.mark.each_value
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize(
    ("call", "what"),
    [
        ("wait(d, value)", "wait(): duration"),
        ("drive(d, gaussian(value, 0.1, 4.0))", "gaussian(): duration"),
        ("wait(d, 8, bounds=(value, 40))", "wait(): bounds"),
        ("wait(d, 8, bounds=(0, value))", "wait(): bounds"),
    ],
)
def test_a_nonfinite_duration_names_the_problem_without_suggestions(value, call, what):
    source = f"def k(q):\n    d = get_drive_line(q)\n    {call}\n"
    namespace = {"value": value}
    exec(compile(source, "<kernel>", "exec"), namespace)
    with pytest.raises(pulse.CompilationError) as info:
        pulse.kernel(namespace["k"]).lower(Q[0])
    assert info.value.code == "invalid_duration"
    assert str(info.value) == f"{what} must be finite, got {value!r}"


@pytest.mark.parametrize("name", ops.__all__)
def test_an_op_called_outside_a_kernel_is_a_compilation_error_naming_it(name):
    op = getattr(ops, name)
    required = [
        p
        for p in inspect.signature(op).parameters.values()
        if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    keywords = {
        p.name: None
        for p in inspect.signature(op).parameters.values()
        if p.default is p.empty and p.kind is p.KEYWORD_ONLY
    }
    message = rf"^{name}\(\) must be called inside a @cudaq_pulse\.kernel function$"
    with pytest.raises(pulse.CompilationError, match=message):
        op(*[None] * len(required), **keywords)


@pytest.mark.parametrize("handles", [list, tuple])
def test_qudit_handles_in_a_list_or_tuple_say_how_to_pass_them(handles):
    @pulse.kernel
    def k(qs):
        d = get_drive_line(qs[0])
        drive(d, square(8, 0.1))

    with pytest.raises(pulse.CompilationError) as info:
        pulse.compile(k).lower(handles([Q[0], Q[1]]))
    assert str(info.value) == (
        "get_drive_line(): argument 1 is a qudit handle that reached the kernel inside a "
        "list; pass qudits as separate arguments, *qudits, or a Register (qs.qudits[0:4]), "
        "not a list or tuple"
    )


def test_a_name_used_before_it_is_assigned_is_a_plain_compilation_error():
    @pulse.kernel
    def k(q, flag: int):
        if flag:
            w = square(8, 0.1)
        d = get_drive_line(q)
        drive(d, w)

    pulse.compile(k).lower(Q[0], 1)
    with pytest.raises(pulse.CompilationError) as info:
        pulse.compile(k).lower(Q[0], 0)
    assert type(info.value) is pulse.CompilationError
    assert str(info.value) == (
        "'w' is used before it is assigned; assign it on every path that reaches this "
        "line (an if on a value known while tracing takes only one arm)"
    )
    assert "drive(d, w)" in "".join(info.value.__notes__)


def test_unpacking_what_an_op_returns_says_it_returns_nothing():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        _, _ = wait(d, 8)

    with pytest.raises(pulse.CompilationError, match=r"cannot unpack None into 2 names: a call"):
        pulse.compile(k).lower(Q[0])


def test_unpacking_too_few_values_counts_them():
    @pulse.kernel
    def k(q):
        _, _ = (1, 2, 3)

    with pytest.raises(pulse.CompilationError, match="cannot unpack 3 values into 2 names"):
        pulse.compile(k).lower(Q[0])


def test_calling_what_a_kernel_cannot_call_names_its_type():
    @pulse.kernel
    def k(q):
        NOT_CALLABLE()

    with pytest.raises(pulse.CompilationError) as info:
        pulse.compile(k).lower(Q[0])
    assert str(info.value).startswith("cannot call an object of type 'object' in a kernel; ")


def test_needing_a_float_arguments_value_says_how_to_keep_it_symbolic():
    with pytest.raises(SymbolicValueError) as info:
        int(Parameter("x", 0, "f64"))
    assert str(info.value) == (
        "int() needs the value of float argument 'x', which is only known when the kernel "
        "runs; use it only as a pulse op argument (amplitude, phase, frequency, wait "
        "length), or annotate it as int to compile one kernel per value"
    )
    assert info.value.names == ("x",)


def test_qudits_of_two_devices_of_one_target_name_their_layouts():
    a = pulse.quantum_system("transmon_lattice:4")
    b = pulse.quantum_system("transmon_lattice:4", layout=[2, 3])

    @pulse.kernel
    def k(q0, q1):
        d = get_drive_line(q0)
        drive(d, square(8, 0.1))

    with pytest.raises(pulse.QuantumSystemMismatchError) as info:
        k.lower(a.qudits[0], b.qudits[1])
    assert str(info.value) == (
        "k() got qudits of two different quantum systems, both named 'transmon_lattice:4': one "
        "with layout 0..3, the other with layout 2..3; pass handles of one quantum system"
    )


def _controlled(peer_latency_cycles=0):
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1]),
            pulse.Controller(
                drive_lines=[2, 3], readout_lines=[2, 3], peer_latency_cycles=peer_latency_cycles
            ),
        ]
    )


def test_qudits_of_two_devices_that_differ_in_their_control_system_name_the_difference():
    @pulse.kernel
    def k(q0, q1):
        d = get_drive_line(q0)
        drive(d, square(8, 0.1))

    def message(a, b):
        with pytest.raises(pulse.QuantumSystemMismatchError) as info:
            k.lower(a.qudits[0], b.qudits[1])
        return str(info.value)

    bare = pulse.quantum_system("transmon_lattice:4")
    controlled = pulse.quantum_system("transmon_lattice:4", control_system=_controlled())
    head = "k() got qudits of two different quantum systems, both named 'transmon_lattice:4': "
    tail = "; pass handles of one quantum system"
    assert message(controlled, bare) == (
        head + "their control systems differ (one has 2 controllers, the other none)" + tail
    )
    assert message(bare, controlled) == (
        head + "their control systems differ (one has none, the other 2 controllers)" + tail
    )
    slower = pulse.quantum_system("transmon_lattice:4", control_system=_controlled(12))
    assert message(controlled, slower) == (
        head + "their control systems differ (control_system.controllers[1]."
        "peer_latency_cycles is 0 in one and 12 in the other)" + tail
    )
    unstated = pulse.quantum_system("transmon_lattice:4", control_system=_controlled(None))
    assert message(unstated, slower) == (
        head + "their control systems differ (control_system.controllers[1] has no "
        "'peer_latency_cycles' in one)" + tail
    )
    assert message(slower, unstated) == (
        head + "their control systems differ (control_system.controllers[1] has no "
        "'peer_latency_cycles' in the other)" + tail
    )
    q0 = bare.physical_qudits[0]
    detuned = bare.replace(qudits={**bare.physical_qudits, 0: q0.replace(frequency_hz=5.1e9)})
    assert message(bare, detuned) == (
        head + "the same layout, but different qudits, couplings or calibration" + tail
    )


def test_a_kernel_compiled_for_a_system_says_what_another_of_its_name_differs_in():
    @pulse.kernel
    def k(q0):
        drive(get_drive_line(q0), square(8, 0.1))

    bare = pulse.quantum_system("transmon_lattice:4")
    controlled = pulse.quantum_system("transmon_lattice:4", control_system=_controlled())
    with pytest.raises(pulse.QuantumSystemMismatchError) as info:
        pulse.compile(k, quantum_system=controlled).lower(bare.qudits[0])
    assert str(info.value) == (
        "k() is compiled for quantum system 'transmon_lattice:4' and got qudits of another "
        "quantum system of that name: their control systems differ (the system it is compiled "
        "for has 2 controllers, the qudits' system none); take the qudits from the quantum "
        "system it is compiled for (its qudits[i])"
    )
    # As strict as before: the qudits of the system it is compiled for pass.
    pulse.compile(k, quantum_system=controlled).lower(controlled.qudits[0])
    with pytest.raises(pulse.QuantumSystemMismatchError) as info:
        controlled.coupling(bare.qudits[0], controlled.qudits[1])
    assert str(info.value) == (
        f"{bare.qudits[0]!r} is a qudit of another quantum system named "
        "'transmon_lattice:4': their control systems differ (this one has 2 controllers, the "
        "qudit's none); take the qudits from this quantum system (its qudits[i])"
    )
    head = (
        "k() is compiled for quantum system 'transmon_lattice:4' and got qudits of another "
        "quantum system of that name: "
    )
    tail = "; take the qudits from the quantum system it is compiled for (its qudits[i])"
    fewer = pulse.quantum_system("transmon_lattice:4", layout=[0, 1, 2])
    with pytest.raises(pulse.QuantumSystemMismatchError) as info:
        pulse.compile(k, quantum_system=bare).lower(fewer.qudits[0])
    assert str(info.value) == (
        head + "the system it is compiled for with layout 0..3, the qudits' system with "
        "layout 0..2" + tail
    )
    q0 = bare.physical_qudits[0]
    detuned = bare.replace(qudits={**bare.physical_qudits, 0: q0.replace(frequency_hz=5.1e9)})
    with pytest.raises(pulse.QuantumSystemMismatchError) as info:
        pulse.compile(k, quantum_system=bare).lower(detuned.qudits[0])
    assert str(info.value) == (
        head + "the same layout, but different qudits, couplings or calibration" + tail
    )


def test_a_failed_call_names_the_function_and_request():
    error = wire.call_failed("decode", 17, 3)
    assert isinstance(error, pulse.ExecutionError)
    assert str(error) == (
        "classical function 'decode' failed on its host: request 17 was answered with "
        "status 3 (0 means success); see the handler's log"
    )


def test_a_udp_call_without_an_answer_is_a_timeout_and_an_execution_error():
    silent = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    silent.bind(("127.0.0.1", 0))
    host, port = silent.getsockname()

    @pulse.classical.external(max_latency_ns=1)
    def f(bits: pulse.Length[pulse.Bits, 1]) -> None:
        pass

    channel = emulation.UdpChannel((host, port), timeout_s=0.05)
    try:
        with pytest.raises(TimeoutError) as info:
            channel.call(f, wire.encode_request(f, [[1]], 0))
    finally:
        channel.close()
        silent.close()
    assert isinstance(info.value, pulse.ExecutionError)
    assert str(info.value) == (
        f"classical function 'f' got no answer from {host}:{port} within 0.05 s; check "
        "that serve_udp is running there, or raise UdpChannel(timeout_s=...)"
    )


def test_an_unsupported_cast_is_an_internal_error():
    with pytest.raises(pulse.InternalError, match="unsupported symbolic cast to i1; this is a bug"):
        Parameter("x", 0, "f64").cast("i1")


@pytest.fixture(scope="module")
def idle():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        wait(d, 8)

    return k.lower(Q[0])


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["emulate-2.5-InvalidTypeError"])
@pytest.mark.parametrize(
    ("shots_count", "error"),
    [
        (0, pulse.InvalidValueError),
        (-1, pulse.InvalidValueError),
        (2.5, pulse.InvalidTypeError),
        ("ten", pulse.InvalidTypeError),
        (True, pulse.InvalidTypeError),
    ],
)
@pytest.mark.parametrize("run", ["simulate", "emulate"])
def test_shots_is_a_positive_int(idle, run, shots_count, error):
    call = pulse.simulate if run == "simulate" else emulation.emulate
    with pytest.raises(error) as info:
        call(idle, shots_count=shots_count)
    assert str(info.value) == f"shots_count must be a positive int, got {shots_count!r}"


def test_no_shots_is_the_documented_simulate_default(idle):
    assert pulse.simulate(idle, shots_count=None).records is None


@pytest.mark.parametrize(
    ("index", "message"),
    [
        (999, "qudit index 999 is out of range: quantum system 'transmon_surface17' has 17 qudits"),
        (-18, "qudit index -18 is out of range: quantum system 'transmon_surface17' has 17 qudits"),
        ([0, 999], "qudit index 999 is out of range"),
    ],
)
def test_a_qudit_index_past_the_device_says_how_many_qudits_it_has(index, message):
    handles = pulse.quantum_system("transmon_surface17").qudits
    with pytest.raises(pulse.IndexOutOfRangeError, match=message) as info:
        handles[index]
    assert isinstance(info.value, IndexError)
    assert str(info.value).endswith("indexed 0 to 16 (or -17 to -1)")


def test_a_qudit_index_past_a_register_says_how_many_qudits_it_has():
    register = pulse.quantum_system("transmon_surface17").qudits[0:3]
    with pytest.raises(pulse.IndexOutOfRangeError) as info:
        register[5]
    assert str(info.value) == (
        "qudit index 5 is out of range: the register has 3 qudits, indexed 0 to 2 (or -3 to -1)"
    )


@pytest.mark.parametrize(
    ("items", "message"),
    [
        ([1], "a Register holds Qudit handles; item 0 is int"),
        ([Q[0], "q1"], "a Register holds Qudit handles; item 1 is str"),
        (
            Q[0],
            "a Register takes a sequence of Qudit handles, not one Qudit; "
            "pass [q] or take a slice like qs.qudits[i:j]",
        ),
        (5, "a Register takes a sequence of Qudit handles, got int"),
        (None, "a Register takes a sequence of Qudit handles, got NoneType"),
    ],
)
def test_a_register_of_what_is_not_a_qudit_handle_is_refused(items, message):
    with pytest.raises(pulse.InvalidTypeError) as info:
        pulse.Register(items)
    assert str(info.value) == message


@pytest.mark.parametrize(
    ("index", "kind"),
    [
        ("a", "str"),
        (1.0, "float"),
        (None, "NoneType"),
        ([0, "a"], "str"),
        (True, "bool"),
        ([True, 0], "bool"),
    ],
)
def test_a_register_indexed_by_what_is_not_an_index_says_what_it_takes(index, kind):
    handles = pulse.quantum_system("transmon_surface17").qudits
    for indexed in (pulse.Register([handles[0], handles[1]]), handles):
        with pytest.raises(pulse.InvalidTypeError) as info:
            indexed[index]
        expected = f"a register is indexed by an int, a slice or a list of ints, got {kind}"
        if kind == "str":
            expected += "; to find a qudit by its label, use qs.qudit('a')"
        assert str(info.value) == expected


def test_registers_of_a_systems_qudits_index_as_before():
    handles = pulse.quantum_system("transmon_surface17").qudits
    register = handles[0:4]
    assert type(register) is pulse.Register
    assert register == pulse.Register([handles[0], handles[1], handles[2], handles[3]])
    assert handles[[0, 2]] == pulse.Register([handles[0], handles[2]])
    assert register[np.int64(3)] is register[-1] is handles[3]
    assert register[[1, 0]] == handles[[1, 0]]
    assert register[1:] == handles[1:4]
    assert repr(register) == "Register([0, 1, 2, 3])"
