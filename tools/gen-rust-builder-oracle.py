# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trace additional M3 cases in the existing Python frontend."""

from __future__ import annotations

import ast
import json
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import cudaq_pulse as pulse
from cudaq_pulse._idle_windows import Sites
from cudaq_pulse.classical import _unpickled_version
from cudaq_pulse.controller import MoveLine
from cudaq_pulse.kernel.bytecode_bridge import _trace_kernel_with_builder
from cudaq_pulse.kernel.ir_builder import Parameter, larger, rounded_up
from cudaq_pulse.kernel.packed_ir_builder import _WF_CUSTOM, PackedIRBuilder
from cudaq_pulse.ops import expectation
from cudaq_pulse.quantum_systems import PhysicalQudit

from tests.classical.fake_cudaq_qec import qec

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

_enqueue = pulse.classical(qec.enqueue_syndromes)
_enqueue_mapped = pulse.classical(qec.enqueue_syndromes_mapped)
_get = pulse.classical(qec.get_corrections, max_latency_ns=100)
_get_logical = pulse.classical(qec.get_logical_measurements, max_latency_ns=100)
_reset = pulse.classical(qec.reset_decoder)


@pulse.kernel
def decoder_messages(q):
    measurement = readout(get_readout_line(q), square(100, 0.05))
    _enqueue.submit(0, [measurement], 5)
    _enqueue_mapped.submit(1, [measurement, measurement], 4, 9)
    _get.submit(0, 1, False).result(timeout=70 * pulse.ns)
    _get_logical.submit(1, 4, 2, True).result()
    _reset.submit(0)


def photon_number(a):
    return a.conj().T @ a


@pulse.kernel
def expectation_paths(q0, q1):
    d0 = get_drive_line(q0)
    r0 = get_readout_line(q0)
    x = square(12, 0.2)
    drive(d0, x)
    expectation(q0, photon_number)
    expectation((q0, q1), photon_number)
    wait(r0, 2)


@pulse.kernel
def register_placement(head: pulse.Qudit, register: pulse.Register):
    drive(get_drive_line(head), square(24, 0.25))
    for offset, qudit in enumerate(register):
        drive(get_drive_line(qudit), square(40 + 8 * offset, 0.125))


def measure_carrier(qudit):
    acquisition = get_readout_line(qudit)
    return readout(acquisition, square(40, 0.05))


def correct(control):
    drive(control, square(20, 0.5))


@pulse.kernel
def feedback_with_helpers(qudit):
    outcome = measure_carrier(qudit)
    control = get_drive_line(qudit)
    if outcome:
        correct(control)


def fixed_train_amplitude(scale):
    return 0.125 * scale * math.cos(0.0)


@pulse.kernel
def train_with_pure_helper(qudit):
    line = get_drive_line(qudit)
    for _ in range(12):
        drive(line, square(40, fixed_train_amplitude(2.0)))


def train_with_stateful_helper():
    calls = [0]

    def next_amplitude():
        calls[0] += 1
        return calls[0] / 32.0

    @pulse.kernel
    def train(qudit):
        line = get_drive_line(qudit)
        for _ in range(12):
            drive(line, square(40, next_amplitude()))

    return train


def captured_amplitude_oracles(target, qudit):
    amplitude = 0.125

    @pulse.kernel
    def driven(q):
        drive(get_drive_line(q), square(40, amplitude))

    initial = oracle(driven, [qudit], target)
    amplitude = 0.25
    return {
        "captured_amplitude_initial": initial,
        "captured_amplitude_changed": oracle(driven, [qudit], target),
    }


def captured_sequence_oracles(target, qudit):
    config = {"duration": 40, "amplitudes": [0.125, 0.0]}

    @pulse.kernel
    def captured_sequence(q, runtime_gain: float):
        d = get_drive_line(q)
        for amplitude in config["amplitudes"]:
            drive(d, square(config["duration"], amplitude))
        drive(d, square(config["duration"], runtime_gain))

    arguments = [qudit, Parameter("runtime_gain", 0, "f64")]
    initial = oracle(captured_sequence, arguments, target)
    config["amplitudes"][1] = -0.0
    signed_zero = oracle(captured_sequence, arguments, target)
    config["duration"] = 48
    config["amplitudes"][0] = 0.25
    changed = oracle(captured_sequence, arguments, target)
    return {
        "captured_sequence_initial": initial,
        "captured_sequence_signed_zero": signed_zero,
        "captured_sequence_changed": changed,
    }


@pulse.kernel
def numeric_parameter_math(qudit, amplitude: float):
    control = get_drive_line(qudit)
    gain = -(amplitude + 0.125) * 0.5 / 2.0 - 0.0625
    drive(control, square(40, gain))


@pulse.kernel
def specialized_amplitude(qudit, amplitude):
    control = get_drive_line(qudit)
    drive(control, square(40, min(abs(amplitude), 0.5)))


@pulse.kernel
def waveform_shapes(q0):
    d0 = get_drive_line(q0)
    a = gaussian_square(20, 0.2, 2.0, 12)
    b = tanh_ramp(20, 0.1, 3.0)
    c = derivative(wf_mul(a, b))
    d = wf_scale(wf_sub(c, a), 0.5 + 0.125j)
    drive(d0, d)


@pulse.kernel
def waveform_samples_and_tones(q, gain: float):
    d = get_drive_line(q)
    set_frequency(d.tone, 5.01e9)
    gaussian_pulse = gaussian(24, 0.25, 4.0)
    drag_pulse = drag(24, 0.125, 4.0, 0.5)
    drive(d, wf_add(gaussian_pulse, wf_neg(drag_pulse)))
    drive(d, wf_scale(cosine(24, 0.2), -gain))
    drive(d, custom_samples([0.125, 0.25, 0.5, 0.25]))


@pulse.kernel
def baseband_coupling(q):
    flux = get_coupling_line(q)
    d = get_drive_line(q)
    for _ in range(3):
        drive(flux, square(20, 0.25))
        wait(d, 4)
        sync(flux, d)


class ConstantMoveLine(MoveLine):
    def shortest_ns(self, positions, at, moving):
        return 6.0


@pulse.kernel
def motion(q0, q1):
    mover = get_move_line()
    d = get_drive_line(q0)
    move(mover, q1, q0, to=(3, 2))
    sync(mover, d)
    move(mover, q0, q1, to=(0, 1), duration=8)


@pulse.kernel
def invalid_duration():
    square(0, 0.5)


@pulse.kernel
def oversized_samples():
    custom_samples((0.0,) * 253)


@pulse.kernel
def duplicate_carriers(q):
    get_coupling_line(q, q)


@pulse.kernel
def complex_baseband(q):
    drive(get_coupling_line(q), wf_neg(square(20, 0.25 + 0.125j)))


@pulse.classical(min_latency_ns=60.0, nominal_latency_ns=80.0, max_latency_ns=100.0)
def score(syndrome: pulse.Bits, scale: float) -> float:
    return float(syndrome[0]) * scale


@pulse.kernel
def classical_answer(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    measurement = readout(r, square(40, 0.05))
    call = score.submit([measurement], 0.5)
    answer = call.result()
    if answer > 0.25:
        drive(d, square(20, 0.2))


@pulse.classical(max_latency_ns=100.0)
def flip(outcomes: pulse.Bits) -> pulse.Bits:
    return [outcome ^ 1 for outcome in outcomes]


@pulse.classical.external(max_latency_ns=80.0)
def external_pair(
    bits: pulse.Length[pulse.Bits, 1], counts: pulse.Length[list[int], 2]
) -> tuple[float, pulse.Length[pulse.Bits, 1]]:
    return float(), bits


@pulse.kernel
def classical_signatures(q, wrong_length):
    r = get_readout_line(q)
    probe = square(40, 0.05)
    first = readout(r, probe)
    second = readout(r, probe)
    third = readout(r, probe)
    flip.submit([first])
    flip.submit([first, second, third]).result()
    if wrong_length:
        external_pair.submit([first, second], [7, 11]).result()
    else:
        external_pair.submit([first], [7, 11]).result()


@pulse.kernel
def selected_amplitude(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    measurement = readout(r, square(40, 0.05))
    amplitude = 0.3 if measurement else 0.1
    drive(d, square(20, amplitude))


@pulse.kernel
def joined_amplitude(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    measurement = readout(r, square(40, 0.05))
    if measurement:
        amplitude = 0.3
    else:
        amplitude = 0.1
    drive(d, square(20, amplitude))


@pulse.kernel
def joined_amplitude_and_phase(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    measurement = readout(r, square(40, 0.05))
    if measurement:
        amplitude, phase = 0.3, 0.25
    else:
        amplitude, phase = 0.1, 0.125
    set_phase(d.tone, phase)
    drive(d, square(20, amplitude))


@pulse.kernel
def match_chosen(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    probe = square(40, 0.05)
    first = readout(r, probe)
    second = readout(r, probe)
    low = 1 if first else 0
    high = 2 if second else 0
    match low + high:
        case 1 | 2:
            drive(d, square(20, 0.25))
        case 2 | 3:
            wait(d, 20)
        case _:
            drive(d, square(20, 0.125))


@pulse.kernel
def host_iteration(q, early):
    d = get_drive_line(q)
    amplitudes = {"a": 0.125, "b": 0.25, "c": 0.375, "d": 0.5}
    durations = [20, 40, 60, 80]
    for index, (duration, amplitude) in enumerate(
        zip(reversed(durations), amplitudes.values(), strict=True)
    ):
        if index == 1:
            continue
        if early and index == 3:
            break
        drive(d, square(duration, amplitude))
    else:
        wait(d, 12)


@pulse.kernel
def host_comprehension(q):
    d = get_drive_line(q)
    first, *remaining = [cycles * 2 for cycles in (10, 20, 30, 40) if cycles > 10]
    remaining[1:] = [90, 100]
    for duration in (first, *remaining):
        drive(d, square(duration, 0.25))


@pulse.kernel
def tracing_assertion(q, duration):
    assert duration >= 20, f"{duration} cycles, need 20"
    drive(get_drive_line(q), square(duration, 0.25))


@pulse.kernel
def nested_sync(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    r0 = get_readout_line(q0)
    wait(d1, 12)
    sync(([d0, (d1,)],), [r0])
    sync((d0,))
    drive(d0, square(20, 0.25))


@pulse.kernel
def runtime_lengths(q, length: float):
    d = get_drive_line(q)
    wait(d, length + 3.0, bounds=(2, 48))
    drive(d, square(length * 2.0, 0.25))


@pulse.kernel
def arm_local_lines(q0, q1, q2):
    r = get_readout_line(q0)
    measured = readout(r, square(40, 0.05))
    common = get_drive_line(q1)
    if measured:
        set_phase(common.tone, 0.25)
        drive(common, square(20, 0.25))
        spare = get_drive_line(q2)
        drive(spare, square(20, 0.0625))
    else:
        shift_frequency(common.tone, 1e6)
        wait(common, 20)
    drive(common, square(20, 0.125))


@pulse.kernel
def line_containers(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    lines = [d0]
    lines.append(d1)
    first = lines.pop(0)
    drive(first, square(20, 0.25))
    lines.insert(0, first)
    shift_phase(lines[0].tone, 0.25)
    drive(lines[0], square(20, 0.125))
    del lines[0]
    drive(lines[0], square(20, 0.375))


@pulse.kernel
def time_arithmetic(q):
    length = (10 * pulse.ns + 0.05 * pulse.us - 10 * pulse.ns) / 2
    d = get_drive_line(q)
    drive(d, square(length, 0.25))


@pulse.kernel
def chosen_numeric_outcomes(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    first = readout(r, square(40, 0.05))
    second = readout(r, square(40, 0.06))
    low = 0.25 if first else 0.125
    high = 0.5 if second else 0.25
    amplitude = (low + high) * 0.5
    drive(d, square(20, amplitude))
    if amplitude in (0.25, 0.3125):
        drive(d, square(20, 0.2))
    else:
        drive(d, square(20, 0.4))


@pulse.kernel
def oracle_measure(amplitude: float, q: pulse.Qudit):
    return readout(get_readout_line(q), square(40, amplitude))


@pulse.kernel
def definition_call(q, amplitude: float):
    d = get_drive_line(q)
    outcome = call("oracle_measure", q, amplitude=amplitude)
    if outcome:
        drive(d, square(20, 0.25))


@pulse.kernel
def loop_leave(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(3):
        measured = readout(r, square(40, 0.05))
        if not measured:
            break
        drive(d, square(20, 0.2))
        sync(d, r)


@pulse.kernel
def aliased_condition(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    first = readout(r, square(40, 0.05))
    saved = first
    for _ in range(3):
        first = readout(r, square(40, 0.05))
        if saved:
            drive(d, square(20, 0.2))
    if first:
        drive(d, square(20, 0.3))


def unreachable_arm():
    raise AssertionError("a settled condition reached the wrong arm")


@pulse.kernel
def settled_arms(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    first = readout(r, square(40, 0.05))
    second = readout(r, square(40, 0.06))
    if first:
        if first:
            drive(d, square(20, 0.1))
        else:
            unreachable_arm()
        if second:
            drive(d, square(20, 0.2))
        elif first and not second:
            drive(d, square(20, 0.3))
        elif first:
            unreachable_arm()
        else:
            unreachable_arm()
    elif first:
        unreachable_arm()
    else:
        drive(d, square(20, 0.4))
    if first:
        drive(d, square(20, 0.5))
    if first:
        drive(d, square(20, 0.6))


@pulse.kernel
def boolean_conditions(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    first = readout(r, square(40, 0.05))
    second = readout(r, square(40, 0.06))
    if first and not second:
        drive(d, square(20, 0.1))
    if not first or second:
        drive(d, square(20, 0.2))
    both = all([first, not second])
    if both:
        if first:
            if not second:
                drive(d, square(20, 0.3))
        if not both:
            unreachable_arm()
    if both:
        drive(d, square(20, 0.4))
    if any([first, second]):
        drive(d, square(20, 0.5))
    if (not first) & (not second):
        drive(d, square(20, 0.6))
    if (not first) | (not second):
        drive(d, square(20, 0.7))
    if (not first) ^ (not second):
        drive(d, square(20, 0.8))


@pulse.classical(max_latency_ns=100.0)
def report_bit(bits: pulse.Bits) -> bool:
    return bool(bits[0])


@pulse.kernel
def measurement_parity(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    first = readout(r, square(40, 0.05))
    second = readout(r, square(40, 0.06))
    if first != second:
        drive(d, square(20, 0.5))


@pulse.kernel
def negated_classical_bit(qudit):
    control = get_drive_line(qudit)
    acquisition = get_readout_line(qudit)
    outcome = readout(acquisition, square(40, 0.05))
    answer = report_bit.submit([outcome]).result()
    if not answer:
        drive(control, square(20, 0.4))


@pulse.kernel
def classical_boolean_conditions(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    first = readout(r, square(40, 0.05))
    second = readout(r, square(40, 0.06))
    a = report_bit.submit([first]).result()
    b = report_bit.submit([second]).result()
    match = (a & (not b)) ^ (a | b)
    if match:
        drive(d, square(20, 0.2))
    if all([a, b]):
        drive(d, square(20, 0.3))
    if first and b:
        drive(d, square(20, 0.4))


@pulse.kernel
def boolean_outcome_limit(q):
    r = get_readout_line(q)
    values = [readout(r, square(40, 0.05)) for _ in range(7)]
    parity = False
    for value in values:
        parity = parity ^ (not value)
    if parity:
        wait(r, 4)


@pulse.kernel
def retune_and_wait(q, gap: float):
    line = get_drive_line(q)
    set_phase(line.tone, 0.25)
    set_frequency(line.tone, 5.05e9)
    wait(line, gap, bounds=(0, 40))
    drive(line, square(20, 0.2))


@pulse.kernel(schedule="asap")
def scheduled_probe(line):
    pulse_window = probe(line, square(80, 0.05))
    acquire(pulse_window, 12, square(48, 1.0), ((0.1, 0.2, 0.3), (0.4, 0.5, 0.6)))


@pulse.kernel
def probe_block(q):
    line = get_readout_line(q)
    scheduled_probe(line)


@pulse.kernel
def explicit_probe_tone(q0, q1):
    line = get_readout_line(q0)
    shared = get_readout_line(q1)
    signal = probe(line, square(60, 0.03), tone=shared.tone)
    acquire(signal, 8, square(40, 1.0), ((0.1, 0.2, 0.3), (0.4, 0.5, 0.6)))


@pulse.kernel
def alternate_transition(q):
    line = get_drive_line(q)
    drive(line, square(20, 0.2), tone=line.tones[(1, 2)])


@pulse.kernel
def numbered_sites(q):
    d = get_drive_line(q)
    drive(d, square(20, 0.25))
    wait(d, 4)
    shift_phase(d.tone, 0.5)


@pulse.kernel
def rotated_calibrations(q):
    d = get_drive_line(q)
    drive(d, d.get_calibration(pulse.gates.Y))
    drive(d, d.get_calibration(pulse.gates.S))


def oracle(kernel, args, target, max_cycles=None, controller=None, sites=False, loop_exit=False):
    fn = kernel.__wrapped__
    builder = PackedIRBuilder(name=fn.__name__, clock_ghz=target.clock_ghz)
    builder.line_tones = target._line_tones
    builder.unroll_threshold = 0
    if controller is not None:
        builder.machine = SimpleNamespace(controller=controller)
    if sites:
        builder.tracer = Sites().attach(builder, None)
    if loop_exit:
        builder.keeps_left_loops = True
    if max_cycles is not None:
        builder.limit_cycles(max_cycles)
    try:
        _trace_kernel_with_builder(fn, builder, args)
    except pulse.CompilationError as error:
        return {"error": {"code": str(error.code), "kind": type(error).__name__}}
    return {
        "packed_words": list(builder.get_buffer()),
        "qudit_count": builder.qudit_count,
        "op_count": builder.op_count,
    }


def declaration_oracle(function, link):
    builder = PackedIRBuilder(name="declare")
    builder.machine = SimpleNamespace(controller=None, _system=None, link_id=lambda _: link)
    builder.classical_function(function)
    return {
        "packed_words": list(builder.get_buffer()),
        "qudit_count": builder.qudit_count,
        "op_count": builder.op_count,
    }


def legacy_callback_oracle():
    # Python's current authoring path samples callbacks. This record is for
    # older packed programs and names a callback symbol in the native IR.
    builder = PackedIRBuilder(name="callback")
    name = b"legacy_envelope"
    builder._record(_WF_CUSTOM, [0, 12, len(name), *struct.unpack("=2q", name.ljust(16, b"\0"))])
    return {"packed_words": list(builder.get_buffer()), "qudit_count": 0, "op_count": 1}


def from_tutorial(filename, name, bindings=None):
    script = REPO / "docs/tutorials/scripts" / filename
    module = ast.parse(script.read_text(encoding="utf-8"))
    function = next(
        node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == name
    )
    namespace = {"pulse": pulse, **(bindings or {})}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(script), "exec"), namespace)
    return namespace[name]


def tutorial_oracles(target, one_clock_target):
    flip_all = from_tutorial("several_qubits-transmons.py", "flip_all")
    active_reset = from_tutorial("measure_and_react-transmons.py", "active_reset")
    controller = from_tutorial("kernel_to_controller.py", "drive_and_measure")
    detune = from_tutorial("coupling_lines-transmons.py", "detuned_ramsey")
    qudit = target.qudit("Z2")
    rate = (math.pi / 2) / 20 / target.drive_amplitude_scale(qudit.index)
    globals_for_rounds = {"turn_ns": 20, "probe_ns": 400, "probe_amplitude": 0.05, "rate": rate}
    rounds = from_tutorial("many_rounds-transmons.py", "rounds", globals_for_rounds)
    sys.path.insert(0, str(REPO / "examples/isa_lowering"))
    from toy_isa import toy_qpu

    toy = toy_qpu()
    flip_other = from_tutorial("isa_limits.py", "flip_other")
    round_oracle = oracle(rounds, [qudit], target)
    round_oracle["rate"] = rate
    return {
        "several_qubits": oracle(flip_all, [target.qudits[0:3]], target),
        "measure_and_react": oracle(active_reset, [target.qudits[0]], target),
        "many_rounds": round_oracle,
        "kernel_to_controller": oracle(controller, [one_clock_target.qudits[0]], one_clock_target),
        "isa_limits": oracle(flip_other, [toy.qudits[0], toy.qudits[2]], toy),
        "coupling_lines_transmons": oracle(detune, [qudit, Parameter("flux", 0, "f64")], target),
        "rotated_calibrations": oracle(rotated_calibrations, [target.qudits[0]], target),
    }


def main():
    rabi = from_tutorial("first_pulse_program-transmons.py", "rabi")
    hold = from_tutorial("coupling_lines-cat-qubits.py", "hold")
    decode = from_tutorial("classical_calls.py", "decode")
    namespace = {"pulse": pulse}
    timing_source = """@pulse.kernel
def timed_period(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    x = square(40, 0.1)
    for _ in range(3):
        drive(d0, x)
        sync(d0, d1)
        pulse.round_period(60)
"""
    exec(compile(timing_source, "m3_builder_oracle.py", "exec"), namespace)
    target = pulse.quantum_system("transmon_surface17")
    head = target.qudits[0]
    register = target.qudits[[3, 1]]
    slot_head = pulse.Qudit(target, -1, head.logical)
    slot_register = pulse.Register(
        [pulse.Qudit(target, -2 - slot, qudit.logical) for slot, qudit in enumerate(register)]
    )
    target_with_definition = target.replace(mlir_definitions={"oracle_measure": oracle_measure})
    cat_target = pulse.quantum_system("cat_chain:2")
    sites = [(float(i), 0.0) for i in range(4)]
    move_target = pulse.quantum_system(
        name="m3-motion-oracle",
        qudits={
            i: PhysicalQudit(i, 5e9 + i * 1e8, 50.0, 30.0, anharmonicity_hz=-3e8, site=i)
            for i in range(2)
        },
        clock_ghz=1.0,
        sites=sites,
    )
    move_box = pulse.Controller(move_lines=[ConstantMoveLine()])
    cases = {
        "first_pulse_transmons": oracle(
            rabi, [target.qudits[0], Parameter("amplitude", 0, "f64")], target
        ),
        "expectation_paths": oracle(expectation_paths, list(target.qudits[:2]), target),
        "feedback_with_helpers": oracle(feedback_with_helpers, [head], target),
        "train_with_pure_helper": oracle(train_with_pure_helper, [head], target),
        "train_with_stateful_helper": oracle(train_with_stateful_helper(), [head], target),
        "numeric_parameter_math": oracle(
            numeric_parameter_math, [head, Parameter("amplitude", 0, "f64")], target
        ),
        "specialized_amplitude": oracle(specialized_amplitude, [head, -0.25], target),
        **captured_amplitude_oracles(target, head),
        **captured_sequence_oracles(target, head),
        "register_physical": oracle(register_placement, [head, register], target),
        "register_runtime": oracle(register_placement, [slot_head, slot_register], target),
        "waveform_shapes": oracle(waveform_shapes, [target.qudits[0]], target),
        "waveform_samples_and_tones": oracle(
            waveform_samples_and_tones, [target.qudits[0], Parameter("gain", 0, "f64")], target
        ),
        "timed_period": oracle(
            namespace["timed_period"], list(target.qudits[:2]), target, max_cycles=120
        ),
        "baseband_coupling": oracle(
            baseband_coupling, [target.qudit("Z2")], target, max_cycles=120
        ),
        "coupling_lines_cat_qubits": oracle(
            hold,
            [cat_target.qudit("C0"), cat_target.qudit("B0"), Parameter("pump", 0, "f64")],
            cat_target,
        ),
        "motion": oracle(motion, list(move_target.qudits), move_target, controller=move_box),
        "invalid_duration": oracle(invalid_duration, [], target),
        "oversized_samples": oracle(oversized_samples, [], target),
        "duplicate_carriers": oracle(duplicate_carriers, [target.qudit("Z2")], target),
        "complex_baseband": oracle(complex_baseband, [target.qudit("Z2")], target),
        "classical_calls_declaration": declaration_oracle(_unpickled_version(decode, 1), 0),
        "classical_answer": oracle(classical_answer, [target.qudits[0]], target),
        "classical_signatures": oracle(classical_signatures, [head, False], target),
        "classical_signature_wrong_length": oracle(classical_signatures, [head, True], target),
        "decoder_messages": oracle(decoder_messages, [target.qudits[0]], target),
        "selected_amplitude": oracle(selected_amplitude, [target.qudits[0]], target),
        "joined_amplitude": oracle(joined_amplitude, [target.qudits[0]], target),
        "joined_amplitude_and_phase": oracle(
            joined_amplitude_and_phase, [target.qudits[0]], target
        ),
        "match_chosen": oracle(match_chosen, [target.qudits[0]], target),
        "host_iteration_complete": oracle(host_iteration, [target.qudits[0], False], target),
        "host_iteration_break": oracle(host_iteration, [target.qudits[0], True], target),
        "host_comprehension": oracle(host_comprehension, [target.qudits[0]], target),
        "tracing_assertion_passes": oracle(tracing_assertion, [target.qudits[0], 40], target),
        "tracing_assertion_fails": oracle(tracing_assertion, [target.qudits[0], 10], target),
        "nested_sync": oracle(nested_sync, list(target.qudits[:2]), target),
        "runtime_lengths": oracle(
            runtime_lengths, [target.qudits[0], Parameter("length", 0, "f64")], target
        ),
        "arm_local_lines": oracle(arm_local_lines, list(target.qudits[:3]), target),
        "line_containers": oracle(line_containers, list(target.qudits[:2]), target),
        "time_arithmetic": oracle(time_arithmetic, [target.qudits[0]], target),
        "chosen_numeric_outcomes": oracle(chosen_numeric_outcomes, [target.qudits[0]], target),
        "definition_call": {
            **oracle(
                definition_call,
                [target_with_definition.qudits[0], Parameter("amplitude", 0, "f64")],
                target_with_definition,
            ),
            "calibration_definitions": dict(target_with_definition.mlir_definitions),
        },
        "loop_leave": oracle(loop_leave, [target.qudits[0]], target, loop_exit=True),
        "aliased_condition": oracle(aliased_condition, [target.qudits[0]], target),
        "settled_arms": oracle(settled_arms, [target.qudits[0]], target),
        "boolean_conditions": oracle(boolean_conditions, [target.qudits[0]], target),
        "measurement_parity": oracle(measurement_parity, [target.qudits[0]], target),
        "boolean_outcome_limit": oracle(boolean_outcome_limit, [target.qudits[0]], target),
        "classical_boolean_conditions": oracle(
            classical_boolean_conditions, [target.qudits[0]], target
        ),
        "negated_classical_bit": oracle(negated_classical_bit, [target.qudits[0]], target),
        "retune_and_wait": oracle(
            retune_and_wait,
            [target.qudits[0], larger(rounded_up(Parameter("gap", 0, "f64")), 1.0)],
            target,
        ),
        "probe_block": oracle(probe_block, [target.qudits[0]], target),
        "explicit_probe_tone": oracle(explicit_probe_tone, list(target.qudits[:2]), target),
        "alternate_transition": oracle(alternate_transition, [target.qudits[0]], target),
        "numbered_sites": oracle(numbered_sites, [target.qudits[0]], target, sites=True),
        "legacy_callback": legacy_callback_oracle(),
        **tutorial_oracles(target, move_target),
    }
    path = REPO / "rust/cudaq-pulse/tests/builder_oracle.json"
    path.write_text(json.dumps(cases, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
