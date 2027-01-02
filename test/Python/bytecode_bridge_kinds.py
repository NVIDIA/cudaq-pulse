# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels traced by the bytecode capture backend: the kinds of their ops,
# one a line. Replaces, from tests/kernel/test_bytecode_bridge.py:
#   TestBasicCompilation::test_drive_kernel
#   TestBasicCompilation::test_pulse_helpers_are_inlined
#   TestWaveforms::test_cosine
#   TestForLoop::test_for_range_emits_scf
#   TestForLoop::test_for_loop_with_yield
#   TestForLoop::test_numpy_methods_that_only_read_stay_rolled
#   TestForLoop::test_an_augmented_assignment_the_trace_skips_stays_rolled
#   TestForLoop::test_calls_that_change_nothing_stay_rolled
#   TestForLoop::test_list_mutation_in_loop_unrolls
#   TestForLoop::test_break_in_loop_unrolls
#   TestForLoop::test_nested_rolled_loops
#   TestForLoop::test_conditional_chain_inside_unrolled_loop
#   TestQuditAlloc::test_attribute_style_op
#   TestSourceless::test_exec_compiled_function
#   TestDecoratorIntegration::test_kernel_decorator_uses_bytecode

import math
import sys
from pathlib import Path

import cudaq_pulse
import numpy as np
from cudaq_pulse.kernel.bytecode_bridge import compile_kernel_bytecode
from cudaq_pulse.kernel.decorator import kernel
from cudaq_pulse.ops import (
    cosine,
    drive,
    gaussian,
    get_drive_line,
    get_readout_line,
    readout,
    square,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402
from tests._ir import python_ir  # noqa: E402


def case(name, ir):
    """The kinds of *ir*'s ops, one a line, then an end mark."""
    print(f"// CASE: {name}")
    for op in ir.ops:
        print(op.kind)
    print("// END")


def show(name, text):
    print(f"// CASE: {name}")
    print(text)


def _rolled(fn):
    return compile_kernel_bytecode(fn, unroll_threshold=0)


def _helper_waveform():
    return gaussian(32, 0.2, 8.0)


def _helper_drive(line, waveform):
    drive(line, waveform)


# test_drive_kernel
def drive_test(q0):
    d0 = get_drive_line(q0)
    wf = gaussian(40, 0.3, 10.0)
    drive(d0, wf)


case("drive_kernel", compile_kernel_bytecode(drive_test)(Q[0]))
# CHECK-LABEL: // CASE: drive_kernel{{$}}
# CHECK-NEXT:  {{^}}pulse.qudit_arg{{$}}
# CHECK-NEXT:  {{^}}pulse.get_drive_line{{$}}
# CHECK-NEXT:  {{^}}pulse.gaussian{{$}}
# CHECK-NEXT:  {{^}}pulse.drive{{$}}
# CHECK-NEXT:  {{^}}// END{{$}}


# test_pulse_helpers_are_inlined
def helper_kernel(q0):
    d0 = get_drive_line(q0)
    wf = _helper_waveform()
    _helper_drive(d0, wf)


case("helpers_inlined", compile_kernel_bytecode(helper_kernel)(Q[0]))
# CHECK-LABEL: // CASE: helpers_inlined{{$}}
# CHECK-NEXT:  {{^}}pulse.qudit_arg{{$}}
# CHECK-NEXT:  {{^}}pulse.get_drive_line{{$}}
# CHECK-NEXT:  {{^}}pulse.gaussian{{$}}
# CHECK-NEXT:  {{^}}pulse.drive{{$}}
# CHECK-NEXT:  {{^}}// END{{$}}


# test_cosine
def wf_test(q0):
    d0 = get_drive_line(q0)
    wf = cosine(100, 0.5)
    drive(d0, wf)


case("cosine", compile_kernel_bytecode(wf_test)(Q[0]))
# CHECK-LABEL: // CASE: cosine{{$}}
# CHECK:       {{^}}pulse.cosine{{$}}


# test_for_range_emits_scf
def range_loop(q0):
    d0 = get_drive_line(q0)
    wf = gaussian(40, 0.3, 10.0)
    for i in range(5):  # noqa: B007
        drive(d0, wf)


ir = _rolled(range_loop)(Q[0])
case("for_range_drives", ir)
case("for_range_end", ir)
# CHECK-LABEL: // CASE: for_range_drives{{$}}
# CHECK:       {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}
# CHECK-LABEL: // CASE: for_range_end{{$}}
# CHECK:       {{^}}scf.for_end{{$}}


# test_for_loop_with_yield
def loop_yield(q0):
    d0 = get_drive_line(q0)
    wf = gaussian(40, 0.3, 10.0)
    for i in range(3):  # noqa: B007
        drive(d0, wf)


ir = _rolled(loop_yield)(Q[0])
show("for_yield_last", f"last: {ir.ops[-1].kind}")
# CHECK-LABEL: // CASE: for_yield_last{{$}}
# CHECK-NEXT:  {{^}}last: scf.for_end{{$}}


def squares(ir):
    return [op.attrs["amplitude"] for op in ir.ops if op.kind == "pulse.square"]


# test_numpy_methods_that_only_read_stay_rolled
def numpy_loop(q0):
    d0 = get_drive_line(q0)
    amp = np.float64(0.25)
    amps = np.array([0.125, 0.125])
    for _ in range(3):
        drive(d0, square(10, amp.item() + float(amps.sum())))


ir = _rolled(numpy_loop)(Q[0])
case("numpy_loops", ir)
show("numpy_amplitudes", f"square amplitudes: {squares(ir)!r}")
# CHECK-LABEL: // CASE: numpy_loops{{$}}
# CHECK:       {{^}}scf.for{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: numpy_amplitudes{{$}}
# CHECK-NEXT:  {{^}}square amplitudes: [0.5]{{$}}


# test_an_augmented_assignment_the_trace_skips_stays_rolled
def skipped_count():
    counting = False

    def loop_test(q0):
        d0 = get_drive_line(q0)
        count = 0
        for _ in range(3):
            if counting:
                count += 1
            drive(d0, square(10, 0.25))

    return loop_test


case("augmented_loops", _rolled(skipped_count())(Q[0]))
# CHECK-LABEL: // CASE: augmented_loops{{$}}
# CHECK:       {{^}}scf.for{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}


# test_calls_that_change_nothing_stay_rolled
def unchanged_calls(q0):
    d0 = get_drive_line(q0)
    amps = [0.25, 0.5]
    for _ in range(3):
        pair = dict(zip(("a", "b"), iter(amps), strict=True))
        drive(d0, square(10, max(pair.values()) * float(np.sqrt(math.cos(0.0)))))


ir = _rolled(unchanged_calls)(Q[0])
case("calls_loops", ir)
show("calls_amplitudes", f"square amplitudes: {squares(ir)!r}")
# CHECK-LABEL: // CASE: calls_loops{{$}}
# CHECK:       {{^}}scf.for{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: calls_amplitudes{{$}}
# CHECK-NEXT:  {{^}}square amplitudes: [0.5]{{$}}


# An iterator the body makes itself keeps the loop, also read in an arm.
def iterator_of_the_body(q0):
    d0 = get_drive_line(q0)
    r0 = get_readout_line(q0)
    for _ in range(3):
        amps = iter([0.25, 0.5])
        if readout(r0, square(40, 0.1)):
            for amp in amps:
                drive(d0, square(10, amp))


ir = _rolled(iterator_of_the_body)(Q[0])
case("iterator_loops", ir)
case("iterator_drives", ir)
# CHECK-LABEL: // CASE: iterator_loops{{$}}
# CHECK:       {{^}}scf.for{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: iterator_drives{{$}}
# CHECK-COUNT-2: {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}


# test_list_mutation_in_loop_unrolls
def list_mutation(q0):
    d0 = get_drive_line(q0)
    waves = []
    for _ in range(3):
        waves.append(square(10, 0.1))
    for w in range(len(waves)):
        drive(d0, waves[w])


ir = _rolled(list_mutation)(Q[0])
case("mutation_squares", ir)
case("mutation_drives", ir)
case("mutation_no_loop", ir)
# CHECK-LABEL: // CASE: mutation_squares{{$}}
# CHECK-COUNT-3: {{^}}pulse.square{{$}}
# CHECK-NOT:   {{^}}pulse.square{{$}}
# CHECK-LABEL: // CASE: mutation_drives{{$}}
# CHECK-COUNT-3: {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}
# CHECK-LABEL: // CASE: mutation_no_loop{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}


# test_break_in_loop_unrolls
def with_break(q0):
    d0 = get_drive_line(q0)
    for _ in range(4):
        drive(d0, square(10, 0.1))
        break


ir = _rolled(with_break)(Q[0])
case("break_drives", ir)
case("break_no_loop", ir)
# CHECK-LABEL: // CASE: break_drives{{$}}
# CHECK:       {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}
# CHECK-LABEL: // CASE: break_no_loop{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}


# test_nested_rolled_loops
def nested(q0):
    d0 = get_drive_line(q0)
    x = square(10, 0.1)
    for _ in range(3):
        for _ in range(4):
            drive(d0, x)


ir = _rolled(nested)(Q[0])
case("nested_loops", ir)
case("nested_drives", ir)
show("nested_bounds", f"loop bounds: {[op.attrs['ub'] for op in ir.ops if op.kind == 'scf.for']!r}")
# CHECK-LABEL: // CASE: nested_loops{{$}}
# CHECK-COUNT-2: {{^}}scf.for{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: nested_drives{{$}}
# CHECK:       {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}
# CHECK-LABEL: // CASE: nested_bounds{{$}}
# CHECK-NEXT:  {{^}}loop bounds: [3, 4]{{$}}


# test_conditional_chain_inside_unrolled_loop
def chain(q0):
    d0 = get_drive_line(q0)
    x = square(10, 0.1)
    for r in range(4):
        if 0 < r and r < 3:
            drive(d0, x)


case("chain_drives", _rolled(chain)(Q[0]))
# CHECK-LABEL: // CASE: chain_drives{{$}}
# CHECK-COUNT-2: {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}


# test_attribute_style_op
def attr_alloc(q):
    _d0 = cudaq_pulse.ops.get_drive_line(q)


ir = compile_kernel_bytecode(attr_alloc)(Q[0])
case("attribute_qudit", ir)
case("attribute_line", ir)
# CHECK-LABEL: // CASE: attribute_qudit{{$}}
# CHECK:       {{^}}pulse.qudit_arg{{$}}
# CHECK-LABEL: // CASE: attribute_line{{$}}
# CHECK:       {{^}}pulse.get_drive_line{{$}}


# test_exec_compiled_function
code = compile("def f(q0):\n d0 = get_drive_line(q0)\n", "<test>", "exec")
ns = {"get_drive_line": get_drive_line}
exec(code, ns)
case("sourceless", compile_kernel_bytecode(ns["f"])(Q[0]))
# CHECK-LABEL: // CASE: sourceless{{$}}
# CHECK:       {{^}}pulse.get_drive_line{{$}}


# test_kernel_decorator_uses_bytecode
@kernel
def my_kernel(q0):
    d0 = get_drive_line(q0)
    wf = gaussian(40, 0.3, 10.0)
    drive(d0, wf)


case("decorated", python_ir(my_kernel, Q[0]))
# CHECK-LABEL: // CASE: decorated{{$}}
# CHECK:       {{^}}pulse.drive{{$}}
