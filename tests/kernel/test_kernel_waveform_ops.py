# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The kernel ops of the waveform derivative, complex factors and
acquisitions: ``derivative(w)``, a complex ``wf_scale`` and the operators on
waveforms, ``probe(readout_line, w)`` and ``acquire(probe, offset, weights,
levels)``. Each traces to the MLIR op an MLIR definition writes, so a kernel
and the same program written as MLIR compile to the same bytes.
"""

from __future__ import annotations

import json

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import CompilationError, Controller, ControlSystem
from cudaq_pulse.controller import sample_waveform
from cudaq_pulse.quantum_systems import PhysicalQudit

D = "!pulse.drive_line, !pulse.tone"
R = "!pulse.readout_line, !pulse.tone"
N = 40


def system():
    controller = Controller(drive_lines=[0], readout_lines=[0])
    return pulse.quantum_system(
        name="kernel_ops",
        qudits={0: PhysicalQudit(0, 4.6e9, 40.0, 20.0, anharmonicity_hz=-2e8)},
        control_system=ControlSystem(controllers=[controller]),
    )


QS = system()
Q = QS.qudits[0]


def lowered(kernel, *args):
    return pulse.compile(kernel, quantum_system=QS).lower(Q, *args)


def loaded(text: str, values: dict):
    # A kernel's default schedule.
    return pulse.load(text, entry="main", qudits=[Q], values=values, schedule="alap")


def body(program) -> str:
    """The program's MLIR without the module's name, the kernel's."""
    return program.mlir().split("\n", 1)[1]


def same_bytes(a: dict, b: dict) -> bool:
    return json.dumps(a, sort_keys=True).encode() == json.dumps(b, sort_keys=True).encode()


def drive_waveform(program) -> dict:
    (event,) = [e for e in program.export_to_controller()["events"] if e["kind"] == "drive"]
    return event["waveform"]


# ── derivative and complex factors ──────────────────────────────────────

DRAG_X90 = f"""
module attributes {{pulse.param_names = ["amp", "beta"]}} {{
  func.func @main(%amp: f64, %beta: f64, %q: !pulse.qudit) {{
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({D})
    %n = arith.constant {N} : i64
    %one = arith.constant 1.0 : f64
    %zero = arith.constant 0.0 : f64
    %c = pulse.cosine %n, %one : i64, f64 -> !pulse.waveform
    %wi = pulse.scale %c, %amp : !pulse.waveform, f64 -> !pulse.waveform
    %dc = pulse.derivative %c : !pulse.waveform
    %ib = complex.create %zero, %beta : complex<f64>
    %wq = pulse.scale %dc, %ib : !pulse.waveform, complex<f64> -> !pulse.waveform
    %w = pulse.add %wi, %wq : !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {D}
    return
  }}
}}
"""
VALUES = {"amp": 0.21, "beta": -1.7}


@pulse.kernel
def drag_x90(qudit, amp: float, beta: float):
    drive_line = get_drive_line(qudit)
    envelope = cosine(40, 1.0)
    drive(drive_line, amp * envelope + 1j * beta * derivative(envelope))


@pulse.kernel
def drag_x90_by_functions(qudit, amp: float, beta: float):
    drive_line = get_drive_line(qudit)
    envelope = cosine(40, 1.0)
    drive(drive_line, wf_add(wf_scale(envelope, amp), wf_scale(derivative(envelope), 1j * beta)))


def test_a_drag_x90_from_derivative_is_the_mlir_definition_byte_for_byte():
    kernel = lowered(drag_x90, VALUES["amp"], VALUES["beta"])
    written = loaded(DRAG_X90, VALUES)
    assert same_bytes(kernel.export_to_controller(), written.export_to_controller())
    functions = lowered(drag_x90_by_functions, VALUES["amp"], VALUES["beta"])
    assert body(functions) == body(kernel)
    assert "pulse.derivative" in kernel.mlir() and "complex.create" in kernel.mlir()


def test_the_drag_x90_samples_as_amp_times_the_cosine_plus_i_beta_times_its_slope():
    samples = sample_waveform(drive_waveform(lowered(drag_x90, 0.21, -1.7)), N, at=0.5)
    cosine = sample_waveform(drive_waveform(lowered(drag_x90, 1.0, 0.0)), N, at=0.5)
    slope = sample_waveform(drive_waveform(lowered(drag_x90, 0.0, 1.0)), N, at=0.5)
    assert np.abs(cosine.imag).max() == 0.0 and np.abs(slope.real).max() == 0.0
    assert np.allclose(samples, 0.21 * cosine.real - 1.7j * slope.imag, rtol=0, atol=1e-15)
    # The slope of the raised cosine 1/2 (1 - cos(2 pi t / N)), per cycle.
    t = np.arange(N) + 0.5
    assert np.allclose(slope.imag, np.pi / N * np.sin(2 * np.pi * t / N), rtol=0, atol=1e-15)


def test_a_rebound_factor_is_a_fresh_compile():
    kernel = lowered(drag_x90, 0.21, -1.7)
    again = kernel.rebind({"amp": 0.3, "beta": 0.4})
    assert again.export_to_controller() == lowered(drag_x90, 0.3, 0.4).export_to_controller()


@pulse.kernel
def operators(qudit, x: float):
    drive_line = get_drive_line(qudit)
    a = gaussian(16, 0.3, 4.0)
    b = square(16, 0.2)
    drive(drive_line, a + b)
    drive(drive_line, a - b)
    drive(drive_line, a * b)
    drive(drive_line, 0.5 * a)
    drive(drive_line, a * x)
    drive(drive_line, b / 4)
    drive(drive_line, -a)
    c = a
    c += b
    drive(drive_line, c)
    drive(drive_line, (0.3 - 0.1j) * a)
    drive(drive_line, (x + 2j * x) * a)


@pulse.kernel
def functions(qudit, x: float):
    drive_line = get_drive_line(qudit)
    a = gaussian(16, 0.3, 4.0)
    b = square(16, 0.2)
    drive(drive_line, wf_add(a, b))
    drive(drive_line, wf_sub(a, b))
    drive(drive_line, wf_mul(a, b))
    drive(drive_line, wf_scale(a, 0.5))
    drive(drive_line, wf_scale(a, x))
    drive(drive_line, wf_scale(b, 0.25))
    drive(drive_line, wf_neg(a))
    drive(drive_line, wf_add(a, b))
    drive(drive_line, wf_scale(a, 0.3 - 0.1j))
    drive(drive_line, wf_scale(a, x + 2j * x))


def test_the_operators_on_waveforms_are_the_waveform_functions():
    assert body(lowered(operators, 0.7)) == body(lowered(functions, 0.7))
    exported = lowered(operators, 0.7).export_to_controller()
    factors = [e["waveform"] for e in exported["events"] if e["kind"] == "drive"][-2:]
    a = sample_waveform(drive_waveform_of(exported, 0), 16)
    assert np.allclose(sample_waveform(factors[0], 16), (0.3 - 0.1j) * a, rtol=0, atol=1e-15)
    assert np.allclose(sample_waveform(factors[1], 16), (0.7 + 1.4j) * a, rtol=0, atol=1e-15)


def test_an_operator_on_waveforms_of_two_lengths_is_the_functions_error():
    @pulse.kernel
    def k(qudit):
        drive(get_drive_line(qudit), square(8, 0.1) + square(16, 0.1))

    with pytest.raises(CompilationError, match="operands have durations 8 and 16"):
        lowered(k)


def test_a_complex_factor_that_is_not_complex_arithmetic_is_refused():
    @pulse.kernel
    def k(qudit, x: float):
        drive(get_drive_line(qudit), (1j * x) ** 2 * square(8, 0.1))

    with pytest.raises(CompilationError, match="complex factor"):
        lowered(k, 0.5)


@pytest.mark.parametrize(
    "scaled",
    [
        "w / 0",
        "w / 0.0",
        "w / np.float64(0.0)",
        "w / np.int64(0)",
        "w * float('nan')",
        "w * np.float64('nan')",
        "w * np.float32('inf')",
        "np.float64('-inf') * w",
        "wf_scale(w, np.float64('nan'))",
        "w * np.complex128(complex('nan'))",
    ],
)
def test_a_factor_that_is_not_finite_is_refused_whatever_its_class(scaled):
    """A NumPy scalar factor is refused as a float one is: a zero divisor
    and a NaN or infinite factor would make samples that are not finite."""
    namespace: dict = {}
    exec(  # noqa: S102 - a kernel per case
        "import cudaq_pulse as pulse\n"
        "import numpy as np\n"
        "@pulse.kernel\n"
        "def k(qudit):\n"
        "    w = square(8, 0.1)\n"
        f"    drive(get_drive_line(qudit), {scaled})\n",
        namespace,
    )
    with pytest.raises(CompilationError, match="wf_scale scale must be finite"):
        lowered(namespace["k"])


@pytest.mark.parametrize("scaled", ["w / x", "wf_scale(w, 1.0 / x)"])
def test_a_value_that_makes_a_waveform_infinite_is_refused(scaled):
    """A float argument bound or rebound to 0 that a waveform is divided by
    gives samples that are not finite: the export and detail() refuse them,
    naming the waveform's op."""
    namespace: dict = {}
    exec(  # noqa: S102 - a kernel per case
        "import cudaq_pulse as pulse\n"
        "@pulse.kernel\n"
        "def k(qudit, x: float):\n"
        "    w = square(8, 0.5)\n"
        f"    drive(get_drive_line(qudit), {scaled})\n",
        namespace,
    )
    kernel = namespace["k"]
    with pytest.raises(pulse.InvalidValueError, match="a waveform's scale is inf"):
        lowered(kernel, 0.0).export_to_controller()
    program = lowered(kernel, 2.0)
    assert np.allclose(sample_waveform(drive_waveform(program), 8), 0.25)
    with pytest.raises(pulse.InvalidValueError, match="a waveform's scale is inf"):
        program.rebind({"x": 0.0}).detail()


def drive_waveform_of(exported: dict, index: int) -> dict:
    first = [e["waveform"] for e in exported["events"] if e["kind"] == "drive"][index]
    # a + b: its first term is a.
    return first["of"][0] if first.get("shape") == "add" else first


@pytest.mark.parametrize(
    ("made", "message"),
    [
        ("custom_samples([0.1, 0.2, 0.3, 0.4])", "derivative"),
        ("derivative(gaussian(16, 0.3, 4.0))", "derivative"),
    ],
)
def test_a_derivative_without_an_exact_slope_is_a_library_error(made, message):
    namespace: dict = {}
    exec(  # noqa: S102 - a kernel per case
        "import cudaq_pulse as pulse\n"
        "@pulse.kernel\n"
        "def k(qudit):\n"
        f"    drive(get_drive_line(qudit), derivative({made}))\n",
        namespace,
    )
    with pytest.raises(pulse.PulseError, match=message):
        lowered(namespace["k"])


def test_derivative_takes_a_waveform():
    @pulse.kernel
    def k(qudit):
        drive(get_drive_line(qudit), derivative(0.5))

    with pytest.raises(CompilationError, match=r"derivative\(\): argument 1 must be a waveform"):
        lowered(k)


# ── probe and acquire ───────────────────────────────────────────────────

LEVELS = "levels(%z, %z, %thr, %one, %z, %z)\n        : i64 -> !pulse.measurement"
MEASURE = f"""module attributes {{pulse.param_names = ["thr"]}} {{
  func.func @main(%thr: f64, %q: !pulse.qudit) -> !pulse.measurement {{
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({R})
    %n = arith.constant 16 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %p = pulse.probe %r, %w, %rt
        : !pulse.readout_line, !pulse.waveform, !pulse.tone
        -> !pulse.readout_line, !pulse.tone, !pulse.probe
    %c8 = arith.constant 8 : i64
    %wi = pulse.square %c8, %one, %z : i64, f64, f64 -> !pulse.waveform
    %wq = pulse.square %c8, %a, %z : i64, f64, f64 -> !pulse.waveform
    %i = complex.create %z, %one : complex<f64>
    %q2 = pulse.scale %wq, %i : !pulse.waveform, complex<f64> -> !pulse.waveform
    %wt = pulse.add %wi, %q2 : !pulse.waveform
    %off = arith.constant 4 : i64
    %m = pulse.acquire %p, %off, %wt, {LEVELS}
    return %m : !pulse.measurement
  }}
}}"""


@pulse.kernel
def measure(qudit, threshold: float):
    readout_line = get_readout_line(qudit)
    p = probe(readout_line, square(16, 0.1))
    weights = (square(8, 1.0), square(8, 0.1))
    return acquire(p, 4, weights, ((0.0, 0.0, threshold), (1.0, 0.0, 0.0)))


def test_a_custom_readout_is_the_mlir_definition_byte_for_byte():
    kernel = lowered(measure, 0.002)
    written = loaded(MEASURE, {"thr": 0.002})
    assert kernel.detail() == written.detail()
    (window,) = kernel.detail().acquisitions
    assert (window.offset_cycles, window.window_start_cycles, window.window_cycles) == (4, 4, 8)
    assert window.levels == ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0))
    weights = sample_waveform(window.weights, 8)
    assert np.abs(weights - (1.0 + 0.1j)).max() == 0.0
    assert window.probe.duration_cycles == 16 and window.probe.kind == "probe"


def test_a_threshold_rebinds():
    kernel = lowered(measure, 0.002)
    assert kernel.rebind({"threshold": -0.5}).detail().acquisitions[0].levels[0] == (
        0.0,
        0.0,
        -0.5,
    )


@pulse.kernel
def two_windows(qudit):
    readout_line = get_readout_line(qudit)
    p = probe(readout_line, square(32, 0.1))
    first = acquire(p, 0, square(8, 1.0))
    second = acquire(p, -4, square(8, 1.0), levels=((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    drive_line = get_drive_line(qudit)
    if second:
        drive(drive_line, square(8, 0.1))
    return first


def test_an_acquisitions_index_is_the_measurement_the_kernel_and_the_simulator_number():
    """``Acquisition.index`` is the kernel's number of the measurement, as
    ``SimulationResult.measurements`` names it: ``first`` is measurement 0
    though ``second``'s window starts earlier. A probe's windows are listed
    by it."""
    program = lowered(two_windows)
    first, second = program.detail().acquisitions
    assert (first.index, second.index) == (0, 1)
    assert first.probe == second.probe
    assert (first.offset_cycles, second.offset_cycles) == (0, -4)
    # The probe starts late enough for the window 4 cycles before it.
    assert (second.window_start_cycles, second.probe.start_cycles) == (0, 4)
    assert second.levels == ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    assert "scf.if" in program.mlir()
    clock = QS.clock_ghz
    ends = {m.readout: m.end_ns * clock for m in pulse.simulate(program, levels=2).measurements}
    for window in (first, second):
        end = window.window_start_cycles + window.window_cycles
        assert ends[window.index] == pytest.approx(end)


@pulse.kernel
def branch_on_each_window(qudit):
    drive_line = get_drive_line(qudit)
    p = probe(get_readout_line(qudit), square(16, 0.1))
    a = acquire(p, 8, square(8, 1.0))
    b = acquire(p, -2, square(8, 1.0))
    if a:
        drive(drive_line, square(8, 0.1))
    if b:
        drive(drive_line, square(8, 0.2))


def test_each_branch_names_the_window_it_tests():
    """Two windows of one probe, a branch on each: the conditions' readouts
    name the probe, and their measurements each its own window's index."""
    detail = lowered(branch_on_each_window).detail()
    a, b = detail.acquisitions
    assert (a.offset_cycles, b.offset_cycles) == (8, -2)
    drives = {
        e.waveform["params"]["amplitude"]: e.conditions[0]
        for e in detail.events
        if getattr(e, "kind", None) == "drive"
    }
    assert drives[0.1]["readouts"] == drives[0.2]["readouts"] == [a.probe.index]
    assert (drives[0.1]["measurements"], drives[0.2]["measurements"]) == ([a.index], [b.index])
    assert a.index != b.index


@pytest.mark.parametrize(
    ("call", "message"),
    [
        ("acquire(square(8, 1.0), 0, square(8, 1.0))", "argument 1 must be a probe"),
        ("acquire(p, 0.5, square(8, 1.0))", "the offset must be a whole number of cycles"),
        ("acquire(p, 0, 1.0)", "the weights must be a waveform or a pair of waveforms"),
        ("acquire(p, 0, (square(8, 1.0),))", "a pair must be two waveforms"),
        ("acquire(p, 0, square(8, 1.0), ((0.0, 0.0, 0.0),))", "levels must be 2 to 64 rows"),
        ("acquire(p, 0, square(8, 1.0), ((0, 0), (1, 0)))", "levels must be 2 to 64 rows"),
        ("acquire(p, 0, square(8, 1.0), ((0, 0, 1j), (1, 0, 0)))", "levels are real numbers"),
        ("acquire(p)", "acquire() takes a probe, an offset, weights"),
        ("probe(get_drive_line(qudit), square(8, 0.1))", "probe(): argument 1 must be a readout"),
    ],
)
def test_a_wrong_acquisition_is_a_library_error(call, message):
    namespace: dict = {}
    exec(  # noqa: S102 - a kernel per case
        "import cudaq_pulse as pulse\n"
        "@pulse.kernel\n"
        "def k(qudit):\n"
        "    p = probe(get_readout_line(qudit), square(16, 0.1))\n"
        f"    return {call}\n",
        namespace,
    )
    with pytest.raises(CompilationError) as error:
        lowered(namespace["k"])
    assert message in str(error.value)
