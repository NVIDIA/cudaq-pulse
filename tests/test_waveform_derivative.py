# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``pulse.derivative``, a complex factor of ``pulse.scale`` made of named
values (``complex.create``), and ``sample_waveform(at=)``.

A DRAG pulse is a shape plus i beta times its time derivative. Written with
these pieces, ``pulse.drag``'s Gaussian must simulate, export and sample as
``pulse.drag`` itself; and a raised cosine with its derivative, sampled at
the middle of each sample, is the DRAG cosine pulse that controllers sampling
at midpoints play.
"""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.controller import sample_waveform

T = "!pulse.drive_line, !pulse.tone"
TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
N = 40


def shot(waveform: str, names: tuple[str, ...] = ("amp", "beta")) -> str:
    """One drive of *waveform* (ops reading %n, %amp, %beta, %sigma, %zero,
    and ending in %w) on qudit 0's line, its two values named *names*."""
    listed = ", ".join(f'"{n}"' for n in names)
    return f"""
module attributes {{pulse.param_names = [{listed}]}} {{
  func.func @shot(%amp: f64, %beta: f64, %qudit: !pulse.qudit) attributes {{{TIMED}}} {{
    %d, %t = pulse.get_drive_line %qudit : (!pulse.qudit) -> ({T})
    %n = arith.constant {N} : i64
    %sigma = arith.constant 8.0 : f64
    %zero = arith.constant 0.0 : f64
{waveform}
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = {N} : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return
  }}
}}
"""


DRAG = """    %w = pulse.drag %n, %amp, %sigma, %beta : i64, f64, f64, f64 -> !pulse.waveform"""
COMPOSED = """    %g = pulse.gaussian %n, %amp, %sigma : i64, f64, f64 -> !pulse.waveform
    %dg = pulse.derivative %g : !pulse.waveform
    %ib = complex.create %zero, %beta : complex<f64>
    %q = pulse.scale %dg, %ib : !pulse.waveform, complex<f64> -> !pulse.waveform
    %w = pulse.add %g, %q : !pulse.waveform"""
COSINE = """    %one = arith.constant 1.0 : f64
    %c = pulse.cosine %n, %one : i64, f64 -> !pulse.waveform
    %dc = pulse.derivative %c : !pulse.waveform
    %wi = pulse.scale %c, %amp : !pulse.waveform, f64 -> !pulse.waveform
    %ib = complex.create %zero, %beta : complex<f64>
    %wq = pulse.scale %dc, %ib : !pulse.waveform, complex<f64> -> !pulse.waveform
    %w = pulse.add %wi, %wq : !pulse.waveform"""
VALUES = {"amp": 0.21, "beta": -1.7}


@pytest.fixture(scope="module")
def system():
    return pulse.quantum_system("transmon_surface17")


def load(system, waveform: str, values=VALUES):
    return pulse.load(shot(waveform), entry="shot", qudits=system.qudits[:1], values=values)


def drive_waveform(program) -> dict:
    (event,) = [e for e in program.export_to_controller()["events"] if e["kind"] == "drive"]
    return event["waveform"]


def test_drag_written_with_a_derivative_simulates_and_samples_as_pulse_drag(system):
    drag, composed = load(system, DRAG), load(system, COMPOSED)
    rho = np.asarray(pulse.simulate(drag, levels=3).density_matrix)
    assert (
        np.abs(rho - np.asarray(pulse.simulate(composed, levels=3).density_matrix)).max() <= 1e-12
    )
    for at in (0.0, 0.5):
        a = sample_waveform(drive_waveform(drag), N, at=at)
        b = sample_waveform(drive_waveform(composed), N, at=at)
        assert np.abs(a - b).max() <= 1e-15
    # A rebind of the complex factor's part follows, as a fresh load does.
    rebound = composed.rebind({"beta": 0.4})
    fresh = load(system, COMPOSED, values={"amp": 0.21, "beta": 0.4})
    assert rebound.export_to_controller() == fresh.export_to_controller()
    rho = np.asarray(pulse.simulate(rebound, levels=3).density_matrix)
    assert np.abs(rho - np.asarray(pulse.simulate(fresh, levels=3).density_matrix)).max() <= 1e-12


def test_a_complex_factor_is_exported_as_a_product_with_a_square(system):
    node = drive_waveform(load(system, COSINE))
    assert node["shape"] == "add"
    product = node["of"][1]
    assert product["shape"] == "mul"
    assert product["of"][0]["shape"] == "derivative"
    assert product["of"][0]["of"][0]["shape"] == "cosine"
    assert product["of"][1] == {
        "shape": "square",
        "params": {"duration": N, "amplitude": 0.0, "amplitude_imag": -1.7},
    }


def test_the_drag_cosine_at_sample_midpoints(system):
    samples = sample_waveform(drive_waveform(load(system, COSINE)), N, at=0.5)
    t = np.arange(N) + 0.5
    i = 0.21 * 0.5 * (1 - np.cos(2 * math.pi * t / N))
    q = -1.7 * (math.pi / N) * np.sin(2 * math.pi * t / N)
    assert np.abs(samples.real - i).max() <= 1e-15
    assert np.abs(samples.imag - q).max() <= 1e-15
    # At each sample's start, as before.
    start = sample_waveform(drive_waveform(load(system, COSINE)), N)
    assert start[0] == 0.0
    assert start.real[1] == pytest.approx(0.21 * 0.5 * (1 - math.cos(2 * math.pi / N)), abs=1e-16)


SHAPES = {
    "square": {"duration": N, "amplitude": 0.3, "amplitude_imag": 0.0},
    "gaussian": {"duration": N, "amplitude": 0.3, "sigma": 7.0},
    "cosine": {"duration": N, "amplitude": 0.3},
    "tanh_ramp": {"duration": N, "amplitude": 0.3, "sigma": 5.0},
    "gaussian_square": {"duration": N, "amplitude": 0.3, "sigma": 3.0, "risefall": 10},
}


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_each_derivative_is_the_slope_of_its_shape(shape):
    node = {"shape": shape, "params": SHAPES[shape]}
    rate = 5000  # samples at k / rate cycles
    count = N * rate
    derivative = sample_waveform({"shape": "derivative", "of": [node]}, N, rate)
    values = sample_waveform(node, N, rate)
    # Central differences inside the shape, away from its ends and from the
    # Gaussian-square's edges, where the slope jumps.
    slope = (values[2:] - values[:-2]).real * rate / 2
    times = np.arange(1, count - 1) / rate
    inside = (times > 1) & (times < N - 1)
    if shape == "gaussian_square":
        inside &= np.abs(times - 10) > 1e-3
        inside &= np.abs(times - (N - 10)) > 1e-3
    assert np.abs(slope[inside] - derivative.real[1:-1][inside]).max() <= 1e-5
    assert np.abs(derivative.imag).max() == 0.0


@pytest.mark.parametrize(
    "made",
    [
        "%g = pulse.custom_samples [0.0, 1.0] : !pulse.waveform",
        "%g = pulse.drag %n, %amp, %sigma, %beta : i64, f64, f64, f64 -> !pulse.waveform",
    ],
    ids=["samples", "drag"],
)
def test_a_derivative_of_a_waveform_without_one_is_refused(system, made):
    text = "    " + made + "\n    %w = pulse.derivative %g : !pulse.waveform"
    with pytest.raises(
        pulse.CompilationError, match="'pulse.derivative' op takes an analytic waveform"
    ):
        load(system, text)


def test_a_second_derivative_is_refused(system):
    text = """    %g = pulse.gaussian %n, %amp, %sigma : i64, f64, f64 -> !pulse.waveform
    %dg = pulse.derivative %g : !pulse.waveform
    %w = pulse.derivative %dg : !pulse.waveform"""
    with pytest.raises(pulse.CompilationError, match="made with 'pulse.derivative'"):
        load(system, text)


@pytest.mark.parametrize("at", [1.0, -0.25, math.nan])
def test_at_is_a_fraction_of_a_sample(at):
    node = {"shape": "cosine", "params": {"duration": 8, "amplitude": 1.0}}
    with pytest.raises(pulse.InvalidValueError, match="at must be at least 0 and less than 1"):
        sample_waveform(node, 8, at=at)
    with pytest.raises(pulse.InvalidTypeError, match="at must be a real number"):
        sample_waveform(node, 8, at=True)
