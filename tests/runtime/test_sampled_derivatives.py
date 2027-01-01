# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where simulate samples a waveform, the derivative of a sum, a difference,
a multiple or a negation is the derivative of its parts.

``pulse.derivative`` takes an analytic waveform, or sums, differences, real
or complex multiples and negations of those. ``simulate`` samples a waveform
once per cycle where it is a product, where it plays on a coupling line,
for a readout's IQ point and its crosstalk, and for an acquisition's
weights. Each derivative here is simulated in one of those places beside the
same waveform written with the derivative taken of each shape alone, and
the two give the same state or the same points.
"""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.ops import (
    cosine,
    derivative,
    gaussian,
    square,
    tanh_ramp,
    wf_add,
    wf_neg,
    wf_scale,
    wf_sub,
)
from cudaq_pulse.quantum_systems import (
    DispersiveReadout,
    MicrowaveDrive,
    PhysicalQudit,
    ReadoutCrosstalk,
)
from cudaq_pulse.quantum_systems.transmon_model import TransmonCircuit
from cudaq_pulse.quantum_systems.tuning import FluxTuning

CLOCK_GHZ = 2.0

# The derivative of a sum, a difference, a multiple or a negation of the
# waveforms a() and b(), and the same waveform with the derivative taken of
# a() and b() alone.
FORMS = {
    "negation": (
        lambda a, b: derivative(wf_neg(a())),
        lambda a, b: wf_neg(derivative(a())),
    ),
    "real multiple": (
        lambda a, b: derivative(wf_scale(a(), 0.5)),
        lambda a, b: wf_scale(derivative(a()), 0.5),
    ),
    "complex multiple": (
        lambda a, b: derivative(wf_scale(a(), 0.3 + 0.4j)),
        lambda a, b: wf_scale(derivative(a()), 0.3 + 0.4j),
    ),
    "sum": (
        lambda a, b: derivative(wf_add(a(), b())),
        lambda a, b: wf_add(derivative(a()), derivative(b())),
    ),
    "difference": (
        lambda a, b: derivative(wf_sub(a(), b())),
        lambda a, b: wf_sub(derivative(a()), derivative(b())),
    ),
    "negation of a difference of a multiple": (
        lambda a, b: derivative(wf_neg(wf_sub(wf_scale(a(), 0.5), b()))),
        lambda a, b: wf_sub(derivative(b()), wf_scale(derivative(a()), 0.5)),
    ),
}
REAL_FORMS = ("negation", "sum")


def _written(form, a, b):
    """The waveform of *form* with the derivative of the whole, and with the
    derivative of each shape, as two functions a kernel calls."""
    whole, parts = FORMS[form]
    return (lambda: whole(a, b)), (lambda: parts(a, b))


# ── A product on a drive line ────────────────────────────────────────────


def _qubit():
    return pulse.quantum_system(
        name="sampled-derivatives",
        qudits={
            0: PhysicalQudit(
                index=0,
                frequency_hz=5.0e9,
                anharmonicity_hz=-200.0e6,
                t1_us=0.0,
                t2_star_us=0.0,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
        },
    )


def _product(waveform):
    @pulse.kernel
    def product(q):
        drive(get_drive_line(q), wf_mul(waveform(), tanh_ramp(80, 0.5, 20.0)))

    qs = _qubit()
    result = pulse.simulate(product, qs.qudits[0], quantum_system=qs, levels=2)
    return np.asarray(result.density_matrix)


def _bump():
    return gaussian(80, 8.0, 20.0)


def _arch():
    return cosine(80, 3.0)


@pytest.mark.parametrize("form", FORMS)
def test_a_product_of_the_derivative_of_a_combination_simulates_as_of_its_parts(form):
    whole, parts = _written(form, _bump, _arch)
    density = _product(whole)
    np.testing.assert_allclose(density, _product(parts), atol=1e-12)
    # The pulse turns the qubit.
    assert density[1, 1].real > 1e-3


def test_a_product_of_the_derivative_of_a_negation_rotates_by_its_sampled_area():
    # On resonance, with H = e(t) X / 2, a real envelope rotates the qubit by
    # its area. The product is held over each cycle at its middle:
    # -d/dt gaussian(80, 8, 20) times tanh_ramp(80, 0.5, 20), t in cycles.
    t = np.arange(80) + 0.5
    bump = 8.0 * np.exp(-((t - 40.0) ** 2) / (2 * 20.0**2))
    slope = -(t - 40.0) / 20.0**2 * bump
    ramp = 0.5 * (1 + np.tanh((t - 40.0) / 20.0)) / 2
    area = float(np.sum(-slope * ramp)) / CLOCK_GHZ
    whole, _ = _written("negation", _bump, _arch)
    assert _product(whole)[1, 1].real == pytest.approx(math.sin(area / 2) ** 2, abs=1e-9)


# ── A pulse on a coupling line ───────────────────────────────────────────

_EC, _EJ, _D, _IDLE = 1.65e8, 2.6e10, 0.47, 0.5


def _tuned():
    circuit = TransmonCircuit(_EC, _EJ, _D)
    tuning = FluxTuning(ec_hz=_EC, ej_max_hz=_EJ, asymmetry=_D, idle_flux=_IDLE)
    return pulse.quantum_system(
        name="sampled-derivatives-tuned",
        qudits={
            0: PhysicalQudit(
                0,
                circuit.f01_hz(_IDLE),
                0.0,
                0.0,
                anharmonicity_hz=circuit.anharmonicity_hz(_IDLE),
                tuning=tuning,
            )
        },
    )


def _detuned(waveform):
    """The state after a quarter turn, the flux pulse *waveform* and a second
    quarter turn: the flux pulse turns the phase between the two."""

    @pulse.kernel
    def detuned(q):
        d = get_drive_line(q)
        drive(d, square(20, 0.05))
        drive(get_coupling_line(q), waveform())
        drive(d, square(20, 0.05))

    qs = _tuned()
    result = pulse.simulate(detuned, qs.qudits[0], quantum_system=qs, levels=3)
    return np.asarray(result.density_matrix)


@pytest.mark.parametrize("form", REAL_FORMS)
def test_the_derivative_of_a_combination_on_a_coupling_line_simulates_as_of_its_parts(form):
    whole, parts = _written(form, lambda: gaussian(40, 0.5, 10.0), lambda: cosine(40, 0.2))
    density = _detuned(whole)
    np.testing.assert_allclose(density, _detuned(parts), atol=1e-12)
    # The flux pulse moves the qudit.
    still = _detuned(lambda: square(40, 0.0))
    assert np.abs(density - still).max() > 1e-3


# ── A readout's IQ point, and an acquisition's weights ───────────────────


def _read_out():
    return pulse.quantum_system(
        name="sampled-derivatives-readout",
        qudits={
            0: PhysicalQudit(
                index=0,
                frequency_hz=5e9,
                anharmonicity_hz=-2e8,
                t1_us=0.0,
                t2_star_us=0.0,
                readout=DispersiveReadout(
                    dispersive_shift_hz=1e6,
                    linewidth_hz=2e6,
                    efficiency=0.5,
                    photons_at_unit_amplitude=1600.0,
                ),
            )
        },
    )


def _points(measure):
    """The IQ points of 300 shots of the measurement the kernel *measure*
    makes on a readout line."""
    seen: list[complex] = []

    @pulse.classical(max_latency_ns=0, name="record")
    def record(point: complex) -> bool:
        seen.append(point)
        return False

    @pulse.kernel
    def program(q):
        record.submit(measure(get_readout_line(q))).result()

    qs = _read_out()
    lowered = pulse.compile(program, quantum_system=qs).lower(qs.qudits[0])
    pulse.simulate(lowered, shots_count=300, seed=4, levels=2)
    return np.asarray(seen)


def _read_with(waveform):
    @pulse.kernel
    def measure(r):
        return readout(r, waveform())

    return _points(measure)


def _weighted_by(waveform):
    @pulse.kernel
    def measure(r):
        return acquire(probe(r, square(600, 0.05)), 0, waveform())

    return _points(measure)


@pytest.mark.parametrize("form", REAL_FORMS)
def test_a_readout_of_the_derivative_of_a_combination_gives_the_points_of_its_parts(form):
    whole, parts = _written(
        form, lambda: gaussian(1000, 20.0, 250.0), lambda: tanh_ramp(1000, 10.0, 200.0)
    )
    points = _read_with(whole)
    np.testing.assert_allclose(points, _read_with(parts), atol=1e-12)
    # The readout's signal stands clear of the noise of 300 shots.
    assert abs(points.mean()) > 0.3


@pytest.mark.parametrize("form", REAL_FORMS)
def test_weights_of_the_derivative_of_a_combination_give_the_points_of_its_parts(form):
    whole, parts = _written(
        form, lambda: tanh_ramp(600, 400.0, 100.0), lambda: gaussian(600, 150.0, 150.0)
    )
    points = _weighted_by(whole)
    np.testing.assert_allclose(points, _weighted_by(parts), atol=1e-12)
    assert abs(points.mean()) > 0.3


# ── Readout crosstalk ────────────────────────────────────────────────────

D5, Z2 = 4, 14


def _crossed():
    base = pulse.quantum_system("transmon_surface17")
    quiet = {
        i: q.replace(t1_us=0, t2_star_us=0, t2_echo_us=0) for i, q in base.physical_qudits.items()
    }
    return base.replace(
        qudits=quiet,
        readout_crosstalk=[ReadoutCrosstalk(resonator_of=Z2, qudit=D5, chi_hz=(-20e3, -26e3))],
    )


def _shifted(waveform):
    """D5's excited population after a Ramsey sequence around a readout of
    Z2 with *waveform*: the readout's photons turn D5's phase."""

    @pulse.kernel
    def ramsey(d, z):
        dl = get_drive_line(d)
        zr = get_readout_line(z)
        drive(dl, dl.get_calibration(pulse.gates.X90))
        sync(dl, zr)
        readout(zr, waveform())
        sync(dl, zr)
        wait(dl, 600)
        shift_phase(dl.tone, math.pi / 2)
        drive(dl, dl.get_calibration(pulse.gates.X90))

    qs = _crossed()
    program = pulse.compile(ramsey, quantum_system=qs).lower(qs.qudits[D5], qs.qudits[Z2])
    result = pulse.simulate(program, quantum_system=qs, dt_ns=0.02, levels=2)
    return result.level_population(1, qudit=D5)


def test_crosstalk_of_a_readout_of_the_derivative_of_a_negation_is_that_of_its_parts():
    whole, parts = _written("negation", lambda: tanh_ramp(600, 60.0, 80.0), _arch)
    shifted = _shifted(whole)
    assert shifted == pytest.approx(_shifted(parts), abs=1e-12)
    # The readout's photons shift D5.
    assert abs(shifted - _shifted(lambda: square(600, 0.0))) > 1e-3
