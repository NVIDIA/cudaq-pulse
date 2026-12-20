# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``area=``: a waveform asked for by the rotation it makes on the transition
of a tone, ``gaussian(40 * pulse.ns, area=math.pi, tone=d.tone)``; its
numbers solved from the qudit's Rabi rate, fine-tuned by the rate and by a
calibration's own area."""

from __future__ import annotations

import math
import warnings

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.controller import DriveLine
from cudaq_pulse.gates import X90, X, Y
from cudaq_pulse.quantum_systems import (
    DragPulse,
    Drive,
    MicrowaveDrive,
    PhysicalQudit,
    TransmonModel,
)

SURFACE17 = pulse.quantum_system("transmon_surface17")
# transmon_surface17 qudit 0: a 40 ns Gaussian of sigma 10 ns has this area
# per unit amplitude, and the qudit's rate on (0, 1) is 1.0 rad/ns.
_AREA_NS = 10.0 * math.sqrt(2 * math.pi) * math.erf(40.0 / (2 * math.sqrt(2) * 10.0))


def _events(program):
    return program.export_to_controller()["events"]


def _waveforms(program):
    return [e["waveform"] for e in _events(program)]


def _chip(rate=1.0, alpha=-2.0e8, count=1, **parts):
    """Qudits free of decoherence, of Rabi rate *rate* (rad/ns at amplitude
    1) and anharmonicity *alpha*."""
    rates = rate if isinstance(rate, (list, tuple)) else [rate] * count
    return pulse.quantum_system(
        name="chip",
        qudits={
            i: PhysicalQudit(
                i,
                5.0e9 + 1.0e8 * i,
                0.0,
                0.0,
                anharmonicity_hz=alpha,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=rates[i]),
            )
            for i in range(len(rates))
        },
        **parts,
    )


@pulse.kernel
def _pi(q):
    d = get_drive_line(q)
    drive(d, gaussian(40 * pulse.ns, area=math.pi, tone=d.tone))


# ── What is solved ──────────────────────────────────────────────────────────


def test_a_pi_area_over_40_ns_is_the_shipped_x():
    x = SURFACE17.qudits[0].get_calibration(X)
    assert _AREA_NS == pytest.approx(23.93, abs=5e-3)
    (waveform,) = _waveforms(_pi.lower(SURFACE17.qudits[0]))
    assert waveform == {
        "shape": "gaussian",
        "params": {"duration": 80.0, "amplitude": x.amplitude, "sigma": 20.0},
    }
    assert x.amplitude == pytest.approx(math.pi / _AREA_NS, rel=1e-12)


def test_the_tone_names_the_transition_and_its_rate():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, gaussian(40 * pulse.ns, area=math.pi, tone=d.tones[(1, 2)]), tone=d.tones[(1, 2)])
        drive(d, gaussian(40 * pulse.ns, area=-math.pi / 2, tone=d.tone))

    first, second = _waveforms(k.lower(SURFACE17.qudits[0]))
    # sqrt(2) on the ladder's (1, 2); a negative area turns the other way.
    assert first["params"]["amplitude"] == pytest.approx(math.pi / _AREA_NS / math.sqrt(2))
    assert second["params"]["amplitude"] == pytest.approx(-math.pi / 2 / _AREA_NS)


def test_an_amplitude_is_a_ceiling_and_the_length_the_shortest_under_it():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, gaussian(amplitude=0.2, area=math.pi, tone=d.tone))

    (waveform,) = _waveforms(k.lower(SURFACE17.qudits[0]))
    params = waveform["params"]
    n = int(params["duration"])
    assert params["sigma"] == n / 4

    def rotation(cycles, amplitude):
        t, s = cycles / 2.0, cycles / 8.0
        return amplitude * s * math.sqrt(2 * math.pi) * math.erf(t / (2 * math.sqrt(2) * s))

    # The fewest cycles that reach pi under 0.2; the amplitude trimmed to pi.
    assert rotation(n, 0.2) >= math.pi > rotation(n - 1, 0.2)
    assert rotation(n, params["amplitude"]) == pytest.approx(math.pi, rel=1e-12)
    assert params["amplitude"] <= 0.2


def test_alone_the_pulse_is_the_shortest_clear_of_the_neighbouring_transition():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, gaussian(area=math.pi, tone=d.tone))
        drive(d, cosine(area=math.pi, tone=d.tone))
        drive(d, square(area=math.pi, tone=d.tone))
        drive(d, tanh_ramp(area=math.pi, tone=d.tone))

    gaussian_, cosine_, square_, tanh_ = _waveforms(k.lower(SURFACE17.qudits[0]))
    # |alpha| = 184 MHz on a 2 GHz clock: the spectrum within 1% of the area
    # from 184 MHz out.
    alpha = 2 * math.pi * 0.184
    for waveform, envelope in (
        (gaussian_, lambda u: np.exp(-((u - 0.5) ** 2) / (2 * 0.25**2))),
        (cosine_, lambda u: (1 - np.cos(2 * np.pi * u)) / 2),
        (square_, lambda u: np.ones_like(u)),
        (tanh_, lambda u: (1 + np.tanh((u - 0.5) / 0.25)) / 2),
    ):
        n = int(waveform["params"]["duration"])

        def leak(cycles, envelope=envelope):
            length = cycles / 2.0
            u = (np.arange(20000) + 0.5) / 20000
            w = np.linspace(alpha, alpha + 6 * np.pi / length, 400)
            spectrum = np.abs(np.exp(-1j * np.outer(w, u * length)) @ envelope(u)) / len(u)
            return spectrum.max() / envelope(u).mean()

        assert leak(n) <= 0.01 < leak(n - 1), waveform
    assert [int(w["params"]["duration"]) for w in (gaussian_, cosine_, square_, tanh_)] == [
        73,
        31,
        343,
        344,
    ]


def test_the_amplitude_limit_lengthens_the_pulse():
    def program(most):
        @pulse.kernel
        def k(q):
            d = get_drive_line(q)
            drive(d, gaussian(area=math.pi, tone=d.tone))
            drive(d, gaussian_square(area=math.pi, tone=d.tone))

        box = pulse.Controller(
            clock_ghz=2.0, drive_lines=[0], readout_lines=[0], max_amplitude=most
        )
        qs = _chip()
        return pulse.compile(k, quantum_system=qs, control_system=box).lower(qs.qudits[0])

    free = _waveforms(program(None))
    held = _waveforms(program(0.05))
    assert free[0]["params"]["amplitude"] > 0.05
    for waveform in held:
        assert 0.05 * (1 - 1e-12) >= waveform["params"]["amplitude"] > 0.045, waveform
    # The flat top grows; the Gaussian lengthens with its sigma.
    assert held[1]["params"]["duration"] < held[0]["params"]["duration"]


def test_without_an_anharmonicity_the_amplitude_limit_alone_bounds_the_pulse():
    box = pulse.Controller(clock_ghz=2.0, drive_lines=[0], readout_lines=[0], max_amplitude=0.1)
    qs = _chip(alpha=None, model=TransmonModel(levels={0: 2}))
    compiled = pulse.compile(_pi_alone, quantum_system=qs, control_system=box)
    (waveform,) = _waveforms(compiled.lower(qs.qudits[0]))
    assert waveform["params"]["amplitude"] <= 0.1
    with pytest.raises(pulse.CompilationError, match="nothing bounds the pulse"):
        _pi_alone.lower(qs.qudits[0])


@pulse.kernel
def _pi_alone(q):
    d = get_drive_line(q)
    drive(d, gaussian(area=math.pi, tone=d.tone))


def test_each_shape_is_solved_with_the_rule_it_documents():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, drag(40 * pulse.ns, area=math.pi, tone=d.tone))
        drive(d, tanh_ramp(40 * pulse.ns, area=1.0, tone=d.tone))
        drive(d, gaussian_square(100, area=math.pi, tone=d.tone))
        drive(d, gaussian_square(amplitude=0.05, sigma=5 * pulse.ns, area=math.pi, tone=d.tone))
        drive(d, custom_samples([0.2, 1.0, 1.0, 0.2], area=math.pi / 2, tone=d.tone))

    drag_, tanh_, edges_given, ceiling, samples = _events(k.lower(SURFACE17.qudits[0]))
    # drag: the in-phase Gaussian's area, beta -1 / alpha (in cycles).
    params = drag_["waveform"]["params"]
    assert params["amplitude"] == pytest.approx(math.pi / _AREA_NS)
    assert params["beta"] == pytest.approx(2.0 / (2 * math.pi * 0.184))
    # tanh_ramp: half its length, whatever sigma.
    assert tanh_["waveform"]["params"]["amplitude"] == pytest.approx(1.0 / 20.0)
    # gaussian_square of a given length: sigma an eighth, edges of 2 sigma.
    params = edges_given["waveform"]["params"]
    assert (params["sigma"], params["duration"]) == (12.5, 100.0)
    rise = 6.25 * math.sqrt(2 * math.pi) * math.erf(12.5 / (math.sqrt(2) * 6.25))
    assert params["amplitude"] == pytest.approx(math.pi / (25.0 + rise))
    # Its flat top solved under a ceiling, a whole number of cycles.
    params = ceiling["waveform"]["params"]
    assert params["amplitude"] <= 0.05 and params["sigma"] == 10.0
    # custom_samples: scaled by its area, its samples' sum over the rate.
    assert samples["amplitude"]["re"] == pytest.approx(math.pi / 2 / 1.2)


def _flat(t):
    return 1.0


def test_custom_is_scaled_to_its_area():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, custom(8, _flat, area=math.pi / 2, tone=d.tone))

    (event,) = _events(k.lower(SURFACE17.qudits[0]))
    assert event["amplitude"]["re"] == pytest.approx(math.pi / 2 / 4.0)


def test_a_keyword_call_without_area_is_the_call_it_was():
    @pulse.kernel
    def by_keyword(q):
        d = get_drive_line(q)
        drive(d, gaussian(duration=40, amplitude=0.1, sigma=10.0))

    @pulse.kernel
    def by_position(q):
        d = get_drive_line(q)
        drive(d, gaussian(40, 0.1, 10.0))

    q = SURFACE17.qudits[0]
    assert by_keyword.lower(q).mlir().replace("by_keyword", "k") == by_position.lower(
        q
    ).mlir().replace("by_position", "k")


# ── Refusals ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("call", "message"),
    [
        ("gaussian(40, 0.1, 10.0, area=1.0, tone=d.tone)", "a duration, an amplitude and an area"),
        ("gaussian(40, area=1.0)", "needs tone="),
        ("gaussian(40, area=1.0, tone=r.tone)", "tone of a readout line"),
        ("gaussian(40, sigma=10.0)", "amplitude is missing"),
        ("gaussian(40, 0.1, 10.0, tone=d.tone)", "tone= say what area= rotates"),
        ("gaussian_square(width=10, area=1.0, tone=d.tone)", "leave out width="),
        ("gaussian(40, area=float('nan'), tone=d.tone)", "a finite real number"),
        ("gaussian(amplitude=-0.1, area=1.0, tone=d.tone)", "a positive real number"),
    ],
)
def test_a_call_that_cannot_be_solved_names_why(call, message):
    namespace = {"pulse": pulse, "math": math}
    exec(
        "def body(q):\n"
        "    d = get_drive_line(q)\n"
        "    r = get_readout_line(q)\n"
        f"    drive(d, {call})\n",
        namespace,
    )
    with pytest.raises(pulse.CompilationError, match=message):
        pulse.kernel(namespace["body"]).lower(SURFACE17.qudits[0])


def test_a_waveform_driven_on_another_qudits_line_is_refused():
    @pulse.kernel
    def other(a, b):
        w = gaussian(40, area=1.0, tone=get_drive_line(a).tone)
        drive(get_drive_line(b), w * 0.5)

    @pulse.kernel
    def same(a):
        d = get_drive_line(a)
        w = gaussian(40, area=1.0, tone=d.tones[(1, 2)])
        drive(d, w, tone=d.tones[(1, 2)])
        drive(d, -w, tone=d.tones[(1, 2)])

    with pytest.raises(pulse.CompilationError, match="rotation of qudit 0.*drive line of qudit 1"):
        other.lower(SURFACE17.qudits[0], SURFACE17.qudits[1])
    same.lower(SURFACE17.qudits[0])

    @pulse.kernel
    def read(a):
        w = gaussian(40, area=1.0, tone=get_drive_line(a).tone)
        readout(get_readout_line(a), w)

    with pytest.raises(pulse.CompilationError, match="driven on a readout line"):
        read.lower(SURFACE17.qudits[0])


def test_a_runtime_qudit_is_refused_as_get_calibration_refuses_it():
    @pulse.kernel
    def k(q: pulse.Qudit):
        d = get_drive_line(q)
        drive(d, gaussian(40, area=1.0, tone=d.tone))

    with pytest.raises(pulse.CompilationError, match="runtime parameter"):
        pulse.compile(k, quantum_system=SURFACE17).lower(SURFACE17.qudits[0])


def test_a_broadcast_line_takes_qudit_when_its_rates_differ():
    def lowered(qs, kernel, *indices):
        box = pulse.Controller(
            clock_ghz=2.0,
            drive_lines=[DriveLine([0, 1, 2], broadcast=True, frequency_hz=5.1e9)],
            readout_lines=[0, 1, 2],
        )
        compiled = pulse.compile(kernel, quantum_system=qs, control_system=box)
        return compiled.lower(*(qs.qudits[i] for i in indices))

    @pulse.kernel
    def any_qudit(a):
        d = get_drive_line(a)
        drive(d, gaussian(40, area=math.pi, tone=d.tone))

    @pulse.kernel
    def of_b(a, b):
        d = get_drive_line(a)
        drive(d, gaussian(40, area=math.pi, tone=d.tone, qudit=b))

    same = _chip(rate=[0.5, 0.5, 0.5], alpha=-2.0e8)
    differ = _chip(rate=[0.5, 0.6, 0.7], alpha=-2.0e8)
    area_ns = 10.0 * math.sqrt(2 * math.pi) * math.erf(20.0 / (2 * math.sqrt(2) * 5.0)) / 2
    (equal,) = _waveforms(lowered(same, any_qudit, 0))
    assert equal["params"]["amplitude"] == pytest.approx(math.pi / (0.5 * area_ns))
    with pytest.raises(pulse.CompilationError, match="rates on \\(0, 1\\) differ.*qudit="):
        lowered(differ, any_qudit, 0)
    (chosen,) = _waveforms(lowered(differ, of_b, 0, 1))
    assert chosen["params"]["amplitude"] == pytest.approx(math.pi / (0.6 * area_ns))


def test_a_drive_without_a_response_is_refused_and_a_nonlinear_one_is_solved():
    class Silent(Drive):
        __slots__ = ()

    class Saturating(Drive):
        """Omega(A) = tanh(A) rad/ns."""

        __slots__ = ()

        def rabi_rate_rad_per_ns(self, amplitude, qudit, transition=(0, 1)):
            return math.tanh(amplitude)

    def system(drive):
        return pulse.quantum_system(
            name="odd",
            qudits={0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=-2e8, drive=drive)},
        )

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, gaussian(40 * pulse.ns, area=2.0, tone=d.tone))

    with pytest.raises(pulse.CompilationError, match="states no Rabi response"):
        k.lower(system(Silent()).qudits[0])
    (waveform,) = _waveforms(k.lower(system(Saturating()).qudits[0]))
    amplitude = waveform["params"]["amplitude"]
    t = np.linspace(0.0, 40.0, 400001)
    rotation = np.trapezoid(np.tanh(amplitude * np.exp(-((t - 20.0) ** 2) / 200.0)), t)
    assert rotation == pytest.approx(2.0, rel=1e-5)
    # Linear would take less: tanh(A) < A.
    assert amplitude > 2.0 / _AREA_NS


# ── Fine-tuning ─────────────────────────────────────────────────────────────


def _excited(program, qs):
    return pulse.simulate(program, quantum_system=qs, levels=2).level_population(1, qudit=0)


def test_a_measured_rabi_rate_makes_area_pi_a_pi_pulse():
    """The true rate is 3% above the stored one: a Rabi curve on the device
    measures it, the qudit's drive takes it, and area=pi is then a pi
    pulse."""
    true, stored = _chip(rate=1.03), _chip(rate=1.0)
    q = stored.qudits[0]

    @pulse.kernel
    def rabi(q, amplitude: float):
        drive(get_drive_line(q), gaussian(40 * pulse.ns, amplitude, 10 * pulse.ns))

    compiled = pulse.compile(rabi, quantum_system=stored)
    amplitudes = np.linspace(0.01, 0.12, 12)
    excited = [_excited(compiled.lower(q, float(a)), true) for a in amplitudes]
    # P1 = sin^2(rate A S / 2) below pi: each point gives the rate.
    rates = [
        2 * math.asin(math.sqrt(p)) / (a * _AREA_NS)
        for p, a in zip(excited, amplitudes, strict=True)
    ]
    measured = float(np.median(rates))
    assert measured == pytest.approx(1.03, rel=1e-4)

    pi = pulse.compile(_pi, quantum_system=stored)
    before = _excited(pi.lower(q), true)
    assert before < 0.998
    physical = stored.physical_qudits[0]
    tuned = stored.replace(
        qudits={
            0: physical.replace(drive=physical.drive.replace(amplitude_scale_rad_per_ns=measured))
        }
    )
    after = _excited(pulse.compile(_pi, quantum_system=tuned).lower(tuned.qudits[0]), true)
    assert after > 1 - 1e-7

    # A residual of the X gate alone, on top of the rate: X tuned to 1.004 pi.
    x = DragPulse(duration_ns=40.0, sigma_ns=10.0, area_rad=math.pi * 1.004)
    with_x = tuned.replace(qudits={0: tuned.physical_qudits[0].replace(calibrations={X: x})})
    found = with_x.qudits[0].get_calibration(X)
    assert found.area_rad is None
    assert found.amplitude == pytest.approx(math.pi * 1.004 / (measured * _AREA_NS), rel=1e-12)
    assert with_x.qudits[0].get_calibration(X90).amplitude == pytest.approx(found.amplitude / 2)
    assert with_x.qudits[0].get_calibration(Y).phase_rad == pytest.approx(math.pi / 2)

    @pulse.kernel
    def x_gate(q):
        d = get_drive_line(q)
        drive(d, d.get_calibration(pulse.gates.X))

    turned = _excited(pulse.compile(x_gate, quantum_system=with_x).lower(with_x.qudits[0]), true)
    assert turned == pytest.approx(math.sin(math.pi * 1.004 / 2) ** 2, abs=1e-6)


def _calibration_entries(data):
    """Every calibration entry of a system file's data."""
    if isinstance(data, dict):
        if "gate" in data and "duration_ns" in data:
            return [data]
        return [e for value in data.values() for e in _calibration_entries(value)]
    if isinstance(data, list):
        return [e for value in data for e in _calibration_entries(value)]
    return []


def test_a_calibration_gives_an_amplitude_or_an_area_and_files_keep_it():
    with pytest.raises(pulse.InvalidValueError, match="give one of them"):
        DragPulse(duration_ns=40.0, sigma_ns=10.0, amplitude=0.1, area_rad=math.pi)
    x = DragPulse(duration_ns=40.0, sigma_ns=10.0, area_rad=math.pi * 1.004)
    assert repr(x) == f"DragPulse(duration_ns=40.0, sigma_ns=10.0, area_rad={math.pi * 1.004!r})"
    qs = _chip()

    def with_x(pulse_):
        return qs.replace(qudits={0: qs.physical_qudits[0].replace(calibrations={X: pulse_})})

    tuned = with_x(x)
    (entry,) = _calibration_entries(tuned.as_dict())
    assert entry["area_rad"] == math.pi * 1.004
    again = pulse.QuantumSystem.from_dict(tuned.as_dict())
    assert again.physical_qudits[0].get_calibration(X) == tuned.physical_qudits[0].get_calibration(
        X
    )
    # A pulse without it is written as before the field, and read back.
    plain = with_x(DragPulse(duration_ns=40.0, sigma_ns=10.0))
    (entry,) = _calibration_entries(plain.as_dict())
    assert set(entry) == {"gate", "duration_ns", "sigma_ns", "amplitude", "beta_ns", "phase_rad"}
    assert pulse.QuantumSystem.from_dict(plain.as_dict()) == plain


def test_an_area_sweep_compiles_once():
    @pulse.kernel
    def sweep(q, area: float):
        d = get_drive_line(q)
        drive(d, gaussian(40 * pulse.ns, area=area, tone=d.tone))

    compiled = pulse.compile(sweep, quantum_system=SURFACE17)
    q = SURFACE17.qudits[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        amplitudes = [
            _events(compiled.lower(q, float(area)))[0]["waveform"]["params"]["amplitude"]
            for area in np.linspace(-math.pi, math.pi, 51)
        ]
    assert compiled.cache_info().compiled == 1
    assert amplitudes == pytest.approx(list(np.linspace(-math.pi, math.pi, 51) / _AREA_NS))


def test_an_area_sweep_without_a_length_compiles_once_and_solves_each_length():
    # A length solved for each call's area: rounded up in the module, as a
    # compile for each value rounds it.
    box = pulse.Controller(clock_ghz=2.0, drive_lines=[0], readout_lines=[0], max_amplitude=0.05)
    qs = _chip()

    @pulse.kernel
    def sweep(q, area: float):
        d = get_drive_line(q)
        drive(d, gaussian(area=area, tone=d.tone))
        drive(d, square(amplitude=0.02, area=area, tone=d.tone))
        drive(d, drag(amplitude=0.04, area=area, tone=d.tone))
        drive(d, gaussian_square(area=area, tone=d.tone))

    def each(area):
        @pulse.kernel
        def k(q):
            d = get_drive_line(q)
            drive(d, gaussian(area=area, tone=d.tone))
            drive(d, square(amplitude=0.02, area=area, tone=d.tone))
            drive(d, drag(amplitude=0.04, area=area, tone=d.tone))
            drive(d, gaussian_square(area=area, tone=d.tone))

        return pulse.compile(k, quantum_system=qs, control_system=box).lower(qs.qudits[0])

    compiled = pulse.compile(sweep, quantum_system=qs, control_system=box)
    areas = [float(a) for a in np.linspace(-2 * math.pi, 2 * math.pi, 51)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        swept = [_waveforms(compiled.lower(qs.qudits[0], area)) for area in areas]
    assert compiled.cache_info().compiled == 1
    lengths = set()
    for area, waveforms in zip(areas, swept, strict=True):
        expected = _waveforms(each(area))
        for got, want in zip(waveforms, expected, strict=True):
            assert got["shape"] == want["shape"]
            params, wanted = got["params"], want["params"]
            assert params["duration"] == wanted["duration"], (area, got, want)
            assert params == pytest.approx(wanted, rel=1e-12, abs=1e-15), (area, got, want)
            assert abs(params["amplitude"]) <= 0.05
        lengths.add(tuple(w["params"]["duration"] for w in waveforms))
    # The bandwidth floor sets the Gaussian's shortest length, the amplitude
    # limit the longer ones.
    assert len(lengths) > 10
    gaussians = sorted({n[0] for n in lengths})
    assert len(gaussians) > 5 and [n[0] for n in lengths].count(gaussians[0]) > 1


def test_a_runtime_area_with_a_fixed_sigma_needs_a_length():
    @pulse.kernel
    def k(q, area: float):
        d = get_drive_line(q)
        drive(d, gaussian(amplitude=0.05, sigma=10 * pulse.ns, area=area, tone=d.tone))

    with pytest.raises(pulse.CompilationError, match="leave sigma out"):
        pulse.compile(k, quantum_system=SURFACE17).lower(SURFACE17.qudits[0], 1.0)


def test_a_call_whose_area_is_not_finite_is_refused():
    @pulse.kernel
    def k(q, area: float):
        d = get_drive_line(q)
        drive(d, square(amplitude=0.05, area=area, tone=d.tone))

    compiled = pulse.compile(k, quantum_system=SURFACE17)
    assert _waveforms(compiled.lower(SURFACE17.qudits[0], 2.5))[0]["params"]["duration"] == 100
    for bad in (math.nan, math.inf):
        # inf is refused as an argument, or by the length it gives.
        with pytest.raises(pulse.PulseError, match="argument .area. is|2..53 cycles"):
            compiled.lower(SURFACE17.qudits[0], bad).export_to_controller()


# ── Driven elsewhere ────────────────────────────────────────────────────────


def _scaled(waveform):
    """The factor of a waveform driven at a tone or on a line of another
    Rabi rate than its tone='s, and the waveform it scales."""
    assert waveform["shape"] == "scale"
    (inner,) = waveform["of"]
    return waveform["params"]["factor"], inner


def test_a_waveform_driven_at_another_tone_is_solved_again_for_it():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        w = gaussian(40 * pulse.ns, area=math.pi, tone=d.tones[(1, 2)])
        drive(d, w)
        drive(d, w, tone=d.tones[(1, 2)])

    there, here = _waveforms(k.lower(SURFACE17.qudits[0]))
    # The ladder's (1, 2) is sqrt(2) faster: on (0, 1) the same pi takes
    # sqrt(2) the amplitude; the length stays the one solved for tone=.
    factor, inner = _scaled(there)
    assert factor == pytest.approx(math.sqrt(2))
    assert inner == here
    assert here["params"]["duration"] == 80.0
    assert here["params"]["amplitude"] == pytest.approx(math.pi / _AREA_NS / math.sqrt(2))


def test_a_runtime_area_is_solved_again_at_another_tone():
    @pulse.kernel
    def k(q, area: float):
        d = get_drive_line(q)
        drive(d, gaussian(40 * pulse.ns, area=area, tone=d.tones[(1, 2)]))

    compiled = pulse.compile(k, quantum_system=SURFACE17)
    for area in (-1.0, 0.5, math.pi):
        (waveform,) = _waveforms(compiled.lower(SURFACE17.qudits[0], area))
        factor, inner = _scaled(waveform)
        assert factor * inner["params"]["amplitude"] == pytest.approx(area / _AREA_NS)
    assert compiled.cache_info().compiled == 1


def test_a_named_line_of_its_own_rate_solves_the_waveform_again():
    ef = DriveLine(0, name="ef", transition=(1, 2), amplitude_scale_rad_per_ns=0.08)
    control = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[DriveLine(0, name="ge"), ef], readout_lines=[0])]
    )
    qs = pulse.quantum_system("transmon_surface17", layout=[0], control_system=control)

    @pulse.kernel
    def k(q):
        ge = get_drive_line(q, line="ge")
        line = get_drive_line(q, line="ef")
        made = gaussian(40 * pulse.ns, area=math.pi, tone=ge.tones[(1, 2)])
        drive(line, made)
        drive(line, gaussian(40 * pulse.ns, area=math.pi, tone=line.tone))

    moved, solved = _waveforms(k.lower(qs.qudits[0]))
    factor, inner = _scaled(moved)
    assert factor * inner["params"]["amplitude"] == pytest.approx(solved["params"]["amplitude"])
    assert solved["params"]["amplitude"] == pytest.approx(math.pi / (0.08 * _AREA_NS))


def test_a_waveform_of_a_nonlinear_drive_is_not_solved_again():
    class Saturating(Drive):
        __slots__ = ()

        def rabi_rate_rad_per_ns(self, amplitude, qudit, transition=(0, 1)):
            return math.tanh(amplitude) * (2.0 if transition == (1, 2) else 1.0)

    qs = pulse.quantum_system(
        name="odd",
        qudits={0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=-2e8, drive=Saturating())},
    )

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, gaussian(40 * pulse.ns, area=1.0, tone=d.tones[(1, 2)]))

    with pytest.raises(pulse.CompilationError, match="cannot be made again there"):
        k.lower(qs.qudits[0])


def test_a_broadcast_line_of_a_nonlinear_drive_takes_qudit():
    class Saturating(Drive):
        __slots__ = ()

        def rabi_rate_rad_per_ns(self, amplitude, qudit, transition=(0, 1)):
            return math.tanh(amplitude)

    qs = pulse.quantum_system(
        name="odd",
        qudits={
            i: PhysicalQudit(
                i, 5.0e9 + 1e8 * i, 0.0, 0.0, anharmonicity_hz=-2e8, drive=Saturating()
            )
            for i in range(2)
        },
    )
    box = pulse.Controller(
        clock_ghz=2.0,
        drive_lines=[DriveLine([0, 1], broadcast=True, frequency_hz=5.05e9)],
        readout_lines=[0, 1],
    )

    @pulse.kernel
    def any_qudit(a):
        d = get_drive_line(a)
        drive(d, gaussian(40, area=1.0, tone=d.tone))

    @pulse.kernel
    def of_b(a, b):
        d = get_drive_line(a)
        drive(d, gaussian(40, area=1.0, tone=d.tone, qudit=b))

    with pytest.raises(pulse.CompilationError, match="are not linear.*qudit="):
        pulse.compile(any_qudit, quantum_system=qs, control_system=box).lower(qs.qudits[0])
    pulse.compile(of_b, quantum_system=qs, control_system=box).lower(qs.qudits[0], qs.qudits[1])


# ── Kept with the waveform ──────────────────────────────────────────────────


def test_a_coupling_line_drive_of_an_area_waveform_is_refused():
    from cudaq_pulse.ops import get_coupling_line
    from cudaq_pulse.quantum_systems import Coupling

    from tests import test_load_coupling_lines as pumped_pair

    driven = MicrowaveDrive(amplitude_scale_rad_per_ns=1.0)
    system = pulse.quantum_system(
        name="pumped_pair",
        qudits={
            i: PhysicalQudit(i, f, 50.0, 30.0, anharmonicity_hz=None, drive=driven)
            for i, f in enumerate((5.0e9, 8.0e9))
        },
        couplings=[
            Coupling((0, 1), 0.0, operator=pumped_pair._two_photon, control=pumped_pair._pump)
        ],
        model=pumped_pair.OscillatorModel(levels={0: 4, 1: 3}),
        control_system=pumped_pair.machines("undelayed")[0],
    )

    @pulse.kernel
    def pumped(a, b):
        drive(get_coupling_line(a, b), gaussian(40, area=1.0, tone=get_drive_line(a).tone))

    with pytest.raises(pulse.CompilationError, match="driven on a coupling line"):
        pumped.lower(system.qudits[0], system.qudits[1])


def test_on_own_carriers_another_qudits_line_is_refused():
    qs = pulse.quantum_system(
        name="chip",
        qudits={
            i: PhysicalQudit(
                i,
                None,
                50.0,
                30.0,
                anharmonicity_hz=-2e8,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
            for i in range(2)
        },
        clock_ghz=1.0,
    )
    assert qs.frequency_frame == "own_carrier"

    @pulse.kernel
    def other(a, b):
        w = gaussian(40, area=1.0, tone=get_drive_line(a).tone)
        drive(get_drive_line(b), w)

    with pytest.raises(pulse.CompilationError, match="rotation of qudit 0.*drive line of qudit 1"):
        other.lower(qs.qudits[0], qs.qudits[1])


def test_a_measured_branch_keeps_the_waveforms_rotation():
    @pulse.kernel
    def chosen(a, b):
        plain = gaussian(40, 0.1, 10)
        w = gaussian(40, area=1.0, tone=get_drive_line(a).tone)
        m = readout(get_readout_line(a), square(16, 0.05))
        if m:
            plain = w
        drive(get_drive_line(b), plain)

    with pytest.raises(pulse.CompilationError, match="rotation of qudit 0.*drive line of qudit 1"):
        chosen.lower(SURFACE17.qudits[0], SURFACE17.qudits[1])


def test_a_loop_keeps_the_waveforms_rotation():
    @pulse.kernel
    def carried(a, b, rounds: int):
        w = gaussian(40, area=1.0, tone=get_drive_line(a).tone)
        for _ in range(rounds):
            w = -w
            drive(get_drive_line(b), w)

    with pytest.raises(pulse.CompilationError, match="rotation of qudit 0.*drive line of qudit 1"):
        pulse.compile(carried, quantum_system=SURFACE17).lower(
            SURFACE17.qudits[0], SURFACE17.qudits[1], 3
        )


def test_a_loop_left_early_keeps_the_waveforms_rotation():
    @pulse.kernel
    def left(a, b, rounds: int):
        r = get_readout_line(a)
        for _ in range(rounds):
            m = readout(r, square(16, 0.05))
            if not m:
                break
            # Made after the loop's exit watches the builder.
            w = gaussian(40, area=1.0, tone=get_drive_line(a).tone)
            drive(get_drive_line(b), w)

    with pytest.raises(pulse.CompilationError, match="rotation of qudit 0.*drive line of qudit 1"):
        pulse.compile(left, quantum_system=SURFACE17).lower(
            SURFACE17.qudits[0], SURFACE17.qudits[1], 3
        )


def test_a_combined_condition_keeps_the_waveforms_rotation():
    @pulse.kernel
    def combined(a, b):
        m = readout(get_readout_line(a), square(16, 0.05))
        n = readout(get_readout_line(b), square(16, 0.05))
        if m and n:
            # Made after the condition watches the builder.
            drive(get_drive_line(b), gaussian(40, area=1.0, tone=get_drive_line(a).tone))

    with pytest.raises(pulse.CompilationError, match="rotation of qudit 0.*drive line of qudit 1"):
        combined.lower(SURFACE17.qudits[0], SURFACE17.qudits[1])


def test_a_sum_of_area_waveforms_is_solved_again_and_a_mixed_one_is_refused():
    @pulse.kernel
    def both(q):
        d = get_drive_line(q)
        w = gaussian(40, area=1.0, tone=d.tone) + gaussian(40, area=0.5, tone=d.tone)
        drive(d, w, tone=d.tones[(1, 2)])

    @pulse.kernel
    def mixed(q):
        d = get_drive_line(q)
        w = gaussian(40, area=1.0, tone=d.tone) + gaussian(40, 0.1, 10)
        drive(d, w, tone=d.tones[(1, 2)])

    (waveform,) = _waveforms(both.lower(SURFACE17.qudits[0]))
    assert _scaled(waveform)[0] == pytest.approx(1 / math.sqrt(2))
    with pytest.raises(pulse.CompilationError, match="holds more than that waveform scaled"):
        mixed.lower(SURFACE17.qudits[0])


# ── Bounded work ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("shape", ["gaussian", "drag"])
def test_a_sigma_never_clear_of_the_neighbour_is_refused_at_once(shape):
    namespace = {"pulse": pulse, "math": math}
    exec(
        "def body(q):\n"
        "    d = get_drive_line(q)\n"
        f"    drive(d, {shape}(sigma=2 * pulse.ns, area=math.pi, tone=d.tone))\n",
        namespace,
    )
    with pytest.raises(pulse.CompilationError, match="never clear.*sigma of at least"):
        pulse.kernel(namespace["body"]).lower(SURFACE17.qudits[0])


def test_a_gaussian_square_of_a_given_sigma_is_checked_for_its_edges():
    @pulse.kernel
    def narrow(q):
        d = get_drive_line(q)
        drive(d, gaussian_square(sigma=1 * pulse.ns, area=math.pi, tone=d.tone))

    @pulse.kernel
    def wide(q):
        d = get_drive_line(q)
        drive(d, gaussian_square(sigma=10 * pulse.ns, area=math.pi, tone=d.tone))

    with pytest.raises(pulse.CompilationError, match="edges of sigma 1 ns is not clear"):
        narrow.lower(SURFACE17.qudits[0])
    wide.lower(SURFACE17.qudits[0])


@pytest.mark.parametrize("shape", ["square", "cosine", "gaussian", "tanh_ramp"])
def test_the_stored_crossings_are_the_computed_ones(shape):
    from cudaq_pulse.kernel import _area

    assert _area._crossing_of(shape) == pytest.approx(_area._CROSSINGS[shape], rel=1e-9)


def test_a_huge_runtime_area_is_refused_by_its_length():
    @pulse.kernel
    def k(q, area: float):
        d = get_drive_line(q)
        drive(d, square(amplitude=0.05, area=area, tone=d.tone))

    compiled = pulse.compile(k, quantum_system=SURFACE17)
    # need * k overflows to inf: the length is clamped past 2**53 cycles,
    # which the call's length check refuses, as the module would compute it.
    for huge in (1e307, -1e307, 1e300):
        with pytest.raises(pulse.PulseError, match="2..53 cycles"):
            compiled.lower(SURFACE17.qudits[0], huge).export_to_controller()

    @pulse.kernel
    def known(q):
        d = get_drive_line(q)
        drive(d, square(amplitude=0.05, area=1e307, tone=d.tone))

    with pytest.raises(pulse.CompilationError, match="no pulse of up to"):
        known.lower(SURFACE17.qudits[0])


def test_rounded_up_is_the_modules_rounding():
    from cudaq_pulse.kernel.ir_builder import Parameter, arithmetic_source, rounded_up

    x = Parameter("x", 0)
    source = arithmetic_source(rounded_up(x))
    assert source is not None

    def ceil(value):
        return eval(source, {"a": [value]})

    for value, want in ((-0.5, 0.0), (-0.0, 0.0), (2.0, 2.0), (2.5, 3.0), (-2.5, -2.0)):
        assert ceil(value) == want and math.copysign(1.0, ceil(value)) == math.copysign(1.0, want)
        assert rounded_up(value) == want
        assert math.copysign(1.0, rounded_up(value)) == math.copysign(1.0, want)
    for value, want in (
        (math.inf, 2.0**54),
        (math.nan, 2.0**54),
        (1e300, 2.0**54),
        (-math.inf, -(2.0**54)),
    ):
        assert ceil(value) == want
        assert rounded_up(value) == want


def test_a_solved_amplitude_never_passes_its_ceiling():
    # n = 2556 cycles: area / (rate n / clock) rounds one ulp over 0.05.
    qs = _chip(rate=0.3141592653589793)
    area = 20.07477705643878

    @pulse.kernel
    def known(q):
        d = get_drive_line(q)
        drive(d, square(amplitude=0.05, area=area, tone=d.tone))

    @pulse.kernel
    def runtime(q, area: float):
        d = get_drive_line(q)
        drive(d, square(amplitude=0.05, area=area, tone=d.tone))

    assert area * (1.0 / (0.3141592653589793 * 0.5)) / 2556 > 0.05
    for program in (
        known.lower(qs.qudits[0]),
        pulse.compile(runtime, quantum_system=qs).lower(qs.qudits[0], area),
    ):
        (waveform,) = _waveforms(program)
        assert waveform["params"]["duration"] == 2556
        assert waveform["params"]["amplitude"] == 0.05


def test_a_ceiling_is_kept_when_the_waveform_is_driven_at_a_faster_rate():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        w = gaussian(amplitude=0.1, area=math.pi, tone=d.tones[(1, 2)])
        drive(d, w)

    # Solved under 0.1 on (1, 2), sqrt(2) faster: on (0, 1) it takes more.
    with pytest.raises(pulse.CompilationError, match="above its amplitude= ceiling of 0.1"):
        k.lower(SURFACE17.qudits[0])
