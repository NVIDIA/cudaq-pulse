# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The photons a readout holds belong to the device: DispersiveReadout's
photons_at_unit_amplitude, derived from the READOUT calibration when left
out, and drifted as the line's attenuation drifts."""

from __future__ import annotations

import json
import math

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit, ReadoutPulse
from cudaq_pulse.quantum_systems.drift import Drift
from cudaq_pulse.runtime._attributes import _resonator
from cudaq_pulse.runtime._calls import IQModel

TAU = 2000.0


def _device(amplitude=0.05, **readout):
    fields = {"dispersive_shift_hz": -2e6, "linewidth_hz": 6.3e6}
    fields.update(readout)
    qudit = PhysicalQudit(
        index=0,
        frequency_hz=5e9,
        anharmonicity_hz=-2e8,
        t1_us=0.0,
        t2_star_us=0.0,
        readout=DispersiveReadout(**fields),
        calibrations={pulse.gates.READOUT: ReadoutPulse(amplitude=amplitude, duration_ns=TAU)},
    )
    return pulse.quantum_system(name="sim", qudits={0: qudit})


def _center(dev, amplitude):
    # A long flat readout: the steady state's point.
    return IQModel(dev._description, (0,), decay=False).center(0, 0, math.nan, amplitude, TAU)


def _steady(photons_at_unit, amplitude, chi_hz=-2e6, linewidth_hz=6.3e6):
    # sqrt(eta kappa tau) |alpha_0|, alpha_0 = epsilon u / (kappa / 2 - i 2 pi chi) at |0>,
    # whose magnitude is sqrt(photons) u midway.
    kappa = 2 * math.pi * linewidth_hz * 1e-9
    epsilon = math.sqrt(photons_at_unit) * abs(complex(kappa / 2, 2 * math.pi * chi_hz * 1e-9))
    alpha = epsilon * amplitude / abs(complex(kappa / 2, -2 * math.pi * chi_hz * 1e-9))
    return math.sqrt(0.5 * kappa * TAU) * alpha


def test_left_out_the_readout_calibration_holds_4_photons():
    for amplitude in (0.05, 0.2, None):
        dev = _device(amplitude=amplitude)
        assert dev.physical_qudits[0].readout.photons_at_unit_amplitude is None
        driven = amplitude or 1.0
        stated = _device(amplitude=amplitude, photons_at_unit_amplitude=4 / driven**2)
        assert _center(dev, driven) == pytest.approx(_center(stated, driven), rel=1e-12)
        assert _resonator(dev._description, 0)[5] == pytest.approx(4 / driven**2)


def test_a_point_grows_as_the_square_root_of_the_photons():
    one = _device(photons_at_unit_amplitude=400.0)
    four = _device(photons_at_unit_amplitude=1600.0)
    assert abs(_center(four, 0.05)) == pytest.approx(2 * abs(_center(one, 0.05)), rel=1e-12)
    # Against the steady state: the ring-up of a 2 us window costs ~1 / (kappa/2 tau).
    assert abs(_center(four, 0.05)) == pytest.approx(_steady(1600.0, 0.05), rel=0.03)
    # And as the amplitude driven, which no published amplitude rescales.
    assert abs(_center(four, 0.1)) == pytest.approx(2 * abs(_center(four, 0.05)), rel=1e-12)


def test_a_drift_of_the_photons_moves_the_points_and_the_crosstalk_alike():
    def attenuating(calibrated, seconds, w):
        return calibrated * (1 - 0.25 * seconds / 3600)

    dev = _device()
    drift = Drift({0: {"readout": {"photons_at_unit_amplitude": attenuating}}}, seed=1)
    start = _center(dev, 0.05)
    for hours, scale in ((0, 1.0), (1, 0.75), (2, 0.5)):
        aged = drift(dev, hours * 3600 * pulse.s)
        true = aged._true_system()._description
        point = IQModel(true, (0,), decay=False).center(0, 0, math.nan, 0.05, TAU)
        # The law starts from the derived 4 / 0.05**2 = 1600.
        assert abs(point) == pytest.approx(math.sqrt(scale) * abs(start), rel=1e-12)
        assert _resonator(true, 0)[5] == pytest.approx(1600.0 * scale)
    # Left as derived while the law keeps it.
    assert drift(dev, 0 * pulse.s).true_qudits[0].readout.photons_at_unit_amplitude is None


def test_calibrations_do_not_drift():
    with pytest.raises(pulse.InvalidValueError) as caught:
        Drift({0: {"calibrations": {"readout": {"amplitude": lambda c, s, w: c}}}}, seed=1)
    assert str(caught.value).startswith(
        "Drift names qudit 0's calibrations: calibrations are what the controller drives the "
        "lines with and do not drift; drift qudit 0's readout.photons_at_unit_amplitude "
        "(the line's attenuation)"
    )
    with pytest.raises(pulse.InvalidValueError, match=r"coupling \(0, 1\)'s calibrations"):
        Drift({(0, 1): {"calibrations": {"cz": {"duration_ns": lambda c, s, w: c}}}}, seed=1)


def test_a_file_that_gives_a_readout_pulse_photons_is_refused():
    dev = _device(photons_at_unit_amplitude=1600.0)
    data = dev.as_dict()
    assert data["qudits"][0]["readout"]["photons_at_unit_amplitude"] == 1600.0
    back = pulse.QuantumSystem.from_dict(json.loads(json.dumps(data)))
    assert back.physical_qudits[0].readout == dev.physical_qudits[0].readout
    [entry] = data["qudits"][0]["calibrations"]
    entry["photon_number"] = 4.0
    with pytest.raises(pulse.QuantumSystemDefinitionError) as caught:
        pulse.QuantumSystem.from_dict(data)
    text = str(caught.value)
    assert "qudits[0].calibrations[0]: ReadoutPulse has no photon_number" in text
    assert "photons_at_unit_amplitude = photon_number / amplitude**2 (here 4 / 0.05**2 = 1600)" in (
        text
    )
    # Without an amplitude, the file's photons were held at any amplitude.
    entry["amplitude"] = None
    with pytest.raises(pulse.QuantumSystemDefinitionError) as caught:
        pulse.QuantumSystem.from_dict(data)
    assert "photon_number / a**2, with a the amplitude the readouts drive at" in str(caught.value)


def test_a_readout_calibration_keeps_its_share_of_the_fingerprint():
    from cudaq_pulse.quantum_systems.base import _calibration_content

    # The photon number of 4 every READOUT held before (the pinned
    # fingerprints of test_dressed_frames hold the rest).
    calibration = ReadoutPulse(amplitude=0.05, duration_ns=TAU)
    assert _calibration_content(calibration) == (TAU, 0.05, None, None, 4.0)


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf])
def test_the_photons_at_unit_amplitude_are_checked(value):
    with pytest.raises(pulse.QuantumSystemDefinitionError, match="photons_at_unit_amplitude"):
        _device(photons_at_unit_amplitude=value)
