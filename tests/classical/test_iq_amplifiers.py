# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The receiver's gain and added noise: loss before the first amplifier and
an amplifier chain, combined by Friis's formula."""

from __future__ import annotations

import json
import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import Amplifier, DispersiveReadout, PhysicalQudit, ReadoutPulse
from cudaq_pulse.runtime._calls import IQModel

F_R = 6.769e9
TWPA = Amplifier(gain_db=20.0, noise_temperature_k=0.3)
HEMT = Amplifier(gain_db=40.0, noise_temperature_k=3.0)
PUMP_OFF = Amplifier(gain_db=0.0, noise_temperature_k=0.3)


def _device(**readout):
    fields = {"frequency_hz": F_R, "dispersive_shift_hz": -2e6, "linewidth_hz": 6.3e6}
    fields.update(readout)
    qudit = PhysicalQudit(
        index=0,
        frequency_hz=5e9,
        anharmonicity_hz=-2e8,
        t1_us=0.0,
        t2_star_us=0.0,
        readout=DispersiveReadout(**fields),
        calibrations={pulse.gates.READOUT: ReadoutPulse(amplitude=0.05)},
    )
    return pulse.quantum_system(name="sim", qudits={0: qudit})


def _model(**readout):
    return IQModel(_device(**readout)._description, (0,), decay=False)


def _added(temperature_k):
    # k_B T / (h f): the photons per quadrature a stage adds at the resonator.
    return 1.380649e-23 * temperature_k / (6.62607015e-34 * F_R)


@pytest.mark.parametrize(
    ("chain", "eta", "gain", "rounded"),
    [
        ((TWPA, HEMT), 10**-0.1 / (1 + 2 * (_added(0.3) + _added(3.0) / 100)), 1000.0, 0.262),
        ((PUMP_OFF, HEMT), 10**-0.1 / (1 + 2 * (_added(0.3) + _added(3.0))), 100.0, 0.037),
        ((HEMT,), 10**-0.1 / (1 + 2 * _added(3.0)), 100.0, 0.041),
    ],
)
def test_the_chain_gives_the_efficiency_by_friis_and_its_voltage_gain(chain, eta, gain, rounded):
    model = _model(loss_db=1.0, amplifiers=chain)
    got_eta, got_gain = model._receiver(0, F_R)
    assert got_eta == pytest.approx(eta, rel=1e-12)
    assert round(got_eta, 3) == rounded
    assert got_gain == pytest.approx(gain, rel=1e-12)


def test_efficiency_spreads_the_points_gain_scales_them_and_photons_move_the_mean():
    # Chain points are G (sqrt(T) signal + noise of variance T / (2 eta)),
    # T the loss's transmission: the chain's efficiency spreads them about
    # the same mean, its gain scales the mean and the spread alike.
    rng = np.random.default_rng(1)
    shots = 20000

    def cloud(model):
        points = np.array(
            [complex(*model.sample(rng, 0, (0, ()), F_R, 0.05, 300.0)) for _ in range(shots)]
        )
        return np.mean(points), np.std(points.real)

    plain = _model(efficiency=0.5)
    signal = plain.center(0, 0, F_R, 0.05, 300.0) / math.sqrt(0.5)
    for chain in ((TWPA, HEMT), (PUMP_OFF, HEMT)):
        model = _model(loss_db=1.0, amplifiers=chain)
        eta, gain = model._receiver(0, F_R)
        center = model.center(0, 0, F_R, 0.05, 300.0)
        through = 10**-0.05
        assert center == pytest.approx(gain * through * signal, rel=1e-12)
        mean, sd = cloud(model)
        spread = gain * through * math.sqrt(0.5 / eta)
        assert sd == pytest.approx(spread, rel=0.03)
        assert abs(mean - center) < 4 * spread * math.sqrt(2 / shots)
    # Without a chain the points are today's: sqrt(eta) of the signal, noise 1/2.
    mean, sd = cloud(plain)
    assert sd == pytest.approx(math.sqrt(0.5), rel=0.03)


def test_the_separation_over_the_spread_is_the_efficiencys_whatever_the_gain():
    chain = _model(loss_db=1.0, amplifiers=(TWPA, HEMT))
    eta, gain = chain._receiver(0, F_R)
    same = _model(efficiency=eta)
    sd_chain, sd_same = gain * 10**-0.05 * math.sqrt(0.5 / eta), math.sqrt(0.5)

    def separation(model):
        return abs(model.center(0, 1, F_R, 0.05, 300.0) - model.center(0, 0, F_R, 0.05, 300.0))

    assert separation(chain) / sd_chain == pytest.approx(separation(same) / sd_same, rel=1e-12)


def test_loss_without_a_chain_lowers_the_stated_efficiency():
    model = _model(efficiency=0.6, loss_db=3.0)
    eta, gain = model._receiver(0, F_R)
    assert gain is None
    assert eta == pytest.approx(0.6 * 10**-0.3)
    # Left out, the efficiency is 0.5.
    assert _model()._receiver(0, F_R) == (0.5, None)
    assert DispersiveReadout().efficiency is None


def test_a_drift_of_a_stage_gain_is_a_pump_dropout():
    from cudaq_pulse.quantum_systems.drift import Drift

    def pump_off(calibrated, seconds, w):
        return calibrated if seconds < 1800 else 0.0

    dev = _device(loss_db=1.0, amplifiers=(TWPA, HEMT))
    drift = Drift({0: {"readout": {"amplifiers": {0: {"gain_db": pump_off}}}}}, seed=3)
    for minutes, eta in ((10, 0.262), (40, 0.037)):
        aged = drift(dev, minutes * 60 * pulse.s)
        model = IQModel(aged._true_system()._description, (0,), decay=False)
        assert round(model._receiver(0, F_R)[0], 3) == eta
    assert aged.true_qudits[0].readout.amplifiers == (PUMP_OFF, HEMT)
    with pytest.raises(pulse.InvalidValueError, match=r"readout\.amplifiers\.2.*stages 0 to 1"):
        Drift({0: {"readout": {"amplifiers": {2: {"gain_db": pump_off}}}}}, seed=3)(dev, pulse.s)
    # Positions name stages only, and only under amplifiers.
    with pytest.raises(pulse.InvalidTypeError, match="by a str, got 0"):
        Drift({0: {"readout": {0: {"gain_db": pump_off}}}}, seed=3)
    with pytest.raises(pulse.InvalidTypeError, match="stages by position"):
        Drift({0: {"readout": {"amplifiers": {0: pump_off}}}}, seed=3)
    # The chain gives the efficiency, which no law moves.
    with pytest.raises(pulse.InvalidValueError, match="which the amplifier chain gives"):
        Drift({0: {"readout": {"efficiency": pump_off}}}, seed=3)(dev, pulse.s)


def test_a_drift_of_an_efficiency_left_out_starts_from_0_5():
    from cudaq_pulse.quantum_systems.drift import Drift

    def halved(calibrated, seconds, w):
        return calibrated if seconds < 1800 else calibrated / 2

    dev = _device()
    drift = Drift({0: {"readout": {"efficiency": halved}}}, seed=3)
    assert drift(dev, 60 * pulse.s).true_qudits[0].readout.efficiency is None
    assert drift(dev, 3600 * pulse.s).true_qudits[0].readout.efficiency == 0.25


def test_the_chain_round_trips_through_a_system_file():
    dev = _device(loss_db=1.0, amplifiers=(TWPA, HEMT))
    data = dev.as_dict()
    assert data["qudits"][0]["readout"]["amplifiers"] == [
        {"gain_db": 20.0, "noise_temperature_k": 0.3},
        {"gain_db": 40.0, "noise_temperature_k": 3.0},
    ]
    back = pulse.QuantumSystem.from_dict(json.loads(json.dumps(data)))
    assert back.physical_qudits[0].readout == dev.physical_qudits[0].readout
    data["qudits"][0]["readout"]["amplifiers"] = [{"gain_db": 20.0, "noise_k": 0.3}]
    with pytest.raises(pulse.QuantumSystemDefinitionError, match=r"amplifiers\[0\]\.noise_k"):
        pulse.QuantumSystem.from_dict(data)


def test_a_chain_needs_the_resonators_frequency():
    model = IQModel(_device(frequency_hz=None, amplifiers=(HEMT,))._description, (0,), decay=False)
    with pytest.raises(pulse.UnsupportedError, match="resonator's frequency"):
        model.center(0, 0, math.nan, 0.05, 300.0)


def test_efficiency_left_out_is_0_5_to_the_fingerprint():
    from cudaq_pulse._device import _readout_content

    for stated in ({}, {"phase_rad": 0.3}, {"loss_db": 2.0}):
        left_out = DispersiveReadout(**stated)
        assert _readout_content(left_out) == _readout_content(
            DispersiveReadout(efficiency=0.5, **stated)
        )
        assert _readout_content(left_out) != _readout_content(
            DispersiveReadout(efficiency=0.4, **stated)
        )


def test_a_system_file_writes_the_receivers_fields_only_when_stated():
    plain = _device(efficiency=0.5).as_dict()
    readout = plain["qudits"][0]["readout"]
    assert readout["efficiency"] == 0.5
    for key in ("phase_rad", "delay_ns", "loss_db", "amplifiers", "photons_at_unit_amplitude"):
        assert key not in readout
    text = json.dumps(plain, sort_keys=True)
    again = pulse.QuantumSystem.from_dict(json.loads(text)).as_dict()
    assert json.dumps(again, sort_keys=True) == text
    assert "efficiency" not in _device().as_dict()["qudits"][0]["readout"]
    stated = _device(phase_rad=0.3, photons_at_unit_amplitude=900.0).as_dict()
    assert stated["qudits"][0]["readout"]["phase_rad"] == 0.3
    assert stated["qudits"][0]["readout"]["photons_at_unit_amplitude"] == 900.0


def test_a_numpy_readout_amplitude_sets_the_photons():
    from cudaq_pulse.quantum_systems.base import _unit_photons

    for amplitude in (0.05, np.float64(0.05), np.float32(0.05)):
        qudit = PhysicalQudit(
            index=0,
            frequency_hz=5e9,
            anharmonicity_hz=-2e8,
            t1_us=0.0,
            t2_star_us=0.0,
            readout=DispersiveReadout(dispersive_shift_hz=-2e6, linewidth_hz=6.3e6),
            calibrations={pulse.gates.READOUT: ReadoutPulse(amplitude=amplitude)},
        )
        assert _unit_photons(qudit) == pytest.approx(4.0 / 0.05**2, rel=1e-6)


@pytest.mark.parametrize("amplitude", [0.05 + 0.01j, math.nan, "0.05"])
def test_a_readout_amplitude_that_is_not_a_real_number_is_refused(amplitude):
    from cudaq_pulse.quantum_systems.base import _unit_photons

    qudit = PhysicalQudit(
        index=0,
        frequency_hz=5e9,
        anharmonicity_hz=-2e8,
        t1_us=0.0,
        t2_star_us=0.0,
        readout=DispersiveReadout(dispersive_shift_hz=-2e6, linewidth_hz=6.3e6),
        calibrations={pulse.gates.READOUT: ReadoutPulse(amplitude=amplitude)},
    )
    with pytest.raises(pulse.InvalidValueError, match="READOUT amplitude sets the photons"):
        _unit_photons(qudit)
