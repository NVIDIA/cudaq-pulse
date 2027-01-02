# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qudit tunings, coupling controls and charge couplings: the fields a
qudit and a coupling have for their coupling lines (``PhysicalQudit(...,
tuning=)``, ``Coupling(..., control=, charge_coupling_hz=)``), what a
system file and a pickle hold of them, and that a qudit and a coupling
without them are what they were."""

from __future__ import annotations

import inspect
import json
import pickle
import subprocess
import sys
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.ops import drive, get_coupling_line, get_drive_line, square
from cudaq_pulse.quantum_systems import Coupling, FluxCZ, Offset, PhysicalQudit
from cudaq_pulse.quantum_systems.calibration import shipped_calibration
from cudaq_pulse.quantum_systems.transmon_model import TransmonCircuit
from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning, Table
from cudaq_pulse.systems import transmon_surface17

D4, X2 = 3, 10
FLUX = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.5)


def flux_function(amplitude):
    """A tuning written as a function: FLUX's frequency and anharmonicity."""
    return FLUX(amplitude)


def exchange_function(amplitude):
    """A control written as a function: 5.7 MHz at 0, 10 MHz per unit."""
    return 5.7e6 + 1.0e7 * np.asarray(amplitude)


@pytest.fixture(scope="module")
def shipped():
    return pulse.quantum_system("transmon_surface17")


def _pair(control=None, tunings=(None, None), charge=None, strength=5.7e6, **more):
    return pulse.quantum_system(
        name="pair",
        qudits={
            i: PhysicalQudit(i, f, 50.0, 30.0, anharmonicity_hz=-2.0e8, tuning=t)
            for i, (f, t) in enumerate(zip([4.8e9, 6.9e9], tunings, strict=True))
        },
        couplings=[Coupling((0, 1), strength, control=control, charge_coupling_hz=charge)],
        **more,
    )


def _tuned(system, index, tuning):
    """*system* with qudit *index* given *tuning*, as main changes one qudit."""
    qudits = system.physical_qudits
    return system.replace(qudits={**qudits, index: qudits[index].replace(tuning=tuning)})


def test_every_shipped_qudit_is_tuned_by_its_calibrated_circuit(shipped):
    cal = shipped_calibration("transmon_surface17")
    for q in shipped.physical_qudits.values():
        tuning = q.tuning
        assert isinstance(tuning, FluxTuning) and tuning.unit == "flux_quantum"
        assert tuning.source.startswith(f"transmon_surface17 calibration, qudits.{q.label}:")
        assert cal.value("qudits", q.label, "ec") == tuning.ec_hz
        assert tuning.idle_flux == cal.idle_flux(q.label)
        # The circuit is fitted to the published idle frequency.
        assert tuning.frequency_at(0.0) == pytest.approx(q.frequency_hz, abs=1e3)
        assert tuning.anharmonicity_at(0.0) == pytest.approx(q.anharmonicity_hz, abs=1e3)
        # Called, it gives both.
        assert tuning(0.0) == (tuning.frequency_at(0.0), tuning.anharmonicity_at(0.0))
        # Made once, when first read.
        assert q.tuning is tuning


def test_frequency_at_is_the_circuit_and_the_calibration_conversion(shipped):
    cal = shipped_calibration("transmon_surface17")
    d4 = shipped.physical_qudits[D4].tuning
    circuit = TransmonCircuit(d4.ec_hz, d4.ej_max_hz, d4.asymmetry)
    for amplitude in (-0.3, -0.1, 0.0):
        flux = 0.5 + amplitude
        assert d4.frequency_at(amplitude) == pytest.approx(circuit.f01_hz(flux), rel=1e-12)
        assert d4.anharmonicity_at(amplitude) == pytest.approx(
            circuit.anharmonicity_hz(flux), rel=1e-9
        )
        assert d4.frequency_at(amplitude) - d4.frequency_at(0.0) == pytest.approx(
            cal.detuning_for_flux("D4", flux), rel=1e-9
        )


def test_amplitudes_are_signed_and_even_about_the_sweet_spot(shipped):
    d4 = shipped.physical_qudits[D4].tuning
    amplitudes = np.linspace(-0.3, 0.3, 13)
    frequencies = d4.frequency_at(amplitudes)
    assert frequencies.shape == (13,)
    np.testing.assert_allclose(frequencies, frequencies[::-1], rtol=1e-12)
    np.testing.assert_allclose(d4(amplitudes)[0], frequencies, rtol=1e-12)
    # A data qudit idles at its lower sweet spot: any flux tunes it up.
    assert np.all(frequencies >= d4.frequency_at(0.0) - 1.0)
    # amplitude_for inverts on the branch of the idle point.
    found = d4.amplitude_for(frequencies[:7])
    np.testing.assert_allclose(found, amplitudes[:7], atol=1e-7)
    assert d4.amplitude_for(5.276e9) == pytest.approx(-0.30148, abs=1e-4)
    with pytest.raises(pulse.InvalidValueError, match="outside the tuning range"):
        d4.amplitude_for(9e9)


def test_a_shipped_coupling_at_its_idle_point_is_its_strength(shipped):
    for c in shipped.couplings:
        g_c = c.charge_coupling_hz
        assert g_c == shipped_calibration("transmon_surface17").pair("X2-D4", 3).g_c_hz
        assert c.control is None
        a, b = (shipped.physical_qudits[q].tuning for q in c.qudits)
        # J_qq = g_c <0|n_a|1> <0|n_b|1> at the idle points.
        n_a, n_b = a._spectrum(0.0, 2)[1], b._spectrum(0.0, 2)[1]
        assert g_c * n_a[0, 1] * n_b[0, 1] == pytest.approx(c.strength_hz, rel=1e-9)


def test_the_cz_operating_point_of_x2_d4(shipped):
    # Both qudits tuned: the data qudit to the interaction frequency, the
    # auxiliary's 1-2 transition there, so |11> meets |20>.
    c = shipped.coupling(shipped.qudits[X2], shipped.qudits[D4])
    d4, x2 = shipped.physical_qudits[D4].tuning, shipped.physical_qudits[X2].tuning
    interaction = c.get_calibration(pulse.gates.CZ).interaction_frequency_hz
    amplitudes = np.linspace(0.0, 0.3, 3001)
    f01, alpha = x2(amplitudes)
    at_aux = float(np.interp(interaction, (f01 + alpha)[::-1], amplitudes[::-1]))
    at_data = d4.amplitude_for(interaction)
    assert d4(at_data)[0] == pytest.approx(interaction, abs=1e3)
    assert sum(x2(at_aux)) == pytest.approx(interaction, abs=2e5)
    n_d, n_a = d4._spectrum(at_data, 3)[1], x2._spectrum(at_aux, 3)[1]
    g_c = c.charge_coupling_hz
    assert g_c * n_a[0, 1] * n_d[0, 1] == pytest.approx(6.38e6, abs=0.01e6)
    assert g_c * n_a[1, 2] * n_d[0, 1] == pytest.approx(8.876e6, abs=0.01e6)
    # The same from the calibration's charge-coupled pair (data first there).
    pair = shipped_calibration("transmon_surface17").pair("X2-D4", 3)
    assert pair.g_c_hz == g_c
    np.testing.assert_allclose(pair.a.charge_matrix(0.5 + at_data, 3), n_d, atol=1e-9)
    np.testing.assert_allclose(pair.b.charge_matrix(at_aux, 3), n_a, atol=1e-9)


def test_an_exchange_control_and_a_table_are_callables():
    control = ExchangeControl(
        unit="volt", amplitudes=(-0.1, 0.0, 0.2), exchange_hz=(0.0, 5.7e6, 25.7e6)
    )
    pair = _pair(control)
    c = pair.couplings[0]
    assert c.control is control and pair.coupling(*pair.qudits).control is control
    assert control(0.0) == pytest.approx(5.7e6) and control(0.1) == pytest.approx(15.7e6)
    np.testing.assert_allclose(control(np.array([-0.05, 0.2])), [2.85e6, 25.7e6])
    assert control.at(0.1).exchange_hz == control(0.1) and control.at(0.1).frequencies_hz == {}
    with pytest.raises(pulse.InvalidValueError, match="given from -0.1 to 0.2 volt"):
        control(0.3)
    table = Table((-1.0, 0.0, 1.0), (4.8e9, 5.0e9, 4.9e9))
    assert table(0.5) == pytest.approx(4.95e9) and table.values == (4.8e9, 5.0e9, 4.9e9)
    np.testing.assert_allclose(table(np.array([-1.0, 0.0])), [4.8e9, 5.0e9])
    with pytest.raises(pulse.InvalidValueError, match="given from -1.0 to 1.0"):
        table(2.0)
    assert (
        repr(table)
        == "Table(amplitudes=(-1.0, 0.0, 1.0), values=(4800000000.0, 5000000000.0, 4900000000.0))"
    )


@pytest.mark.parametrize(
    ("control", "path", "match"),
    [
        (
            ExchangeControl(unit="volt", amplitudes=(0.0, 0.0), exchange_hz=(1.0, 2.0)),
            "control.amplitudes",
            "finite and increasing",
        ),
        (
            ExchangeControl(unit="volt", amplitudes=(0.1, 0.2), exchange_hz=(1.0, 2.0)),
            "control.amplitudes",
            "does not span the idle point",
        ),
        (
            ExchangeControl(unit="", amplitudes=(0.0, 0.2), exchange_hz=(1.0,)),
            "control.unit",
            "not the name of a unit",
        ),
        (Table((0.0, 1.0), (1.0, float("nan"))), "control.values", "must be finite"),
    ],
)
def test_a_control_with_problems_is_refused_at_its_path(control, path, match):
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        Coupling((0, 1), 5.7e6, control=control)
    assert "in the control of the coupling of qudits (0, 1)" in str(raised.value)
    assert any(p.path == path and match in p.message for p in raised.value.problems), str(
        raised.value
    )


def test_a_wrong_tuning_or_control_is_refused_even_when_falsy():
    with pytest.raises(pulse.InvalidTypeError, match="tuning of qudit 0 must be a callable"):
        PhysicalQudit(0, 4.8e9, 50.0, 30.0, tuning={})
    with pytest.raises(pulse.InvalidTypeError, match="must be a callable of the amplitude"):
        Coupling((0, 1), 5.7e6, control={})
    with pytest.raises(pulse.InvalidTypeError, match="got str"):
        Coupling([0, 1], 5.7e6, control="flux")
    outside = FLUX.replace(idle_flux=-0.1)
    with pytest.raises(pulse.QuantumSystemDefinitionError, match="between the sweet spots"):
        PhysicalQudit(0, 4.8e9, 50.0, 30.0, tuning=outside)
    # None is no tuning, no control.
    assert type(PhysicalQudit(0, 4.8e9, 50.0, 30.0, tuning=None)) is PhysicalQudit
    assert type(Coupling((0, 1), 5.7e6, control=None, charge_coupling_hz=None)) is Coupling


def test_a_charge_coupling_is_made_through_its_qudits_tunings(shipped):
    d4, x2 = shipped.physical_qudits[D4].tuning, shipped.physical_qudits[X2].tuning
    system = _pair(None, (d4, x2), 3.1e6)
    c = system.couplings[0]
    assert c.charge_coupling_hz == 3.1e6 and c.control is None
    assert "charge_coupling_hz=3100000.0" in repr(c)
    assert Coupling((0, 1), 5.7e6, charge_coupling_hz=3) == Coupling(
        (0, 1), 5.7e6, charge_coupling_hz=3.0
    )
    # Both qudits need a tuning.
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        _pair(None, (d4, None), 3.1e6)
    assert [(p.path, "qudit 1 has none" in p.message) for p in raised.value.problems] == [
        ("couplings[0].charge_coupling_hz", True)
    ]
    # A coupling is turned on by its own control or through its qudits, not both.
    with pytest.raises(pulse.InvalidValueError, match="a control and a charge coupling"):
        Coupling((0, 1), 5.7e6, control=exchange_function, charge_coupling_hz=3.1e6)
    for wrong in (-1.0, float("inf"), True, "3e6"):
        with pytest.raises(pulse.InvalidValueError, match="not a finite coupling above 0 Hz"):
            Coupling((0, 1), 5.7e6, charge_coupling_hz=wrong)


def test_the_published_system_and_untuned_systems_are_unchanged():
    published = transmon_surface17(calibration=None)
    # The shipped system's fingerprint: its tunings follow from its
    # calibration, which is in it; it changed once, when its readouts came to
    # state their assignment errors as a confusion matrix.
    assert pulse.quantum_system("transmon_surface17").fingerprint == (
        "27b8d67383fb02d91563be0399c358f9"
    )
    # Fingerprints of systems without tunings. The lattice's changed when it
    # came to publish X and X90.
    assert pulse.quantum_system("transmon_lattice:3").fingerprint == (
        "de741c19f038ae14e7f86524e31b72a7"
    )
    assert published.fingerprint == "4883a0a9567fc7c2b58d1ef919154605"
    assert _pair().fingerprint == "0cc289b040d470cdc776a0bc3d7526ca"
    # A qudit and a coupling without them are of their classes, as they were.
    plain = _pair()
    assert type(plain) is pulse.QuantumSystem
    q, c = plain.physical_qudits[0], plain.couplings[0]
    assert type(q) is PhysicalQudit and type(c) is Coupling
    assert q.tuning is None and c.control is None and c.charge_coupling_hz is None
    assert transmon_surface17(calibration=None).physical_qudits[D4].tuning is None
    lattice = pulse.quantum_system("transmon_lattice:2")
    assert lattice.physical_qudits[0].tuning is None and lattice.couplings[0].control is None
    data = plain.as_dict()
    assert not {"tunings", "controls", "interactions"} & data.keys()


def test_a_qudit_with_a_tuning_is_a_physical_qudit_with_its_tuning():
    plain = _pair()
    tuned = _pair(None, (FLUX, None))
    q = tuned.physical_qudits[0]
    assert isinstance(q, PhysicalQudit) and type(q) is not PhysicalQudit
    assert type(q).__name__ == "PhysicalQudit" and q.tuning == FLUX
    assert repr(q).startswith("PhysicalQudit(index=0, ") and repr(q).endswith(f"tuning={FLUX!r})")
    assert tuned != plain and tuned == _tuned(plain, 0, FLUX)
    assert hash(tuned) == hash(_tuned(plain, 0, FLUX))
    assert q != plain.physical_qudits[0] and plain.physical_qudits[0] != q
    assert q == plain.physical_qudits[0].replace(tuning=FLUX)
    assert q.replace(t1_us=60.0).tuning == FLUX and q.replace(t1_us=60.0).t1_us == 60.0
    assert type(q.replace(tuning=None)) is PhysicalQudit
    assert q.replace(tuning=None) == plain.physical_qudits[0]
    back = pickle.loads(pickle.dumps(tuned))
    assert back == tuned and back.physical_qudits[0].tuning == FLUX
    # Its variants keep it.
    assert tuned.replace(layout=[1, 0]).physical_qudits[0].tuning == FLUX
    assert tuned.replace(name="other").physical_qudits[0].tuning == FLUX
    both = tuned.replace(couplings=[Coupling((0, 1), 5.7e6, control=exchange_function)])
    assert both.physical_qudits[0].tuning == FLUX
    assert both.couplings[0].control is exchange_function
    # A coupling with a control, likewise.
    c = both.couplings[0]
    assert type(c).__name__ == "Coupling" and isinstance(c, Coupling) and type(c) is not Coupling
    assert c.replace(strength_hz=5.7e6) == c and c.replace(control=None) == plain.couplings[0]
    assert type(c.replace(control=None)) is Coupling
    assert c != plain.couplings[0] and plain.couplings[0] != c


def test_replace_keeps_a_shipped_tuning_where_no_field_of_it_changes(shipped):
    for q in shipped.physical_qudits.values():
        kept = q.replace(t1_us=60.0)
        assert kept.tuning is q.tuning and kept.t1_us == 60.0
        given = q.replace(t1_us=60.0, tuning=q.tuning)
        assert kept == given and given == kept and hash(kept) == hash(given)
        # A value passed as it was changes nothing of the tuning.
        same = q.replace(
            t1_us=60.0, frequency_hz=q.frequency_hz, anharmonicity_hz=q.anharmonicity_hz
        )
        assert same == kept and same.tuning is q.tuning
        # It stays along a chain of copies and through a pickle.
        assert kept.replace(t2_star_us=20.0).tuning is q.tuning
        back = pickle.loads(pickle.dumps(kept))
        assert back == kept and back.tuning == q.tuning
        assert back.replace(t2_star_us=20.0).tuning == q.tuning
        # Back at its values, it is the shipped qudit again.
        restored = kept.replace(t1_us=q.t1_us)
        assert restored == q and q == restored
        assert kept.replace(tuning=None).tuning is None
        assert q.replace(t1_us=60.0, tuning=None).tuning is None
        # The tuning is the qudit's at its index: another index resets it.
        moved = q.index + len(shipped.physical_qudits)
        assert q.replace(index=moved).tuning is None
        assert kept.replace(index=moved).tuning is None
        assert q.replace(index=q.index).tuning is q.tuning
    # A tuning that was given stays, whatever changes.
    given = _pair(None, (FLUX, None)).physical_qudits[0]
    assert given.replace(frequency_hz=5.0e9, anharmonicity_hz=-2.1e8).tuning == FLUX


@pytest.mark.parametrize(
    "fields",
    [("frequency_hz",), ("anharmonicity_hz",), ("frequency_hz", "anharmonicity_hz")],
    ids="+".join,
)
def test_replace_resets_a_shipped_tuning_where_a_field_of_it_changes(shipped, fields):
    for q in shipped.physical_qudits.values():
        changes = {name: getattr(q, name) + 1.0e6 for name in fields}
        assert q.replace(**changes).tuning is None
        assert q.replace(t1_us=60.0, **changes).tuning is None
        # Also from a copy the tuning was carried over to, and a pickled one.
        kept = q.replace(t1_us=60.0)
        assert kept.tuning is q.tuning
        for copy in (kept, pickle.loads(pickle.dumps(kept))):
            reset = copy.replace(**changes)
            assert reset.tuning is None and type(reset) is PhysicalQudit
            # A reset tuning does not come back with a later copy.
            assert reset.replace(t2_star_us=20.0).tuning is None


@pytest.mark.level2
def test_a_coupling_line_pulse_after_a_replaced_t1_is_the_shipped_one(shipped):
    d4 = shipped.physical_qudits[D4].replace(t1_us=60.0)
    changed = shipped.replace(qudits={**shipped.physical_qudits, D4: d4})
    plus = np.array([1, 1], dtype=complex) / 2**0.5

    def phase(system):
        low = pulse.compile(_detune, quantum_system=system).lower(system.qudits[D4])
        rho = pulse.simulate(low, levels=2, initial_state=plus).density_matrix
        return float(np.angle(rho[0, 1]))

    assert phase(changed) == pytest.approx(phase(shipped), abs=1e-9)
    assert abs(phase(shipped)) > 0.1


def test_the_shipped_system_answers_for_what_its_calibration_gives(shipped):
    # Its qudits are what they were: they read their tunings when asked.
    assert type(shipped) is pulse.QuantumSystem
    assert all(type(q) is PhysicalQudit for q in shipped.physical_qudits.values())
    assert all(type(c) is Coupling for c in shipped.couplings)
    tuning = shipped.physical_qudits[D4].tuning
    assert isinstance(tuning, FluxTuning)
    assert tuning.source.startswith("transmon_surface17 calibration, qudits.D4:")
    assert shipped.coupling(shipped.qudits[X2], shipped.qudits[D4]).charge_coupling_hz == (
        pytest.approx(3.1214e6, rel=1e-4)
    )


def test_the_shipped_tunings_are_made_when_first_read():
    code = (
        "import sys, pickle, cudaq_pulse as pulse\n"
        "loaded = lambda: 'cudaq_pulse.quantum_systems.tuning' in sys.modules\n"
        "qs = pulse.quantum_system('transmon_surface17')\n"
        "qs.fingerprint, qs.as_dict(), pickle.dumps(qs), qs.replace(layout=[3, 10])\n"
        "pickle.dumps(qs.replace(layout=[3, 10]).replace(layout=[10, 3]))\n"
        "built = pulse.quantum_system(name='b', qudits=qs.physical_qudits, couplings=[])\n"
        "pickle.dumps(built.replace(layout=[3, 10])), built.as_dict()\n"
        "qs.physical_qudits, qs.couplings, qs.coupling(qs.qudits[10], qs.qudits[3])\n"
        "@pulse.kernel\n"
        "def k(q):\n"
        "    drive(get_drive_line(q), square(20, 0.1))\n"
        "k.lower(qs.qudits[0]).mlir()\n"
        "print(loaded() or 'cudaq_pulse.quantum_systems.components' in sys.modules)\n"
        "print(type(qs.physical_qudits[3].tuning).__name__, loaded())\n"
        "from cudaq_pulse.quantum_systems.drift import Drift, ParameterDrift\n"
        "drifting = Drift({3: ParameterDrift()}, seed=1)(qs, 3600 * pulse.s)\n"
        "print(type(drifting.true_qudits[3].tuning).__name__)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "FluxTuning", "True", "FluxTuning"]


def test_a_system_rebuilt_from_anothers_values_gives_the_same_tunings(shipped):
    # Built from the shipped qudits and couplings, with no calibration of
    # its own: its qudits are the calibrated ones, so they have their tunings.
    twin = pulse.quantum_system(
        name="twin", qudits=shipped.physical_qudits, couplings=shipped.couplings
    )
    assert twin.calibration is None
    assert twin.physical_qudits[D4].tuning is shipped.physical_qudits[D4].tuning
    # So are qudits of equal values.
    again = shipped.physical_qudits[D4].replace()
    assert again is not shipped.physical_qudits[D4] and again.tuning is not None
    # The system file holds nothing of them, and reads back as the system.
    data = json.loads(json.dumps(twin.as_dict()))
    assert not {"tunings", "controls", "interactions"} & data.keys()
    loaded = pulse.QuantumSystem.from_dict(data)
    assert loaded == twin and loaded.fingerprint == twin.fingerprint
    assert loaded.physical_qudits[D4].tuning == twin.physical_qudits[D4].tuning
    # A qudit whose frequency is changed is no longer the calibrated one.
    d4 = shipped.physical_qudits[D4]
    changed = d4.replace(frequency_hz=d4.frequency_hz + 1.0e6)
    variant = shipped.replace(qudits={**shipped.physical_qudits, D4: changed})
    assert variant.physical_qudits[D4].tuning is None
    assert variant.physical_qudits[X2].tuning is shipped.physical_qudits[X2].tuning
    # Giving it one changes what the system is.
    given = _tuned(variant, D4, shipped.physical_qudits[D4].tuning)
    assert given.physical_qudits[D4].tuning == shipped.physical_qudits[D4].tuning
    assert given.fingerprint != variant.fingerprint


def _my_lab():
    """The shipped calibration with D4's junction asymmetry changed (0.474
    to 0.30): another circuit, the same values of every qudit."""
    import copy

    from cudaq_pulse.quantum_systems.calibration import Calibration

    data = copy.deepcopy(shipped_calibration("transmon_surface17")._data)
    data["qudits"]["D4"]["asymmetry_d"]["value"] = 0.30
    return Calibration(data, name="my_lab")


def test_a_calibration_gives_its_qudits_their_tunings(shipped):
    mine = _my_lab()
    qs = transmon_surface17(calibration=mine)
    d4 = qs.physical_qudits[D4]
    assert d4.tuning.asymmetry == 0.30
    # A calibration that is not shipped is known by its values, not its name.
    assert d4.tuning.source.startswith("calibration, qudits.D4:")
    # At +0.2 flux quanta from its idle point, D4 is where my_lab's circuit
    # puts it, not where the shipped one does.
    assert d4.tuning.frequency_at(0.2) == pytest.approx(4.518225e9, abs=1e3)
    assert shipped.physical_qudits[D4].tuning.frequency_at(0.2) == pytest.approx(
        4.756205e9, abs=1e3
    )
    assert d4.tuning.frequency_at(0.2) == pytest.approx(
        mine.circuit("D4").f01_hz(mine.idle_flux("D4") + 0.2), rel=1e-12
    )
    # Every qudit with a circuit in the calibration has the calibration's,
    # and every calibrated pair its g_c.
    for q in qs.physical_qudits.values():
        assert q.tuning.source.startswith(f"calibration, qudits.{q.label}:")
        assert q.tuning.asymmetry == mine.circuit(q.label).asymmetry
    for c in qs.couplings:
        assert c.charge_coupling_hz == mine.charge_coupling_hz("X2-D4") and c.control is None
    # The shipped system is not changed by it.
    assert shipped.physical_qudits[D4].tuning.asymmetry == pytest.approx(0.4744, abs=1e-4)
    assert qs.fingerprint != shipped.fingerprint


def test_a_calibration_gives_a_charge_coupling_to_the_pairs_it_calibrates(shipped):
    import copy

    from cudaq_pulse.quantum_systems.calibration import Calibration

    data = copy.deepcopy(shipped_calibration("transmon_surface17")._data)
    g_c = data["coupling"]["charge_coupling_g_c"]
    g_c[g_c["used"]]["value"] *= 1.1
    mine = Calibration(data, name="mine")
    qs = transmon_surface17(calibration=mine)
    assert {c.charge_coupling_hz for c in qs.couplings} == {mine.charge_coupling_hz("X2-D4")}
    assert mine.charge_coupling_hz("X2-D4") != shipped.couplings[0].charge_coupling_hz
    # Qudits of the shipped values at other indices, in a system of their own:
    # X2-D4 with a control of its own, and D1-D2, a pair the calibration does
    # not calibrate.
    at = {0: X2, 1: D4, 2: 0, 3: 1}
    qudits = {k: shipped.physical_qudits[i].replace(index=k, t1_us=33.0) for k, i in at.items()}
    strength = shipped.coupling(shipped.qudits[X2], shipped.qudits[D4]).strength_hz

    def exchange(amplitude):
        return strength + 1.0e7 * np.asarray(amplitude)

    built = pulse.quantum_system(
        name="four",
        qudits=qudits,
        couplings=[Coupling((0, 1), strength, control=exchange), Coupling((2, 3), 1.0e6)],
        calibration=mine,
    )
    controlled, other = built.couplings
    assert controlled.control is exchange and controlled.charge_coupling_hz is None
    assert other.charge_coupling_hz is None and other.strength_hz == 1.0e6
    assert all(q.tuning is not None for q in built.physical_qudits.values())
    # A qudit whose circuit the calibration does not hold has no tuning from
    # it, and its pairs no charge coupling, which would need one.
    data = copy.deepcopy(data)
    data["qudits"]["D4"]["flux_quanta_capable"] = False
    without = Calibration(data, name="without")
    assert "D4" not in without.flux_qudits
    built = pulse.quantum_system(
        name="two",
        # Without the tuning replace() kept: D4 has only what *without* gives.
        qudits={0: qudits[0], 1: qudits[1].replace(tuning=None)},
        couplings=[Coupling((0, 1), strength)],
        calibration=without,
    )
    assert built.physical_qudits[1].tuning is None
    assert built.physical_qudits[0].tuning is not None
    assert built.couplings[0].charge_coupling_hz is None


def test_a_kernel_on_a_custom_calibrations_qudit_uses_its_circuit():
    @pulse.kernel
    def detune(q):
        get_drive_line(q)
        drive(get_coupling_line(q), square(40, 0.2))

    def simulated(q):
        qs = pulse.quantum_system(name="one", qudits={q.index: q})
        plus = np.array([1, 1], dtype=complex) / 2**0.5
        low = pulse.compile(detune, quantum_system=qs).lower(qs.qudits[0])
        return pulse.simulate(low, levels=2, initial_state=plus).density_matrix

    mine = _my_lab()
    d4 = transmon_surface17(calibration=mine).physical_qudits[D4]
    circuit = mine.circuit("D4")
    by_hand = FluxTuning(
        ec_hz=circuit.ec_hz,
        ej_max_hz=circuit.ej_max_hz,
        asymmetry=circuit.asymmetry,
        idle_flux=mine.idle_flux("D4"),
    )
    shipped_d4 = pulse.quantum_system("transmon_surface17").physical_qudits[D4]
    used = simulated(d4)
    np.testing.assert_allclose(used, simulated(d4.replace(tuning=by_hand)), atol=1e-12)
    # The shipped circuit would turn the state elsewhere.
    other = simulated(d4.replace(tuning=shipped_d4.tuning))
    assert abs(used[0, 1] - other[0, 1]) > 0.1


def test_the_shipped_calibration_given_again_gives_the_shipped_system():
    # The shipped calibration applied again: every qudit and coupling equals
    # the one it built and reads the same tuning or g_c, and the system's
    # fingerprint is the shipped one's.
    shipped = pulse.quantum_system("transmon_surface17")
    again = pulse.quantum_system("transmon_surface17", calibration="transmon_surface17")
    for i, q in shipped.physical_qudits.items():
        assert again.physical_qudits[i] == q
        assert again.physical_qudits[i].tuning == q.tuning is not None
    for a, b in zip(again.couplings, shipped.couplings, strict=True):
        assert a == b and a.charge_coupling_hz == b.charge_coupling_hz is not None
    assert again.fingerprint == shipped.fingerprint


def test_a_variant_keeps_its_tunings_in_another_process(shipped):
    from cudaq_pulse.controller import CouplingLine

    plain = shipped.replace(layout=[D4, X2])
    wired = shipped.replace(
        control_system=pulse.ControlSystem(
            controllers=[
                pulse.Controller().with_coupling_lines((CouplingLine(D4), CouplingLine(X2)))
            ]
        )
    )
    code = (
        "import sys, pickle, cudaq_pulse as pulse\n"
        "for line in sys.stdin.read().split():\n"
        "    qs = pickle.loads(bytes.fromhex(line))\n"
        "    lines = () if qs.control_system is None else "
        "qs.control_system.controllers[0].coupling_lines\n"
        "    c = qs._description.coupling(10, 3)\n"
        "    tuning = qs.physical_qudits[3].tuning\n"
        "    print(type(tuning).__name__, c.charge_coupling_hz > 0, len(lines))\n"
    )
    sent = "\n".join(pickle.dumps(qs).hex() for qs in (plain, wired))
    out = subprocess.run(
        [sys.executable, "-c", code], input=sent, capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["FluxTuning", "True", "0", "FluxTuning", "True", "2"]
    # A variant's coupling lines are checked when it is made.
    with pytest.raises(pulse.QuantumSystemDefinitionError, match="its exchange is made through"):
        shipped.replace(
            control_system=pulse.ControlSystem(
                controllers=[pulse.Controller().with_coupling_lines([CouplingLine((D4, X2))])]
            )
        )


def test_a_custom_calibrations_tunings_reach_another_process():
    # A custom calibration's qudits and pairs read what it gives them in
    # another process too: a variant wired with coupling lines, a qudit
    # alone, and a system of its qudits built without the calibration.
    import copy

    from cudaq_pulse.controller import CouplingLine
    from cudaq_pulse.quantum_systems.calibration import Calibration

    g_c = shipped_calibration("transmon_surface17").charge_coupling_hz("X2-D4")
    data = copy.deepcopy(_my_lab()._data)
    found = data["coupling"]["charge_coupling_g_c"]
    found[found["used"]]["value"] *= 1.1
    mine = Calibration(data, name="my_lab")
    qs = transmon_surface17(calibration=mine)
    wired = qs.replace(
        control_system=pulse.ControlSystem(
            controllers=[
                pulse.Controller().with_coupling_lines((CouplingLine(D4), CouplingLine(X2)))
            ]
        )
    )
    d4 = qs.physical_qudits[D4]
    alone = pulse.quantum_system(name="one", qudits={D4: d4})
    code = (
        "import sys, pickle, cudaq_pulse as pulse\n"
        "wired, d4, alone = (pickle.loads(bytes.fromhex(x)) for x in sys.stdin.read().split())\n"
        "print(wired.physical_qudits[3].tuning.frequency_at(0.2))\n"
        "print(wired._description.coupling(10, 3).charge_coupling_hz)\n"
        "print(d4.tuning.frequency_at(0.2), alone.physical_qudits[3].tuning.frequency_at(0.2))\n"
    )
    sent = "\n".join(pickle.dumps(x).hex() for x in (wired, d4, alone))
    out = subprocess.run(
        [sys.executable, "-c", code], input=sent, capture_output=True, text=True, check=True
    )
    at = d4.tuning.frequency_at(0.2)
    assert at == pytest.approx(4.518225e9, abs=1e3)
    assert [float(x) for x in out.stdout.split()] == [at, mine.charge_coupling_hz("X2-D4"), at, at]
    assert mine.charge_coupling_hz("X2-D4") == pytest.approx(g_c * 1.1)


def test_a_calibration_gives_a_tuning_without_pulses_and_to_qudits_that_share_them(shipped):
    # D1 and D2 given equal pulses share their calibrations; D3, whose
    # circuit the calibration holds, is given no pulse or readout error by
    # it. Each reads its circuit's tuning, and the system's fingerprint is
    # the same in another process.
    import copy

    from cudaq_pulse.quantum_systems.calibration import Calibration

    data = copy.deepcopy(_my_lab()._data)
    gates = data["single_qubit_gates"]
    gates["x"]["D2"] = copy.deepcopy(gates["x"]["D1"])
    gates["x12"]["D2"] = copy.deepcopy(gates["x12"]["D1"])
    for found in (gates["x"], gates["x12"], data["readout"]["assignment"]):
        found.pop("D3", None)
    mine = Calibration(data, name="shared")
    labels = ("D1", "D2", "D3")
    given = shipped.physical_qudits[shipped.qudit("D1").index]._calibrations
    qudits = {
        k: shipped.physical_qudits[shipped.qudit(label).index].replace(index=k, calibrations=given)
        for k, label in enumerate(labels)
    }
    qs = pulse.quantum_system(name="three", qudits=qudits, calibration=mine)
    one, two, three = (qs.physical_qudits[k] for k in range(3))
    # Each holds its own: a qudit reads its circuit whatever its label.
    assert one._calibrations == two._calibrations
    assert one._calibrations is not two._calibrations
    for k, label in enumerate(labels):
        assert qs.physical_qudits[k].tuning.asymmetry == mine.circuit(label).asymmetry
    assert dict(three._calibrations) == dict(given)
    code = "import sys, pickle\nprint(pickle.loads(bytes.fromhex(sys.stdin.read())).fingerprint)\n"
    out = subprocess.run(
        [sys.executable, "-c", code],
        input=pickle.dumps(qs).hex(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.split() == [qs.fingerprint]


def test_a_calibration_gives_equal_couplings_one_copy_of_their_calibrations(shipped):
    # Systems built again from the same qudits and couplings with the same
    # calibration share their couplings' calibrations, as without one.
    mine = _my_lab()
    built = [
        pulse.quantum_system(
            name="again",
            qudits=dict(shipped.physical_qudits),
            couplings=list(shipped.couplings),
            calibration=mine,
        )
        for _ in range(2)
    ]
    first, second = (qs.couplings for qs in built)
    assert first == second and first is not second
    assert all(a._calibrations is b._calibrations for a, b in zip(first, second, strict=True))
    assert all(c.charge_coupling_hz == mine.charge_coupling_hz("X2-D4") for c in second)


def test_a_system_of_a_custom_calibrations_qudits_has_its_own_fingerprint(shipped):
    # Equal qudits from calibrations of other circuits make systems of other
    # fingerprints, built without the calibration as with it; the system the
    # calibration builds keeps the dressed frequencies of the shipped one.
    d4 = transmon_surface17(calibration=_my_lab()).physical_qudits[D4]
    shipped_d4 = shipped.physical_qudits[D4]
    assert d4 == shipped_d4
    assert d4.tuning.asymmetry != shipped_d4.tuning.asymmetry
    one = pulse.quantum_system(name="one", qudits={D4: d4})
    other = pulse.quantum_system(name="one", qudits={D4: shipped_d4})
    assert one.fingerprint != other.fingerprint and one != other
    # Two calibrations of equal values under other names make one system.
    again = pulse.quantum_system(
        name="one", qudits={D4: transmon_surface17(calibration=_my_lab()).physical_qudits[D4]}
    )
    assert again.fingerprint == one.fingerprint


def _my_lab_coupled():
    """my_lab with its g_c 1.1 times the shipped one: another circuit for D4
    and another charge coupling for every pair, the same qudit values."""
    import copy

    from cudaq_pulse.quantum_systems.calibration import Calibration

    data = copy.deepcopy(_my_lab()._data)
    found = data["coupling"]["charge_coupling_g_c"]
    found[found["used"]]["value"] *= 1.1
    return Calibration(data, name="my_lab")


def _variants(qs):
    """Systems that hold what a custom calibration gave without holding the
    calibration: its variants and systems built from its qudits."""
    from cudaq_pulse.controller import CouplingLine

    wired = pulse.ControlSystem(
        controllers=[pulse.Controller().with_coupling_lines((CouplingLine(D4), CouplingLine(X2)))]
    )
    return {
        "layout": qs.replace(layout=list(reversed(qs.layout))),
        "clock": qs.replace(clock_ghz=2.0),
        "control": qs.replace(control_system=wired),
        "qudits": pulse.quantum_system(
            name="mine", qudits=dict(qs.physical_qudits), couplings=list(qs.couplings)
        ),
        "alone": pulse.quantum_system(name="one", qudits={D4: qs.physical_qudits[D4]}),
    }


def test_a_custom_calibrations_variants_read_back_equal_from_a_system_file(shipped):
    # The file holds the tuning and the charge coupling the calibration gave
    # (under "calibrated", with the calibration's fingerprint), so a system
    # without the calibration reads back equal, with its fingerprint, here
    # and in a process that never had the calibration.
    mine = _my_lab_coupled()
    qs = transmon_surface17(calibration=mine)
    g_c = mine.charge_coupling_hz("X2-D4")
    variants = {"system": qs, **_variants(qs)}
    files = {}
    for name, variant in variants.items():
        data = json.loads(json.dumps(variant.as_dict()))
        back = pulse.QuantumSystem.from_dict(data)
        assert back == variant and back.fingerprint == variant.fingerprint, name
        assert back.physical_qudits[D4].tuning.asymmetry == 0.30, name
        if name != "alone":
            assert back._description.coupling(X2, D4).charge_coupling_hz == g_c, name
        files[name] = data
    assert "calibrated" not in files["system"]
    entry = files["layout"]["calibrated"][D4]
    assert entry["qudit"] == D4 and entry["kind"] == "flux" and entry["asymmetry"] == 0.30
    assert entry["calibration_fingerprint"] == mine.fingerprint
    (pair,) = (e for e in files["layout"]["calibrated"] if e.get("qudits") == [X2, D4])
    assert pair == {
        "qudits": [X2, D4],
        "calibration_fingerprint": mine.fingerprint,
        "charge_coupling_hz": g_c,
    }
    code = (
        "import sys, json, pickle, cudaq_pulse as pulse\n"
        "files, pickles = json.loads(sys.stdin.read())\n"
        "for data, sent in zip(files, pickles):\n"
        "    qs = pulse.QuantumSystem.from_dict(data)\n"
        "    again = pickle.loads(bytes.fromhex(sent))\n"
        "    print(qs.fingerprint, again.fingerprint, qs == again,\n"
        "          qs.physical_qudits[3].tuning.asymmetry)\n"
    )
    sent = json.dumps([list(files.values()), [pickle.dumps(v).hex() for v in variants.values()]])
    out = subprocess.run(
        [sys.executable, "-c", code], input=sent, capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == [
        word for v in variants.values() for word in (v.fingerprint, v.fingerprint, "True", "0.3")
    ]
    # What the file lists is checked as what a program gives.
    data = json.loads(json.dumps(files["layout"]))
    data["calibrated"][D4]["qudit"] = 99
    data["calibrated"][0]["asymmetry"] = 2.0
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(data)
    assert [p.path for p in raised.value.problems] == [
        "calibrated[0].asymmetry",
        "calibrated[3].qudit",
    ]


def test_a_pickle_holds_what_a_calibration_gave_not_the_calibration(shipped):
    mine = _my_lab_coupled()
    qs = transmon_surface17(calibration=mine)
    d4 = qs.physical_qudits[D4]
    coupling = qs._description.coupling(X2, D4)
    # Each as small as the same object of the shipped system, give or take
    # the tuning's or g_c's few numbers and the calibration's fingerprint.
    pairs = [
        (d4, shipped.physical_qudits[D4]),
        (coupling, shipped._description.coupling(X2, D4)),
        (qs.replace(layout=list(qs.layout)), shipped.replace(layout=list(shipped.layout))),
        (
            _variants(qs)["alone"],
            pulse.quantum_system(name="one", qudits={D4: shipped.physical_qudits[D4]}),
        ),
    ]
    for value, plain in pairs:
        assert len(pickle.dumps(value)) < len(pickle.dumps(plain)) + 400 * (
            1 + len(getattr(value, "physical_qudits", ()))
        )
        back = pickle.loads(pickle.dumps(value))
        assert back == value
    assert pickle.loads(pickle.dumps(d4)).tuning == d4.tuning
    assert pickle.loads(pickle.dumps(coupling)).charge_coupling_hz == coupling.charge_coupling_hz


def test_a_relabelled_or_recalibrated_qudit_reads_its_own_circuit_or_none(shipped):
    import copy

    from cudaq_pulse.quantum_systems.calibration import Calibration

    mine = _my_lab()
    qs = transmon_surface17(calibration=mine)
    d4 = qs.physical_qudits[D4]
    # Its label is a name: the circuit is the one the calibration gave it.
    relabelled = d4.replace(label="D5")
    assert relabelled.tuning == d4.tuning and relabelled.tuning.asymmetry == 0.30
    assert mine.circuit("D5").asymmetry != 0.30
    # A calibration that says nothing of D4 (no circuit, no pulse, no
    # readout error) leaves it as it was, in a file too.
    data = copy.deepcopy(shipped_calibration("transmon_surface17")._data)
    data["qudits"]["D4"]["flux_quanta_capable"] = False
    gates = data["single_qubit_gates"]
    for found in (gates["x"], gates["x12"], data["readout"]["assignment"]):
        found.pop("D4", None)
    silent = Calibration(data, name="silent")
    again = pulse.quantum_system(
        name="again",
        qudits=dict(qs.physical_qudits),
        couplings=list(qs.couplings),
        calibration=silent,
    )
    assert again.physical_qudits[D4].tuning.asymmetry == 0.30
    back = pulse.QuantumSystem.from_dict(json.loads(json.dumps(again.as_dict())))
    assert back == again and back.physical_qudits[D4].tuning.asymmetry == 0.30
    # A calibration that gives D4 pulses but holds no circuit for it: the
    # qudit is that calibration's, which gives it no tuning, and a pulse on
    # its coupling line is refused by its index.
    data = copy.deepcopy(shipped_calibration("transmon_surface17")._data)
    data["qudits"]["D4"]["flux_quanta_capable"] = False
    pulses_only = Calibration(data, name="pulses_only")
    other = pulse.quantum_system(
        name="other", qudits=dict(qs.physical_qudits), calibration=pulses_only
    )
    assert other.physical_qudits[D4].tuning is None

    @pulse.kernel
    def tune(q):
        drive(get_coupling_line(q), square(40, 0.1))

    with pytest.raises(pulse.CompilationError, match="qudit 3 has no tuning"):
        tune.lower(other.qudits[D4])


@pulse.kernel
def _detune(q):
    get_drive_line(q)
    drive(get_coupling_line(q), square(40, 0.2))


def _phase(qs):
    """What a pulse on the coupling line of the one qudit of *qs* does to its
    |+> state: the phase of the coherence (a worker process imports it)."""
    plus = np.array([1, 1], dtype=complex) / 2**0.5
    low = pulse.compile(_detune, quantum_system=qs).lower(qs.qudits[0])
    rho = pulse.simulate(low, levels=2, initial_state=plus).density_matrix
    return float(np.angle(rho[0, 1]))


def _alone(qudit):
    return pulse.quantum_system(name="one", qudits={qudit.index: qudit})


def test_systems_whose_qudits_read_other_circuits_are_unequal(shipped):
    # The circuit (or g_c) a calibration's mark holds is part of the
    # fingerprint: systems equal in every value but the circuits their
    # qudits read are unequal, with other fingerprints, so that a pickle
    # read by fingerprint never gives one for the other.
    import copy

    # 1. A system file whose entry is edited to another valid circuit.
    mine = _my_lab()
    data = json.loads(
        json.dumps(transmon_surface17(calibration=mine).replace(clock_ghz=2.0).as_dict())
    )
    at = next(i for i, e in enumerate(data["calibrated"]) if e.get("qudit") == D4)
    edited = copy.deepcopy(data)
    edited["calibrated"][at]["asymmetry"] = 0.25
    a, b = (pulse.QuantumSystem.from_dict(d) for d in (data, edited))
    assert (a.physical_qudits[D4].tuning.asymmetry, b.physical_qudits[D4].tuning.asymmetry) == (
        0.30,
        0.25,
    )
    assert a != b and a.fingerprint != b.fingerprint
    ones = [_alone(s.physical_qudits[D4]) for s in (a, b)]
    assert ones[0] != ones[1] and ones[0].fingerprint != ones[1].fingerprint
    here = [_phase(one) for one in ones]
    assert abs(here[0] - here[1]) > 1.0
    # Both pickled into one worker: each reads back as itself.
    code = (
        "import sys, pickle\n"
        "from tests.test_coupling_controls import _phase\n"
        "for sent in sys.stdin.read().split():\n"
        "    print(round(_phase(pickle.loads(bytes.fromhex(sent))), 6))\n"
    )
    for order in (ones, ones[::-1]):
        out = subprocess.run(
            [sys.executable, "-c", code],
            input="\n".join(pickle.dumps(one).hex() for one in order),
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parents[1],
        )
        expected = here if order is ones else here[::-1]
        assert [float(x) for x in out.stdout.split()] == [round(x, 6) for x in expected]
    # 2. An entry whose circuit has lost its "kind": refused by name.
    dropped = copy.deepcopy(data)
    del dropped["calibrated"][at]["kind"]
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(dropped)
    assert [p.path for p in raised.value.problems] == [f"calibrated[{at}].kind"]
    # 3. No file: a qudit the shipped calibration gave its circuit, given
    # another label, keeps the circuit, and so does the shipped qudit of the
    # same values given that label (a label is a name: the shipped circuit
    # is found by the qudit's index and values). The marked one's system has
    # another fingerprint, as its circuit is held, not found.
    general = pulse.quantum_system(
        name="general",
        qudits=dict(shipped.physical_qudits),
        couplings=list(shipped.couplings),
        calibration="transmon_surface17",
    )
    marked = general.physical_qudits[D4].replace(label="Q9")
    plain = shipped.physical_qudits[D4].replace(label="Q9")
    assert marked.tuning == plain.tuning == shipped.physical_qudits[D4].tuning
    m, p = _alone(marked), _alone(plain)
    assert m != p and m.fingerprint != p.fingerprint
    # The same holds of a coupling's g_c (a pickle and a file read back).
    coupling = transmon_surface17(calibration=_my_lab_coupled())._description.coupling(X2, D4)
    other = transmon_surface17(calibration=mine)._description.coupling(X2, D4)
    assert coupling.charge_coupling_hz != other.charge_coupling_hz
    pair = [
        pulse.quantum_system(
            name="pair",
            qudits={q: shipped.physical_qudits[q] for q in (D4, X2)},
            couplings=[c],
        )
        for c in (coupling, other)
    ]
    assert pair[0] != pair[1] and pair[0].fingerprint != pair[1].fingerprint
    for one in pair:
        back = pickle.loads(pickle.dumps(one))
        again = pulse.QuantumSystem.from_dict(json.loads(json.dumps(one.as_dict())))
        assert back == one == again and back.fingerprint == again.fingerprint


@pytest.mark.parametrize(
    ("change", "path"),
    [
        (lambda e, p: e.update(idle_flux=0.7), "calibrated[{at}].idle_flux"),
        (lambda e, p: e.update(idle_flux=-0.1), "calibrated[{at}].idle_flux"),
        (lambda e, p: e.update(asymmetry=1.5), "calibrated[{at}].asymmetry"),
        (lambda e, p: e.update(ec_hz=0.0), "calibrated[{at}].ec_hz"),
        (lambda e, p: e.update(kind="exchange"), "calibrated[{at}].kind"),
        (lambda e, p: p.update(qudits=[D4, 4]), "calibrated[{pair}].qudits"),
        (lambda e, p: p.update(charge_coupling_hz=-1.0), "calibrated[{pair}].charge_coupling_hz"),
        (lambda e, p: p.update(charge_coupling_hz=0), "calibrated[{pair}].charge_coupling_hz"),
    ],
)
def test_each_field_of_what_a_file_lists_is_checked(change, path):
    mine = _my_lab_coupled()
    data = json.loads(
        json.dumps(transmon_surface17(calibration=mine).replace(clock_ghz=2.0).as_dict())
    )
    listed = data["calibrated"]
    at = next(i for i, e in enumerate(listed) if e.get("qudit") == D4)
    pair = next(i for i, e in enumerate(listed) if e.get("qudits") == [X2, D4])
    change(listed[at], listed[pair])
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(data)
    assert [p.path for p in raised.value.problems] == [path.format(at=at, pair=pair)]


def test_a_qudit_or_a_pair_listed_twice_is_refused():
    data = json.loads(
        json.dumps(
            transmon_surface17(calibration=_my_lab_coupled()).replace(clock_ghz=2.0).as_dict()
        )
    )
    listed = data["calibrated"]
    at = next(i for i, e in enumerate(listed) if e.get("qudit") == D4)
    pair = next(i for i, e in enumerate(listed) if e.get("qudits") == [X2, D4])
    twice = json.loads(json.dumps(data))
    twice["calibrated"] += [listed[at], {**listed[pair], "qudits": [D4, X2]}]
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(twice)
    n = len(listed)
    assert [p.path for p in raised.value.problems] == [f"calibrated[{n}]", f"calibrated[{n + 1}]"]
    assert all("is given twice" in str(p) for p in raised.value.problems)


def test_a_shipped_qudit_given_another_label_keeps_its_circuit_in_any_process(shipped):
    # The shipped qudit D4 and the same qudit labelled Q9 are one system (a
    # label is no part of the fingerprint) and read the same circuit, so
    # either, pickled into one worker beside the other in either order,
    # simulates as both do here.
    d4 = shipped.physical_qudits[D4]
    q9 = d4.replace(label="Q9")
    assert q9.tuning == d4.tuning
    a, b = _alone(d4), _alone(q9)
    assert a == b
    here = round(_phase(a), 6)
    assert round(_phase(b), 6) == here
    code = (
        "import sys, pickle\n"
        "from tests.test_coupling_controls import _phase\n"
        "for sent in sys.stdin.read().split():\n"
        "    print(round(_phase(pickle.loads(bytes.fromhex(sent))), 6))\n"
    )
    for order in ((a, b), (b, a)):
        out = subprocess.run(
            [sys.executable, "-c", code],
            input="\n".join(pickle.dumps(one).hex() for one in order),
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parents[1],
        )
        assert [float(x) for x in out.stdout.split()] == [here, here]


def test_a_shipped_qudit_given_metadata_keeps_its_circuit_in_any_process(shipped):
    # Metadata does not make a quantum system differ: the shipped D4 given
    # metadata reads D4's circuit as D4 does, here and pickled into one
    # worker beside it in either order.
    d4 = shipped.physical_qudits[D4]
    noted = d4.replace(metadata={"note": "x"})
    assert noted.tuning == d4.tuning
    a, b = _alone(d4), _alone(noted)
    assert a == b
    here = round(_phase(a), 6)
    assert round(_phase(b), 6) == here
    code = (
        "import sys, pickle\n"
        "from tests.test_coupling_controls import _phase\n"
        "for sent in sys.stdin.read().split():\n"
        "    print(round(_phase(pickle.loads(bytes.fromhex(sent))), 6))\n"
    )
    for order in ((a, b), (b, a)):
        out = subprocess.run(
            [sys.executable, "-c", code],
            input="\n".join(pickle.dumps(one).hex() for one in order),
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parents[1],
        )
        assert [float(x) for x in out.stdout.split()] == [here, here]


def test_threads_that_read_system_files_at_once_each_read_theirs():
    # A system file that lists what a calibration gave, read by 16 threads at
    # once in a fresh process (on a free-threaded CPython, without the GIL,
    # they run at once): each reads the system written.
    qs = transmon_surface17(calibration=_my_lab_coupled()).replace(clock_ghz=2.0)
    code = (
        "import json, sys, threading\n"
        "import cudaq_pulse as pulse\n"
        "data = json.loads(sys.stdin.read())\n"
        "start = threading.Barrier(16)\n"
        "read = []\n"
        "def run():\n"
        "    start.wait()\n"
        "    try:\n"
        "        qs = pulse.QuantumSystem.from_dict(data)\n"
        "        read.append((qs.fingerprint, qs.physical_qudits[3].tuning.asymmetry))\n"
        "    except Exception as error:\n"
        "        read.append(repr(error))\n"
        "threads = [threading.Thread(target=run) for _ in range(16)]\n"
        "for t in threads: t.start()\n"
        "for t in threads: t.join()\n"
        "print(json.dumps(sorted(set(map(str, read)))))\n"
    )
    for _ in range(3):
        out = subprocess.run(
            [sys.executable, "-c", code],
            input=json.dumps(qs.as_dict()),
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(out.stdout) == [str((qs.fingerprint, 0.3))]


def test_what_a_system_file_adds_is_found_once_per_system_and_stays_its_own(shipped):
    # What the writer adds (tunings, controls, charge couplings, what a
    # calibration gave) is found the first time a system is written and kept
    # with it: a system is read-only, and each copy with other values is
    # another system, found again. What as_dict returns is the caller's.
    from cudaq_pulse.controller import CouplingLine

    qs = transmon_surface17(calibration=_my_lab_coupled()).replace(clock_ghz=2.0)
    first = qs.as_dict()
    listed = json.loads(json.dumps(first["calibrated"]))
    first["calibrated"][0]["asymmetry"] = 9.9
    first["calibrated"].clear()
    assert qs.as_dict()["calibrated"] == listed
    # A copy that drops D4's mark (D4 of the shipped values) writes no entry
    # for it; one given coupling lines writes the same entries and its lines.
    plain_d4 = qs.replace(qudits={**qs.physical_qudits, D4: shipped.physical_qudits[D4]})
    assert [e for e in plain_d4.as_dict()["calibrated"] if e.get("qudit") == D4] == []
    wired = qs.replace(
        control_system=pulse.ControlSystem(
            controllers=[pulse.Controller(coupling_lines=[CouplingLine(D4)])]
        )
    )
    data = wired.as_dict()
    assert data["calibrated"] == listed
    assert data["control_system"]["controllers"][0]["coupling_lines"] == [{"qudits": [D4]}]
    # Tunings likewise: a copy without the tuning writes none.
    tuned = _pair(None, (FLUX, None))
    assert [e["qudit"] for e in tuned.as_dict()["tunings"]] == [0]
    assert "tunings" not in _tuned(tuned, 0, None).as_dict()
    assert "tunings" in tuned.as_dict()
    for system in (qs, plain_d4, wired, tuned):
        back = pulse.QuantumSystem.from_dict(json.loads(json.dumps(system.as_dict())))
        assert back == system


def test_equal_calibrations_hash_equal(shipped):
    mine = _my_lab()
    given = transmon_surface17(calibration=mine).physical_qudits[D4]
    plain = shipped.physical_qudits[D4]
    tuned = plain.replace(tuning=FLUX)
    for a, b in ((given, plain), (tuned, plain)):
        assert a._calibrations == b._calibrations
        assert hash(a._calibrations) == hash(b._calibrations)
        assert len({a._calibrations, b._calibrations}) == 1
    assert given == plain and hash(given) == hash(plain)


def test_rebuilding_with_a_custom_calibration_solves_nothing_again(shipped, monkeypatch):
    # Its qudits' frequencies are the shipped ones, so the dressed
    # frequencies are the shipped system's, built after any other custom
    # system and with the first one gone; a rebuild with the same
    # calibration reuses what it gave.
    import gc

    from cudaq_pulse.quantum_systems import base

    solved = []
    jacobi = base._jacobi
    monkeypatch.setattr(base, "_jacobi", lambda m: solved.append(1) or jacobi(m))
    mine = _my_lab()
    first = transmon_surface17(calibration=mine)
    other = transmon_surface17(calibration=_my_lab())
    del first
    gc.collect()
    again = transmon_surface17(calibration=mine)
    assert solved == []
    assert again.frequencies == shipped.frequencies
    assert again._description is transmon_surface17(calibration=mine)._description
    assert other == again


def test_tunings_change_the_fingerprint():
    tuned = _pair(None, (FLUX, None))
    # Equal ready-made tunings, however their numbers are written, are one system.
    whole = FLUX.replace(ec_hz=165000000, asymmetry=0.47, idle_flux=0.5)
    assert whole == FLUX and type(whole.ec_hz) is int
    assert _pair(None, (whole, None)).fingerprint == tuned.fingerprint
    assert _pair(None, (whole, None)) == tuned
    assert tuned.fingerprint != _pair().fingerprint
    assert tuned.fingerprint != _pair(None, (FLUX.replace(idle_flux=0.0), None)).fingerprint
    controlled = _pair(exchange_function)
    assert controlled.fingerprint != _pair().fingerprint
    assert _pair(None, (FLUX, FLUX), 3.1e6).fingerprint != _pair(None, (FLUX, FLUX)).fingerprint


def test_tunings_and_controls_pickle_and_round_trip_through_a_system_file(shipped):
    d4, x2 = shipped.physical_qudits[D4].tuning, shipped.physical_qudits[X2].tuning
    system = _pair(None, (d4, x2), 3.1e6)
    data = json.loads(json.dumps(system.as_dict()))
    assert "tuning" not in data["qudits"][0] and "charge_coupling_hz" not in data["couplings"][0]
    entry = data["tunings"][1]
    assert entry["qudit"] == 1 and entry["kind"] == "flux" and entry["ec_hz"] == x2.ec_hz
    assert data["interactions"] == [
        {"qudits": [0, 1], "kind": "charge", "charge_coupling_hz": 3.1e6}
    ]
    assert "controls" not in data
    loaded = pulse.QuantumSystem.from_dict(data)
    assert loaded == system and loaded.fingerprint == system.fingerprint
    assert loaded.couplings[0].charge_coupling_hz == 3.1e6
    exchange = ExchangeControl(unit="volt", amplitudes=(0.0, 1.0), exchange_hz=(5.7e6, 2e7))
    data = json.loads(json.dumps(_pair(exchange).as_dict()))
    assert data["controls"] == [
        {
            "qudits": [0, 1],
            "kind": "exchange",
            "unit": "volt",
            "amplitudes": [0.0, 1.0],
            "exchange_hz": [5.7e6, 2e7],
            "source": "",
        }
    ]
    assert pulse.QuantumSystem.from_dict(data).couplings[0].control == exchange
    # What a file lists is checked as what a program gives.
    data["controls"][0]["qudits"] = [0, 5]
    with pytest.raises(pulse.QuantumSystemDefinitionError, match="not a pair of coupled qudits"):
        pulse.QuantumSystem.from_dict(data)
    data["controls"][0] = {"qudits": [0, 1], "kind": "capacitive"}
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(data)
    assert [p.path for p in raised.value.problems] == ["controls[0].kind"]
    table = Table((-0.5, 0.0, 0.5), (4.7e9, 4.8e9, 4.7e9), source="measured")
    tabled = _pair(Table((0.0, 1.0), (5.7e6, 2e7)), (table, None))
    data = json.loads(json.dumps(tabled.as_dict()))
    assert data["tunings"] == [
        {
            "qudit": 0,
            "kind": "table",
            "amplitudes": [-0.5, 0.0, 0.5],
            "values": [4.7e9, 4.8e9, 4.7e9],
            "source": "measured",
        }
    ]
    assert data["controls"][0]["kind"] == "table"
    assert pulse.QuantumSystem.from_dict(data) == tabled
    for value in (system, _pair(exchange), tabled, exchange, d4, table):
        assert pickle.loads(pickle.dumps(value)) == value


def test_a_problem_of_what_a_system_file_lists_is_at_its_entry():
    exchange = ExchangeControl(unit="v", amplitudes=(0.0, 1.0), exchange_hz=(5.7e6, 2.0e7))
    data = json.loads(json.dumps(_pair(exchange, (None, FLUX)).as_dict()))

    def paths(change):
        changed = json.loads(json.dumps(data))
        change(changed)
        with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
            pulse.QuantumSystem.from_dict(changed)
        return [p.path for p in raised.value.problems]

    # The tuning of qudit 1 is the first entry of the file's list.
    assert data["tunings"][0]["qudit"] == 1
    assert paths(lambda d: d["tunings"][0].update(ec_hz=0.0)) == ["tunings[0].ec_hz"]
    assert paths(lambda d: d["tunings"][0].update(qudit=7)) == ["tunings[0]"]
    assert paths(lambda d: d["controls"][0].update(amplitudes=[0.0, 0.0])) == [
        "controls[0].amplitudes"
    ]
    # The control's value at 0 is the coupling's strength.
    assert paths(lambda d: d["controls"][0].update(exchange_hz=[1.0e6, 2.0e7])) == ["controls[0]"]
    for wrong in ([1], True, "1", None):
        assert paths(lambda d, wrong=wrong: d["tunings"][0].update(qudit=wrong)) == [
            "tunings[0].qudit"
        ]
    for wrong in (0, [0], [[0], [1]], [0, 1, 2], {"a": 0}):
        assert paths(lambda d, wrong=wrong: d["controls"][0].update(qudits=wrong)) == [
            "controls[0].qudits"
        ]
    assert paths(lambda d: d["tunings"].append(dict(d["tunings"][0]))) == ["tunings[1]"]
    assert paths(lambda d: d["controls"].append({**d["controls"][0], "qudits": [1, 0]})) == [
        "controls[1]"
    ]
    assert paths(lambda d: d.update(tunings={})) == ["tunings"]


def test_the_tuning_module_loads_only_with_a_qudit_that_has_one():
    code = (
        "import sys, cudaq_pulse as pulse\n"
        "qs = pulse.quantum_system('transmon_lattice:4')\n"
        "qs.as_dict()\n"
        "@pulse.kernel\n"
        "def k(q):\n"
        "    drive(get_drive_line(q), square(20, 0.1))\n"
        "k.lower(qs.qudits[0]).mlir()\n"
        "print('cudaq_pulse.quantum_systems.tuning' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False"]


def test_a_process_that_applies_no_calibration_writes_and_reads_as_before():
    # The shipped system's file, written and read back, applies no
    # calibration: the step that writes what a calibration gave is never
    # loaded, and as_dict is the method it always was.
    code = (
        "import json, sys, cudaq_pulse as pulse\n"
        "qs = pulse.quantum_system('transmon_surface17')\n"
        "plain = pulse.QuantumSystem.as_dict\n"
        "back = pulse.QuantumSystem.from_dict(json.loads(json.dumps(qs.as_dict())))\n"
        "print(back == qs, back._description is qs._description,\n"
        "      'cudaq_pulse.quantum_systems._from_calibration' in sys.modules,\n"
        "      pulse.QuantumSystem.as_dict is plain)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["True", "True", "False", "True"]


def test_a_changed_qudit_has_its_tuning_only_from_a_calibration(shipped):
    d4 = shipped.physical_qudits[D4]
    changed = d4.replace(t1_us=40.0, frequency_hz=d4.frequency_hz + 1.0e6)
    assert changed.tuning is None
    plain = pulse.quantum_system(
        name="plain", qudits={**shipped.physical_qudits, D4: changed}, couplings=shipped.couplings
    )
    assert plain.physical_qudits[D4].tuning is None
    # A system built with the calibration: it gives the changed qudit the
    # tuning of its circuit, as it gives every qudit whose circuit it holds.
    held = pulse.quantum_system(
        name="held",
        qudits={**shipped.physical_qudits, D4: changed},
        couplings=shipped.couplings,
        calibration="transmon_surface17",
    )
    assert held.calibration is not None
    assert held.physical_qudits[D4].tuning == shipped.physical_qudits[D4].tuning
    assert held.physical_qudits[D4].t1_us == 40.0
    assert held.physical_qudits[X2].tuning == shipped.physical_qudits[X2].tuning
    assert held.replace(layout=[D4, X2]).physical_qudits[D4].tuning == (
        shipped.physical_qudits[D4].tuning
    )


def test_a_drifting_system_keeps_its_tunings(shipped):
    from cudaq_pulse.quantum_systems.drift import Drift, ParameterDrift

    d4, x2 = shipped.physical_qudits[D4].tuning, shipped.physical_qudits[X2].tuning
    system = _pair(None, (d4, x2), 3.1e6)
    drift = Drift({0: ParameterDrift(), (0, 1): {"charge_coupling_hz": _shifted}}, seed=3)
    drifting = drift(system, 2 * pulse.s)
    assert drifting.physical_qudits[0].tuning == d4
    assert drifting.couplings[0].charge_coupling_hz == 3.1e6
    # Its true values, the drifted qudit's and coupling's too, keep them.
    assert drifting.true_qudits[0].tuning == d4
    assert drifting.true_qudits[0].frequency_hz != system.physical_qudits[0].frequency_hz
    assert drifting.true_qudits[1].tuning == x2
    assert drifting.true_couplings[0].charge_coupling_hz == 3.1e6 + 2 * _RATE_HZ
    assert drifting.fingerprint == system.fingerprint
    # Its variants, its system file and its pickle keep them too.
    moved = drifting.replace(layout=[1, 0])
    assert moved.physical_qudits[0].tuning == d4 and moved == system.replace(layout=[1, 0])
    assert drifting.as_dict()["tunings"] == system.as_dict()["tunings"]
    back = pickle.loads(pickle.dumps(drifting))
    assert type(back) is type(drifting) and back.physical_qudits[0].tuning == d4


_RATE_HZ = 2.0e5


def _shifted(calibrated, seconds, w):
    """A drift law of one's own (module level, so a drift pickles): the
    calibrated value plus _RATE_HZ per second."""
    return calibrated + _RATE_HZ * seconds


@pulse.kernel
def _tuned_then_driven(q):
    drive(get_coupling_line(q), square(40, 0.2))
    drive(get_drive_line(q), square(40, 0.1))


def test_a_coupling_line_program_plays_each_drift_ages_true_values(shipped):
    # Compiled once, simulated at drift ages in any order: each run plays
    # the true values of its own age (the qudit's frequency, with its
    # tuning kept), never those of an age simulated before it.
    from cudaq_pulse.quantum_systems.drift import Drift

    qs = _alone(shipped.physical_qudits[D4])
    drift = Drift({D4: {"frequency_hz": _shifted}}, seed=1)
    low = pulse.compile(_tuned_then_driven, quantum_system=qs).lower(qs.qudits[0])

    def state(system):
        return pulse.simulate(low, levels=2, quantum_system=system).density_matrix

    def truth(seconds):
        # The system whose calibrated values are that age's true ones,
        # simulating the same compiled program.
        true = drift(qs, seconds * pulse.s).true_qudits[D4]
        assert true.tuning == qs.physical_qudits[D4].tuning
        assert true.frequency_hz == qs.physical_qudits[D4].frequency_hz + _RATE_HZ * seconds
        return qs.replace(qudits={D4: true})

    ages = (0.0, 1.0, 2.0)
    aged = {t: drift(qs, t * pulse.s) for t in ages}
    expected = {t: state(truth(t)) for t in ages}
    assert not np.allclose(expected[1.0], expected[0.0], atol=1e-6)
    assert not np.allclose(expected[2.0], expected[1.0], atol=1e-6)
    for order in (ages, ages[::-1], (ages[1], ages[0], ages[2], ages[1])):
        for t in order:
            np.testing.assert_allclose(state(aged[t]), expected[t], atol=1e-9)
    # The age-0 system plays the calibrated values.
    np.testing.assert_allclose(state(aged[0.0]), state(qs), atol=1e-9)


def test_a_system_with_tunings_drives_at_its_dressed_frequencies():
    """A system with couplings drives each qudit at its dressed frequency.
    A tuning changes none of that; a system with bare frames drives at the
    bare ones."""
    tuning = FLUX.replace(idle_flux=0.0)

    def system(t=None, **more):
        return pulse.quantum_system(
            name="pair",
            qudits={
                i: PhysicalQudit(
                    i,
                    5.0e9 + 1.0e8 * i,
                    50.0,
                    30.0,
                    anharmonicity_hz=-3.0e8,
                    tuning=t if i == 0 else None,
                )
                for i in range(2)
            },
            couplings=[Coupling((0, 1), 4.0e6)],
            **more,
        )

    plain = system()
    bare = [plain.physical_qudits[i].frequency_hz for i in range(2)]
    dressed = [plain.frequencies[i] for i in range(2)]
    assert dressed != bare
    for tuned in (system(tuning), _tuned(plain, 0, tuning)):
        assert [tuned.frequencies[i] for i in range(2)] == dressed
        assert [q.dressed_frequency_hz for q in tuned.qudits] == [
            q.dressed_frequency_hz for q in plain.qudits
        ]
        assert tuned.physical_qudits[0].tuning == tuning
        # It is another system than the one without the tuning, and so are
        # its handles, which pickle as themselves.
        assert tuned != plain and tuned.fingerprint != plain.fingerprint
        assert tuned.qudits[0] != plain.qudits[0]
        assert pickle.loads(pickle.dumps(tuned.qudits[0])) == tuned.qudits[0]
    without = system(frames="bare")
    made = [
        system(tuning, frames="bare"),
        _tuned(system(frames="bare"), 0, tuning),
        system(tuning).replace(frames="bare"),
    ]
    for tuned in made:
        assert tuned._description.frames == "bare"
        assert [tuned.frequencies[i] for i in range(2)] == bare
        assert tuned.physical_qudits[0].tuning == tuning
        assert tuned == made[0] and tuned.fingerprint == made[0].fingerprint
        assert tuned != without and tuned.fingerprint != without.fingerprint
        assert tuned.fingerprint != system(tuning).fingerprint
        again = pickle.loads(pickle.dumps(tuned))
        assert again == tuned and again._description.frames == "bare"
        data = tuned.as_dict()
        assert data["frames"] == "bare" and data["tunings"]
        read = pulse.QuantumSystem.from_dict(data)
        assert read == tuned and [read.frequencies[i] for i in range(2)] == bare
        back = tuned.replace(frames="dressed")
        assert [back.frequencies[i] for i in range(2)] == dressed
        assert back.physical_qudits[0].tuning == tuning


def test_a_system_that_does_not_state_its_frequencies_has_tunings_and_controls():
    tuning = FLUX.replace(idle_flux=0.0)
    control = ExchangeControl(
        unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
    )

    def system(frequencies, t=None, **more):
        return pulse.quantum_system(
            name="offsets",
            qudits={
                i: PhysicalQudit(
                    i, frequency, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=t if i == 0 else None
                )
                for i, frequency in enumerate(frequencies)
            },
            **more,
        )

    offsets = (Offset(0.0), Offset(1.0e8))
    for frequencies, measured_from in (
        (offsets, "shared_reference"),
        ((None, None), "own_carrier"),
        (({"offset_hz": 0.0}, {"offset_hz": 1.0e8}), "shared_reference"),
    ):
        plain = system(frequencies)
        assert plain.frequency_frame == measured_from
        for tuned in (system(frequencies, tuning), _tuned(plain, 0, tuning)):
            assert tuned.frequency_frame == measured_from
            assert tuned.physical_qudits[0].tuning == tuning
            assert tuned.physical_qudits[1].tuning is None
            assert tuned.frequencies == plain.frequencies
            assert [q.frequency_hz for q in tuned.physical_qudits.values()] == [
                q.frequency_hz for q in plain.physical_qudits.values()
            ]
            assert tuned != plain and tuned.fingerprint != plain.fingerprint
            again = pickle.loads(pickle.dumps(tuned))
            assert again == tuned and again.frequency_frame == measured_from
            read = pulse.QuantumSystem.from_dict(tuned.as_dict())
            assert read == tuned and read.frequency_frame == measured_from
            assert read.physical_qudits[0].tuning == tuning
            assert _tuned(tuned, 0, None) == plain
    coupling = Coupling((0, 1), 4.0e6, control=control)
    shared = system(offsets, couplings=[coupling])
    assert shared.frequency_frame == "shared_reference" and shared.couplings[0].control == control
    assert shared.frequencies == system(offsets, couplings=[Coupling((0, 1), 4.0e6)]).frequencies
    bare = system(offsets, couplings=[coupling], frames="bare")
    assert bare._description.frames == "bare" and bare.couplings[0].control == control
    # A charge coupling is made through its qudits' frequencies in Hz, which
    # such a system does not state: refused, with what to do.
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        pulse.quantum_system(
            name="offsets",
            qudits={
                i: PhysicalQudit(i, f, 50.0, 30.0, tuning=tuning) for i, f in enumerate(offsets)
            },
            couplings=[Coupling((0, 1), 4.0e6, charge_coupling_hz=3.1e6)],
        )
    (problem,) = raised.value.problems
    assert problem.path == "couplings[0].charge_coupling_hz"
    assert "qudit 0 gives none" in problem.message and "control=" in problem.fix


def test_a_system_with_readout_crosstalk_keeps_it_with_tunings():
    from cudaq_pulse.quantum_systems import ReadoutCrosstalk

    tuning = FLUX.replace(idle_flux=0.0)
    entries = [ReadoutCrosstalk(resonator_of=1, qudit=0, chi_hz=-2.0e4)]
    plain = pulse.quantum_system(
        name="crossed",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8)
            for i in range(2)
        },
    )
    crossed = plain.replace(readout_crosstalk=entries)
    for tuned in (
        _tuned(crossed, 0, tuning),
        _tuned(plain, 0, tuning).replace(readout_crosstalk=entries),
    ):
        assert tuple(tuned.readout_crosstalk) == tuple(entries)
        assert tuned.physical_qudits[0].tuning == tuning
        assert tuned != crossed and tuned.fingerprint != crossed.fingerprint
        assert tuned.fingerprint != _tuned(plain, 0, tuning).fingerprint
        again = pickle.loads(pickle.dumps(tuned))
        assert again == tuned and tuple(again.readout_crosstalk) == tuple(entries)
        read = pulse.QuantumSystem.from_dict(tuned.as_dict())
        assert read == tuned and tuple(read.readout_crosstalk) == tuple(entries)
        freed = tuned.replace(readout_crosstalk=[])
        assert tuple(freed.readout_crosstalk) == () and freed.physical_qudits[0].tuning == tuning


# ── The rulings of the plain surface, one test each ─────────────────────────


def test_a_system_file_refuses_a_function_naming_the_field_and_what_to_do():
    tuned = _pair(None, (flux_function, None))
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        tuned.as_dict()
    (problem,) = raised.value.problems
    assert problem.path == "qudits[0].tuning"
    assert "is a function (flux_function), which a system file cannot hold" in problem.message
    assert problem.fix == (
        "give a FluxTuning or a Table, or write the file without it (tuning=None) and give it "
        "again after reading"
    )
    controlled = _pair(lambda a: 5.7e6 + 0.0 * a)
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        controlled.as_dict()
    (problem,) = raised.value.problems
    assert problem.path == "couplings[0].control" and "<lambda>" in problem.message
    assert problem.fix.startswith("give an ExchangeControl or a Table")
    # Without it, the file is written, and the function given again after reading.
    written = _tuned(tuned, 0, None).as_dict()
    read = pulse.QuantumSystem.from_dict(written)
    assert _tuned(read, 0, flux_function) == tuned


def test_identity_is_by_the_function_object_and_the_fingerprint_by_its_name():
    one, other = _pair(None, (flux_function, None)), _pair(None, (flux_function, None))
    assert one == other and one.fingerprint == other.fingerprint
    # Two lambdas of one text are two functions: two systems.
    first = _pair(None, (lambda a: flux_function(a), None))
    second = _pair(None, (lambda a: flux_function(a), None))
    assert first != second and first.fingerprint != second.fingerprint
    # A function defined again under the same name is another function.
    namespace: dict = {"flux_function": flux_function}
    exec("def again(a):\n    return flux_function(a)\n", namespace)
    old = _pair(None, (namespace["again"], None))
    exec("def again(a):\n    return flux_function(a)\n", namespace)
    assert old.fingerprint != _pair(None, (namespace["again"], None)).fingerprint
    # A module-level function pickles by its name; a lambda or a closure is
    # refused where a fingerprint must outlive the process, with what to do.
    assert pickle.loads(pickle.dumps(one)) == one
    for refused, name in ((first, "<lambda>"), (_pair(None, (_closure(), None)), "_closure")):
        with pytest.raises(pickle.PicklingError, match="not reachable by them") as raised:
            pickle.dumps(refused)
        assert name in str(raised.value) and "FluxTuning or a Table" in str(raised.value)
    with pytest.raises(pickle.PicklingError, match="the control of the coupling of qudits 0 and 1"):
        pickle.dumps(_pair(lambda a: 5.7e6 + 0.0 * a))

    # A system holds them in this process as any other.
    @pulse.kernel
    def detune(q):
        get_drive_line(q)
        drive(get_coupling_line(q), square(40, 0.05))

    results = [
        pulse.simulate(pulse.compile(detune, quantum_system=s).lower(s.qudits[0]), levels=3)
        for s in (first, second)
    ]
    np.testing.assert_allclose(results[0].density_matrix, results[1].density_matrix)


def _closure():
    shift = 1.0e8

    def tuned(amplitude):
        return 4.8e9 - shift * np.asarray(amplitude)

    return tuned


def test_a_control_at_amplitude_zero_is_checked_against_the_strength_when_built():
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        _pair(exchange_function, strength=5.0e6)
    (problem,) = raised.value.problems
    assert problem.path == "couplings[0].control"
    assert problem.message == (
        "gives 5700000.0 Hz at amplitude 0, and the coupling's strength_hz is 5000000.0: both "
        "are its idle exchange"
    )
    assert problem.fix == "make them agree within 1 Hz"
    # Within the tolerance, it is built; a strength not measured yet is not checked.
    assert _pair(exchange_function, strength=5.7e6 + 0.9).couplings[0].control is exchange_function
    assert _pair(exchange_function, strength=None).couplings[0].strength_hz is None
    with pytest.raises(pulse.QuantumSystemDefinitionError, match="strength_hz is 5700001.5"):
        _pair(exchange_function, strength=5.7e6 + 1.5)
    # A control that fails at 0 is named there.
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        _pair(lambda a: 1 / 0)
    assert (
        raised.value.problems[0].message
        == "control(0.0) raised ZeroDivisionError: division by zero"
    )
    # The second coupling of a system is named as such.
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        pulse.quantum_system(
            name="three",
            qudits={i: PhysicalQudit(i, 5.0e9 + 1e8 * i, 50.0, 30.0) for i in range(3)},
            couplings=[Coupling((0, 1), 5.7e6), Coupling((1, 2), 5.0e6, control=exchange_function)],
        )
    assert [p.path for p in raised.value.problems] == ["couplings[1].control"]


def test_a_qudit_and_a_coupling_without_the_field_are_built_as_before():
    q = PhysicalQudit(0, 4.8e9, 50.0, 30.0, anharmonicity_hz=-2.0e8)
    c = Coupling((0, 1), 5.7e6)
    assert q.__class__ is PhysicalQudit and c.__class__ is Coupling
    assert sys.getsizeof(q) == sys.getsizeof(PhysicalQudit(0, 4.8e9, 50.0, 30.0))
    tuned = PhysicalQudit(0, 4.8e9, 50.0, 30.0, anharmonicity_hz=-2.0e8, tuning=FLUX)
    # One layout: the tuning lives on the class made for it.
    assert sys.getsizeof(tuned) == sys.getsizeof(q)
    assert type(tuned).__slots__ == () and "tuning" in vars(type(tuned))
    assert type(PhysicalQudit(1, 4.8e9, 50.0, 30.0, tuning=FLUX)) is type(tuned)
    assert Coupling([0, 1], 5.7e6) == c and type(Coupling([0, 1], 5.7e6)) is Coupling
    assert Coupling([0, 1], 5.7e6, charge_coupling_hz=1e6).qudits == (0, 1)
    # Metadata and calibrations are taken as before, with or without a tuning.
    given = PhysicalQudit(0, 4.8e9, 50.0, 30.0, metadata={"site": "a"}, tuning=FLUX)
    assert dict(given.metadata) == {"site": "a"} and given.tuning == FLUX
    assert dict(PhysicalQudit(0, 4.8e9, 50.0, 30.0, metadata={"site": "a"}).metadata) == {
        "site": "a"
    }
    with pytest.raises(pulse.InvalidTypeError, match="the metadata of qudit 0 holds JSON"):
        PhysicalQudit(0, 4.8e9, 50.0, 30.0, metadata={"x": object()}, tuning=FLUX)


def test_the_fields_follow_the_arguments_a_qudit_and_a_coupling_took_by_position():
    # The arguments taken by position before keep their places; the new
    # fields come after them, by position or by keyword.
    qudit = inspect.signature(PhysicalQudit).parameters
    assert [(n, p.kind) for n, p in list(qudit.items())[:5]] == [
        (name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for name in ("index", "frequency_hz", "t1_us", "t2_star_us", "tuning")
    ]
    assert {p.kind for p in list(qudit.values())[5:]} == {inspect.Parameter.KEYWORD_ONLY}
    coupling = inspect.signature(Coupling).parameters
    assert [(n, p.kind) for n, p in coupling.items()] == [
        (name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for name in (
            "qudits",
            "strength_hz",
            "calibrations",
            "operator",
            "control",
            "charge_coupling_hz",
        )
    ]
    # A call by position of before means what it meant.
    q = PhysicalQudit(3, 4.8e9, 50.0, 30.0)
    assert type(q) is PhysicalQudit and q.tuning is None
    assert (q.index, q.frequency_hz, q.t1_us, q.t2_star_us) == (3, 4.8e9, 50.0, 30.0)
    cz = FluxCZ(duration_ns=98.0, buffer_ns=15.0, interaction_frequency_hz=4.4e9)
    c = Coupling((0, 1), 5.7e6, {pulse.gates.CZ: cz})
    assert type(c) is Coupling and c.control is None and c.charge_coupling_hz is None
    assert (c.qudits, c.strength_hz, c.get_calibration(pulse.gates.CZ)) == ((0, 1), 5.7e6, cz)
    # A value by position lands in its field.
    by_position = PhysicalQudit(3, 4.8e9, 50.0, 30.0, flux_function, anharmonicity_hz=-2.0e8)
    assert by_position.tuning is flux_function and by_position.t2_star_us == 30.0
    assert by_position == PhysicalQudit(
        3, 4.8e9, 50.0, 30.0, anharmonicity_hz=-2.0e8, tuning=flux_function
    )
    assert PhysicalQudit(3, 4.8e9, 50.0, 30.0, FLUX).tuning == FLUX
    assert type(PhysicalQudit(3, 4.8e9, 50.0, 30.0, None)) is PhysicalQudit
    controlled = Coupling((0, 1), 5.7e6, {pulse.gates.CZ: cz}, None, exchange_function)
    assert controlled.control is exchange_function
    assert controlled.get_calibration(pulse.gates.CZ) == cz
    assert controlled == Coupling(
        (0, 1), 5.7e6, calibrations={pulse.gates.CZ: cz}, control=exchange_function
    )
    charged = Coupling([0, 1], 5.7e6, {}, None, None, 3.1e6)
    assert (charged.qudits, charged.control, charged.charge_coupling_hz) == ((0, 1), None, 3.1e6)
    # A number where the tuning goes (an anharmonicity given by position) is
    # refused as the tuning it would be; a qudit's sixth argument and a
    # coupling's seventh are no field.
    with pytest.raises(pulse.InvalidTypeError, match="the tuning of qudit 3 must be a callable"):
        PhysicalQudit(3, 4.8e9, 50.0, 30.0, -2.0e8)
    with pytest.raises(TypeError):
        PhysicalQudit(3, 4.8e9, 50.0, 30.0, None, -2.0e8)  # type: ignore[misc]
    with pytest.raises(TypeError):
        Coupling((0, 1), 5.7e6, {}, None, None, None, 1.0)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("tuning", "pair"),
    [
        (FLUX, True),
        (flux_function, True),
        (lambda a: FLUX(a), True),
        (lambda a: FLUX.frequency_at(a), False),
        (np.vectorize(lambda a: FLUX.frequency_at(float(a))), False),
        (lambda a: FLUX.frequency_at(float(a)), False),
        (lambda a: FLUX(float(a)), True),
        (
            Table(
                tuple(np.linspace(-0.2, 0.2, 2001)),
                tuple(FLUX.frequency_at(np.linspace(-0.2, 0.2, 2001))),
            ),
            False,
        ),
    ],
    ids=[
        "FluxTuning",
        "function",
        "lambda",
        "frequency alone",
        "numpy.vectorize",
        "one number",
        "one number, a pair",
        "Table",
    ],
)
def test_each_kind_of_callable_tunes_as_the_ready_made_one(tuning, pair):
    @pulse.kernel
    def detune(q):
        get_drive_line(q)
        drive(get_coupling_line(q), square(40, 0.05))

    def simulated(t):
        qs = pulse.quantum_system(
            name="one",
            qudits={0: PhysicalQudit(0, 4.8e9, 50.0, 30.0, anharmonicity_hz=-2.0e8, tuning=t)},
        )
        state = np.array([1.0, 1.0, 0.5], dtype=complex) / 1.5
        low = pulse.compile(detune, quantum_system=qs).lower(qs.qudits[0])
        return pulse.simulate(low, levels=3, initial_state=state).density_matrix

    # A callable that gives the frequency alone leaves the anharmonicity as it
    # is: as one that gives a constant anharmonicity with it.
    reference = simulated(
        FLUX if pair else lambda a: (FLUX.frequency_at(a), np.zeros_like(np.asarray(a, float)))
    )
    np.testing.assert_allclose(
        simulated(tuning), reference, atol=1e-5 if tuning.__class__ is Table else 1e-12
    )
    # The pulse turns the state: the comparison is not of two idle runs.
    assert abs(reference[0, 1]) > 0.1 and abs(np.angle(reference[0, 1])) > 0.1


@pytest.mark.parametrize(
    "control",
    [
        ExchangeControl(unit="v", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)),
        Table((-0.4, 0.0, 0.4), (9.0e6, 4.0e6, 9.0e6)),
        lambda a: np.interp(a, (-0.4, 0.0, 0.4), (9.0e6, 4.0e6, 9.0e6)),
        lambda a: float(np.interp(float(a), (-0.4, 0.0, 0.4), (9.0e6, 4.0e6, 9.0e6))),
    ],
    ids=["ExchangeControl", "Table", "function", "one number"],
)
def test_each_kind_of_callable_controls_as_the_ready_made_one(control):
    @pulse.kernel
    def swap(a, b):
        get_drive_line(a)
        get_drive_line(b)
        drive(get_coupling_line(a, b), square(60, 0.3))

    def simulated(c):
        qs = pulse.quantum_system(
            name="p",
            qudits={i: PhysicalQudit(i, 5.0e9 + 2e7 * i, 50.0, 30.0) for i in range(2)},
            couplings=[Coupling((0, 1), 4.0e6, control=c)],
        )
        one = np.zeros(4, dtype=complex)
        one[1] = 1.0
        low = pulse.compile(swap, quantum_system=qs).lower(*qs.qudits)
        return pulse.simulate(low, levels=2, initial_state=one).density_matrix

    reference = simulated(
        ExchangeControl(unit="v", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6))
    )
    np.testing.assert_allclose(simulated(control), reference, atol=1e-12)
    assert np.real(reference[2, 2]) > 0.01


def test_a_coupled_simulation_runs_no_copy_of_the_simulate_code(monkeypatch):
    # Free-threaded CPython caches global lookups per code object: a function
    # made from the code of _simulate_compiled with other globals may read the
    # names of the other function's globals under load (issue #628). The
    # simulation of a coupling line runs _simulate_compiled itself, with its
    # backend passed in.
    import types

    from cudaq_pulse.runtime import _coupled
    from cudaq_pulse.runtime import simulate as _simulate

    made = []
    compiled = _coupled._compiled

    def spy(*args):
        made.append(compiled(*args))
        return made[-1]

    monkeypatch.setattr(_coupled, "_compiled", spy)
    qs = transmon_surface17(calibration=_my_lab_coupled()).replace(clock_ghz=2.0)
    alone = _alone(qs.physical_qudits[D4])
    phase = _phase(alone)
    assert len(made) == 1
    assert not (
        isinstance(made[0], types.FunctionType)
        and made[0].__code__ is _simulate._simulate_compiled.__code__
    )
    monkeypatch.undo()
    assert _phase(alone) == phase


# A complex amplitude that is not real (a pulse at a coupling line's tone):
# the table at its modulus, turned by its phase; a real one keeps its value.
# The REFERENCE is numpy's interp at the modulus, written out here.
_ODD = Table((-1.0, 0.0, 1.0), (-2.0e6, 0.0, 2.0e6))
# Not odd: 1 MHz at -0.5, 0 at 0, 3 MHz at 0.5 (2 MHz idle offset aside).
_BENT = Table((-0.5, 0.0, 0.5), (1.0e6, 0.0, 3.0e6))


@pytest.mark.parametrize(
    ("amplitude", "expected"),
    [
        (0.5j, 1.0e6 * 1j),
        (0.3 + 0.4j, 1.0e6 * (0.3 + 0.4j) / 0.5),
        (-0.5 + 0j, -1.0e6),
        (0.5 + 0j, 1.0e6),
    ],
)
def test_a_table_takes_a_complex_amplitude_at_its_modulus_turned_by_its_phase(amplitude, expected):
    found = _ODD(amplitude)
    assert found == pytest.approx(expected, abs=1e-6)
    # An imaginary part of 0 is a real amplitude: a float, as before.
    assert isinstance(found, float) == (complex(amplitude).imag == 0.0)


def test_a_table_that_is_not_odd_keeps_its_real_values_beside_the_real_axis():
    # On the axis, -0.4 is read at -0.4 (its own value, 0.8 MHz); just off it,
    # at its modulus 0.4 (2.4 MHz), turned by its phase, close to pi.
    assert _BENT(-0.4) == pytest.approx(0.8e6)
    assert _BENT(-0.4 + 0j) == pytest.approx(0.8e6)
    off = -0.4 + 1e-9j
    assert _BENT(off) == pytest.approx(2.4e6 * np.exp(1j * np.angle(off)), rel=1e-12)
    many = _BENT(np.array([-0.4, 0.4j, 0.3 + 0.4j]))
    assert many == pytest.approx([0.8e6, 2.4e6j, 3.0e6 * (0.3 + 0.4j) / 0.5])
    with pytest.raises(
        pulse.InvalidValueError, match=r"0.4\+0.4j\) \(at its modulus\) is outside it"
    ):
        _BENT(0.4 + 0.4j)


def test_an_exchange_control_takes_a_complex_amplitude_likewise():
    control = ExchangeControl(
        unit="volt", amplitudes=(-0.2, 0.0, 0.2), exchange_hz=(1.0e6, 1.0e6, 21.0e6)
    )
    assert control(0.1j) == pytest.approx(11.0e6j)
    assert control(0.06 + 0.08j) == pytest.approx(11.0e6 * (0.6 + 0.8j))
    assert control(-0.1) == pytest.approx(1.0e6)


def test_a_merged_replace_keeps_what_a_calibration_made():
    # replace(calibrations={gate: new}) changes the pulses only: a qudit
    # keeps the tuning, and a coupling the charge coupling, a calibration
    # gave it, here and in a system file.
    from cudaq_pulse.gates import CZ, READOUT

    mine = _my_lab_coupled()
    qs = transmon_surface17(calibration=mine)
    q = qs.physical_qudits[D4]
    readout = q.get_calibration(READOUT).replace(duration_ns=500.0)
    tuned = q.replace(calibrations={READOUT: readout})
    assert q.tuning is not None and tuned.tuning == q.tuning
    # A shipped qudit keeps it too: a readout is no part of its tuning.
    shipped = pulse.quantum_system("transmon_surface17").physical_qudits[D4]
    assert shipped.tuning is not None
    assert shipped.replace(calibrations={READOUT: readout}).tuning is shipped.tuning
    g_c = mine.charge_coupling_hz("X2-D4")
    (coupling,) = (c for c in qs.couplings if set(c.qudits) == {X2, D4})
    cz = coupling.get_calibration(CZ).replace(duration_ns=80.0)
    merged = coupling.replace(calibrations={CZ: cz})
    changed = qs.replace(couplings=[merged if c is coupling else c for c in qs.couplings])
    data = json.loads(json.dumps(changed.as_dict()))
    (pair,) = (e for e in data["calibrated"] if set(e.get("qudits", ())) == {X2, D4})
    assert pair["charge_coupling_hz"] == g_c
    back = pulse.QuantumSystem.from_dict(data)
    assert back == changed and back.fingerprint == changed.fingerprint
    assert back._description.coupling(X2, D4).charge_coupling_hz == g_c
    assert back._description.coupling(X2, D4).get_calibration(CZ) == cz
