# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A target's simulation model, not a label, sets its qudits' levels and physics."""

from __future__ import annotations

import math
import pickle

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import _native
from cudaq_pulse.quantum_systems import (
    Coupling,
    MicrowaveDrive,
    OscillatorModel,
    PhysicalQudit,
    SimulationModel,
    TransmonModel,
)
from cudaq_pulse.quantum_systems.base import _Description
from cudaq_pulse.systems import transmon_lattice


def _target(model=TransmonModel, n=3):
    return pulse.quantum_system(
        name="models",
        qudits={
            q: PhysicalQudit(
                q, 5.0e9 + 0.1e9 * q, anharmonicity_hz=-300.0e6, t1_us=0.0, t2_star_us=0.0
            )
            for q in range(n)
        },
        model=model,
    )


def test_each_model_class_declares_its_levels():
    assert SimulationModel.levels == 2
    assert TransmonModel.levels == 3
    assert TransmonModel().levels_of(5) == 3
    assert "architecture" not in _Description.__slots__


def test_a_target_takes_a_model_class_or_instance_and_defaults_to_transmons():
    assert _target(TransmonModel).model == TransmonModel() == _target(TransmonModel()).model
    assert pulse.quantum_system(name="plain", qudits={}).model == TransmonModel()
    assert transmon_lattice(2).model == TransmonModel()
    assert _target(None).model is None
    with pytest.raises(pulse.InvalidTypeError, match="model must be a SimulationModel class"):
        _target("transmon")


def test_levels_are_overridden_by_qudit():
    model = TransmonModel(levels={0: 4, 2: 2})
    assert [model.levels_of(q) for q in range(4)] == [4, 3, 2, 3]
    assert repr(model) == "TransmonModel(levels={0: 4, 2: 2})"
    assert model == TransmonModel(levels={2: 2, 0: 4}) != TransmonModel()
    assert hash(model) == hash(TransmonModel(levels={2: 2, 0: 4}))
    assert repr(TransmonModel(levels={2: 2, 0: 4})) == repr(model)
    for wrong, message in [
        ({0: 1}, "qudit 0 needs 2 or more levels"),
        ({0: 3.0}, "qudit 0 needs 2 or more levels"),
        ({-1: 3}, "levels keys are qudit indices"),
        ({True: 3}, "levels keys are qudit indices"),
        ({0: 4, "1": 2}, r"levels keys are qudit indices \(ints from 0\), got '1'"),
        ({0: 4, None: 2}, r"levels keys are qudit indices \(ints from 0\), got None"),
    ]:
        with pytest.raises(pulse.InvalidValueError, match=message):
            TransmonModel(levels=wrong)
    with pytest.raises(pulse.InvalidTypeError, match="levels must be a dict"):
        TransmonModel(levels=[3])  # type: ignore[arg-type]


def test_the_model_sets_the_transition_table():
    transmon = _target()
    assert transmon.transition_freq.shape == (3, 3, 3)
    assert transmon.transition_freq[1, 1, 2] == pytest.approx(5.1e9 - 300e6)
    plain = _target(SimulationModel)
    assert plain.transition_freq.shape == (3, 2, 2)
    assert plain.transition_freq[1, 0, 1] == 5.1e9
    mixed = _target(TransmonModel(levels={0: 4, 2: 2}))
    table = mixed.transition_freq
    assert table.shape == (3, 4, 4)
    assert table[0, 2, 3] == pytest.approx(5.0e9 - 2 * 300e6)
    assert math.isnan(table[1, 2, 3]) and math.isnan(table[2, 1, 2])
    assert table[2, 0, 1] == 5.2e9


def test_devices_of_different_models_are_different_devices():
    quantum_systems = [_target(m) for m in (TransmonModel, SimulationModel)]
    assert quantum_systems[0] != quantum_systems[1]
    assert quantum_systems[0] == _target(TransmonModel())
    assert quantum_systems[0] != _target(TransmonModel(levels={0: 4}))


class _Shifted(TransmonModel):
    """A model of the user's own: *shift_hz* moves its second level."""

    def __init__(self, shift_hz):
        super().__init__()
        self.shift_hz = shift_hz

    def energies_hz(self, qudit, levels):
        energies = super().energies_hz(qudit, levels)
        energies[2] += float(np.sum(self.shift_hz))
        return energies


class _SlottedShift(_Shifted):
    __slots__ = ("_slot",)

    def __init__(self, shift_hz):
        super().__init__(0.0)
        self._slot = shift_hz


@pulse.kernel
def _drive_12(q):
    d = get_drive_line(q)
    drive(d, square(40 * pulse.ns, 0.01), tone=d.tones[(1, 2)])


def test_systems_whose_own_models_hold_other_values_share_no_program():
    a, b = _target(_Shifted(0.0)), _target(_Shifted(-200.0e6))
    assert repr(a.model) == repr(b.model)
    assert a != b and a.fingerprint != b.fingerprint
    programs = [_drive_12.lower(system.qudits[0]).mlir() for system in (a, b)]
    assert "4.700000e+09" in programs[0] and "4.500000e+09" not in programs[0]
    assert "4.500000e+09" in programs[1] and "4.700000e+09" not in programs[1]
    # Unpickling finds a live system by its fingerprint.
    assert [pickle.loads(pickle.dumps(s)).model.shift_hz for s in (a, b)] == [0.0, -200.0e6]


@pytest.mark.parametrize("model", [_Shifted, _SlottedShift])
def test_a_model_of_the_user_s_own_is_compared_by_all_it_holds(model):
    long = np.zeros(2000)
    other = long.copy()
    other[1000] = 1.0
    close = np.array([1.0, 1.0 + 1e-12])
    values = [0.0, 1.0, long, other, close, np.ones(2), {"by_qudit": long}, {"by_qudit": other}]
    systems = [_target(model(value)) for value in values]
    assert len({s.fingerprint for s in systems}) == len(values)
    # Equal values are one system, whatever type of number holds them.
    assert _target(model(1)) == _target(model(np.float64(1.0))) == systems[1]
    assert _target(model(other.copy())) == systems[3]


@pulse.kernel
def _drive_last(q):
    drive(get_drive_line(q), square(8, 0.1))


@pytest.mark.parametrize(
    ("model", "levels", "expected"),
    [
        (TransmonModel(levels={0: 4}), None, "4, 3, 3"),
        (TransmonModel, {2: 2}, "3, 3, 2"),
        (TransmonModel, 2, "2, 2, 2"),
    ],
)
def test_qudits_a_program_leaves_out_keep_the_levels_they_would_have(model, levels, expected):
    quantum_system = _target(model)
    lowered = pulse.compile(_drive_last, quantum_system=quantum_system).lower(
        quantum_system.qudits[2]
    )
    result = pulse.simulate(lowered, levels=levels)
    assert result.qudits == (2,)
    assert f"level_counts = [{expected}]" in lowered.mlir()


@pulse.kernel
def _drive_two(q, r):
    drive(get_drive_line(q), square(8, 0.1))
    drive(get_drive_line(r), square(8, 0.1))


@pytest.mark.parametrize(
    ("levels", "message"),
    [
        (1, r"qudit 0 has 1 level; every qudit needs at least two"),
        ({0: 3, 1: 1}, r"qudit 1 has 1 level; every qudit needs at least two"),
        (0, r"qudit 0 has 0 levels; every qudit needs at least two"),
    ],
)
def test_simulate_names_the_qudit_with_too_few_levels(levels, message):
    quantum_system = _target()
    lowered = pulse.compile(_drive_two, quantum_system=quantum_system).lower(
        quantum_system.qudits[0], quantum_system.qudits[1]
    )
    with pytest.raises(pulse.InvalidValueError, match=message):
        pulse.simulate(lowered, levels=levels)


def test_qudit_property_tables_keyed_by_qudit_index():
    expected_t1 = {0: 45.0, 1: 60.0, 2: 80.0}
    expected_t2 = {0: 30.0, 1: 20.0, 2: 50.0}
    expected_alpha = {0: -280.0e6, 1: -310.0e6, 2: -330.0e6}
    qs = pulse.quantum_system(
        name="tables",
        qudits={
            i: PhysicalQudit(
                i,
                5.0e9 + 0.1e9 * i,
                expected_t1[i],
                expected_t2[i],
                anharmonicity_hz=expected_alpha[i],
            )
            for i in expected_t1
        },
    )
    for table, expected in (
        (qs.t1_times, expected_t1),
        (qs.t2_times, expected_t2),
        (qs.anharmonicities, expected_alpha),
    ):
        assert type(table) is dict
        assert table == pytest.approx(expected)


def test_model_energies_and_transitions_hz():
    f01 = 5.1e9
    alpha = -290.0e6
    qs = pulse.quantum_system(
        name="energies",
        qudits={0: PhysicalQudit(0, f01, 50.0, 30.0, anharmonicity_hz=alpha)},
    )
    q = qs.physical_qudits[0]

    transmon = TransmonModel()
    assert transmon.energies_hz(q, 3) == pytest.approx([0.0, f01, 2 * f01 + alpha])
    assert transmon.transitions_hz(q, 3) == pytest.approx(
        {(0, 1): f01, (0, 2): 2 * f01 + alpha, (1, 2): f01 + alpha}
    )

    plain = SimulationModel()
    assert plain.energies_hz(q, 3) == pytest.approx([0.0, f01, 2 * f01])
    assert plain.transitions_hz(q, 3) == pytest.approx({(0, 1): f01, (0, 2): 2 * f01, (1, 2): f01})


def test_transmon_energies_without_anharmonicity():
    f01 = 5.0e9
    qs = pulse.quantum_system(
        name="no_alpha",
        qudits={0: PhysicalQudit(0, f01, 50.0, 30.0, anharmonicity_hz=None)},
    )
    q = qs.physical_qudits[0]

    model = TransmonModel()
    assert model.energies_hz(q, 2) == pytest.approx([0.0, f01])
    with pytest.raises(pulse.InvalidValueError, match="gives no anharmonicity_hz"):
        model.energies_hz(q, 3)


# ── OscillatorModel: the physics TransmonModel is one case of ───────────────


def test_a_transmon_model_is_an_oscillator_model():
    assert TransmonModel.__mro__ == (TransmonModel, OscillatorModel, SimulationModel, object)
    assert OscillatorModel.levels == 3 == OscillatorModel().levels_of(7)
    assert repr(OscillatorModel(levels={1: 12})) == "OscillatorModel(levels={1: 12})"
    assert OscillatorModel() != TransmonModel() and OscillatorModel() == OscillatorModel()
    assert hash(OscillatorModel(levels={0: 4})) != hash(TransmonModel(levels={0: 4}))
    assert _target(OscillatorModel) != _target(TransmonModel)
    assert _target(OscillatorModel).model == OscillatorModel()
    for model in (OscillatorModel(), OscillatorModel(levels={0: 12, 2: 2})):
        moved = pickle.loads(pickle.dumps(model))
        assert type(moved) is OscillatorModel and moved == model
    data = _target(OscillatorModel).as_dict()
    assert data["model"] == {"kind": "oscillator"}
    assert pulse.QuantumSystem.from_dict(data).model == OscillatorModel()


def test_the_oscillator_model_is_a_public_name_of_quantum_systems():
    from cudaq_pulse import quantum_systems

    assert "OscillatorModel" in quantum_systems.__all__
    names: dict[str, object] = {}
    exec("from cudaq_pulse.quantum_systems import *", names)
    assert names["OscillatorModel"] is OscillatorModel


def test_the_oscillator_model_is_immutable_and_its_subclasses_are_not():
    for change in (
        lambda: setattr(OscillatorModel, "levels", 5),
        lambda: setattr(OscillatorModel, "energies_hz", lambda self, qudit, levels: []),
        lambda: delattr(OscillatorModel, "_simulate"),
    ):
        with pytest.raises(TypeError, match="immutable type"):
            change()

    class Mode(OscillatorModel):
        pass

    Mode.levels = 20
    assert Mode().levels_of(0) == 20


def test_freezing_a_class_freezes_its_mutable_bases_first():
    class Base:
        pass

    class Middle(Base):
        pass

    class Leaf(Middle):
        pass

    _native.freeze_type(Leaf)
    for cls in (Base, Middle, Leaf):
        with pytest.raises(TypeError, match="immutable type"):
            cls.x = 1  # type: ignore[attr-defined]


def test_an_oscillator_without_an_anharmonicity_is_a_linear_mode():
    f01 = 5.0e9
    qs = pulse.quantum_system(
        name="mode", qudits={0: PhysicalQudit(0, f01, 50.0, 30.0, anharmonicity_hz=None)}
    )
    q = qs.physical_qudits[0]
    assert OscillatorModel().energies_hz(q, 5) == pytest.approx([k * f01 for k in range(5)])
    with pytest.raises(pulse.InvalidValueError, match="gives no anharmonicity_hz"):
        TransmonModel().energies_hz(q, 5)
    alpha = -2.0e8
    q = q.replace(anharmonicity_hz=alpha)
    assert OscillatorModel().energies_hz(q, 4) == TransmonModel().energies_hz(q, 4)


@pulse.kernel
def _displace(q):
    drive(get_drive_line(q), square(40, 0.1))


def _mode(model, anharmonicity_hz):
    return pulse.quantum_system(
        name="mode",
        qudits={
            0: PhysicalQudit(
                0,
                5.0e9,
                0.0,
                0.0,
                anharmonicity_hz=anharmonicity_hz,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
        },
        model=model,
    )


@pytest.mark.parametrize("alpha", [-200e6, None])
def test_a_drive_at_the_models_transition_excites_the_simulated_level(alpha):
    class Spread(TransmonModel):
        def energies_hz(self, qudit, levels):
            return [k * qudit.frequency_hz - k * (k - 1) * 200e6 for k in range(levels)]

    @pulse.kernel
    def excite(q):
        d = get_drive_line(q)
        drive(d, square(40 * pulse.ns, math.pi / 40 / math.sqrt(2)), tone=d.tones[(1, 2)])

    qs = _mode(Spread(), alpha)
    result = pulse.simulate(excite, qs.qudits[0], initial_state=np.diag([0.0, 1.0, 0.0]))
    assert result.level_population(2) > 0.99


def test_a_model_whose_levels_need_more_than_one_anharmonicity_is_refused():
    class Uneven(TransmonModel):
        def energies_hz(self, qudit, levels):
            return [0.0, 5e9, 9.8e9, 14e9][:levels]

    qs = _mode(Uneven(), -200e6)
    with pytest.raises(pulse.UnsupportedError, match="Uneven.*qudit 0"):
        pulse.simulate(_displace, qs.qudits[0], levels=4)


def test_a_linear_mode_is_displaced_into_a_coherent_state():
    # A resonant drive of amplitude A rad/ns for T ns displaces a linear mode
    # by |alpha| = A T / 2, so P(n) is Poisson of mean |alpha|^2.
    qs = _mode(OscillatorModel(levels={0: 24}), None)
    result = pulse.simulate(pulse.compile(_displace, quantum_system=qs).lower(qs.qudits[0]))
    assert result.dims == (24,)
    mean = (0.1 * (result.times_ns[1] - result.times_ns[0]) / 2) ** 2
    assert mean == pytest.approx(1.0)
    poisson = np.array([math.exp(-mean) * mean**k / math.factorial(k) for k in range(24)])
    assert np.max(np.abs(np.asarray(result.level_populations()) - poisson)) < 1e-6
    # The same mode written as a transmon of anharmonicity 0 is the same program.
    same = _mode(TransmonModel(levels={0: 24}), 0.0)
    again = pulse.simulate(pulse.compile(_displace, quantum_system=same).lower(same.qudits[0]))
    assert np.array_equal(np.asarray(again.density_matrix), np.asarray(result.density_matrix))


@pulse.kernel
def _swap_half(q, r):
    drive(get_drive_line(q), square(20, 0.5 * math.pi / 20))
    wait(get_drive_line(q), 40)
    sync(get_drive_line(q), get_drive_line(r))


def test_coupled_oscillators_exchange_as_coupled_transmons_do():
    def system(model):
        return pulse.quantum_system(
            name="pair",
            qudits={
                i: PhysicalQudit(
                    i,
                    5.0e9,
                    0.0,
                    0.0,
                    anharmonicity_hz=-2.0e8,
                    drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
                )
                for i in range(2)
            },
            couplings=[Coupling((0, 1), 5.0e6)],
            model=model,
        )

    results = []
    for model in (OscillatorModel, TransmonModel):
        qs = system(model)
        lowered = pulse.compile(_swap_half, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1])
        results.append(pulse.simulate(lowered))
        assert [q.dressed_frequency_hz for q in qs.qudits] == [
            q.dressed_frequency_hz for q in system(TransmonModel).qudits
        ]
        assert qs.qudits[0].dressed_frequency_hz != 5.0e9
    assert results[0].level_populations(1)[1] > 0.05
    assert np.array_equal(
        np.asarray(results[0].density_matrix), np.asarray(results[1].density_matrix)
    )
