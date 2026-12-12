# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``CatModel`` and its system file: ``{"kind": "cat", "cats": ...,
"photons": ..., "levels": ..., "dense_up_to": ..., "buffer": ...}``, the
keywords it is made with, in format ``cudaq-pulse.system/1``. A coupling
between a storage and its buffer is written as a plain coupling, its pump
under ``"controls"``, and is the two-photon exchange again when read. A
file without cats loads none of the cat module."""

from __future__ import annotations

import json
import pickle
import subprocess
import sys

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import QuantumSystemDefinitionError
from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit
from cudaq_pulse.quantum_systems.cat import CatModel, two_photon_exchange
from cudaq_pulse.quantum_systems.tuning import Table

_PUMP = Table((-1.0, 0.0, 1.0), (-1.0e6, 0.0, 1.0e6))


def _cat(model=None, couplings=None):
    return pulse.quantum_system(
        name="one-cat",
        qudits={
            0: PhysicalQudit(0, 4.0e9, 100.0, 150.0, anharmonicity_hz=-1.0e4, label="C0"),
            1: PhysicalQudit(1, 7.0e9, 0.016, 0.032, label="B0"),
        },
        couplings=[Coupling((0, 1), 0.0, control=_PUMP)] if couplings is None else couplings,
        model=CatModel(cats={0: 1}, photons=4.0, levels={0: 12, 1: 3}) if model is None else model,
    )


def _through_json(data):
    return json.loads(json.dumps(data))


@pytest.mark.level0
def test_the_model_round_trips_and_the_pump_is_the_two_photon_exchange_again():
    qs = _cat(CatModel(cats={0: 1}, photons={0: 3.0}, levels={0: 12, 1: 3}, buffer="eliminated"))
    assert qs.couplings[0].operator is two_photon_exchange
    assert qs.couplings[0].control == _PUMP
    data = _through_json(qs.as_dict())
    assert data["format"] == "cudaq-pulse.system/1"
    assert data["model"] == {
        "kind": "cat",
        "cats": {"0": 1},
        "photons": 3.0,
        "levels": {"0": 12, "1": 3},
        "dense_up_to": 512,
        "buffer": "eliminated",
    }
    assert data["couplings"] == [{"qudits": [0, 1], "strength_hz": 0.0}]
    assert data["controls"][0]["kind"] == "table"
    read = pulse.QuantumSystem.from_dict(data)
    assert read == qs and read.fingerprint == qs.fingerprint
    assert read.couplings[0].operator is two_photon_exchange


def test_photons_by_storage_are_written_by_storage():
    model = CatModel(cats={0: 1, 2: 3}, photons={0: 2.0, 2: 3.0})
    assert model.photons == {0: 2.0, 2: 3.0}
    assert CatModel(cats={0: 1, 2: 3}, photons={0: 2.0, 2: 2.0}).photons == 2.0


def test_the_model_is_read_only_compares_by_value_and_pickles():
    model = CatModel(cats={0: 1}, photons=4.0, levels={0: 12}, dense_up_to=64)
    assert model == CatModel(cats={0: 1}, photons=4.0, levels={0: 12}, dense_up_to=64)
    assert model != CatModel(
        cats={0: 1}, photons=4.0, levels={0: 12}, dense_up_to=64, buffer="eliminated"
    )
    assert hash(model) == hash(CatModel(cats={0: 1}, photons=4.0, levels={0: 12}, dense_up_to=64))
    assert pickle.loads(pickle.dumps(model)) == model
    assert repr(model) == "CatModel(cats={0: 1}, photons=4.0, levels={0: 12}, dense_up_to=64)"
    assert isinstance(model, OscillatorModel)
    with pytest.raises(AttributeError):
        model._cats = {}  # type: ignore[misc]
    with pytest.raises(TypeError):
        model.cats[0] = 2  # type: ignore[index]


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"cats": [0, 1], "photons": 4.0}, pulse.InvalidTypeError, "maps each storage"),
        ({"cats": {}, "photons": 4.0}, pulse.InvalidValueError, "names no cat"),
        ({"cats": {0: 0}, "photons": 4.0}, pulse.InvalidValueError, "names qudit 0 twice"),
        ({"cats": {0: -1}, "photons": 4.0}, pulse.InvalidValueError, "qudit indices"),
        ({"cats": {0: 1}, "photons": 0.0}, pulse.InvalidValueError, "positive finite"),
        ({"cats": {0: 1}, "photons": "4"}, pulse.InvalidTypeError, "a number of photons"),
        ({"cats": {0: 1}, "photons": {2: 4.0}}, pulse.InvalidValueError, "the cats are"),
        ({"cats": {0: 1}, "photons": 4.0, "buffer": "gone"}, pulse.InvalidValueError, "eliminated"),
        (
            {"cats": {0: 1}, "photons": 4.0, "dense_up_to": -1},
            pulse.InvalidValueError,
            "dense_up_to",
        ),
    ],
)
def test_a_model_it_cannot_make_is_refused_by_name(kwargs, error, message):
    with pytest.raises(error, match=message):
        CatModel(**kwargs)


def test_a_cat_coupling_that_names_its_buffer_first_is_refused():
    with pytest.raises(QuantumSystemDefinitionError, match="names its storage first"):
        _cat(couplings=[Coupling((1, 0), 0.0, control=_PUMP)])


def test_a_coupling_given_its_own_operator_keeps_it():
    def cross_kerr(a, b):
        return a.conj().T @ a @ b.conj().T @ b

    qs = _cat(couplings=[Coupling((0, 1), 1.0e3, operator=cross_kerr)])
    assert qs.couplings[0].operator is cross_kerr
    with pytest.raises(QuantumSystemDefinitionError, match="cannot hold"):
        qs.as_dict()


def test_code_states_are_the_two_coherent_states_of_a_storage():
    model = CatModel(cats={0: 1}, photons=4.0)
    plus, minus = model.code_states(0, 30)
    n = np.arange(30)
    assert np.allclose(minus, plus * (-1.0) ** n)
    assert abs(np.vdot(plus, plus) - 1.0) < 1e-9
    assert abs(np.vdot(plus, minus) - np.exp(-2 * 4.0)) < 1e-9
    assert np.allclose(model.code_states(2, 3), np.eye(2, 3))
    with pytest.raises(pulse.InvalidValueError, match="is a buffer"):
        model.code_states(1, 3)


@pytest.mark.parametrize(
    ("change", "path", "message"),
    [
        (lambda d: d["model"].pop("cats"), "model.cats", "is missing"),
        (lambda d: d["model"].pop("photons"), "model.photons", "is missing"),
        (lambda d: d["model"].update(photons=-1.0), "model", "positive finite"),
        (lambda d: d["model"].update(cats={"zero": 1}), "model.cats", "qudit indices"),
        (lambda d: d["model"].update(buffer="gone"), "model", "eliminated"),
        (lambda d: d["model"].update(c6_hz_um6=1.0), "model.c6_hz_um6", "is not a known key"),
        (lambda d: d["model"].update(kind="cats"), "model.kind", "must be one of"),
    ],
)
def test_a_file_s_cat_problems_are_named_at_their_paths(change, path, message):
    data = _through_json(_cat().as_dict())
    change(data)
    with pytest.raises(QuantumSystemDefinitionError) as error:
        pulse.QuantumSystem.from_dict(data)
    found = {p.path: p for p in error.value.problems}
    assert path in found, list(found)
    assert message in found[path].message or message in str(error.value)


def test_a_file_without_cats_loads_no_cat_module(tmp_path):
    path = tmp_path / "transmons.json"
    path.write_text(json.dumps(pulse.quantum_system("transmon_lattice:2").as_dict()))
    code = (
        "import sys, cudaq_pulse as pulse\n"
        f"pulse.QuantumSystem.load({str(path)!r}).as_dict()\n"
        "assert 'cudaq_pulse.quantum_systems.cat' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_file_with_cats_loads_the_cat_module(tmp_path):
    path = tmp_path / "cat.json"
    path.write_text(json.dumps(_cat().as_dict()))
    code = (
        "import sys, cudaq_pulse as pulse\n"
        f"qs = pulse.QuantumSystem.load({str(path)!r})\n"
        "assert type(qs.model).__name__ == 'CatModel'\n"
        "assert qs.couplings[0].operator.__name__ == 'two_photon_exchange'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_new_model_takes_the_couplings_as_they_were_given():
    from cudaq_pulse.quantum_systems import TransmonModel
    from cudaq_pulse.quantum_systems.cat import cat_chain

    chain = cat_chain(2)
    transmons = chain.replace(model=TransmonModel(levels={0: 3, 1: 3, 2: 3, 3: 3, 4: 2}))
    assert [c.operator for c in transmons.couplings] == [None, None]
    assert [c.control for c in transmons.couplings] == [c.control for c in chain.couplings]
    transmons.as_dict()
    one = chain.replace(model=CatModel(cats={2: 3}, photons=4.0))
    assert [c.operator for c in one.couplings] == [None, two_photon_exchange]
    back = one.replace(model=chain.model)
    assert back == chain and back.fingerprint == chain.fingerprint


@pytest.mark.parametrize(
    ("cats", "couplings", "path", "message"),
    [
        ({0: 1, 2: 40}, None, "model.cats", "names the buffer 40, which is not a qudit"),
        ({7: 1}, None, "model.cats", "names the storage 7"),
        ({0: 1}, [], "model.cats", "names the cat of storage 0 and buffer 1, which no coupling"),
    ],
)
def test_cats_the_system_does_not_hold_are_refused(cats, couplings, path, message):
    with pytest.raises(QuantumSystemDefinitionError) as error:
        _cat(CatModel(cats=cats, photons=4.0), couplings=couplings)
    found = {p.path: p.message for p in error.value.problems}
    assert path in found and message in found[path], found


def test_a_file_whose_cats_name_a_qudit_it_does_not_hold_is_refused():
    from cudaq_pulse.quantum_systems.cat import cat_chain

    data = _through_json(cat_chain(2).as_dict())
    data["model"]["cats"] = {"0": 1, "2": 40}
    with pytest.raises(QuantumSystemDefinitionError) as error:
        pulse.QuantumSystem.from_dict(data)
    assert [p.path for p in error.value.problems] == ["model.cats"]


def test_a_cat_coupling_that_names_its_buffer_first_is_refused_at_its_path_in_a_file():
    from cudaq_pulse.quantum_systems.cat import cat_chain

    data = _through_json(cat_chain(2).as_dict())
    data["couplings"][0]["qudits"] = [1, 0]
    data["controls"][0]["qudits"] = [1, 0]
    with pytest.raises(QuantumSystemDefinitionError) as error:
        pulse.QuantumSystem.from_dict(data)
    found = {p.path: p.message for p in error.value.problems}
    assert list(found) == ["couplings[0].qudits"], found
    assert "names the buffer 1 first" in found["couplings[0].qudits"]


def test_a_model_class_that_needs_arguments_is_named():
    with pytest.raises(
        pulse.InvalidTypeError, match=r"model=CatModel is a class .* model=CatModel\(\.\.\.\)"
    ):
        _cat(CatModel)  # type: ignore[arg-type]


@pytest.mark.parametrize("key", [" 0", "00", "0 ", "+0"])
def test_a_file_s_cats_keys_are_qudit_indices_as_written(key):
    data = _through_json(_cat().as_dict())
    data["model"]["cats"] = {key: 1}
    with pytest.raises(QuantumSystemDefinitionError) as error:
        pulse.QuantumSystem.from_dict(data)
    assert "model.cats" in {p.path for p in error.value.problems}


def test_an_exchange_the_user_gave_stays_when_the_model_changes():
    from cudaq_pulse.quantum_systems import OscillatorModel

    given = _cat(
        OscillatorModel(levels={0: 12, 1: 3}),
        couplings=[Coupling((0, 1), 0.0, operator=two_photon_exchange, control=_PUMP)],
    )
    there = given.replace(model=CatModel(cats={0: 1}, photons=4.0))
    back = there.replace(model=OscillatorModel(levels={0: 12, 1: 3}))
    assert back.couplings[0].operator is two_photon_exchange
    assert back == given


def test_couplings_given_again_stay_the_model_s_on_a_model_swap():
    from cudaq_pulse.quantum_systems import OscillatorModel

    qs = pulse.quantum_system("cat_chain:2")
    oscillators = OscillatorModel(levels={0: 12, 1: 3, 2: 12, 3: 3, 4: 2})
    again = qs.replace(couplings=list(qs.couplings))
    assert again == qs
    swapped = [s.replace(model=oscillators) for s in (qs, again)]
    assert [c.operator for c in swapped[0].couplings] == [None, None]
    assert swapped[0] == swapped[1]
    extra = Coupling((0, 4), 1.0e3, operator=two_photon_exchange)
    more = qs.replace(couplings=[*qs.couplings, extra]).replace(model=oscillators)
    assert [c.operator for c in more.couplings] == [None, None, two_photon_exchange]
