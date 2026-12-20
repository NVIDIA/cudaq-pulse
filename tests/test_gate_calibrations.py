# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gate calibrations: pulse.gates, get_calibration on lines, qudits and
couplings, and the pulses they derive where a quantum system publishes none."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.gates import CZ, READOUT, X90, Y90, Gate, S, T, X, Y, Z
from cudaq_pulse.quantum_systems import (
    Coupling,
    DispersiveReadout,
    DragPulse,
    FluxCZ,
    MicrowaveDrive,
    PhysicalQudit,
    ReadoutPulse,
    VirtualZ,
)

_X = DragPulse(duration_ns=40.0, sigma_ns=10.0)
_AREA_NS = 10.0 * math.sqrt(2 * math.pi) * math.erf(40.0 / (2 * math.sqrt(2) * 10.0))
_READOUT = ReadoutPulse(duration_ns=300.0, sigma_ns=10.0, integration_ns=400.0)


def _qudit(index=0, **fields):
    fields.setdefault("calibrations", {X: _X, READOUT: _READOUT})
    return PhysicalQudit(index, 5.0e9 + 1e8 * index, 50.0, 30.0, anharmonicity_hz=-2.0e8, **fields)


def _device(**fields):
    qudits = {0: _qudit(0, **fields), 1: _qudit(1)}
    cz = FluxCZ(duration_ns=60.0, buffer_ns=10.0, interaction_frequency_hz=4.4e9)
    couplings = [Coupling((0, 1), 5.0e6, calibrations={CZ: cz})]
    target = pulse.quantum_system(name="gates", qudits=qudits, couplings=couplings)
    return target


def _mlir(lowered, name):
    return lowered.mlir().replace(name, "kernel")


# ── pulse.gates ─────────────────────────────────────────────────────────────


def test_the_gates_are_one_name_each():
    assert [g.name for g in Gate] == ["X", "X90", "Y", "Y90", "Z", "S", "T", "CZ", "READOUT"]
    assert [str(g) for g in Gate] == ["x", "x90", "y", "y90", "z", "s", "t", "cz", "readout"]
    assert (pulse.gates.X, pulse.gates.READOUT) == (Gate.X, Gate.READOUT)
    assert not hasattr(pulse.gates, "SX") and not hasattr(pulse.gates, "MEASURE")
    assert not hasattr(pulse.gates, "TDG") and not hasattr(pulse.gates, "SDG")


def test_the_gate_values_are_the_ones_targets_check():
    from cudaq_pulse.quantum_systems.base import _GATES

    assert set(_GATES) == {str(g) for g in Gate}


def test_neither_import_nor_a_device_loads_the_gates():
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, cudaq_pulse as p; p.quantum_system('transmon_surface17'); "
            "print('cudaq_pulse.gates' in sys.modules); p.gates; "
            "print('cudaq_pulse.gates' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert out == ["False", "True"]


# ── Derivations ─────────────────────────────────────────────────────────────


def test_an_unpublished_amplitude_makes_the_rotation():
    qudit = _qudit()
    assert qudit.get_calibration(X) == _X.replace(amplitude=math.pi / _AREA_NS)
    assert qudit.get_calibration(X90) == _X.replace(amplitude=math.pi / 2 / _AREA_NS)
    scaled = _qudit(drive=MicrowaveDrive(amplitude_scale_rad_per_ns=2.0))
    assert scaled.get_calibration(X).amplitude == pytest.approx(math.pi / (2.0 * _AREA_NS))


def test_an_unpublished_amplitude_of_a_ladder_s_1_2_transition_counts_its_matrix_element():
    qudit = _qudit(calibrations={X: _X, (X, (1, 2)): _X})
    x12 = qudit.get_calibration(X, (1, 2))
    assert x12.amplitude == pytest.approx(math.pi / (math.sqrt(2.0) * _AREA_NS))


def test_an_unpublished_amplitude_takes_the_drive_scale_of_a_published_x():
    qudit = _qudit(drive=MicrowaveDrive(), calibrations={X: _X.replace(amplitude=0.2), X90: _X})
    scale = math.pi / (0.2 * _AREA_NS)
    assert qudit.get_calibration(X90).amplitude == pytest.approx(math.pi / 2 / (scale * _AREA_NS))


def test_x90_y_and_y90_derive_from_x():
    x = _X.replace(amplitude=0.3, beta_ns=0.5)
    qudit = _qudit(calibrations={X: x})
    assert qudit.get_calibration(X) == x
    assert qudit.get_calibration(X90) == x.replace(amplitude=0.15)
    assert qudit.get_calibration(Y) == x.replace(phase_rad=math.pi / 2)
    assert qudit.get_calibration(Y90) == x.replace(amplitude=0.15, phase_rad=math.pi / 2)


def test_a_published_calibration_is_used_as_published():
    x90 = DragPulse(duration_ns=20.0, sigma_ns=5.0, amplitude=0.4)
    qudit = _qudit(calibrations={X: _X, X90: x90})
    assert qudit.get_calibration(X90) == x90
    assert qudit.get_calibration(Y90) == x90.replace(phase_rad=math.pi / 2)


def test_the_phase_gates_are_virtual_zs_on_every_transition():
    for qudit in (_qudit(), _qudit(calibrations={})):
        assert qudit.get_calibration(Z) == VirtualZ(phase_rad=math.pi)
        assert qudit.get_calibration(S) == VirtualZ(phase_rad=math.pi / 2)
        assert qudit.get_calibration(T) == VirtualZ(phase_rad=math.pi / 4)
        assert qudit.get_calibration(T, transition=(1, 2)) == VirtualZ(phase_rad=math.pi / 4)
    t = _qudit().get_calibration(T)
    assert t.replace(phase_rad=-t.phase_rad) == VirtualZ(phase_rad=-math.pi / 4)
    assert repr(t) == f"VirtualZ(phase_rad={math.pi / 4!r})"


def test_a_published_phase_gate_is_used_as_published():
    corrected = VirtualZ(phase_rad=math.pi / 4 + 0.01)
    qudit = _qudit(calibrations={X: _X, T: corrected})
    assert qudit.get_calibration(T) == corrected
    assert qudit.get_calibration(S) == VirtualZ(phase_rad=math.pi / 2)
    with pytest.raises(pulse.InvalidTypeError, match="T calibration of qudit 0 must be a VirtualZ"):
        _qudit(calibrations={T: _X})
    with pytest.raises(
        pulse.InvalidTypeError, match="X calibration of qudit 0 must be a DragPulse"
    ):
        _qudit(calibrations={X: corrected})


def test_what_is_neither_published_nor_derived_names_the_qudit():
    bare = _qudit(label="D1", calibrations={})
    with pytest.raises(pulse.NotFoundError) as raised:
        bare.get_calibration(READOUT)
    assert str(raised.value).strip("'\"") == (
        "qudit 0 (D1) publishes no pulse.gates.READOUT calibration; it publishes none"
    )
    with pytest.raises(pulse.NotFoundError, match="publishes no pulse.gates.X calibration"):
        bare.get_calibration(Y90)
    with pytest.raises(pulse.InvalidValueError, match="CZ is calibrated on a coupling"):
        _qudit().get_calibration(CZ)
    with pytest.raises(pulse.InvalidValueError, match="did you mean pulse.gates.X90"):
        _qudit().get_calibration("x91")
    with pytest.raises(pulse.InvalidTypeError, match="a gate is one of"):
        _qudit().get_calibration(1)


def test_another_transition_must_be_published():
    x12 = DragPulse(duration_ns=40.0, sigma_ns=10.0, amplitude=0.2)
    qudit = _qudit(calibrations={X: _X, (X, (1, 2)): x12})
    assert qudit.get_calibration(X, transition=(1, 2)) == x12
    assert qudit.get_calibration(X90, transition=[1, 2]) == x12.replace(amplitude=0.1)
    assert qudit == _qudit(calibrations={"x": _X, ("x", (1, 2)): x12})
    with pytest.raises(pulse.NotFoundError) as raised:
        _qudit().get_calibration(X, transition=(1, 2))
    assert "publishes no pulse.gates.X (1, 2) calibration; it publishes pulse.gates.X, " in str(
        raised.value
    )
    for wrong in ((1, 1), (2, 1), (0,), "01", (0, 1.0)):
        with pytest.raises(pulse.InvalidValueError, match="a transition is"):
            _qudit().get_calibration(X, transition=wrong)


def test_a_qudit_checks_its_calibrations():
    with pytest.raises(
        pulse.InvalidTypeError, match="X calibration of qudit 0 must be a DragPulse"
    ):
        _qudit(calibrations={X: _READOUT})
    with pytest.raises(pulse.InvalidValueError, match="CZ is a coupling's calibration"):
        _qudit(calibrations={CZ: FluxCZ(duration_ns=60.0)})
    with pytest.raises(pulse.InvalidTypeError, match="map gates to calibrations"):
        _qudit(calibrations=[X])


def test_get_calibration_is_the_one_way_to_read_a_calibration():
    x12 = DragPulse(duration_ns=40.0, sigma_ns=10.0, amplitude=0.2)
    qudit = _qudit(calibrations={"x": _X, READOUT: _READOUT, ("x", (1, 2)): x12})
    coupling = _device().couplings[0]
    # No raw view of what is published: X's amplitude, unpublished, is derived.
    assert not hasattr(qudit, "calibrations") and not hasattr(coupling, "calibrations")
    assert _X.amplitude is None and qudit.get_calibration(X).amplitude is not None
    assert qudit.get_calibration(X, (1, 2)) == x12
    assert qudit.get_calibration(READOUT) == _READOUT
    assert coupling.get_calibration(CZ) == FluxCZ(
        duration_ns=60.0, buffer_ns=10.0, interaction_frequency_hz=4.4e9
    )


def test_replace_changes_the_named_calibrations_and_keeps_the_rest():
    x12 = DragPulse(duration_ns=40.0, sigma_ns=10.0, amplitude=0.2)
    qudit = _qudit(calibrations={"x": _X, READOUT: _READOUT, ("x", (1, 2)): x12})
    readout = _READOUT.replace(duration_ns=500.0)
    tuned = qudit.replace(calibrations={READOUT: readout})
    assert tuned.get_calibration(READOUT) == readout
    # The rest as they were: X still unpublished in amplitude, so derived.
    assert tuned.get_calibration(X) == qudit.get_calibration(X)
    assert tuned.get_calibration(X, (1, 2)) == x12
    assert tuned == _qudit(calibrations={"x": _X, READOUT: readout, ("x", (1, 2)): x12})
    # Nothing named, nothing changed.
    assert qudit.replace(calibrations={}) == qudit
    # A new gate is added beside the rest.
    x90 = DragPulse(duration_ns=20.0, sigma_ns=5.0, amplitude=0.4)
    assert qudit.replace(calibrations={X90: x90}).get_calibration(X90) == x90
    assert qudit.replace(calibrations={X90: x90}).get_calibration(X, (1, 2)) == x12


def test_replace_drops_a_calibration_mapped_to_none():
    x12 = DragPulse(duration_ns=40.0, sigma_ns=10.0, amplitude=0.2)
    qudit = _qudit(calibrations={X: _X, READOUT: _READOUT, (X, (1, 2)): x12})
    dropped = qudit.replace(calibrations={(X, (1, 2)): None})
    assert dropped == _qudit(calibrations={X: _X, READOUT: _READOUT})
    with pytest.raises(pulse.NotFoundError):
        dropped.get_calibration(X, (1, 2))
    # Dropping a gate the qudit does not publish leaves it unpublished: no
    # error, nothing changed.
    assert dropped.replace(calibrations={(X, (1, 2)): None}) == dropped
    assert _qudit(calibrations={}).replace(calibrations={READOUT: None}) == _qudit(calibrations={})
    # A gate that is no gate of a qudit is refused, dropped or not.
    with pytest.raises(pulse.InvalidValueError):
        qudit.replace(calibrations={CZ: None})
    coupling = _device().couplings[0]
    with pytest.raises(pulse.NotFoundError):
        coupling.replace(calibrations={CZ: None}).get_calibration(CZ)
    cz = FluxCZ(duration_ns=80.0)
    assert coupling.replace(calibrations={CZ: cz}).get_calibration(CZ) == cz


def test_replacing_one_calibration_of_a_shipped_qudit_keeps_the_others_as_stored():
    qs = pulse.quantum_system("transmon_surface17")
    q = qs.physical_qudits[4]
    readout = q.get_calibration(READOUT).replace(duration_ns=500.0)
    tuned = q.replace(calibrations={READOUT: readout})
    assert tuned.get_calibration(READOUT) == readout
    # Every other published entry, exactly as stored: X keeps its unpublished
    # amplitude, so it stays derived.
    assert tuned.get_calibration(X) == q.get_calibration(X)
    assert all(
        tuned._calibrations[key] is value
        for key, value in q._calibrations.items()
        if key != "readout"
    )
    assert list(tuned._calibrations) == list(q._calibrations)
    changed = qs.replace(qudits={**qs.physical_qudits, 4: tuned})
    assert changed.fingerprint != qs.fingerprint
    # Its fingerprint is that of the stored set with only the readout new.
    whole = dict(q._calibrations)
    whole["readout"] = tuned._calibrations["readout"]
    assert tuned._calibrations == whole


def test_every_qudit_of_a_shipped_system_gives_an_x_and_a_readout():
    dev = pulse.quantum_system("transmon_surface17")
    for qudit in dev.physical_qudits.values():
        assert type(qudit.get_calibration(X)) is DragPulse
        assert qudit.get_calibration(X).amplitude is not None
        assert type(qudit.get_calibration(READOUT)) is ReadoutPulse


# ── On a quantum system ─────────────────────────────────────────────────────────────


def test_a_qudit_handle_and_a_coupling_give_the_device_calibrations():
    dev = pulse.quantum_system("transmon_surface17")
    q = dev.qudits[4]
    assert q.get_calibration(X) == dev.physical_qudits[4].get_calibration(X)
    assert q.get_calibration(X).amplitude == pytest.approx(math.pi / _AREA_NS)
    assert q.get_calibration(READOUT) == ReadoutPulse(
        duration_ns=300.0, sigma_ns=10.0, integration_ns=400.0
    )
    a, d = dev.qudit("X1"), dev.qudit("D2")
    cz = dev.coupling(a, d).get_calibration(CZ)
    assert (cz.duration_ns, cz.buffer_ns) == (98.0, 15.0)
    assert cz.interaction_frequency_hz == pytest.approx(4.693e9)
    assert dev.coupling(d, a) is dev.coupling(a, d)
    assert dev.coupling(a, d).strength_hz == dev._description.coupling(a.index, d.index).strength_hz


def test_a_coupling_of_a_device_takes_its_handles():
    dev = pulse.quantum_system("transmon_surface17")
    with pytest.raises(pulse.NotFoundError, match="are not coupled"):
        dev.coupling(dev.qudits[0], dev.qudits[1])
    with pytest.raises(pulse.InvalidTypeError, match="takes two qudit handles"):
        dev.coupling(0, 1)  # type: ignore[arg-type]
    other = _device()
    with pytest.raises(pulse.QuantumSystemMismatchError, match="not of 'transmon_surface17'"):
        dev.coupling(other.qudits[0], dev.qudits[0])


def test_the_fingerprint_holds_the_calibrations():
    prints = {
        _device().fingerprint,
        _device(calibrations={X: _X}).fingerprint,
        _device(calibrations={X: _X.replace(amplitude=0.1)}).fingerprint,
        _device(calibrations={X: _X, (X, (1, 2)): _X}).fingerprint,
    }
    assert len(prints) == 4


# ── In a kernel ─────────────────────────────────────────────────────────────


def test_a_line_gives_its_qudits_calibrated_pulses_and_they_play():
    dev = _device()
    amplitude = math.pi / _AREA_NS

    @pulse.kernel
    def calibrated(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        x = d.get_calibration(pulse.gates.X)
        drive(d, x)
        drive(d, x.replace(amplitude=x.amplitude / 2))
        sync(d, r)
        readout(r, r.get_calibration(pulse.gates.READOUT))

    @pulse.kernel
    def written(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        drive(d, drag(40 * pulse.ns, amplitude, 10 * pulse.ns, 0 * pulse.ns))
        drive(d, drag(40 * pulse.ns, amplitude / 2, 10 * pulse.ns, 0 * pulse.ns))
        sync(d, r)
        readout(r, gaussian_square(300 * pulse.ns, 1.0, 10 * pulse.ns, 260 * pulse.ns))

    q = dev.qudits[0]
    assert _mlir(calibrated.lower(q), "calibrated") == _mlir(written.lower(q), "written")


def test_a_line_has_the_calibrations_of_its_kind():
    dev = _device()

    @pulse.kernel
    def wrong_line(q):
        d = get_drive_line(q)
        drive(d, d.get_calibration(pulse.gates.READOUT))

    with pytest.raises(pulse.CompilationError, match="it is the readout line's"):
        wrong_line.lower(dev.qudits[0])

    @pulse.kernel
    def cz_on_a_line(q):
        r = get_readout_line(q)
        r.get_calibration(pulse.gates.CZ)

    with pytest.raises(pulse.CompilationError, match=r"qs.coupling\(a, b\)"):
        cz_on_a_line.lower(dev.qudits[0])

    @pulse.kernel
    def t_on_a_readout_line(q):
        r = get_readout_line(q)
        r.get_calibration(pulse.gates.T)

    with pytest.raises(pulse.CompilationError, match="it is the drive line's"):
        t_on_a_readout_line.lower(dev.qudits[0])

    @pulse.kernel
    def t_read_out(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        readout(r, d.get_calibration(pulse.gates.T))

    with pytest.raises(pulse.CompilationError, match="phase gate and does not readout") as raised:
        t_read_out.lower(dev.qudits[0])
    assert raised.value.code is pulse.ErrorCode.CALIBRATION

    @pulse.kernel
    def t_on_a_line_as_tone(q):
        d = get_drive_line(q)
        drive(d, d.get_calibration(pulse.gates.T), tone=d)

    with pytest.raises(pulse.CompilationError, match="shifts the phase of a tone") as raised:
        t_on_a_line_as_tone.lower(dev.qudits[0])
    assert raised.value.code is pulse.ErrorCode.WRONG_ARGUMENT


def test_a_runtime_qudit_has_no_calibration_while_compiling():
    dev = _device()

    @pulse.kernel
    def slotted(q: pulse.Qudit):
        d = get_drive_line(q)
        drive(d, d.get_calibration(pulse.gates.X))

    with pytest.raises(pulse.CompilationError, match="runtime parameter"):
        slotted.lower(dev.qudits[0])


def test_what_does_not_play_says_why():
    dev = _device()
    cz = dev.coupling(dev.qudits[0], dev.qudits[1]).get_calibration(CZ)

    @pulse.kernel
    def flux(q):
        drive(get_drive_line(q), cz)

    with pytest.raises(pulse.CompilationError, match="a FluxCZ does not play"):
        flux.lower(dev.qudits[0])

    @pulse.kernel
    def unpublished(q):
        drive(get_drive_line(q), _X)

    with pytest.raises(pulse.CompilationError, match="has no amplitude, so it does not play"):
        unpublished.lower(dev.qudits[0])

    @pulse.kernel
    def not_a_waveform(q):
        drive(get_drive_line(q), 3.0)

    with pytest.raises(pulse.CompilationError):
        not_a_waveform.lower(dev.qudits[0])


# ── Metadata ────────────────────────────────────────────────────────────────


def test_metadata_is_the_users_own_and_no_part_of_the_device():
    tagged = {"fridge": "B", "fit": {"r2": 0.99, "points": [1, 2, 3]}, "note": None}
    dev = _device(metadata=tagged)
    qudit = dev.physical_qudits[0]
    assert qudit.metadata == tagged and _qudit().metadata == {}
    with pytest.raises(TypeError):
        qudit.metadata["fridge"] = "C"  # type: ignore[index]
    assert dev == _device() and dev.fingerprint == _device().fingerprint
    for wrong in ({"when": object()}, {1: "one"}, ["a"]):
        with pytest.raises(pulse.InvalidTypeError, match="metadata of qudit 0"):
            _qudit(metadata=wrong)


# ── System files ────────────────────────────────────────────────────────────


def test_calibrations_and_metadata_round_trip_through_a_system_file():
    x12 = DragPulse(duration_ns=40.0, sigma_ns=10.0, amplitude=0.2)
    t = VirtualZ(phase_rad=0.8)
    dev = _device(
        calibrations={X: _X, (X, (1, 2)): x12, T: t, READOUT: _READOUT},
        metadata={"fridge": "B"},
        readout=DispersiveReadout(frequency_hz=7e9, dispersive_shift_hz=1e6, linewidth_hz=2e6),
    )
    data = dev.as_dict()
    qudit = data["qudits"][0]
    assert qudit["calibrations"] == [
        {"gate": "x", "duration_ns": 40.0, "sigma_ns": 10.0, "amplitude": None, "beta_ns": 0.0,
         "phase_rad": 0.0},
        {"gate": "x", "transition": [1, 2], "duration_ns": 40.0, "sigma_ns": 10.0,
         "amplitude": 0.2, "beta_ns": 0.0, "phase_rad": 0.0},
        {"gate": "t", "phase_rad": 0.8},
        {"gate": "readout", "duration_ns": 300.0, "amplitude": None, "sigma_ns": 10.0,
         "integration_ns": 400.0},
    ]  # fmt: skip
    assert qudit["metadata"] == {"fridge": "B"}
    assert "calibrations" in data["couplings"][0]
    back = pulse.QuantumSystem.from_dict(json.loads(json.dumps(data)))
    assert back == dev and back.physical_qudits[0].metadata == {"fridge": "B"}
    assert back.physical_qudits[0].get_calibration(X, (1, 2)) == x12
    assert back.physical_qudits[0].get_calibration(T) == t


def test_a_system_file_names_a_calibration_of_the_wrong_kind(tmp_path):
    data = _device().as_dict()
    data["qudits"][0]["calibrations"] = [
        {"gate": "cz", "duration_ns": 60.0},
        {"gate": "x", "duration": 40.0, "sigma_ns": 10.0},
        {"duration_ns": 40.0},
    ]
    path = tmp_path / "qpu.json"
    path.write_text(json.dumps(data, indent=2))
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.load(path)
    found = [(p.path, p.message) for p in raised.value.problems]
    where = "qudits[0].calibrations"
    assert found[:3] == [
        (f"{where}[0].gate", "is not a gate of a qudit"),
        (f"{where}[1].duration", "is not a known key"),
        (f"{where}[1]", "DragPulse.__init__() missing 1 required keyword-only argument: "
         "'duration_ns'"),
    ]  # fmt: skip
    assert (f"{where}[2].gate", "is missing") in found


def test_a_gate_dropped_and_set_again_is_back_in_its_place():
    qs = pulse.quantum_system("transmon_surface17")
    q = qs.physical_qudits[4]
    x = q._calibrations["x"]
    again = q.replace(calibrations={X: None}).replace(calibrations={X: x})
    assert list(again._calibrations) == list(q._calibrations)
    # A variant's fingerprint (it holds no calibration of its own) is that of
    # the variant of the same qudits.
    same = qs.replace(qudits=dict(qs.physical_qudits))
    assert qs.replace(qudits={**qs.physical_qudits, 4: again}).fingerprint == same.fingerprint
