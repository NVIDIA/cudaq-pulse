# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A controller holds its backend: an installed backend's name, or the
backend object itself, bound to what it emits for (``Controller.backend``).

An object compares and hashes by its ``name`` and ``backend_id`` (by identity
without one), pickles with the controller, is written to a system file as
``{"name", "id"}`` (format ``cudaq-pulse.system/3``) and given back by
``QuantumSystem.load(path, backends=[...])``; an export names it. One without
an id is neither written nor pickled; a copy of its controller shares it."""

from __future__ import annotations

import copy
import json
import pickle

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import InvalidTypeError, QuantumSystemDefinitionError, UnsupportedError, backends

QS = pulse.quantum_system("transmon_surface17")
A, B = QS.qudit("X1"), QS.qudit("X2")


class Station:
    """A backend bound to a station: its results are ready *after* cycles
    past each readout's end."""

    name = "station"
    formats = ("cudaq-pulse.controller/1",)

    def __init__(self, ident, after=0):
        self.backend_id = ident
        self.after = after

    def control_system(self):
        raise NotImplementedError

    def emit(self, program):
        return program

    def run(self, artifact, *, shots_count=1):
        raise NotImplementedError

    def result_ready_cycles(self, program):
        events = {e["index"]: e for e in program["events"]}
        ready = {}
        for event in program["events"]:
            for condition in event.get("conditions") or ():
                for read in condition["readouts"]:
                    readout = events[read]
                    end = readout["start_cycles"] + readout["duration_cycles"]
                    ready[(read, event["line"])] = end + self.after
        return ready


def controller(backend):
    return pulse.Controller(
        drive_lines=[A.index, B.index],
        readout_lines=[A.index, B.index],
        feedback_latency_cycles=40,
        backend=backend,
    )


def system_of(backend):
    return QS.replace(control_system=pulse.ControlSystem(controllers=[controller(backend)]))


def test_a_backend_object_compares_by_its_name_and_id():
    one, same, other = Station("set-1"), Station("set-1"), Station("set-2")
    assert controller(one) == controller(same)
    assert hash(controller(one)) == hash(controller(same))
    assert controller(one) != controller(other)
    # Without an id, by identity.
    loose = Station(None)
    assert controller(loose) == controller(loose)
    assert controller(loose) != controller(Station(None))
    # A name is another backend than an object of that name.
    assert controller("station") != controller(one)
    assert controller("station") == controller("station")


def test_a_backend_object_pickles_with_its_controller():
    held = controller(Station("set-1", after=300))
    again = pickle.loads(pickle.dumps(held))
    assert again == held and hash(again) == hash(held)
    assert isinstance(again.backend, Station) and again.backend.after == 300


def test_anything_else_is_refused():
    with pytest.raises(InvalidTypeError, match="installed backend's name or a backend"):
        controller(3)


def test_a_system_file_names_it_and_load_gives_it_back(tmp_path):
    bound = Station("set-1")
    data = system_of(bound).as_dict()
    assert data["format"] == "cudaq-pulse.system/3"
    assert data["control_system"]["controllers"][0]["backend"] == {"name": "station", "id": "set-1"}
    path = tmp_path / "qpu.json"
    path.write_text(json.dumps(data))
    loaded = pulse.QuantumSystem.load(path, backends=[Station("set-2"), bound])
    assert loaded.control_system.controllers[0].backend is bound
    assert (
        pulse.QuantumSystem.from_dict(data, backends=[bound]).control_system
        == system_of(bound).control_system
    )
    # A name is written as the name.
    assert system_of("station").as_dict()["format"] == "cudaq-pulse.system/1"


def test_an_object_without_an_id_is_neither_written_nor_pickled():
    # Read back, it would be its name, or another object: another controller,
    # whose branches wait the controller's latency only.
    loose = controller(Station(None))
    with pytest.raises(UnsupportedError, match="'station', which has no backend_id"):
        loose.as_dict()
    with pytest.raises(UnsupportedError, match="'station', which has no backend_id"):
        system_of(Station(None)).as_dict()
    with pytest.raises(UnsupportedError, match="cannot be pickled"):
        pickle.dumps(loose)


def test_a_copy_holds_the_same_backend_object():
    for held in (controller(Station(None)), controller(Station("set-1")), controller("station")):
        for again in (copy.copy(held), copy.deepcopy(held)):
            assert again == held and again.backend is held.backend
    system = system_of(Station(None))
    assert copy.deepcopy(system.control_system) == system.control_system


def test_a_file_naming_a_backend_not_given_is_refused(tmp_path):
    path = tmp_path / "qpu.json"
    path.write_text(json.dumps(system_of(Station("set-1")).as_dict()))
    with pytest.raises(QuantumSystemDefinitionError) as refused:
        pulse.QuantumSystem.load(path, backends=[Station("set-2")])
    (problem,) = refused.value.problems
    assert problem.path == "control_system.controllers[0].backend"
    assert "backend 'station' of set-1 is not given" in problem.message
    with pytest.raises(QuantumSystemDefinitionError, match="is not given"):
        pulse.QuantumSystem.load(path)


@pulse.kernel
def reset(a, b):
    da, ra = get_drive_line(a), get_readout_line(a)
    m = readout(ra, square(duration=100, amplitude=0.1))
    sync(ra, da)
    if m:
        drive(da, square(duration=20, amplitude=0.2))


def test_the_object_is_asked_and_the_export_names_it():
    # Not registered anywhere: the controller's own object answers.
    held = Station("set-1", after=300)
    assert backends.of(controller(held)) is held
    assert backends.of(controller(None)) is None
    system = pulse.ControlSystem(controllers=[controller(held)])
    lowered = pulse.compile(reset, quantum_system=QS, control_system=system, schedule="asap")
    program = lowered.lower(A, B).export_to_controller()
    assert program["limits"]["backend"] == "station"
    events = {e["index"]: e for e in program["events"]}
    (branch,) = [e for e in program["events"] if e.get("conditions")]
    readout = events[branch["conditions"][0]["readouts"][0]]
    assert branch["start_cycles"] - readout["end_cycles"] == 300


def test_rust_backend_oracles_match_the_python_examples():
    from tests.parity.make_backend_examples_golden import GOLDEN, fixture

    def separate_samples(data):
        for backend in data.values():
            artifacts = [backend["demo"]]
            artifacts.extend(case["artifact"] for case in backend["cases"] if "artifact" in case)
            if "register_wait" in backend:
                artifacts.append(backend["register_wait"]["artifact"])
            for artifact in artifacts:
                for waveform in artifact.pop("samples", ()):
                    yield waveform["re"], waveform["im"]

    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(fixture()))
    for recorded, generated in zip(
        separate_samples(expected), separate_samples(actual), strict=True
    ):
        for reference, observed in zip(recorded, generated, strict=True):
            assert observed == pytest.approx(reference, rel=0.0, abs=1e-12)
    assert actual == expected
