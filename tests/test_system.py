# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Control systems: controllers, their wiring, links and system files."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import json
import math
import os
import pickle
import random
import re
import tomllib
import types
import warnings
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse._controller_checks import AFTER_TABLE, CHECKS, UNCHECKED, collect
from cudaq_pulse._errors import (
    InvalidTypeError,
    InvalidValueError,
    QuantumSystemDefinitionError,
    UnsupportedError,
    UpgradeNotice,
)
from cudaq_pulse._system import installed_descriptions
from cudaq_pulse.classical import Link
from cudaq_pulse.controller import ControllerLimitError, DriveLine, ReadoutLine
from cudaq_pulse.quantum_systems.base import (
    Coupling,
    DispersiveReadout,
    MicrowaveDrive,
    PhysicalQudit,
)
from cudaq_pulse.quantum_systems.models import OscillatorModel, SimulationModel

from tests._work import native_seconds_each

TRANSMON_SURFACE17 = "transmon_surface17"


@pulse.kernel
def drive_and_branch(q, r):
    d = get_drive_line(q)
    ro = get_readout_line(q)
    d1 = get_drive_line(r)
    drive(d, gaussian(16, 0.5, 4.0))
    sync(d, ro)
    m = readout(ro, square(100, 0.05))
    sync(ro, d1)
    if m:
        drive(d1, square(20, 0.3))


@pulse.classical(max_latency_ns=400, link="feedback")
def flip(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


@pulse.kernel
def corrected(q, r):
    ro = get_readout_line(q)
    d = get_drive_line(r)
    m = readout(ro, square(100, 0.05))
    fix = flip.submit([m]).result()
    sync(ro, d)
    if fix[0]:
        drive(d, square(20, 0.3))


def _qpu(*controllers, links=None, layout=(0, 1, 2, 3), **config):
    system = pulse.ControlSystem(controllers=list(controllers), links=links or {})
    return pulse.QuantumSystem.from_dict(
        {"name": TRANSMON_SURFACE17, "layout": list(layout), "control_system": system, **config}
    )


def _two_boxes(**second):
    return (
        pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], model="box.a"),
        pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3], model="box.b", **second),
    )


# ── Definitions ──────────────────────────────────────────────────────────────


def test_a_controller_checks_its_wiring_fields():
    with pytest.raises(TypeError, match="carrier index"):
        pulse.Controller(drive_lines=["q0"])
    with pytest.raises(ValueError, match="twice"):
        pulse.Controller(readout_lines=[1, 1])
    with pytest.raises(ValueError, match="did you mean 'readout'"):
        pulse.Controller(supports=["play", "raedout"])
    with pytest.raises(ValueError, match="negative"):
        pulse.Controller(clock_skew_cycles=-1)
    box = pulse.Controller(drive_lines=range(3), supports=["play", pulse.Capability.SYNC])
    assert box.drive_lines == (DriveLine(0), DriveLine(1), DriveLine(2))
    assert box.supports == (pulse.Capability.PLAY, pulse.Capability.SYNC)
    assert box.supports_capability(pulse.Capability.SYNC)
    assert not box.supports_capability(pulse.Capability.BRANCH)
    assert pulse.Controller().supports_capability(pulse.Capability.BRANCH)
    assert hash(box) == hash(pulse.Controller(drive_lines=[0, 1, 2], supports=["play", "sync"]))
    assert isinstance(box, Controller)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"instruction_cycles": 0}, r"instruction_cycles must be at least 1, got 0$"),
        ({"instruction_cycles": -1}, r"instruction_cycles cannot be negative, got -1$"),
        ({"min_idle_cycles": -1}, r"min_idle_cycles cannot be negative, got -1$"),
        ({"detector_recovery_cycles": -1}, r"detector_recovery_cycles cannot be negative, got -1$"),
    ],
    ids=[
        "instruction_cycles",
        "negative_instruction_cycles",
        "min_idle_cycles",
        "detector_recovery_cycles",
    ],
)
def test_a_controller_cycle_count_error_names_the_value(kwargs, message):
    with pytest.raises(InvalidValueError, match=message):
        pulse.Controller(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        (
            {"alignment_tolerance_cycles": -1},
            InvalidValueError,
            "Controller.alignment_tolerance_cycles must be a finite number >= 0, got -1",
        ),
        (
            {"alignment_tolerance_cycles": "2"},
            pulse.InvalidTypeError,
            "Controller.alignment_tolerance_cycles must be a finite number >= 0, got '2'",
        ),
        (
            {"alignment_tolerance_cycles": math.nan},
            InvalidValueError,
            "Controller.alignment_tolerance_cycles must be a finite number >= 0, got nan",
        ),
        (
            {"max_fine_delay_ns": -1.0},
            InvalidValueError,
            "Controller.max_fine_delay_ns must be a finite number >= 0, got -1.0",
        ),
    ],
    ids=["negative", "string", "nan", "negative-delay"],
)
def test_a_controller_delay_or_tolerance_error_names_the_value(kwargs, error, message):
    with pytest.raises(error, match=f"^{re.escape(message)}$"):
        pulse.Controller(drive_lines=[0], readout_lines=[0], **kwargs)


@pytest.mark.parametrize(
    ("value", "error"),
    [
        ("2", pulse.InvalidTypeError),
        ([2], pulse.InvalidTypeError),
        (True, pulse.InvalidTypeError),
        (math.inf, InvalidValueError),
        (math.nan, InvalidValueError),
        (np.float64("nan"), InvalidValueError),
        (0, InvalidValueError),
        (-1, InvalidValueError),
    ],
    ids=["string", "list", "bool", "inf", "nan", "np-nan", "zero", "negative"],
)
def test_a_controller_clock_error_names_the_value(value, error):
    message = f"Controller.clock_ghz must be a positive number or None, got {value!r}"
    with pytest.raises(error, match=f"^{re.escape(message)}$"):
        pulse.Controller(clock_ghz=value)


@pytest.mark.parametrize(
    "value", [None, 1.0, np.float64(2.0), np.int64(2)], ids=["none", "float", "np-float", "np-int"]
)
def test_a_controller_keeps_a_positive_finite_clock(value):
    assert pulse.Controller(clock_ghz=value).clock_ghz == value


@pytest.mark.parametrize(
    ("value", "error"),
    [
        ("1", InvalidTypeError),
        ([1], InvalidTypeError),
        (True, InvalidTypeError),
        (math.inf, InvalidValueError),
        (math.nan, InvalidValueError),
        (0, InvalidValueError),
        (-1.0, InvalidValueError),
    ],
    ids=["string", "list", "bool", "inf", "nan", "zero", "negative"],
)
def test_a_control_systems_reference_clock_error_names_the_value(value, error):
    message = f"ControlSystem.reference_clock_ghz must be a positive number or None, got {value!r}"
    with pytest.raises(error, match=f"^{re.escape(message)}$"):
        pulse.ControlSystem(reference_clock_ghz=value)


@pytest.mark.parametrize("value", [None, 1.0], ids=["none", "float"])
def test_a_control_system_keeps_a_positive_finite_reference_clock(value):
    assert pulse.ControlSystem(reference_clock_ghz=value).reference_clock_ghz == value


_CYCLE_COUNTS = ["instruction_cycles", "min_idle_cycles", "detector_recovery_cycles"]


@pytest.mark.each_value
@pytest.mark.parametrize("name", _CYCLE_COUNTS)
@pytest.mark.parametrize(
    ("wrong", "error"),
    [
        # `nan < 1` and `nan < 0` are false, so a comparison alone lets a NaN in.
        (math.nan, InvalidValueError),
        (math.inf, InvalidValueError),
        (2.5, InvalidValueError),
        (True, pulse.InvalidTypeError),
        ("6", pulse.InvalidTypeError),
    ],
    ids=["nan", "inf", "fraction", "bool", "string"],
)
def test_a_controllers_cycle_count_is_a_whole_number_of_cycles(name, wrong, error):
    with pytest.raises(error, match=f"Controller.{name} is a whole number of cycles, got"):
        pulse.Controller(**{name: wrong})


@pytest.mark.parametrize("name", _CYCLE_COUNTS)
def test_a_controllers_cycle_count_is_in_its_own_cycles(name):
    # As for feedback_latency_cycles: a whole float is that many cycles, and
    # a time is not a number of cycles.
    cycles = getattr(pulse.Controller(**{name: 6.0}), name)
    assert cycles == 6 and type(cycles) is int
    with pytest.raises(
        pulse.InvalidTypeError, match=f"Controller.{name} is a whole number of the controller's own"
    ):
        pulse.Controller(**{name: 6 * pulse.ns})


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("max_pulses", "must be a positive int or None, got nan"),
        ("min_idle_cycles", "is a whole number of cycles, got nan"),
    ],
)
def test_a_nan_limit_in_a_system_file_or_a_description_is_refused(name, message, tmp_path):
    # Python's json reads NaN, and so does TOML.
    text = json.dumps(
        {"name": TRANSMON_SURFACE17, "control_system": {"controllers": [{name: math.nan}]}}
    )
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(json.loads(text))
    found = [(p.path, p.message) for p in raised.value.problems]
    assert found == [(f"control_system.controllers[0].{name}", message)]
    path = tmp_path / "box.toml"
    path.write_text(f'model = "lab.box"\nversion = "2"\n{name} = nan\n')
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.controller(path)
    found = [(p.path, p.message, p.line) for p in raised.value.problems]
    assert found == [(name, message, 3)]


def test_a_control_system_reports_every_wiring_problem_at_once():
    a = pulse.Controller(drive_lines=[0, 1], peer_latency_cycles={0: 4})
    b = pulse.Controller(drive_lines=[1, 2])
    stranger = pulse.Controller()
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.ControlSystem(
            controllers=[a, b], links={"feedback": pulse.Link(controllers=[stranger])}
        )
    paths = [p.path for p in raised.value.problems]
    assert paths == [
        "controllers[1].drive_lines[0]",
        "controllers[0].peer_latency_cycles",
        "links.feedback.controllers[0]",
    ]
    assert "also on controllers[0]" in str(raised.value)
    with pytest.raises(TypeError, match="is not a pulse.Controller"):
        pulse.ControlSystem(controllers=[pulse.Processor()])
    with pytest.raises(ValueError, match="keyed by name"):
        pulse.ControlSystem(controllers=[a], links={0: pulse.Link()})


@pytest.mark.parametrize("count", [2, 10])
def test_a_controller_listed_again_names_every_earlier_copy(count):
    # Few controllers are checked pair by pair, many by id: the same errors.
    boxes = [pulse.Controller(model=f"box{i}") for i in range(count)]
    a, b = boxes[0], boxes[1]
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.ControlSystem(controllers=[*boxes, a, b, a])
    assert [str(p) for p in raised.value.problems] == [
        f"controllers[{i}]: is the same Controller as controllers[{j}]; "
        "give each controller of the system its own Controller"
        for i, j in ((count, 0), (count + 1, 1), (count + 2, 0), (count + 2, count))
    ]
    # A link may list an equal Controller; it stands for the first equal one.
    twin = dataclasses.replace(b)
    system = pulse.ControlSystem(controllers=boxes, links={"f": pulse.Link(controllers=[twin, a])})
    assert system.as_dict()["links"]["f"]["controllers"] == [1, 0]
    with pytest.raises(QuantumSystemDefinitionError, match="not a controller of the system"):
        pulse.ControlSystem(controllers=boxes, links={"f": pulse.Link(controllers=[Controller()])})


def test_wiring_names_carriers_of_the_quantum_system():
    box = pulse.Controller(drive_lines=[0, 40], readout_lines=[41], detectors={42: 0})
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        _qpu(box)
    assert [p.path for p in raised.value.problems] == [
        "control_system.controllers[0].drive_lines[1]",
        "control_system.controllers[0].readout_lines[0]",
        "control_system.controllers[0].detectors",
    ]
    assert "it has qudits 0..16" in str(raised.value)
    assert isinstance(raised.value, ValueError)


def test_the_device_holds_its_control_system():
    box = pulse.Controller(drive_lines=range(4), readout_lines=range(4))
    qpu = _qpu(box)
    assert qpu.control_system.controllers == (box,)
    other = _qpu(pulse.Controller(drive_lines=range(4), readout_lines=range(3)))
    assert qpu.fingerprint == other.fingerprint and qpu != other
    legacy = pulse.quantum_system(TRANSMON_SURFACE17, layout=[0, 1, 2, 3])
    assert legacy.control_system is None and legacy.fingerprint == qpu.fingerprint


# ── rcp and the controllers' feedback latency ────────────────────────────────


def _schedule(machine):
    lowered = pulse.compile(drive_and_branch, schedule="rcp", control_system=machine).lower(
        *pulse.quantum_system("transmon_surface17").qudits[:2]
    )
    events = [(e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule]
    return events, lowered.mlir()


def test_rcp_waits_the_feedback_latency_of_the_controllers():
    system = pulse.ControlSystem(controllers=[pulse.Controller(feedback_latency_cycles=50)])
    assert system._machine.readout_latency_cycles == 50
    assert _schedule(ControlSystem()) != _schedule(system)
    # Of several, the slowest that plays readouts, and on another controller
    # the start uncertainty of both too: one cycle each without a reference.
    a, b = _two_boxes(feedback_latency_cycles=50)
    slow = pulse.Controller(drive_lines=[5], feedback_latency_cycles=900)
    assert pulse.ControlSystem(controllers=[a, b, slow])._machine.readout_latency_cycles == 52
    shared = pulse.ControlSystem(controllers=[a, b, slow], reference_clock_ghz=0.5)
    assert shared._machine.readout_latency_cycles == 50


def _slowest_outcome(system, clocks):
    # Every reader and every other user, one pair at a time.
    controllers = system.controllers
    everyone = range(len(controllers))
    readers = [i for i in everyone if controllers[i].readout_lines] or everyone
    users = [i for i in everyone if controllers[i].drive_lines or controllers[i].readout_lines]
    uncertainty = system._start_uncertainty(clocks)
    longest = Fraction(0)
    for reader in readers:
        ratio = Fraction(1) if clocks is None else clocks.controllers[reader].ratio
        source = controllers[reader]
        longest = max(longest, source.feedback_latency_cycles / ratio)
        for user in users or everyone:
            if user != reader:
                peers = source.peer_latency_cycles
                peer = peers.get(user, 0) if isinstance(peers, Mapping) else peers
                slack = uncertainty[reader] + uncertainty[user]
                longest = max(longest, (source.feedback_latency_cycles + peer) / ratio + slack)
    return math.ceil(longest)


@pytest.mark.parametrize("peers", ["one", "some", "mixed"])
def test_the_readout_latency_of_many_controllers_is_their_slowest_pair(peers):
    # Start uncertainties with ties at the top, on readers and on other users.
    count = 24
    skew = [9 if i in (3, 17) else 7 if i == 20 else i % 4 for i in range(count)]
    given = {
        "one": lambda i: 5 + i % 3,
        "some": lambda i: {j: (i + j) % 7 for j in (0, 3, 17, 20) if j != i},
        "mixed": lambda i: {j: 4 for j in (3, 20) if j != i} if i % 2 else 2,
    }[peers]
    controllers = [
        pulse.Controller(
            drive_lines=[i] if i % 5 else [],
            readout_lines=[i] if i % 3 == 0 else [],
            clock_skew_cycles=skew[i],
            peer_latency_cycles=given(i),
            feedback_latency_cycles=10 + (i * 17) % 23,
            clock_ghz=(1.0, 2.0, None)[i % 3],
        )
        for i in range(count)
    ]
    for reference in (None, 0.5):
        system = pulse.ControlSystem(controllers=controllers, reference_clock_ghz=reference)
        assert system._machine.readout_latency_cycles == _slowest_outcome(system, None)
        plan = system._clock_plan(2.0)
        assert plan.readout_latency_cycles == _slowest_outcome(system, plan)


@pytest.mark.parametrize("count", [5, 12])
def test_a_copied_or_unpickled_system_finds_its_own_controllers(count):
    boxes = [pulse.Controller(drive_lines=[i], model=f"box{i}") for i in range(count)]
    system = pulse.ControlSystem(
        controllers=boxes, links={"f": pulse.Link(controllers=[boxes[-1], boxes[1]])}
    )
    everyone = list(range(count))
    assert [system._index(c) for c in boxes] == everyone
    for other in (
        pickle.loads(pickle.dumps(system)),
        copy.deepcopy(system),
        copy.copy(system),
        dataclasses.replace(system),
    ):
        # Many controllers are found by id: each system by its own, never the original's.
        found = vars(other).get("_index")
        assert (found is None) == (count <= 8)
        if found is not None:
            assert found.__self__ is not vars(system)["_index"].__self__
            assert found.__self__._controllers is other.controllers
        assert [other._index(c) for c in other.controllers] == everyone
        assert other.as_dict() == system.as_dict()
    swapped = dataclasses.replace(system, controllers=boxes[::-1])
    assert [swapped._index(c) for c in boxes] == everyone[::-1]
    assert swapped.as_dict()["links"]["f"]["controllers"] == [0, count - 2]
    assert system._index(dataclasses.replace(boxes[2])) == 2
    with pytest.raises(ValueError):
        system._index(pulse.Controller(model="elsewhere"))


# ── Compiling for a control system ───────────────────────────────────────────


def test_compile_uses_the_device_control_system():
    box = pulse.Controller(drive_lines=range(4), readout_lines=range(4), max_pulses=1)
    qpu = _qpu(box)
    with pytest.raises(ControllerLimitError, match="at most 1"):
        pulse.compile(drive_and_branch, quantum_system=qpu)(qpu.qudits[0], qpu.qudits[1])
    # As with the same limits given as one controller.
    with pytest.raises(ControllerLimitError, match="at most 1"):
        pulse.compile(drive_and_branch, control_system=Controller(max_pulses=1)).lower(
            qpu.qudits[0], qpu.qudits[1]
        )
    with pytest.raises(TypeError, match="takes a pulse.ControlSystem or a pulse.Controller"):
        pulse.compile(drive_and_branch, control_system=qpu)  # type: ignore[arg-type]


def test_one_controller_given_to_compile_says_what_it_lacks():
    qpu = pulse.quantum_system("transmon_surface17")
    q, r = qpu.qudits[:2]
    wired = pulse.Controller(drive_lines=[0, 1], readout_lines=[1])
    with pytest.raises(ControllerLimitError) as raised:
        pulse.compile(drive_and_branch, control_system=wired).lower(q, r)
    assert (
        "line 1 (the readout line of qudit 0) is not on the one Controller compile() was given;"
        " add 0 to its readout_lines, or give compile() a pulse.ControlSystem that describes the"
        " whole control system" in str(raised.value)
    )
    no_branch = [c for c in pulse.Capability if c is not pulse.Capability.BRANCH]
    with pytest.raises(ControllerLimitError, match="needs 'branch', which the one Controller"):
        pulse.compile(drive_and_branch, control_system=Controller(supports=no_branch)).lower(q, r)

    @pulse.classical(max_latency_ns=100, link="decoder")
    def decide(bits: pulse.Bits) -> pulse.Bits:
        return [bits[0]]

    @pulse.kernel
    def decoded(q):
        m = readout(get_readout_line(q), square(100, 0.05))
        decide.submit([m]).result()

    with pytest.raises(pulse.CompilationError, match="no link named 'decoder': compile\\(\\) was"):
        pulse.compile(decoded, control_system=Controller()).lower(q)
    computing = Controller(processors=[pulse.Processor(links=["decoder"])])
    with pytest.raises(
        QuantumSystemDefinitionError, match="the one Controller compile\\(\\) was given"
    ):
        pulse.compile(decoded, control_system=computing)
    # Described as a system, the same program compiles.
    system = pulse.ControlSystem(controllers=[computing], links={"decoder": pulse.Link()})
    pulse.compile(decoded, control_system=system).lower(q)


def test_a_line_on_no_controller_does_not_compile():
    qpu = _qpu(*_two_boxes(), layout=range(6))
    with pytest.raises(
        ControllerLimitError, match="the drive line of qudit 4\\) is on no controller"
    ):
        pulse.compile(drive_and_branch, quantum_system=qpu).lower(qpu.qudits[0], qpu.qudits[4])
    pulse.compile(drive_and_branch, schedule="rcp", quantum_system=qpu).lower(
        qpu.qudits[0], qpu.qudits[3]
    )


def test_each_controller_is_held_to_its_own_limits():
    a, b = _two_boxes(max_pulses=0 + 1)
    qpu = _qpu(a, b)
    compiled = pulse.compile(drive_and_branch, schedule="rcp", quantum_system=qpu)
    # Two events on box.a, one on box.b.
    compiled.lower(qpu.qudits[0], qpu.qudits[2])
    a, b = _two_boxes()
    a = pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], model="box.a", max_pulses=1)
    qpu = _qpu(a, b)
    with pytest.raises(ControllerLimitError, match=r"controllers\[0\] \(box.a\): 2 drives"):
        pulse.compile(drive_and_branch, quantum_system=qpu).lower(qpu.qudits[0], qpu.qudits[2])


def test_one_controller_on_its_own_clock_is_timed_alike_in_a_system_of_several():
    box = pulse.Controller(drive_lines=range(4), readout_lines=range(4), clock_ghz=1.0)
    # Without a declared program clock, the controller's is the program's.
    assert _qpu(box).clock_ghz == 1.0
    qpu = _qpu(box, clock_ghz=2.0)
    by_system = pulse.compile(drive_and_branch, quantum_system=qpu).lower(
        qpu.qudits[0], qpu.qudits[1]
    )
    machine = ControlSystem(controllers=[Controller(clock_ghz=1.0)])
    by_model = pulse.compile(drive_and_branch, control_system=machine).lower(
        qpu.qudits[0], qpu.qudits[1]
    )
    system, model = by_system.export_to_controller(), by_model.export_to_controller()
    assert system["clock_ghz"] == 1.0 and system["program_clock_ghz"] == qpu.clock_ghz
    assert system["events"] == model["events"]

    @pulse.kernel
    def odd(q):
        d = get_drive_line(q)
        drive(d, square(15, 0.1))

    with pytest.raises(ControllerLimitError, match="line d0 moves in timesteps of 2 cycles"):
        pulse.compile(odd, quantum_system=qpu).lower(qpu.qudits[0])


def _outputs(lowered):
    return (
        lowered.mlir(),
        json.dumps(lowered.export_to_controller(), sort_keys=True),
        json.dumps(lowered.export_to_emulator(), sort_keys=True),
    )


def _delayed_box(delays, **fields):
    """A controller of qudits 0 to 3, its lines delayed as *delays* gives,
    by (role, qudit)."""
    return pulse.Controller(
        drive_lines=[DriveLine(q, delay_ns=delays.get(("drive", q), 0.0)) for q in range(4)],
        readout_lines=[ReadoutLine(q, delay_ns=delays.get(("readout", q), 0.0)) for q in range(4)],
        **fields,
    )


def test_line_delays_and_a_reference_clock_are_the_control_systems():
    delays = {("drive", 0): 2.3, ("readout", 0): 1.0}
    box = _delayed_box(delays, clock_ghz=1.0, max_fine_delay_ns=1.0)
    assert box.drive_lines[0] == DriveLine(0, delay_ns=2.3)
    system = pulse.ControlSystem(controllers=[box], reference_clock_ghz=0.5)
    assert system._machine._line_delays == delays and system._machine.reference_clock_ghz == 0.5
    timed = pulse.quantum_system(TRANSMON_SURFACE17, layout=[0, 1, 2, 3], control_system=system)
    by_system = pulse.compile(drive_and_branch, quantum_system=timed).lower(
        timed.qudits[0], timed.qudits[1]
    )
    by_model = pulse.compile(drive_and_branch, control_system=system).lower(
        timed.qudits[0], timed.qudits[1]
    )
    assert _outputs(by_system) == _outputs(by_model)
    assert by_system.export_to_controller()["reference_clock_ghz"] == 0.5
    lines = {
        (line["role"], line["qudit"]): line for line in by_system.export_to_controller()["lines"]
    }
    assert lines[("drive", 0)]["fine_delay_ns"] == pytest.approx(0.3)


def test_new_line_delays_of_a_control_system_schedule_again_to_the_same_bytes():
    kernel = pulse.kernel(drive_and_branch.__pulse_kernel_fn__)
    for k, delays in enumerate(({("drive", 0): 1.0}, {("drive", 1): 4.0, ("readout", 0): 1.5})):
        system = pulse.ControlSystem(controllers=[_delayed_box(delays)])
        qpu = pulse.quantum_system(TRANSMON_SURFACE17, layout=[0, 1], control_system=system)
        again = pulse.compile(kernel, quantum_system=qpu).lower(qpu.qudits[0], qpu.qudits[1])
        assert (again.metrics.trace_ms == 0.0) == (k > 0)
        fresh = pulse.kernel(drive_and_branch.__pulse_kernel_fn__)
        full = pulse.compile(fresh, quantum_system=qpu).lower(qpu.qudits[0], qpu.qudits[1])
        assert _outputs(again) == _outputs(full)


def test_a_control_systems_line_delays_and_reference_clock_are_checked():
    with pytest.raises(ValueError, match=r"DriveLine\(0\).delay_ns is -1.0 ns"):
        pulse.Controller(drive_lines=[DriveLine(0, delay_ns=-1.0)])
    with pytest.raises(
        ValueError, match="ControlSystem.reference_clock_ghz must be a positive number"
    ):
        pulse.ControlSystem(reference_clock_ghz=0.0)
    with pytest.raises(TypeError, match="line_delays_ns"):
        pulse.ControlSystem(line_delays_ns={("drive", 0): 1.0})  # type: ignore[call-arg]
    box = pulse.Controller(readout_lines=[ReadoutLine(40, delay_ns=1.0)])
    system = pulse.ControlSystem(controllers=[box])
    with pytest.raises(QuantumSystemDefinitionError, match="qudit 40 is not in the quantum system"):
        pulse.quantum_system(TRANSMON_SURFACE17, control_system=system)


@pytest.mark.parametrize(
    ("name", "value", "error_type", "requirement"),
    [
        ("max_concurrent_drives", True, InvalidTypeError, "positive int"),
        ("max_concurrent_drives", 1.5, InvalidTypeError, "positive int"),
        ("max_concurrent_drives", "2", InvalidTypeError, "positive int"),
        ("max_concurrent_drives", 0, InvalidValueError, "positive int"),
        ("max_concurrent_drives", -2, InvalidValueError, "positive int"),
        ("max_concurrent_readouts", True, InvalidTypeError, "positive int"),
        ("max_concurrent_readouts", 1.5, InvalidTypeError, "positive int"),
        ("max_concurrent_readouts", "2", InvalidTypeError, "positive int"),
        ("max_concurrent_readouts", 0, InvalidValueError, "positive int"),
        ("max_concurrent_readouts", -3, InvalidValueError, "positive int"),
        ("line_switch_penalty_cycles", True, InvalidTypeError, "non-negative int"),
        ("line_switch_penalty_cycles", 1.5, InvalidTypeError, "non-negative int"),
        ("line_switch_penalty_cycles", "2", InvalidTypeError, "non-negative int"),
        ("line_switch_penalty_cycles", -4, InvalidValueError, "non-negative int"),
    ],
)
def test_control_system_limits_are_checked_when_constructed(name, value, error_type, requirement):
    with pytest.raises(error_type) as error:
        pulse.ControlSystem(**{name: value})
    assert str(error.value) == f"ControlSystem.{name} must be a {requirement}, got {value!r}"


def test_control_system_accepts_numpy_integer_limits():
    system = pulse.ControlSystem(
        max_concurrent_drives=np.int64(3),
        max_concurrent_readouts=np.int32(2),
        line_switch_penalty_cycles=np.int64(0),
    )
    assert system.max_concurrent_drives == 3 and type(system.max_concurrent_drives) is int
    assert system.max_concurrent_readouts == 2 and type(system.max_concurrent_readouts) is int
    assert system.line_switch_penalty_cycles == 0 and type(system.line_switch_penalty_cycles) is int


@pytest.mark.parametrize(
    ("name", "value", "requirement"),
    [
        ("max_concurrent_drives", 0, "must be positive"),
        ("max_concurrent_drives", -2, "must be positive"),
        ("max_concurrent_readouts", 0, "must be positive"),
        ("max_concurrent_readouts", -3, "must be positive"),
        ("line_switch_penalty_cycles", -4, "cannot be negative"),
    ],
)
def test_compile_retains_control_system_limit_guards(name, value, requirement):
    machine = dataclasses.replace(pulse.ControlSystem()._machine, **{name: value})
    stand_in = types.SimpleNamespace(_machine=machine)
    with pytest.raises(ValueError) as error:
        pulse.compile(drive_and_branch, control_system=stand_in)
    assert str(error.value) == f"ControlSystem.{name} {requirement}, got {value!r}"


def test_readout_latency_error_includes_the_value():
    # Controllers reject negative latency already; exercise the compiler's guard.
    machine = dataclasses.replace(pulse.ControlSystem()._machine, readout_latency_cycles=-7)
    stand_in = types.SimpleNamespace(_machine=machine)
    with pytest.raises(ValueError, match=r"^the readout latency cannot be negative, got -7$"):
        pulse.compile(drive_and_branch, control_system=stand_in)


def test_a_control_system_takes_its_times_as_times():
    ns, us = pulse.ns, pulse.us
    lines = {"drive_lines": range(4), "readout_lines": range(4)}
    box = pulse.Controller(max_fine_delay_ns=1 * ns, **lines)
    assert box == pulse.Controller(max_fine_delay_ns=1.0, **lines)
    timed = pulse.Controller(
        max_fine_delay_ns=1 * ns,
        drive_lines=[DriveLine(0, delay_ns=2.5 * ns), 1, 2, 3],
        readout_lines=[ReadoutLine(0, delay_ns=0.001 * us), 1, 2, 3],
    )
    numbered = pulse.Controller(
        max_fine_delay_ns=1.0,
        drive_lines=[DriveLine(0, delay_ns=2.5), 1, 2, 3],
        readout_lines=[ReadoutLine(0, delay_ns=1.0), 1, 2, 3],
    )
    by_time = pulse.ControlSystem(
        controllers=[timed],
        links={"decoder": Link(fixed_ns=0.1 * us, feedback_ns=20 * ns, per_controller=True)},
    )
    by_number = pulse.ControlSystem(
        controllers=[numbered],
        links={"decoder": Link(fixed_ns=100, feedback_ns=20, per_controller=True)},
    )
    assert by_time == by_number
    assert [ns.__class__ for ns in by_time._line_delays.values()] == [float, float]
    qpus = [
        pulse.quantum_system(TRANSMON_SURFACE17, layout=[0, 1], control_system=system)
        for system in (by_time, by_number)
    ]
    assert qpus[0].as_dict() == qpus[1].as_dict()
    with pytest.raises(ValueError, match=r"ReadoutLine\(0\).delay_ns is -1.0 ns"):
        ReadoutLine(0, delay_ns=-1 * ns)


@pytest.mark.parametrize(
    ("name", "value"),
    [("clock_skew_cycles", 4 * pulse.ns), ("peer_latency_cycles", {1: 4 * pulse.ns})],
)
def test_a_controllers_cycles_are_its_own_not_a_time(name, value):
    with pytest.raises(
        pulse.InvalidTypeError, match=f"Controller.{name} is a whole number of the controller's own"
    ):
        pulse.Controller(**{name: value})


def test_a_controllers_feedback_latency_is_a_whole_number_of_cycles():
    # A whole float is that many cycles, as before; a fraction of a cycle and
    # a bool are not cycles, as for the other *_cycles fields.
    assert pulse.Controller(feedback_latency_cycles=6.0).feedback_latency_cycles == 6
    assert type(pulse.Controller(feedback_latency_cycles=6.0).feedback_latency_cycles) is int
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"Controller.feedback_latency_cycles is a whole number of cycles, got 2.5",
    ):
        pulse.Controller(feedback_latency_cycles=2.5)
    with pytest.raises(
        pulse.InvalidTypeError,
        match=r"Controller.feedback_latency_cycles is a whole number of cycles, got True",
    ):
        pulse.Controller(feedback_latency_cycles=True)
    with pytest.raises(pulse.InvalidValueError, match="cannot be negative"):
        pulse.Controller(feedback_latency_cycles=-1)
    # On several controllers, 6.0 compiles to the program 6 does.
    lowered = []
    for feedback in (6, 6.0):
        qpu = _qpu(*_two_boxes(feedback_latency_cycles=feedback))
        compiled = pulse.compile(drive_and_branch, schedule="rcp", quantum_system=qpu)
        lowered.append(compiled.lower(qpu.qudits[0], qpu.qudits[2]))
    assert "feedback_latency_cycles = 6," in lowered[1].mlir()
    assert lowered[1].mlir() == lowered[0].mlir()
    assert lowered[1].schedule == lowered[0].schedule


def test_several_controllers_on_their_own_clocks_schedule_on_their_grids():
    qpu = _qpu(*_two_boxes(clock_ghz=1.0), clock_ghz=2.0)
    lowered = pulse.compile(drive_and_branch, schedule="rcp", quantum_system=qpu).lower(
        qpu.qudits[0], qpu.qudits[2]
    )
    starts = [e.start for e in lowered.schedule]
    assert starts and all(start % 2 == 0 for start in starts)


def test_a_program_needing_a_capability_a_controller_lacks_does_not_compile():
    a, b = _two_boxes(supports=["play"])
    qpu = _qpu(a, b)
    compiled = pulse.compile(drive_and_branch, quantum_system=qpu)
    with pytest.raises(ControllerLimitError) as raised:
        compiled.lower(qpu.qudits[0], qpu.qudits[2])
    text = str(raised.value)
    # The branch plays on box.b, which forwards nothing but must branch and
    # sync; box.a forwards the outcome.
    assert "controllers[1] (box.b): the drive on line 2 (qudit 2)" in text
    assert "needs 'branch'" in text and "needs 'sync'" in text
    full = pulse.Controller(
        drive_lines=[0, 1],
        readout_lines=[0, 1],
        supports=[c for c in pulse.Capability if c != "forward_outcome"],
    )
    qpu = _qpu(full, b)
    with pytest.raises(
        ControllerLimitError, match=r"controllers\[0\]: the readout .* needs 'forward_outcome'"
    ):
        pulse.compile(drive_and_branch, quantum_system=qpu).lower(qpu.qudits[0], qpu.qudits[2])
    # Both on one controller: nothing to forward.
    pulse.compile(drive_and_branch, quantum_system=qpu).lower(qpu.qudits[0], qpu.qudits[1])


@pulse.classical(max_latency_ns=400, link="feedback")
def settle(x: float) -> float:
    return x


@pulse.kernel
def plays(q):
    d = get_drive_line(q)
    drive(d, square(20, 0.1))


@pulse.kernel
def acquires(q):
    r = get_readout_line(q)
    readout(r, square(100, 0.05))


@pulse.kernel
def waits_for_an_answer(q):
    d = get_drive_line(q)
    wait(d, settle.submit(8.0).result(), bounds=(0, 800))
    drive(d, square(20, 0.1))


@pulse.kernel
def syncs(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(20, 0.1))
    sync(d, r)
    readout(r, square(100, 0.05))


@pulse.kernel
def turns_by_an_outcome(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    phase = 0.1
    if m:
        phase = 0.5
    shift_phase(d.tone, phase)
    drive(d, square(20, 0.1))


@pulse.kernel
def retunes_by_an_outcome(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    step = 1.0e6
    if m:
        step = 2.0e6
    shift_frequency(d.tone, step)
    drive(d, square(20, 0.1))


@pulse.kernel
def turns_by_a_parameter(q, phase: float):
    d = get_drive_line(q)
    shift_phase(d.tone, phase)
    drive(d, square(20, 0.1))


@pulse.kernel(unroll_threshold=0)
def loops(q):
    d = get_drive_line(q)
    for _ in range(4):
        drive(d, square(20, 0.1))


# For each capability, a program that needs it and the qudits it runs on:
# two on one controller, or (0, 2) across two.
_NEEDING = {
    pulse.Capability.PLAY: (plays, (0,)),
    pulse.Capability.READOUT: (acquires, (0,)),
    pulse.Capability.WAIT: (waits_for_an_answer, (0,)),
    pulse.Capability.SYNC: (syncs, (0,)),
    pulse.Capability.CALL: (corrected, (0, 1)),
    pulse.Capability.ANSWER: (corrected, (0, 1)),
    pulse.Capability.BRANCH: (drive_and_branch, (0, 1)),
    pulse.Capability.RUNTIME_FREQUENCY: (retunes_by_an_outcome, (0,)),
    pulse.Capability.RUNTIME_PHASE: (turns_by_an_outcome, (0,)),
    pulse.Capability.FORWARD_OUTCOME: (drive_and_branch, (0, 2)),
    pulse.Capability.LOOP: (loops, (0,)),
}


def test_every_capability_has_a_program_that_needs_it():
    assert set(_NEEDING) == set(pulse.Capability)


@pytest.mark.parametrize("capability", list(pulse.Capability))
def test_a_controller_lacking_only_one_capability_rejects_what_needs_it(capability):
    kernel, placed = _NEEDING[capability]
    others = [c for c in pulse.Capability if c != capability]
    a = pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=others)
    b = pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3])
    qpu = _qpu(a, b, links={"feedback": pulse.Link(controllers=[a])})
    qudits = [qpu.qudits[i] for i in placed]
    full = pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])
    complete = _qpu(full, b, links={"feedback": pulse.Link(controllers=[full])})
    pulse.compile(kernel, schedule="rcp", quantum_system=complete).lower(
        *[complete.qudits[i] for i in placed]
    )
    if capability == pulse.Capability.LOOP:
        # Without it, the controller plays the loop unrolled.
        assert pulse.compile(kernel, quantum_system=qpu).lower(*qudits).export_to_controller()
        return
    with pytest.raises(ControllerLimitError, match=f"controllers\\[0\\]: .* needs '{capability}'"):
        pulse.compile(kernel, quantum_system=qpu).lower(*qudits)


@pulse.kernel
def turns_in_an_arm(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    if m:
        shift_phase(d.tone, 0.5)
    drive(d, square(20, 0.1))


@pulse.kernel
def retunes_in_an_arm(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    if m:
        shift_frequency(d.tone, 1.0e6)
    drive(d, square(20, 0.1))


@pulse.kernel
def retunes_in_an_arm_then_sets_the_frequency(q, f: float):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    if m:
        shift_frequency(d.tone, 1.0e6)
    set_frequency(d.tone, f)
    drive(d, square(20, 0.1))


@pulse.kernel
def retunes_in_an_arm_then_sets_both(q, f: float):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    if m:
        shift_frequency(d.tone, 1.0e6)
    set_frequency(d.tone, f)
    set_phase(d.tone, 0.25)
    drive(d, square(20, 0.1))


@pulse.kernel
def turns_and_retunes_in_an_arm(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    if m:
        shift_phase(d.tone, 0.5)
        shift_frequency(d.tone, 1.0e6)
    drive(d, square(20, 0.1))


@pulse.kernel
def turns_in_nested_arms(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    sync(r, d)
    drive(d, square(20, 0.1))
    sync(d, r)
    n = readout(r, square(100, 0.05))
    if m:
        if n:
            shift_phase(d.tone, 0.5)
        else:
            shift_phase(d.tone, 0.25)
    drive(d, square(20, 0.1))


@pulse.kernel
def retunes_in_nested_arms(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    sync(r, d)
    drive(d, square(20, 0.1))
    sync(d, r)
    n = readout(r, square(100, 0.05))
    if m:
        if n:
            shift_frequency(d.tone, 1.0e6)
    drive(d, square(20, 0.1))


@pulse.kernel(unroll_threshold=0)
def turns_in_an_arm_in_a_loop(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(4):
        m = readout(r, square(100, 0.05))
        sync(r, d)
        if m:
            shift_phase(d.tone, 0.5)
        drive(d, square(20, 0.1))
        sync(d, r)


@pulse.kernel(unroll_threshold=0)
def retunes_in_an_arm_in_a_loop(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(4):
        m = readout(r, square(100, 0.05))
        sync(r, d)
        if m:
            shift_frequency(d.tone, 1.0e3)
        drive(d, square(20, 0.1))
        sync(d, r)


@pulse.kernel
def turns_a_detuned_tone_in_an_arm(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    shift_frequency(d.tone, 1.0e6)
    drive(d, square(20, 0.1))
    sync(d, r)
    m = readout(r, square(100, 0.05))
    sync(r, d)
    if m:
        shift_phase(d.tone, 0.5)
    drive(d, square(20, 0.1))


@pulse.kernel
def sets_one_frequency_and_two_phases(q, f: float):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    if m:
        set_frequency(d.tone, f)
        set_phase(d.tone, 0.5)
    else:
        set_frequency(d.tone, f)
        set_phase(d.tone, 0.25)
    drive(d, square(20, 0.1))


@pulse.kernel
def retunes_in_an_arm_then_sets_the_phase(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    if m:
        shift_frequency(d.tone, 1.0e6)
    set_phase(d.tone, 0.25)
    drive(d, square(20, 0.1))


@pulse.kernel(unroll_threshold=0)
def turns_by_the_loop_index_in_an_arm(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for i in range(4):
        m = readout(r, square(100, 0.05))
        sync(r, d)
        if m:
            shift_phase(d.tone, 0.1 * i)
        drive(d, square(20, 0.1))
        sync(d, r)


_RUNTIME_FREQUENCY, _RUNTIME_PHASE = (
    pulse.Capability.RUNTIME_FREQUENCY,
    pulse.Capability.RUNTIME_PHASE,
)
# Each program whose tone an outcome chooses, its values after the qudit, and
# what it needs of the two run-time tone capabilities. Arms that leave only
# the phase apart need RUNTIME_PHASE. Arms that leave a frequency apart need
# both at a later drive: the tone's phase turns at that frequency from the
# branch on, so it is unknown too, and stays unknown when the frequency is
# set again; setting the phase as well makes the tone known.
_OUTCOME_TONES = {
    "phase in an arm": (turns_in_an_arm, (), {_RUNTIME_PHASE}),
    "phase an outcome computes": (turns_by_an_outcome, (), {_RUNTIME_PHASE}),
    "frequency in an arm": (retunes_in_an_arm, (), {_RUNTIME_FREQUENCY, _RUNTIME_PHASE}),
    "frequency an outcome computes": (
        retunes_by_an_outcome,
        (),
        {_RUNTIME_FREQUENCY, _RUNTIME_PHASE},
    ),
    "frequency in an arm, then set": (
        retunes_in_an_arm_then_sets_the_frequency,
        (5.0e9,),
        {_RUNTIME_PHASE},
    ),
    "frequency in an arm, then frequency and phase set": (
        retunes_in_an_arm_then_sets_both,
        (5.0e9,),
        set(),
    ),
    "phase and frequency in an arm": (
        turns_and_retunes_in_an_arm,
        (),
        {_RUNTIME_FREQUENCY, _RUNTIME_PHASE},
    ),
    "phase in nested arms": (turns_in_nested_arms, (), {_RUNTIME_PHASE}),
    "frequency in nested arms": (
        retunes_in_nested_arms,
        (),
        {_RUNTIME_FREQUENCY, _RUNTIME_PHASE},
    ),
    "phase in an arm in a kept loop": (turns_in_an_arm_in_a_loop, (), {_RUNTIME_PHASE}),
    "phase by the loop index in an arm in a kept loop": (
        turns_by_the_loop_index_in_an_arm,
        (),
        {_RUNTIME_PHASE},
    ),
    "phase in an arm, on a tone detuned before": (
        turns_a_detuned_tone_in_an_arm,
        (),
        {_RUNTIME_PHASE},
    ),
    "one frequency and two phases set in the arms": (
        sets_one_frequency_and_two_phases,
        (5.0e9,),
        {_RUNTIME_PHASE},
    ),
    "frequency in an arm, then the phase set": (
        retunes_in_an_arm_then_sets_the_phase,
        (),
        {_RUNTIME_FREQUENCY, _RUNTIME_PHASE},
    ),
    "frequency in an arm in a kept loop": (
        retunes_in_an_arm_in_a_loop,
        (),
        {_RUNTIME_FREQUENCY, _RUNTIME_PHASE},
    ),
}


@pytest.mark.parametrize("name", list(_OUTCOME_TONES))
def test_a_tone_an_outcome_chooses_needs_the_run_time_tone_capabilities_it_changes(name):
    kernel, values, needed = _OUTCOME_TONES[name]
    for lacking in (_RUNTIME_FREQUENCY, _RUNTIME_PHASE):
        others = [c for c in pulse.Capability if c != lacking]
        qpu = _qpu(pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=others))
        compiled = pulse.compile(kernel, quantum_system=qpu)
        if lacking in needed:
            with pytest.raises(ControllerLimitError, match=f"needs '{lacking}'"):
                compiled.lower(qpu.qudits[0], *values)
        else:
            compiled.lower(qpu.qudits[0], *values)


@pytest.mark.parametrize("name", list(_OUTCOME_TONES))
def test_the_check_walk_and_the_export_walk_agree_on_an_outcome_chosen_tone(name):
    """The walk the check lists violations from and the walk of the export
    leave the same of a drive's tone unknown, and the last drive's unknowns
    are what the program needs."""
    from cudaq_pulse.controller import _AMPLITUDES, _PARAMETERS

    kernel, values, needed = _OUTCOME_TONES[name]
    qpu = _qpu(pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1]))
    lowered = pulse.compile(kernel, quantum_system=qpu).lower(qpu.qudits[0], *values)
    module = lowered._concrete()
    _, checked = module.controller_events(_PARAMETERS, _AMPLITUDES, [], None)
    _, exported, _ = module.controller_program(
        _PARAMETERS, _AMPLITUDES, lowered.classical != (), slots=[], exportable=False
    )

    def unknowns(events):
        return [
            (e["frequency_hz"] is None, e["phase_rad"] is None)
            for e in events
            if e["kind"] == "drive"
        ]

    assert unknowns(checked) == unknowns(exported)
    frequency, phase = unknowns(checked)[-1]
    assert {
        c for c, unknown in ((_RUNTIME_FREQUENCY, frequency), (_RUNTIME_PHASE, phase)) if unknown
    } == needed


def test_the_old_run_time_tone_capability_is_refused_naming_its_two_replacements():
    message = (
        "Controller.supports has 'runtime_frame_update', which is two capabilities now: "
        "'runtime_frequency' (a tone's frequency set from a value computed while the QPU runs) "
        "and 'runtime_phase' (its phase likewise); list the ones the controller has"
    )
    with pytest.raises(pulse.InvalidValueError) as info:
        pulse.Controller(drive_lines=[0], readout_lines=[0], supports=["runtime_frame_update"])
    assert str(info.value) == message
    assert not hasattr(pulse.Capability, "RUNTIME_FRAME_UPDATE")
    # A system file that holds it is refused with the same message.
    data = _qpu(pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=[])).as_dict()
    data["control_system"]["controllers"][0]["supports"] = ["runtime_frame_update"]
    # The file's problem is at its key, so its message drops the field name.
    with pytest.raises(
        pulse.PulseError, match=re.escape(message.removeprefix("Controller.supports "))
    ):
        pulse.QuantumSystem.from_dict(data)


def test_a_tone_a_parameter_sets_needs_no_runtime_frequency_or_phase():
    others = [
        c
        for c in pulse.Capability
        if c not in (pulse.Capability.RUNTIME_FREQUENCY, pulse.Capability.RUNTIME_PHASE)
    ]
    qpu = _qpu(pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=others))
    compiled = pulse.compile(turns_by_a_parameter, quantum_system=qpu)
    assert (
        compiled.lower(qpu.qudits[0], 0.3).export_to_controller()["events"][0]["phase_rad"] == 0.3
    )


# A controller that plays, reads, waits, syncs, branches and keeps loops, and
# changes no tone while the QPU runs.
_NO_TONE_CHANGES = ["play", "readout", "wait", "sync", "branch", "loop"]


def _flip_rounds(threshold):
    # A tone detuned by a parameter, and rounds that read the qudit and, on
    # a 1, drive its tone again: a conditional reset.
    @pulse.kernel(unroll_threshold=threshold)
    def rounds(q, f: float):
        d = get_drive_line(q)
        r = get_readout_line(q)
        shift_frequency(d.tone, f)
        for _ in range(4):
            drive(d, square(20, 0.1))
            s = readout(r, square(20, 0.05))
            sync(d, r)
            if s:
                drive(d, square(20, 0.1))

    return rounds


def test_a_drive_in_a_measured_if_changes_no_tone():
    # A tone detuned by 100 kHz is at 2 pi x 100 kHz x t at every play. A
    # measured if whose arm drives the tone only plays on it: whichever arm
    # runs, each later play is on that same phase line, so its phase is
    # known when the program is lowered.
    @pulse.kernel
    def flipped(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        shift_frequency(d.tone, 1e5)
        m = readout(r, square(20, 0.05))
        sync(d, r)
        if m:
            drive(d, square(40, 0.1))
        drive(d, square(20, 0.1))
        if m:
            drive(d, square(60, 0.1))
        drive(d, square(20, 0.1))

    qs = pulse.quantum_system(TRANSMON_SURFACE17, layout=[0, 1])
    events = pulse.compile(flipped, quantum_system=qs).lower(qs.qudits[0]).export_to_controller()
    drives = [e for e in events["events"] if e["kind"] == "drive"]
    assert [bool(e["conditions"]) for e in drives] == [True, False, True, False]
    seconds_per_cycle = 1e-9 / qs.clock_ghz
    for event in drives:
        turned = 2 * math.pi * 1e5 * event["start_cycles"] * seconds_per_cycle
        assert event["phase_rad"] == pytest.approx(math.remainder(turned, 2 * math.pi), abs=1e-12)


@pytest.mark.parametrize("threshold", [0, 10**7], ids=["kept", "written_out"])
def test_a_tone_a_parameter_detunes_needs_no_runtime_frequency_or_phase_through_a_measured_if(
    threshold,
):
    # A drive in a measured if plays on its tone and changes nothing about
    # it: both arms leave the tone on one phase line, known once the call's
    # frequency is.
    qpu = _qpu(
        pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=_NO_TONE_CHANGES)
    )
    compiled = pulse.compile(_flip_rounds(threshold), quantum_system=qpu)
    lowered = compiled.lower(qpu.qudits[0], 1e5)
    bound = compiled.lower(qpu.qudits[0], 0.0).generic.bind([1e5])
    seconds_per_cycle = 1e-9 / qpu.clock_ghz
    for program in (lowered, bound):
        drives = [e for e in program.export_to_controller()["events"] if e["kind"] == "drive"]
        assert [bool(e["conditions"]) for e in drives] == [False, True] * 4
        for e in drives:
            turned = 2 * math.pi * 1e5 * e["start_cycles"] * seconds_per_cycle
            assert e["phase_rad"] == pytest.approx(math.remainder(turned, 2 * math.pi), abs=1e-12)


def test_a_kept_loop_with_a_measured_if_on_a_detuned_tone_stays_one_loop():
    qpu = _qpu(pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1]))
    exported = (
        pulse.compile(_flip_rounds(0), quantum_system=qpu)
        .lower(qpu.qudits[0], 1e5)
        .export_to_controller(version=2)
    )
    (loop,) = exported["events"]
    assert (loop["kind"], loop["trips"], loop["start_cycles"]) == ("loop", 4, 0)
    plays = [e for e in loop["body"] if e["kind"] == "play"]
    assert [bool(e.get("conditions")) for e in plays] == [False, True]
    # One round turns the tone by 2 pi (100 kHz) (one period), for the
    # conditional drive as for the other.
    step = 2 * math.pi * 1e5 * loop["period_cycles"] * 1e-9 / qpu.clock_ghz
    for play in plays:
        (tone,) = play["tones"]
        assert tone["phase_step_rad"] == [pytest.approx(step, abs=1e-12)]


@pulse.kernel(unroll_threshold=0)
def checked_rounds(qs, rounds: int, f0: float, f1: float, f2: float, f3: float, f4: float):
    # A repetition code's rounds: data on qudits 0, 2, 4, checkers on 1, 3,
    # every drive tone tracked by a frequency offset; each checker is read
    # and reset by a measured flip.
    d = [get_drive_line(qs[i]) for i in range(5)]
    r1 = get_readout_line(qs[1])
    r3 = get_readout_line(qs[3])
    half = square(16, 0.2)
    flip = square(32, 0.4)
    shift_frequency(d[0].tone, f0)
    shift_frequency(d[1].tone, f1)
    shift_frequency(d[2].tone, f2)
    shift_frequency(d[3].tone, f3)
    shift_frequency(d[4].tone, f4)
    for _ in range(rounds):
        for i in range(5):
            drive(d[i], half)
        sync(d[0], d[1], d[2], d[3], d[4], r1, r3)
        s1 = readout(r1, square(40, 0.05))
        s3 = readout(r3, square(40, 0.05))
        sync(d[1], r1)
        if s1:
            drive(d[1], flip)
        sync(d[3], r3)
        if s3:
            drive(d[3], flip)
        sync(d[0], d[1], d[2], d[3], d[4], r1, r3)


def test_checker_frequencies_bind_on_a_controller_that_changes_no_tone_while_running():
    # The checkers' drive frequencies are tracked as the data's are: bound
    # per call, with the measured flips in the kept loop.
    qpu = _qpu(
        pulse.Controller(
            drive_lines=list(range(5)), readout_lines=list(range(5)), supports=_NO_TONE_CHANGES
        ),
        layout=(0, 1, 2, 3, 4),
    )
    qs = qpu.qudits[0:5]
    generic = pulse.compile(checked_rounds, quantum_system=qpu).lower(qs, 12, *[0.0] * 5).generic
    offsets = {"f0": 3.7e4, "f1": 1.2e4, "f2": -5.2e4, "f3": -9.5e4, "f4": 8.1e4}
    exported = generic.bind([offsets[name] for name in generic.parameters]).export_to_controller(
        version=2
    )
    (loop,) = [e for e in exported["events"] if e["kind"] == "loop"]
    assert loop["trips"] == 12
    lines = {line["line"]: line["qudits"][0] for line in exported["lines"]}
    seconds = loop["period_cycles"] * 1e-9 / qpu.clock_ghz
    flips = 0
    for play in (e for e in loop["body"] if e["kind"] == "play"):
        (tone,) = play["tones"]
        assert tone["phase_rad"] is not None
        offset = offsets[f"f{lines[play['line']]}"]
        assert tone["phase_step_rad"] == [
            pytest.approx(math.remainder(2 * math.pi * offset * seconds, 2 * math.pi), abs=1e-9)
        ]
        flips += bool(play.get("conditions"))
    assert flips == 2


def _changed_in_a_driving_arm(threshold):
    # The if's arm may still be driving v's line as round 0 of the kept loop
    # starts: the change on v waits for the line in every round, as the
    # loop written out makes it, whichever arm ran.
    def k(a, b, f: float):
        da = get_drive_line(a)
        db = get_drive_line(b)
        rb = get_readout_line(b)
        v = da.tones[(0, 2)]
        w = db.tones[(1, 2)]
        shift_frequency(v, f)
        m = readout(rb, square(10, 0.05))
        sync(rb, da)
        if m:
            drive(da, gaussian(12, 0.125, 3.0), tone=v)
        for _ in range(4):
            drive(db, gaussian(8, 0.048, 2.0), tone=w)
            shift_frequency(v, 50000.0)
            drive(db, square(5, 0.133))
            drive(da, square(4, 0.046), tone=w)
        drive(da, square(4, 0.1), tone=v)

    return pulse.kernel(k, unroll_threshold=threshold)


def test_a_change_after_a_driving_arm_is_made_where_the_loop_written_out_makes_it():
    from cudaq_pulse.compiler import DEFAULT_PASSES

    from tests._handles import ladder_target

    target = ladder_target(2, clock_ghz=1.0)
    passes = [p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES]
    full = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])]
    )
    lacking = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=_NO_TONE_CHANGES)
        ]
    )
    qudits = target.qudits[:2]

    def last_on_v(threshold, control, bound=False):
        compiled = pulse.compile(
            _changed_in_a_driving_arm(threshold),
            control_system=control,
            quantum_system=target,
            passes=passes,
        )
        lowered = (
            compiled.lower(*qudits, 0.0).generic.bind([1e5])
            if bound
            else compiled.lower(*qudits, 1e5)
        )
        events = lowered.export_to_controller()["events"]
        return [e for e in events if e["kind"] == "drive"][-1]["phase_rad"]

    # Kept or written out, on any controller: the phase the loop written
    # out gives, known before the program runs.
    for threshold in (0, 10**7):
        for control in (full, lacking):
            assert last_on_v(threshold, control) == pytest.approx(0.076969, abs=1e-6)
    assert last_on_v(0, lacking, bound=True) == pytest.approx(0.076969, abs=1e-6)


def _phase_shifted_in_a_measured_arm(a, b, f: float):
    # v's phase is shifted in an arm of a measured if in each round of a kept
    # loop: run time decides it, while its frequency is known.
    da = get_drive_line(a)
    rb = get_readout_line(b)
    v = da.tones[(0, 2)]
    shift_frequency(v, f)
    for _ in range(4):
        if readout(rb, square(10, 0.05)):
            shift_phase(v, 0.3)
        drive(da, square(4, 0.1), tone=v)


def test_a_phase_decided_at_run_time_needs_runtime_phase_alone():
    # The kept loop leaves v's phase unknown and its frequency known: a
    # controller with runtime_phase alone lowers it, one with
    # runtime_frequency alone is refused for runtime_phase.
    from cudaq_pulse.compiler import DEFAULT_PASSES

    from tests._handles import ladder_target

    target = ladder_target(2, clock_ghz=1.0)
    passes = [p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES]
    qudits = target.qudits[:2]

    def compiled(capability):
        control = pulse.ControlSystem(
            controllers=[
                pulse.Controller(
                    drive_lines=[0, 1],
                    readout_lines=[0, 1],
                    supports=[*_NO_TONE_CHANGES, capability],
                )
            ]
        )
        return pulse.compile(
            pulse.kernel(_phase_shifted_in_a_measured_arm, unroll_threshold=0),
            control_system=control,
            quantum_system=target,
            passes=passes,
        )

    compiled("runtime_phase").lower(*qudits, 1e5)
    with pytest.raises(ControllerLimitError) as refused:
        compiled("runtime_frequency").lower(*qudits, 1e5)
    assert "needs 'runtime_phase'" in str(refused.value)
    assert "needs 'runtime_frequency'" not in str(refused.value)


def _kept_program(kernel, clock_ghz=1.0, supports=None, values=(1e5,), threshold=0):
    from cudaq_pulse.compiler import DEFAULT_PASSES

    from tests._handles import ladder_target

    target = ladder_target(2, clock_ghz=clock_ghz)
    compiled = pulse.compile(
        pulse.kernel(kernel, unroll_threshold=threshold),
        control_system=pulse.ControlSystem(
            controllers=[
                pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=supports)
            ]
        ),
        quantum_system=target,
        passes=[p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES],
    )
    return compiled.lower(*target.qudits[:2], *values)


def _last_drive_phases(lowered):
    """The phase of the last drive of *lowered* in format /1, and of the
    latest play on its line in format /2 written out."""
    one = [e for e in lowered.export_to_controller()["events"] if e["kind"] == "drive"]
    plays = []

    def walk(events, offset, steps):
        for e in events:
            if e["kind"] == "loop":
                for k in range(e["trips"]):
                    walk(e["body"], offset + k * e["period_cycles"], (*steps, k))
            elif e["kind"] == "play":
                (tone,) = e["tones"]
                phase = tone["phase_rad"]
                for k, step in zip(steps, tone.get("phase_step_rad") or (), strict=False):
                    phase = None if phase is None or step is None else phase + k * step
                if e["line"] == one[-1]["line"]:
                    plays.append((e["start_cycles"] + offset, phase))

    walk(lowered.export_to_controller(version=2)["events"], 0, ())
    return one[-1]["phase_rad"], max(plays, key=lambda p: p[0])[1]


def test_arms_that_leave_one_frequency_at_different_phases_keep_the_frequency():
    # The arms leave tb at one frequency but at different phases. The
    # set_frequency and set_phase after the if start after both arms' reach,
    # so the drive reads 2.357 for either outcome, also on a controller that
    # cannot change a tone while it runs.
    def k(a, b, f: float, g: float):
        da = get_drive_line(a)
        db = get_drive_line(b)
        rb = get_readout_line(b)
        tb = db.tone
        shift_frequency(tb, g)
        m = readout(rb, square(10, 0.05))
        if m:
            set_phase(tb, 0.868)
            drive(da, square(20, 0.05))
        set_frequency(tb, 5.05e9)
        wait(db, 40)
        set_phase(tb, 2.357)
        drive(db, square(10, 0.05))

    for supports in (None, _NO_TONE_CHANGES):
        lowered = _kept_program(k, supports=supports, values=(1e5, -3.7e4))
        assert _last_drive_phases(lowered) == (pytest.approx(2.357), pytest.approx(2.357))


def test_a_loop_whose_every_round_was_walked_keeps_its_tone_known():
    # Every round of these loops is walked: the version=2 loop moves no round
    # on that the walk did not see, held back or not.
    def retuned(a, b, f: float):
        da = get_drive_line(a)
        db = get_drive_line(b)
        v = da.tones[(0, 2)]
        shift_frequency(v, f)
        drive(da, square(300, 0.05), tone=v)
        for _ in range(3):
            wait(db, 10)
            set_frequency(v, 9.7001e9)
            drive(db, square(4, 0.05))
        drive(da, square(10, 0.05), tone=v)

    def set_twice(a, b, f: float):
        da = get_drive_line(a)
        db = get_drive_line(b)
        v = da.tones[(0, 2)]
        shift_frequency(v, f)
        drive(da, square(300, 0.05), tone=v)
        for _ in range(2):
            wait(db, 10)
            set_phase(v, 0.4)
            drive(db, square(4, 0.05))
        drive(da, square(10, 0.05), tone=v)

    assert _last_drive_phases(_kept_program(retuned)) == (
        pytest.approx(0.188496, abs=1e-6),
        pytest.approx(0.188496, abs=1e-6),
    )
    assert _last_drive_phases(_kept_program(set_twice)) == (pytest.approx(0.4), pytest.approx(0.4))


def test_rounds_held_back_alike_keep_their_tone_known():
    # The 400-cycle drive holds back the phase set of every round to its end:
    # each round sets 0.3 at cycle 400, so the loop moves on as its rounds do.
    def k(a, b, f: float):
        da = get_drive_line(a)
        db = get_drive_line(b)
        v = da.tones[(0, 2)]
        shift_frequency(v, f)
        drive(da, square(400, 0.05), tone=v)
        for _ in range(4):
            wait(db, 10)
            set_phase(v, 0.3)
            drive(db, square(4, 0.05))
        drive(da, square(10, 0.05), tone=v)

    assert _last_drive_phases(_kept_program(k)) == (pytest.approx(0.3), pytest.approx(0.3))


def test_a_retune_after_the_arms_exports_its_phase_in_version_2():
    # Every round's set_frequency of v is made where the arms leave v free,
    # at cycle 21 (after the arm's drive, whichever ran), as written out:
    # the phase is known in both formats, -0.358 from the shift after them.
    def k(a, b, f: float, g: float):
        da = get_drive_line(a)
        db = get_drive_line(b)
        get_readout_line(a)  # allocated, as in the program this was found in
        rb = get_readout_line(b)
        ta = da.tone
        v = da.tones[(0, 2)]
        m = readout(rb, square(10, 0.05))
        if m:
            drive(da, square(10, 0.038), tone=v)
        drive(db, square(12, 0.073))
        for _ in range(3):
            set_frequency(v, 4.9e9)
            wait(db, 1)
        shift_phase(v, -0.358)
        drive(db, square(6, 0.101), tone=ta)
        drive(db, square(4, 0.083))
        drive(da, square(4, 0.093), tone=v)

    lowered = _kept_program(k, values=(1e5, -3.7e4))
    one, two = _last_drive_phases(lowered)
    assert one == pytest.approx(-0.358) and two == pytest.approx(-0.358)


def _phase_set_after_a_drive(a, b, f: float, g: float):
    # Every round's phase set is made where ta is free, at the end of the
    # 12-cycle drive, as with the loop written out: no round holds it back.
    da = get_drive_line(a)
    db = get_drive_line(b)
    ta = da.tone
    tb = db.tone
    v = da.tones[(0, 2)]
    shift_frequency(ta, g)
    shift_frequency(tb, f)
    shift_frequency(v, g)
    drive(da, square(12, 0.184))
    for _ in range(65):
        wait(db, 13)
        set_phase(ta, 0.654)
    shift_phase(ta, 2.377)
    drive(da, square(4, 0.126))
    drive(da, square(6, 0.094), tone=tb)
    drive(da, square(20, 0.059), tone=v)


def test_a_phase_set_in_a_kept_loop_after_a_drive_is_known_on_a_controller_without_run_time_tones():
    # ta's phase at 815 is the one the loop written out gives it.
    full = _kept_program(_phase_set_after_a_drive, values=(1e5, -3.7e4))
    lacking = _kept_program(
        _phase_set_after_a_drive, supports=_NO_TONE_CHANGES, values=(1e5, -3.7e4)
    )
    (on_ta,) = [e for e in lacking.export_to_controller()["events"] if e["start_cycles"] == 815]
    assert on_ta["phase_rad"] == pytest.approx(3.031, abs=1e-6)
    for lowered in (full, lacking):
        (play,) = [
            e
            for e in lowered.export_to_controller(version=2)["events"]
            if e.get("start_cycles") == 815
        ]
        assert play["tones"][0]["phase_rad"] == pytest.approx(3.031, abs=1e-6)


def _phase_sets_in_1e8_rounds(a, b, f: float, g: float):
    # 100,000,000 rounds of 13 cycles, each setting ta's phase where ta is
    # free, at the end of the 12-cycle drive, as written out.
    da = get_drive_line(a)
    db = get_drive_line(b)
    ta = da.tone
    tb = db.tone
    v = da.tones[(0, 2)]
    shift_frequency(ta, g)
    shift_frequency(tb, f)
    shift_frequency(v, g)
    drive(da, square(12, 0.184))
    for _ in range(100_000_000):
        wait(db, 13)
        set_phase(ta, 0.654)
    shift_phase(ta, 2.377)
    drive(da, square(4, 0.126))
    drive(da, square(6, 0.094), tone=tb)
    drive(da, square(20, 0.059), tone=v)


def test_a_loop_of_1e8_rounds_of_phase_sets_lowers_and_exports_at_once():
    # Neither the check walk nor version=2 walks the rounds out, and both
    # know ta's phase, the one the loop of 65 rounds written out gives it.
    for supports in (None, _NO_TONE_CHANGES):
        lowered = _kept_program(_phase_sets_in_1e8_rounds, supports=supports, values=(1e5, -3.7e4))
        events = lowered.export_to_controller(version=2)["events"]
        assert len(events) < 50
        (*_, on_ta, _on_tb, _on_v) = _plays(events, [])
        assert on_ta["start_cycles"] == 1_299_999_970
        assert on_ta["tones"][0]["phase_rad"] == pytest.approx(3.031, abs=1e-6)


def _held_back_one_by_one(tones, rounds, outer=None):
    """A kept loop of *rounds* rounds of 13 cycles that sets the phase of
    *tones* detuned tones, the i-th driven for 12 + 65 i cycles before it:
    tone i is held back in its first 5 i rounds and not after, so the rounds
    stop being held back *tones* times. Each tone then drives 5 + 3 i cycles
    after the loop. With *outer*, the loop runs in a loop of *outer*
    rounds."""
    pad = "        " if outer else "    "
    lines = [
        "def k(qs):",
        f"    d = [get_drive_line(qs[i]) for i in range({tones + 1})]",
        *(f"    shift_frequency(d[{i}].tone, {1e5 + 1e3 * i})" for i in range(tones)),
        *(f"    drive(d[{i}], square({12 + 65 * i}, 0.05))" for i in range(tones)),
        *([f"    for _ in range({outer}):"] if outer else []),
        f"{pad}for _ in range({rounds}):",
        f"{pad}    wait(d[{tones}], 13)",
        *(f"{pad}    set_phase(d[{i}].tone, 0.654)" for i in range(tones)),
        *([f"{pad}drive(d[{tones}], square(4, 0.1))"] if outer else []),
        "    sync(*d)",
        *(
            f"    wait(d[{i}], {5 + 3 * i})\n    drive(d[{i}], square(4, 0.1))"
            for i in range(tones)
        ),
    ]
    scope = {}
    exec("\n".join(lines) + "\n", scope)  # noqa: S102
    return scope["k"]


def _held_back_inside(rounds, inner, tones=2, holds=None):
    """A kept loop of *rounds* rounds, each a loop of 2 rounds (*inner*
    deep, each in the one before; or a list of the rounds of each) that
    waits 7 cycles and sets the phase of *tones* detuned tones, the i-th
    driven for 12 + 65 i cycles (or *holds*) before it: the changes are held
    back in the first rounds of the outer loop, inside its inner loops. Each
    tone then drives 5 + 3 i cycles after the loop."""
    inner = [2] * inner if isinstance(inner, int) else inner
    holds = holds or [12 + 65 * i for i in range(tones)]
    lines = [
        "def k(qs):",
        f"    d = [get_drive_line(qs[i]) for i in range({tones + 1})]",
        *(f"    shift_frequency(d[{i}].tone, {1e5 + 1e3 * i})" for i in range(tones)),
        *(f"    drive(d[{i}], square({holds[i]}, 0.05))" for i in range(tones)),
        f"    for _ in range({rounds}):",
    ]
    pad = "        "
    for trips in inner:
        lines.append(f"{pad}for _ in range({trips}):")
        pad += "    "
    lines += [
        f"{pad}wait(d[{tones}], 7)",
        *(f"{pad}set_phase(d[{i}].tone, 0.654)" for i in range(tones)),
        "    sync(*d)",
        *(
            f"    wait(d[{i}], {5 + 3 * i})\n    drive(d[{i}], square(4, 0.1))"
            for i in range(tones)
        ),
    ]
    scope = {}
    exec("\n".join(lines) + "\n", scope)  # noqa: S102
    return scope["k"]


def _held_back_lowered(kernel, tones, supports=None, schedule="asap"):
    from cudaq_pulse.compiler import DEFAULT_PASSES

    from tests._handles import ladder_target

    target = ladder_target(tones + 1, clock_ghz=1.0)
    lines = list(range(tones + 1))
    return pulse.compile(
        pulse.kernel(kernel, unroll_threshold=0),
        control_system=pulse.ControlSystem(
            controllers=[pulse.Controller(drive_lines=lines, supports=supports)]
        ),
        quantum_system=target,
        passes=[p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES],
        schedule=schedule,
    ).lower(target.qudits[: tones + 1])


def _last_phases(lowered, tones, version):
    events = lowered.export_to_controller(version=version)["events"]
    if version == 2:
        return [e["tones"][0]["phase_rad"] for e in _plays(events, [])[-tones:]]
    return [e["phase_rad"] for e in events if e["kind"] == "drive"][-tones:]


def _last_starts(lowered, tones, version):
    events = lowered.export_to_controller(version=version)["events"]
    if version == 2:
        return [e["start_cycles"] for e in _plays(events, [])[-tones:]]
    return [e["start_cycles"] for e in events if e["kind"] == "drive"][-tones:]


def _moved_on(at, after, later, tones):
    """The final drives' phases in *later* (version=2), as *at* and *after*,
    the program with one round more, give them (version=1). An added round
    moves a tone's phase on by nothing where its last change moves with the
    rounds, else, where it stays where its tone is free before the loop (as
    written out), by its detuning (100 kHz + i kHz) over the time the round
    adds."""
    from fractions import Fraction

    out = []
    first, second = _last_phases(at, tones, 1), _last_phases(after, tones, 1)
    begin, then = _last_starts(at, tones, 1), _last_starts(after, tones, 1)
    end = _last_starts(later, tones, 2)
    for i in range(tones):
        offset = Fraction(100_000 + 1_000 * i)

        def turn(cycles, offset=offset):
            return float(2 * math.pi * (offset * cycles / 10**9 % 1))

        step = math.remainder(second[i] - first[i], 2 * math.pi)
        if abs(step) < 1e-9:
            out.append(first[i])
            continue
        assert abs(math.remainder(step - turn(then[i] - begin[i]), 2 * math.pi)) < 1e-9
        out.append(first[i] + turn(end[i] - begin[i]))
    return out


def _same_phases(found, expected):
    return [math.remainder(a - b, 2 * math.pi) for a, b in zip(found, expected, strict=True)] == (
        pytest.approx([0.0] * len(expected), abs=1e-6)
    )


@pytest.mark.parametrize("tones", [66, 300])
@pytest.mark.parametrize("outer", [None, 3], ids=["flat", "nested"])
def test_a_loop_of_1e8_rounds_of_many_phase_sets_lowers_and_exports_alike(tones, outer):
    # lower() and version=2 do not walk the 1e8 rounds out, and each final
    # drive plays at the phase version=1 gives it with fewer rounds, moved
    # on by the time the added rounds take: the loop plays nothing on the
    # set tones, so every set_phase is made where its tone is free, at the
    # end of the drive before the loop, as written out.
    rounds = 5 * tones + 3
    walked = [
        _held_back_lowered(_held_back_one_by_one(tones, n, outer), tones)
        for n in (rounds, rounds + 1)
    ]
    assert None not in _last_phases(walked[0], tones, 1)
    kernel = _held_back_one_by_one(tones, 100_000_000, outer)
    for supports in (None, _NO_TONE_CHANGES):
        lowered = _held_back_lowered(kernel, tones, supports)
        two = lowered.export_to_controller(version=2)["events"]
        assert len(_plays(two, [])) < 20 * tones
        expected = _moved_on(*walked, lowered, tones)
        assert _same_phases(_last_phases(lowered, tones, 2), expected)


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
@pytest.mark.parametrize("inner", [1, 2], ids=["two_deep", "three_deep"])
def test_changes_inside_an_inner_loop_lower_and_export_at_any_depth(inner, schedule):
    # The changes in the loops inside the outer loop are made where their
    # tones are free, at the end of the drives before it, as written out:
    # at 4097 and 1e8 rounds as at 37, on a controller that changes tones
    # while running and on one that does not, the loop lowers without
    # walking its rounds out and the final drives play at the phase of 37
    # rounds, moved on by the time the added rounds take.
    walked = [
        _held_back_lowered(_held_back_inside(n, inner), 2, schedule=schedule) for n in (37, 38)
    ]
    assert None not in _last_phases(walked[0], 2, 1)
    for rounds in (37, 4097, 100_000_000):
        kernel = _held_back_inside(rounds, inner)
        for supports in (None, _NO_TONE_CHANGES):
            lowered = _held_back_lowered(kernel, 2, supports, schedule)
            assert len(_plays(lowered.export_to_controller(version=2)["events"], [])) < 40
            expected = _moved_on(*walked, lowered, 2)
            assert _same_phases(_last_phases(lowered, 2, 2), expected)
            if rounds < 5000:
                assert _same_phases(_last_phases(lowered, 2, 1), expected)


def _all_phases(lowered, version):
    """Each drive's (start, line, phase), every round of every loop written
    out: version=2 loops rolled are walked here by their period and steps."""
    events = lowered.export_to_controller(version=version)["events"]
    if version == 1:
        return sorted(
            (e["start_cycles"], e["line"], e["phase_rad"]) for e in events if e["kind"] == "drive"
        )
    out = []

    def walk(events, offset, rounds):
        for e in events:
            if e["kind"] == "loop":
                for k in range(e["trips"]):
                    walk(e["body"], offset + k * e["period_cycles"], (*rounds, k))
            elif e["kind"] == "play":
                tone = e["tones"][0]
                phase = tone["phase_rad"]
                for k, step in zip(rounds, tone.get("phase_step_rad") or (), strict=False):
                    phase = None if phase is None or step is None else phase + k * step
                out.append((e["start_cycles"] + offset, e["line"], phase))

    walk(events, 0, ())
    return sorted(out, key=lambda x: x[:2])


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
@pytest.mark.parametrize(
    "inner", [[3], [4], [70], [3, 4]], ids=["of_3", "of_4", "of_70", "of_3_of_4"]
)
def test_changes_inside_a_rolled_loop_after_long_drives_export_alike(inner, schedule):
    # The inner loops are themselves exported rolled, and the changes in them
    # are made where their tones are free, after drives of 200 and 1500
    # cycles before the loop, as written out. Every drive plays at the phase
    # version=1 gives it, on a controller that changes tones while running
    # and on one that does not; at 1e8 rounds neither lower() nor version=2
    # walks the loop out, and the final drives play as they do after 4097
    # rounds, moved on by the time the added rounds take.
    holds = [200, 1500]
    # Past the 1500 cycles of the second drive, as at 1e8 rounds.
    walked = [
        _held_back_lowered(_held_back_inside(n, inner, holds=holds), 2, schedule=schedule)
        for n in (4097, 4098)
    ]
    for rounds in (37, 4097, 100_000_000):
        kernel = _held_back_inside(rounds, inner, holds=holds)
        for supports in (None, _NO_TONE_CHANGES):
            lowered = _held_back_lowered(kernel, 2, supports, schedule)
            if rounds < 5000:
                v2 = _all_phases(lowered, 2)
                v1 = _all_phases(lowered, 1)
                assert [x[:2] for x in v2] == [x[:2] for x in v1]
                for (_, _, got), (_, _, want) in zip(v2, v1, strict=True):
                    assert got is not None
                    assert math.remainder(got - want, 2 * math.pi) == pytest.approx(0, abs=1e-6)
            assert len(_plays(lowered.export_to_controller(version=2)["events"], [])) < 200
            phases = _last_phases(lowered, 2, 2)
            assert None not in phases
            assert _same_phases(phases, _moved_on(*walked, lowered, 2))


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
@pytest.mark.parametrize(
    ("inner", "holds"),
    [
        ([66], [1100, 2000]),
        ([70], [1100, 2000]),
        ([140], [1100, 2000]),
        ([66], [200, 1100, 2000]),
        ([66], [200, 800, 1400, 2000]),
    ],
    ids=["of_66", "of_70", "of_140", "three_tones", "four_tones"],
)
def test_changes_in_an_inner_loop_after_drives_longer_than_a_round_export_alike(
    inner, holds, schedule
):
    # Every tone is driven longer than one outer round before the loop; the
    # changes in the inner loop are made where their tones are free, at the
    # ends of those drives, as written out. At 1e8 rounds as many events as
    # at 300, every drive at the phase version=1 gives it, on a controller
    # that changes tones while running and on one that does not, and the
    # final drives at the phase of 300 rounds moved on by the time the added
    # rounds take.
    tones = len(holds)
    plays = {}
    walked = [
        _held_back_lowered(
            _held_back_inside(n, inner, tones=tones, holds=holds), tones, schedule=schedule
        )
        for n in (300, 301)
    ]
    for rounds in (37, 300, 100_000_000):
        kernel = _held_back_inside(rounds, inner, tones=tones, holds=holds)
        for supports in (None, _NO_TONE_CHANGES):
            lowered = _held_back_lowered(kernel, tones, supports, schedule)
            if rounds < 5000:
                v2 = _all_phases(lowered, 2)
                v1 = _all_phases(lowered, 1)
                assert [x[:2] for x in v2] == [x[:2] for x in v1]
                for (_, _, got), (_, _, want) in zip(v2, v1, strict=True):
                    assert got is not None
                    assert math.remainder(got - want, 2 * math.pi) == pytest.approx(0, abs=1e-6)
            plays[rounds] = len(_plays(lowered.export_to_controller(version=2)["events"], []))
            phases = _last_phases(lowered, tones, 2)
            assert None not in phases
            assert _same_phases(phases, _moved_on(*walked, lowered, tones))
    assert plays[100_000_000] == plays[300]


def _events(events):
    """Every event, those in loop bodies too, each loop once."""
    return sum(1 + (_events(e["body"]) if e["kind"] == "loop" else 0) for e in events)


def _phase_changes_held_back(rounds, tail):
    """A kept loop of *rounds* rounds, each an inner loop of 65 rounds that
    waits 3 cycles and sets the phase of a tone at the frequency its phase
    is counted from, then *tail* after 5 cycles; the tone is driven for 239
    cycles before the loop, so the changes of its first rounds are held
    back, in fewer inner rounds from one outer round to the next."""
    tails = {
        "shift": "        shift_phase(d[0].tone, 0.0371)\n",
        "set": "        set_phase(d[0].tone, 0.0371)\n",
        "none": "",
    }
    source = (
        "def k(qs):\n"
        "    d = [get_drive_line(qs[i]) for i in range(2)]\n"
        "    drive(d[0], square(239, 0.05))\n"
        f"    for _ in range({rounds}):\n"
        "        for _ in range(65):\n"
        "            wait(d[1], 3)\n"
        "            set_phase(d[0].tone, 0.5024)\n"
        "        wait(d[1], 5)\n" + tails[tail] + "    sync(*d)\n"
        "    wait(d[0], 5)\n"
        "    drive(d[0], square(4, 0.1))\n"
    )
    scope = {}
    exec(source, scope)  # noqa: S102
    return scope["k"]


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
@pytest.mark.parametrize("tail", ["shift", "set", "none"])
def test_phase_changes_held_back_otherwise_from_round_to_round_keep_the_loop_one_loop(
    tail, schedule
):
    # A phase shift, or a phase set on a tone at the frequency its phase is
    # counted from, sets the same phase whenever it takes effect: held back
    # in fewer inner rounds from one outer round to the next, it neither
    # splits the loop nor writes its rounds out. As many events at 1e8
    # rounds as at 300, lower() too, every drive at the phase version=1
    # gives it, on both controllers.
    counts = {}
    final = None
    for rounds in (37, 300, 100_000_000):
        kernel = _phase_changes_held_back(rounds, tail)
        for supports in (None, _NO_TONE_CHANGES):
            lowered = _held_back_lowered(kernel, 1, supports, schedule)
            if rounds < 5000:
                v2 = _all_phases(lowered, 2)
                v1 = _all_phases(lowered, 1)
                assert [x[:2] for x in v2] == [x[:2] for x in v1]
                for (_, _, got), (_, _, want) in zip(v2, v1, strict=True):
                    assert got is not None
                    assert math.remainder(got - want, 2 * math.pi) == pytest.approx(0, abs=1e-6)
            counts[rounds] = _events(lowered.export_to_controller(version=2)["events"])
            phases = _last_phases(lowered, 1, 2)
            assert None not in phases
            if rounds == 300:
                final = _last_phases(lowered, 1, 1)
            if rounds > 5000:
                assert phases == pytest.approx(final, abs=1e-6)
    assert counts[100_000_000] == counts[300]


def test_the_unknown_tone_version_2_refuses_is_the_one_the_native_walk_reports():
    from cudaq_pulse.controller import _refuse_unknown_tones, _write_structured

    # v's phase is changed in an arm of a measured if: unknown until it runs.
    def k(a, b, f: float):
        da = get_drive_line(a)
        ra = get_readout_line(a)
        v = da.tones[(0, 2)]
        shift_frequency(v, f)
        m = readout(ra, square(10, 0.05))
        if m:
            shift_phase(v, 0.5)
        drive(da, square(10, 0.05), tone=v)
        drive(da, square(10, 0.05), tone=v)

    lowered = _kept_program(k)

    program, unknown = _write_structured(lowered)
    (first, _) = _plays(program["events"], [])
    assert first["tones"][0]["phase_rad"] is None
    # For the frequency, then the phase: the capability and the first drive
    # or readout that needs it.
    by = {capability: rest for capability, *rest in unknown}
    assert by["runtime_phase"] == ["drive", 0, first["start_cycles"]]
    assert ("runtime_frequency" in by) == (first["tones"][0]["frequency_hz"] is None)
    assert [capability for capability, *_ in unknown] == [
        c for c in ("runtime_frequency", "runtime_phase") if c in by
    ]
    assert lowered._concrete().unknown_tone(False) == unknown
    with pytest.raises(
        ControllerLimitError,
        match=rf"the drive on line 0 at cycle {first['start_cycles']} needs "
        "'runtime_phase', which the controller does not support",
    ):
        _refuse_unknown_tones(
            lowered, unknown, Controller(drive_lines=[0, 1], supports=_NO_TONE_CHANGES), False
        )


def _repro_nest(a, b, f: float):
    # Each inner round retunes and shifts tb while tb's 40-cycle drive of the
    # outer round before may still play.
    da = get_drive_line(a)
    db = get_drive_line(b)
    tb = db.tone
    shift_frequency(tb, f)
    for _ in range(3):
        for _ in range(4):
            set_frequency(tb, 9.7001e9)
            drive(da, square(12, 0.022))
            shift_phase(tb, 0.627)
        drive(db, square(40, 0.09))
    drive(db, square(4, 0.1))


def test_a_nest_held_back_in_its_first_rounds_keeps_every_phase_known():
    # Version=2 blanks no tone the loops move correctly: each drive on tb
    # plays at the phase version=1 gives it, and a controller without
    # runtime_frequency and runtime_phase is accepted by lower() and the
    # export alike.
    lowered = _kept_program(_repro_nest, values=(1e5,))
    one = [e["phase_rad"] for e in lowered.export_to_controller()["events"] if e["kind"] == "drive"]
    two = _plays(lowered.export_to_controller(version=2)["events"], [])
    assert all(e["tones"][0]["phase_rad"] is not None for e in two)
    assert two[-1]["tones"][0]["phase_rad"] == pytest.approx(one[-1], abs=1e-9)
    lacking = _kept_program(_repro_nest, supports=_NO_TONE_CHANGES, values=(1e5,))
    assert _plays(lacking.export_to_controller(version=2)["events"], [])[-1]["tones"][0][
        "phase_rad"
    ] == pytest.approx(one[-1], abs=1e-9)


def _plays(events, out):
    for e in events:
        if e["kind"] == "loop":
            _plays(e["body"], out)
        elif e["kind"] == "play":
            out.append(e)
    return out


def test_a_change_after_the_arms_leaves_its_tone_known():
    # After the if, the arms leave ta at different reaches. The kept loop
    # changes ta where the rounds written out do: its last set_phase and
    # shift_frequency, at 584, start after the reach of either arm, so the
    # drive at 665 is known: set at -1.229, then 81 cycles at 720 kHz.
    def k(a, b, f: float):
        da = get_drive_line(a)
        db = get_drive_line(b)
        ra = get_readout_line(a)
        ta = da.tone
        tb = db.tone
        v = da.tones[(0, 2)]
        shift_frequency(tb, f)
        shift_frequency(v, f)
        m = readout(ra, square(20, 0.05))
        if m:
            drive(da, square(40, 0.039))
            wait(da, 3)
        else:
            drive(da, square(6, 0.139), tone=v)
            wait(da, 3)
        for _ in range(4):
            shift_frequency(ta, -20000.0)
            for _ in range(4):
                wait(db, 40)
                shift_frequency(tb, 300000.0)
                set_phase(ta, -1.229)
                shift_frequency(ta, 50000.0)
            wait(da, 1)
            wait(da, 40)
        wait(db, 5)
        wait(da, 40)
        drive(da, square(6, 0.189))
        drive(db, square(6, 0.08))
        drive(db, square(20, 0.159), tone=v)

    events = _kept_program(k, clock_ghz=2.0).export_to_controller()["events"]
    (last,) = [e for e in events if e["kind"] == "drive" and e["line"] == 0][-1:]
    assert last["start_cycles"] == 665
    assert last["frequency_hz"] == pytest.approx(5.00072e9)
    turned = -1.229 + 2 * math.pi * 720e3 * 81 * 0.5e-9
    assert last["phase_rad"] == pytest.approx(turned, abs=1e-9)


def _round_zero_held_back(rounds):
    # Round 0 of the kept shift_phase(v, ...) starts at 52, inside v's drive
    # (41..53), so it takes effect at 53; later rounds take effect at their
    # start. Version=2 walks round 0 apart and rolls the loop from round 1.
    def k(a, b, f: float):
        da = get_drive_line(a)
        db = get_drive_line(b)
        ra = get_readout_line(a)
        rb = get_readout_line(b)
        ta = da.tone
        tb = db.tone
        v = da.tones[(0, 2)]
        shift_frequency(ta, -70000.0)
        shift_frequency(tb, f)
        shift_frequency(v, f)
        m = readout(ra, square(20, 0.05))
        if m:
            wait(da, 4)
        shift_frequency(tb, 150000.0)
        set_phase(tb, 2.145)
        drive(da, square(12, 0.042), tone=v)
        drive(db, square(12, 0.157))
        for _ in range(2):
            wait(db, 40)
            for _ in range(rounds):
                wait(db, 1)
                shift_phase(v, -0.478)
                sync(da, db, ra, rb)
            shift_frequency(v, -20000.0)
        drive(da, square(6, 0.162))
        drive(db, square(4, 0.098))
        drive(da, square(12, 0.039), tone=v)

    return k


def test_a_kept_change_held_back_in_round_zero_keeps_its_tone_known_in_version_2():
    lowered = _kept_program(_round_zero_held_back(4))
    # The phase of the loops written out: shift_frequency(v, ...) after the
    # inner loop, whose rounds only sync db, is made where db is (56, then
    # 100), not at 53 in both rounds (#1254).
    one = [e for e in lowered.export_to_controller()["events"] if e["kind"] == "drive"]
    assert one[-1]["phase_rad"] == pytest.approx(2.518750, abs=1e-6)
    (*_, last) = _plays(lowered.export_to_controller(version=2)["events"], [])
    (tone,) = last["tones"]
    assert last["start_cycles"] == 106
    assert tone["phase_rad"] == pytest.approx(2.518750, abs=1e-6)
    assert tone["frequency_hz"] == pytest.approx(9.70006e9)


def test_a_change_held_back_in_round_zero_of_many_rounds_is_known_to_lower_and_export_alike():
    # Past the 4096 rounds a loop is walked out to, version=2 still knows the
    # tone; lower() and the export accept a controller without
    # runtime_frequency and runtime_phase alike.
    kernel = _round_zero_held_back(5000)
    one = [
        e for e in _kept_program(kernel).export_to_controller()["events"] if e["kind"] == "drive"
    ]
    lacking = _kept_program(kernel, supports=_NO_TONE_CHANGES)
    (*_, last) = _plays(lacking.export_to_controller(version=2)["events"], [])
    assert last["tones"][0]["phase_rad"] == pytest.approx(one[-1]["phase_rad"], abs=1e-9)


def _phase_shift_held_back_in_early_rounds(a, b, f: float):
    # da's long drive holds back the phase shift of its detuned tone in the
    # first rounds only: the shift turns the tone by the same amount
    # whenever it takes effect.
    da = get_drive_line(a)
    db = get_drive_line(b)
    shift_frequency(da.tone, f)
    drive(da, square(88, 0.1))
    for _ in range(100):
        shift_phase(da.tone, 0.1)
        drive(db, square(16, 0.1))
    drive(da, square(16, 0.1))


def test_a_summarized_loop_leaves_a_detuned_tone_held_back_in_its_first_rounds_at_its_phase():
    from cudaq_pulse.controller import _walk

    lowered = _kept_program(_phase_shift_held_back_in_early_rounds, values=(1e6,))
    repeats, periods = [], []
    _, summarized, *_ = _walk(lowered, True, None, True, summary=(repeats, periods))
    _, every, *_ = _walk(lowered, True, None, True)
    assert len(repeats) == 1
    want = [e for e in every if e["kind"] == "drive" and e["line"] == 0]
    got = [e for e in summarized if e["kind"] == "drive" and e["line"] == 0]
    assert got[-1]["start_cycles"] == want[-1]["start_cycles"]
    assert got[-1]["phase_rad"] is not None
    assert math.remainder(got[-1]["phase_rad"] - want[-1]["phase_rad"], 2 * math.pi) == (
        pytest.approx(0, abs=1e-9)
    )


def _phase_shift_held_back_then_retuned(hold):
    # da's drive of *hold* cycles is scheduled to end with the loop, at
    # 1584, where the last round starts: every round's phase shift of its
    # tone takes effect at 1584, the last one at its start. The retune after
    # the loop starts there too.
    def k(a, b, f: float):
        da = get_drive_line(a)
        db = get_drive_line(b)
        drive(da, square(hold, 0.1))
        for _ in range(100):
            shift_phase(da.tone, 0.1)
            drive(db, square(16, 0.1))
        shift_frequency(da.tone, f)
        drive(da, square(16, 0.1))

    return k


@pytest.mark.parametrize("hold", [8, 88])
def test_rounds_held_to_one_reach_their_last_round_starts_at_keep_the_tone_known(hold):
    # lower() and version=2 accept a controller without runtime_frequency
    # and runtime_phase alike, the last drive at the phase version=1 gives it.
    kernel = _phase_shift_held_back_then_retuned(hold)
    one = [
        e
        for e in _kept_program(kernel).export_to_controller()["events"]
        if e["kind"] == "drive" and e["line"] == 0
    ]
    lacking = _kept_program(kernel, supports=_NO_TONE_CHANGES)
    (*_, last) = [
        e for e in _plays(lacking.export_to_controller(version=2)["events"], []) if e["line"] == 0
    ]
    assert last["start_cycles"] == one[-1]["start_cycles"] == 1584
    assert math.remainder(last["tones"][0]["phase_rad"] - one[-1]["phase_rad"], 2 * math.pi) == (
        pytest.approx(0, abs=1e-9)
    )


def _tone_unknown_anywhere(lowered):
    """Whether version=2 of *lowered* has a drive or readout at an unknown
    frequency or phase."""
    return any(
        tone["phase_rad"] is None or tone["frequency_hz"] is None
        for e in _plays(lowered.export_to_controller(version=2)["events"], [])
        for tone in e["tones"]
    )


def _accepted_iff_known(kernel, values=(1e5,)):
    """lower() refuses a controller without runtime_frequency and
    runtime_phase exactly where version=2 for a full one writes a tone null; where it accepts,
    version=2 for it knows every phase too, the last drive on each line at
    the phase version=1 gives it. Returns whether it accepted."""
    full = _kept_program(kernel, values=values)
    # The drive or readout the export refuses is the first the native walk
    # leaves unknown, as lower() reads it.
    from cudaq_pulse.controller import _write_structured

    _, unknown = _write_structured(full)
    assert full._concrete().unknown_tone(False) == (unknown or [])
    try:
        lacking = _kept_program(kernel, supports=_NO_TONE_CHANGES, values=values)
    except ControllerLimitError:
        assert _tone_unknown_anywhere(full)
        return False
    assert not _tone_unknown_anywhere(full)
    assert not _tone_unknown_anywhere(lacking)
    one = {
        e["line"]: e
        for e in full.export_to_controller()["events"]
        if e["kind"] == "drive" and e["phase_rad"] is not None
    }
    two = {e["line"]: e for e in _plays(lacking.export_to_controller(version=2)["events"], [])}
    for line, want in one.items():
        assert two[line]["start_cycles"] == want["start_cycles"]
        got = two[line]["tones"][0]["phase_rad"]
        assert math.remainder(got - want["phase_rad"], 2 * math.pi) == pytest.approx(0, abs=1e-6)
    return True


def _last_drives_as_version_1(kernel):
    """lower() accepts a controller without runtime_frequency and
    runtime_phase, and
    version=2 for it gives the drives after the loop the phases version=1
    gives them."""
    assert _accepted_iff_known(kernel)
    one = [
        e for e in _kept_program(kernel).export_to_controller()["events"] if e["kind"] == "drive"
    ]
    lacking = _kept_program(kernel, supports=_NO_TONE_CHANGES)
    two = _plays(lacking.export_to_controller(version=2)["events"], [])
    for got, want in zip(two[-3:], one[-3:], strict=True):
        assert (got["line"], got["start_cycles"]) == (want["line"], want["start_cycles"])
        assert math.remainder(got["tones"][0]["phase_rad"] - want["phase_rad"], 2 * math.pi) == (
            pytest.approx(0, abs=1e-9)
        )


def _held_back_in_round_zero_of_few_rounds(a, b, f: float):
    # da's drive on db's tone holds back round 0's phase shift of db's tone
    # alone; the loop's 7 rounds are few enough for lower() to walk out.
    da = get_drive_line(a)
    db = get_drive_line(b)
    shift_frequency(da.tone, f)
    drive(db, square(4, 0.1))
    drive(db, square(12, 0.1), tone=da.tone)
    for _ in range(7):
        wait(da, 3)
        shift_phase(db.tone, 0.3)
    shift_frequency(db.tone, f)
    drive(da, square(16, 0.1))
    drive(db, square(16, 0.1))
    drive(da, square(4, 0.1), tone=db.tone)


def _held_back_in_the_first_rounds_of_a_nest(a, b, f: float):
    # A drive on da at db's tone holds back the phase shifts of da's tone in
    # the first rounds of a nest of 64 rounds of 2.
    da = get_drive_line(a)
    db = get_drive_line(b)
    shift_frequency(db.tone, f)
    drive(da, square(12, 0.1))
    drive(da, square(20, 0.1), tone=db.tone)
    for _ in range(64):
        shift_phase(da.tone, 0.3)
        for _ in range(2):
            shift_phase(da.tone, 0.1)
            wait(db, 8)
    shift_frequency(da.tone, f)
    drive(da, square(16, 0.1))
    drive(db, square(16, 0.1))
    drive(da, square(4, 0.1), tone=db.tone)


@pytest.mark.parametrize(
    "kernel", [_held_back_in_round_zero_of_few_rounds, _held_back_in_the_first_rounds_of_a_nest]
)
def test_rounds_lower_walks_out_leave_version_2_knowing_the_tone(kernel):
    # lower() walks these loops out and knows the tone after them; version=2
    # left its phase null and so refused the controller lower() accepted.
    _last_drives_as_version_1(kernel)


def _phase_set_rounds_held_to_one_reach(a, b, f: float):
    # Every round's changes of db's tone are held back to the end of db's
    # drive, scheduled to end with the loop; the body sets a phase, so the
    # export walks its rounds 0 to 2 before rolling it from round 0.
    da = get_drive_line(a)
    db = get_drive_line(b)
    shift_frequency(da.tone, f)
    drive(db, square(200, 0.1))
    for _ in range(300):
        shift_phase(db.tone, 0.3)
        wait(da, 8)
        shift_phase(db.tone, 0.3)
        set_phase(db.tone, -1.1)
    set_frequency(db.tone, 5.05e9)
    drive(da, square(16, 0.1))
    drive(db, square(16, 0.1))
    drive(da, square(4, 0.1), tone=db.tone)


def _phase_set_rounds_around_a_loop_held_in_its_first_rounds(a, b, f: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    shift_frequency(db.tone, f)
    drive(da, square(24, 0.1), tone=db.tone)
    drive(db, square(16, 0.1), tone=da.tone)
    for _ in range(100):
        for _ in range(65):
            shift_phase(da.tone, -0.7)
        wait(da, 8)
        set_phase(db.tone, -1.1)
    shift_frequency(da.tone, f)
    drive(da, square(16, 0.1))
    drive(db, square(16, 0.1))
    drive(da, square(4, 0.1), tone=db.tone)


@pytest.mark.parametrize(
    "kernel",
    [_phase_set_rounds_held_to_one_reach, _phase_set_rounds_around_a_loop_held_in_its_first_rounds],
)
def test_rounds_rolled_from_round_one_or_back_from_it_keep_the_tone_known(kernel):
    # A loop the export first rolls from round 1, then from round 0: the
    # rounds it walked past round 1 count once, as lower()'s summary counts
    # them, and the tone stays known.
    _last_drives_as_version_1(kernel)


def _held_back_loop_source(seed):
    """A seeded kernel: drives that may hold back a loop's tone changes (on
    their own line or another), a loop of few or many rounds of drives,
    waits, changes and loops, then a change and a drive of each tone."""
    r = random.Random(seed)
    tones = ("da.tone", "db.tone")

    def drive_line():
        tone = r.choice(tones)
        line = r.choice(["da", "db"])
        on = "" if tone == f"{line}.tone" else f", tone={tone}"
        return f"drive({line}, square({r.choice([4, 12, 16, 20, 24, 40, 88, 200])}, 0.1){on})"

    def change():
        tone = r.choice(tones)
        return r.choice(
            [
                f"shift_phase({tone}, {r.choice([0.1, -0.7, 1.3])})",
                f"shift_phase({tone}, 0.3)",
                f"set_phase({tone}, {r.choice([0.2, -1.1])})",
                f"shift_frequency({tone}, {r.choice([5e4, -2e4])!r})",
                f"set_frequency({tone}, 5.05e9)",
            ]
        )

    def body(depth):
        out = []
        for _ in range(r.randrange(1, 5)):
            k = r.random()
            if k < 0.35:
                out.append(drive_line())
            elif k < 0.75:
                out.append(change())
            elif k < 0.85 or depth >= 2:
                out.append(f"wait({r.choice(['da', 'db'])}, {r.choice([3, 8, 13])})")
            else:
                out.append(f"for _ in range({r.choice([2, 3, 65, 70])}):")
                out += ["    " + s for s in body(depth + 1)]
        return out

    after = [
        "shift_frequency(da.tone, f)",
        "set_phase(da.tone, 0.4)",
        "shift_frequency(db.tone, f)",
        "set_frequency(db.tone, 5.05e9)",
    ]
    lines = [
        "def k(a, b, f: float):",
        "    da = get_drive_line(a)",
        "    db = get_drive_line(b)",
        f"    shift_frequency({r.choice(tones)}, f)",
    ]
    lines += ["    " + drive_line() for _ in range(r.randrange(0, 3))]
    lines.append(f"    for _ in range({r.choice([3, 7, 64, 65, 66, 100, 300])}):")
    lines += ["        " + s for s in body(1)]
    lines += [
        "    " + r.choice(after),
        "    drive(da, square(16, 0.1))",
        "    drive(db, square(16, 0.1))",
        "    drive(da, square(4, 0.1), tone=db.tone)",
    ]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("part", range(24))
def test_lower_refuses_a_loop_exactly_where_version_2_writes_a_phase_null(part):
    # 6000 seeded programs, 250 per part (about 2 s each).
    for seed in range(part * 250, part * 250 + 250):
        scope = {}
        exec(compile(_held_back_loop_source(seed), f"<seed {seed}>", "exec"), scope)
        _accepted_iff_known(scope["k"])


@pytest.mark.parametrize("seed", [1775, 5769])
def test_phase_changes_held_back_otherwise_in_rounds_1_and_2_split_the_loop(seed):
    # lower() walks every round of these and knows the tone after the loop:
    # rounds 1 and 2 hold back a phase change of it otherwise. version=2
    # splits the loop there as it does for a timed change, and knows the
    # tone too.
    scope = {}
    exec(compile(_held_back_loop_source(seed), f"<seed {seed}>", "exec"), scope)
    _last_drives_as_version_1(scope["k"])


def _with_outer_rounds(seed, rounds):
    """The kernel of *seed* (``_held_back_loop_source``) with its outer
    loop raised to *rounds* rounds."""
    lines = _held_back_loop_source(seed).split("\n")
    at = next(i for i, line in enumerate(lines) if line.startswith("    for _ in range("))
    lines[at] = f"    for _ in range({rounds}):"
    scope = {}
    exec(compile("\n".join(lines), f"<seed {seed}, {rounds} rounds>", "exec"), scope)  # noqa: S102
    return scope["k"]


def _export_refusal(lowered):
    """What export_to_controller(version=2) of *lowered* says to a
    controller without runtime_frequency and runtime_phase: None where it
    knows every tone."""
    from cudaq_pulse.controller import _unknown_tone_texts, _write_structured

    _, unknown = _write_structured(lowered)
    return None if unknown is None else _unknown_tone_texts(unknown, (), False)


def _lowered_as_version_2_knows(kernel):
    """A controller with runtime_frequency and runtime_phase lowers
    *kernel*; lower() refuses one without them exactly where version=2
    writes a tone null, with what the export says. Returns whether it
    accepted."""
    full = _kept_program(kernel)
    said = _export_refusal(full)
    assert (said is not None) == _tone_unknown_anywhere(full)
    if said is None:
        lacking = _kept_program(kernel, supports=_NO_TONE_CHANGES)
        assert not _tone_unknown_anywhere(lacking)
        assert _export_refusal(lacking) is None
        return True
    with pytest.raises(ControllerLimitError) as refused:
        _kept_program(kernel, supports=_NO_TONE_CHANGES)
    assert said
    for text in said:
        assert text in str(refused.value)
    return False


@pytest.mark.parametrize("rounds", [5000, 10**5])
@pytest.mark.parametrize("seed", [1775, 5769])
def test_lower_refuses_where_version_2_writes_a_null_past_the_rounds_it_walks_out(seed, rounds):
    # More rounds than the export walks out (4096) of a loop that holds back
    # phase changes otherwise from round to round: lower() takes the
    # export's verdict.
    _lowered_as_version_2_knows(_with_outer_rounds(seed, rounds))


def _held_back_by_a_long_drive(a, b, f: float):
    # db's drive on da's tone holds back every phase shift of the loop.
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(db, square(200000, 0.1), tone=da.tone)
    for _ in range(5000):
        for _ in range(2):
            shift_phase(da.tone, 0.3)
            wait(da, 13)
    shift_frequency(da.tone, f)
    drive(da, square(16, 0.1))


def test_lower_refuses_as_the_export_does_a_nest_held_back_by_a_long_drive():
    _lowered_as_version_2_knows(_held_back_by_a_long_drive)


def test_a_controller_with_run_time_tones_lowers_1e8_rounds_held_back_otherwise():
    # Seed 1775 at 10**8 rounds is refused by the check on any controller
    # ("plays more than 4194304 events"): its rounds differ from one to the
    # next.
    lowered = _kept_program(_with_outer_rounds(5769, 10**8))
    events = lowered.export_to_controller(version=2)["events"]
    assert len(events) < 1000


def _split_once(a, b, f: float):
    # Seed 5769: rounds 1 and 2 hold back db's phase shifts otherwise; the
    # shift of db's frequency after the loop reads the tone the loop left.
    da = get_drive_line(a)
    db = get_drive_line(b)
    shift_frequency(da.tone, f)
    drive(da, square(4, 0.1), tone=db.tone)
    drive(da, square(24, 0.1))
    for _ in range(65):
        shift_phase(db.tone, 0.3)
        shift_phase(da.tone, 0.1)
        wait(db, 13)
    shift_frequency(db.tone, f)
    drive(da, square(16, 0.1))
    drive(db, square(16, 0.1))
    drive(da, square(4, 0.1), tone=db.tone)


def _loops(events):
    return [e for e in events if e["kind"] == "loop"]


def _walks_to_choose(module):
    """How many rolled walks *module* makes to choose how the export walks,
    what it kept dropped first."""
    module.rolled_record_limit(module.rolled_record_limit())
    before = module.rolled_walks()
    module.unknown_tone(False)
    return module.rolled_walks() - before


def _drives_by_place(lowered):
    return {
        (e["line"], e["start_cycles"]): e["phase_rad"]
        for e in lowered.export_to_controller()["events"]
        if e["kind"] == "drive"
    }


def _kept_as_written_out(kernel):
    """Whether every drive of *kernel*, its loops kept, has the phase it has
    with every loop written out."""
    kept = _drives_by_place(_kept_program(kernel))
    written = _drives_by_place(_kept_program(kernel, threshold=10**7))
    return kept.keys() == written.keys() and all(
        kept[k] is not None
        and abs(math.remainder(kept[k] - written[k], 2 * math.pi)) < 1e-9
        for k in written
    )


def test_a_loop_whose_changes_wait_for_their_line_is_walked_once():
    # Each of db's phase shifts waits for db's line in every round, so the
    # rounds of the kept loop are alike and one walk knows every tone: the
    # phases are the ones the loop written out gives.
    assert _kept_as_written_out(_split_once)
    lowered = _kept_program(_split_once)
    module = lowered._concrete()
    assert _walks_to_choose(module) == 1
    assert not module.rolled_again(False)
    for _ in range(3):
        before = module.rolled_walks()
        lowered.export_to_controller(version=2)
        assert module.rolled_walks() - before == 1
    assert module.unknown_tone(False) == []
    # No record limit makes a tone unknown: there is no walk again to drop.
    limit = module.rolled_record_limit()
    try:
        module.rolled_record_limit(0)
        assert not module.rolled_again(False)
        assert module.unknown_tone(False) == []
        assert not _tone_unknown_anywhere(lowered)
    finally:
        module.rolled_record_limit(limit)
    # A controller without runtime_frequency and runtime_phase lowers it.
    lacking = _kept_program(_split_once, supports=_NO_TONE_CHANGES)
    assert not lacking._concrete().rolled_again(False)
    assert not _tone_unknown_anywhere(lacking)


def _unknown_pulses(events):
    return sum(
        tone["phase_rad"] is None or tone["frequency_hz"] is None
        for e in _plays(events, [])
        for tone in e["tones"]
    )


@pytest.mark.parametrize("rounds", [65, 5000, 10**5])
@pytest.mark.parametrize("seed", [1775, 5769])
def test_a_walk_again_is_kept_only_where_it_leaves_fewer_tones_unknown(seed, rounds):
    # The first walk alone, at a record limit no walk again keeps to, and
    # the walk again where it leaves fewer drives at an unknown tone.
    lowered = _kept_program(_with_outer_rounds(seed, rounds))
    module = lowered._concrete()
    limit = module.rolled_record_limit()
    try:
        module.rolled_record_limit(0)
        first = _unknown_pulses(lowered.export_to_controller(version=2)["events"])
    finally:
        module.rolled_record_limit(limit)
    walks = _walks_to_choose(module)
    chosen = _unknown_pulses(lowered.export_to_controller(version=2)["events"])
    if module.rolled_again(False):
        assert walks == 2
        assert chosen < first
    else:
        assert chosen == first


@pytest.fixture
def first_limit():
    """Sets the records a first rolled walk holds before it is too long to
    tell, for every module, restored afterwards."""
    module = _kept_program(_split_once)._concrete()
    kept = module.rolled_first_limit()
    yield module.rolled_first_limit
    module.rolled_first_limit(kept)


@pytest.fixture
def write_out_limit():
    """Sets the most records a loop written out for the export holds, for
    every module, restored afterwards."""
    module = _kept_program(_split_once)._concrete()
    kept = module.rolled_write_out_limit()
    yield module.rolled_write_out_limit
    module.rolled_write_out_limit(kept)


def _exported_after(lowered, check_first):
    """export_to_controller(version=2) of *lowered*, what the module kept
    dropped first, with the check's walk (unknown_tone) before it where
    *check_first*: its events or its refusal, and whether it walked again."""
    module = lowered._concrete()
    module.rolled_record_limit(module.rolled_record_limit())
    if check_first:
        module.unknown_tone(False)
    try:
        events = lowered.export_to_controller(version=2)["events"]
    except ValueError as refused:
        return str(refused), module.rolled_again(False)
    return events, module.rolled_again(False)


def test_the_export_walks_alike_whether_or_not_a_check_walked_first(write_out_limit):
    # The export exports what it would alone, whichever of the export and
    # the check's walk (unknown_tone) comes first, at a write-out limit
    # below the rounds.
    default = write_out_limit()
    for seed in (1775, 3756, 5769):
        write_out_limit(default)
        lowered = _kept_program(_with_outer_rounds(seed, 5000))
        walked_again = lowered._concrete().rolled_again(False)
        write_out_limit(100)
        alone = _exported_after(lowered, False)
        assert _exported_after(lowered, True) == alone
        # Its changes wait for their lines in every round: one walk knows
        # every tone.
        assert not walked_again
        assert not alone[1]


def _changed_in_a_measured_if(a, b, f: float):
    # A tone's phase shifted in an arm of a measured if (computed at run
    # time), then set: every drive's tone is known.
    da = get_drive_line(a)
    ra = get_readout_line(a)
    v = da.tones[(0, 2)]
    shift_frequency(da.tone, f)
    m = readout(ra, square(10, 0.05))
    if m:
        shift_phase(v, 0.5)
    set_phase(v, 0.25)
    drive(da, square(10, 0.05), tone=v)
    for _ in range(300):
        drive(da, square(10, 0.05))
        wait(da, 3)


def test_lower_refuses_a_program_computed_at_run_time_too_long_to_tell(first_limit):
    _kept_program(_changed_in_a_measured_if, supports=_NO_TONE_CHANGES)
    first_limit(0)
    full = _kept_program(_changed_in_a_measured_if)
    # Too long to tell, neither a tone's frequency nor its phase is known.
    assert full._concrete().unknown_tone(False) == [
        ("runtime_frequency", "", -1, None),
        ("runtime_phase", "", -1, None),
    ]
    # The check plays such a program out without its length limit: too long
    # for the walk to tell its tones, it is refused without both.
    with pytest.raises(ControllerLimitError) as refused:
        _kept_program(_changed_in_a_measured_if, supports=_NO_TONE_CHANGES)
    assert (
        "too many records to tell which tones it knows before it runs, so it is refused "
        "unless the controller supports both 'runtime_frequency' and 'runtime_phase'; the "
        "controller does not support 'runtime_frequency' and 'runtime_phase'"
    ) in str(refused.value)
    # A controller that lacks one of them is told so.
    for lacking, other in (
        ("runtime_frequency", "runtime_phase"),
        ("runtime_phase", "runtime_frequency"),
    ):
        with pytest.raises(ControllerLimitError) as refused:
            _kept_program(_changed_in_a_measured_if, supports=[*_NO_TONE_CHANGES, other])
        assert (
            "unless the controller supports both 'runtime_frequency' and 'runtime_phase'; the "
            f"controller does not support '{lacking}'; give its loops fewer rounds"
        ) in str(refused.value)


def test_lower_leaves_a_program_too_long_to_tell_to_the_check(first_limit):
    first_limit(5)
    lacking = _kept_program(_split_once, supports=_NO_TONE_CHANGES)
    with pytest.raises(OverflowError):
        lacking._concrete().unknown_tone(False)


@pytest.mark.parametrize("export_first", [True, False])
def test_a_walk_too_long_to_tell_is_so_whichever_walk_comes_first(first_limit, export_first):
    lowered = _kept_program(_split_once)
    module = lowered._concrete()
    first_limit(5)
    if export_first:
        lowered.export_to_controller(version=2)
    for _ in range(2):
        with pytest.raises(OverflowError):
            module.unknown_tone(False)
        lowered.export_to_controller(version=2)
    first_limit(10**9)
    assert module.unknown_tone(False) == []


def _pinned_before_the_if(a, b, f: float):
    # As _split_once, but a drive on db pins db's tone after the loop; a
    # measured if then drives da on db's tone in one arm, which leaves the
    # tone at a reach that depends on the arm, before db's frequency shift.
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    shift_frequency(da.tone, f)
    drive(da, square(4, 0.1), tone=db.tone)
    drive(da, square(24, 0.1))
    for _ in range(65):
        shift_phase(db.tone, 0.3)
        shift_phase(da.tone, 0.1)
        wait(db, 13)
    drive(db, square(8, 0.1))
    m = readout(ra, square(20, 0.05))
    if m:
        drive(da, square(400, 0.1), tone=db.tone)
    shift_frequency(db.tone, f)
    drive(da, square(16, 0.1))
    drive(db, square(16, 0.1))
    drive(da, square(4, 0.1), tone=db.tone)


def test_a_tone_known_again_after_a_loose_loop_does_not_walk_it_again():
    # The drive on db leaves db's tone at a known reach: whatever the if
    # leaves unknown, the loop is not walked again and stays one loop.
    lowered = _kept_program(_pinned_before_the_if)
    module = lowered._concrete()
    assert _walks_to_choose(module) == 1
    assert len(_loops(lowered.export_to_controller(version=2)["events"])) == 1


def _two_loose_loops(read):
    # Two loops as _split_once's, db's tone pinned by a drive between them;
    # with *read*, db's frequency shift after the second reads the tone it
    # left.
    def k(a, b, f: float):
        da = get_drive_line(a)
        db = get_drive_line(b)
        shift_frequency(da.tone, f)
        drive(da, square(4, 0.1), tone=db.tone)
        drive(da, square(24, 0.1))
        for _ in range(65):
            shift_phase(db.tone, 0.3)
            shift_phase(da.tone, 0.1)
            wait(db, 13)
        drive(db, square(8, 0.1))
        drive(da, square(4, 0.1), tone=db.tone)
        drive(da, square(24, 0.1))
        for _ in range(65):
            shift_phase(db.tone, 0.3)
            shift_phase(da.tone, 0.1)
            wait(db, 13)
        if read:
            shift_frequency(db.tone, f)
        drive(da, square(16, 0.1))
        drive(db, square(16, 0.1))
        drive(da, square(4, 0.1), tone=db.tone)

    return k


def test_a_read_after_two_loops_leaves_the_first_as_it_was():
    # The drive on db between the loops leaves db's tone known after the
    # first; each loop's changes wait for db's line in every round, so
    # neither is walked again and the phases are the loops' written out.
    for read in (True, False):
        assert _kept_as_written_out(_two_loose_loops(read))
    lowered = _kept_program(_two_loose_loops(True))
    assert not lowered._concrete().rolled_again(False)
    read = lowered.export_to_controller(version=2)["events"]
    unread = _kept_program(_two_loose_loops(False)).export_to_controller(version=2)["events"]
    assert _loops(read)[0] == _loops(unread)[0]


def test_format_2_names_the_symbols_of_a_loop_of_runtime_qudits_walked_once():
    def k(a: pulse.Qudit, b: pulse.Qudit, f: float):
        da = get_drive_line(a)
        db = get_drive_line(b)
        shift_frequency(da.tone, f)
        drive(da, square(4, 0.1), tone=db.tone)
        drive(da, square(24, 0.1))
        for _ in range(65):
            shift_phase(db.tone, 0.3)
            shift_phase(da.tone, 0.1)
            wait(db, 13)
        shift_frequency(db.tone, f)
        drive(da, square(16, 0.1))
        drive(db, square(16, 0.1))
        drive(da, square(4, 0.1), tone=db.tone)

    lowered = _kept_program(k)
    assert lowered._role is not None
    assert not lowered._concrete().rolled_again(False)
    program = lowered.export_to_controller(version=2)
    assert any("symbols" in e for e in _plays(program["events"], []))
    assert not _tone_unknown_anywhere(lowered)
    # As the same kernel without runtime qudits.
    static = _kept_program(_split_once).export_to_controller(version=2)["events"]
    assert [e.get("trips") for e in _loops(program["events"])] == [
        e.get("trips") for e in _loops(static)
    ]


def test_a_kept_loop_that_sets_a_phase_then_retunes_starts_from_round_2():
    # Round 1's drive reads the phase set in round 0 at round 0's starting
    # frequency; from round 2 on every drive reads 0.5.
    def k(a, b, f: float):
        d = get_drive_line(a)
        shift_frequency(d.tone, f)
        for _ in range(4):
            drive(d, square(10, 0.1))
            set_phase(d.tone, 0.5)
            wait(d, 8)
            set_frequency(d.tone, 5.05e9)
            wait(d, 12)
        drive(d, square(10, 0.1))

    lowered = _kept_program(k)
    one = [e["phase_rad"] for e in lowered.export_to_controller()["events"] if e["kind"] == "drive"]
    assert one[2:] == [pytest.approx(0.5)] * 3
    events = lowered.export_to_controller(version=2)["events"]
    (loop,) = [e for e in events if e["kind"] == "loop"]
    assert (loop["first_iteration"], loop["trips"]) == (2, 2)
    (play,) = _plays(loop["body"], [])
    assert play["tones"][0]["phase_rad"] == pytest.approx(0.5)
    assert play["tones"][0]["phase_step_rad"] == [pytest.approx(0.0, abs=1e-12)]


@pulse.kernel(unroll_threshold=0)
def turned_on_a_one(q, theta: float):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(4):
        s = readout(r, square(20, 0.05))
        sync(d, r)
        if s:
            shift_phase(d.tone, theta)
        drive(d, square(20, 0.1))


def test_a_tone_change_in_a_measured_if_still_needs_runtime_phase():
    # After k rounds the phase is theta times the number of 1s read: known
    # only while the QPU runs.
    qpu = _qpu(
        pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=_NO_TONE_CHANGES)
    )
    with pytest.raises(ControllerLimitError, match="at cycle 20 needs 'runtime_phase'"):
        pulse.compile(turned_on_a_one, quantum_system=qpu).lower(qpu.qudits[0], 0.5)


# The capabilities in the order the frozen controller exports listed them,
# before the run-time tone capability became two.
_EXPORTED_BEFORE = (
    "play",
    "readout",
    "wait",
    "sync",
    "call",
    "answer",
    "branch",
    "runtime_frame_update",
    "forward_outcome",
    "loop",
)
_HALVES = (pulse.Capability.RUNTIME_FREQUENCY, pulse.Capability.RUNTIME_PHASE)


def _exports(controller):
    """The controller as /2 and /1 export it, as bytes, for a program on it."""
    qpu = _qpu(dataclasses.replace(controller, drive_lines=[0, 1], readout_lines=[0, 1]))
    lowered = pulse.compile(plays, quantum_system=qpu).lower(qpu.qudits[0])
    two = lowered.export_to_controller(version=2)["controller"]
    one = lowered.export_to_controller(version=1)["limits"]
    return json.dumps(two, sort_keys=False), json.dumps(one, sort_keys=False), two, one


def test_the_reference_controller_exports_the_capabilities_it_always_did():
    box = pulse.controller("reference.controller")
    assert [str(c) for c in box.supports][7:9] == ["runtime_frequency", "runtime_phase"]
    # A system file holds the two words; the exports hold the one, in its place.
    assert box.as_dict()["supports"][7:9] == ["runtime_frequency", "runtime_phase"]
    two_bytes, one_bytes, two, one = _exports(box)
    assert two["supports"] == one["supports"] == list(_EXPORTED_BEFORE)
    for exported, text in ((two, two_bytes), (one, one_bytes)):
        before = {**exported, "supports": list(_EXPORTED_BEFORE)}
        assert text == json.dumps(before)


@pytest.mark.parametrize("seed", range(2))
def test_every_supports_list_exports_the_bytes_it_did_before_the_split(seed):
    # Each list a controller of the tests gives: every capability but some,
    # in the enum's order or shuffled, with both run-time tone halves or
    # neither. Its exports are the lists the frozen format had: the halves
    # as the one word, where the first of them is.
    rng = np.random.default_rng(seed)
    capabilities = list(pulse.Capability)
    for _ in range(25):
        # play stays: the program the exports are of drives a pulse.
        kept = [
            c
            for c in capabilities
            if c not in _HALVES and (c == pulse.Capability.PLAY or rng.random() < 0.7)
        ]
        if rng.random() < 0.5:
            at = int(rng.integers(0, len(kept) + 1))
            kept[at:at] = list(_HALVES) if rng.random() < 0.5 else list(_HALVES[::-1])
        if rng.random() < 0.5:
            rng.shuffle(kept)
        before = []
        for c in kept:
            if c in _HALVES:
                if "runtime_frame_update" not in before:
                    before.append("runtime_frame_update")
            else:
                before.append(str(c))
        two_bytes, one_bytes, two, one = _exports(pulse.Controller(supports=kept))
        assert two["supports"] == one["supports"] == before
        assert two_bytes == json.dumps({**two, "supports": before})
        assert one_bytes == json.dumps({**one, "supports": before})


@pytest.mark.parametrize("half", _HALVES)
def test_a_controller_with_one_run_time_tone_half_is_refused_for_export(half):
    other = next(c for c in _HALVES if c != half)
    others = [c for c in pulse.Capability if c != other]
    qpu = _qpu(pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=others))
    lowered = pulse.compile(plays, quantum_system=qpu).lower(qpu.qudits[0])
    message = (
        f"the controller supports '{half}' but not '{other}', which a controller export cannot "
        "say: it lists the two as one capability, 'runtime_frame_update'; support both or "
        "neither to export the program"
    )
    for version in (1, 2):
        with pytest.raises(pulse.UnsupportedError) as info:
            lowered.export_to_controller(version=version)
        assert str(info.value) == message


@pulse.kernel(unroll_threshold=0)
def two_loops(q: pulse.Qudit, r: pulse.Qudit):
    d = get_drive_line(q)
    e = get_drive_line(r)
    for _ in range(30):
        drive(d, square(20, 0.1))
        drive(d, square(20, 0.2))
    for _ in range(10):
        drive(e, square(20, 0.1))


def test_a_controller_without_loop_gets_its_loops_unrolled_for_it_only():
    no_loop = [c for c in pulse.Capability if c != "loop"]
    a, b = _two_boxes(max_pulses=4)
    a = pulse.Controller(drive_lines=[0, 1], model="box.a", max_pulses=4, supports=no_loop)
    qpu = _qpu(a, b)
    # Without loop, box.a plays all 60 drives of its loop, naming it; box.b
    # holds its loop's body once.
    with pytest.raises(ControllerLimitError) as raised:
        pulse.compile(two_loops, quantum_system=qpu).lower(qpu.qudits[0], qpu.qudits[2])
    text = str(raised.value)
    assert "controllers[0] (box.a): 60 drives and readouts" in text
    assert "the loop of 30 iterations from cycle 0 plays 58 more" in text
    assert "box.b" not in text
    # Unrolling adds pulses, not waveforms: memory for one shape fits either way.
    for supports in (None, no_loop):
        held = pulse.Controller(drive_lines=[0, 1], waveform_memory_samples=20, supports=supports)
        qpu = _qpu(held, b)
        pulse.compile(two_loops, quantum_system=qpu).lower(qpu.qudits[0], qpu.qudits[2])
    # With loop, a body over max_pulses is counted once and still fails.
    small = pulse.Controller(drive_lines=[0, 1], model="box.a", max_pulses=1)
    qpu = _qpu(small, b)
    with pytest.raises(ControllerLimitError, match="body counted once; the controller holds"):
        pulse.compile(two_loops, quantum_system=qpu).lower(qpu.qudits[0], qpu.qudits[2])
    # A controller without loop counts every iteration of both loops.
    machine = ControlSystem(controllers=[Controller(max_pulses=60, supports=no_loop)])
    with pytest.raises(ControllerLimitError) as raised:
        pulse.compile(two_loops, control_system=machine).lower(*qpu.qudits[:2])
    text = str(raised.value)
    assert "70 drives and readouts; the controller plays at most 60" in text
    assert text.endswith(
        "the loop of 30 iterations from cycle 0 plays 58 more; "
        "the loop of 10 iterations from cycle 1000 plays 9 more"
    )


def test_a_call_sends_and_answers_only_controllers_its_link_reaches():
    a, b = _two_boxes()
    qpu = _qpu(a, b, links={"feedback": pulse.Link(controllers=[a])})
    compiled = pulse.compile(corrected, quantum_system=qpu)
    compiled.lower(qpu.qudits[0], qpu.qudits[1])
    with pytest.raises(ControllerLimitError) as raised:
        compiled.lower(qpu.qudits[2], qpu.qudits[0])
    assert "over link 'feedback' sends the measurements of controllers[1] (box.b)" in str(
        raised.value
    )
    with pytest.raises(ControllerLimitError, match="answers controllers\\[1\\]"):
        compiled.lower(qpu.qudits[0], qpu.qudits[2])


def _answered_rounds(n):
    # Each round's shots branch on the answer about the round before's.
    @pulse.kernel(unroll_threshold=10**9)
    def rounds(q, r):
        ro = get_readout_line(q)
        d = get_drive_line(r)
        bits = [readout(ro, square(20, 0.05)) for _ in range(n)]
        for _ in range(4):
            fix = flip.submit(bits).result()
            bits = []
            for _ in range(n):
                if fix[0]:
                    drive(d, square(16, 0.1))
                bits.append(readout(ro, square(20, 0.05)))

    return rounds


def _two_box_qpu():
    return _qpu(*_two_boxes(peer_latency_cycles={0: 12}), links={"feedback": Link(slot_bytes=4096)})


@pytest.mark.slow
@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp"])
def test_rounds_on_two_controllers_that_branch_on_an_answer_schedule_in_linear_time(schedule):
    # The answer reaches the drive's controller apart from the readouts it
    # comes from; the time, native, is of whole compiles (a program lowers
    # once, so lowering it again would time nothing).
    qpu = _two_box_qpu()
    runs = {}
    for n in (100, 1600):
        kernel = _answered_rounds(n)
        runs[n] = lambda kernel=kernel: pulse.compile(
            kernel, quantum_system=qpu, schedule=schedule
        ).lower(qpu.qudits[0], qpu.qudits[2])
    timings = native_seconds_each(runs, repeats=3)
    # 16x the shots: 16x the time when linear, 256x when quadratic. 1600
    # shots outgrow a shared runner's caches, which can take it past 64x.
    assert timings[1600] < 128 * timings[100], timings


@pulse.kernel
def answered_before_a_loop(q, r):
    ro = get_readout_line(q)
    d = get_drive_line(r)
    fix = flip.submit([readout(ro, square(20, 0.05)), readout(ro, square(30, 0.05))]).result()
    for _ in range(6):
        if fix[0]:
            drive(d, square(16, 0.1))
        wait(d, 40)


@pulse.kernel
def answered_in_each_iteration(q, r):
    ro = get_readout_line(q)
    d = get_drive_line(r)
    for _ in range(6):
        fix = flip.submit([readout(ro, square(20, 0.05)), readout(ro, square(30, 0.05))]).result()
        if fix[0]:
            drive(d, square(16, 0.1))
        drive(d, square(8, 0.1))


def _controller_events(kernel, qpu, schedule):
    lowered = pulse.compile(kernel, quantum_system=qpu, schedule=schedule).lower(
        qpu.qudits[0], qpu.qudits[2]
    )
    return lowered, [
        [
            (e["kind"], e["start_cycles"], e["duration_cycles"], len(e["conditions"]))
            for e in lowered.export_to_controller(controller=c)["events"]
        ]
        for c in (0, 1)
    ]


def test_the_exports_of_a_programs_parts_scan_for_the_takers_of_its_answers_once(monkeypatch):
    """Which controllers take each answer is found by a scan of the program's
    events. The parts of a program on several controllers are made from one,
    and the check of the whole system, which needs the same of the same
    events, reads that one. A check of events the scan was not made from,
    such as copies of them, scans those."""
    from cudaq_pulse import _system, controller

    scanned_lists: list[object] = []
    scan = _system._takers

    def counting(events, owners):
        scanned_lists.append(events)
        return scan(events, owners)

    monkeypatch.setattr(_system, "_takers", counting)
    every = list(pulse.Capability)
    link = {"feedback": Link(slot_bytes=4096)}

    def exported(*boxes):
        qpu = _qpu(*boxes, links=link)
        lowered = pulse.compile(answered_in_each_iteration, quantum_system=qpu).lower(
            qpu.qudits[0], qpu.qudits[2]
        )
        del scanned_lists[:]
        programs = [lowered.export_to_controller(controller=c) for c in (0, 1)]
        assert any(e["kind"] == "answer" for e in programs[1]["events"])
        return lowered, programs, len(scanned_lists)

    # Nothing in this system's check asks who takes an answer.
    _, plain, scans = exported(*_two_boxes(peer_latency_cycles={0: 12}))
    assert scans == 1
    # A controller that states what it supports is checked for "answer".
    lowered, checked, scans = exported(*_two_boxes(peer_latency_cycles={0: 12}, supports=every))
    assert scans == 1
    assert [p["events"] for p in checked] == [p["events"] for p in plain]

    # The scan serves a check of the list it was made from, and no other.
    system = lowered.options.machine._system
    lines, events, *_ = controller._walk(lowered, slots=None)
    owners, _ = system._owners(lines)
    _, found = system._parts(events, owners)
    assert found[0] is events and found[1] == owners and found[2] == scan(events, owners)
    del scanned_lists[:]
    args = (None, (), (), True, None, None)
    assert system._violations(lowered, lines, events, *args, found) == []
    assert scanned_lists == []
    copies = [dict(event) for event in events]
    assert system._violations(lowered, lines, copies, *args, found) == []
    assert len(scanned_lists) == 1 and scanned_lists[0] is copies
    # Nor the same events with another controller for a line.
    moved = (events, [1 - owner for owner in owners], found[2])
    assert moved[1] != owners
    system._violations(lowered, lines, events, *args, moved)
    assert len(scanned_lists) == 2 and scanned_lists[1] is events
    assert system._violations(lowered, lines, events, *args) == []
    assert len(scanned_lists) == 3 and scanned_lists[2] is events


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
@pytest.mark.parametrize("kernel", [answered_before_a_loop, answered_in_each_iteration])
def test_a_rolled_loop_on_two_controllers_that_branches_on_an_answer_schedules_as_unrolled(
    kernel, schedule
):
    # The bounds of each iteration's branches on the answer reach the
    # readouts it comes from, as when every iteration is written out.
    qpu = _two_box_qpu()
    _, events = _controller_events(kernel, qpu, schedule)
    unrolled = pulse.kernel(unroll_threshold=10**9)(kernel.__wrapped__)
    assert events == _controller_events(unrolled, qpu, schedule)[1]


def test_runtime_qudits_are_checked_against_the_wiring_per_call():
    @pulse.kernel
    def pulse_one(q: pulse.Qudit):
        d = get_drive_line(q)
        drive(d, square(20, 0.1))

    qpu = _qpu(*_two_boxes(), layout=range(6))
    compiled = pulse.compile(pulse_one, quantum_system=qpu)
    compiled(qpu.qudits[3])
    with pytest.raises(ControllerLimitError, match="qudit 5\\) is on no controller"):
        compiled(qpu.qudits[5])


# ── System files ─────────────────────────────────────────────────────────────


def _round_trip(qpu):
    data = qpu.as_dict()
    assert data["format"] == "cudaq-pulse.system/1"
    assert data["written_by"].startswith("cudaq-pulse ")
    back = pulse.QuantumSystem.from_dict(json.loads(json.dumps(data)))
    assert back == qpu and back.fingerprint == qpu.fingerprint
    assert back.as_dict() == data
    return data


def test_a_qpu_round_trips_through_its_system_file():
    a, b = _two_boxes(
        peer_latency_cycles={0: 12}, supports=["play", "readout", "sync"], backend="toy"
    )
    qpu = _qpu(
        a, b, links={"feedback": pulse.Link(fixed_ns=40.0, controllers=[b])}, layout=range(6)
    )
    data = _round_trip(qpu)
    assert data["name"] == TRANSMON_SURFACE17 and data["calibration"] == "transmon_surface17"
    system = data["control_system"]
    assert system["links"]["feedback"]["controllers"] == [1]
    assert system["controllers"][1]["peer_latency_cycles"] == {"0": 12}
    assert system["controllers"][1]["supports"] == ["play", "readout", "sync"]


def test_a_calibration_that_is_not_shipped_is_written_with_its_data(tmp_path):
    from cudaq_pulse.quantum_systems import Calibration
    from cudaq_pulse.quantum_systems.calibration import _shipped_file

    lab = tmp_path / "lab.json"
    with open(_shipped_file(TRANSMON_SURFACE17)) as shipped:
        lab.write_text(shipped.read())
    values = json.loads(lab.read_text())
    for qpu in (
        pulse.quantum_system(TRANSMON_SURFACE17, calibration=str(lab)),
        pulse.quantum_system(TRANSMON_SURFACE17, calibration=Calibration(values, name="lab")),
        pulse.QuantumSystem.from_dict({"name": TRANSMON_SURFACE17, "calibration": values}),
    ):
        assert _round_trip(qpu)["calibration"] == values


def test_a_qudit_s_drive_and_readout_round_trip_through_the_system_file():
    readout = DispersiveReadout(
        frequency_hz=7.1e9, linewidth_hz=1e6, confusion=[[1, 0], [0.02, 0.98]]
    )
    qudits = {
        0: PhysicalQudit(
            0,
            5.0e9,
            50.0,
            30.0,
            anharmonicity_hz=-2e8,
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=0.3),
            readout=readout,
        ),
        1: PhysicalQudit(1, 5.1e9, 50.0, 30.0, anharmonicity_hz=-2e8),
    }
    dev = pulse.quantum_system(name="ro", qudits=qudits)
    written = _round_trip(dev)["qudits"]
    assert written[0]["readout"]["kind"] == "dispersive"
    assert written[0]["readout"]["frequency_hz"] == 7.1e9
    assert written[0]["drive"] == {"kind": "microwave", "amplitude_scale_rad_per_ns": 0.3}
    assert written[1]["readout"] is None and written[1]["drive"] is None
    other = PhysicalQudit(
        0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2e8, readout=readout.replace(linewidth_hz=2e6)
    )
    moved = pulse.quantum_system(name="ro", qudits={**qudits, 0: other})
    assert moved.fingerprint != dev.fingerprint


def test_a_system_file_holds_a_drive_of_no_stated_modality():
    drive = pulse.quantum_systems.Drive(amplitude_scale_rad_per_ns=0.3)
    qudits = {0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2e8, drive=drive)}
    dev = pulse.quantum_system(name="plain", qudits=qudits)
    written = dev.as_dict()["qudits"][0]["drive"]
    assert written == {"kind": "drive", "amplitude_scale_rad_per_ns": 0.3}
    back = pulse.QuantumSystem.from_dict(json.loads(json.dumps(dev.as_dict())))
    assert back.physical_qudits[0].drive == drive and back.fingerprint == dev.fingerprint
    microwave = qudits[0].replace(drive=MicrowaveDrive(amplitude_scale_rad_per_ns=0.3))
    other = pulse.quantum_system(name="plain", qudits={0: microwave})
    assert other.fingerprint != dev.fingerprint
    # Each kind reads back as its own class, from the same scale.
    for system, kind, made in (
        (dev, "drive", pulse.quantum_systems.Drive),
        (other, "microwave", MicrowaveDrive),
    ):
        data = json.loads(json.dumps(system.as_dict()))
        assert data["qudits"][0]["drive"]["kind"] == kind
        read = pulse.QuantumSystem.from_dict(data).physical_qudits[0].drive
        assert type(read) is made and read.amplitude_scale_rad_per_ns == 0.3


def test_a_system_file_refuses_an_unknown_component_kind_or_field():
    data = pulse.quantum_system(
        name="ro", qudits={0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2e8)}
    ).as_dict()
    qudit = data["qudits"][0]
    qudit["readout"] = {"kind": "absorption"}
    qudit["drive"] = {"kind": "microwave", "amplitude_scale": 0.2}
    with pytest.raises(QuantumSystemDefinitionError) as found:
        pulse.QuantumSystem.from_dict(data)
    message = str(found.value)
    assert (
        "qudits[0].readout.kind" in message and "the kinds are dispersive, fluorescence" in message
    )
    qudit["drive"] = {"kind": "optical"}
    with pytest.raises(QuantumSystemDefinitionError, match="the kinds are microwave, drive"):
        pulse.QuantumSystem.from_dict(data)
    assert "qudits[0].drive.amplitude_scale" in message
    assert "did you mean 'amplitude_scale_rad_per_ns'" in message


def _qudit_key_example():
    system = pulse.quantum_system(
        name="x",
        qudits={
            i: PhysicalQudit(i, (5.0 + i / 10) * 1e9, 30.0, 20.0, anharmonicity_hz=-3e8)
            for i in (0, 1)
        },
    )
    return json.loads(json.dumps(system.as_dict()))


@pytest.mark.level1
def test_a_system_file_reports_a_misspelled_qudit_key_once():
    data = _qudit_key_example()
    qudit = data["qudits"][0]
    qudit["t1_uss"] = qudit.pop("t1_us")

    with pytest.raises(QuantumSystemDefinitionError) as found:
        pulse.QuantumSystem.from_dict(data)

    assert [p.path for p in found.value.problems] == ["qudits[0].t1_uss"]
    assert "did you mean 't1_us'" in found.value.problems[0].fix


@pytest.mark.level1
def test_a_system_file_reports_a_missing_qudit_key_once():
    data = _qudit_key_example()
    del data["qudits"][0]["t1_us"]

    with pytest.raises(QuantumSystemDefinitionError) as found:
        pulse.QuantumSystem.from_dict(data)

    assert [p.path for p in found.value.problems] == ["qudits[0].t1_us"]
    assert "is missing" in found.value.problems[0].message
    assert "microseconds" in found.value.problems[0].fix


def _coupled_key_example():
    from cudaq_pulse.quantum_systems import ResidualZZ

    system = pulse.quantum_system(
        name="pair",
        qudits={
            i: PhysicalQudit(i, (5.0 + i / 10) * 1e9, 30.0, 20.0, anharmonicity_hz=-3e8)
            for i in (0, 1)
        },
        couplings=[Coupling((0, 1), 3e6)],
        residual_zz=[ResidualZZ((0, 1), 50e3)],
    )
    return json.loads(json.dumps(system.as_dict()))


@pytest.mark.level1
def test_a_missing_qudit_key_is_not_reported_again_for_its_couplings():
    data = _coupled_key_example()
    del data["qudits"][0]["t1_us"]

    with pytest.raises(QuantumSystemDefinitionError) as found:
        pulse.QuantumSystem.from_dict(data)

    assert [p.path for p in found.value.problems] == ["qudits[0].t1_us"]
    assert str(found.value).startswith("1 problem in the quantum system data:")


@pytest.mark.level1
def test_a_missing_qudit_key_is_not_reported_again_for_its_lines():
    system = pulse.quantum_system(
        name="wired",
        qudits={
            i: PhysicalQudit(i, (5.0 + i / 10) * 1e9, 30.0, 20.0, anharmonicity_hz=-3e8)
            for i in (0, 1)
        },
        control_system=ControlSystem(controllers=[Controller(drive_lines=[0, 1])]),
    )
    data = json.loads(json.dumps(system.as_dict()))
    del data["qudits"][0]["t1_us"]

    with pytest.raises(QuantumSystemDefinitionError) as found:
        pulse.QuantumSystem.from_dict(data)

    assert [p.path for p in found.value.problems] == ["qudits[0].t1_us"]


@pytest.mark.level1
@pytest.mark.parametrize(
    ("qudit", "path"),
    [
        ({}, "qudits[0].index"),
        ({"indexx": 0}, "qudits[0].indexx"),
        (None, "qudits[0]"),
    ],
)
def test_a_qudit_without_an_index_is_not_reported_again_where_it_is_named(qudit, path):
    data = _coupled_key_example()
    data["control_system"] = ControlSystem(controllers=[Controller(drive_lines=[0, 1])]).as_dict()
    pulse.QuantumSystem.from_dict(data)
    del data["qudits"][0]["index"]
    data["qudits"][0] = qudit if qudit is None else data["qudits"][0] | qudit

    with pytest.raises(QuantumSystemDefinitionError) as found:
        pulse.QuantumSystem.from_dict(data)

    assert [p.path for p in found.value.problems] == [path]


class _SelfIndex(int):
    """An int subclass whose ``__index__`` gives itself, not a plain int."""

    def __index__(self) -> _SelfIndex:
        return self


@pytest.mark.level1
def test_every_qudit_index_answers_an_int_subclass_at_once():
    from cudaq_pulse._system import _EVERY_INDEX

    # range(2**63) compared a subclass with each index in turn: 2**62 steps.
    assert _SelfIndex(2**62) not in _EVERY_INDEX
    assert _SelfIndex(0) not in _EVERY_INDEX
    assert [i in _EVERY_INDEX for i in (0, 7, 2**62, 2**63)] == [True] * 4
    assert [v in _EVERY_INDEX for v in (-1, True, 0.0, "0", None)] == [False] * 5


@pytest.mark.level1
def test_a_layout_carrier_of_an_int_subclass_does_not_stall_a_qudit_without_an_index():
    data = _coupled_key_example()
    data["control_system"] = ControlSystem(controllers=[Controller(drive_lines=[0, 1])]).as_dict()
    del data["qudits"][0]["index"]
    data["layout"] = [_SelfIndex(2**62), 1]

    with pytest.raises(QuantumSystemDefinitionError) as found:
        pulse.QuantumSystem.from_dict(data)

    assert [p.path for p in found.value.problems] == ["qudits[0].index"]


@pytest.mark.level1
def test_a_coupling_of_a_qudit_the_file_never_declares_is_still_reported():
    data = _coupled_key_example()
    del data["qudits"][0]["t1_us"]
    data["couplings"][0]["qudits"] = [1, 7]

    with pytest.raises(QuantumSystemDefinitionError) as found:
        pulse.QuantumSystem.from_dict(data)

    problems = found.value.problems
    assert [p.path for p in problems] == ["qudits[0].t1_us", "couplings[0].qudits[1]"]
    assert problems[1].value == 7 and "7 is not a qudit" in problems[1].message


def test_line_delays_and_a_reference_clock_round_trip_through_the_system_file():
    a, b = _two_boxes()
    a = dataclasses.replace(a, drive_lines=[DriveLine(0, delay_ns=1.5), *a.drive_lines[1:]])
    b = dataclasses.replace(b, readout_lines=[2, ReadoutLine(3, delay_ns=2.0)])
    system = pulse.ControlSystem(controllers=[a, b], reference_clock_ghz=0.25)
    qpu = pulse.quantum_system(TRANSMON_SURFACE17, layout=[0, 1, 2, 3], control_system=system)
    data = _round_trip(qpu)
    control = data["control_system"]
    assert control["controllers"][0]["drive_lines"][0] == {"qudit": 0, "delay_ns": 1.5}
    assert control["controllers"][1]["readout_lines"] == [2, {"qudit": 3, "delay_ns": 2.0}]
    assert control["reference_clock_ghz"] == 0.25 and "line_delays_ns" not in control
    control["controllers"][0]["drive_lines"][0] = {"qudit": 0, "delay": 1.0}
    control["line_delays_ns"] = {"drive": {"0": 1.0}}
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(data)
    found = [(p.path, p.message) for p in raised.value.problems]
    assert ("control_system.line_delays_ns", "is not a known key") in found
    assert ("control_system.controllers[0].drive_lines[0].delay", "is not a known key") in found


def test_a_program_clock_round_trips_through_the_system_file():
    system = pulse.ControlSystem(controllers=[pulse.Controller(clock_ghz=1.0)])
    qpu = pulse.quantum_system(
        TRANSMON_SURFACE17, layout=[0, 1], control_system=system, clock_ghz=4.0
    )
    assert qpu.clock_ghz == 4.0
    assert _round_trip(qpu)["clock_ghz"] == 4.0
    assert "clock_ghz" not in _round_trip(_qpu(pulse.Controller(), layout=[0, 1]))


def test_a_custom_quantum_system_is_written_inline_with_the_new_key_names():
    qpu = pulse.quantum_system(
        name="pair",
        qudits={
            i: PhysicalQudit(i, 5e9 + i * 1e8, 50.0, 40.0, anharmonicity_hz=-2.5e8)
            for i in range(2)
        },
        couplings=[Coupling((0, 1), 3e6)],
    )
    data = _round_trip(qpu)
    assert data["couplings"] == [{"qudits": [0, 1], "strength_hz": 3e6}]
    assert [q["index"] for q in data["qudits"]] == [0, 1]
    assert "control_system" not in data


def test_a_system_file_reports_every_problem_with_its_line(tmp_path):
    qpu = _qpu(*_two_boxes())
    data = qpu.as_dict()
    data["control_system"]["controllers"][1]["drive_lines"] = [2, 30]
    data["control_system"]["controllers"][0]["instruction_cycle"] = 2
    path = tmp_path / "qpu.json"
    path.write_text(json.dumps(data, indent=2))
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.load(path)
    unknown, wiring = raised.value.problems
    assert unknown.path == "control_system.controllers[0].instruction_cycle"
    assert "did you mean 'instruction_cycles'?" in str(raised.value)
    assert wiring.path == "control_system.controllers[1].drive_lines[1]" and wiring.value == 30
    text = path.read_text().splitlines()
    assert unknown.file == wiring.file == str(path)
    assert text[wiring.line - 1].strip().startswith("30")
    assert '"instruction_cycle"' in text[unknown.line - 1]
    assert str(raised.value).splitlines()[1].strip().startswith(f"{path}:{unknown.line}:")


def test_a_newer_system_file_format_is_refused():
    with pytest.raises(QuantumSystemDefinitionError, match="newer than this cudaq-pulse reads"):
        pulse.QuantumSystem.from_dict(
            {"format": "cudaq-pulse.system/4", "name": TRANSMON_SURFACE17}
        )
    with pytest.raises(QuantumSystemDefinitionError, match="not a system file format"):
        pulse.QuantumSystem.from_dict({"format": "something/1", "name": TRANSMON_SURFACE17})


# ── Controller descriptions ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("load", "argument", "message"),
    [
        (
            pulse.QuantumSystem.load,
            3,
            "QuantumSystem.load takes the path of a system file, got int",
        ),
        (
            pulse.QuantumSystem.load,
            None,
            "QuantumSystem.load takes the path of a system file, got NoneType",
        ),
        (pulse.QuantumSystem.load, {}, "call QuantumSystem.from_dict"),
        (
            pulse.controller,
            3,
            "pulse.controller takes the name of an installed description or the path of a "
            ".toml file, got int",
        ),
    ],
    ids=["load-int", "load-none", "load-dict", "controller-int"],
)
def test_a_file_loader_given_no_path_is_an_invalid_type_error(load, argument, message):
    with pytest.raises(InvalidTypeError, match=re.escape(message)):
        load(argument)


def test_a_description_is_loaded_by_name_with_the_installation_wiring():
    box = pulse.controller("reference.controller", drive_lines=[0, 1], readout_lines=[0])
    assert isinstance(box, pulse.Controller)
    assert (box.model, box.version) == ("reference.controller", "1")
    assert box.drive_lines == (DriveLine(0), DriveLine(1))
    assert box.readout_lines == (ReadoutLine(0),)
    assert pulse.controller("reference.controller") is pulse.controller("reference.controller")
    with pytest.raises(KeyError, match="did you mean 'reference.controller'"):
        pulse.controller("reference.controler")  # codespell:ignore controler
    with pytest.raises(TypeError, match="did you mean 'drive_lines'"):
        pulse.controller("reference.controller", drive_line=[0])


@pytest.mark.parametrize("name", sorted(installed_descriptions()))
def test_every_installed_description_loads_and_compiles(name):
    path = installed_descriptions()[name]
    assert "owner" not in tomllib.loads(path.read_text(encoding="utf-8"))
    box = pulse.controller(name, drive_lines=range(4), readout_lines=range(4))
    assert box.model == name
    qpu = _qpu(box)
    pulse.compile(drive_and_branch, schedule="rcp", quantum_system=qpu).lower(
        qpu.qudits[0], qpu.qudits[1]
    )
    # A description that names its backend opts in to the backend's checks.
    validate = getattr(pulse.backends, "validate", None)
    if box.backend is not None and validate is not None:
        validate(pulse.backends.get(box.backend), controller=box)


def test_a_description_file_reports_every_problem_with_its_line(tmp_path):
    path = tmp_path / "box.toml"
    path.write_text('model = "lab.box"\ninstruction_cycle = 2\ndrive_lines = [0]\n')
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.controller(path)
    problems = {p.path: p for p in raised.value.problems}
    assert (
        problems["instruction_cycle"].line == 2
        and "instruction_cycles" in problems["instruction_cycle"].fix
    )
    assert problems["drive_lines"].line == 3 and "installation" in problems["drive_lines"].message
    assert any("no version" in p.message for p in raised.value.problems)
    path.write_text('model = "lab.box"\nversion = "2"\ninstruction_cycles = 3\n')
    box = pulse.controller(path, drive_lines=[0])
    assert box.instruction_cycles == 3 and box.model == "lab.box"
    path.write_text('model = "lab.box"\nversion = "2"\nowner = "the lab"\n')
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.controller(path)
    (problem,) = raised.value.problems
    assert (problem.path, problem.message, problem.line) == (
        "owner",
        "is not a controller field",
        3,
    )


# The edits of the reference description in issue #968's three cases.
_MISSPELLED = ("instruction_cycles = 1", "instruction_cycle = 1")
_NEGATIVE_IDLE = ("min_idle_cycles = 0", "min_idle_cycles = -4")
_NEGATIVE_RECOVERY = ("detector_recovery_cycles = 0", "detector_recovery_cycles = -1")
_UNKNOWN_CAPABILITY = ('    "loop",\n', '    "loop",\n    "loops",\n')


def _broken_reference(tmp_path, edits):
    text = installed_descriptions()["reference.controller"].read_text()
    for old, new in edits:
        assert old in text, old
        text = text.replace(old, new)
    path = tmp_path / "broken.controller.toml"
    path.write_text(text)
    return path


@pytest.mark.parametrize(
    ("edits", "expected"),
    [
        pytest.param(
            [_MISSPELLED, _NEGATIVE_IDLE, _UNKNOWN_CAPABILITY],
            [
                ("instruction_cycle", 20, "is not a controller field"),
                ("min_idle_cycles", 21, "cannot be negative, got -4"),
                ("supports[11]", 39, "has an unknown capability 'loops'"),
            ],
            id="key-count-capability",
        ),
        pytest.param(
            [_NEGATIVE_IDLE, _UNKNOWN_CAPABILITY],
            [
                ("min_idle_cycles", 21, "cannot be negative, got -4"),
                ("supports[11]", 39, "has an unknown capability 'loops'"),
            ],
            id="count-capability",
        ),
        pytest.param(
            [_NEGATIVE_IDLE, _NEGATIVE_RECOVERY],
            [
                ("min_idle_cycles", 21, "cannot be negative, got -4"),
                ("detector_recovery_cycles", 24, "cannot be negative, got -1"),
            ],
            id="two-counts",
        ),
    ],
)
def test_a_description_file_reports_every_bad_value_at_its_key_and_line(edits, expected, tmp_path):
    path = _broken_reference(tmp_path, edits)
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.controller(path, drive_lines=[0], readout_lines=[0])
    problems = raised.value.problems
    assert [(p.path, p.line) for p in problems] == [(key, line) for key, line, _ in expected]
    for problem, (_, _, fragment) in zip(problems, expected, strict=True):
        assert problem.message.startswith(fragment), problem.message
        assert problem.file == os.path.realpath(path)
    assert str(raised.value).startswith(f"{len(expected)} problems in the controller description:")


@pytest.mark.level3
def test_a_description_file_with_three_mistakes_reads_as_three_located_problems(tmp_path):
    path = _broken_reference(tmp_path, [_MISSPELLED, _NEGATIVE_IDLE, _UNKNOWN_CAPABILITY])
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.controller(path, drive_lines=[0], readout_lines=[0])
    where = os.path.realpath(path)
    assert str(raised.value) == (
        "3 problems in the controller description:\n"
        f"  {where}:20: instruction_cycle: is not a controller field; did you mean "
        "'instruction_cycles'?\n"
        f"  {where}:21: min_idle_cycles: cannot be negative, got -4\n"
        f"  {where}:39: supports[11]: has an unknown capability 'loops' (did you mean "
        "'loop'?); the capabilities are play, readout, wait, sync, call, answer, branch, "
        "runtime_frequency, runtime_phase, forward_outcome, loop"
    )


def test_a_description_checks_two_fields_against_each_other_only_when_both_are_good(tmp_path):
    path = tmp_path / "box.toml"
    path.write_text(
        'model = "lab.box"\nversion = "2"\nmax_pulse_cycles = 4\nmin_pulse_cycles = 8\n'
    )
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.controller(path)
    found = [(p.path, p.line, p.message) for p in raised.value.problems]
    assert found == [
        (
            "max_pulse_cycles",
            3,
            "must be None or an int of at least 1 and at least min_pulse_cycles (8), got 4",
        )
    ]
    # A bad min_pulse_cycles is the one problem: max_pulse_cycles is not
    # checked against it (4 is below 10.5).
    path.write_text(
        'model = "lab.box"\nversion = "2"\nmax_pulse_cycles = 4\nmin_pulse_cycles = 10.5\n'
    )
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.controller(path)
    found = [(p.path, p.line) for p in raised.value.problems]
    assert found == [("min_pulse_cycles", 4)]


def test_a_description_reports_its_key_mistakes_and_bad_values_together_by_line(tmp_path):
    path = tmp_path / "box.toml"
    path.write_text(
        'model = "lab.box"\n'
        "# limits\n"
        "\n"
        "min_idle_cycle = 2\n"
        "instruction_cycles = 0\n"
        "drive_lines = [0]\n"
        "max_pulses = -1\n"
    )
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.controller(path)
    found = [(p.path, p.line) for p in raised.value.problems]
    assert found == [
        ("min_idle_cycle", 4),
        ("instruction_cycles", 5),
        ("drive_lines", 6),
        ("max_pulses", 7),
        ("", None),
    ]
    assert "no version" in raised.value.problems[-1].message


def test_a_description_notes_a_model_that_is_no_string_once(tmp_path):
    path = tmp_path / "box.toml"
    path.write_text('model = 5\nversion = "2"\nmax_pulses = 0\n')
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.controller(path)
    found = [(p.path, p.line, p.message) for p in raised.value.problems]
    assert found == [
        ("max_pulses", 3, "must be a positive int or None, got 0"),
        ("", None, "the description has no model (a string)"),
    ]


@pytest.mark.parametrize("key", ["supports", '"supports"', "'supports'"])
def test_each_unknown_capability_of_a_description_is_at_its_own_line(tmp_path, key):
    path = tmp_path / "box.toml"
    path.write_text(
        'model = "lab.box"\n'
        'version = "2"\n'
        f"{key} = [\n"
        '    "play",\n'
        '    # not "loop" here\n'
        '    "loops",\n'
        "\n"
        "    'waits',\n"
        "]\n"
    )
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.controller(path)
    found = [(p.path, p.line) for p in raised.value.problems]
    assert found == [("supports[1]", 6), ("supports[2]", 8)]
    assert "'waits' (did you mean 'wait'?)" in raised.value.problems[1].message
    # Items on the key's line, and an item that is no string, are at the key's line.
    path.write_text('model = "lab.box"\nversion = "2"\nsupports = ["play", 5, "loops"]\n')
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.controller(path)
    found = [(p.path, p.line) for p in raised.value.problems]
    assert found == [("supports[1]", 3), ("supports[2]", 3)]


def test_a_description_value_checked_after_the_table_is_at_its_key(tmp_path):
    path = tmp_path / "box.toml"
    path.write_text('model = "lab.box"\nversion = "2"\nmax_line_instructions = { drive = 0 }\n')
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.controller(path)
    found = [(p.path, p.line, p.message) for p in raised.value.problems]
    assert found == [("max_line_instructions['drive']", 3, "must be a positive int, got 0")]


def test_a_system_file_reports_every_bad_value_of_each_controller():
    data = {
        "name": TRANSMON_SURFACE17,
        "control_system": {
            "controllers": [
                {"min_idle_cycles": -4, "supports": ["play", "loops"]},
                {"max_pulses": 0},
            ]
        },
    }
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(data)
    found = [(p.path, p.message.split(",")[0]) for p in raised.value.problems]
    assert found == [
        ("control_system.controllers[0].min_idle_cycles", "cannot be negative"),
        (
            "control_system.controllers[0].supports[1]",
            "has an unknown capability 'loops' (did you mean 'loop'?); the capabilities are play",
        ),
        ("control_system.controllers[1].max_pulses", "must be a positive int or None"),
    ]


# A bad value of each check of the table, in the table's order.
_BAD = [
    ("persistent_frames", 1),
    ("blocks_on_calls", "yes"),
    ("space_updates", 0),
    ("clock_ghz", "1"),
    ("waveform_memory", "global"),
    ("cycles_per_timestep", 0),
    ("instruction_cycles", 1.5),
    ("min_idle_cycles", -4),
    ("detector_recovery_cycles", -1),
    ("feedback_latency_cycles", "3"),
    ("acquisition_stop_dead_cycles", -2),
    ("instruction_cycles", 0),
    ("min_pulse_cycles", -1),
    ("max_pulse_cycles", 0),
    ("max_program_duration", -5),
    ("max_fine_delay_ns", -1.0),
    ("alignment_tolerance_cycles", math.inf),
    ("max_amplitude", 0),
    ("sample_rate_ghz", -1.0),
    ("waveform_memory_samples", 0),
    ("max_frequencies_per_line", 2.5),
    ("max_pulses", True),
    ("max_instructions", 0),
    ("detectors", 5),
    ("drive_lines", [0, 0]),
    ("readout_lines", [-1]),
    ("update_buses", "bus"),
    ("peer_latency_cycles", -3),
    ("clock_skew_cycles", -1),
    ("supports", "play"),
    ("backend", 5),
    ("model", 5),
    ("version", 2.0),
    ("processors", "cpu"),
    ("max_slew_per_ns", 0),
    ("max_frequency_offset_hz", -1.0),
    ("move_lines", "lines"),
    ("shot", 5),
]


@pytest.mark.parametrize(("name", "value"), _BAD, ids=[f"{n}={v!r}" for n, v in _BAD])
def test_the_collected_problem_of_a_field_is_the_error_the_constructor_raises(name, value):
    with pytest.raises((TypeError, ValueError)) as raised:
        Controller(**{name: value})
    found = [(path, type(error), str(error)) for path, error in collect({name: value})]
    assert found == [(name, type(raised.value), str(raised.value))]


@pytest.mark.parametrize(
    ("given", "held"),
    [
        ({"max_fine_delay_ns": 4 * pulse.ns}, 4.0),
        ({"instruction_cycles": 4.0}, 4),
        ({"max_pulses": 8.0}, 8),
    ],
    ids=["time", "whole-float", "whole-float-count"],
)
def test_a_value_the_constructor_takes_once_normalised_is_no_problem(given, held):
    # Each field's later check reads what its earlier one made of the value.
    made = Controller(**given)
    assert collect(given) == []
    ((name, _),) = given.items()
    assert (type(getattr(made, name)), getattr(made, name)) == (type(held), held)


def test_a_controller_of_defaults_holds_each_default_as_its_checks_make_it():
    made = Controller()
    for f in dataclasses.fields(Controller):
        checks = [c for c in CHECKS if c.field == f.name]
        if f.default is dataclasses.MISSING or not checks or any(c.reads for c in checks):
            continue
        expected = f.default
        for c in checks:
            expected = c.check(expected)
        held = getattr(made, f.name)
        assert (type(held), held) == (type(expected), expected), f.name


def test_a_controller_with_every_field_bad_raises_the_first_and_collects_each_in_order():
    given = {
        name: value for name, value in _BAD if (name, value) not in (("instruction_cycles", 0),)
    }
    with pytest.raises(InvalidValueError) as raised:
        Controller(**given)
    found = collect(given)
    assert (type(found[0][1]), str(found[0][1])) == (type(raised.value), str(raised.value))
    # max_pulse_cycles reads the bad min_pulse_cycles and is not checked,
    # and instruction_cycles fails its first check, not its second.
    assert [path for path, _ in found] == [name for name in given if name != "max_pulse_cycles"]
    assert str(found[0][1]) == "Controller.persistent_frames must be a bool, got 1"


@pytest.mark.level3
def test_every_controller_field_is_checked_by_the_table_or_after_it():
    table = [check.field for check in CHECKS]
    assert {f.name for f in dataclasses.fields(Controller)} == {*table, *AFTER_TABLE, *UNCHECKED}
    assert not set(table) & {*AFTER_TABLE, *UNCHECKED}
    assert not collect({})


def test_a_description_file_written_again_is_the_one_loaded(tmp_path):
    # Each write keeps the first one's time stamp, as writes within one tick
    # of the file system's clock do, or a copy that keeps times.
    path = tmp_path / "box.toml"

    def write(text):
        stamp = os.stat(path).st_mtime_ns if path.exists() else None
        path.write_text(text)
        if stamp is not None:
            os.utime(path, ns=(stamp, stamp))
            assert os.stat(path).st_mtime_ns == stamp

    write('model = "lab.box"\nversion = "2"\ninstruction_cycles = 3\n')
    first = pulse.controller(path, drive_lines=[0])
    assert first.instruction_cycles == 3
    assert pulse.controller(path) is pulse.controller(path)
    write('model = "lab.box"\nversion = "2"\ninstruction_cycles = 7\n')
    assert pulse.controller(path, drive_lines=[0]).instruction_cycles == 7
    write('model = "lab.box"\nversion = "2"\nowner = "the lab"\n')
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.controller(path)
    assert [p.path for p in raised.value.problems] == ["owner"]
    # The first content again is the controller parsed for it.
    write('model = "lab.box"\nversion = "2"\ninstruction_cycles = 3\n')
    assert pulse.controller(path, drive_lines=[0]) == first


def test_a_description_file_changed_to_the_same_length_is_the_one_loaded(tmp_path):
    path = tmp_path / "box.toml"
    path.write_text('model = "lab.box"\nversion = "2"\ninstruction_cycles = 3\n')
    stamp, size = os.stat(path).st_mtime_ns, os.stat(path).st_size
    assert pulse.controller(path).instruction_cycles == 3
    path.write_text('model = "lab.box"\nversion = "2"\ninstruction_cycles = 7\n')
    os.utime(path, ns=(stamp, stamp))
    assert (os.stat(path).st_mtime_ns, os.stat(path).st_size) == (stamp, size)
    assert pulse.controller(path).instruction_cycles == 7


def test_a_description_file_reads_as_text_whatever_its_line_ends(tmp_path):
    path = tmp_path / "box.toml"
    path.write_bytes(b'model = "lab.box"\r\nversion = "2"\r\ninstruction_cycle = 2\r\n')
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.controller(path)
    assert {p.path: p.line for p in raised.value.problems}["instruction_cycle"] == 3


def test_a_system_file_from_another_description_version_is_noticed_once():
    qpu = _qpu(pulse.controller("reference.controller", drive_lines=range(4)))
    data = qpu.as_dict()
    data["control_system"]["controllers"][0]["version"] = "0-test"
    with pytest.warns(
        UpgradeNotice, match="version 0-test; the installed description is version 1"
    ):
        old = pulse.QuantumSystem.from_dict(data)
    assert old.control_system.controllers[0].version == "0-test"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pulse.QuantumSystem.from_dict(data)
        pulse.QuantumSystem.from_dict(qpu.as_dict())


# ── doctor --system ──────────────────────────────────────────────────────────


def _doctor(spec, *flags):
    from cudaq_pulse.doctor import main

    out = io.StringIO()
    return main(["--system", str(spec), *flags], out=out), out.getvalue()


def test_doctor_checks_a_registered_system_like_a_file(tmp_path):
    name = "transmon_lattice:4"
    code, text = _doctor(name)
    assert code == 0, text
    assert f"{name}: ok, quantum system {name} with 4 qudits" in text

    path = tmp_path / "system"
    path.write_text(json.dumps({"name": name}))
    code, text = _doctor(path, "--json")
    assert code == 0, text
    file_report = json.loads(text)
    code, text = _doctor(name, "--json")
    assert code == 0, text
    assert json.loads(text) == {**file_report, "file": name}


def test_doctor_reports_an_unknown_system_name():
    code, text = _doctor("no_such_name")
    assert code == 1
    assert "no registered quantum system 'no_such_name'" in text
    assert "the registered names are" in text


def test_doctor_reports_a_missing_system_argument_as_json():
    code, text = _doctor("transmon_lattice", "--json")
    assert code == 1
    report = json.loads(text)
    assert report["ok"] is False and report["quantum_system"] is None
    assert "needs a qudit count" in report["problems"][0]["message"]


def test_doctor_checks_a_system_file(tmp_path):
    a, b = _two_boxes()
    qpu = _qpu(a, b, links={"feedback": pulse.Link(controllers=[a])})
    path = tmp_path / "qpu.json"
    path.write_text(json.dumps(qpu.as_dict(), indent=2))
    code, text = _doctor(path)
    assert code == 0, text
    assert f"{path}: ok, quantum system {TRANSMON_SURFACE17} with 4 qudits" in text
    assert "controllers[1]: box.b, drive lines 2..3" in text
    assert "link 'feedback': reaches controllers [0]" in text
    data = qpu.as_dict()
    data["control_system"]["controllers"][0]["backend"] = "no_such_backend"
    path.write_text(json.dumps(data, indent=2))
    code, text = _doctor(path)
    assert code == 1 and "backend no_such_backend (not installed)" in text
    assert "control_system.controllers[0].backend: backend 'no_such_backend' is not" in text
    code, text = _doctor(path, "--json")
    report = json.loads(text)
    assert code == 1 and report["quantum_system"]["control_system"]["links"] == {"feedback": [0]}
    data["control_system"]["controllers"][0]["readout_lines"] = [0, 99]
    path.write_text(json.dumps(data, indent=2))
    code, text = _doctor(path)
    assert code == 1 and f"{path}:" in text and "readout_lines[1]: qudit 99" in text


def test_a_system_file_keeps_the_simulation_model():
    qpu = pulse.quantum_system(
        name="other-pair",
        qudits={
            i: PhysicalQudit(i, 5e9 + i * 1e8, 50.0, 40.0, anharmonicity_hz=0.0) for i in range(2)
        },
        model=SimulationModel(levels={1: 3}),
    )
    data = qpu.as_dict()
    assert data["model"] == {"kind": "generic", "levels": {"1": 3}}
    again = pulse.QuantumSystem.from_dict(json.loads(json.dumps(data)))
    assert again.model == qpu.model and again == qpu

    @pulse.kernel
    def nothing(q):
        d = get_drive_line(q)
        drive(d, square(20, 0.1))

    with pytest.raises(UnsupportedError, match="SimulationModel has no simulator"):
        pulse.simulate(pulse.compile(nothing).lower(again.qudits[0]))

    data["model"] = None
    assert pulse.QuantumSystem.from_dict(data).model is None
    data["model"] = {"kind": "fluxonium"}
    with pytest.raises(
        QuantumSystemDefinitionError,
        match="model.kind: must be one of transmon, generic, neutral_atom",
    ):
        pulse.QuantumSystem.from_dict(data)


def test_example_34s_oscillator_system_round_trips_and_simulates_the_same():
    # The system of examples/34_driven_oscillator_with_loss.py, as it builds it.
    example = Path(__file__).resolve().parents[1] / "examples" / "34_driven_oscillator_with_loss.py"
    if not example.is_file():
        pytest.skip("needs the source tree's examples/")
    text = example.read_text()
    code = text.split("# [start oscillator]\n", 1)[1].split("# [end oscillator]", 1)[0]
    namespace: dict = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(code, example.name, "exec"), namespace)  # noqa: S102
    system = namespace["system"]
    data = json.loads(json.dumps(system.as_dict()))
    assert data["model"] == {"kind": "oscillator", "levels": {"0": 16}}
    again = pulse.QuantumSystem.from_dict(data)
    assert type(again.model) is OscillatorModel and again.model == system.model
    assert again == system and again.fingerprint == system.fingerprint

    @pulse.kernel
    def drive_with_loss(mode, duration, amplitude: float):
        drive(get_drive_line(mode), square(duration, amplitude))

    before, after = (
        pulse.simulate(drive_with_loss, s.qudit("mode"), 400 * pulse.ns, 0.002, dt_ns=0.5)
        for s in (system, again)
    )
    assert len(after.level_populations()) == 16
    assert after.level_populations() == before.level_populations()


@pytest.mark.parametrize(
    ("model", "path", "said"),
    [
        ({"kind": "oscillator", "levels": {"x": 4}}, "model.levels", "keys must be qudit indices"),
        (
            {"kind": "oscillator", "levels": {"0": 4}, "photons": 3},
            "model.photons",
            "is not a known key; the keys are kind, levels",
        ),
    ],
)
def test_a_malformed_oscillator_model_entry_is_refused_by_path(model, path, said):
    target = pulse.quantum_system(
        name="mode",
        qudits={0: PhysicalQudit(0, 4e9, 1.0, 2.0)},
        model=OscillatorModel(levels={0: 4}),
    )
    data = json.loads(json.dumps(target.as_dict()))
    data["model"] = model
    with pytest.raises(QuantumSystemDefinitionError) as error:
        pulse.QuantumSystem.from_dict(data)
    assert [p.path for p in error.value.problems] == [path]
    assert f"{path}: {said}" in str(error.value)


def test_a_subclass_of_the_oscillator_model_is_not_written_as_one():
    class Mode(OscillatorModel):
        pass

    target = pulse.quantum_system(
        name="sub-mode", qudits={0: PhysicalQudit(0, 4e9, 1.0, 2.0)}, model=Mode()
    )
    with pytest.raises(InvalidValueError, match="Mode is none of them"):
        target.as_dict()


def test_a_system_file_names_a_model_it_cannot_hold():
    class Custom(SimulationModel):
        pass

    target = pulse.quantum_system(
        name="custom-pair",
        qudits={
            i: PhysicalQudit(i, 5e9 + i * 1e8, 50.0, 40.0, anharmonicity_hz=0.0) for i in range(2)
        },
        model=Custom,
    )
    with pytest.raises(InvalidValueError, match="Custom is none of them"):
        target.as_dict()


def test_controller_and_control_system_repr_omit_defaults_and_keep_equality_and_pickling():
    c = Controller(drive_lines=[DriveLine(0)], readout_lines=[ReadoutLine(0)])
    cs = ControlSystem(controllers=[c])
    assert len(repr(c)) < 200
    assert len(repr(cs)) < 200
    scope = {
        "Controller": Controller,
        "ControlSystem": ControlSystem,
        "DriveLine": DriveLine,
        "ReadoutLine": ReadoutLine,
    }
    assert eval(repr(c), scope) == c  # noqa: S307
    assert eval(repr(cs), scope) == cs  # noqa: S307
    assert hash(eval(repr(c), scope)) == hash(c)  # noqa: S307
    assert pickle.loads(pickle.dumps(c)) == c
    assert pickle.loads(pickle.dumps(cs)) == cs

    c_det = Controller(detectors={0: 1}, clock_ghz=2.0)
    assert eval(repr(c_det), scope) == c_det  # noqa: S307
    assert pickle.loads(pickle.dumps(c_det)) == c_det


@pytest.mark.level3
def test_controller_and_control_system_repr_exact_text():
    assert repr(Controller()) == "Controller()"
    assert repr(ControlSystem()) == "ControlSystem()"
    c = Controller(drive_lines=[DriveLine(0)], readout_lines=[ReadoutLine(0)])
    assert repr(c) == "Controller(drive_lines=(DriveLine(0),), readout_lines=(ReadoutLine(0),))"
    cs = ControlSystem(controllers=[c], max_concurrent_drives=2)
    assert (
        repr(cs) == "ControlSystem(controllers=(Controller(drive_lines=(DriveLine(0),), "
        "readout_lines=(ReadoutLine(0),)),), max_concurrent_drives=2)"
    )
