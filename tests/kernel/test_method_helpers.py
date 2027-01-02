# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Methods that call the pulse DSL are inlined like plain helper functions.

A method is inlined with its object as ``self`` (its class as ``cls``) and
the globals of the module that defines it, whether it calls a pulse op by
name or reaches one through ``self``, ``cls`` or an object ``self`` holds.
Each kernel must trace to the same program as the op written out.
"""

from __future__ import annotations

import threading

import cudaq_pulse as pulse
import pytest

from tests._handles import Q
from tests._ir import python_ir
from tests.kernel._gate_library import Doubled, Gates, QuantumSystem

_GATES = Gates(0.2)
_DOUBLED = Doubled(0.3)
_DEVICE = QuantumSystem(0.15)
_STORED = _GATES.x90_wf


def _program(kernel):
    """The ops a kernel traces to, with the attributes that set them."""
    return [(op.kind, op.attrs) for op in python_ir(kernel, Q[0]).ops]


def _written_out(n, amp):
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, square(n, amp))

    return k


@pulse.kernel
def plain_method(q):
    d = get_drive_line(q)
    drive(d, _GATES.wf())


@pulse.kernel
def method_with_lines(q):
    d = get_drive_line(q)
    _GATES.x90(d, d.tone)


@pulse.kernel
def through_self(q):
    d = get_drive_line(q)
    drive(d, _GATES.x90_wf())


@pulse.kernel
def inherited(q):
    d = get_drive_line(q)
    drive(d, _DOUBLED.x180_wf())


@pulse.kernel
def staticmethod_on_instance(q):
    d = get_drive_line(q)
    drive(d, _GATES.flat(40))


@pulse.kernel
def staticmethod_on_class(q):
    d = get_drive_line(q)
    drive(d, Gates.flat(40))


@pulse.kernel
def classmethod_through_cls(q):
    d = get_drive_line(q)
    drive(d, Gates.default_wf())


@pulse.kernel
def callable_object(q):
    d = get_drive_line(q)
    drive(d, _GATES(40))


@pulse.kernel
def stored_bound_method(q):
    d = get_drive_line(q)
    drive(d, _STORED())


@pulse.kernel
def bound_in_the_kernel(q):
    d = get_drive_line(q)
    make = _GATES.x90_wf
    drive(d, make())


@pulse.kernel
def through_a_held_object(q):
    d = get_drive_line(q)
    drive(d, _DEVICE.pulse_wf())


@pytest.mark.parametrize(
    ("kernel", "n", "amp"),
    [
        (plain_method, 40, 0.2),
        (method_with_lines, 40, 0.2),
        (through_self, 40, 0.2),
        (inherited, 80, 0.3),
        (staticmethod_on_instance, 40, 0.1),
        (staticmethod_on_class, 40, 0.1),
        (classmethod_through_cls, 40, 0.25),
        (callable_object, 40, 0.2),
        (stored_bound_method, 40, 0.2),
        (bound_in_the_kernel, 40, 0.2),
        (through_a_held_object, 40, 0.15),
    ],
)
def test_a_method_traces_like_the_op_written_out(kernel, n, amp):
    assert _program(kernel) == _program(_written_out(n, amp))
    assert [e.kind for e in pulse.compile(kernel).lower(Q[0]).schedule] == ["drive"]


def test_a_method_reaches_a_pulse_helper_through_objects_that_hold_each_other():
    class Node:
        def wf(self):
            return self.peer.gates.x90_wf()

    first, second = Node(), Node()
    first.peer, second.peer = second, first
    second.gates = Gates(0.2)

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, first.wf())

    assert _program(k) == _program(_written_out(40, 0.2))


def test_a_method_of_objects_that_hold_each_other_and_no_pulse_helper_runs_as_python():
    class Node:
        def __init__(self):
            self.calls = 0

        def amp(self):
            self.calls += 1
            return self.peer.peer.peer.value

    ring = [Node() for _ in range(12)]
    for node, peer in zip(ring, ring[1:] + ring[:1], strict=True):
        node.peer, node.value = peer, 0.2

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, square(40, ring[0].amp()))

    assert _program(k) == _program(_written_out(40, 0.2))
    assert ring[0].calls == 1


def test_a_method_that_uses_no_pulse_op_runs_as_python():
    class Calibration:
        def __init__(self):
            self.calls = 0

        def amp(self):
            self.calls += 1
            return 0.2

    calibration = Calibration()

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, square(40, calibration.amp()))

    assert _program(k) == _program(_written_out(40, 0.2))
    assert calibration.calls == 1


def test_host_objects_whose_methods_read_attributes_named_like_ops_run_as_python():
    class Clock:
        def __init__(self):
            self.event = threading.Event()
            self.event.set()
            self.ticks = 0

        def tick(self):
            self._wait()
            self.ticks += 1
            return 0.1

        def _wait(self):
            self.event.wait(1)

        def __call__(self):
            return self.tick()

    clock = Clock()
    barrier = threading.Barrier(1)

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        barrier.wait()
        drive(d, square(40, clock.tick() + clock()))

    assert _program(k) == _program(_written_out(40, 0.2))
    assert clock.ticks == 2


def test_a_property_tracks_its_object_and_closure():
    duration = 40

    class Pulses:
        amp = 0.2

        @property
        def x90(self):
            return square(duration, self.amp)

    gates = Pulses()

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, gates.x90)

    assert _program(k) == _program(_written_out(40, 0.2))
    first = k.lower(Q[0])
    assert k.lower(Q[0]) is first
    duration = 80
    second = k.lower(Q[0])
    assert second is not first
    gates.amp = 0.3
    third = k.lower(Q[0])
    assert third is not second
    Pulses.x90 = property(lambda self: square(60, self.amp))
    assert k.lower(Q[0]).schedule[0].duration_cycles == 60


def test_a_property_on_a_kernel_argument_tracks_its_owners_attributes():
    class Pulses(Gates):
        @property
        def x90(self):
            return self.wf()

    @pulse.kernel
    def k(q, gates):
        drive(get_drive_line(q), gates.x90)

    gates = Pulses(0.2)
    first = k.lower(Q[0], gates)
    assert k.lower(Q[0], gates) is first
    gates.amp = 0.3
    assert k.lower(Q[0], gates) is not first


def test_a_custom_attribute_lookup_takes_precedence_over_a_property():
    class Pulses:
        @property
        def amp(self):
            return square(40, 0.1)

        def __getattribute__(self, name):
            if name == "amp":
                return 0.2
            return super().__getattribute__(name)

    gates = Pulses()

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, square(40, gates.amp))

    assert _program(k) == _program(_written_out(40, 0.2))
