# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A scheduled program can be weakly referenced, so that what a backend
keeps of it (a cache of what it emitted) goes when the program goes. The
copies the package makes of a program (pickling, a drifting system's view,
a loaded program's values) have weak references of their own."""

from __future__ import annotations

import gc
import pickle
import weakref

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import drag, drive, get_drive_line, wait

from tests.test_load_values import _looped


@pytest.fixture(scope="module")
def system():
    return pulse.quantum_system("transmon_surface17")


@pulse.kernel
def _echo(q, tau: float, amplitude: float):
    d = get_drive_line(q)
    drive(d, drag(40, amplitude, 10, 0.0))
    wait(d, tau * pulse.ns)
    drive(d, drag(40, amplitude, 10, 0.0))


def _loaded(system):
    values = {"reps": 3, "amp": 0.2}
    return pulse.load(
        _looped(False), entry="shot", qudits=system.qudits[:1], schedule="asap", values=values
    )


def _programs(system):
    lowered = pulse.compile(_echo, quantum_system=system).lower(system.qudits[0], 20.0, 0.25)
    loaded = _loaded(system)
    return {
        "lowered": lowered,
        "generic": lowered.generic,
        "bound": lowered.generic.bind((20.0, 0.5)),
        "rebound": lowered.rebind({"amplitude": 0.5}),
        "loaded": loaded,
        "loaded, rebound": loaded.rebind({"amp": 0.3}),
    }


@pytest.mark.parametrize(
    "name", ["lowered", "generic", "bound", "rebound", "loaded", "loaded, rebound"]
)
def test_a_program_is_weakly_referenced_and_the_reference_goes_with_it(system, name):
    program = _programs(system)[name]
    ref = weakref.ref(program)
    assert ref() is program

    gone = []
    weakref.finalize(program, gone.append, name)
    del program
    gc.collect()

    assert gone == [name]
    assert ref() is None


def test_a_pickled_program_has_weak_references_of_its_own(system):
    program = _programs(system)["lowered"]
    ref = weakref.ref(program)

    copy = pickle.loads(pickle.dumps(program))

    assert weakref.ref(copy)() is copy
    assert ref() is program
    assert copy.export_to_controller() == program.export_to_controller()


def test_a_drifting_systems_view_and_a_loaded_copy_are_made_while_weakly_referenced(system):
    from cudaq_pulse.quantum_systems.drift import _rebound

    program = _programs(system)["lowered"]
    ref = weakref.ref(program)

    view = _rebound(program, system)

    assert weakref.ref(view)() is view and view is not program
    assert ref() is program
    assert view.export_to_controller() == program.export_to_controller()

    loaded = _loaded(system)
    held = weakref.ref(loaded)
    rebound = loaded.rebind({"amp": 0.3})
    assert weakref.ref(rebound)() is rebound and held() is loaded
    assert rebound.export_to_controller() != loaded.export_to_controller()


def test_the_copies_take_over_every_slot_but_the_weak_references(system):
    from cudaq_pulse.compiler import _copied_slots

    for program in _programs(system).values():
        names = _copied_slots(type(program))
        assert "__weakref__" not in names and "__dict__" not in names
        slots = {
            name for klass in type(program).__mro__ for name in klass.__dict__.get("__slots__", ())
        }
        assert set(names) == slots - {"__weakref__", "__dict__"}
