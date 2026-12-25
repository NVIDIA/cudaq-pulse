# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""pulse.systems: the shipped quantum systems as functions, each the system its
name gives pulse.quantum_system; pulse.quantum_systems holds only their parts."""

import subprocess
import sys

import cudaq_pulse as pulse
import pytest

SHIPPED = {"atom_array", "cat_chain", "transmon_lattice", "transmon_surface17"}
REGISTRY = {"available_quantum_systems", "register_quantum_system", "UnknownQuantumSystemError"}


def test_each_function_gives_the_system_its_name_gives():
    forms = [
        (pulse.systems.transmon_surface17, (), {}, "transmon_surface17"),
        (pulse.systems.transmon_lattice, (4,), {}, "transmon_lattice:4"),
        (pulse.systems.transmon_lattice, (4,), {"topology": "ring"}, "transmon_lattice:4:ring"),
        (pulse.systems.cat_chain, (3,), {}, "cat_chain:3"),
        (pulse.systems.atom_array, (4,), {}, "atom_array:4"),
        (pulse.systems.atom_array, (5,), {"grid": True}, "atom_array:5:grid"),
    ]
    for function, args, keywords, spec in forms:
        built = function(*args, **keywords)
        named = pulse.quantum_system(spec)
        assert built == named, spec
        assert built.name == named.name == spec
        assert built.fingerprint == named.fingerprint, spec
        assert built.layout == named.layout, spec
        assert built.calibration == named.calibration, spec
    assert {spec.partition(":")[0] for *_, spec in forms} == SHIPPED


def test_the_shipped_systems_are_in_systems_and_not_in_quantum_systems():
    assert set(pulse.systems.__all__) == SHIPPED | REGISTRY
    assert dir(pulse.systems) == sorted(SHIPPED | REGISTRY)
    assert SHIPPED <= set(pulse.systems.available_quantum_systems())
    assert not (SHIPPED | REGISTRY) & set(dir(pulse.quantum_systems))
    assert not (SHIPPED | REGISTRY) & set(pulse.quantum_systems.__all__)
    for name in ("transmon_lattice", "transmon_surface17"):
        use = f"pulse.systems.{name}("
        with pytest.raises(AttributeError) as caught:
            getattr(pulse.quantum_systems, name)
        assert use in str(caught.value), name
        assert f'pulse.quantum_system("{name}' in str(caught.value), name
    for name in REGISTRY:
        with pytest.raises(AttributeError, match=rf"use pulse\.systems\.{name}\b"):
            getattr(pulse.quantum_systems, name)
    with pytest.raises(AttributeError, match=r"has no attribute 'no_such_name'$"):
        pulse.quantum_systems.no_such_name  # noqa: B018
    from cudaq_pulse.quantum_systems import cat, neutral_atom

    for module, name in ((cat, "cat_chain"), (neutral_atom, "atom_array")):
        # No module __getattr__ (see test_import): the plain AttributeError.
        with pytest.raises(AttributeError, match=rf"has no attribute '{name}'$"):
            getattr(module, name)


def test_the_function_arguments_are_checked_as_the_name_s_are():
    with pytest.raises(pulse.InvalidValueError, match="cat_count must be >= 1"):
        pulse.systems.cat_chain(0)
    with pytest.raises(pulse.InvalidTypeError, match="atom_count must be an int"):
        pulse.systems.atom_array(True)
    with pytest.raises(pulse.InvalidTypeError, match="grid must be a bool, got 'grid'"):
        pulse.systems.atom_array(4, grid="grid")  # type: ignore[arg-type]
    with pytest.raises(pulse.InvalidValueError, match="Unknown topology 'star'"):
        pulse.systems.transmon_lattice(4, topology="star")


@pytest.mark.parametrize(("topology", "hint"), [("loop", ""), ("Ring", "; did you mean 'ring'?")])
def test_an_unknown_lattice_topology_names_the_forms_and_a_close_name(topology, hint):
    with pytest.raises(pulse.InvalidValueError) as caught:
        pulse.quantum_system(f"transmon_lattice:4:{topology}")
    assert str(caught.value) == (
        "quantum system 'transmon_lattice' is a line, a ring or a grid ('transmon_lattice:4', "
        f"'transmon_lattice:4:ring' or 'transmon_lattice:4:grid'); got {topology!r}{hint}"
    )


def test_systems_loads_on_first_use_and_cats_and_atoms_on_first_call():
    code = (
        "import sys, cudaq_pulse as pulse\n"
        "names = ('cudaq_pulse.systems', 'cudaq_pulse.quantum_systems.cat',"
        " 'cudaq_pulse.quantum_systems.neutral_atom')\n"
        "print([m in sys.modules for m in names])\n"
        "pulse.systems.transmon_lattice(2)\n"
        "print([m in sys.modules for m in names])\n"
        "pulse.systems.cat_chain(1)\n"
        "pulse.systems.atom_array(1)\n"
        "print([m in sys.modules for m in names])\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split("\n")
    assert out[:3] == ["[False, False, False]", "[True, False, False]", "[True, True, True]"]
