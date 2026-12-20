# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU simulation of calls that are not affine in their float arguments.

The CPU backend lowers a call with its float arguments left as parameters,
which takes a drive, a readout or a phase or frequency change of a tone that
is affine in them. Any other use of them is lowered with the call's values
in their place, interval by interval: each kernel here simulates as the same
kernel with the values written in, over the same intervals, in one
simulation.
"""

from __future__ import annotations

import copy
import importlib.util
import pickle
import sys
import threading

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import ReadoutCrosstalk

# The module: the package's ``simulate`` is the function.
simulation = importlib.import_module("cudaq_pulse.runtime.simulate")

A, B = 0.03, 2.0

# The body of a kernel of q0 (and q1), with {a} and {b} where its two float
# arguments, or their values, go.
_BODIES = {
    # Drives.
    "d_product": """    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, {a} * {b}, 20.0))
""",
    "d_wf_mul": """    d0 = get_drive_line(q0)
    drive(d0, wf_mul(square(80, 0.5), gaussian(80, {a}, 20.0)))
""",
    "d_square_of_arg": """    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, {a} * {a} * 50.0, 20.0))
""",
    "d_ratio": """    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, {a} / {b} * 4.0, 20.0))
""",
    "d_three": """    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, {a} * {b} * {b}, 20.0))
""",
    "d_sigma": """    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, 0.06, {a} * {b} * 300.0))
""",
    "d_drag": """    d0 = get_drive_line(q0)
    drive(d0, drag(80, {a} * {b}, 20.0, {b} * {a} * 5.0))
""",
    "d_square": """    d0 = get_drive_line(q0)
    drive(d0, square(80, {a} * {b}))
""",
    "d_two_squares": """    d0 = get_drive_line(q0)
    drive(d0, square(40, {a} * {b}))
    drive(d0, square(40, {a} * {b}))
""",
    "d_cosine": """    d0 = get_drive_line(q0)
    drive(d0, cosine(80, {a} * {b}))
""",
    "d_scale": """    d0 = get_drive_line(q0)
    drive(d0, wf_scale(gaussian(80, {a}, 20.0), {b}))
""",
    "d_add_products": """    d0 = get_drive_line(q0)
    drive(d0, wf_add(gaussian(80, {a} * {b}, 20.0), square(80, {a} * {a})))
""",
    "d_loop": """    d0 = get_drive_line(q0)
    for _ in range(3):
        drive(d0, gaussian(40, {a} * {b}, 10.0))
        wait(d0, 20)
""",
    "d_loop_index": """    d0 = get_drive_line(q0)
    for i in range(3):
        drive(d0, gaussian(40, {a} * {b}, 10.0))
        wait(d0, 20 + 4 * i)
""",
    "d_affine_then_product": """    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, {a}, 20.0))
    drive(d0, gaussian(80, {a} * {b}, 20.0))
""",
    "d_two_qudits": """    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    drive(d0, gaussian(80, {a} * {b}, 20.0))
    drive(d1, gaussian(80, {a}, 20.0))
""",
    # Phase and frequency changes of a tone.
    "p_shift_phase": """    d0 = get_drive_line(q0)
    shift_phase(d0.tone, {a} * {b} * 10.0)
    drive(d0, gaussian(80, 0.06, 20.0))
""",
    "p_set_phase": """    d0 = get_drive_line(q0)
    set_phase(d0.tone, {a} * {b} * 10.0)
    drive(d0, gaussian(80, 0.06, 20.0))
""",
    "p_shift_frequency": """    d0 = get_drive_line(q0)
    shift_frequency(d0.tone, {a} * {b} * 1.0e8)
    drive(d0, gaussian(80, 0.06, 20.0))
""",
    "p_set_frequency": """    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, 0.06, 20.0))
    shift_frequency(d0.tone, {a} * {b} * {b} * 1.0e7)
    drive(d0, gaussian(80, 0.06, 20.0))
""",
    "p_phase_between": """    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, 0.06, 20.0))
    shift_phase(d0.tone, {a} * {b} * 10.0)
    drive(d0, gaussian(80, 0.05, 20.0))
""",
    "p_affine_phase_product_drive": """    d0 = get_drive_line(q0)
    shift_phase(d0.tone, {a} * 10.0)
    drive(d0, gaussian(80, {a} * {b}, 20.0))
    shift_phase(d0.tone, {b})
    drive(d0, square(40, {a} * {b}))
""",
    "p_phase_and_drive_products": """    d0 = get_drive_line(q0)
    shift_phase(d0.tone, {a} * {b} * 10.0)
    drive(d0, gaussian(80, {a} * {b}, 20.0))
""",
    # Measurements and the arms of an if on one.
    "m_late": """    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, 0.07, 20.0))
    if readout(get_readout_line(q0), square(200, 0.05)):
        drive(d0, gaussian(80, {a} * {b}, 20.0))
""",
    "m_else": """    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, 0.07, 20.0))
    if readout(get_readout_line(q0), square(200, 0.05)):
        drive(d0, gaussian(80, 0.05, 20.0))
    else:
        drive(d0, gaussian(80, {a} * {b}, 20.0))
""",
    "m_both": """    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, {a} * {b}, 20.0))
    if readout(get_readout_line(q0), square(200, 0.05)):
        drive(d0, gaussian(80, {a} * {b}, 20.0))
""",
    "m_phase_in_arm": """    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, 0.07, 20.0))
    if readout(get_readout_line(q0), square(200, 0.05)):
        shift_phase(d0.tone, {a} * {b} * 10.0)
        drive(d0, gaussian(80, 0.05, 20.0))
""",
    "m_freq_in_arm": """    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, 0.07, 20.0))
    if readout(get_readout_line(q0), square(200, 0.05)):
        shift_frequency(d0.tone, {a} * {b} * 1.0e8)
        drive(d0, gaussian(80, 0.05, 20.0))
""",
    "m_two_measurements": """    d0 = get_drive_line(q0)
    r0 = get_readout_line(q0)
    drive(d0, gaussian(80, 0.07, 20.0))
    if readout(r0, square(200, 0.05)):
        drive(d0, gaussian(80, 0.05, 20.0))
    if readout(r0, square(200, 0.05)):
        drive(d0, gaussian(80, {a} * {b}, 20.0))
""",
    "m_readout_amplitude": """    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, 0.07, 20.0))
    if readout(get_readout_line(q0), square(200, {a} * {b})):
        drive(d0, gaussian(80, 0.05, 20.0))
""",
    "m_after_measure_no_if": """    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, 0.07, 20.0))
    readout(get_readout_line(q0), square(200, 0.05))
    drive(d0, gaussian(80, {a} * {b}, 20.0))
""",
}

_DRIVES = [name for name in _BODIES if name.startswith("d_")]
_TONES = [name for name in _BODIES if name.startswith("p_")]
_MEASURED = [name for name in _BODIES if name.startswith("m_")]
_PLACED = """    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    shift_phase(d0.tone, {a} * 10.0)
    drive(d0, gaussian(80, {a} * {b}, 20.0))
    shift_phase(d0.tone, {b})
    drive(d0, square(40, {a} * {b}))
    drive(d1, gaussian(80, {a}, 20.0))
    if readout(get_readout_line(q0), square(200, 0.05)):
        shift_phase(d1.tone, {a} * {b})
        drive(d1, gaussian(80, {a} * {b}, 20.0))
"""
# With readout crosstalk the lowering reads a readout's tone and amplitude.
_CROSSTALK = {
    "tone": """    d1 = get_drive_line(q1)
    r0 = get_readout_line(q0)
    drive(d1, gaussian(80, 0.06, 20.0))
    shift_frequency(r0.tone, {a} * 1.0e6)
    readout(r0, square(200, 0.05))
    drive(d1, gaussian(80, 0.05, 20.0))
""",
    "amplitude": """    d1 = get_drive_line(q1)
    r0 = get_readout_line(q0)
    drive(d1, gaussian(80, 0.06, 20.0))
    readout(r0, square(200, {a} * 2.0))
    drive(d1, gaussian(80, 0.05, 20.0))
""",
    "amplitude_product": """    d1 = get_drive_line(q1)
    r0 = get_readout_line(q0)
    drive(d1, gaussian(80, 0.06, 20.0))
    readout(r0, square(200, {a} * {b}))
    drive(d1, gaussian(80, 0.05, 20.0))
""",
    "phase_product": """    d1 = get_drive_line(q1)
    r0 = get_readout_line(q0)
    shift_phase(d1.tone, {a} * {b} * 10.0)
    drive(d1, gaussian(80, 0.06, 20.0))
    shift_phase(r0.tone, {a} * {b})
    readout(r0, square(200, 0.05))
    drive(d1, gaussian(80, 0.05, 20.0))
""",
}


@pytest.fixture(scope="module")
def kernels(tmp_path_factory):
    """``kernels(name)``: the kernel of a body with float arguments a and b,
    the kernel with A and B written in, and how many qudits they take.
    Bodies with a ``placed_`` name take their qudits at run time."""
    bodies = dict(_BODIES)
    bodies.update({f"crosstalk_{name}": body for name, body in _CROSSTALK.items()})
    bodies["placed_two"] = _PLACED
    text = "import cudaq_pulse as pulse\n"
    for name, body in bodies.items():
        kind = ": pulse.Qudit" if name.startswith("placed_") else ""
        qudits = f"q0{kind}" + (f", q1{kind}" if "q1" in body else "")
        text += f"\n\n@pulse.kernel\ndef product_{name}({qudits}, a: float, b: float):\n"
        text += body.format(a="a", b="b")
        text += f"\n\n@pulse.kernel\ndef constant_{name}({qudits}):\n"
        text += body.format(a=repr(A), b=repr(B))
    path = tmp_path_factory.mktemp("float_arguments") / "float_argument_kernels.py"
    path.write_text(text)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield lambda name: (
        getattr(module, f"product_{name}"),
        getattr(module, f"constant_{name}"),
        2 if "q1" in bodies[name] else 1,
    )
    del sys.modules[spec.name]


def _lattice(count=2):
    """Transmons in a line; qudit 0 has a Hahn-echo T2, twice its T2*."""
    system = pulse.quantum_system(f"transmon_lattice:{count}")
    qudits = system.physical_qudits
    echo = qudits[0].replace(t2_echo_us=2 * qudits[0].t2_star_us)
    return system.replace(qudits={**qudits, 0: echo})


def _short_lived(system):
    """*system* with a tenth of qudit 0's T1."""
    qudits = system.physical_qudits
    return system.replace(qudits={**qudits, 0: qudits[0].replace(t1_us=qudits[0].t1_us / 10)})


def _calls(system, kernels, qudits=(0, 1)):
    """The call of the kernel with arguments at (A, B) and of the one with
    constants, on *system*'s *qudits* (as many as the kernels take)."""
    product, constant, count = kernels
    handles = [system.qudits[i] for i in qudits][:count]
    return (
        pulse.compile(product, quantum_system=system).lower(*handles, A, B),
        pulse.compile(constant, quantum_system=system).lower(*handles),
    )


def _difference(a, b, tolerance=1e-12):
    """What differs between two simulation results, or None: the state by
    more than *tolerance*, the shots' records, the levels, the times, the
    branches' levels, or a branch's probability by more than *tolerance*."""
    if a.dims != b.dims:
        return f"levels {a.dims} and {b.dims}"
    if a.times_ns != b.times_ns:
        return f"times {a.times_ns} and {b.times_ns}"
    state = float(np.abs(np.asarray(a.density_matrix) - np.asarray(b.density_matrix)).max())
    if state > tolerance:
        return f"states by {state:.3g}"
    if (a.records is None) != (b.records is None):
        return "records and none"
    if a.records is not None and not np.array_equal(a.records, b.records):
        return "the records"
    if [x.levels for x in a.branches] != [x.levels for x in b.branches]:
        return "the branches' levels"
    weights = max(
        (abs(x.probability - y.probability) for x, y in zip(a.branches, b.branches, strict=True)),
        default=0.0,
    )
    return f"a branch's probability by {weights:.3g}" if weights > tolerance else None


def _check(monkeypatch, with_arguments, with_constants, simulate=pulse.simulate, **options):
    """Simulate both calls: the same result, from one simulation each, over
    the same intervals. Returns the constants' result."""
    intervals, simulations = [], []
    evolve, compiled = simulation._CpuBackend.evolve, simulation._simulate_compiled

    def evolved(self, state, entries, t0, t1):
        intervals.append((t0, t1))
        return evolve(self, state, entries, t0, t1)

    def simulated(*args, **given):
        simulations.append(len(intervals))
        return compiled(*args, **given)

    monkeypatch.setattr(simulation._CpuBackend, "evolve", evolved)
    monkeypatch.setattr(simulation, "_simulate_compiled", simulated)
    expected = simulate(with_constants, **options)
    constants = (list(intervals), list(simulations))
    del intervals[:], simulations[:]
    assert _difference(simulate(with_arguments, **options), expected) is None
    assert (intervals, simulations) == constants
    assert intervals
    return expected


def _moved(result):
    """Whether a simulation from the ground state left it: one that did not
    would compare nothing."""
    return abs(np.asarray(result.density_matrix)[0, 0] - 1.0) > 1e-9


@pytest.mark.parametrize("name", _DRIVES + _TONES)
def test_a_drive_or_a_tone_change_simulates_as_with_the_values(name, kernels, monkeypatch):
    assert _moved(_check(monkeypatch, *_calls(_lattice(), kernels(name)), levels=2))


_READOUTS = {
    "ideal": {},
    "model": {"readout": "model"},
    "model_with_decay": {"readout": "model_with_decay"},
    "shots": {"shots_count": 100, "seed": 5},
    "sampled": {"shots_count": 40, "seed": 5, "branches": "sampled"},
}


# Level 0 runs the first 2; the others each catch a fault the cover misses.
@pytest.mark.each_value(
    keep=[
        "m_late-ideal",
        "m_phase_in_arm-model",
        "m_after_measure_no_if-sampled",
        "m_two_measurements-sampled",
    ]
)
@pytest.mark.parametrize("readout", list(_READOUTS))
@pytest.mark.parametrize("name", _MEASURED)
def test_a_measured_kernel_simulates_as_with_the_values(name, readout, kernels, monkeypatch):
    with_arguments, with_constants = _calls(_lattice(), kernels(name))
    options = _READOUTS[readout]
    assert _moved(_check(monkeypatch, with_arguments, with_constants, levels=2, **options))


# Level 0 runs the first; the others each catch a fault the cover misses.
@pytest.mark.each_value(keep=["amplitude_product-ideal", "tone-ideal"])
@pytest.mark.parametrize("readout", ["ideal", "model"])
@pytest.mark.parametrize("name", list(_CROSSTALK))
def test_a_readout_with_crosstalk_simulates_as_with_the_values(name, readout, kernels, monkeypatch):
    system = pulse.quantum_system("transmon_surface17").replace(
        readout_crosstalk=[ReadoutCrosstalk(resonator_of=14, qudit=4, chi_hz=-20e3)]
    )
    calls = _calls(system, kernels(f"crosstalk_{name}"), qudits=(14, 4))
    assert _moved(_check(monkeypatch, *calls, levels=2, readout=readout))


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["qudits1-ideal"])
@pytest.mark.parametrize(
    "options",
    [
        {"levels": 2},
        {"levels": 2, "readout": "model", "shots_count": 20, "seed": 4},
        {"levels": 3, "readout": "model_with_decay"},
    ],
    ids=["ideal", "model", "model_with_decay"],
)
@pytest.mark.parametrize("qudits", [(0, 1), (2, 0), (1, 2)])
def test_a_call_placed_on_other_qudits_simulates_as_with_the_values(
    qudits, options, kernels, monkeypatch
):
    system = pulse.quantum_system("transmon_lattice:3")
    product, constant, _ = kernels("placed_two")
    first = pulse.compile(product).lower(system.qudits[0], system.qudits[1], 0.01, 5.0)
    placed = first.bind([A, B], qudits, system)
    with_constants = pulse.compile(constant).lower(*(system.qudits[i] for i in qudits))
    assert _moved(_check(monkeypatch, placed, with_constants, **options))
    assert (placed.carriers, placed.arguments) == (qudits, (A, B))


# Options of the simulation with a value that is not the default, each with
# options that give another result: simulated without the first, the kernel
# with constants would not give what it gives with it.
_OPTIONS = {
    "levels": ({"levels": 3}, {"levels": 2}),
    "levels by qudit": ({"levels": {0: 3}}, {"levels": 2}),
    "initial_state": ({"levels": 2, "initial_state": [0, 1]}, {"levels": 2}),
    "shots_count": ({"levels": 2, "shots_count": 200, "seed": 3}, {"levels": 2, "seed": 3}),
    "seed": (
        {"levels": 2, "shots_count": 200, "seed": 3},
        {"levels": 2, "shots_count": 200, "seed": 4},
    ),
    "t_start": ({"levels": 2, "t_start": 30.0}, {"levels": 2}),
    "t_end": ({"levels": 2, "t_end": 125.0}, {"levels": 2}),
    "dt_ns": ({"levels": 2, "dt_ns": 0.5}, {"levels": 2}),
    "dephasing": ({"levels": 2, "dephasing": "t2_echo"}, {"levels": 2}),
    "quantum_system": ({"levels": 2, "quantum_system": _short_lived}, {"levels": 2}),
    "branches": (
        {"levels": 2, "shots_count": 50, "seed": 7, "branches": "sampled"},
        {"levels": 2, "shots_count": 50, "seed": 7},
    ),
    "every option": (
        {
            "levels": 3,
            "initial_state": [0, 1, 0],
            "shots_count": 30,
            "seed": 9,
            "t_start": 30.0,
            "t_end": 130.0,
            "dt_ns": 0.125,
            "integrator": "rk4",
            "dephasing": "t2_echo",
            "readout": "model_with_decay",
            "latency_branching": True,
            "quantum_system": _short_lived,
            "branches": "sampled",
        },
        {"levels": 3},
    ),
}


@pytest.mark.each_value
@pytest.mark.parametrize("name", ["m_both", "m_phase_in_arm"])
@pytest.mark.parametrize("option", list(_OPTIONS))
def test_each_option_of_the_simulation_holds_as_with_the_values(option, name, kernels, monkeypatch):
    system = _lattice()
    with_arguments, with_constants = _calls(system, kernels(name))
    options, others = (dict(o) for o in _OPTIONS[option])
    if "quantum_system" in options:
        options["quantum_system"] = options["quantum_system"](system)
    # What simulate() calls with its options, and which takes a start time too.
    lowered = simulation._simulate_lowered
    expected = _check(monkeypatch, with_arguments, with_constants, lowered, **options)
    assert _difference(expected, lowered(with_constants, **others), 1e-9) is not None


def test_a_simulated_call_is_left_as_it_was_and_its_copies_simulate_alike(kernels, monkeypatch):
    system = _lattice()
    compiled = pulse.compile(kernels("m_both")[0], quantum_system=system)
    q0 = system.qudits[0]
    call, with_constants = _calls(system, kernels("m_both"))
    text = call.mlir()
    expected = _check(monkeypatch, call, with_constants, levels=2)
    assert (call.arguments, call.parameters, call.mlir()) == ((A, B), (), text)
    for again in (
        call,
        pickle.loads(pickle.dumps(call)),
        copy.deepcopy(call),
        call.generic.bind([0.02, 3.0]),
        compiled.lower(q0, np.float64(A), 2),
    ):
        assert _difference(pulse.simulate(again, levels=2), expected) is None
    assert _difference(pulse.simulate(compiled, q0, A, B, levels=2), expected) is None
    assert _difference(pulse.simulate(call.generic, A, B, levels=2), expected) is None


def _products(system, kernels):
    """m_both compiled, and a kernel that drives its argument where m_both
    drives the product of its two."""
    product = kernels("m_both")[0]

    @pulse.kernel
    def affine(q0, amp: float):
        d0 = get_drive_line(q0)
        drive(d0, gaussian(80, amp, 20.0))
        if readout(get_readout_line(q0), square(200, 0.05)):
            drive(d0, gaussian(80, amp, 20.0))

    return (
        pulse.compile(product, quantum_system=system),
        pulse.compile(affine, quantum_system=system),
    )


def test_each_of_many_calls_simulates_with_its_own_values(kernels):
    """More values, and more intervals, than a module keeps lowerings for."""
    system = pulse.quantum_system("transmon_lattice:2")
    q0 = system.qudits[0]
    product, affine = _products(system, kernels)
    values = [(0.01 + 0.0005 * k, 2.0 - 0.004 * k) for k in range(150)]
    values += [values[0], (0.0, 2.0), (-0.0, 2.0), (0.03, 2.0), (0.030000000000000002, 2.0)]
    values += [(0.0300001, 2.0), (0.03, 2.0000001)]
    for a, b in values:
        result = pulse.simulate(product.lower(q0, a, b), levels=2)
        expected = pulse.simulate(affine.lower(q0, a * b), levels=2)
        assert _difference(result, expected) is None, (a, b)
    call, reference = product.lower(q0, A, B), affine.lower(q0, A * B)
    for k in range(150):
        result = pulse.simulate(call, levels=2, t_end=100.0 + 0.25 * k)
        expected = pulse.simulate(reference, levels=2, t_end=100.0 + 0.25 * k)
        assert _difference(result, expected) is None, k
    first = pulse.simulate(product.lower(q0, 0.01, 2.0), levels=2)
    other = pulse.simulate(product.lower(q0, 0.02, 2.0), levels=2)
    assert _difference(first, other, 1e-9) is not None


def test_threads_simulate_calls_of_one_kernel_each_with_its_values(kernels):
    system = pulse.quantum_system("transmon_lattice:2")
    q0 = system.qudits[0]
    product, affine = _products(system, kernels)
    amplitudes = [0.01 + 0.002 * k for k in range(5)]
    expected = [pulse.simulate(affine.lower(q0, a * B), levels=2) for a in amplitudes]
    shared = [product.lower(q0, a, B) for a in amplitudes]
    wrong = []

    def work(thread):
        try:
            for n in range(12):
                k = (thread + n) % 5
                call = shared[k] if n % 2 else product.lower(q0, amplitudes[k], B)
                difference = _difference(pulse.simulate(call, levels=2), expected[k])
                if difference is not None:
                    wrong.append((thread, n, difference))
        except Exception as error:  # the assertion below shows it
            wrong.append((thread, repr(error)))

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert wrong == []


def test_a_handler_that_fails_runs_once_for_a_call_with_float_arguments():
    control = pulse.ControlSystem(
        links={"gpu": pulse.classical.Link(fixed_ns=100, bytes_per_ns=10, feedback_ns=50)}
    )

    @pulse.classical(min_latency_ns=200, nominal_latency_ns=300, max_latency_ns=400, link="gpu")
    def decode(s: pulse.Bits) -> pulse.Bits:
        return [s[0]]

    @pulse.kernel
    def feedback(q0, amp: float, scale: float):
        d0 = get_drive_line(q0)
        r0 = get_readout_line(q0)
        drive(d0, gaussian(80, amp * scale, 20.0))
        sync(d0, r0)
        m = readout(r0, square(500, 0.05))
        in_time, corrected = decode.submit([m]).result(timeout=350 * pulse.ns)
        if in_time:
            if corrected[0]:
                drive(d0, square(20, amp * scale))

    system = pulse.quantum_system("transmon_surface17")
    call = pulse.compile(feedback, control_system=control).lower(system.qudits[0], 0.05, 2.0)
    ran = []

    def handler(bits):
        ran.append(bits)
        raise RuntimeError("decoder offline")

    with pytest.raises(RuntimeError, match="decoder offline"):
        pulse.simulate(call, levels=2, handlers={"decode": handler})
    assert len(ran) == 1
