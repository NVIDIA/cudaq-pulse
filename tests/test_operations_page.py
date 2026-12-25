# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""docs/user_guide/operations.rst runs, and its blocks do what it says of them.

The page's Python blocks run in order in one namespace, and each kernel they
define is lowered on the system the page uses it with: ``detune`` on the pair
it is written for, the others on ``transmon_surface17``. The page has no output
blocks, so what its prints, comments and prose say of a block is asserted
here."""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace

import cudaq_pulse as pulse
import pytest

from tests.test_tutorials import _runnable, code_blocks

_PAGE = Path(__file__).resolve().parents[1] / "docs" / "user_guide" / "operations.rst"

pytestmark = pytest.mark.skipif(not _PAGE.is_file(), reason="needs the source tree's docs/")

# The page's kernels, in the order it defines them, and what each is lowered
# with after its qudits.
_KERNELS = {
    "measure": (0.25,),
    "detune": (0.31, 60),
    "t_state": (),
    "pi_pulses": (),
    "rabi": (math.pi,),
    "rabi_length": (math.pi,),
    "combined_waveform": (40,),
    "x90": (0.1, 0.2),
}


@pytest.fixture(scope="module")
def page():
    """The page's names, kernels and prints after its blocks ran."""
    names: dict = {"__name__": "operations_page"}
    kernels, printed, ran, pair = [], [], 0, None
    for number, (classes, code, _) in enumerate(code_blocks(_PAGE), 1):
        if not _runnable(classes):
            continue
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(code, f"{_PAGE.name}, block {number}", "exec", dont_inherit=True), names)
        ran += 1
        if out.getvalue():
            printed.append(out.getvalue().splitlines())
        for name, value in names.items():
            if isinstance(value, pulse.Kernel) and all(value is not k for _, k in kernels):
                kernels.append((name, value))
                if name == "detune":
                    pair = names["qs"]
    assert ran >= 9
    assert [name for name, _ in kernels] == list(_KERNELS)
    return SimpleNamespace(
        names=names, kernels=dict(kernels), printed=printed, pair=pair, qs=names["qs"]
    )


def _lower(page, name, *args):
    """The page's kernel *name* on its system, with *args* or those of ``_KERNELS``."""
    qudits = (
        (page.pair.qudits[0], page.pair.qudits[1]) if name == "detune" else (page.qs.qudits[0],)
    )
    return page.kernels[name].lower(*qudits, *(args or _KERNELS[name]))


def test_the_page_runs_and_lowers_its_kernels(page):
    assert page.pair.name == "pair" and page.qs.name == "transmon_surface17"
    for name in _KERNELS:
        # combined_waveform builds waveforms and plays none.
        assert bool(_lower(page, name).schedule) == (name != "combined_waveform"), name


def test_what_the_blocks_print(page):
    params, (amplitude,), compiles, (swept,) = page.printed
    assert len(params) == 4
    assert amplitude.startswith("0.1279")
    assert page.names["area_ns"] == pytest.approx(23.93, abs=5e-3)
    assert compiles == ["1"]
    lengths, compiled = swept.rsplit(" ", 1)
    assert compiled == "1"

    # Each length is the one a compile for that value gives.
    def written(area):
        @pulse.kernel
        def rabi_length(q):
            d = get_drive_line(q)
            drive(d, gaussian(amplitude=0.05, area=area, tone=d.tone))

        (event,) = rabi_length.lower(page.qs.qudits[0]).schedule
        return float(event.duration_cycles)

    assert json.loads(lengths) == [written(math.pi * k / 4) for k in range(1, 5)]


def test_the_probe_of_the_acquire_example_and_its_window(page):
    detail = _lower(page, "measure").detail()
    assert [(e.kind, e.duration_cycles) for e in detail.events] == [("probe", 400)]
    (window,) = detail.acquisitions
    assert (window.offset_cycles, window.window_cycles) == (64, 320)
    assert window.levels == ((0.0, 0.0, 0.25), (1.0, 0.0, 0.0))
    levels = inspect.signature(pulse.ops.acquire).parameters["levels"]
    assert levels.default == ((0, 0, 0), (1, 0, 0))


def test_the_pulses_and_lines_of_the_coupling_example(page):
    lowered = page.names["lowered"]
    assert [(line.role, line.qudits) for line in lowered.lines] == [
        ("coupling", (0,)),
        ("coupling", (0, 1)),
        ("drive", (0,)),
    ]
    (qudit, _), (coupling,) = page.pair.physical_qudits.values(), page.pair.couplings
    assert [line.component for line in lowered.lines[:2]] == [qudit.tuning, coupling.control]
    assert [(e.kind, e.line, e.qudit, e.duration_cycles) for e in lowered.schedule] == [
        ("drive", 0, 0, 60),
        ("drive", 0, 0, 60),
        ("wait", 1, 0, 40),
    ]


def test_the_coupling_example_is_simulated_and_not_exported(page):
    from cudaq_pulse.classical import emulation
    from cudaq_pulse.summary import summary

    lowered = page.names["lowered"]
    refused = [
        lowered.export_to_controller,
        lowered.export_to_emulator,
        lambda: emulation.emulate(lowered),
        lambda: lowered.mlir("qop"),
        lambda: lowered.mlir("cudm"),
        lambda: lowered.mlir("llvm"),
        lambda: summary(lowered),
    ]
    for call in refused:
        with pytest.raises(pulse.UnsupportedError, match="holds a coupling line"):
            call()
    # A short one: the 60-cycle pulses of the page take far longer.
    result = pulse.simulate(page.kernels["detune"], *page.pair.qudits, 0.31, 2)
    assert result.density_matrix.shape == (9, 9)


def test_the_t_state_is_a_y90_and_a_virtual_z(page):
    q = page.qs.qudits[0]
    turns = [q.get_calibration(g).phase_rad for g in (pulse.gates.Z, pulse.gates.S, pulse.gates.T)]
    assert turns == pytest.approx([math.pi, math.pi / 2, math.pi / 4])
    events = _lower(page, "t_state").export_to_controller()["events"]
    assert [(e["kind"], e["duration_cycles"]) for e in events] == [
        ("drive", 80),
        ("frame_update", 0),
    ]
    assert (events[1]["op"], events[1]["value"]) == ("shift_phase", turns[2])
    # The state is returned rotating with the qudit's tone: |+>, which the T's
    # phase shift has not moved.
    rho = pulse.simulate(page.kernels["t_state"], q).density_matrix
    assert rho[0, 1].real == pytest.approx(0.5, abs=0.03)
    assert rho[0, 1].imag == pytest.approx(0, abs=0.01)


def test_each_area_pulse_has_what_it_was_not_given_solved(page):
    events = _lower(page, "pi_pulses").export_to_controller()["events"]
    given, short, clear, ladder = [e["waveform"]["params"] for e in events]
    x = page.qs.qudits[0].get_calibration(pulse.gates.X)
    assert round(x.amplitude, 4) == 0.1313
    assert (given["duration"], given["amplitude"]) == (80, x.amplitude)
    # The fewest whole cycles that reach the area under the amplitude.
    cycles = short["duration"]
    assert short["amplitude"] <= 0.2 < short["amplitude"] * cycles / (cycles - 1)
    # The shortest clear Gaussian and DRAG at 184 MHz.
    assert clear["duration"] == ladder["duration"] == 73
    area = 80 * x.amplitude
    assert [p["duration"] * p["amplitude"] for p in (short, clear)] == pytest.approx([area] * 2)
    # The 1-2 transition is sqrt(2) faster.
    assert 73 * ladder["amplitude"] * math.sqrt(2) == pytest.approx(area)
    assert [p["sigma"] for p in (given, short, clear, ladder)] == [20, cycles / 4, 18.25, 18.25]
    # beta is -1 / alpha, in cycles of the 2 GHz clock.
    alpha = page.qs.physical_qudits[0].anharmonicity_hz
    assert ladder["beta"] == pytest.approx(-2.0e9 / (2 * math.pi * alpha))


def test_the_calibrations_derived_from_the_stored_area_follow_it(page):
    from cudaq_pulse.quantum_systems import DragPulse

    tuned, stored = page.names["tuned"], page.names["stored"]
    amplitude = page.names["amplitude"]
    derived = [
        tuned.qudits[0].get_calibration(g).amplitude
        for g in (pulse.gates.X90, pulse.gates.Y, pulse.gates.Y90)
    ]
    assert derived == pytest.approx([amplitude / 2, amplitude, amplitude / 2])
    x = DragPulse(duration_ns=40.0, sigma_ns=10.0, amplitude=0.1)
    plain = stored.replace(
        qudits={0: stored.physical_qudits[0].replace(calibrations={pulse.gates.X: x})}
    )
    assert "area_rad" in json.dumps(tuned.as_dict())
    assert "area_rad" not in json.dumps(plain.as_dict())


def test_a_runtime_area_scales_the_amplitude(page):
    x = page.qs.qudits[0].get_calibration(pulse.gates.X)
    for area in (math.pi, -math.pi / 2):
        (event,) = _lower(page, "rabi", area).export_to_controller()["events"]
        params = event["waveform"]["params"]
        assert params["duration"] == 80
        assert params["amplitude"] == pytest.approx(x.amplitude * area / math.pi)


def test_the_waveform_operators_are_the_functions_their_comments_name(page):
    @pulse.kernel
    def operators(q):
        d = get_drive_line(q)
        a, b = gaussian(40, 0.5, 8 * pulse.ns), gaussian(40, 0.3, 5 * pulse.ns)
        drive(d, a + b)
        drive(d, 0.5 * a)
        drive(d, -a)

    @pulse.kernel
    def functions(q):
        d = get_drive_line(q)
        a, b = gaussian(40, 0.5, 8 * pulse.ns), gaussian(40, 0.3, 5 * pulse.ns)
        drive(d, wf_add(a, b))
        drive(d, wf_scale(a, 0.5))
        drive(d, wf_neg(a))

    def played(kernel):
        events = kernel.lower(page.qs.qudits[0]).export_to_controller()["events"]
        return [e["waveform"] for e in events]

    assert played(operators) == played(functions)
    # The DRAG pulse of a shape: amp * envelope + 1j * beta * derivative(envelope).
    (event,) = _lower(page, "x90").export_to_controller()["events"]
    in_phase, quadrature = event["waveform"]["of"]
    assert (in_phase["params"]["factor"], in_phase["of"][0]["shape"]) == (0.1, "cosine")
    slope, factor = quadrature["of"]
    assert (slope["shape"], factor["params"]["amplitude_imag"]) == ("derivative", 0.2)


@pulse.kernel
def _no_tone(q):
    drive(get_drive_line(q), gaussian(40, area=math.pi))


@pulse.kernel
def _readout_tone(q):
    readout_line = get_readout_line(q)
    probe(readout_line, gaussian(40, area=math.pi, tone=readout_line.tone))


@pulse.kernel
def _runtime_qudit(q: pulse.Qudit):
    d = get_drive_line(q)
    drive(d, gaussian(40, area=math.pi, tone=d.tone))


@pulse.kernel
def _other_qudit(q, r):
    drive(get_drive_line(r), gaussian(40, area=math.pi, tone=get_drive_line(q).tone))


@pulse.kernel
def _on_readout(q):
    probe(get_readout_line(q), gaussian(40, area=math.pi, tone=get_drive_line(q).tone))


@pulse.kernel
def _on_coupling(q):
    drive(get_coupling_line(q), gaussian(40, area=math.pi, tone=get_drive_line(q).tone))


@pulse.kernel
def _all_three_given(q):
    d = get_drive_line(q)
    drive(d, gaussian(40, amplitude=0.1, area=math.pi, tone=d.tone))


@pulse.kernel
def _runtime_area_with_sigma(q, area: float):
    d = get_drive_line(q)
    drive(d, gaussian(area=area, sigma=20.0, tone=d.tone))


@pulse.kernel
def _complex_at_baseband(q):
    drive(get_coupling_line(q), square(20, 0.1j))


@pulse.kernel
def _drag_at_baseband(q):
    drive(get_coupling_line(q), drag(20, 0.1, 5.0, 1.0))


@pulse.kernel
def _charge_coupled(a, b):
    drive(get_coupling_line(a, b), square(20, 0.1))


@pytest.mark.parametrize(
    ("kernel", "args", "message"),
    [
        (_no_tone, (), "needs tone="),
        (_readout_tone, (), "tone of a readout line"),
        (_runtime_qudit, (), "this qudit is a runtime parameter"),
        (_other_qudit, (1,), "driven on the drive line of qudit 1"),
        (_on_readout, (), "driven on a readout line"),
        (_on_coupling, (), "driven on a coupling line"),
        (_all_three_given, (), "given a duration, an amplitude and an area"),
        (_runtime_area_with_sigma, (1.0,), "give the duration, or leave sigma out"),
        (_complex_at_baseband, (), "plays a real waveform"),
        (_drag_at_baseband, (), "plays a real waveform"),
        # Qudits 13 and 0 of the chip are coupled through charge.
        (_charge_coupled, (13,), r"CouplingLine\(0\) or CouplingLine\(13\)"),
    ],
)
def test_the_calls_the_page_says_are_refused(page, kernel, args, message):
    # Qudit 0, then each int of args is a qudit and each float a value.
    call = [page.qs.qudits[a] if isinstance(a, int) else a for a in (0, *args)]
    with pytest.raises(pulse.CompilationError, match=message):
        kernel.lower(*call)
