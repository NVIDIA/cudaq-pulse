# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Named lines: ``DriveLine(..., name=)``, ``get_drive_line(q, line=)`` and
the whole-line form, two lines of a role on one qudit, and a drive line's
own transition, Rabi scale and calibrations."""

from __future__ import annotations

import math
import pickle
import re

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.controller import DriveLine, ReadoutLine
from cudaq_pulse.quantum_systems.base import DragPulse

EF = DriveLine(0, name="ef", transition=(1, 2), amplitude_scale_rad_per_ns=0.08)
X90 = DragPulse(duration_ns=40.0, sigma_ns=10.0, amplitude=0.2)


def _qutrit(*lines):
    control = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=list(lines), readout_lines=[0])]
    )
    return pulse.quantum_system("transmon_surface17", layout=[0], control_system=control)


def _beam(*lines):
    control = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=list(lines), readout_lines=[0, 1, 2])]
    )
    return pulse.quantum_system("transmon_surface17", layout=[0, 1, 2], control_system=control)


QPU = _qutrit(DriveLine(0, name="ge"), EF)


@pulse.kernel
def ef_rabi(q, amplitude: float, cycles: int):
    ge = get_drive_line(q, line="ge")
    drive(ge, ge.get_calibration(pulse.gates.X))
    ef = get_drive_line(q, line="ef")
    sync(ge, ef)
    drive(ef, square(cycles, amplitude))


@pulse.kernel
def main_ef_rabi(q, amplitude: float, cycles: int):
    d = get_drive_line(q)
    drive(d, d.get_calibration(pulse.gates.X))
    drive(d, square(cycles, amplitude), tone=d.tones[(1, 2)])


# ── The line ────────────────────────────────────────────────────────────────


def test_a_line_without_the_new_keywords_is_the_plain_line():
    line = DriveLine(0, name=None, transition=None)
    assert type(line) is DriveLine and line == DriveLine(0)
    assert line.name is None and line.transition is None and not hasattr(line, "calibrations")
    assert pickle.loads(pickle.dumps(DriveLine([0, 1], max_concurrent_tones=2))) == DriveLine(
        [0, 1], max_concurrent_tones=2
    )


def test_a_line_with_extras_compares_pickles_and_reads_back():
    line = DriveLine([0, 1, 2], broadcast=True, name="raman", calibrations={pulse.gates.X90: X90})
    assert line.name == "raman" and line.broadcast and line.qudits == (0, 1, 2)
    assert line != DriveLine([0, 1, 2], broadcast=True)
    assert line == DriveLine([0, 1, 2], broadcast=True, name="raman", calibrations={"x90": X90})
    assert hash(line) == hash(pickle.loads(pickle.dumps(line)))
    assert pickle.loads(pickle.dumps(line)) == line
    assert repr(EF) == (
        "DriveLine(0, name='ef', transition=(1, 2), amplitude_scale_rad_per_ns=0.08)"
    )
    assert ReadoutLine([0, 1], max_concurrent_tones=2, name="feed").name == "feed"


def test_a_system_file_holds_what_a_line_states():
    data = QPU.as_dict()
    assert data["control_system"]["controllers"][0]["drive_lines"] == [
        {"qudit": 0, "name": "ge"},
        {"qudit": 0, "name": "ef", "transition": [1, 2], "amplitude_scale_rad_per_ns": 0.08},
    ]
    assert pulse.QuantumSystem.from_dict(data) == QPU
    assert pickle.loads(pickle.dumps(QPU)) == QPU
    calibrated = _qutrit(DriveLine(0, name="ef", transition=(1, 2), calibrations={"x": X90}))
    lines = calibrated.as_dict()["control_system"]["controllers"][0]["drive_lines"]
    assert lines[0]["calibrations"][0]["transition"] == [1, 2]
    assert pulse.QuantumSystem.from_dict(calibrated.as_dict()) == calibrated


def test_a_file_without_names_reads_as_before():
    plain = _qutrit(0)
    data = plain.as_dict()
    assert data["control_system"]["controllers"][0]["drive_lines"] == [0]
    assert pulse.QuantumSystem.from_dict(data) == plain


def _controller_blocks(lowered, delayed=False):
    """The controller block of each export, /1 ``limits`` and /2
    ``controller`` (format /2 is written for a controller without line
    delays), as JSON text."""
    import json

    blocks = [json.dumps(lowered.export_to_controller(version=1)["limits"], sort_keys=True)]
    if not delayed:
        blocks.append(
            json.dumps(lowered.export_to_controller(version=2)["controller"], sort_keys=True)
        )
    return blocks


def test_the_exports_list_a_named_line_as_its_plain_line():
    # A line's name, transition, Rabi scale and calibrations are in a
    # system file alone: the exports' controller block lists the line as
    # its plain line (a qudit's index, or with a delay its qudit and
    # delay), and gains no key.
    import json

    lowered = pulse.compile(ef_rabi, quantum_system=QPU).lower(QPU.qudits[0], 0.05, 32)
    v1, v2 = (json.loads(text) for text in _controller_blocks(lowered))
    assert v1["drive_lines"] == v2["drive_lines"] == [0, 0]
    delayed = _qutrit(
        DriveLine(0, delay_ns=4.0, name="ge"),
        DriveLine(
            0,
            delay_ns=4.0,
            name="ef",
            transition=(1, 2),
            amplitude_scale_rad_per_ns=0.08,
            calibrations={"x90": X90},
        ),
    )
    lowered = pulse.compile(ef_rabi, quantum_system=delayed).lower(delayed.qudits[0], 0.05, 32)
    (v1,) = (json.loads(text) for text in _controller_blocks(lowered, delayed=True))
    assert v1["drive_lines"] == [{"qudit": 0, "delay_ns": 4.0}] * 2
    held = delayed.as_dict()["control_system"]["controllers"][0]["drive_lines"]
    assert held[1]["name"] == "ef" and held[1]["calibrations"][0]["transition"] == [1, 2]
    for text in _controller_blocks(lowered, delayed=True):
        for key in ("name", "transition", "amplitude_scale_rad_per_ns", "calibrations"):
            assert f'"{key}"' not in text


def test_the_exports_do_not_depend_on_a_named_line_made_elsewhere(monkeypatch):
    # The export of a system without named lines is the same whether or not
    # the process has made a named line (which turns _Line._named on), also
    # with a line delay, where each line is written out.
    from cudaq_pulse import _system

    @pulse.kernel
    def rabi(q):
        drive(get_drive_line(q), square(16, 0.1))

    qs = pulse.quantum_system(
        "transmon_surface17",
        layout=[0, 1],
        control_system=pulse.ControlSystem(
            controllers=[
                pulse.Controller(drive_lines=[0, DriveLine(1, delay_ns=4.0)], readout_lines=[0, 1])
            ]
        ),
    )
    blocks = []
    for made in (False, True):
        monkeypatch.setattr(_system._Line, "_named", made)
        lowered = pulse.compile(rabi, quantum_system=qs).lower(qs.qudits[0])
        blocks.append(_controller_blocks(lowered, delayed=True))
    assert blocks[0] == blocks[1]
    assert '"drive_lines": [0, {"delay_ns": 4.0, "qudit": 1}]' in blocks[0][0]


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: ReadoutLine(0, calibrations={}), "a ReadoutLine takes name="),
        (lambda: DriveLine(0, name=""), "non-empty str"),
        (lambda: DriveLine(0, amplitude_scale_rad_per_ns=-1.0), "positive number"),
        (lambda: DriveLine(0, transition=(2, 1)), "lower < upper"),
        (lambda: DriveLine(0, title="x"), "unexpected keyword argument 'title'"),
        (
            lambda: pulse.Controller(drive_lines=[0, DriveLine(0, transition=(1, 2))]),
            "lists a carrier twice",
        ),
        (
            lambda: _qutrit(DriveLine(0, name="ef"), DriveLine(0, name="ef", transition=(1, 2))),
            "lists a carrier twice",
        ),
        (
            lambda: _qutrit(DriveLine(0, name="ge", delay_ns=4.0), EF),
            "different delays",
        ),
    ],
)
def test_lines_that_cannot_be_told_apart_are_refused(make, message):
    with pytest.raises((ValueError, TypeError)) as error:
        make()
    assert message in str(error.value) or any(
        message in p.message for p in getattr(error.value, "problems", ())
    )


def test_two_named_lines_on_two_controllers_are_refused():
    left = pulse.Controller(drive_lines=[DriveLine(0, name="ge")])
    right = pulse.Controller(drive_lines=[EF])
    with pytest.raises(pulse.QuantumSystemDefinitionError) as error:
        pulse.ControlSystem(controllers=[left, right])
    assert any("two controllers" in p.message for p in error.value.problems)
    # The line of qudit 0 on each controller: one problem, which says why.
    raman = DriveLine([0, 1], broadcast=True, name="raman", frequency_hz=4.0e9)
    with pytest.raises(pulse.QuantumSystemDefinitionError) as error:
        pulse.ControlSystem(
            controllers=[
                pulse.Controller(drive_lines=[raman]),
                pulse.Controller(drive_lines=[0, 1]),
            ]
        )
    said = [p.message for p in error.value.problems]
    assert said and all("two controllers" in message for message in said)


# ── Kernels ─────────────────────────────────────────────────────────────────


def test_a_qudit_two_lines_reach_needs_line():
    @pulse.kernel
    def plain(q):
        drive(get_drive_line(q), square(8, 0.1))

    with pytest.raises(pulse.CompilationError, match="name the one to take"):
        pulse.compile(plain, quantum_system=QPU).lower(QPU.qudits[0])

    @pulse.kernel
    def unknown(q):
        drive(get_drive_line(q, line="gf"), square(8, 0.1))

    with pytest.raises(pulse.CompilationError) as error:
        pulse.compile(unknown, quantum_system=QPU).lower(QPU.qudits[0])
    assert str(error.value) == (
        "get_drive_line(): qudit 0 has no drive line named 'gf'; its drive lines are named "
        "'ef', 'ge'"
    )


@pulse.kernel
def drive_named_x(q):
    drive(get_drive_line(q, line="x"), square(8, 0.1))


@pulse.kernel
def read_named_x(q):
    drive(get_readout_line(q, line="x"), square(8, 0.1))


def _three(drive_lines):
    control = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=list(drive_lines), readout_lines=[0, 1, 2])]
    )
    return pulse.quantum_system("transmon_surface17", layout=[0, 1, 2], control_system=control)


def _refused(kernel, system, *qudits):
    with pytest.raises(pulse.CompilationError) as error:
        pulse.compile(kernel, quantum_system=system).lower(*qudits)
    return str(error.value)


def test_line_on_a_system_that_names_no_line_names_the_qudit():
    # Before the fix: "get_drive_line: keyword-only parameters".
    system = _three([0, 1, 2])
    assert _refused(drive_named_x, system, system.qudits[1]) == (
        "get_drive_line(): qudit 1 has no drive line named 'x'; its drive line has no name "
        "(get_drive_line(q) takes it); a drive line is named where it is declared, as "
        "DriveLine(1, name='x')"
    )
    assert _refused(read_named_x, system, system.qudits[0]).startswith(
        "get_readout_line(): qudit 0 has no readout line named 'x'; its readout line has no name"
    )
    with pytest.raises(pulse.CompilationError, match="qudit 1 has no drive line named 'x'"):
        pulse.simulate(drive_named_x, system.qudits[1], levels=2, dt_ns=0.5)

    @pulse.kernel
    def whole():
        drive(get_drive_line(line="x"), square(8, 0.1))

    assert _refused(whole, system).startswith(
        "get_drive_line(): the control system has no drive line named 'x'; a drive line is named"
    )

    @pulse.kernel
    def not_a_name(q):
        drive(get_drive_line(q, line=3), square(8, 0.1))

    with pytest.raises(pulse.CompilationError, match="line= is the name of a drive line, a str"):
        pulse.compile(not_a_name, quantum_system=system).lower(system.qudits[0])


def test_line_without_a_control_system_says_there_is_none():
    system = pulse.quantum_system("transmon_surface17", layout=[0, 1])
    assert _refused(drive_named_x, system, system.qudits[1]) == (
        "get_drive_line(): qudit 1 has no drive line named 'x'; the quantum system has no "
        "control system, so no line has a name (get_drive_line(q) takes the qudit's own); a "
        "line is named in a control system, as DriveLine(1, name='x')"
    )


@pytest.mark.parametrize(
    ("lines", "names"),
    [
        ([0, 2], ""),
        ([DriveLine(0, name="ge"), 2], "; the control system's drive lines are named 'ge'"),
    ],
    ids=["plain_lines", "named_lines"],
)
def test_line_on_a_qudit_without_a_line_of_its_role_says_so(lines, names):
    # Not "has no name (get_drive_line(q) takes it)": get_drive_line(q) is refused there too.
    system = _three(lines)
    assert _refused(drive_named_x, system, system.qudits[1]) == (
        "get_drive_line(): qudit 1 has no drive line named 'x'; no drive line of the control "
        "system reaches qudit 1" + names
    )


@pytest.mark.parametrize(
    ("line", "declared"),
    [
        (DriveLine([0, 1]), "DriveLine([0, 1], name='x')"),
        (DriveLine([0, 1, 2], broadcast=True), "DriveLine([0, 1, 2], broadcast=True, name='x')"),
    ],
    ids=["shared", "broadcast"],
)
def test_line_on_a_shared_or_broadcast_line_points_at_its_declaration(line, declared):
    system = _three([line] if line.broadcast else [line, 2])
    assert _refused(drive_named_x, system, system.qudits[1]).endswith(
        f"a drive line is named where it is declared, as {declared}"
    )


def test_line_on_a_qudit_without_named_lines_beside_named_ones():
    system = _three([DriveLine(0, name="ge"), EF, 1, 2])
    assert _refused(drive_named_x, system, system.qudits[1]) == (
        "get_drive_line(): qudit 1 has no drive line named 'x'; its drive line has no name "
        "(get_drive_line(q) takes it); the control system's drive lines are named 'ef', 'ge'"
    )
    # A line with a Rabi scale and no name: the same words as a plain system.
    scaled = _three([DriveLine(0, amplitude_scale_rad_per_ns=0.08), 1, 2])
    plain = _three([0, 1, 2])
    assert _refused(drive_named_x, scaled, scaled.qudits[1]) == _refused(
        drive_named_x, plain, plain.qudits[1]
    )


def test_line_in_a_trace_without_a_quantum_system_is_a_compilation_error():
    from tests._ir import python_ir

    with pytest.raises(pulse.CompilationError, match="no drive line named 'x'"):
        python_ir(drive_named_x, _three([0, 1, 2]).qudits[0])


def test_the_second_line_is_its_own_line_at_its_transitions_tone():
    lowered = pulse.compile(ef_rabi, quantum_system=QPU).lower(QPU.qudits[0], 0.05, 32)
    f12 = QPU._line_tones(0, False)[1][(1, 2)]
    lines = lowered.export_to_controller()["lines"]
    assert [(e["line"], e["qudit"]) for e in lines] == [(0, 0), (1, 0)]
    assert lines[0]["native_frequency_hz"] == QPU.frequencies[0]
    assert lines[1]["native_frequency_hz"] == pytest.approx(f12, abs=1e-3)
    drives = [e for e in lowered.export_to_controller()["events"] if e["kind"] == "drive"]
    assert [(d["line"], d["start_cycles"]) for d in drives] == [(0, 0), (1, 80)]
    assert drives[1]["frequency_hz"] == pytest.approx(f12, abs=1e-3)
    assert lowered.export_to_controller(version=2)["lines"][1]["native_frequencies_hz"] == [
        pytest.approx(f12, abs=1e-3)
    ]


def test_the_line_scale_is_the_rabi_rate_of_its_transition():
    q = QPU.qudits[0]
    # What the X pulse leaves in |1>, which the 1-2 drive then turns.
    one = pulse.simulate(ef_rabi, q, 0.0, 200, levels=3, dt_ns=0.05).level_population(1, 0)
    assert one > 0.9
    for cycles in (100, 200, 400):
        p2 = pulse.simulate(ef_rabi, q, 0.25, cycles, levels=3, dt_ns=0.05).level_population(2, 0)
        expected = one * math.sin(0.08 * 0.25 * (cycles / QPU.clock_ghz) / 2) ** 2
        assert p2 == pytest.approx(expected, abs=0.01)


def test_a_line_without_a_scale_drives_as_main_does():
    plain = pulse.quantum_system("transmon_surface17", layout=[0])
    no_scale = _qutrit(DriveLine(0, name="ge"), DriveLine(0, name="ef", transition=(1, 2)))
    for cycles in (16, 64):
        ours = pulse.simulate(ef_rabi, no_scale.qudits[0], 0.05, cycles, levels=3, dt_ns=0.05)
        main = pulse.simulate(main_ef_rabi, plain.qudits[0], 0.05, cycles, levels=3, dt_ns=0.05)
        assert ours.level_population(2, 0) == pytest.approx(main.level_population(2, 0), abs=1e-9)


def test_too_few_levels_for_the_lines_transition_are_refused():
    with pytest.raises(RuntimeError, match="simulate it with levels of at least 3"):
        pulse.simulate(ef_rabi, QPU.qudits[0], 0.05, 32, levels=2, dt_ns=0.05)


# ── Whole lines, called kernels and calibrations ────────────────────────────

BEAM = _beam(
    DriveLine(
        [0, 1, 2],
        broadcast=True,
        frequency_hz=5.0e9,
        name="raman",
        calibrations={pulse.gates.X90: X90},
    )
)


@pulse.kernel
def global_y90():
    raman = get_drive_line(line="raman")
    drive(raman, raman.get_calibration(pulse.gates.Y90))


@pulse.kernel
def by_hand(a, b, c):
    d = get_drive_line(a, b, c)
    drive(d, wf_mul(drag(40 * pulse.ns, 0.2, 10 * pulse.ns, 0.0), square(40 * pulse.ns, 1j)))


def test_a_kernel_without_qudits_takes_a_broadcast_line_and_its_calibration():
    @pulse.kernel
    def outer(a):
        global_y90()

    ours = pulse.compile(outer, quantum_system=BEAM).lower(BEAM.qudits[0])
    hand = pulse.compile(by_hand, quantum_system=BEAM).lower(*BEAM.qudits[0:3])
    (got,) = ours.export_to_controller(sample_rate_ghz=2.0)["events"]
    (want,) = hand.export_to_controller(sample_rate_ghz=2.0)["events"]
    assert (got["line"], got["qudits"], got["start_cycles"], got["duration_cycles"]) == (
        want["line"],
        want["qudits"],
        want["start_cycles"],
        want["duration_cycles"],
    )
    for part in ("re", "im"):
        assert got["samples"][part] == pytest.approx(want["samples"][part], abs=1e-12)


def test_a_broadcast_line_without_its_own_calibration_is_refused():
    @pulse.kernel
    def outer(a):
        raman = get_drive_line(line="raman")
        drive(raman, raman.get_calibration(pulse.gates.X))

    beam = _beam(DriveLine([0, 1, 2], broadcast=True, frequency_hz=5.0e9, name="raman"))
    with pytest.raises(pulse.CompilationError, match="do not publish one and the same"):
        pulse.compile(outer, quantum_system=beam).lower(beam.qudits[0])


@pulse.kernel
def ef_pulse(amplitude: float):
    ef = get_drive_line(line="ef")
    drive(ef, square(16, amplitude))
    shift_phase(ef.tone, 0.25)


def _timed(lowered):
    """The events of the format /1 export (kind, line, start, end, tone),
    sorted: events of no length at one time may be listed in either order."""
    return _sorted(lowered.export_to_controller()["events"])


def _sorted(events):
    return sorted(
        (
            e["kind"],
            e.get("line") or -1,
            e["start_cycles"],
            e["end_cycles"],
            e.get("frequency_hz") or 0.0,
            e.get("phase_rad") or 0.0,
        )
        for e in events
    )


def test_a_kept_loop_of_a_called_kernel_equals_its_rounds_written_out():
    from cudaq_pulse.controller import unroll

    @pulse.kernel
    def rolled(q):
        ge = get_drive_line(q, line="ge")
        ef = get_drive_line(q, line="ef")
        for _ in range(40):
            drive(ge, gaussian(8, 0.1, 2.0))
            sync(ge, ef)
            ef_pulse(0.2)
            sync(ef, ge)

    kept = pulse.compile(rolled, quantum_system=QPU).lower(QPU.qudits[0])
    flat = pulse.compile(rolled, quantum_system=QPU, unroll_threshold=10_000).lower(QPU.qudits[0])
    assert _timed(kept) == _timed(flat)
    # The rolled format /2 written out lists the same events (main lists the
    # last round's sync and phase update in the other order, as here), each
    # phase up to the rounding of a round's step times its iteration
    # (controller._stepped).
    written = _sorted(unroll(kept.export_to_controller(version=2))["events"])
    want = _timed(flat)
    assert [e[:5] for e in written] == [e[:5] for e in want]
    assert [e[5] for e in written] == pytest.approx([e[5] for e in want], abs=1e-12)

    @pulse.kernel
    def beam_rolled(a):
        for _ in range(40):
            global_y90()

    kept = pulse.compile(beam_rolled, quantum_system=BEAM).lower(BEAM.qudits[0])
    flat = pulse.compile(beam_rolled, quantum_system=BEAM, unroll_threshold=10_000).lower(
        BEAM.qudits[0]
    )
    assert _timed(kept) == _timed(flat)


def test_two_broadcast_lines_over_one_set_of_qudits():
    two = _beam(
        DriveLine([0, 1, 2], broadcast=True, name="raman", frequency_hz=5.0e9),
        DriveLine([0, 1, 2], broadcast=True, name="rydberg", transition=(1, 2), frequency_hz=4.8e9),
    )

    @pulse.kernel
    def both(a):
        raman = get_drive_line(line="raman")
        rydberg = get_drive_line(a, line="rydberg")
        drive(raman, square(40, 0.1))
        sync(raman, rydberg)
        drive(rydberg, square(40, 0.1))

    lowered = pulse.compile(both, quantum_system=two).lower(two.qudits[0])
    lines = lowered.export_to_controller()["lines"]
    assert [e["qudits"] for e in lines] == [[0, 1, 2], [0, 1, 2]]
    assert [e["native_frequency_hz"] for e in lines] == [5.0e9, 4.8e9]
    drives = [e for e in lowered.export_to_controller()["events"] if e["kind"] == "drive"]
    assert [(e["line"], e["frequency_hz"]) for e in drives] == [(0, 5.0e9), (1, 4.8e9)]

    @pulse.kernel
    def ambiguous(a):
        drive(get_drive_line(a), square(40, 0.1))

    with pytest.raises(pulse.CompilationError, match="name the one to take"):
        pulse.compile(ambiguous, quantum_system=two).lower(two.qudits[0])


def test_the_module_numbers_lines_as_the_export_does():
    # The export takes a line's own tone frequency from the module by line
    # number (line_frequencies): both must number the lines alike.
    @pulse.kernel
    def mixed(q):
        r = get_readout_line(q)
        ef = get_drive_line(q, line="ef")
        ge = get_drive_line(q, line="ge")
        drive(ef, square(16, 0.1))
        sync(ef, ge, r)
        drive(ge, square(16, 0.1))
        readout(r, square(40, 0.05))

    lowered = pulse.compile(mixed, quantum_system=QPU).lower(QPU.qudits[0])
    module = lowered._concrete()
    lines = lowered.export_to_controller()["lines"]
    assert [(e["role"], e["qudit"]) for e in lines] == [tuple(e) for e in module.site_tree()[0]]
    frequencies = module.line_frequencies()
    f12 = QPU._line_tones(0, False)[1][(1, 2)]
    assert [e["role"] for e in lines] == ["readout", "drive", "drive"]
    assert frequencies[1] == pytest.approx(f12, abs=1e-3)
    assert [e["native_frequency_hz"] for e in lines] == frequencies


# ── Rulings of round 2: the qudit's own line, whole shared lines, readout
# transitions, common calibrations, one-transition models ──────────────────


def test_an_unnamed_line_is_the_qudits_own():
    qpu = _qutrit(0, EF)

    @pulse.kernel
    def both(q):
        own = get_drive_line(q)
        ef = get_drive_line(q, line="ef")
        drive(own, square(16, 0.1))
        sync(own, ef)
        drive(ef, square(16, 0.1))

    lines = pulse.compile(both, quantum_system=qpu).lower(qpu.qudits[0]).export_to_controller()
    f12 = qpu._line_tones(0, False)[1][(1, 2)]
    assert [e["native_frequency_hz"] for e in lines["lines"]] == [
        qpu.frequencies[0],
        pytest.approx(f12, abs=1e-3),
    ]


def test_a_shared_line_taken_whole_is_its_qudits_lines():
    control = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[0, 1, 2],
                readout_lines=[ReadoutLine([0, 1, 2], max_concurrent_tones=3, name="feed")],
            )
        ]
    )
    qs = pulse.quantum_system("transmon_surface17", layout=[0, 1, 2], control_system=control)

    @pulse.kernel
    def all_three(a):
        feed = get_readout_line(line="feed")
        one = get_readout_line(a, line="feed")
        for line in feed:
            readout(line, square(40, 0.05))
        readout(one, square(40, 0.05))

    events = pulse.compile(all_three, quantum_system=qs).lower(qs.qudits[0]).export_to_controller()
    reads = [(e["line"], e["start_cycles"]) for e in events["events"] if e["kind"] == "readout"]
    # Three lines; the handle of qudit 0 taken by name is the whole line's first.
    assert len(events["lines"]) == 3 and reads[3][0] == reads[0][0] and reads[3][1] > reads[0][1]


def _shared_pair(names, extra=()):
    """Qudits 0 and 1 on a shared drive line and a shared readout line
    (named with *names*, drive then readout), qudit 2 on its own lines and
    *extra*."""
    drive, readout = names
    control = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine([0, 1], max_concurrent_tones=2, name=drive), 2, *extra],
                readout_lines=[ReadoutLine([0, 1], max_concurrent_tones=2, name=readout), 2],
            )
        ]
    )
    return pulse.quantum_system("transmon_surface17", layout=[0, 1, 2], control_system=control)


@pulse.kernel
def on_the_pair(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    drive(da, gaussian(40, 0.3, 10))
    drive(db, gaussian(40, 0.3, 10))
    sync(da, db, ra, rb)
    readout(ra, square(300, 0.05))
    readout(rb, square(300, 0.05))


def test_a_shared_line_keeps_its_qudits_frequencies_beside_a_named_line():
    # The lines of a program that takes no named line export as they do on
    # the system without one, in both formats: each qudit of a shared line
    # at its own frequency, a named shared line too.
    def lines(qs):
        low = pulse.compile(on_the_pair, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1])
        return [low.export_to_controller(version=v)["lines"] for v in (1, 2)]

    plain = lines(_shared_pair((None, None)))
    _, v2 = plain
    assert v2[0]["native_frequencies_hz"][0] != v2[0]["native_frequencies_hz"][1]
    assert v2[1]["role"] == "readout" and v2[1]["native_frequencies_hz"][0] > 6e9
    assert lines(_shared_pair((None, None), [DriveLine(2, name="ef", transition=(1, 2))])) == plain
    assert lines(_shared_pair(("pair", "feed"))) == plain


def test_a_named_line_beside_a_shared_line_exports_its_own_tone():
    # Qudit 2's named line is taken first: its acquisition is the module's
    # first, the shared line's two are its second and third, and only the
    # named line is at its own tone.
    qs = _shared_pair((None, None), [DriveLine(2, name="ef", transition=(1, 2))])

    @pulse.kernel
    def ef_then_pair(a, b, c):
        ef = get_drive_line(c, line="ef")
        drive(ef, square(40, 0.05))
        da = get_drive_line(a)
        db = get_drive_line(b)
        sync(ef, da, db)
        drive(da, square(40, 0.05))
        drive(db, square(40, 0.05))

    low = pulse.compile(ef_then_pair, quantum_system=qs).lower(*qs.qudits[:3])
    f12 = qs._line_tones(2, False)[1][(1, 2)]
    drives = [qs._frequency_tables(3)[1][q] for q in (0, 1)]
    v1 = low.export_to_controller()["lines"]
    assert [e["native_frequency_hz"] for e in v1] == [
        pytest.approx(f12, abs=1e-3),
        drives[0],
        drives[1],
    ]
    v2 = low.export_to_controller(version=2)["lines"]
    assert [e["native_frequencies_hz"] for e in v2] == [
        [pytest.approx(f12, abs=1e-3)],
        drives,
    ]


def _beside(tones):
    """Qudits 0 and 1 on a shared drive line of *tones* tones, and qudit 0's
    named line "ef" as well."""
    control = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[
                    DriveLine([0, 1], max_concurrent_tones=tones),
                    2,
                    DriveLine(0, name="ef", transition=(1, 2)),
                ],
                readout_lines=[0, 1, 2],
            )
        ]
    )
    return pulse.quantum_system("transmon_surface17", layout=[0, 1, 2], control_system=control)


@pulse.kernel
def ef_and_pair_together(a, b):
    ef = get_drive_line(a, line="ef")
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(ef, square(40, 0.05))
    drive(da, square(40, 0.05))
    drive(db, square(40, 0.05))


def test_a_named_line_on_a_qudit_of_a_shared_line_is_a_line_of_its_own():
    from cudaq_pulse.controller import ControllerLimitError

    # Three drives at once: two tones on the shared line, one on "ef".
    qs = _beside(2)
    low = pulse.compile(ef_and_pair_together, quantum_system=qs).lower(*qs.qudits[:2])
    v1 = low.export_to_controller()
    assert [("max_concurrent_tones" in e, e["qudit"]) for e in v1["lines"]] == [
        (False, 0),
        (True, 0),
        (True, 1),
    ]
    slots = {e["line"]: e.get("tone_slot") for e in v1["events"] if e["kind"] == "drive"}
    assert slots[0] is None and sorted([slots[1], slots[2]]) == [0, 1]
    # One tone: the two drives on the shared line are one too many, "ef" is
    # not counted.
    one = _beside(1)
    with pytest.raises(
        ControllerLimitError,
        match=r"plays 2 tones at once from cycle 0 \(the drives of qudits 0, 1\)",
    ):
        pulse.compile(ef_and_pair_together, quantum_system=one).lower(*one.qudits[:2])

    @pulse.kernel
    def ef_beside_one(a, b):
        ef = get_drive_line(a, line="ef")
        da = get_drive_line(a)
        drive(ef, square(40, 0.05))
        drive(da, square(40, 0.05))

    pulse.compile(ef_beside_one, quantum_system=one).lower(*one.qudits[:2])


def test_a_named_line_on_a_qudit_of_a_shared_line_exports_as_its_own_line():
    qs = _beside(2)

    @pulse.kernel
    def ef_then_pair(a, b):
        ef = get_drive_line(a, line="ef")
        drive(ef, square(40, 0.05))
        da = get_drive_line(a)
        db = get_drive_line(b)
        sync(ef, da, db)
        drive(da, square(40, 0.05))
        drive(db, square(40, 0.05))

    low = pulse.compile(ef_then_pair, quantum_system=qs).lower(*qs.qudits[:2])
    f12 = qs._line_tones(0, False)[1][(1, 2)]
    drives = [qs._frequency_tables(2)[1][q] for q in (0, 1)]
    v2 = low.export_to_controller(version=2)
    assert [(e["qudits"], "max_concurrent_tones" in e) for e in v2["lines"]] == [
        ([0], False),
        ([0, 1], True),
    ]
    assert [e["native_frequencies_hz"] for e in v2["lines"]] == [
        [pytest.approx(f12, abs=1e-3)],
        drives,
    ]
    # Format /2 lists each drive with its waveform.
    on = [(e["line"], e.get("qudits")) for e in v2["events"] if "waveform" in e]
    assert on == [(0, None), (1, [0]), (1, [1])]


RAMAN = DriveLine([0, 1, 2], broadcast=True, name="raman", frequency_hz=4.0e9)


def _with_raman(*drive_lines, layout=3):
    control = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                clock_ghz=1.0, drive_lines=list(drive_lines), readout_lines=list(range(layout))
            )
        ]
    )
    return pulse.quantum_system(
        "transmon_surface17", layout=list(range(layout)), control_system=control
    )


def _every_export(low):
    """/1 lines and drive events, /2 lines and the qudits of its drives, the
    emulator's drive events and ``ScheduledKernel.lines``."""
    v1 = low.export_to_controller()
    v2 = low.export_to_controller(version=2)
    return (
        [(e["qudit"], e.get("qudits"), e.get("broadcast")) for e in v1["lines"]],
        [(e["line"], e.get("qudits")) for e in v1["events"] if e["kind"] == "drive"],
        [(e["qudits"], e.get("broadcast")) for e in v2["lines"]],
        # Format /2 lists each drive with its waveform.
        [(e["line"], e.get("qudits")) for e in v2["events"] if "waveform" in e],
        [
            (e["line"], e.get("qudits"))
            for e in low.export_to_emulator()["events"]
            if e["kind"] == "drive"
        ],
        [(line.qudits, line.output_qudits) for line in low.lines],
    )


@pulse.kernel
def own_lines_only(a, b):
    drive(get_drive_line(a), square(40, 0.05))
    drive(get_drive_line(b), square(40, 0.05))


@pulse.kernel
def raman_and_own(a, b):
    raman = get_drive_line(line="raman")
    own = get_drive_line(a)
    drive(raman, square(40, 0.05))
    drive(own, square(40, 0.05))


@pytest.mark.parametrize("raman_first", [True, False])
def test_a_qudits_own_line_beside_a_named_broadcast_line_is_its_own(raman_first):
    lines = [0, 1, 2]
    qs = _with_raman(*([RAMAN, *lines] if raman_first else [*lines, RAMAN]))
    low = pulse.compile(own_lines_only, quantum_system=qs).lower(*qs.qudits[:2])
    v1, v1_drives, v2, v2_drives, emulated, table = _every_export(low)
    assert v1 == [(0, None, None), (1, None, None)]
    assert v1_drives == [(0, None), (1, None)]
    assert v2 == [([0], None), ([1], None)]
    assert v2_drives == [(0, None), (1, None)]
    assert emulated == [(0, None), (1, None)]
    assert table == [((0,), (0,)), ((1,), (1,))]
    # Both taken in one kernel: the broadcast line is one entry over its
    # qudits, qudit 0's own line another.
    low = pulse.compile(raman_and_own, quantum_system=qs).lower(*qs.qudits[:2])
    v1, v1_drives, v2, v2_drives, emulated, table = _every_export(low)
    assert v1 == [(0, [0, 1, 2], True), (0, None, None)]
    assert v1_drives == [(0, [0, 1, 2]), (1, None)]
    assert v2 == [([0, 1, 2], True), ([0], None)]
    assert v2_drives == [(0, [0, 1, 2]), (1, None)]
    assert emulated == [(0, [0, 1, 2]), (1, None)]
    assert table == [((0,), (0, 1, 2)), ((0,), (0,))]


def test_a_named_broadcast_line_beside_a_shared_line():
    # Over the same qudits it is refused; over others, each line is its own.
    with pytest.raises(pulse.QuantumSystemDefinitionError, match="only broadcast lines"):
        _with_raman(RAMAN, DriveLine([0, 1], max_concurrent_tones=2), 2)
    beam = DriveLine([2, 3], broadcast=True, name="beam", frequency_hz=4.0e9)
    qs = _with_raman(DriveLine([0, 1], max_concurrent_tones=2), 2, 3, beam, layout=4)

    @pulse.kernel
    def all_of_them(a, b, c):
        beam = get_drive_line(line="beam")
        drive(beam, square(40, 0.05))
        drive(get_drive_line(c), square(40, 0.05))
        drive(get_drive_line(a), square(40, 0.05))
        drive(get_drive_line(b), square(40, 0.05))

    low = pulse.compile(all_of_them, quantum_system=qs).lower(*qs.qudits[:3])
    v1, v1_drives, v2, v2_drives, emulated, table = _every_export(low)
    assert v1 == [(2, [2, 3], True), (2, None, None), (0, [0, 1], None), (1, [0, 1], None)]
    assert v2 == [([2, 3], True), ([2], None), ([0, 1], None)]
    assert v2_drives == [(0, [2, 3]), (1, None), (2, [0]), (2, [1])]
    assert emulated[:2] == [(0, [2, 3]), (1, None)]
    assert table == [((2,), (2, 3)), ((2,), (2,)), ((0,), (0, 1)), ((1,), (0, 1))]


def test_a_named_line_beside_a_shared_line_is_its_own_in_the_lines_table():
    qs = _beside(2)
    low = pulse.compile(ef_and_pair_together, quantum_system=qs).lower(*qs.qudits[:2])
    assert [(line.qudits, line.output_qudits) for line in low.lines] == [
        ((0,), (0,)),
        ((0,), (0, 1)),
        ((1,), (0, 1)),
    ]


def test_an_update_bus_does_not_name_a_qudit_with_two_lines_of_a_role():
    from cudaq_pulse.controller import UpdateBus

    with pytest.raises(pulse.QuantumSystemDefinitionError, match="update bus 0 lists the drive"):
        pulse.ControlSystem(
            controllers=[
                pulse.Controller(
                    drive_lines=[0, DriveLine(0, name="ef", transition=(1, 2))],
                    readout_lines=[0],
                    update_buses=[UpdateBus(drive_lines=[0])],
                )
            ]
        )


def test_a_readout_line_states_the_transition_its_probe_distinguishes():
    good = ReadoutLine(0, name="r12", transition=(1, 2))
    assert good.transition == (1, 2)
    qs = _qutrit(
        DriveLine(0),
    )
    control = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0], readout_lines=[good])]
    )
    qs = pulse.quantum_system("transmon_surface17", layout=[0], control_system=control)
    assert pulse.QuantumSystem.from_dict(qs.as_dict()) == qs

    @pulse.kernel
    def read(q):
        readout(get_readout_line(q, line="r12"), square(40, 0.05))

    pulse.compile(read, quantum_system=qs).lower(qs.qudits[0])
    bad = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[0], readout_lines=[ReadoutLine(0, name="r", transition=(5, 6))]
            )
        ]
    )
    qs_bad = pulse.quantum_system("transmon_surface17", layout=[0], control_system=bad)

    @pulse.kernel
    def read_bad(q):
        readout(get_readout_line(q, line="r"), square(40, 0.05))

    with pytest.raises(pulse.CompilationError, match="distinguishes transition"):
        pulse.compile(read_bad, quantum_system=qs_bad).lower(qs_bad.qudits[0])


def _same_qudits(*lines, x90=None):
    from cudaq_pulse.quantum_systems import PhysicalQudit

    calibrations = {} if x90 is None else {pulse.gates.X90: x90}
    return pulse.quantum_system(
        name="same",
        qudits={
            i: PhysicalQudit(
                i, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2.5e8, calibrations=calibrations
            )
            for i in range(3)
        },
        clock_ghz=1.0,
        control_system=pulse.ControlSystem(
            controllers=[
                pulse.Controller(clock_ghz=1.0, drive_lines=list(lines), readout_lines=[0, 1, 2])
            ]
        ),
    )


def test_a_broadcast_line_takes_the_calibration_its_qudits_share():
    qs = _same_qudits(DriveLine([0, 1, 2], broadcast=True, name="beam"), x90=X90)

    @pulse.kernel
    def outer(a):
        beam = get_drive_line(line="beam")
        drive(beam, beam.get_calibration(pulse.gates.Y90))

    (event,) = [
        e
        for e in pulse.compile(outer, quantum_system=qs)
        .lower(qs.qudits[0])
        .export_to_controller()["events"]
        if e["kind"] == "drive"
    ]
    assert event["duration_cycles"] == 40 and event["qudits"] == [0, 1, 2]


def test_a_model_may_drive_a_lines_transition_alone():
    from cudaq_pulse.quantum_systems.models import TransmonModel

    class OneTransition(TransmonModel):
        __slots__ = ()
        _drives_one_transition = True

    def system(model):
        from cudaq_pulse.quantum_systems import PhysicalQudit

        return pulse.quantum_system(
            name="one",
            qudits={0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=-2.0e8)},
            model=model,
            clock_ghz=1.0,
            control_system=pulse.ControlSystem(
                controllers=[
                    pulse.Controller(
                        clock_ghz=1.0,
                        drive_lines=[
                            0,
                            DriveLine(
                                0, name="ef", transition=(1, 2), amplitude_scale_rad_per_ns=0.3
                            ),
                        ],
                        readout_lines=[0],
                    )
                ]
            ),
        )

    @pulse.kernel
    def from_ground(q):
        drive(get_drive_line(q, line="ef"), square(40, 1.0))

    alone, ladder = system(OneTransition()), system(TransmonModel())
    assert (
        "drives_one_transition"
        in pulse.compile(from_ground, quantum_system=alone).lower(alone.qudits[0]).mlir()
    )
    p_alone = pulse.simulate(from_ground, alone.qudits[0], levels=3, dt_ns=0.02).level_population(
        1, 0
    )
    p_ladder = pulse.simulate(from_ground, ladder.qudits[0], levels=3, dt_ns=0.02).level_population(
        1, 0
    )
    # The line's 1-2 drive leaves |0> alone on such a model; the qudit's own
    # operator also turns 0-1, off resonance by the anharmonicity.
    assert p_alone < 1e-9 < 1e-5 < p_ladder


# ── With the limits of a line's output ──────────────────────────────────────


def _limited(*lines, **limits):
    control = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=list(lines), readout_lines=[0], **limits)]
    )
    return pulse.quantum_system("transmon_surface17", layout=[0], control_system=control)


def _lower(qs, kernel):
    return pulse.compile(kernel, quantum_system=qs).lower(qs.qudits[0])


@pulse.kernel
def on_ge(q):
    drive(get_drive_line(q), square(40, 0.1))


@pulse.kernel
def on_ef(q):
    drive(get_drive_line(q, line="ef"), square(40, 0.1))


@pulse.kernel
def small_on_both(q):
    ge = get_drive_line(q)
    ef = get_drive_line(q, line="ef")
    drive(ge, square(40, 0.05))
    drive(ef, square(40, 0.05))


@pulse.kernel
def large_on_both(q):
    ge = get_drive_line(q)
    ef = get_drive_line(q, line="ef")
    drive(ge, square(40, 0.2))
    drive(ef, square(40, 0.2))


def test_a_line_s_slew_limit_is_its_own_not_its_qudit_s():
    from cudaq_pulse.controller import ControllerLimitError

    qs = _limited(DriveLine(0, max_slew_per_ns=0.05), DriveLine(0, name="ef", transition=(1, 2)))
    _lower(qs, on_ef)
    with pytest.raises(ControllerLimitError, match=r"line 0 .*DriveLine.max_slew_per_ns"):
        _lower(qs, on_ge)


def test_two_lines_of_one_qudit_are_two_outputs():
    from cudaq_pulse.controller import ControllerLimitError

    qs = _limited(0, DriveLine(0, name="ef", transition=(1, 2)), max_slew_per_ns=0.15)
    _lower(qs, small_on_both)
    with pytest.raises(ControllerLimitError) as error:
        _lower(qs, large_on_both)
    assert "on its output" not in str(error.value)


def test_a_refusal_names_a_named_line_by_its_name():
    from cudaq_pulse.controller import ControllerLimitError

    qs = _limited(0, DriveLine(0, name="ef", transition=(1, 2)), max_slew_per_ns=0.05)
    with pytest.raises(ControllerLimitError, match=r"drive line 'ef' of qudit 0 \(line 0\): "):
        _lower(qs, on_ef)
    with pytest.raises(ControllerLimitError, match=r"line 0 \(drive of qudit 0\): "):
        _lower(qs, on_ge)


def test_a_line_s_offset_is_from_its_own_tone():
    from cudaq_pulse.controller import ControllerLimitError

    qs = _limited(0, DriveLine(0, name="ef", transition=(1, 2)), max_frequency_offset_hz=5e7)
    _lower(qs, on_ef)

    @pulse.kernel
    def ef_on_ge(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.1), tone=d.tones[(1, 2)])

    with pytest.raises(ControllerLimitError, match=r"line 0 .* from the line's"):
        _lower(qs, ef_on_ge)


def test_a_named_line_states_limits_too():
    from cudaq_pulse.controller import ControllerLimitError

    line = DriveLine(0, name="ef", transition=(1, 2), max_slew_per_ns=0.05)
    assert (line.name, line.transition, line.max_slew_per_ns) == ("ef", (1, 2), 0.05)
    assert line.max_frequency_offset_hz is None
    assert line == DriveLine(0, name="ef", transition=(1, 2), max_slew_per_ns=0.05)
    assert line != DriveLine(0, name="ef", transition=(1, 2))
    assert line != DriveLine(0, name="ef", transition=(1, 2), max_slew_per_ns=0.06)
    assert line != DriveLine(0, name="fe", transition=(1, 2), max_slew_per_ns=0.05)
    assert line != DriveLine(0, max_slew_per_ns=0.05)
    assert repr(line) == "DriveLine(0, name='ef', transition=(1, 2), max_slew_per_ns=0.05)"
    copied = pickle.loads(pickle.dumps(line))
    assert copied == line and hash(copied) == hash(line) and copied.name == "ef"
    qs = _limited(0, line)
    data = qs.as_dict()
    assert data["control_system"]["controllers"][0]["drive_lines"][1] == {
        "qudit": 0,
        "name": "ef",
        "transition": [1, 2],
        "max_slew_per_ns": 0.05,
    }
    assert pulse.QuantumSystem.from_dict(data) == qs
    _lower(qs, on_ge)
    with pytest.raises(ControllerLimitError, match=r"\(DriveLine.max_slew_per_ns\)"):
        _lower(qs, on_ef)


@pulse.kernel
def _echo(qudit, window):
    line = get_drive_line(qudit)
    lead = (window - 40) // 2
    wait(line, lead)
    drive(line, square(40, 0.1))
    wait(line, window - 40 - lead)


def test_a_qudit_another_of_its_lines_drives_does_not_idle():
    # Qudit 0's own line waits while its line "ef" drives it: the qudit is
    # not idle then, and gets no fill; while qudit 1's line drives, it is.
    @pulse.kernel
    def own_ef_own(a, b):
        own = get_drive_line(a)
        other = get_drive_line(a, line="ef")
        drive(own, square(40, 0.1))
        sync(own, other)
        drive(other, square(400, 0.05))
        sync(own, other)
        drive(own, square(40, 0.1))

    @pulse.kernel
    def own_other_own(a, b):
        own = get_drive_line(a)
        other = get_drive_line(b)
        drive(own, square(40, 0.1))
        sync(own, other)
        drive(other, square(400, 0.05))
        sync(own, other)
        drive(own, square(40, 0.1))

    rule = pulse.IdleReplacement(_echo, threshold=100 * pulse.ns)
    qs = _beam(0, 1, 2, EF)

    def on_qudit_0(kernel):
        low = (
            pulse.compile(kernel, quantum_system=qs)
            .replace_idle(rule)
            .lower(qs.qudits[0], qs.qudits[1])
        )
        return [e.duration_cycles for e in low.schedule if e.kind == "drive" and e.qudit == 0]

    assert on_qudit_0(own_ef_own) == [40, 400, 40]
    assert on_qudit_0(own_other_own) == [40, 40, 40]


@pulse.kernel
def ef_in_an_arm_then_again(q):
    m = readout(get_readout_line(q), square(64, 0.1))
    if m:
        drive(get_drive_line(q, line="ef"), square(16, 0.1))
    drive(get_drive_line(q, line="ef"), square(16, 0.1))


@pulse.kernel
def ef_before_the_if(q):
    ef = get_drive_line(q, line="ef")
    m = readout(get_readout_line(q), square(64, 0.1))
    if m:
        drive(ef, square(16, 0.1))
    drive(ef, square(16, 0.1))


@pulse.kernel
def ef_fetched_before_the_if(q):
    m = readout(get_readout_line(q), square(64, 0.1))
    get_drive_line(q, line="ef")
    if m:
        drive(get_drive_line(q, line="ef"), square(16, 0.1))
    drive(get_drive_line(q, line="ef"), square(16, 0.1))


def test_a_named_line_first_fetched_in_an_arm_is_fetched_before_the_if():
    """As a plain line is (tests/test_lines_fetched_in_arms.py): the program
    is the one that fetches the named line before the if."""

    def program(kernel):
        low = pulse.compile(kernel, quantum_system=QPU).lower(QPU.qudits[0])
        return re.sub(r"^module @\w+", "module", low.mlir(), count=1)

    assert program(ef_in_an_arm_then_again) == program(ef_fetched_before_the_if)
    counts = [
        pulse.compile(k, quantum_system=QPU).lower(QPU.qudits[0]).metrics.op_count
        for k in (ef_in_an_arm_then_again, ef_fetched_before_the_if)
    ]
    assert counts[0] == counts[1]
    pulse.compile(ef_before_the_if, quantum_system=QPU).lower(QPU.qudits[0])
