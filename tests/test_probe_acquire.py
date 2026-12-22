# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``pulse.probe`` and ``pulse.acquire``: a probe pulse on a readout line and
acquisition windows anchored to it by an offset, each integrated against its
weights and discriminated by linear rows; waveform values for the weights;
``ScheduledKernel.detail()``, through which a backend reads such a program.

The window sits on no line: it may overlap the probe and what the line plays
next. The measurement completes at the window's end, and an op conditioned on
it starts no earlier; a negative offset keeps the probe late enough that the
window starts at or after cycle 0.
"""

from __future__ import annotations

import time

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import Controller, ControlSystem, _shot_time
from cudaq_pulse.backends import _program_tree
from cudaq_pulse.controller import ReadoutLine, Shot
from cudaq_pulse.quantum_systems import PhysicalQudit

D = "!pulse.drive_line, !pulse.tone"
R = "!pulse.readout_line, !pulse.tone"
TIMED = "attributes {pulse.schedule_state = #pulse.schedule_state<timed>}"
# The types of a probe, of a readout and of a drive.
PROBED = (
    "!pulse.readout_line, !pulse.waveform, !pulse.tone\n"
    "        -> !pulse.readout_line, !pulse.tone, !pulse.probe"
)
READ = (
    "!pulse.readout_line, !pulse.waveform, !pulse.tone\n"
    "        -> !pulse.readout_line, !pulse.tone, !pulse.measurement"
)
DRIVEN = (
    "!pulse.drive_line, !pulse.waveform, !pulse.tone\n        -> !pulse.drive_line, !pulse.tone"
)
LEVELS = "levels(%z, %z, %thr, %one, %z, %z)\n        : i64 -> !pulse.measurement"


def system(**controller):
    ctrl = Controller(drive_lines=[0], readout_lines=[0], **controller)
    return pulse.quantum_system(
        name="acquire",
        qudits={0: PhysicalQudit(0, 4.6e9, 40.0, 20.0, anharmonicity_hz=-2e8)},
        control_system=ControlSystem(controllers=[ctrl]),
    )


def acquired(offset: int, *, placed: bool = True, after: str = "", tail: int = 8) -> str:
    """A 16-cycle probe at cycle 0, a window of 8 cycles `offset` after it
    with constant weights and threshold %thr, the line held `tail` cycles
    after the probe, then *after*."""

    def at(start: int, cycles: int) -> str:
        return (
            f" <{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"
            if placed
            else ""
        )

    return f"""module attributes {{pulse.param_names = ["thr"]}} {{
  func.func @main(%thr: f64, %q: !pulse.qudit) {TIMED if placed else ""} {{
    %d, %dt = pulse.get_drive_line %q : (!pulse.qudit) -> ({D})
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({R})
    %n = arith.constant 16 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %p = pulse.probe %r, %w, %rt{at(0, 16)} : {PROBED}
    %off = arith.constant {offset} : i64
    %c8 = arith.constant 8 : i64
    %wt = pulse.square %c8, %one, %z : i64, f64, f64 -> !pulse.waveform
    %m = pulse.acquire %p, %off, %wt, {LEVELS}
    %ct = arith.constant {tail} : i64
    %held = pulse.duration_from_int %ct : (i64) -> !pulse.duration
    %r2 = pulse.wait %r1, %held{at(16, tail)}
        : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
{after}    return
  }}
}}"""


def load(text: str, qs=None, **more):
    qs = qs or system()
    return pulse.load(text, entry="main", qudits=[qs.qudits[0]], values={"thr": 0.002}, **more)


class _Backend:
    coupling_lines = False


def test_a_backend_reads_probe_and_window_through_detail():
    program = load(acquired(4))
    detail = program.detail()
    (probe,) = [e for e in detail.events if getattr(e, "kind", None) == "probe"]
    assert detail.lines[probe.line]["role"] == "readout"
    assert (probe.start_cycles, probe.duration_cycles) == (0, 16)
    assert probe.waveform["shape"] == "square"
    assert probe.frequency_hz == 4.6e9 and probe.phase_rad == 0.0
    (window,) = detail.acquisitions
    assert window.probe == probe
    assert (window.offset_cycles, window.window_start_cycles, window.window_cycles) == (4, 4, 8)
    assert window.weights["shape"] == "square"
    assert window.levels == ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0))
    assert window.index == 0
    # The export does not carry it; the walk lists the window.
    with pytest.raises(pulse.UnsupportedError, match="pulse.probe and pulse.acquire"):
        program.export_to_controller()
    nodes = _program_tree(_Backend(), program)[1]
    assert ("acquire", None, probe.line, probe.line, 4, 8, [], False) in nodes


def test_a_rebound_threshold_follows():
    program = load(acquired(4))
    again = program.rebind({"thr": -0.5})
    assert again.detail().acquisitions[0].levels[0] == (0.0, 0.0, -0.5)


def conditioned(offset: int) -> str:
    """After the window, a drive on the qudit if the measurement is set."""
    return acquired(
        offset,
        placed=False,
        after="""    %c = pulse.is_set %m : !pulse.measurement -> i1
    %k = arith.constant 8 : i64
    %x = pulse.square %k, %a, %z : i64, f64, f64 -> !pulse.waveform
    scf.if %c {
      %d1, %dt1 = pulse.drive %d, %x, %dt
          : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    }
""",
    )


@pytest.mark.parametrize("offset", [30, 4])
@pytest.mark.parametrize("policy", ["asap", "alap", "rcp"])
def test_a_conditioned_drive_waits_for_the_window_and_the_latency(policy, offset):
    """The drive waits for the window's end and the feedback latency, and the
    controller's check counts from the window's end: a window that ends
    before its probe (offset 4) is ready before the probe ends."""
    latency = 10 if offset == 30 else 30
    program = load(conditioned(offset), system(feedback_latency_cycles=latency), schedule=policy)
    detail = program.detail()
    (window,) = detail.acquisitions
    drives = [e for e in detail.events if getattr(e, "kind", None) == "drive"]
    end = window.window_start_cycles + window.window_cycles
    assert end == window.probe.start_cycles + offset + 8
    assert drives and drives[0].start_cycles >= end + latency


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_a_negative_offset_keeps_the_probe_late_enough(policy):
    program = load(acquired(-12, placed=False), schedule=policy)
    (window,) = program.detail().acquisitions
    assert window.offset_cycles == -12
    assert window.window_start_cycles >= 0
    assert window.probe.start_cycles >= 12


def test_a_window_before_the_first_cycle_is_refused_as_written():
    with pytest.raises(pulse.CompilationError, match="window starts at cycle -12"):
        load(acquired(-12))


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_an_offset_of_up_to_2_53_cycles_is_placed_and_a_larger_one_refused(policy):
    far = 2**53
    (window,) = load(acquired(-far, placed=False), schedule=policy).detail().acquisitions
    assert (window.probe.start_cycles, window.window_start_cycles) == (far, 0)
    for offset in (-(2**62), -(2**63), 2**53 + 1, 2**63 - 5):
        with pytest.raises(
            pulse.CompilationError,
            match=f"offset {offset} cycles is more than 2\\*\\*53 cycles from its probe",
        ):
            load(acquired(offset, placed=False), schedule=policy)


AT_40 = "<{duration_cycles = 16 : i64, start_cycles = 40 : i64}>"


def readout_or_window(acquire: bool) -> str:
    """An x pulse, then the qudit measured: by pulse.readout, or by a probe
    whose window ends where the readout does."""
    if acquire:
        measure = f"""    %r1, %rt1, %p = pulse.probe %r, %w, %rt {AT_40} : {PROBED}
    %off = arith.constant 0 : i64
    %wt = pulse.square %n, %one, %z : i64, f64, f64 -> !pulse.waveform
    %m = pulse.acquire %p, %off, %wt, {LEVELS}"""
    else:
        measure = f"""    %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq {AT_40} : {READ}"""
    return f"""module attributes {{pulse.param_names = ["thr"]}} {{
  func.func @main(%thr: f64, %q: !pulse.qudit) {TIMED} {{
    %d, %dt = pulse.get_drive_line %q : (!pulse.qudit) -> ({D})
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({R})
    %n = arith.constant 16 : i64
    %c40 = arith.constant 40 : i64
    %a = arith.constant 0.1 : f64
    %pi = arith.constant 0.4 : f64
    %z = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %x = pulse.cosine %c40, %pi : i64, f64 -> !pulse.waveform
    %d1, %dt1 = pulse.drive %d, %x, %dt <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}>
        : {DRIVEN}
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
{measure}
    return
  }}
}}"""


def test_a_window_measures_as_the_readout_that_ends_with_it():
    rho = [
        np.asarray(pulse.simulate(load(readout_or_window(a)), levels=2).density_matrix)
        for a in (False, True)
    ]
    assert np.abs(rho[0] - rho[1]).max() <= 1e-12


def test_the_shot_lasts_to_the_window_and_the_stop_dead_time():
    text = acquired(20, tail=2)  # the window ends at 28, the line at 18
    base = load(text).shot_duration()
    dead = load(text, system(acquisition_stop_dead_cycles=6)).shot_duration()
    clock = system().clock_ghz
    assert float(base) == pytest.approx(28 / clock)
    assert float(dead) == pytest.approx(34 / clock)


def weighted(names=("thr", "wi", "wq")) -> str:
    listed = ", ".join(f'"{n}"' for n in names)
    return f"""module attributes {{pulse.param_names = [{listed}]}} {{
  func.func @main(%thr: f64, %wi: !pulse.waveform, %wq: !pulse.waveform,
                  %q: !pulse.qudit) {TIMED} {{
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({R})
    %n = arith.constant 16 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %p = pulse.probe %r, %w, %rt <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
        : {PROBED}
    %i = complex.create %z, %one : complex<f64>
    %q2 = pulse.scale %wq, %i : !pulse.waveform, complex<f64> -> !pulse.waveform
    %wt = pulse.add %wi, %q2 : !pulse.waveform
    %off = arith.constant 4 : i64
    %m = pulse.acquire %p, %off, %wt, {LEVELS}
    return
  }}
}}"""


WEIGHTS = {"thr": 0.002, "wi": [0.1 * k for k in range(8)], "wq": [-0.05 * k for k in range(8)]}


def test_weights_are_waveform_values_that_rebind():
    qs = system()
    program = pulse.load(weighted(), entry="main", qudits=[qs.qudits[0]], values=WEIGHTS)
    assert program.generic.parameters == ("thr", "wi", "wq")
    weights = program.detail().acquisitions[0].weights
    samples = pulse.controller.sample_waveform(weights, 8)
    assert np.abs(samples - (np.array(WEIGHTS["wi"]) + 1j * np.array(WEIGHTS["wq"]))).max() == 0.0
    new = {**WEIGHTS, "wi": [0.5] * 8}
    started = time.perf_counter()
    rebound = program.rebind({"wi": new["wi"]})
    took = time.perf_counter() - started
    fresh = pulse.load(weighted(), entry="main", qudits=[qs.qudits[0]], values=new)
    assert rebound.detail() == fresh.detail()
    assert took < 0.05  # a rebind, not a load
    with pytest.raises(pulse.InvalidValueError, match="sets a length"):
        program.rebind({"wi": [0.5] * 6})


def test_a_shot_lasts_to_a_window_whose_weights_are_values():
    qs = system(acquisition_stop_dead_cycles=6)
    program = pulse.load(weighted(), entry="main", qudits=[qs.qudits[0]], values=WEIGHTS)
    # The probe ends at 16; the window of 8 values starts at 4 and ends at 12.
    assert float(program.shot_duration()) == pytest.approx(18 / qs.clock_ghz)


def test_a_waveform_value_takes_a_list_and_a_number_takes_a_number():
    qs = system()
    with pytest.raises(
        pulse.CompilationError, match="is a waveform, and values= gives it a number"
    ):
        pulse.load(weighted(), entry="main", qudits=[qs.qudits[0]], values={**WEIGHTS, "wi": 0.3})
    with pytest.raises(pulse.CompilationError, match="is a number, and values= gives it a list"):
        pulse.load(
            weighted(), entry="main", qudits=[qs.qudits[0]], values={**WEIGHTS, "thr": [0.3]}
        )


def test_a_controller_with_detectors_takes_a_window_and_names_its_detector():
    # The window over cycles 4 to 12 holds detector 2 (tests/test_acquire_detector_leases.py).
    (window,) = load(acquired(4), system(detectors={0: 2})).detail().acquisitions
    assert (window.window_start_cycles, window.window_cycles, window.detector) == (4, 8, 2)
    assert load(acquired(4)).detail().acquisitions[0].detector is None


def test_a_window_may_start_off_the_readout_lines_grid():
    """A window's start is when the acquisition starts recording, not an
    instruction of the line: IQM's acquisition delays are any number of
    samples on a probe line that moves in timesteps of 8."""
    on_grid = system(cycles_per_timestep=4)
    assert load(acquired(6), on_grid).detail().acquisitions[0].window_start_cycles == 6


def two_windows(loop: bool = False, rounds: int = 3) -> str:
    """A readout, then a probe with two windows: the first written at offset
    8, the second at offset 0, so that their starts run against the order
    the program makes them in; in a loop of `rounds` rounds with `loop`."""
    body = f"""      %r0, %rt0, %m0 = pulse.readout %r, %w, %rt, iq : {READ}
      %r1, %rt1, %p = pulse.probe %r0, %w, %rt0 : {PROBED}
      %late = pulse.acquire %p, %c8, %wt, {LEVELS}
      %early = pulse.acquire %p, %c0, %wt, {LEVELS}"""
    if loop:
        body = f"""    %lo = arith.constant 0 : index
    %hi = arith.constant {rounds} : index
    %st = arith.constant 1 : index
    %rn, %rtn = scf.for %i = %lo to %hi step %st iter_args(%r = %r_in, %rt = %rt_in)
        -> (!pulse.readout_line, !pulse.tone) {{
{body}
      scf.yield %r1, %rt1 : !pulse.readout_line, !pulse.tone
    }}"""
    lines = "%r_in, %rt_in" if loop else "%r, %rt"
    return f"""module attributes {{pulse.param_names = ["thr"]}} {{
  func.func @main(%thr: f64, %q: !pulse.qudit) {{
    {lines} = pulse.get_readout_line %q : (!pulse.qudit) -> ({R})
    %n = arith.constant 16 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %wt = pulse.square %c8, %one, %z : i64, f64, f64 -> !pulse.waveform
{body}
    return
  }}
}}"""


@pytest.mark.parametrize("loop", [False, True])
def test_an_acquisitions_index_is_the_measurement_the_simulator_numbers(loop):
    """``Acquisition.index`` is the kernel's number of the measurement, as
    ``SimulationResult.measurements`` names it, whatever the order of the
    windows' starts; with the probe's iteration it names one outcome."""
    program = load(two_windows(loop), schedule="asap")
    windows = program.detail().acquisitions
    rounds = 3 if loop else 1
    assert len(windows) == 2 * rounds
    # Each probe's windows are listed by index: the program's order.
    assert [w.offset_cycles for w in windows] == [8, 0] * rounds
    assert [w.index for w in windows] == [1, 2] * rounds
    result = pulse.simulate(program, levels=2)
    ends = {
        (m.readout, m.iteration): m.end_ns * program.quantum_system.clock_ghz
        for m in result.measurements
    }
    for w in windows:
        end = ends[(w.index, w.probe.iteration)]
        assert end == pytest.approx(w.window_start_cycles + w.window_cycles)


def test_a_shot_counts_its_windows_without_listing_its_rounds(monkeypatch):
    """``shot_duration`` reads each window once, however many rounds its
    loop runs, as it reads readouts: its work does not grow with the
    rounds."""
    from cudaq_pulse.compiler import ScheduledKernel

    def unrolled(self, controller=None):
        raise AssertionError("shot_duration listed the program's occurrences")

    shot = Shot(result_transfer=1.0)
    for rounds in (3, 1_000_000):
        program = load(two_windows(True, rounds), system(shot=shot), schedule="asap")
        monkeypatch.setattr(ScheduledKernel, "detail", unrolled)
        parts = _shot_time.shot(program)
        monkeypatch.undo()
        # A readout and two windows a round, each a result to transfer.
        assert parts.readouts == 3 * rounds
        assert parts.transfer == 3 * rounds
        if rounds == 3:
            last = max(
                w.window_start_cycles + w.window_cycles for w in program.detail().acquisitions
            )
            assert parts.program >= last / program.quantum_system.clock_ghz


def branch_on_each_window() -> str:
    """A probe with two windows, then a drive of amplitude 0.1 if the first
    (offset 8) is set and one of 0.2 if the second (offset -2) is."""
    return f"""module attributes {{pulse.param_names = ["thr"]}} {{
  func.func @main(%thr: f64, %q: !pulse.qudit) {{
    %d, %dt = pulse.get_drive_line %q : (!pulse.qudit) -> ({D})
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({R})
    %n = arith.constant 16 : i64
    %a = arith.constant 0.1 : f64
    %b = arith.constant 0.2 : f64
    %z = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %c8 = arith.constant 8 : i64
    %cm2 = arith.constant -2 : i64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %wt = pulse.square %c8, %one, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %p = pulse.probe %r, %w, %rt : {PROBED}
    %ma = pulse.acquire %p, %c8, %wt, {LEVELS}
    %mb = pulse.acquire %p, %cm2, %wt, {LEVELS}
    %ca = pulse.is_set %ma : !pulse.measurement -> i1
    %cb = pulse.is_set %mb : !pulse.measurement -> i1
    %xa = pulse.square %c8, %a, %z : i64, f64, f64 -> !pulse.waveform
    %xb = pulse.square %c8, %b, %z : i64, f64, f64 -> !pulse.waveform
    %d1, %dt1 = scf.if %ca -> (!pulse.drive_line, !pulse.tone) {{
      %d2, %dt2 = pulse.drive %d, %xa, %dt : {DRIVEN}
      scf.yield %d2, %dt2 : !pulse.drive_line, !pulse.tone
    }} else {{
      scf.yield %d, %dt : !pulse.drive_line, !pulse.tone
    }}
    scf.if %cb {{
      %d3, %dt3 = pulse.drive %d1, %xb, %dt1 : {DRIVEN}
    }}
    return
  }}
}}"""


def test_each_branch_names_the_window_it_tests():
    """Two windows of one probe: a condition's ``readouts`` name the probe's
    event, and its ``measurements`` the window, by its ``index``."""
    detail = load(branch_on_each_window(), schedule="asap").detail()
    first, second = detail.acquisitions
    assert (first.offset_cycles, second.offset_cycles) == (8, -2)
    by_amplitude = {
        e.waveform["params"]["amplitude"]: e.conditions
        for e in detail.events
        if getattr(e, "kind", None) == "drive"
    }
    ((on_first,), (on_second,)) = by_amplitude[0.1], by_amplitude[0.2]
    assert on_first["readouts"] == on_second["readouts"] == [first.probe.index]
    assert on_first["measurements"] == [first.index]
    assert on_second["measurements"] == [second.index]
    assert first.index != second.index


def test_a_program_without_a_probe_names_no_measurements():
    """The export's conditions keep their keys: a program without a probe
    has no ``measurements``."""
    detail = load(conditioned_readout(), schedule="asap").detail()
    (drive,) = [e for e in detail.events if getattr(e, "kind", None) == "drive"]
    assert drive.conditions and "measurements" not in drive.conditions[0]


def conditioned_readout() -> str:
    return f"""module attributes {{pulse.param_names = ["thr"]}} {{
  func.func @main(%thr: f64, %q: !pulse.qudit) {{
    %d, %dt = pulse.get_drive_line %q : (!pulse.qudit) -> ({D})
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({R})
    %n = arith.constant 16 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq : {READ}
    %c = pulse.is_set %m : !pulse.measurement -> i1
    scf.if %c {{
      %d1, %dt1 = pulse.drive %d, %w, %dt : {DRIVEN}
    }}
    return
  }}
}}"""


def test_every_condition_of_a_probe_program_names_its_measurements():
    """A branch on a readout before the program's first probe names its
    measurement too: every condition of a program that holds a probe has
    ``measurements``, wherever the walk meets it."""
    text = f"""module attributes {{pulse.param_names = ["thr"]}} {{
  func.func @main(%thr: f64, %q: !pulse.qudit) {{
    %d, %dt = pulse.get_drive_line %q : (!pulse.qudit) -> ({D})
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({R})
    %n = arith.constant 16 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %c8 = arith.constant 8 : i64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %wt = pulse.square %c8, %one, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq : {READ}
    %c = pulse.is_set %m : !pulse.measurement -> i1
    %d1, %dt1 = scf.if %c -> (!pulse.drive_line, !pulse.tone) {{
      %d2, %dt2 = pulse.drive %d, %w, %dt : {DRIVEN}
      scf.yield %d2, %dt2 : !pulse.drive_line, !pulse.tone
    }} else {{
      scf.yield %d, %dt : !pulse.drive_line, !pulse.tone
    }}
    %r2, %rt2, %p = pulse.probe %r1, %w, %rt1 : {PROBED}
    %ma = pulse.acquire %p, %c8, %wt, {LEVELS}
    %ca = pulse.is_set %ma : !pulse.measurement -> i1
    scf.if %ca {{
      %d3, %dt3 = pulse.drive %d1, %w, %dt1 : {DRIVEN}
    }}
    return
  }}
}}"""
    detail = load(text, schedule="asap").detail()
    (window,) = detail.acquisitions
    conditions = [e.conditions[0] for e in detail.events if getattr(e, "kind", None) == "drive"]
    assert [c["measurements"] for c in conditions] == [[0], [window.index]]
    assert window.index == 1


def test_a_readout_lines_return_delay_opens_its_qudits_windows_later():
    """``ReadoutLine(..., return_delay_ns=...)``: the time from each qudit
    to the input that acquires what it sends back. ``detail()`` opens each
    window its qudit's return delay later, rounded up to whole cycles, and
    a shot lasts to the window so placed."""
    import pickle

    from cudaq_pulse.controller import DriveLine

    line = ReadoutLine(0, delay_ns=4.0, return_delay_ns=30 * pulse.ns)
    assert dict(line.return_delay_ns) == {0: 30.0} and line.delay_ns == 4.0
    assert dict(ReadoutLine(0).return_delay_ns) == {0: 0.0}
    assert ReadoutLine(0, return_delay_ns=0.0) == ReadoutLine(0)
    assert repr(line) == "ReadoutLine(0, delay_ns=4.0, return_delay_ns=30.0)"
    assert line == ReadoutLine(0, delay_ns=4.0, return_delay_ns={0: 30.0})
    assert line != ReadoutLine(0, delay_ns=4.0, return_delay_ns=31.0)
    assert line != ReadoutLine(0, delay_ns=4.0)
    assert hash(line) == hash(ReadoutLine(0, delay_ns=4.0, return_delay_ns=30.0))
    assert pickle.loads(pickle.dumps(line)) == line
    assert line._undelayed() == ReadoutLine(0, return_delay_ns=30.0)
    assert line._data() == ReadoutLine(0, delay_ns=4.0)._data()
    # A shared feedline: each qudit its own; a qudit left out returns at once.
    feed = ReadoutLine([0, 1, 2], max_concurrent_tones=3, return_delay_ns={0: 30.0, 1: 50.0})
    assert dict(feed.return_delay_ns) == {0: 30.0, 1: 50.0, 2: 0.0}
    assert "return_delay_ns={0: 30.0, 1: 50.0, 2: 0.0}" in repr(feed)
    assert pickle.loads(pickle.dumps(feed)) == feed
    named = ReadoutLine(0, name="feed", max_instructions=64, return_delay_ns=30.0)
    assert (named.name, named.max_instructions) == ("feed", 64)
    assert pickle.loads(pickle.dumps(named)) == named
    with pytest.raises(pulse.InvalidValueError, match="DriveLine states no return_delay_ns"):
        DriveLine(0, return_delay_ns=10.0)
    with pytest.raises(pulse.InvalidValueError, match=r"keyed by the qudits the line reaches"):
        ReadoutLine([0, 1], max_concurrent_tones=2, return_delay_ns={3: 10.0})
    for bad in (-1.0, float("inf"), float("nan")):
        with pytest.raises(pulse.InvalidValueError, match="finite time, 0 or more"):
            ReadoutLine(0, return_delay_ns=bad)
    with pytest.raises(pulse.InvalidTypeError, match="a time or a number of ns"):
        ReadoutLine(0, return_delay_ns="30")

    clock = system().clock_ghz
    text = acquired(20, tail=2)  # the window ends at 28, the line at 18
    late = _returning(10.5 / clock)  # 10.5 cycles: opens 11 cycles late
    program = load(text, late)
    (window,) = program.detail().acquisitions
    assert (window.offset_cycles, window.window_start_cycles) == (20, 31)
    assert float(program.shot_duration()) == pytest.approx(39 / clock)
    (plain,) = load(text).detail().acquisitions
    assert plain.window_start_cycles == 20


def _returning(ns, **controller):
    ctrl = Controller(
        drive_lines=[0],
        readout_lines=[ReadoutLine(0, return_delay_ns=ns)],
        **controller,
    )
    return pulse.quantum_system(
        name="acquire",
        qudits={0: PhysicalQudit(0, 4.6e9, 40.0, 20.0, anharmonicity_hz=-2e8)},
        control_system=ControlSystem(controllers=[ctrl]),
    )


def test_return_delays_and_the_fine_delay_step_are_in_the_system_file():
    """A system file holds a readout line's return delays and a
    controller's ``fine_delay_step_ns`` and reads them back, and
    ``Controller(**as_dict())`` is the controller again; the export is
    unchanged."""
    import json

    ctrl = Controller(
        drive_lines=[0],
        readout_lines=[ReadoutLine(0, delay_ns=4.0, return_delay_ns=12.5)],
        max_fine_delay_ns=1.0,
        fine_delay_step_ns=0.25,
    )
    data = ctrl.as_dict()
    assert data["fine_delay_step_ns"] == 0.25
    assert data["readout_lines"] == [{"qudit": 0, "delay_ns": 4.0, "return_delay_ns": 12.5}]
    assert Controller(**data) == ctrl
    feed = Controller(
        readout_lines=[
            ReadoutLine([0, 1], max_concurrent_tones=2, return_delay_ns={0: 30.0, 1: 50.0})
        ]
    )
    assert feed.as_dict()["readout_lines"][0]["return_delay_ns"] == {"0": 30.0, "1": 50.0}
    assert Controller(**json.loads(json.dumps(feed.as_dict()))) == feed

    qs = _returning(12.5, max_fine_delay_ns=1.0, fine_delay_step_ns=0.25)
    again = pulse.QuantumSystem.from_dict(json.loads(json.dumps(qs.as_dict())))
    assert again.control_system.controllers == qs.control_system.controllers
    text = acquired(20, tail=2)
    first, second = load(text, qs), load(text, again)
    assert first.detail().acquisitions == second.detail().acquisitions
    assert first.shot_duration() == second.shot_duration()
    # The export of a program without windows, alike for both.
    exported = [
        pulse.compile(_drive_once, schedule="asap").lower(s.qudits[0]).export_to_controller()
        for s in (qs, again)
    ]
    assert exported[0] == exported[1]
    assert "return_delay_ns" not in json.dumps(exported[0])


@pulse.kernel
def _drive_once(q):
    drive(get_drive_line(q), square(16, 0.1))  # noqa: F821
