# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idle replacement: a fill that drives the coupling line of its own qudit
at the line's tone, as a cat's fill keeps its pump on while it idles."""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems.cat import CatModel

_TWO = pulse.quantum_system("cat_chain:2")
SYSTEM = _TWO.replace(
    model=CatModel(
        cats={0: 1, 2: 3},
        photons=4.0,
        levels={0: 20, 1: 4, 2: 20, 3: 4, 4: 2},
        buffer="eliminated",
    )
)
C0, B0, C1, B1 = (SYSTEM.qudit(label) for label in ("C0", "B0", "C1", "B1"))
CATS = (C0, B0, C1, B1)
BUFFER_OF = {C0: B0, C1: B1}
PUMP = 1.0
# The buffer drive that holds the cat at the model's photons: eps_d = photons g2.
_SCALE = SYSTEM.physical_qudits[1].drive.amplitude_scale_rad_per_ns
BUFFER = -4.0 * SYSTEM.couplings[0].control(1.0) / (_SCALE / 2 / (2 * math.pi) * 1e9)
IDLE = 2000


@pulse.kernel
def hold(s, b, duration):
    d, e, p = get_drive_line(s), get_drive_line(b), get_coupling_line(s, b)  # noqa: F821
    sync(d, e, p)  # noqa: F821
    drive(p, square(duration, PUMP), tone=p.tone)  # noqa: F821
    drive(e, square(duration, BUFFER))  # noqa: F821
    sync(d, e, p)  # noqa: F821


@pulse.kernel
def made_then_idle(s0, b0, s1, b1):
    # Both cats are made; then cat 1 is held while cat 0 waits its turn.
    d0, d1 = get_drive_line(s0), get_drive_line(s1)  # noqa: F821
    hold(s0, b0, 1000)
    hold(s1, b1, 1000)
    sync(d0, d1)  # noqa: F821
    hold(s1, b1, IDLE)
    sync(d0, d1)  # noqa: F821
    drive(d0, square(4, 0.0))  # noqa: F821


@pulse.kernel
def held_by_hand(s0, b0, s1, b1):
    d0, d1 = get_drive_line(s0), get_drive_line(s1)  # noqa: F821
    hold(s0, b0, 1000)
    hold(s1, b1, 1000)
    sync(d0, d1)  # noqa: F821
    hold(s0, b0, IDLE)
    hold(s1, b1, IDLE)
    sync(d0, d1)  # noqa: F821
    drive(d0, square(4, 0.0))  # noqa: F821


@pulse.kernel
def pumped(storage, window):
    buffer = BUFFER_OF[storage]
    pump_line = get_coupling_line(storage, buffer)  # noqa: F821
    drive(pump_line, square(window, PUMP), tone=pump_line.tone)  # noqa: F821
    drive(get_drive_line(buffer), square(window, BUFFER))  # noqa: F821


def _filled(kernel=made_then_idle, fill=pumped, **settings):
    # The storage's line holds no operation before its last pulse: its
    # windows are leading ones.
    defaults = {"threshold": 100, "qudits": [C0], "leading": True}
    rule = pulse.IdleReplacement(fill, **(defaults | settings))
    return pulse.compile(kernel).replace_idle(rule).lower(*CATS)


def _events(program):
    return sorted(
        (e.line, e.start_cycles, e.duration_cycles) for e in program.schedule if e.kind != "wait"
    )


def test_a_fill_pumps_its_qudits_coupling_line_over_the_whole_window():
    program = _filled()
    windows = [(w.qudit, w.start, w.end, w.filled, w.result) for w in program.idle_windows]
    # Before, C0's own coupling line is pumped: it is busy, not idle.
    assert windows == [(0, 1000, 1000 + IDLE, True, "filled by pumped()")]
    assert _events(program) == _events(held_by_hand.lower(*CATS))
    assert program.duration == made_then_idle.lower(*CATS).duration


@pulse.kernel
def buffer_busy(s0, b0, s1, b1):
    # B0's drive line is busy for 1000 cycles (placed as late as possible:
    # from 1000 to 2000) while C0 idles.
    d0, d1, e0 = get_drive_line(s0), get_drive_line(s1), get_drive_line(b0)  # noqa: F821
    sync(d0, d1, e0)  # noqa: F821
    drive(e0, square(1000, BUFFER))  # noqa: F821
    hold(s1, b1, IDLE)
    sync(d0, d1, e0)  # noqa: F821
    drive(d0, square(4, 0.0))  # noqa: F821


def test_the_window_is_left_alone_where_the_buffer_is_busy():
    program = _filled(buffer_busy)
    (window,) = program.idle_windows
    assert (window.start, window.end, window.filled) == (0, IDLE, False)
    assert window.result == (
        "left alone: pumped() drives the coupling line of qudits 0 and 1, and qudit 1 is busy "
        "from 1000 to 2000"
    )


def test_a_fill_that_fetches_another_qudits_coupling_line_is_refused():
    @pulse.kernel
    def elsewhere(storage, window):
        line = get_coupling_line(C1, B1)  # noqa: F821
        drive(line, square(window, 1.0), tone=line.tone)  # noqa: F821

    with pytest.raises(pulse.CompilationError, match="does not reach its qudit"):
        _filled(fill=elsewhere)


def test_a_fill_that_drives_a_coupling_line_at_baseband_is_refused():
    @pulse.kernel
    def baseband(storage, window):
        drive(get_coupling_line(storage, BUFFER_OF[storage]), square(window, 1.0))  # noqa: F821

    with pytest.raises(pulse.CompilationError, match="drives a coupling line at baseband"):
        _filled(fill=baseband)


def _storage(result, place):
    """The storage's state, the qudit at *place* of the result, and its
    mean photon number."""
    dims = result.dims
    rho = np.asarray(result.density_matrix).reshape(dims[::-1] * 2)
    keep = len(dims) - 1 - place
    for axis in sorted((k for k in range(len(dims)) if k != keep), reverse=True):
        rho = np.trace(rho, axis1=axis, axis2=axis + rho.ndim // 2)
    n = np.arange(rho.shape[0])
    return rho, float(np.real(np.trace(rho @ np.diag(n))))


def test_the_pump_fill_keeps_the_idle_cat_in_its_code_states():
    # Left alone for 2 us, the storage's Kerr and single-photon loss take
    # the cat out of |+alpha>, |-alpha>; with the pump on it stays there,
    # exactly as the same program pumped by hand.
    made, _ = _storage(pulse.simulate(hold, C0, B0, 1000), 0)
    found = {}
    for name, program in (
        ("left", made_then_idle.lower(*CATS)),
        ("filled", _filled()),
        ("by hand", held_by_hand.lower(*CATS)),
    ):
        result = pulse.simulate(program)
        rho, photons = _storage(result, result.qudits.index(0))
        state = result.code_state(C0)
        found[name] = (state.leakage, float(np.real(np.trace(made @ rho))), photons)
    assert found["filled"] == pytest.approx(found["by hand"], abs=1e-9)
    left, filled = found["left"], found["filled"]
    assert filled[0] < 0.01 < 0.3 < left[0]
    assert filled[1] > left[1] + 0.3
    assert abs(filled[2] - 4.0) < 0.15


def test_pump_fill_is_the_hand_written_fill():
    # The function reads the same values from the system as the fill above
    # takes from this module: the same program, and the same result.
    from cudaq_pulse.quantum_systems.cat import pump_fill

    by_hand, made = _filled(), _filled(fill=pump_fill(SYSTEM, pump=PUMP))
    assert _events(made) == _events(by_hand)
    assert [w.filled for w in made.idle_windows] == [True]
    assert made.idle_windows[0].result == "filled by pump_on()"
    expected = np.asarray(pulse.simulate(by_hand).density_matrix)
    found = np.asarray(pulse.simulate(made).density_matrix)
    assert np.max(np.abs(found - expected)) < 1e-9


def test_pump_fill_takes_a_cat_system():
    from cudaq_pulse.quantum_systems.cat import pump_fill

    with pytest.raises(pulse.InvalidValueError, match="whose model is a CatModel"):
        pump_fill(pulse.quantum_system("transmon_lattice:2"))
    with pytest.raises(pulse.InvalidTypeError, match="finite number"):
        pump_fill(SYSTEM, pump=True)
    with pytest.raises(pulse.InvalidValueError, match="g2 = 0 at pump 0"):
        pump_fill(SYSTEM, pump=0.0)


@pulse.kernel
def c1_busy(s0, b0, s1, b1):
    # C0 idles from vacuum while cat 1 is held: its fill makes the cat.
    d0, d1 = get_drive_line(s0), get_drive_line(s1)  # noqa: F821
    sync(d0, d1)  # noqa: F821
    hold(s1, b1, IDLE)
    sync(d0, d1)  # noqa: F821


def _made_by_pump_fill(system):
    """C0's photons and code-state leakage after pump_fill holds it from
    vacuum for the whole program."""
    from cudaq_pulse.quantum_systems.cat import pump_fill

    handles = [system.qudit(label) for label in ("C0", "B0", "C1", "B1")]
    rule = pulse.IdleReplacement(
        pump_fill(system), threshold=100, qudits=[handles[0]], leading=True, trailing=True
    )
    program = pulse.compile(c1_busy, schedule="asap").replace_idle(rule).lower(*handles)
    assert [w.filled for w in program.idle_windows] == [True]
    result = pulse.simulate(program)
    _, photons = _storage(result, result.qudits.index(0))
    return photons, result.code_state(handles[0]).leakage


def test_pump_fill_takes_the_exchange_the_pump_adds_to_a_static_one():
    # An exchange of 0.2 MHz that the pump raises by 1 MHz at amplitude 1:
    # the buffer drive is matched to the 1 MHz the pump adds, not to the
    # 1.2 MHz the control gives, and the cat is held at the model's photons.
    from cudaq_pulse.quantum_systems import Coupling
    from cudaq_pulse.quantum_systems.tuning import Table

    static, g2 = 2.0e5, 1.0e6
    pump = Table((-1.0, 0.0, 1.0), (static - g2, static, static + g2))
    offset = SYSTEM.replace(
        couplings=[Coupling((0, 1), static, control=pump), Coupling((2, 3), static, control=pump)]
    )
    photons, leakage = _made_by_pump_fill(offset)
    assert photons == pytest.approx(4.0, abs=0.15)
    assert leakage < 0.01


def test_pump_fill_reads_the_buffers_drive_scale_as_the_simulator_does():
    # A buffer with no drive scale of its own is driven at the system's
    # scale for it, as simulate drives it.
    bare = SYSTEM.physical_qudits[1].replace(drive=None)
    system = SYSTEM.replace(qudits={**SYSTEM.physical_qudits, 1: bare})
    assert system.drive_amplitude_scale(1) != _SCALE
    photons, leakage = _made_by_pump_fill(system)
    assert photons == pytest.approx(4.0, abs=0.15)
    assert leakage < 0.01


@pulse.kernel
def pumped_mid(s0, b0, s1, b1):
    # C0's coupling line is pumped at its tone from 40 to 1040: time on C0
    # and on B0, as a readout of either would be.
    d0, d1 = get_drive_line(s0), get_drive_line(s1)  # noqa: F821
    p = get_coupling_line(s0, b0)  # noqa: F821
    drive(d0, square(40, 0.1))  # noqa: F821
    sync(d0, p)  # noqa: F821
    drive(p, square(1000, 1.0), tone=p.tone)  # noqa: F821
    drive(d1, square(3000, 0.0))  # noqa: F821
    sync(d0, d1, p)  # noqa: F821
    drive(d0, square(40, 0.1))  # noqa: F821


@pulse.kernel
def kick(q, window):
    drive(get_drive_line(q), square(window, 0.05))  # noqa: F821


def test_a_pulse_at_a_coupling_lines_tone_is_time_on_its_qudits():
    rule = pulse.IdleReplacement(kick, threshold=100, qudits=[C0])
    program = pulse.compile(pumped_mid, schedule="asap").replace_idle(rule).lower(*CATS)
    windows = [(w.qudit, w.start, w.end, w.filled) for w in program.idle_windows]
    assert windows == [(0, 1040, 3000, True)]
    kicks = [
        (e.start_cycles, e.duration_cycles)
        for e in program.schedule
        if e.kind == "drive" and e.qudit == 0 and e.duration_cycles == 1960
    ]
    assert kicks == [(1040, 1960)]


@pulse.kernel
def reads_c0(s0, b0, s1, b1):
    # The kernel holds C0's readout line, so C0's fill may read it out.
    d0, r0, d1 = get_drive_line(s0), get_readout_line(s0), get_drive_line(s1)  # noqa: F821
    sync(d0, r0, d1)  # noqa: F821
    hold(s1, b1, IDLE)
    sync(d0, r0, d1)  # noqa: F821
    drive(d0, square(4, 0.0))  # noqa: F821


@pulse.kernel
def read_then_pump(storage, window):
    line, readout_line = get_drive_line(storage), get_readout_line(storage)  # noqa: F821
    sync(line, readout_line)  # noqa: F821
    readout(readout_line, square(100, 0.05))  # noqa: F821
    sync(line, readout_line)  # noqa: F821
    pump_line = get_coupling_line(storage, BUFFER_OF[storage])  # noqa: F821
    drive(pump_line, square(window - 200, PUMP), tone=pump_line.tone)  # noqa: F821


def test_a_fill_that_reads_out_does_not_fetch_a_coupling_line():
    # A fill that reads out is traced by the fills that read out, which
    # play on no coupling line: it is refused by name.
    with pytest.raises(pulse.CompilationError, match="fetches a coupling line"):
        _filled(reads_c0, fill=read_then_pump)
