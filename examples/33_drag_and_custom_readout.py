# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A DRAG x90 built from ``derivative()`` and a readout built from a probe
and its acquisition windows.

The x90 is a raised-cosine envelope with its own exact time derivative on Q,
``amp * envelope + 1j * beta * derivative(envelope)``: DRAG for any shape,
written with the operators on waveforms. The readout is ``probe()``, the
pulse the readout line plays, and ``acquire()``, a window of the signal the
line receives, anchored to the probe by an offset, integrated against
weights given as I and Q, and discriminated by a threshold on I.

The x90 is calibrated for qudit D1 of ``transmon_surface17``: its
amplitude turns the qudit by pi/2 (P1 = 0.5), and its DRAG coefficient is
``-amp / alpha``, alpha the qudit's anharmonicity in radians per cycle. The
example simulates it with three levels and checks both: P1 is 0.5, and the
population it leaves in level 2 is lower than without DRAG.

It prints the x90's samples as a controller plays them, and the probe and
its window as a backend reads them from ``ScheduledKernel.detail()``, and
checks both against what they are written to be. On a controller that
states a detector for the qudit, the window holds that detector, and its
record names it.
"""

import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.controller import sample_waveform

X90_CYCLES = 40


@pulse.kernel
def x90(qudit, amp: float, beta: float):
    """The DRAG x90 alone, to simulate."""
    drive_line = get_drive_line(qudit)
    envelope = cosine(X90_CYCLES, 1.0)
    drive(drive_line, amp * envelope + 1j * beta * derivative(envelope))


@pulse.kernel
def x90_then_measure(qudit, amp: float, beta: float, threshold: float):
    """A DRAG x90 on the qudit's drive line, then a probe of 400 cycles and
    a window of 320 cycles starting 64 cycles into it."""
    drive_line = get_drive_line(qudit)
    envelope = cosine(X90_CYCLES, 1.0)
    drive(drive_line, amp * envelope + 1j * beta * derivative(envelope))
    readout_line = get_readout_line(qudit)
    sync(drive_line, readout_line)
    p = probe(readout_line, square(400, 0.05))
    weights = (square(320, 1.0), square(320, 0.0))
    return acquire(p, 64, weights, ((0.0, 0.0, threshold), (1.0, 0.0, 0.0)))


def populations(qs, amp: float, beta: float) -> np.ndarray:
    """The populations of levels 0, 1 and 2 after the x90, from the qudit's
    thermal state."""
    program = pulse.compile(x90, quantum_system=qs).lower(qs.qudits[0], amp, beta)
    result = pulse.simulate(program, levels=3)
    return np.real(np.diag(np.asarray(result.density_matrix)))


def main():
    qs = pulse.quantum_system("transmon_surface17")
    d1 = qs.physical_qudits[0]
    assert d1.anharmonicity_hz is not None
    # The anharmonicity in radians per cycle of the program clock.
    alpha = 2 * math.pi * d1.anharmonicity_hz * 1e-9 / qs.clock_ghz
    amp = 0.1575  # a pi/2 turn of D1 in 40 cycles
    beta = -amp / alpha
    threshold = 0.002

    drag = populations(qs, amp, beta)
    plain = populations(qs, amp, 0.0)
    print(f"x90 on {d1.label}: amp {amp}, beta {beta:.4f} = -amp / alpha, alpha {alpha:.4f}")
    print(f"  P1 {drag[1]:.4f}, P2 {drag[2]:.3e} with DRAG, {plain[2]:.3e} without")
    assert abs(drag[1] - 0.5) < 1e-2
    assert drag[2] < plain[2]

    program = pulse.compile(x90_then_measure, quantum_system=qs).lower(
        qs.qudits[0], amp, beta, threshold
    )
    detail = program.detail()
    (window,) = detail.acquisitions
    probe_pulse = window.probe

    # The detail's record of a drive is that of the probe: a pulse.
    (x90,) = [
        event
        for event in detail.events
        if isinstance(event, type(probe_pulse)) and event.kind == "drive"
    ]
    assert x90.waveform is not None
    samples = sample_waveform(x90.waveform, X90_CYCLES, at=0.5)
    print(f"x90: {x90.duration_cycles} cycles from cycle {x90.start_cycles}")
    for k in (0, 10, 20, 30, 39):
        print(f"  sample {k:2d}: I {samples[k].real:+.6f}  Q {samples[k].imag:+.6f}")
    # I is amp times the raised cosine, Q beta times its slope per cycle.
    t = np.arange(X90_CYCLES) + 0.5
    cosine_samples = 0.5 * (1 - np.cos(2 * math.pi * t / X90_CYCLES))
    slope = math.pi / X90_CYCLES * np.sin(2 * math.pi * t / X90_CYCLES)
    assert np.allclose(samples.real, amp * cosine_samples, rtol=0, atol=1e-12)
    assert np.allclose(samples.imag, beta * slope, rtol=0, atol=1e-12)

    assert probe_pulse.frequency_hz is not None
    print(
        f"probe: {probe_pulse.duration_cycles} cycles from cycle {probe_pulse.start_cycles} "
        f"on line {probe_pulse.line} ({detail.lines[probe_pulse.line]['role']}), "
        f"at {probe_pulse.frequency_hz / 1e9:.4f} GHz"
    )
    print(
        f"window: {window.window_cycles} cycles from cycle {window.window_start_cycles} "
        f"({window.offset_cycles} after the probe starts), levels {window.levels}"
    )
    assert probe_pulse.kind == "probe" and probe_pulse.duration_cycles == 400
    assert probe_pulse.start_cycles >= x90.start_cycles + x90.duration_cycles
    assert window.window_start_cycles == probe_pulse.start_cycles + 64
    assert window.window_cycles == 320
    assert window.levels == ((0.0, 0.0, threshold), (1.0, 0.0, 0.0))
    weights = sample_waveform(window.weights, window.window_cycles)
    assert np.abs(weights - 1.0).max() == 0.0

    # On a controller whose detector 0 records the qudit, the check counts
    # the window's hold on it, and the window's record names it.
    controller = pulse.Controller(detectors={probe_pulse.qudit: 0})
    on_controller = qs.replace(control_system=pulse.ControlSystem(controllers=[controller]))
    recorded = pulse.compile(x90_then_measure, quantum_system=on_controller).lower(
        on_controller.qudits[0], amp, beta, threshold
    )
    (window_there,) = recorded.detail().acquisitions
    print(
        f"window on line {window_there.probe.line}: detector {window_there.detector}, "
        f"outcome {window_there.index}"
    )
    assert window_there.detector == 0 and window_there.index == 0
    assert window_there.window_start_cycles == window.window_start_cycles

    # A new threshold and new DRAG numbers are a rebind: nothing compiles again.
    again = program.rebind({"beta": 0.1, "threshold": -0.004})
    assert again.detail().acquisitions[0].levels[0] == (0.0, 0.0, -0.004)
    print("rebound threshold:", again.detail().acquisitions[0].levels[0][2])


if __name__ == "__main__":
    main()
