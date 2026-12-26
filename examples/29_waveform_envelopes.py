# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Waveform envelopes: the samples each built-in waveform plays.

Compiles one kernel that plays every built-in envelope, exports it for a
controller, and samples each drive's waveform with
``cudaq_pulse.controller.sample_waveform``: the complex envelope, one sample
per clock cycle, that the simulator and a controller play. It prints the
peak I and Q of each, and plots them all with matplotlib, from the viz
extra: pip install "cudaq-pulse[viz]".

The documentation's operations guide has an interactive version of the
plot, the waveform explorer.
"""

import math

import cudaq_pulse as pulse
from cudaq_pulse.controller import sample_waveform


def half_sine(t):
    """Half a sine period over 40 clock cycles (20 ns at 2 GHz), for custom():
    *t* is in clock cycles from the start of the pulse."""
    return 0.3 * math.sin(math.pi * t / 40)


# Expected cycles, peak |I| and peak |Q| in drive order.
EXPECTED = {
    "gaussian": (40, 0.3, 0.0),
    "square": (40, 0.2, 0.1),
    # The Gaussian derivative peaks one sigma from center: 0.3 * (beta / sigma) * exp(-0.5).
    "drag": (40, 0.3, 0.0091),
    "cosine": (40, 0.3, 0.0),
    "tanh_ramp": (40, 0.3, 0.0),
    "gaussian_square": (120, 0.3, 0.0),
    # Cycle midpoints nearest the sine peak are 19.5 and 20.5, giving 0.3 * cos(pi / 80).
    "custom": (40, 0.2998, 0.0),
    "custom_samples": (8, 0.3, 0.0),
}


@pulse.kernel
def every_envelope(
    qudit, duration, sigma, drag_beta, tanh_sigma, flat_top_duration, flat_top_width
):
    """Drive each built-in envelope once, in the order of EXPECTED."""
    d = get_drive_line(qudit)
    drive(d, gaussian(duration, 0.3, sigma))
    drive(d, square(duration, 0.2 + 0.1j))
    drive(d, drag(duration, 0.3, sigma, drag_beta))
    drive(d, cosine(duration, 0.3))
    drive(d, tanh_ramp(duration, 0.3, tanh_sigma))
    drive(d, gaussian_square(flat_top_duration, 0.3, sigma, flat_top_width))
    drive(d, custom(duration, half_sine))
    drive(d, custom_samples([0.0, 0.1, 0.2, 0.3, 0.2, 0.1, 0.0, -0.1]))


def main():
    qs = pulse.quantum_system("transmon_surface17")
    program = pulse.compile(every_envelope, quantum_system=qs).lower(
        qs.qudits[0],
        duration=20 * pulse.ns,
        sigma=5 * pulse.ns,
        drag_beta=0.25 * pulse.ns,
        tanh_sigma=2 * pulse.ns,
        flat_top_duration=60 * pulse.ns,
        flat_top_width=40 * pulse.ns,
    )
    drives = [e for e in program.export_to_controller()["events"] if e["kind"] == "drive"]
    envelopes = {}
    print(f"{'waveform':<16} {'cycles':>6} {'ns':>6} {'peak |I|':>9} {'peak |Q|':>9}")
    for name, event in zip(EXPECTED, drives, strict=True):
        samples = sample_waveform(event["waveform"], event["duration_cycles"])
        envelopes[name] = samples
        cycles = event["duration_cycles"]
        peak_i = abs(samples.real).max()
        peak_q = abs(samples.imag).max()
        expected_cycles, expected_i, expected_q = EXPECTED[name]
        assert cycles == len(samples) == expected_cycles, (
            f"{name}: expected {expected_cycles} cycles"
        )
        assert abs(peak_i - expected_i) <= 1e-4, f"{name}: peak |I| {peak_i}, expected {expected_i}"
        assert abs(peak_q - expected_q) <= 1e-4, f"{name}: peak |Q| {peak_q}, expected {expected_q}"
        print(f"{name:<16} {cycles:>6} {cycles / qs.clock_ghz:>6g} {peak_i:>9.4f} {peak_q:>9.4f}")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n  matplotlib not installed. Install it with the viz extra: cudaq-pulse[viz]")
        return
    fig, axes = plt.subplots(2, 4, figsize=(12, 5), sharey=True)
    for ax, (name, samples) in zip(axes.flat, envelopes.items(), strict=True):
        ax.plot(samples.real, label="I (real)")
        ax.plot(samples.imag, "--", label="Q (imag)")
        ax.set_title(name)
        ax.set_xlabel(f"clock cycles ({qs.clock_ghz:g} GHz)")
    axes[0, 0].legend()
    fig.tight_layout()
    print("\n  matplotlib figure created. Save it with fig.savefig('envelopes.png').")


if __name__ == "__main__":
    main()
