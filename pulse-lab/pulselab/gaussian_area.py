# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Solve a scaled Gaussian against a measured, piecewise-linear Rabi response."""

import math
from array import array

from .visual_program import finite

GAUSSIAN_LEAKAGE_CROSSING = 41.94477260351414
MAX_SOLVED_CYCLES = 1 << 22
MAX_AUTOMATIC_MEASURED_CYCLES = 1 << 14
MAX_RESPONSE_POINTS = 256
PREFIX_BLOCK = 128


def validate_rabi_response_curve(value):
    if not isinstance(value, list) or not 2 <= len(value) <= MAX_RESPONSE_POINTS:
        raise ValueError(
            f"A measured Rabi response needs 2 to {MAX_RESPONSE_POINTS} amplitude and rate pairs."
        )
    curve = []
    for point in value:
        if (
            not isinstance(point, list)
            or len(point) != 2
            or any(type(number) not in (int, float) or not 0 <= number <= 1e18 for number in point)
        ):
            raise ValueError(
                "Each measured Rabi point needs a finite nonnegative amplitude and rate "
                "within 10¹⁸."
            )
        amplitude, rate = point
        if not curve and (amplitude != 0 or rate != 0):
            raise ValueError("A measured Rabi response must start at [0, 0].")
        if curve and (amplitude <= curve[-1][0] or rate < curve[-1][1]):
            raise ValueError(
                "Measured Rabi amplitudes must increase strictly and rates must not decrease."
            )
        curve.append((float(amplitude), float(rate)))
    return tuple(curve)


class _SampledGaussian:
    def __init__(self, cycles):
        self.count = 4 * cycles
        blocks = self.count // PREFIX_BLOCK
        self.prefix = array("d", [0]) * (blocks + 1)
        correction = 0.0
        for index in range(blocks):
            first = index * PREFIX_BLOCK
            block = self._samples(first, first + PREFIX_BLOCK) - correction
            previous = self.prefix[index]
            self.prefix[index + 1] = previous + block
            correction = (self.prefix[index + 1] - previous) - block

    def _samples(self, first, last):
        total = 0.0
        count = self.count
        exp = math.exp
        for index in range(first, last):
            distance = 1 - (index + 0.5) / count
            total += exp(-2 * distance * distance)
        return total

    def _sum(self, first, last):
        left, right = (first + PREFIX_BLOCK - 1) // PREFIX_BLOCK, last // PREFIX_BLOCK
        if left >= right:
            return self._samples(first, last)
        return (
            self._samples(first, left * PREFIX_BLOCK)
            + (self.prefix[right] - self.prefix[left])
            + self._samples(right * PREFIX_BLOCK, last)
        )

    def _boundary(self, peak, amplitude, first):
        if amplitude >= peak:
            return self.count
        last = self.count
        while first < last:
            middle = (first + last) // 2
            distance = 1 - (middle + 0.5) / self.count
            if peak * math.exp(-2 * distance * distance) < amplitude:
                first = middle + 1
            else:
                last = middle
        return first

    def rotation(self, peak, curve, clock):
        first = 0
        total = 0.0
        # Eight midpoints per cycle, folded to the ascending half of the envelope.
        # On each response segment, a sample count and sum determine its rotation.
        for (left, low_rate), (right, high_rate) in zip(curve, curve[1:], strict=False):
            if first == self.count:
                break
            last = self._boundary(peak, right, first)
            count = last - first
            if count:
                mean = peak * (self._sum(first, last) / count)
                fraction = max(0.0, min(1.0, (mean - left) / (right - left)))
                total += count * (low_rate + fraction * (high_rate - low_rate))
            first = last
        return total / (4 * clock)


def _bounds(mode, duration_ns, peak_ceiling, drive, clock):
    minimum, maximum, cap = 1, MAX_SOLVED_CYCLES, None
    if mode == "duration":
        cycles = finite(duration_ns, "Gaussian duration") * clock
        minimum = round(cycles)
        if minimum < 1 or abs(cycles - minimum) > 1e-9:
            raise ValueError("A fixed-area Gaussian needs a positive whole-cycle duration.")
    elif mode == "ceiling":
        cap = finite(peak_ceiling, "Peak amplitude ceiling")
    elif mode == "automatic":
        maximum = MAX_AUTOMATIC_MEASURED_CYCLES
        alpha = drive.get("anharmonicity_hz")
        if alpha is not None:
            alpha = finite(alpha, "Calibrated anharmonicity")
        if alpha:
            detuning = math.tau * abs(alpha) * 1e-9
            crossing = GAUSSIAN_LEAKAGE_CROSSING * clock / detuning if detuning else math.inf
            minimum = max(1, math.ceil(crossing - 1e-9)) if math.isfinite(crossing) else maximum + 1
        cap = drive.get("peak_amplitude")
        if cap is None:
            raise ValueError(
                "Automatic measured Gaussian area needs a calibrated peak amplitude limit."
            )
        cap = finite(cap, "Peak amplitude ceiling")
    else:
        raise ValueError("Choose a Gaussian area solve mode.")
    if minimum > maximum:
        raise ValueError(
            f"Measured Gaussian area supports at most {maximum:,} controller cycles in this mode."
        )
    if cap is not None and cap <= 0:
        raise ValueError("The peak amplitude ceiling must be finite and positive.")
    return minimum, maximum, cap


def _shortest_cycles(need, minimum, maximum, rotation):
    if rotation(minimum) >= need:
        return minimum
    # Seed an exact search with the area per cycle of a scaled Gaussian.
    probe = min(maximum, max(1024, minimum))
    measured = rotation(probe)
    estimate = need / measured * probe if measured else math.inf
    guess = maximum if estimate >= maximum else max(minimum + 1, math.ceil(estimate))
    lo, hi, stride = minimum, maximum + 1, 1
    if rotation(guess) >= need:
        hi = guess
        while hi - lo > 1:
            test = max(lo + 1, guess - stride)
            if rotation(test) < need:
                lo = test
                break
            hi = test
            stride *= 2
    else:
        lo = guess
        while lo < maximum:
            test = min(maximum, guess + stride)
            if rotation(test) >= need:
                hi = test
                break
            lo = test
            stride *= 2
    if hi > maximum:
        raise ValueError(
            f"The measured Rabi response cannot make this rotation in up to {maximum:,} "
            f"controller cycles."
        )
    while hi - lo > 1:
        middle = (lo + hi) // 2
        if rotation(middle) >= need:
            hi = middle
        else:
            lo = middle
    return hi


def solve_measured_gaussian_area(mode, duration_ns, peak_ceiling, drive, angle, clock):
    if angle is None:
        raise ValueError("A measured Rabi response requires a rotation known while compiling.")
    curve = validate_rabi_response_curve(drive["response_curve"])
    minimum, maximum, cap = _bounds(mode, duration_ns, peak_ceiling, drive, clock)
    measured_max = curve[-1][0]
    if cap is not None and cap > measured_max:
        raise ValueError("The peak amplitude ceiling exceeds the measured Rabi response range.")
    peak_limit = measured_max if cap is None else cap
    need = abs(angle)
    if need == 0:
        return minimum, angle
    rotations = {}
    last_cycles = None
    sampled = None

    def shape(cycles):
        nonlocal last_cycles, sampled
        if cycles != last_cycles:
            sampled = _SampledGaussian(cycles)
            last_cycles = cycles
        return sampled

    def rotation(cycles):
        if cycles not in rotations:
            rotations[cycles] = shape(cycles).rotation(peak_limit, curve, clock)
        return rotations[cycles]

    cycles = minimum if mode == "duration" else _shortest_cycles(need, minimum, maximum, rotation)
    if rotation(cycles) < need:
        raise ValueError(
            "The requested rotation exceeds the measured Rabi response for this Gaussian duration."
        )
    waveform = shape(cycles)
    lo, hi = 0.0, peak_limit
    for _ in range(200):
        middle = (lo + hi) / 2
        if waveform.rotation(middle, curve, clock) < need:
            lo = middle
        else:
            hi = middle
        if hi - lo <= 1e-15 * hi:
            break
    return cycles, math.copysign((lo + hi) / 2, angle)
