# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check measured Gaussian area against direct midpoint quadrature."""

import math
import unittest

from pulselab.gaussian_area import solve_measured_gaussian_area, validate_rabi_response_curve
from pulselab.visual_program import generate_visual

from tests.visual_cases import Q0, node, program

CURVE = [[0, 0], [0.1, 0.11], [0.24, 0.21], [0.53, 0.28], [0.7, 0.31]]
MODEL = {"response_curve": CURVE, "peak_amplitude": 0.4, "anharmonicity_hz": -2e8}
CLOCK = 2


def measured_area_graph():
    graph = program(
        "measured_gaussian_area",
        [
            node(
                "fixed",
                "gaussian_area",
                channel="q0",
                mode="duration",
                duration_ns=28,
                area_rad=-1.7,
            ),
            node(
                "ceiling",
                "gaussian_area",
                channel="q0",
                mode="ceiling",
                peak_ceiling=0.29,
                area_rad=2.7,
            ),
            node("automatic", "gaussian_area", channel="q0", mode="automatic", area_rad=2.7),
        ],
        channels=(Q0,),
    )
    graph["profile"] = "cudaq-pulse-0.35"
    return graph


def measured_rotation(cycles, peak, curve=CURVE):
    def response(value):
        for (a, ra), (b, rb) in zip(curve, curve[1:], strict=False):
            if value <= b:
                return ra + (rb - ra) * (value - a) / (b - a)
        raise AssertionError("The solution exceeded its measured calibration.")

    return math.fsum(
        response(abs(peak) * math.exp(-8 * ((index + 0.5) / (8 * cycles) - 0.5) ** 2))
        for index in range(8 * cycles)
    ) / (8 * CLOCK)


class MeasuredGaussianAreaTest(unittest.TestCase):
    def test_fixed_signed_duration_and_first_feasible_ceiling_cycle(self):
        cycles, peak = solve_measured_gaussian_area("duration", 172, None, MODEL, -5.1, CLOCK)
        self.assertEqual(cycles, 344)
        self.assertLess(peak, 0)
        self.assertAlmostEqual(measured_rotation(cycles, peak), 5.1, places=13)
        cycles, peak = solve_measured_gaussian_area("ceiling", None, 0.29, MODEL, 2.7, CLOCK)
        self.assertLessEqual(peak, 0.29)
        self.assertAlmostEqual(measured_rotation(cycles, peak), 2.7, places=13)
        self.assertLess(measured_rotation(cycles - 1, 0.29), 2.7)
        self.assertGreaterEqual(measured_rotation(cycles, 0.29), 2.7)

    def test_automatic_uses_scaled_leakage_floor_and_cap(self):
        cycles, peak = solve_measured_gaussian_area("automatic", None, None, MODEL, 2.7, CLOCK)
        self.assertEqual(cycles, 67)
        self.assertLessEqual(peak, MODEL["peak_amplitude"])
        self.assertAlmostEqual(measured_rotation(cycles, peak), 2.7, places=13)
        self.assertEqual(
            solve_measured_gaussian_area("automatic", None, None, MODEL, 0, CLOCK), (67, 0)
        )

    def test_invalid_curve_domain_and_symbolic_rotation_are_reported(self):
        for curve in (
            [[0.1, 0], [0.2, 0.3]],
            [[0, 0], [0.2, 0.3], [0.2, 0.4]],
            [[0, 0], [0.1, 0.3], [0.2, 0.2]],
        ):
            with (
                self.subTest(curve=curve),
                self.assertRaisesRegex(ValueError, "measured Rabi|Measured Rabi"),
            ):
                validate_rabi_response_curve(curve)
        with self.assertRaisesRegex(ValueError, "exceeds the measured Rabi response range"):
            solve_measured_gaussian_area("ceiling", None, 0.8, MODEL, 1.0, CLOCK)
        with self.assertRaisesRegex(
            ValueError, "exceeds the measured Rabi response for this Gaussian duration"
        ):
            solve_measured_gaussian_area("duration", 1, None, MODEL, 100.0, CLOCK)
        graph = measured_area_graph()
        graph["parameters"] = [{"name": "theta", "type": "float", "unit": "rad", "default": 1.0}]
        graph["operations"][0]["area_rad"] = "theta"
        with self.assertRaisesRegex(ValueError, "rotation known while compiling"):
            generate_visual("mlir", graph, target_options={"area_drives": {"0": MODEL}})


if __name__ == "__main__":
    unittest.main()
