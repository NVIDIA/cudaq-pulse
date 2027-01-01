# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inspect ideal checkpoint metrics and native CPU window options."""

import ctypes
import unittest
from types import SimpleNamespace

from native.capi import Complex, CpuOptions, PulseABI, ideal_expectation, size


class NativeExpectationTests(unittest.TestCase):
    def test_number_and_parity_use_mode_order_and_density_trace(self):
        density = (Complex * 36)()
        for basis, weight in ((1, 0.4), (3, 0.6), (4, 1.0)):
            density[basis * 7].real = weight
        density[1 * 6 + 3] = Complex(0.1, 0.2)
        density[3 * 6 + 1] = Complex(0.1, -0.2)
        modes, dimensions = (7, 2), (2, 3)
        self.assertAlmostEqual(ideal_expectation(density, modes, dimensions, 7, "number"), 0.5)
        self.assertAlmostEqual(ideal_expectation(density, modes, dimensions, 7, "parity"), 0.0)
        self.assertAlmostEqual(ideal_expectation(density, modes, dimensions, 2, "number"), 1.3)
        self.assertAlmostEqual(ideal_expectation(density, modes, dimensions, 2, "parity"), 0.4)

    def test_ideal_checkpoint_requires_a_valid_density_and_carrier(self):
        density = [1, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, "outside"):
            ideal_expectation(density, (7,), (2,), 2, "number")
        with self.assertRaisesRegex(ValueError, "match"):
            ideal_expectation(density, (7,), (3,), 7, "number")
        with self.assertRaisesRegex(ValueError, "positive trace"):
            ideal_expectation([0] * 4, (7,), (2,), 7, "parity")

    def test_only_bounded_classical_windows_set_the_native_flag(self):
        abi = object.__new__(PulseABI)
        abi.library = SimpleNamespace(cqp_module_next_classical_call=object())
        flags = []

        def call(method, module, options, result, result_count, dimension):
            native = ctypes.cast(options, ctypes.POINTER(CpuOptions)).contents
            flags.append((native.bounded_classical_window, native.window.contents.end_ns))
            ctypes.cast(dimension, ctypes.POINTER(size)).contents.value = 2

        abi.call = call
        settings = {
            name: []
            for name in (
                "anharmonicity_hz",
                "t1_ns",
                "t2_ns",
                "drive_scale_rad_per_ns",
                "thermal_populations",
                "qudit_frequency_hz",
            )
        }
        settings.update(modes=[0], level_counts=[2], dt_ns=0.025)
        abi.evolve(None, settings, 10, window=(0, 10))
        abi.evolve(None, settings, 10, window=(0, 10), bounded_classical=True)
        self.assertEqual(flags, [(0, 10), (1, 10)])
        with self.assertRaisesRegex(ValueError, "concrete simulation window"):
            abi.evolve(None, settings, 10, bounded_classical=True)
        abi.library = SimpleNamespace()
        with self.assertRaisesRegex(ValueError, "does not support bounded classical"):
            abi.evolve(None, settings, 10, window=(0, 10), bounded_classical=True)
