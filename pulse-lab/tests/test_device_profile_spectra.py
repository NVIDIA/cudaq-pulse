# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import unittest

from native.device_profile import profile_options


class DeviceSpectraTest(unittest.TestCase):
    def test_normalizes_a_complex_system_drive_and_honors_active_levels(self):
        profile = {
            "format": "cudaq-pulse.system/1",
            "clock_ghz": 2,
            "model": {"kind": "transmon", "levels": {"3": 3}},
            "qudits": [
                {
                    "index": 3,
                    "frequency_hz": 5e9,
                    "anharmonicity_hz": -2e8,
                    "energies_hz": [0, 5e9, 9.8e9],
                    "drive": {
                        "operator": {
                            "real": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                            "imag": [[0, -2, 0], [2, 0, -6], [0, 6, 0]],
                        }
                    },
                }
            ],
        }
        result = profile_options(profile, {"modes": [3]})
        self.assertEqual(result["qudit_spectra"], [3, 3, 0, 0, -2e8, 1.0, 3.0])
        self.assertEqual(result["anharmonicity_hz"][3], 0.0)
        narrowed = profile_options(profile, {"modes": [3], "level_counts": [0, 0, 0, 2]})
        self.assertEqual(narrowed["qudit_spectra"], [3, 2, 0, 0, 1.0])

    def test_system_file_uses_its_spectral_f01_and_effective_ladder_calibration(self):
        profile = {
            "format": "cudaq-pulse.system/1",
            "clock_ghz": 2,
            "model": {"kind": "transmon"},
            "qudits": [
                {"index": 0, "frequency_hz": 5e9, "energies_hz": [0, 5e9 + 0.5, 9.8e9]},
                {
                    "index": 1,
                    "frequency_hz": 5.9e9,
                    "anharmonicity_hz": -230e6,
                    "drive": {"kind": "microwave"},
                    "calibrations": [
                        {"gate": "x", "duration_ns": 40, "sigma_ns": 10, "amplitude": 0.5}
                    ],
                    "t1_us": 80,
                    "t2_star_us": 60,
                    "thermal_population": 0.025,
                },
            ],
        }
        result = profile_options(profile, {"modes": [0, 1]})
        self.assertEqual(result["level_counts"], [3, 3])
        self.assertEqual(result["drive_frequencies_hz"], [5e9, 5.9e9])
        self.assertEqual(result["qudit_frequency_hz"], [5e9 + 0.5, 5.9e9])
        self.assertEqual(result["anharmonicity_hz"], [0, -230e6])
        self.assertEqual(result["t1_ns"], [0, 80000])
        self.assertEqual(result["t2_ns"], [0, 60000])
        self.assertEqual(result["thermal_populations"], [0, 0.025])
        rate = math.pi / (5.0 * math.sqrt(2 * math.pi) * math.erf(math.sqrt(2)))
        self.assertAlmostEqual(result["drive_scale_rad_per_ns"][1], rate)

    def test_operator_coupling_with_an_inactive_spectator_stays_compile_only(self):
        profile = {
            "format": "cudaq-pulse.system/1",
            "clock_ghz": 2,
            "qudits": [{"index": q, "frequency_hz": 5e9} for q in range(3)],
            "couplings": [{"qudits": [0, 1], "strength_hz": 1e6, "operator": [[[0]]]}],
        }
        active = profile_options(profile, {"modes": [0]})
        self.assertEqual(active["exchange_couplings"], [])
        self.assertIn("operator couplings on 0–1", active["unsupported_simulation"])
        self.assertIn("native Python runner", active["unsupported_simulation"])
        self.assertNotIn("unsupported_simulation", profile_options(profile, {"modes": [2]}))

    def test_uses_bare_simulation_tone_beside_dressed_compile_frequency(self):
        profile = {
            "format": "cudaq-pulse.target/1",
            "clock_ghz": 2,
            "carrier_ids": [1, 2],
            "qudit_frequencies_hz": [0, 5.1e9, 5.2e9],
            "qudit_spectra": [1, 3, 0, 0, -2e8, 1, 1.5],
            "qudit_spectrum_frequencies_hz": {"1": 5e9, "2": 5.15e9},
            "level_counts": [0, 3, 3],
            "anharmonicity_hz": [0, 0, -2e8],
            "drive_scale_rad_per_ns": [1, 1, 0.15],
            "t1_ns": [0, 0, 80000],
            "t2_ns": [0, 0, 60000],
            "thermal_populations": [0, 0, 0.025],
            "static_zz": [{"carriers": [1, 2], "rate_hz": -112000}],
        }
        result = profile_options(profile, {"modes": [1, 2]})
        self.assertEqual(result["drive_frequencies_hz"][1], 5.1e9)
        self.assertEqual(result["qudit_frequency_hz"], [0, 5e9, 5.15e9])
        self.assertEqual(result["qudit_spectra"], profile["qudit_spectra"])
        for field in (
            "level_counts",
            "anharmonicity_hz",
            "drive_scale_rad_per_ns",
            "t1_ns",
            "t2_ns",
            "thermal_populations",
        ):
            self.assertEqual(result[field], profile[field])
        self.assertEqual(result["static_zz"], profile["static_zz"])
        self.assertEqual(profile_options(profile, {"modes": [1]})["static_zz"], [])
