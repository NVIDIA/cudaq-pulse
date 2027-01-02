# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from pulselab.analysis import Calibrations, analyze_run
from pulselab.runner import RunManager
from pulselab.service import Service


def run_with_samples(samples):
    return {
        "id": "sweep",
        "recipe_revision": "recorded-revision",
        "status": "succeeded",
        "recipe": {"target": "device", "axes": [{"name": "amplitude"}, {"name": "bias"}]},
        "results": [
            {
                "index": index,
                "display_point": {"amplitude": amplitude, "bias": bias},
                "metrics": {"population": population},
            }
            for index, (amplitude, bias, population) in enumerate(samples)
        ],
    }


class CalibrationScopeTests(unittest.TestCase):
    def test_peak_and_proposal_use_fixed_slice_without_changing_legacy_peaks(self):
        run = run_with_samples([(0.1, 0, 0.3), (0.2, 0, 0.4), (0.1, 1, 0.9), (0.2, 1, 0.5)])

        class RunStore:
            def get(self, _id):
                return run

        with TemporaryDirectory() as directory:
            service = Service.__new__(Service)
            service.runs = RunStore()
            service.calibrations = Calibrations(Path(directory), service.runs)
            legacy = service.analyze("sweep", axis="amplitude", point_index=1)
            fixed = {"bias": 0}
            scoped = service.analyze("sweep", axis="amplitude", fixed=fixed)
            proposal = service.propose_calibration(
                "sweep", "amplitude", "q0.pi_amplitude", fixed=fixed
            )

        self.assertEqual((legacy["point_index"], legacy["value"]), (2, 0.1))
        self.assertNotIn("fixed", legacy)
        self.assertEqual((scoped["point_index"], scoped["value"], scoped["fixed"]), (1, 0.2, fixed))
        self.assertEqual(proposal["analysis"], scoped)

    def test_fit_keeps_existing_point_slice_and_accepts_explicit_slice(self):
        run = run_with_samples(
            [
                (
                    index / 20,
                    bias,
                    offset + 0.35 * math.sin(math.pi * index / 20 / (2 * angle)) ** 2,
                )
                for bias, offset, angle in [(0, 0.1, 0.2), (1, 0.4, 0.35)]
                for index in range(12)
            ]
        )
        options = {"axis": "amplitude", "metric": "population", "method": "rabi"}
        by_point = analyze_run(run, **options, point_index=3)
        by_slice = analyze_run(run, **options, fixed={"bias": 0})
        self.assertEqual(by_point["fixed"], by_slice["fixed"])
        self.assertEqual(by_point["samples"], by_slice["samples"])
        self.assertAlmostEqual(by_slice["value"], 0.2, places=4)
        with self.assertRaisesRegex(ValueError, "selected sweep slice"):
            analyze_run(run, **options, fixed={"bias": 2})

    def test_rabi_fit_of_many_pi_rotations(self):
        for angle in (0.03, 0.05, 0.12, 0.2, 0.3):
            run = run_with_samples(
                [
                    (index / 40, 0, 0.1 + 0.8 * math.sin(math.pi * index / 80 / angle) ** 2)
                    for index in range(41)
                ]
            )
            fit = analyze_run(
                run, axis="amplitude", metric="population", method="rabi", fixed={"bias": 0}
            )
            self.assertAlmostEqual(fit["value"], angle, places=4)
            self.assertLess(fit["rmse"], 1e-3)

    def test_rabi_analysis_and_promotion_require_drive_amplitude(self):
        run = run_with_samples(
            [(x, x, math.sin(math.pi * x / 0.4) ** 2) for x in [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]]
        )
        run["recipe"]["axes"] = [{"name": "phase_rad", "unit": "rad"}]
        for row in run["results"]:
            row["display_point"] = {"phase_rad": row["display_point"]["bias"]}
        with self.assertRaisesRegex(ValueError, "drive amplitude"):
            analyze_run(run, axis="phase_rad", metric="population", method="rabi")
        peak = analyze_run(run, axis="phase_rad", metric="population", method="peak")
        with TemporaryDirectory() as directory:
            archive = Calibrations(directory, SimpleNamespace(get=lambda _id: run))
            legacy = archive.propose("sweep", "q0.pi_amplitude", {**peak, "method": "rabi"})
            with self.assertRaisesRegex(ValueError, "drive amplitude"):
                archive.promote(legacy["id"])
            self.assertEqual(archive.list()[0]["status"], "proposed")

        run["recipe"]["axes"] = [{"name": "control", "analysis_role": "drive_amplitude"}]
        for row in run["results"]:
            row["display_point"] = {"control": row["display_point"]["phase_rad"]}
        fit = analyze_run(run, axis="control", metric="population", method="rabi")
        self.assertAlmostEqual(fit["value"], 0.2, places=4)

    def test_comparison_matches_resolved_coordinates_and_subtracts_comparison(self):
        first = {
            "status": "succeeded",
            "results": [
                {
                    "point": {"detuning_hz": 1000000.0},
                    "display_point": {"detuning_hz": 1.0},
                    "metrics": {"population": 0.75},
                },
                {
                    "point": {"detuning_hz": 2000000.0},
                    "display_point": {"detuning_hz": 2.0},
                    "metrics": {"population": 0.5},
                },
            ],
        }
        second = {
            "status": "succeeded",
            "results": [
                {
                    "point": {"detuning_hz": 1000.0},
                    "display_point": {"detuning_hz": 1.0},
                    "metrics": {"population": 0.125},
                },
                {
                    "point": {"detuning_hz": 2000000.0},
                    "display_point": {"detuning_hz": 2000.0},
                    "metrics": {"population": 0.25},
                },
            ],
        }
        runner = SimpleNamespace(get={"selected": first, "comparison": second}.__getitem__)
        result = RunManager.compare(runner, "selected", "comparison")
        self.assertEqual(result["matched_points"], 1)
        self.assertEqual(result["points"][0]["point"], {"detuning_hz": 2000000.0})
        self.assertEqual(result["points"][0]["delta"], {"population": 0.25})

    def test_population_comparison_uses_the_recorded_qudit_and_level_for_each_point(self):
        def run(level, value, target="device", second_qudit=0):
            routine = {"kind": "python", "options": {"metric_level": level}}
            record = {"status": "succeeded", "recipe": {"target": target, "routine": routine}}
            rows = [
                {
                    "index": index,
                    "point": {"bias": index},
                    "display_point": {"bias": index},
                    "metrics": {"population": value, "simulated_duration_ns": 10},
                    "population_qudit": qudit,
                    "simulation_modes": [0, 1],
                }
                for index, qudit in enumerate((0, second_qudit))
            ]
            runner = SimpleNamespace(_record=lambda _: record, _result=lambda _: {"results": rows})
            return RunManager.get(runner, "recorded")

        first = run(0, 0.875)
        for other in (run(1, 0.125), run(0, 0.125, target="another")):
            comparison = RunManager.compare({"a": first, "b": other}, "a", "b")
            self.assertIn("population_warning", comparison)
            self.assertEqual(comparison["points"][0]["delta"], {"simulated_duration_ns": 0})

        mixed = run(0, 0.75, second_qudit=1)
        comparison = RunManager.compare({"a": first, "b": mixed}, "a", "b")
        self.assertIn("population_warning", comparison)
        self.assertEqual(comparison["points"][0]["delta"]["population"], 0.125)
        self.assertNotIn("population", comparison["points"][1]["delta"])

    def test_population_comparison_checks_native_basis_order_and_level_counts(self):
        def run(modes, counts):
            routine = {"kind": "mlir", "options": {"modes": modes, "level_counts": counts}}
            return {
                "status": "succeeded",
                "recipe": {"target": "device", "routine": routine},
                "results": [{"point": {}, "metrics": {"population": 0.5}}],
            }

        first = run([2, 0], [3, 0, 2])
        for other in (run([0, 2], [3, 0, 2]), run([2, 0], [2, 0, 3]), run([2, 0], [])):
            result = RunManager.compare({"a": first, "b": other}, "a", "b")
            self.assertIn("population_warning", result)
            self.assertEqual(result["points"][0]["delta"], {})
        result = RunManager.compare({"a": first, "b": first}, "a", "b")
        self.assertNotIn("population_warning", result)
        self.assertEqual(result["points"][0]["delta"], {"population": 0})
