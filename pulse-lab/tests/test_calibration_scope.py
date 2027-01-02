# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from pulselab.analysis import Calibrations, analyze_run
from pulselab.mcp import dispatch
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

    def test_mcp_analysis_and_calibration_select_a_sweep_slice(self):
        run = run_with_samples([(0.1, 0, 0.3), (0.2, 0, 0.4), (0.1, 1, 0.9), (0.2, 1, 0.5)])
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "pulse-lab.json").write_text('{"version": 1}', encoding="utf-8")
        service = Service(root, root / "state")
        self.addCleanup(service.runs.close)
        self.enterContext(patch.object(service.runs, "get", return_value=run))

        def call(tool, **options):
            arguments = {"id": "sweep", "axis": "amplitude", **options}
            reply = dispatch(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": f"pulse_lab_{tool}", "arguments": arguments},
                },
                service,
            )
            self.assertNotIn("error", reply)
            return json.loads(reply["result"]["content"][0]["text"])

        self.assertEqual(call("analyze_run", point_index=1)["point_index"], 2)
        fixed = {"bias": 0}
        scoped = call("analyze_run", fixed=fixed)
        self.assertEqual((scoped["point_index"], scoped["fixed"]), (1, fixed))
        proposal = call("propose_calibration", parameter="q0.pi_amplitude", fixed=fixed)
        self.assertEqual(proposal["analysis"], scoped)
        self.assertEqual(service.calibrations.list()[0]["analysis"], scoped)
        with self.assertRaisesRegex(ValueError, "other than the fit axis"):
            call("analyze_run", fixed={"amplitude": 0.1})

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
