# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check sweep narrowing proposals for descending and small-scale axes."""

import json
import tempfile
import unittest
from pathlib import Path

from pulselab.agent import Proposals
from pulselab.runner import RunManager
from pulselab.workspace import Workspace


class AgentProposeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pulse-lab-agent-")
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.project = root / "project"
        self.project.mkdir()
        (self.project / "pulse-lab.json").write_text(
            json.dumps({"version": 1, "name": "Agent propose"})
        )
        (self.project / "kernel.py").write_text("def k(): pass\n")
        self.workspace = Workspace(self.project)
        self.runs = RunManager(self.workspace, root / "state" / "runs")
        self.addCleanup(self.runs.close)
        self.proposals = Proposals(self.workspace, self.runs, root / "state" / "proposals")

    def _write_recipe(self, name, axis):
        recipe = {
            "version": 1,
            "name": name,
            "target": "transmon_surface17",
            "routine": {"kind": "python", "source": "kernel.py", "entry": "k"},
            "axes": [axis],
        }
        path = f"{name}.lab.json"
        (self.project / path).write_text(json.dumps(recipe))
        return path, self.workspace.read_recipe(path)["revision"]

    def test_narrow_descending_sweep_centered(self):
        path, revision = self._write_recipe(
            "desc", {"name": "detuning", "start": 10.0, "stop": 0.0, "count": 11}
        )
        proposal = self.proposals.propose(path, revision, "narrow the detuning sweep")
        axis = proposal["recipe"]["axes"][0]
        self.assertEqual(axis["start"], 6.25)
        self.assertEqual(axis["stop"], 3.75)

    def test_narrow_descending_sweep_around_point(self):
        path, revision = self._write_recipe(
            "desc_point", {"name": "detuning", "start": 10.0, "stop": 0.0, "count": 11}
        )
        run_id = "0" * 32
        run_dir = self.runs._directory(run_id)
        run_dir.mkdir()
        (run_dir / "run.json").write_text(
            json.dumps(
                {
                    "id": run_id,
                    "recipe_path": path,
                    "recipe": {"routine": {"source": "kernel.py"}},
                    "source_revision": "0" * 64,
                    "status": "succeeded",
                    "created_at": "2026-01-01T00:00:00.000+00:00",
                    "point_count": 1,
                    "completed_points": 1,
                    "point_index": 0,
                }
            )
        )
        (run_dir / "result.json").write_text(
            json.dumps(
                {
                    "results": [
                        {
                            "index": 0,
                            "point": {"detuning": 9.0},
                            "display_point": {"detuning": 9.0},
                            "metrics": {"population": 0.9},
                        }
                    ]
                }
            )
        )
        proposal = self.proposals.propose(
            path, revision, "narrow the detuning sweep", run_id=run_id, point_index=0
        )
        axis = proposal["recipe"]["axes"][0]
        self.assertEqual(axis["start"], 10.0)
        self.assertEqual(axis["stop"], 7.5)

    def test_narrow_small_log_sweep_preserves_positive_bounds(self):
        path, revision = self._write_recipe(
            "small_log",
            {"name": "amp", "spacing": "log", "start": 1e-13, "stop": 1e-12, "count": 5},
        )
        proposal = self.proposals.propose(path, revision, "narrow the amp sweep")
        axis = proposal["recipe"]["axes"][0]
        self.assertGreater(axis["start"], 0.0)
        self.assertLess(axis["start"], axis["stop"])
        self.assertGreaterEqual(axis["start"], 1e-13)
        self.assertLessEqual(axis["stop"], 1e-12)


if __name__ == "__main__":
    unittest.main()
