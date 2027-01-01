# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check typed sweep resolution and partial run inspection through the Lab API."""

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

from pulselab.service import Service
from pulselab.workspace import WorkspaceError

WORKER = """
import json
import time

request = json.load(__import__('sys').stdin)
rows = []
for index, point in enumerate(request['points']):
    assert type(point['gain']) is int
    assert type(point['enabled']) is bool
    metrics = {'signal': point['gain'] if point['enabled'] else 0}
    rows.append({'point': point, 'metrics': metrics})
    with open(request['partial_results_path'], 'a') as preview:
        preview.write(json.dumps({'index': index, 'metrics': metrics}) + '\\n')
    if index == 0:
        time.sleep(1)
print(json.dumps({'version': 1, 'ok': True, 'results': rows}))
"""


class TypedSweepTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pulse-lab-stream-")
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        project = root / "project"
        project.mkdir()
        (project / "pulse-lab.json").write_text(json.dumps({"version": 1, "name": "Typed sweeps"}))
        self.service = Service(project, root / "state")
        self.addCleanup(self.service.runs.close)
        self.call("create_file", path="routines/worker.py", text=WORKER)

    def call(self, operation, **params):
        return self.service.call(operation, params)

    def recipe(self):
        return {
            "version": 1,
            "name": "Typed sweep",
            "target": "test",
            "routine": {
                "kind": "command",
                "source": "routines/worker.py",
                "entry": "main",
                "command": [sys.executable, "{source}"],
            },
            "axes": [
                {"name": "gain", "type": "integer", "spacing": "values", "values": [3, 5]},
                {
                    "name": "enabled",
                    "type": "boolean",
                    "spacing": "values",
                    "values": [False, True],
                },
                {
                    "name": "offset_hz",
                    "unit": "MHz",
                    "spacing": "log",
                    "start": 1,
                    "stop": 16,
                    "count": 3,
                },
            ],
        }

    def test_partial_inspection_then_complete_result(self):
        recipe = self.call("create_recipe", path="trace.lab.json", recipe=self.recipe())
        run_id = self.call("submit", path=recipe["path"], revision=recipe["revision"])["id"]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            current = self.call("get_run", id=run_id)
            if current.get("results"):
                break
            time.sleep(0.02)
        self.assertTrue(current["partial"])
        self.assertEqual(current["shape"], [2, 2, 3])
        self.assertEqual(current["axes"][1]["samples"], [False, True])
        preview = self.call("get_point", id=run_id, index=0)
        self.assertIsNone(preview["schedule"])
        self.assertTrue(preview["partial"])
        finished = self.service.runs.wait(run_id, timeout=15)
        self.assertEqual(finished["status"], "succeeded")
        points = finished["results"]
        self.assertNotIn("partial", finished)
        self.assertEqual(len(points), 12)
        self.assertEqual(points[0]["point"], {"gain": 3, "enabled": False, "offset_hz": 1e6})
        self.assertEqual(points[-1]["point"], {"gain": 5, "enabled": True, "offset_hz": 16e6})
        self.assertAlmostEqual(points[1]["point"]["offset_hz"], 4e6)

    def test_reject_mismatched_spacing_and_type(self):
        recipe = self.recipe()
        recipe["axes"][0].update(spacing="linear", start=0, stop=3, count=3)
        with self.assertRaisesRegex(WorkspaceError, "integer step"):
            self.call("validate", recipe=recipe)


if __name__ == "__main__":
    unittest.main()
