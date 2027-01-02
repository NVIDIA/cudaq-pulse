# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pulselab.runner import RunManager
from pulselab.workspace import Workspace, WorkspaceError, content_revision, json_object


class PointReadTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "pulse-lab.json").write_text('{"version":1}')
        self.runs = RunManager(Workspace(root), root / "runs")
        self.addCleanup(self.runs.close)
        self.run_id = "a" * 32
        self.path = self.save_run(self.run_id)
        self.decode = self.enterContext(patch("pulselab.runner.json_object", wraps=json_object))

    def save_run(self, run_id):
        directory = self.runs.storage / run_id
        directory.mkdir()
        self.runs._save(
            {
                "id": run_id,
                "action": "run",
                "status": "succeeded",
                "created_at": "2026-01-01",
                "recipe": {"routine": {"source": "rabi.py"}, "axes": []},
                "source_revision": "revision",
            }
        )
        points = [
            {"index": i, "point": {}, "display_point": {}, "metrics": {"x": i}} for i in range(2)
        ]
        path = directory / "result.json"
        path.write_text(json.dumps({"results": points}))
        return path

    def result_decodes(self):
        return sum(call.args[1] == "saved results" for call in self.decode.call_args_list)

    def test_points_and_indexed_artifacts_share_one_decode_and_return_independent_data(self):
        artifact = self.path.parent / "artifacts" / "notes"
        artifact.parent.mkdir()
        artifact.write_bytes(b"ok")
        result = json.loads(self.path.read_text())
        result["schedule"] = {"events": [{"operation": "drive"}]}
        result["artifacts"] = {
            "notes": {"path": "notes", "size": 2, "revision": content_revision(b"ok")}
        }
        self.path.write_text(json.dumps(result))

        point = self.runs.point(self.run_id, 0)
        point["schedule"]["events"].clear()
        point["metrics"]["x"] = 100
        point["artifacts"]["notes"]["path"] = "other"
        self.assertEqual(self.runs.point(self.run_id, 1)["metrics"]["x"], 1)
        self.assertEqual(self.runs.artifact(self.run_id, "notes", index=0), artifact)
        again = self.runs.point(self.run_id, 0)
        self.assertEqual(again["schedule"], result["schedule"])
        self.assertEqual(again["metrics"]["x"], 0)
        self.assertEqual(self.result_decodes(), 1)

        summary = self.runs.get(self.run_id)
        summary["results"][0]["metrics"]["x"] = 42
        self.assertEqual(self.runs.point(self.run_id, 0)["metrics"]["x"], 0)

    def test_edits_replacements_and_removal_invalidate_the_result(self):
        self.assertEqual(self.runs.point(self.run_id, 0)["metrics"]["x"], 0)
        result = json.loads(self.path.read_text())
        result["results"][0]["metrics"]["x"] = 2
        self.path.write_text(json.dumps(result))
        os.utime(self.path, (1, 1))
        self.assertEqual(self.runs.point(self.run_id, 0)["metrics"]["x"], 2)

        replacement = self.path.with_suffix(".tmp")
        result["results"][0]["metrics"]["x"] = 3
        replacement.write_text(json.dumps(result))
        os.utime(replacement, (1, 1))
        replacement.replace(self.path)
        self.assertEqual(self.runs.point(self.run_id, 0)["metrics"]["x"], 3)
        self.path.unlink()
        with self.assertRaisesRegex(WorkspaceError, "no recorded results"):
            self.runs.point(self.run_id, 0)

    def test_only_one_completed_run_is_retained(self):
        other = "b" * 32
        self.save_run(other)
        for run_id in (self.run_id, other, self.run_id, self.run_id):
            self.runs.point(run_id, 0)
        self.assertEqual(self.result_decodes(), 3)

    def test_oversized_results_are_read_each_time(self):
        with patch("pulselab.runner.POINT_CACHE_BYTES", 1):
            self.runs.point(self.run_id, 0)
            self.runs.point(self.run_id, 1)
        self.assertEqual(self.result_decodes(), 2)

    def test_partial_points_follow_the_live_preview(self):
        record = self.runs._record(self.run_id)
        self.runs._save({**record, "status": "running"})
        preview = self.path.with_name("partial-results.jsonl")
        for value in (1, 2):
            preview.write_text(json.dumps({"index": 0, "metrics": {"x": value}}) + "\n")
            point = self.runs.point(self.run_id, 0)
            self.assertTrue(point["partial"])
            self.assertEqual(point["metrics"]["x"], value)
        self.assertEqual(self.result_decodes(), 0)
