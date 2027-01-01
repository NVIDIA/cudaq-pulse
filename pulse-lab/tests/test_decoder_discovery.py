# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pulselab.service import Service

ADAPTER = """
import json
from pathlib import Path
import sys

request = json.load(sys.stdin)
target = request["target"]
results = [{"point": point, "metrics": {"population": 0.5}} for point in request["points"]]
response = {"version": 1, "ok": True, "results": results}
directory = Path(request["artifacts_dir"])
if target != "quiet":
    (directory / "decoder.json").write_text(json.dumps({
        "version": 1, "decoder": "fixture", "calls": [{"function": "decode", "latency_ns": 4}],
    }))
    reference = "decoder.json"
    if request["backend"].startswith("hardware:"):
        (directory / "notes.json").write_text("{}")
        results[0]["artifacts"] = {"execution_notes": "notes.json"}
        response["artifacts"] = {"qec_telemetry": reference}
    else:
        results[0]["metrics"]["logical_error_rate"] = 0.01
        results[1]["artifacts"] = {"external.decoder_telemetry.json": reference}
print(json.dumps(response))
"""


class DecoderDiscoveryTests(unittest.TestCase):
    def test_command_and_mock_hardware_discover_saved_evidence_and_legacy_runs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "project"
            project.mkdir()
            command = [sys.executable, "adapter.py"]
            config = {
                "version": 1,
                "name": "QEC test",
                "hardware_backends": {
                    "mock": {
                        "command": command,
                        "targets": ["device"],
                        "max_points": 2,
                        "max_shots": 1,
                    }
                },
            }
            (project / "pulse-lab.json").write_text(json.dumps(config))
            (project / "adapter.py").write_text(ADAPTER)
            service = Service(project, root / "state")
            try:
                command_run = self.submit(service, command, "command", "device")
                hardware_run = self.submit(service, command, "hardware", "device", "hardware:mock")
                quiet_run = self.submit(service, command, "quiet", "quiet")
                self.assertEqual(
                    (command_run["decoder_point"], hardware_run["decoder_point"]), (1, 0)
                )
                self.assertIsNone(quiet_run["decoder_point"])

                command_artifact = service.read_artifact(
                    command_run["id"], "external.decoder_telemetry.json", index=1
                )
                hardware_artifact = service.read_artifact(hardware_run["id"], "qec_telemetry")
                self.assertEqual(command_artifact["text"], hardware_artifact["text"])
                self.assertIn(
                    "execution_notes", service.runs.point(hardware_run["id"], 0)["artifacts"]
                )

                for run in (command_run, hardware_run, quiet_run):
                    record = root / "state" / "runs" / run["id"] / "run.json"
                    data = json.loads(record.read_text())
                    del data["decoder_point"]
                    record.write_text(json.dumps(data))

                self.assertTrue(
                    all("decoder_point" not in run for run in service.call("list_runs"))
                )
                found = service.call("list_runs", {"decoder_discovery": True})
                self.assertEqual(
                    [run["id"] for run in found if run.get("decoder_point") is not None],
                    [hardware_run["id"]],
                )
                with patch("pulselab.runner.DECODER_HISTORY_LIMIT", 1):
                    limited = service.call("list_runs", {"decoder_discovery": True})
                self.assertTrue(all(run.get("decoder_point") is None for run in limited))
                with patch("pulselab.runner.DECODER_HISTORY_BYTES", 1):
                    limited = service.call("list_runs", {"decoder_discovery": True})
                self.assertTrue(all(run.get("decoder_point") is None for run in limited))
                self.assertEqual(
                    service.call("get_run", {"id": command_run["id"]})["decoder_point"], 1
                )
            finally:
                service.runs.close()

    def submit(self, service, command, name, target, backend="simulator"):
        path = f"experiments/{name}.lab.json"
        recipe = service.create_recipe(
            path,
            {
                "version": 1,
                "name": name,
                "target": target,
                "backend": backend,
                "routine": {
                    "kind": "command",
                    "source": "adapter.py",
                    "entry": "main",
                    "command": command,
                },
                "axes": [{"name": "round", "type": "integer", "start": 1, "stop": 2, "count": 2}],
            },
        )
        revision = recipe["revision"]
        token = (
            service.hardware_preflight(path, revision)["approval"]
            if backend.startswith("hardware:")
            else None
        )
        requested = service.submit(path, revision=revision, approval=token)
        run = service.runs.wait(requested["id"], 20)
        self.assertEqual(run["status"], "succeeded", run.get("error"))
        return run
