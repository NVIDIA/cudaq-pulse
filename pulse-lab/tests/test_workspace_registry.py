# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise project selection, run isolation, and the fixed-project CLI default."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from pulselab.client import ClientError
from pulselab.mcp import dispatch
from pulselab.service import ApiError
from pulselab.workspace import WorkspaceError, content_revision
from pulselab.workspace_registry import WorkspaceRegistry

WORKER = """
import json
import sys
from pathlib import Path

request = json.load(sys.stdin)
Path(request["artifacts_dir"], "capture.txt").write_text(str(VALUE))
Path(request["artifacts_dir"], "point.bin").write_bytes(bytes([255]))
results = [{"point": point, "metrics": {"signal": VALUE}} for point in request["points"]]
results[0]["artifacts"] = {"capture": "point.bin"}
print(json.dumps({
    "version": 1, "ok": True, "results": results, "artifacts": {"capture": "capture.txt"},
}))
"""


class WorkspaceRegistryTest(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(prefix="pulse-workspaces-")
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name).resolve()
        self.state = self.root / "hub"
        self.state.mkdir()

    def registry(self, default=None):
        registry = WorkspaceRegistry(self.state, default)
        self.addCleanup(registry.close)
        return registry

    def open(self, registry, name):
        return registry.call(
            "open_workspace",
            {
                "root": str(self.root / name),
                "name": name,
                "initialize": True,
            },
            None,
        )

    def test_empty_hub_and_exclusive_profile_creation(self):
        registry = self.registry()
        self.assertEqual(registry.list_workspaces(), {"default": None, "workspaces": []})
        with self.assertRaises(ApiError) as missing:
            registry.call("workspace", None, None)
        self.assertEqual(missing.exception.code, "workspace_required")

        project = self.root / "oscillators"
        with self.assertRaises(ApiError):
            registry.open_workspace(str(project))
        self.assertFalse(project.exists())
        item = self.open(registry, "oscillators")
        profile = project / "pulse-lab.json"
        saved = profile.read_bytes()
        reopened = registry.open_workspace(str(project), initialize=True, name="Other name")
        self.assertEqual(item, reopened)
        self.assertEqual(profile.read_bytes(), saved)
        self.assertEqual(
            json.loads(saved), {"version": 1, "name": "oscillators", "environment": {}}
        )

    def test_workspace_transfer_preserves_sources_and_uses_the_local_toolchain(self):
        registry = self.registry()
        known = self.open(registry, "Configured")
        root = Path(known["root"])
        profile = root / "pulse-lab.json"
        profile.write_text(
            json.dumps(
                {
                    "version": 1,
                    "name": "Configured",
                    "default_recipe": "sweep.lab.json",
                    "environment": {
                        "python": "./bin/python",
                        "variables": {"LOCAL_TOOLCHAIN": "configured"},
                    },
                }
            ),
            encoding="utf-8",
        )
        (root / "sweep.lab.json").write_text("{}", encoding="utf-8")
        (root / "routines").mkdir()
        (root / "routines/pulse.py").write_bytes(b"\xef\xbb\xbfVALUE = 42\r\n")
        (root / "routines/pulse.mlir.pulsemap.json").write_bytes(b"{}\n")
        (root / "routines/compiled.mlirbc").write_bytes(b"\xff")
        transfer = registry.call("export_workspace_bundle", {"id": known["id"]}, None)
        files = {entry["path"]: entry["revision"] for entry in transfer["bundle"]["files"]}
        self.assertEqual(transfer["omitted"], ["routines/compiled.mlirbc"])
        self.assertNotIn("pulse-lab.json", files)
        self.assertIn("routines/pulse.mlir.pulsemap.json", files)
        self.assertNotIn("LOCAL_TOOLCHAIN", json.dumps(transfer))
        imported = registry.call(
            "import_workspace_bundle",
            {
                "bundle": transfer["bundle"],
                "parent": str(self.root),
                "toolchain_workspace": known["id"],
            },
            None,
        )
        self.assertNotEqual(imported["id"], known["id"])
        received = Path(imported["root"])
        self.assertEqual(received.parent, self.root)
        self.assertEqual(
            json.loads((received / "pulse-lab.json").read_text())["environment"]["python"],
            str(root / "bin/python"),
        )
        self.assertEqual(
            registry.call("workspace", None, imported["id"])["default_recipe"], "sweep.lab.json"
        )
        for path, revision in files.items():
            self.assertEqual(content_revision((received / path).read_bytes()), revision)
        self.assertEqual(registry.call("list_runs", None, imported["id"]), [])

    def test_workspace_transfer_rejects_unsafe_paths_and_conflicting_revisions(self):
        registry = self.registry()
        bundle = {"format": "cudaq-pulse.lab.workspace/1", "name": "Untrusted", "files": []}
        text = "saved\n"
        valid = {"path": "pulse.py", "text": text, "revision": content_revision(text.encode())}
        for files in (
            [{**valid, "path": "../pulse.py"}],
            [{**valid, "path": "PULSE-LAB.JSON"}],
            [valid, {**valid, "path": "PULSE.py"}],
            [valid, {**valid, "path": "pulse.py/code.py"}],
            [{**valid, "text": "changed"}],
        ):
            with self.subTest(files=files), self.assertRaises(WorkspaceError):
                registry.call(
                    "import_workspace_bundle", {"bundle": {**bundle, "files": files}}, None
                )
        self.assertFalse((self.root / "pulse.py").exists())
        self.assertFalse((self.state / "imports").exists())
        self.assertEqual(registry.list_workspaces()["workspaces"], [])

    def submit_capture(self, registry, identifier, value):
        registry.call(
            "create_file",
            {"path": "worker.py", "text": f"VALUE = {value}\n" + WORKER},
            identifier,
        )
        recipe = registry.call(
            "create_recipe",
            {
                "path": "sweep.lab.json",
                "recipe": {
                    "version": 1,
                    "name": "Signal",
                    "target": "local",
                    "routine": {
                        "kind": "command",
                        "source": "worker.py",
                        "entry": "main",
                        "command": [sys.executable, "{source}"],
                    },
                    "axes": [],
                },
            },
            identifier,
        )
        return registry.call(
            "submit", {"path": recipe["path"], "revision": recipe["revision"]}, identifier
        )["id"]

    def test_mcp_reads_named_artifacts_in_the_selected_workspace(self):
        registry = self.registry()
        workspace = self.open(registry, "readout")["id"]
        other = self.open(registry, "coupler")["id"]
        run = self.submit_capture(registry, workspace, 11)
        runs = registry.service(workspace).runs
        self.assertEqual(runs.wait(run, timeout=10)["status"], "succeeded")

        tool = "pulse_lab_read_artifact"
        request = {"jsonrpc": "2.0", "id": 1}
        listing = dispatch({**request, "method": "tools/list"}, None)
        entry = {item["name"]: item for item in listing["result"]["tools"]}[tool]
        self.assertTrue(entry["annotations"]["readOnlyHint"])
        self.assertEqual(entry["inputSchema"]["required"], ["id", "name"])

        def read(identifier=workspace, **arguments):
            class InProcessClient:
                def call(self, method, params):
                    try:
                        return registry.call(method, params, identifier)
                    except WorkspaceError as exc:
                        raise ClientError(str(exc), exc.code) from exc

            params = {"name": tool, "arguments": {"id": run, **arguments}}
            return dispatch(
                {**request, "method": "tools/call", "params": params}, InProcessClient()
            )

        def capture_at(**arguments):
            result = read(name="capture", **arguments)["result"]
            return json.loads(result["content"][0]["text"])

        self.assertEqual(read(name="capture", path="capture.txt")["error"]["code"], -32602)
        capture = capture_at()
        self.assertEqual((capture["encoding"], capture["text"]), ("utf-8", "11"))
        point = capture_at(index=0)
        self.assertEqual((point["encoding"], point["text"]), ("base64", "/w=="))
        with patch("pulselab.service.MAX_INLINE_ARTIFACT", 1):
            large = capture_at()
        self.assertEqual((large["encoding"], large["text"]), ("download", ""))
        self.assertEqual(parse_qs(urlsplit(large["downloadUrl"]).query)["workspace"], [workspace])

        self.assertTrue(read(name="missing")["result"]["isError"])
        self.assertTrue(read(other, name="capture")["result"]["isError"])
        runs.artifact(run, "capture").write_text("12")
        self.assertTrue(read(name="capture")["result"]["isError"])

    def test_isolated_sources_runs_and_artifacts_survive_hub_restart(self):
        registry = self.registry()
        first = self.open(registry, "readout")
        second = self.open(registry, "coupler")
        first_id, second_id = first["id"], second["id"]

        run_a = self.submit_capture(registry, first_id, 11)
        run_b = self.submit_capture(registry, second_id, 22)
        for identifier, run, value in ((first_id, run_a, 11), (second_id, run_b, 22)):
            result = registry.service(identifier).runs.wait(run, timeout=10)
            self.assertEqual(result["status"], "succeeded")
            self.assertEqual(result["results"][0]["metrics"], {"signal": value})
            artifact = registry.call("read_artifact", {"id": run, "name": "capture"}, identifier)
            self.assertEqual(artifact["text"], str(value))
            self.assertEqual(
                parse_qs(urlsplit(artifact["downloadUrl"]).query)["workspace"], [identifier]
            )

        with self.assertRaises(WorkspaceError):
            registry.call("read_artifact", {"id": run_a, "name": "capture"}, second_id)
        with self.assertRaises(ApiError) as invalid:
            registry.call("list_runs", None, "missing")
        self.assertEqual(invalid.exception.code, "workspace_not_found")
        registry.close()

        reopened = self.registry()
        self.assertEqual(reopened.open_workspace(first["root"]), first)
        self.assertEqual(reopened.call("get_run", {"id": run_b}, second_id)["id"], run_b)
        self.assertIsNone(reopened.list_workspaces()["default"])

    def test_explicit_cli_default_does_not_turn_into_hub_default(self):
        project = self.root / "ions"
        project.mkdir()
        (project / "pulse-lab.json").write_text('{"version": 1, "name": "Ion schedule"}')
        registry = self.registry(project)
        default = registry.list_workspaces()["default"]
        self.assertEqual(registry.call("workspace", None, None)["name"], "Ion schedule")
        self.assertEqual(registry.call("workspace", None, default)["root"], str(project))
        registry.close()

        neutral = self.registry()
        self.assertIsNone(neutral.list_workspaces()["default"])
        self.assertEqual(neutral.call("workspace", None, default)["root"], str(project))
        self.assertEqual(neutral.service(default).state, self.state)
