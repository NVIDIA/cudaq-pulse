# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reproduce captured simulation inputs through the normal job queue."""

import json
import os
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pulselab.browser_bundle import export_browser_bundle, export_browser_point
from pulselab.mcp import dispatch
from pulselab.service import ApiError, Service
from pulselab.workspace import WorkspaceError, content_revision

WORKER = """import json
import os
from pathlib import Path
import sys

request = json.load(sys.stdin)
if os.environ['REPLAY_PROFILE'] == 'fails':
    print(json.dumps({'version': 1, 'ok': False, 'error': 'fixture worker failure'}))
    raise SystemExit(0)
root = Path(request['project_root'])
scale = json.loads((root / 'scale.json').read_text())
points = request['points']
results = [
    {'point': point, 'metrics': {'signal': point['amplitude'] * scale,
                                 'extra_file': int((root / 'unrecorded.txt').exists())}}
    for point in points
]
print(json.dumps({'version': 1, 'ok': True, 'results': results}))
"""


class ReproduceRunTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.project = self.root / "project"
        self.project.mkdir()
        self.write_config("original")
        (self.project / "worker.py").write_text(WORKER, encoding="utf-8")
        (self.project / "scale.json").write_text("3", encoding="utf-8")
        self.service = Service(self.project, self.root / "state")
        self.addCleanup(self.service.runs.close)

    def write_config(self, profile, hardware=False):
        config = {"version": 1, "environment": {"variables": {"REPLAY_PROFILE": profile}}}
        if hardware:
            config["hardware_backends"] = {
                "fixture": {
                    "command": [sys.executable, "{source}"],
                    "targets": ["test"],
                    "max_points": 10,
                    "max_shots": 1,
                },
            }
        (self.project / "pulse-lab.json").write_text(json.dumps(config), encoding="utf-8")

    def recipe(self, name="simulation", backend="simulator"):
        return self.service.call(
            "create_recipe",
            {
                "path": f"{name}.lab.json",
                "recipe": {
                    "version": 1,
                    "name": name,
                    "target": "test",
                    "backend": backend,
                    "routine": {
                        "kind": "command",
                        "source": "worker.py",
                        "entry": "main",
                        "command": [sys.executable, "{source}"],
                        "dependencies": ["scale.json"],
                    },
                    "axes": [
                        {"name": "amplitude", "start": 1, "stop": 3, "count": 3, "type": "integer"}
                    ],
                },
            },
        )

    def submit(self, recipe, **options):
        return self.service.call(
            "submit", {"path": recipe["path"], "revision": recipe["revision"], **options}
        )

    def finish(self, job):
        return self.service.runs.wait(job["id"], 10)

    def reproduce(self, job):
        return self.service.call(
            "reproduce_run", {"id": job["id"], "input_revision": job["input_revision"]}
        )

    def record_path(self, run):
        return self.root / "state" / "runs" / run["id"]

    def test_adapter_starter_captures_python_source_and_runs_the_site_function(self):
        profile = self.service.call("hardware_adapters")
        script = self.service.call("create_hardware_adapter_script", {"name": "partner-test"})
        path = script["path"]
        self.assertEqual(path, "adapters/partner-test.py")
        self.assertEqual(self.service.call("hardware_adapters"), profile)
        self.assertEqual(self.service.call("list_runs"), [])
        with self.assertRaisesRegex(WorkspaceError, "changed"):
            self.service.call("create_hardware_adapter_script", {"name": "partner-test"})

        self.service.call(
            "save_hardware_adapter",
            {
                "name": "partner-test",
                "revision": profile["revision"],
                "adapter": {
                    "command": [sys.executable, path],
                    "targets": ["test"],
                    "max_points": 3,
                    "max_shots": 1,
                    "dependencies": [path],
                },
            },
        )
        public_adapter = self.service.call("workspace")["hardware_backends"]["partner-test"]
        self.assertEqual(public_adapter["source"], path)
        self.assertNotIn("command", public_adapter)
        recipe = self.recipe(backend="hardware:partner-test")
        args = {"path": recipe["path"], "revision": recipe["revision"]}
        ticket = self.service.call("hardware_preflight", args)
        self.assertEqual(self.service.call("list_runs"), [])
        unconfigured = self.finish(self.submit(recipe, approval=ticket["approval"]))
        self.assertEqual(unconfigured["status"], "failed")
        self.assertIn("Connect acquire_point()", unconfigured["error"])

        configured = script["text"].replace(
            "raise RuntimeError(\"Connect acquire_point() to your lab's "
            'Python integration first.")',
            'print("site progress", index)\n'
            '    return {"metrics": {"signal": point["amplitude"] + index}}',
        )
        self.service.call(
            "write_file", {"path": path, "text": configured, "revision": script["revision"]}
        )
        ticket = self.service.call("hardware_preflight", args)
        result = self.finish(self.submit(recipe, approval=ticket["approval"]))
        self.assertEqual(result["status"], "succeeded")
        self.assertIn(path, result["files"])
        self.assertEqual([point["metrics"]["signal"] for point in result["results"]], [1, 3, 5])

    def test_manually_registered_python_adapter_is_captured_and_pinned_to_approval(self):
        path = "adapters/site awg.py"
        profile = self.service.call("hardware_adapters")
        saved = self.service.call(
            "save_hardware_adapter",
            {
                "name": "private",
                "revision": profile["revision"],
                "adapter": {
                    "command": [sys.executable, f"./{path}"],
                    "targets": ["test"],
                    "max_points": 3,
                    "max_shots": 1,
                },
            },
        )
        self.assertEqual(saved["sources"], {"private": path})
        check_args = {"name": "private"}
        check = self.service.call("check_hardware_adapter", check_args)
        self.assertEqual(check["status"], "missing")
        self.assertIn(path, check["message"])
        recipe = self.recipe(backend="hardware:private")
        preflight_args = {"path": recipe["path"], "revision": recipe["revision"]}
        with self.assertRaisesRegex(
            WorkspaceError, "Project file does not exist: adapters/site awg.py"
        ):
            self.service.call("hardware_preflight", preflight_args)

        script = self.project / path
        script.parent.mkdir()
        script.write_text(WORKER, encoding="utf-8")
        self.assertEqual(self.service.call("check_hardware_adapter", check_args)["status"], "ready")
        ticket = self.service.call("hardware_preflight", preflight_args)
        self.assertEqual(
            ticket["files"][path]["revision"], content_revision(WORKER.encode("utf-8"))
        )
        edited = WORKER.replace("* scale,", "* scale + 1,")
        script.write_text(edited, encoding="utf-8")
        with self.assertRaisesRegex(WorkspaceError, "inputs changed after hardware preflight"):
            self.submit(recipe, approval=ticket["approval"])
        self.assertEqual(self.service.call("list_runs"), [])

        ticket = self.service.call("hardware_preflight", preflight_args)
        with self.service.runs._lock:
            job = self.submit(recipe, approval=ticket["approval"])
            script.write_text(
                "raise AssertionError('workspace edit after submission')\n", encoding="utf-8"
            )
        result = self.finish(job)
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual([point["metrics"]["signal"] for point in result["results"]], [4, 7, 10])

    def test_adapter_inherits_only_named_variables_and_captures_names_without_values(self):
        path = "adapters/environment.py"
        source = """
import json
import os
import sys

request = json.load(sys.stdin)
assert os.environ["PULSE_TEST_ADAPTER_TOKEN"].startswith("fixture-")
assert "PULSE_TEST_UNLISTED" not in os.environ
assert "PULSE_TEST_ADAPTER_TOKEN" not in request["environment"]
print(json.dumps({"version": 1, "ok": True, "results": [
    {"point": point, "metrics": {"signal": point["amplitude"]}} for point in request["points"]
]}))
"""
        self.service.call("create_file", {"path": path, "text": source})
        profile = self.service.call("hardware_adapters")
        adapter = {
            "command": [sys.executable, path],
            "targets": ["test"],
            "max_points": 3,
            "max_shots": 1,
        }
        args = {"name": "fixture", "revision": profile["revision"]}
        with self.assertRaisesRegex(WorkspaceError, "names without values"):
            self.service.call(
                "save_hardware_adapter",
                {
                    **args,
                    "adapter": {
                        **adapter,
                        "host_environment": ["PULSE_TEST_ADAPTER_TOKEN=example"],
                    },
                },
            )
        self.service.call(
            "save_hardware_adapter",
            {
                **args,
                "adapter": {**adapter, "host_environment": ["PULSE_TEST_ADAPTER_TOKEN"]},
            },
        )
        recipe = self.recipe(backend="hardware:fixture")
        preflight = {"path": recipe["path"], "revision": recipe["revision"]}
        with patch.dict(os.environ, {"PULSE_TEST_UNLISTED": "fixture-unlisted"}):
            os.environ.pop("PULSE_TEST_ADAPTER_TOKEN", None)
            self.assertEqual(
                self.service.call("check_hardware_adapter", {"name": "fixture"})["status"],
                "missing",
            )
            with self.assertRaisesRegex(ApiError, "PULSE_TEST_ADAPTER_TOKEN"):
                self.service.call("hardware_preflight", preflight)
            os.environ["PULSE_TEST_ADAPTER_TOKEN"] = "fixture-outside-workspace"
            self.assertEqual(
                self.service.call("check_hardware_adapter", {"name": "fixture"})["status"], "ready"
            )
            ticket = self.service.call("hardware_preflight", preflight)
            self.assertEqual(ticket["execution"]["host_environment"], ["PULSE_TEST_ADAPTER_TOKEN"])
            self.assertNotIn("fixture-outside-workspace", json.dumps(ticket))
            result = self.finish(self.submit(recipe, approval=ticket["approval"]))
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual([point["metrics"]["signal"] for point in result["results"]], [1, 2, 3])
        captured = self.service.call(
            "read_snapshot_file", {"id": result["id"], "path": "pulse-lab.json"}
        )
        self.assertIn("PULSE_TEST_ADAPTER_TOKEN", captured["text"])
        self.assertNotIn("fixture-outside-workspace", captured["text"])

    def test_generated_adapter_reports_completed_points_and_unwinds_on_cancel(self):
        profile = self.service.call("hardware_adapters")
        script = self.service.call("create_hardware_adapter_script", {"name": "fixture"})
        configured = script["text"].replace(
            "raise RuntimeError(\"Connect acquire_point() to your lab's "
            'Python integration first.")',
            """directory = Path(request["artifacts_dir"])
    if index == 1:
        try:
            (directory / "acquiring").touch()
            __import__("time").sleep(60)
        finally:
            (directory / "released").touch()
    return {"metrics": {"signal": point["amplitude"]}}""",
        )
        self.service.call(
            "write_file",
            {"path": script["path"], "text": configured, "revision": script["revision"]},
        )
        self.service.call(
            "save_hardware_adapter",
            {
                "name": "fixture",
                "revision": profile["revision"],
                "adapter": {
                    "command": [sys.executable, script["path"]],
                    "targets": ["test"],
                    "max_points": 3,
                    "max_shots": 1,
                },
            },
        )
        recipe = self.recipe(backend="hardware:fixture")
        approval = self.service.call(
            "hardware_preflight", {"path": recipe["path"], "revision": recipe["revision"]}
        )["approval"]
        run = self.submit(recipe, approval=approval)
        artifacts = self.record_path(run) / "artifacts"
        deadline = time.monotonic() + 10
        while not (artifacts / "acquiring").exists() and time.monotonic() < deadline:
            time.sleep(0.025)
        self.assertTrue((artifacts / "acquiring").exists())
        active = self.service.call("get_run", {"id": run["id"]})
        self.assertEqual(active["completed_points"], 1)
        self.assertEqual([row["metrics"]["signal"] for row in active["results"]], [1])
        self.service.call("cancel_run", {"id": run["id"]})
        cancelled = self.finish(run)
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(cancelled["completed_points"], 1)
        self.assertTrue((artifacts / "released").exists())

    def test_exports_verified_mlir_and_effective_device_settings(self):
        self.service.runs.native_worker = [sys.executable, str(self.project / "worker.py")]
        source = self.project / "pulse.mlir"
        source.write_text("module {}\n", encoding="utf-8")
        device = self.project / "device.json"
        profile = {
            "format": "cudaq-pulse.system/1",
            "clock_ghz": 2,
            "model": {"levels": {"0": 3, "1": 2}},
            "qudits": [
                {"index": 0, "frequency_hz": 5e9, "drive": {"amplitude_scale_rad_per_ns": 0.5}},
                {"index": 1, "frequency_hz": 10e9},
            ],
            "couplings": [{"qudits": [0, 1], "strength_hz": 5e6}],
            "residual_zz": [{"qudits": [0, 1], "rate_hz": -3e6, "levels": [1, 1]}],
        }
        model = {
            "flux_tunings": [
                {
                    "carrier": 0,
                    "points": [
                        {
                            "amplitude": amplitude,
                            "frequency_hz": 5e9 + 8e7 * amplitude,
                            "anharmonicity_hz": -210e6,
                        }
                        for amplitude in (-0.5, 0.5)
                    ],
                }
            ],
            "two_photon_couplings": [
                {"storage": 0, "buffer": 1, "strength_hz": 4e6, "pump_hz_per_amplitude": 6e6}
            ],
        }
        device.write_text(json.dumps(profile), encoding="utf-8")
        recipe = self.service.call(
            "create_recipe",
            {
                "path": "mlir.lab.json",
                "recipe": {
                    "version": 1,
                    "name": "Portable simulation",
                    "target": "test",
                    "backend": "simulator",
                    "routine": {
                        "kind": "mlir",
                        "source": source.name,
                        "entry": "main",
                        "dependencies": ["scale.json"],
                        "options": {
                            "target_profile": device.name,
                            "use_target_profile": True,
                            **model,
                        },
                    },
                    "axes": [
                        {
                            "name": "amplitude",
                            "unit": "MHz",
                            "start": 1,
                            "stop": 3,
                            "count": 3,
                            "type": "integer",
                        }
                    ],
                },
            },
        )
        run = self.finish(self.submit(recipe))
        self.assertEqual(run["status"], "succeeded")
        source.write_text("changed", encoding="utf-8")
        device.unlink()
        params = {"id": run["id"], "input_revision": run["input_revision"]}
        bundle = self.service.call("export_browser_run", params)
        self.assertEqual(bundle["source"], "module {}\n")
        self.assertEqual(json.loads(bundle["target"]), profile)
        self.assertEqual(bundle["recipe"]["axes"][0]["values"], [1, 2, 3])
        self.assertEqual(bundle["recipe"]["axes"][0]["unit"], "")
        options = bundle["recipe"]["routine"]["options"]
        self.assertEqual(options["drive_scale_rad_per_ns"], [0.5, 1.0])
        self.assertEqual(options["exchange_couplings"], [{"carriers": [0, 1], "strength_hz": 5e6}])
        self.assertEqual(
            options["static_zz"], [{"carriers": [0, 1], "rate_hz": -3e6, "levels": [1, 1]}]
        )
        for name, values in model.items():
            self.assertEqual(options[name], values)
        self.assertNotIn("dependencies", bundle["recipe"]["routine"])
        self.assertNotIn("environment", bundle)
        (self.record_path(run) / "input" / source.name).write_text("changed", encoding="utf-8")
        with self.assertRaises(WorkspaceError) as error:
            self.service.call("export_browser_run", params)
        self.assertEqual(error.exception.code, "conflict")

    def test_browser_bundle_rejects_unrepresentable_model_settings(self):
        routine = {"kind": "mlir", "source": "program.mlir", "entry": "main"}
        plan = {
            "recipe": {"name": "Portable model", "target": "test", "routine": routine, "axes": []},
            "execution": {"shots": 0},
        }
        captured = {routine["source"]: b"module { func.func @main() { return } }\n"}
        calibration = {"amplitude": 0, "frequency_hz": 5e9, "anharmonicity_hz": -210e6}
        cases = [
            ("static_zz", [{"carriers": [0], "rate_hz": 0}], "must contain two indices"),
            ("exchange_couplings", [{"carriers": [0, 1], "strength_hz": None}], "must be finite"),
            (
                "flux_tunings",
                [{"carrier": 0, "points": [calibration] * 4097}],
                "at most 4096 entries",
            ),
            ("flux_tunings", [{"carrier": 2**53, "points": [calibration]}], "safe integer range"),
            (
                "two_photon_couplings",
                [{"storage": 0, "buffer": 1, "strength_hz": 4e6, "pump_hz_per_amplitude": True}],
                "must be finite",
            ),
        ]
        for name, values, message in cases:
            with self.subTest(name=name, message=message):
                routine["options"] = {name: values}
                with self.assertRaisesRegex(WorkspaceError, message) as error:
                    export_browser_bundle(plan, captured)
                self.assertEqual(error.exception.code, "unsupported_adapter")

    def test_browser_bundle_preserves_compact_controller_and_artifact_opt_out(self):
        routine = {
            "kind": "mlir",
            "source": "program.mlir",
            "entry": "main",
            "options": {
                "controller": {"version": 2, "sample_rate_ghz": 4},
                "controller_export": False,
                "readout_depletion_ns": [20],
            },
        }
        plan = {
            "recipe": {"name": "Compact capture", "target": "test", "routine": routine, "axes": []},
            "execution": {"shots": 1},
        }
        captured = {routine["source"]: b"module { func.func @main() { return } }\n"}
        replay = export_browser_bundle(plan, captured)["recipe"]["routine"]["options"]
        self.assertEqual(replay["controller"], {"version": 2})
        self.assertEqual(replay["sample_rate_ghz"], 4)
        self.assertEqual(replay["readout_depletion_ns"], [20])
        self.assertFalse(replay["controller_export"])

    def test_browser_motion_capture_uses_the_recorded_compile_point(self):
        worker = self.project / "motion-worker.py"
        worker.write_text(
            """
import json
from pathlib import Path
import sys

request = json.load(sys.stdin)
point = request["point"]["position"]
source = f"module {{ func.func @main() {{ return }} }} // compiled point {point}"
(Path(request["artifacts_dir"]) / "scheduled.mlir").write_text(source, encoding="utf-8")
print(json.dumps({
    "version": 1, "ok": True,
    "schedule": {"clock_ghz": 1, "motion_events": [{"line": 0}] if point else []},
    "artifacts": {"scheduled_mlir": "scheduled.mlir"},
}))
""",
            encoding="utf-8",
        )
        self.service.runs.native_worker = [sys.executable, str(worker)]
        source = self.project / "motion.mlir"
        source.write_text("original working source", encoding="utf-8")
        profile_path = self.project / "target.json"
        profile = {"format": "cudaq-pulse.target/1", "clock_ghz": 1, "carrier_ids": [0]}
        profile_path.write_text(json.dumps(profile), encoding="utf-8")
        recipe = self.service.call(
            "create_recipe",
            {
                "path": "motion.lab.json",
                "recipe": {
                    "version": 1,
                    "name": "Motion",
                    "target": "neutral atoms",
                    "routine": {
                        "kind": "mlir",
                        "source": source.name,
                        "entry": "motion",
                        "options": {
                            "target_profile": profile_path.name,
                            "readout_latency_cycles": 12,
                        },
                    },
                    "axes": [
                        {"name": "position", "type": "integer", "start": 0, "stop": 2, "count": 3}
                    ],
                },
            },
        )
        stationary = self.finish(self.submit(recipe, action="compile"))
        with self.assertRaisesRegex(WorkspaceError, "recorded motion"):
            self.service.call(
                "export_browser_run",
                {"id": stationary["id"], "input_revision": stationary["input_revision"]},
            )
        run = self.finish(self.submit(recipe, action="compile", point_index=2))
        self.assertEqual(run["status"], "succeeded")
        source.unlink()
        profile_path.unlink()
        params = {"id": run["id"], "input_revision": run["input_revision"]}
        bundle = self.service.call("export_browser_run", params)
        self.assertEqual(bundle, self.service.call("export_browser_run", {**params, "index": 2}))
        self.assertEqual(bundle["format"], "cudaq-pulse.lab.experiment/1")
        self.assertEqual(
            bundle["source"], "module { func.func @main() { return } } // compiled point 2"
        )
        self.assertEqual(json.loads(bundle["target"]), profile)
        self.assertEqual(bundle["recipe"]["axes"], [])
        self.assertEqual(bundle["recipe"]["parameters"], {})
        self.assertEqual(bundle["recipe"]["routine"]["entry"], "main")
        self.assertEqual(
            bundle["recipe"]["routine"]["options"],
            {
                "clock_ghz": 1,
                "concrete": True,
                "place_qudits": False,
                "compile_only": True,
                "bindings": {},
                "target_profile": profile_path.name,
                "readout_latency_cycles": 12,
            },
        )
        with self.assertRaisesRegex(WorkspaceError, "recorded input revision changed"):
            self.service.call("export_browser_run", {**params, "input_revision": "stale"})
        with self.assertRaisesRegex(WorkspaceError, "no result at that index"):
            self.service.call("export_browser_run", {**params, "index": 0})
        artifact = self.record_path(run) / "artifacts" / "scheduled.mlir"
        artifact.write_bytes(artifact.read_bytes().replace(b"point 2", b"point 1"))
        with self.assertRaisesRegex(WorkspaceError, "artifact was modified"):
            self.service.call("export_browser_run", params)

    def test_browser_point_export_reuses_concrete_source_and_rejects_other_models(self):
        target = {"format": "cudaq-pulse.target/1", "clock_ghz": 2, "carrier_ids": [0]}
        options = {"target_json": "target.json", "modes": [0], "level_counts": [3], "dt_ns": 0.025}
        plan = {
            "recipe": {
                "name": "Recorded Rust sweep",
                "target": "test",
                "routine": {"kind": "rust", "options": options},
            }
        }
        captured = {"target.json": json.dumps(target).encode("utf-8")}
        point = {
            "index": 1,
            "point": {"amplitude": 0.1},
            "schedule": {"clock_ghz": 2, "events": [{"operation": "drive", "qudit": 0}]},
        }
        source = "module { func.func @main() { return } }\n"
        bundle = export_browser_point(plan, captured, point, source)
        self.assertEqual(bundle["source"], source)
        self.assertEqual(bundle["recipe"]["name"], "Recorded Rust sweep · Point 2")
        self.assertEqual(bundle["recipe"]["axes"], [])
        self.assertEqual(bundle["recipe"]["parameters"], {})
        self.assertTrue(bundle["recipe"]["routine"]["options"]["concrete"])
        self.assertNotIn("target_json", bundle["recipe"]["routine"]["options"])
        options["exchange_couplings"] = [{}]
        for language in ("rust", "python"):
            with self.subTest(language=language):
                plan["recipe"]["routine"]["kind"] = language
                with self.assertRaisesRegex(WorkspaceError, "independent model settings"):
                    export_browser_point(plan, captured, point, source)
        plan["recipe"]["routine"]["kind"] = "rust"
        del options["exchange_couplings"]
        point["schedule"]["events"].append({"operation": "readout", "qudit": 0})
        with self.assertRaisesRegex(WorkspaceError, "recorded ideal measurements"):
            export_browser_point(plan, captured, point, source)

    def test_browser_export_from_captured_python_draft_compile(self):
        worker = self.project / "python-compiler.py"
        worker.write_text(
            """
import json
from pathlib import Path
import sys

request = json.load(sys.stdin)
assert request["action"] == "compile"
source = Path(request["project_root"], request["routine"]["source"]).read_text()
mlir = (f"module {{ func.func @main() {{ return }} }} // "
        f"{source.strip()} {request['point']['amplitude']}")
Path(request["artifacts_dir"], "scheduled.mlir").write_text(mlir)
print(json.dumps({"version": 1, "ok": True, "schedule": {"clock_ghz": 1, "events": [
    {"operation": "drive", "qudit": 0, "start_cycles": 0, "duration_cycles": 3}]},
    "artifacts": {"scheduled_mlir": "scheduled.mlir"}}))
""",
            encoding="utf-8",
        )
        source = self.service.call("create_file", {"path": "routine.py", "text": "saved"})
        profile = {
            "format": "cudaq-pulse.system/1",
            "clock_ghz": 1,
            "model": {"kind": "transmon"},
            "qudits": [
                {"index": 0, "frequency_hz": 5e9, "drive": {"amplitude_scale_rad_per_ns": 1}}
            ],
        }
        self.service.call("create_file", {"path": "device.json", "text": json.dumps(profile)})
        recipe = self.service.call(
            "create_recipe",
            {
                "path": "python.lab.json",
                "recipe": {
                    "version": 1,
                    "name": "Python draft",
                    "target": "test",
                    "routine": {
                        "kind": "python",
                        "source": source["path"],
                        "entry": "routine",
                        "options": {
                            "system_file": "device.json",
                            "simulation": {"levels": 2, "dt_ns": 0.025},
                        },
                    },
                    "axes": [
                        {"name": "amplitude", "start": 1, "stop": 2, "count": 2, "type": "integer"}
                    ],
                },
            },
        )
        with patch.object(
            self.service.runs, "_command", return_value=[sys.executable, str(worker)]
        ):
            run = self.finish(
                self.service.call(
                    "compile_source",
                    {
                        "path": recipe["path"],
                        "revision": recipe["revision"],
                        "source": source["path"],
                        "source_revision": source["revision"],
                        "text": "draft",
                        "point_index": 1,
                    },
                )
            )
        self.assertEqual(run["status"], "succeeded", run.get("error"))
        self.assertEqual(self.service.call("read_file", {"path": source["path"]})["text"], "saved")
        params = {"id": run["id"], "input_revision": run["input_revision"]}
        bundle = self.service.call("export_browser_run", params)
        self.assertEqual(bundle["source"], "module { func.func @main() { return } } // draft 2")
        self.assertEqual(bundle["recipe"]["axes"], [])
        self.assertTrue(bundle["recipe"]["routine"]["options"]["concrete"])
        with self.assertRaisesRegex(WorkspaceError, "recorded input revision changed"):
            self.service.call("export_browser_run", {**params, "input_revision": "stale"})

    def test_browser_sdk_point_export_preserves_carrier_population_and_concrete_bindings(self):
        target = {"format": "cudaq-pulse.target/1", "clock_ghz": 2, "carrier_ids": [0, 2]}
        options = {
            "target_json": "target.json",
            "modes": [2, 0],
            "population_qudit": 0,
            "population_level": 2,
            "level_counts": [3, 0, 2],
            "bindings": {"fixed_amplitude": 0.1},
            "dt_ns": 0.025,
        }
        plan = {
            "recipe": {
                "name": "Recorded Rust sweep",
                "target": "test",
                "routine": {"kind": "rust", "options": options},
            }
        }
        captured = {"target.json": json.dumps(target).encode("utf-8")}
        source = "module { func.func @main() { return } }\n"
        point = {
            "index": 0,
            "schedule": {
                "clock_ghz": 2,
                "events": [
                    {"operation": "drive", "qudit": 0},
                    {"operation": "wait", "qudit": 2},
                ],
            },
        }
        bundle = export_browser_point(plan, captured, point, source)
        settings = bundle["recipe"]["routine"]["options"]
        self.assertEqual(settings["modes"], [2, 0])
        self.assertEqual(settings["population_qudit"], 0)
        self.assertEqual(settings["population_level"], 2)
        self.assertEqual(settings["bindings"], {})
        self.assertFalse(settings["place_qudits"])
        point["schedule"]["events"].append({"operation": "readout", "qudit": 2})
        point["measurements"] = [{"qudit": 2}]
        measured = export_browser_point(plan, captured, point, source)
        self.assertEqual(measured["recipe"]["routine"]["options"]["population_qudit"], 0)
        options["level_counts"] = [41, 0, 2]
        with self.assertRaisesRegex(WorkspaceError, "at most 81 total states"):
            export_browser_point(plan, captured, point, source)

    def test_browser_sdk_point_export_accepts_ideal_readout_and_seeded_rust_records(self):
        target = {"format": "cudaq-pulse.target/1", "clock_ghz": 2, "carrier_ids": [0]}
        options = {"target_json": "target.json", "modes": [0], "level_counts": [3], "dt_ns": 0.025}
        plan = {
            "recipe": {
                "name": "Recorded Rust readout",
                "target": "test",
                "routine": {"kind": "rust", "options": options},
            },
            "execution": {"shots": 1},
        }
        captured = {"target.json": json.dumps(target).encode("utf-8")}
        source = "module { func.func @main() { return } }\n"
        point = {
            "index": 0,
            "schedule": {
                "clock_ghz": 2,
                "events": [
                    {"operation": "probe", "qudit": 0},
                    {"operation": "acquire", "qudit": 0},
                ],
            },
            "measurements": [{"qudit": 0}],
        }
        bundle = export_browser_point(plan, captured, point, source)
        self.assertEqual(bundle["recipe"]["shots"], 1)
        self.assertNotIn("population_qudit", bundle["recipe"]["routine"]["options"])
        plan["execution"]["shots"] = 64
        point["record_count"] = 64
        with self.assertRaisesRegex(WorkspaceError, "recorded seed"):
            export_browser_point(plan, captured, point, source)
        options["simulation"] = {"seed": 71, "dt_ns": 0.05, "record_density_matrix": True}
        del options["dt_ns"]
        bundle = export_browser_point(plan, captured, point, source)
        settings = bundle["recipe"]["routine"]["options"]
        self.assertEqual(bundle["recipe"]["shots"], 64)
        self.assertEqual(settings["seed"], 71)
        self.assertEqual(settings["dt_ns"], 0.05)
        self.assertEqual(settings["simulation"], {"record_density_matrix": True})
        options.update(seed=72, dt_ns=0.025)
        legacy = export_browser_point(plan, captured, point, source)["recipe"]["routine"]["options"]
        self.assertEqual(legacy["seed"], 72)
        self.assertEqual(legacy["dt_ns"], 0.025)
        options["simulation"]["branches"] = "sampled"
        sampled = export_browser_point(plan, captured, point, source)
        self.assertEqual(
            sampled["recipe"]["routine"]["options"]["simulation"],
            {"record_density_matrix": True, "branches": "sampled"},
        )
        plan["execution"]["shots"] = 1
        point["record_count"] = 1
        self.assertEqual(export_browser_point(plan, captured, point, source)["recipe"]["shots"], 1)
        del options["seed"]
        del options["simulation"]["seed"]
        with self.assertRaisesRegex(WorkspaceError, "recorded seed"):
            export_browser_point(plan, captured, point, source)

    def test_browser_python_point_export_uses_the_recorded_default_population_carrier(self):
        options = {
            "system_file": "system.json",
            "simulation": {"levels": 3, "dt_ns": 0.025, "record_density_matrix": True},
        }
        plan = {
            "recipe": {
                "name": "Recorded Python sweep",
                "target": "test",
                "routine": {"kind": "python", "options": options},
            }
        }
        system = {
            "format": "cudaq-pulse.system/1",
            "clock_ghz": 2,
            "model": {"kind": "transmon"},
            "qudits": [
                {
                    "index": carrier,
                    "frequency_hz": 5e9,
                    "drive": {"amplitude_scale_rad_per_ns": 1.0},
                }
                for carrier in (0, 2)
            ],
        }
        captured = {"system.json": json.dumps(system).encode()}
        source = "module { func.func @main() { return } }\n"
        point = {
            "index": 0,
            "simulation_modes": [2, 0],
            "population_qudit": 2,
            "schedule": {
                "clock_ghz": 2,
                "events": [
                    {"operation": "drive", "qudit": 0},
                    {"operation": "drive", "qudit": 2},
                ],
            },
        }
        settings = export_browser_point(plan, captured, point, source)["recipe"]["routine"][
            "options"
        ]
        self.assertEqual(settings["modes"], [2, 0])
        self.assertEqual(settings["population_qudit"], 2)
        self.assertEqual(settings["level_counts"], [3, 0, 3])
        self.assertEqual(settings["simulation"], {"record_density_matrix": True})
        options["simulation"]["branches"] = "sampled"
        with self.assertRaisesRegex(WorkspaceError, "requires all readout branches"):
            export_browser_point(plan, captured, point, source)
        del options["simulation"]["branches"]
        del point["population_qudit"]
        with self.assertRaisesRegex(WorkspaceError, "Python metric qudit"):
            export_browser_point(plan, captured, point, source)

    def test_browser_iq_point_export_uses_captured_model_seed_and_source(self):
        options = {
            "system_file": "system.json",
            "simulation": {"iq": True, "seed": 11},
            "modes": [0],
            "level_counts": [2],
            "dt_ns": 0.025,
        }
        plan = {
            "recipe": {
                "name": "Recorded Rust I/Q",
                "target": "test",
                "routine": {"kind": "rust", "options": options},
            },
            "execution": {"shots": 2},
        }
        captured = {"system.json": b'{"format": "cudaq-pulse.system/1", "clock_ghz": 2}'}
        source = "module { func.func @main() { return } }\n"
        measurements = [{"readout": 0, "qudit": 0, "iteration": [], "start_ns": 0, "end_ns": 1}]
        point = {
            "index": 0,
            "schedule": {"clock_ghz": 2, "events": [{"operation": "readout", "qudit": 0}]},
            "measurements": measurements,
            "record_count": 2,
        }
        model = {
            "format": "pulse-lab.iq-replay/1",
            "clock_ghz": 2,
            "seed": 11,
            "measurements": measurements,
            "windows": [
                {
                    "frequency_hz": 6e9,
                    "initial_frequency_hz": 6e9,
                    "envelope": [[0.05, 0], [0.05, 0]],
                    "offset_cycles": 0,
                    "window_cycles": 2,
                    "weights": [],
                    "acquisition": False,
                    "levels": 2,
                    "calibration": {
                        "frequency_hz": 6e9,
                        "dispersive_shift_hz": -2e6,
                        "linewidth_hz": 6.3e6,
                        "photons_at_unit_amplitude": 1600,
                        "efficiency": 0.5,
                        "phase_rad": 0,
                        "delay_ns": 0,
                        "loss_db": 0,
                        "integration_cycles": None,
                    },
                }
            ],
        }
        with self.assertRaisesRegex(WorkspaceError, "captured Rust calibration"):
            export_browser_point(plan, captured, point, source)
        bundle = export_browser_point(plan, captured, point, source, iq_inputs=model)
        replay = bundle["recipe"]["routine"]["options"]
        self.assertEqual(replay["seed"], 11)
        self.assertNotIn("simulation", replay)
        self.assertEqual(
            replay["iq_replay"], {**model, "source_revision": content_revision(source.encode())}
        )
        self.assertEqual(bundle["recipe"]["shots"], 2)
        with self.assertRaisesRegex(WorkspaceError, "does not match"):
            export_browser_point(plan, captured, point, source, iq_inputs={**model, "clock_ghz": 1})

    def test_reproduces_ordered_points_and_dependencies_after_working_files_change(self):
        original = self.finish(self.submit(self.recipe()))
        self.assertEqual(original["status"], "succeeded")
        path = self.record_path(original)
        old_record = (path / "run.json").read_bytes()
        (path / "input" / "unrecorded.txt").write_text("never captured", encoding="utf-8")
        (self.project / "worker.py").unlink()
        (self.project / "scale.json").write_text("7", encoding="utf-8")
        (self.project / "simulation.lab.json").unlink()
        self.write_config("fails")

        with self.assertRaisesRegex(WorkspaceError, "revision changed"):
            self.service.call("reproduce_run", {"id": original["id"], "input_revision": "stale"})

        service = self.service

        class InProcessClient:
            def call(self, method, params):
                return service.call(method, params)

        reply = dispatch(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "pulse_lab_reproduce_run",
                    "arguments": {
                        "id": original["id"],
                        "input_revision": original["input_revision"],
                    },
                },
            },
            InProcessClient(),
        )
        queued = json.loads(reply["result"]["content"][0]["text"])
        self.assertEqual(queued["status"], "queued")
        replay = self.finish(queued)
        self.assertEqual(replay["status"], "succeeded")
        self.assertEqual(replay["reproduced_from"], original["id"])
        self.assertNotEqual(replay["id"], original["id"])
        for key in (
            "recipe",
            "input_revision",
            "input_plan_revision",
            "captured_at",
            "git_revision",
            "files",
        ):
            self.assertEqual(replay[key], original[key])
        self.assertEqual(replay["results"], original["results"])
        self.assertEqual(
            [row["metrics"] for row in replay["results"]],
            [{"signal": value, "extra_file": 0} for value in (3, 6, 9)],
        )
        self.assertEqual((path / "run.json").read_bytes(), old_record)
        self.assertFalse((self.record_path(replay) / "input" / "unrecorded.txt").exists())
        self.assertEqual((self.project / "scale.json").read_text(), "7")
        next_replay = self.finish(self.reproduce(replay))
        self.assertEqual(next_replay["reproduced_from"], replay["id"])
        self.assertEqual(next_replay["input_revision"], original["input_revision"])

    def test_rejects_modified_bytes_and_modified_manifest_without_creating_a_run(self):
        first = self.finish(self.submit(self.recipe()))
        path = self.record_path(first)
        (path / "input" / "scale.json").write_text("4", encoding="utf-8")
        with self.assertRaisesRegex(WorkspaceError, "scale.json.*revision"):
            self.reproduce(first)
        run_record = path / "run.json"
        data = json.loads(run_record.read_text(encoding="utf-8"))
        data["files"].pop("scale.json")
        run_record.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(WorkspaceError, "manifest.*revision"):
            self.reproduce(first)
        self.assertEqual(len(self.service.call("list_runs")), 1)

    def test_rejects_changed_normalized_plan_and_accepts_original_legacy_records(self):
        original = self.finish(self.submit(self.recipe()))
        run_record = self.record_path(original) / "run.json"
        data = json.loads(run_record.read_text(encoding="utf-8"))
        data["recipe"]["axes"][0]["count"] = 2
        run_record.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(WorkspaceError, "execution plan.*revision"):
            self.reproduce(original)
        data["recipe"]["axes"][0]["count"] = 3
        data.pop("input_plan_revision")
        run_record.write_text(json.dumps(data), encoding="utf-8")
        replay = self.finish(self.reproduce(original))
        self.assertEqual(replay["results"], original["results"])
        self.assertTrue(replay["input_plan_revision"])

    def test_simulation_failure_can_be_reproduced_but_compile_and_hardware_cannot(self):
        recipe = self.recipe()
        self.write_config("fails")
        with self.service.runs._lock:
            queued = self.submit(recipe)
            with self.assertRaisesRegex(WorkspaceError, "original simulation to finish"):
                self.reproduce(queued)
        failure = self.finish(queued)
        self.assertEqual(failure["status"], "failed")
        self.write_config("current", hardware=True)
        repeat_failure = self.finish(self.reproduce(failure))
        self.assertEqual(repeat_failure["status"], "failed")
        self.assertEqual(repeat_failure["error"], failure["error"])

        compiled = self.finish(self.submit(recipe, action="compile"))
        self.assertEqual(compiled["status"], "succeeded")
        with self.assertRaisesRegex(WorkspaceError, "Only a recorded simulation"):
            self.reproduce(compiled)

        hardware = self.recipe("instrument", backend="hardware:fixture")
        ticket = self.service.call(
            "hardware_preflight", {"path": hardware["path"], "revision": hardware["revision"]}
        )
        preview = ticket["request_preview"]
        self.assertEqual(preview["format"], "cudaq-pulse.lab.adapter-request-preview/1")
        self.assertEqual(preview["input_revision"], ticket["input_revision"])
        self.assertEqual(preview["point_count"], ticket["execution"]["point_count"])
        self.assertEqual(preview["request"]["backend"], "hardware:fixture")
        self.assertNotIn("environment", preview["request"])
        self.assertNotIn("approval", preview)
        acquired = self.finish(self.submit(hardware, approval=ticket["approval"]))
        self.assertEqual(acquired["status"], "succeeded")
        with self.assertRaisesRegex(WorkspaceError, "new current-hardware preflight"):
            self.reproduce(acquired)
