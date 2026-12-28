# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check bundled workspaces open independently and preserve their local files."""

import json
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import call, patch

from pulselab import electronics_worker
from pulselab.service import ApiError
from pulselab.starters import (
    CONTROL_LAYOUT_MARKER,
    DEVICE_MODELS_MARKER,
    DEVICE_PROFILES_MARKER,
    MARKER,
    PYTHON_EXAMPLES_MARKER,
    SOURCE_EXAMPLES_MARKER,
    STARTER_CONTROL_LAYOUT,
    STARTER_ROOT,
    TRANSPORT_MARKER,
    read_toolchain,
)
from pulselab.workspace import WorkspaceError
from pulselab.workspace_registry import WorkspaceRegistry

LEGACY_LATTICE_VISUAL = (
    """{
  "version": 1,
  "name": "Drive amplitude sweep",
  "target": "transmon_lattice:1",
  "backend": "simulator",
  "routine": {
    "kind": "visual",
    "source": "programs/drive.pulse.json",
    "options": { "language": "python" }
  },
  "axes": [
"""
    '    { "name": "amplitude", "label": "Drive amplitude (rad/ns)", '
    '"start": 0, "stop": 0.32, "count": 7 }\n'
    """  ]
}
"""
)

PREVIOUS_SURFACE_RABI = (
    """{
  "version": 1,
  "name": "Surface-17 drive amplitude sweep",
  "target": "transmon_surface17",
  "backend": "simulator",
  "routine": {
    "kind": "visual",
    "source": "programs/drive.pulse.json",
    "options": { "language": "python" }
  },
  "axes": [
"""
    '    { "name": "amplitude", "label": "Drive amplitude (rad/ns)", '
    '"start": 0, "stop": 0.32, "count": 7 }\n'
    """  ]
}
"""
)


class StarterTests(unittest.TestCase):
    def test_rack_preview_uses_the_full_device_while_attachment_uses_the_recipe_target(self):
        with TemporaryDirectory() as temp:
            registry = WorkspaceRegistry(Path(temp))
            try:
                opened = registry.call("open_starter", {"id": "transmons"}, None)
                project = registry.service(opened["id"])
                path = project.call("workspace")["default_recipe"]
                recipe = project.call("read_recipe", {"path": path})
                document = json.loads(
                    (Path(opened["root"]) / STARTER_CONTROL_LAYOUT).read_text(encoding="utf-8")
                )
                completed = SimpleNamespace(stdout=b'{"result": {}}')
                with patch("pulselab.service.subprocess.run", return_value=completed) as worker:
                    project.call(
                        "preview_control_composition", {"document": document, "recipe_path": path}
                    )
                    preview = json.loads(worker.call_args.kwargs["input"])
                    self.assertEqual(
                        preview["preview_system_file"], "devices/surface17-system.json"
                    )
                    self.assertEqual(
                        preview["options"]["system_file"], "devices/surface17-d1-system.json"
                    )
                    self.assertEqual(project.call("read_recipe", {"path": path}), recipe)
                    project.call(
                        "attach_control_composition",
                        {
                            "path": path,
                            "revision": recipe["revision"],
                            "composition": STARTER_CONTROL_LAYOUT,
                        },
                    )
                    attach = json.loads(worker.call_args.kwargs["input"])
                    self.assertEqual(
                        attach["options"]["system_file"], "devices/surface17-d1-system.json"
                    )
                    self.assertNotIn("preview_system_file", attach)
            finally:
                registry.close()

    def test_rack_preview_falls_back_only_if_the_physical_profile_cannot_load(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            pulse = SimpleNamespace()
            device = SimpleNamespace(name="projected", clock_ghz=2, layout=(0,))
            options = {"system_file": "devices/projected.json"}
            inventory = "devices/physical.json"
            request = {
                "root": str(root),
                "document": {},
                "target": "transmons",
                "options": options,
                "preview_system_file": inventory,
            }
            inventory_call = call(root, pulse, {**options, "system_file": inventory}, "transmons")
            execution_call = call(root, pulse, options, "transmons")

            with (
                patch.dict(sys.modules, {"cudaq_pulse": pulse}),
                patch.object(sys, "path", sys.path.copy()),
                patch.object(electronics_worker, "build_system"),
                patch.object(electronics_worker, "describe_system", return_value={}),
                patch.object(electronics_worker, "preview_mlir", return_value="module {}"),
                patch.object(electronics_worker, "resolve_quantum_system") as resolve,
                patch.object(electronics_worker, "apply_control_composition") as apply,
            ):
                resolve.side_effect = [ValueError("Invalid physical profile"), device]
                apply.return_value = device
                self.assertEqual(electronics_worker.describe(request)["device"]["carriers"], [0])
                self.assertEqual(resolve.call_args_list, [inventory_call, execution_call])

                resolve.reset_mock(side_effect=True)
                resolve.return_value = device
                apply.side_effect = ValueError("Rack references an absent carrier")
                with self.assertRaisesRegex(ValueError, "Rack references an absent carrier"):
                    electronics_worker.describe(request)
                self.assertEqual(resolve.call_args_list, [inventory_call])

    def test_control_layout_upgrade_preserves_existing_wiring_and_recipes(self):
        with TemporaryDirectory() as temp:
            registry = WorkspaceRegistry(Path(temp))
            try:
                for family, edited in (("transmons", False), ("neutral-atoms", True)):
                    with self.subTest(family=family):
                        opened = registry.call("open_starter", {"id": family}, None)
                        root = Path(opened["root"])
                        project = registry.service(opened["id"])
                        path = root / STARTER_CONTROL_LAYOUT
                        bundled = (STARTER_ROOT / family / STARTER_CONTROL_LAYOUT).read_text(
                            encoding="utf-8"
                        )
                        default_path = project.call("workspace")["default_recipe"]
                        default_revision = project.call("read_recipe", {"path": default_path})[
                            "revision"
                        ]
                        self.assertEqual(path.read_text(encoding="utf-8"), bundled)
                        (root / CONTROL_LAYOUT_MARKER).unlink()
                        if edited:
                            path.write_text(bundled.rstrip() + "\n\n", encoding="utf-8")
                        else:
                            path.unlink()

                        registry.call("open_starter", {"id": family}, None)
                        self.assertEqual(
                            path.read_text(encoding="utf-8"),
                            bundled.rstrip() + "\n\n" if edited else bundled,
                        )
                        self.assertEqual(
                            project.call("read_recipe", {"path": default_path})["revision"],
                            default_revision,
                        )
                        self.assertTrue((root / CONTROL_LAYOUT_MARKER).is_file())
                        path.unlink()
                        registry.call("open_starter", {"id": family}, None)
                        self.assertFalse(path.exists())
            finally:
                registry.close()

    def test_python_examples_upgrade_once_without_replacing_local_edits(self):
        with TemporaryDirectory() as temp:
            registry = WorkspaceRegistry(Path(temp))
            try:
                opened = registry.call("open_starter", {"id": "cat-qubits"}, None)
                root = Path(opened["root"])
                new_source = root / "examples" / "phase-space-loop.py"
                new_recipe = root / "experiments" / "phase-space-loop-python.lab.json"
                local_source = root / "examples" / "storage-spectroscopy.py"
                local_source.write_text("# Edited in this workspace\n", encoding="utf-8")
                (root / PYTHON_EXAMPLES_MARKER).unlink()
                new_source.unlink()
                new_recipe.unlink()

                registry.call("open_starter", {"id": "cat-qubits"}, None)
                self.assertTrue(new_source.is_file())
                self.assertTrue(new_recipe.is_file())
                self.assertEqual(
                    local_source.read_text(encoding="utf-8"), "# Edited in this workspace\n"
                )
                new_source.unlink()
                registry.call("open_starter", {"id": "cat-qubits"}, None)
                self.assertFalse(new_source.exists())
            finally:
                registry.close()

    def test_transport_starter_is_compile_only_and_upgrades_existing_workspaces(self):
        with TemporaryDirectory() as temp:
            registry = WorkspaceRegistry(Path(temp))
            try:
                opened = registry.call("open_starter", {"id": "neutral-atoms"}, None)
                identifier = opened["id"]
                root = Path(opened["root"])
                recipe = "experiments/rydberg-array-transport.lab.json"
                graph = "routines/rydberg-array-transport.pulse.json"
                target = "devices/rydberg-array16-transport-target.json"
                (root / TRANSPORT_MARKER).unlink()
                for path in (recipe, graph, target):
                    (root / path).unlink()

                self.assertEqual(
                    registry.call("open_starter", {"id": "neutral-atoms"}, None)["id"], identifier
                )
                self.assertTrue(
                    all(
                        (root / path).is_file()
                        for path in (recipe, graph, target, TRANSPORT_MARKER)
                    )
                )
                self.assertEqual(
                    registry.call("validate", {"path": recipe}, identifier)["point_count"], 1
                )
                with self.assertRaisesRegex(WorkspaceError, "compile-only") as rejected:
                    registry.call("submit", {"path": recipe, "action": "run"}, identifier)
                self.assertEqual(rejected.exception.code, "unsupported_action")
                self.assertFalse(registry.call("list_runs", {}, identifier))

                (root / recipe).unlink()
                registry.call("open_starter", {"id": "neutral-atoms"}, None)
                self.assertFalse((root / recipe).exists())
            finally:
                registry.close()

    def test_catalog_creates_projects_only_on_open_and_reopens_edits(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            registry = WorkspaceRegistry(
                directory, starter_environment={"python": "my-pulse-python"}
            )
            try:
                choices = registry.call("list_starters", {}, None)
                self.assertEqual(
                    [item["id"] for item in choices], ["transmons", "neutral-atoms", "cat-qubits"]
                )
                self.assertTrue(all(not item["opened"] for item in choices))
                self.assertTrue(all(item["simulated"] for item in choices))
                self.assertFalse((directory / "starters").exists())
                python_counts = {"transmons": 3, "neutral-atoms": 4, "cat-qubits": 5}
                opened = {}
                for card in choices:
                    result = registry.call("open_starter", {"id": card["id"]}, None)
                    project = registry.service(result["id"])
                    workspace = project.call("workspace")
                    recipe = project.call("read_recipe", {"path": workspace["default_recipe"]})
                    self.assertEqual(result["starter"], card["id"])
                    self.assertEqual(recipe["recipe"]["name"], card["experiment"])
                    self.assertEqual(recipe["recipe"]["routine"]["kind"], "python")
                    options = recipe["recipe"]["routine"]["options"]
                    self.assertNotIn("control_composition", options)
                    system = json.loads(project.workspace.read_file(options["system_file"])["text"])
                    target = json.loads(
                        project.workspace.read_file(options["target_profile"])["text"]
                    )
                    physical = json.loads(
                        project.workspace.read_file(options["device_profile"])["text"]
                    )
                    counts = {"transmons": 17, "neutral-atoms": 16, "cat-qubits": 14}
                    self.assertEqual(len(physical["qudits"]), counts[card["id"]])
                    wiring = json.loads(project.workspace.read_file(STARTER_CONTROL_LAYOUT)["text"])
                    carriers = {item["index"]: item["label"] for item in physical["qudits"]}
                    self.assertGreater(len({line["carrier"] for line in wiring["lines"]}), 2)
                    self.assertEqual(
                        {line["kind"] for line in wiring["lines"]}, {"drive", "probe", "return"}
                    )
                    for line in wiring["lines"]:
                        self.assertTrue(line["id"].startswith(carriers[line["carrier"]] + "-"))
                    self.assertEqual(options["qudits"], [0])
                    self.assertEqual(physical["name"], recipe["recipe"]["target"])
                    self.assertEqual(system["layout"], target["layout"])
                    self.assertEqual(system["clock_ghz"], target["clock_ghz"])
                    self.assertTrue(system["qudits"])
                    self.assertTrue(target["line_tones"])
                    self.assertEqual(
                        project.call("validate", {"recipe": recipe["recipe"]})["execution"]["mode"],
                        "simulator",
                    )
                    recipes = project.call("list_recipes")
                    source_recipes = [item for item in recipes if item["kind"] == "python"]
                    self.assertEqual(len(source_recipes), python_counts[card["id"]])
                    for item in source_recipes:
                        self.assertTrue(project.workspace.read_file(item["source"])["text"])
                        self.assertEqual(
                            project.call("validate", {"path": item["path"]})["execution"]["mode"],
                            "simulator",
                        )
                    self.assertTrue(any(item["kind"] == "visual" for item in recipes))
                    self.assertEqual(workspace["environment"]["python"], "my-pulse-python")
                    self.assertFalse(project.call("list_runs"))
                    opened[card["id"]] = result
                self.assertEqual(len({item["root"] for item in opened.values()}), 3)
                saved = opened["transmons"]
                registry.service(saved["id"]).call(
                    "create_file", {"path": "notes.txt", "text": "working notes"}
                )
                self.assertEqual(registry.call("open_starter", {"id": "transmons"}, None), saved)
                self.assertEqual(
                    registry.service(saved["id"]).call("read_file", {"path": "notes.txt"})["text"],
                    "working notes",
                )
                recent = registry.call("list_workspaces", {}, None)
                self.assertIsNone(recent["default"])
                self.assertCountEqual(recent["workspaces"], opened.values())
            finally:
                registry.close()
            reopened = WorkspaceRegistry(directory)
            try:
                self.assertEqual(reopened.call("open_starter", {"id": "transmons"}, None), saved)
                self.assertEqual(
                    reopened.service(saved["id"]).call("read_file", {"path": "notes.txt"})["text"],
                    "working notes",
                )
            finally:
                reopened.close()

    def test_starter_conflict_does_not_change_existing_folder(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            existing = directory / "starters" / "neutral-atoms"
            existing.mkdir(parents=True)
            sentinel = existing / "my-notes.txt"
            sentinel.write_text("keep this", encoding="utf-8")
            registry = WorkspaceRegistry(directory)
            try:
                with self.assertRaisesRegex(ApiError, "bundled starter"):
                    registry.call("open_starter", {"id": "../neutral-atoms"}, None)
                with self.assertRaisesRegex(ApiError, "different project"):
                    registry.call("open_starter", {"id": "neutral-atoms"}, None)
                self.assertEqual(list(existing.iterdir()), [sentinel])
                self.assertEqual(sentinel.read_text(), "keep this")
            finally:
                registry.close()

    def test_old_starter_bookmark_adds_sources_once_without_replacing_user_files(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp).resolve()
            root = directory / "starters" / "transmons"
            root.mkdir(parents=True)
            for relative in ("programs/drive.pulse.json", "experiments/lattice-rabi.lab.json"):
                destination = root / relative
                destination.parent.mkdir(exist_ok=True)
                shutil.copyfile(STARTER_ROOT / "transmons" / relative, destination)
            (root / "experiments/lattice-rabi.lab.json").write_text(
                LEGACY_LATTICE_VISUAL, encoding="utf-8"
            )
            edited_path = root / "experiments/lattice-ramsey-python.lab.json"
            edited = json.loads(
                (
                    STARTER_ROOT / "transmons" / "experiments/lattice-ramsey-python.lab.json"
                ).read_text(encoding="utf-8")
            )
            edited["name"] = "My edited Ramsey protocol"
            edited["routine"]["options"].pop("system_file")
            edited["routine"]["options"].pop("target_profile")
            edited_bytes = json.dumps(edited).encode("utf-8")
            edited_path.write_bytes(edited_bytes)
            saved_profile = (
                '{"version":1,"name":"My lattice",'
                '"default_recipe":"experiments/lattice-rabi.lab.json"}\n'
            )
            (root / "pulse-lab.json").write_text(saved_profile, encoding="utf-8")
            (root / MARKER).write_text("transmons\n", encoding="utf-8")
            (root / "routines").mkdir()
            user_source = root / "routines/transmon-drive.py"
            user_source.write_text("# User's transmon drive\n", encoding="utf-8")
            identifier = "a" * 32
            (directory / "workspaces.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "workspaces": [
                            {"id": identifier, "name": "My lattice", "root": str(root)},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            registry = WorkspaceRegistry(directory)
            try:
                workspace = registry.service(identifier)
                self.assertTrue((root / SOURCE_EXAMPLES_MARKER).is_file())
                self.assertTrue((root / DEVICE_PROFILES_MARKER).is_file())
                self.assertEqual(
                    (root / "pulse-lab.json").read_text(encoding="utf-8"), saved_profile
                )
                self.assertEqual(
                    user_source.read_text(encoding="utf-8"), "# User's transmon drive\n"
                )
                recipe = workspace.call(
                    "read_recipe", {"path": "experiments/lattice-rabi.lab.json"}
                )["recipe"]
                self.assertEqual(recipe["routine"]["kind"], "visual")
                self.assertEqual(
                    recipe["routine"]["options"]["system_file"], "devices/surface17-d1-system.json"
                )
                self.assertEqual(
                    recipe["routine"]["options"]["target_profile"],
                    "devices/surface17-d1-target.json",
                )
                self.assertEqual(
                    recipe["routine"]["options"]["device_profile"], "devices/surface17-system.json"
                )
                self.assertEqual(
                    workspace.call("validate", {"recipe": recipe})["execution"]["mode"], "simulator"
                )
                self.assertEqual(edited_path.read_bytes(), edited_bytes)
                self.assertFalse((root / "experiments/lattice-rabi-python.lab.json").exists())
                deleted = root / "experiments/transmon-hahn-echo-python.lab.json"
                self.assertTrue(deleted.is_file())
                deleted.unlink()
                self.assertEqual(
                    registry.call("open_starter", {"id": "transmons"}, None)["id"], identifier
                )
                self.assertFalse(deleted.exists())
            finally:
                registry.close()

    def test_untouched_existing_recipe_gets_the_full_device_without_overwriting_edits(self):
        with TemporaryDirectory() as temp:
            registry = WorkspaceRegistry(Path(temp))
            try:
                opened = registry.call("open_starter", {"id": "transmons"}, None)
                root = Path(opened["root"])
                (root / DEVICE_MODELS_MARKER).unlink()
                recipe_path = root / "experiments/surface17-rabi.lab.json"
                recipe_path.write_text(PREVIOUS_SURFACE_RABI, encoding="utf-8")
                edited = root / "experiments/lattice-rabi-python.lab.json"
                custom = edited.read_text(encoding="utf-8").replace(
                    "Surface-17 D1 Rabi · Python", "My Rabi"
                )
                edited.write_text(custom, encoding="utf-8")
                (root / "devices/surface17-system.json").unlink()
                registry.call("open_starter", {"id": "transmons"}, None)
                updated = json.loads(recipe_path.read_text(encoding="utf-8"))
                self.assertEqual(
                    updated["routine"]["options"]["device_profile"], "devices/surface17-system.json"
                )
                self.assertTrue((root / "devices/surface17-system.json").is_file())
                self.assertEqual(edited.read_text(encoding="utf-8"), custom)
            finally:
                registry.close()

    def test_starter_environment_is_resolved_from_the_profile_directory(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "toolchain.json"
            qec = path.parent / ".qec/bin/python"
            qec.parent.mkdir(parents=True)
            base_python = path.parent / "system-python"
            base_python.touch()
            qec.symlink_to(base_python)
            python = path.parent / ".venv/bin/python"
            python.parent.mkdir(parents=True)
            python.symlink_to(base_python)
            profile = {
                "name": "My device",
                "default_recipe": "private.lab.json",
                "environment": {
                    "python": ".venv/bin/python",
                    "qec_python": ".qec/bin/python",
                    "capi_library": "lib/pulse.dylib",
                },
            }
            path.write_text(json.dumps(profile), encoding="utf-8")
            self.assertEqual(
                read_toolchain(path),
                {
                    "python": str(path.parent.resolve() / ".venv/bin/python"),
                    "qec_python": str(path.parent.resolve() / ".qec/bin/python"),
                    "capi_library": str(path.parent.resolve() / "lib/pulse.dylib"),
                },
            )
