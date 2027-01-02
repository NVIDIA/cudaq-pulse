# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pulselab.visual_catalog import catalog
from pulselab.visual_program import generate_visual
from pulselab.visual_workspace import VisualWorkspace
from pulselab.workspace import Workspace, WorkspaceError, content_revision, format_json


class VisualExecutionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "pulse-lab.json").write_text(
            '{"version":1,"name":"Independent"}', encoding="utf-8"
        )
        self.workspace = Workspace(self.root)
        self.graph_path = "authoring/timing.pulse.json"
        self.recipe_path = "experiments/timing.lab.json"
        self.graph = {
            "version": 2,
            "name": "timing",
            "channels": [{"id": "drive", "kind": "drive", "carrier": 0}],
            "parameters": [{"name": "width", "type": "float", "unit": "ns", "default": 16}],
            "operations": [
                {
                    "id": "drive_1",
                    "kind": "square",
                    "channel": "drive",
                    "duration_ns": "width",
                    "amplitude": 0.08,
                }
            ],
        }
        self.saved = self.workspace.write_file(self.graph_path, format_json(self.graph))
        self.recipe = {
            "version": 1,
            "name": "Graph timing",
            "target": "independent-fixture",
            "routine": {
                "kind": "visual",
                "source": self.graph_path,
                "options": {"language": "python"},
            },
            "axes": [],
        }

    def test_drive_waveform_keeps_legacy_graphs_readable(self):
        operations = {operation["kind"]: operation for operation in catalog()["operations"]}
        self.assertNotIn("play", operations)
        self.assertEqual(operations["drive_waveform"]["label"], "Drive waveform")
        self.assertEqual(operations["phase"]["family"], "Tone state")
        self.assertEqual(operations["expectation"]["label"], "Expectation")
        waveform = {
            "id": "shape",
            "kind": "waveform",
            "shape": "square",
            "result": "envelope",
            "duration_ns": 16,
            "amplitude": 0.08,
        }
        for language in ("python", "mlir"):
            generated = []
            for kind in ("play", "drive", "drive_waveform"):
                graph = {
                    **self.graph,
                    "parameters": [],
                    "operations": [
                        waveform,
                        {
                            "id": "drive_1",
                            "kind": kind,
                            "waveform": "envelope",
                            "channel": "drive",
                        },
                    ],
                }
                lowered = generate_visual(language, graph)
                self.assertEqual(lowered["program"]["operations"][1]["kind"], "drive_waveform")
                self.assertEqual(graph["operations"][1]["kind"], kind)
                generated.append(lowered["text"])
            self.assertEqual(generated, [generated[0]] * 3)

    def test_legacy_drive_migration_preserves_snapshots_and_normalizes_visual_saves(self):
        envelope = {
            "id": "shape",
            "kind": "waveform",
            "shape": "square",
            "result": "envelope",
            "duration_ns": 16,
            "amplitude": 0.08,
        }
        old_drive = {"id": "old", "kind": "play", "waveform": "envelope", "channel": "drive"}
        design_drive = {**old_drive, "id": "again", "kind": "drive"}
        block = {**self.graph, "parameters": [], "operations": [envelope, old_drive]}
        graph = {
            **self.graph,
            "parameters": [],
            "blocks": {"direct": block, "wrapped": {"program": block}},
            "operations": [
                envelope,
                old_drive,
                {"id": "loop", "kind": "repeat", "count": 2, "body": [design_drive]},
                {
                    "id": "copy",
                    "kind": "include",
                    "block": "wrapped",
                    "bindings": {"channels": {"drive": "drive"}},
                },
            ],
        }
        original = format_json(graph)
        revision = self.workspace.write_file(self.graph_path, original, self.saved["revision"])[
            "revision"
        ]
        self.recipe["routine"]["options"]["language"] = "mlir"
        recipe = self.workspace.write_recipe(self.recipe_path, self.recipe)
        output = self.root / "legacy-snapshot"
        plan = self.workspace.snapshot(self.recipe_path, output, recipe["revision"])
        self.assertEqual(plan["visual_source"]["revision"], revision)
        self.assertEqual((output / self.graph_path).read_text(), original)
        metadata = json.loads((output / plan["visual_source"]["link"]).read_text())
        self.assertIn("copy:old", metadata["source_map"])
        self.assertEqual(metadata["program"]["operations"][1]["kind"], "drive_waveform")

        visuals = VisualWorkspace(self.workspace, runner=None)
        loaded = visuals.read(self.graph_path)
        self.assertEqual(loaded["revision"], revision)
        current = loaded["program"]
        self.assertEqual(current["operations"][2]["body"][0]["kind"], "drive_waveform")
        self.assertEqual(current["blocks"]["direct"]["operations"][1]["kind"], "drive_waveform")
        self.assertEqual(
            current["blocks"]["wrapped"]["program"]["operations"][1]["kind"], "drive_waveform"
        )
        self.assertEqual(current["channels"][0]["kind"], "drive")
        self.assertEqual(self.workspace.read_file(self.graph_path)["text"], original)
        old_link = {"text": format_json({**metadata, "program": graph})}
        visuals.runner = SimpleNamespace(
            get=lambda _id: plan, read_snapshot_file=lambda _id, _path: old_link
        )
        captured = visuals.read_run("legacy-run")
        self.assertEqual(captured["program"], current)
        self.assertEqual(captured["source_map"], metadata["source_map"])
        self.assertEqual(captured["revision"], revision)
        self.assertEqual(json.loads(old_link["text"])["program"], graph)
        saved = visuals.save(self.graph_path, graph, revision)
        self.assertEqual(saved["program"], current)
        self.assertEqual(self.workspace.read_file(self.graph_path)["text"], format_json(current))

    def test_snapshot_pins_graph_generated_source_and_map(self):
        recipe = self.workspace.write_recipe(self.recipe_path, self.recipe)
        output = self.root / "snapshot"
        plan = self.workspace.snapshot(self.recipe_path, output, recipe["revision"])
        self.assertEqual(plan["recipe"]["routine"], self.recipe["routine"])
        self.assertEqual(plan["recipe"]["parameters"], {"width": 16})
        worker = plan["lowered_routine"]
        self.assertEqual(worker["kind"], "python")
        self.assertEqual(worker["entry"], "timing")
        self.assertFalse((self.root / worker["source"]).exists())
        graph_link = plan["visual_source"]
        self.assertEqual(graph_link["revision"], self.saved["revision"])
        metadata = json.loads((output / graph_link["link"]).read_text())
        self.assertIn("drive_1", metadata["source_map"])
        self.assertEqual(
            metadata["source_revision"], content_revision((output / worker["source"]).read_bytes())
        )

    def test_visual_draft_changes_only_the_snapshot_and_rejects_stale_inputs(self):
        self.recipe["routine"]["options"]["language"] = "python"
        recipe = self.workspace.write_recipe(self.recipe_path, self.recipe)
        self.graph["operations"][0]["duration_ns"] = 28
        self.graph["parameters"] = []
        draft = format_json(self.graph)
        output = self.root / "snapshot"
        plan = self.workspace.snapshot(
            self.recipe_path,
            output,
            recipe["revision"],
            source_draft=(self.graph_path, self.saved["revision"], draft),
        )
        self.assertTrue(plan["editor_draft"])
        self.assertEqual((output / self.graph_path).read_text(), draft)
        self.assertEqual(self.workspace.read_file(self.graph_path), self.saved)
        self.assertNotEqual(
            plan["input_revision"], self.workspace.preflight(self.recipe_path)["input_revision"]
        )
        with self.assertRaisesRegex(WorkspaceError, "changed on disk"):
            self.workspace.snapshot(
                self.recipe_path,
                self.root / "stale",
                recipe["revision"],
                source_draft=(self.graph_path, "stale-revision", draft),
            )

    def test_visual_binding_and_lowering_are_validated(self):
        self.recipe["parameters"] = {"wrong": 12}
        with self.assertRaisesRegex(WorkspaceError, "Bindings not used"):
            self.workspace.validate(self.recipe)
        self.recipe["routine"]["options"]["language"] = "unknown"
        with self.assertRaisesRegex(WorkspaceError, "Choose python or mlir"):
            self.workspace.validate(self.recipe)

    def test_only_visual_python_uses_the_nested_simulation_shot_count(self):
        options = self.recipe["routine"]["options"]
        options["simulation"] = {"shots_count": 7}
        self.workspace.write_recipe(self.recipe_path, self.recipe)
        plan = self.workspace.preflight(self.recipe_path)
        self.assertEqual(plan["recipe"]["shots"], 7)
        self.assertEqual(plan["execution"]["shots"], 7)
        self.assertNotIn("shots", self.recipe)
        options["language"] = "mlir"
        self.assertEqual(self.workspace.validate(self.recipe)["execution"]["shots"], 1)

    def test_visual_mlir_uses_the_experiment_clock_and_captures_the_graph(self):
        self.recipe["routine"]["options"] = {"language": "mlir", "clock_ghz": 1.0}
        saved = self.workspace.write_recipe(self.recipe_path, self.recipe)
        storage = self.root / "snapshot"
        plan = self.workspace.snapshot(self.recipe_path, storage, saved["revision"])
        lowered = plan["lowered_routine"]
        self.assertEqual(lowered["kind"], "mlir")
        self.assertEqual(lowered["options"]["carriers"], [0])
        self.assertEqual(lowered["options"]["level_counts"], [2])
        self.assertEqual(plan["recipe"]["parameters"], {"width": 16})
        source = (storage / lowered["source"]).read_text()
        self.assertIn("clock_period_fs = 1000000", source)
        self.assertIn('pulse.param_names = ["width"]', source)
        self.assertIn("pulse.square", source)
        metadata = json.loads((storage / plan["visual_source"]["link"]).read_text())
        self.assertEqual(
            metadata["source_map"]["drive_1"]["start_line"],
            source.splitlines().index("    // Pulse Lab: drive_1") + 1,
        )
