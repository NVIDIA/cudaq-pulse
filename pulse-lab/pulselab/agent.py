# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Proposal handling and the built-in sweep editing commands."""

import ast
import difflib
import json
import math
import os
import re
import time
import uuid
from pathlib import Path

AXIS_RANGE = re.compile(
    r"\b(?:from|between)\s+([+-]?\d+(?:\.\d+)?)\s*(?:to|and|\.\.)\s*([+-]?\d+(?:\.\d+)?)", re.I
)
AXIS_COUNT = re.compile(r"\b(\d+)\s+(?:points|steps|samples)\b", re.I)


def atomic_json(path, data):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def printable_axis(axis):
    unit = f" {axis['unit']}" if axis.get("unit") else ""
    return f"{axis['start']:g} to {axis['stop']:g}{unit} in {axis['count']} points"


def choose_axis(axes, prompt, selected):
    if selected:
        matching = [axis for axis in axes if axis["name"] == selected]
    else:
        lower = prompt.lower()
        matching = []
        for axis in axes:
            aliases = {axis["name"], axis["name"].split("_")[0], axis.get("label", "")}
            if any(
                alias and re.search(rf"\b{re.escape(alias.lower())}\b", lower) for alias in aliases
            ):
                matching.append(axis)
        if not matching and len(axes) == 1:
            matching = axes
    if len(matching) != 1:
        raise ValueError("Name one sweep axis, such as detuning or amplitude")
    return matching[0]


class Proposals:
    """Stale-aware recipe proposals shared by the GUI, CLI, and agent tools."""

    def __init__(self, workspace, runner, directory):
        self.workspace = workspace
        self.runner = runner
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, proposal_id):
        if not isinstance(proposal_id, str) or not re.fullmatch(r"[0-9a-f]{32}", proposal_id):
            raise ValueError("Invalid proposal ID")
        return self.directory / f"{proposal_id}.json"

    def propose(self, path, revision, prompt, *, run_id=None, point_index=None, axis_name=None):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
            raise ValueError("Enter a sweep change of up to 4,000 characters")
        record = self.workspace.read_recipe(path)
        if revision != record["revision"]:
            raise ValueError("The recipe changed. Reload it before preparing a proposal.")
        recipe = record["recipe"]
        axis = choose_axis(recipe.get("axes", []), prompt, axis_name)
        if axis.get("spacing") == "values" or axis.get("type", "float") != "float":
            raise ValueError(
                "Edit this typed point list directly or prepare a structured recipe patch"
            )
        original = printable_axis(axis)
        requested_range = AXIS_RANGE.search(prompt.replace("−", "-"))
        requested_count = AXIS_COUNT.search(prompt)
        if requested_range:
            axis["start"], axis["stop"] = map(float, requested_range.groups())
        elif re.search(r"\b(?:narrow|refine|zoom)\b", prompt, re.I):
            start, stop = axis["start"], axis["stop"]
            minimum, maximum = min(start, stop), max(start, stop)
            center = minimum / 2 + maximum / 2
            if run_id and point_index is not None:
                selected_run = self.runner.get(run_id)
                if selected_run["recipe_path"] != path:
                    raise ValueError("The selected point belongs to another recipe")
                point = self.runner.point(run_id, point_index)
                coordinate = point.get("display_point", {}).get(axis["name"])
                if isinstance(coordinate, (int, float)) and math.isfinite(coordinate):
                    center = min(max(coordinate, minimum), maximum)
            span = maximum / 4 - minimum / 4
            low = min(max(center - span / 2, minimum), maximum - span)
            bounds = [low, low + span]
            rounded = [float(f"{value:.15g}") for value in bounds]
            if rounded[0] != rounded[1] and rounded[0] >= minimum and rounded[1] <= maximum:
                bounds = rounded
            axis["start"], axis["stop"] = bounds if start <= stop else bounds[::-1]
        elif not requested_count:
            raise ValueError(
                "Try ‘narrow the detuning sweep’ or ‘set detuning from -5 to 5 with 7 points’"
            )
        if requested_count:
            axis["count"] = int(requested_count.group(1))
        updated = printable_axis(axis)
        return self.prepare(
            path,
            revision,
            recipe,
            f"{axis.get('label', axis['name'])}: {original} → {updated}",
            context={"run_id": run_id, "point_index": point_index, "prompt": prompt},
        )

    def prepare(
        self, path, revision, recipe, summary="Proposed experiment change", *, context=None
    ):
        if not isinstance(summary, str) or not summary.strip() or len(summary) > 1000:
            raise ValueError("The proposal summary must contain 1 to 1,000 characters")
        current = self.workspace.read_file(path)
        if revision != current["revision"]:
            raise ValueError("The recipe changed. Reload it before preparing a proposal.")
        if self.workspace.read_recipe(path)["revision"] != revision:
            raise ValueError("The recipe changed while preparing the proposal")
        validated = self.workspace.validate(recipe)
        new_text = json.dumps(recipe, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        diff = "".join(
            difflib.unified_diff(
                current["text"].splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                f"a/{path}",
                f"b/{path}",
            )
        )
        if not diff:
            raise ValueError("The proposed recipe contains no changes")
        proposal = {
            "id": uuid.uuid4().hex,
            "path": path,
            "base_revision": revision,
            "summary": summary,
            "state": "prepared",
            "created_at": time.time(),
            "recipe": recipe,
            "diff": diff,
            "context": context or {},
            "preflight": {
                "target": recipe["target"],
                "backend": recipe.get("backend", "simulator"),
                "point_count": validated["point_count"],
                "shape": validated["shape"],
                "shots": recipe.get("shots"),
                "calibration": recipe.get("calibration"),
            },
        }
        atomic_json(self._path(proposal["id"]), proposal)
        return proposal

    def get(self, proposal_id):
        try:
            return json.loads(self._path(proposal_id).read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ValueError("Proposal not found") from exc

    def list(self):
        fields = ("id", "path", "state", "summary")
        proposals = []
        for path in self.directory.glob("*.json"):
            try:
                proposal = self.get(path.stem)
                summary = {field: proposal[field] for field in fields}
                proposals.append((float(proposal["created_at"]), summary))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        proposals.sort(key=lambda entry: entry[0], reverse=True)
        return [summary for _, summary in proposals]

    def prepare_source(self, path, revision, text, summary="Proposed routine change"):
        if not isinstance(text, str) or len(text.encode("utf-8")) > 1024 * 1024:
            raise ValueError("Provide source text up to 1 MiB")
        if not isinstance(summary, str) or not summary.strip() or len(summary) > 1000:
            raise ValueError("The proposal summary must contain 1 to 1,000 characters")
        suffix = Path(path).suffix.lower()
        if suffix not in {".py", ".mlir", ".c", ".cpp", ".h", ".hpp", ".jl"}:
            raise ValueError("Use a registered source file or prepare a recipe change")
        original = self.workspace.read_file(path)
        if original["revision"] != revision:
            raise ValueError("The source changed. Reload it before preparing a proposal.")
        if suffix == ".py":
            try:
                ast.parse(text, filename=path)
            except SyntaxError as exc:
                raise ValueError(f"{path}:{exc.lineno}: {exc.msg}") from exc
        diff = "".join(
            difflib.unified_diff(
                original["text"].splitlines(keepends=True),
                text.splitlines(keepends=True),
                f"a/{path}",
                f"b/{path}",
            )
        )
        if not diff:
            raise ValueError("The proposed source contains no changes")
        proposal = {
            "id": uuid.uuid4().hex,
            "path": path,
            "base_revision": revision,
            "summary": summary,
            "state": "prepared",
            "created_at": time.time(),
            "diff": diff,
            "source_text": text,
            "preflight": {"check": "Python syntax" if suffix == ".py" else "Source diff"},
        }
        atomic_json(self._path(proposal["id"]), proposal)
        return proposal

    def prepare_visual(self, path, revision, program, summary="Proposed visual program change"):
        from .visual_workspace import VISUAL_EXTENSION, parse_visual, validate_visual_document
        from .workspace import format_json

        if not isinstance(path, str) or not path.endswith(VISUAL_EXTENSION):
            raise ValueError("Visual program paths end with .pulse.json")
        if not isinstance(summary, str) or not 1 <= len(summary.strip()) <= 1000:
            raise ValueError("The proposal summary must contain 1 to 1,000 characters")
        current = self.workspace.read_file(path)
        if revision != current["revision"]:
            raise ValueError("The visual program changed. Reload it before preparing a proposal.")
        parse_visual(current["text"])
        validate_visual_document(program)
        new_text = format_json(program)
        diff = "".join(
            difflib.unified_diff(
                current["text"].splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                f"a/{path}",
                f"b/{path}",
            )
        )
        if not diff:
            raise ValueError("The proposed visual program contains no changes")
        proposal = {
            "id": uuid.uuid4().hex,
            "path": path,
            "base_revision": revision,
            "summary": summary,
            "state": "prepared",
            "created_at": time.time(),
            "diff": diff,
            "visual_program": program,
            "preflight": {
                "check": "Visual document schema",
                "channels": len(program.get("channels", [])),
                "operations": len(program.get("operations", [])),
            },
        }
        atomic_json(self._path(proposal["id"]), proposal)
        return proposal

    def apply(self, proposal_id):
        proposal = self.get(proposal_id)
        if proposal["state"] != "prepared":
            raise ValueError("This proposal has already been applied")
        if "recipe" in proposal:
            result = self.workspace.write_recipe(
                proposal["path"], proposal["recipe"], proposal["base_revision"]
            )
        elif "visual_program" in proposal:
            from .workspace import format_json

            file = self.workspace.write_file(
                proposal["path"], format_json(proposal["visual_program"]), proposal["base_revision"]
            )
            result = {
                "path": file["path"],
                "revision": file["revision"],
                "program": proposal["visual_program"],
            }
        else:
            result = self.workspace.write_file(
                proposal["path"], proposal["source_text"], proposal["base_revision"]
            )
        proposal["state"] = "applied"
        proposal["applied_at"] = time.time()
        proposal["applied_revision"] = result["revision"]
        atomic_json(self._path(proposal_id), proposal)
        return result
