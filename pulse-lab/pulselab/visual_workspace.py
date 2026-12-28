# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persist visual programs and link generated source to captured revisions."""

from __future__ import annotations

import difflib
from pathlib import PurePosixPath

from .visual_catalog import migrate_kinds
from .workspace import WorkspaceError, content_revision, format_json, json_object, mapping

VISUAL_EXTENSION = ".pulse.json"
SOURCE_LINK_SUFFIX = ".pulsemap.json"


def source_link_path(source):
    return f"{source}{SOURCE_LINK_SUFFIX}"


def parse_visual(text):
    return validate_visual_document(json_object(text, "visual program"))


def validate_visual_document(program):
    # Validate the saved document envelope here. The language emitter validates
    # operation fields and timing/scope constraints before materialization.
    if (
        not isinstance(program, dict)
        or type(program.get("version")) is not int
        or program["version"] != 2
    ):
        raise WorkspaceError("The visual program must declare version 2.", "visual_version")
    name = program.get("name")
    if not isinstance(name, str) or not name.strip() or len(name) > 120:
        raise WorkspaceError(
            "Give the visual program a name of up to 120 characters.", "visual_name"
        )
    for field in ("channels", "parameters", "operations"):
        values = program.get(field, [])
        if not isinstance(values, list) or any(not isinstance(value, dict) for value in values):
            raise WorkspaceError(
                f"Visual program {field} must be a list of objects.", "visual_shape"
            )
    try:
        program = migrate_kinds(program)
        encoded = format_json(program).encode("utf-8")
    except (ValueError, TypeError, RecursionError) as exc:
        raise WorkspaceError(
            "The visual program must contain finite JSON values.", "visual_shape"
        ) from exc
    if len(encoded) > 1024 * 1024:
        raise WorkspaceError("The visual program exceeds the 1 MiB document limit.", "too_large")
    return program


def unified_diff(path, before, after):
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            f"a/{path}",
            f"b/{path}",
        )
    )


class VisualWorkspace:
    def __init__(self, workspace, runner):
        self.workspace = workspace
        self.runner = runner

    @staticmethod
    def _path(path):
        if not isinstance(path, str) or not path.endswith(VISUAL_EXTENSION):
            raise WorkspaceError("Visual programs use the .pulse.json extension.", "visual_path")
        return path

    def list(self):
        files = []
        for item in self.workspace.list_files():
            if item["path"].endswith(VISUAL_EXTENSION):
                try:
                    program = self.read(item["path"])["program"]
                    name = program.get("label") or program["name"]
                except WorkspaceError:
                    name = PurePosixPath(item["path"]).name.removesuffix(VISUAL_EXTENSION)
                files.append({"path": item["path"], "name": name})
        return sorted(files, key=lambda entry: entry["path"])

    def read(self, path):
        file = self.workspace.read_file(self._path(path))
        return {
            "path": file["path"],
            "program": parse_visual(file["text"]),
            "revision": file["revision"],
        }

    def save(self, path, program, revision=None):
        path = self._path(path)
        validated = validate_visual_document(program)
        file = self.workspace.write_file(path, format_json(validated), revision)
        return {"path": path, "program": validated, "revision": file["revision"]}

    @staticmethod
    def catalog():
        from .visual_program import catalog

        return catalog()

    @staticmethod
    def generate(language, program, *, target_options=None):
        from .visual_program import generate_visual

        return generate_visual(
            language, validate_visual_document(program), target_options=target_options
        )

    def _target_context(self, language, path, recipe_path):
        if language != "mlir" or recipe_path is None:
            return {}, None
        from .visual_execution import calibrated_options

        recipe = self.workspace.read_recipe(recipe_path)
        routine = recipe["recipe"].get("routine")
        if (
            not isinstance(routine, dict)
            or routine.get("kind") != "visual"
            or routine.get("source") != path
        ):
            raise WorkspaceError("Select an experiment registered against this visual graph.")
        options = dict(mapping(routine.get("options", {}), "Visual routine options"))
        options.pop("language", None)
        options.pop("visual_observations", None)
        profile_path = options.get("target_profile")
        profile = self.workspace.read_file(profile_path) if profile_path is not None else None
        revision = content_revision(
            (recipe["revision"] + (profile["revision"] if profile else "")).encode("ascii")
        )
        return calibrated_options(
            options, profile["text"].encode("utf-8") if profile else None
        ), revision

    def preview(self, language, program, *, target_options=None, graph_path=None, recipe_path=None):
        settings, _ = self._target_context(language, graph_path, recipe_path)
        return self.generate(
            language, program, target_options={**settings, **(target_options or {})}
        )

    def _read_optional(self, path):
        try:
            return self.workspace.read_file(path)
        except WorkspaceError as error:
            if error.code != "not_found":
                raise
            return None

    def diff(self, path, revision, language, source=None, recipe_path=None):
        saved = self.read(path)
        if saved["revision"] != revision:
            raise WorkspaceError(
                "The visual program changed. Reload it before generating source.", "conflict"
            )
        settings, target_revision = self._target_context(language, path, recipe_path)
        emitted = self.generate(language, saved["program"], target_options=settings)
        destination = source or emitted["suggested_path"]
        extension = {"python": ".py", "rust": ".rs", "mlir": ".mlir"}.get(language)
        if (
            extension is None
            or not isinstance(destination, str)
            or not destination.endswith(extension)
        ):
            raise WorkspaceError(
                f"Generated {language} source requires a {extension} path.", "visual_source_path"
            )
        current = self._read_optional(destination)
        link = self._read_optional(source_link_path(destination)) if current else None
        linked = False
        if link:
            try:
                record = json_object(link["text"], "visual source link")
                linked = (
                    record.get("source_revision") == current["revision"]
                    and record.get("path") == path
                )
            except WorkspaceError:
                pass
        return {
            **emitted,
            "path": destination,
            "visual_path": path,
            "visual_revision": revision,
            "current_revision": current["revision"] if current else None,
            "linked": linked,
            **({"target_revision": target_revision} if target_revision else {}),
            "diff": unified_diff(destination, current["text"] if current else "", emitted["text"]),
        }

    def materialize(
        self,
        path,
        revision,
        language,
        source=None,
        source_revision=None,
        recipe_path=None,
        target_revision=None,
    ):
        with self.workspace.lock:
            emitted = self.diff(path, revision, language, source, recipe_path)
            if emitted.get("target_revision") != target_revision:
                raise WorkspaceError(
                    "The experiment or target profile changed. Review the generated source again.",
                    "conflict",
                )
            destination = emitted["path"]
            if source_revision != emitted["current_revision"]:
                raise WorkspaceError(
                    "The source exists or changed. Review the source diff before replacing it.",
                    "conflict",
                )
            link_path = source_link_path(destination)
            previous = self._read_optional(link_path)
            source_digest = content_revision(emitted["text"].encode("utf-8"))
            link = {
                "version": 1,
                "path": path,
                "revision": revision,
                "source": destination,
                "source_revision": source_digest,
                "language": language,
                "program": emitted["program"],
                "source_map": emitted["source_map"],
            }
            link_text = format_json(link)
            if len(link_text.encode("utf-8")) > 2 * 1024 * 1024:
                raise WorkspaceError(
                    "The generated source map exceeds the 2 MiB limit.", "too_large"
                )
            file = self.workspace.write_file(destination, emitted["text"], source_revision)
            self.workspace.write_file(
                link_path, link_text, previous["revision"] if previous else None
            )
            return {**emitted, **file, "linked": True}

    def read_run(self, id):
        run = self.runner.get(id)
        pinned = run.get("visual_source")
        if not pinned:
            raise WorkspaceError(
                "This run has no captured visual program for its exact source revision.",
                "not_found",
            )
        snapshot = self.runner.read_snapshot_file(id, pinned["link"])
        origin = json_object(snapshot["text"], "captured visual source link")
        origin["program"] = migrate_kinds(origin["program"])
        return {
            key: origin[key]
            for key in (
                "path",
                "revision",
                "source",
                "source_revision",
                "program",
                "source_map",
                "language",
            )
        }
