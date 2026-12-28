# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Move editable workspace files across Pulse Lab runtimes."""

import json
import unicodedata
from pathlib import PurePosixPath

from .workspace import PROJECT_FILE, TEXT_LIMIT, WorkspaceError, content_revision, string

WORKSPACE_FORMAT = "cudaq-pulse.lab.workspace/1"
TRANSFER_LIMIT = 4 * 1024 * 1024


def _portable_path(value):
    name = string(value, "Workspace file path")
    parts = name.split("/")
    if (
        PurePosixPath(name).is_absolute()
        or "\\" in name
        or any(
            not part or part.startswith(".") or any(ord(char) < 32 for char in part)
            for part in parts
        )
    ):
        raise WorkspaceError(
            "Workspace bundles require visible, project-relative paths.", "invalid_path"
        )
    return name


def _size(document):
    try:
        return len(
            json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(
                "utf-8"
            )
        )
    except (TypeError, ValueError, RecursionError) as error:
        raise WorkspaceError(
            "Choose a workspace bundle containing valid UTF-8 JSON.", "invalid_encoding"
        ) from error


def verify_workspace_bundle(bundle):
    if (
        not isinstance(bundle, dict)
        or bundle.get("format") != WORKSPACE_FORMAT
        or not isinstance(bundle.get("files"), list)
    ):
        raise WorkspaceError("Choose a Pulse Lab workspace bundle.", "invalid_bundle")
    if _size(bundle) > TRANSFER_LIMIT:
        raise WorkspaceError("Workspace bundles can contain at most 4 MiB.", "too_large")
    name = string(bundle.get("name"), "Workspace name").strip()
    captured = {}
    normalized = set()
    for entry in bundle["files"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("text"), str):
            raise WorkspaceError("Workspace files must contain UTF-8 text.", "invalid_bundle")
        path = _portable_path(entry.get("path"))
        key = unicodedata.normalize("NFC", path).casefold()
        if key == PROJECT_FILE or key in normalized:
            raise WorkspaceError(
                f"The workspace bundle contains a duplicate or reserved path: {path}.",
                "invalid_path",
            )
        raw = entry["text"].encode("utf-8")
        if b"\0" in raw or len(raw) > TEXT_LIMIT:
            raise WorkspaceError(
                f"Workspace file is unsupported or exceeds 2 MiB: {path}.", "invalid_bundle"
            )
        if content_revision(raw) != entry.get("revision"):
            raise WorkspaceError(
                f"Workspace file does not match its saved revision: {path}.", "conflict"
            )
        normalized.add(key)
        captured[path] = raw
    for key in normalized:
        if any(str(parent) in normalized for parent in PurePosixPath(key).parents):
            raise WorkspaceError(
                "A workspace file conflicts with a folder of the same name.", "invalid_path"
            )
    default = bundle.get("default_recipe")
    if default is not None and (
        not isinstance(default, str) or not default.endswith(".lab.json") or default not in captured
    ):
        raise WorkspaceError(
            "The default experiment is missing from the workspace bundle.", "invalid_bundle"
        )
    return name, default, captured


def export_workspace_bundle(workspace):
    with workspace.lock:
        config = workspace._read_config()
        files = []
        omitted = []
        total = 0
        for entry in workspace.list_files(include_source_maps=True):
            path = entry["path"]
            if path.casefold() == PROJECT_FILE:
                continue
            if entry["size"] > TEXT_LIMIT:
                omitted.append(path)
                continue
            try:
                saved = workspace.read_file(path)
            except WorkspaceError as error:
                if error.code not in ("invalid_encoding", "too_large"):
                    raise
                omitted.append(path)
                continue
            if "\0" in saved["text"]:
                omitted.append(path)
                continue
            total += _size(saved)
            if total > TRANSFER_LIMIT:
                raise WorkspaceError("Workspace bundles can contain at most 4 MiB.", "too_large")
            files.append(saved)
        document = {
            "format": WORKSPACE_FORMAT,
            "name": config.get("name", workspace.root.name),
            "files": files,
        }
        default = config.get("default_recipe")
        if (
            isinstance(default, str)
            and default.endswith(".lab.json")
            and any(entry["path"] == default for entry in files)
        ):
            document["default_recipe"] = default
        verify_workspace_bundle(document)
        return {"bundle": document, "omitted": omitted}
