# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project identities and run-store routing for the loopback host."""

from __future__ import annotations

import inspect
import os
import re
import shutil
import tempfile
import threading
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

from .service import ApiError, Service
from .starters import STARTERS, install_starter_updates, managed_starter, starter_workspace
from .toolchain import worker_profile
from .workspace import (
    PROJECT_FILE,
    TEXT_LIMIT,
    atomic_write,
    format_json,
    json_object,
    safe_path,
    string,
)
from .workspace_transfer import export_workspace_bundle, verify_workspace_bundle


@dataclass(frozen=True)
class Project:
    id: str
    name: str
    root: str


class WorkspaceRegistry:
    """Reuse one service per project and keep the registry separate from project files."""

    def __init__(
        self, directory: Path, default_project: Path | None = None, *, starter_environment=None
    ) -> None:
        self.directory = directory
        self.starters_directory = directory.resolve() / "starters"
        self.path = directory / "workspaces.json"
        self.lock = threading.RLock()
        self.projects: dict[str, Project] = {}
        self.services: dict[str, Service] = {}
        self.store_root: str | None = None
        self.default: str | None = None
        self.starter_environment = starter_environment or {}
        self.closed = False
        if self.path.is_symlink():
            raise ApiError("The workspace registry must be a local file.")
        if self.path.exists():
            self._load()
        if default_project is not None:
            root = str(default_project.resolve(strict=True))
            if self.store_root and self.store_root != root:
                raise ApiError(
                    "This state directory belongs to another project. Choose a different --state.",
                    "store_busy",
                )
            self.store_root = root
            self.default = self.open_workspace(root)["id"]

    def _load(self) -> None:
        data = json_object(self.path.read_text(encoding="utf-8"), "workspace registry")
        if data.get("version") != 1 or not isinstance(data.get("workspaces"), list):
            raise ApiError("Unsupported workspace registry.")
        seen_roots = set()
        for item in data["workspaces"]:
            if not isinstance(item, dict):
                raise ApiError("Invalid entry in the workspace registry.")
            identifier = item.get("id")
            root = item.get("root")
            if (
                not isinstance(identifier, str)
                or not re.fullmatch(r"[0-9a-f]{32}", identifier)
                or not isinstance(root, str)
                or not Path(root).is_absolute()
                or identifier in self.projects
                or root in seen_roots
            ):
                raise ApiError("Invalid project identity in the workspace registry.")
            name = string(item.get("name"), "Project name")
            self.projects[identifier] = Project(identifier, name, root)
            seen_roots.add(root)
        self.store_root = data.get("store_root")
        if self.store_root is not None and self.store_root not in seen_roots:
            raise ApiError("The workspace registry has an invalid run-store owner.")

    def _save(self, project: Project) -> None:
        projects = {
            project.id: project,
            **{key: item for key, item in self.projects.items() if key != project.id},
        }
        document = {
            "version": 1,
            "store_root": self.store_root,
            "workspaces": [asdict(item) for item in projects.values()],
        }
        atomic_write(self.path, format_json(document).encode("utf-8"))
        self.projects = projects

    @staticmethod
    def _resolve_project(root: str, initialize: bool) -> Path:
        path = Path(string(root, "Project folder")).expanduser()
        if not path.is_absolute():
            raise ApiError("Enter an absolute path to a project folder.", "invalid_path")
        if initialize and not path.exists():
            try:
                parent = path.parent.resolve(strict=True)
            except FileNotFoundError as exc:
                raise ApiError(
                    "The parent project folder must already exist.", "not_found"
                ) from exc
            if not parent.is_dir():
                raise ApiError("The parent project folder must already exist.", "invalid_path")
            if path.is_symlink():
                raise ApiError("The project folder points to a missing location.", "invalid_path")
            (parent / path.name).mkdir(exist_ok=True)
        try:
            path = path.resolve(strict=True)
        except FileNotFoundError as exc:
            raise ApiError(f"Project folder does not exist: {path}", "not_found") from exc
        if not path.is_dir():
            raise ApiError(f"Choose a project folder: {path}", "invalid_path")
        return path

    @staticmethod
    def _initialize(root: Path, name: str) -> None:
        profile = root / PROJECT_FILE
        if profile.exists():
            return
        contents = format_json({"version": 1, "name": name, "environment": {}}).encode("utf-8")
        if len(contents) > TEXT_LIMIT:
            raise ApiError("The project profile exceeds the text limit.", "too_large")
        # Installing a complete file with a hard link avoids replacing another process's profile.
        fd, draft = tempfile.mkstemp(prefix=".pulse-lab-profile-", dir=root)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(contents)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(draft, profile)
            except FileExistsError:
                pass  # Another initializer installed a profile first.
        finally:
            Path(draft).unlink()

    def _start(self, project: Project) -> Service:
        root = Path(project.root)
        if root.resolve(strict=True) != root:
            raise ApiError("This project folder moved. Open its current path.", "invalid_path")
        directory = self.directory if project.root == self.store_root else root / ".pulse-lab"
        if directory == self.directory and project.root != self.store_root:
            raise ApiError("Use a separate state directory for the workspace hub.", "store_busy")
        if directory.is_symlink() or any(
            (directory / child).is_symlink() for child in ("runs", "proposals", "calibrations")
        ):
            raise ApiError("Project run storage cannot use symbolic links.", "invalid_path")
        install_starter_updates(root, self.starters_directory)
        return Service(root, directory)

    def _entry(self, project: Project) -> dict:
        entry = asdict(project)
        if starter := managed_starter(Path(project.root), self.starters_directory):
            entry["starter"] = starter
        return entry

    def list_workspaces(self) -> dict:
        with self.lock:
            return {
                "default": self.default,
                "workspaces": [self._entry(item) for item in self.projects.values()],
            }

    def list_starters(self) -> list[dict]:
        with self.lock:
            roots = {item.root for item in self.projects.values()}
            return [
                {
                    **asdict(starter),
                    "simulated": True,
                    "opened": str(self.starters_directory / starter.id) in roots,
                }
                for starter in STARTERS
            ]

    def open_starter(self, id: str) -> dict:
        selected = next((starter for starter in STARTERS if starter.id == id), None)
        if selected is None:
            raise ApiError("Choose a bundled starter workspace.", "starter_not_found")
        with self.lock:
            self._check_open()
            root = starter_workspace(self.starters_directory, selected, self.starter_environment)
            return self.open_workspace(str(root))

    def open_workspace(self, root: str, initialize: bool = False, name: str | None = None) -> dict:
        if type(initialize) is not bool:
            raise ApiError("Initialize must be true or false.")
        if name is not None:
            string(name, "Project name")
        with self.lock:
            self._check_open()
            path = self._resolve_project(root, initialize)
            existing = next(
                (item for item in self.projects.values() if item.root == str(path)), None
            )
            project_name = name or path.name or str(path)
            project = existing or Project(uuid.uuid4().hex, project_name, str(path))
            if initialize:
                self._initialize(path, project_name)
            elif not (path / PROJECT_FILE).is_file():
                raise ApiError(
                    f"No {PROJECT_FILE} in {path}. Initialize the folder to use it with Pulse Lab.",
                    "project_not_initialized",
                )
            service = self.services.get(project.id)
            start = service is None
            if start:
                service = self._start(project)
            try:
                active = Project(project.id, service.workspace.describe()["name"], project.root)
                self._save(active)
                self.services[active.id] = service
            except Exception:
                if start:
                    service.codex_chats.close()
                    service.runs.close()
                raise
            return self._entry(active)

    def _check_open(self) -> None:
        if self.closed:
            raise ApiError("Pulse Lab is shutting down.", "service_unavailable")

    def export_workspace_bundle(self, id: str) -> dict:
        service = self.service(id)
        with service.lock:
            return export_workspace_bundle(service.workspace)

    def import_workspace_bundle(
        self, bundle: dict, parent: str | None = None, toolchain_workspace: str | None = None
    ) -> dict:
        name, default, files = verify_workspace_bundle(bundle)
        with self.lock:
            self._check_open()
            environment = self.starter_environment
            if toolchain_workspace is not None:
                selected = self.service(toolchain_workspace)
                with selected.lock:
                    local = selected.workspace._read_config().get("environment", {})
                    environment = {**local, **worker_profile(local, selected.workspace.root)}
            if parent:
                directory = self._resolve_project(parent, False)
            else:
                directory = self.directory / "imports"
                if directory.is_symlink():
                    raise ApiError("Use a real folder for workspace imports.", "invalid_path")
                directory.mkdir(exist_ok=True)
                directory = directory.resolve(strict=True)
            slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48] or "pulse-project"
            root = Path(tempfile.mkdtemp(prefix=slug + "-", dir=directory))
            try:
                profile = {"version": 1, "name": name, "environment": environment}
                if default is not None:
                    profile["default_recipe"] = default
                for path, content in files.items():
                    target = safe_path(root, path)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content)
                (root / PROJECT_FILE).write_text(format_json(profile), encoding="utf-8")
                return self.open_workspace(str(root))
            except Exception:
                shutil.rmtree(root)
                raise

    def service(self, identifier: str | None) -> Service:
        with self.lock:
            self._check_open()
            key = self.default if identifier is None else identifier
            if key is None:
                raise ApiError("Open a project to use Pulse Lab.", "workspace_required")
            if not isinstance(key, str) or key not in self.projects:
                raise ApiError(
                    "This workspace is not registered with Pulse Lab.", "workspace_not_found"
                )
            project = self.projects[key]
            if Path(project.root).resolve(strict=True) != Path(project.root):
                raise ApiError("This project folder moved. Open its current path.", "invalid_path")
            if key not in self.services:
                self.services[key] = self._start(project)
            return self.services[key]

    def call(self, method, params, identifier):
        global_methods = {
            "list_workspaces": self.list_workspaces,
            "open_workspace": self.open_workspace,
            "list_starters": self.list_starters,
            "open_starter": self.open_starter,
            "export_workspace_bundle": self.export_workspace_bundle,
            "import_workspace_bundle": self.import_workspace_bundle,
        }
        if isinstance(method, str) and method in global_methods:
            action = global_methods[method]
            if params is None:
                params = {}
            if not isinstance(params, dict):
                raise ApiError("API parameters must be a JSON object.")
            try:
                inspect.signature(action).bind(**params)
            except TypeError as exc:
                raise ApiError(str(exc), "invalid_params") from exc
            return action(**params)
        result = self.service(identifier).call(method, params)
        if identifier is not None and method == "read_artifact":
            url = urlsplit(result["downloadUrl"])
            query = parse_qsl(url.query) + [("workspace", identifier)]
            result = {**result, "downloadUrl": url._replace(query=urlencode(query)).geturl()}
        return result

    def close(self) -> None:
        with self.lock:
            self.closed = True
            services = tuple(self.services.values())
            self.services.clear()
        for service in services:
            service.codex_chats.close()
            with service.lock:
                service.runs.close()
