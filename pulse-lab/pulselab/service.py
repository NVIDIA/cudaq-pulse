# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared API used by the local app, CLI and MCP bridge."""

import base64
import inspect
import json
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlencode

from . import rust_recorder
from .agent import Proposals
from .analysis import Calibrations, analyze_run
from .authoring import generate_routine
from .codex_chat import CHAT_METHODS, CodexChats
from .qec_sdk_worker import (
    STOCK_CODES,
    WORKSPACE_MEMORY_PATH,
    validate_decoder_report,
    workspace_decoder_input,
)
from .runner import RunManager
from .toolchain import (
    adapter_host_environment,
    check_hardware_command,
    check_toolchain,
    python_command,
    worker_environment,
)
from .visual_execution import lower_visual
from .visual_workspace import VisualWorkspace
from .workspace import (
    ADAPTER_NAME,
    PROJECT_FILE,
    TEXT_LIMIT,
    Workspace,
    WorkspaceError,
    format_json,
    hardware_adapter_source,
    json_object,
    mapping,
    resolved_points,
    string,
)

APP_DIR = Path(__file__).resolve().parents[1]
MAX_INLINE_ARTIFACT = 2 * 1024 * 1024
ADAPTER_FIELDS = (
    "command",
    "targets",
    "max_points",
    "max_shots",
    "max_total_shots",
    "timeout_seconds",
    "dependencies",
    "host_environment",
)


class ApiError(ValueError):
    def __init__(self, message, code="invalid_request"):
        super().__init__(message)
        self.code = code


class Service:
    def __init__(self, project, state):
        self.workspace = Workspace(project)
        self.state = Path(state).resolve()
        self.state.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.hardware_tickets = {}
        self.recorders = rust_recorder.RecorderBuilder()
        self.runs = RunManager(
            self.workspace, self.state / "runs", native_worker=APP_DIR / "native" / "worker.py"
        )
        self.visuals = VisualWorkspace(self.workspace, self.runs)
        self.proposals = Proposals(self.workspace, self.runs, self.state / "proposals")
        self.calibrations = Calibrations(self.state / "calibrations", self.runs)
        self.codex_chats = CodexChats(self)
        self.operations = {
            "workspace": self.describe_workspace,
            "list_files": self.workspace.list_files,
            "read_file": self.workspace.read_file,
            "write_file": self.workspace.write_file,
            "create_file": self.workspace.create_file,
            "list_recipes": self.workspace.list_recipes,
            "read_recipe": self.workspace.read_recipe,
            "write_recipe": self.workspace.write_recipe,
            "create_recipe": self.create_recipe,
            "validate": self.validate,
            "toolchain_readiness": self.toolchain_readiness,
            "check_qec_decoder": self.check_qec_decoder,
            "preview_control_composition": self.preview_control_composition,
            "attach_control_composition": self.attach_control_composition,
            "capabilities": self.capabilities,
            "submit": self.submit,
            "reproduce_run": self.reproduce_run,
            "export_browser_run": self.export_browser_run,
            "export_iq_recording": lambda id, index, input_revision: self.runs.iq_recording(
                id, index, input_revision
            ),
            "compile_source": self.compile_source,
            "rust_recorder_status": lambda: rust_recorder.status(self.workspace),
            "install_rust_recorder_example": lambda: rust_recorder.install_example(self.workspace),
            "build_rust_recorder": self.build_rust_recorder,
            "hardware_preflight": self.hardware_preflight,
            "hardware_adapters": self.hardware_adapters,
            "create_hardware_adapter_script": self.create_hardware_adapter_script,
            "save_hardware_adapter": self.save_hardware_adapter,
            "check_hardware_adapter": self.check_hardware_adapter,
            "select_hardware_adapter": self.select_hardware_adapter,
            "get_run": lambda id: self.runs.get(id),
            "list_runs": self.runs.list,
            "cancel_run": lambda id: self.runs.cancel(id),
            "get_point": lambda id, index: self.runs.point(id, index),
            "compare_runs": lambda first, second: self.runs.compare(first, second),
            "read_snapshot_file": lambda id, path: self.runs.read_snapshot_file(id, path),
            "read_artifact": self.read_artifact,
            "generate_routine": generate_routine,
            "visual_catalog": self.visuals.catalog,
            "list_visuals": self.visuals.list,
            "read_visual": self.visuals.read,
            "save_visual": self.visuals.save,
            "generate_visual": self.visuals.preview,
            "visual_diff": self.visuals.diff,
            "materialize_visual": self.visuals.materialize,
            "read_run_visual": self.visuals.read_run,
            "analyze_run": self.analyze,
            "list_calibrations": self.calibrations.list,
            "propose_calibration": self.propose_calibration,
            "promote_calibration": lambda id: self.calibrations.promote(id),
            "agent_tools": self.agent_tools,
            "agent_propose": self.proposals.propose,
            "agent_prepare": self.proposals.prepare,
            "agent_prepare_source": self.proposals.prepare_source,
            "agent_prepare_visual": self.proposals.prepare_visual,
            "agent_list": self.proposals.list,
            "agent_status": lambda id: self.proposals.get(id),
            "agent_apply": lambda id: self.proposals.apply(id),
        }

    def call(self, method, params=None):
        if not isinstance(method, str) or (
            method not in self.operations and method not in CHAT_METHODS
        ):
            raise ApiError("Unknown API method", "method_not_found")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise ApiError("API parameters must be a JSON object")
        if method in CHAT_METHODS:
            return self.codex_chats.call(method, params)
        action = self.operations[method]
        try:
            inspect.signature(action).bind(**params)
        except TypeError as exc:
            raise ApiError(str(exc), "invalid_params") from exc
        if method == "build_rust_recorder":
            return action(**params)
        with self.lock:
            return action(**params)

    def build_rust_recorder(self, source, source_revision, target, target_revision):
        with self.lock:
            inputs = rust_recorder.snapshot(
                self.workspace, source, source_revision, target, target_revision
            )
        return self.recorders.build(*inputs)

    def validate(self, path=None, recipe=None):
        if recipe is None and path is None:
            raise ApiError("Provide a recipe path or recipe object")
        return self.workspace.validate(recipe if recipe is not None else path)

    def check_qec_decoder(self, code, basis, revision=None):
        if (
            not isinstance(code, str)
            or (code not in STOCK_CODES and code != "workspace")
            or basis not in ("X", "Z")
        ):
            raise ApiError("Choose a QEC code and an X or Z memory basis.")
        request = {"code": code, "basis": basis}
        if code == "workspace":
            source = self.workspace.read_file(WORKSPACE_MEMORY_PATH)
            if revision is not None and revision != source["revision"]:
                raise ApiError(
                    (
                        f"{WORKSPACE_MEMORY_PATH} changed. Reload the saved code before "
                        f"checking the decoder."
                    ),
                    "conflict",
                )
            request["workspace_code"] = workspace_decoder_input(
                json_object(source["text"], WORKSPACE_MEMORY_PATH), basis
            )
        profile = self.workspace._read_config().get("environment", {})
        python = python_command(profile, self.workspace.root, interpreter="qec_python")
        environment = worker_environment(profile)
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(APP_DIR), *filter(None, [environment.get("PYTHONPATH")])],
        )
        try:
            process = subprocess.run(
                [python, "-m", "pulselab.qec_sdk_worker"],
                cwd=APP_DIR,
                env=environment,
                input=json_bytes(request),
                capture_output=True,
                timeout=20,
                check=True,
            )
        except subprocess.TimeoutExpired as error:
            raise ApiError(
                "The selected Python did not finish the CUDA-Q QEC decoder check.",
                "qec_sdk_timeout",
            ) from error
        except OSError as error:
            raise ApiError(
                (
                    "Could not start the selected Python. Check the CUDA-Q QEC interpreter in "
                    "Project environment."
                ),
                "qec_sdk_failed",
            ) from error
        except subprocess.CalledProcessError as error:
            raise ApiError(
                "The selected Python could not run the CUDA-Q QEC decoder check.", "qec_sdk_failed"
            ) from error
        try:
            response = json.loads(process.stdout)
        except (UnicodeDecodeError, ValueError) as error:
            raise ApiError(
                "The selected Python returned an invalid QEC result.", "qec_sdk_failed"
            ) from error
        if not isinstance(response, dict):
            raise ApiError("The selected Python returned an invalid QEC result.", "qec_sdk_failed")
        if isinstance(response.get("error"), str) and isinstance(response.get("code"), str):
            raise ApiError(response["error"], response["code"])
        try:
            return validate_decoder_report(
                response.get("result"), code, request.get("workspace_code")
            )
        except ValueError as error:
            raise ApiError(
                f"The selected Python returned an invalid QEC result. {error}", "qec_sdk_failed"
            ) from error

    def preview_control_composition(self, document, recipe_path=None):
        recipe = (
            self.workspace.read_recipe(recipe_path)["recipe"] if recipe_path is not None else None
        )
        return self._control_composition(document, recipe)

    def _control_composition(self, document, recipe):
        request = {
            "document": mapping(document, "Electronics composition"),
            "root": str(self.workspace.root),
        }
        if recipe is not None:
            routine = recipe["routine"]
            options = routine.get("options", {})
            kind = options.get("language") if routine["kind"] == "visual" else routine["kind"]
            if kind == "rust" or (kind == "python" and options.get("mode", "kernel") == "kernel"):
                if routine["kind"] == "visual":
                    graph = self.workspace.read_file(routine["source"])["text"].encode("utf-8")
                    options = lower_visual(routine, graph).routine["options"]
                request.update(target=recipe["target"], options=options, kind=kind)
        try:
            payload = json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as error:
            raise ApiError("Electronics composition must be JSON with finite numbers.") from error
        if len(payload) > TEXT_LIMIT:
            raise ApiError("The electronics composition and its recipe exceed 2 MiB.", "too_large")
        profile = self.workspace._read_config().get("environment", {})
        environment = worker_environment(profile)
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(APP_DIR), *filter(None, [environment.get("PYTHONPATH")])],
        )
        try:
            process = subprocess.run(
                [python_command(profile, self.workspace.root), "-m", "pulselab.electronics_worker"],
                cwd=APP_DIR,
                env=environment,
                input=payload,
                capture_output=True,
                timeout=15,
                check=True,
            )
        except subprocess.TimeoutExpired as error:
            raise ApiError(
                "The workspace Python did not finish deriving the control system.",
                "composition_timeout",
            ) from error
        except (OSError, subprocess.CalledProcessError) as error:
            details = (
                error.stderr.decode("utf-8", "replace").strip().splitlines()
                if getattr(error, "stderr", None)
                else []
            )
            message = details[-1] if details else str(error)
            raise ApiError(
                f"Could not start electronics composition in the workspace Python. {message}",
                "composition_runtime",
            ) from error
        try:
            response = json.loads(process.stdout)
        except (UnicodeDecodeError, ValueError) as error:
            raise ApiError(
                "The workspace Python returned an invalid electronics result.",
                "composition_runtime",
            ) from error
        if "error" in response:
            raise ApiError(response["error"], "composition_invalid")
        return response["result"]

    def attach_control_composition(self, path, revision, composition, composition_revision=None):
        revision = string(revision, "Recipe revision")
        if not string(composition, "Electronics composition path").endswith(".electronics.json"):
            raise ApiError("Choose a saved .electronics.json composition.")
        saved = self.workspace.read_recipe(path)
        if saved["revision"] != revision:
            raise ApiError(
                "The experiment changed. Reload it before attaching a composition.", "conflict"
            )
        record = self.workspace.read_file(composition)
        if composition_revision is not None and composition_revision != record["revision"]:
            raise ApiError("The saved composition changed. Reopen it before attaching.", "conflict")
        document = json_object(record["text"], "Electronics composition")
        recipe = saved["recipe"]
        routine = recipe["routine"]
        routine["options"] = {**routine.get("options", {}), "control_composition": composition}
        self.workspace.validate(recipe)
        self._control_composition(document, recipe)
        if self.workspace.read_file(composition)["revision"] != record["revision"]:
            raise ApiError(
                "The composition changed while it was being derived. Reload it and attach again.",
                "conflict",
            )
        return self.workspace.write_recipe(path, recipe, revision)

    def toolchain_readiness(self, path, action="run"):
        if action not in ("run", "compile"):
            raise ApiError("Choose run or compile when checking the toolchain.")
        config = self.workspace._read_config()
        recipe = self.workspace.read_recipe(path)["recipe"]
        plan = self.workspace.validate(recipe, project_config=config)
        return check_toolchain(
            plan["recipe"], config.get("environment", {}), self.workspace.root, action
        )

    def describe_workspace(self):
        description = self.workspace.describe()
        config = json.loads(self.workspace.read_file("pulse-lab.json")["text"])
        if isinstance(config.get("default_recipe"), str):
            description["default_recipe"] = config["default_recipe"]
        return description

    def create_recipe(self, path, recipe):
        if not isinstance(path, str) or not path.endswith(".lab.json"):
            raise ApiError("Experiment recipes use the .lab.json extension")
        self.workspace.validate(recipe)
        self.workspace.create_file(
            path, json.dumps(recipe, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        return self.workspace.read_recipe(path)

    def _adapter_profile(self):
        file = self.workspace.read_file(PROJECT_FILE)
        config = json_object(file["text"], PROJECT_FILE)
        return file["revision"], config

    def hardware_adapters(self):
        revision, config = self._adapter_profile()
        adapters = {
            name: {field: adapter[field] for field in ADAPTER_FIELDS if field in adapter}
            for name, adapter in config.get("hardware_backends", {}).items()
        }
        sources = {
            name: source
            for name, adapter in adapters.items()
            if (source := hardware_adapter_source(adapter))
        }
        return {
            "revision": revision,
            "adapters": adapters,
            "sources": sources,
            "python": python_command(config.get("environment", {}), self.workspace.root),
        }

    def create_hardware_adapter_script(self, name):
        name = string(name, "Hardware adapter name")
        if not ADAPTER_NAME.fullmatch(name):
            raise ApiError(
                "Hardware adapter names must start with a letter and use letters, digits, "
                "underscores or hyphens."
            )
        template = APP_DIR / "examples" / "hardware-adapter.py"
        return self.workspace.create_file(
            f"adapters/{name}.py", template.read_text(encoding="utf-8")
        )

    def save_hardware_adapter(self, name, revision, adapter, replace=False):
        name = string(name, "Hardware adapter name")
        string(revision, "Project revision")
        adapter = mapping(adapter, "Hardware adapter")
        if type(replace) is not bool or set(adapter) - set(ADAPTER_FIELDS):
            raise ApiError("Provide the hardware adapter's command, targets and limits.")
        current, config = self._adapter_profile()
        if current != revision:
            raise ApiError(
                "The workspace profile changed. Reload hardware adapters before saving.", "conflict"
            )
        adapters = config.setdefault("hardware_backends", {})
        if (name in adapters) != replace:
            raise ApiError(
                "This adapter was added or removed. Reload hardware adapters.", "conflict"
            )
        previous = adapters.get(name, {})
        adapters[name] = {
            **{key: value for key, value in previous.items() if key not in ADAPTER_FIELDS},
            **adapter,
        }
        self.workspace.write_file(PROJECT_FILE, format_json(config), revision)
        return self.hardware_adapters()

    def check_hardware_adapter(self, name):
        name = string(name, "Hardware adapter name")
        config = self.workspace._read_config()
        adapter = config.get("hardware_backends", {}).get(name)
        if adapter is None:
            raise ApiError("Choose a saved hardware adapter.", "not_found")
        check = check_hardware_command(adapter, config.get("environment", {}))
        source = hardware_adapter_source(adapter)
        if check["status"] == "ready" and source:
            try:
                exists = self.workspace._project_path(source).is_file()
                if not exists:
                    raise WorkspaceError(
                        f"Adapter script does not exist in the workspace: {source}"
                    )
            except WorkspaceError as error:
                return {**check, "status": "missing", "field": "hardware", "message": str(error)}
            check["message"] = (
                "Found the executable and the workspace script. Device readiness is managed "
                "by the adapter."
            )
        return check

    def select_hardware_adapter(self, path, revision, name=None):
        string(revision, "Recipe revision")
        backend = (
            "simulator" if name is None else "hardware:" + string(name, "Hardware adapter name")
        )
        saved = self.workspace.read_recipe(path)
        recipe = {**saved["recipe"], "backend": backend}
        return self.workspace.write_recipe(path, recipe, revision)

    def hardware_preflight(self, path, revision):
        preflight = self.workspace.preflight(path, expected_revision=revision)
        if preflight["execution"]["mode"] != "hardware":
            raise ApiError("Choose a configured hardware backend")
        try:
            adapter_host_environment(preflight["execution"].get("host_environment", []))
        except ValueError as error:
            raise ApiError(str(error), "hardware_environment") from error
        now = time.monotonic()
        self.hardware_tickets = {
            key: record for key, record in self.hardware_tickets.items() if record["expires"] > now
        }
        if len(self.hardware_tickets) >= 64:
            raise ApiError(
                "Too many pending hardware preflights. Wait for older previews to expire."
            )
        token = uuid.uuid4().hex
        expires = 120
        recipe = preflight["recipe"]
        points = resolved_points(recipe)
        request_preview = {
            "format": "cudaq-pulse.lab.adapter-request-preview/1",
            "input_revision": preflight["input_revision"],
            "point_count": len(points),
            "request": {
                "version": 1,
                "action": "run",
                "backend": recipe["backend"],
                "target": recipe["target"],
                "shots": recipe.get("shots", 1),
                "calibration": recipe.get("calibration"),
                "routine": preflight.get("lowered_routine", recipe["routine"]),
                "point": points[0],
                "points": points[:3],
            },
            "runtime_fields": [
                "project_root",
                "artifacts_dir",
                "progress_path",
                "partial_results_path",
                "environment",
                "recipe",
            ],
        }
        self.hardware_tickets[token] = {
            "path": path,
            "revision": revision,
            "input_revision": preflight["input_revision"],
            "expires": now + expires,
        }
        return {
            **preflight,
            "approval": token,
            "expires_in_seconds": expires,
            "request_preview": request_preview,
        }

    def submit(self, path, action="run", revision=None, point_index=None, approval=None):
        if approval is None:
            return self.runs.submit(
                path, action=action, expected_revision=revision, point_index=point_index
            )
        ticket = self.hardware_tickets.pop(approval, None) if isinstance(approval, str) else None
        if (
            not ticket
            or ticket["expires"] <= time.monotonic()
            or ticket["path"] != path
            or ticket["revision"] != revision
            or action != "run"
        ):
            raise ApiError(
                "The hardware preflight expired or does not match this run", "hardware_preflight"
            )
        return self.runs.submit(
            path,
            action=action,
            expected_revision=revision,
            point_index=point_index,
            hardware_preflight=ticket["input_revision"],
        )

    def reproduce_run(self, id, input_revision):
        return self.runs.reproduce(id, input_revision)

    def export_browser_run(self, id, input_revision, index=None, sweep=False):
        return self.runs.browser_bundle(id, input_revision, index, sweep=sweep)

    def compile_source(self, path, revision, source, source_revision, text, point_index=None):
        if not isinstance(revision, str) or not revision:
            raise ApiError("Compile against a saved experiment revision.")
        return self.runs.submit(
            path,
            action="compile",
            expected_revision=revision,
            point_index=point_index,
            source_draft=(source, source_revision, text),
        )

    def read_artifact(self, id, name, index=None):
        path = self.runs.artifact(id, name, index=index)
        size = path.stat().st_size
        query = {"id": id, "name": name}
        if index is not None:
            query["index"] = index
        download = "/artifact?" + urlencode(query)
        if size > MAX_INLINE_ARTIFACT:
            return {
                "name": name,
                "text": "",
                "encoding": "download",
                "size": size,
                "downloadUrl": download,
            }
        content = path.read_bytes()
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            return {
                "name": name,
                "text": base64.b64encode(content).decode("ascii"),
                "encoding": "base64",
                "size": size,
                "downloadUrl": download,
            }
        return {
            "name": name,
            "text": text,
            "encoding": "utf-8",
            "size": size,
            "downloadUrl": download,
        }

    def analyze(
        self, id, metric="population", axis=None, method="peak", point_index=None, fixed=None
    ):
        return analyze_run(
            self.runs.get(id),
            metric=metric,
            axis=axis,
            method=method,
            point_index=point_index,
            fixed=fixed,
        )

    def propose_calibration(
        self, id, axis, parameter, metric="population", method="peak", point_index=None, fixed=None
    ):
        analysis = self.analyze(id, metric, axis, method, point_index, fixed=fixed)
        return self.calibrations.propose(id, parameter, analysis)

    def capabilities(self):
        kinds = [operation["kind"] for operation in self.visuals.catalog()["operations"]]
        return {
            "api_version": 1,
            "compiler_explorer": {"source_drafts": True, "rust_recorder_build": True},
            "routine_adapters": {
                "visual": {
                    "execution": "saved graph lowered with the selected project compiler",
                    "visual_authoring": kinds,
                    "source_editing": True,
                    "lowerings": ["rust", "python"],
                },
                "python": {
                    "execution": "project interpreter",
                    "visual_authoring": kinds,
                    "source_editing": True,
                },
                "command": {
                    "execution": "declared worker protocol",
                    "visual_authoring": [],
                    "source_editing": True,
                },
                "rust": {
                    "execution": "Cargo worker or exported Pulse IR",
                    "visual_authoring": kinds,
                    "source_editing": True,
                },
                "mlir": {
                    "execution": "versioned C ABI for compatible Pulse IR",
                    "visual_authoring": [],
                    "source_editing": True,
                },
                "packed": {
                    "execution": "versioned C ABI for supported packed schema",
                    "visual_authoring": [],
                    "source_editing": False,
                },
            },
            "analysis": ["peak", "rabi"],
            "agent": self.agent_tools(),
            "visual_program_version": 2,
            "sweep_types": ["float", "integer", "boolean", "string"],
            "sweep_spacings": ["linear", "log", "values"],
        }

    @staticmethod
    def agent_tools():
        return {
            "protocol": "MCP stdio and local JSON RPC",
            "built_in": "Scoped sweep edits",
            "external_model": "Optional MCP client",
            "capabilities": [
                "Inspect visual programs, source, and runs",
                "Prepare and validate patches",
                "Compile or simulate a pinned revision",
                "Reproduce a recorded simulation",
                "Compare results",
                "Propose calibration changes",
            ],
        }


def error_payload(error):
    code = getattr(error, "code", "invalid_request")
    return {"message": str(error), "code": str(code)}


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(
        "utf-8"
    )
