# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MCP stdio tools for a local Pulse Lab service."""

import json
import sys

from . import __version__
from .client import ClientError

STRING = {"type": "string"}
INTEGER = {"type": "integer", "minimum": 0}
OBJECT = {"type": "object"}
REVISION = {
    "type": "string",
    "description": "Exact revision returned by the corresponding read tool",
}


def tool(method, description, properties=None, required=(), *, mutates=False):
    return {
        "name": f"pulse_lab_{method}",
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties or {},
            "required": list(required),
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": not mutates, "openWorldHint": False},
    }


TOOLS = [
    tool(
        "workspace", "Describe the attached Pulse Lab workspace and declared execution environment."
    ),
    tool("capabilities", "List source adapters, visual operations and lab capabilities."),
    tool("list_files", "List files available in the current project."),
    tool("read_file", "Read a project source file and its revision.", {"path": STRING}, ("path",)),
    tool("list_recipes", "List experiment recipes in the current project."),
    tool("read_recipe", "Read an experiment recipe and its revision.", {"path": STRING}, ("path",)),
    tool(
        "visual_catalog",
        "List the available visual program operations, channels, and typed fields.",
    ),
    tool("list_visuals", "List saved visual programs."),
    tool(
        "read_visual",
        "Read a saved visual program and its exact revision.",
        {"path": STRING},
        ("path",),
    ),
    tool(
        "read_run_visual",
        "Read the visual program captured for a historical run.",
        {"id": STRING},
        ("id",),
    ),
    tool(
        "generate_visual",
        "Inspect Python or Pulse MLIR from a visual program without writing a file.",
        {
            "language": {"enum": ["python", "mlir"]},
            "program": OBJECT,
            "graph_path": STRING,
            "recipe_path": STRING,
        },
        ("language", "program"),
    ),
    tool(
        "validate",
        "Validate a recipe and show its sweep shape.",
        {"path": STRING, "recipe": OBJECT},
    ),
    tool("list_runs", "List runs and their state."),
    tool("get_run", "Read run results and artifact references.", {"id": STRING}, ("id",)),
    tool(
        "get_point",
        "Inspect one run point, including resolved parameters and selected schedule.",
        {"id": STRING, "index": INTEGER},
        ("id", "index"),
    ),
    tool(
        "read_artifact",
        "Read a named run artifact. Pass index to read an artifact from a sweep point.",
        {"id": STRING, "name": STRING, "index": INTEGER},
        ("id", "name"),
    ),
    tool(
        "read_snapshot_file",
        "Read the exact source saved with a run.",
        {"id": STRING, "path": STRING},
        ("id", "path"),
    ),
    tool(
        "compare_runs",
        "Compare completed runs at matching resolved coordinates.",
        {"first": STRING, "second": STRING},
        ("first", "second"),
    ),
    tool(
        "analyze_run",
        "Find a metric peak or fit a Rabi amplitude slice.",
        {
            "id": STRING,
            "axis": STRING,
            "metric": STRING,
            "method": {"enum": ["peak", "rabi"]},
            "point_index": INTEGER,
        },
        ("id",),
    ),
    tool(
        "agent_prepare",
        "Prepare a reviewable recipe diff against the specified revision.",
        {"path": STRING, "revision": REVISION, "recipe": OBJECT, "summary": STRING},
        ("path", "revision", "recipe"),
        mutates=True,
    ),
    tool(
        "agent_prepare_source",
        "Prepare a reviewable patch for an existing routine source file.",
        {"path": STRING, "revision": REVISION, "text": STRING, "summary": STRING},
        ("path", "revision", "text"),
        mutates=True,
    ),
    tool(
        "agent_prepare_visual",
        "Propose a reviewable change to a saved visual program.",
        {"path": STRING, "revision": REVISION, "program": OBJECT, "summary": STRING},
        ("path", "revision", "program"),
        mutates=True,
    ),
    tool(
        "agent_status",
        "Read a prepared change, including its diff and preflight details.",
        {"id": STRING},
        ("id",),
    ),
    tool(
        "agent_apply",
        "Apply a reviewed change only at its original revision. This does not start a run.",
        {"id": STRING},
        ("id",),
        mutates=True,
    ),
    tool(
        "submit",
        "Compile or simulate a pinned recipe revision. Returns a job ID for status checks.",
        {
            "path": STRING,
            "revision": REVISION,
            "action": {"enum": ["compile", "run"]},
            "point_index": INTEGER,
        },
        ("path", "revision", "action"),
        mutates=True,
    ),
    tool(
        "reproduce_run",
        (
            "Start a new simulation from the inputs of a finished simulation job. Returns a new "
            "job ID."
        ),
        {"id": STRING, "input_revision": REVISION},
        ("id", "input_revision"),
        mutates=True,
    ),
    tool("cancel_run", "Cancel a queued or running job.", {"id": STRING}, ("id",), mutates=True),
    tool(
        "propose_calibration",
        "Record a calibration proposal based on an analyzed run.",
        {
            "id": STRING,
            "axis": STRING,
            "parameter": STRING,
            "metric": STRING,
            "method": {"enum": ["peak", "rabi"]},
            "point_index": INTEGER,
        },
        ("id", "axis", "parameter"),
        mutates=True,
    ),
]
TOOL_MAP = {entry["name"]: entry for entry in TOOLS}
PROPOSAL_TOOLS = {
    "pulse_lab_agent_prepare",
    "pulse_lab_agent_prepare_source",
    "pulse_lab_agent_prepare_visual",
    "pulse_lab_agent_status",
}
PROTOCOLS = {"2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"}


def _error(id, code, message):
    return {"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}}


def dispatch(request, client):
    if (
        not isinstance(request, dict)
        or request.get("jsonrpc") != "2.0"
        or not isinstance(request.get("method"), str)
    ):
        return _error(None, -32600, "Invalid JSON-RPC request")
    id, method = request.get("id"), request["method"]
    if "id" not in request:
        return None
    params = request.get("params", {})
    if not isinstance(params, dict):
        return _error(id, -32602, "Expected object parameters")
    if method == "initialize":
        desired = params.get("protocolVersion")
        result = {
            "protocolVersion": desired
            if isinstance(desired, str) and desired in PROTOCOLS
            else "2025-06-18",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "cudaq-pulse-lab", "version": __version__},
            "instructions": (
                "Inspect a recipe and its revision before editing. Present the proposed diff "
                "and run effects. Recipe edits and simulation are separate actions."
            ),
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments", {})
        if not isinstance(name, str) or name not in TOOL_MAP or not isinstance(arguments, dict):
            return _error(id, -32602, "Unknown tool or invalid arguments")
        schema = TOOL_MAP[name]["inputSchema"]
        if set(arguments) - set(schema["properties"]) or set(schema["required"]) - set(arguments):
            return _error(id, -32602, "Arguments do not match the tool schema")
        try:
            data = client.call(name.removeprefix("pulse_lab_"), arguments)
            if name in PROPOSAL_TOOLS:
                data = {**data, "review_url": client.proposal_review_url(data)}
            result = {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}]}
        except ClientError as exc:
            result = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
    else:
        return _error(id, -32601, "Method not found")
    return {"jsonrpc": "2.0", "id": id, "result": result}


def bridge(client):
    for line in sys.stdin:
        try:
            request = json.loads(line)
        except ValueError:
            reply = _error(None, -32700, "Parse error")
        else:
            reply = dispatch(request, client)
        if reply is not None:
            print(json.dumps(reply, ensure_ascii=False), flush=True)
