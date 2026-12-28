# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command-line interface to Pulse Lab."""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from .client import Client, ClientError

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "http://127.0.0.1:8765"
TERMINAL = {"succeeded", "failed", "cancelled", "interrupted"}


def parser():
    result = argparse.ArgumentParser(
        prog="python -m pulselab", description="CUDA-Q Pulse Lab workspace and experiment tools"
    )
    result.add_argument("--url", default=os.environ.get("PULSE_LAB_URL", DEFAULT_URL))
    result.add_argument(
        "--workspace",
        default=os.environ.get("PULSE_LAB_WORKSPACE"),
        help="Workspace ID for a shared Pulse Lab server",
    )
    commands = result.add_subparsers(dest="command", required=True)
    start = commands.add_parser("serve", help="Open a local project or start the workspace hub")
    start.add_argument("project", nargs="?", type=Path, help="Optional default project directory")
    start.add_argument(
        "--state",
        type=Path,
        help="State directory, required when starting without a default project",
    )
    start.add_argument("--port", type=int, default=8765)
    start.add_argument(
        "--starter-profile",
        type=Path,
        default=os.environ.get("PULSE_LAB_STARTER_PROFILE") or None,
        help="Pulse Lab profile supplying toolchain paths for new starter workspaces",
    )
    start.add_argument("--open", action="store_true", help="Open the browser after starting")
    init = commands.add_parser(
        "example", help="Copy the bundled Rabi example into an editable project"
    )
    init.add_argument("destination", type=Path)
    init.add_argument("--capi", type=Path, help="Path to libcudaq_pulse_c")
    init.add_argument("--rust-capi", type=Path, help="Path to the Rust SDK's libcudaq_pulse_c")
    init.add_argument("--python", type=Path, help="Python interpreter with CUDA-Q Pulse installed")
    init.add_argument(
        "--rust-crate", type=Path, help="Checkout directory containing the cudaq-pulse Cargo.toml"
    )
    init.add_argument("--cargo", type=Path, help="Cargo executable for the Rust project profile")
    init.add_argument(
        "--cargo-home", type=Path, help="Cargo dependency cache for the Rust project profile"
    )
    init.add_argument(
        "--cargo-target-dir", type=Path, help="Optional reusable Rust build directory"
    )
    emit = commands.add_parser(
        "visual-emit", help="Generate editable source from a local visual program"
    )
    emit.add_argument("path", type=Path)
    emit.add_argument("--language", choices=("python", "rust", "mlir"), required=True)
    emit.add_argument(
        "--target-profile",
        type=Path,
        help="Captured CUDA-Q Pulse profile for calibrated Pulse MLIR",
    )
    emit.add_argument(
        "--metadata",
        action="store_true",
        help="Write JSON with source, bindings, and operation ranges",
    )
    setup = commands.add_parser("init", help="Add a Lab profile to an existing project directory")
    setup.add_argument("project", type=Path)
    setup.add_argument("--name")
    setup.add_argument("--python", type=Path)
    setup.add_argument("--capi", type=Path)
    setup.add_argument("--rust-capi", type=Path, help="Path to the Rust SDK's libcudaq_pulse_c")
    for operation in ("compile", "run"):
        task = commands.add_parser(
            operation, help=f"{operation.capitalize()} a recipe on the running lab service"
        )
        task.add_argument("path")
        task.add_argument("--detach", action="store_true")
        if operation == "compile":
            task.add_argument("--point", type=int, default=0)
    detail = commands.add_parser("get-run", help="Read an existing run")
    detail.add_argument("id")
    detail.add_argument("--point", type=int)
    commands.add_parser("list-runs", help="List stored runs")
    cancel = commands.add_parser("cancel", help="Cancel an active run")
    cancel.add_argument("id")
    rpc = commands.add_parser("api", help="Call a JSON API method directly")
    rpc.add_argument("method")
    rpc.add_argument("params", nargs="?", default="{}")
    commands.add_parser("mcp", help="Provide Pulse Lab tools over MCP stdio")
    return result


def create_example(destination, capi=None, **profile):
    if destination.exists():
        raise ValueError(f"Destination already exists: {destination}")
    if capi is not None and not capi.resolve().is_file():
        raise ValueError(f"C ABI library does not exist: {capi}")
    environment = {
        key: str(value.absolute()) for key, value in profile.items() if value is not None
    }
    if capi is not None:
        environment["capi_library"] = str(capi.resolve())
    shutil.copytree(ROOT / "examples" / "transmon", destination)
    shutil.copyfile(ROOT / "native" / "rabi.mlir", destination / "routines" / "rabi.mlir")
    rust = ROOT / "native" / "rust-example"
    shutil.copyfile(rust / "chevron.rs", destination / "routines" / "rabi.rs")
    shutil.copyfile(rust / "active_reset.rs", destination / "routines" / "active_reset.rs")
    shutil.copyfile(rust / "target.json", destination / "routines" / "transmon-target.json")
    if environment:
        config_file = destination / "pulse-lab.json"
        config = json.loads(config_file.read_text(encoding="utf-8"))
        config["environment"].update(environment)
        config_file.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return {"project": str(destination.resolve()), "recipe": "experiments/rabi.lab.json"}


def execute(args):
    if args.command == "serve":
        from .server import serve

        if args.project is None and args.state is None:
            raise ValueError("Use --state to choose where Pulse Lab stores the workspace registry.")
        state = args.state if args.state is not None else args.project / ".pulse-lab"
        serve(
            args.project,
            state,
            args.port,
            open_browser=args.open,
            starter_profile=args.starter_profile,
        )
        return None
    if args.command == "example":
        return create_example(
            args.destination,
            args.capi,
            python=args.python,
            rust_capi_library=args.rust_capi,
            rust_crate=args.rust_crate,
            cargo=args.cargo,
            cargo_home=args.cargo_home,
            cargo_target_dir=args.cargo_target_dir,
        )
    if args.command == "visual-emit":
        from .visual_execution import calibrated_options
        from .visual_workspace import VisualWorkspace, parse_visual

        program = parse_visual(args.path.read_text(encoding="utf-8"))
        options = (
            calibrated_options({}, args.target_profile.read_bytes())
            if args.target_profile
            else None
        )
        generated = VisualWorkspace.generate(args.language, program, target_options=options)
        if args.metadata:
            return generated
        print(generated["text"], end="")
        return None
    if args.command == "init":
        project = args.project.resolve(strict=True)
        if not project.is_dir():
            raise ValueError("Choose an existing project directory")
        path = project / "pulse-lab.json"
        environment = {}
        if args.python is not None:
            environment["python"] = str(args.python.absolute())
        if args.capi is not None:
            environment["capi_library"] = str(args.capi.absolute())
        if args.rust_capi is not None:
            environment["rust_capi_library"] = str(args.rust_capi.absolute())
        with path.open("x", encoding="utf-8") as file:
            json.dump(
                {"version": 1, "name": args.name or project.name, "environment": environment},
                file,
                indent=2,
            )
            file.write("\n")
        return {"project": str(project), "profile": str(path)}
    client = Client(args.url, workspace=args.workspace)
    if args.command == "mcp":
        from .mcp import bridge

        bridge(client)
        return None
    if args.command in {"compile", "run"}:
        recipe = client.call("read_recipe", {"path": args.path})
        params = {"path": args.path, "action": args.command, "revision": recipe["revision"]}
        if args.command == "compile":
            params["point_index"] = args.point
        run = client.call("submit", params)
        if args.detach:
            return run
        print(f"{args.command} {run['id']}", file=sys.stderr)
        while run["status"] not in TERMINAL:
            time.sleep(0.25)
            run = client.call("get_run", {"id": run["id"]})
        if run["status"] != "succeeded":
            raise ClientError(
                f"Run {run['id']} {run['status']}: {run.get('error', '')}", run["status"]
            )
        return run
    if args.command == "get-run":
        return (
            client.call("get_run", {"id": args.id})
            if args.point is None
            else client.call("get_point", {"id": args.id, "index": args.point})
        )
    if args.command == "list-runs":
        return client.call("list_runs")
    if args.command == "cancel":
        return client.call("cancel_run", {"id": args.id})
    return client.call(args.method, json.loads(args.params))


def main():
    args = parser().parse_args()
    try:
        result = execute(args)
        if result is not None:
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except (ValueError, LookupError, OSError) as error:
        print(f"Pulse Lab: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
