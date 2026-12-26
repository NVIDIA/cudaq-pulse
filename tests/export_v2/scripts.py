# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the source-tree documentation and example scripts that request format /2."""

from __future__ import annotations

import argparse
import ast
import os
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .plugin import GOLDENS, install

ROOT = Path(__file__).resolve().parents[2]


def exports_v2(path):
    names = {"export", "export_to_controller"}
    tree = ast.parse(path.read_text(encoding="utf-8"), path)
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        name = getattr(call.func, "attr", getattr(call.func, "id", None))
        if name in names and any(
            arg.arg == "version" and isinstance(arg.value, ast.Constant) and arg.value.value == 2
            for arg in call.keywords
        ):
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "compare"))
    parser.add_argument("--goldens", type=Path, default=GOLDENS)
    parser.add_argument("--script", type=Path)
    args = parser.parse_args()
    if args.script is not None:
        finish = install(args.mode, args.goldens)
        try:
            sys.path.insert(0, str(args.script.parent))
            runpy.run_path(str(args.script), run_name="__main__")
        finally:
            finish()
        return

    scripts = [
        path
        for root in (ROOT / "docs", ROOT / "examples")
        for path in sorted(root.rglob("*.py"))
        if exports_v2(path)
    ]
    if not scripts:
        raise SystemExit("no format /2 documentation or example scripts found")
    env = {**os.environ, "MPLBACKEND": "Agg"}
    env.pop("CUDAQ_PULSE_QUANTUM_SYSTEM", None)
    env["PYTHONPATH"] = os.pathsep.join(
        str(Path(entry).resolve()) for entry in (str(ROOT), *sys.path) if entry
    )
    for script in scripts:
        print(script.relative_to(ROOT), flush=True)
        with TemporaryDirectory() as cwd:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tests.export_v2.scripts",
                    args.mode,
                    "--goldens",
                    str(args.goldens.resolve()),
                    "--script",
                    str(script),
                ],
                cwd=cwd,
                env={**env, "PULSE_FIGURES_DIR": cwd},
                check=True,
            )


if __name__ == "__main__":
    main()
