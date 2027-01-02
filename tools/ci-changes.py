#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Say which CI jobs a change needs, from the paths it touches.

Usage: python tools/ci-changes.py [--all | --push]

Reads the changed paths, one per line, from standard input and prints four
lines, ``native=``, ``python=``, ``docs=`` and ``console=``, each ``true`` or
``false``:

* ``native``: the change can reach the compiler, the runtime, the build or
  the workflows. Every job runs. An input of the native build is native
  wherever it sits (``NATIVE_INPUTS``, and any C or C++ source and any CMake
  file): it is looked for before the directories of the next class.
* ``python``: it can reach the Python package, its tests, the examples, the challenges, the
  benchmarks or the tools. Every job but the old-compiler builds runs.
* ``docs``: it can reach the built pages, or a file that tests read (the
  README, the changelog, the contributing guide, the license files). The
  docs build runs, and one test job limited to the tests that read them.

Each of these classes includes the ones after it, so ``native=true`` comes
with ``python=true`` and ``docs=true``. A change of none of the three (a file
of ``META``, which no test reads) needs lint alone.

* ``console``: it changes Pulse Lab's browser console (``CONSOLE``), a file
  it imports or the console job's workflow. Shared imports and the workflow
  run both the console job and the native jobs. A change of ``CONSOLE`` alone
  runs lint and the console job.

A path this file does not name is ``native``: a new directory runs every job
until someone places it. No paths at all, which is what a failed ``git diff``
gives, is ``native`` and ``console`` too. ``--all`` asks for that outright.
``--push`` classes a push to ``main`` by the paths it changes: ``native``,
``python`` and ``docs`` are ``true`` whatever they are, and ``console`` is
the paths' answer.
"""

from __future__ import annotations

import re
import sys

# Prefixes end in "/"; anything else is a whole path.
META = (
    ".github/ISSUE_TEMPLATE/",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/CODEOWNERS",
    ".github/dependabot.yml",
    ".gitattributes",
    ".gitignore",
    "CITATION.cff",
    "CODE_OF_CONDUCT.md",
    "REUSE.toml",
    "SUPPORT.md",
)
DOCS = (
    "docs/",
    "README.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "LICENSE",
    "LICENSES/",
    "NOTICE",
    "THIRD_PARTY_NOTICES",
)
# What the native build reads from the directories of PYTHON: the pinned
# MLIR toolchain and the script that fetches it, the cuDensityMat fake that
# the runtime host tests compile, and the build's configuration and the
# pinned versions of its tools (CMake, Ninja, lit, nanobind).
NATIVE_INPUTS = (
    "tools/mlir-toolchain.lock.json",
    "tools/fetch-mlir-toolchain.py",
    "tests/runtime/fake_cudensitymat/",
    "pyproject.toml",
    "uv.lock",
)
# A compiled source or a CMake file, in any directory.
NATIVE_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".td", ".cmake")
PYTHON = (
    "core/frontend/",
    "tests/",
    "examples/",
    "challenges/",
    "benchmarks/",
    "tools/",
    "pyrightconfig.json",
    ".pre-commit-config.yaml",
)
# Pulse Lab's browser console, a React and TypeScript app that only the
# console job checks.
CONSOLE = ("pulse-lab/console/",)
# The workflow and the files the console and its tests import from the
# rest of Pulse Lab. These also stay native.
CONSOLE_INPUTS = (
    ".github/workflows/pulse-lab-console.yml",
    "pulse-lab/browser-starter/devices/chevron-target.json",
    "pulse-lab/browser-starter/experiments/surface17-chevron.lab.json",
    "pulse-lab/browser-starter/routines/chevron.mlir",
    "pulse-lab/examples/starters/transmons/devices/surface17-system.json",
    "pulse-lab/pulselab/electronics.py",
    "pulse-lab/pulselab/python_provenance.py",
    "pulse-lab/tests/workspace_bundle_paths.json",
    "pulse-lab/web/charts.js",
    "pulse-lab/web/compiler-output.js",
    "pulse-lab/web/mlir-locations.d.ts",
    "pulse-lab/web/mlir-locations.js",
    "pulse-lab/web/theme.d.ts",
    "pulse-lab/web/theme.js",
    "pulse-lab/web/visual.js",
    "pulse-lab/web/waveforms.js",
)
# pythonStarters.ts imports */experiments/*-python.lab.json with import.meta.glob.
CONSOLE_RECIPE = re.compile(
    r"pulse-lab/examples/starters/[^/]+/experiments/[^/]*-python\.lab\.json"
)


def _in(path: str, names: tuple[str, ...]) -> bool:
    return any(path.startswith(name) if name.endswith("/") else path == name for name in names)


def _native_input(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return _in(path, NATIVE_INPUTS) or name == "CMakeLists.txt" or name.endswith(NATIVE_SUFFIXES)


def classify(paths: list[str]) -> dict[str, bool]:
    """The four answers for *paths*; every path counts, the widest class wins."""
    paths = [path.strip() for path in paths if path.strip()]
    native = not paths or any(
        _native_input(path) or not _in(path, META + DOCS + PYTHON + CONSOLE) for path in paths
    )
    python = native or any(_in(path, PYTHON) for path in paths)
    docs = python or any(_in(path, DOCS) for path in paths)
    console = not paths or any(
        _in(path, CONSOLE + CONSOLE_INPUTS) or CONSOLE_RECIPE.fullmatch(path) for path in paths
    )
    return {"native": native, "python": python, "docs": docs, "console": console}


def main(argv: list[str]) -> int:
    if any(arg in ("-h", "--help") for arg in argv):
        print(__doc__)
        return 0
    for arg in argv:
        if arg.startswith("-") and arg not in ("--all", "--push"):
            print(f"error: unrecognized option {arg!r}", file=sys.stderr)
            return 2
    answers = classify([] if "--all" in argv else sys.stdin.read().splitlines())
    if "--push" in argv:
        answers.update(native=True, python=True, docs=True)
    for name, value in answers.items():
        print(f"{name}={'true' if value else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
