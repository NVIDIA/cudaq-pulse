#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Say which CI jobs a change needs, from the paths it touches.

Usage: python tools/ci-changes.py [--all | --push]

Reads the changed paths, one per line, from standard input and prints four
Reads the changed paths, one per line, from standard input and prints five
lines, ``native=``, ``python=``, ``docs=``, ``rust=`` and ``console=``, each
``true`` or ``false``:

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

* ``rust``: it changes the Rust workspace (``RUST``: the crates and their
  manifests, the Rust docs, examples and benchmarks), the C API it binds,
  the packed schema it reads, the parity corpus or the Rust tools, or the
  Rust jobs' workflows (``RUST_INPUTS``, which stay native). The Rust jobs
  run. Like ``console``, it stands apart from the three: a native
  change is not a Rust change unless it is in ``RUST`` (a source of the C
  API is both), and a push to ``main`` runs the Rust jobs whatever it
  changes.

* ``console``: it changes Pulse Lab's browser console (``CONSOLE``) or the
  console job's workflow (``CONSOLE_INPUTS``). The console job runs. This
  class stands apart from the three: a native change is not a console change,
  and a change of ``CONSOLE`` alone is none of the three, so it runs lint and
  the console job.

A path this file does not name is ``native``: a new directory runs every job
until someone places it. No paths at all, which is what a failed ``git diff``
gives, is ``native``, ``rust`` and ``console`` too. ``--all`` asks for that outright.
``--push`` classes a push to ``main`` by the paths it changes: ``native``,
``python``, ``docs`` and ``rust`` are ``true`` whatever they are, and
``console`` is the paths' answer.
"""

from __future__ import annotations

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
RUST = (
    "benchmarks/rust/",
    "rust/",
    "docs/rust/",
    "examples/rust/",
    "core/capi/",
    "core/schema/",
    "tests/parity/",
    "tools/check-full-parity.py",
    "tools/check-kernel-language.py",
    "tools/check-rust-parity.py",
    "tools/gen-rust-bindings.py",
    "tools/gen-rust-builder-oracle.py",
    "tools/perf-gate-rust.py",
    "tools/rust-callgrind-baseline.py",
    "tools/check-capi-abi.py",
    "tools/docs-rust.py",
)
# The Rust jobs' own workflows, which also stay native.
RUST_INPUTS = (".github/workflows/rust.yml", ".github/workflows/rust-callgrind.yml")
# Pulse Lab's browser console, a React and TypeScript app that only the
# console job checks.
CONSOLE = ("pulse-lab/console/",)
# The console job's own workflow, which also stays native. The rest of
# Pulse Lab does not run the job, though the console imports some of it;
# the nightly Pulse Lab preview runs the console's tests with them.
CONSOLE_INPUTS = (".github/workflows/pulse-lab-console.yml",)


def _in(path: str, names: tuple[str, ...]) -> bool:
    return any(path.startswith(name) if name.endswith("/") else path == name for name in names)


def _native_input(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return _in(path, NATIVE_INPUTS) or name == "CMakeLists.txt" or name.endswith(NATIVE_SUFFIXES)


def classify(paths: list[str]) -> dict[str, bool]:
    """The five answers for *paths*; every path counts, the widest class wins."""
    paths = [path.strip() for path in paths if path.strip()]
    native = not paths or any(
        _native_input(path) or not _in(path, META + DOCS + PYTHON + RUST + CONSOLE)
        for path in paths
    )
    python = native or any(_in(path, PYTHON) for path in paths)
    docs = python or any(_in(path, DOCS) for path in paths)
    rust = not paths or any(_in(path, RUST + RUST_INPUTS) for path in paths)
    console = not paths or any(_in(path, CONSOLE + CONSOLE_INPUTS) for path in paths)
    return {"native": native, "python": python, "docs": docs, "rust": rust, "console": console}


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
        answers.update(native=True, python=True, docs=True, rust=True)
    for name, value in answers.items():
        print(f"{name}={'true' if value else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
