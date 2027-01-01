#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the shared C library's exports against the checked-in ABI."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_CAPI = _ROOT / "core/capi"
_HEADER = _CAPI / "include/cudaq-pulse-c/cudaq_pulse.h"
_TESTS = _ROOT / "test/CAPI"
_COVERAGE_DEBT = _TESTS / "uncalled.exports"


def find_version(text: str, pattern: str, field: str) -> int:
    match = re.search(pattern.format(field=field), text, re.MULTILINE)
    if match is None:
        raise ValueError(f"missing {field}")
    value = int(match[1])
    if value > 0xFFFF:
        raise ValueError(f"{field} must fit in 16 bits")
    return value


def read_lock(text: str) -> tuple[int, set[str]]:
    minor = find_version(text, r"^# {field} = ([0-9]+)$", "CQP_ABI_MINOR")
    return minor, read_names(text)


def read_names(text: str) -> set[str]:
    symbols = [
        entry for line in text.splitlines() if (entry := line.strip()) and not entry.startswith("#")
    ]
    if any(re.fullmatch(r"cqp_[a-z0-9_]+", symbol) is None for symbol in symbols):
        raise ValueError("the symbol lock must contain only cqp_* names")
    if symbols != sorted(set(symbols)):
        raise ValueError("the symbol lock must contain sorted, unique names")
    return set(symbols)


def exported_symbols(library: Path) -> set[str]:
    if sys.platform == "darwin":
        command = ["nm", "-gUj", str(library)]
    else:
        command = ["nm", "-D", "--defined-only", "-j", str(library)]
    output = subprocess.check_output(command, text=True)
    names = [line.strip() for line in output.splitlines() if line.strip()]
    if sys.platform == "darwin":
        names = [name.removeprefix("_") for name in names]
    return set(names)


def previous_file(base: str, path: Path) -> str | None:
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}"],
        cwd=_ROOT,
        text=True,
    ).strip()
    relative = path.relative_to(_ROOT).as_posix()
    found = subprocess.check_output(
        ["git", "ls-tree", "--name-only", commit, "--", relative],
        cwd=_ROOT,
        text=True,
    )
    if not found:
        return None
    return subprocess.check_output(["git", "show", f"{commit}:{relative}"], cwd=_ROOT, text=True)


def c_test_calls() -> set[str]:
    # Exclude comments and literals, which commonly contain fixture names or
    # serialized program text. Only lit test sources supply C call coverage.
    non_code = re.compile(r"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""", re.S)
    calls: set[str] = set()
    for path in _TESTS.rglob("*.c"):
        source = path.read_text(encoding="utf-8")
        if re.search(r"^\s*//\s*RUN:", source, re.M):
            calls.update(re.findall(r"\b(cqp_[a-z0-9_]+)\s*\(", non_code.sub(" ", source)))
    return calls


def check_c_tests(exports: set[str], base: str | None, require_complete: bool) -> None:
    uncalled = exports - c_test_calls()
    if require_complete and uncalled:
        raise ValueError("C test calls are missing for " + ", ".join(sorted(uncalled)))
    debt = read_names(_COVERAGE_DEBT.read_text(encoding="utf-8"))
    if base and (previous := previous_file(base, _COVERAGE_DEBT)) is not None:
        if added := debt - read_names(previous):
            raise ValueError("C test coverage debt grew for " + ", ".join(sorted(added)))
    if missing := uncalled - debt:
        raise ValueError("C test calls are missing for " + ", ".join(sorted(missing)))
    if covered := debt - uncalled:
        raise ValueError("remove obsolete C test debt for " + ", ".join(sorted(covered)))
    print(f"Direct C test calls cover {len(exports) - len(uncalled)}/{len(exports)} exports")


def check(library: Path, base: str | None, require_c_tests: bool = False) -> None:
    header = _HEADER.read_text()
    major = find_version(header, r"^#define {field} ([0-9]+)$", "CQP_ABI_MAJOR")
    minor = find_version(header, r"^#define {field} ([0-9]+)$", "CQP_ABI_MINOR")
    lock = _CAPI / "abi" / f"cqp-{major}.symbols"
    locked_minor, locked = read_lock(lock.read_text())
    if locked_minor != minor:
        raise ValueError(f"ABI minor {minor} does not match {lock.name} minor {locked_minor}")

    actual = exported_symbols(library)
    if actual != locked:
        problems = []
        if missing := locked - actual:
            problems.append("missing exports " + ", ".join(sorted(missing)))
        if added := actual - locked:
            problems.append("untracked exports " + ", ".join(sorted(added)))
        raise ValueError("; ".join(problems))

    if base and (previous := previous_file(base, lock)) is not None:
        prior_minor, prior_symbols = read_lock(previous)
        if removed := prior_symbols - locked:
            raise ValueError(f"ABI {major} removes symbols " + ", ".join(sorted(removed)))
        if minor < prior_minor:
            raise ValueError(f"ABI minor went backwards from {prior_minor} to {minor}")
        if locked - prior_symbols and minor == prior_minor:
            raise ValueError(f"new ABI {major} exports need a minor version bump")

    print(f"ABI {major}.{minor} matches {len(actual)} exports")
    check_c_tests(actual, base, require_c_tests)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--base", help="Git revision to compare the symbol lock against")
    parser.add_argument(
        "--require-c-tests", action="store_true", help="require a C test call for every export"
    )
    args = parser.parse_args()
    try:
        check(args.library.resolve(), args.base, args.require_c_tests)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"C API ABI check failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
