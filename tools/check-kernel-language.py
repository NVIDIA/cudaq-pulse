#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the kernel-language ledger and report observed packed opcodes."""

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = re.compile(r"packed-opcodes (\S+) (\[.*\])$")
BUILDER_AUTHORING = re.compile(r"\bKernelBuilder\b|\bKernel\s*::\s*new\s*\(")


def load(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def corpus_opcodes(path: Path, valid: set[int]) -> set[int]:
    covered = set()
    cases = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        match = MARKER.search(line)
        if not match:
            continue
        case, payload = match.groups()
        if case in cases:
            raise ValueError(f"{path}: repeated opcode case {case}")
        cases.add(case)
        opcodes = json.loads(payload)
        if not isinstance(opcodes, list) or any(
            type(x) is not int or x not in valid for x in opcodes
        ):
            raise ValueError(f"{path}: malformed or unknown opcode in {case}")
        covered.update(opcodes)
    if not cases:
        raise ValueError(f"{path}: no corpus opcode records")
    return covered


def builder_authoring_files(root: Path) -> list[Path]:
    return [
        source.relative_to(root)
        for directory in ("docs/rust", "examples/rust", "rust/cudaq-pulse-bench/src")
        for source in sorted((root / directory).rglob("*.rs"))
        if BUILDER_AUTHORING.search(source.read_text(encoding="utf-8"))
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--builder-log", type=Path)
    parser.add_argument("--macro-log", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    try:
        constructs = load(args.root / "rust/KERNEL_LANGUAGE.toml")["constructs"]
        schema = load(args.root / "core/schema/packed.toml")
        opcodes = {row["value"]: row["name"] for row in schema["opcodes"]}
        pending = []
        for name, row in constructs.items():
            for field in ("source", "python", "rust"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{name}: missing {field}")
            if row.get("status") == "pending":
                pending.append(name)
            elif row.get("status") != "done" or not row.get("test"):
                raise ValueError(f"{name}: use pending or provide a passing test with done")
        print(
            f"Kernel-language constructs: {len(constructs) - len(pending)}/{len(constructs)} done"
        )
        print(f"Schema writers: {len(opcodes) - len(schema['rust_pending'])}/{len(opcodes)}")
        builder_files = builder_authoring_files(args.root)
        print(f"Rust docs, examples and benchmarks referencing the builder: {len(builder_files)}")
        if args.strict and builder_files:
            for path in builder_files:
                print(f"  {path}")
        gaps = bool(pending or builder_files)
        for kind, path in (("Builder", args.builder_log), ("Macro", args.macro_log)):
            if path is None:
                print(f"{kind} opcode coverage: awaiting a corpus log")
                gaps = True
                continue
            covered = corpus_opcodes(path, set(opcodes))
            missing = sorted(opcodes.keys() - covered)
            print(f"{kind} opcode coverage: {len(covered)}/{len(opcodes)}")
            if missing:
                print("  Missing: " + ", ".join(opcodes[code] for code in missing))
                gaps = True
        return int(args.strict and gaps)
    except (OSError, KeyError, ValueError) as error:
        print(f"kernel-language: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
