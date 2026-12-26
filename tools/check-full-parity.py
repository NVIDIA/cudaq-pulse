#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize the full Rust parity acceptance criteria for a staging revision."""

import argparse
import runpy
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> dict:
    with path.open("rb") as source:
        return tomllib.load(source)


def summarize(
    root: Path, builder_log: Path | None, macro_log: Path | None
) -> list[tuple[str, str]]:
    checker = runpy.run_path(str(root / "tools/check-rust-parity.py"))
    docs_tool = runpy.run_path(str(root / "tools/docs-rust.py"))
    kernel_tool = runpy.run_path(str(root / "tools/check-kernel-language.py"))
    symbols = read(root / "rust/PARITY.toml")["symbols"]
    approvals = read(root / "rust/WAIVERS_APPROVED.toml")["approved"]
    kinds = Counter(row["status"] for row in symbols.values())
    option_statuses = Counter(
        option["status"] for row in symbols.values() for option in row.get("options", {}).values()
    )
    waived = [name for name, row in symbols.items() if row["status"] == "waived"]
    approved = sum(
        not checker["check_language_waiver"](name, symbols[name], approvals) for name in waived
    )
    public = checker["public_names"](root)
    inventory = checker["strict_inventory"](root, public)
    systems = root / "rust/systems_keys.toml"
    if not systems.is_file():
        systems = root / "rust/systems_subset.toml"
    keys = Counter(value for table in read(systems).values() for value in table.values())
    constructs = read(root / "rust/KERNEL_LANGUAGE.toml")["constructs"]
    opcodes = {row["value"] for row in read(root / "core/schema/packed.toml")["opcodes"]}
    done_constructs = sum(row["status"] == "done" for row in constructs.values())

    def opcode_coverage(path):
        return (
            f"{len(kernel_tool['corpus_opcodes'](path, opcodes))}/{len(opcodes)}"
            if path is not None
            else "awaiting test output"
        )

    docs = root / "docs"
    blocks = Counter(
        row["status"]
        for page in sorted(docs.rglob("*.rst"))
        if page.relative_to(docs).parts[0] not in {"api", "rust"}
        and not page.relative_to(docs).parts[0].startswith("_")
        for row in docs_tool["page_pairs"](root, page)
    )
    examples = root / "examples"
    python_examples = sorted(examples.rglob("*.py"))
    targets = read(examples / "rust/Cargo.toml").get("example", [])
    ci_examples = {
        target["path"]
        for target in targets
        if target.get("test") and (examples / "rust" / target["path"]).is_file()
    }
    relative_examples = (path.relative_to(examples) for path in python_examples)
    path_twins = sum(
        (
            path.with_name("main.rs") if path.name == "__init__.py" else path.with_suffix(".rs")
        ).as_posix()
        in ci_examples
        for path in relative_examples
    )
    display = sum(symbols.get(name, {}).get("display") == "done" for name in inventory["repr"])
    class_entries = len(inventory["errors"] & symbols.keys())
    approved_status = f"{approved}/{len(waived)} waivers meet the language evidence rule"
    known_api = public | inventory["members"] | inventory["errors"]
    missing_options = sum(
        option not in symbols.get(callable_name, {}).get("options", {})
        for name in inventory["options"]
        for callable_name, _, option in [name.rpartition(".")]
    )
    missing_display = sum("display" not in symbols.get(name, {}) for name in inventory["repr"])
    return [
        (
            "E1",
            f"{kinds['pending']} pending symbol entries, "
            f"{option_statuses['pending']} pending keyword options, {approved_status}",
        ),
        (
            "E2",
            f"{len(known_api - symbols.keys())} missing API rows, "
            f"{missing_options} missing options, {missing_display} missing Display statuses",
        ),
        ("E3", f"{keys['refused']} of {sum(keys.values())} system-reader keys refused"),
        (
            "E4",
            f"{done_constructs}/{len(constructs)} constructs, "
            f"builder {opcode_coverage(builder_log)}, macro {opcode_coverage(macro_log)}. "
            f"{len(kernel_tool['builder_authoring_files'](root))} Rust docs, examples and "
            "benchmark files reference the builder.",
        ),
        ("E5", "Full P1–P25 and consecutive nightlies require hosted CI evidence"),
        (
            "E6",
            f"{class_entries}/{len(inventory['errors'])} error classes with ledger entries. "
            "Generated mapping and raised-message coverage pending verification",
        ),
        ("E7", f"{display}/{len(inventory['repr'])} types have verified Display entries"),
        (
            "E8",
            f"{blocks['done']}/{sum(blocks.values())} paired code blocks, "
            f"{blocks['pending']} pending, {blocks['missing']} missing, {blocks['waived']} waived, "
            f"{path_twins}/{len(python_examples)} Python examples with matching Rust test targets",
        ),
        ("E9", "Python instruction-count gate requires hosted CI evidence for this revision"),
        ("E10", "Stable ABI 1.0 comparison requires built-library and release lock evidence"),
        ("E12", "Rust instruction counts, overhead and build budgets require hosted evidence"),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--builder-log", type=Path)
    parser.add_argument("--macro-log", type=Path)
    args = parser.parse_args()
    print("## Rust feature-parity audit\n")
    print("| Criterion | Evidence |")
    print("| --- | --- |")
    for criterion, evidence in summarize(args.root, args.builder_log, args.macro_log):
        print(f"| {criterion} | {evidence} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
