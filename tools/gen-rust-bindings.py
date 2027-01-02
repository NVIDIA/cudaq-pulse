#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the Rust C ABI bindings or check their native layouts."""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUST = ROOT / "rust"
HEADER = ROOT / "core/capi/include/cudaq-pulse-c/cudaq_pulse.h"
BINDINGS = RUST / "cudaq-pulse-sys/src/bindings.rs"
COUNTED = BINDINGS.with_name("counted.rs")
BINDGEN_VERSION = "0.72.1"
# Bindgen appends an underscore when a C field is a Rust keyword.
C_FIELD_NAMES = {("cqp_detail_expression", "type_"): "type"}
LICENSE = """\
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
"""


def generate() -> str:
    bindgen = shutil.which("bindgen")
    if not bindgen or subprocess.check_output([bindgen, "--version"], text=True).strip() != (
        f"bindgen {BINDGEN_VERSION}"
    ):
        raise ValueError(
            f"install bindgen with cargo install bindgen-cli --version {BINDGEN_VERSION} --locked"
        )
    with (RUST / "Cargo.toml").open("rb") as manifest:
        rust_target = tomllib.load(manifest)["workspace"]["package"]["rust-version"]
    bindings = subprocess.check_output(
        [
            bindgen,
            str(HEADER),
            "--allowlist-function",
            "^cqp_.*",
            "--allowlist-type",
            "^cqp_.*",
            "--allowlist-var",
            "^CQP_.*",
            "--no-prepend-enum-name",
            "--no-doc-comments",
            "--no-layout-tests",
            "--rust-target",
            rust_target,
            "--rust-edition",
            "2024",
            "--",
            "-x",
            "c",
            "-std=c11",
            # Use Clang's own standard headers and a consistent 64-bit C layout.
            "-ffreestanding",
            "--target=x86_64-unknown-linux-gnu",
        ],
        cwd=RUST,
        env={**os.environ, "RUST_LOG": "error"},
        text=True,
    )
    return LICENSE + "\n" + bindings


def counted_bindings(bindings: str) -> str:
    declarations = re.findall(r'^unsafe extern "C" \{\n(.*?)\n\}', bindings, re.M | re.S)
    if not declarations:
        raise ValueError("no C API declarations were generated")
    return (
        LICENSE
        + "\n// Automatically generated from bindings.rs by tools/gen-rust-bindings.py.\n\n"
        + "pub use super::bindings::*;\n\n"
        + "counted_functions! {\n"
        + "\n".join(declarations)
        + "\n}\n"
    )


def record_fields(bindings: str) -> dict[str, dict[str, str]]:
    structs = re.findall(r"^pub struct (cqp_\w+) \{\n(.*?)^\}$", bindings, re.M | re.S)
    layouts = {}
    for name, body in structs:
        # Bindgen emits zero-sized placeholders for incomplete C handle types.
        if body.strip() == "_unused: [u8; 0],":
            continue
        fields = {
            field: field_type.rstrip(",")
            for field, field_type in re.findall(r"^    pub (\w+): ?([^\n]*)$", body, re.M)
        }
        if not fields:
            raise ValueError(f"no public fields found for {name} in {BINDINGS.name}")
        layouts[name] = fields
    if not layouts:
        raise ValueError(f"no concrete C ABI records found in {BINDINGS.name}")
    return layouts


def fixed_records(bindings: str, records: dict[str, dict[str, str]]) -> set[str]:
    fixed = {name for name, fields in records.items() if next(iter(fields)) != "size"}
    for record, fields in records.items():
        for field, field_type in fields.items():
            # The schedule option is a single separately sized record, not a row.
            if (record, field) == ("cqp_kernel_definition_options", "schedule"):
                continue
            field_type = field_type.removeprefix("*const ").removeprefix("*mut ")
            array = re.fullmatch(r"\[(cqp_\w+);[^\]]+\]", field_type)
            if array:
                field_type = array[1]
            if field_type in records:
                fixed.add(field_type)
    for args, result in re.findall(
        r"pub fn cqp_\w+\((.*?)\)\s*(?:->\s*(cqp_\w+))?\s*;", bindings, re.S
    ):
        fixed.update(name for name in re.findall(r"\w+: (cqp_\w+)", args) if name in records)
        fixed.update(
            name
            for name in re.findall(r"\w+: \*(?:const|mut) (cqp_\w+),\s*\w+: usize\b", args)
            if name in records
        )
        if result in records:
            fixed.add(result)
    return fixed


def native_c_layout(source: str, include: Path, work: Path, label: str) -> str:
    c_file, probe = work / f"{label}.c", work / label
    c_file.write_text(source, encoding="utf-8")
    subprocess.run(
        [
            *shlex.split(os.environ.get("CC") or "cc"),
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-I",
            str(include),
            str(c_file),
            "-o",
            str(probe),
        ],
        check=True,
    )
    return subprocess.check_output([str(probe)], text=True)


def compare_stable_layouts(
    baseline: str, current: str, records: dict[str, dict[str, str]], fixed: set[str]
) -> None:
    def rows(report: str) -> dict[str, dict[str, int]]:
        return {
            name: {key: int(value) for key, value in (field.split("=") for field in values)}
            for name, *values in (line.split() for line in report.splitlines())
        }

    before, after = rows(baseline), rows(current)
    for record, fields in records.items():
        old = before[record]
        new = after.get(record)
        if new is None or new["align"] != old["align"] or new["size"] < old["size"]:
            raise ValueError(f"stable record {record} was removed, realigned, or shrunk")
        for field in fields:
            name = f"{record}.{field}"
            if before[name] != after.get(name):
                raise ValueError(f"stable field {name} changed layout")
        added = [row for row in after if row.startswith(f"{record}.") and row not in before]
        if record in fixed and (old != new or added):
            raise ValueError(f"fixed ABI record {record} changed its layout")
        if any(after[row]["offset"] < old["size"] for row in added):
            raise ValueError(f"new fields of {record} overlap the released prefix")


def abi_version(header: str) -> tuple[int, int]:
    """The ``CQP_ABI_MAJOR`` and ``CQP_ABI_MINOR`` of a public header."""
    version = []
    for field in ("MAJOR", "MINOR"):
        match = re.search(rf"^#define CQP_ABI_{field} (\d+)$", header, re.M)
        if not match:
            raise ValueError(f"CQP_ABI_{field} is missing from the public header")
        version.append(int(match[1]))
    return version[0], version[1]


def header_records(headers: str) -> dict[str, set[str]]:
    """The field names of each ``typedef struct { ... } cqp_name;`` in *headers*."""
    text = re.sub(r"/\*.*?\*/|//[^\n]*", " ", headers, flags=re.S)
    records = {}
    for body, name in re.findall(r"typedef\s+struct\s*\w*\s*\{([^{}]*)\}\s*(cqp_\w+)\s*;", text):
        fields = set()
        for declaration in body.split(";"):
            declaration = re.sub(r"\[[^\]]*\]", "", declaration).strip()
            if not declaration:
                continue
            first, *more = declaration.split(",")
            fields.add(re.findall(r"\w+", first)[-1])
            fields.update(re.findall(r"\w+", part)[-1] for part in more)
        records[name] = fields
    return records


def layout_changes(baseline: str, current: str) -> list[str]:
    """The records whose size, alignment or field layout differs."""

    def rows(report: str) -> dict[str, str]:
        return {line.split()[0]: line for line in report.splitlines()}

    before, after = rows(baseline), rows(current)
    return sorted({name.split(".")[0] for name, row in before.items() if after.get(name) != row})


def check_stable_baseline(baseline: str, current: str, work: Path) -> None:
    """Compare the layouts with those at *baseline*, normally ``main``.

    From ABI 1.0 a record keeps its released layout, or its released prefix,
    for the whole major. Before 1.0 each minor is its own ABI: a layout may
    change, but only with a higher minor than the baseline's.
    """
    target_major, target_minor = abi_version(HEADER.read_text(encoding="utf-8"))
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{baseline}^{{commit}}"],
        cwd=ROOT,
        text=True,
    ).strip()

    def at_baseline(path: str) -> str:
        return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT, text=True)

    base_major, base_minor = abi_version(at_baseline(str(HEADER.relative_to(ROOT))))
    if base_major != target_major:
        print(f"Skipped layout comparison across C ABI majors ({base_major} and {target_major})")
        return
    include = work / "baseline-include"
    headers = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", commit, "--", "core/capi/include"],
        cwd=ROOT,
        text=True,
    ).splitlines()
    texts = []
    for path in headers:
        destination = include / Path(path).relative_to("core/capi/include")
        destination.parent.mkdir(parents=True, exist_ok=True)
        texts.append(at_baseline(path))
        destination.write_text(texts[-1], encoding="utf-8")
    binding_path = str(BINDINGS.relative_to(ROOT))
    if subprocess.check_output(
        ["git", "ls-tree", "--name-only", commit, "--", binding_path], cwd=ROOT, text=True
    ):
        bindings = at_baseline(binding_path)
        records = record_fields(bindings)
    else:
        # A baseline without Rust bindings (main before the Rust frontend):
        # compare the records and fields its headers already have.
        bindings = BINDINGS.read_text(encoding="utf-8")
        present = header_records("\n".join(texts))
        records = {
            name: {
                field: kind
                for field, kind in fields.items()
                if C_FIELD_NAMES.get((name, field), field) in present[name]
            }
            for name, fields in record_fields(bindings).items()
            if name in present
        }
    fixed = fixed_records(bindings, records)
    c_source, _ = layout_sources(records)
    old = native_c_layout(c_source, include, work, "baseline-layout")
    if target_major == 0:
        changed = layout_changes(old, current)
        described = f"{len(changed)} of {len(records)} records changed layout from {baseline}"
        if changed and target_minor <= base_minor:
            raise ValueError(
                f"{described} ({', '.join(changed)}) at the same C ABI 0.{target_minor}; "
                "raise CQP_ABI_MINOR"
            )
        print(f"{described} (C ABI 0.{base_minor} to 0.{target_minor})")
        return
    compare_stable_layouts(old, current, records, fixed)
    print(f"Preserved {len(fixed)} fixed layouts and {len(records) - len(fixed)} stable prefixes")


def layout_sources(layouts: dict[str, dict[str, str]]) -> tuple[str, str]:
    c = [
        "#include <cudaq-pulse-c/cudaq_pulse.h>",
        "#include <stddef.h>",
        "#include <stdio.h>",
        "int main(void) {",
    ]
    rust = [
        "#[allow(dead_code, non_camel_case_types, non_snake_case, non_upper_case_globals)]",
        f"#[path = {json.dumps(str(BINDINGS), ensure_ascii=False)}]",
        "mod bindings;",
        "use std::mem::{align_of, offset_of, size_of};",
        "fn field_size<S, T>(_: fn(&S) -> &T) -> usize { size_of::<T>() }",
        "fn main() {",
    ]
    for name, fields in layouts.items():
        c.append(f'  printf("{name} size=%zu align=%zu\\n", sizeof({name}), _Alignof({name}));')
        rust.append(
            f'    println!("{name} size={{}} align={{}}", '
            f"size_of::<bindings::{name}>(), align_of::<bindings::{name}>());"
        )
        for field in fields:
            c_field = C_FIELD_NAMES.get((name, field), field)
            c.append(
                f'  printf("{name}.{field} offset=%zu size=%zu\\n", '
                f"offsetof({name}, {c_field}), sizeof((({name} *)0)->{c_field}));"
            )
            rust.append(
                f'    println!("{name}.{field} offset={{}} size={{}}", '
                f"offset_of!(bindings::{name}, {field}), "
                f"field_size(|value: &bindings::{name}| &value.{field}));"
            )
    c.extend(("  return 0;", "}"))
    rust.append("}")
    return "\n".join(c) + "\n", "\n".join(rust) + "\n"


def check_layouts(baseline: str | None = None) -> None:
    layouts = record_fields(BINDINGS.read_text(encoding="utf-8"))
    c_source, rust_source = layout_sources(layouts)
    with tempfile.TemporaryDirectory(prefix="cqp-abi-layout-") as work:
        temp = Path(work)
        rust_file = temp / "layout.rs"
        rust_file.write_text(rust_source, encoding="utf-8")
        rust_probe = temp / "layout-rust"
        c_layout = native_c_layout(c_source, HEADER.parent.parent, temp, "layout-c")
        subprocess.run(
            [
                os.environ.get("RUSTC") or "rustc",
                "--edition=2024",
                "-Dwarnings",
                str(rust_file),
                "-o",
                str(rust_probe),
            ],
            cwd=RUST,
            check=True,
        )
        rust_layout = subprocess.check_output([str(rust_probe)], text=True)
        if c_layout != rust_layout:
            diff = difflib.unified_diff(
                c_layout.splitlines(keepends=True),
                rust_layout.splitlines(keepends=True),
                fromfile="C compiler",
                tofile="Rust bindings",
            )
            raise ValueError("ABI layouts differ\n" + "".join(diff))
        if baseline:
            check_stable_baseline(baseline, c_layout, temp)
    print(f"Compared {len(layouts)} C ABI structs and {sum(map(len, layouts.values()))} fields")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare without rewriting the file")
    mode.add_argument(
        "--check-layouts",
        action="store_true",
        help="compare checked-in Rust layouts with native C compiler layouts",
    )
    parser.add_argument(
        "--baseline", help="compare against the layouts at this Git ref, normally main"
    )
    args = parser.parse_args()
    if args.baseline and not args.check_layouts:
        parser.error("--baseline requires --check-layouts")
    try:
        if args.check_layouts:
            check_layouts(args.baseline)
            return 0
        bindings = generate()
        for path, expected in ((BINDINGS, bindings), (COUNTED, counted_bindings(bindings))):
            if not args.check:
                path.write_text(expected, encoding="utf-8")
            elif not path.is_file() or path.read_text(encoding="utf-8") != expected:
                raise ValueError(f"{path.name} differs. Run python tools/gen-rust-bindings.py")
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"gen-rust-bindings: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
