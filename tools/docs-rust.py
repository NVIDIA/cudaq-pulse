#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect the Rust regions and outputs paired with Python code in the docs."""

from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
import tomllib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTIVE = re.compile(r"^(?P<indent> *)\.\. (?P<name>[\w-]+)::(?:\s+(?P<argument>.*))?$")
OPTION = re.compile(r"^:([\w-]+):(?:\s*(.*))?$")
LITERAL_DIRECTIVES = {"code-block", "literalinclude", "rust-code", "rust-output", "rust-page"}
PRINT_COMMENT = re.compile(r"^\s*print(?:ln)?!\(.*\);\s*//\s*(.+)$")
REGION_NAME = re.compile(r"^[\w-]+$")
REGION_MARKER = re.compile(r"\s*// \[/?docs:[\w-]+\]\s*")
EXAMPLES_START = "# BEGIN GENERATED docs-rust examples"
EXAMPLES_END = "# END GENERATED docs-rust examples"


@dataclass
class Directive:
    line: int
    end: int
    indent: int
    name: str
    argument: str
    options: dict[str, str]
    body: str

    @property
    def classes(self) -> list[str]:
        return self.options.get("class", "").split()

    @property
    def python(self) -> bool:
        if self.name == "code-block":
            return self.argument == "python"
        return (
            self.name == "literalinclude"
            and self.options.get("language", "python" if self.argument.endswith(".py") else "")
            == "python"
        )

    @property
    def shared_output(self) -> bool:
        return self.name == "code-block" and self.argument == "text" and "output" in self.classes


def literals(lines: list[str]) -> list[Directive]:
    found = []
    line = 0
    while line < len(lines):
        match = DIRECTIVE.fullmatch(lines[line])
        if not match or match["name"] not in LITERAL_DIRECTIVES:
            line += 1
            continue
        indent = len(match["indent"])
        end = line + 1
        while end < len(lines) and (
            not lines[end].strip() or lines[end].startswith(" " * (indent + 1))
        ):
            end += 1
        contents = textwrap.dedent("\n".join(lines[line + 1 : end])).splitlines()
        options: dict[str, str] = {}
        while contents and (option := OPTION.fullmatch(contents[0])):
            options[option[1]] = option[2] or ""
            contents.pop(0)
        found.append(
            Directive(
                line,
                end,
                indent,
                match["name"],
                match["argument"] or "",
                options,
                "\n".join(contents).strip("\n"),
            )
        )
        line = end
    return found


def rust_region(root: Path, path: str, region: str, directory: str = "docs/rust") -> list[str]:
    rust = (root / directory).resolve()
    source = (rust / path).resolve()
    if not source.is_relative_to(rust) or source.suffix != ".rs":
        raise ValueError(f"Rust example must be an .rs file under {directory}: {path}")
    if not REGION_NAME.fullmatch(region):
        raise ValueError(f"invalid Rust region name {region!r}")
    lines = source.read_text(encoding="utf-8").splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip() == f"// [docs:{region}]"]
    ends = [i for i, line in enumerate(lines) if line.strip() == f"// [/docs:{region}]"]
    if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
        raise ValueError(f"{path} must have one complete region named {region!r}")
    body = lines[starts[0] + 1 : ends[0]]
    return [
        line
        for line in body
        if not line.rstrip().endswith("// docs:hide") and not REGION_MARKER.fullmatch(line)
    ]


def page_pairs(root: Path, page: Path, *, include_standalone: bool = False) -> list[dict]:
    lines = page.read_text(encoding="utf-8").expandtabs(8).splitlines()
    blocks = literals(lines)
    if any(b.name == "rust-page" and b.argument != "python-only" for b in blocks):
        raise ValueError(f"{page.relative_to(root)} has an invalid rust-page directive")
    page_waiver = next((b for b in blocks if b.name == "rust-page"), None)
    if page_waiver and not page_waiver.options.get("reason"):
        raise ValueError(f"{page.relative_to(root)} needs a Python-only page reason")
    pairs = []
    consumed = set()

    def next_sibling(i: int) -> tuple[int, Directive] | None:
        if i + 1 < len(blocks):
            left, right = blocks[i : i + 2]
            if left.indent == right.indent and not any(
                line.strip() for line in lines[left.end : right.line]
            ):
                return i + 1, right
        return None

    for i, block in enumerate(blocks):
        if block.name == "rust-code" and "standalone" in block.options:
            consumed.add(i)
            if block.argument in {"pending", "waived"}:
                raise ValueError(
                    f"{page.relative_to(root)}:{block.line + 1}: invalid standalone snippet"
                )
            region = block.options.get("region", "")
            if source := block.options.get("example-source"):
                rust_region(root, source, region, "examples/rust")
            else:
                rust_region(root, block.argument, region)
            if include_standalone:
                pair = {
                    "status": "done",
                    "file": block.argument,
                    "region": region,
                    "gpu": False,
                    "standalone": True,
                }
                output = next_sibling(i)
                if output and output[1].shared_output:
                    pair["output"] = output[1].body
                    pair["abridged"] = "abridged" in output[1].classes
                pairs.append(pair)
            continue
        if not block.python:
            continue
        prefix = f"{page.relative_to(root)}:{block.line + 1}"
        pair = {
            "page": page.relative_to(root / "docs").with_suffix("").as_posix(),
            "line": block.line + 1,
            "status": "missing",
        }
        sibling = next_sibling(i)
        if sibling and sibling[1].name == "rust-code" and "standalone" not in sibling[1].options:
            j, rust = sibling
            consumed.add(j)
            if rust.argument in {"pending", "waived"}:
                pair["status"] = rust.argument
                if rust.argument == "waived" and not rust.options.get("reason"):
                    raise ValueError(f"{prefix}: the Rust waiver needs a reason")
                if rust.argument == "waived":
                    pair["reason"] = rust.options["reason"]
                    if "waiver" in rust.options:
                        pair["waiver"] = rust.options["waiver"]
            else:
                region = rust.options.get("region", "")
                if source := rust.options.get("example-source"):
                    snippet = rust_region(root, source, region, "examples/rust")
                else:
                    snippet = rust_region(root, rust.argument, region)
                pair.update(
                    status="done", file=rust.argument, region=region, gpu="gpu" in block.classes
                )
                output = next_sibling(j)
                if output and output[1].shared_output:
                    shared = output
                    alternate = next_sibling(output[0])
                    if alternate and alternate[1].name == "rust-output":
                        output = alternate
                    else:
                        output = shared
                if output and (output[1].shared_output or output[1].name == "rust-output"):
                    output_index, shown = output
                    if shown.name == "rust-output":
                        consumed.add(output_index)
                    pair["output"] = shown.body
                    pair["abridged"] = "abridged" in shown.classes or "abridged" in shown.options
                else:
                    pair["print_comments"] = [
                        m[1] for line in snippet if (m := PRINT_COMMENT.match(line))
                    ]
        elif page_waiver:
            pair["status"] = "waived"
            pair["reason"] = page_waiver.options["reason"]
        pairs.append(pair)

    for i, block in enumerate(blocks):
        if block.name in {"rust-code", "rust-output"} and i not in consumed:
            raise ValueError(f"{page.relative_to(root)}:{block.line + 1}: dangling {block.name}")
    return pairs


def example_name(path: str) -> str:
    return Path(path).with_suffix("").as_posix().replace("/", "--")


def expected_files(root: Path, pairs: list[dict]) -> dict[Path, str]:
    examples: dict[str, dict[str, dict]] = defaultdict(dict)
    for pair in pairs:
        if pair["status"] != "done":
            continue
        path, region = pair["file"], pair["region"]
        output = {
            key: pair[key] for key in ("gpu", "output", "abridged", "print_comments") if key in pair
        }
        earlier = examples[path].setdefault(region, output)
        if earlier != output:
            raise ValueError(f"{path} region {region} has conflicting expected outputs")
    generated = {}
    for path, regions in sorted(examples.items()):
        dest = root / "docs/rust/expected" / f"{example_name(path)}.json"
        generated[dest] = (
            json.dumps({"source": path, "regions": regions}, indent=2, sort_keys=True) + "\n"
        )
    return generated


def example_manifest(manifest: Path) -> str:
    current = manifest.read_text(encoding="utf-8")
    before, found, rest = current.partition(EXAMPLES_START)
    if not found or EXAMPLES_END not in rest:
        raise ValueError(f"{manifest.name} needs the generated docs-rust examples markers")
    _, _, after = rest.partition(EXAMPLES_END)
    rust = manifest.parent
    sources = [
        *rust.glob("architecture/*.rs"),
        *rust.glob("targets/**/*.rs"),
        *rust.glob("tutorials/*.rs"),
        *rust.glob("user_guide/*.rs"),
    ]
    if (rust / "getting_started.rs").is_file():
        sources.append(rust / "getting_started.rs")
    examples = []
    for source in sorted(sources):
        relative = source.relative_to(rust).as_posix()
        examples.extend(
            [
                "",
                "[[example]]",
                f"name = {json.dumps(example_name(relative))}",
                f"path = {json.dumps(relative)}",
            ]
        )
    return "\n".join([before + EXAMPLES_START, *examples, EXAMPLES_END + after])


def report(pairs: list[dict], gates: dict[str, str]) -> None:
    by_page: dict[str, Counter[str]] = defaultdict(Counter)
    for pair in pairs:
        by_page[pair["page"]][pair["status"]] += 1
    print("## Rust documentation parity\n")
    print("| Page | Milestone | Done | Waived | Pending | Missing |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for page, row in sorted(by_page.items()):
        gate = gates.get(page, gates.get(Path(page).name, "—"))
        print(
            f"| {page} | {gate} | {row['done']} | {row['waived']} | "
            f"{row['pending']} | {row['missing']} |"
        )


def strict_gaps(pairs: list[dict], approved: dict) -> list[str]:
    problems = []
    for pair in pairs:
        location = f"docs/{pair['page']}.rst:{pair['line']}"
        status = pair["status"]
        if status in {"pending", "missing"}:
            problems.append(f"{location}: Rust block is {status}")
        elif status == "waived":
            approval = approved.get(pair.get("waiver"))
            if not isinstance(approval, str) or not approval.strip():
                problems.append(f"{location}: Rust waiver needs an approved language waiver ID")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check generated expected outputs")
    parser.add_argument("--report", action="store_true", help="print a Markdown parity report")
    parser.add_argument(
        "--strict", action="store_true", help="require full Rust documentation parity"
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument("--manifest", type=Path, help="Sphinx code_lang.json to report")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        docs = root / "docs"
        pairs = []
        for page in sorted(docs.rglob("*.rst")):
            top = page.relative_to(docs).parts[0]
            if top not in {"api", "rust"} and not top.startswith("_"):
                pairs.extend(page_pairs(root, page, include_standalone=True))
        generated = expected_files(root, pairs)
        found = set((docs / "rust/expected").glob("*.json"))
        manifest = docs / "rust/Cargo.toml"
        if manifest.is_file():
            generated[manifest] = example_manifest(manifest)
            found.add(manifest)
        shown = [pair for pair in pairs if not pair.get("standalone")]
        if args.manifest:
            content = json.loads(args.manifest.read_text(encoding="utf-8"))
            if content.get("version") != 1:
                raise ValueError("unsupported Sphinx code_lang.json version")
            shown = content["entries"]
        if args.report:
            coverage = docs / "rust/coverage.toml"
            gates = (
                tomllib.loads(coverage.read_text(encoding="utf-8")).get("pages", {})
                if coverage.is_file()
                else {}
            )
            report(shown, gates)
        version = tomllib.loads((root / "rust/Cargo.toml").read_text(encoding="utf-8"))[
            "workspace"
        ]["package"]["version"]
        stable = int(version.split(".")[0]) >= 1
        if args.check or args.strict or (args.report and stable):
            problems = [str(path.relative_to(root)) for path in sorted(found - generated.keys())]
            problems.extend(
                str(path.relative_to(root))
                for path, content in generated.items()
                if path not in found or path.read_text(encoding="utf-8") != content
            )
            if problems:
                raise ValueError("stale Rust snippet output files: " + ", ".join(problems))
            if stable and any(pair["status"] == "missing" for pair in shown):
                raise ValueError("unmarked Python code blocks remain; see --report")
            if args.strict:
                text = (root / "rust/WAIVERS_APPROVED.toml").read_text(encoding="utf-8")
                approvals = tomllib.loads(text).get("approved", {})
                if not isinstance(approvals, dict):
                    raise ValueError("WAIVERS_APPROVED.toml [approved] must be a table")
                gaps = strict_gaps(shown, approvals)
                if gaps:
                    raise ValueError("\n".join(gaps))
        elif not args.report:
            for obsolete in found - generated.keys():
                obsolete.unlink()
            for path, content in generated.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
    except (OSError, ValueError) as error:
        print(f"docs-rust: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
