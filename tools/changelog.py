#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the changelog fragments, or fold them into CHANGELOG.md.

Usage:
    python tools/changelog.py check [--base REF] [--strict]
    python tools/changelog.py fold [--date YYYY-MM-DD]

A pull request does not edit CHANGELOG.md: it adds one file per change to
``changelog.d/``, named ``<id>.<section>.md``. ``<id>`` is the pull
request's number (``1342``); a short slug in lower case, digits and hyphens
(``doctor-system-names``) stands in until the pull request has one.
``<section>`` is one of ``added``, ``changed``, ``deprecated``, ``removed``,
``fixed`` and ``security``, the ``### Added`` ... ``### Security`` headings of
CHANGELOG.md. The file holds one or more entries as CHANGELOG.md writes them:
each starts with ``- ``, its further lines are indented by two spaces, and no
line is blank. Two pull requests never write the same file, so they never
conflict. Files whose names start with ``.`` or end with ``~`` (editor
backups, ``.gitkeep``) and ``README.md`` are not fragments.

``check`` checks every fragment and exits 1 on a problem. With ``--base REF``
it also compares CHANGELOG.md with its state at the merge base of REF and
HEAD: each entry the change adds to any version's section, or moves within
the file, is reported as a warning (a GitHub annotation in Actions), and as
an error with ``--strict``. An entry reworded in place (one entry's line
replaced by one new line) is not reported, nor is an entry that folds a
fragment the same change deletes, when that fragment's text is in the new
CHANGELOG.md.

``fold`` appends each fragment's entries to its section of the top section
of CHANGELOG.md, ``## [X.Y.Z] - Unreleased``, after the entries already
there, adding a missing ``###`` heading before the next one in the Keep a
Changelog order, and deletes the fragments. Fragments fold in the order of
their ids: numbers in order, then slugs alphabetically. ``--date`` also dates
the section, as a release does (``## [X.Y.Z] - YYYY-MM-DD``); with it, the
top section may already be dated, to fold fragments merged after it was.
"""

from __future__ import annotations

import difflib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHANGELOG = "CHANGELOG.md"
FRAGMENTS = "changelog.d"
README = "README.md"
SECTIONS = ("added", "changed", "deprecated", "removed", "fixed", "security")
_NAME = re.compile(r"(?P<id>\d+|[a-z0-9]+(?:-[a-z0-9]+)*)\.(?P<section>[a-z]+)\.md")
_VERSION = re.compile(r"^## \[(?P<version>[^\]]+)\] - (?P<date>.+?)\s*$")
_ENTRY = re.compile(r"^[-*+] ")


def _is_fragment(name: str) -> bool:
    return name != README and not name.startswith(".") and not name.endswith("~")


def fragment_problems(name: str, text: str) -> list[str]:
    """What is wrong with the fragment file ``name`` holding ``text``."""
    match = _NAME.fullmatch(name)
    if not match:
        return [
            f"{FRAGMENTS}/{name}: name it <id>.<section>.md, with the pull request's number "
            "as <id> (1342.fixed.md), or a lower-case slug until it has one"
        ]
    if match.group("section") not in SECTIONS:
        return [
            f"{FRAGMENTS}/{name}: {match.group('section')!r} is not a section; "
            f"use one of {', '.join(SECTIONS)}"
        ]
    lines = text.strip("\n").splitlines()
    if not lines or not lines[0].startswith("- "):
        return [f"{FRAGMENTS}/{name}: the file must start with an entry, '- ...'"]
    return [
        f"{FRAGMENTS}/{name}:{number}: an entry starts with '- ' and its further lines "
        "are indented by two spaces, with no blank line (no headings: the file name "
        "gives the section)"
        for number, line in enumerate(lines, 1)
        if not line.strip() or not line.startswith(("- ", "  "))
    ]


def _order(name: str) -> tuple[int, int, str]:
    ident = name.split(".", 1)[0]
    return (0, int(ident), "") if ident.isdigit() else (1, 0, ident)


def read_fragments(root: Path) -> list[tuple[str, str]]:
    """The fragments in ``root/changelog.d``, as (name, text), in fold order."""
    folder = root / FRAGMENTS
    if not folder.is_dir():
        return []
    names = [path.name for path in folder.iterdir() if path.is_file() and _is_fragment(path.name)]
    return [(name, (folder / name).read_text()) for name in sorted(names, key=_order)]


def _top_section(lines: list[str]) -> tuple[int, int]:
    """The [start, end) line range of the first ``## [X.Y.Z] - ...`` section."""
    start = next((i for i, line in enumerate(lines) if _VERSION.match(line)), None)
    if start is None:
        raise ValueError(f"{CHANGELOG} has no '## [X.Y.Z] - Unreleased' section")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return start, end


def _trim(lines: list[str]) -> list[str]:
    start = next((i for i, line in enumerate(lines) if line.strip()), len(lines))
    end = next((i for i in range(len(lines), start, -1) if lines[i - 1].strip()), start)
    return lines[start:end]


def _title(section: str) -> str:
    return f"### {section.capitalize()}"


def _fold_body(body: list[str], entries: dict[str, list[str]]) -> list[str]:
    """A version's lines below its heading, with ``entries`` (section: lines)
    after each ``###`` section's own; written with one blank line around
    each heading."""
    preamble: list[str] = []
    blocks: list[tuple[str, list[str]]] = []
    for line in body:
        if line.startswith("### "):
            blocks.append((line.rstrip(), []))
        elif blocks:
            blocks[-1][1].append(line)
        else:
            preamble.append(line)
    standard = [_title(section) for section in SECTIONS]
    for section in SECTIONS:
        if not entries.get(section):
            continue
        title = _title(section)
        if title not in (heading for heading, _ in blocks):
            rank = standard.index(title)
            at = next(
                (
                    i
                    for i, (heading, _) in enumerate(blocks)
                    if heading in standard and standard.index(heading) > rank
                ),
                len(blocks),
            )
            blocks.insert(at, (title, []))
        lines = next(lines for heading, lines in blocks if heading == title)
        lines[:] = [*_trim(lines), *entries[section]]
    out = [""]
    if _trim(preamble):
        out += [*_trim(preamble), ""]
    for heading, lines in blocks:
        out += [heading, ""]
        if _trim(lines):
            out += [*_trim(lines), ""]
    return out


def fold(changelog: str, fragments: list[tuple[str, str]], date: str | None = None) -> str:
    """``changelog`` with the fragments' entries in its top section."""
    problems = [problem for name, text in fragments for problem in fragment_problems(name, text)]
    if problems:
        raise ValueError("\n".join(problems))
    if date is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise ValueError(f"--date takes YYYY-MM-DD, not {date!r}")
    lines = changelog.splitlines()
    start, end = _top_section(lines)
    heading = _VERSION.match(lines[start])
    assert heading
    if heading.group("date") != "Unreleased" and date is None:
        raise ValueError(
            f"the top section of {CHANGELOG} is '{lines[start]}': add the next "
            "'## [X.Y.Z] - Unreleased' section first, or give --date to fold into it"
        )
    entries: dict[str, list[str]] = {}
    for name, text in sorted(fragments, key=lambda fragment: _order(fragment[0])):
        entries.setdefault(name.split(".")[1], []).extend(text.strip("\n").splitlines())
    body = _fold_body(lines[start + 1 : end], entries)
    if end == len(lines) and body[-1:] == [""]:
        body = body[:-1]  # the last section: the file ends with its last line
    if date is not None:
        lines[start] = f"## [{heading.group('version')}] - {date}"
    return "\n".join([*lines[: start + 1], *body, *lines[end:]]) + "\n"


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout


def _entries(changelog: str) -> list[tuple[int, str]]:
    """The entry lines (1-based number, text) of every version's section."""
    found = []
    inside = False
    for number, line in enumerate(changelog.splitlines(), 1):
        if line.startswith("## "):
            inside = line.startswith("## [")
        elif inside and _ENTRY.match(line):
            found.append((number, line.rstrip()))
    return found


def direct_entries(root: Path, base: str) -> list[tuple[int, str]]:
    """The entries the change since ``base`` writes into CHANGELOG.md itself:
    (line number in the working tree, line). An entry reworded in place, and
    one that folds a fragment the change deletes, are not counted."""
    merge_base = _git(root, "merge-base", base, "HEAD").strip()
    try:
        before = _git(root, "show", f"{merge_base}:{CHANGELOG}")
    except subprocess.CalledProcessError:
        before = ""
    after = (root / CHANGELOG).read_text()
    old = [line for _, line in _entries(before)]
    new = _entries(after)
    added: list[tuple[int, str]] = []
    matcher = difflib.SequenceMatcher(None, old, [line for _, line in new], autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "insert":
            added += new[j1:j2]
        elif tag == "replace":
            # One line replaced by one line is a rewording; the rest are new.
            added += new[j1 + (i2 - i1) : j2]
    deleted = _git(
        root, "diff", "--name-only", "--no-renames", "--diff-filter=D", merge_base, "--", FRAGMENTS
    ).split()
    folded: list[str] = []
    for path in deleted:
        if not _is_fragment(Path(path).name):
            continue
        text = _git(root, "show", f"{merge_base}:{path}").strip("\n")
        if text and text in after:
            folded += [line.rstrip() for line in text.splitlines() if _ENTRY.match(line)]
    reported = []
    for number, line in added:
        if line in folded:
            folded.remove(line)
        else:
            reported.append((number, line))
    return reported


def check(root: Path, base: str | None, strict: bool) -> int:
    problems = [
        problem for name, text in read_fragments(root) for problem in fragment_problems(name, text)
    ]
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    status = 1 if problems else 0
    if base is None:
        return status
    try:
        added = direct_entries(root, base)
    except subprocess.CalledProcessError as error:
        print(f"error: git: {error.stderr.strip()}", file=sys.stderr)
        return 1
    kind = "error" if strict else "warning"
    actions = os.environ.get("GITHUB_ACTIONS") == "true"
    for number, line in added:
        message = (
            f"a new entry in {CHANGELOG}: put it in {FRAGMENTS}/<id>.<section>.md "
            "instead (CONTRIBUTING.md, Changelog)"
        )
        if actions:
            print(f"::{kind} file={CHANGELOG},line={number},title=changelog entry::{message}")
        else:
            print(f"{kind}: {CHANGELOG}:{number}: {message}: {line[:60]}", file=sys.stderr)
    return 1 if strict and added else status


def write_fold(root: Path, date: str | None) -> int:
    """Fold ``root``'s fragments into its CHANGELOG.md and delete them. The
    new CHANGELOG.md is written aside first and takes the old one's place
    only once every fragment is deleted, so a failure never folds twice."""
    fragments = read_fragments(root)
    changelog = root / CHANGELOG
    text = fold(changelog.read_text(), fragments, date)
    aside = changelog.with_name(f".{CHANGELOG}.fold")
    aside.write_text(text)
    for name, _ in fragments:
        (root / FRAGMENTS / name).unlink()
    os.replace(aside, changelog)
    return len(fragments)


def main() -> int:
    args = sys.argv[1:]
    if any(arg in ("-h", "--help") for arg in args):
        print(__doc__)
        return 0
    options = {"--base": True, "--strict": False, "--date": True}
    values: dict[str, str | None] = {}
    positional = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg.startswith("-"):
            if arg not in options:
                print(f"error: unrecognized option {arg!r}", file=sys.stderr)
                return 2
            if options[arg]:
                if i + 1 >= len(args):
                    print(f"error: {arg} needs a value", file=sys.stderr)
                    return 2
                values[arg] = args[i + 1]
                i += 1
            else:
                values[arg] = None
        else:
            positional.append(arg)
        i += 1
    if positional == ["check"] and "--date" not in values:
        return check(ROOT, values.get("--base"), "--strict" in values)
    if positional == ["fold"] and not {"--base", "--strict"} & values.keys():
        try:
            count = write_fold(ROOT, values.get("--date"))
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        print(f"folded {count} fragment(s) into {CHANGELOG}")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
