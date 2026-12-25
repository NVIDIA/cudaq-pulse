#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Print the release notes for a version from CHANGELOG.md.

Usage:
    python tools/release-notes.py VERSION    # e.g. 0.1.0, 0.1.0rc1, 0.1.0.post1

A final or post release takes the section ``## [VERSION] - YYYY-MM-DD``,
which must be dated. A pre-release (``X.Y.Z{a,b,rc}N``) takes the section of
the release it precedes, ``## [X.Y.Z]``, dated or ``- Unreleased``. The
section must not be empty. Exits 1 with a message otherwise, so a release is
never published with empty notes.

A pre-release of the top, undated section also takes the entries still in
``changelog.d/``, as ``tools/changelog.py fold`` would put them there. Any
other release with entries still in ``changelog.d/`` fails: they are in the
tagged code, so fold them into its section first.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

_CHANGELOG = Path(__file__).resolve().parents[1] / "CHANGELOG.md"
_HEADING = re.compile(r"^## \[(?P<version>[^\]]+)\](?:\s+-\s+(?P<date>.+?))?\s*$")
_LINK_REFERENCE = re.compile(r"^\[[^\]]+\]:\s")


def _changelog_tool():
    path = Path(__file__).resolve().with_name("changelog.py")
    spec = importlib.util.spec_from_file_location("changelog_tool", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def release_notes(
    version: str, changelog: str, fragments: list[tuple[str, str]] | None = None
) -> str:
    base = re.sub(r"(a|b|rc)\d+$", "", version)
    prerelease = base != version
    top = next(
        (_HEADING.match(line) for line in changelog.splitlines() if _HEADING.match(line)), None
    )
    if fragments:
        if not (
            prerelease
            and top
            and top.group("version") == base
            and top.group("date") == "Unreleased"
        ):
            names = ", ".join(name for name, _ in fragments)
            raise ValueError(
                f"changelog.d/ holds entries not folded into CHANGELOG.md ({names}): fold "
                "changelog.d/ first (python tools/changelog.py fold --date YYYY-MM-DD)"
            )
        changelog = _changelog_tool().fold(changelog, fragments)
    sections: dict[str, tuple[str | None, list[str]]] = {}
    current: list[str] | None = None
    for line in changelog.splitlines():
        heading = _HEADING.match(line)
        if heading:
            current = []
            sections[heading.group("version")] = (heading.group("date"), current)
        elif line.startswith("## "):
            current = None
        elif current is not None and not _LINK_REFERENCE.match(line):
            current.append(line)
    if base not in sections:
        raise ValueError(f"CHANGELOG.md has no '## [{base}]' section")
    date, lines = sections[base]
    if not prerelease and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date or ""):
        raise ValueError(
            f"the CHANGELOG.md section for {base} must be dated '- YYYY-MM-DD' "
            f"before {version} is released (it says {date or 'nothing'!r})"
        )
    notes = "\n".join(lines).strip()
    if not notes:
        raise ValueError(f"the CHANGELOG.md section for {base} is empty")
    return notes + "\n"


def main() -> int:
    args = sys.argv[1:]
    if any(arg in ("-h", "--help") for arg in args):
        print(__doc__)
        return 0
    for arg in args:
        if arg.startswith("-"):
            print(f"error: unrecognized option {arg!r}", file=sys.stderr)
            return 2
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        fragments = _changelog_tool().read_fragments(_CHANGELOG.parent)
        notes = release_notes(args[0], _CHANGELOG.read_text(), fragments)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    sys.stdout.write(notes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
