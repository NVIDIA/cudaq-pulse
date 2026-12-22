# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``python -m cudaq_pulse.doctor --setup-editor``: configure mypy and ruff.

Pyright-based editors need nothing (the wheel's ``__builtins__.pyi``). mypy
and ruff take no names from an installed package, so for a project that
configures them this adds the mypy plugin and the ruff builtins for the
kernel language, to the file each tool reads, shown as a diff and written
only when confirmed. Projects without a mypy or ruff configuration are left
alone.
"""

from __future__ import annotations

import difflib
import json
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from . import ops
from ._errors import _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

OPS = tuple(ops.__all__)
MYPY_PLUGIN = "cudaq_pulse.mypy_plugin"


@dataclass
class Change:
    """A file a tool's setup writes, with its old and new text."""

    tool: str
    path: Path
    old: str
    new: str

    def diff(self) -> str:
        return "".join(
            difflib.unified_diff(
                self.old.splitlines(keepends=True),
                self.new.splitlines(keepends=True),
                f"a/{self.path.name}",
                f"b/{self.path.name}",
            )
        )


class _NoTomlHeaderError(ValueError):
    """A TOML table that has no header line to put a key under."""


def _toml_list(key: str, values: list[str]) -> str:
    return f"{key} = [\n" + "".join(f'    "{v}",\n' for v in values) + "]\n"


def _merge(current: Any, wanted: list[str]) -> list[str] | None:
    """The merged list, or None when *current* already has every value."""
    if isinstance(current, str):
        current = [v.strip() for v in current.split(",") if v.strip()]
    have = list(current or [])
    missing = [v for v in wanted if v not in have]
    return [*have, *missing] if missing else None


def _toml_section_span(text: str, header: str | None) -> tuple[int, int] | None:
    """Character span of a TOML table's body (or of the root table)."""
    tables = list(re.finditer(r"^\s*\[([^\]\n]+)\][ \t]*(?:#[^\n]*)?\s*$", text, re.MULTILINE))
    if header is None:
        return (0, tables[0].start() if tables else len(text))
    for i, m in enumerate(tables):
        if ".".join(part.strip() for part in m.group(1).split(".")) == header:
            end = tables[i + 1].start() if i + 1 < len(tables) else len(text)
            return (min(m.end() + 1, len(text)), end)
    return None


def _edit_toml(text: str, header: str | None, key: str, wanted: list[str]) -> str | None:
    if text and not text.endswith("\n"):
        text += "\n"
    data = tomllib.loads(text)
    table = data
    for part in (header or "").split(".") if header else []:
        table = table.get(part, {})
    merged = _merge(table.get(key), wanted)
    if merged is None:
        return None
    span = _toml_section_span(text, header)
    if span is None:
        raise _NoTomlHeaderError(
            f"pyproject.toml defines {header} without a [{header}] header; "
            f"add {key} = {json.dumps(merged)} to it by hand"
        )
    start, end = span
    body = text[start:end]
    # An array ends at the first ] outside its strings and comments.
    assignment = re.search(
        rf'^{re.escape(key)}\s*=\s*(\[(?:"[^"\n]*"|\'[^\'\n]*\'|#[^\n]*\n|[^\]"\'#])*\]'
        rf'|"[^"\n]*"|\'[^\'\n]*\')[^\n]*\n?',
        body,
        re.MULTILINE,
    )
    if assignment is not None:
        body = body[: assignment.start()] + _toml_list(key, merged) + body[assignment.end() :]
    else:
        body = _toml_list(key, merged) + body
    new = text[:start] + body + text[end:]
    tomllib.loads(new)
    return new


def _edit_ini(text: str, section: str, key: str, wanted: list[str]) -> str | None:
    header = re.search(rf"^\[{re.escape(section)}\]\s*$", text, re.MULTILINE)
    assert header is not None
    nxt = re.search(r"^\[[^\]\n]+\]\s*$", text[header.end() :], re.MULTILINE)
    end = header.end() + nxt.start() if nxt else len(text)
    body = text[header.end() : end]
    line = re.search(rf"^{re.escape(key)}[ \t]*[=:][ \t]*(.*)$", body, re.MULTILINE)
    if line is None:
        body = f"\n{key} = {', '.join(wanted)}" + body
    else:
        # Keep comments and continuation lines in place. Append to the last
        # line of the value, which need not be the line with the key.
        parts = [line.group(1)]
        last = line.end()
        for item in re.compile(r"^.+$", re.MULTILINE).finditer(body, last):
            part = item.group()
            if not part.strip() or part.lstrip().startswith(("#", ";")):
                continue
            if not part[0].isspace():
                break
            parts.append(part.strip())
            last = item.end()
        current = "\n".join(parts).strip()
        have = [v.strip() for v in current.split(",") if v.strip()]
        missing = [v for v in wanted if v not in have]
        if not missing:
            return None
        separator = "" if not current else " " if current.endswith(",") else ", "
        body = body[:last] + separator + ", ".join(missing) + body[last:]
    return text[: header.end()] + body + text[end:]


def _has_ini_section(path: Path, section: str) -> bool:
    return (
        path.is_file()
        and re.search(rf"^\[{re.escape(section)}\]\s*$", path.read_text(), re.MULTILINE) is not None
    )


def _has_toml_table(path: Path, dotted: str) -> bool:
    if not path.is_file():
        return False
    table: Any = tomllib.loads(path.read_text())
    for part in dotted.split("."):
        if not isinstance(table, dict) or part not in table:
            return False
        table = table[part]
    return True


def _mypy_change(root: Path) -> Change | None | str:
    """The change for the mypy configuration mypy reads, in its own order."""
    for name in ("mypy.ini", ".mypy.ini"):
        path = root / name
        if _has_ini_section(path, "mypy"):
            old = path.read_text()
            new = _edit_ini(old, "mypy", "plugins", [MYPY_PLUGIN])
            return Change("mypy", path, old, new) if new else str(path)
    path = root / "pyproject.toml"
    if _has_toml_table(path, "tool.mypy"):
        old = path.read_text()
        new = _edit_toml(old, "tool.mypy", "plugins", [MYPY_PLUGIN])
        return Change("mypy", path, old, new) if new else str(path)
    path = root / "setup.cfg"
    if _has_ini_section(path, "mypy"):
        old = path.read_text()
        new = _edit_ini(old, "mypy", "plugins", [MYPY_PLUGIN])
        return Change("mypy", path, old, new) if new else str(path)
    return None


def _ruff_change(root: Path) -> Change | None | str:
    """The change for the ruff configuration ruff reads, in its own order."""
    for name in (".ruff.toml", "ruff.toml"):
        path = root / name
        if path.is_file():
            old = path.read_text()
            new = _edit_toml(old, None, "builtins", list(OPS))
            return Change("ruff", path, old, new) if new else str(path)
    path = root / "pyproject.toml"
    if _has_toml_table(path, "tool.ruff"):
        old = path.read_text()
        new = _edit_toml(old, "tool.ruff", "builtins", list(OPS))
        return Change("ruff", path, old, new) if new else str(path)
    return None


def setup_editor(
    root: Path,
    *,
    assume_yes: bool,
    out: TextIO,
    confirm: Callable[[str], bool] | None,
) -> int:
    """Show, and on confirmation write, the mypy and ruff configuration.

    *confirm* asks the user; None means nobody can answer, so nothing is
    written without *assume_yes*. Returns the process exit code: 1 when
    changes are needed but were not written.
    """

    def write(line: str) -> None:
        print(line, file=out)

    write(
        "Pylance (VS Code and VS Code-based editors), pyright and basedpyright need "
        "no setup: cudaq-pulse installs __builtins__.pyi for them."
    )
    changes: list[Change] = []
    configured = False
    by_hand = False
    for tool, find in (("mypy", _mypy_change), ("ruff", _ruff_change)):
        try:
            found = find(root)
        except _NoTomlHeaderError as e:
            configured = by_hand = True
            write(f"{tool}: {e}")
            continue
        if found is None:
            write(f"{tool}: no configuration in {root}; nothing to change.")
        elif isinstance(found, str):
            configured = True
            write(f"{tool}: {found} is already set up.")
        else:
            configured = True
            changes.append(found)
    if not changes:
        if not configured:
            write("Run this in the project directory that holds your mypy or ruff configuration.")
        return 1 if by_hand else 0
    # Merge edits to the same file (pyproject.toml configuring both tools).
    by_path: dict[Path, Change] = {}
    for change in changes:
        if change.path in by_path:
            first = by_path[change.path]
            if change.tool == "ruff":
                new = _edit_toml(first.new, "tool.ruff", "builtins", list(OPS))
            else:
                new = _edit_toml(first.new, "tool.mypy", "plugins", [MYPY_PLUGIN])
            by_path[change.path] = Change(
                f"{first.tool} and {change.tool}", change.path, first.old, new or first.new
            )
        else:
            by_path[change.path] = change
    for change in by_path.values():
        write(f"\n{change.tool}: {change.path}")
        write(change.diff().rstrip("\n"))
    if not assume_yes:
        if confirm is None:
            write("\nNothing written. Run again with --yes to write these changes.")
            return 1
        if not confirm("\nWrite these changes? [y/N] "):
            write("Nothing written.")
            return 1
    for change in by_path.values():
        change.path.write_text(change.new)
        write(f"Wrote {change.path}")
    return 1 if by_hand else 0
