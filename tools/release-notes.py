#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Print the release notes for a version from CHANGELOG.md, or draft them.

Usage:
    python tools/release-notes.py VERSION    # e.g. 0.1.0, 0.1.0rc1, 0.1.0.post1
    python tools/release-notes.py --github VERSION
    python tools/release-notes.py draft [--since TAG] [--repo OWNER/NAME]

A final or post release takes the section ``## [VERSION] - YYYY-MM-DD``,
which must be dated. A pre-release (``X.Y.Z{a,b,rc}N``) takes the section of
the release it precedes, ``## [X.Y.Z]``, dated or ``- Unreleased``. The
section must not be empty. Exits 1 with a message otherwise, so a release is
never published with empty notes.

``--github`` prints the body of the version's GitHub release: the same notes,
or, when they are longer than GitHub accepts, how many entries each of their
headings has and a link to the whole section in CHANGELOG.md at the tag
``vVERSION``.

Pull requests do not edit CHANGELOG.md: the release owner writes a version's
section once, at release time. ``draft`` helps: it lists the pull requests
merged into main since the last release tag (``--since``, by default the
newest ``vX.Y.Z`` or ``vX.Y.Z.postN`` tag reachable from HEAD) with their
titles, numbers and authors, grouped by label into fixes, features, docs and
the rest, and leaves out pull requests opened by bots such as Dependabot. It
reads them with ``gh api`` (``gh`` must be logged in) and prints a markdown
draft to edit into entries and commit to CHANGELOG.md.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_CHANGELOG = _ROOT / "CHANGELOG.md"
_REPO = "NVIDIA/cudaq-pulse"
_HEADING = re.compile(r"^## \[(?P<version>[^\]]+)\](?:\s+-\s+(?P<date>.+?))?\s*$")
_LINK_REFERENCE = re.compile(r"^\[[^\]]+\]:\s")
# The most characters GitHub accepts in a release's body; one more is HTTP 422.
_GITHUB_BODY_LIMIT = 125_000
_RELEASE_TAG = re.compile(r"v(\d+)\.(\d+)\.(\d+)(?:\.post(\d+))?")

# The draft's groups, in order: (heading, labels that put a pull request in it,
# title prefixes that do when it has none of the groups' labels).
GROUPS = (
    ("Fixed", {"bug", "fix", "bugfix"}, ("fix ", "fix:", "fixes ")),
    ("Added", {"enhancement", "feature"}, ()),
    ("Documentation", {"documentation", "docs"}, ("docs:", "docs ")),
    ("Other", set(), ()),
)
BOTS = {"dependabot", "dependabot-preview", "github-actions", "pre-commit-ci", "renovate"}


def release_notes(version: str, changelog: str) -> str:
    base = re.sub(r"(a|b|rc)\d+$", "", version)
    prerelease = base != version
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


def github_body(version: str, changelog: str, repo: str = _REPO) -> str:
    """The body of the GitHub release of *version*: its notes, or, past
    ``_GITHUB_BODY_LIMIT``, a summary that links to them at the release's tag."""
    notes = release_notes(version, changelog)
    if len(notes) <= _GITHUB_BODY_LIMIT:
        return notes
    base = re.sub(r"(a|b|rc)\d+$", "", version)
    # The last heading of the version, as release_notes() reads it. The link
    # names its line: GitHub does not render a file this long, so the
    # heading has no anchor.
    line = max(
        number
        for number, text in enumerate(changelog.splitlines(), 1)
        if (heading := _HEADING.match(text)) and heading.group("version") == base
    )
    url = f"https://github.com/{repo}/blob/v{version}/CHANGELOG.md?plain=1#L{line}"
    counts: dict[str, int] = {}
    title = None
    for text in notes.splitlines():
        if text.startswith("### "):
            title = text.removeprefix("### ").strip()
        elif title is not None and text.startswith("- "):
            counts[title] = counts.get(title, 0) + 1
    out = [
        "The notes of this release are too long for a GitHub release. "
        f"Read them in full in [CHANGELOG.md]({url}).",
        "",
    ]
    out += [
        f"- {name}: {count} {'entry' if count == 1 else 'entries'}"
        for name, count in counts.items()
    ]
    return "\n".join(out).strip() + "\n"


def is_bot(pull: dict) -> bool:
    """Whether a pull request (as the REST API gives it) was opened by a bot."""
    user = pull.get("user") or {}
    login = str(user.get("login", "")).lower()
    return (
        user.get("type") == "Bot"
        or login.endswith("[bot]")
        or login.startswith("app/")
        or login in BOTS
    )


def group(pull: dict) -> str:
    """The heading of the draft group a pull request goes in."""
    labels = {str(label.get("name", "")).lower() for label in pull.get("labels") or ()}
    for heading, names, _ in GROUPS:
        if labels & names:
            return heading
    title = str(pull.get("title", "")).lower()
    for heading, _, prefixes in GROUPS:
        if prefixes and title.startswith(prefixes):
            return heading
    return GROUPS[-1][0]


def merged_since(pulls: list[dict], since: datetime) -> list[dict]:
    """The pull requests merged after ``since``, oldest first, bots left out,
    each once: one updated while the pages are read can be on two pages."""
    found = {
        pull["number"]: pull
        for pull in pulls
        if pull.get("merged_at")
        and datetime.fromisoformat(pull["merged_at"].replace("Z", "+00:00")) > since
        and not is_bot(pull)
    }
    return sorted(found.values(), key=lambda pull: (pull["merged_at"], pull["number"]))


def draft(pulls: list[dict], tag: str, since: datetime) -> str:
    """The markdown draft for the pull requests merged after ``since``."""
    kept = merged_since(pulls, since)
    groups: dict[str, list[str]] = {heading: [] for heading, _, _ in GROUPS}
    for pull in kept:
        title = " ".join(str(pull["title"]).split())
        author = (pull.get("user") or {}).get("login", "unknown")
        groups[group(pull)].append(f"- {title} (#{pull['number']}, @{author})")
    out = [
        f"<!-- Draft: {len(kept)} pull request(s) merged into main since {tag} "
        f"({since.date().isoformat()}). Edit into entries under the version's "
        "Keep a Changelog headings and commit to CHANGELOG.md. -->",
        "",
    ]
    for heading, lines in groups.items():
        if lines:
            out += [f"### {heading}", "", *lines, ""]
    if not kept:
        out += ["No pull requests merged since the last release.", ""]
    return "\n".join(out)


def _run(*args: str) -> str:
    return subprocess.run(args, cwd=_ROOT, check=True, capture_output=True, text=True).stdout


def last_release_tag() -> str:
    """The newest final or post release tag reachable from HEAD."""
    tags = [
        (tuple(int(part or 0) for part in match.groups()), tag)
        for tag in _run("git", "tag", "--merged", "HEAD", "--list", "v*").split()
        if (match := _RELEASE_TAG.fullmatch(tag))
    ]
    if not tags:
        raise ValueError("no release tag vX.Y.Z is reachable from HEAD: give --since TAG")
    return max(tags)[1]


def tag_date(tag: str) -> datetime:
    stamp = _run("git", "log", "-1", "--format=%cI", tag, "--").strip()
    return datetime.fromisoformat(stamp).astimezone(UTC)


def fetch_pulls(repo: str, since: datetime) -> list[dict]:
    """The closed pull requests into main updated after ``since``, newest
    first: a merged pull request was updated when it merged, so the pages
    stop at the first one updated before ``since``."""
    pulls: list[dict] = []
    page = 1
    while True:
        text = _run(
            "gh",
            "api",
            f"repos/{repo}/pulls?state=closed&base=main&sort=updated"
            f"&direction=desc&per_page=100&page={page}",
        )
        batch = json.loads(text)
        pulls += batch
        if len(batch) < 100 or any(
            datetime.fromisoformat(pull["updated_at"].replace("Z", "+00:00")) < since
            for pull in batch
        ):
            return pulls
        page += 1


def _draft_main(args: list[str]) -> int:
    values: dict[str, str] = {}
    i = 0
    while i < len(args):
        arg = args[i]
        if arg not in ("--since", "--repo"):
            print(f"error: unrecognized argument {arg!r}", file=sys.stderr)
            return 2
        if i + 1 >= len(args):
            print(f"error: {arg} needs a value", file=sys.stderr)
            return 2
        values[arg] = args[i + 1]
        i += 2
    try:
        tag = values.get("--since") or last_release_tag()
        since = tag_date(tag)
        pulls = fetch_pulls(values.get("--repo", _REPO), since)
    except subprocess.CalledProcessError as error:
        print(f"error: {' '.join(error.cmd[:2])}: {error.stderr.strip()}", file=sys.stderr)
        return 1
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    sys.stdout.write(draft(pulls, tag, since))
    return 0


def main() -> int:
    args = sys.argv[1:]
    if any(arg in ("-h", "--help") for arg in args):
        print(__doc__)
        return 0
    if args[:1] == ["draft"]:
        return _draft_main(args[1:])
    notes_for = release_notes
    if args[:1] == ["--github"]:
        notes_for = github_body
        args = args[1:]
    for arg in args:
        if arg.startswith("-"):
            print(f"error: unrecognized option {arg!r}", file=sys.stderr)
            return 2
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        notes = notes_for(args[0], _CHANGELOG.read_text())
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    sys.stdout.write(notes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
