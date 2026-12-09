# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Visuals page has a card for every animated and interactive figure of the docs.

An animated figure moves by itself: a ``pulse-visual``, a ``step-figure``, a
``toy-flow`` or a ``memory-gauge``. An interactive figure changes only when
the reader picks: a ``choose-figure``, or the waveform explorer (its
``pulse-waveform-explorer`` element). ``docs/visuals.rst`` has one card per
figure, the interactive ones under its "Interactive figures" heading and the
animated ones under the others. A card links, with ``:link-type: ref``, the
label written just above the heading, or the rubric, that the figure follows;
a section with two figures has two cards.

Every card shows its figure's still, in both themes, with a ``themed-thumbnail``:
the scene's still of a ``pulse-visual``, ``<scene>.svg`` next to its JSON; the
key still of a ``step-figure`` or a ``choose-figure``; the ``:fallback:`` of a
``toy-flow``, or else ``<scene>.svg`` next to its JSON; for a ``memory-gauge``,
``<json stem>-<first row>.svg`` next to its JSON; and for the waveform explorer
the ``themed-figure`` it replaces (``:figclass: pwe-fallback``). The figure
scripts draw the stills that no page shows, and each still has a title, the
card's alt text, and a description. None of this needs a build, and the build
warns of a card whose label is on no page.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path, PurePosixPath

import pytest

_DOCS = Path(__file__).resolve().parents[1] / "docs"
_PAGE = _DOCS / "visuals.rst"
_ANIMATED = ("pulse-visual", "step-figure", "toy-flow", "memory-gauge")
_INTERACTIVE = ("choose-figure",)
_EXPLORER = 'class="pulse-waveform-explorer"'
_INTERACTIVE_GROUP = "Interactive figures"

pytestmark = pytest.mark.skipif(not _PAGE.is_file(), reason="needs the source tree's docs/")

_DIRECTIVE = re.compile(rf"^\s*\.\. ({'|'.join(_ANIMATED + _INTERACTIVE)}):: (\S+)\s*$")
_LABEL = re.compile(r"^\.\. _([\w-]+):\s*$")
_UNDERLINE = re.compile(r"^([=\-~^\"'`+*#])\1+$")
_RUBRIC = re.compile(r"^\.\. rubric:: ")
_CARD = re.compile(r"^(\s*)\.\. grid-item-card:: (.+)$")
_THUMBNAIL = re.compile(r"^\s*\.\. themed-thumbnail:: (\S+)\s*$")
_THEMED = re.compile(r"^\s*\.\. themed-figure:: (\S+)\s*$")
_SVG = "{http://www.w3.org/2000/svg}"


def _heading(lines: list[str], i: int) -> bool:
    """Whether line *i* is a section title: unindented text over its underline."""
    title = lines[i]
    return (
        i + 1 < len(lines)
        and bool(title.strip())
        and not title[0].isspace()
        and not title.startswith("..")
        and bool(_UNDERLINE.match(lines[i + 1]))
        and len(lines[i + 1]) >= len(title.rstrip())
    )


def _label_above(lines: list[str], i: int) -> str | None:
    """The label just above line *i*, past blank lines."""
    k = i - 1
    while k >= 0 and not lines[k].strip():
        k -= 1
    m = _LABEL.match(lines[k]) if k >= 0 else None
    return m[1] if m else None


def _options(lines: list[str], i: int) -> dict[str, str]:
    """The options of the directive on line *i*."""
    found = {}
    for line in lines[i + 1 :]:
        m = re.match(r"\s+:([\w-]+):\s*(.*)$", line)
        if not m:
            break
        found[m[1]] = m[2].strip()
    return found


def _still(page: Path, kind: str, argument: str, options: dict[str, str]) -> Path:
    """The still that stands for the figure."""
    path = PurePosixPath(argument)
    if kind == "step-figure":
        key = int(options.get("key", options["steps"]))
        name = path.with_name(f"{path.stem}-step{key:02d}{path.suffix}")
    elif kind == "choose-figure":
        key = int(options.get("key", 1))
        name = path.with_name(f"{path.stem}-choice{key:02d}{path.suffix}")
    elif kind == "toy-flow" and "fallback" in options:
        name = PurePosixPath(options["fallback"])
    elif kind in ("pulse-visual", "toy-flow"):
        name = path.with_name(f"{options['scene']}.svg")
    else:
        name = path.with_name(f"{path.stem}-{options['rows'].split()[0]}.svg")
    return (page.parent / name).resolve()


def _explorer_still(page: Path, lines: list[str], i: int) -> Path | None:
    """The themed-figure that the waveform explorer on line *i* replaces."""
    for k in range(i + 1, len(lines)):
        m = _THEMED.match(lines[k])
        if m and "pwe-fallback" in _options(lines, k).get("figclass", ""):
            return (page.parent / m[1]).resolve()
    return None


def _figures() -> list[tuple[str, str, str | None, Path | None]]:
    """(where, kind, label of its section or rubric, still) of each figure the page lists."""
    found = []
    for page in sorted(_DOCS.rglob("*.rst")):
        if page == _PAGE:
            continue
        lines = page.read_text().splitlines()
        anchor = None
        for i, line in enumerate(lines):
            if _heading(lines, i) or _RUBRIC.match(line):
                anchor = i
            label = _label_above(lines, anchor) if anchor is not None else None
            m = _DIRECTIVE.match(line)
            where = f"{page.relative_to(_DOCS)}:{i + 1}"
            if m:
                kind = "interactive" if m[1] in _INTERACTIVE else "animated"
                still = _still(page, m[1], m[2], _options(lines, i))
                found.append((f"{where} ({m[1]})", kind, label, still))
            elif _EXPLORER in line:
                still = _explorer_still(page, lines, i)
                found.append((f"{where} (waveform explorer)", "interactive", label, still))
    return found


def _cards() -> list[tuple[str, str, dict[str, str], Path | None]]:
    """(title, kind of its group, options, thumbnail) of each card of the Visuals page."""
    lines = _PAGE.read_text().splitlines()
    cards, group = [], None
    for i, line in enumerate(lines):
        if _heading(lines, i):
            group = line.strip()
        m = _CARD.match(line)
        if not m:
            continue
        indent, thumbnail = len(m[1]), None
        for inner in lines[i + 1 :]:
            if inner.strip() and len(inner) - len(inner.lstrip()) <= indent:
                break
            t = _THUMBNAIL.match(inner)
            if t:
                thumbnail = (_PAGE.parent / t[1]).resolve()
        kind = "interactive" if group == _INTERACTIVE_GROUP else "animated"
        cards.append((m[2].strip(), kind, _options(lines, i), thumbnail))
    return cards


def _labels() -> set[str]:
    return {
        m[1]
        for page in _DOCS.rglob("*.rst")
        for line in page.read_text().splitlines()
        if (m := _LABEL.match(line))
    }


def test_there_are_figures_of_both_kinds_and_cards():
    kinds = Counter(kind for _, kind, _, _ in _figures())
    assert kinds["animated"] >= 10 and kinds["interactive"] >= 5, kinds
    assert len(_cards()) == sum(kinds.values())


def test_each_figure_has_a_label_on_its_section():
    unlabelled = [where for where, _, label, _ in _figures() if label is None]
    assert not unlabelled, (
        "write a label (.. _page-section:) above the heading of the section of "
        f"each of these, and a card for it on docs/visuals.rst: {unlabelled}"
    )


def test_each_figure_has_a_card_in_its_group_and_each_card_a_figure():
    figures = Counter((label, kind) for _, kind, label, _ in _figures() if label)
    cards = Counter((options.get("link"), kind) for _, kind, options, _ in _cards())
    assert figures - cards == Counter(), (
        f"(section, kind) of figures with no card in their group: {figures - cards}"
    )
    assert cards - figures == Counter(), (
        f"(link, group) of cards with no figure of that kind there: {cards - figures}"
    )


def test_each_card_links_a_label_by_ref_and_is_named_by_its_title():
    labels = _labels()
    for title, _, options, _ in _cards():
        assert options.get("link-type") == "ref", f"{title}: link a label, with :link-type: ref"
        assert options.get("link") in labels, (
            f"{title}: no page has the label {options.get('link')}"
        )
        assert options.get("link-alt") == title, f"{title}: its :link-alt: is not its title"


def test_each_card_shows_the_still_of_a_figure_of_its_section_in_both_themes():
    stills: dict[str, list[Path]] = {}
    for where, _, label, still in _figures():
        assert still is not None and still.is_file(), f"{where} has no still: {still}"
        stills.setdefault(label or "", []).append(still)
    for title, _, options, thumbnail in _cards():
        assert thumbnail is not None, f"{title}: the card has no themed-thumbnail"
        assert thumbnail in stills.get(options.get("link", ""), []), (
            f"{title}: {thumbnail.name} is not the still of a figure of its section"
        )
        dark = thumbnail.with_name(f"{thumbnail.stem}-dark{thumbnail.suffix}")
        for svg in (thumbnail, dark):
            assert svg.is_file(), f"{title}: {svg.name} is missing"
            root = ET.parse(svg).getroot()
            for part in ("title", "desc"):
                element = root.find(f"{_SVG}{part}")
                assert element is not None and (element.text or "").strip(), (
                    f"{svg.name} has no {part}"
                )
    shown = Counter(t for _, _, _, t in _cards())
    assert all(n == 1 for n in shown.values()), "a still is on two cards"


def test_the_visuals_page_is_in_the_reference_table_of_contents():
    index = (_DOCS / "index.rst").read_text()
    reference = index.split(":caption: Reference", 1)[1].split("\n\n\n", 1)[0]
    assert re.search(r"^\s+visuals$", reference, re.M), "index.rst lists no visuals under Reference"
