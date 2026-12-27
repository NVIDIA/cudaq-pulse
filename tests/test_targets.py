# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every target has the same pages, and every page sits in one place.

``docs/targets/<target>/`` holds one target: ``index.rst``, which lists the
target's pages, tutorials and examples; ``target.rst``, the target page;
one page per shipped system; ``status.inc``, the one table of what runs
today, which the target page and the status page include;
``figures/target.py``, which draws the target page's figures; and
``tutorials/``, the tutorials that are about the target's device alone. Its
index's table of contents holds the target page and the system pages, and
nothing else; the index links each tutorial, and the table of contents of
its use case's page under ``docs/tutorials/by_use_case/`` lists it, so it
sits in the navigation under Tutorials; the index links every
example of the folders of ``examples/`` it names; and a test of ``tests/``
runs the target page's code. A new target is a new folder of the same form,
a line in the table of contents of ``docs/targets/index.rst`` and a card
there under the target's title. A target in development that has no shipped
system yet says so on its index and has no system page, and one with no
use-case tutorial yet is named in ``_NO_TUTORIAL_YET``.

A use-case tutorial of ``docs/tutorials/`` shows a step's code for each
target that runs it, in a tab of a ``tab-set`` with ``:sync-group: target``.
A tab's ``:sync:`` is its target's id, the folder's name with ``-`` for
``_`` (``cat-qubits``), and its label is the title of the target's index.
The page's first tab-set picks the target and holds no code: it comes
before the page's "What you'll learn", after the same sentences on every
page, and each of its tabs links the target page and ends with the
target's script. Each later
tab-set is a step, and each of its tabs holds code that runs. Every target
has a tab on at least one use-case tutorial, and its index links each page
it has a tab on with ``?target=<id>``, which opens the page on that tab.

No page of the docs is listed in two tables of contents, so each has one
place in the navigation. The targets' index is listed in the table of
contents of ``docs/simulation/index.rst``, and Simulation in Learn's, so the
targets sit in the navigation under Learn > Simulation.
"""

from __future__ import annotations

import importlib.util
import re
from collections import Counter
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_DOCS = _ROOT / "docs"
_TARGETS = _DOCS / "targets"
_FOLDERS = sorted(p.parent for p in _TARGETS.glob("*/index.rst"))
# Targets in development with no tab on a use-case tutorial yet.
_NO_TUTORIAL_YET: set[str] = set()
_NO_SYSTEM = "It has no shipped system yet."

pytestmark = pytest.mark.skipif(not _TARGETS.is_dir(), reason="needs the source tree's docs/")


def _toctree(page: Path) -> list[str]:
    """The entries of every ``toctree`` of *page*, as docnames from the docs' root."""
    entries, inside = [], False
    for line in page.read_text().splitlines():
        if re.match(r"\s*\.\. toctree::", line):
            inside = True
            continue
        if inside:
            if line.strip() and not line.startswith((" ", "\t")):
                inside = False
                continue
            entry = line.strip()
            if entry and not entry.startswith(":"):
                entry = re.sub(r"^.*<(.+)>$", r"\1", entry)
                if entry.startswith("/"):
                    name = entry[1:]
                else:
                    folder = page.parent.relative_to(_DOCS)
                    name = (folder / entry).as_posix()
                entries.append(_normal(name))
    return entries


def _normal(name: str) -> str:
    parts: list[str] = []
    for part in name.split("/"):
        if part == "..":
            parts.pop()
        elif part not in ("", "."):
            parts.append(part)
    return "/".join(parts)


def _docname(page: Path) -> str:
    return page.relative_to(_DOCS).with_suffix("").as_posix()


def _links(page: Path) -> set[str]:
    """The pages *page* links with ``:doc:`` or a card's ``:link:``, as docnames."""
    text = page.read_text()
    found = re.findall(r":doc:`(?:[^`<]*<)?([^`<>]+)>?`", text)
    found += re.findall(r":link: (\S+)\s*\n\s*:link-type: doc", text)
    folder = page.parent.relative_to(_DOCS)
    return {_normal(f[1:] if f.startswith("/") else (folder / f).as_posix()) for f in found}


def _target_id(folder: Path) -> str:
    """The ``:sync:`` id of the target of *folder*: its name, with ``-`` for ``_``."""
    return folder.name.replace("_", "-")


def _tutorial_test():
    test = _ROOT / "tests" / "test_tutorials.py"
    spec = importlib.util.spec_from_file_location("_tutorial_pages", test)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tabbed_pages() -> list[Path]:
    """The use-case tutorials with a tab for each target."""
    tests = _tutorial_test()
    return [
        page
        for page in sorted((_DOCS / "tutorials").glob("*.rst"))
        if ":orphan:" not in page.read_text() and tests.targets(page)
    ]


def _title(page: Path) -> str:
    """The title of *page*: the first line underlined with ``=``."""
    lines = page.read_text().splitlines()
    for line, under in zip(lines, lines[1:], strict=False):
        if line.strip() and under.startswith("=") and set(under.strip()) == {"="}:
            return line.strip()
    raise AssertionError(f"{page} has no title")


def test_there_are_targets_and_the_targets_page_lists_each():
    assert len(_FOLDERS) >= 2
    listed = _toctree(_TARGETS / "index.rst")
    assert sorted(listed) == [_docname(folder / "index.rst") for folder in _FOLDERS]


def test_the_targets_page_has_a_card_for_each_target_under_its_title():
    text = (_TARGETS / "index.rst").read_text()
    card = r"\.\. grid-item-card:: ([^\n]+)\n\s+:link: (\S+)\n"
    cards = {link: title.strip() for title, link in re.findall(card, text)}
    for folder in _FOLDERS:
        link = f"{folder.name}/index"
        assert link in cards, f"docs/targets/index.rst has no card for {folder.name}"
        assert cards[link] == _title(folder / "index.rst"), (
            f"the card of {folder.name} says {cards[link]!r}, its page "
            f"{_title(folder / 'index.rst')!r}"
        )


@pytest.mark.parametrize("folder", _FOLDERS, ids=lambda p: p.name)
def test_a_target_has_every_part(folder):
    for part in ("index.rst", "target.rst", "status.inc", "figures/target.py"):
        assert (folder / part).is_file(), f"{folder.name} has no {part}"
    systems = [p for p in folder.glob("*.rst") if p.name not in ("index.rst", "target.rst")]
    without = _NO_SYSTEM in " ".join((folder / "index.rst").read_text().split())
    assert bool(systems) != without, (
        f"{folder.name} has no page for a shipped system"
        if not systems
        else f"{folder.name}/index.rst says it has no shipped system, but has a page for one"
    )


@pytest.mark.parametrize("folder", _FOLDERS, ids=lambda p: p.name)
def test_the_index_lists_the_target_and_its_systems_and_nothing_else(folder):
    pages = {_docname(p) for p in folder.glob("*.rst") if p.name != "index.rst"}
    listed = _toctree(folder / "index.rst")
    assert listed[0] == _docname(folder / "target.rst"), "the target page comes first"
    assert sorted(listed) == sorted(pages)


@pytest.mark.parametrize("folder", _FOLDERS, ids=lambda p: p.name)
def test_each_tutorial_of_a_target_is_found_by_its_use_case(folder):
    index = _links(folder / "index.rst")
    for tutorial in sorted((folder / "tutorials").glob("*.rst")):
        if ":orphan:" in tutorial.read_text():  # A redirect to a shared tutorial.
            continue
        name = _docname(tutorial)
        use_cases = [
            page.name
            for page in (_DOCS / "tutorials" / "by_use_case").glob("*.rst")
            if name in _links(page)
        ]
        assert use_cases, f"{tutorial.name} is under no use case"
        listed = [p for p in use_cases if name in _toctree(_DOCS / "tutorials" / "by_use_case" / p)]
        assert listed, (
            f"{tutorial.name}: no use case of {use_cases} lists it in its table of contents"
        )
        assert name in _links(_DOCS / "tutorials" / "index.rst"), tutorial.name
        assert name in index, f"{folder.name}/index.rst does not link {tutorial.name}"


@pytest.mark.parametrize("folder", _FOLDERS, ids=lambda p: p.name)
def test_the_table_of_what_runs_today_is_on_the_target_page_and_the_status_page(folder):
    table = (folder / "status.inc").resolve()
    for page in (folder / "target.rst", _DOCS / "status.rst"):
        included = re.findall(r"^\.\. include:: (\S+)$", page.read_text(), flags=re.M)
        assert table in {(page.parent / name).resolve() for name in included}, page.name
    text = table.read_text()
    assert "list-table" in text


@pytest.mark.parametrize("folder", _FOLDERS, ids=lambda p: p.name)
def test_the_index_links_every_example_of_its_folders(folder):
    linked = set(re.findall(r":example:`([^`<>]+\.py)`", (folder / "index.rst").read_text()))
    folders = {Path(name).parent for name in linked}
    assert folders and Path(".") not in folders, "the index names no folder of examples/"
    for examples in folders:
        every = {f"{examples}/{p.name}" for p in (_ROOT / "examples" / examples).glob("*.py")}
        assert every <= linked, f"{folder.name}: not linked: {sorted(every - linked)}"


def test_no_page_is_in_two_tables_of_contents():
    counts = Counter(name for page in _DOCS.rglob("*.rst") for name in _toctree(page))
    twice = sorted(name for name, n in counts.items() if n > 1)
    assert twice == []


def test_the_targets_are_listed_under_simulation_and_simulation_in_learn():
    assert "targets/index" in _toctree(_DOCS / "simulation" / "index.rst")
    assert "simulation/index" in _toctree(_DOCS / "index.rst")
    assert "targets/index" not in _toctree(_DOCS / "index.rst")


@pytest.mark.parametrize("folder", _FOLDERS, ids=lambda p: p.name)
def test_a_test_runs_the_target_page(folder):
    # A page test names the target's folder and runs its pages' code blocks.
    named = (f'"targets" / "{folder.name}"', f"targets/{folder.name}/")
    tests = [
        path.name
        for path in (_ROOT / "tests").glob("test_*.py")
        if path.name != "test_targets.py"
        and any(name in path.read_text() for name in named)
        and "code_blocks(" in path.read_text()
    ]
    assert tests, f"no test under tests/ runs the code of {folder.name}/target.rst"


@pytest.mark.parametrize("folder", _FOLDERS, ids=lambda p: p.name)
def test_a_target_has_a_tab_on_a_use_case_tutorial(folder):
    tests = _tutorial_test()
    pages = [page.name for page in _tabbed_pages() if _target_id(folder) in tests.targets(page)]
    if folder.name in _NO_TUTORIAL_YET:
        assert not pages, f"{folder.name} has a tab now: take it out of _NO_TUTORIAL_YET"
        return
    assert pages, f"no tutorial of docs/tutorials/ has a tab for {folder.name}"


def test_each_tab_is_a_known_target_under_its_title():
    tests = _tutorial_test()
    titles = {_target_id(folder): _title(folder / "index.rst") for folder in _FOLDERS}
    pages = _tabbed_pages()
    assert pages, "no tutorial has a tab for each target"
    for page in pages:
        for _, label, sync in tests.tabs(page):
            assert sync in titles, f"{page.name}: the tab {label!r} is for no target ({sync!r})"
            assert label == titles[sync], f"{page.name}: the tab of {sync} says {label!r}"


def test_the_first_tab_set_picks_the_target_and_each_later_one_runs_code():
    tests = _tutorial_test()
    for page in _tabbed_pages():
        contents = tests.tab_contents(page)
        first = sorted(sync for number, sync in contents if number == 0)
        assert first == sorted(tests.targets(page)), (
            f"{page.name}: the first tab-set has no tab for each target of the page"
        )
        for (number, sync), blocks in contents.items():
            runs = [c for c in blocks if "fragment" not in c]
            if number == 0:
                assert not blocks, f"{page.name}: the tab-set that picks the target holds code"
            else:
                assert runs, f"{page.name}: tab-set {number + 1}, tab {sync}: no code that runs"


_PICK = (
    "Each step is the same for every type of QPU; its code is that QPU's own.\n"
    "Pick the QPU here: every step of the page, and every tutorial with the same\n"
    "choice, then shows that QPU's code.\n\n.. tab-set::\n"
)


def test_the_tab_set_that_picks_the_target_reads_the_same_on_every_page():
    tests = _tutorial_test()
    folders = {_target_id(folder): folder for folder in _FOLDERS}
    for page in _tabbed_pages():
        text = page.read_text()
        assert _PICK in text, f"{page.name}: the sentences before the first tab-set differ"
        assert text.index(_PICK) < text.index("What you'll learn:"), (
            f"{page.name}: the target is picked after the page's opening"
        )
        picker = text[text.index(_PICK) + len(_PICK) :].split("\n\n", 1)[1]
        picker = picker[: re.search(r"^\S", picker, flags=re.M).start()]
        items = re.split(r"^   \.\. tab-item:: ", picker, flags=re.M)[1:]
        assert len(items) == len(tests.targets(page)), page.name
        for item in items:
            sync = re.search(r":sync: (\S+)", item).group(1)
            target = f":doc:`../targets/{folders[sync].name}/target`"
            script = f"<scripts/{page.stem}-{sync}.py>`."
            # Check the picker text as a Python reader sees it.
            python = re.sub(
                r"(?m)^ {6}\.\. lang-only:: rust *\n(?:[ \t]*\n| {7,}[^\n]*(?:\n|\Z))*",
                "",
                item,
            )
            body = " ".join(python.split())
            assert target in body, f"{page.name}: the {sync} tab does not link its target page"
            assert body.endswith(script), (
                f"{page.name}: the {sync} tab does not end with its script"
            )


def test_a_target_index_opens_each_tabbed_tutorial_on_its_tab():
    tests = _tutorial_test()
    for folder in _FOLDERS:
        text = (folder / "index.rst").read_text()
        for page in _tabbed_pages():
            if _target_id(folder) in tests.targets(page):
                link = f"../../tutorials/{page.stem}.html?target={_target_id(folder)}"
                assert f":link: {link}\n" in text, f"{folder.name}/index.rst does not link {link}"


def test_each_link_to_a_targets_tab_leads_to_that_tab():
    tests = _tutorial_test()
    found = 0
    for source in _DOCS.rglob("*.rst"):
        for path, target in re.findall(r"([\w./-]+)\.html\?target=([\w-]+)", source.read_text()):
            found += 1
            page = Path(_normal((source.parent.relative_to(_DOCS) / path).as_posix()))
            rst = _DOCS / page.with_suffix(".rst")
            assert rst.is_file(), f"{source.name}: {path}.html is no page"
            assert target in tests.targets(rst), f"{source.name}: {page} has no tab for {target}"
    assert found
