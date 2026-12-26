# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tutorials' step and choose figures show the stills their scripts drew, and stay small.

A step figure (``docs/_ext/step_figure.py``) shows the stills
``<name>-step01.svg`` to ``<name>-stepNN.svg`` that a figure script draws, in
order; a choose figure shows one of ``<name>-choice01.svg`` to
``<name>-choiceNN.svg``, as the reader picks. tests/test_tutorial_figures.py
checks that each still is what its script draws today, that each has a dark
twin, a title and a description, and that the page's ``:alt:`` is the
description of the key still. Here:

- the script, ``docs/_static/step-figure.js``, stays within its budget of
  4 KB gzipped, follows the reduced-motion setting, and nothing moves
  without end;
- the stylesheet shows the key still alone without the script and on paper;
- each figure of the docs names every still its script draws, no more and
  no fewer, a key still among them, and each choice is in its still's title;
- the model, run under Node, starts a step figure at its first still or under
  reduced motion at its key still, and a choose figure at its key still;
  fetches a still and the one after it; moves round a choice group with the
  arrow keys; and says each still's description;
- in a built site, each page with such a figure holds its stills, one key
  among them that loads with the page while every other still loads lazily,
  a description of the key still under the figure, and their titles and
  descriptions as the SVGs give them; only those pages load the script.

Node is optional unless CUDAQ_PULSE_REQUIRE_NODE=1 (set in the docs workflow).
The site tests skip without a site unless CUDAQ_PULSE_REQUIRE_DOCS_SITE is set.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from tests._tools import tool_env

_ROOT = Path(__file__).resolve().parents[1]
_DOCS = _ROOT / "docs"
_SCRIPT = _DOCS / "_static" / "step-figure.js"
_STYLE = _DOCS / "_static" / "step-figure.css"
_SITE = _ROOT / "build" / "docs" / "docs" / "html"
_BUDGET_GZ = 4 * 1024
_SVG = "{http://www.w3.org/2000/svg}"
_DIRECTIVE = re.compile(
    r"^[ \t]*\.\. (step|choose)-figure:: (\S+)\n((?:[ \t]+:[\w-]+:.*\n)+)", re.M
)
_WORD = {"step": "step", "choose": "choice"}

pytestmark = pytest.mark.skipif(not _SCRIPT.exists(), reason="needs the source tree")


def _figures() -> list[dict]:
    """Each step or choose figure of the docs: its page, kind, light series file,
    stills, key (from 1) and choices."""
    found = []
    for page in sorted(_DOCS.rglob("*.rst")):
        for kind, target, options in _DIRECTIVE.findall(page.read_text()):
            option = dict(re.findall(r":([\w-]+): *(.*)", options))
            choices = [c.strip() for c in option.get("choices", "").split(";") if c.strip()]
            count = int(option["steps"]) if kind == "step" else len(choices)
            key = int(option.get("key", count if kind == "step" else 1))
            found.append(
                {
                    "page": page,
                    "kind": kind,
                    "series": page.parent / target,
                    "count": count,
                    "key": key,
                    "choices": choices,
                }
            )
    return found


def _still(figure: dict, k: int, dark: bool = False) -> Path:
    series = figure["series"]
    word = _WORD[figure["kind"]]
    return series.with_name(f"{series.stem}-{word}{k:02d}{'-dark' if dark else ''}{series.suffix}")


def _words(svg: Path, tag: str) -> str:
    found = ET.parse(svg).getroot().find(f"{_SVG}{tag}")
    return " ".join((found.text or "").split()) if found is not None else ""


def test_the_script_fits_its_budget_and_follows_the_reduced_motion_setting():
    size = len(gzip.compress(_SCRIPT.read_bytes(), compresslevel=9))
    assert size <= _BUDGET_GZ, f"step-figure.js is {size} bytes gzipped, over {_BUDGET_GZ}"
    script = _SCRIPT.read_text()
    assert '"(prefers-reduced-motion: reduce)"' in script
    assert 'addEventListener("change"' in script
    assert "setInterval" not in script and "infinite" not in _STYLE.read_text()


def test_without_the_script_and_on_paper_the_key_still_shows_alone():
    style = re.sub(r"/\*.*?\*/", "", _STYLE.read_text(), flags=re.S)
    plain = style.split("@media print")[0]
    assert re.search(r"\.step-figure \.step-still:not\(\.step-key\)[^{]*\{\s*display: none;", plain)
    printed = style.split("@media print")[1]
    # As specific as the rule that shows the still on show, so on paper it
    # hides that still too, whichever one the reader left on show.
    assert re.search(
        r"\.step-figure\.step-live \.step-still:not\(\.step-key\)\s*\{\s*display: none;", printed
    )
    assert ".step-figure.step-live .step-still.step-key" in printed
    assert re.search(r"\.step-figure-controls\s*\{\s*display: none;", printed)


def test_each_figure_names_every_still_its_script_draws():
    figures = _figures()
    if not figures:
        pytest.skip("no page has a step or choose figure")
    for f in figures:
        name = f"{f['page'].name}: {f['series'].stem}"
        assert f["count"] >= 2 and 1 <= f["key"] <= f["count"], f"{name}: key {f['key']}"
        for k in range(1, f["count"] + 1):
            assert _still(f, k).exists(), f"{name}: no still {_still(f, k).name}"
            if f["choices"]:
                assert f["choices"][k - 1] in _words(_still(f, k), "title"), (
                    f"{name}: choice {f['choices'][k - 1]!r} is not in its still's title"
                )
        assert not _still(f, f["count"] + 1).exists(), f"{name} has more stills than it names"


@pytest.fixture(scope="module")
def node():
    found = shutil.which("node")
    if found is None:
        if os.environ.get("CUDAQ_PULSE_REQUIRE_NODE"):
            pytest.fail("CUDAQ_PULSE_REQUIRE_NODE is set, but node is not on PATH")
        pytest.skip("needs Node.js to run the figures' script")
    return found


_MODEL = """
const m = require(process.argv[1]);
const steps = [{title: "a", desc: "A."}, {title: "b", desc: ""}, {title: "c", desc: "C."}];
const data = {kind: "step", key: 2, steps};
const chosen = {kind: "choose", key: 0, label: "Fill",
  steps: steps.map((s, k) => ({...s, choice: ["none", "one", "two"][k]}))};
const out = {
  first: [m.firstStep(data, false), m.firstStep(data, true), m.firstStep(chosen, false)],
  following: [m.following(0, 3), m.following(1, 3), m.following(2, 3)],
  clamp: [m.clampStep(-1, 3), m.clampStep(5, 3)],
  fetch: [m.toFetch(0, 3), m.toFetch(2, 3)],
  moved: ["ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp", "Home", "End", "a"].map(
    (key) => m.moved(key, 0, 3)),
  lines: [0, 1, 2].map((k) => m.line(data, k)),
  choice: m.line(chosen, 1),
};
console.log(JSON.stringify(out));
"""


def test_the_model_starts_fetches_moves_and_says_as_its_settings_say(node):
    result = subprocess.run(
        [node, "-e", _MODEL, str(_SCRIPT)],
        capture_output=True,
        text=True,
        timeout=60,
        env=tool_env(),
    )
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout)
    assert out["first"] == [0, 2, 0]
    assert out["following"] == [1, 2, None]
    assert out["clamp"] == [0, 2]
    assert out["fetch"] == [[0, 1], [2]]
    assert out["moved"] == [1, 2, 1, 2, 0, 2, None]
    assert [line["head"] + line["text"] for line in out["lines"]] == [
        "Step 1 of 3: A.",
        "Step 2 of 3: b",
        "Step 3 of 3: C.",
    ]
    assert out["choice"]["head"] + out["choice"]["text"] == "Fill: one. b"


def _site_pages() -> list[Path]:
    if not (_SITE / "index.html").is_file():
        if os.environ.get("CUDAQ_PULSE_REQUIRE_DOCS_SITE"):
            pytest.fail(
                "CUDAQ_PULSE_REQUIRE_DOCS_SITE is set, but build/docs/docs/html holds no site"
            )
        pytest.skip("build/docs/docs/html holds no site")
    return sorted(p for p in _SITE.rglob("*.html") if "_static" not in p.parts)


def test_a_built_page_holds_its_stills_loads_only_its_key_and_alone_loads_the_script():
    bs4 = pytest.importorskip("bs4")
    expected: dict[str, list[dict]] = {}
    for f in _figures():
        name = f["page"].relative_to(_DOCS).with_suffix(".html").as_posix()
        expected.setdefault(name, []).append(f)
    loading = set()
    for path in _site_pages():
        text = path.read_text(encoding="utf-8")
        name = path.relative_to(_SITE).as_posix()
        if "step-figure.js" in text:
            loading.add(name)
        if name not in expected:
            continue
        soup = bs4.BeautifulSoup(text, "html.parser")
        shown = soup.select("figure.step-figure")
        assert len(shown) == len(expected[name]), f"{name}: {len(shown)} step or choose figures"
        for figure, f in zip(shown, expected[name], strict=True):
            assert ("choose-figure" in figure["class"]) == (f["kind"] == "choose")
            stills = figure.select(".step-still")
            assert len(stills) == f["count"], f"{name}: {len(stills)} stills of {f['series'].stem}"
            assert [i for i, s in enumerate(stills) if "step-key" in s["class"]] == [f["key"] - 1]
            data = json.loads(figure.select_one("script.step-figure-data").string)
            assert data["kind"] == f["kind"] and data["key"] == f["key"] - 1
            assert [{"title": s["title"], "desc": s["desc"]} for s in data["steps"]] == [
                {
                    "title": _words(_still(f, k), "title"),
                    "desc": _words(_still(f, k), "desc"),
                }
                for k in range(1, f["count"] + 1)
            ]
            if f["choices"]:
                assert [s["choice"] for s in data["steps"]] == f["choices"]
            # The key still's long alt text is shortened, with the whole of it
            # in a disclosure under the figure, as for any other figure.
            assert figure.select_one("details.figure-description"), f"{name}: no description"
            for k, still in enumerate(stills, start=1):
                images = still.find_all("img")
                assert "only-light" in images[0]["class"] and "only-dark" in images[1]["class"]
                lazy = [i.get("loading") == "lazy" for i in images]
                if k == f["key"]:
                    assert lazy == [False, False], f"{name}: the key still must load with the page"
                else:
                    assert lazy == [True, True], f"{name}: still {k} must load lazily"
                    assert {i["alt"] for i in images} == {data["steps"][k - 1]["title"]}
    assert loading == set(expected), f"pages that load step-figure.js: {sorted(loading)}"
