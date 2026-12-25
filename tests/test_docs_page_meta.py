# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a search engine and a link preview read of the published site.

``docs/_ext/page_meta.py`` gives each page its description and link-preview
tags, ``sphinx_sitemap`` writes ``sitemap.xml``, and ``docs/_extra/`` holds
``llms.txt``. The tests of the source run anywhere; those of the built site
need the site the docs preset builds, and are skipped without it unless
``CUDAQ_PULSE_REQUIRE_DOCS_SITE`` is set.
"""

from __future__ import annotations

import html
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_DOCS = _ROOT / "docs"
_EXT = _DOCS / "_ext"
_SITE = _ROOT / "build" / "docs" / "docs" / "html"
_REQUIRED = "CUDAQ_PULSE_REQUIRE_DOCS_SITE"
_BASE = "https://nvidia.github.io/cudaq-pulse/"
pytestmark = pytest.mark.skipif(not _EXT.exists(), reason="needs the source tree")
sys.path.insert(0, str(_EXT))
page_meta = pytest.importorskip("page_meta")
sys.path.remove(str(_EXT))

_LINK = re.compile(r"\]\((https?://[^)\s]+)\)")


def _sources() -> dict[str, str]:
    """Each page of the source tree, by its docname, with its text."""
    return {
        path.relative_to(_DOCS).with_suffix("").as_posix(): path.read_text()
        for path in _DOCS.rglob("*.rst")
        if not path.relative_to(_DOCS).parts[0].startswith("_")
    }


def _searchable() -> set[str]:
    return {
        name
        for name, text in _sources().items()
        if not re.search(r"^:nosearch:", text, re.M) and name not in page_meta._NO_INDEX
    }


def test_a_description_tag_is_read_back():
    tags = '<meta charset="utf-8" />\n<meta content="A &amp; B &quot;C&quot;" name="description" />'
    assert page_meta.description_in(tags) == 'A & B "C"'
    assert page_meta.description_in('<meta name="robots" content="noindex" />') is None


def test_the_software_record_is_json_that_no_text_can_end_early():
    config = SimpleNamespace(project="CUDA-Q Pulse", html_baseurl=_BASE, release="0.0.0")
    tag = page_meta.software_record(SimpleNamespace(config=config), "a </script> b")
    assert "</script>" not in tag[: -len("</script>\n")]
    record = json.loads(tag.split(">", 1)[1].rsplit("</script>", 1)[0])
    assert record["@type"] == "SoftwareSourceCode"
    assert record["description"] == "a </script> b"


def test_every_searchable_page_states_its_description_under_its_title():
    for name in sorted(_searchable()):
        text = _sources()[name]
        found = re.search(r"^\.\. meta::\n   :description: (.+)$", text, re.M)
        assert found, f"{name}.rst has no '.. meta::' description"
        assert page_meta.SHORTEST <= len(found.group(1)) <= page_meta.LONGEST, name


# Search engines cut a title longer than this from their results; each
# page's title is its heading and " - CUDA-Q Pulse", the landing page's its
# heading alone.
_LONGEST_TITLE = 70
_SUFFIX = len(" \N{EM DASH} CUDA-Q Pulse")


def _heading(text: str) -> str:
    lines = text.splitlines()
    for above, line in zip(lines, lines[1:], strict=False):
        if (
            above.strip()
            and not above.startswith((" ", "..", ":"))
            and re.fullmatch(r"([=#*-])\1{2,}", line)
        ):
            return above.strip()
    raise AssertionError("the page has no title")


def test_every_searchable_page_has_a_title_short_enough_for_search_results():
    sources = _sources()
    for name in sorted(_searchable()):
        length = len(_heading(sources[name])) + (0 if name == "index" else _SUFFIX)
        assert length <= _LONGEST_TITLE, (name, length)


def test_every_link_of_llms_txt_is_a_page_of_the_site_or_the_repository():
    text = (_DOCS / "_extra" / "llms.txt").read_text()
    links = _LINK.findall(text)
    assert links
    pages = set(_sources())
    for link in links:
        if link.startswith("https://github.com/NVIDIA/cudaq-pulse"):
            continue
        assert link.startswith(_BASE) and link.endswith(".html"), link
        assert link[len(_BASE) : -len(".html")] in pages, link


@pytest.fixture(scope="module")
def site() -> Path:
    if not (_SITE / "index.html").exists():
        if os.environ.get(_REQUIRED):
            pytest.fail(f"{_REQUIRED} is set, but there is no site at {_SITE}")
        pytest.skip("needs the site that the docs preset builds")
    return _SITE


def _head(page: Path) -> str:
    return page.read_text().split("</head>", 1)[0]


def _meta(head: str, attribute: str, name: str) -> str | None:
    for tag in re.findall(r"<meta\b[^>]*>", head):
        if f'{attribute}="{name}"' in tag:
            content = re.search(r'\bcontent="([^"]*)"', tag)
            return html.unescape(content.group(1)) if content else None
    return None


def test_the_sitemap_lists_every_searchable_page_and_no_other(site):
    tree = ElementTree.parse(site / "sitemap.xml")
    namespace = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    listed = [loc.text or "" for loc in tree.getroot().findall("s:url/s:loc", namespace)]
    assert all(loc.startswith(_BASE) for loc in listed)
    names = {loc[len(_BASE) : -len(".html")] for loc in listed}
    generated = {
        path.relative_to(site).with_suffix("").as_posix()
        for path in (site / "architecture" / "dialects").glob("*.html")
    }
    assert names == _searchable() | generated
    assert len(listed) == len(names)


def test_every_listed_page_has_its_description_and_preview(site):
    tree = ElementTree.parse(site / "sitemap.xml")
    namespace = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    for loc in tree.getroot().findall("s:url/s:loc", namespace):
        address = (loc.text or "")[len(_BASE) :]
        head = _head(site / address)
        description = _meta(head, "name", "description")
        assert description, address
        assert _meta(head, "property", "og:description") == description, address
        assert _meta(head, "property", "og:url") == _BASE + address, address
        assert _meta(head, "property", "og:image") == _BASE + "_static/cudaq-pulse-card.png"
        assert _meta(head, "property", "og:site_name") == "CUDA-Q Pulse"
        assert f'<link rel="canonical" href="{_BASE + address}"' in head, address
        assert _meta(head, "name", "robots") is None, address


def test_a_page_kept_at_an_old_address_is_not_indexed(site):
    for name, text in _sources().items():
        if re.search(r"^:nosearch:", text, re.M):
            assert _meta(_head(site / f"{name}.html"), "name", "robots") == "noindex", name


def test_the_landing_page_says_what_the_software_is(site):
    head = _head(site / "index.html")
    found = re.search(r'<script type="application/ld\+json">(.*?)</script>', head, re.S)
    assert found
    record = json.loads(found.group(1))
    assert record["@type"] == "SoftwareSourceCode"
    assert record["codeRepository"] == "https://github.com/NVIDIA/cudaq-pulse"
    assert record["programmingLanguage"] == "Python"
    assert record["publisher"]["name"] == "NVIDIA"
    assert record["description"] == _meta(head, "name", "description")


def test_each_page_title_is_its_heading_and_the_landing_page_has_no_suffix(site):
    sources = _sources()
    for name in ("index", "tutorials/index"):
        title = re.search(r"<title>(.*?)</title>", _head(site / f"{name}.html"), re.S)
        assert title, name
        expected = _heading(sources[name]) + (
            "" if name == "index" else " \N{EM DASH} CUDA-Q Pulse"
        )
        assert html.unescape(title.group(1)).strip() == expected, name


def test_llms_txt_and_the_preview_image_are_published(site):
    assert (site / "llms.txt").read_text() == (_DOCS / "_extra" / "llms.txt").read_text()
    image = (site / "_static" / "cudaq-pulse-card.png").read_bytes()
    assert image[:8] == b"\x89PNG\r\n\x1a\n"
    assert (int.from_bytes(image[16:20], "big"), int.from_bytes(image[20:24], "big")) == (1200, 630)
