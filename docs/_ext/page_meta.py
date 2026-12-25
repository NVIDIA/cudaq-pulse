# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a search engine and a link preview read of each page.

Each page states, under its title, one sentence that says what it does::

    .. meta::
       :description: Simulate a Rabi chevron ...

Sphinx writes it into the page's head as ``<meta name="description">``.
This extension makes the same sentence the page's ``og:description``, which
``sphinxext.opengraph`` otherwise takes from the page's first paragraph, so
a shared link and a search result show the same summary. It also:

* requires that sentence, of 120 to 160 characters, on every page a reader
  can search; a page without one fails the build;
* gives the generated dialect reference pages their sentence, since their
  text cannot be edited (``DESCRIPTIONS``);
* gives the pages Sphinx makes itself (the index, the search) the site's
  description;
* marks the pages kept only at an old address (``:nosearch:``), the search
  and the 404 page ``noindex`` and leaves them out of ``sitemap.xml``;
* writes the landing page's ``SoftwareSourceCode`` record as JSON-LD.
"""

from __future__ import annotations

import html
import json
import re
from typing import TYPE_CHECKING, Any

from sphinx.util import logging

if TYPE_CHECKING:
    from sphinx.application import Sphinx
    from sphinx.environment import BuildEnvironment

logger = logging.getLogger(__name__)

SHORTEST = 120
LONGEST = 160

# The generated pages under architecture/dialects/ (see dialect_pages.py).
DESCRIPTIONS = {
    "architecture/dialects/pulse": (
        "Reference for every operation of the pulse MLIR dialect: drives, readouts, waits, tones, "
        "lines and waveforms, with operands, results and attributes."
    ),
    "architecture/dialects/classical": (
        "Reference for every operation of the classical MLIR dialect: calls to decoders and other "
        "services on a GPU, host or FPGA while the QPU runs."
    ),
    "architecture/dialects/simulation": (
        "Reference for every operation of the simulation MLIR dialect: the statements of a pulse "
        "program that only a simulation of the device answers."
    ),
    "architecture/dialects/qop": (
        "Reference for every operation of the qop MLIR dialect, the first step of lowering a "
        "scheduled pulse program to a simulation of its quantum system."
    ),
    "architecture/dialects/cudm": (
        "Reference for every operation of the cudm MLIR dialect, which lowers a pulse program's "
        "simulation to NVIDIA cuDensityMat on a GPU."
    ),
}

# Pages Sphinx writes without a source; the site's description stands for them.
_NO_INDEX = {"search", "404"}
_OUT_OF_SITEMAP = {"search", "genindex", "py-modindex", "404"}
# The highlighted source of the modules (sphinx.ext.viewcode).
_OUT_OF_SITEMAP_PATTERNS = ["_modules/*"]

_DESCRIPTION = re.compile(r'<meta\b[^>]*\bname="description"[^>]*>')
_CONTENT = re.compile(r'\bcontent="([^"]*)"')


def description_in(metatags: str) -> str | None:
    """The text of the ``<meta name="description">`` tag in *metatags*."""
    tag = _DESCRIPTION.search(metatags)
    content = _CONTENT.search(tag.group(0)) if tag else None
    return html.unescape(content.group(1)) if content else None


def _meta_tag(name: str, content: str) -> str:
    return f'<meta name="{name}" content="{html.escape(content, quote=True)}" />\n'


def software_record(app: Sphinx, description: str) -> str:
    """The landing page's ``SoftwareSourceCode`` record, as a script tag."""
    record = {
        "@context": "https://schema.org",
        "@type": "SoftwareSourceCode",
        "name": app.config.project,
        "description": description,
        "url": app.config.html_baseurl,
        "codeRepository": "https://github.com/NVIDIA/cudaq-pulse",
        "programmingLanguage": "Python",
        "license": "https://www.apache.org/licenses/LICENSE-2.0",
        "version": app.config.release,
        "publisher": {"@type": "Organization", "name": "NVIDIA", "url": "https://www.nvidia.com"},
    }
    # "</" cannot end the script early: json.dumps escapes no slash, so the
    # one place it could appear is replaced.
    text = json.dumps(record, ensure_ascii=False).replace("</", "<\\/")
    return f'<script type="application/ld+json">{text}</script>\n'


def _hidden(env: BuildEnvironment, pagename: str) -> bool:
    return pagename in _NO_INDEX or "nosearch" in env.metadata.get(pagename, {})


def _exclude_from_sitemap(app: Sphinx, env: BuildEnvironment) -> None:
    hidden = {name for name in env.found_docs if _hidden(env, name)} | _OUT_OF_SITEMAP
    suffix = app.config.html_file_suffix or ".html"
    app.config.sitemap_excludes = sorted(
        set(app.config.sitemap_excludes)
        | {name + suffix for name in hidden}
        | set(_OUT_OF_SITEMAP_PATTERNS)
    )


def _page_context(
    app: Sphinx, pagename: str, templatename: str, context: dict[str, Any], doctree: Any
) -> None:
    metatags = context.get("metatags", "")
    if _hidden(app.env, pagename):
        metatags += _meta_tag("robots", "noindex")
    description = description_in(metatags)
    if description is None and pagename in DESCRIPTIONS:
        description = DESCRIPTIONS[pagename]
        metatags += _meta_tag("description", description)
    if description is None and doctree is None:
        description = app.config.page_meta_default_description
        metatags += _meta_tag("description", description)
    if doctree is not None and not _hidden(app.env, pagename):
        if description is None:
            logger.warning(
                "the page has no description: add '.. meta::' with ':description:' under its title",
                location=pagename,
            )
        elif not SHORTEST <= len(description) <= LONGEST:
            logger.warning(
                "the page's description has %d characters, not %d to %d",
                len(description),
                SHORTEST,
                LONGEST,
                location=pagename,
            )
    if description is not None and doctree is not None:
        # sphinxext.opengraph runs after this, at the default priority, and
        # takes the page's og: fields from here over its own.
        context["meta"] = {**(context.get("meta") or {}), "og:description": description}
    if pagename == app.config.root_doc and description is not None:
        metatags += software_record(app, description)
    context["metatags"] = metatags


def setup(app: Sphinx) -> dict[str, Any]:
    app.add_config_value("page_meta_default_description", "", "html", types=frozenset({str}))
    app.connect("env-updated", _exclude_from_sitemap)
    app.connect("html-page-context", _page_context, priority=400)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
