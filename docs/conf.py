# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sphinx configuration for the CUDA-Q Pulse documentation."""

import sys
from pathlib import Path

# SimulationResult is given what it reads from its records (returned) when
# this module loads; autodoc lists it then.
import cudaq_pulse.runtime._returned  # noqa: F401
import sphinx
from cudaq_pulse._build_config import PACKAGE_VERSION
from sphinx.errors import ConfigError

project = "CUDA-Q Pulse"
copyright = "2026, NVIDIA CORPORATION & AFFILIATES"
author = "NVIDIA Corporation"
release = PACKAGE_VERSION

# The API reference clean-up in _ext/api_docs.py reads what autodoc records
# about the entry it is writing, which Sphinx keeps from 8.2 on. The check is
# made here by number: needs_sphinx compares versions as text, and "10" would
# count as older than "8.2".
if sphinx.version_info < (8, 2):
    raise ConfigError("These docs need Sphinx 8.2 or later.")

sys.path.insert(0, str(Path(__file__).parent / "_ext"))

extensions = [
    "code_style",
    "code_lang",
    "themed_figure",
    "pulse_visual",
    "step_figure",
    "data_figures",
    "a11y",
    "api_docs",
    "api_links",
    "related_pages",
    "search_aliases",
    "dialect_pages",
    "redirects",
    "page_meta",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.extlinks",
    "myst_parser",
    "sphinx_design",
    "sphinx_sitemap",
    "sphinxext.opengraph",
]

code_lang_enabled = True

extlinks = {
    "example": ("https://github.com/NVIDIA/cudaq-pulse/blob/main/examples/%s", "examples/%s"),
}

myst_enable_extensions = [
    "colon_fence",
    "deflist",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "nvidia_sphinx_theme"
html_static_path = ["_static"]
templates_path = ["_templates"]
html_css_files = ["tutorial-output.css", "header.css"]
html_favicon = "_static/favicon.svg"
# Sphinx opens this path as given, and the build runs from another directory.
# The scorer is kept out of _static: Sphinx copies it into language_data.js,
# and would publish a file under _static a second time, as it is.
html_search_scorer = str(Path(__file__).parent / "_ext" / "search_scorer.js")

# Files copied as they are to the root of the published site: llms.txt, the
# index of the docs for language models, and the place for a search
# engine's site-verification file. To verify the site with a search engine,
# put the file it gives (googleXXXX.html, BingSiteAuth.xml) in docs/_extra/;
# the next deploy serves it at https://nvidia.github.io/cudaq-pulse/<file>.
html_extra_path = ["_extra"]

# Where the site is published: each page's canonical link, its og:url and
# the addresses in sitemap.xml start here. The site has one language and one
# version, so a page's address is this followed by its path.
html_baseurl = "https://nvidia.github.io/cudaq-pulse/"
sitemap_url_scheme = "{link}"

# Each page's own description is the one sentence under its title
# (_ext/page_meta.py); this one stands for the pages Sphinx writes itself.
page_meta_default_description = (
    "CUDA-Q Pulse is pulse-level quantum control in Python for NVIDIA CUDA-Q: write pulse "
    "kernels, compile them for your control electronics, and simulate them."
)

# The link preview: the banner beside the project's name, drawn at the
# 1200 x 630 pixels a preview card takes, as a PNG, which every site that
# shows previews can read.
ogp_site_url = html_baseurl
ogp_site_name = "CUDA-Q Pulse"
ogp_image = "_static/cudaq-pulse-card.png"
ogp_image_alt = "CUDA-Q Pulse: pulse-level quantum control in Python for NVIDIA CUDA-Q"
ogp_social_cards = {"enable": False}
ogp_custom_meta_tags = [
    '<meta property="og:image:width" content="1200" />',
    '<meta property="og:image:height" content="630" />',
    '<meta name="twitter:card" content="summary_large_image" />',
]

html_theme_options = {
    "show_nav_level": 1,
    "navigation_depth": 4,
    "show_toc_level": 2,
    # The repository in the header: its icon, and its live star count, an
    # image whose alternative text names the link it is.
    "icon_links": [
        {
            "name": "CUDA-Q Pulse on GitHub",
            "url": "https://github.com/NVIDIA/cudaq-pulse",
            "icon": "fa-brands fa-github",
            "type": "fontawesome",
        },
        {
            "name": "Star CUDA-Q Pulse on GitHub",
            "url": "https://github.com/NVIDIA/cudaq-pulse",
            "icon": "https://img.shields.io/github/stars/NVIDIA/cudaq-pulse?style=social",
            "type": "url",
        },
    ],
}

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}

napoleon_google_docstring = True
napoleon_numpy_docstring = True


def _waveform_explorer(app, pagename, templatename, context, doctree):
    # Files added here load on this page only: Sphinx resets them per page.
    if pagename == "user_guide/operations":
        app.add_css_file("waveform-explorer.css")
        app.add_js_file("waveform-explorer.js", defer="defer")


def _landing(app, pagename, templatename, context, doctree):
    if pagename == "index":
        app.add_css_file("landing.css")


def _defined_in(app, modname, attribute):
    """The module an error class is written in: the classes that show by
    their public name, ``cudaq_pulse.CompilationError``, have ``cudaq_pulse``
    as their ``__module__``, which holds no source for the [source] link."""
    if modname != "cudaq_pulse":
        return None
    from cudaq_pulse._errors import _DEFINED_IN

    return _DEFINED_IN.get(attribute.split(".")[0])


def setup(app):
    app.connect("viewcode-follow-imported", _defined_in)
    app.connect("html-page-context", _waveform_explorer)
    app.connect("html-page-context", _landing)
