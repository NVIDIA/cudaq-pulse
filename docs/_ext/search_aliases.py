# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The search finds a page by a word it uses often but has in no heading.

Sphinx's search scores a page by where it has the query: 15 points for a
heading, 5 for the text, however often the word is there. The coherence
tutorial is the page about T2 and the first tutorial simulates a Rabi
oscillation, and neither has the word in a heading, so a search for "T2" or
"Rabi" listed them among the pages that mention the word once.

Each page of ``ALIASES`` carries its words as index entries, and the search
lists a page first when the query is one of its entries.

* An alias is a word the page itself uses, so the search promises nothing
  the page does not have. ``tests/test_docs_search.py`` holds the map
  against the pages.
* The search also matches a query that is part of an entry and at least half
  as long: an alias "reset" would list its page first for "set". The same
  test refuses an alias with a part that is another word of the pages.
* The entries are for the search only. Sphinx has collected the general
  index by the time they are added, so it does not list them, and they put
  nothing on the page.

``ALIASES`` is the default of the configuration value ``search_aliases``, so
Sphinx reads the pages again when the map changes.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sphinx import addnodes

if TYPE_CHECKING:
    from collections.abc import Iterable

    from docutils import nodes
    from sphinx.application import Sphinx

# The words each page is found by, by the name Sphinx gives the page.
ALIASES: dict[str, tuple[str, ...]] = {
    "tutorials/coherence": ("T2",),
    "tutorials/by_use_case/calibration_database": ("calibration database",),
    "tutorials/first_pulse_program": ("Rabi", "Rabi oscillation"),
}


def alias_entries(words: Iterable[str], *, main: bool = True) -> addnodes.index:
    """The search index entries that lead readers to this page.

    The entries have no target, so the result leads to the top of the page,
    and the search lists it once, in place of the page's own result.
    """
    # The search lists a "main" entry with the pages; any other entry comes
    # after every page.
    priority = "main" if main else ""
    node = addnodes.index(entries=[("single", word, "", priority, None) for word in words])
    node["inline"] = False
    return node


def _rust_aliases(app: Sphinx, doctree: nodes.document) -> tuple[list[str], list[str]]:
    if not app.env.docname.startswith("api/"):
        return [], []
    parity = Path(app.srcdir).parent / "rust/PARITY.toml"
    if not parity.is_file():
        return [], []
    app.env.note_dependency(str(parity))
    symbols = tomllib.loads(parity.read_text(encoding="utf-8")).get("symbols", {})
    python_names = {name.rsplit(".", 1)[-1].casefold() for name in symbols}
    aliases = set()
    for signature in doctree.findall(addnodes.desc_signature):
        for name in signature["ids"]:
            row = symbols.get(name, {})
            rust = row.get("rust")
            if row.get("status") == "done" and isinstance(rust, str):
                if row.get("rust_kind") == "operation":
                    leaf = row["rust_operation"]
                else:
                    aliases.add(rust)
                    leaf = rust.rsplit("::", 1)[-1]
                if leaf.casefold() not in python_names:
                    aliases.add(leaf)
    main, fallback = [], []
    for alias in sorted(aliases):
        folded = alias.casefold()
        # Sphinx matches a substring that covers at least half of an alias.
        # Preserve the Python object's rank when its name also finds the alias.
        if any(name in folded and 2 * len(name) >= len(folded) for name in python_names):
            fallback.append(alias)
        else:
            main.append(alias)
    return main, fallback


def _add_aliases(app: Sphinx, doctree: nodes.document) -> None:
    # A glossary term's index entry is for the general index, which Sphinx
    # has already collected; as a "main" entry in the search index it would
    # come before the API and the guides.
    for glossary in doctree.findall(addnodes.glossary):
        for index in glossary.findall(addnodes.index):
            index["entries"] = [
                (kind, word, target, "", key) for kind, word, target, _, key in index["entries"]
            ]
    # The entries are part of the page as read, where the search index finds
    # them. They go last, clear of the title and of the fields that open a page.
    static_words = app.config.search_aliases.get(app.env.docname, ())
    rust_words, fallback = _rust_aliases(app, doctree)
    words = [*static_words, *rust_words]
    if words:
        doctree.append(alias_entries(words))
    if fallback:
        doctree.append(alias_entries(fallback, main=False))


def setup(app: Sphinx) -> dict[str, Any]:
    app.add_config_value("search_aliases", ALIASES, "env")
    app.connect("doctree-read", _add_aliases)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
