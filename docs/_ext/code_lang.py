# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pair Python documentation with regions of the tested Rust examples."""

from __future__ import annotations

import json
import re
import tomllib
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path
from textwrap import dedent
from urllib.parse import urlsplit

from docutils import nodes, utils
from docutils.parsers.rst import directives
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

_LOG = logging.getLogger(__name__)
_LANG = {"python": "Python", "rust": "Rust"}
_PYTHON = {"python", "python3", "py"}
_MARKER = "pulse_code_lang_marker"
_SLOT = "components/pulse-code-lang-slot.html"
_FOCUS_THEME = "0.0.9.post1"
_HIDE = re.compile(r"// docs:hide\s*$|^\s*// \[/?docs:[\w-]+\]\s*$")

# Runs in the head. Only explicit choices are persisted or preferred for print.
_BOOTSTRAP = (
    '(() => { const root = document.documentElement, key = "cudaq-pulse.lang", '
    'valid = value => value === "python" || value === "rust"; '
    'let lang = new URLSearchParams(window.location.search).get("lang");\n'
    "try { if (valid(lang)) window.localStorage.setItem(key, lang); "
    "else lang = window.localStorage.getItem(key); } catch {}\n"
    'if (valid(lang)) root.setAttribute("data-pulse-lang-choice", ""); '
    'root.setAttribute("data-pulse-lang", valid(lang) ? lang : "python"); })();'
)


def _literal(text: str, language: str) -> nodes.literal_block:
    return nodes.literal_block(text, text, language=language)


def _read_region(path: Path, region: str) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    begin = [idx for idx, text in enumerate(lines) if text.strip() == f"// [docs:{region}]"]
    end = [idx for idx, text in enumerate(lines) if text.strip() == f"// [/docs:{region}]"]
    if len(begin) != 1 or len(end) != 1 or begin[0] >= end[0]:
        raise ValueError(f"{region!r} must have one ordered pair of region markers")
    return dedent(
        "\n".join(line for line in lines[begin[0] + 1 : end[0]] if not _HIDE.search(line))
    )


class RustCode(SphinxDirective):
    required_arguments = 1
    option_spec = {
        "region": directives.unchanged_required,
        "reason": directives.unchanged_required,
        "example-source": directives.unchanged_required,
        "standalone": directives.flag,
        "waiver": directives.unchanged_required,
    }

    def run(self) -> list[nodes.Node]:
        name = self.arguments[0]
        marker = nodes.container(**{_MARKER: "code"})
        self.set_source_info(marker)
        if name in {"waived", "pending"}:
            if (
                "region" in self.options
                or "example-source" in self.options
                or "standalone" in self.options
                or (name == "pending" and ("reason" in self.options or "waiver" in self.options))
            ):
                raise self.error(f"{name} does not accept those options")
            if name == "waived" and "reason" not in self.options:
                raise self.error("waived Rust code needs a reason")
            marker["status"] = name
            if name == "waived":
                marker["reason"] = self.options["reason"]
                if "waiver" in self.options:
                    marker["waiver"] = self.options["waiver"]
        else:
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".rs":
                raise self.error("rust-code needs a .rs file relative to docs/rust")
            region = self.options.get("region")
            if not region or "reason" in self.options or "waiver" in self.options:
                raise self.error("a Rust snippet needs a region and no waiver reason")
            path = Path(self.env.srcdir) / "rust" / relative
            if source := self.options.get("example-source"):
                examples = (Path(self.env.srcdir).parent / "examples/rust").resolve()
                path = (examples / source).resolve()
                if not path.is_relative_to(examples) or path.suffix != ".rs":
                    raise self.error("example-source needs a .rs file under examples/rust")
            self.env.note_dependency(str(path))
            try:
                code = _read_region(path, region)
            except (OSError, ValueError) as error:
                raise self.error(f"{name}: {error}") from error
            marker.update_all_atts(
                {"status": "done", "file": relative.as_posix(), "region": region}
            )
            marker += _literal(code, "rust")
            if "standalone" in self.options:
                return [_variant("rust", marker[0])]
        return [marker]


class RustOutput(SphinxDirective):
    has_content = True
    option_spec = {"class": directives.class_option}

    def run(self) -> list[nodes.Node]:
        self.assert_has_content()
        marker = nodes.container(**{_MARKER: "output"})
        self.set_source_info(marker)
        output = _literal("\n".join(self.content), "text")
        output["classes"] += ["output", *self.options.get("class", [])]
        marker += output
        return [marker]


class LangOnly(SphinxDirective):
    required_arguments = 1
    has_content = True

    def run(self) -> list[nodes.Node]:
        language = self.arguments[0]
        if language not in _LANG:
            raise self.error("lang-only needs python or rust")
        self.assert_has_content()
        group = nodes.container(classes=[f"pulse-lang-{language}"])
        self.set_source_info(group)
        self.state.nested_parse(self.content, self.content_offset, group)
        return [group]


class RustPage(SphinxDirective):
    required_arguments = 1
    option_spec = {"reason": directives.unchanged_required}

    def run(self) -> list[nodes.Node]:
        if self.arguments[0] != "python-only":
            raise self.error("rust-page only accepts python-only")
        marker = nodes.container(**{_MARKER: "page"})
        self.set_source_info(marker)
        marker["reason"] = self.options.get("reason", "")
        return [marker]


def _role(name, rawtext, text, lineno, inliner, options=None, content=None):
    language = "python" if name == "lang-py" else "rust"
    return [nodes.inline(rawtext, utils.unescape(text), classes=[f"pulse-lang-{language}"])], []


class LanguageNote(nodes.container):
    """A fallback notice announced as a note, rather than an alert."""


def _visit_note(writer, node):
    writer.body.append(writer.starttag(node, "div", role="note"))


def _depart_note(writer, node):
    writer.body.append("</div>\n")


def _note(status: str, reason: str = "", issue: str = "") -> LanguageNote:
    note = LanguageNote(classes=["pulse-lang-note"])
    if status == "waived":
        text = f"Python only: {reason}" if reason else "Python only"
    else:
        text = "Not yet in Rust: showing Python"
    paragraph = nodes.paragraph("", text)
    if issue and status != "waived":
        paragraph += nodes.Text(" (")
        paragraph += nodes.reference("", "tracking issue", refuri=issue)
        paragraph += nodes.Text(")")
    note += paragraph
    return note


def _variant(language: str, block: nodes.Element, *, fallback=False) -> nodes.container:
    group = nodes.container(classes=[f"pulse-lang-{language}"])
    if fallback:
        group["classes"].append("pulse-lang-fallback")
    group += nodes.paragraph("", _LANG[language], classes=["pulse-lang-label"])
    group += block
    return group


def _holder(block: nodes.literal_block) -> nodes.Element:
    parent = block.parent
    if isinstance(parent, nodes.container) and parent.get("literal_block"):
        return parent
    if isinstance(parent, nodes.container) and "literal-block-wrapper" in parent["classes"]:
        return parent
    return block


def _next(node: nodes.Element) -> nodes.Element | None:
    parent = node.parent
    siblings = parent.children
    offset = parent.index(node) + 1
    return siblings[offset] if offset < len(siblings) else None


def _replace_pair(
    first: nodes.Element, rust: nodes.Element | None, note: LanguageNote | None = None
) -> None:
    parent, index = first.parent, first.parent.index(first)
    pair = nodes.container(classes=["pulse-code"])
    python = _variant("python", first, fallback=rust is None)
    if note is not None:
        python.insert(0, note)
    pair += python
    if rust is not None:
        pair += _variant("rust", rust)
    parent[index] = pair


def _marker_kind(node: nodes.Element | None, kind: str) -> bool:
    return isinstance(node, nodes.Element) and node.get(_MARKER) == kind


def _python_code(literal: nodes.literal_block) -> bool:
    return literal.get("language") in _PYTHON and "output" not in literal["classes"]


def _is_api_page(page: str) -> bool:
    return page == "api" or page.startswith("api/")


def _pages(env) -> dict:
    return vars(env).setdefault("pulse_code_lang_pages", {})


def _tracking_issue(app) -> str:
    path = Path(app.srcdir).parent / "rust/PARITY.toml"
    if not path.is_file():
        return ""
    app.env.note_dependency(str(path))
    issue = (
        tomllib.loads(path.read_text(encoding="utf-8")).get("docs", {}).get("tracking_issue", "")
    )
    return issue if isinstance(issue, str) and urlsplit(issue).scheme in {"http", "https"} else ""


def _pair_direction(app, doctree: nodes.document) -> None:
    page = app.env.docname
    enabled = app.config.code_lang_enabled and app.builder.format == "html"
    page_markers = list(doctree.findall(lambda node: _marker_kind(node, "page")))
    if len(page_markers) > 1:
        _LOG.warning("a page may only declare rust-page once", location=page_markers[1])
    python_only = bool(page_markers)
    if python_only and enabled:
        banner = _note("waived", page_markers[0]["reason"])
        banner["classes"] += ["pulse-lang-rust", "pulse-lang-page-note"]
        article = next((node for node in doctree if isinstance(node, nodes.section)), doctree)
        offset = 1 if article.children and isinstance(article.children[0], nodes.title) else 0
        article.insert(offset, banner)
    for marker in page_markers:
        marker.parent.remove(marker)

    entries = []
    issue = _tracking_issue(app) if enabled and not _is_api_page(page) else ""
    literals = list(doctree.findall(nodes.literal_block))
    for literal in literals:
        if _marker_kind(literal.parent, "code") or _marker_kind(literal.parent, "output"):
            continue
        holder = _holder(literal)
        sibling = _next(holder)
        if "output" in literal["classes"] and _marker_kind(sibling, "output"):
            if enabled:
                _replace_pair(holder, sibling[0])
            sibling.parent.remove(sibling)
            continue
        if _is_api_page(page) or not _python_code(literal):
            continue
        marker = sibling if _marker_kind(sibling, "code") else None
        status = marker["status"] if marker is not None else "waived" if python_only else "missing"
        row = {"page": page, "line": literal.line or holder.line or 1, "status": status}
        if marker is not None:
            row.update(
                {
                    key: marker[key]
                    for key in ("file", "region", "reason", "waiver")
                    if key in marker
                }
            )
        elif python_only:
            row["reason"] = page_markers[0]["reason"] or "Python-only page"
        entries.append(row)
        if enabled:
            rust = marker[0] if status == "done" else None
            note = None
            if rust is None and not python_only:
                note = _note(status, row.get("reason", ""), issue)
            _replace_pair(holder, rust, note)
        if marker is not None:
            output = _next(marker)
            if status == "done" and _marker_kind(output, "output"):
                if enabled:
                    output.parent.replace(output, _variant("rust", output[0]))
                else:
                    output.parent.remove(output)
            marker.parent.remove(marker)

    for marker in list(
        doctree.findall(lambda node: _marker_kind(node, "code") or _marker_kind(node, "output"))
    ):
        _LOG.warning("dangling rust-%s directive", marker[_MARKER], location=marker)
        marker.parent.remove(marker)
    if not enabled:
        for group in list(
            doctree.findall(
                lambda node: (
                    isinstance(node, nodes.Element) and "pulse-lang-rust" in node.get("classes", [])
                )
            )
        ):
            if group.parent is not None:
                group.parent.remove(group)
    _pages(app.env)[page] = {"entries": entries, "python_only": python_only}


def _purge(app, env, docname: str) -> None:
    _pages(env).pop(docname, None)


def _merge(app, env, docnames, other) -> None:
    _pages(env).update({page: record for page, record in _pages(other).items() if page in docnames})


def _write_manifest(app, exception) -> None:
    if exception is not None or app.builder.format != "html":
        return
    pages = sorted(_pages(app.env).items())
    manifest = {
        "version": 1,
        "entries": [row for _, record in pages for row in record["entries"]],
        "python_only_pages": [page for page, record in pages if record["python_only"]],
    }
    (Path(app.outdir) / "code_lang.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _has_header_slot(app) -> bool:
    if app.config.html_theme != "nvidia_sphinx_theme":
        return False
    try:
        if version("nvidia-sphinx-theme") != _FOCUS_THEME:
            return False
        header = files("pydata_sphinx_theme").joinpath(
            "theme", "pydata_sphinx_theme", "sections", "header.html"
        )
        return "for navbar_item in theme_navbar_end" in header.read_text(encoding="utf-8")
    except (OSError, PackageNotFoundError, ModuleNotFoundError):
        return False


def _assets(app) -> None:
    if app.config.code_lang_enabled and app.builder.format == "html":
        app.add_css_file("code-lang.css")
        app.add_js_file("code-lang.js", defer="defer")
        app._pulse_code_lang_header_slot = _has_header_slot(app)


def _page_context(app, pagename, templatename, context, doctree) -> None:
    if not app.config.code_lang_enabled:
        return
    context["pulse_code_lang_bootstrap"] = _BOOTSTRAP
    if getattr(app, "_pulse_code_lang_header_slot", False):
        navbar = context.get("theme_navbar_end") or ()
        if isinstance(navbar, str):
            navbar = [item.strip() for item in navbar.split(",") if item.strip()]
        context["theme_navbar_end"] = [_SLOT, *navbar]
    else:
        context["body"] = "<div data-pulse-code-lang-slot></div>" + (context.get("body") or "")


def setup(app):
    app.add_config_value("code_lang_enabled", False, "env", types={bool})
    app.add_directive("rust-code", RustCode)
    app.add_directive("rust-output", RustOutput)
    app.add_directive("lang-only", LangOnly)
    app.add_directive("rust-page", RustPage)
    app.add_role("lang-py", _role)
    app.add_role("lang-rs", _role)
    app.add_node(LanguageNote, html=(_visit_note, _depart_note))
    app.connect("builder-inited", _assets)
    app.connect("doctree-read", _pair_direction)
    app.connect("env-purge-doc", _purge)
    app.connect("env-merge-info", _merge)
    app.connect("html-page-context", _page_context, priority=800)
    app.connect("build-finished", _write_manifest)
    return {"env_version": 1, "parallel_read_safe": True, "parallel_write_safe": True}
