# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the documentation language switch with the pinned theme and tabs."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_DOCS = _ROOT / "docs"

_PAGE = """Language variants
=================

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         send("python")

      .. rust-code:: tutorial.rs
         :region: step

      .. code-block:: text
         :class: output

         Python result

      .. rust-output::

         Rust result

   .. tab-item:: Cats
      :sync: cat-qubits

      .. code-block:: python

         cat_python()

      .. rust-code:: waived
         :reason: Requires a Python model.

.. literalinclude:: listing.py
   :language: python
   :caption: Included source

.. rust-code:: pending

.. code-block:: python

   python_only_for_now()

.. lang-only:: rust

   Rust-only prose.

:lang-py:`Python inline` :lang-rs:`Rust inline`

.. toctree::
   :hidden:

   notes
   api/kernel
"""
_RUST = """fn main() {
    // [docs:step]
    test_marker(); // docs:hide
    println!("rust");
    // [/docs:step]
}
"""


@pytest.fixture
def source(tmp_path):
    pytest.importorskip("sphinx_design")
    pytest.importorskip("nvidia_sphinx_theme")
    if version("nvidia-sphinx-theme") != "0.0.9.post1":
        pytest.skip("requires the NVIDIA theme pinned in uv.lock")
    if version("sphinx-design") != "0.8.0":
        pytest.skip("requires sphinx-design 0.8.0")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "conf.py").write_text(
        'import sys\nsys.path.insert(0, "_ext")\n'
        'project = "Code language fixture"\n'
        'extensions = ["sphinx_design", "code_lang", "search_aliases"]\n'
        'html_theme = "nvidia_sphinx_theme"\n'
        'html_static_path = ["_static"]\n'
        'templates_path = ["_templates"]\n'
        "code_lang_enabled = True\n",
        encoding="utf-8",
    )
    for folder in ("_ext", "_static", "_templates/components", "rust", "api"):
        (docs / folder).mkdir(parents=True, exist_ok=True)
    for file in (
        "_ext/code_lang.py",
        "_ext/search_aliases.py",
        "_static/code-lang.js",
        "_static/code-lang.css",
        "_templates/layout.html",
        "_templates/components/pulse-code-lang-slot.html",
    ):
        shutil.copyfile(_DOCS / file, docs / file)
    (docs / "index.rst").write_text(_PAGE, encoding="utf-8")
    (docs / "listing.py").write_text("included_code()\n", encoding="utf-8")
    (docs / "notes.rst").write_text(
        "An alternate page\n=================\n\n"
        ".. rust-page:: python-only\n\n"
        ".. code-block:: python\n\n   py_page()\n",
        encoding="utf-8",
    )
    (docs / "api/kernel.rst").write_text(
        "Kernels\n=======\n\n.. py:class:: cudaq_pulse.Kernel\n", encoding="utf-8"
    )
    (docs / "rust/tutorial.rs").write_text(_RUST, encoding="utf-8")
    (tmp_path / "rust").mkdir()
    (tmp_path / "rust/PARITY.toml").write_text(
        '[docs]\ntracking_issue = "https://example.test/issues/1"\n'
        "[symbols]\n"
        '"cudaq_pulse.Kernel" = {status = "done", rust = "cudaq_pulse::KernelBuilder"}\n',
        encoding="utf-8",
    )
    return docs


def _run_sphinx(source, *args, success=True):
    output = source.parent / "html"
    result = subprocess.run(
        [sys.executable, "-m", "sphinx", "-W", "-j", "1", "-b", "html", *args, ".", str(output)],
        cwd=source,
        capture_output=True,
        text=True,
        check=False,
    )
    if success:
        assert result.returncode == 0, result.stdout + result.stderr
    return output, result


def _html(output, page="index"):
    if os.environ.get("CUDAQ_PULSE_REQUIRE_DOCS_SITE"):
        bs4 = import_module("bs4")
    else:
        bs4 = pytest.importorskip("bs4")
    return bs4.BeautifulSoup((output / f"{page}.html").read_text(encoding="utf-8"), "html.parser")


def test_pairs_and_manifest(source):
    output, _ = _run_sphinx(source)
    soup = _html(output)
    slot = soup.select_one("header .navbar-header-items__end [data-pulse-code-lang-slot]")
    assert slot is not None
    control = soup.select_one("template#pulse-code-lang-template fieldset")
    assert control is not None
    assert str(control.legend.string) == "Code"
    assert [str(label.contents[-1]).strip() for label in control.select("label")] == [
        "Python",
        "Rust",
    ]
    assert control.select_one("[aria-live=polite]") is not None
    panel = soup.select_one(".sd-tab-content")
    assert panel is not None
    variants = panel.select(".pulse-code .pulse-lang-python, .pulse-code .pulse-lang-rust")
    assert len(variants) == 4
    assert all(not variant.has_attr("hidden") for variant in variants)
    assert "test_marker" not in panel.get_text()
    assert panel.select_one(".pulse-lang-rust .highlight-rust") is not None
    assert "Rust result" in panel.select(".pulse-lang-rust")[1].get_text()
    assert soup.select_one(".pulse-lang-rust").get_text(strip=True).startswith("Rust")
    assert "Python only: Requires a Python model." in soup.get_text()
    pending = soup.select(".pulse-lang-note a[href='https://example.test/issues/1']")
    assert len(pending) == 2
    assert "Rust-only prose." in soup.get_text()
    assert soup.select_one("span.pulse-lang-rust").get_text() == "Rust inline"

    manifest = json.loads((output / "code_lang.json").read_text(encoding="utf-8"))
    assert manifest["version"] == 1
    assert manifest["python_only_pages"] == ["notes"]
    assert [row["status"] for row in manifest["entries"]] == [
        "done",
        "waived",
        "pending",
        "missing",
        "waived",
    ]
    assert manifest["entries"][0]["file"] == "tutorial.rs"
    assert manifest["entries"][0]["region"] == "step"
    assert all(row["line"] > 0 for row in manifest["entries"])
    assert len(_html(output, "notes").select("[role=note]")) == 1
    search = (output / "searchindex.js").read_text(encoding="utf-8").lower()
    assert "kernelbuilder" in search and "cudaq_pulse::kernelbuilder" in search


def test_disabled_by_default_in_project(source):
    output, _ = _run_sphinx(source, "-D", "code_lang_enabled=0")
    soup = _html(output)
    assert soup.select_one("#pulse-code-lang-template") is None
    assert soup.select_one(".pulse-code") is None
    assert "Rust-only prose." not in soup.get_text()
    assert "python_only_for_now" in soup.get_text()
    assert (output / "code_lang.json").is_file()


def test_paired_snippet_can_have_rust_only_output(source):
    page = source / "index.rst"
    text = page.read_text(encoding="utf-8")
    shared_output = (
        "      .. code-block:: text\n         :class: output\n\n         Python result\n\n"
    )
    page.write_text(text.replace(shared_output, ""), encoding="utf-8")
    output, _ = _run_sphinx(source)
    rust_output = _html(output).select_one(".sd-tab-content .pulse-lang-rust .output")
    assert rust_output is not None
    assert "Rust result" in rust_output.get_text()

    output, _ = _run_sphinx(source, "-D", "code_lang_enabled=0")
    assert "Rust result" not in _html(output).get_text()


def test_the_built_site_switches_the_rust_getting_started_and_tutorial():
    output = _ROOT / "build" / "docs" / "docs" / "html"
    if not (output / "index.html").is_file():
        if os.environ.get("CUDAQ_PULSE_REQUIRE_DOCS_SITE"):
            pytest.fail("build/docs/docs/html holds no site")
        pytest.skip("needs the site that the docs preset builds")

    getting_started = _html(output, "getting_started")
    assert getting_started.select_one("header [data-pulse-code-lang-slot]")
    assert getting_started.select_one(".pulse-lang-rust .highlight-rust")

    manifest = json.loads((output / "code_lang.json").read_text())
    getting_started_regions = {
        row["region"]
        for row in manifest["entries"]
        if row["page"] == "getting_started" and row["status"] == "done"
    }
    assert {"hello_world", "sweep"} <= getting_started_regions
    pending_page = next(
        (row["page"] for row in manifest["entries"] if row["status"] == "pending"), None
    )
    if pending_page is not None:
        tracking = tomllib.loads((_ROOT / "rust" / "PARITY.toml").read_text())["docs"][
            "tracking_issue"
        ]
        assert _html(output, pending_page).select_one(f".pulse-lang-note a[href='{tracking}']")

    page = "tutorials/first_pulse_program"
    done = [row for row in manifest["entries"] if row["page"] == page and row["status"] == "done"]
    compile_regions = {
        (f"{page}-{target}.rs", region)
        for target in ("transmons", "cat-qubits", "neutral-atoms")
        for region in ("target", "kernel", "schedule", "mlir")
    }
    assert compile_regions <= {(row["file"], row["region"]) for row in done}
    tutorial = _html(output, page)
    rust_code = tutorial.select(".sd-tab-content .pulse-code .pulse-lang-rust .highlight-rust")
    assert len(rust_code) == len(done)
    for page, count in [
        ("tutorials/control_electronics", 26),
        ("user_guide/hardware_composition", 8),
        ("user_guide/writing_backends", 5),
    ]:
        assert page not in manifest["python_only_pages"]
        paired = [row for row in manifest["entries"] if row["page"] == page]
        assert len(paired) == count
        assert all(row["status"] == "done" for row in paired)
        assert (
            len(_html(output, page).select(".pulse-code .pulse-lang-rust .highlight-rust")) == count
        )


def test_header_fallback(source):
    output, _ = _run_sphinx(source, "-D", "html_theme=alabaster")
    soup = _html(output)
    assert soup.select_one("header [data-pulse-code-lang-slot]") is None
    assert soup.select_one("[data-pulse-code-lang-slot]") is not None


def test_malformed_regions_and_unpaired_directives_fail_with_warnings(source):
    page = source / "index.rst"
    text = page.read_text(encoding="utf-8")
    page.write_text(text.replace(":region: step", ":region: absent"), encoding="utf-8")
    _, failure = _run_sphinx(source, success=False)
    assert failure.returncode != 0
    assert "one ordered pair of region markers" in failure.stderr

    page.write_text(text + "\n.. rust-code:: pending\n", encoding="utf-8")
    _, failure = _run_sphinx(source, success=False)
    assert failure.returncode != 0
    assert "dangling rust-code directive" in failure.stderr


def test_browser_persistence_with_target_tabs(source):
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CUDAQ_PULSE_REQUIRE_NODE") == "1":
            pytest.fail("the docs workflow requires Node")
        pytest.skip("Node is not installed")
    output, _ = _run_sphinx(source)
    soup = _html(output)
    bootstrap = next(
        str(script.string)
        for script in soup.head.select("script")
        if "cudaq-pulse.lang" in str(script.string)
    )
    args = [
        node,
        str(Path(__file__).with_name("docs_code_lang_node.cjs")),
        bootstrap,
        str(output / "_static/code-lang.js"),
        str(output / "_static/design-tabs.js"),
    ]
    subprocess.run(args, check=True)
