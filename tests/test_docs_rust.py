# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Rust snippet report and generated output contracts."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "docs-rust.py"
PAGE = """\
.. tab-item:: Transmons

   .. code-block:: python

      print(11)

   .. rust-code:: tutorials/numbers.rs
      :region: value

   .. code-block:: text
      :class: output

      11

   .. rust-output::

      12

.. code-block:: python

   print(22)

.. rust-code:: pending

.. code-block:: python

   print(33)
"""
SNIPPET = """\
fn main() {
    // [docs:value]
    println!("12");
    // [/docs:value]
}
"""


def run(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOL), "--root", str(root), *args],
        text=True,
        capture_output=True,
        check=False,
    )


def fixture(root: Path, version: str = "0.1.0") -> Path:
    paths = {
        "docs/rust/Cargo.toml": (
            "# BEGIN GENERATED docs-rust examples\n# END GENERATED docs-rust examples\n"
        ),
        "docs/rust/tutorials/numbers.rs": SNIPPET,
        "docs/tutorial.rst": PAGE,
        "rust/Cargo.toml": f'[workspace.package]\nversion = "{version}"\n',
    }
    for filename, content in paths.items():
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root / "docs/tutorial.rst"


def test_rust_only_output_and_generated_cargo_example(tmp_path: Path):
    fixture(tmp_path)
    initial = run(tmp_path)
    assert initial.returncode == 0, initial.stderr
    status = run(tmp_path, "--check", "--report")
    assert status.returncode == 0, status.stderr
    assert "| tutorial | — | 1 | 0 | 1 | 1 |" in status.stdout
    expected = tmp_path / "docs/rust/expected/tutorials--numbers.json"
    assert json.loads(expected.read_text(encoding="utf-8"))["regions"]["value"]["output"] == "12"
    manifest = tmp_path / "docs/rust/Cargo.toml"
    assert 'name = "tutorials--numbers"' in manifest.read_text(encoding="utf-8")
    expected.write_text("{}\n", encoding="utf-8")
    changed = run(tmp_path, "--check")
    assert changed.returncode == 1
    assert "tutorials--numbers.json" in changed.stderr


def test_standalone_rust_output_is_checked_without_counting_as_a_pair(tmp_path: Path):
    page = fixture(tmp_path)
    page.write_text(
        ".. lang-only:: rust\n\n"
        "   .. rust-code:: tutorials/numbers.rs\n"
        "      :region: value\n"
        "      :standalone:\n\n"
        "   .. code-block:: text\n"
        "      :class: output\n\n"
        "      12\n",
        encoding="utf-8",
    )
    generated = run(tmp_path)
    assert generated.returncode == 0, generated.stderr
    checked = run(tmp_path, "--check", "--report")
    assert checked.returncode == 0, checked.stderr
    assert "| tutorial |" not in checked.stdout
    expected = tmp_path / "docs/rust/expected/tutorials--numbers.json"
    assert json.loads(expected.read_text(encoding="utf-8"))["regions"]["value"]["output"] == "12"


def test_missing_is_required_at_1_0_and_pending_is_accepted(tmp_path: Path):
    page = fixture(tmp_path, "1.0.0")
    assert run(tmp_path).returncode == 0
    status = run(tmp_path, "--check")
    assert status.returncode == 1
    assert "unmarked Python code blocks" in status.stderr
    page.write_text(PAGE + "\n.. rust-code:: pending\n", encoding="utf-8")
    status = run(tmp_path, "--check")
    assert status.returncode == 0, status.stderr


def test_dangling_marker_is_an_error_before_1_0(tmp_path: Path):
    page = fixture(tmp_path)
    page.write_text(PAGE + "\nUnpaired prose.\n\n.. rust-code:: pending\n", encoding="utf-8")
    status = run(tmp_path)
    assert status.returncode == 1
    assert "dangling rust-code" in status.stderr


def test_example_fragment_source_keeps_the_runnable_documentation_example(tmp_path: Path):
    page = fixture(tmp_path)
    text = page.read_text(encoding="utf-8").replace(
        ":region: value",
        ":region: value\n      :example-source: src/numbers.rs",
        1,
    )
    page.write_text(text, encoding="utf-8")
    source = tmp_path / "examples/rust/src/numbers.rs"
    source.parent.mkdir(parents=True)
    source.write_text(SNIPPET, encoding="utf-8")
    initial = run(tmp_path)
    assert initial.returncode == 0, initial.stderr
    status = run(tmp_path, "--check")
    assert status.returncode == 0, status.stderr
    expected = tmp_path / "docs/rust/expected/tutorials--numbers.json"
    assert json.loads(expected.read_text(encoding="utf-8"))["source"] == "tutorials/numbers.rs"

    page.write_text(
        text.replace("src/numbers.rs", "../../docs/rust/tutorials/numbers.rs"),
        encoding="utf-8",
    )
    rejected = run(tmp_path, "--check")
    assert rejected.returncode == 1
    assert "under examples/rust" in rejected.stderr


def test_full_parity_requires_docs_waiver_approval(tmp_path: Path):
    page = fixture(tmp_path)
    approvals = tmp_path / "rust/WAIVERS_APPROVED.toml"
    approvals.write_text('[approved]\n"plotting" = "Owner approval"\n', encoding="utf-8")
    assert run(tmp_path).returncode == 0
    pending = run(tmp_path, "--strict")
    assert pending.returncode == 1
    assert "Rust block is pending" in pending.stderr
    assert "Rust block is missing" in pending.stderr
    waiver = ".. rust-code:: waived\n   :reason: Python figure API.\n   :waiver: plotting\n"
    page.write_text(
        PAGE.replace(".. rust-code:: pending\n", waiver) + "\n" + waiver, encoding="utf-8"
    )
    assert run(tmp_path, "--strict").returncode == 0
    approvals.write_text("[approved]\n", encoding="utf-8")
    missing_approval = run(tmp_path, "--strict")
    assert missing_approval.returncode == 1
    assert "needs an approved language waiver ID" in missing_approval.stderr


def test_rust_qec_server_configuration_matches_the_python_example():
    examples = TOOL.parents[1] / "examples"
    python = ast.parse((examples / "27_realtime_decoding.py").read_text(encoding="utf-8"))
    [configuration] = [
        ast.literal_eval(call.args[0])
        for call in ast.walk(python)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "configure_decoders_from_str"
    ]
    rust = (examples / "rust/27_realtime_decoding.rs").read_text(encoding="utf-8")
    region = rust.split("// [docs:qec_decoder_config]\n", 1)[1].split(
        "// [/docs:qec_decoder_config]", 1
    )[0]
    yaml = region.split('r#"', 1)[1].rsplit('"#;', 1)[0]
    assert yaml == configuration
