# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The strict Rust ledger catches new Python APIs before Rust support is added."""

import runpy
from pathlib import Path


def checker():
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/check-rust-parity.py"))


def test_strict_inventory_detects_new_members_and_keyword_options(tmp_path):
    tools = checker()
    package = tmp_path / tools["PACKAGE"]
    package.mkdir(parents=True)
    (package / "ops").mkdir()
    (package / "ops/__init__.py").touch()
    (package / "__init__.py").write_text(
        'from ._example import Reader as Reader\n__all__ = ["Reader"]\n'
    )
    (package / "_example.py").write_text(
        "class Base:\n"
        "    @property\n"
        "    def result(self): ...\n"
        "class Reader(Base):\n"
        "    def run(self, shots, /, *, timing=None): ...\n"
    )
    names = tools["public_names"](tmp_path)
    surface = tools["strict_inventory"](tmp_path, names)
    symbols = {"cudaq_pulse.Reader": {"status": "pending"}}
    errors = tools["check_strict_inventory"](surface, symbols, {})
    assert any("Reader.result" in error for error in errors)
    assert any("Reader.run" in error for error in errors)
    assert any("options.timing" in error for error in errors)
    assert all("options.shots" not in error for error in errors)

    symbols["cudaq_pulse.Reader.result"] = {"status": "pending"}
    symbols["cudaq_pulse.Reader.run"] = {
        "status": "pending",
        "options": {"timing": {"status": "pending"}},
    }
    assert tools["check_strict_inventory"](surface, symbols, {}) == []
    assert tools["check_symbols"](names, symbols, additional_names=surface["members"]) == []


def test_language_waiver_requires_a_compiled_rust_alternative():
    tools = checker()
    name = "cudaq_pulse.Kernel"
    entry = {"status": "waived", "category": "language", "test": "kernel::test_port"}
    approvals = {name: "Owner approval"}
    assert tools["check_language_waiver"](name, entry, approvals)
    entry["alternative"] = "cudaq_pulse::Kernel"
    assert tools["check_language_waiver"](name, entry, approvals) == []
    assert "pub use cudaq_pulse::Kernel" in tools["render_rust_symbols"]({name: entry})


def test_public_field_parity_compiles_the_field_access():
    tools = checker()
    name = "cudaq_pulse.Estimate.truth"
    entry = {
        "status": "done",
        "rust": "cudaq_pulse::Estimate::truth",
        "rust_kind": "field",
        "test": "estimate::field_oracle",
    }
    assert tools["check_symbols"]({name}, {name: entry}) == []
    rendered = tools["render_rust_symbols"]({name: entry})
    assert "fn parity_public_fields()" in rendered
    assert "|record: &cudaq_pulse::Estimate|" in rendered
    assert "let _ = &record.truth;" in rendered
    assert "pub use" not in rendered
    invalid = {**entry, "rust": "cudaq_pulse::truth"}
    assert any(
        "type path followed by a field" in error
        for error in tools["check_symbols"]({name}, {name: invalid})
    )


def test_kernel_operation_parity_requires_compile_and_rustdoc_evidence(tmp_path):
    tools = checker()
    name = "cudaq_pulse.ops.drive"
    entry = {
        "status": "done",
        "rust": "cudaq_pulse::kernel",
        "rust_kind": "operation",
        "rust_operation": "drive",
        "rust_operation_args": "&mut line, square(40, 0.25)?",
        "rust_operation_setup": "let mut line = drive_line(&qudit(0)?)?;",
        "test": "kernel_macro_corpus::drive_matches_python",
    }
    symbols = {name: entry}
    assert tools["check_symbols"]({name}, symbols) == []
    for key, message in [
        ("rust_operation", "needs a bare operation"),
        ("rust_operation_args", "needs Rust operation arguments"),
        ("test", "needs a parity test"),
    ]:
        invalid = {field: value for field, value in entry.items() if field != key}
        errors = tools["check_symbols"]({name}, {name: invalid})
        assert any(message in error for error in errors)

    proof = tools["render_rust_symbols"](symbols)
    assert "#[cudaq_pulse::kernel]" in proof
    assert "    let mut line = drive_line(&qudit(0)?)?;" in proof
    assert "    drive(&mut line, square(40, 0.25)?)?;" in proof

    crate = tmp_path / "cudaq_pulse"
    crate.mkdir()
    page = crate / "attr.kernel.html"
    page.write_text("<h1>kernel</h1>")
    assert tools["check_rustdoc_pages"](tmp_path, symbols) == [
        f"{name}: cudaq_pulse::kernel does not document the bare `drive` operation."
    ]
    symbols["cudaq_pulse.Kernel"] = {"status": "done", "rust": "cudaq_pulse::Kernel"}
    symbols["cudaq_pulse.kernel"] = {"status": "done", "rust": "cudaq_pulse::kernel"}
    fragments = tools["render_rustdoc_links"](tmp_path, symbols)
    fragment = fragments[tools["KERNEL_MACRO_DOC"]]
    assert f"[{name}]" in fragment
    assert "[cudaq_pulse.kernel]" in fragment
    assert "[cudaq_pulse.Kernel]" in fragments[tools["PYTHON_LINKS"] / "Kernel.md"]
    page.write_text(fragment)
    assert tools["check_rustdoc_pages"](tmp_path, {name: entry}) == []


def test_strict_inventory_records_generated_dataclass_api(tmp_path):
    tools = checker()
    package = tmp_path / tools["PACKAGE"]
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "from dataclasses import dataclass, field\n"
        "from dataclasses import dataclass as _made_when_used\n"
        "from typing import ClassVar\n"
        "from ._errors import _dataclass_when_used\n"
        "@dataclass(kw_only=True)\n"
        "class Options:\n"
        "    shots: int = 5\n"
        "    cache: int = field(init=False, default=0)\n"
        "    version: ClassVar[int] = 2\n"
        "@dataclass(repr=False)\n"
        "class Result:\n"
        "    value: float\n"
        "    def __init__(self, value, /): ...\n"
        "@_dataclass_when_used(frozen=True)\n"
        "class Usage:\n"
        "    cycles: int\n"
        "    cache: int = field(init=False, default=0)\n"
        "@_made_when_used(frozen=True)\n"
        "class Problem:\n"
        "    message: str\n"
        "    version: ClassVar[int] = 2\n"
        "@_made_when_used(repr=False, init=False)\n"
        "class WithoutGeneratedMethods:\n"
        "    hidden: int\n"
    )
    public = {
        f"cudaq_pulse.{name}"
        for name in ("Options", "Result", "Usage", "Problem", "WithoutGeneratedMethods")
    }
    inventory = tools["strict_inventory"](tmp_path, public)
    assert inventory["options"] == {
        "cudaq_pulse.Options.shots",
        "cudaq_pulse.Usage.cycles",
        "cudaq_pulse.Problem.message",
    }
    assert inventory["repr"] == {"cudaq_pulse.Options", "cudaq_pulse.Usage", "cudaq_pulse.Problem"}


def test_rustdoc_check_resolves_reexports_and_rejects_missing_fields(tmp_path):
    crate = tmp_path / "cudaq_pulse"
    module = crate / "report"
    module.mkdir(parents=True)
    (crate / "index.html").write_text(
        '<dt id="reexport.report"><code>pub use <a href="report/index.html">report</a>;</code></dt>'
        '<dt><code>pub use <a class="mod" href="report/index.html">report</a>::*;</code></dt>'
    )
    (module / "index.html").write_text(
        '<dt id="reexport.Summary"><code>pub use <a href="struct.Report.html">'
        "Report</a> as Summary;</code></dt>"
    )
    (module / "struct.Report.html").write_text(
        '<span id="structfield.shots">shots</span><section id="method.samples">samples</section>'
    )
    symbols = {
        "Report.shots": {"status": "done", "rust": "cudaq_pulse::Report::shots"},
        "Report.samples": {"status": "done", "rust": "cudaq_pulse::report::Summary::samples"},
        "Report.hidden": {"status": "done", "rust": "cudaq_pulse::Report::hidden"},
        "Report.extra": {"status": "pending"},
    }
    assert checker()["check_rustdoc_pages"](tmp_path, symbols) == [
        "Report.hidden: cudaq_pulse::Report::hidden does not resolve in the Rust API documentation."
    ]
