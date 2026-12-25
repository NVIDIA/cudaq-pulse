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
    entry["alternative"] = "cudaq_pulse::builder::Kernel"
    assert tools["check_language_waiver"](name, entry, approvals) == []
    assert "pub use cudaq_pulse::builder::Kernel" in tools["render_rust_symbols"]({name: entry})


def test_strict_inventory_records_generated_dataclass_api(tmp_path):
    tools = checker()
    package = tmp_path / tools["PACKAGE"]
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "from dataclasses import dataclass, field\n"
        "from typing import ClassVar\n"
        "@dataclass(kw_only=True)\n"
        "class Options:\n"
        "    shots: int = 5\n"
        "    cache: int = field(init=False, default=0)\n"
        "    version: ClassVar[int] = 2\n"
        "@dataclass(repr=False)\n"
        "class Result:\n"
        "    value: float\n"
        "    def __init__(self, value, /): ...\n"
    )
    inventory = tools["strict_inventory"](tmp_path, {"cudaq_pulse.Options", "cudaq_pulse.Result"})
    assert inventory["options"] == {"cudaq_pulse.Options.shots"}
    assert inventory["repr"] == {"cudaq_pulse.Options"}
