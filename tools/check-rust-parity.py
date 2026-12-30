#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check Rust parity coverage without importing or building cudaq-pulse."""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import tomllib
from collections import Counter
from collections.abc import Iterator, Set
from functools import cache
from importlib.util import resolve_name
from pathlib import Path
from typing import Any
from urllib.parse import quote

PACKAGE = Path("core/frontend/cudaq_pulse")
PARITY = Path("rust/PARITY.toml")
SYSTEMS = Path("rust/systems_subset.toml")
WAIVERS = Path("rust/WAIVERS_APPROVED.toml")
RUST_SYMBOLS = Path("rust/cudaq-pulse/tests/parity_symbols.rs")
ERROR_CLASSES = Path("tests/parity/fixtures/frontend_error_classes.json")
PACKED_SCHEMA = Path("core/schema/packed.toml")
RUST_DOCS = Path("rust/cudaq-pulse/src")
ELECTRONICS_DOCS = Path("rust/cudaq-pulse-electronics/src")
CODEC_DOCS = Path("rust/cudaq-pulse-codec/src")
RUST_DOC_ROOTS = (RUST_DOCS, ELECTRONICS_DOCS, CODEC_DOCS)
ELECTRONICS_BACKLINK_ITEMS = {
    ("classical", "calibration", "GoldenSection"),
    ("classical", "calibration", "NelderMead"),
    ("classical", "calibration", "golden_section_step"),
    ("classical", "calibration", "nelder_mead_step"),
    ("controller", "Capability"),
    ("controller", "ControllerSettings"),
    ("controller", "CouplingLine"),
    ("controller", "CouplingLineOptions"),
    ("controller", "DriveLine"),
    ("controller", "DriveLineOptions"),
    ("controller", "LineOptions"),
    ("controller", "OpClass"),
    ("controller", "ReadoutLine"),
    ("controller", "UpdateBus"),
    ("controller", "WaveformMemoryScope"),
    ("system", "drift", "ConstantRate"),
    ("system", "drift", "LogWalk"),
    ("system", "drift", "OrnsteinUhlenbeck"),
    ("system", "drift", "RandomWalk"),
    ("system", "drift", "Telegraph"),
    ("units", "MS"),
    ("units", "NS"),
    ("units", "RoundDirection"),
    ("units", "S"),
    ("units", "Time"),
    ("units", "US"),
}
CODEC_BACKEND_ITEMS = {
    "BackendError",
    "BackendProblem",
    "FlatCondition",
    "FlatEvent",
    "FlatGain",
    "FlatLimits",
    "FlatLine",
    "FlatLink",
    "FlatProgram",
    "FORMAT",
    "GROUP",
    "MissingBackend",
    "PeerLatency",
    "STRUCTURED_FORMAT",
    "TimedInstruction",
}
FRONTEND_EXPORT_ITEMS = {
    "ExportOptions",
    "ExportRole",
    "ExportSymbol",
    "ExportSymbolValue",
    "WaveformError",
    "sample_waveform",
    "sample_waveform_at",
}
PYTHON_LINKS = RUST_DOCS / "python_links"
PYTHON_LINK_INDEX = RUST_DOCS / "python_links.rs"
PYTHON_DOCS_URL = "https://nvidia.github.io/cudaq-pulse/"
KERNEL_MACRO = "cudaq_pulse::kernel"
KERNEL_MACRO_DOC = PYTHON_LINKS / "kernel_macro.md"

_CORE_CLASSES = {
    "_device.py": ("QuantumSystem",),
    "compiler.py": ("ScheduledKernel",),
    "kernel/_kernel.py": ("Kernel", "CompiledKernel"),
}
_AUTODOC = re.compile(
    r"^\s*\.\.\s+(?P<directive>autofunction|autoclass|automethod|autodata|autoexception|"
    r"currentmodule|module)"
    r"::\s+~?(?P<name>[\w.]+)",
    re.MULTILINE,
)
_RUST_PATH = re.compile(r"(?:[a-zA-Z_]\w*::)+[a-zA-Z_]\w*")
_RUST_OPERATION = re.compile(r"[a-z][a-z0-9_]*")
_RUST_TYPE_PATH = r"(?:[a-zA-Z_]\w*::)*[a-zA-Z_]\w*"
_RUST_TYPE_TUPLE = rf"\({_RUST_TYPE_PATH}(?:, {_RUST_TYPE_PATH})+\)"
_RUST_GENERIC_ARG = rf"(?:{_RUST_TYPE_PATH}|{_RUST_TYPE_TUPLE})"
_RUST_CALLBACK_TYPE = rf"(?:{_RUST_TYPE_PATH}|\[{_RUST_TYPE_PATH}; [0-9]+\])"
_RUST_ARG_TYPE = re.compile(
    rf"(?:{_RUST_TYPE_PATH}(?:<(?:'static|{_RUST_GENERIC_ARG}(?:, {_RUST_GENERIC_ARG})*)>)?"
    rf"|fn\((?:&?{_RUST_CALLBACK_TYPE}(?:, &?{_RUST_CALLBACK_TYPE})*)?\) -> {_RUST_CALLBACK_TYPE})"
)
_FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)


def parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def conditional_statements(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    for statement in body:
        yield statement
        if isinstance(statement, ast.If):
            yield from conditional_statements(statement.body)
            yield from conditional_statements(statement.orelse)


def assigned_values(tree: ast.Module, name: str) -> list[ast.expr]:
    values = []
    for statement in conditional_statements(tree.body):
        if isinstance(statement, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == name for t in statement.targets):
                values.append(statement.value)
        elif isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
            target = statement.target
            if isinstance(target, ast.Name) and target.id == name and statement.value is not None:
                values.append(statement.value)
    return values


def string_sequence(node: ast.expr) -> set[str]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return string_sequence(node.left) | string_sequence(node.right)
    if isinstance(node, (ast.List, ast.Set, ast.Tuple)):
        return {string_literal(item) for item in node.elts}
    raise ValueError(f"expected a literal sequence of names at line {node.lineno}")


def string_literal(node: ast.expr) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    raise ValueError(f"expected a string literal at line {node.lineno}")


def public_names(root: Path) -> set[str]:
    names: set[str] = set()
    for path in sorted((root / PACKAGE).rglob("*.py")):
        parts = path.relative_to(root / PACKAGE).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if any(part.startswith("_") for part in parts):
            continue

        prefix = ".".join(("cudaq_pulse", *parts))
        tree = parse(path)
        try:
            for value in assigned_values(tree, "__all__"):
                names.update(f"{prefix}.{item}" for item in string_sequence(value))
            for statement in conditional_statements(tree.body):
                if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
                    continue
                call = statement.value
                func = call.func
                if (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "__all__"
                ):
                    if len(call.args) != 1 or call.keywords:
                        raise ValueError(f"cannot enumerate __all__ at line {call.lineno}")
                    if func.attr == "append":
                        names.add(f"{prefix}.{string_literal(call.args[0])}")
                    elif func.attr == "extend":
                        names.update(f"{prefix}.{i}" for i in string_sequence(call.args[0]))
                    else:
                        raise ValueError(
                            f"cannot enumerate __all__.{func.attr} at line {call.lineno}"
                        )
        except ValueError as error:
            raise ValueError(f"{path.relative_to(root)}: {error}") from error

    for path in sorted((root / "docs/api").glob("*.rst")):
        module = "cudaq_pulse"
        for match in _AUTODOC.finditer(path.read_text(encoding="utf-8")):
            directive, name = match.group("directive", "name")
            if directive in {"module", "currentmodule"}:
                module = name
                continue
            if not name.startswith("cudaq_pulse."):
                name = f"{module}.{name}"
            if name.startswith("cudaq_pulse."):
                names.add(name)

    for filename, classes in _CORE_CLASSES.items():
        exported = [name for name in classes if f"cudaq_pulse.{name}" in names]
        if not exported:
            continue
        tree = parse(root / PACKAGE / filename)
        for name in exported:
            cls = next(
                (
                    item
                    for item in tree.body
                    if isinstance(item, ast.ClassDef) and item.name == name
                ),
                None,
            )
            if cls is None:
                raise ValueError(f"{PACKAGE / filename}: cannot find public class {name}")
            names.update(
                f"cudaq_pulse.{name}.{member.name}"
                for member in conditional_statements(cls.body)
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not member.name.startswith("_")
            )

    # The expectation statement has a builder record before it joins ops.__all__.
    ops = parse(root / PACKAGE / "ops/__init__.py")
    if any(
        isinstance(item, ast.ImportFrom)
        and item.module == "kernel._expectation"
        and any(alias.name == "expectation" for alias in item.names)
        for item in ast.walk(ops)
    ):
        names.add("cudaq_pulse.ops.expectation")
    return names


def source_index(root: Path) -> tuple[dict[str, ast.stmt], dict[str, str]]:
    definitions: dict[str, ast.stmt] = {}
    aliases: dict[str, str] = {}
    for path in sorted((root / PACKAGE).rglob("*.py")):
        parts = path.relative_to(root / PACKAGE).with_suffix("").parts
        is_package = parts[-1] == "__init__"
        module = ".".join(("cudaq_pulse", *(parts[:-1] if is_package else parts)))
        package = module if is_package else module.rpartition(".")[0]
        for item in conditional_statements(parse(path).body):
            if isinstance(item, (*_FUNCTION, ast.ClassDef)):
                definitions.setdefault(f"{module}.{item.name}", item)
            elif isinstance(item, ast.ImportFrom):
                source = item.module or ""
                if item.level:
                    source = resolve_name("." * item.level + source, package)
                for imported in item.names:
                    name = imported.asname or imported.name
                    aliases.setdefault(f"{module}.{name}", f"{source}.{imported.name}")
            elif isinstance(item, ast.Import):
                for imported in item.names:
                    name = imported.asname or imported.name.partition(".")[0]
                    source = imported.name if imported.asname else name
                    aliases.setdefault(f"{module}.{name}", source)
            elif isinstance(item, ast.Assign) and isinstance(item.value, ast.Name):
                for target in item.targets:
                    if isinstance(target, ast.Name):
                        aliases.setdefault(f"{module}.{target.id}", f"{module}.{item.value.id}")
    return definitions, aliases


def canonical_name(name: str, definitions: dict[str, ast.stmt], aliases: dict[str, str]) -> str:
    seen_aliases = set()
    while name not in definitions:
        parts = name.split(".")
        for end in range(len(parts), 0, -1):
            prefix = ".".join(parts[:end])
            if prefix in aliases:
                if prefix in seen_aliases:
                    return name
                seen_aliases.add(prefix)
                name = ".".join([aliases[prefix], *parts[end:]])
                break
        else:
            break
    return name


def class_members(
    name: str, definitions: dict[str, ast.stmt], aliases: dict[str, str], seen: set[str]
) -> dict[str, ast.stmt]:
    cls = definitions.get(name)
    if not isinstance(cls, ast.ClassDef) or name in seen:
        return {}
    members = {}
    module = name.rpartition(".")[0]
    for base in reversed(cls.bases):
        if isinstance(base, ast.Subscript):
            base = base.value
        base_name = canonical_name(f"{module}.{ast.unparse(base)}", definitions, aliases)
        members.update(class_members(base_name, definitions, aliases, seen | {name}))
    for member in conditional_statements(cls.body):
        if isinstance(member, _FUNCTION):
            members[member.name] = member
        elif isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name):
            members[member.target.id] = member
        elif isinstance(member, ast.Assign) and isinstance(member.value, ast.Call):
            if ast.unparse(member.value.func).rsplit(".", 1)[-1] == "property":
                for target in member.targets:
                    if isinstance(target, ast.Name):
                        members[target.id] = member
    return members


def keyword_options(callable_node: ast.stmt) -> set[str]:
    if not isinstance(callable_node, _FUNCTION):
        return set()
    return {
        argument.arg
        for argument in (*callable_node.args.args, *callable_node.args.kwonlyargs)
        if argument.arg not in {"self", "cls"}
    }


def dataclass_settings(cls: ast.ClassDef) -> dict[str, ast.expr] | None:
    for decorator in cls.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        name = ast.unparse(target).rsplit(".", 1)[-1]
        if name in {"dataclass", "_dataclass_when_used", "_made_when_used"}:
            return (
                {option.arg: option.value for option in decorator.keywords if option.arg}
                if isinstance(decorator, ast.Call)
                else {}
            )
    return None


def disabled_setting(settings: dict[str, ast.expr], name: str) -> bool:
    value = settings.get(name)
    return isinstance(value, ast.Constant) and value.value is False


def dataclass_keyword_options(members: dict[str, ast.stmt]) -> set[str]:
    options = set()
    for name, member in members.items():
        if not isinstance(member, ast.AnnAssign):
            continue
        annotation = member.annotation
        if isinstance(annotation, ast.Subscript):
            annotation = annotation.value
        if ast.unparse(annotation).rsplit(".", 1)[-1] in {"ClassVar", "KW_ONLY"}:
            continue
        value = member.value
        if isinstance(value, ast.Call) and ast.unparse(value.func).rsplit(".", 1)[-1] == "field":
            settings = {option.arg: option.value for option in value.keywords if option.arg}
            if disabled_setting(settings, "init"):
                continue
        options.add(name)
    return options


def strict_inventory(root: Path, public: set[str]) -> dict[str, set[str]]:
    definitions, aliases = source_index(root)
    return inventory_from_index(definitions, aliases, public)


def inventory_from_index(
    definitions: dict[str, ast.stmt], aliases: dict[str, str], public: set[str]
) -> dict[str, set[str]]:
    inventory = {key: set() for key in ("members", "options", "errors", "repr")}
    inventory["errors"].update(
        name
        for name, definition in definitions.items()
        if isinstance(definition, ast.ClassDef)
        and definition.name.endswith(("Error", "Warning", "Notice"))
    )
    for name in sorted(public):
        canonical = canonical_name(name, definitions, aliases)
        definition = definitions.get(canonical)
        if isinstance(definition, ast.ClassDef):
            members = class_members(canonical, definitions, aliases, set())
            dataclass = dataclass_settings(definition)
            explicit_repr = any(
                key in {"__repr__", "__str__"} or key.startswith("_repr_") for key in members
            )
            if explicit_repr or (dataclass is not None and not disabled_setting(dataclass, "repr")):
                inventory["repr"].add(name)
            own_constructor = any(
                isinstance(member, _FUNCTION) and member.name == "__init__"
                for member in conditional_statements(definition.body)
            )
            if (
                dataclass is not None
                and not own_constructor
                and not disabled_setting(dataclass, "init")
            ):
                constructor_options = dataclass_keyword_options(members)
            elif constructor := members.get("__init__"):
                constructor_options = keyword_options(constructor)
            else:
                constructor_options = set()
            inventory["options"].update(f"{name}.{key}" for key in constructor_options)
            for key, member in members.items():
                if not key.startswith("_"):
                    qualified = f"{name}.{key}"
                    inventory["members"].add(qualified)
                    inventory["options"].update(
                        f"{qualified}.{option}" for option in keyword_options(member)
                    )
        elif isinstance(definition, _FUNCTION):
            inventory["options"].update(f"{name}.{key}" for key in keyword_options(definition))
    return inventory


def error_class_table(
    names: set[str],
    definitions: dict[str, ast.stmt],
    aliases: dict[str, str],
    symbols: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Group aliases by their defining diagnostic class and preserve coverage gaps."""
    categories: dict[str, list[dict[str, Any]]] = {name: [] for name in sorted(names)}
    for alias, entry in symbols.items():
        name = canonical_name(alias, definitions, aliases)
        if name in categories:
            categories[name].append(entry)
    table = {}
    for name, entries in categories.items():
        mapped = sorted({(row["rust"], row["test"]) for row in entries if row["status"] == "done"})
        if mapped:
            table[name] = {
                "status": "done",
                "rust": [{"path": path, "test": test} for path, test in mapped],
            }
        else:
            status = "waived" if any(row["status"] == "waived" for row in entries) else "pending"
            table[name] = {"status": status}
    return table


def check_strict_inventory(
    inventory: dict[str, set[str]], symbols: dict[str, Any], approvals: dict[str, Any]
) -> list[str]:
    errors = []
    for name in sorted((inventory["members"] | inventory["errors"]) - symbols.keys()):
        errors.append(f'{PARITY}: add [symbols."{name}"] with status = "pending"')
    for name in sorted(inventory["options"]):
        callable_name, _, option = name.rpartition(".")
        entry = symbols.get(callable_name, {})
        if not isinstance(entry, dict):
            continue
        options = entry.get("options", {})
        value = options.get(option) if isinstance(options, dict) else None
        if not isinstance(value, dict) or value.get("status") not in {"done", "pending", "waived"}:
            errors.append(
                f'{PARITY}: add [symbols."{callable_name}".options.{option}] with a status'
            )
        elif value["status"] == "waived":
            errors.extend(check_language_waiver(name, value, approvals))
    for name in sorted(inventory["repr"]):
        entry = symbols.get(name, {})
        if not isinstance(entry, dict) or entry.get("display") not in {"done", "pending", "waived"}:
            errors.append(f'{PARITY}: [symbols."{name}"] needs a display status')
    for name, entry in sorted(symbols.items()):
        if isinstance(entry, dict) and entry.get("status") == "waived":
            errors.extend(check_language_waiver(name, entry, approvals))
    return errors


def check_language_waiver(name: str, entry: dict[str, Any], approvals: dict[str, Any]) -> list[str]:
    errors = []
    approver = approvals.get(name)
    if entry.get("category") != "language" or not isinstance(approver, str) or not approver.strip():
        errors.append(f"{PARITY}: {name} must be a language waiver listed in {WAIVERS}")
    alternative = entry.get("alternative")
    if not isinstance(alternative, str) or _RUST_PATH.fullmatch(alternative) is None:
        errors.append(f"{PARITY}: {name} needs a qualified Rust alternative")
    if entry.get("alternative_kind", "item") not in {"item", "value"}:
        errors.append(f'{PARITY}: {name} alternative_kind must be "item" or "value"')
    if not isinstance(entry.get("test"), str) or not entry["test"].strip():
        errors.append(f"{PARITY}: {name} needs a parity test for its alternative")
    return errors


def check_pending_entries(symbols: dict[str, Any]) -> list[str]:
    pending_symbols = sum(row["status"] == "pending" for row in symbols.values())
    pending_options = sum(
        option["status"] == "pending"
        for row in symbols.values()
        for option in row.get("options", {}).values()
    )
    if not (pending_symbols or pending_options):
        return []
    return [
        f"{PARITY}: {pending_symbols} pending API entries and "
        f"{pending_options} pending keyword options"
    ]


def completed_keyword_options(symbols: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for name, entry in symbols.items():
        for option, row in entry.get("options", {}).items():
            if row.get("status") == "done":
                yield f"{name}.{option}", row


def check_parity_evidence(root: Path, symbols: dict[str, Any]) -> list[str]:
    errors = []
    missing = 0
    functions: dict[Path, set[str]] = {}
    test_function = re.compile(
        r"^\s*((?:#\[[^\n]*\]\s*)+)\s*(?:pub(?:\([^\n]*\))?\s+)?"
        r"(?:async\s+)?fn\s+([a-zA-Z_]\w*)\b",
        re.MULTILINE,
    )
    doctest = re.compile(
        r"^\s*//[/!] ```compile_fail[^\n]*\n"
        r"\s*//[/!] # // parity: ([a-z][a-z_0-9]*)$",
        re.MULTILINE,
    )
    entries = [(name, row) for name, row in symbols.items() if row["status"] in {"done", "waived"}]
    entries.extend(completed_keyword_options(symbols))
    for name, row in entries:
        evidence = row.get("test")
        if evidence is None:
            if name in symbols:
                errors.append(f"{PARITY}: {name} needs a Rust test reference")
            else:
                missing += 1
            continue
        if not isinstance(evidence, str) or not evidence.strip():
            errors.append(f"{PARITY}: {name} needs a nonempty Rust test reference")
            continue
        for reference in evidence.split(";"):
            source, _, function = reference.strip().rpartition("::")
            path = Path(source)
            if path.suffix != ".rs" or path.is_absolute() or ".." in path.parts:
                errors.append(f"{PARITY}: {name} has an invalid Rust test reference: {reference}")
                continue
            if path not in functions:
                file = root / path
                text = file.read_text(encoding="utf-8") if file.is_file() else ""
                functions[path] = {
                    name
                    for attributes, name in test_function.findall(text)
                    if "#[test]" in attributes
                }
                functions[path].update(f"compile_fail_{name}" for name in doctest.findall(text))
                if path.parts[:2] in {("docs", "rust"), ("examples", "rust")} and re.search(
                    r"^\s*fn\s+main\s*\(", text, re.MULTILINE
                ):
                    functions[path].add("main")
            if function not in functions[path]:
                errors.append(f"{PARITY}: {name} cites a missing Rust test: {reference}")
    if missing:
        errors.append(f"{PARITY}: {missing} done keyword options lack a direct Rust test reference")
    return errors


def assignment(tree: ast.Module, name: str) -> ast.expr:
    values = assigned_values(tree, name)
    if len(values) != 1:
        raise ValueError(f"expected one assignment to Python reader table {name}")
    return values[0]


def mapping(node: ast.expr) -> dict[str, ast.expr]:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "MappingProxyType"
        and len(node.args) == 1
        and not node.keywords
    ):
        node = node.args[0]
    if not isinstance(node, ast.Dict) or any(key is None for key in node.keys):
        raise ValueError(f"expected a literal reader mapping at line {node.lineno}")
    return {
        string_literal(key): value
        for key, value in zip(node.keys, node.values, strict=True)
        if key is not None
    }


def returned_mapping(tree: ast.Module, name: str) -> dict[str, ast.expr]:
    for item in tree.body:
        if isinstance(item, ast.FunctionDef) and item.name == name:
            returns = [node for node in ast.walk(item) if isinstance(node, ast.Return)]
            if len(returns) == 1 and returns[0].value is not None:
                return mapping(returns[0].value)
    raise ValueError(f"expected one literal mapping returned from Python reader {name}")


def system_tables(root: Path) -> dict[str, set[str]]:
    device = parse(root / PACKAGE / "_device.py")
    system = parse(root / PACKAGE / "_system.py")
    base = parse(root / PACKAGE / "quantum_systems/base.py")
    tables = {"system": string_sequence(assignment(device, "_CONFIG_KEYS"))}
    for group, name in (
        ("qudit", "_QUDIT_FIELDS"),
        ("qudit_extras", "_QUDIT_EXTRAS"),
        ("coupling", "_COUPLING_FIELDS"),
        ("residual_zz", "_RESIDUAL_ZZ_FIELDS"),
        ("control_system", "_CONTROL_KEYS"),
        ("link", "_LINK_KEYS"),
    ):
        tables[group] = string_sequence(assignment(system, name))

    controller = next(
        (
            item
            for item in system.body
            if isinstance(item, ast.ClassDef) and item.name == "Controller"
        ),
        None,
    )
    if controller is None:
        raise ValueError("cannot find Python Controller fields")
    tables["controller"] = {
        item.target.id
        for item in controller.body
        if isinstance(item, ast.AnnAssign)
        and isinstance(item.target, ast.Name)
        and not item.target.id.startswith("_")
        and not (
            isinstance(item.annotation, ast.Subscript)
            and isinstance(item.annotation.value, ast.Name)
            and item.annotation.value.id == "ClassVar"
        )
    }

    tables["model_kinds"] = set(returned_mapping(system, "_model_kinds"))
    for kind, fields in mapping(assignment(system, "_MODEL_KEYS")).items():
        tables[f"model.{kind}"] = string_sequence(fields)

    components = returned_mapping(system, "_component_kinds")
    tables["components"] = set(components)
    for component, kinds in components.items():
        if isinstance(kinds, ast.Name) and kinds.id == "_DRIVE_KINDS":
            kinds = assignment(base, kinds.id)
        tables[f"component.{component}"] = set(mapping(kinds))

    tables["qudit_gates"] = string_sequence(assignment(base, "_QUDIT_GATES"))
    tables["coupling_gates"] = string_sequence(assignment(base, "_COUPLING_GATES"))
    return tables


def check_systems(root: Path, data: dict[str, Any]) -> list[str]:
    tables = system_tables(root)
    errors = []
    for group, expected in sorted(tables.items()):
        entries = data.get(group, {})
        if not isinstance(entries, dict):
            errors.append(f'{SYSTEMS}: ["{group}"] must be a table')
            continue
        for key in sorted(expected - entries.keys()):
            errors.append(
                f'{SYSTEMS}: Python system reader key {key!r} has no entry under ["{group}"]; '
                f'add {key} = "refused" or mark it "supported" (no Rust needed for "refused").'
            )
        for key in sorted(entries.keys() - expected):
            errors.append(f"{SYSTEMS}: stale Python system reader key {group}.{key}")
        for key in sorted(expected & entries.keys()):
            if entries[key] not in ("supported", "refused"):
                errors.append(f'{SYSTEMS}: {group}.{key} must be "supported" or "refused"')
    for group in sorted(data.keys() - tables.keys()):
        errors.append(f"{SYSTEMS}: stale Python system reader table {group}")
    return errors


def check_symbols(
    names: set[str], data: dict[str, Any], *, additional_names: Set[str] = frozenset()
) -> list[str]:
    errors = []
    for name in sorted(names - data.keys()):
        errors.append(
            f'{name} is public and has no Rust parity entry: add [symbols."{name}"] '
            f'with status = "pending" to {PARITY} (no Rust needed).'
        )
    for name in sorted(data.keys() - names - additional_names):
        errors.append(f"{PARITY}: stale Python public name {name}")
    for name in sorted((names | additional_names) & data.keys()):
        entry = data[name]
        if not isinstance(entry, dict) or entry.get("status") not in ("pending", "done", "waived"):
            errors.append(f'{PARITY}: {name} needs status = "pending", "done", or "waived"')
            continue
        if "milestone" in entry and not isinstance(entry["milestone"], str):
            errors.append(f"{PARITY}: {name} milestone must be a string")
        options = entry.get("options", {})
        if not isinstance(options, dict) or any(
            not isinstance(row, dict) for row in options.values()
        ):
            errors.append(f"{PARITY}: {name} options must be a table of option entries")
        if "rust_arg_types" in entry:
            arguments = entry["rust_arg_types"]
            if entry["status"] != "done" or entry.get("rust_kind") != "value":
                errors.append(f'{PARITY}: {name} rust_arg_types requires a done Rust "value"')
            elif (
                not isinstance(arguments, list)
                or not all(
                    isinstance(argument, str) and _RUST_ARG_TYPE.fullmatch(argument)
                    for argument in arguments
                )
                or not any(argument != "_" for argument in arguments)
            ):
                errors.append(f"{PARITY}: {name} rust_arg_types needs concrete Rust argument types")
        if entry["status"] == "waived" and not all(
            isinstance(entry.get(field), str) and entry[field].strip()
            for field in ("reason", "approval")
        ):
            errors.append(f"{PARITY}: {name} needs a waiver reason and owner approval")
        if entry["status"] == "done":
            rust_path = entry.get("rust")
            rust_kind = entry.get("rust_kind", "item")
            if not isinstance(rust_path, str) or _RUST_PATH.fullmatch(rust_path) is None:
                errors.append(f"{PARITY}: {name} needs a qualified rust path")
            elif rust_kind == "field" and rust_path.count("::") < 2:
                errors.append(f"{PARITY}: {name} needs a Rust type path followed by a field")
            if rust_kind == "operation":
                operation = entry.get("rust_operation")
                if rust_path != KERNEL_MACRO or (
                    not isinstance(operation, str) or _RUST_OPERATION.fullmatch(operation) is None
                ):
                    errors.append(f"{PARITY}: {name} needs a bare operation of {KERNEL_MACRO}")
                if not isinstance(entry.get("rust_operation_args"), str):
                    errors.append(f"{PARITY}: {name} needs Rust operation arguments for its proof")
                if not isinstance(entry.get("rust_operation_setup", ""), str):
                    errors.append(f"{PARITY}: {name} Rust operation setup must be a string")
            if rust_kind not in ("item", "value", "field", "operation"):
                errors.append(
                    f'{PARITY}: {name} rust_kind must be "item", "value", "field", or "operation"'
                )
            if not isinstance(entry.get("test"), str) or not entry["test"].strip():
                errors.append(f"{PARITY}: {name} needs a parity test")
    return errors


def render_rust_symbols(data: dict[str, Any]) -> str:
    lines = [
        "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
        "All rights reserved.",
        "// SPDX-License-Identifier: Apache-2.0",
        "",
        "// Generated by tools/check-rust-parity.py --write-symbols.",
    ]
    imports = set()
    values = set()
    fields = set()
    operations = set()
    for entry in data.values():
        for row in [entry, *entry.get("options", {}).values()]:
            if row.get("status") == "waived" and row.get("category") == "language":
                path = row.get("alternative")
                if not isinstance(path, str) or _RUST_PATH.fullmatch(path) is None:
                    continue
                if row.get("alternative_kind") == "value":
                    values.add((path, ()))
                else:
                    imports.add(path)
        if entry["status"] == "done":
            path = entry["rust"]
            kind = entry.get("rust_kind", "item")
            if kind == "value":
                values.add((path, tuple(entry.get("rust_arg_types", ()))))
            elif kind == "field":
                fields.add(path)
            elif kind == "operation":
                operations.add(
                    (
                        entry["rust_operation"],
                        entry["rust_operation_args"],
                        entry.get("rust_operation_setup", ""),
                    )
                )
            else:
                imports.add(path)
    if imports:
        lines.append("")
        lines.extend(
            f"pub use {path} as Symbol{index};" for index, path in enumerate(sorted(imports))
        )
    if values:
        lines.extend(["", "#[test]", "fn parity_value_symbols() {"])
        callbacks: dict[str, str] = {}
        for path, arguments in sorted(values):
            # A function pointer type selects the instantiation, including
            # anonymous impl Trait parameters that cannot take a turbofish.
            for argument in arguments:
                if argument.startswith("fn(") and "[" in argument and argument not in callbacks:
                    alias = f"Callback{len(callbacks)}"
                    callbacks[argument] = alias
                    lines.append(f"    type {alias} = {argument};")
            types = ", ".join(callbacks.get(argument, argument) for argument in arguments)
            annotation = f": fn({types}) -> _" if arguments else ""
            binding = f"    let _{annotation} = {path};"
            if len(binding) > 100:
                lines.extend((f"    let _{annotation} =", f"        {path};"))
            else:
                lines.append(binding)
        lines.append("}")
    if fields:
        lines.extend(["", "#[test]", "fn parity_public_fields() {"])
        for path in sorted(fields):
            owner, field = path.rsplit("::", 1)
            lines.extend(
                [
                    f"    let _ = |record: &{owner}| {{",
                    f"        let _ = &record.{field};",
                    "    };",
                ]
            )
        lines.append("}")
    for index, (operation, arguments, setup) in enumerate(sorted(operations)):
        lines.extend(
            [
                "",
                '#[cfg(feature = "macros")]',
                f"#[{KERNEL_MACRO}]",
                "#[allow(dead_code)]",
                f"fn parity_operation_{index}() {{",
            ]
        )
        body = f"{setup}\n{operation}({arguments})?;"
        lines.extend(f"    {line}" if line else "" for line in body.strip().splitlines())
        lines.append("}")
    return "\n".join(lines) + "\n"


def _api_pages(root: Path) -> dict[str, str]:
    pages = {}
    for path in sorted((root / "docs/api").glob("*.rst")):
        current = ""
        for match in _AUTODOC.finditer(path.read_text(encoding="utf-8")):
            directive, name = match["directive"], match["name"]
            if directive in {"currentmodule", "module"}:
                current = name
                continue
            if current and not name.startswith("cudaq_pulse."):
                name = f"{current}.{name}"
            pages.setdefault(name, f"api/{path.stem}.html")
    return pages


def _python_doc_url(name: str, pages: dict[str, str]) -> str:
    entry = name
    while entry and entry != "cudaq_pulse":
        if entry in pages:
            return f"{PYTHON_DOCS_URL}{pages[entry]}#{name}"
        entry, _, _ = entry.rpartition(".")
    public_alias = f"cudaq_pulse.{name.rsplit('.', 1)[-1]}"
    if public_alias in pages:
        return f"{PYTHON_DOCS_URL}{pages[public_alias]}#{public_alias}"
    return f"{PYTHON_DOCS_URL}search.html?q={quote(name, safe='')}"


def render_rustdoc_links(root: Path, symbols: dict[str, Any]) -> dict[Path, str]:
    # The included sources are Markdown. Its comment keeps the SPDX header
    # in each source while keeping it off the rendered Rust API pages.
    preamble = (
        "<!--\n"
        "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
        "All rights reserved.\n"
        "// SPDX-License-Identifier: Apache-2.0\n"
        "Generated by tools/check-rust-parity.py --write-symbols.\n"
        "-->\n"
    )
    targets: dict[str, list[str]] = {}
    operations: dict[str, list[str]] = {}
    for python, row in sorted(symbols.items()):
        if row["status"] == "done":
            if row.get("rust_kind") == "operation":
                operations.setdefault(row["rust_operation"], []).append(python)
            else:
                targets.setdefault(row["rust"], []).append(python)
    pages = _api_pages(root) if targets or operations else {}
    files = {}
    index = [preamble]
    if targets or operations:
        index += ["", "## Python API counterparts", ""]
    for rust, names in sorted(targets.items()):
        links = [f"[{name}]({_python_doc_url(name, pages)})" for name in names]
        index.append(f"- `{rust}`: " + ", ".join(links))
        segments = rust.split("::")[1:]
        docs = RUST_DOCS
        if len(segments) > 1:
            module, item = segments[:2]
            if (
                module == "electronics"
                or tuple(segments[:2]) in ELECTRONICS_BACKLINK_ITEMS
                or tuple(segments[:3]) in ELECTRONICS_BACKLINK_ITEMS
            ):
                docs = ELECTRONICS_DOCS
            elif (
                (module == "export" and item not in FRONTEND_EXPORT_ITEMS)
                or (module == "backends" and item in CODEC_BACKEND_ITEMS)
                or (module == "system" and item in {"Problem", "ProblemKind"})
            ):
                docs = CODEC_DOCS
        fragment = docs.joinpath("python_links", *segments).with_suffix(".md")
        if rust == KERNEL_MACRO:
            fragment = KERNEL_MACRO_DOC
        files[fragment] = preamble + "\nPython: " + ", ".join(links) + "\n"
    if operations:
        fragment = KERNEL_MACRO_DOC
        operation_docs = ["", "## Bare operations with Python counterparts", ""]
        for operation, names in sorted(operations.items()):
            links = [f"[{name}]({_python_doc_url(name, pages)})" for name in names]
            index.append(f"- `{operation}` in `{KERNEL_MACRO}`: " + ", ".join(links))
            operation_docs.append(
                f'- <a id="operation-{operation}"></a>`{operation}`: ' + ", ".join(links)
            )
        files[fragment] = files.get(fragment, preamble + "\n") + "\n".join(operation_docs) + "\n"
    files[PYTHON_LINK_INDEX] = "\n".join(index).rstrip() + "\n"
    return files


def check_rustdoc_links(root: Path, symbols: dict[str, Any], *, write: bool = False) -> list[str]:
    files = render_rustdoc_links(root, symbols)
    failures = []
    for path, content in files.items():
        destination = root / path
        if write:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")
        elif not destination.is_file() or destination.read_text(encoding="utf-8") != content:
            failures.append(f"{path} is out of date. Run this tool with --write-symbols.")

    fragments = set(files) - {PYTHON_LINK_INDEX}
    for docs in RUST_DOC_ROOTS:
        for path in (root / docs / "python_links").rglob("*.md"):
            if path.relative_to(root) in fragments:
                continue
            if (
                write
                and "Generated by tools/check-rust-parity.py --write-symbols."
                in path.read_text(encoding="utf-8")
            ):
                path.unlink()
            else:
                failures.append(f"{path.relative_to(root)} is not a current Rustdoc backlink.")

    if fragments:
        include_doc = re.compile(r'#\s*\[\s*doc\s*=\s*include_str!\s*\(\s*"([^"]+)"\s*\)\s*\]')
        includes = {
            (source.parent / reference).resolve()
            for docs in RUST_DOC_ROOTS
            for source in (root / docs).rglob("*.rs")
            if source.relative_to(root) != PYTHON_LINK_INDEX
            for reference in include_doc.findall(source.read_text(encoding="utf-8"))
        }
        for path in sorted(fragments):
            if (root / path).resolve() not in includes:
                failures.append(
                    f"Add {path} to its Rust item's docs with #[doc = include_str!(...)]."
                )
    return failures


def check_rustdoc_pages(directory: Path, symbols: dict[str, Any]) -> list[str]:
    """Resolve completed Rust ledger entries in the HTML published by Rustdoc."""
    item_kinds = (
        "struct",
        "enum",
        "trait",
        "type",
        "fn",
        "constant",
        "macro",
        "union",
        "static",
        "attr",
        "derive",
    )
    anchor_kinds = (
        "structfield",
        "method",
        "tymethod",
        "variant",
        "associatedconstant",
        "associatedtype",
    )

    @cache
    def html(path: Path) -> str:
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    @cache
    def entries(path: Path) -> set[str]:
        return {entry.name for entry in path.iterdir()} if path.is_dir() else set()

    def item_page(module: Path, name: str, visited: frozenset[Path]) -> Path | None:
        if module in visited:
            return None
        # Rust paths are case-sensitive even when the build host's filesystem is not.
        names = entries(module)
        for kind in item_kinds:
            direct = f"{kind}.{name}.html"
            if direct in names:
                return module / direct
        direct = module / name / "index.html"
        if name in names and direct.is_file():
            return direct

        index = html(module / "index.html")
        exported = re.search(rf'<dt id="reexport\.{re.escape(name)}">(.*?)</dt>', index)
        if exported:
            target = re.search(r'href="([^"#]+)"', exported[1])
            if target and (module / target[1]).is_file():
                return module / target[1]
        # Rustdoc uses a single row for glob exports and links it to the source module.
        for target in re.findall(
            r'<dt><code>pub use <a[^>]+href="([^"#]+)"[^>]*>[^<]+</a>::\*;', index
        ):
            source_module = (module / target).parent.resolve()
            if page := item_page(source_module, name, visited | {module}):
                return page
        return None

    unresolved = []
    for name, row in symbols.items():
        if row["status"] != "done":
            continue
        parts = row["rust"].split("::")
        module = directory.joinpath(*parts[:-1]).resolve()
        page = item_page(module, parts[-1], frozenset())
        if row.get("rust_kind") == "operation":
            operation = row["rust_operation"]
            if not page or f'id="operation-{operation}"' not in html(page):
                unresolved.append(
                    f"{name}: {KERNEL_MACRO} does not document the bare `{operation}` operation."
                )
            continue
        if page:
            continue
        if len(parts) > 2:
            owner = item_page(directory.joinpath(*parts[:-2]).resolve(), parts[-2], frozenset())
            if owner:
                page = html(owner)
                if any(f'id="{kind}.{parts[-1]}"' in page for kind in anchor_kinds):
                    continue
        unresolved.append(f"{name}: {row['rust']} does not resolve in the Rust API documentation.")
    return unresolved


def print_summary(symbols: dict[str, Any], pending_opcodes: list[str]) -> None:
    totals: dict[str, Counter[str]] = {}
    for entry in symbols.values():
        milestone = entry.get("milestone", "Unscheduled")
        totals.setdefault(milestone, Counter())[entry["status"]] += 1
    print("## Rust parity\n")
    print("| Milestone | Done | Pending | Waived |")
    print("| --- | ---: | ---: | ---: |")
    for name, counts in sorted(totals.items()):
        print(f"| {name} | {counts['done']} | {counts['pending']} | {counts['waived']} |")
    done_options = [option for _, option in completed_keyword_options(symbols)]
    direct_tests = sum(bool(option.get("test")) for option in done_options)
    print(f"\n- {direct_tests}/{len(done_options)} done options cite a test directly.")
    if pending_opcodes:
        print(f"\n### Packed opcodes awaiting Rust writers ({len(pending_opcodes)})\n")
        print(", ".join(f"`{opcode}`" for opcode in pending_opcodes))


def check_oracle_registrations(root: Path) -> list[str]:
    """Require each Python parity generator to be registered in a test or nightly job."""
    parity = root / "tests/parity"
    generators = {path.stem for path in parity.glob("make_*.py")}
    registered: set[str] = set()
    for path in parity.glob("test_*.py"):
        tree = parse(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "tests.parity" or (node.level == 1 and not module):
                    registered.update(name.name for name in node.names)
                elif module.startswith("tests.parity.") or node.level == 1:
                    registered.add(module.rsplit(".", 1)[-1])
            elif isinstance(node, ast.Import):
                registered.update(
                    name.name.rsplit(".", 1)[-1]
                    for name in node.names
                    if name.name.startswith("tests.parity.")
                )
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Some checks run a module or a short Python script in a subprocess.
                registered.update(
                    re.findall(
                        r"^(?:from )?tests\.parity\.(make_\w+)(?=\s+import\b|$)",
                        node.value,
                        re.MULTILINE,
                    )
                )
        if path.name == "test_runtime_fixtures.py":
            for group in ("FIXTURES", "GUIDE_FIXTURES"):
                for names in assigned_values(tree, group):
                    registered.update(f"make_{name}_golden" for name in string_sequence(names))

    nightly = root / ".github/workflows/property-nightly.yml"
    if nightly.is_file():
        registered.update(
            re.findall(
                r"\bpython\s+-m\s+tests\.parity\.(make_\w+)\b",
                nightly.read_text(encoding="utf-8"),
            )
        )
    return [
        f"tests/parity/{name}.py: register this fixture generator in a Python test or parity CI job"
        for name in sorted(generators - registered)
    ]


def read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        return tomllib.load(file)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--write-symbols", action="store_true", help="regenerate parity tables")
    parser.add_argument("--summary", action="store_true", help="print a Markdown status table")
    parser.add_argument(
        "--rustdoc-dir", type=Path, help="check completed ledger items in the built Rustdoc HTML"
    )
    parser.add_argument(
        "--strict", action="store_true", help="include methods, options and waivers"
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="check the strict inventory and require every API and keyword entry to be resolved",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    pending_opcodes = []
    try:
        symbols = read_toml(root / PARITY).get("symbols")
        if not isinstance(symbols, dict):
            raise ValueError(f"{PARITY}: missing [symbols] table")
        public = public_names(root)
        definitions, aliases = source_index(root)
        inventory = inventory_from_index(definitions, aliases, public)
        errors = check_symbols(
            public, symbols, additional_names=inventory["members"] | inventory["errors"]
        )
        errors.extend(check_systems(root, read_toml(root / SYSTEMS)))
        errors.extend(check_oracle_registrations(root))
        if args.strict or args.require_complete:
            approvals = read_toml(root / WAIVERS).get("approved", {})
            if not isinstance(approvals, dict):
                raise ValueError(f"{WAIVERS}: [approved] must be a table")
            errors.extend(check_strict_inventory(inventory, symbols, approvals))
            if not errors:
                if args.require_complete:
                    errors.extend(check_pending_entries(symbols))
                errors.extend(check_parity_evidence(root, symbols))
        if not errors:
            error_classes = error_class_table(inventory["errors"], definitions, aliases, symbols)
            generated = {
                RUST_SYMBOLS: render_rust_symbols(symbols),
                ERROR_CLASSES: json.dumps(error_classes, indent=2) + "\n",
            }
            for path, expected in generated.items():
                destination = root / path
                if args.write_symbols:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_text(expected, encoding="utf-8")
                elif (
                    not destination.is_file() or destination.read_text(encoding="utf-8") != expected
                ):
                    errors.append(f"{path} is out of date. Run this tool with --write-symbols.")
            errors.extend(check_rustdoc_links(root, symbols, write=args.write_symbols))
            if args.rustdoc_dir:
                errors.extend(check_rustdoc_pages(args.rustdoc_dir, symbols))
        if args.summary and (root / PACKED_SCHEMA).is_file():
            pending_opcodes = read_toml(root / PACKED_SCHEMA)["rust_pending"]
    except (OSError, SyntaxError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    if args.summary:
        print_summary(symbols, pending_opcodes)
        if args.strict or args.require_complete:
            print("\n### Strict API inventory\n")
            print(f"- Public names: {len(public)}")
            for kind, names in inventory.items():
                print(f"- {kind.capitalize()}: {len(names)}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
