# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``Example::`` blocks of the documented public names compile (source tree only).

``help()``, editors and the API pages show these blocks, and nothing else runs
them, so an example that stops compiling after an API change would be found by
a reader. Each block is read from the source with its file and line; a block
that defines a kernel is run and each of its kernels is lowered on
``transmon_surface17``, and every other block is read as Python. A block that
is not code to run is in ``NOT_CODE`` with the reason.
"""

from __future__ import annotations

import ast
import functools
import importlib
import inspect
import math
import textwrap
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pytest

from tests.test_api_docs import _API, _named

pytestmark = [
    pytest.mark.level3,
    pytest.mark.skipif(not _API.is_dir(), reason="needs the source tree's docs/"),
]

_PACKAGE = Path(pulse.__file__).resolve().parent

# Blocks that show something other than code to run, by the dotted name of the
# object whose docstring holds them, with the reason.
NOT_CODE = {
    "cudaq_pulse.quantum_systems._registry.available_quantum_systems": (
        "an output listing: its second line is what the call returns"
    ),
}


def _module_name(path: Path) -> str:
    parts = path.relative_to(_PACKAGE.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _owners(tree: ast.Module):
    """(qualified name, docstring node) of each function and class in *tree*."""

    def visit(body, prefix):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{node.name}"
                first = node.body[0] if node.body else None
                if (
                    isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)
                ):
                    yield name, first.value
                if isinstance(node, ast.ClassDef):
                    yield from visit(node.body, f"{name}.")

    yield from visit(tree.body, "")


def _example_blocks(doc: str):
    """(line offset in *doc*, code) of each ``Example::`` block of the raw
    docstring *doc*: the lines indented under it, dedented."""
    lines = doc.split("\n")
    for i, line in enumerate(lines):
        if line.strip() != "Example::":
            continue
        indent = len(line) - len(line.lstrip())
        body = []
        for following in lines[i + 1 :]:
            if following.strip() and len(following) - len(following.lstrip()) <= indent:
                break
            body.append(following)
        yield i, textwrap.dedent("\n".join(body)).strip("\n")


def _identities(obj) -> set[int]:
    """The ids of *obj* and of the function it wraps, if it wraps one: by
    ``functools.wraps``, or as a ``functools.partial`` (``ops.expectation``)."""
    ids = {id(obj)}
    if isinstance(obj, functools.partial):
        ids.add(id(obj.func))
    try:
        ids.add(id(inspect.unwrap(obj)))
    except ValueError:
        pass
    return ids


def _documented() -> set[int]:
    """The ids of the objects the API pages document, as test_api_docs walks them."""
    ids: set[int] = set()
    for _, _, obj in _named()[0]:
        ids |= _identities(obj)
    return ids


def _resolve(module: str, qualname: str):
    """The object *qualname* names in *module*, or None."""
    try:
        obj = importlib.import_module(module)
    except ImportError:
        return None
    for part in qualname.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def _is_documented(module: str, qualname: str, documented: set[int]) -> bool:
    """Whether the object, or the class of the method, *qualname* names in
    *module* is documented."""
    for name in (qualname, qualname.rpartition(".")[0]):
        obj = _resolve(module, name) if name else None
        if obj is not None and _identities(obj) & documented:
            return True
    return False


def _blocks():
    """(dotted name, ``file:line``, code) of each ``Example::`` block in the
    docstring of a documented public name."""
    documented = _documented()
    found = []
    for path in sorted(_PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        module = _module_name(path)
        for qualname, node in _owners(tree):
            if not _is_documented(module, qualname, documented):
                continue
            name = f"{module}.{qualname}"
            for offset, code in _example_blocks(node.value):
                where = f"{path.relative_to(_PACKAGE.parent)}:{node.lineno + offset}"
                found.append((name, where, code))
    return found


_BLOCKS = _blocks()


def _defines_a_kernel(code: str) -> bool:
    return any(
        isinstance(node, ast.FunctionDef)
        and any("kernel" in ast.unparse(decorator) for decorator in node.decorator_list)
        for node in ast.walk(ast.parse(code))
    )


def test_the_documented_names_have_examples():
    assert len(_BLOCKS) >= 33


def test_each_not_code_entry_names_a_block():
    assert set(NOT_CODE) <= {name for name, _, _ in _BLOCKS}


@pytest.mark.parametrize(("name", "where", "code"), _BLOCKS, ids=[w for _, w, _ in _BLOCKS])
def test_example_compiles(name, where, code):
    if name in NOT_CODE:
        pytest.skip(NOT_CODE[name])
    try:
        compiled = compile(code, f"{name} Example ({where})", "exec")
    except SyntaxError as error:
        pytest.fail(f"the Example of {name} ({where}) is not Python: {error}")
    if not _defines_a_kernel(code):
        return
    qs = pulse.quantum_system("transmon_surface17")
    namespace = {
        "pulse": pulse,
        "cudaq_pulse": pulse,
        "np": np,
        "math": math,
        "qs": qs,
        "q": qs.qudits[0],
        "qudit": qs.qudits[0],
    }
    try:
        exec(compiled, namespace)
    except Exception as error:
        pytest.fail(
            f"the Example of {name} ({where}) does not run: {type(error).__name__}: {error}"
        )
    kernels = [value for value in namespace.values() if isinstance(value, pulse.Kernel)]
    assert kernels, f"the Example of {name} ({where}) defines no kernel it can be asked for"
    for kernel in kernels:
        parameters = kernel.__signature__.parameters.values()
        if any(p.annotation is not inspect.Parameter.empty for p in parameters):
            # A kernel of typed values, as `rabi(q, amp: float)`: the block
            # calls it with its values, which ran above.
            continue
        try:
            kernel.lower(*qs.qudits[: len(parameters)])
        except Exception as error:
            pytest.fail(
                f"the kernel {kernel.__qualname__} of the Example of {name} ({where}) "
                f"does not compile: {type(error).__name__}: {error}"
            )
