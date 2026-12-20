# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The quantum systems a kernel reads from its globals and closure cells.

A kernel that reads qudit handles (``qs.qudits[0]``, ``Q[2]``, a dict keyed
by handles) or a quantum system itself from a global or a closure cell runs
on that quantum system, as if the handles had been passed. The reads are the
guard's (``_guard._reads``): each global or closure read with the attribute
chain read off it (``system.qudits``), in the kernel and in every Python
helper and kernel it reaches. What decides is the value at the end of the
chain, subscripted with the constant keys the read takes (``T[0][1]``), the
value the kernel gets: a quantum system, a handle, a register,
``qs.qudits``, a bound method of a quantum system (``qs.qudit``), or a list,
tuple or dict of handles or quantum systems. A value read off a quantum
system that is none of these (``qs.name``, ``qs.qudit_freq``) is not a
captured system.

Globals are read when the kernel is called, as Python reads them: a
global rebound to another quantum system's handles moves the next call to
that quantum system. A call checks, by identity, each value the search
read handles from or walked into (a helper, a kernel, a table of helpers),
and searches again only when one of them is another object. A list or dict
changed in place is seen by the specialization's guard, whose miss checks
the handles it holds (``holds``) and searches again if they are another
quantum system's (``_Dispatcher._settle``). Handles of another drift age
compare equal, so the guard holds for them: a kernel whose quantum system
is a drift age checks, at every call, the handles at each read that goes
through a list or dict (``T[0][0]``, ``D["a"]``), by identity (``kept``):
one handle for a read with constant keys, the whole value for one indexed
by a variable or iterated.
"""

from __future__ import annotations

import types
from typing import TYPE_CHECKING, Any

from .._device import QuantumSystem, Qudit, Register, _Handles
from .._errors import _hide

if TYPE_CHECKING:
    from collections.abc import Iterator

    # Where a captured value is read from: (globals or cell, name or None,
    # attribute chain); found, how the error names it and its system; and
    # a value to find again at its path, by identity.
    type _Path = tuple[Any, str | None, tuple[str, ...]]
    type _Found = tuple[str, _Path, QuantumSystem]
    type _Check = tuple[_Path, Any]
    # A read a drift age's kernel checks at each call: where, the constant
    # keys it subscripts with, and the handles found there.
    type _Use = tuple[_Path, tuple[Any, ...], tuple[Any, ...]]
    # Reads that found handles: where, and the constant keys subscripted.
    type _Reads = tuple[tuple[_Path, tuple[Any, ...]], ...]
    type _Tables = tuple[tuple[_Path, tuple[Any, ...]], ...]

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

_MAX_DEPTH = 8


def _of_item(item: Any, depth: int = 0) -> list[QuantumSystem] | None:
    """The quantum systems of the handles in *item*, an item of a list,
    tuple or dict a kernel read, at any depth: ``None`` when it is none."""
    if type(item) is Qudit:
        return [item.quantum_system]
    if isinstance(item, QuantumSystem):
        return [item]
    if isinstance(item, (Register, _Handles)):
        return [item[0].quantum_system] if len(item) else None
    if isinstance(item, (tuple, list)) and depth < _MAX_DEPTH:
        systems: list[QuantumSystem] = []
        for inner in item:
            found = _of_item(inner, depth + 1)
            if found is None:
                break
            systems += found
        return systems or None
    return None


def systems_of(value: Any) -> Iterator[QuantumSystem]:
    """The quantum systems of the handles in *value*, a value a kernel read
    from a global or a closure: one for a handle, a register or a quantum
    system; each of a list, tuple or dict of handles or quantum systems
    (subclasses too), read up to the first item that is not one (a list of
    numbers is not looked through)."""
    if type(value) is Qudit:
        yield value.quantum_system
    elif isinstance(value, QuantumSystem):
        yield value
    elif isinstance(value, (Register, _Handles)):
        if len(value):
            yield value[0].quantum_system
    elif isinstance(value, (tuple, list)):
        for item in value:
            systems = _of_item(item)
            if systems is None:
                return
            yield from systems
    elif isinstance(value, dict):
        for key, item in value.items():
            systems = _of_item(key)
            others = _of_item(item)
            if systems is None and others is None:
                return
            if systems is not None:
                yield from systems
            if others is not None:
                yield from others
    elif type(value) is types.MethodType and isinstance(value.__self__, QuantumSystem):
        yield value.__self__


def _read(path: _Path) -> Any:
    """The value at *path* now; raises when it cannot be read."""
    holder, name, chain = path
    value = holder.cell_contents if name is None else holder[name]
    for attribute in chain:
        value = getattr(value, attribute)
    return value


def _keys(code: types.CodeType) -> list[tuple[Any, ...]]:
    """The constant keys each global or closure read of *code* is
    subscripted with at once (``T[0]["a"]``: ``(0, "a")``), after its
    attribute chain; in the order of ``_guard._reads``."""
    from . import _bytecode_normalize as bc

    try:
        instrs = bc.decode(code).instrs
    except Exception:
        return []
    cellvars = code.co_cellvars
    found: list[tuple[Any, ...]] = []
    end_of = len(instrs)
    for start, (op, arg) in enumerate(instrs):
        if op != bc.LOAD_GLOBAL and (op != bc.LOAD_DEREF or arg in cellvars):
            continue
        end = start + 1
        while end < end_of and instrs[end][0] == bc.LOAD_ATTR:
            end += 1
        keys: list[Any] = []
        while (
            end + 1 < end_of and instrs[end][0] == bc.LOAD_CONST and instrs[end + 1][0] == bc.SUBSCR
        ):
            keys.append(instrs[end][1])
            end += 2
        found.append(tuple(keys))
    return found


def _leaves(value: Any, out: list[Any], depth: int = 0) -> bool:
    """Add to *out* the handles and quantum systems in *value*, at any depth
    of lists, tuples and dicts; true when one of these is a list or dict."""
    if type(value) is Qudit or isinstance(value, (QuantumSystem, Register, _Handles)):
        out.append(value)
        return False
    if type(value) is types.MethodType:
        out.append(value.__self__)
        return False
    if depth >= _MAX_DEPTH:
        return False
    if isinstance(value, (list, tuple)):
        mutable = isinstance(value, list)
        for item in value:
            mutable = _leaves(item, out, depth + 1) or mutable
        return mutable
    if isinstance(value, dict):
        mutable = True
        for key, item in value.items():
            _leaves(key, out, depth + 1)
            _leaves(item, out, depth + 1)
        return mutable
    return False


def _index(value: Any, keys: tuple[Any, ...]) -> Any:
    """*value* subscripted with *keys* through lists, tuples and dicts, as
    far as it can be: the value a read with constant keys gets."""
    for key in keys:
        if not isinstance(value, (list, tuple, dict)):
            break
        try:
            value = value[key]
        except Exception:
            break
    return value


def _at(path: _Path, keys: tuple[Any, ...]) -> tuple[tuple[Any, ...], bool]:
    """The handles at *path* subscripted with *keys*, and whether a list or
    dict holds them; raises when they cannot be read."""
    value = _read(path)
    mutable = False
    for key in keys:
        if isinstance(value, (list, dict)):
            mutable = True
        elif not isinstance(value, tuple):
            # Not a container this module looks into: the whole value.
            break
        value = value[key]
    out: list[Any] = []
    mutable = _leaves(value, out) or mutable
    return tuple(out), mutable


def uses(reads: _Reads) -> tuple[_Use, ...]:
    """Of *reads*, those that go through a list or dict, with the handles
    each finds now: what a drift age's kernel checks at every call."""
    found: list[_Use] = []
    for path, keys in reads:
        try:
            handles, mutable = _at(path, keys)
        except Exception:
            continue
        if mutable and handles:
            found.append((path, keys, handles))
    return tuple(found)


def kept(found: tuple[_Use, ...]) -> bool:
    """Whether each read of *found* still finds the very handles it found."""
    try:
        for path, keys, handles in found:
            now, _ = _at(path, keys)
            if len(now) != len(handles):
                return False
            for a, b in zip(now, handles, strict=True):
                if a is not b:
                    return False
    except Exception:
        return False
    return True


def captured(
    fn: types.FunctionType,
) -> tuple[list[_Found], tuple[_Check, ...], _Reads]:
    """``(where, path, quantum system)`` for each quantum system *fn* reads
    from a global or a closure cell, directly or through the helpers and
    kernels it reaches, in the order the reads are met; the values to find
    again (``unchanged``): each value handles were read from, and each
    helper, kernel or table of them that was walked into; and each read
    that found handles, with the constant keys it subscripts them with."""
    from . import _guard

    found: list[_Found] = []
    checks: dict[tuple[int, str | None, tuple[str, ...]], _Check] = {}
    reads: dict[tuple[int, str | None, tuple[str, ...], tuple[Any, ...]], Any] = {}
    # Functions, not codes: closures of one code hold different cells.
    visited: set[int] = set()

    def check(path: _Path, value: Any) -> None:
        checks.setdefault((id(path[0]), path[1], path[2]), (path, value))

    def walk(func: types.FunctionType, depth: int) -> None:
        if id(func) in visited or depth > _MAX_DEPTH:
            return
        visited.add(id(func))
        fn_globals = func.__globals__
        freevars = func.__code__.co_freevars
        cells = func.__closure__ or ()
        of = "" if depth == 0 else f" in {func.__qualname__}()"
        code_reads = _guard._reads(func.__code__)
        code_keys = _keys(func.__code__)
        if len(code_keys) != len(code_reads):
            code_keys = [()] * len(code_reads)
        for (kind, name, chain, indexed), keys in zip(code_reads, code_keys, strict=True):
            holder: Any
            if kind == "g":
                if name not in fn_globals:
                    continue
                value = fn_globals[name]
                holder, key, what = fn_globals, name, "global"
            else:
                if name not in freevars:
                    continue
                holder = cells[freevars.index(name)]
                try:
                    value = holder.cell_contents
                except ValueError:
                    continue
                key, what = None, "closure variable"
            follow((holder, key, ()), value, depth)
            read = 0
            for attribute in chain:
                try:
                    value = getattr(value, attribute)
                except Exception:
                    break
                read += 1
                follow((holder, key, chain[:read]), value, depth)
            if read < len(chain):
                continue
            path: _Path = (holder, key, chain)
            if indexed and isinstance(value, (list, tuple, dict)):
                # A table of helpers or kernels, called by index or key:
                # walked whole, as the search cannot tell which is called.
                for item in value.values() if isinstance(value, dict) else value:
                    if walked(item, depth):
                        check(path, value)
            where = f"{what} {'.'.join((name, *chain))!r}{of}"
            for system in systems_of(_index(value, keys)):
                found.append((where, path, system))
                check(path, value)
                reads.setdefault((id(holder), key, chain, keys), (path, keys))

    def walked(value: Any, depth: int) -> bool:
        if isinstance(value, types.FunctionType):
            module = getattr(value, "__module__", "") or ""
            if not module.startswith("cudaq_pulse."):
                walk(value, depth + 1)
                return True
        inner = getattr(value, "__pulse_kernel_fn__", None)
        if isinstance(inner, types.FunctionType):
            walk(inner, depth + 1)
            return True
        return False

    def follow(path: _Path, value: Any, depth: int) -> None:
        if walked(value, depth):
            check(path, value)

    walk(fn, 0)
    return found, tuple(checks.values()), tuple(reads.values())


def unchanged(checks: tuple[_Check, ...]) -> bool:
    """Whether each of *checks* still reads the very value it read: a bound
    method (``qs.qudit``), made anew at each read, is the same when it binds
    the same function to the same object."""
    try:
        for path, value in checks:
            now = _read(path)
            if now is not value and not (
                type(now) is types.MethodType
                and type(value) is types.MethodType
                and now.__self__ is value.__self__
                and now.__func__ is value.__func__
            ):
                return False
    except Exception:
        return False
    return True


def holds(reads: _Reads, system: QuantumSystem) -> bool:
    """Whether each of *reads*, where handles were read, still gets handles
    of *system* alone (``same``): a list or dict changed in place may hold
    another quantum system's, or another drift age's, which compare equal."""
    try:
        for path, keys in reads:
            held = False
            for other in systems_of(_index(_read(path), keys)):
                if not same(other, system):
                    return False
                held = True
            if not held:
                return False
    except Exception:
        # Changed by another thread while read: searched for again.
        return False
    return True


def tables(checks: tuple[_Check, ...], reads: _Reads) -> _Tables:
    """The lists and dicts of helpers in *checks* (those not read for
    handles, *reads*), with what each holds now: a search walked them
    whole, so one changed in place calls helpers only a search finds."""
    handles = {(id(path[0]), path[1], path[2]) for path, _ in reads}
    found: list[tuple[_Path, tuple[Any, ...]]] = []
    for path, value in checks:
        if isinstance(value, (list, dict)) and (id(path[0]), path[1], path[2]) not in handles:
            found.append((path, _items(value)))
    return tuple(found)


def _items(value: Any) -> tuple[Any, ...]:
    return tuple(value.items()) if isinstance(value, dict) else tuple(value)


def tables_kept(held: _Tables) -> bool:
    """Whether each table of *held* holds the very helpers it held, under
    equal keys."""
    try:
        for path, items in held:
            now = _items(_read(path))
            if len(now) != len(items):
                return False
            for a, b in zip(now, items, strict=True):
                if type(a) is tuple and type(b) is tuple:
                    if a[0] != b[0] or a[1] is not b[1]:
                        return False
                elif a is not b:
                    return False
    except Exception:
        return False
    return True


def same(a: QuantumSystem, b: QuantumSystem) -> bool:
    """Whether a kernel that reads handles of *a* and of *b* runs on one
    quantum system: the same, or an equal one made apart (two
    ``pulse.quantum_system()`` calls). Two drift ages of one system hold
    different true values, so they are two."""
    return a is b or (a == b and not a._drift and not b._drift)
