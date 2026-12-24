# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The watch on a kernel traced again to find the line of a value the
compiler rejected (``_RecordFinder.locate``): it stops the trace before the
kernel's host code runs a second time. Loaded when a value is rejected, so
a program that compiles never loads it."""

from __future__ import annotations

import sys
from threading import get_ident
from types import GeneratorType
from typing import Any

from .._errors import _hide
from . import _emitter
from .bytecode_bridge import _trace_kernel_with_builder
from .packed_ir_builder import _Stop

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


# Code from these directories is the compiler's own or the standard
# library's, which the trace may run again; any other is the kernel's host
# code, which it must not.
_TRUSTED_DIRS: tuple[tuple[str, ...], tuple[str, ...]] | None = None
# Builtins whose call from a kernel acts on the world outside the trace, by
# id: next() advances an iterator the kernel may not own.
_ACTING_BUILTINS = frozenset(
    map(id, (print, input, open, breakpoint, exec, eval, setattr, delattr, __import__, next))
)


def _trusted_dirs() -> tuple[tuple[str, ...], tuple[str, ...]]:
    global _TRUSTED_DIRS
    if _TRUSTED_DIRS is None:
        import os
        import sysconfig

        def prefixes(paths: list[str]) -> tuple[str, ...]:
            dirs = {f(d) for d in paths for f in (os.path.abspath, os.path.realpath)}
            return tuple(os.path.join(d, "") for d in dirs)

        paths = sysconfig.get_paths()
        packages = [os.path.dirname(os.path.dirname(__file__))]
        numpy = sys.modules.get("numpy")
        if numpy is not None and numpy.__file__:
            packages.append(os.path.dirname(numpy.__file__))
        _TRUSTED_DIRS = prefixes(packages), prefixes([paths["stdlib"], paths["platstdlib"]])
    return _TRUSTED_DIRS


def _trusted(code: Any, seen: dict[Any, bool]) -> bool:
    trusted = seen.get(code)
    if trusted is None:
        import os

        name = code.co_filename
        trusted = name.startswith(("<frozen ", "<string>"))
        if not trusted:
            packages, stdlib = _trusted_dirs()
            path = os.path.abspath(name)
            # A virtual environment can put installed packages under platstdlib.
            trusted = path.startswith(packages) or (
                path.startswith(stdlib)
                and f"{os.sep}site-packages{os.sep}" not in path
                and f"{os.sep}dist-packages{os.sep}" not in path
            )
        seen[code] = trusted
    return trusted


def locate(finder: Any, fn: Any, args: Any) -> bool:
    """Trace *fn* again on *args* with *finder* until the record at its
    ``word``; False if the trace could not be watched for host code, and did
    not run."""
    # What the finder imports where it finds the record, imported before the
    # trace is watched: an import hook of the environment (a virtual
    # environment's) is host code, which would stop the trace there.
    from . import _shape_errors  # noqa: F401

    mon = sys.monitoring
    for tool in (3, 4):
        try:
            mon.use_tool_id(tool, "cudaq_pulse retrace")
            break
        except ValueError:
            continue
    else:
        return False
    seen: dict[Any, bool] = {}
    # Where the emitter calls what the kernel calls.
    on_choice = _emitter.PulseIREmitter._call_on_choice.__code__
    host_sites = {_emitter.PulseIREmitter._dispatch_call.__code__} | {
        c for c in on_choice.co_consts if type(c) is type(on_choice)
    }
    coroutines = 0x20 | 0x80 | 0x100 | 0x200  # generator, coroutine, async
    # The events reach every thread; only this one runs the trace.
    owner = get_ident()

    # The callbacks never return DISABLE: that would outlast this trace
    # for whoever takes the tool id next.
    def on_start(code: Any, offset: int) -> None:
        if get_ident() != owner:
            return
        # A generator is stopped at the call that resumes it: raising in
        # its frame would close it.
        if not code.co_flags & coroutines and not _trusted(code, seen):
            finder._stop_at_host()

    def on_call(code: Any, offset: int, fn: Any, arg0: Any) -> None:
        if get_ident() != owner:
            return
        if type(arg0) is GeneratorType and not _trusted(arg0.gi_code, seen):
            finder._stop_at_host()
        if id(fn) in _ACTING_BUILTINS and code in host_sites:
            finder._stop_at_host()

    events = mon.events
    mon.register_callback(tool, events.PY_START, on_start)
    mon.register_callback(tool, events.CALL, on_call)
    mon.set_events(tool, events.PY_START | events.CALL)
    try:
        _trace_kernel_with_builder(fn, finder, args)
    except _Stop:
        pass
    finally:
        mon.set_events(tool, 0)
        mon.register_callback(tool, events.PY_START, None)
        mon.register_callback(tool, events.CALL, None)
        mon.free_tool_id(tool)
    return True
