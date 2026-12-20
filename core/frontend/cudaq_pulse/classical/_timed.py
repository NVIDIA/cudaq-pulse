# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A classical function declared with ``latency_mode="timeout"``, and the
submit() of a subclass of one's own. Loaded when the first such function or
subclass is made, so a program without one never loads it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .. import classical
from . import _ATTRIBUTES_NOT_KEPT, _CLASSES, _REQUEST_SUBMITS, Answer, ClassicalFunction

if TYPE_CHECKING:
    from .._units import Time
    from . import Pending


class _TimedAnswer(Answer):
    """The answer of a function declared with ``latency_mode="timeout"``
    called outside a kernel: ``(in_time, *results)`` with or without
    ``timeout``, as in a kernel; ``in_time`` is always true."""

    __slots__ = ()

    def result(self, timeout: float | Time | None = None) -> Any:
        value = self._value
        if isinstance(value, tuple):
            return (True, *value)
        return (True, value)


class _TimedFunction[**P, R](ClassicalFunction[P, R]):
    """A classical function declared with ``latency_mode="timeout"``:
    outside a kernel, ``submit`` answers ``(in_time, *results)`` with or
    without ``timeout``, as in a kernel (``_TimedAnswer``). A
    ``ClassicalFunction`` given that mode becomes one in ``__init__``."""

    def submit(self, *args: P.args, **kwargs: P.kwargs) -> Pending[R]:
        """Call the function; outside a kernel this runs it at once."""
        if kwargs:
            self(*args, **kwargs)
        return _TimedAnswer(self(*args))  # type: ignore[call-arg]


# The submit() of a subclass of one's own: answers by its latency mode.
def _submit_by_mode(self: ClassicalFunction[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call the function; outside a kernel this runs it at once."""
    if kwargs:
        self(*args, **kwargs)
    value = self(*args)
    return _TimedAnswer(value) if self.latency_mode == "timeout" else Answer(value)


# A subclass's submit() is named so (help(), and the tracer, which takes a
# bound method of that name on a classical function for its submit()).
_submit_by_mode.__name__ = "submit"


# The class a function declared with a timeout takes (ClassicalFunction's
# __init__ sets it back for another mode), one of the library's classes,
# one whose attributes a trace does not keep (the tracer reads the same
# set); and the submit()s a kernel takes as a request.
classical._TIMED = _TimedFunction
_CLASSES.add(_TimedFunction)
_ATTRIBUTES_NOT_KEPT.add(_TimedFunction)
_REQUEST_SUBMITS.update((_TimedFunction.__dict__["submit"], _submit_by_mode))
