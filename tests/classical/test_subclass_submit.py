# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A subclass of ClassicalFunction in a kernel: one that keeps the parent's
submit() sends a request as its parent does, also read off its class
(``Mine.submit(f, ...)``); one whose submit() is overridden, in any
spelling, is refused, and ClassicalFunction.submit(function, ...) sends the
request for it."""

from __future__ import annotations

import functools
import gc
import re
import weakref

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.classical import ClassicalFunction
from cudaq_pulse.kernel.ir_builder import CompilationError

from tests._handles import Q


def _fix(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


_TIMED = {"latency_mode": "timeout", "timeout_ns": 250}


class Mine(ClassicalFunction):
    pass


class Grandchild(Mine):
    pass


class OwnSubmit(ClassicalFunction):
    def submit(self, *args, **kwargs):
        return super().submit(*args, **kwargs)


class ParentsSubmit(OwnSubmit):
    pass


class _Mixin:
    def submit(self, *args, **kwargs):
        return "mixin"


class MixinSubmit(_Mixin, ClassicalFunction):
    pass


class ClassMethodSubmit(ClassicalFunction):
    submit = classmethod(lambda cls, *args: "classmethod")  # type: ignore[assignment]


class StaticSubmit(ClassicalFunction):
    submit = staticmethod(lambda *args: "staticmethod")  # type: ignore[assignment]


class PartialSubmit(ClassicalFunction):
    submit = functools.partialmethod(ClassicalFunction.submit)  # type: ignore[assignment]


class _Descriptor:
    def __get__(self, obj, owner=None):
        return lambda *args: "descriptor"


class DescriptorSubmit(ClassicalFunction):
    submit = _Descriptor()  # type: ignore[assignment]


class Late(ClassicalFunction):
    pass


Late.submit = lambda self, *args: "late"  # type: ignore[method-assign]


class Back(ClassicalFunction):
    pass


Back.submit = ClassicalFunction.submit  # type: ignore[method-assign]


class Quiet(ClassicalFunction):
    # Its children are made without ClassicalFunction's __init_subclass__.
    def __init_subclass__(cls, **kwargs):
        pass


class QuietChild(Quiet):
    pass


_OVERRIDDEN = [
    OwnSubmit,
    ParentsSubmit,
    MixinSubmit,
    ClassMethodSubmit,
    StaticSubmit,
    PartialSubmit,
    DescriptorSubmit,
    Late,
]


def _function(cls, **options):
    return cls(_fix, name="fix", max_latency_ns=400, **options)


# How a kernel sends the request: inlined helpers, each a spelling.
def _by_instance(function, m):
    return function.submit([m])


def _by_its_class(function, m):
    return type(function).submit(function, [m])


def _by_mine(function, m):
    return Mine.submit(function, [m])


def _by_own_submit(function, m):
    return OwnSubmit.submit(function, [m])


def _by_base(function, m):
    return ClassicalFunction.submit(function, [m])


def _mlir(function, send=_by_instance, timed=False):
    if timed:

        @pulse.kernel
        def k(q):
            d = get_drive_line(q)
            r = get_readout_line(q)
            m = readout(r, square(200, 0.05))
            ok, fix = send(function, m).result()
            if ok:
                if fix[0]:
                    drive(d, square(40, 0.1))

    else:

        @pulse.kernel
        def k(q):
            d = get_drive_line(q)
            r = get_readout_line(q)
            m = readout(r, square(200, 0.05))
            fix = send(function, m).result()
            if fix[0]:
                drive(d, square(40, 0.1))

    return pulse.compile(k).lower(Q[0]).mlir()


@pytest.mark.parametrize("cls", [Mine, Grandchild, Back, QuietChild])
@pytest.mark.parametrize("options", [{}, _TIMED], ids=["plain", "timed"])
def test_a_subclass_that_keeps_submit_sends_a_request_as_its_parent_does(cls, options):
    timed = bool(options)
    text = _mlir(_function(cls, **options), timed=timed)
    assert "classical" in text
    assert text == _mlir(_function(ClassicalFunction, **options), timed=timed)


@pytest.mark.parametrize("send", [_by_its_class, _by_mine, _by_base])
@pytest.mark.parametrize("cls", [ClassicalFunction, Mine])
@pytest.mark.parametrize("options", [{}, _TIMED], ids=["plain", "timed"])
def test_submit_read_off_a_class_sends_the_request(send, cls, options):
    timed = bool(options)
    expected = _mlir(_function(ClassicalFunction, **options), timed=timed)
    assert _mlir(_function(cls, **options), send, timed) == expected


@pytest.mark.parametrize("cls", _OVERRIDDEN)
def test_a_subclass_whose_submit_is_overridden_is_refused_in_a_kernel(cls):
    with pytest.raises(CompilationError, match=f"{cls.__name__} overrides submit()") as raised:
        _mlir(_function(cls))
    assert "ClassicalFunction.submit(fix, ...)" in str(raised.value)


@pytest.mark.parametrize("send", [_by_its_class, _by_own_submit])
def test_an_overridden_submit_read_off_its_class_is_refused(send):
    with pytest.raises(CompilationError, match="OwnSubmit overrides submit()"):
        _mlir(_function(OwnSubmit), send)


def test_a_submit_set_on_one_function_is_refused():
    function = _function(Mine)
    function.submit = lambda *args: "mine"  # type: ignore[method-assign]
    with pytest.raises(CompilationError, match="Mine overrides submit()"):
        _mlir(function)


@pytest.mark.parametrize("cls", [ClassicalFunction, Mine, *_OVERRIDDEN])
def test_classical_function_submit_sends_the_request_for_any_class(cls):
    assert _mlir(_function(cls), _by_base) == _mlir(_function(ClassicalFunction))


@pytest.mark.parametrize("cls", [ClassicalFunction, Mine, OwnSubmit])
def test_calling_a_classical_function_directly_in_a_kernel_is_refused(cls):
    function = _function(cls)

    @pulse.kernel
    def k(q):
        r = get_readout_line(q)
        m = readout(r, square(200, 0.05))
        function([m])

    send = "ClassicalFunction.submit(fix, ...)" if cls is OwnSubmit else "fix.submit(...)"
    with pytest.raises(CompilationError, match=re.escape(f"call {send} and take")):
        pulse.compile(k).lower(Q[0])


def test_outside_a_kernel_a_subclass_answers_as_before():
    assert _function(Mine).submit([1]).result() == [1]
    assert _function(Mine, **_TIMED).submit([1]).result() == (True, [1])
    assert _function(OwnSubmit).submit([1]).result() == [1]
    assert _function(MixinSubmit).submit([1]) == "mixin"
    assert _function(Late).submit([1]) == "late"
    assert _function(Back).submit([1]).result() == [1]
    assert type(_function(Mine, **_TIMED)) is Mine


def test_a_subclass_of_ones_own_is_freed():
    # Nothing holds a subclass of one's own: a thousand made in a function
    # are all gone once it returns.
    def make() -> list[weakref.ref[type]]:
        held = []
        for _ in range(1000):
            cls = type("Local", (ClassicalFunction,), {})
            assert _function(cls).submit([1]).result() == [1]
            held.append(weakref.ref(cls))
        return held

    held = make()
    gc.collect()
    assert [ref for ref in held if ref() is not None] == []


# ── A list of a subclass as the argument ─────────────────────────────────────


def _levels(levels: list[int]) -> pulse.Bits:
    return [levels[0] == 1]


class _Outcomes(list):
    pass


@pytest.mark.parametrize("body", [_fix, _levels], ids=["bits", "levels"])
@pytest.mark.parametrize("wrap", [pulse.Bits, _Outcomes, tuple])
def test_a_list_of_a_subclass_is_sent_as_the_list_it_is(body, wrap):
    function = ClassicalFunction(body, name="fix", max_latency_ns=400)
    expected = _mlir(function)
    assert _mlir(function, lambda f, m: f.submit(wrap([m]))) == expected


def test_an_empty_bits_is_refused_as_an_empty_list_is():
    with pytest.raises(CompilationError, match="'bits' is an empty list"):
        _mlir(_function(ClassicalFunction), lambda f, m: f.submit(pulse.Bits()))


@pytest.mark.parametrize(
    "wrap, shown",
    [
        (lambda m: {m}, "{measurement}"),
        (lambda m: {"a": [m]}, "{'a': [measurement]}"),
        (lambda m: m == 1, "(measurement == 1)"),
        (lambda m: 3, "3"),
    ],
    ids=["set", "dict", "comparison", "int"],
)
def test_an_argument_that_is_no_list_is_refused_naming_the_measurement(wrap, shown):
    message = f"fix.submit(): 'bits' is pulse.Bits; pass a list, got {shown}"
    with pytest.raises(CompilationError, match=re.escape(message)) as raised:
        _mlir(_function(ClassicalFunction), lambda f, m: f.submit(wrap(m)))
    assert "%v" not in str(raised.value)
