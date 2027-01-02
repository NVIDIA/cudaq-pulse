# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""List result lengths read from a classical function's bytecode: one
family of instructions per test, the lengths a version gets, and the
reason a version is rejected (with the line it points at)."""

import contextlib
import importlib
import inspect
import re
import sys

import cudaq_pulse as pulse
import pytest

K = 3
TABLE = {(0, 0): [0, 0, 0], (0, 1): [0, 0, 1], (1, 0): [1, 0, 0], (1, 1): [0, 1, 0]}
SHARED = [0, 0]


def _helper(bits):
    return sum(bits)


def _starred(*lists):
    return len(lists)


def _lengths(fn, **n):
    """The lengths of a version's results (1 for a scalar)."""
    return tuple(r.count for r in pulse.classical(fn, max_latency_ns=1).specialize(**n).results)


def _rejected(fn, match, **n):
    declared = pulse.classical(fn, max_latency_ns=1)
    with pytest.raises(pulse.CompilationError, match=match) as raised:
        declared.specialize(**n)
    return str(raised.value)


def _line(fn, text):
    """The line of *fn*'s source holding *text*."""
    lines, start = inspect.getsourcelines(fn)
    return start + next(i for i, s in enumerate(lines) if text in s)


# ── Loads, stores, arithmetic ───────────────────────────────────────────────


def _arith(x: pulse.Bits) -> pulse.Bits:
    m = len(x) * 3 // 2 - 1
    return [0] * (m % 4 + 1)


def _globals_and_constants(x: pulse.Bits) -> pulse.Bits:
    return x[:K] + [0] * len(SHARED)


def _unary(x: pulse.Bits) -> pulse.Bits:
    return [0] * -(-len(x)) + [1] * abs(-2)  # noqa: B002


@pytest.mark.parametrize(
    ("fn", "n", "expected"),
    [
        (_arith, 5, (3,)),
        (_arith, 4, (2,)),
        (_globals_and_constants, 5, (5,)),
        (_globals_and_constants, 2, (4,)),
        (_unary, 3, (5,)),
    ],
)
def test_numbers_from_lengths_follow_arithmetic(fn, n, expected):
    assert _lengths(fn, x=n) == expected


# ── Building and slicing lists ──────────────────────────────────────────────


def _slices(x: pulse.Bits) -> tuple[pulse.Bits, pulse.Bits, pulse.Bits, pulse.Bits]:
    return x[1:], x[::2], x[-2:], x[1:3]


def _concat(a: pulse.Bits, b: pulse.Bits) -> pulse.Bits:
    return [0] + a + b + [1]


def _repeat(a: pulse.Bits) -> pulse.Bits:
    return a * 2


def _unpack(x: pulse.Bits) -> pulse.Bits:
    first, *rest = x
    return rest


def test_slices_concatenation_repetition_and_unpacking():
    assert _lengths(_slices, x=5) == (4, 3, 2, 2)
    assert _lengths(_slices, x=2) == (1, 1, 2, 1)
    assert _lengths(_concat, a=3, b=4) == (9,)
    assert _lengths(_repeat, a=3) == (6,)
    assert _lengths(_unpack, x=4) == (3,)


# ── Branches ────────────────────────────────────────────────────────────────


def _pad_even(x: pulse.Bits) -> pulse.Bits:
    if len(x) % 2:
        return x + [0]
    return x


def _ternary(x: pulse.Bits) -> pulse.Bits:
    return x[:2] if len(x) > 3 else x


def _boolop(x: pulse.Bits, k: int) -> pulse.Bits:
    n = k and 2 or 3
    return [1] * n


def _two_returns(x: pulse.Bits) -> pulse.Bits:
    if x[0]:
        return x
    return x[1:]


def _match(x: pulse.Bits) -> pulse.Bits:
    match len(x):
        case 3:
            return x
        case _:
            return x + [0]


def _named_in_one_arm(x: pulse.Bits) -> pulse.Bits:
    out = [0, 0]
    if not x[0]:
        kept = out
    if not x[0]:
        kept.append(1)
    return out


def _in_a_tuple_in_one_arm(x: pulse.Bits) -> pulse.Bits:
    out = [0, 0]
    if not x[0]:
        kept = (out, 1)
    if not x[0]:
        kept[0].append(1)
    return out


def _a_method_in_one_arm(x: pulse.Bits) -> pulse.Bits:
    out = [0, 0]
    if not x[0]:
        append = out.append
    if not x[0]:
        append(1)
    return out


def _none_in_one_arm(x: pulse.Bits) -> pulse.Bits:
    out, kept = [0, 0], None
    if x[0]:
        kept = out
    if kept is not None:
        kept.append(1)
    return out


def _tested_for_none(x: pulse.Bits) -> pulse.Bits:
    kept = None
    if x[0]:
        kept = x
    if kept is None:
        return [0]
    return x


def _an_item_in_one_arm(x: pulse.Bits) -> pulse.Bits:
    out, rows = [0, 0], [[1], [2]]
    kept = out if x[0] else rows[0]
    kept.append(1)
    return out


def _only_read(x: pulse.Bits) -> pulse.Bits:
    out, kept = [0, 0], None
    if x[0]:
        kept = out
    flip = kept is not None and sum(kept)
    return [b ^ flip for b in out]


def test_branches_the_lengths_decide_take_one_path():
    assert _lengths(_pad_even, x=5) == (6,)
    assert _lengths(_pad_even, x=6) == (6,)
    assert _lengths(_ternary, x=5) == (2,)
    assert _lengths(_ternary, x=3) == (3,)
    assert _lengths(_match, x=3) == (3,)
    assert _lengths(_match, x=4) == (5,)


def test_branches_the_values_decide_are_rejected_at_their_line():
    message = _rejected(_two_returns, "different lengths", x=4)
    top, bottom = _line(_two_returns, "return x\n"), _line(_two_returns, "return x[1:]")
    assert f"(4 at line {top}, 3 at line {bottom})" in message
    message = _rejected(_boolop, "depending on its test", x=2)
    assert "`k and 2 or 3` has value 2 or 3" in message


def test_a_list_one_path_gives_a_second_name():
    for fn in (_named_in_one_arm, _in_a_tuple_in_one_arm, _a_method_in_one_arm):
        line = _line(fn, "if not x[0]:") + 2
        message = _rejected(fn, "`out` has length 2 or 3", x=4)
        assert f"depending on the if at line {line}" in message
    for fn in (_none_in_one_arm, _an_item_in_one_arm):
        message = _rejected(fn, "could change it", x=4)
        assert f"at line {_line(fn, 'kept.append')}" in message
    _rejected(_tested_for_none, "different lengths", x=4)
    assert _lengths(_only_read, x=4) == (2,)


# ── Loops ───────────────────────────────────────────────────────────────────


def _append(data: pulse.Bits) -> pulse.Bits:
    flip = sum(data) * 2 > len(data)
    out = []
    for b in data:
        out.append(b ^ flip)
    return out


def _corrections(syndrome: pulse.Bits) -> pulse.Bits:
    fix = [0] * (len(syndrome) + 1)
    for i in range(len(syndrome)):
        if syndrome[i] and (i == 0 or not syndrome[i - 1]):
            fix[i + 1] ^= 1
    return fix


def _nested(a: pulse.Bits, b: pulse.Bits) -> pulse.Bits:
    out = []
    for x in a:
        for y in b:
            out.append(x ^ y)
    return out


def _counted_while(x: pulse.Bits) -> pulse.Bits:
    out = []
    i = 0
    while i < len(x):
        out.append(x[i])
        i += 1
    return out


def _break(x: pulse.Bits) -> pulse.Bits:
    out = [0]
    for b in x:
        if b > 5:
            break
    else:
        out = out + [1]
    return out


def _until_zero(x: pulse.Bits) -> pulse.Bits:
    out = []
    i = 0
    while i < len(x) and x[i]:
        out.append(1)
        i += 1
    return out


def _append_if(x: pulse.Bits) -> pulse.Bits:
    out = []
    for b in x:
        if b:
            out.append(b)
    return out


def _then_the_other(x: pulse.Bits) -> pulse.Bits:
    first, out = [0], [1]
    for b in x:
        first.append(b)
        first = out
    return out


def _then_the_other_while(x: pulse.Bits) -> pulse.Bits:
    first, out = [0], [1]
    bits = list(x)
    while bits.pop():
        first.append(1)
        first = out
    return out


def _last_kept(x: pulse.Bits) -> pulse.Bits:
    out, last = [0], None
    for _ in x:
        if last is not None:
            last.append(1)
        last = out
    return out


def _in_a_tuple(x: pulse.Bits) -> pulse.Bits:
    out = [0]
    state = (out, 0)
    for b in x:
        state[0].append(b)
        state = (out, len(out))
    return out


def _no_longer_a_tuple(x: pulse.Bits) -> pulse.Bits:
    out, first = [0], [0]
    state = (first, 0)
    for b in x:
        if len(out) > 1:
            state = [0]
        else:
            state[0].append(b)
        out.append(b)
    return out


def _previous(x: pulse.Bits) -> pulse.Bits:
    out = [0]
    for i in range(len(x)):
        if i:
            out = out + previous  # noqa: F821
        previous = [x[i]]  # noqa: F841
    return out


def _counted_previous(x: pulse.Bits) -> pulse.Bits:
    out, n = [0], 0
    for b in x:
        if n:
            out = out + previous  # noqa: F821
        previous = [b]  # noqa: F841
        n += 1
    return out


def _taking_turns(x: pulse.Bits) -> pulse.Bits:
    a, c = [0], [0]
    b = a
    for _ in x:
        a.append(1)
        a, b, c = b, c, a
    return c


def test_loops_that_move_by_the_same_amount_each_pass():
    assert _lengths(_append, data=7) == (7,)
    assert _lengths(_corrections, syndrome=4) == (5,)
    assert _lengths(_nested, a=3, b=2) == (6,)
    assert _lengths(_counted_while, x=4) == (4,)
    assert _lengths(_break, x=3) == (2,)  # a bit is never above 5


def test_a_pass_that_changes_which_names_hold_a_list():
    for fn in (_then_the_other, _last_kept, _in_a_tuple, _no_longer_a_tuple, _taking_turns):
        for n in range(1, 6):
            assert _lengths(fn, x=n) == (len(fn([0] * n)),), (fn.__name__, n)
    _rejected(_taking_turns, "can't follow its control flow", x=20)
    _rejected(_then_the_other_while, "`out` changes inside the `while` loop", x=3)


def test_a_name_an_earlier_pass_binds():
    line = _line(_previous, "if i:")
    assert f"depending on the if at line {line}" in _rejected(_previous, "`out` has length", x=3)
    _rejected(_counted_previous, "`out` changes inside the `for` loop", x=3)


def test_loops_the_values_decide_are_rejected_at_their_line():
    message = _rejected(_until_zero, "changes inside the `while` loop", x=4)
    assert f"at line {_line(_until_zero, 'while i')}, which runs a number of times" in message
    message = _rejected(_append_if, "depending on the if", x=4)
    assert (
        f"`out` has length 1 or 0 depending on the if at line {_line(_append_if, 'if b')}"
        in message
    )


# ── Comprehensions, generators, builtins ────────────────────────────────────


def _comprehension(data: pulse.Bits) -> pulse.Bits:
    return [data[i] ^ data[i + 1] for i in range(len(data) - 1)]


def _zip(this_round: pulse.Bits, previous: pulse.Bits) -> pulse.Bits:
    return [a ^ b for a, b in zip(this_round, previous)]  # noqa: B905


def _generator(x: pulse.Bits) -> pulse.Bits:
    return list(b ^ 1 for b in x)


def _map(x: pulse.Bits) -> pulse.Bits:
    return list(map(lambda b: 1 - b, x))


def _builtins(x: pulse.Bits, xs: list[int]) -> pulse.Bits:
    return sorted(x) + list(reversed(x)) + [0] * max(len(x), len(xs), 2) + [1] * min(len(x), 1)


def _ones(x: pulse.Bits) -> pulse.Bits:
    return [b for b in x if b]


def _filter(x: pulse.Bits) -> pulse.Bits:
    return list(filter(None, x))


def test_comprehensions_generators_and_builtins():
    assert _lengths(_comprehension, data=5) == (4,)
    assert _lengths(_zip, this_round=8, previous=8) == (8,)
    assert _lengths(_generator, x=3) == (3,)
    assert _lengths(_map, x=3) == (3,)
    assert _lengths(_builtins, x=3, xs=5) == (12,)


def test_a_condition_on_the_values_is_rejected_with_the_comprehension():
    message = _rejected(_ones, "is a comprehension with a condition", x=4)
    assert "`[b for b in x if b]` is a comprehension with a condition (`if b`)" in message
    assert f"(line {_line(_ones, 'return')})" in message
    _rejected(_filter, r"`filter\(None, x\)` keeps only some items", x=4)


def _over_a_set(x: pulse.Bits) -> pulse.Bits:
    return [b ^ 1 for b in set(x)]


def _generator_over_a_set(x: pulse.Bits) -> pulse.Bits:
    return list(b ^ 1 for b in set(x))


def _nested_ranges(x: pulse.Bits) -> pulse.Bits:
    return [0 for i in range(len(x)) for _ in range(i)]


def _for_ranges(x: pulse.Bits) -> pulse.Bits:
    out = []
    for i in range(len(x)):
        for _ in range(i):
            out.append(0)
    return out


def _over_the_set_bits(x: pulse.Bits) -> pulse.Bits:
    fired = [b for b in x if b]
    return [b for _ in fired for b in x]


def _for_the_sum(x: pulse.Bits) -> pulse.Bits:
    out = []
    for _ in range(sum(x)):
        out.append(0)
    return out


def test_what_a_loop_runs_over_is_named_when_it_has_no_length():
    for fn, text, reason in (
        (_over_a_set, "set(x)", "`set(x)` returns something whose length"),
        (_generator_over_a_set, "set(x)", "`set(x)` returns something whose length"),
        (_nested_ranges, "range(i)", "`i` depends on values"),
        (_for_ranges, "range(i)", "whose number of passes isn't known (`i` depends on values"),
        (_over_the_set_bits, "if b", "`[b for b in x if b]` is a comprehension with a condition"),
        (_for_the_sum, "range", "whose number of passes isn't known (`sum(x)` depends on values"),
    ):
        message = _rejected(fn, re.escape(reason), x=4)
        assert f"(line {_line(fn, text)})" in message


def test_a_number_a_generator_expression_assigns_is_not_followed():
    def f(x: pulse.Bits) -> pulse.Bits:
        n = 5
        sum((n := i) for i in range(1, 3))
        return [0] * n

    _rejected(f, "`n` is assigned in a generator expression", x=3)


def _pairs_read_twice(x: pulse.Bits) -> pulse.Bits:
    pairs = zip(x, x[1:], strict=False)
    left = []
    right = []
    for a, _ in pairs:
        left.append(a)
    for _, b in pairs:
        right.append(b)
    return [0, *left, *right]


def _map_read_twice(x: pulse.Bits) -> pulse.Bits:
    flipped = map(lambda b: b ^ 1, x)
    parity = sum(flipped) % 2
    return [parity, *flipped]


def _generator_read_twice(x: pulse.Bits) -> pulse.Bits:
    flipped = (b ^ 1 for b in x)
    return [any(flipped), *flipped]


def _reversed_read_twice(x: pulse.Bits) -> pulse.Bits:
    back = reversed(x)
    return [*back, *back]


def _read_to_a_break(x: pulse.Bits) -> pulse.Bits:
    numbered = enumerate(x)
    first = 0
    for i, b in numbered:
        if b:
            first = i
            break
    return [first, *[0] * len(list(numbered))]


def _list_then_map(x: pulse.Bits) -> pulse.Bits:
    out = list(x)
    for _ in range(3):
        parity = sum(out) % 2
        out = map(lambda b, p=parity: b ^ p, out)
    return list(out)


def _each_read_once(x: pulse.Bits) -> pulse.Bits:
    out = []
    for _ in range(2):
        pairs = zip(x, x, strict=True)
        for a, b in pairs:
            out.append(a ^ b)
    back = reversed(out) if len(out) > 4 else out
    return [b for b in back]


def test_an_iterator_gives_its_items_once():
    for fn, text in (
        (_pairs_read_twice, "for a, _"),
        (_map_read_twice, "sum(flipped)"),
        (_generator_read_twice, "any(flipped)"),
        (_reversed_read_twice, "*back"),
        (_read_to_a_break, "for i, b"),
    ):
        _rejected(fn, f"is an iterator, and line {_line(fn, text)} already reads it", x=3)
    _rejected(_list_then_map, "`out` changes inside the `for` loop", x=3)
    for n in (1, 2, 3):
        assert _lengths(_each_read_once, x=n) == (2 * n,)


# ── Counting set bits ───────────────────────────────────────────────────────


def _padded(syndrome: pulse.Bits) -> tuple[int, list[int]]:
    where = [i for i, s in enumerate(syndrome) if s]
    return len(where), where + [0] * (len(syndrome) - len(where))


def _ones_then_zeros(x: pulse.Bits) -> pulse.Bits:
    return [b for b in x if b] + [0] * (len(x) - sum(x))


def _ints_then_zeros(xs: list[int]) -> list[int]:
    return [b for b in xs if b] + [0] * (len(xs) - sum(xs))


def test_what_the_count_of_set_bits_cancels_is_a_length():
    assert _lengths(_padded, syndrome=6) == (1, 6)
    assert _lengths(_ones_then_zeros, x=5) == (5,)
    # The sum of integers is not a count of items.
    _rejected(_ints_then_zeros, "depends on values", xs=5)


def _lookup(syndrome: pulse.Bits) -> pulse.Bits:
    return TABLE[tuple(syndrome)]


def test_a_module_table_of_equal_lists_gives_their_length():
    assert _lengths(_lookup, syndrome=2) == (3,)


# ── What could change a list ────────────────────────────────────────────────


def _passed(syndrome: pulse.Bits) -> pulse.Bits:
    w = _starred(syndrome)
    return [w > len(syndrome) // 2] * len(syndrome)


def _passed_by_keyword(x: pulse.Bits) -> pulse.Bits:
    out = [0, 0]
    _helper(bits=out)
    return out


def _in_a_container(x: pulse.Bits) -> pulse.Bits:
    out = [0]
    box = [out]
    box[0].append(1)
    return out


def _each_in_turn(x: pulse.Bits) -> pulse.Bits:
    left, right = [0], [1]
    for side in (left, right):
        side.append(x[0])
    return left + right


def _each_extended(x: pulse.Bits) -> pulse.Bits:
    left, right = [0], [1]
    for side in [left, right]:
        side += x
    return left


def _chosen_by_value(x: pulse.Bits) -> pulse.Bits:
    left, right = [0], [1]
    (left, right)[x[0]].append(1)
    return left


def _extended_in_a_container(x: pulse.Bits) -> pulse.Bits:
    out = [0]
    rows = [out, [1]]
    rows[0] += x
    return out


def _the_longer(x: pulse.Bits) -> pulse.Bits:
    out, other = list(x), [0]
    longer = max(out, other, key=len)
    longer.append(1)
    return out


def _numbered(x: pulse.Bits) -> pulse.Bits:
    left, right = [0], [1]
    for i, side in enumerate((left, right)):
        side.append(i)
    return left


def _in_a_generator(x: pulse.Bits) -> pulse.Bits:
    left, right = [0], [1]
    any(side.append(1) for side in (left, right))
    return left


def _items_read(x: pulse.Bits) -> pulse.Bits:
    left, right = [0], [1]
    parity = 0
    for side in (left, right):
        parity ^= sum(side)
    return left + [parity, *right]


def _closure(x: pulse.Bits) -> pulse.Bits:
    out = []

    def add(v):
        out.append(v)

    for b in x:
        add(b)
    return out


def _nonlocal(x: pulse.Bits) -> pulse.Bits:
    n = 1

    def bump():
        nonlocal n
        n = 5

    bump()
    return [0] * n


def _assigns_nonlocal():
    m = 1

    def f(x: pulse.Bits) -> pulse.Bits:
        nonlocal m
        m = len(x) + 1
        return [0] * m

    return f


def _shared(x: pulse.Bits) -> pulse.Bits:
    SHARED.append(1)
    return list(SHARED)


def _aliased(x: pulse.Bits) -> pulse.Bits:
    a = list(x)
    b = a
    b.append(1)
    return a


def test_a_list_changed_as_an_item_has_no_length():
    for fn, change in (
        (_chosen_by_value, ".append(1)"),
        (_extended_in_a_container, "rows[0] += x"),
        (_the_longer, "longer.append"),
        (_in_a_generator, "side.append"),
    ):
        message = _rejected(fn, "could change it", x=3)
        assert f"(line {_line(fn, change)})" in message
    for fn in (_each_in_turn, _each_extended, _numbered):
        _rejected(fn, "`left` changes inside the `for` loop", x=3)
    assert _lengths(_items_read, x=3) == (3,)


def test_a_list_something_unseen_could_change_has_no_length():
    message = _rejected(_passed, "is passed to `_starred\\(\\)`", syndrome=6)
    assert f"at line {_line(_passed, 'w = ')}, which could change its length" in message
    _rejected(_passed_by_keyword, "is passed to `_helper\\(\\)`", x=2)
    _rejected(_in_a_container, "could change it", x=2)
    _rejected(_closure, "`out` is used by a nested function", x=2)
    _rejected(_nonlocal, "`n` is used by a nested function", x=2)
    _rejected(_shared, "`SHARED` is a module-level variable the function changes", x=2)
    assert _lengths(_aliased, x=3) == (4,)


def _append_kept(x: pulse.Bits) -> pulse.Bits:
    out = []
    append = out.append
    for b in x:
        append(b ^ 1)
    return out


def _append_kept_in_arms(x: pulse.Bits) -> pulse.Bits:
    out = []
    append = out.append
    if x[0]:
        append(1)
    else:
        append(0)
    append(x[0])
    return out


def _pop_kept(x: pulse.Bits) -> pulse.Bits:
    out = list(x)
    pop = out.pop
    while len(out) > 2:
        pop()
    return out


def _append_if_kept(x: pulse.Bits) -> pulse.Bits:
    out = [0]
    append = out.append
    if x[0]:
        append(1)
    return out


def _one_of_two_methods(x: pulse.Bits) -> pulse.Bits:
    out = [0, 0]
    change = out.append if x[0] else out.remove
    change(0)
    return out


def _append_passed(x: pulse.Bits) -> pulse.Bits:
    out = [0]
    list(map(out.append, x))
    return out


def _append_in_a_list(x: pulse.Bits) -> pulse.Bits:
    out = [0]
    steps = [out.append]
    steps[0](1)
    return out


def _index_passed(x: pulse.Bits) -> pulse.Bits:
    order = [1, 0]
    return order + list(map(order.index, x))


def test_a_method_of_a_list_kept_in_a_name():
    assert _lengths(_append_kept, x=5) == (5,)
    assert _lengths(_append_kept_in_arms, x=5) == (2,)
    assert _lengths(_pop_kept, x=5) == (2,)
    assert _lengths(_index_passed, x=3) == (5,)
    message = _rejected(_append_if_kept, "`out` has length 2 or 1", x=5)
    assert f"depending on the if at line {_line(_append_if_kept, 'if x')}" in message
    _rejected(_one_of_two_methods, "depending on its test", x=5)
    message = _rejected(_append_passed, "`out.append` is passed to `map\\(\\)`", x=5)
    assert f"at line {_line(_append_passed, 'map')}, which could change its length" in message
    _rejected(_append_in_a_list, "could change it", x=5)


def test_a_nonlocal_number_the_function_assigns_is_followed():
    assert _lengths(_assigns_nonlocal(), x=3) == (4,)


# ── Plain Python helpers ────────────────────────────────────────────────────


def _pad(xs, n=2):
    return xs + [0] * n


def _twice(xs):
    return [*xs, *xs]


def _grow_if_long(xs):
    if len(xs) > 3:
        xs.append(1)


def _same(xs):
    return xs


def _first_ones(xs):
    return xs[: xs[0]]


def _halves(xs):
    return _halves(xs[1:]) if xs else []


def _majority(x: pulse.Bits) -> pulse.Bits:
    w = _helper(x)
    return [w > len(x) // 2] * len(x)


def _nested_helpers(x: pulse.Bits) -> pulse.Bits:
    return _pad(_twice(x))


def _changed_by_a_helper(x: pulse.Bits) -> pulse.Bits:
    out = list(x)
    _grow_if_long(out)
    _grow_if_long(out)
    return out


def _returned_alias(x: pulse.Bits) -> pulse.Bits:
    out = _same(list(x))
    out.append(0)
    return out


def _value_dependent_helper(x: pulse.Bits) -> pulse.Bits:
    return _first_ones(x)


def _recursive_helper(x: pulse.Bits) -> pulse.Bits:
    return _halves(x)


def _swapped(x: pulse.Bits) -> pulse.Bits:
    return _pad(x)


@pytest.mark.parametrize(
    ("fn", "n", "expected"),
    [
        (_majority, 6, (6,)),
        (_nested_helpers, 3, (8,)),
        (_changed_by_a_helper, 3, (3,)),
        (_changed_by_a_helper, 4, (6,)),
        (_returned_alias, 2, (3,)),
    ],
)
def test_lengths_follow_plain_python_helpers(fn, n, expected):
    assert _lengths(fn, x=n) == expected


def test_a_helper_reason_names_the_call():
    message = _rejected(_value_dependent_helper, "in `_first_ones\\(x\\)`, `xs\\[0\\]`", x=3)
    assert f"(line {_line(_value_dependent_helper, 'return _first_ones')})" in message
    _rejected(_recursive_helper, "`_halves\\(xs\\[1:\\]\\)` calls itself", x=3)


def test_a_version_rereads_the_helpers_it_called(monkeypatch):
    declared = pulse.classical(_swapped, max_latency_ns=1)
    assert declared.specialize(x=3).results[0].count == 5
    monkeypatch.setattr(sys.modules[__name__], "_pad", _twice)
    assert declared.specialize(x=4).results[0].count == 8


# ── Exceptions and with ─────────────────────────────────────────────────────


def _try(x: pulse.Bits, k: int) -> pulse.Bits:
    out = [0]
    try:
        out.append(1)
        if k:
            raise ValueError
        out.append(2)
    except ValueError:
        pass
    return out


def _try_finally(x: pulse.Bits) -> pulse.Bits:
    out = []
    try:
        out.append(1)
    finally:
        out.append(2)
    return out


def _with(x: pulse.Bits) -> pulse.Bits:
    with contextlib.nullcontext():
        out = [b for b in x]
    return out


def _with_suppress(x: pulse.Bits, k: int) -> pulse.Bits:
    out = []
    with contextlib.suppress(ValueError):
        out.append(1)
        if k:
            raise ValueError
        out.append(2)
    return out


def test_exceptions_follow_the_edges_to_their_handler():
    assert _lengths(_try_finally, x=2) == (2,)
    assert _lengths(_with, x=3) == (3,)
    _rejected(_try, "`out` has length", x=2)
    _rejected(_with_suppress, "`out` has length", x=2)


# ── Parameters the values decide ────────────────────────────────────────────


def _head(x: pulse.Bits, k: int) -> pulse.Bits:
    return x[:k]


def test_a_number_parameter_is_known_only_at_run_time():
    message = _rejected(_head, "`k` is a number parameter, known only when the function runs", x=5)
    assert f"(line {_line(_head, 'return')})" in message
    assert message.endswith(
        "Write it in plain Python, or give it a fixed size: -> pulse.Length[pulse.Bits, 8]."
    )


# ── One run for every version ───────────────────────────────────────────────

WIDTH = 2


def _widened(x: pulse.Bits) -> pulse.Bits:
    return x + [0] * WIDTH + [0] * len(SHARED)


@pytest.fixture
def python_inference(monkeypatch):
    """Lengths from classical._infer alone, for tests of the rules it keeps."""
    classical = importlib.import_module("cudaq_pulse.classical")
    monkeypatch.setattr(classical, "infer_list_lengths", lambda *arguments: None)


def _versions(fn, name, counts):
    declared = pulse.classical(fn, max_latency_ns=1)
    found = [tuple(r.count for r in declared.specialize(**{name: n}).results) for n in counts]
    return found, declared._length_rules.runs


@pytest.mark.usefixtures("python_inference")
def test_a_body_runs_once_and_its_lengths_serve_every_version():
    assert _versions(_corrections, "syndrome", range(1, 9)) == ([(n + 1,) for n in range(1, 9)], 1)
    assert _versions(_arith, "x", range(1, 9)) == (
        [((n * 3 // 2 - 1) % 4 + 1,) for n in range(1, 9)],
        1,
    )
    assert _versions(_padded, "syndrome", [4, 2, 7]) == ([(1, 4), (1, 2), (1, 7)], 1)


@pytest.mark.usefixtures("python_inference")
def test_a_loop_the_lengths_end_runs_for_each_version():
    assert _versions(_counted_while, "x", range(1, 5)) == ([(n,) for n in range(1, 5)], 4)


@pytest.mark.usefixtures("python_inference")
def test_a_changed_global_runs_the_body_again():
    global WIDTH
    declared = pulse.classical(_widened, max_latency_ns=1)
    assert declared.specialize(x=3).results[0].count == 7
    assert declared.specialize(x=4).results[0].count == 8
    WIDTH = 3
    SHARED.append(0)
    try:
        assert declared.specialize(x=5).results[0].count == 11
    finally:
        WIDTH = 2
        SHARED.pop()
    assert declared.specialize(x=6).results[0].count == 10
    assert declared._length_rules.runs == 2


@pytest.mark.usefixtures("python_inference")
def test_a_rejected_version_keeps_no_rule():
    declared = pulse.classical(_until_zero, max_latency_ns=1)
    for n in (4, 5):
        with pytest.raises(pulse.CompilationError, match="changes inside the `while` loop"):
            declared.specialize(x=n)
    assert declared._length_rules.runs == 2
    assert declared._length_rules.rules == []


def test_inference_reads_no_source():
    import linecache

    read = []
    getlines = linecache.getlines
    linecache.getlines = lambda *a, **k: read.append(1) or getlines(*a, **k)
    try:
        assert _lengths(_corrections, syndrome=3) == (4,)
        assert _lengths(_padded, syndrome=4) == (1, 4)
    finally:
        linecache.getlines = getlines
    assert read == []
