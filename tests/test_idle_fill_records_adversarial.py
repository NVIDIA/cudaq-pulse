# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fill records against adversarial fills: what a fill reads changed between
windows (rebound globals, attributes and cells, a calibration sweep, mutable
defaults, generator expressions), host calls that may vary, tone state, list
slots and loops. Each program is built with records and without them and
must be the same, module, export and idle windows (or the same error)."""

# ruff: noqa: F821, B006, E731, N802

from __future__ import annotations

import importlib
import itertools
import sys
import types

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.quantum_systems import DragPulse, PhysicalQudit

W = importlib.import_module("cudaq_pulse._idle_windows")


_X = DragPulse(duration_ns=32.0, sigma_ns=8.0, beta_ns=0.0)
_Y = DragPulse(duration_ns=32.0, sigma_ns=8.0, beta_ns=0.5)
CALS = {"x": _X}
SYSTEM = pulse.quantum_system(
    name="adv-records",
    qudits={
        k: PhysicalQudit(
            k, 5.0e9 + 1.0e8 * k, 50.0, 30.0, calibrations=CALS if k == 0 else {"x": _X}
        )
        for k in range(3)
    },
)
Q = SYSTEM.qudits
FLIP = round(_X.duration_ns * SYSTEM.clock_ghz)


class Patch:
    def __init__(self):
        self.undo = []

    def set(self, o, n, v):
        self.undo.append((o, n, getattr(o, n)))
        setattr(o, n, v)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        for o, n, v in reversed(self.undo):
            setattr(o, n, v)


def seen(program):
    return (
        program.mlir(),
        program.export_to_controller(),
        [(w.qudit, w.start, w.end, w.filled, w.result) for w in program.idle_windows],
    )


def outcome(make):
    try:
        return seen(make())
    except Exception as error:  # noqa: BLE001
        return (type(error).__name__, str(error)[:300])


def with_and_without(make, reset=lambda: None):
    written = []
    write = W._FillRecord.write

    def counted(self, tracer, builder):
        written.append(1)
        write(self, tracer, builder)

    with Patch() as p:
        p.set(W._FillRecord, "write", counted)
        reset()
        a = outcome(make)
    with Patch() as p:
        p.set(W._FillRecord, "finish", lambda self, tracer, builder: False)
        reset()
        b = outcome(make)
    return a, b, len(written)


def program_of(kernel, rule, schedule="alap"):
    compiled = pulse.compile(kernel, quantum_system=SYSTEM, schedule=schedule)
    return compiled.replace_idle(rule).lower(Q[0], Q[1], Q[2])


def two_windows(hook, start=lambda: None):
    """Two idle windows of one length on qudit 0, *hook()* run on the host
    between them, *start()* first."""

    @pulse.kernel
    def twice(a, b, c):
        start()
        da, db = get_drive_line(a), get_drive_line(b)
        drive(da, square(FLIP, 0.2))
        sync(da, db)
        drive(db, square(1000, 0.1))
        sync(da, db)
        drive(da, square(FLIP, 0.2))
        sync(da, db)
        hook()
        drive(db, square(1000, 0.1))
        sync(da, db)
        drive(da, square(FLIP, 0.2))

    return twice


CASES: dict[str, tuple] = {}


def case(
    name, fill, hook=lambda: None, reset=lambda: None, kernel=None, schedule="alap", **rule_kw
):
    CASES[name] = (fill, hook, reset, kernel, schedule, rule_kw)


def fill_amp(get):
    """A fill whose middle drive's amplitude is get(); lead and tail waits."""

    def body(qudit, window: int):
        line = get_drive_line(qudit)
        lead = (window - FLIP) // 2
        wait(line, lead)
        drive(line, square(FLIP, get()))
        wait(line, window - FLIP - lead)

    return body


@pulse.kernel
def f_base(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    drive(line, square(FLIP, 0.1))
    wait(line, window - FLIP - lead)


case("baseline: plain fill, no-op hook", f_base)
case(
    "baseline: plain fill, centred, leading/trailing",
    f_base,
    align="center",
    leading=True,
    trailing=True,
)


@pulse.kernel
def twice_nohook(a, b, c):
    da, db = get_drive_line(a), get_drive_line(b)
    drive(da, square(FLIP, 0.2))
    sync(da, db)
    drive(db, square(1000, 0.1))
    sync(da, db)
    drive(da, square(FLIP, 0.2))
    sync(da, db)
    drive(db, square(1000, 0.1))
    sync(da, db)
    drive(da, square(FLIP, 0.2))


case("baseline: plain fill, no hook call at all", f_base, kernel=twice_nohook)

# -- 1. a global number rebound between windows by a host call
AMP = 0.1


def bump_global():
    global AMP
    AMP = 0.3


def reset_global():
    global AMP
    AMP = 0.1


@pulse.kernel
def f_global(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    drive(line, square(FLIP, AMP))
    wait(line, window - FLIP - lead)


case("global float rebound by a host call between windows", f_global, bump_global, reset_global)


# -- 2. a class attribute (class is 'fixed') rebound
class Cfg:
    amp = 0.1


def bump_cls():
    Cfg.amp = 0.3


def reset_cls():
    Cfg.amp = 0.1


@pulse.kernel
def f_cls(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    drive(line, square(FLIP, Cfg.amp))
    wait(line, window - FLIP - lead)


case("class attribute rebound between windows", f_cls, bump_cls, reset_cls)

# -- 3. a module attribute rebound
cfgmod = types.ModuleType("_fill_records_cfgmod")
cfgmod.AMP = 0.1
sys.modules["_fill_records_cfgmod"] = cfgmod


def bump_mod():
    cfgmod.AMP = 0.3


def reset_mod():
    cfgmod.AMP = 0.1


@pulse.kernel
def f_mod(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    drive(line, square(FLIP, cfgmod.AMP))
    wait(line, window - FLIP - lead)


case("module attribute rebound between windows", f_mod, bump_mod, reset_mod)


# -- 4. a closure cell rebound by a sibling host function
def make_closure():
    amp = 0.1

    @pulse.kernel
    def f_cell(qudit, window: int):
        line = get_drive_line(qudit)
        lead = (window - FLIP) // 2
        wait(line, lead)
        drive(line, square(FLIP, amp))
        wait(line, window - FLIP - lead)

    def bump():
        nonlocal amp
        amp = 0.3

    def reset():
        nonlocal amp
        amp = 0.1

    return f_cell, bump, reset


f_cell, bump_cell, reset_cell = make_closure()
case("closure cell rebound between windows", f_cell, bump_cell, reset_cell)

# -- 5. attribute on the kernel object


@pulse.kernel
def f_attr(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    drive(line, square(FLIP, f_attr.amp))
    wait(line, window - FLIP - lead)


f_attr.amp = 0.1


def bump_attr():
    f_attr.amp = 0.3


def reset_attr():
    f_attr.amp = 0.1


case("attribute on the fill's kernel object", f_attr, bump_attr, reset_attr)

# -- 6. a kernel the fill calls, with a mutable default shared with the host
SHARED = [0.1]


def bump_default():
    SHARED.append(0.3)


def reset_default():
    SHARED[:] = [0.1]


@pulse.kernel
def pulse_of(line, amps=SHARED):
    drive(line, square(FLIP, amps[-1]))


@pulse.kernel
def f_default(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    pulse_of(line)
    wait(line, window - FLIP - lead)


case("called kernel's mutable default changed by the host", f_default, bump_default, reset_default)


@pulse.kernel
def grow(line, acc=[]):  # noqa: B006
    acc += [1]
    drive(line, square(FLIP, 0.1 * len(acc)))


@pulse.kernel
def f_selfmut(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    grow(line)
    wait(line, window - FLIP - lead)


def reset_selfmut():
    grow.__pulse_kernel_fn__.__defaults__[0].clear()


case("called kernel's default list grown by itself (+=)", f_selfmut, reset=reset_selfmut)

# -- 8. generator expression reading a mutable global
AMPS = [0.1]


def bump_amps():
    AMPS.append(0.3)


def reset_amps():
    AMPS[:] = [0.1]


@pulse.kernel
def f_genexpr(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    drive(line, square(FLIP, max(a for a in AMPS)))
    wait(line, window - FLIP - lead)


case("generator expression over a mutable global", f_genexpr, bump_amps, reset_amps)


@pulse.kernel
def f_lambda(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    get = lambda: AMPS[-1]  # noqa: E731
    wait(line, lead)
    drive(line, square(FLIP, get()))
    wait(line, window - FLIP - lead)


case("lambda reading a mutable global", f_lambda, bump_amps, reset_amps)

# -- 9. sum/min/max over a global tuple of floats rebound
TUP = (0.1,)


def bump_tup():
    global TUP
    TUP = (0.3,)


def reset_tup():
    global TUP
    TUP = (0.1,)


@pulse.kernel
def f_tup(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    drive(line, square(FLIP, max(TUP)))
    wait(line, window - FLIP - lead)


case("global tuple rebound", f_tup, bump_tup, reset_tup)

# -- 10. randomness / time via package-namespace look-alikes
import random  # noqa: E402

_rng = random.Random(1)


@pulse.kernel
def f_random(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    drive(line, square(FLIP, 0.1 + 0.1 * _rng.random()))
    wait(line, window - FLIP - lead)


case("random.Random().random()", f_random, reset=lambda: _rng.seed(1))


COUNTER = itertools.count()


@pulse.kernel
def f_next(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    drive(line, square(FLIP, 0.1 + 0.01 * (next(COUNTER) % 3)))
    wait(line, window - FLIP - lead)


def reset_counter():
    global COUNTER
    COUNTER = itertools.count()


case("next() on a global counter", f_next, reset=reset_counter)

# -- 11. calibration changed by the host between windows


def bump_cal():
    CALS["x"] = _Y


def reset_cal():
    CALS["x"] = _X


@pulse.kernel
def f_cal(qudit, window: int):
    line = get_drive_line(qudit)
    flip = line.get_calibration(pulse.gates.X)
    lead = (window - FLIP) // 2
    wait(line, lead)
    drive(line, flip)
    wait(line, window - FLIP - lead)


case("qudit calibration replaced between windows", f_cal, bump_cal, reset_cal)

# -- 12. try/except inside the fill
FLAG = {"bad": True}


@pulse.kernel
def f_try(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    try:
        amp = 0.3 if not FLAGS[0] else 1 / 0
    except ZeroDivisionError:
        amp = 0.1
    drive(line, square(FLIP, amp))
    wait(line, window - FLIP - lead)


FLAGS = (True,)


def bump_flags():
    global FLAGS
    FLAGS = (False,)


def reset_flags():
    global FLAGS
    FLAGS = (True,)


case("try/except on a rebound global", f_try, bump_flags, reset_flags)

# -- 13. phase/frequency state of the tone at entry, changed by the main program between windows


@pulse.kernel
def f_plain(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    drive(line, square(FLIP, 0.1))
    wait(line, window - FLIP - lead)


@pulse.kernel
def shifted(a, b, c):
    da, db = get_drive_line(a), get_drive_line(b)
    drive(da, square(FLIP, 0.2))
    sync(da, db)
    drive(db, square(1000, 0.1))
    sync(da, db)
    drive(da, square(FLIP, 0.2))
    shift_phase(da.tone, 0.5)
    shift_frequency(da.tone, 1.0e6)
    sync(da, db)
    drive(db, square(1000, 0.1))
    sync(da, db)
    drive(da, square(FLIP, 0.2))


case("tone phase/frequency changed between windows (main program)", f_plain, kernel=shifted)


@pulse.kernel
def f_tone(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    shift_phase(line.tone, 0.25)
    drive(line, square(FLIP, 0.1))
    shift_phase(line.tone, -0.25)
    wait(line, window - FLIP - lead)


case("fill shifts its own tone; main shifts between windows", f_tone, kernel=shifted)
for align in ("center", "end", "start"):
    case(
        f"fill shifts its own tone, align={align}, leading/trailing",
        f_tone,
        kernel=shifted,
        align=align,
        leading=True,
        trailing=True,
    )


# -- 14. kernel line rebinding between windows: da replaced by a new value in a list
@pulse.kernel
def listed(a, b, c):
    lines = [get_drive_line(a), get_drive_line(b)]
    drive(lines[1], square(1000, 0.1))
    sync(lines[0], lines[1])
    drive(lines[1], square(1000, 0.1))
    sync(lines[0], lines[1])
    drive(lines[0], square(FLIP, 0.2))
    drive(lines[1], square(1000, 0.1))
    sync(lines[0], lines[1])


case(
    "lines held in a kernel list (slot moves)",
    f_tone,
    kernel=listed,
    align="center",
    leading=True,
    trailing=True,
)

# -- 15. window inside an unrolled loop with a loop variable feeding the main program


@pulse.kernel
def looped(a, b, c):
    da, db = get_drive_line(a), get_drive_line(b)
    for i in range(6):
        drive(db, square(1000, 0.1))
        sync(da, db)
        drive(da, square(FLIP, 0.05 * (i % 2)))
        sync(da, db)


case(
    "windows in a loop with varying neighbours", f_tone, kernel=looped, leading=True, trailing=True
)
case("windows in a loop, asap", f_tone, kernel=looped, schedule="asap", leading=True, trailing=True)


# -- Second round


# A. a calibration sweep: the main program's unrolled loop sets a module value the fill reads
SWEEP = 0.1


def set_sweep(v):
    global SWEEP
    SWEEP = v


@pulse.kernel
def f_sweep(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    drive(line, square(FLIP, SWEEP))
    wait(line, window - FLIP - lead)


@pulse.kernel
def sweep(a, b, c):
    da, db = get_drive_line(a), get_drive_line(b)
    for amp in (0.1, 0.2, 0.3, 0.4):
        set_sweep(amp)
        drive(da, square(FLIP, 0.2))
        sync(da, db)
        drive(db, square(1000, 0.1))
        sync(da, db)
    drive(da, square(FLIP, 0.2))


case("sweep: unrolled host loop sets a module float the fill reads", f_sweep, kernel=sweep)


# B. a kernel the fill calls reads the rebound global (nested kernel path of _fixed_code)
@pulse.kernel
def inner_amp(line):
    drive(line, square(FLIP, SWEEP))


@pulse.kernel
def f_nested(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    inner_amp(line)
    wait(line, window - FLIP - lead)


case("sweep: a kernel the fill calls reads the module float", f_nested, kernel=sweep)

# C. generator expression variants over a mutable global
AMPS = [0.1]


def push_amp():
    AMPS.append(0.3)


def reset_amps():
    AMPS[:] = [0.1]


@pulse.kernel
def f_gen2(qudit, window: int):
    line = get_drive_line(qudit)
    vals = tuple(a for a in AMPS)
    lead = (window - FLIP) // 2
    wait(line, lead)
    drive(line, square(FLIP, vals[-1]))
    wait(line, window - FLIP - lead)


case("tuple(genexpr over a mutable global)", f_gen2, push_amp, reset_amps)


@pulse.kernel
def f_gen3(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    for a in (x for x in AMPS[-1:]):
        drive(line, square(FLIP, a))
    wait(line, window - FLIP - lead)


case("for over a genexpr over a mutable global", f_gen3, push_amp, reset_amps)

# D. a frozen dataclass (immutable fields) global rebound wholesale
import dataclasses  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Knob:
    amp: float


KNOB = Knob(0.1)


def set_knob():
    global KNOB
    KNOB = Knob(0.3)


def reset_knob():
    global KNOB
    KNOB = Knob(0.1)


@pulse.kernel
def f_knob(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    drive(line, square(FLIP, KNOB.amp))
    wait(line, window - FLIP - lead)


case("frozen dataclass global (refused as not fixed?)", f_knob, set_knob, reset_knob)


@pulse.kernel
def f_tone(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    shift_phase(line.tone, 0.25)
    drive(line, square(FLIP, 0.1))
    shift_phase(line.tone, -0.25)
    wait(line, window - FLIP - lead)


# F. the fill rides an entry value of its tone that the main program set from a
# float parameter (bind/rebind)
@pulse.kernel
def param_prog(a, b, c, theta: float):
    da, db = get_drive_line(a), get_drive_line(b)
    drive(da, square(FLIP, 0.2))
    sync(da, db)
    shift_phase(da.tone, theta)
    drive(db, square(1000, theta))
    sync(da, db)
    drive(da, square(FLIP, 0.2))
    sync(da, db)
    shift_phase(da.tone, theta)
    drive(db, square(1000, 0.1))
    sync(da, db)
    drive(da, square(FLIP, 0.2))


# -- Nested code


AMPS = [0.1]


def push_amp():
    AMPS.append(0.3)


def reset_amps():
    AMPS[:] = [0.1]


@pulse.kernel
def f_inner(qudit, window: int):
    line = get_drive_line(qudit)
    vals = tuple(AMPS[-1] for _ in range(1))
    lead = (window - FLIP) // 2
    wait(line, lead)
    drive(line, square(FLIP, vals[0]))
    wait(line, window - FLIP - lead)


case("genexpr body reads a mutable global (list changed in place)", f_inner, push_amp, reset_amps)

LEVEL = 0.1


def set_level():
    global LEVEL
    LEVEL = 0.3


def reset_level():
    global LEVEL
    LEVEL = 0.1


@pulse.kernel
def f_inner2(qudit, window: int):
    line = get_drive_line(qudit)
    lead = (window - FLIP) // 2
    wait(line, lead)
    for a in (LEVEL for _ in range(1)):
        drive(line, square(FLIP, a))
    wait(line, window - FLIP - lead)


case("genexpr body reads a rebound global float", f_inner2, set_level, reset_level)


def bind_case(fill, align):

    rule = pulse.IdleReplacement(
        fill, threshold=8 * FLIP, qudits=[Q[0]], align=align, leading=True, trailing=True
    )

    def make():
        compiled = pulse.compile(param_prog, quantum_system=SYSTEM)
        idled = compiled.replace_idle(rule)
        generic = idled.lower(Q[0], Q[1], Q[2], 0.25)
        bound = generic.rebind({"theta": 0.5})
        return bound

    return make


@pytest.mark.parametrize("name", sorted(CASES))
def test_an_adversarial_fill_gives_the_program_tracing_it_gives(name):
    fill, hook, reset, kernel, schedule, rule_kw = CASES[name]
    rule = pulse.IdleReplacement(fill, threshold=8 * FLIP, qudits=[Q[0]], **rule_kw)
    k = kernel or two_windows(hook, reset)
    recorded, traced, _ = with_and_without(lambda: program_of(k, rule, schedule), reset)
    assert recorded == traced


@pytest.mark.parametrize("align", ["center", "start"])
def test_a_bound_and_rebound_program_gives_the_program_tracing_it_gives(align):
    recorded, traced, _ = with_and_without(bind_case(f_tone, align))
    assert recorded == traced
