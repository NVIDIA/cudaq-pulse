# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tracer's errors that take more than a line to word, and the note
of kernel source lines an error carries, loaded only when one is raised.
"""

from __future__ import annotations

import builtins
import inspect
import linecache
import sys
import types
from typing import Any

from .._errors import Problem, PulseError, _closest, _hide
from . import _bytecode_normalize as bc
from ._bytecode_normalize import CALL, CALL_KW, POP_TOP
from ._emitter import (
    _LINE_TYPES,
    _OPERAND_TYPES,
    _PULSE_FUNCTIONS,
    _QUDIT,
    _RECOVERABLE_CODES,
    _TONE,
    _TYPE_WORDS,
    _UNRESOLVED,
    _WAVEFORM,
    _WAVEFORMS,
    PulseIREmitter,
    _Choice,
    _find_choice,
    _Loop,
    _note_source,
    _NotMeasurement,
    _parameter_names,
    _UndefinedLocalError,
    tracing_frames,
)
from ._unrolled_loops import unrolled_loops, widest
from .ir_builder import (
    KERNEL_OPS,
    CompilationError,
    IRValue,
    SymbolicValueError,
    UndecidableComparison,
    is_symbolic,
    parameter_names,
)
from .packed_ir_builder import MAX_CUSTOM_SAMPLES, PackedIRBuilder

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# The builder's emit and the conversion of an op's times it calls: a wait's
# error raised between them came before the wait was recorded.
_EMIT = PackedIRBuilder.emit.__code__
_TIMES = PackedIRBuilder._times.__code__
# The tracer's main function, the kernel's trace that runs it first, and
# the calls of an op's handler a mistake's error comes out of.
_LOOP = PulseIREmitter._loop.__code__
_TRACE = PulseIREmitter.trace.__code__
_OP_CALLS = ("_push_pulse_results", "_dispatch_call")

_RECOVERABLE_WAVEFORMS = frozenset(
    {"square", "gaussian", "drag", "cosine", "tanh_ramp", "gaussian_square"}
)

_RECOVERABLE_OPERATIONS = frozenset(
    {("invalid_duration", "wait"), ("wrong_argument", "drive")}
    | {(code, name) for code in _RECOVERABLE_CODES for name in _RECOVERABLE_WAVEFORMS}
)

# Names of operations in other pulse-programming tools, and the kernel
# operation each one is written as here. ``unknown`` is only reached when
# nothing in the kernel's scope defines the name.
_OTHER_TOOLS_OPS = {
    "play": "the kernel operation is drive(line, waveform)",
    "delay": "the kernel operation is wait(line, duration)",
    "barrier": "the kernel operation is sync(line, ...)",
    "measure": "the kernel operation is readout(line, waveform)",
}


def resume(emitter: PulseIREmitter, error: CompilationError) -> Any:
    """Trace on from where *error* stopped the ``_loop`` whose handler
    called ``PulseIREmitter._traced``, past the kernel mistakes tracing can
    go on past, and return what that ``_loop`` returns. Each error is
    looked at in the handler of the ``_loop`` call it came out of."""
    site = _site_after(emitter, error)
    while True:
        try:
            return emitter._loop(*site)
        except CompilationError as e:
            site = _site_after(emitter, e)


def _site_after(emitter: PulseIREmitter, error: CompilationError) -> tuple[Any, ...]:
    """Where ``resume`` goes on after *error* stopped a ``_loop``: its
    prog, the pc of the statement after the call that raised it, and its
    lo, hi and header, when it is a kernel mistake tracing can go on past,
    recorded to be raised with the others where the trace ends. Any other
    error is raised: at the top of the kernel's trace, once mistakes are
    recorded, together with them, as the last."""
    lines: Any = emitter._lines
    recorded = getattr(lines, "errors", None)
    if error._code not in _RECOVERABLE_CODES and not recorded:
        raise error
    tb = error.__traceback__
    while tb is not None and tb.tb_frame.f_code is not _LOOP:
        tb = tb.tb_next
    assert tb is not None
    stopped = tb.tb_frame.f_locals
    prog, lo, hi, header = stopped["prog"], stopped["lo"], stopped["hi"], stopped["header"]
    pc = _go_on_from(emitter, error, prog)
    if pc is not None:
        if recorded is None:
            recorded = lines.errors = []
        recorded.append(error)
        return (prog, pc, lo, hi, header)
    caller = sys._getframe(2).f_back
    if recorded and caller is not None and caller.f_code is _TRACE:
        recorded.append(unassigned(error) if isinstance(error, _UndefinedLocalError) else error)
        raise_recorded(emitter, prog)
    raise error


def _go_on_from(
    emitter: PulseIREmitter, error: CompilationError, prog: bc.DecodedCode
) -> int | None:
    """The instruction to go on from when *error* came out of an op's call
    (``CALL`` or ``CALL_KW``) in ``_loop`` tracing *prog*, and is a kernel
    mistake tracing can go on past; else None. The call is read from the
    stopped ``_loop``'s frame, kept by the error's traceback."""
    tb = error.__traceback__
    while tb is not None and tb.tb_frame.f_code is not _LOOP:
        tb = tb.tb_next
    if tb is None or tb.tb_next is None or tb.tb_next.tb_frame.f_code.co_name not in _OP_CALLS:
        return None
    stopped = tb.tb_frame.f_locals
    pc = stopped["pc"]
    if stopped["prog"] is not prog:
        return None
    op = prog.instrs[pc - 1][0]
    if op == CALL:
        fname = _recovery_op_name(stopped["fn"])
    elif op == CALL_KW:
        fname = stopped["play"]
        if fname is None:
            called = tb.tb_next.tb_frame.f_locals
            fname = _recovery_op_name(called.get("callable_val"))
    else:
        return None
    if fname is None:
        return None
    return _try_recover(emitter, fname, error, prog, pc)


def raise_recorded(emitter: PulseIREmitter, prog: bc.DecodedCode) -> None:
    """Raise the kernel mistakes the trace of *prog* went on past together,
    each once; one alone is raised as it was."""
    lines: Any = emitter._lines
    recorded = lines.errors
    del lines.errors

    if len(recorded) == 1:
        raise recorded[0]

    seen = set()
    unique_errors = []
    for error in recorded:
        source = getattr(error, "pulse_source", None)
        if source is not None:
            prog, index = source
            callers = tuple((id(p), i) for p, i in getattr(error, "pulse_callers", ()))

            key = (id(prog), index, error.code, callers)
            if key in seen:
                continue

            seen.add(key)
        unique_errors.append(error)

    if len(unique_errors) == 1:
        raise unique_errors[0]
    problems = []
    for error in unique_errors:
        add_source_note(error)
        problem = error.location
        if problem is None:
            problem = Problem(error.args[0])
        problems.append(problem)
    first_error = unique_errors[0]
    aggregated_error = CompilationError(
        first_error.args[0], code=first_error.code, problems=problems
    )
    aggregated_error._trace_kernel_name = prog.code.co_name
    raise aggregated_error


def _recovery_op_name(fn: Any) -> str | None:
    if fn.__class__ is tuple and len(fn) == 2 and fn[0] is _UNRESOLVED and isinstance(fn[1], str):
        return fn[1]
    elif fn.__class__ is types.FunctionType:
        return _PULSE_FUNCTIONS.get(fn)
    else:
        return None


def _can_skip_pending_drive(
    emitter: PulseIREmitter,
    instrs: tuple[bc.Instr, ...],
    pc: int,
) -> bool:
    if pc + 1 >= len(instrs):
        return False

    if instrs[pc][0] != CALL or instrs[pc][1] != 2 or instrs[pc + 1][0] != POP_TOP:
        return False

    if len(emitter.stack) < 2:
        return False
    pending_fn = emitter.stack[-2]

    return _recovery_op_name(pending_fn) == "drive"


def _try_recover(
    emitter: PulseIREmitter,
    fname: str,
    error: CompilationError,
    prog: bc.DecodedCode,
    pc: int,
) -> int | None:
    instrs = prog.instrs
    if not _is_recovery_candidate(fname, error):
        return None
    skip_drive = fname in _RECOVERABLE_WAVEFORMS and _can_skip_pending_drive(emitter, instrs, pc)

    if not skip_drive and not (pc < len(instrs) and instrs[pc][0] == POP_TOP):
        return None

    # The stopped _loop named its instruction (pulse_source); the ones
    # still running name the calls that led to it.
    for frame_prog, frame_index in tracing_frames():
        _note_source(error, frame_prog, frame_index)

    if skip_drive:
        emitter.stack.pop()
        emitter.stack.pop()
        return pc + 2
    return pc + 1


def _is_recovery_candidate(
    fname: str,
    error: CompilationError,
) -> bool:
    """Identify argument errors that may allow tracing to continue."""
    if (error.code, fname) not in _RECOVERABLE_OPERATIONS:
        return False
    if fname == "wait":
        return _roll_back_wait(error)
    if fname == "drive":
        return error._invalid_drive_waveform
    return True


def _roll_back_wait(error: CompilationError) -> bool:
    """Whether a wait's *error* was raised converting its duration's times
    (PackedIRBuilder.emit calling _times), before the builder recorded the
    wait. If so, the builder gives back the value id and the op count it
    took for the wait, once, so that tracing can go on past it."""
    if error._pulse_rolled_back:
        return True
    tb = error.__traceback__
    while tb is not None and tb.tb_next is not None:
        frame = tb.tb_frame
        if frame.f_code is _EMIT and tb.tb_next.tb_frame.f_code is _TIMES:
            if frame.f_locals["kind"] != "pulse.wait":
                return False
            builder = frame.f_locals["self"]
            builder._next_id = frame.f_locals["vid"]
            builder._op_count -= 1
            error._pulse_rolled_back = True
            return True
        tb = tb.tb_next
    return False


def describe(value: Any) -> str:
    """How an operand error names what the kernel passed
    (``_emitter._describe``)."""
    if value.__class__ is IRValue:
        word = _TYPE_WORDS.get(value.vtype, value.vtype)
        return f"an {word}" if word[0] in "aeiou" else f"a {word}"
    if isinstance(value, (list, tuple)):
        return f"a {type(value).__name__} of {len(value)}"
    if value.__class__ is _Choice:
        return str(value.origin)
    if value.__class__ is _NotMeasurement:
        return f"`not` of {describe(value.value)}"
    if value.__class__ is UndecidableComparison:
        from ._conditions import quoted

        return f"the comparison {quoted(value)}"
    return f"{type(value).__name__} {value!r}"


def unknown(
    message: str, code: str, name: str, candidates: Any, call: bool = False
) -> CompilationError:
    """The error *message* for *name*, with ``did you mean`` the closest of
    *candidates* when one is close. A bare ``round_duration`` call is not one
    of those names: the fix says to write ``pulse.round_duration(...)``."""
    if name == "expectation" and call:
        # The statement is a name of cudaq_pulse.ops a kernel imports.
        return CompilationError(
            f"{message}: expectation() is imported, as in from cudaq_pulse.ops import expectation",
            code=code,
        )
    if call and name in _OTHER_TOOLS_OPS:
        return CompilationError(message, code=code, fix=_OTHER_TOOLS_OPS[name])
    if call and name == "round_duration":
        return CompilationError(
            message,
            code=code,
            fix="write pulse.round_duration(...); it is not a bare name in a kernel",
        )
    names = [c for c in dict.fromkeys(candidates) if isinstance(c, str) and not c.startswith("__")]
    close = _closest(name, names)
    if close is None:
        return CompilationError(message, code=code)
    fix = f"did you mean {close}()?" if call else f"did you mean {close!r}?"
    return CompilationError(message, code=code, fix=fix, did_you_mean=close, misspelled=name)


def attribute_error(obj: Any, attr: str) -> CompilationError:
    """The error for ``obj.attr`` when *obj* has no attribute *attr*."""
    code = "unknown_attribute"
    if isinstance(obj, types.ModuleType):
        module = obj.__name__
        if module.split(".")[0] == "cudaq_pulse" and attr in KERNEL_OPS:
            return CompilationError(
                f"module {module!r} has no attribute {attr!r}: the kernel language is in "
                "cudaq_pulse.ops",
                code=code,
                fix=f"write {attr}(...) or cudaq_pulse.ops.{attr}(...)",
            )
        return unknown(
            f"cannot resolve attribute {attr!r} on module {module!r}", code, attr, dir(obj)
        )
    if type(obj).__qualname__ == "_Choice":
        from ._chosen_numbers import no_attribute

        return no_attribute(obj, attr)
    try:
        names = dir(obj)
    except Exception:  # a broken __dir__ only loses the suggestion
        names = []
    return unknown(f"cannot resolve attribute {attr!r} on {type(obj).__name__}", code, attr, names)


def _qudit_name(local_vars: dict[str, Any], qudit: IRValue) -> str | None:
    """The name *local_vars* give *qudit*: ``"qs[1]"`` for an element of a
    list of qudits, else the first name bound to it."""
    for name, value in local_vars.items():
        if isinstance(value, list):
            for i, item in enumerate(value):
                if item is qudit:
                    return f"{name}[{i}]"
    for name, value in local_vars.items():
        if value is qudit and not name.startswith("."):
            return name
    return None


def value_attribute_error(
    local_vars: dict[str, Any], value: IRValue, name: str
) -> CompilationError:
    """The error for ``value.name``, an attribute an IR value does not have."""
    if value.vtype == "qref":
        return qudit_attribute_error(local_vars, value, name)
    word = _TYPE_WORDS.get(value.vtype, value.vtype)
    article = "an" if word[0] in "aeiou" else "a"
    hint = "its attributes are" if value.vtype in _LINE_TYPES else "only a line has attributes,"
    close = None
    if value.vtype in _LINE_TYPES:
        close = _closest(name, ("tone", "tones", "get_calibration"))
    return CompilationError(
        f"{article} {word} has no attribute {name!r}",
        code="unknown_attribute",
        fix=f"{hint} tone, tones and get_calibration",
        did_you_mean=close,
        misspelled=None if close is None else name,
    )


def qudit_attribute_error(
    local_vars: dict[str, Any], qudit: IRValue, attr: str
) -> CompilationError:
    """The error for reading attribute *attr* of *qudit* while tracing."""
    name = _qudit_name(local_vars, qudit)
    if name is None or "[" not in name:
        where = "a qudit" if name is None else f"qudit {name!r}"
        handle = "q" if name is None else name
        example = f"value: float, called with TABLE[{handle}.{attr}]"
    else:
        where = f"qudit {name!r}"
        register = name.split("[")[0]
        example = f"values: list[float], called with [TABLE[q.{attr}] for q in {register}]"
    return CompilationError(
        f"cannot read .{attr} of {where} while the kernel is traced: in a kernel a qudit "
        "is a value of the program, not a handle. Look the value up on the host and pass "
        f"it in as a parameter, e.g. {example}",
        code="unknown_attribute",
    )


def operand_error(fname: str, call_args: list[Any]) -> CompilationError:
    """The error for the first operand of *fname* that is not of its type."""
    index, want = 0, _OPERAND_TYPES[fname][0]
    for index, (v, want) in enumerate(zip(call_args, _OPERAND_TYPES[fname], strict=False)):  # noqa: B007
        if v.__class__ is not IRValue or v.vtype not in want:
            break
    value = call_args[index]
    from ._undefined import Undefined

    if value.__class__ is Undefined:
        # A name nothing defines, given as the operand: Python's NameError.
        return value.error()
    # Once a kernel of the process has fetched a coupling line or a move
    # line, a wait takes one too; its message stays the one of the lines
    # every kernel has.
    if "coupling_line" in want or "move_line" in want:
        want = _LINE_TYPES
    wanted = " or ".join(_TYPE_WORDS[t] for t in want)
    message = f"{fname}(): argument {index + 1} must be a {wanted}, got {describe(value)}"
    vtype = value.vtype if value.__class__ is IRValue else None
    line_op = fname in ("drive", "readout", "probe")
    fix = ""
    if line_op and index == 0 and vtype == "tone":
        fix = (
            f"the line comes first and the tone by keyword: {fname}(line, waveform) "
            f"or {fname}(line, waveform, tone=tone)"
        )
    elif line_op and index == 0 and vtype == "waveform":
        fix = f"the line comes first: {fname}(line, waveform)"
    elif line_op and index == 2 and vtype in _LINE_TYPES:
        fix = f"pass a tone, such as line.tone, not a line: {fname}(line, waveform, tone=tone)"
    elif line_op and vtype in _LINE_TYPES:
        fix = "drive() takes a drive line and readout() a readout line"
    elif vtype == "qref" and want in (
        ("drive_line",),
        ("readout_line",),
        _LINE_TYPES,
    ):
        getter = "get_readout_line" if want == ("readout_line",) else "get_drive_line"
        fix = f"pass a line of the qudit, such as {getter}(q)"
    elif want is _TONE and vtype in _LINE_TYPES:
        fix = f"pass the line's tone: {fname}(line.tone, ...)"
    elif fname == "wf_scale":
        fix = "call it as wf_scale(waveform, scalar)"
    elif want is _WAVEFORM and vtype is None:
        fix = "pass a waveform such as square(duration, amplitude)"
    elif want is _QUDIT and vtype is None:
        from .._device import Qudit

        if isinstance(value, Qudit):
            message = (
                f"{fname}(): argument {index + 1} is a qudit handle that reached the kernel "
                "inside a list"
            )
            fix = (
                "pass qudits as separate arguments, *qudits, or a Register "
                "(qs.qudits[0:4]), not a list or tuple"
            )
        else:
            fix = "pass one of the kernel's qudit arguments"

    error = CompilationError(message, code="wrong_argument", fix=fix)
    if fname == "drive" and index == 1:
        error._invalid_drive_waveform = True
    return error


# The waveform constructors whose arity errors name their parameters.
_WAVEFORM_CONSTRUCTORS = _WAVEFORMS - {"custom"}


def arity_error(
    fname: str, value_count: int, params: tuple[str, ...], call_args: list[Any], em: Any
) -> tuple[Any, ...]:
    """Raise the error for op *fname*, which takes *value_count* values and
    the attributes *params*, given *call_args*; or, for a waveform asked for
    by its area (``_area.keyword_only``), emit it and return its results."""
    count = len(call_args)
    if count and call_args[0].__class__ is _area_call():
        return (call_args[0].emit(em),)
    if fname in _WAVEFORM_CONSTRUCTORS:
        raise waveform_arity_error(fname, params, count)
    raise CompilationError(
        f"{fname}: expected {value_count + len(params)} args, got {count}",
        code="wrong_argument",
    )


def bind_error(
    hit: tuple[Any, inspect.Signature],
    args: list[Any],
    kwargs: dict[str, Any],
    error: TypeError,
) -> CompilationError:
    """Name the first unknown keyword even when Python reports a missing argument
    first. *hit* is the callee and its signature."""
    fn, signature = hit
    name = getattr(fn, "__name__", fn)
    if kwargs:
        unknown = unexpected_keyword(name, signature, len(args), kwargs)
        if unknown is not None:
            return unknown
    return CompilationError(f"{name}: {error}", code="wrong_argument")


def symbolic_call_error(
    fname: str, call_args: list[Any], kwargs: dict[str, Any] | None
) -> SymbolicValueError:
    """The error for a Python call given values of kernel parameters."""
    names = [n for a in [*call_args, *(kwargs or {}).values()] for n in _parameter_names(a)]
    return _symbolic_values(fname, names)


def _held_parameters(fn: Any, args: list[Any], kwargs: dict[str, Any] | None) -> list[str]:
    """The kernel parameters in the containers and arrays the call
    ``fn(*args, **kwargs)`` reads, as in ``np.mean([a, b])`` or
    ``np.array([a, b]).mean()``."""
    names: list[str] = []
    seen: set[int] = set()
    held: list[Any] = [getattr(fn, "__self__", None), *args, *(kwargs or {}).values()][::-1]
    while held:
        value = held.pop()
        if isinstance(value, dict):
            items = [*value.values()]
        elif isinstance(value, (list, tuple, set, frozenset)):
            items = [*value]
        elif type(value).__name__ == "ndarray" and value.dtype == object:
            items = value.ravel().tolist()
        else:
            names += parameter_names(value)
            continue
        if id(value) not in seen:
            seen.add(id(value))
            held += items[::-1]
    return names


def _symbolic_values(fname: str, names: list[str]) -> SymbolicValueError:
    return SymbolicValueError(
        f"Cannot call {fname}() with symbolic parameter "
        "expressions. Only int(), float(), arithmetic, and pulse "
        "numeric arguments are supported.",
        tuple(dict.fromkeys(names)),
        f"{fname}()",
    )


def pulse_op_in_host_call(fname: str, op: str | None) -> CompilationError:
    """The error for a Python call that ran a pulse op as plain Python."""
    return CompilationError(
        f"{fname}() calls the pulse op {op}() but ran as plain Python: "
        "only functions, methods and kernels are inlined into a kernel; "
        f"call {op}() from a module-level function instead",
        code="unsupported_construct",
    )


def kernel_arity_error(fn: Any, expected: int, got: int) -> CompilationError:
    # A kernel traced with a count of arguments its parameters do not take.
    return CompilationError(
        f"{fn.__name__}: expected {expected} args, got {got}", code="wrong_argument"
    )


def waveform_arity_error(fname: str, params: tuple[str, ...], count: int) -> CompilationError:
    """The error for waveform *fname* given *count* positional arguments: its
    call form, and the parameters missing or how many are extra."""
    message = f"{fname}({', '.join(params)}) takes {len(params)} arguments, got {count}"
    missing = params[count:]
    if missing:
        names = " and ".join((", ".join(missing[:-1]), missing[-1])) if missing[1:] else missing[0]
        message += f": {names} {'are' if missing[1:] else 'is'} missing"
    return CompilationError(message, code="wrong_argument")


def unexpected_keyword(
    fname: str, signature: inspect.Signature, positional: int, kwargs: dict[str, Any]
) -> CompilationError | None:
    """Suggest only parameters the call has not already supplied."""
    params = []
    available = []
    for i, p in enumerate(signature.parameters.values()):
        if p.kind is p.VAR_KEYWORD:
            return None
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
            params.append(p.name)
            if (i >= positional or p.kind is p.KEYWORD_ONLY) and p.name not in kwargs:
                available.append(p)
    for key in kwargs:
        if key not in params:
            message = f"{fname}() got an unexpected keyword argument {key!r}"
            # The only parameter left can be clear even when the spelling
            # differs, as in shift_phase(tone, angle=...) for phase.
            close = _closest(key, [p.name for p in available])
            if (
                close is None
                and len(available) == 1
                and available[0].default is inspect.Parameter.empty
            ):
                close = available[0].name
            if close is None:
                fix = f"its parameters are {', '.join(params)}" if params else ""
                return CompilationError(message, code="wrong_argument", fix=fix)
            return CompilationError(
                message,
                code="wrong_argument",
                fix=f"did you mean {close!r}?",
                did_you_mean=close,
                misspelled=key,
            )

    return None


def line_op_arity_error(fname: str, count: int) -> CompilationError:
    """The error for *fname* (drive or readout) given *count* positional arguments."""
    message = (
        f"{fname}() takes a line and a waveform, and a tone only by keyword: "
        f"{fname}(line, waveform) runs on the line's own tone, line.tone, and "
        f"{fname}(line, waveform, tone=tone) on another; got {count} positional "
        f"argument{'' if count == 1 else 's'}"
    )
    return CompilationError(message, code="wrong_argument")


# *value*, what a ``custom()`` envelope returned at *t* without
# ``__float__``, as complex() reads it; a string, which complex() would
# parse, is an error.
def envelope_number(value: Any, t: float) -> complex:
    if not isinstance(value, (str, bytes, bytearray)):
        try:
            return complex(value)
        except (TypeError, ValueError):
            pass
    raise CompilationError(
        f"custom(): the envelope returned {describe(value)} at t={t}, not a number",
        code="invalid_waveform",
    )


def envelope_refused(envelope: Any) -> CompilationError:
    """The error for custom()'s argument 2, a name or what is not callable."""
    if isinstance(envelope, str):
        return CompilationError(
            f"custom(): got the name {envelope!r}; pass a callable f(t) that returns "
            "the envelope at t clock cycles, or the samples to custom_samples()",
            code="wrong_argument",
        )
    return CompilationError(
        f"custom(): argument 2 must be a callable f(t), got {describe(envelope)}",
        code="wrong_argument",
    )


def too_many_samples(count: int) -> CompilationError:
    """The error for custom() of *count* cycles, one sample each."""
    return CompilationError(
        f"custom(): a duration of {count} clock cycles is over the limit of "
        f"{MAX_CUSTOM_SAMPLES}, one sample per cycle; split the envelope into "
        "consecutive drives of at most that length",
        code="limit_exceeded",
    )


def loop_too_long(rng: range) -> CompilationError:
    """A for loop over a range longer than a loop can run."""
    return CompilationError(
        f"for loop over {rng!r} runs more than 2**63 - 1 times, the most a loop can run",
        code="limit_exceeded",
    )


def range_arity(count: int) -> CompilationError:
    """range() called with *count* arguments, not 1 to 3."""
    return CompilationError(
        f"range() takes 1 to 3 arguments, got {count}",
        code="wrong_argument",
    )


def starred_pulse_value(value: IRValue) -> CompilationError:
    """A pulse value unpacked with *."""
    return CompilationError(
        f"cannot unpack a pulse {value.vtype} value with *; pass it as an argument",
        code="wrong_argument",
    )


def undecided(value: Any) -> CompilationError:
    """bool() of a value known only when the program runs."""
    return CompilationError(
        f"cannot decide {value!r} at trace time: it is known only when the program runs",
        code="runtime_value",
        fix="use it directly as an if condition",
    )


def no_signature(fn: Any) -> CompilationError:
    """Keyword arguments for a callable with no signature to bind them to."""
    return CompilationError(f"cannot bind keyword arguments for {fn!r}", code="wrong_argument")


def used_outside(origin: Any) -> CompilationError:
    """A value an if chose, used outside the loop or branch the if is in."""
    return CompilationError(
        f"{origin} is used outside the loop or branch that if is in; use it there",
        code="runtime_value",
    )


def unassigned_closure(name: str) -> CompilationError:
    """A closure variable read before it is assigned."""
    return CompilationError(
        f"closure variable {name!r} is referenced before assignment",
        code="unassigned_name",
    )


def branch_type(vtype: str) -> CompilationError:
    """An if on a pulse value that is not a measurement or a bit."""
    from ._emitter import _BRANCH_TYPE_MESSAGE

    return CompilationError(_BRANCH_TYPE_MESSAGE.format(vtype), code="runtime_value")


def envelope_raised(envelope: Any, t: float, error: Exception) -> None:
    """Raise the error for custom()'s *envelope*, which raised *error* at
    *t*, from it; return for an error cudaq-pulse raised itself, which the
    caller raises again."""
    if isinstance(error, PulseError):
        return
    name = getattr(envelope, "__name__", None) or type(envelope).__name__
    raise CompilationError(
        f"custom(): the envelope {name} raised {type(error).__name__} at t={t}: {error}",
        code="invalid_waveform",
    ) from error


def envelope_value(number: complex, t: float) -> CompilationError:
    """The error of a custom() envelope that returned *number*, complex or
    not finite, at time *t*."""
    if number.imag != 0.0:
        return CompilationError(
            f"custom(): the envelope returned {number} at t={t}; complex envelopes "
            "are not supported yet, so return real values",
            code="invalid_waveform",
        )
    return CompilationError(
        f"custom(): the envelope returned {number.real} at t={t}",
        code="invalid_waveform",
    )


def unequal_durations(fname: str, left: int, right: int) -> CompilationError:
    """Waveform arithmetic on operands of different durations."""
    return CompilationError(
        f"{fname}() operands have durations {left} and {right}; "
        "waveform arithmetic needs equal durations",
        code="invalid_waveform",
    )


def nested_too_deep(fn: Any) -> CompilationError:
    """Kernel calls nested past MAX_INLINE_DEPTH."""
    from ._emitter import MAX_INLINE_DEPTH

    return CompilationError(
        f"{fn.__name__}: kernel calls nest more than {MAX_INLINE_DEPTH} deep; "
        "a recursive kernel must stop at a condition known at compile time",
        code="limit_exceeded",
    )


def not_mapping(other: Any) -> CompilationError:
    """A ** argument that is not a mapping."""
    return CompilationError(
        f"argument after ** must be a mapping, not {type(other).__name__}",
        code="wrong_argument",
    )


def not_concrete(origin: Any, operation: str) -> CompilationError:
    """A value known only when the program runs, used for *operation* while
    the kernel traces."""
    return CompilationError(
        f"{origin} is known only when the program runs, so it cannot be "
        f"used for {operation} while the kernel traces; use it in a pulse op or "
        "as an if condition, or do this inside each arm of the if",
        code="runtime_value",
    )


def too_many_values(origin: Any) -> CompilationError:
    """A value chosen by measurement outcomes with too many possible values."""
    from ._emitter import _MAX_CHOICE_VALUES

    return CompilationError(
        f"{origin} would have more than {_MAX_CHOICE_VALUES} values, one for "
        "each combination of measurement outcomes it depends on; use it inside "
        "the arms of the ifs instead",
        code="limit_exceeded",
    )


def host_call(function: Any) -> CompilationError:
    """A classical function called in a kernel, not submitted."""
    from ._classical import overrides_submit

    name = function.name
    send = (
        f"ClassicalFunction.submit({name}, ...)"
        if overrides_submit(type(function)) or "submit" in vars(function)
        else f"{name}.submit(...)"
    )
    return CompilationError(
        f"in a kernel, call {send} and take the answer "
        f"with .result(); calling {name}(...) runs it on the host",
        code="unsupported_construct",
    )


def compiled_kernel_call(compiled: Any) -> CompilationError:
    """The error for calling *compiled*, what ``cudaq_pulse.compile`` returns,
    in a kernel."""
    name = compiled.kernel.__name__
    return CompilationError(
        f"a compiled kernel, cudaq_pulse.compile({name}), runs from Python and is not "
        f"called in a kernel; call the kernel itself, {name}(...)",
        code="unsupported_construct",
    )


def not_callable(value: Any) -> CompilationError:
    """The error for calling *value*, which Python does not call either."""
    if value.__class__ is IRValue or value.__class__ is _NotMeasurement:
        called = describe(value)
    else:
        called = f"an object of type {type(value).__name__!r}"
    return CompilationError(
        f"cannot call {called} in a kernel; "
        "a kernel calls pulse ops, other kernels, Python functions and methods, "
        "and classical functions' .submit()",
        code="unsupported_construct",
    )


def no_broadcast_line(count: int) -> CompilationError:
    """The error for ``get_drive_line`` given *count* qudits when the control
    system has no broadcast drive line."""
    return CompilationError(
        f"get_drive_line() got {count} qudits: several qudits name a broadcast drive "
        "line, which reaches all of them with one tone, and the control system this "
        "kernel is compiled for has none",
        code="control_system",
        fix="declare the line, as DriveLine([0, 1, 2], broadcast=True) in the "
        "controller's drive_lines, or get each qudit's own line with get_drive_line(q)",
    )


# The operators an operand error does not name: comparisons, bit
# operators and the in-place forms.
_OPERATORS = {
    "lt": "<",
    "le": "<=",
    "eq": "==",
    "ne": "!=",
    "gt": ">",
    "ge": ">=",
    "and_": "&",
    "or_": "|",
    "xor": "^",
    "iadd": "+=",
    "isub": "-=",
    "imul": "*=",
    "itruediv": "/=",
    "ifloordiv": "//=",
    "imod": "%=",
    "ipow": "**=",
    "ilshift": "<<=",
    "irshift": ">>=",
    "imatmul": "@=",
    "iand": "&=",
    "ior": "|=",
    "ixor": "^=",
}


def refused_operation(
    error: Exception, fn: Any, operands: tuple[Any, Any] | None
) -> CompilationError | None:
    """The error for the operator *fn* that the trace evaluated on values
    it knows and Python refused with *error*, an ArithmeticError or a
    ValueError (a division by zero, a result no float holds); None for
    any other error, and for one cudaq-pulse raised itself. *operands*
    are those of a binary operator or a comparison; a unary operator's
    is read from the call that raised. An array of floats that NumPy could
    not change in place by a float argument needs the argument's value."""
    from .._errors import PulseError
    from ._conditions import _SYMBOLS

    name = getattr(fn, "__name__", "")
    symbol = _SYMBOLS.get(name) or _OPERATORS.get(name) or name or "an operator"
    if isinstance(error, TypeError) and operands is not None:
        names = tuple(dict.fromkeys(_held_parameters(None, [*operands], None)))
        if names:
            return SymbolicValueError(
                f"failed to evaluate {_operand(operands[0])} {symbol} {_operand(operands[1])}: "
                f"{error}",
                names,
                f"the operator {symbol}",
            )
    if not isinstance(error, (ArithmeticError, ValueError)) or isinstance(error, PulseError):
        return None
    if operands is not None:
        written = f"{_operand(operands[0])} {symbol} {_operand(operands[1])}"
    else:
        # The operand is the first argument of the method Python called.
        trace = error.__traceback__
        frame = None if trace is None or trace.tb_next is None else trace.tb_next.tb_frame
        if frame is not None and frame.f_code.co_argcount:
            written = f"{symbol}{_operand(frame.f_locals.get(frame.f_code.co_varnames[0]))}"
        else:
            written = f"`{symbol}` of a value"
    return CompilationError(f"failed to evaluate {written}: {error}", code="python_error")


_LONGEST_OPERAND = 60


# An operand in refused_operation's message, at most _LONGEST_OPERAND
# characters and a note of what was cut: an int of hundreds of digits, a
# long string. Naming it never raises: a value whose repr does is named
# by its type.
def _operand(value: Any) -> str:
    from ._conditions import _text

    try:
        text = _text(value)
    except Exception:
        return f"<{type(value).__name__}>"
    if len(text) <= _LONGEST_OPERAND:
        return text
    if value.__class__ is int:
        return f"{text[:8]}... ({len(text.lstrip('-'))} digits)"
    return f"{text[:40]}... ({len(text)} characters)"


def not_finite(description: str, value: Any) -> CompilationError:
    """The error for *value*, a number no float holds (an int above about
    1.8e308), where the pulse op argument *description* takes a float."""
    return CompilationError(
        f"{description} must be a number a float holds, got {_operand(value)}",
        code="wrong_argument",
    )


def range_error(args: list[Any]) -> CompilationError:
    choice = _find_choice(args)
    if choice is not None:
        return CompilationError(
            f"a range() bound is {choice.origin}, which is known only when the program runs",
            code="runtime_value",
            fix="loop inside each arm of the if instead",
        )
    names = sorted({n for a in args for n in _parameter_names(a)})
    if names:
        return SymbolicValueError(
            "range() bound depends on kernel parameter "
            + ", ".join(repr(n) for n in names)
            + "; a float parameter stays symbolic, so annotate it as int to "
            "specialize the kernel on its value",
            tuple(names),
            "a range() bound",
        )
    kinds = ", ".join(_kind(a) for a in args)
    return CompilationError(
        f"range() bounds must be integers known at compile time; got ({kinds})",
        code="wrong_argument",
    )


# What a range() bound is, for range_error: a pulse value by what it is.
def _kind(value: Any) -> str:
    from ._conditions import got, pulse_value

    return type(value).__name__ if pulse_value((value,)) is None else got(value)


# Python's functions of one number: given a pulse value alone, the
# TypeError they raise is about that value.
_OF_ONE_NUMBER = (int, float, complex, abs, round, len)


def call_error(
    fn: Any, fname: str, args: list[Any], kwargs: Any, error: Exception
) -> CompilationError:
    """The error for the Python call ``fname(*args)`` that raised *error*
    while the kernel traced. A pulse value among *args* is named by what it
    is. The message is Python's own unless the error is that value's: a
    measurement result passed as an argument, as before, or a pulse value
    passed alone to a function of one number, which says what it is not.
    A call that failed on what stands for a kernel parameter in a list or
    an array it reads needs the parameter's value; any other AttributeError
    is raised as it is."""
    from ._conditions import _BRANCH_ON_IT, measured, measurement_operand_error, pulse_value, quoted

    if any(a.__class__ is IRValue and a.vtype == "measurement" for a in args):
        return measurement_operand_error(f"{fname}()")
    if isinstance(error, (TypeError, AttributeError)) and (
        names := _held_parameters(fn, args, kwargs)
    ):
        return _symbolic_values(fname, names)
    if isinstance(error, AttributeError):
        raise error
    if (
        error.__class__ is TypeError
        and len(args) == 1
        and not kwargs
        and pulse_value(args) is args[0]
        and (any(fn is f for f in _OF_ONE_NUMBER) or getattr(fn, "__module__", None) == "math")
    ):
        if measured(args[0]):
            return CompilationError(
                f"cannot trace {fname}() of {quoted(args[0])}: a measurement result is known "
                "only when the program runs",
                code="python_error",
                fix=_BRANCH_ON_IT,
            )
        return CompilationError(
            f"cannot trace {fname}() of {describe(args[0])}: {describe(args[0])} is not a number",
            code="python_error",
        )
    if error.__class__ is StopIteration and fn is next:
        return CompilationError(
            "next() of an iterator with no item left",
            code="python_error",
            fix="give it a default, as in next(items, None)",
        )
    # Python's message, with an argument it prints named as above.
    said = str(error) or error.__class__.__name__
    for a in args:
        if pulse_value((a,)) is not None:
            said = said.replace(repr(a), quoted(a))
    return CompilationError(
        f"failed to evaluate {fname}({quoted(args)}): {said}", code="python_error"
    )


def check_scope_reader(fn: Any, fname: str, args: list[Any], kwargs: dict[str, Any] | None) -> None:
    """Refuse the builtin *fn* where it would read the names of the function
    calling it: here that is the tracer, not the kernel. Given an object or
    a namespace, it reads that instead."""
    if fn is not getattr(builtins, fname):
        return
    if fname in ("eval", "exec"):
        namespace = args[1] if len(args) > 1 else (kwargs or {}).get("globals")
        if not args or namespace is not None:
            return
        raise CompilationError(
            f"{fname}() without a namespace cannot read the names of a kernel",
            code="unsupported_construct",
            fix=f"pass the names the source reads, as in {fname}(source, {{'x': x}})",
        )
    if args or kwargs:
        return
    raise CompilationError(
        f"{fname}() cannot read the names of a kernel",
        code="unsupported_construct",
        fix="read each global, argument or variable by its name",
    )


def unknown_op(emitter: Any, fname: str, call_args: list[Any]) -> tuple[Any, ...]:
    """What ``_emit_pulse_call`` does for a name the op table has not:
    ``"acquire"`` is traced by kernel/_acquire.py and ``"call"`` by
    kernel/_definition_calls.py; ``"subscript"`` is the read the tracer's
    loop hands over when Python refused it (a dict keyed by qudit handles
    read with one of the kernel's qudits gives the handle and its entry,
    ``_qudit_handles``); any other name is an error."""
    if fname == "subscript":
        from ._qudit_handles import subscripted

        return subscripted(emitter, *call_args)
    if fname == "call":
        # call(name, *qudits, **values): its values come last
        # (``_emitter._bind_positional``).
        from ._definition_calls import traced

        return traced(emitter, call_args)
    if fname == "acquire":
        # Its arguments are not those of an op table row (kernel/_acquire.py).
        from ._acquire import traced_acquire

        return traced_acquire(emitter, call_args)
    raise CompilationError(f"unknown pulse op: {fname}", code="unknown_name")


def named_subscript(error: Exception, obj: Any, index: Any) -> CompilationError | None:
    """The error in place of *error*, the tracer's for ``obj[index]`` read,
    assigned or deleted that Python refused, when *obj* is a pulse value or
    *index* is or holds one: it names the value by what it is. A pulse value
    is not indexed, and a list, tuple or string is not indexed by one; the
    message says so. Any other failure keeps Python's message. None for
    plain values, whose message stands."""
    from ._conditions import _BRANCH_ON_IT, measured, pulse_value, quoted

    cause = error.__cause__
    if error.__class__ is not CompilationError or cause is None:
        return None
    if obj is not None and pulse_value((obj,)) is obj:
        text = quoted(obj)
        if not text.startswith("("):
            text = f"({text})"
        reason = f"{describe(obj)} is not indexed"
        if obj.__class__ is IRValue and obj.vtype == "waveform":
            reason += "; read its samples with pulse.controller.sample_waveform after compiling"
        return CompilationError(
            f"cannot trace {text}[{quoted(index)}]: {reason}", code="python_error"
        )
    found = pulse_value((index,))
    if found is None:
        # A dict finds a key by its value, which may be a float argument's.
        keys = [*obj] if obj.__class__ is dict else []
        names = tuple(dict.fromkeys(_held_parameters(None, [index, keys], None)))
        if not names:
            return None
        return SymbolicValueError(
            f"{error}; it needs the value of {', '.join(map(repr, names))}, which is only "
            "known when the kernel runs",
            names,
            "a subscript",
        )
    written = f"{type(obj).__name__}[{quoted(index)}]"
    if cause.__class__ is TypeError and obj.__class__ in (list, tuple, str):
        if measured(found):
            return CompilationError(
                f"cannot trace {written}: a measurement result is known only when the "
                "program runs, so it is not an index while the kernel traces",
                code="python_error",
                fix=_BRANCH_ON_IT,
            )
        return CompilationError(
            f"cannot trace {written}: {describe(found)} is not an index", code="python_error"
        )
    form = str(error).partition(":")[0]
    assigned = " = ..." if form.startswith("assignment") else ""
    reason = quoted(index) if cause.__class__ is KeyError else str(cause)
    return CompilationError(f"{form}: {written}{assigned}: {reason}", code="python_error")


def trace_limit_error(
    op_count: int,
    limit: int,
    checks: dict[int, tuple[int, int]],
    estimated: tuple[Any, int, int] | None = None,
) -> CompilationError:
    """The error for a trace grown to *op_count* operations, past *limit*
    (compile's ``max_traced_operations``), noted at the ``for`` line of the
    widest loop being unrolled, with about how many operations the trace
    comes to in all once that loop's rounds are traced. With *estimated*,
    (loop, operations a round, that total), of the loop whose first rounds
    were counted (kernel/_watched.py)."""
    past = f"traces more than {limit:,} operations"
    raise_it = "raise compile(max_traced_operations=...)"
    loops = unrolled_loops()
    if not loops:
        return CompilationError(f"the kernel {past}; {raise_it}", code="limit_exceeded")
    if estimated is not None:
        watched, per_round, projected = estimated
        found = [entry for entry in loops if entry[0] is watched]
        loop, trips, started, frames = found[0] if found else widest(loops)
        per: float = per_round
    else:
        loop, trips, started, frames = widest(loops)
        seen = checks.get(id(loop))
        if seen is not None and started > seen[0]:
            per = (op_count - seen[1]) / (started - seen[0])
        else:
            per = op_count / max(started, 1)
        if trips is not None:
            projected = op_count + round(per * max(trips - started, 0))
    each = f"{per:,.0f}" if per >= 10 or abs(per - round(per)) < 0.05 else f"{per:.1f}"
    if type(loop) is _Loop:
        what = f"loop over {loop.rng!r}"
        keep = (
            "keep it rolled (a range() loop stays rolled, held once, only when its body "
            "does not read the loop variable or change Python state)"
        )
    else:
        what = "loop over a Python iterable"
        keep = (
            "a loop over a Python iterable is always unrolled: a range() loop whose body "
            "does not read the loop variable stays rolled"
        )
    if trips is None:
        size = f"{started:,} iterations of about {each} so far"
    else:
        size = f"about {projected:,} in all: {trips:,} iterations of about {each}"
    error = CompilationError(
        f"the {what} {past} ({size}); {keep}, or {raise_it}", code="limit_exceeded"
    )
    error.pulse_source = frames[0]  # type: ignore[attr-defined]
    error.pulse_callers = frames[1:]  # type: ignore[attr-defined]
    add_source_note(error)
    return error


def add_source_note(e: BaseException, heading: str | None = None) -> None:
    """Add a note to *e* with the kernel source lines that raised it, as a
    traceback shows them: the kernel's own line first."""
    source = getattr(e, "pulse_source", None)
    if source is None or getattr(e, "pulse_noted", False):
        return
    frames = [source, *getattr(e, "pulse_callers", ())]
    gate = sys.modules.get("cudaq_pulse._stored_gate")
    if gate is not None and len(frames) > 1:
        # A stored gate's call is the line that calls the gate.
        frames = [f for f in frames if f[0].code is not gate.CALL_CODE] or frames
    lines = [heading or "while tracing the kernel:"]
    for prog, index in reversed(frames):
        filename, lineno, *_ = prog.location(index)
        lines.append(f'  File "{filename}", line {lineno}, in {prog.code.co_name}')
        text = linecache.getline(filename, lineno).strip() if lineno else ""
        if text:
            lines.append(f"    {text}")
    try:
        e.add_note("\n".join(lines))
        e.pulse_noted = True  # type: ignore[attr-defined]
        # The line that raised, innermost, for PulseError.location.
        e._traced_at = (filename, lineno, text, prog.code.co_name)  # type: ignore[attr-defined]
    except AttributeError:
        pass


def _area_call() -> Any:
    # kernel/_area.py's AreaCall, which only a keyword call loads.
    from ._area import AreaCall

    return AreaCall


def not_iterable(value: Any) -> CompilationError:
    """The error for ``for ... in value`` over a value a kernel's for loop
    cannot run over (_emitter._iterate)."""
    if isinstance(value, IRValue):
        message = (
            f"cannot iterate over a pulse {value.vtype} value; for loops "
            "in pulse kernels run over Python values known at compile time"
        )
        if value.vtype in _LINE_TYPES:
            message += "; a line is one value, and its tone is line.tone"
        return CompilationError(message, code="unsupported_construct")
    if is_symbolic(value):
        if value.__class__ is _Choice:
            return CompilationError(f"cannot iterate over {value.origin}", code="runtime_value")
        names = _parameter_names(value)
        return SymbolicValueError(
            f"cannot iterate over kernel parameter {', '.join(map(repr, names))}",
            tuple(names),
            "a for loop over it",
        )
    return CompilationError(
        f"cannot iterate over {type(value).__name__} in a pulse kernel",
        code="wrong_argument",
    )


def unassigned(e: Any) -> CompilationError:
    """The plain error for a name read before it is bound, from the
    tracer's private one (_emitter.PulseIREmitter.trace)."""
    if e.message:
        error = CompilationError(e.message, code="unassigned_name")
    else:
        error = CompilationError(
            f"{e.name!r} is used before it is assigned",
            code="unassigned_name",
            fix="assign it on every path that reaches this line (an if on a value "
            "known while tracing takes only one arm)",
        )
    # The private error's attributes, but the fix just given.
    fix = error.fix
    error.__dict__.update(e.__dict__)
    error.fix = fix
    return error


def sync_error(fname: str, value: Any, where: str = "") -> CompilationError:
    """The error for the lines given to *fname* (``sync``, ``barrier``):
    an argument *where* that is not a line, or no lines, or one line twice
    in the list *value* (_emitter._sync_lines)."""
    if where:
        message = f"{fname}(): {where} must be a line, got {describe(value)}"
        if value.__class__ is IRValue and value.vtype == "tone":
            message += f"; pass the lines, not their tones, as in {fname}(d, r)"
        return CompilationError(message, code="wrong_argument")
    if not value:
        return CompilationError(
            f"{fname}() got no lines; it aligns one or more lines, as in {fname}(d, r)",
            code="wrong_argument",
        )
    places: dict[int, int] = {}
    for place, line in enumerate(value, 1):
        first = places.setdefault(id(line), place)
        if first != place:
            break
    return CompilationError(
        f"{fname}(): lines {first} and {place} are the same line; a line is in "
        "step with itself, so pass it once",
        code="wrong_argument",
    )


def arm_changed_a_container(emitter: Any, header: int, containers: Any) -> CompilationError:
    """The error of an arm of a measurement-conditioned branch that changed
    a container other than by rebinding a list entry to a line or a tone;
    *header* is the loop header of a comprehension the arm is in (-1 for
    none)."""
    from ._conditions import filtered

    if header >= 0 and filtered(emitter, containers):
        return CompilationError(
            "a comprehension or generator expression cannot filter on a condition "
            "known only when the program runs: which items it has would be decided "
            "as the program runs; loop with a for statement and branch with an if "
            "statement in its body instead",
            code="runtime_value",
        )
    return CompilationError(
        "a measurement-conditioned branch may only change list entries that hold lines or tones",
        code="runtime_value",
    )
