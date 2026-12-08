# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``QuantumSystem.replace(mlir_definitions=...)``: a quantum system with
other calibration definitions, built in Python. It is the quantum system
``QuantumSystem.from_dict`` reads from the system file with that
``"calibrations"`` block, and refuses what reading that file refuses, with
the same problems at the same paths."""

from __future__ import annotations

import json
import pickle

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import (
    CompilationError,
    InvalidTypeError,
    InvalidValueError,
    QuantumSystemDefinitionError,
)

from tests.test_calibration_definitions import (
    _ALIASES,
    _CLOCK,
    _FLAG,
    _NOT_SCHEDULED,
    _TIMED,
    _TWO,
    CX,
    DEFINITIONS,
    MZ,
    SHOT,
    VALUES,
    X,
    block,
    events,
    with_block,
)

# x with a drive of 80 cycles in place of 40.
X80 = X.replace("constant 40 : i64", "constant 80 : i64").replace(
    "duration_cycles = 40", "duration_cycles = 80"
)


@pytest.fixture(scope="module")
def plain():
    return pulse.quantum_system("transmon_surface17")


def read(plain, definitions):
    """The quantum system of *plain*'s system file with *definitions* in its block."""
    return pulse.QuantumSystem.from_dict(with_block(plain, block(definitions)))


def outside_the_block(system) -> dict:
    return {k: v for k, v in system.as_dict().items() if k not in ("format", "calibrations")}


def test_definitions_given_are_those_the_file_with_that_block_holds(plain, tmp_path):
    made = plain.replace(mlir_definitions=DEFINITIONS)
    assert made == read(plain, DEFINITIONS)
    assert made.as_dict() == read(plain, DEFINITIONS).as_dict()
    assert dict(made.mlir_definitions) == dict(sorted(DEFINITIONS.items()))
    # Written, and read again from the file.
    path = tmp_path / "qpu.json"
    path.write_text(json.dumps(made.as_dict(), indent=1))
    assert pulse.QuantumSystem.load(path) == made
    assert pickle.loads(pickle.dumps(made)) == made
    # The system it was made from is as it was.
    assert dict(plain.mlir_definitions) == {}


def test_definitions_given_alone_keep_the_rest_of_the_quantum_system(plain):
    made = plain.replace(mlir_definitions={"x": X})
    assert outside_the_block(made) == outside_the_block(plain)
    assert made.as_dict()["format"] == "cudaq-pulse.system/2"
    # Its registered name, calibration and program clock: one fingerprint.
    assert made.as_dict()["name"] == plain.as_dict()["name"]
    assert made.calibration is plain.calibration and made.calibration is not None
    assert (made.name, made.source, made.layout, made.clock_ghz) == (
        plain.name,
        plain.source,
        plain.layout,
        plain.clock_ghz,
    )
    assert made.fingerprint == plain.fingerprint and made != plain
    # Its own qudit handles.
    assert made.qudits[0].quantum_system is made


def test_definitions_are_added_replaced_and_removed_with_a_mapping(plain):
    system = plain.replace(mlir_definitions={"x": X, "mz": MZ})
    added = system.replace(mlir_definitions={**system.mlir_definitions, "cx": CX})
    assert added == read(plain, DEFINITIONS)
    longer = added.replace(mlir_definitions={**added.mlir_definitions, "x": X80})
    assert longer == read(plain, {**DEFINITIONS, "x": X80}) and longer != added
    fewer = longer.replace(
        mlir_definitions={n: t for n, t in longer.mlir_definitions.items() if n != "cx"}
    )
    assert fewer == read(plain, {"x": X80, "mz": MZ})
    # None left: a system without the block, written as before it.
    none = fewer.replace(mlir_definitions={})
    assert none == plain and dict(none.mlir_definitions) == {}
    assert none.as_dict() == plain.as_dict()
    assert none.as_dict()["format"] == "cudaq-pulse.system/1"
    # Each step left the one before as it was.
    assert list(system.mlir_definitions) == ["mz", "x"]
    assert added.mlir_definitions["x"] == X


def test_a_loaded_shot_runs_the_definitions_given(plain):
    def shot(system):
        return events(
            pulse.load(SHOT, entry="shot", qudits=system.qudits[:2], values=VALUES, schedule="asap")
        )

    made = plain.replace(mlir_definitions=DEFINITIONS)
    assert shot(made) == shot(read(plain, DEFINITIONS))
    longer = made.replace(mlir_definitions={**made.mlir_definitions, "x": X80})
    assert shot(longer) == shot(read(plain, {**DEFINITIONS, "x": X80}))
    assert shot(longer) != shot(made)


def test_definitions_given_with_other_changes_count_in_the_variants_clock(plain):
    # _CLOCK is scheduled on a 1 GHz clock: refused on the 2 GHz program
    # clock, taken by the variant on 1 GHz.
    with pytest.raises(QuantumSystemDefinitionError, match="1 problem in mlir_definitions"):
        plain.replace(mlir_definitions={"x": _CLOCK})
    made = plain.replace(clock_ghz=1.0, mlir_definitions={"x": _CLOCK})
    assert made.clock_ghz == 1.0
    assert made == read(plain.replace(clock_ghz=1.0), {"x": _CLOCK})
    # A change and the definitions kept, as before.
    system = plain.replace(mlir_definitions={"x": X})
    renamed = system.replace(name="chip")
    assert renamed.name == "chip" and renamed.mlir_definitions == system.mlir_definitions


@pytest.mark.parametrize(
    "given",
    [
        {"2x": X},
        {"x": 3},
        {"x": "module {"},
        {"x": _TWO},
        {"x": _NOT_SCHEDULED},
        {"x": _FLAG},
        {"x": _CLOCK},
        {"x": X, "y": _TWO, "z": _NOT_SCHEDULED},
    ],
    ids=["name", "type", "parse", "two", "unscheduled", "argument", "clock", "several"],
)
def test_what_reading_the_file_refuses_is_refused_with_its_problems(plain, given):
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        plain.replace(mlir_definitions=given)
    with pytest.raises(QuantumSystemDefinitionError) as reading:
        read(plain, given)

    def seen(error):
        return [(p.path, p.message, p.fix) for p in error.value.problems]

    assert seen(raised) == seen(reading)
    assert str(raised.value).startswith("QuantumSystem.replace(): ")


def test_definitions_that_are_not_a_mapping_are_refused(plain):
    with pytest.raises(InvalidTypeError, match="mlir_definitions must be a mapping"):
        plain.replace(mlir_definitions=[("x", X)])  # type: ignore[arg-type]


def test_a_drifting_system_keeps_its_twins_definitions(plain):
    """A quantum system at a drift age has the definitions of the system it
    drifts from: ``as_dict`` writes them, a call runs them, and drifting it
    again keeps them. Given alone, new definitions are refused at a drift
    age; given to the system it drifts from, they are drifted with it."""
    from cudaq_pulse.quantum_systems.drift import Drift, ParameterDrift

    drift = Drift({0: ParameterDrift()}, seed=1)
    drifting = drift(plain, 3600 * pulse.s)
    assert dict(drifting.mlir_definitions) == {}
    assert drifting.as_dict() == plain.as_dict()
    with pytest.raises(InvalidValueError, match="at a drift age takes no mlir_definitions"):
        drifting.replace(mlir_definitions={"x": X})

    system = plain.replace(mlir_definitions=DEFINITIONS)
    made = drift(system, 3600 * pulse.s)
    assert made.mlir_definitions == system.mlir_definitions
    assert made.as_dict() == system.as_dict()
    assert made == system and made != drifting
    assert drift(made, 7200 * pulse.s).mlir_definitions == system.mlir_definitions
    again = pickle.loads(pickle.dumps(made))
    assert again.mlir_definitions == system.mlir_definitions
    assert again.true_qudits == made.true_qudits
    # A variant of it has no drift age and keeps them.
    assert made.replace(name="chip").mlir_definitions == system.mlir_definitions

    def shot(system):
        return events(
            pulse.load(SHOT, entry="shot", qudits=system.qudits[:2], values=VALUES, schedule="asap")
        )

    assert shot(made) == shot(system)


# A gate of qudit 0 of the coupled pair: a drive of 16 cycles at 0.5, the
# function tests.test_load_coupling_lines.GATE holds, written for a qudit.
X16 = (
    _ALIASES
    + """module {
  func.func @x16(%q: !pulse.qudit) TIMED {
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 16 : i64, start_cycles = 0 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    return
  }
}""".replace("TIMED", _TIMED)
)


@pytest.mark.parametrize("policy", ("asap", "alap"))
def test_coupling_line_modules_load_on_a_system_with_definitions(policy):
    """A module that holds a coupling line loads on a quantum system with
    definitions as on the same system without them, whether it calls none
    of them or calls one: a call of the definition is the module with the
    gate's function in it."""
    from tests.test_load_coupling_lines import (
        GATE,
        as_written,
        compiled_on,
        in_place,
        machines,
        quantum_system,
        seen,
        with_calls,
    )

    control, undelayed = machines("coupling_line_delayed")
    without = quantum_system(control)
    made = without.replace(mlir_definitions={"x16": X16})
    # Written as compiled without delays, loaded with them.
    text, qudits = as_written(compiled_on(in_place, undelayed, policy))
    compiled = compiled_on(in_place, control, policy)
    indices = [q.index for q in qudits]

    def loaded(module, system):
        return pulse.load(
            module, entry="main", qudits=[system.qudits[i] for i in indices], control_system=control
        )

    # No call: the same program with and without the definitions.
    assert seen(loaded(text, made)) == seen(loaded(text, without)) == seen(compiled)
    # Calls of the definition: the module that holds the gate's function.
    holding = with_calls(text, timed=True)
    calling = holding.replace(GATE, "\n", 1)
    assert "func.func private @x16" not in calling and "pulse.call @x16" in calling
    assert seen(loaded(calling, made)) == seen(loaded(holding, without)) == seen(compiled)
    with pytest.raises(CompilationError, match="x16"):
        loaded(calling, without)


# The module's own @x, a drive of 80 cycles where the definition x drives
# 40, called with the generic op name written with an escape.
_OWN_X = """module {
  func.func private @x(%amp: f64, %d: !pulse.drive_line, %t: !pulse.tone)
      -> (!pulse.drive_line, !pulse.tone)
      attributes {pulse.length_cycles = 80 : i64,
                  pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 80 : i64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 80 : i64, start_cycles = 0 : i64}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return %d1, %t1 : !pulse.drive_line, !pulse.tone
  }
  func.func @shot(%q0: !pulse.qudit) {
    %amp = arith.constant 0.25 : f64
    %d, %t = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %d1, %t1 = "NAME"(%amp, %d, %t) <{callee = @x, duration_cycles = [], period_cycles = array<i64>,
        start_cycles = []}> : (f64, !pulse.drive_line, !pulse.tone)
        -> (!pulse.drive_line, !pulse.tone)
    return
  }
}"""


@pytest.mark.parametrize("name", ["pulse.call", "pulse\\2Ecall"], ids=["plain", "escaped"])
def test_a_call_of_the_modules_own_function_a_definition_names_is_refused(plain, name):
    """A module that holds its own @x, other than the definition x, and calls
    it is refused on a system with definitions, however the op is spelled;
    on the system without them it runs its own @x."""
    text = _OWN_X.replace("NAME", name)
    made = plain.replace(mlir_definitions={"x": X})
    with pytest.raises(CompilationError, match="the module holds its own @x"):
        pulse.load(text, entry="shot", qudits=made.qudits[:1], schedule="asap")
    loaded = pulse.load(text, entry="shot", qudits=plain.qudits[:1], schedule="asap")
    assert [event.duration_cycles for event in loaded.schedule] == [80]


@pytest.mark.parametrize(
    "separator", [" ", "\x0c", "\x85", "\x1c"], ids=["u2028", "ff", "nel", "fs"]
)
@pytest.mark.parametrize("given_as", ["text", "lines"])
def test_lines_of_a_definition_end_at_newlines_only(plain, separator, given_as):
    """Only "\\n" ends a line of a definition: another line separator in a
    comment is a character of the comment, kept through as_dict, from_dict
    and pickling."""
    text = X.replace("    %n = ", f"    // a note{separator}more\n    %n = ", 1)
    given = text if given_as == "text" else text.split("\n")
    made = plain.replace(mlir_definitions={"x": given})
    assert made.mlir_definitions["x"] == text
    again = pulse.QuantumSystem.from_dict(made.as_dict())
    assert again == made and again.mlir_definitions["x"] == text
    assert again.as_dict() == made.as_dict()
    unpickled = pickle.loads(pickle.dumps(made))
    assert unpickled == made and unpickled.mlir_definitions["x"] == text
