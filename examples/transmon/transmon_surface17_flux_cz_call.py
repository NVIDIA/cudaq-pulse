#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A flux CZ kept as Pulse MLIR in the calibrations of transmon_surface17,
called from a kernel by name.

On the chip of Krinner et al. (Nature 605, 669 (2022)) a CZ is made with flux
pulses: the data qubit's coupling line drives a sudden net-zero
pulse (Negirneac et al., PRL 126, 220502 (2021)) and the auxiliary's parks
it, both drive lines are held, and each drive tone turns by a phase
correction after the gate. The gate is one definition of the system; a
kernel runs it with ``call``.

Demonstrates:
  - ``call("cz", aux, data, ...)``: the definition run from a kernel, its
    lines fetched by the call, its values given by keyword
  - The same program as a shot that calls the gate by hand, loaded with
    ``pulse.load``
  - A kernel argument rebound by its name, and a number the call gives
    rebound by the name the call gives it, ``X2__D4.cz.<value>``
  - A length the call gives (the plateau), rebound: the kernel compiled
    again for it
"""

# [start imports]
import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.ops import call, drive, gaussian, get_drive_line

# [end imports]
# [start cz definition]
# Written at plateaus of 62 cycles, transition sections of 2 and buffers of
# 8: a call that passes other lengths runs it timed for them.
CZ = """module attributes {pulse.coupling_lines} {
  func.func @cz(%amplitude: f64, %transition: f64, %park: f64, %phase_aux: f64,
      %phase_data: f64, %plateau: i64, %edge: i64, %buffer: i64,
      %aux: !pulse.qudit, %data: !pulse.qudit)
          attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %zero = arith.constant 0.0 : f64
    %two_edges = arith.addi %edge, %edge : i64
    %half = arith.addi %plateau, %edge : i64
    %half_buffered = arith.addi %half, %buffer : i64
    %whole = arith.addi %half_buffered, %half_buffered : i64
    %buffer_time = pulse.duration_from_int %buffer : (i64) -> !pulse.duration
    %edges_time = pulse.duration_from_int %two_edges : (i64) -> !pulse.duration
    %whole_time = pulse.duration_from_int %whole : (i64) -> !pulse.duration
    %da, %ta = pulse.get_drive_line %aux
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %dd, %td = pulse.get_drive_line %data
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %fa = pulse.get_coupling_line %aux : (!pulse.qudit) -> !pulse.coupling_line
    %fd = pulse.get_coupling_line %data : (!pulse.qudit) -> !pulse.coupling_line
    %minus_amplitude = arith.negf %amplitude : f64
    %minus_transition = arith.negf %transition : f64
    %minus_park = arith.negf %park : f64
    %up = pulse.square %plateau, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
    %mid_up = pulse.square %edge, %transition, %zero : i64, f64, f64 -> !pulse.waveform
    %mid_down = pulse.square %edge, %minus_transition, %zero
        : i64, f64, f64 -> !pulse.waveform
    %down = pulse.square %plateau, %minus_amplitude, %zero
        : i64, f64, f64 -> !pulse.waveform
    %park_up = pulse.square %plateau, %park, %zero : i64, f64, f64 -> !pulse.waveform
    %park_down = pulse.square %plateau, %minus_park, %zero
        : i64, f64, f64 -> !pulse.waveform
    %fd1 = pulse.wait %fd, %buffer_time
        <{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
        : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
    %fd2 = pulse.drive_baseband %fd1, %up
        <{duration_cycles = 62 : i64, start_cycles = 8 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fd3 = pulse.drive_baseband %fd2, %mid_up
        <{duration_cycles = 2 : i64, start_cycles = 70 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fd4 = pulse.drive_baseband %fd3, %mid_down
        <{duration_cycles = 2 : i64, start_cycles = 72 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fd5 = pulse.drive_baseband %fd4, %down
        <{duration_cycles = 62 : i64, start_cycles = 74 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fd6 = pulse.wait %fd5, %buffer_time
        <{duration_cycles = 8 : i64, start_cycles = 136 : i64}>
        : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
    %fa1 = pulse.wait %fa, %buffer_time
        <{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
        : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
    %fa2 = pulse.drive_baseband %fa1, %park_up
        <{duration_cycles = 62 : i64, start_cycles = 8 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fa3 = pulse.wait %fa2, %edges_time
        <{duration_cycles = 4 : i64, start_cycles = 70 : i64}>
        : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
    %fa4 = pulse.drive_baseband %fa3, %park_down
        <{duration_cycles = 62 : i64, start_cycles = 74 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fa5 = pulse.wait %fa4, %buffer_time
        <{duration_cycles = 8 : i64, start_cycles = 136 : i64}>
        : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
    %da1 = pulse.wait %da, %whole_time
        <{duration_cycles = 144 : i64, start_cycles = 0 : i64}>
        : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %dd1 = pulse.wait %dd, %whole_time
        <{duration_cycles = 144 : i64, start_cycles = 0 : i64}>
        : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %ta1 = pulse.shift_phase %ta, %phase_aux
        <{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
        : !pulse.tone, f64 -> !pulse.tone
    %td1 = pulse.shift_phase %td, %phase_data
        <{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
        : !pulse.tone, f64 -> !pulse.tone
    return
  }
}"""
# [end cz definition]

# [start system]
AUX, DATA = 10, 3  # X2 and D4
system = pulse.quantum_system("transmon_surface17").replace(mlir_definitions={"cz": CZ})
aux, data = system.qudits[AUX], system.qudits[DATA]
print(f"gates kept: {sorted(system.mlir_definitions)}")
# [end system]


# [start kernel]
@pulse.kernel
def cz_then_x90(aux, data, amplitude: float, transition: float, park: float):
    """The CZ of the pair, then a quarter turn of the data qubit."""
    call(
        "cz",
        aux,
        data,
        amplitude=amplitude,
        transition=transition,
        park=park,
        phase_aux=0.0,
        phase_data=0.0,
        plateau=62,
        edge=2,
        buffer=8,
    )
    drive(get_drive_line(data), gaussian(40, 0.15, 10))


values = {"amplitude": 0.21, "transition": 0.199, "park": 0.33}
program = pulse.compile(cz_then_x90, schedule="asap").lower(aux, data, *values.values())
for event in program.schedule:
    print(event.kind, event.qudit, event.start_cycles, event.duration_cycles)
print(f"values: {program.generic.parameters}")
# [end kernel]

# [start shot]
# The same program as a module that calls the gate by hand.
DRIVE = "!pulse.drive_line, !pulse.tone"
COUPLING = "!pulse.coupling_line"
NAMES = ["amplitude", "transition", "park", "X2__D4.cz.phase_aux", "X2__D4.cz.phase_data"]
SHOT = f"""module attributes {{pulse.coupling_lines, pulse.param_names = {NAMES}}} {{
  func.func @shot(%amplitude: f64, %transition: f64, %park: f64, %phase_aux: f64,
      %phase_data: f64, %aux: !pulse.qudit, %data: !pulse.qudit) {{
    %plateau = arith.constant 62 : i64
    %edge = arith.constant 2 : i64
    %buffer = arith.constant 8 : i64
    %da, %ta = pulse.get_drive_line %aux : (!pulse.qudit) -> ({DRIVE})
    %dd, %td = pulse.get_drive_line %data : (!pulse.qudit) -> ({DRIVE})
    %fa = pulse.get_coupling_line %aux : (!pulse.qudit) -> {COUPLING}
    %fd = pulse.get_coupling_line %data : (!pulse.qudit) -> {COUPLING}
    %da1, %ta1, %dd1, %td1, %fa1, %fd1 = pulse.call @cz(%amplitude, %transition, %park,
        %phase_aux, %phase_data, %plateau, %edge, %buffer, %da, %ta, %dd, %td, %fa, %fd)
        : (f64, f64, f64, f64, f64, i64, i64, i64, {DRIVE}, {DRIVE}, {COUPLING}, {COUPLING})
        -> ({DRIVE}, {DRIVE}, {COUPLING}, {COUPLING})
    %n = arith.constant 40 : i64
    %a = arith.constant 0.15 : f64
    %s = arith.constant 10.0 : f64
    %w = pulse.gaussian %n, %a, %s : i64, f64, f64 -> !pulse.waveform
    %dd2, %td2 = pulse.drive %dd1, %w, %td1 : !pulse.drive_line, !pulse.waveform, !pulse.tone
        -> !pulse.drive_line, !pulse.tone
    return
  }}
}}""".replace("'", '"')
loaded = pulse.load(
    SHOT,
    entry="shot",
    qudits=[aux, data],
    schedule="asap",
    values={**values, "X2__D4.cz.phase_aux": 0.0, "X2__D4.cz.phase_data": 0.0},
)
same = [(e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in program.schedule]
assert same == [(e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in loaded.schedule]
plus = np.ones(9, dtype=complex) / 3.0
kernel_state = pulse.simulate(program, levels=3, initial_state=plus).density_matrix
loaded_state = pulse.simulate(loaded, levels=3, initial_state=plus).density_matrix
assert np.allclose(kernel_state, loaded_state, atol=1e-12)
print("the kernel and the loaded shot: the same schedule and the same state")
# [end shot]

# [start rebind]
# A kernel argument by its name; a number the call gives by the call's name.
swept = program.rebind({"transition": 0.2, "X2__D4.cz.phase_data": 0.1})
assert [e.start_cycles for e in swept.schedule] == [e.start_cycles for e in program.schedule]
print(f"rebound: {dict(zip(program.generic.parameters, swept.arguments, strict=True))}")
# A length the call gives: the kernel compiled again for it.
longer = program.rebind({"X2__D4.cz.plateau": 64})
print(
    f"gate and quarter turn: {float(program.duration):.0f} ns, then {float(longer.duration):.0f} ns"
)
# [end rebind]
