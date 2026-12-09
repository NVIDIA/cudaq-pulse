# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reading Out and Branching on Gate Calls: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/calibration_database_readouts.html

Generated from docs/tutorials/calibration_database_readouts.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The device's gates
import cudaq_pulse as pulse

STATE = "#pulse.schedule_state<timed>"
TIMED = f"attributes {{pulse.schedule_state = {STATE}}}"
DRIVE = "!pulse.drive_line, !pulse.tone"
READ = "!pulse.readout_line, !pulse.tone"

X = f"""module {{
  func.func @x(%amp: f64, %q: !pulse.qudit) {TIMED} {{
    %n = arith.constant 40 : i64
    %zero = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DRIVE})
    %w = pulse.square %n, %amp, %zero
        : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t
        <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DRIVE}
    return
  }}
}}"""

MZ = f"""module {{
  func.func @mz(%amp: f64, %q: !pulse.qudit) -> !pulse.measurement
      {TIMED} {{
    %n = arith.constant 64 : i64
    %zero = arith.constant 0.0 : f64
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({READ})
    %w = pulse.square %n, %amp, %zero
        : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq
        <{{duration_cycles = 64 : i64, start_cycles = 0 : i64}}>
        : !pulse.readout_line, !pulse.waveform, !pulse.tone
        -> {READ}, !pulse.measurement
    return %m : !pulse.measurement
  }}
}}"""

data = pulse.quantum_system("transmon_surface17").as_dict()
data["format"] = "cudaq-pulse.system/2"
data["calibrations"] = {
    "format": "cudaq-pulse.calibrations/1",
    "definitions": {"x": X, "mz": MZ},
}
device = pulse.QuantumSystem.from_dict(data)


# %% A shot that reacts to its readout
NAMES = '["q0.x_amplitude", "q0.readout_amplitude"]'
SHOT = f"""module attributes {{pulse.param_names = {NAMES}}} {{
  func.func @shot(%amp: f64, %ro: f64, %q: !pulse.qudit) {{
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DRIVE})
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({READ})
    %d1, %t1 = pulse.call @x(%amp, %d, %t)
        : (f64, {DRIVE}) -> ({DRIVE})
    %d2, %t2, %r1, %rt1, %m = pulse.call @mz(%ro, %d1, %t1, %r, %rt)
        : (f64, {DRIVE}, {READ}) -> ({DRIVE}, {READ}, !pulse.measurement)
    %bit = pulse.is_set %m : !pulse.measurement -> i1
    %k:2 = scf.if %bit -> ({DRIVE}) {{
      %z0, %z1 = pulse.call @x(%amp, %d2, %t2)
          : (f64, {DRIVE}) -> ({DRIVE})
      scf.yield %z0, %z1 : {DRIVE}
    }} else {{
      scf.yield %d2, %t2 : {DRIVE}
    }}
    return
  }}
}}"""


# %% When the correction starts
def control_system(latency):
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                clock_ghz=device.clock_ghz,
                feedback_latency_cycles=latency,
                max_fine_delay_ns=2.0,
                drive_lines=list(range(17)),
                readout_lines=list(range(17)),
            )
        ]
    )


def load(latency):
    return pulse.load(
        SHOT,
        entry="shot",
        qudits=[device.qudits[0]],
        control_system=control_system(latency),
        schedule="asap",
        values={"q0.x_amplitude": 0.25, "q0.readout_amplitude": 0.1},
    )


def pulses(program):
    events = program.export_to_controller()["events"]
    kept = [e for e in events if e["kind"] in ("drive", "readout")]
    return sorted(kept, key=lambda e: e["start_cycles"])


for event in pulses(load(37)):
    arms = [condition["arm"] for condition in event["conditions"]]
    print(event["kind"], event["start_cycles"], event["duration_cycles"],
          arms)

# Prints:
#   drive 0 40 []
#   readout 40 64 []
#   drive 141 40 [True]


for latency in (0, 37, 100):
    corrections = [e for e in pulses(load(latency)) if e["conditions"]]
    print(latency, corrections[0]["start_cycles"])
# 0 104
# 37 141
# 100 204
