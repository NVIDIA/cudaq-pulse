# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Common visual programs used independently of either language emitter."""


def node(id, kind, **settings):
    return {"id": id, "kind": kind, **settings}


def drive(id, carrier):
    return {"id": id, "kind": "drive", "carrier": carrier}


Q0 = drive("q0", 0)
Q1 = drive("q1", 1)
READOUT = {"id": "r0", "kind": "readout", "carrier": 0}


def program(name, operations, channels=(Q0,), parameters=()):
    return {
        "version": 2,
        "name": name,
        "channels": list(channels),
        "parameters": list(parameters),
        "operations": operations,
    }


def timeline_program():
    return program(
        "parity_timeline",
        [
            node(
                "parallel_region",
                "parallel",
                channels=["q0", "q1"],
                body=[
                    node(
                        "first",
                        "gaussian",
                        channel="q0",
                        duration_ns=32,
                        amplitude=0.12,
                        sigma_ns=8,
                    ),
                    node("delay", "wait", channel="q1", duration_ns=16),
                    node("second", "square", channel="q1", duration_ns=32, amplitude=0.08),
                ],
            ),
            node("joint_sync", "sync", channels=["q0", "q1"]),
            node(
                "following",
                "sequence",
                body=[
                    node("third", "cosine", channel="q0", duration_ns=24, amplitude=0.09),
                ],
            ),
        ],
        channels=(Q0, Q1),
    )


def waveform_program():
    return program(
        "parity_waveforms",
        [
            node(
                "drag_one",
                "drag",
                channel="q0",
                duration_ns=32,
                amplitude=0.12,
                sigma_ns=8,
                beta_ns=0.4,
            ),
            node("ramp", "tanh_ramp", channel="q0", duration_ns=32, amplitude=0.07, sigma_ns=6),
            node(
                "flat",
                "gaussian_square",
                channel="q0",
                duration_ns=32,
                amplitude=0.08,
                sigma_ns=6,
                width_ns=12,
            ),
            node(
                "define_gauss",
                "waveform",
                shape="gaussian",
                result="gauss",
                duration_ns=32,
                amplitude=0.08,
                sigma_ns=6,
            ),
            node(
                "define_cos",
                "waveform",
                shape="cosine",
                result="cos",
                duration_ns=32,
                amplitude=0.03,
            ),
            node("derivative", "waveform_math", result="dq", left="cos", action="derivative"),
            node(
                "gain",
                "waveform_math",
                result="quadrature",
                left="dq",
                action="scale",
                gain=0,
                gain_q=0.12,
            ),
            node(
                "mix",
                "waveform_math",
                result="iqpulse",
                left="gauss",
                right="quadrature",
                action="add",
            ),
            node(
                "difference",
                "waveform_math",
                result="difference",
                left="gauss",
                right="cos",
                action="subtract",
            ),
            node(
                "product",
                "waveform_math",
                result="product",
                left="difference",
                right="cos",
                action="multiply",
            ),
            node("flip", "waveform_math", result="flipped", left="product", action="negate"),
            node("drive_mix", "drive_waveform", channel="q0", waveform="iqpulse"),
            node("drive_flipped", "drive_waveform", channel="q0", waveform="flipped"),
            node(
                "samples",
                "waveform",
                shape="samples",
                result="samples",
                samples=[0, 0.05, 0.08, 0.1, 0.1, 0.08, 0.05, 0],
                sample_rate_ghz=2.0,
            ),
            node("drive_samples", "drive_waveform", channel="q0", waveform="samples"),
        ],
    )


def frames_program():
    return program(
        "parity_frames",
        [
            node("base_frequency", "set_frequency", channel="q0", hz=3_884_968_867.2938495),
            node("detuning", "frequency", channel="q0", hz="detuning_hz"),
            node("base_phase", "set_phase", channel="q0", radians=0.375),
            node("phase_offset", "phase", channel="q0", radians=0.125),
            node(
                "drive_after_frame", "square", channel="q0", duration_ns=32, amplitude="amplitude"
            ),
        ],
        parameters=[
            {"name": "amplitude", "type": "float", "unit": "", "default": 0.12},
            {"name": "detuning_hz", "type": "float", "unit": "Hz", "default": 2_000_000},
        ],
    )


def repeat_program():
    return program(
        "parity_repeat",
        [
            node(
                "cycle",
                "repeat",
                count=3,
                body=[
                    node("period", "round_period", duration_ns=64),
                    node("place_drive", "cosine", channel="q0", duration_ns=32, amplitude=0.08),
                    node("idle", "wait", channel="q0", duration_ns=8),
                ],
            ),
            node("after_repeat", "square", channel="q0", duration_ns=16, amplitude=0.02),
        ],
    )


def feedback_program():
    return program(
        "parity_feedback",
        [
            node("prepare", "calibrated_gate", channel="q0", gate="X90"),
            node("align_prepare", "sync", channels=["q0", "r0"]),
            node("read_before", "measure", channel="r0", result="before"),
            node("align_correction", "sync", channels=["q0", "r0"]),
            node(
                "respond",
                "conditional",
                condition="before",
                body=[
                    node("correct", "calibrated_gate", channel="q0", gate="X"),
                ],
                else_body=[
                    node("short_pause", "wait", channel="q0", duration_ns=8),
                ],
            ),
            node("align_final", "sync", channels=["q0", "r0"]),
            node("read_after", "measure", channel="r0", result="after"),
        ],
        channels=(Q0, READOUT),
    )


def acquire_program():
    return program(
        "parity_acquire",
        [
            node(
                "play_shape",
                "waveform",
                shape="square",
                result="probe_pulse",
                duration_ns=200,
                amplitude=0.05,
            ),
            node(
                "define_weights",
                "waveform",
                shape="square",
                result="weight_i",
                duration_ns=160,
                amplitude=1.0,
            ),
            node(
                "define_q",
                "waveform",
                shape="square",
                result="weight_q",
                duration_ns=160,
                amplitude=0.0,
            ),
            node(
                "play_probe", "probe", channel="r0", waveform="probe_pulse", result="probe_readout"
            ),
            node(
                "window",
                "acquire",
                probe="probe_readout",
                weights="weight_i",
                weights_q="weight_q",
                offset_cycles="read_offset",
                levels=[
                    [0, -0.125, {"op": "+", "left": "read_threshold", "right": 0.075}],
                    [1, 0, 0],
                ],
                result="integrated",
            ),
        ],
        channels=(READOUT,),
        parameters=[
            {"name": "read_offset", "type": "integer", "unit": "cycles", "default": 64},
            {"name": "read_threshold", "type": "float", "unit": "", "default": 0.2},
        ],
    )


def coupling_program():
    return program(
        "parity_coupling",
        [
            node("tune", "square", channel="tune0", duration_ns=32, amplitude=0.04),
            node("align_tuning", "sync", channels=["tune0", "q0"]),
            node("control_pulse", "square", channel="q0", duration_ns=16, amplitude=0.08),
        ],
        channels=(Q0, {"id": "tune0", "kind": "coupling", "carriers": [0]}),
    )


def variable_timing_program():
    return program(
        "parity_variable_timing",
        [
            node("prepare", "square", channel="q0", duration_ns=16, amplitude=0.08),
            node("bound_delay", "wait", channel="q0", duration_ns="wait_ns"),
            node("finish", "square", channel="q0", duration_ns=16, amplitude=0.08),
        ],
        parameters=[{"name": "wait_ns", "type": "float", "unit": "ns", "default": 8}],
    )


def motion_program():
    return program(
        "parity_motion",
        [
            node(
                "park_atom",
                "move",
                channel="tweezers",
                moves=[{"carrier": 0, "from": 0, "to": 4}],
                duration_ns=40_000,
            ),
        ],
        channels=({"id": "tweezers", "kind": "move", "index": 0},),
    )


def compound_feedback_program():
    return program(
        "parity_compound_feedback",
        [
            node("prepare", "calibrated_gate", channel="q0", gate="X90"),
            node("align_initial", "sync", channels=["q0", "r0"]),
            node("read_before", "measure", channel="r0", result="before"),
            node("read_confirm", "measure", channel="r0", result="confirm"),
            node("align_conditional", "sync", channels=["q0", "r0"]),
            node(
                "compound",
                "conditional_logic",
                expression={
                    "all": [
                        {"measurement": "before"},
                        {
                            "not": {
                                "any": [
                                    {"not": {"measurement": "confirm"}},
                                    {"not": {"measurement": "before"}},
                                ]
                            }
                        },
                    ]
                },
                body=[node("correct", "calibrated_gate", channel="q0", gate="X")],
                else_body=[node("retain", "wait", channel="q0", duration_ns=8)],
            ),
            node("align_final", "sync", channels=["q0", "r0"]),
            node("read_after", "measure", channel="r0", result="after"),
        ],
        channels=(Q0, READOUT),
    )


def early_exit_program():
    return program(
        "parity_early_exit",
        [
            node("prepare", "calibrated_gate", channel="q0", gate="X90"),
            node("align_start", "sync", channels=["q0", "r0"]),
            node(
                "retry",
                "repeat",
                count=3,
                body=[
                    node("measure_level", "measure", channel="r0", result="measured"),
                    node("align_check", "sync", channels=["q0", "r0"]),
                    node(
                        "stop_on_ground",
                        "leave_if",
                        condition="measured",
                        negate=True,
                        mode="run_out",
                    ),
                    node("correct", "calibrated_gate", channel="q0", gate="X"),
                    node("align_next_round", "sync", channels=["q0", "r0"]),
                ],
            ),
        ],
        channels=(Q0, READOUT),
    )


def classical_feedback_program():
    return program(
        "parity_classical",
        [
            node("prepare", "calibrated_gate", channel="q0", gate="X90"),
            node("align_prepare", "sync", channels=["q0", "r0"]),
            node("read_before", "measure", channel="r0", result="before"),
            node("align_correction", "sync", channels=["q0", "r0"]),
            node(
                "launch",
                "classical_submit",
                channel="feed",
                function="decode_bit",
                arguments=[{"type": "bits", "measurements": ["before"]}],
                result="pending",
                reply="bit",
                min_latency_ns=0,
                nominal_latency_ns=120,
                max_latency_ns=120,
                simulator_handler="identity",
            ),
            node("await_result", "classical_wait", call="pending", result="decision"),
            node(
                "branch_on_bit",
                "conditional",
                condition="decision",
                body=[
                    node("correct", "calibrated_gate", channel="q0", gate="X"),
                ],
                else_body=[node("hold", "wait", channel="q0", duration_ns=8)],
            ),
            node("align_final", "sync", channels=["q0", "r0"]),
            node("read_after", "measure", channel="r0", result="after"),
        ],
        channels=(Q0, READOUT, {"id": "feed", "kind": "link", "index": 0, "line": "gpu"}),
    )


def reusable_block_program():
    block = program(
        "prepare_read_block",
        [
            node("prepare", "calibrated_gate", channel="drive_port", gate="X90"),
            node("hold", "wait", channel="drive_port", duration_ns="delay_ns"),
            node("align", "sync", channels=["drive_port", "read_port"]),
            node("measure", "measure", channel="read_port", result="result"),
        ],
        channels=(drive("drive_port", 0), {"id": "read_port", "kind": "readout", "carrier": 0}),
        parameters=[{"name": "delay_ns", "type": "float", "unit": "ns", "default": 24}],
    )
    block["exports"] = {"level": {"type": "measurement", "value": "result"}}
    outer = program(
        "parity_reusable_block",
        [
            node(
                "invoke",
                "include",
                block="prepare_read",
                bindings={
                    "channels": {"drive_port": "q0", "read_port": "r0"},
                    "parameters": {"delay_ns": 12},
                },
                outputs={"level": "before"},
            ),
            node("align_correction", "sync", channels=["q0", "r0"]),
            node(
                "respond",
                "conditional",
                condition="before",
                body=[
                    node("correct", "calibrated_gate", channel="q0", gate="X"),
                ],
                else_body=[node("hold", "wait", channel="q0", duration_ns=8)],
            ),
            node("align_final", "sync", channels=["q0", "r0"]),
            node("read_after", "measure", channel="r0", result="after"),
        ],
        channels=(Q0, READOUT),
    )
    outer["blocks"] = {"prepare_read": {"program": block}}
    return outer


def classical_numeric_program():
    return program(
        "parity_classical_numeric",
        [
            node(
                "send_float",
                "classical_submit",
                channel="feed",
                function="provide_delay",
                arguments=[{"type": "float", "value": "delay_command"}],
                result="pending",
                reply="float",
                min_latency_ns=8,
                nominal_latency_ns=120,
                max_latency_ns=120,
                simulator_handler="identity",
            ),
            node("get_float", "classical_wait", call="pending", result="duration"),
            node(
                "delay",
                "variable_wait",
                channel="q0",
                duration="duration",
                unit="ns",
                min_cycles=8,
                max_cycles=128,
            ),
            node(
                "decision",
                "classical_compare",
                left="duration",
                operator=">=",
                right=8.0,
                result="apply_pulse",
            ),
            node(
                "respond",
                "conditional",
                condition="apply_pulse",
                body=[
                    node("response_pulse", "square", channel="q0", duration_ns=32, amplitude=0.12),
                ],
                else_body=[node("other_path", "wait", channel="q0", duration_ns=16)],
            ),
        ],
        channels=(Q0, {"id": "feed", "kind": "link", "index": 0, "line": "gpu"}),
        parameters=[{"name": "delay_command", "type": "float", "unit": "", "default": 16.0}],
    )


def named_definition_program():
    document = program(
        "parity_named_definition",
        [
            node(
                "call_x",
                "definition_call",
                definition="x",
                carriers=[0],
                arguments=[{"name": "amplitude", "type": "float", "value": 0.16}],
                qudit_lines=[{"drive": True, "readout": False}],
                coupling_lines=[],
                readouts=0,
                results=[],
            ),
            node("play_after_call", "square", channel="q0", duration_ns=12, amplitude=0.12),
        ],
    )
    document["profile"] = "cudaq-pulse-0.35"
    return document


def scalar_expression_program():
    return program(
        "parity_expression",
        [
            node(
                "arithmetic",
                "square",
                channel="q0",
                duration_ns={
                    "op": "+",
                    "left": {"op": "*", "left": 2, "right": "length"},
                    "right": 8,
                },
                amplitude={"op": "/", "left": {"op": "neg", "value": "amp"}, "right": 2},
            ),
            node(
                "constant_delay",
                "wait",
                channel="q0",
                duration_ns={"op": "+", "left": 12, "right": 4},
            ),
        ],
        parameters=[
            {"name": "length", "type": "integer", "unit": "ns", "default": 12},
            {"name": "amp", "type": "float", "unit": "", "default": 0.1},
        ],
    )


def scheduled_region_program():
    return program(
        "parity_schedule_region",
        [
            node(
                "local_schedule",
                "schedule_region",
                policy="asap",
                max_duration_cycles=80,
                body=[
                    node(
                        "first",
                        "gaussian",
                        channel="q0",
                        duration_ns=16,
                        amplitude=0.08,
                        sigma_ns=4,
                    ),
                    node("wait", "wait", channel="q0", duration_ns=8),
                ],
            ),
            node("following", "square", channel="q0", duration_ns=8, amplitude=0.05),
        ],
    )


def area_calibration_program():
    document = program(
        "parity_area_calibration",
        [
            node(
                "hold_duration",
                "gaussian_area",
                channel="q0",
                mode="duration",
                duration_ns=32,
                area_rad="theta",
            ),
            node(
                "hold_ceiling",
                "gaussian_area",
                channel="q0",
                mode="ceiling",
                peak_ceiling=0.2,
                area_rad=1.57,
            ),
            node("solve_shape", "gaussian_area", channel="q0", mode="automatic", area_rad=1.57),
        ],
        parameters=[{"name": "theta", "type": "float", "unit": "rad", "default": 1.57}],
    )
    document["profile"] = "cudaq-pulse-0.35"
    return document


def named_readout_program():
    document = program(
        "parity_named_readout",
        [
            node(
                "first_envelope",
                "waveform",
                shape="square",
                result="envelope_01",
                duration_ns=40,
                amplitude=0.05,
            ),
            node(
                "second_envelope",
                "waveform",
                shape="square",
                result="envelope_12",
                duration_ns=64,
                amplitude=0.05,
            ),
            node("read_01", "measure", channel="read_01", result="m01", waveform="envelope_01"),
            node("join", "sync", channels=["read_01", "read_12"]),
            node("read_12", "measure", channel="read_12", result="m12", waveform="envelope_12"),
        ],
        channels=(
            {"id": "read_01", "kind": "readout", "carrier": 0, "line": "r01"},
            {"id": "read_12", "kind": "readout", "carrier": 0, "line": "r12"},
        ),
    )
    document["profile"] = "cudaq-pulse-0.35"
    return document


def calibrated_named_readout_program():
    document = named_readout_program()
    document["name"] = "parity_calibrated_named_readout"
    document["operations"] = document["operations"][2:]
    for operation in document["operations"]:
        operation.pop("waveform", None)
    return document


def retained_measurement_program():
    return program(
        "parity_retained_measurement",
        [
            node(
                "rounds",
                "repeat",
                count=3,
                carry="inside",
                result="last_round",
                body=[
                    node("drive", "square", channel="q0", duration_ns=32, amplitude=0.05),
                    node("align_at_readout", "sync", channels=["q0", "r0"]),
                    node("read", "measure", channel="r0", result="inside"),
                    node("align_round_end", "sync", channels=["q0", "r0"]),
                ],
            ),
            node(
                "use_last",
                "conditional",
                condition="last_round",
                body=[
                    node("correct", "calibrated_gate", channel="q0", gate="X"),
                ],
            ),
        ],
        channels=(Q0, READOUT),
    )


CASES = {
    "timeline": timeline_program,
    "waveforms": waveform_program,
    "frames": frames_program,
    "repeat": repeat_program,
    "feedback": feedback_program,
    "acquire": acquire_program,
    "coupling": coupling_program,
    "variable_timing": variable_timing_program,
    "motion": motion_program,
    "compound_feedback": compound_feedback_program,
    "early_exit": early_exit_program,
    "classical_feedback": classical_feedback_program,
    "reusable_block": reusable_block_program,
    "classical_numeric": classical_numeric_program,
    "named_definition": named_definition_program,
    "scalar_expression": scalar_expression_program,
    "scheduled_region": scheduled_region_program,
    "area_calibration": area_calibration_program,
    "retained_measurement": retained_measurement_program,
    "named_readout": named_readout_program,
    "calibrated_named_readout": calibrated_named_readout_program,
}
