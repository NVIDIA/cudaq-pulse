# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Editable operation signatures for the shared visual pulse program."""

import copy


def field(name, label, type, default, **settings):
    return {"name": name, "label": label, "type": type, "default": default, **settings}


DRIVE = ["drive", "broadcast_drive", "coupling"]
TONE = ["drive", "readout"]
TIMED = ["drive", "broadcast_drive", "readout", "coupling", "move"]
SHAPES = ["gaussian", "square", "cosine", "drag", "tanh_ramp", "gaussian_square", "samples"]
GATES = ["X", "X90", "Y", "Y90", "Z", "S", "T"]
LEVELS = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]


def channel(kinds, label="Channel", **settings):
    return field("channel", label, "channel", "", channel_kinds=kinds, **settings)


def channels(optional=False):
    return field("channels", "Channels", "channels", [], channel_kinds=TIMED, optional=optional)


def scalar(name, label, default, unit="", **limits):
    return field(name, label, "scalar", default, unit=unit, **limits)


def time(name="duration_ns", label="Duration", default=32):
    return scalar(name, label, default, "ns", min=0, exclusive_min=True)


def result(label, default):
    return field("result", label, "identifier", default)


def reference(name, label, role, default, optional=False):
    return field(name, label, role, default, optional=optional)


def op(kind, label, family, fields=(), **settings):
    return {"kind": kind, "label": label, "family": family, "fields": list(fields), **settings}


def migrate_kinds(program):
    (
        """Copy a visual graph and normalize drive operations without changing channel kinds """
        """or metadata."""
    )
    migrated = copy.deepcopy(program)
    visited_graphs = set()
    visited_regions = set()

    def region(rows):
        if not isinstance(rows, list) or id(rows) in visited_regions:
            return
        visited_regions.add(id(rows))
        for row in rows:
            if isinstance(row, dict):
                if row.get("kind") in ("play", "drive"):
                    row["kind"] = "drive_waveform"
                region(row.get("body"))
                region(row.get("else_body"))

    def graph(document):
        if not isinstance(document, dict) or id(document) in visited_graphs:
            return
        visited_graphs.add(id(document))
        region(document.get("operations"))
        blocks = document.get("blocks")
        if isinstance(blocks, dict):
            for block in blocks.values():
                if isinstance(block, dict):
                    graph(block.get("program", block))

    graph(migrated)
    return migrated


REGION = [{"name": "body", "label": "Operations"}]
WAVEFORM_FIELDS = [time(), scalar("amplitude", "Amplitude", 0.16)]
SIGMA = time("sigma_ns", "Sigma", 8)
BETA = scalar("beta_ns", "Beta", 0.5, "ns")
WIDTH = time("width_ns", "Flat width", 16)
SAMPLES = field(
    "samples", "Real samples", "json", [0.0, 0.06, 0.06, 0.0], show_when={"shape": ["samples"]}
)
RATE = field(
    "sample_rate_ghz",
    "Sample rate",
    "number",
    None,
    unit="GHz",
    optional=True,
    show_when={"shape": ["samples"]},
)
TRANSITION = field("transition", "Transition levels", "json", [0, 1])
DRIVE_TONE = field("transition", "Tone", "transition", None, optional=True)


OPERATIONS = [
    op(
        "gaussian", "Gaussian drive", "Drive", [channel(DRIVE), DRIVE_TONE, *WAVEFORM_FIELDS, SIGMA]
    ),
    op("square", "Square drive", "Drive", [channel(DRIVE), DRIVE_TONE, *WAVEFORM_FIELDS]),
    op("cosine", "Cosine drive", "Drive", [channel(DRIVE), DRIVE_TONE, *WAVEFORM_FIELDS]),
    op(
        "drag",
        "DRAG drive",
        "Drive",
        [channel(["drive"]), DRIVE_TONE, *WAVEFORM_FIELDS, SIGMA, BETA],
    ),
    op("tanh_ramp", "Tanh ramp", "Drive", [channel(DRIVE), DRIVE_TONE, *WAVEFORM_FIELDS, SIGMA]),
    op(
        "gaussian_square",
        "Gaussian square drive",
        "Drive",
        [channel(DRIVE), DRIVE_TONE, *WAVEFORM_FIELDS, SIGMA, WIDTH],
    ),
    op(
        "drive_waveform",
        "Drive waveform",
        "Drive",
        [channel(DRIVE), DRIVE_TONE, reference("waveform", "Waveform", "waveform", "")],
    ),
    op(
        "pumped_coupling",
        "Cat two-photon pump",
        "Drive",
        [
            channel(["coupling"], "Pump coupling line"),
            field("storage", "Storage drive", "channel", "", channel_kinds=["drive"], unnamed=True),
            field("follower", "Buffer drive", "channel", "", channel_kinds=["drive"], unnamed=True),
            reference("waveform", "Pump envelope", "waveform", ""),
            reference("follower_waveform", "Buffer envelope", "waveform", ""),
        ],
        requires_profile="cudaq-pulse-0.35",
        description=(
            "Align a Cat two-photon pump with its buffer drive. The pump follows the storage "
            "and buffer tone state, and the three lanes rejoin after the pulses."
        ),
    ),
    op(
        "calibrated_gate",
        "Calibrated gate",
        "Drive",
        [channel(["drive"]), field("gate", "Gate", "choice", "X90", choices=GATES), TRANSITION],
    ),
    op(
        "gaussian_area",
        "Gaussian rotation area",
        "Drive",
        [
            channel(["drive"]),
            field(
                "mode",
                "Solve envelope",
                "choice",
                "duration",
                choices=["duration", "ceiling", "automatic"],
            ),
            scalar("area_rad", "Rotation area", 1.5707963267948966, "rad"),
            {**time(), "show_when": {"mode": ["duration"]}},
            field(
                "peak_ceiling",
                "Peak amplitude ceiling",
                "number",
                0.2,
                min=0,
                exclusive_min=True,
                show_when={"mode": ["ceiling"]},
            ),
        ],
        requires_profile="cudaq-pulse-0.35",
        description=(
            "Use the target’s drive response to solve the Gaussian envelope for a requested "
            "rotation."
        ),
    ),
    op(
        "drag_area",
        "DRAG rotation area",
        "Drive",
        [
            channel(["drive"], unnamed=True),
            field("transition", "Transition levels", "transition", [0, 1]),
            scalar("area_rad", "Rotation area", 1.5707963267948966, "rad"),
        ],
        requires_profile="cudaq-pulse-0.35",
        description=(
            "Solve duration, amplitude, sigma and beta from the target calibration and selected "
            "physical transition."
        ),
    ),
    op(
        "waveform",
        "Define waveform",
        "Waveforms",
        [
            result("Waveform name", "envelope"),
            field("shape", "Shape", "choice", "gaussian", choices=SHAPES),
            *[{**item, "show_when": {"shape": SHAPES[:-1]}} for item in WAVEFORM_FIELDS],
            {**SIGMA, "show_when": {"shape": ["gaussian", "drag", "tanh_ramp", "gaussian_square"]}},
            {**BETA, "show_when": {"shape": ["drag"]}},
            {**WIDTH, "show_when": {"shape": ["gaussian_square"]}},
            SAMPLES,
            RATE,
        ],
    ),
    op(
        "waveform_math",
        "Combine waveforms",
        "Waveforms",
        [
            result("Waveform name", "combined"),
            field(
                "action",
                "Operation",
                "choice",
                "add",
                choices=["add", "subtract", "multiply", "scale", "negate", "derivative"],
            ),
            reference("left", "Input waveform", "waveform", ""),
            {
                **reference("right", "Second waveform", "waveform", ""),
                "show_when": {"action": ["add", "subtract", "multiply"]},
            },
            {**scalar("gain", "Real gain", 1.0), "show_when": {"action": ["scale"]}},
            {**scalar("gain_q", "Imaginary gain", 0.0), "show_when": {"action": ["scale"]}},
        ],
    ),
    op(
        "frequency",
        "Shift frequency",
        "Tone state",
        [channel(TONE), DRIVE_TONE, scalar("hz", "Offset", 0.0, "Hz")],
    ),
    op(
        "set_frequency",
        "Set frequency",
        "Tone state",
        [channel(TONE), DRIVE_TONE, scalar("hz", "Frequency", 5.0e9, "Hz")],
    ),
    op(
        "phase",
        "Shift phase",
        "Tone state",
        [channel(TONE), DRIVE_TONE, scalar("radians", "Offset", 0.0, "rad")],
    ),
    op(
        "set_phase",
        "Set phase",
        "Tone state",
        [channel(TONE), DRIVE_TONE, scalar("radians", "Phase", 0.0, "rad")],
    ),
    op("wait", "Delay", "Timing", [channel(TIMED), time(default=16)]),
    op("sync", "Synchronize channels", "Timing", [channels()]),
    op(
        "sequence",
        "Group operations",
        "Timing",
        regions=REGION,
        description="Grouping preserves each channel’s native instruction order.",
    ),
    op(
        "include",
        "Include visual block",
        "Reusable blocks",
        [
            field("block", "Block", "block", ""),
            field("bindings", "Port bindings", "json", {"channels": {}, "parameters": {}}),
            field("outputs", "Bind exported outputs", "json", {}),
        ],
        description=(
            "Compose a captured visual block using explicit channel and parameter ports. The "
            "block is compiled with its caller."
        ),
    ),
    op(
        "parallel",
        "Parallel region",
        "Timing",
        [channels(optional=True)],
        regions=REGION,
        description=(
            "Synchronize at the entry and exit across the listed or used channels. Operations "
            "on each channel remain ordered."
        ),
    ),
    op(
        "schedule_region",
        "Schedule policy region",
        "Timing",
        [
            field("policy", "Placement", "choice", "alap", choices=["asap", "alap"]),
            field(
                "max_duration_cycles", "Optional cycle limit", "integer", None, min=1, optional=True
            ),
        ],
        regions=REGION,
        description=(
            "Apply a local earliest-start or latest-start policy to the region. Explicit scope "
            "keeps the timing boundary visible."
        ),
    ),
    op(
        "repeat",
        "Repeat region",
        "Timing",
        [
            field("count", "Iterations", "integer", 2, min=1, max=100_000),
            field("carry", "Measurement inside the body", "identifier", "", optional=True),
            field(
                "result", "Name for the last round’s measurement", "identifier", "", optional=True
            ),
        ],
        regions=REGION,
    ),
    op("round_period", "Set repeat period", "Timing", [time(default=64)]),
    op(
        "measure",
        "Measure",
        "Acquisition",
        [
            channel(["readout"]),
            result("Measurement name", "measurement"),
            reference("waveform", "Envelope (omit for calibration)", "waveform", "", optional=True),
        ],
    ),
    op(
        "probe",
        "Probe pulse",
        "Acquisition",
        [
            channel(["readout"]),
            result("Probe name", "probe"),
            reference("waveform", "Envelope", "waveform", ""),
        ],
    ),
    op(
        "acquire",
        "Acquire window",
        "Acquisition",
        [
            result("Measurement name", "measurement"),
            reference("probe", "Probe", "probe", ""),
            reference("weights", "Integration weights", "waveform", ""),
            reference("weights_q", "Quadrature weights", "waveform", "", optional=True),
            scalar("offset_cycles", "Offset", 0, "cycles"),
            field(
                "levels",
                "Discriminator coefficients",
                "json",
                LEVELS,
                editor="coefficient_rows",
                min_rows=2,
                max_rows=32,
            ),
        ],
    ),
    op(
        "expectation",
        "Expectation",
        "Simulation",
        [
            field("carrier", "Physical carrier", "integer", 0, min=0, max=1_000_000),
            field("operator", "Observable", "choice", "number", choices=["number", "parity"]),
            field("metric", "Metric name", "identifier", "observation"),
        ],
        requires_profile="cudaq-pulse-0.35",
        root_only=True,
        note="Exact CPU simulation only. Use one shot per point to run without sampling.",
        description=(
            "Record an expectation at this carrier's current scheduled time and make it "
            "available as a sweep metric."
        ),
    ),
    op(
        "conditional",
        "Measurement branch",
        "Feedback",
        [
            reference("condition", "Measurement", "measurement", ""),
            field("negate", "Invert condition", "boolean", False),
        ],
        regions=[{"name": "body", "label": "Then"}, {"name": "else_body", "label": "Else"}],
    ),
    op(
        "conditional_logic",
        "Compound measurement branch",
        "Feedback",
        [
            field(
                "expression",
                "Boolean expression",
                "json",
                {"all": [{"measurement": "a"}, {"not": {"measurement": "b"}}]},
            )
        ],
        regions=[{"name": "body", "label": "Then"}, {"name": "else_body", "label": "Else"}],
        description=(
            "Combine measurements with all, any and not. A measurement is true for a nonzero "
            "outcome."
        ),
    ),
    op(
        "leave_if",
        "Exit repeat on measurement",
        "Feedback",
        [
            reference("condition", "Measurement", "measurement", ""),
            field("negate", "Invert condition", "boolean", False),
            field("mode", "Remaining rounds", "choice", "run_out", choices=["run_out"]),
        ],
        description=(
            "Skip operations in the remaining counted rounds while honoring the reserved time "
            "budget."
        ),
    ),
    op(
        "classical_submit",
        "Submit classical function",
        "Classical links",
        [
            channel(["link"], "Classical link"),
            field("function", "Target function name", "identifier", "decode_bit"),
            field(
                "arguments",
                "Wire arguments",
                "json",
                [{"type": "bits", "measurements": ["measurement"]}],
            ),
            result("Pending result name", "pending"),
            field(
                "reply", "Reply type", "choice", "bit", choices=["bit", "float", "integer", "none"]
            ),
            field("min_latency_ns", "Minimum latency", "number", 0, unit="ns", min=0),
            field("nominal_latency_ns", "Nominal latency", "number", 120, unit="ns", min=0),
            field("max_latency_ns", "Maximum latency", "number", 120, unit="ns", min=0),
            field(
                "simulator_handler",
                "Simulator handler",
                "choice",
                "none",
                choices=["none", "identity", "not_bit"],
            ),
        ],
        description=(
            "Submit through a target-defined link. The simulator needs a named handler to "
            "execute an external function."
        ),
    ),
    op(
        "classical_wait",
        "Await classical result",
        "Classical links",
        [
            reference("call", "Pending result", "pending", ""),
            result("Reply name", "answer"),
            field(
                "timeout_ns",
                "Optional timeout",
                "number",
                None,
                optional=True,
                unit="ns",
                min=0,
                exclusive_min=True,
            ),
            field("in_time_result", "In-time flag name", "identifier", "", optional=True),
        ],
    ),
    op(
        "classical_compare",
        "Compare classical result",
        "Feedback",
        [
            reference("left", "Numeric reply", "numeric_result", ""),
            field("operator", "Test", "choice", ">=", choices=["==", "!=", "<", "<=", ">", ">="]),
            scalar("right", "Threshold", 0),
            result("Decision name", "decision"),
        ],
    ),
    op(
        "variable_wait",
        "Wait for a runtime duration",
        "Timing",
        [
            channel(TIMED),
            reference("duration", "Numeric reply", "numeric_result", ""),
            field("unit", "Reply duration unit", "choice", "ns", choices=["ns", "cycles"]),
            field("min_cycles", "Minimum cycles", "integer", 0, min=0),
            field("max_cycles", "Maximum cycles", "integer", 128, min=0, optional=True),
        ],
    ),
    op(
        "move",
        "Move carriers between sites",
        "Motion",
        [
            channel(["move"], "Move line"),
            field(
                "moves",
                "Carrier and site assignments",
                "json",
                [{"carrier": 0, "from": 0, "to": 1}],
            ),
            field("duration_ns", "Duration", "number", 1000, unit="ns", min=0, exclusive_min=True),
        ],
    ),
    op(
        "definition_call",
        "Call target calibration definition",
        "Reusable blocks",
        [
            field("definition", "Target definition name", "identifier", "cz"),
            field("carriers", "Carriers in definition order", "json", [0, 1]),
            field(
                "arguments",
                "Typed named values",
                "json",
                [{"name": "amplitude", "type": "float", "value": 0.16}],
            ),
            field(
                "qudit_lines",
                "Drive/readout use per carrier",
                "json",
                [{"drive": True, "readout": False}, {"drive": True, "readout": False}],
            ),
            field("coupling_lines", "Coupling positions in the carrier list", "json", []),
            field("readouts", "Definition readout count", "integer", 0, min=0, max=128),
            field("results", "Returned measurement names", "json", []),
        ],
        requires_profile="cudaq-pulse-0.35",
        description=(
            "Call the target’s stored Pulse MLIR definition with its own compiled schedule and "
            "exact signature."
        ),
    ),
]


def catalog():
    carrier = field("carrier", "Carrier", "integer", 0, min=0)
    return copy.deepcopy(
        {
            "version": 2,
            "profiles": [
                {"id": "stable", "label": "Common profile (.33+)"},
                {"id": "cudaq-pulse-0.35", "label": "CUDA-Q Pulse 0.35+ features"},
            ],
            "channels": [
                {
                    "kind": "drive",
                    "label": "Drive",
                    "fields": [
                        carrier,
                        field("line", "Target line name", "text", "", optional=True),
                    ],
                },
                {
                    "kind": "broadcast_drive",
                    "label": "Broadcast drive",
                    "fields": [
                        field("carriers", "Member carriers", "json", [0, 1]),
                        field("line", "Python target line name", "text", "", optional=True),
                    ],
                },
                {
                    "kind": "readout",
                    "label": "Readout",
                    "fields": [
                        carrier,
                        field("line", "Named readout line", "text", "", optional=True),
                    ],
                },
                {
                    "kind": "coupling",
                    "label": "Coupling / flux",
                    "fields": [field("carriers", "One carrier or pair", "json", [0, 1])],
                },
                {
                    "kind": "move",
                    "label": "Motion",
                    "fields": [
                        field("index", "Rust move line index", "integer", 0, min=0),
                        field("line", "Python move line name", "text", "", optional=True),
                    ],
                },
                {
                    "kind": "link",
                    "label": "Classical link",
                    "fields": [
                        field("index", "Target link index", "integer", 0, min=0),
                        field("line", "Python link name", "text", "", optional=True),
                    ],
                },
            ],
            "parameter_types": [
                {"id": "float", "label": "Float"},
                {"id": "integer", "label": "Integer"},
            ],
            "operations": OPERATIONS,
        }
    )
