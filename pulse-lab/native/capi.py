# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed access to the public CUDA-Q Pulse C interface used by Pulse Lab."""

import ctypes as C  # noqa: N812, conventional alias in this C binding
import json
import math
from contextlib import contextmanager


def record(name, fields):
    return type(name, (C.Structure,), {"_fields_": fields})


size = C.c_size_t
i64 = C.c_int64
u32 = C.c_uint32
u8 = C.c_uint8
f64 = C.c_double
ptr = C.c_void_p
string = C.c_char_p
Pointer = C.POINTER

Buffer = record("Buffer", [("data", ptr), ("size", size)])
SpanInt = record("SpanInt", [("data", Pointer(i64)), ("size", size)])
SpanFloat = record("SpanFloat", [("data", Pointer(f64)), ("size", size)])
Complex = record("Complex", [("real", f64), ("imaginary", f64)])
SpanComplex = record("SpanComplex", [("data", Pointer(Complex)), ("size", size)])
CpuWindow = record("CpuWindow", [("start_ns", f64), ("end_ns", f64)])
StaticZZ = record(
    "StaticZZ",
    [("size", size), ("carriers", i64 * 2), ("levels", SpanInt), ("rate_hz", f64)],
)
ExchangeCoupling = record(
    "ExchangeCoupling",
    [("size", size), ("carriers", i64 * 2), ("strength_hz", f64)],
)
FluxTuningPoint = record(
    "FluxTuningPoint",
    [("amplitude", f64), ("frequency_hz", f64), ("anharmonicity_hz", f64)],
)
FluxTuning = record(
    "FluxTuning",
    [("size", size), ("carrier", i64), ("points", Pointer(FluxTuningPoint)), ("point_count", size)],
)
TwoPhotonCoupling = record(
    "TwoPhotonCoupling",
    [
        ("size", size),
        ("storage", i64),
        ("buffer", i64),
        ("strength_hz", f64),
        ("pump_hz_per_amplitude", f64),
    ],
)
ErrorRecord = record(
    "ErrorRecord",
    [
        ("size", size),
        ("status", C.c_int),
        ("code", C.c_int),
        ("packed_word", i64),
        ("message", string),
    ],
)
Text = record("Text", [("data", string), ("size", size)])
LoadValue = record(
    "LoadValue",
    [("name", Text), ("kind", u32), ("floating", f64), ("integer", i64), ("samples", SpanFloat)],
)
ReadOptions = record(
    "ReadOptions",
    [
        ("size", size),
        ("version", u32),
        ("entry", Text),
        ("definitions", ptr),
        ("definition_count", size),
        ("lines", ptr),
        ("line_count", size),
    ],
)
LoadOptions = record(
    "LoadOptions",
    [
        ("size", size),
        ("version", u32),
        ("flags", u32),
        ("entry", Text),
        ("clock_ghz", f64),
        ("qudit_count", i64),
        ("schedule", Text),
        ("values", Pointer(LoadValue)),
        ("value_count", size),
        ("latencies", ptr),
        ("latency_count", size),
        ("dispatch_keys", ptr),
        ("dispatch_key_count", size),
        ("link_ids", ptr),
        ("link_id_count", size),
    ],
)
LoadedArgument = record("LoadedArgument", [("name", Text), ("kind", u32)])
LoadedArguments = record(
    "LoadedArguments",
    [("size", size), ("names", Pointer(LoadedArgument)), ("count", size), ("storage", Buffer)],
)
PackedInputs = record(
    "PackedInputs",
    [
        ("size", size),
        ("schema_major", u32),
        ("schema_minor", u32),
        ("clock_ghz", f64),
        ("qudit_count", i64),
        ("qubit_freqs", Pointer(f64)),
        ("qubit_freq_count", size),
        ("readout_freqs", Pointer(f64)),
        ("readout_freq_count", size),
        ("param_names", Pointer(string)),
        ("param_types", Pointer(string)),
        ("param_count", size),
        ("name", string),
        ("slot_count", i64),
        ("flags", u32),
        ("lost_lines", Pointer(i64)),
        ("lost_line_count", size),
    ],
)
Placement = record(
    "Placement",
    [
        ("size", size),
        ("carriers", SpanInt),
        ("drive_frequencies_hz", SpanFloat),
        ("readout_frequencies_hz", SpanFloat),
    ],
)
ScheduleOptions = record(
    "ScheduleOptions",
    [
        ("size", size),
        ("policy", string),
        ("max_drives", i64),
        ("max_readouts", i64),
        ("readout_latency", i64),
        ("switch_penalty", i64),
    ],
)
Strings = record(
    "Strings",
    [("bytes", ptr), ("byte_count", size), ("offsets", Pointer(size)), ("count", size)],
)
EventDefinition = record("EventDefinition", [("name", size), ("begin", size), ("end", size)])
EventTable = record(
    "EventTable",
    [
        ("size", size),
        ("storage", Buffer),
        ("strings", Strings),
        ("layout", u8),
        ("count", size),
        ("root_end", size),
        ("nodes", Pointer(u8)),
        ("subtree_ends", Pointer(size)),
        ("names", Pointer(size)),
        ("lines", Pointer(i64)),
        ("qudits", Pointer(i64)),
        ("starts", Pointer(i64)),
        ("durations", Pointer(i64)),
        ("present", Pointer(u8)),
        ("trips", Pointer(i64)),
        ("shift_offsets", Pointer(size)),
        ("shifts", Pointer(i64)),
        ("shift_present", Pointer(u8)),
        ("call_line_offsets", Pointer(size)),
        ("call_lines", Pointer(i64)),
        ("definitions", Pointer(EventDefinition)),
        ("definition_count", size),
        ("qudits_by_line", SpanInt),
    ],
)
AcquisitionRound = record("AcquisitionRound", [("trips", i64), ("shift", i64), ("has_shift", u8)])
WalkRange = record("WalkRange", [("begin", size), ("count", size)])
SITE_TIMED = 0
SITE_LOOP = 3
SITE_BRANCH = 4
SITE_MOVE = 5
SITE_MOVE_LINE = 3
SiteLine = record("SiteLine", [("role", u8), ("carrier", i64)])
SiteRow = record(
    "SiteRow",
    [
        ("kind", u8),
        ("flags", u8),
        ("operation", size),
        ("site", i64),
        ("line", i64),
        ("tone", i64),
        ("start", i64),
        ("duration", i64),
        ("trips", i64),
        ("body_end", size),
        ("subtree_end", size),
        ("shifts", WalkRange),
        ("operands", WalkRange),
        ("from_sites", WalkRange),
        ("to_sites", WalkRange),
    ],
)
SiteTable = record(
    "SiteTable",
    [
        ("size", size),
        ("storage", Buffer),
        ("strings", Strings),
        ("lines", Pointer(SiteLine)),
        ("line_count", size),
        ("rows", Pointer(SiteRow)),
        ("row_count", size),
        ("shifts", SpanInt),
        ("shift_present", Pointer(u8)),
        ("operands", SpanInt),
    ],
)
AcquisitionWindow = record(
    "AcquisitionWindow", [("qudit", i64), ("end", i64), ("rounds", WalkRange)]
)
AcquisitionWindowTable = record(
    "AcquisitionWindowTable",
    [
        ("size", size),
        ("storage", Buffer),
        ("windows", Pointer(AcquisitionWindow)),
        ("window_count", size),
        ("rounds", Pointer(AcquisitionRound)),
        ("round_count", size),
    ],
)
CpuOptions = record(
    "CpuOptions",
    [
        ("size", size),
        ("version", u32),
        ("modes", SpanInt),
        ("level_counts", SpanInt),
        ("anharmonicity_hz", SpanFloat),
        ("t1_ns", SpanFloat),
        ("t2_ns", SpanFloat),
        ("drive_scale_rad_per_ns", SpanFloat),
        ("window", Pointer(CpuWindow)),
        ("path", Pointer(SpanInt)),
        ("path_count", size),
        ("step_count", size),
        ("initial_density", SpanComplex),
        ("thermal_populations", SpanFloat),
        ("collapse_operators", ptr),
        ("collapse_operator_count", size),
        ("static_zz", Pointer(StaticZZ)),
        ("static_zz_count", size),
        ("exchange_couplings", Pointer(ExchangeCoupling)),
        ("exchange_coupling_count", size),
        ("qudit_frequency_hz", SpanFloat),
        ("flux_tunings", Pointer(FluxTuning)),
        ("flux_tuning_count", size),
        ("bounded_classical_window", u8),
        ("two_photon_couplings", Pointer(TwoPhotonCoupling)),
        ("two_photon_coupling_count", size),
        ("pair_control_callbacks", ptr),
        ("pair_control_callback_count", size),
        ("qudit_spectra", SpanFloat),
    ],
)
MeasurementStop = record(
    "MeasurementStop",
    [
        ("size", size),
        ("storage", Buffer),
        ("found", u8),
        ("index", i64),
        ("qudit", i64),
        ("iteration", SpanInt),
        ("kernel_number", i64),
        ("kernel_iteration", SpanInt),
        ("start_ns", f64),
        ("end_ns", f64),
    ],
)
ExpectationStop = record(
    "ExpectationStop",
    [
        ("number", i64),
        ("operator_name", ptr),
        ("operator_name_size", size),
        ("qudits", SpanInt),
        ("start_cycles", i64),
        ("readouts_before", i64),
    ],
)
ExpectationStopTable = record(
    "ExpectationStopTable",
    [
        ("size", size),
        ("storage", Buffer),
        ("clock_ghz", f64),
        ("stops", Pointer(ExpectationStop)),
        ("count", size),
    ],
)
ExportOptions = record(
    "ExportOptions",
    [
        ("size", size),
        ("quantum_system", string),
        ("schedule", string),
        ("qudits", SpanInt),
        ("drive_frequencies_hz", SpanFloat),
        ("readout_frequencies_hz", SpanFloat),
        ("readout_depletion_ns", SpanFloat),
        ("sample", u8),
        ("sample_rate_ghz", f64),
        ("refused_tone_capabilities", u8),
    ],
)


class NativeError(ValueError):
    def __init__(self, operation, status, code, message, packed_word):
        super().__init__(f"{operation}: {message}")
        self.operation = operation
        self.status = status
        self.code = code
        self.packed_word = packed_word


def sized(structure, **values):
    return structure(size=C.sizeof(structure), **values)


def utf8(value):
    raw = value.encode("utf-8")
    return Text(raw, len(raw))


def native_text(value):
    raw = C.string_at(value.data, value.size)
    return raw.decode("utf-8", "replace")


def int_span(values):
    return SpanInt((i64 * len(values))(*values), len(values))


def float_span(values):
    return SpanFloat((f64 * len(values))(*values), len(values))


def rows(value, name, required, optional=()):
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    required = set(required)
    allowed = required | set(optional)
    for index, row in enumerate(value):
        path = f"{name}[{index}]"
        if not isinstance(row, dict) or not required <= row.keys() <= allowed:
            raise ValueError(f"{path} must provide {', '.join(sorted(required))}")
        yield row, path


def native_index(value, name):
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError(f"{name} must be a nonnegative i64")
    return value


def native_number(value, name):
    if type(value) in (int, float):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{name} must be finite")


def native_pair(values, name):
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError(f"{name} must contain two indices")
    return tuple(native_index(value, f"{name}[{index}]") for index, value in enumerate(values))


def configure_couplings(options, settings):
    static_zz = []
    for row, path in rows(
        settings.get("static_zz", []), "static_zz", ("carriers", "rate_hz"), ("levels",)
    ):
        carriers = native_pair(row["carriers"], f"{path}.carriers")
        levels = row.get("levels")
        if levels is None or levels == []:
            levels = ()
        else:
            levels = native_pair(levels, f"{path}.levels")
        rate = native_number(row["rate_hz"], f"{path}.rate_hz")
        static_zz.append(
            sized(StaticZZ, carriers=(i64 * 2)(*carriers), levels=int_span(levels), rate_hz=rate)
        )
    options.static_zz = (StaticZZ * len(static_zz))(*static_zz)
    options.static_zz_count = len(static_zz)

    exchange = []
    for row, path in rows(
        settings.get("exchange_couplings", []), "exchange_couplings", ("carriers", "strength_hz")
    ):
        carriers = native_pair(row["carriers"], f"{path}.carriers")
        strength = native_number(row["strength_hz"], f"{path}.strength_hz")
        exchange.append(
            sized(ExchangeCoupling, carriers=(i64 * 2)(*carriers), strength_hz=strength)
        )
    options.exchange_couplings = (ExchangeCoupling * len(exchange))(*exchange)
    options.exchange_coupling_count = len(exchange)

    flux = []
    point_fields = ("amplitude", "frequency_hz", "anharmonicity_hz")
    for row, path in rows(settings.get("flux_tunings", []), "flux_tunings", ("carrier", "points")):
        carrier = native_index(row["carrier"], f"{path}.carrier")
        points = [
            FluxTuningPoint(
                *(native_number(point[field], f"{point_path}.{field}") for field in point_fields)
            )
            for point, point_path in rows(row["points"], f"{path}.points", point_fields)
        ]
        flux.append(
            sized(
                FluxTuning,
                carrier=carrier,
                points=(FluxTuningPoint * len(points))(*points),
                point_count=len(points),
            )
        )
    options.flux_tunings = (FluxTuning * len(flux))(*flux)
    options.flux_tuning_count = len(flux)

    pairs = []
    required = ("storage", "buffer", "strength_hz")
    for row, path in rows(
        settings.get("two_photon_couplings", []),
        "two_photon_couplings",
        required,
        ("pump_hz_per_amplitude",),
    ):
        pairs.append(
            sized(
                TwoPhotonCoupling,
                storage=native_index(row["storage"], f"{path}.storage"),
                buffer=native_index(row["buffer"], f"{path}.buffer"),
                strength_hz=native_number(row["strength_hz"], f"{path}.strength_hz"),
                pump_hz_per_amplitude=native_number(
                    row.get("pump_hz_per_amplitude", 0),
                    f"{path}.pump_hz_per_amplitude",
                ),
            )
        )
    options.two_photon_couplings = (TwoPhotonCoupling * len(pairs))(*pairs)
    options.two_photon_coupling_count = len(pairs)


def _storage_view(storage, data, ctype, count):
    if not count:
        return ()
    address = C.cast(data, ptr).value
    if (
        not storage.data
        or not address
        or address < storage.data
        or address % C.alignment(ctype)
        or address - storage.data + C.sizeof(ctype) * count > storage.size
    ):
        raise ValueError("The native table contains an invalid storage view.")
    return (ctype * count).from_address(address)


def argument(name, value):
    if isinstance(value, bool):
        raise ValueError(f"Native parameter {name} requires a number or waveform samples")
    if isinstance(value, int):
        if not -(2**63) <= value < 2**63:
            raise ValueError(f"Native parameter {name} is outside the i64 range")
        return LoadValue(utf8(name), 1, float(value), value)
    if isinstance(value, float) and math.isfinite(value):
        return LoadValue(utf8(name), 0, value)
    if isinstance(value, list) and all(math.isfinite(sample) for sample in value):
        return LoadValue(utf8(name), 2, samples=float_span(value))
    raise ValueError(f"Native parameter {name} requires a finite number or waveform samples")


def thermal_density(level_counts, modes, temperatures):
    """Build the same product Gibbs state used by the frontend simulators."""
    if not temperatures or not modes or not level_counts:
        return SpanComplex()
    dimension = math.prod(level_counts[mode] for mode in modes)
    if not 1 <= dimension <= 81:
        raise ValueError("The CPU simulator supports at most 81 total register levels")
    weights = []
    for mode in modes:
        excited = temperatures[mode] if mode < len(temperatures) else 0.0
        if not 0 <= excited <= 1:
            raise ValueError("thermal_populations must be in [0, 1]")
        cold = min(excited, 1.0 - excited)
        ratio = cold / (1.0 - cold)
        ladder = [ratio**level for level in range(level_counts[mode])]
        norm = sum(ladder)
        if excited > 0.5:
            ladder.reverse()
        weights.append([weight / norm for weight in ladder])
    density = (Complex * dimension**2)()
    for basis in range(dimension):
        index = basis
        weight = 1.0
        for ladder in weights:
            index, level = divmod(index, len(ladder))
            weight *= ladder[level]
        density[basis * (dimension + 1)].real = weight
    return SpanComplex(density, len(density))


def ideal_expectation(density, modes, dimensions, carrier, operator):
    """Evaluate Number or Parity from a row-major density in ordered modes."""
    modes = tuple(modes)
    dimensions = tuple(dimensions)
    if (
        len(modes) != len(dimensions)
        or len(set(modes)) != len(modes)
        or any(type(count) is not int or count < 1 for count in dimensions)
    ):
        raise ValueError("Provide one positive level count for each distinct simulation mode.")
    if type(carrier) is not int or carrier not in modes:
        raise ValueError(
            f"Observation carrier {carrier} is outside the configured simulation register."
        )
    if operator not in ("number", "parity"):
        raise ValueError("The native simulator supports Number and Parity observations.")
    dimension = math.prod(dimensions)
    if len(density) != dimension**2:
        raise ValueError("The native density does not match the configured simulation register.")
    diagonal = [density[index * (dimension + 1)].real for index in range(dimension)]
    if not all(math.isfinite(value) for value in diagonal):
        raise ValueError("The native density contains a nonfinite probability.")
    trace = math.fsum(diagonal)
    if trace <= 0:
        raise ValueError("The native density must have a positive trace.")
    mode = modes.index(carrier)
    stride = math.prod(dimensions[:mode])
    levels = dimensions[mode]
    weights = (
        range(levels) if operator == "number" else [1 - 2 * (level % 2) for level in range(levels)]
    )
    return (
        math.fsum(value * weights[index // stride % levels] for index, value in enumerate(diagonal))
        / trace
    )


class PulseABI:
    MINIMUM_MINOR = 33
    MAXIMUM_MINOR = 59
    SPECTRA_MINOR = 59

    def __init__(self, library):
        self.library = C.CDLL(str(library))
        self._declare("abi_version", u32)
        self._declare("build_stamp", string)
        packed_version = self.library.cqp_abi_version()
        self.version = (packed_version >> 16, packed_version & 0xFFFF)
        if self.version[0] != 0 or not self.MINIMUM_MINOR <= self.version[1] <= self.MAXIMUM_MINOR:
            raise ValueError(
                f"Pulse Lab supports C ABI 0.{self.MINIMUM_MINOR}–0.{self.MAXIMUM_MINOR}, "
                f"found {self.version[0]}.{self.version[1]}"
            )
        self.build_stamp = self.library.cqp_build_stamp().decode("utf-8", "replace")
        self._declare("last_error", Pointer(ErrorRecord))
        self._declare("context_acquire", C.c_int, Pointer(ptr))
        self._declare("context_release", None, ptr)
        self._declare("module_free", None, ptr)
        self._declare("buffer_free", None, Buffer)
        self._declare("module_read", C.c_int, ptr, size, Pointer(ReadOptions), Pointer(ptr))
        self._declare(
            "module_load_function",
            C.c_int,
            ptr,
            Pointer(LoadOptions),
            Pointer(ptr),
            Pointer(Buffer),
        )
        self._declare("module_loaded_arguments", C.c_int, ptr, Pointer(LoadedArguments))
        self._declare(
            "module_build_packed",
            C.c_int,
            ptr,
            Pointer(i64),
            size,
            Pointer(PackedInputs),
            Pointer(ptr),
        )
        self._declare("module_specialize", C.c_int, ptr, SpanFloat, SpanInt, Pointer(ptr))
        self._declare(
            "module_specialize_placed",
            C.c_int,
            ptr,
            SpanFloat,
            SpanInt,
            Pointer(Placement),
            Pointer(ptr),
        )
        self._declare("module_schedule", C.c_int, ptr, Pointer(ScheduleOptions))
        self._declare("module_check_program_limits", C.c_int, ptr, i64)
        self._declare("module_duration_cycles", C.c_int, ptr, Pointer(i64))
        self._declare("module_events", C.c_int, ptr, i64, Pointer(EventTable))
        self.has_site_tree = hasattr(self.library, "cqp_module_site_tree")
        if self.has_site_tree:
            self._declare("module_site_tree", C.c_int, ptr, Pointer(SiteTable))
        self.has_acquisition_windows = hasattr(self.library, "cqp_module_acquisition_windows")
        if self.has_acquisition_windows:
            self._declare(
                "module_acquisition_windows", C.c_int, ptr, Pointer(AcquisitionWindowTable)
            )
        self.has_line_places = hasattr(self.library, "cqp_module_line_places")
        if self.has_line_places:
            self._declare("module_line_places", C.c_int, ptr, Pointer(Buffer))
        self._declare("module_print", C.c_int, ptr, C.c_int, Pointer(Buffer))
        self._declare("module_serialize", C.c_int, ptr, Pointer(Buffer))
        self._declare(
            "module_simulate_cpu",
            C.c_int,
            ptr,
            Pointer(CpuOptions),
            Pointer(Complex),
            size,
            Pointer(size),
        )
        self.has_measurement_walk = hasattr(self.library, "cqp_module_next_measurement")
        if self.has_measurement_walk:
            self._declare(
                "module_next_measurement",
                C.c_int,
                ptr,
                Pointer(SpanInt),
                size,
                Pointer(MeasurementStop),
            )
        self.has_expectation_stops = hasattr(self.library, "cqp_module_expectation_stops")
        if self.has_expectation_stops:
            self._declare("module_expectation_stops", C.c_int, ptr, Pointer(ExpectationStopTable))
        self._declare(
            "export_controller_v1", C.c_int, ptr, Pointer(ExportOptions), i64, Pointer(Buffer)
        )
        self.has_controller_v2 = hasattr(self.library, "cqp_export_controller_v2")
        if self.has_controller_v2:
            self._declare(
                "export_controller_v2",
                C.c_int,
                ptr,
                Pointer(ExportOptions),
                Pointer(Buffer),
                Pointer(Buffer),
            )

    def _declare(self, method, restype, *argtypes):
        function = getattr(self.library, f"cqp_{method}")
        function.argtypes = argtypes
        function.restype = restype

    def call(self, method, *args):
        status = getattr(self.library, f"cqp_{method}")(*args)
        if status:
            error = self.library.cqp_last_error().contents
            message = (
                error.message.decode("utf-8", "replace")
                if error.message
                else "Native operation failed"
            )
            raise NativeError(method, status, error.code, message, error.packed_word)

    @contextmanager
    def module(self, method, *args):
        handle = ptr()
        self.call(method, *args, C.byref(handle))
        try:
            yield handle
        finally:
            self.library.cqp_module_free(handle)

    @contextmanager
    def read(self, data, entry):
        options = sized(ReadOptions, version=1, entry=utf8(entry))
        with self.module("module_read", data, len(data), C.byref(options)) as module:
            yield module

    @contextmanager
    def load(self, module, entry, point, settings):
        values = (LoadValue * len(point))(*(argument(key, value) for key, value in point.items()))
        options = sized(
            LoadOptions,
            version=1,
            entry=utf8(entry),
            clock_ghz=settings["clock_ghz"],
            qudit_count=len(settings["carriers"]),
            schedule=utf8(settings["schedule"]),
            values=values,
            value_count=len(values),
        )
        handle = ptr()
        self.call("module_load_function", module, C.byref(options), C.byref(handle), None)
        try:
            yield handle, self.argument_names(handle)
        finally:
            self.library.cqp_module_free(handle)

    def argument_names(self, module):
        arguments = sized(LoadedArguments)
        self.call("module_loaded_arguments", module, C.byref(arguments))
        try:
            result = [
                (native_text(arguments.names[i].name), arguments.names[i].kind)
                for i in range(arguments.count)
            ]
        finally:
            self.library.cqp_buffer_free(arguments.storage)
        return result

    @contextmanager
    def packed(self, document, settings):
        words = (i64 * len(document["words"]))(*document["words"])
        names = document.get("parameter_names", [])
        kinds = document.get("parameter_types", ["f64"] * len(names))
        if len(names) != len(kinds):
            raise ValueError("Packed parameter_names and parameter_types must have the same length")
        input_names = (string * len(names))(*(name.encode() for name in names))
        input_kinds = (string * len(kinds))(*(kind.encode() for kind in kinds))
        drive = float_span(settings["drive_frequencies_hz"])
        readout = float_span(settings["readout_frequencies_hz"])
        inputs = sized(
            PackedInputs,
            schema_major=document["schema_major"],
            schema_minor=document["schema_minor"],
            clock_ghz=settings["clock_ghz"],
            qudit_count=settings["qudit_count"],
            qubit_freqs=drive.data,
            qubit_freq_count=drive.size,
            readout_freqs=readout.data,
            readout_freq_count=readout.size,
            param_names=input_names,
            param_types=input_kinds,
            param_count=len(names),
            name=document.get("name", "main").encode(),
            slot_count=document.get("slot_count", 0),
        )
        context = ptr()
        self.call("context_acquire", C.byref(context))
        try:
            with self.module(
                "module_build_packed", context, words, len(words), C.byref(inputs)
            ) as handle:
                yield handle
        finally:
            self.library.cqp_context_release(context)

    @contextmanager
    def schedule(self, module, floats, integers, settings, *, place):
        args = float_span(floats), int_span(integers)
        method = "module_specialize"
        if place:
            placement = sized(
                Placement,
                carriers=int_span(settings["carriers"]),
                drive_frequencies_hz=float_span(settings["drive_frequencies_hz"]),
                readout_frequencies_hz=float_span(settings["readout_frequencies_hz"]),
            )
            method = "module_specialize_placed"
            args = (*args, C.byref(placement))
        with self.module(method, module, *args) as concrete:
            options = sized(
                ScheduleOptions,
                policy=settings["schedule"].encode(),
                max_drives=settings["max_drives"],
                max_readouts=settings["max_readouts"],
                readout_latency=settings["readout_latency_cycles"],
                switch_penalty=settings["switch_penalty_cycles"],
            )
            self.call("module_schedule", concrete, C.byref(options))
            self.call("module_check_program_limits", concrete, settings["readout_latency_cycles"])
            yield concrete

    def output(self, method, module, *args):
        buffer = Buffer()
        self.call(method, module, *args, C.byref(buffer))
        try:
            return C.string_at(buffer.data, buffer.size)
        finally:
            self.library.cqp_buffer_free(buffer)

    def duration_cycles(self, module):
        duration = i64()
        self.call("module_duration_cycles", module, C.byref(duration))
        return duration.value

    def events(self, module, clock_ghz):
        duration = self.duration_cycles(module)
        table = sized(EventTable)
        self.call("module_events", module, 128, C.byref(table))
        try:
            strings = C.string_at(table.strings.bytes, table.strings.byte_count)
            names = [
                strings[offset:].split(b"\0", 1)[0].decode("utf-8", "replace")
                for offset in table.strings.offsets[: table.strings.count]
            ]
            rows = []
            for i in range(table.count):
                present = table.present[i]
                kind = table.nodes[i]
                row = {
                    "id": i,
                    "operation": names[table.names[i]],
                    "node": ("timed", "loop", "call")[kind],
                    "line": None if table.lines[i] < 0 else table.lines[i],
                    "qudit": table.qudits[i] if present & 1 else None,
                    "start_cycles": table.starts[i] if present & 2 else None,
                    "duration_cycles": table.durations[i] if present & 4 else None,
                    "start_ns": table.starts[i] / clock_ghz if present & 2 else None,
                    "duration_ns": table.durations[i] / clock_ghz if present & 4 else None,
                }
                if kind != 0:
                    row["subtree_end"] = table.subtree_ends[i]
                if kind == 1:
                    row["trips"] = table.trips[i]
                    indices = range(table.shift_offsets[i], table.shift_offsets[i + 1])
                    row["shifts_cycles"] = [
                        table.shifts[j] if table.shift_present[j] else None for j in indices
                    ]
                rows.append(row)
            result = {
                "clock_ghz": clock_ghz,
                "duration_cycles": duration,
                "duration_ns": duration / clock_ghz,
                "layout": ("flat", "loops", "calls")[table.layout],
                "events": rows,
                "root_end": table.root_end,
                "definitions": [
                    {"name": names[item.name], "begin": item.begin, "end": item.end}
                    for item in table.definitions[: table.definition_count]
                ],
            }
        finally:
            self.library.cqp_buffer_free(table.storage)
        places = self.line_places(module)
        if any(place > 0 for place in places):
            result["line_places"] = places
        return result

    def line_places(self, module):
        if not self.has_line_places:
            return []
        data = self.output("module_line_places", module)
        count, remainder = divmod(len(data), C.sizeof(i64))
        if remainder:
            raise ValueError("Native line places are not a complete array of 64-bit integers")
        return list((i64 * count).from_buffer_copy(data))

    def motion_schedule(self, module, clock_ghz):
        table = sized(SiteTable)
        try:
            self.call("module_site_tree", module, C.byref(table))
            rows = _storage_view(table.storage, table.rows, SiteRow, table.row_count)
            lines = _storage_view(table.storage, table.lines, SiteLine, table.line_count)
            operands = _storage_view(table.storage, table.operands.data, i64, table.operands.size)
            shifts = _storage_view(table.storage, table.shifts.data, i64, table.shifts.size)
            present = _storage_view(table.storage, table.shift_present, u8, table.shifts.size)
            names = bytes(
                _storage_view(table.storage, table.strings.bytes, u8, table.strings.byte_count)
            )
            name_offsets = _storage_view(
                table.storage, table.strings.offsets, size, table.strings.count
            )
            parents = []
            moves = []
            waits = []
            index = 0
            while index < len(rows):
                row = rows[index]
                while parents and parents[-1].subtree_end <= index:
                    parents.pop()
                if row.kind in (SITE_LOOP, SITE_BRANCH):
                    if not index < row.subtree_end <= len(rows):
                        raise ValueError("Native site range is outside the site tree.")
                    if row.kind == SITE_LOOP and row.trips == 0:
                        index = row.subtree_end
                        continue
                    parents.append(row)
                elif row.kind == SITE_MOVE:
                    moves.append(
                        self.motion_event(
                            row, index, parents, lines, operands, shifts, present, clock_ghz
                        )
                    )
                elif (
                    row.kind == SITE_TIMED
                    and 0 <= row.line < len(lines)
                    and lines[row.line].role == SITE_MOVE_LINE
                    and names.startswith(b"wait\0", name_offsets[row.operation])
                ):
                    waits.append(
                        self.motion_event(
                            row, index, parents, lines, operands, shifts, present, clock_ghz
                        )
                    )
                index += 1
            return moves, waits
        finally:
            self.library.cqp_buffer_free(table.storage)

    @staticmethod
    def motion_event(row, index, parents, lines, operands, shifts, present, clock_ghz):
        def columns(span):
            if span.begin + span.count > len(operands):
                raise ValueError("Native move operands are outside the site tree.")
            return [
                value if value >= 0 else None
                for value in operands[span.begin : span.begin + span.count]
            ]

        context = []
        shift_index = row.shifts.begin
        shift_end = shift_index + row.shifts.count
        if shift_end > len(shifts):
            raise ValueError("Native move loop shifts are outside the site tree.")
        for parent in parents:
            if parent.kind == SITE_LOOP:
                shift = (
                    shifts[shift_index]
                    if shift_index < shift_end and present[shift_index]
                    else None
                )
                context.append({"kind": "loop", "trips": parent.trips, "shift_cycles": shift})
                shift_index += 1
            else:
                context.append(
                    {"kind": "branch", "arm": "then" if index < parent.body_end else "else"}
                )
        if row.line >= len(lines):
            raise ValueError("Native move line is outside the site tree.")
        line = lines[row.line].carrier if row.line >= 0 else -1
        start = row.start if row.flags & 2 else None
        duration = row.duration if row.flags & 4 else None
        move = row.kind == SITE_MOVE
        event = {
            "operation": "move" if move else "wait",
            "kind": "move" if move else "timed",
            "line": line if line >= 0 else None,
            "channel": f"motion line {line}" if line >= 0 else "motion",
            "start_cycles": start,
            "duration_cycles": duration,
            "start_ns": start / clock_ghz if start is not None else None,
            "duration_ns": duration / clock_ghz if duration is not None else None,
            "context": context,
        }
        if move:
            starts = columns(row.from_sites)
            destinations = columns(row.to_sites)
            event["moves"] = [
                {
                    "carrier": carrier,
                    "from": starts[i] if i < len(starts) else None,
                    "to": destinations[i] if i < len(destinations) else None,
                }
                for i, carrier in enumerate(columns(row.operands))
            ]
        else:
            event.update(id=f"motion-wait-{index}", node="motion", qudit=None)
        return event

    def acquisition_windows(self, module):
        if not self.has_acquisition_windows:
            return []
        table = sized(AcquisitionWindowTable)
        try:
            self.call("module_acquisition_windows", module, C.byref(table))
            rows = _storage_view(
                table.storage, table.windows, AcquisitionWindow, table.window_count
            )
            rounds = _storage_view(table.storage, table.rounds, AcquisitionRound, table.round_count)
            windows = []
            for window in rows:
                begin, count = window.rounds.begin, window.rounds.count
                if begin + count > table.round_count:
                    raise ValueError("Native acquisition loop range is outside the table")
                windows.append(
                    {
                        "qudit": window.qudit if window.qudit >= 0 else None,
                        "end_cycles": window.end,
                        "rounds": [
                            {
                                "trips": item.trips,
                                "shift_cycles": item.shift if item.has_shift else None,
                            }
                            for item in rounds[begin : begin + count]
                        ],
                    }
                )
            return windows
        finally:
            self.library.cqp_buffer_free(table.storage)

    def next_measurement(self, module, path):
        entries = (SpanInt * len(path))(*(int_span(entry) for entry in path))
        stop = sized(MeasurementStop)
        self.call("module_next_measurement", module, entries, len(entries), C.byref(stop))
        try:
            if not stop.found:
                return None
            return {
                "index": stop.index,
                "iteration": tuple(stop.iteration.data[: stop.iteration.size]),
                "readout": stop.kernel_number,
                "kernel_iteration": tuple(stop.kernel_iteration.data[: stop.kernel_iteration.size]),
                "qudit": stop.qudit,
                "start_ns": stop.start_ns,
                "end_ns": stop.end_ns,
            }
        finally:
            self.library.cqp_buffer_free(stop.storage)

    def expectation_stops(self, module):
        if not self.has_expectation_stops:
            raise ValueError("The selected Pulse C ABI does not expose expectation checkpoints.")
        table = sized(ExpectationStopTable)
        try:
            self.call("module_expectation_stops", module, C.byref(table))
            if not math.isfinite(table.clock_ghz) or table.clock_ghz <= 0:
                raise ValueError(
                    "The native expectation table needs a positive finite program clock."
                )
            stops = []
            for row in _storage_view(table.storage, table.stops, ExpectationStop, table.count):
                name = bytes(
                    _storage_view(table.storage, row.operator_name, u8, row.operator_name_size)
                )
                qudits = tuple(_storage_view(table.storage, row.qudits.data, i64, row.qudits.size))
                stops.append(
                    {
                        "number": row.number,
                        "name": name.decode("utf-8"),
                        "qudits": qudits,
                        "start_cycles": row.start_cycles,
                        "readouts_before": row.readouts_before,
                    }
                )
            return table.clock_ghz, stops
        finally:
            self.library.cqp_buffer_free(table.storage)

    def evolve(
        self,
        module,
        settings,
        duration_ns,
        *,
        path=(),
        window=None,
        initial=None,
        bounded_classical=False,
    ):
        if bounded_classical:
            if window is None:
                raise ValueError(
                    "Bounded classical evolution requires a concrete simulation window."
                )
            if not hasattr(self.library, "cqp_module_next_classical_call"):
                raise ValueError(
                    "The selected Pulse C ABI does not support bounded classical evolution."
                )
        options = sized(CpuOptions, version=1)
        for field in ("modes", "level_counts"):
            setattr(options, field, int_span(settings[field]))
        for field in (
            "anharmonicity_hz",
            "t1_ns",
            "t2_ns",
            "drive_scale_rad_per_ns",
            "thermal_populations",
            "qudit_frequency_hz",
        ):
            setattr(options, field, float_span(settings[field]))
        configure_couplings(options, settings)
        spectra = settings.get("qudit_spectra", [])
        if not isinstance(spectra, list):
            raise ValueError("qudit_spectra must be an array of spectral records.")
        if spectra:
            if self.version[1] < self.SPECTRA_MINOR:
                raise ValueError("Simulating imported spectra requires CUDA-Q Pulse C ABI 0.59.")
            options.qudit_spectra = float_span(
                [native_number(value, "qudit_spectra") for value in spectra]
            )
        if options.two_photon_coupling_count and not options.exchange_coupling_count:
            # PulseToQOp visits operator terms alongside exchange metadata.
            source = self.output("module_print", module, 0)
            header = next(
                (line for line in source.splitlines() if line.startswith(b"module ")), b""
            )
            if not (
                b"pulse.coupling_pairs = array<i64" in header
                and b"pulse.coupling_strength_hz = array<f64" in header
            ):
                raise ValueError(
                    "Two-photon simulation needs exchange metadata on this Pulse C ABI. "
                    "Add empty pulse.coupling_pairs and pulse.coupling_strength_hz arrays "
                    "to a module with no exchange couplings."
                )
        if initial is None:
            options.initial_density = thermal_density(
                settings["level_counts"],
                settings["modes"],
                settings["thermal_populations"],
            )
        else:
            options.initial_density = SpanComplex(initial, len(initial))
        if window is not None:
            options.window = C.pointer(CpuWindow(*window))
            options.bounded_classical_window = int(bool(bounded_classical))
        if path:
            entries = (SpanInt * len(path))(*(int_span(entry) for entry in path))
            options.path = entries
            options.path_count = len(entries)
        if settings["dt_ns"]:
            options.step_count = max(1, math.ceil(duration_ns / settings["dt_ns"]))
        result = (Complex * (81 * 81))()
        dimension = size()
        self.call(
            "module_simulate_cpu", module, C.byref(options), result, len(result), C.byref(dimension)
        )
        return (Complex * (dimension.value**2)).from_buffer_copy(result), dimension.value

    def simulate(self, module, settings, duration_ns):
        result, dimension = self.evolve(module, settings, duration_ns)
        return [result[i * (dimension + 1)].real for i in range(dimension)]

    def controller_bytes(self, module, settings, target, controller=None):
        rate = settings.get("sample_rate_ghz")
        options = sized(
            ExportOptions,
            quantum_system=target.encode(),
            schedule=settings["schedule"].encode(),
            qudits=int_span(settings["carriers"]),
            drive_frequencies_hz=float_span(settings["drive_frequencies_hz"]),
            readout_frequencies_hz=float_span(settings["readout_frequencies_hz"]),
            readout_depletion_ns=float_span(settings.get("readout_depletion_ns", [])),
            sample=int(rate is not None),
            sample_rate_ghz=rate or 0,
        )
        if settings.get("controller_version", 1) == 2:
            if not self.has_controller_v2:
                raise ValueError("The selected Pulse C ABI does not expose controller format /2.")
            if controller not in (None, 0):
                raise ValueError("Controller format /2 takes controller index 0.")
            if settings.get("controller_profile_metadata"):
                raise ValueError(
                    "Use the Python controller exporter for format /2 with attached "
                    "controller metadata."
                )
            output = Buffer()
            try:
                self.call("export_controller_v2", module, C.byref(options), C.byref(output), None)
                return C.string_at(output.data, output.size)
            finally:
                self.library.cqp_buffer_free(output)
        selector = -1 if controller is None else controller
        return self.output("export_controller_v1", module, C.byref(options), selector)

    def controller(self, module, settings, target, controller=None):
        return json.loads(self.controller_bytes(module, settings, target, controller))
