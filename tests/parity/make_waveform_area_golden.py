# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export Python's waveform area sweeps and the four Operations examples for Rust."""

import json
import math
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.ops import cosine, gaussian_square, square, tanh_ramp
from cudaq_pulse.ops import gaussian as gaussian_shape
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit, TransmonModel

GOLDEN = Path(__file__).with_name("waveform_area.json")


@pulse.kernel
def rabi(q, area: float):
    d = get_drive_line(q)
    drive(d, gaussian(40 * pulse.ns, area=area, tone=d.tone))


@pulse.kernel
def rabi_length(q, area: float):
    d = get_drive_line(q)
    drive(d, gaussian(amplitude=0.05, area=area, tone=d.tone))


@pulse.kernel
def pi_pulses(q):
    d = get_drive_line(q)
    drive(d, gaussian(40 * pulse.ns, area=math.pi, tone=d.tone))
    drive(d, gaussian(amplitude=0.2, area=math.pi, tone=d.tone))
    drive(d, gaussian(area=math.pi, tone=d.tone))
    drive(d, drag(area=math.pi, tone=d.tones[(1, 2)]), tone=d.tones[(1, 2)])


@pulse.kernel
def rabi_auto(q, area: float):
    d = get_drive_line(q)
    drive(d, gaussian(area=area, tone=d.tone))


def automatic_limits():
    """Exercise the bandwidth floor and controller limit with the same compiled kernel."""
    areas = [-math.pi, 0.0, math.pi / 4, math.pi]
    cases = []
    for alpha in (-2e8, None):
        source = inline_system(1.03)
        source["qudits"][0]["anharmonicity_hz"] = alpha
        source["model"]["levels"] = {"0": 2}
        source["control_system"] = {"controllers": [{"clock_ghz": 2.0, "max_amplitude": 0.05}]}
        system = pulse.QuantumSystem.from_dict(source)
        compiled = pulse.compile(rabi_auto, quantum_system=system)
        solved = []
        for area in areas:
            (event,) = compiled.lower(system.qudits[0], area).export_to_controller()["events"]
            params = event["waveform"]["params"]
            solved.append({**params, "duration": int(params["duration"])})
        assert compiled.cache_info().compiled == 1
        cases.append({"system": source, "solved": solved})
    return {"areas": areas, "cases": cases}


def operations():
    """Capture timing, transition carriers and waveform parameters in the Operations guide."""
    system = pulse.quantum_system("transmon_surface17")
    target = system.qudits[0]
    events = pi_pulses.lower(target).export_to_controller()["events"]
    return {
        "events": [
            {
                key: event[key]
                for key in (
                    "start_cycles",
                    "duration_cycles",
                    "frequency_hz",
                    "phase_rad",
                    "waveform",
                )
            }
            for event in events
        ],
        "calibrated_x_amplitude": target.get_calibration(pulse.gates.X).amplitude,
    }


def linear_envelopes():
    source = inline_system(1.03)
    source["control_system"] = {"controllers": [{"clock_ghz": 2.0, "max_amplitude": 0.05}]}
    system = pulse.QuantumSystem.from_dict(source)
    carrier = system.qudits[0]
    areas = [-1.0, 0.0, 0.03125, 1.0]

    def kernels(shape):
        @pulse.kernel
        def fixed(q, area: float):
            d = get_drive_line(q)
            drive(d, shape(40 * pulse.ns, area=area, tone=d.tone))

        @pulse.kernel
        def under_ceiling(q, area: float):
            d = get_drive_line(q)
            drive(d, shape(amplitude=0.025, area=area, tone=d.tone))

        @pulse.kernel
        def automatic(q, area: float):
            d = get_drive_line(q)
            drive(d, shape(area=area, tone=d.tone))

        return (("fixed", fixed), ("ceiling", under_ceiling), ("auto", automatic))

    families = {}
    for shape in (square, cosine, tanh_ramp, gaussian_square):
        modes = {}
        for name, kernel in kernels(shape):
            compiled = pulse.compile(kernel, quantum_system=system)
            solved = []
            for area in areas:
                (event,) = compiled.lower(carrier, area).export_to_controller()["events"]
                waveform = event["waveform"]
                assert waveform["shape"] == shape.__name__
                solved.append(waveform["params"])
            modes[name] = solved
        families[shape.__name__] = modes
    return {"system": source, "areas": areas, "families": families}


def explicit_gaussian_square_shapes():
    source = inline_system(1.03)
    system = pulse.QuantumSystem.from_dict(source)
    carrier = system.qudits[0]

    @pulse.kernel
    def shaped(q, area: float, duration, sigma, width):
        d = get_drive_line(q)
        drive(d, gaussian_square(duration, sigma=sigma, width=width, area=area, tone=d.tone))

    compiled = pulse.compile(shaped, quantum_system=system)
    cases = []
    for duration, sigma, width in ((80, 8.25, 28), (101, 4.5, 39), (40, 9.5, 0)):
        for area in (-1.0, 0.0, 0.03125, 1.0):
            scheduled = compiled.lower(carrier, area, duration, sigma, width)
            (event,) = scheduled.export_to_controller()["events"]
            waveform = event["waveform"]
            assert waveform["shape"] == "gaussian_square"
            cases.append(
                {
                    "duration": duration,
                    "sigma": sigma,
                    "width": width,
                    "area": area,
                    "params": waveform["params"],
                }
            )
    return {"system": source, "cases": cases}


def gaussian_square_sigma_solves():
    @pulse.kernel
    def shaped(q, area: float, sigma, duration, peak):
        d = get_drive_line(q)
        drive(d, gaussian_square(duration, amplitude=peak, sigma=sigma, area=area, tone=d.tone))

    cases = []
    areas = [-math.pi, 0.0, math.pi / 4, math.pi]
    for alpha, controller_peak, sigma, duration, peak in (
        (-2e8, None, 2.25, 11, None),
        (-2e8, 0.075, 2.25, None, 0.025),
        (-2e8, 0.075, 20.0, None, None),
        (-2e8, None, 20.0, None, None),
        (None, 0.075, 2.25, None, None),
        (None, None, 2.25, None, 0.025),
    ):
        source = inline_system(1.03)
        source["model"]["levels"] = {"0": 2}
        source["qudits"][0]["anharmonicity_hz"] = alpha
        if controller_peak is not None:
            source["control_system"] = {
                "controllers": [{"clock_ghz": 2.0, "max_amplitude": controller_peak}]
            }
        system = pulse.QuantumSystem.from_dict(source)
        compiled = pulse.compile(shaped, quantum_system=system)
        params = []
        for area in areas:
            (event,) = compiled.lower(
                system.qudits[0], area, sigma, duration, peak
            ).export_to_controller()["events"]
            assert event["waveform"]["shape"] == "gaussian_square"
            params.append(event["waveform"]["params"])
        assert compiled.cache_info().compiled == 1
        cases.append(
            {
                "system": source,
                "sigma": sigma,
                "duration": duration,
                "peak": peak,
                "params": params,
            }
        )
    return {"areas": areas, "cases": cases}


def nonlinear_area_solves():
    class Saturating(Drive):
        __slots__ = ()

        def rabi_rate_rad_per_ns(self, amplitude, qudit, transition=(0, 1)):
            assert qudit.index == 0
            return math.tanh(amplitude) * (2.0 if transition == (1, 2) else 1.0)

    controller = pulse.Controller(clock_ghz=2.0, max_amplitude=0.5)
    system = pulse.quantum_system(
        name="saturating_drive",
        qudits={0: PhysicalQudit(0, 5e9, 0.0, 0.0, anharmonicity_hz=-2e8, drive=Saturating())},
        model=TransmonModel(levels={0: 3}),
    )
    source = inline_system(1.03)
    source["model"]["levels"] = {"0": 3}
    source["control_system"] = {"controllers": [{"clock_ghz": 2.0, "max_amplitude": 0.5}]}

    def for_shape(shape):
        @pulse.kernel
        def shaped(q, area, duration, peak, sigma):
            d = get_drive_line(q)
            if sigma is None:
                drive(d, shape(duration, amplitude=peak, area=area, tone=d.tone))
            else:
                drive(d, shape(duration, amplitude=peak, sigma=sigma, area=area, tone=d.tone))

        return shaped

    @pulse.kernel
    def shaped_drag(q, area, duration, peak, sigma):
        d = get_drive_line(q)
        tone = d.tones[(1, 2)]
        beta = -3.25 if sigma is not None else None
        waveform = drag(duration, amplitude=peak, sigma=sigma, beta=beta, area=area, tone=tone)
        drive(d, waveform, tone=tone)

    @pulse.kernel
    def runtime(q, area: float):
        d = get_drive_line(q)
        drive(d, gaussian(48, area=area, tone=d.tone))

    @pulse.kernel
    def retarget(q):
        d = get_drive_line(q)
        drive(d, gaussian(48, area=2.0, tone=d.tone), tone=d.tones[(1, 2)])

    for kernel, args, message in (
        (runtime, (2.0,), "the area is a runtime value"),
        (retarget, (), "cannot be made again there"),
    ):
        compiled = pulse.compile(kernel, quantum_system=system, control_system=controller)
        try:
            compiled.lower(system.qudits[0], *args)
        except pulse.CompilationError as error:
            assert message in str(error), error
        else:
            raise AssertionError("a nonlinear area refusal unexpectedly compiled")

    cases = []
    for shape, duration, peak, sigma in (
        ("square", 48, None, None),
        ("square", None, 0.3, None),
        ("cosine", None, None, None),
        ("gaussian", 48, None, None),
        ("gaussian", None, 0.4, 16.5),
        ("tanh_ramp", 48, None, 12.0),
        ("gaussian_square", None, 0.35, 4.0),
        ("gaussian_square", None, None, 20.0),
        ("drag", 48, None, 12.0),
        ("drag", None, None, None),
    ):
        waveform_fn = {
            "square": square,
            "cosine": cosine,
            "gaussian": gaussian_shape,
            "tanh_ramp": tanh_ramp,
            "gaussian_square": gaussian_square,
        }.get(shape)
        kernel = shaped_drag if waveform_fn is None else for_shape(waveform_fn)
        compiled = pulse.compile(kernel, quantum_system=system, control_system=controller)
        for area in (-2.0, 0.0, 2.0):
            (event,) = compiled.lower(
                system.qudits[0], area, duration, peak, sigma
            ).export_to_controller()["events"]
            assert event["waveform"]["shape"] == shape
            cases.append(
                {
                    "shape": shape,
                    "area": area,
                    "duration": duration,
                    "peak": peak,
                    "sigma": sigma,
                    "params": event["waveform"]["params"],
                    "frequency_hz": event["frequency_hz"],
                    "duration_cycles": event["duration_cycles"],
                }
            )
    return {"system": source, "cases": cases}


def explicit_area_shapes():
    system = pulse.quantum_system("transmon_surface17")
    carrier = system.qudits[0]

    def kernel_for(shape):
        @pulse.kernel
        def shaped(q, area: float, duration, sigma):
            d = get_drive_line(q)
            drive(d, shape(duration, sigma=sigma, area=area, tone=d.tone))

        return shaped

    @pulse.kernel
    def shaped_drag(q, area: float, duration, sigma, beta):
        d = get_drive_line(q)
        tone = d.tones[(1, 2)]
        drive(d, drag(duration, sigma=sigma, beta=beta, area=area, tone=tone), tone=tone)

    cases = []
    for name, kernel in (
        ("gaussian", kernel_for(gaussian_shape)),
        ("tanh_ramp", kernel_for(tanh_ramp)),
        ("drag", shaped_drag),
    ):
        compiled = pulse.compile(kernel, quantum_system=system)
        for duration, sigma, beta in ((80, 8.25, 0.0), (101, 16.5, -5.75)):
            shape = (duration, sigma, beta) if name == "drag" else (duration, sigma)
            for area in (-1.0, 0.0, 0.03125, 1.0):
                result = compiled.lower(carrier, area, *shape).export_to_controller()
                (event,) = result["events"]
                waveform = event["waveform"]
                assert waveform["shape"] == name
                cases.append(
                    {
                        "shape": name,
                        "duration": duration,
                        "sigma": sigma,
                        "beta": beta if name == "drag" else None,
                        "area": area,
                        "frequency_hz": event["frequency_hz"],
                        "params": waveform["params"],
                    }
                )
    return cases


def explicit_sigma_solves():
    source = inline_system(1.03)
    source["model"]["levels"] = {"0": 3}
    source["control_system"] = {"controllers": [{"clock_ghz": 2.0, "max_amplitude": 0.075}]}
    system = pulse.QuantumSystem.from_dict(source)
    carrier = system.qudits[0]

    def kernel_for(shape):
        @pulse.kernel
        def solved(q, area, peak, sigma):
            d = get_drive_line(q)
            drive(d, shape(amplitude=peak, sigma=sigma, area=area, tone=d.tone))

        return solved

    @pulse.kernel
    def solved_drag(q, area, peak, sigma):
        d = get_drive_line(q)
        tone = d.tones[(1, 2)]
        drive(d, drag(amplitude=peak, sigma=sigma, beta=-3.25, area=area, tone=tone), tone=tone)

    cases = []
    for name, kernel in (
        ("gaussian", kernel_for(gaussian_shape)),
        ("tanh_ramp", kernel_for(tanh_ramp)),
        ("drag", solved_drag),
    ):
        compiled = pulse.compile(kernel, quantum_system=system)
        for peak in (0.075, None):
            for area in (-1.0, 0.0, 0.5):
                (event,) = compiled.lower(carrier, area, peak, 16.5).export_to_controller()[
                    "events"
                ]
                waveform = event["waveform"]
                assert waveform["shape"] == name
                cases.append(
                    {
                        "shape": name,
                        "peak": peak,
                        "area": area,
                        "frequency_hz": event["frequency_hz"],
                        "params": waveform["params"],
                    }
                )
    return {"system": source, "cases": cases}


def custom_area_sweeps():
    def triangular(t):
        return 1.0 - abs(t - 2.0) / 2.0

    @pulse.kernel
    def function(q, area: float):
        d = get_drive_line(q)
        drive(d, custom(4, triangular, area=area, tone=d.tone))

    @pulse.kernel
    def samples(q, area: float, data, rate):
        d = get_drive_line(q)
        drive(d, custom_samples(data, rate, area=area, tone=d.tone))

    systems = []
    for numerator, denominator in ((1, 1), (2, 1), (1, 2)):
        source = inline_system(1.03)
        rate = 2.0 * numerator / denominator
        source["control_system"] = {"controllers": [{"clock_ghz": 2.0, "sample_rate_ghz": rate}]}
        system = pulse.QuantumSystem.from_dict(source)
        carrier = system.qudits[0]
        data = [
            (-0.125, 0.5, 0.5, 0.25)[index % 4] for index in range(4 * numerator // denominator)
        ]
        compiled_function = pulse.compile(function, quantum_system=system)
        compiled_samples = pulse.compile(samples, quantum_system=system)
        cases = []
        for area in (-1.0, 0.0, 0.03125, 1.0):
            outcomes = (
                ("function", compiled_function.lower(carrier, area)),
                ("samples", compiled_samples.lower(carrier, area, data, rate)),
            )
            for name, scheduled in outcomes:
                (event,) = scheduled.export_to_controller()["events"]
                assert event["duration_cycles"] == 4
                cases.append({"kind": name, "area": area, "waveform": event["waveform"]})
        systems.append(
            {"system": source, "ratio": [numerator, denominator], "data": data, "cases": cases}
        )
    return systems


def fixture():
    """Sweep signed areas on the preset, an explicitly tuned drive, and a calibrated drive."""
    areas = [-math.pi + 2.0 * math.pi * k / 50.0 for k in range(51)]
    length_areas = [math.pi * k / 4 for k in range(-4, 5)]
    cases = []
    for source in (
        {"name": "transmon_surface17"},
        inline_system(1.03),
        inline_system(None),
    ):
        system = pulse.QuantumSystem.from_dict(source)
        compiled = pulse.compile(rabi, quantum_system=system)
        amplitudes = []
        for area in areas:
            (event,) = compiled.lower(system.qudits[0], area).export_to_controller()["events"]
            assert event["start_cycles"] == 0
            waveform = event["waveform"]
            assert waveform["shape"] == "gaussian"
            params = waveform["params"]
            assert (params["duration"], params["sigma"]) == (80, 20)
            amplitudes.append(params["amplitude"])
        assert compiled.cache_info().compiled == 1
        length_compiled = pulse.compile(rabi_length, quantum_system=system)
        solved = []
        for area in length_areas:
            (event,) = length_compiled.lower(system.qudits[0], area).export_to_controller()[
                "events"
            ]
            params = event["waveform"]["params"]
            solved.append(
                {
                    "duration": int(params["duration"]),
                    "amplitude": params["amplitude"],
                    "sigma": params["sigma"],
                }
            )
        assert length_compiled.cache_info().compiled == 1
        cases.append({"system": source, "amplitudes": amplitudes, "solved": solved})
    return {
        "areas": areas,
        "length_areas": length_areas,
        "cases": cases,
        "operations": operations(),
        "automatic_limits": automatic_limits(),
        "linear_envelopes": linear_envelopes(),
        "explicit_gaussian_square_shapes": explicit_gaussian_square_shapes(),
        "explicit_area_shapes": explicit_area_shapes(),
        "explicit_sigma_solves": explicit_sigma_solves(),
        "gaussian_square_sigma_solves": gaussian_square_sigma_solves(),
        "nonlinear_area_solves": nonlinear_area_solves(),
        "custom_area_sweeps": custom_area_sweeps(),
    }


def inline_system(rate):
    return {
        "format": "cudaq-pulse.system/1",
        "name": "measured_drive" if rate is not None else "published_x",
        "clock_ghz": 2.0,
        "model": {"kind": "transmon"},
        "qudits": [
            {
                "index": 0,
                "frequency_hz": 5.0e9,
                "anharmonicity_hz": -2.0e8,
                "t1_us": 0.0,
                "t2_star_us": 0.0,
                "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": rate},
                "calibrations": [
                    {"gate": "x", "duration_ns": 40.0, "sigma_ns": 10.0, "amplitude": 0.2}
                ],
            }
        ],
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
