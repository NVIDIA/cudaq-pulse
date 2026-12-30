# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile a narrowly scoped Pulse controller export with LabOne Q 26.10.1."""

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import groupby
from typing import Any

import cudaq_pulse as pulse
from cudaq_pulse.backends import IncompatibleBackendError
from cudaq_pulse.controller import FORMAT
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync
from laboneq.core.types.enums.section_timing_mode import (  # pyright: ignore[reportMissingImports]
    SectionTimingMode,
)
from laboneq.simple import (  # pyright: ignore[reportMissingImports]
    AcquisitionType,
    Calibration,
    DeviceSetup,
    Experiment,
    ModulationType,
    Oscillator,
    Session,
    SignalCalibration,
    pulse_library,
)

_PULSE_BOUNDARIES = {"PLAY_START", "PLAY_END", "ACQUIRE_START", "ACQUIRE_END"}


def _check_schedule(program: Mapping[str, Any], schedule: Mapping[str, Any]) -> None:
    """Reject a compiled artifact if the vendor schedule moves a shot boundary."""
    expected: Counter[tuple] = Counter()
    for event in program["events"]:
        kind = event["kind"]
        if kind not in ("readout", "drive"):
            continue
        start = event["start_cycles"]
        end = start + event["duration_cycles"]
        state = None
        if event["conditions"]:
            guard = event["conditions"][0]
            state = int(guard["arm"])
            expected["MATCH", f"m{guard['readouts'][0]}", True, start] += 1
        expected["PLAY_START", f"out_{event['line']}", state, start] += 1
        expected["PLAY_END", f"out_{event['line']}", state, end] += 1
        if kind == "readout":
            expected["ACQUIRE_START", f"in_{event['line']}", None, start] += 1
            expected["ACQUIRE_END", f"in_{event['line']}", None, end] += 1

    actual: Counter[tuple] = Counter()
    shot_ends = []
    for event in schedule["event_list"]:
        kind = event["event_type"]
        time_ns = round(event["time"] * 1e9, 6)
        if kind in _PULSE_BOUNDARIES:
            actual[kind, event["signal"], event.get("state"), time_ns] += 1
        elif kind == "SECTION_START" and "local" in event:
            actual["MATCH", event["handle"], event["local"], time_ns] += 1
        elif kind == "SECTION_END" and event.get("nesting_level") == 0:
            shot_ends.append(time_ns)
    end = max(event["start_cycles"] + event["duration_cycles"] for event in program["events"])
    if actual != expected or shot_ends != [end]:
        raise IncompatibleBackendError("LabOne Q changed pulse, acquisition, or feedback timing.")


@dataclass(frozen=True)
class SignalBinding:
    """Map a Pulse line to a vendor output, with an input for a readout line."""

    output: str
    local_oscillator_hz: float
    intermediate_frequency_hz: float
    acquire: str | None = None
    threshold: float | None = None

    @property
    def frequency_hz(self) -> float:
        return self.local_oscillator_hz + self.intermediate_frequency_hz


class LabOneQBackend:
    """Compile fixed square pulses and local one-bit feedback on an SHFQC."""

    name = "laboneq-reference"
    formats = (FORMAT,)

    def __init__(self, setup: DeviceSetup, bindings: Mapping[int, SignalBinding]):
        self.setup = setup
        self.bindings = dict(bindings)
        signals = [name for b in self.bindings.values() for name in (b.output, b.acquire) if name]
        if len(set(signals)) != len(signals):
            raise ValueError(
                "Assign distinct logical signals to Pulse lines and acquisition inputs."
            )

    def control_system(self) -> pulse.Controller:
        return pulse.Controller(
            clock_ghz=1.0,
            sample_rate_ghz=2.0,
            cycles_per_timestep=16,
            min_pulse_cycles=32,
            feedback_latency_cycles=2048,
            max_amplitude=1.0,
        )

    def _signals(self, experiment: Experiment) -> None:
        calibration = {}
        for line, binding in self.bindings.items():
            oscillator = Oscillator(
                frequency=binding.intermediate_frequency_hz, modulation_type=ModulationType.HARDWARE
            )
            lo = Oscillator(frequency=binding.local_oscillator_hz)
            experiment.add_signal(uid=f"out_{line}", connect_to=binding.output)
            calibration[f"out_{line}"] = SignalCalibration(
                oscillator=oscillator, local_oscillator=lo
            )
            if binding.acquire:
                experiment.add_signal(uid=f"in_{line}", connect_to=binding.acquire)
                calibration[f"in_{line}"] = SignalCalibration(
                    oscillator=oscillator, local_oscillator=lo, threshold=binding.threshold
                )
        experiment.set_calibration(Calibration(calibration_items=calibration))

    def _pulse(self, experiment: Experiment, event: Mapping[str, Any], length: float) -> None:
        line = event["line"]
        amplitude = complex(event["amplitude"]["re"], event["amplitude"]["im"])
        phase = math.atan2(amplitude.imag, amplitude.real) - event["phase_rad"]
        experiment.play(
            signal=f"out_{line}",
            pulse=pulse_library.const(length=length),
            amplitude=abs(amplitude),
            phase=phase,
        )
        if event["kind"] == "readout":
            experiment.acquire(
                signal=f"in_{line}",
                handle=f"m{event['index']}",
                kernel=pulse_library.const(length=length),
            )

    def build(self, exported: Mapping[str, Any], *, shots_count: int = 1) -> Experiment:
        """Translate an export into a vendor experiment without opening a connection."""
        if exported["format"] != FORMAT or exported["clock_ghz"] != 1.0:
            raise IncompatibleBackendError(
                "LabOne Q reference needs a 1 GHz flat controller export."
            )
        events = exported["events"]
        readouts: dict[int, int] = {}
        pulses = []
        extent = 0
        for event in sorted(events, key=lambda row: (row["start_cycles"], row["index"])):
            kind = event["kind"]
            start, duration = event["start_cycles"], event["duration_cycles"]
            if kind == "sync":
                continue
            if (
                kind not in ("wait", "drive", "readout")
                or "length" in event
                or event["iteration"]
                or event["segment"] != 0
            ):
                raise IncompatibleBackendError(
                    f"LabOne Q reference cannot translate event {event['index']}."
                )
            if type(start) is not int or type(duration) is not int or start % 16 or duration % 16:
                raise IncompatibleBackendError(
                    "Event timing must fall on the reference 16 ns grid."
                )
            extent = max(extent, start + duration)
            guards = event["conditions"]
            if kind == "wait" and not guards:
                continue
            binding = self.bindings.get(event["line"])
            if (
                binding is None
                or duration < 32
                or kind == "wait"
                or event["waveform"]["shape"] != "square"
                or "tone" in event
                or event["frequency_hz"] != binding.frequency_hz
                or (kind == "readout" and (binding.acquire is None or binding.threshold is None))
            ):
                raise IncompatibleBackendError(
                    f"Event {event['index']} needs a square, fixed-frequency pulse and a matching signal binding."
                )
            if guards and (
                kind != "drive"
                or len(guards) != 1
                or guards[0]["test"] != "is_set"
                or len(guards[0]["readouts"]) != 1
                or type(guards[0]["arm"]) is not bool
                or guards[0]["answers"]
                or readouts.get(guards[0]["readouts"][0], start) + 2048 > start
            ):
                raise IncompatibleBackendError(
                    "Only a local branch on one earlier readout bit is supported."
                )
            if kind == "readout":
                readouts[event["index"]] = start + duration
            pulses.append(event)
        if not pulses:
            raise IncompatibleBackendError("The reference needs at least one drive or readout.")

        experiment = Experiment(uid="cudaq_pulse")
        self._signals(experiment)
        previous = None
        end = 0
        strict = SectionTimingMode.STRICT

        def gap(length: int) -> None:
            nonlocal previous
            uid = f"gap_{previous or 'start'}"
            with experiment.section(uid=uid, play_after=previous, section_timing_mode=strict):
                experiment.delay(f"out_{pulses[0]['line']}", length * 1e-9)
            previous = uid

        with experiment.acquire_loop_rt(
            count=shots_count, acquisition_type=AcquisitionType.DISCRIMINATION
        ):
            for start, group in groupby(pulses, key=lambda event: event["start_cycles"]):
                slot = list(group)
                duration = slot[0]["duration_cycles"]
                if start < end or any(event["duration_cycles"] != duration for event in slot):
                    raise IncompatibleBackendError(
                        "The reference accepts parallel pulses only in equal slots."
                    )
                if start > end:
                    gap(start - end)
                uid = f"slot_{start}"
                if any(event["conditions"] for event in slot):
                    if len(slot) != 1 or not slot[0]["conditions"]:
                        raise IncompatibleBackendError(
                            "A branch slot must contain one conditional drive."
                        )
                    event = slot[0]
                    guard = event["conditions"][0]
                    with experiment.match(
                        uid=uid, handle=f"m{guard['readouts'][0]}", local=True, play_after=previous
                    ):
                        for state in (0, 1):
                            with experiment.case(state=state, section_timing_mode=strict):
                                if state == int(guard["arm"]):
                                    self._pulse(experiment, event, duration * 1e-9)
                                else:
                                    experiment.delay(f"out_{event['line']}", duration * 1e-9)
                else:
                    if len({event["line"] for event in slot}) != len(slot):
                        raise IncompatibleBackendError(
                            "Two pulses cannot use the same signal in one slot."
                        )
                    with experiment.section(
                        uid=uid, play_after=previous, section_timing_mode=strict
                    ):
                        for event in slot:
                            self._pulse(experiment, event, duration * 1e-9)
                previous, end = uid, start + duration
            if extent > end:
                gap(extent - end)
        return experiment

    def emit(self, program: Mapping[str, Any]):
        compiled = Session(device_setup=self.setup).compile(
            self.build(program), compiler_settings={"OUTPUT_EXTRAS": True}
        )
        _check_schedule(program, compiled.scheduled_experiment.schedule)
        return compiled

    def run(self, artifact, *, shots_count: int = 1):
        raise IncompatibleBackendError("The LabOne Q reference is a compile-only backend.")


def example():
    """Compile on a synthetic setup; no session connection is made."""
    setup = DeviceSetup.from_descriptor(
        """
instruments:
  SHFQC:
    - address: DEV12000
      uid: qc
connections:
  qc:
    - iq_signal: q0/drive
      ports: SGCHANNELS/0/OUTPUT
    - iq_signal: q0/measure
      ports: QACHANNELS/0/OUTPUT
    - acquire_signal: q0/acquire
      ports: QACHANNELS/0/INPUT
""",
        server_host="localhost",
        server_port=8004,
        setup_name="compile-only",
    )
    backend = LabOneQBackend(
        setup,
        {
            1: SignalBinding("/logical_signal_groups/q0/drive", 4.8e9, 200e6),
            0: SignalBinding(
                "/logical_signal_groups/q0/measure",
                6.8e9,
                200e6,
                "/logical_signal_groups/q0/acquire",
                0.0,
            ),
        },
    )
    from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit

    system = pulse.quantum_system(
        name="reference",
        qudits={0: PhysicalQudit(0, 5e9, 0.0, 0.0, readout=DispersiveReadout(frequency_hz=7e9))},
        control_system=pulse.ControlSystem(controllers=[backend.control_system()]),
    )

    @pulse.kernel
    def reset(qudit):
        measure, control = get_readout_line(qudit), get_drive_line(qudit)
        bit = readout(measure, square(256, 0.25))
        sync(measure, control)
        if bit:
            drive(control, square(64, 0.4))

    exported = reset.lower(system.qudits[0]).export_to_controller()
    compiled = backend.emit(exported)
    assert set(compiled.result_properties) == {"m0"}
    print("Compiled LabOne Q local active reset")
    return compiled


if __name__ == "__main__":
    example()
