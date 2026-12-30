# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Lab electronics JSON with the installed CUDA-Q Pulse bindings."""

import json
import unittest

from cudaq_pulse import electronics as pulse
from pulselab.electronics import build_system, describe_system


def instrument():
    def part(identifier, kind, **fields):
        return {"id": identifier, "kind": kind, "fields": fields}

    band = [1e9, 8e9]
    return {
        "version": 1,
        "parts": [
            part("control", "Sequencer", clock_ghz=0.5, reference="reference", issue_cycles=2),
            part("acquire", "Sequencer", clock_ghz=0.5, reference="reference", issue_cycles=2),
            part(
                "drive",
                "Output",
                sequencer="control",
                dacs=["i", "q"],
                tones="oscillators",
                memory="waveforms",
            ),
            part(
                "drive2",
                "Output",
                sequencer="control",
                dacs=["i"],
                tones="oscillators",
                memory="waveforms",
                fine_delay=None,
            ),
            part(
                "probe",
                "Output",
                sequencer="acquire",
                dacs=["probe-dac"],
                tones="oscillators",
                memory="probe-waveforms",
                fine_delay="fine",
            ),
            part(
                "sensor",
                "Input",
                sequencer="acquire",
                adc="adc",
                discriminator="decision",
                tones="oscillators",
            ),
            part("reference", "Reference", ghz=0.1),
            part("i", "DAC", rate_ghz=2, grid_samples=4, min_samples=8),
            part("q", "DAC", rate_ghz=2, grid_samples=4, min_samples=8),
            part("probe-dac", "DAC", rate_ghz=2),
            part("adc", "ADC", rate_ghz=2, pipeline_ns=4),
            part("oscillators", "Tones", count=4),
            part("waveforms", "Memory", samples=4096),
            part("probe-waveforms", "Memory", samples=2048),
            part("decision", "Discriminator", latency_ns=6),
            part("digital", "DigitalLink", latency_ns=8),
            part("fine", "FineDelay", step_ns=0.25, range_ns=1),
            part("filter", "Stage", delay_ns=2, gain_db=-1, band_hz=band),
            part("drive-cable", "Cable", delay_ns=18, loss_db=2, band_hz=band),
            part("probe-cable", "Cable", delay_ns=12),
            part("return-cable", "Cable", delay_ns=16),
            part("pad", "Attenuator", db=3, band_hz=band),
            part("gain", "Amplifier", gain_db=20, delay_ns=2, band_hz=band),
        ],
        "lines": [
            {
                "id": "drive0",
                "kind": "drive",
                "carrier": 0,
                "terminal": "drive",
                "stages": ["filter", "pad", "drive-cable"],
            },
            {
                "id": "drive1",
                "kind": "drive",
                "carrier": 1,
                "terminal": "drive2",
                "stages": ["filter", "drive-cable"],
            },
            {
                "id": "send",
                "kind": "probe",
                "carrier": 0,
                "terminal": "probe",
                "stages": ["probe-cable"],
            },
            {
                "id": "receive",
                "kind": "return",
                "carrier": 0,
                "terminal": "sensor",
                "stages": ["return-cable", "gain"],
            },
        ],
        "wires": [{"id": "feedback", "source": "sensor", "target": "control", "via": "digital"}],
        "measurements": [
            {"kind": "wire", "wire": "feedback", "ns": 60},
            {"kind": "round_trip", "carrier": 0, "ns": 36},
            {"kind": "probe", "carrier": 0, "ns": 16},
        ],
    }


class ElectronicsModelTest(unittest.TestCase):
    def test_derives_an_upstream_control_system_for_all_component_kinds(self):
        document = instrument()
        json_text = json.dumps(document, allow_nan=False)
        system = build_system(document)
        self.assertEqual(json.dumps(document, allow_nan=False), json_text)
        self.assertIsInstance(system, pulse.System)
        parts = system.parts
        self.assertEqual(list(parts), [part["id"] for part in document["parts"]])
        self.assertEqual(len({type(part) for part in parts.values()}), 15)
        self.assertIs(parts["control"].reference, parts["acquire"].reference)
        self.assertIs(parts["control"].reference, parts["reference"])
        self.assertIs(parts["drive"].memory, parts["drive2"].memory)
        self.assertIs(parts["drive"].dacs[0], parts["drive2"].dacs[0])
        self.assertIs(parts["probe"].tones, parts["sensor"].tones)
        self.assertIs(system.lines[0].stages[0], system.lines[1].stages[0])
        self.assertEqual(system.lines[0].gain_db, -6)
        self.assertEqual(parts["drive-cable"].band_hz, (1e9, 8e9))
        self.assertIs(system.wires[0].source, parts["sensor"])
        self.assertIs(system.wires[0].target, parts["control"])
        self.assertIs(system.wires[0].via, parts["digital"])
        self.assertEqual(system.measured[system.wires[0]], 60)
        self.assertEqual(system.measured[pulse.QuantumElement(0).readout], 36)
        self.assertEqual(system.measured[pulse.QuantumElement(0).readout.probe], 16)

        result = describe_system(system)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["control_system"], system.control_system.as_dict())
        drive, readout = result["control_system"]["controllers"]
        self.assertEqual(result["control_system"]["reference_clock_ghz"], 0.1)
        self.assertEqual(drive["cycles_per_timestep"], 2)
        self.assertEqual(drive["waveform_memory"], "shared")
        self.assertEqual(readout["feedback_latency_cycles"], 24)
        self.assertIn("sensor -> control via link 8 ns", result["graph"])
        self.assertIn("round trip of element 0: 36 ns", result["explanation"])
        self.assertIn("wire sensor -> control via link 8 ns: measured 60 ns", result["explanation"])

    def test_wire_endpoints_can_use_discriminator_and_output(self):
        document = instrument()
        document["wires"] = [{"id": "feedback", "source": "decision", "target": "drive"}]
        system = build_system(document)
        self.assertIs(system.wires[0].source, system.parts["decision"])
        self.assertIs(system.wires[0].target, system.parts["drive"])
        self.assertIsNone(system.wires[0].via)

    def test_a_drive_only_document_does_not_require_wires_or_measurements(self):
        document = instrument()
        document["lines"] = document["lines"][:2]
        del document["wires"], document["measurements"]
        system = build_system(document)
        self.assertEqual(len(system.control_system.controllers), 1)
        self.assertEqual(system.wires, ())
        self.assertEqual(dict(system.measured), {})

    def test_rejects_duplicate_missing_or_invalid_references(self):
        scenarios = (
            ("Duplicate ID 'control' in parts", lambda d: d["parts"].append(d["parts"][0])),
            ("Duplicate ID 'drive0' in lines", lambda d: d["lines"].append(d["lines"][0])),
            ("Duplicate ID 'feedback' in wires", lambda d: d["wires"].append(d["wires"][0])),
            ("unknown part 'removed'", lambda d: d["parts"][2]["fields"].update(memory="removed")),
            ("unknown part 'removed'", lambda d: d["lines"][0].update(terminal="removed")),
            ("unknown wire 'removed'", lambda d: d["measurements"][0].update(wire="removed")),
            ("same wire", lambda d: d["measurements"].append(d["measurements"][0])),
            ("nonempty printable ID", lambda d: d["parts"][0].update(id="\nshift")),
            (
                "Output.tones must be a Tones",
                lambda d: d["parts"][2]["fields"].update(tones="waveforms"),
            ),
        )
        for message, change in scenarios:
            with self.subTest(message):
                document = instrument()
                change(document)
                with self.assertRaisesRegex((TypeError, ValueError), message):
                    build_system(document)

    def test_detects_reference_cycles_before_constructing_parts(self):
        document = instrument()
        document["parts"][2]["fields"]["sequencer"] = "drive2"
        document["parts"][3]["fields"]["sequencer"] = "drive"
        with self.assertRaisesRegex(
            ValueError, "references form a cycle: drive -> drive2 -> drive"
        ):
            build_system(document)

    def test_rejects_non_json_values_and_invalid_fields(self):
        scenarios = (
            ("version must be 1", lambda d: d.update(version=True)),
            ("unknown fields filename", lambda d: d.update(filename="profile.json")),
            ("unknown kind", lambda d: d["parts"][2].update(kind="__import__")),
            (
                "unexpected keyword argument 'gain_db'",
                lambda d: d["parts"][18]["fields"].update(gain_db=4),
            ),
            ("dacs must be a JSON array", lambda d: d["parts"][2]["fields"].update(dacs="i")),
            ("stages must be a JSON array", lambda d: d["lines"][0].update(stages=("filter",))),
            ("carrier must be an integer", lambda d: d["lines"][0].update(carrier=True)),
            ("ns must be finite", lambda d: d["measurements"][0].update(ns=float("inf"))),
            ("ns must be a number", lambda d: d["measurements"][0].update(ns=None)),
            ("missing carrier", lambda d: d["measurements"][0].update(kind="probe")),
        )
        for message, change in scenarios:
            with self.subTest(message):
                document = instrument()
                change(document)
                with self.assertRaisesRegex((TypeError, ValueError), message):
                    build_system(document)

    def test_preserves_upstream_topology_and_measurement_validation(self):
        document = instrument()
        document["measurements"][0]["ns"] = 1
        with self.assertRaisesRegex(ValueError, "below.*its parts take"):
            build_system(document)

        document = instrument()
        document["lines"].pop()
        with self.assertRaisesRegex(ValueError, "no return line"):
            build_system(document)

        document = instrument()
        document["parts"][7]["fields"]["rate_ghz"] = 1e-300
        with self.assertRaises(ValueError):
            build_system(document)


if __name__ == "__main__":
    unittest.main()
