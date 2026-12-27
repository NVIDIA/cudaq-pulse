# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python System text with direct, nested, and measured parts."""

import json
from pathlib import Path

from cudaq_pulse import electronics as e


def run():
    clock = e.Reference(0.1)
    drive_clock = e.Sequencer(0.5, clock, 4)
    read_clock = e.Sequencer(0.5, clock, 4)
    read_tones = e.Tones(8)
    driver = e.Output(drive_clock, e.DAC(2), e.Tones(4), e.Memory(128))
    sender = e.Output(read_clock, e.DAC(2), read_tones, e.Memory(128))
    receiver = e.Input(read_clock, e.ADC(2, 60), e.Discriminator(140), read_tones)
    element = e.QuantumElement(0)

    def build(parts, drive, probe, read):
        return e.System(
            parts=parts,
            lines=[
                e.Line(drive, element.drive),
                e.Line(probe, e.Cable(8), element.readout),
                e.Line(element.readout, e.Cable(16), read),
            ],
            wires=[e.Wire(read, drive.sequencer, e.DigitalLink(10))],
        )

    class Instrument(e.Component):
        drive = driver
        probe = sender
        read = receiver

    class Cabinet(e.Component):
        instrument = Instrument()

    class Empty(e.Component):
        pass

    direct = build(
        {"reference": clock, "drive": driver, "probe": sender, "read": receiver},
        driver,
        sender,
        receiver,
    )
    cabinet = Cabinet()
    instrument = cabinet.instrument
    nested = build(
        {"lab's.cabinet": cabinet, "reference": clock, "placeholder": Empty()},
        instrument.drive,
        instrument.probe,
        instrument.read,
    )
    listed = build(
        {"instruments": [instrument]}, instrument.drive, instrument.probe, instrument.read
    )
    cases = {
        "direct": str(direct),
        "listed": str(listed),
        "nested": str(nested),
        "measured": str(nested.with_measured({element.readout.probe: 16.0})),
    }
    Path(__file__).with_name("electronics_system_display.json").write_text(
        json.dumps(cases, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    run()
