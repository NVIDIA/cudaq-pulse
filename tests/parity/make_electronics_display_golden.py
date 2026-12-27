# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python text for the Rust electronics P12 display test."""

import json
from pathlib import Path

from cudaq_pulse import electronics as e


def run():
    reference = e.Reference(0.125)
    sequencer = e.Sequencer(1, reference, issue_cycles=4)
    freestanding = e.Sequencer(1e16)
    dac = e.DAC(2, grid_samples=2, min_samples=8)
    adc = e.ADC(2, pipeline_ns=-0.0)
    tones = e.Tones(4)
    memory = e.Memory(128)
    discriminator = e.Discriminator(140)
    link = e.DigitalLink(10)
    fine_delay = e.FineDelay(1e-5, 1e16)
    output = e.Output(sequencer, (dac,), tones, memory, fine_delay)
    iq_output = e.Output(freestanding, (dac, e.DAC(4)), tones, memory)
    read = e.Input(sequencer, adc, discriminator, tones)
    cable = e.Cable(-0.0, 2, band_hz=(0, 1e20))
    attenuator = e.Attenuator(3)
    amplifier = e.Amplifier(7.5, delay_ns=2, band_hz=(1e9, 6e9))
    stage = e.Stage(3.5, -1)
    bounded_stage = e.Stage(3.5, -1, (1e9, 6e9))
    element = e.QuantumElement(17)
    cases = {
        "Reference": reference,
        "Reference with a decimal tie": e.Reference(float.fromhex("0x1.0000000000088p+46")),
        "Sequencer": sequencer,
        "Sequencer without reference": freestanding,
        "DAC": dac,
        "ADC": adc,
        "Tones": tones,
        "Memory": memory,
        "Discriminator": discriminator,
        "DigitalLink": link,
        "FineDelay": fine_delay,
        "Output": output,
        "Output with two DACs": iq_output,
        "Input": read,
        "Wire": e.Wire(read, sequencer, link),
        "Wire with alternative endpoints": e.Wire(discriminator, output),
        "Cable": cable,
        "Attenuator": attenuator,
        "Amplifier": amplifier,
        "Stage": stage,
        "Stage with band": bounded_stage,
        "Stage cable": cable,
        "Stage attenuator": attenuator,
        "Stage amplifier": amplifier,
        "QuantumElement": element,
        "Drive port": element.drive,
        "Readout port": element.readout,
        "Probe port": element.readout.probe,
        "Tone port": tones[2],
        "Drive line": e.Line(output, cable, attenuator, element.drive),
        "Probe line": e.Line(output, element.readout),
        "Return line": e.Line(element.readout, amplifier, read),
    }
    lines = {name: str(value) for name, value in cases.items()}
    Path(__file__).with_name("electronics_display.json").write_text(
        json.dumps(lines, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    run()
