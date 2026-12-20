# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Readout crosstalk in simulation: the module attributes a system lowers for
# the simulator (runtime._attributes._target_attributes). The systems are
# those of the pytest. Replaces, from
# tests/runtime/test_readout_crosstalk_simulation.py:
#   test_a_system_without_crosstalk_lowers_no_crosstalk_attribute
#   test_a_resonator_at_offset_zero_is_not_at_the_tone

import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit, ReadoutCrosstalk
from cudaq_pulse.quantum_systems.base import Offset
from cudaq_pulse.runtime._attributes import _target_attributes

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.runtime.test_readout_crosstalk_simulation import CHI, D5, Z2, _quiet  # noqa: E402


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# A system without crosstalk writes the attributes empty, so that a module
# simulated before with crosstalk keeps none; an entry whose qudits are not
# both simulated lowers nothing.
qs = _quiet()
case("none", _target_attributes(qs._description, (D5, Z2), integrator="rk4"))
crossed = qs.replace(readout_crosstalk=[ReadoutCrosstalk(Z2, D5, CHI)])
case("crossed", _target_attributes(crossed._description, (D5, Z2), integrator="rk4"))
case("crossed_one_qudit", _target_attributes(crossed._description, (D5,), integrator="rk4"))

# CHECK-LABEL: // CASE: none{{$}}
# CHECK:       pulse.crosstalk_pairs = array<i64>, pulse.crosstalk_chi_hz = array<f64>, pulse.readout_resonators = array<f64>, pulse.quantum_system
# CHECK-LABEL: // CASE: crossed{{$}}
# CHECK:       pulse.crosstalk_pairs = array<i64: 14, 4, 2>
# CHECK-LABEL: // CASE: crossed_one_qudit{{$}}
# CHECK:       pulse.crosstalk_pairs = array<i64>, pulse.crosstalk_chi_hz = array<f64>, pulse.readout_resonators = array<f64>, pulse.quantum_system

# A resonator at offset zero is not at the tone: the values of
# pulse.readout_resonators ([qudit, chi, linewidth, f_r, given, photons at
# unit amplitude]), read as the pytest read them, one a line (a zero
# of either sign as 0.0).
readout = DispersiveReadout(
    frequency_hz=Offset(0.0), dispersive_shift_hz=-2.9e6, linewidth_hz=12.2e6
)
qudits = {i: PhysicalQudit(i, Offset(1.5e8 * i), 50.0, 30.0, readout=readout) for i in (0, 1)}
qs = pulse.quantum_system(name="offsets", qudits=qudits).replace(
    readout_crosstalk=[ReadoutCrosstalk(resonator_of=1, qudit=0, chi_hz=-20e3)]
)
text = _target_attributes(qs._description, (0, 1), integrator="rk4")
resonators = text.split("pulse.readout_resonators = array<f64: ")[1].split(">")[0]
case("offset_zero", "\n".join(repr(float(v) + 0.0) for v in resonators.split(", ")))

# CHECK-LABEL: // CASE: offset_zero{{$}}
# CHECK-NEXT:  {{^.+$}}
# CHECK-NEXT:  {{^.+$}}
# CHECK-NEXT:  {{^.+$}}
# CHECK-NEXT:  {{^}}0.0{{$}}
# CHECK-NEXT:  {{^}}1.0{{$}}
