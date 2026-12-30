# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import math
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse._target import export
from cudaq_pulse.quantum_systems import DispersiveReadout, DragPulse, MicrowaveDrive, PhysicalQudit
from cudaq_pulse.quantum_systems.circuit import (
    import_circuit,
    load_circuit,
    palace_matrix,
    pyepr_circuit,
    save_circuit,
)

FIXTURES = Path(__file__).with_name("fixtures")


def _fixture(kind):
    return json.loads((FIXTURES / f"circuit-{kind}.json").read_text())


def test_bare_circuit_matches_the_quantum_metal_lumped_reference(tmp_path):
    path = tmp_path / "chip.json"
    document = _fixture("bare")
    save_circuit(document, path)
    assert json.loads(path.read_text()) == document
    system = load_circuit(path, clock_ghz=2.0)
    assert system.clock_ghz == 2.0
    assert [q.label for q in system.physical_qudits.values()] == ["Q0", "Q1", "bus"]
    assert [q.frequency_hz for q in system.physical_qudits.values()] == pytest.approx(
        [6063281366.647633, 5929797078.609274, 13707071210.365845], abs=3.0
    )
    assert [c.strength_hz for c in system.couplings] == pytest.approx(
        [5013815.114970176, 20987134.09301759, 6450626.84247587], abs=1.0
    )
    qudit = system.physical_qudits[0]
    assert qudit.metadata["circuit"]["provenance"] == document["provenance"]
    restored = pulse.QuantumSystem.from_dict(json.loads(json.dumps(system.as_dict())))
    assert restored == system


def test_reordering_bare_terminal_axes_preserves_the_model():
    document = _fixture("bare")
    original = import_circuit(document)
    bare = document["bare"]
    bare["terminals"].reverse()
    bare["capacitance_f"] = [row[::-1] for row in bare["capacitance_f"][::-1]]
    reordered = import_circuit(document)
    assert [q.frequency_hz for q in reordered.physical_qudits.values()] == pytest.approx(
        [q.frequency_hz for q in original.physical_qudits.values()], abs=1e-3
    )


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        ({"reference_ground": "Q0.pad_top"}, "non-ground terminals"),
        ({"terminals": ["duplicate", "duplicate"]}, "unique non-ground"),
        ({"capacitance_f": [[1.0]]}, "5 × 5 matrix"),
        ({"inductance_h": [[1.0, 2.0, 0], [2.0, 1.0, 0], [0, 0, 1.0]]}, "positive definite"),
        ({"inductance_h": [[1.0, 0.1, 0], [0.1, 1.0, 0], [0, 0, 1.0]]}, "mutual inductance"),
    ],
)
def test_bare_circuit_rejects_invalid_axes_and_models(change, diagnostic):
    document = _fixture("bare")
    document["bare"].update(change)
    with pytest.raises(pulse.InvalidValueError, match=diagnostic):
        import_circuit(document)


def test_dressed_circuit_retains_measured_levels_and_adds_only_signed_kerr(tmp_path):
    path = tmp_path / "chip.json"
    document = _fixture("dressed")
    save_circuit(document, path)
    system = load_circuit(path)
    assert list(system.physical_qudits) == [0, 2]
    assert not system.couplings
    q0, q1 = system.physical_qudits.values()
    assert q0.energies_hz == (0, 5e9, 9.78e9)
    assert q0.anharmonicity_hz == -220e6
    assert q0.t1_us == 82.0
    assert q1.energies_hz == (0, 5.2e9, 10.15e9)
    readout = q0.readout
    assert isinstance(readout, DispersiveReadout)
    assert readout.frequency_hz == 6.999e9
    assert readout.dispersive_shift_hz == -1e6
    assert readout.linewidth_hz == 6.999e9 / 5000
    assert q0.metadata["circuit_readout"]["quality_factors"]["external"] == {"feed": 6300}
    (zz,) = system.residual_zz
    assert zz.qudits == (0, 2) and zz.rate_hz == -112000
    assert pulse.QuantumSystem.from_dict(json.loads(json.dumps(system.as_dict()))) == system


def test_dressed_circuit_refuses_duplicate_dressing_and_unknown_units():
    document = _fixture("dressed")
    document["dressed"]["kerr"].append({"modes": ["Q0", "R0"], "rate_hz": -2e6})
    with pytest.raises(pulse.InvalidValueError, match="distinct retained modes"):
        import_circuit(document)
    document["bare"] = _fixture("bare")["bare"]
    with pytest.raises(pulse.InvalidValueError, match="exactly one matching"):
        import_circuit(document)
    del document["bare"]
    document["dressed"]["modes"][0]["energies_mhz"] = [0, 5000]
    with pytest.raises(pulse.InvalidValueError, match="unexpected fields energies_mhz"):
        import_circuit(document)


def test_target_exports_spectra_and_distinguishes_kerr_from_operator_coupling():
    dressed_target = export(import_circuit(_fixture("dressed")))
    assert dressed_target["qudit_spectra"][:7] == pytest.approx(
        [0, 3, 0, 0, -220e6, 1, math.sqrt(2)]
    )
    assert dressed_target["qudit_spectrum_frequencies_hz"] == {"0": 5e9, "2": 5.2e9}
    assert dressed_target["static_zz"] == [{"carriers": [0, 2], "rate_hz": -112000}]
    assert "operator_couplings" not in dressed_target
    bare_target = export(import_circuit(_fixture("bare")))
    assert bare_target["operator_couplings"] == [[0, 1], [0, 2], [1, 2]]
    assert "exchange_couplings" not in bare_target
    cat_target = export(pulse.quantum_system("cat_chain:3"))
    assert "operator_couplings" not in cat_target


def test_spectral_targets_keep_ladder_and_effective_calibration_settings():
    spectral = import_circuit(_fixture("dressed")).physical_qudits[0]
    ladder = PhysicalQudit(
        1,
        5.9e9,
        80.0,
        60.0,
        anharmonicity_hz=-230e6,
        thermal_population=0.025,
        drive=MicrowaveDrive(),
        calibrations={
            pulse.gates.X: DragPulse(
                duration_ns=40.0,
                sigma_ns=10.0,
                beta_ns=0.0,
                phase_rad=0.0,
                amplitude=0.5,
            )
        },
    )
    system = pulse.quantum_system(name="spectral and ladder", qudits={0: spectral, 1: ladder})
    target = export(system)
    assert target["level_counts"] == [3, 3]
    assert target["anharmonicity_hz"] == [0, -230e6]
    assert target["t1_ns"] == [82000, 80000]
    assert target["t2_ns"] == [0, 60000]
    assert target["thermal_populations"] == [0, 0.025]
    assert target["qudit_spectrum_frequencies_hz"] == {"0": 5e9, "1": 5.9e9}
    assert target["drive_scale_rad_per_ns"][1] == system.drive_amplitude_scale(1)


def test_import_options_cannot_override_circuit_physics():
    with pytest.raises(pulse.InvalidValueError, match="set physics on the circuit modes"):
        import_circuit(_fixture("bare"), t1_us=80.0)


def test_palace_csv_reorders_rows_by_labeled_column_ids_and_checks_units(tmp_path):
    path = tmp_path / "terminal-C.csv"
    path.write_text(" i,C[i][8] (F),C[i][2] (F)\n2,-2e-15,80e-15\n8,100e-15,-2e-15\n")
    names, values = palace_matrix(path, {2: "q", 8: "r"}, quantity="capacitance")
    assert names == ["r", "q"]
    assert values == [[100e-15, -2e-15], [-2e-15, 80e-15]]
    with pytest.raises(pulse.InvalidValueError, match="labeled M"):
        palace_matrix(path, {2: "q", 8: "r"}, quantity="inductance")
    with pytest.raises(pulse.InvalidValueError, match="every distinct Palace ID"):
        palace_matrix(path, {8: "r"}, quantity="capacitance")
    # Palace's supported magnetostatic export also labels both axes.
    path.write_text("i,M[i][8] (H),M[i][2] (H)\n8,5e-9,-1e-9\n2,-1e-9,8e-9\n")
    assert palace_matrix(path, {2: "q", 8: "r"}, quantity="inductance")[1] == [
        [5e-9, -1e-9],
        [-1e-9, 8e-9],
    ]


def test_pyepr_positive_red_shifts_export_as_signed_hz():
    result = {
        "f_ND": np.array([5000.0 + 1e-28j, 7000.0, 5200.0]),
        "chi_ND": np.array([[220.0, 2.0, -0.112], [2.0, 0.0, 0.0], [-0.112, 0.0, 250.0]]) + 1e-28j,
    }
    modes = {
        0: {"id": "Q0", "role": "qudit"},
        1: {"id": "R0", "role": "readout", "reads": "Q0", "quality_factors": {"loaded": 5000}},
        2: {"id": "Q1", "role": "qudit"},
    }
    document = pyepr_circuit(result, name="chip", variation="0", modes=modes)
    system = import_circuit(document)
    assert system.physical_qudits[0].energies_hz == (0.0, 5e9, 9.78e9)
    assert math.isclose(system.residual_zz[0].rate_hz, 112000)
    assert system.physical_qudits[0].readout.dispersive_shift_hz == -1e6
    assert system.physical_qudits[0].metadata["circuit"]["provenance"]["variation"] == "0"
    result["f_ND"][0] += 1e-4j
    with pytest.raises(pulse.InvalidValueError, match="imaginary parts"):
        pyepr_circuit(result, name="chip", variation="0", modes=modes)
    result["f_ND"][0] = 5000.0
    result["chi_ND"][1, 2] = result["chi_ND"][2, 1] = 0.05
    with pytest.raises(pulse.InvalidValueError, match="as modes to keep their cross-Kerr"):
        pyepr_circuit(result, name="chip", variation="0", modes=modes)
