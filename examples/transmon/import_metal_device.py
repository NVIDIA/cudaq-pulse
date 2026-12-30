# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Import a Quantum Metal lumped model and simulate a Pulse kernel on it."""

import argparse
from math import pi
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pandas as pd  # pyright: ignore[reportMissingImports]
from cudaq_pulse.ops import drive, get_drive_line, square, wait
from qiskit_metal.analyses.quantization.lom_core_analysis import (  # pyright: ignore[reportMissingImports]
    Cell,
    CompositeSystem,
    Subsystem,
)

PADS = [(f"Q{i}.pad_top", f"Q{i}.pad_bot") for i in range(2)]
NODES = [*PADS[0], *PADS[1], "bus.rectangle", "ground"]


def extract_capacitance():
    """Extract a labeled Maxwell capacitance matrix from a headless FEM run."""
    import gmsh  # pyright: ignore[reportMissingImports]
    from qiskit_metal import designs  # pyright: ignore[reportMissingImports]
    from qiskit_metal.analyses.fem import solver as fem  # pyright: ignore[reportMissingImports]
    from qiskit_metal.qlibrary.qubits.transmon_pocket import (  # pyright: ignore[reportMissingImports]
        TransmonPocket,
    )
    from qiskit_metal.qlibrary.sample_shapes.rectangle import (  # pyright: ignore[reportMissingImports]
        Rectangle,
    )

    design = designs.MultiPlanar({}, overwrite_enabled=True)
    design.variables["sample_holder_top"] = "890um"
    design.variables["sample_holder_bottom"] = "1650um"
    for i, x in enumerate((-0.8, 0.8)):
        TransmonPocket(
            design, f"Q{i}", options={"pos_x": f"{x}mm", "pos_y": "0.5mm", "pad_gap": "30um"}
        )
    Rectangle(
        design,
        "bus",
        options={"pos_x": "0mm", "pos_y": "-0.02mm", "width": "2.4mm", "height": "0.08mm"},
    )

    # mesh_package leaves an existing Gmsh session under its caller's ownership.
    started_session = not gmsh.isInitialized()
    if started_session:
        gmsh.initialize()
    try:
        if started_session:
            for dimension in (1, 2, 3):
                gmsh.option.setNumber(f"Mesh.MaxNumThreads{dimension}D", 1)
        package = fem.package_from_design(design, eps_r=11.45)
        mesh = fem.mesh_package(package, h_metal=0.1, h_max=1.5, h_junction=0.04, r_junction=0.15)
    finally:
        if started_session:
            gmsh.finalize()

    solved = fem.Electrostatics(mesh, order=2)
    count = len(solved.names)
    c = np.zeros((count + 1, count + 1))
    c[:count, :count] = solved.C * 1e15  # F to fF
    c[:count, count] = c[count, :count] = -c[:count, :count].sum(axis=1)
    c[count, count] = -c[:count, count].sum()
    names = [*solved.names, "ground"]
    return pd.DataFrame(c, index=names, columns=names)


def build_device(capacitance):
    """Use capacitances in fF and inductances in nH to build the Metal model."""
    if (
        not capacitance.index.is_unique
        or not capacitance.columns.is_unique
        or set(capacitance.index) != set(NODES)
        or set(capacitance.columns) != set(NODES)
    ):
        raise ValueError("Capacitance row and column labels must each name the six circuit nodes.")
    capacitance = capacitance.loc[NODES, NODES]
    values = capacitance.to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.allclose(values, values.T, atol=1e-6):
        raise ValueError("Capacitance must be finite and symmetric in fF.")
    if not np.allclose(values.sum(axis=1), 0.0, atol=1e-6):
        raise ValueError("Each capacitance row, including ground, must sum to zero.")
    cell = Cell(
        {
            "cap_mat": capacitance,
            "ind_dict": {PADS[0]: 10.0, PADS[1]: 10.5, ("bus.rectangle", "ground"): 2.0},
            "jj_dict": {pads: f"j{i}" for i, pads in enumerate(PADS)},
        }
    )
    model = CompositeSystem(
        subsystems=[
            Subsystem(
                name=f"Q{i}",
                sys_type="TRANSMON",
                nodes=[f"j{i}"],
                q_opts={"ng": 0.0, "ncut": 22, "truncated_dim": 3},
            )
            for i in range(2)
        ]
        + [
            Subsystem(
                name="bus",
                sys_type="LUMPED_RESONATOR",
                nodes=["bus.rectangle"],
                q_opts={"truncated_dim": 3},
            )
        ],
        cells=[cell],
        grd_node="ground",
        nodes_force_keep=["bus.rectangle"],
    )
    return pulse.QuantumSystem.from_spectrum(
        model,
        name="metal-chip",
        energy_unit="MHz",
        resonators={2: "mode"},
        t1_us=80.0,
        t2_star_us=60.0,
    )


@pulse.kernel
def excite(q0, q1, bus, amplitude: float):
    drive(get_drive_line(q0), square(200, amplitude))
    # Include the other modes explicitly; the simulator does not need a tone on them.
    wait(get_drive_line(q1), 200)
    wait(get_drive_line(bus), 200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    fixture = Path(__file__).with_name("import_metal_capacitance.csv")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--extract", action="store_true", help="Run the optional Gmsh FEM solve.")
    source.add_argument(
        "--capacitance", type=Path, default=fixture, help="Read a labeled CSV in fF."
    )
    args = parser.parse_args()
    cap = extract_capacitance() if args.extract else pd.read_csv(args.capacitance, index_col=0)
    device = build_device(cap)
    q0, q1, bus = device.qudits[:]
    program = pulse.compile(excite).lower(q0, q1, bus, pi / 100.0)
    result = pulse.simulate(program, levels=2)
    assert result.density_matrix.shape == (8, 8)
    print(f"Physical IDs: {list(device.physical_qudits)}")
    print(f"Scheduled events: {len(program.schedule)}")
    print(f"Q0 excited state population: {result.level_populations(device.qudits[0])[1]:.4f}")


if __name__ == "__main__":
    main()
