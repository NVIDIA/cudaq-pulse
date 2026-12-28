# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare captured bare-frame couplings with Python and Rust CPU results."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .engine_fixture import read_profile

PYTHON_ORACLE = """
import json
from pathlib import Path
import sys
import numpy as np
import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import PhysicalQudit, TransmonModel

@pulse.kernel
def idle(first, second):
    wait(get_drive_line(first), 40 * pulse.ns)
    wait(get_drive_line(second), 40 * pulse.ns)

@pulse.kernel
def flux_probe(carrier):
    drive(get_coupling_line(carrier), square(20 * pulse.ns, 0.25))

def tuning(value):
    value = np.asarray(value, dtype=float)
    return 5e9 + 8e7 * value, np.full_like(value, -210e6)

source = Path(sys.argv[1])
document = json.loads(source.read_text())
system = pulse.QuantumSystem.from_dict(document)
program = idle.lower(*system.qudits[:2])
source.with_suffix(".mlir").write_text(program.mlir("pulse"))
state = np.asarray([1, 1, 0, 1]) / np.sqrt(3)
result = pulse.simulate(program, levels=2, initial_state=state, dt_ns=0.025)
if source.stem == "uncoupled":
    flux_device = pulse.quantum_system(
        name="Flux interpolation", clock_ghz=2,
        qudits={0: PhysicalQudit(0, 5e9, 0, 0, anharmonicity_hz=-210e6, tuning=tuning)},
        model=TransmonModel(levels={0: 2}),
    )
    flux = flux_probe.lower(flux_device.qudits[0])
    source.with_suffix(".flux.mlir").write_text(flux.mlir("pulse"))
    flux_density = pulse.simulate(
        flux, levels=2, initial_state=np.full(2, 1 / np.sqrt(2)), dt_ns=0.025,
    )
    source.with_suffix(".flux.json").write_text(json.dumps([
        [z.real, z.imag] for z in flux_density.density_matrix.ravel()
    ]))
print(json.dumps([[z.real, z.imag] for z in result.density_matrix.ravel()]))
"""

RUST_ORACLE = """
use cudaq_pulse::{
    CompileOptions, NS, compile, kernel,
    simulation::{Complex64, CpuProgramOptions, SimOptions, simulate},
    system::QuantumSystem,
};

#[kernel]
fn idle() {
    for carrier in [0, 1] {
        let q = qudit(carrier)?;
        let mut line = drive_line(&q)?;
        wait(&mut line, NS.checked_scale(40.0)?)?;
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("missing system path")?;
    let system = QuantumSystem::load(path)?;
    let target = system.target()?;
    let program = compile(&idle(&target)?, &CompileOptions::default())?.lower(&[])?;
    let n = 1.0 / 3.0f64.sqrt();
    let state = [Complex64::new(n, 0.0), Complex64::new(n, 0.0),
                 Complex64::new(0.0, 0.0), Complex64::new(n, 0.0)];
    let coupling = system.coupling(0, 1).map(std::slice::from_ref).unwrap_or(&[]);
    let result = simulate(&program, &SimOptions {
        program: CpuProgramOptions {
            modes: &[0, 1], level_counts: &[2, 2], anharmonicity_hz: &[-210e6; 2],
            qudit_frequency_hz: &[5e9; 2], residual_zz: system.residual_zz(),
            couplings: coupling, ..Default::default()
        },
        initial_state_vector: Some(&state), dt_ns: Some(0.025), ..Default::default()
    })?;
    let density: Vec<_> = result.density.density().iter().map(|z| [z.real, z.imaginary]).collect();
    println!("{}", serde_json::to_string(&density)?);
    Ok(())
}
"""


def reference(command, path, environment):
    result = subprocess.run(
        [*command, str(path)],
        cwd=path.parent,
        env=environment,
        capture_output=True,
        text=True,
        timeout=90,
    )
    if result.returncode:
        raise AssertionError(f"{path.stem} oracle failed:\n{result.stderr}")
    return [complex(*value) for value in json.loads(result.stdout)]


def device():
    qudits = [
        {
            "index": i,
            "frequency_hz": 5e9,
            "anharmonicity_hz": -210e6,
            "t1_us": 0,
            "t2_star_us": 0,
            "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 1},
        }
        for i in range(2)
    ]
    return {
        "format": "cudaq-pulse.system/1",
        "name": "Bare-frame coupled transmons",
        "clock_ghz": 2,
        "frames": "bare",
        "layout": [0, 1],
        "model": {"kind": "transmon", "levels": {"0": 2, "1": 2}},
        "qudits": qudits,
    }


def maximum_error(first, second):
    assert len(first) == len(second)
    return max(abs(a - b) for a, b in zip(first, second, strict=True))


def check(profile, scratch):
    native_dir = Path(__file__).resolve().parents[1] / "native"
    sys.path.insert(0, str(native_dir))
    from capi import Complex, PulseABI
    from rust_worker import build_environment, locate_rust_library
    from worker import options_for

    sources = scratch / "src"
    sources.mkdir()
    (sources / "main.rs").write_text(RUST_ORACLE, encoding="utf-8")
    manifest = scratch / "Cargo.toml"
    manifest.write_text(
        '[package]\nname = "pulse-lab-coupling-regression"\nversion = "0.0.0"\nedition = "2024"\n'
        '[dependencies]\nserde_json = "1"\n'
        f"cudaq-pulse = {{ path = {json.dumps(profile['rust_crate'])} }}\n",
        encoding="utf-8",
    )
    python_source = scratch / "oracle.py"
    python_source.write_text(PYTHON_ORACLE, encoding="utf-8")
    library = Path(profile["capi_library"])
    python_environment = {
        **os.environ,
        **profile.get("variables", {}),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    cargo = profile.get("cargo", "cargo")
    rust_environment = build_environment(profile, locate_rust_library(profile), cargo)
    rust_command = [cargo, "run", "--quiet", "--manifest-path", str(manifest), "--offline", "--"]
    abi = PulseABI(library)
    loaded = [1, 1, 0, 1]
    initial = (Complex * 16)(*[Complex(a * b / 3, 0) for a in loaded for b in loaded])

    def evolve(data, settings, state=initial, duration=40):
        with abi.read(data, "main") as module:
            density, dimension = abi.evolve(module, settings, duration, initial=state)
        assert dimension**2 == len(state)
        return [complex(cell.real, cell.imaginary) for cell in density]

    expected = {}
    settings_by_case = {}
    uncoupled_source = None
    cases = {
        "uncoupled": {},
        "exchange": {"couplings": [{"qudits": [0, 1], "strength_hz": 5e6}]},
        "zz": {"residual_zz": [{"qudits": [0, 1], "rate_hz": -3e6}]},
        "zz_level": {"residual_zz": [{"qudits": [0, 1], "rate_hz": 7e6, "levels": [1, 1]}]},
    }
    errors = {}
    for name, terms in cases.items():
        path = scratch / f"{name}.json"
        path.write_text(json.dumps({**device(), **terms}), encoding="utf-8")
        expected[name] = reference(
            [profile["python"], str(python_source)], path, python_environment
        )
        rust = reference(rust_command, path, rust_environment)
        if uncoupled_source is None:
            uncoupled_source = path.with_suffix(".mlir").read_bytes()
        settings = options_for(
            {
                "options": {
                    "target_profile": path.name,
                    "use_target_profile": True,
                    "carriers": [0, 1],
                    "modes": [0, 1],
                }
            },
            scratch,
        )
        settings_by_case[name] = settings
        native = evolve(uncoupled_source, settings)
        errors[name] = {
            "python": maximum_error(native, expected[name]),
            "rust": maximum_error(native, rust),
        }
        assert max(errors[name].values()) < 1e-10, errors

    assert math.isclose(expected["exchange"][10].real, math.sin(math.tau * 5e6 * 40e-9) ** 2 / 3)
    assert abs(expected["zz_level"][12] - expected["uncoupled"][12]) > 0.2
    embedded = {
        "exchange": uncoupled_source.replace(
            b"pulse.qudit_count",
            b"pulse.coupling_pairs = array<i64: 0, 1>, "
            b"pulse.coupling_strength_hz = array<f64: 5.0e6>, pulse.qudit_count",
            1,
        ),
        "zz": uncoupled_source.replace(
            b"5.000000e+09]>",
            b"5.000000e+09], static_terms = [#pulse.static_term<zz, qudits = [0, 1], "
            b"rate_hz = -3.0e6>]>",
            1,
        ),
    }
    for name, source in embedded.items():
        assert source != uncoupled_source
        preserved = evolve(source, settings_by_case["uncoupled"])
        overridden = evolve(source, settings_by_case[name])
        assert maximum_error(preserved, expected[name]) < 1e-10, (name, preserved)
        assert maximum_error(overridden, expected[name]) < 1e-10, (name, overridden)

    flux_path = scratch / "uncoupled.flux.mlir"
    flux_reference = [
        complex(*value) for value in json.loads(flux_path.with_suffix(".json").read_bytes())
    ]
    flux = evolve(
        flux_path.read_bytes(),
        {
            **settings_by_case["uncoupled"],
            "modes": [0],
            "level_counts": [2],
            "qudit_frequency_hz": [5e9],
            "anharmonicity_hz": [-210e6],
            "flux_tunings": [
                {
                    "carrier": 0,
                    "points": [
                        {
                            "amplitude": amplitude,
                            "frequency_hz": 5e9 + 8e7 * amplitude,
                            "anharmonicity_hz": -210e6,
                        }
                        for amplitude in (-0.5, 0.5)
                    ],
                }
            ],
        },
        (Complex * 4)(*[Complex(0.5, 0) for _ in range(4)]),
        20,
    )
    errors["sampled_flux"] = {"python": maximum_error(flux, flux_reference)}
    assert errors["sampled_flux"]["python"] < 1e-10, errors

    initial_pair = (Complex * 36)()
    initial_pair[14] = Complex(1, 0)  # |2,0><2,0| with storage as the least significant mode.
    pair_settings = {
        **settings_by_case["uncoupled"],
        "level_counts": [3, 2],
        "anharmonicity_hz": [0, 0],
        "qudit_frequency_hz": [5e9, 10e9],
        "two_photon_couplings": [{"storage": 0, "buffer": 1, "strength_hz": 4e6}],
    }
    try:
        evolve(uncoupled_source, pair_settings, initial_pair)
    except ValueError as error:
        assert "needs exchange metadata" in str(error), error
    else:
        raise AssertionError("Expected missing two-photon exchange metadata to be rejected")
    pair_source = uncoupled_source.replace(
        b"pulse.qudit_count",
        b"pulse.coupling_pairs = array<i64>, "
        b"pulse.coupling_strength_hz = array<f64>, pulse.qudit_count",
        1,
    )
    pair = evolve(pair_source, pair_settings, initial_pair)
    transfer = math.sin(math.tau * math.sqrt(2) * 4e6 * 40e-9) ** 2
    errors["two_photon"] = {"analytic": abs(pair[21].real - transfer)}
    assert errors["two_photon"]["analytic"] < 1e-9, (errors, pair[::7])
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="test-native-couplings-", dir=args.scratch) as directory:
        print(json.dumps(check(read_profile(args.profile), Path(directory).resolve()), indent=2))


if __name__ == "__main__":
    main()
