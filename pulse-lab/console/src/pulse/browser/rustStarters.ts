// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import transmonRabi from "../../../../examples/starters/transmons/experiments/lattice-rabi-rust.lab.json";
import transmonRamsey from "../../../../examples/starters/transmons/experiments/lattice-ramsey-rust.lab.json";
import catDisplacement from "../../../../examples/starters/cat-qubits/experiments/storage-displacement-rust.lab.json";
import catCancellation from "../../../../examples/starters/cat-qubits/experiments/displacement-cancellation-rust.lab.json";
import rydbergRabi from "../../../../examples/starters/neutral-atoms/experiments/rydberg-rabi-rust.lab.json";
import rydbergRamsey from "../../../../examples/starters/neutral-atoms/experiments/rydberg-ramsey-rust.lab.json";
import type { Recipe } from "../../components/sweeps/sweepData";
import type { RustRecorderCapture } from "./rustRecorder";

export const rustRecorderExampleDirectory = "starter/rust-examples/";
export const rustRecorderExample = {
  source: { path: "routines/browser-rust-recorder.rs", asset: "example.rs" },
  target: { path: "devices/browser-rust-recorder-target.json", asset: "example-target.json" },
};

type StarterRecipe = Recipe & { routine: { options: {
  target_json: string;
  device_profile: string;
  level_counts: number[];
  drive_scale_rad_per_ns: number[];
  population_level?: number;
} } };

export const rustStarters = new Map<string, StarterRecipe>([
  transmonRabi, transmonRamsey, catDisplacement, catCancellation, rydbergRabi, rydbergRamsey,
].map(recipe => [recipe.routine.source, recipe]));

export function adaptRustStarter(source: string, starter: StarterRecipe) {
  const { level_counts, drive_scale_rad_per_ns, population_level = 1 } = starter.routine.options;
  // Append glue to preserve crate attributes and the resolution of workspace modules.
  return `${source}

mod __pulse_lab_browser {
    use std::cell::RefCell;
    use cudaq_pulse::Target;
    use serde_json::{Value, json};

    fn capture() -> Result<Value, String> {
        let target = Target::from_json(include_str!("../target.json")).map_err(|error| error.to_string())?;
        let kernel = super::lab_kernel(&target).map_err(|error| error.to_string())?;
        if kernel.qudit_count() != 1 || kernel.runtime_qudit_count() != 0 {
            return Err("This starter must address physical carrier 0. Use a recorder for a custom register.".into());
        }
        let frequency = target.qudit_frequencies_hz().first().ok_or("The target needs carrier 0.")?;
        let readout = target.readout_frequencies_hz().first().unwrap_or(frequency);
        let parameters = kernel.parameters();
        Ok(json!({
            "format": "cudaq-pulse.lab.rust-recorder/2",
            "schema_major": 1,
            "schema_minor": 1,
            "clock_ghz": target.clock_ghz(),
            "carriers": [{
                "frequency_hz": frequency,
                "readout_frequency_hz": readout,
                "drive_scale_rad_per_ns": ${drive_scale_rad_per_ns[0]},
                "level_count": ${level_counts[0]},
            }],
            "qudit_count": kernel.qudit_count(),
            "slot_count": kernel.runtime_qudit_count(),
            "population_index": ${population_level},
            "parameter_names": parameters.iter().map(|parameter| parameter.name.as_ref()).collect::<Vec<_>>(),
            "parameter_types": parameters.iter().map(|parameter| parameter.dtype.name()).collect::<Vec<_>>(),
            "parameter_defaults": vec![0; parameters.len()],
            "words": kernel.packed_words().iter().map(i64::to_string).collect::<Vec<_>>(),
        }))
    }

    thread_local! {
        static OUTPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn record_pulse(_: i32) -> u64 {
        let response = match capture() {
            Ok(recording) => json!({"result": recording}),
            Err(error) => json!({"error": error}),
        };
        OUTPUT.with_borrow_mut(|bytes| {
            bytes.clear();
            serde_json::to_writer(&mut *bytes, &response).expect("a JSON recording");
            ((bytes.as_ptr() as u64) << 32) | bytes.len() as u64
        })
    }
}
`;
}

export function rustStarterRecipe(starter: StarterRecipe, recording: RustRecorderCapture): Recipe {
  const { anharmonicity_hz, dt_ns, sample_rate_ghz, t1_ns, t2_ns, thermal_populations } = starter.routine.options;
  const axes = starter.axes.filter(axis => Object.prototype.hasOwnProperty.call(recording.parameters, axis.name));
  const parameters = Object.fromEntries(Object.entries(recording.parameters).flatMap(([name, value]) =>
    axes.some(axis => axis.name === name) ? [] : [[name, starter.parameters?.[name] ?? value]]));
  const options = { ...recording.options, anharmonicity_hz, dt_ns, sample_rate_ghz, t1_ns, t2_ns, thermal_populations };
  return {
    name: `${starter.name} · Browser`, target: starter.target, backend: "simulator", shots: 0, axes, parameters,
    routine: { kind: "mlir", source: "recorded-rust.mlir", entry: "main", options },
  };
}
