// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::SQRT_2;

use cudaq_pulse::{LineRole, Target};
use cudaq_pulse_examples::{
    ExampleResult,
    atom_examples::{control_electronics, decay, drive_line_slew, rydberg, transitions},
    van_der_waals_blockade::{C6_HZ_UM6, RABI_HZ, collective_rate, pair_targets, sample_pairs},
};
use serde_json::Value;

fn main() -> ExampleResult {
    // [docs:carriers]
    docs_snippets::region("carriers"); // docs:hide
    let (atom, reference) = transitions::load()?;
    assert!(atom.has_own_carrier());
    let tones = atom
        .line_tones(0, LineRole::Drive)
        .ok_or("missing drive tones")?;
    println!("own carrier per transition");
    println!(
        "{:.1} {:.1}",
        tones.frequencies_hz[&[0, 1]],
        tones.frequencies_hz[&[1, 2]]
    );
    // [/docs:carriers]

    docs_snippets::region("transition_pulses");
    transitions::print_populations(&atom, &reference)?;

    let idle = decay::idle()?;
    docs_snippets::region("decay");
    decay::print_decay(&idle)?;
    docs_snippets::region("dephasing");
    decay::print_dephasing(&idle)?;

    docs_snippets::region("rydberg_term");
    let term = rydberg::blockade_term();
    println!("{term:?}");
    docs_snippets::region("rydberg_blockade");
    rydberg::print_populations()?;

    // [docs:radius]
    docs_snippets::region("radius"); // docs:hide
    let [near, far] = pair_targets()?;
    let radius = (C6_HZ_UM6 / RABI_HZ).powf(1.0 / 6.0);
    println!("blockade radius at {} MHz: {radius:.2} um", RABI_HZ / 1e6);
    // [/docs:radius]

    // [docs:van_der_waals]
    docs_snippets::region("van_der_waals"); // docs:hide
    for (distance, rate_hz, one, both) in sample_pairs([&near, &far])? {
        println!(
            "{distance:4.1} um (V = {:9.4} MHz): one excited {one:.3}, both {both:.4}",
            rate_hz / 1e6
        );
    }
    // [/docs:van_der_waals]

    // [docs:rate]
    docs_snippets::region("rate"); // docs:hide
    let ratio = collective_rate(&near)?;
    println!("collective rate / one atom's rate: {ratio:.4} (sqrt(2) = {SQRT_2:.4})");
    // [/docs:rate]

    // [docs:slew_line]
    docs_snippets::region("slew_line"); // docs:hide
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../examples/rust/targets/neutral_atom_drive_line_slew.json"
    ))?;
    let slew_target = Target::from_json(fixture["target"].to_string())?;
    let max_slew = fixture["max_slew_per_ns"]
        .as_f64()
        .ok_or("missing line slew limit")?;
    println!("{max_slew}");
    // [/docs:slew_line]

    docs_snippets::region("slew");
    drive_line_slew::print_comparison(&slew_target)?;

    // [docs:electronics_lines]
    docs_snippets::region("electronics_lines"); // docs:hide
    let fixture: Value = serde_json::from_str(include_str!("../neutral_atom_guides.json"))?;
    let target = Target::from_json(fixture["electronics"].to_string())?;
    let target: Value = serde_json::from_str(&target.canonical_json())?;
    let lines = target["control_system"]["controllers"][0]["limits"]["drive_lines"]
        .as_array()
        .ok_or("missing drive lines")?;
    for line in lines {
        let name = line["name"].as_str().ok_or("missing drive line name")?;
        if line["broadcast"] == true {
            println!(
                "{name}: broadcast to {}, slew limit {} per ns",
                line["qudits"], line["max_slew_per_ns"]
            );
        } else {
            println!("{name}: qudit {}", line["qudit"]);
        }
    }
    // [/docs:electronics_lines]

    let (target, fixture) = control_electronics::load()?;
    docs_snippets::region("electronics_program");
    print!(
        "{}",
        control_electronics::scheduled_program(&target, &fixture)?
    );
    docs_snippets::region("electronics_limits");
    print!("{}", control_electronics::reject_steep_pulse(&target)?);
    docs_snippets::region("electronics_export");
    print!("{}", control_electronics::exported_program(&target)?);
    Ok(())
}
