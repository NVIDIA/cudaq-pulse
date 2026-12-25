// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse_examples::ExampleResult;

fn main() -> ExampleResult {
    docs_snippets::region("text_backend");

    // [docs:using_backend]
    docs_snippets::region("using_backend"); // docs:hide
    use cudaq_pulse::backends::Backend;
    use cudaq_pulse_examples::backend_examples::{demo, text::TextBackend};

    let backend = TextBackend;
    // This example compiles a drive and readout and exports the schedule in /1.
    let program = demo(&backend, false)?;
    let instructions = backend.emit(&program)?;
    let shots = backend.run(&instructions, 1)?;
    println!("{shots:?}");
    // [/docs:using_backend]

    // [docs:validate_backend]
    docs_snippets::region("validate_backend"); // docs:hide
    use cudaq_pulse_examples::backend_examples::validate_text;

    let report = validate_text(&backend, &instructions)?;
    println!("{report}");
    // [/docs:validate_backend]

    // [docs:slow_backend]
    docs_snippets::region("slow_backend"); // docs:hide
    use cudaq_pulse_examples::backend_examples::slow_feedback;

    let delay = slow_feedback()?;
    println!("conditional drive waits {delay} cycles after readout");
    // [/docs:slow_backend]
    Ok(())
}
