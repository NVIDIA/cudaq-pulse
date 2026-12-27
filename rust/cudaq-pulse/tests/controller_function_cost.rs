// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, ClassicalArgument, ClassicalFunction, ClassicalType, CompileOptions, Error,
    Scheduled, Target, compile,
    controller::{FunctionCost, OpClass, OpCounts, OpCycles, OperationObservations},
    kernel,
};
use serde_json::Value;

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/parity/controller_function_cost.json"
    ))
    .unwrap()
}

fn profile(row: &Value) -> FunctionCost {
    let ops = row["ops"].as_object().unwrap().iter().fold(
        OpCounts::default(),
        |ops, (operation, count)| {
            ops.replace(
                OpClass::from_name(operation).unwrap(),
                count.as_u64().unwrap(),
            )
            .unwrap()
        },
    );
    FunctionCost {
        name: row["name"].as_str().unwrap().to_owned(),
        ops,
        size: row["size"].as_u64().unwrap(),
        local_count: row["local_count"].as_u64().unwrap(),
        loop_count: row["loop_count"].as_u64().unwrap(),
        helpers: serde_json::from_value(row["helpers"].clone()).unwrap(),
        violations: serde_json::from_value(row["violations"].clone()).unwrap(),
        iteration_count: row["iteration_count"].as_u64().unwrap(),
        unrolled_size: row["unrolled_size"].as_u64().unwrap(),
        uses: row["uses"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(operation, source)| {
                (
                    OpClass::from_name(operation).unwrap(),
                    source.as_str().unwrap().to_owned(),
                )
            })
            .collect(),
    }
}

fn scheduled(control: &Value) -> Scheduled {
    let mut target: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    target["control_system"] = control.clone();
    let target = Target::from_json(target.to_string()).unwrap();

    #[kernel]
    fn one_call() -> BuildResult<()> {
        let mut accumulate = ClassicalFunction::new("accumulate", 240.0);
        accumulate.args = vec![ClassicalType::I64];
        accumulate.results = vec![ClassicalType::I64];
        let values = [5_i64.into()];
        let args = [ClassicalArgument::Numbers(&values)];
        let mut request = submit_classical(&accumulate, &args)?;
        wait_classical(&mut request, None)?;
        let q = qudit(0)?;
        let mut line = drive_line(&q)?;
        let pulse = square(20, 0.1)?;
        drive(&mut line, pulse)
    }

    let kernel = one_call(&target).unwrap();
    compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap()
}

#[test]
fn static_function_cost_matches_python_for_rolled_and_unrolled_processors() {
    let reference = fixture();
    let observed_path = OpCounts::default().replace(OpClass::Add, 1).unwrap();
    let observations = [OperationObservations {
        function: "accumulate",
        paths: &[observed_path],
    }];
    for (name, case) in reference["cases"].as_object().unwrap() {
        let input = profile(&case["profile"]);
        let program = scheduled(&case["control_system"]);
        let report = program
            .controller_usage_with_costs(&observations, std::slice::from_ref(&input))
            .unwrap();
        let [processor] = report.processors.as_slice() else {
            panic!("expected one assigned processor for {name}");
        };
        let [function] = processor.functions.as_slice() else {
            panic!("expected one function for {name}");
        };
        let usage = function.static_cost.as_ref().unwrap();
        let wanted = &case["cost"];
        assert_eq!(usage.cost, input);
        assert_eq!(
            usage.cost.total(),
            case["profile"]["total"].as_u64().unwrap() as u128
        );
        assert_eq!(
            usage.cost.runs_on_processor(),
            case["profile"]["runs_on_processor"].as_bool().unwrap()
        );
        assert_eq!(usage.op_count, wanted["op_count"].as_u64().unwrap());
        assert_eq!(usage.unrolled, wanted["unrolled"].as_bool().unwrap());
        assert_eq!(
            usage.state_bytes,
            wanted["state_bytes"].as_u64().unwrap() as u128
        );
        assert_eq!(
            usage.compute_cycles,
            wanted["compute_cycles"].as_u64().unwrap() as u128
        );
        assert_eq!(usage.compute_ns, wanted["compute_ns"].as_f64().unwrap());
        assert_eq!(function.static_slack_ns(), wanted["slack_ns"].as_f64());
        assert_eq!(function.observed.as_ref().unwrap().compute_cycles, 2);

        let prior = program.controller_usage(&observations).unwrap();
        let prior = &prior.processors[0].functions[0];
        assert_eq!(prior.observed, function.observed);
        assert!(prior.static_cost.is_none());
        assert!(prior.static_slack_ns().is_none());
    }
    let dynamic = profile(&reference["dynamic_profile"]);
    assert_eq!(
        dynamic.runs_on_processor(),
        reference["dynamic_profile"]["runs_on_processor"]
            .as_bool()
            .unwrap()
    );
    assert!(!dynamic.violations.is_empty());
}

#[test]
fn static_cost_rejects_ambiguous_names_and_inconsistent_loop_counts() {
    let reference = fixture();
    let case = &reference["cases"]["rolled"];
    let input = profile(&case["profile"]);
    let program = scheduled(&case["control_system"]);
    let duplicate = program.controller_usage_with_costs(&[], &[input.clone(), input.clone()]);
    assert!(matches!(
        duplicate,
        Err(Error::UnsupportedControllerReport(_))
    ));
    let mut invalid = input.clone();
    invalid.name = "unknown".to_owned();
    let unknown = program.controller_usage_with_costs(&[], &[invalid]);
    assert!(matches!(
        unknown,
        Err(Error::UnsupportedControllerReport(_))
    ));

    let mut invalid = input;
    invalid.iteration_count = 100;
    assert!(matches!(
        invalid.processor_cycles(&OpCycles::default(), true),
        Err(Error::UnsupportedControllerReport(_))
    ));
}
