// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    ClassicalCallTiming, Error,
    classical::qec::{Decoder, answer_from_history},
    simulation::CallRecord,
    wire::Value,
};

#[derive(Default)]
struct RecordingDecoder {
    syndrome: Vec<u8>,
    mapped: Vec<(u64, u64, u64)>,
}

impl Decoder for RecordingDecoder {
    fn reset(&mut self, _id: u64) -> Result<(), Error> {
        self.syndrome.clear();
        Ok(())
    }

    fn enqueue(&mut self, id: u64, syndrome: &[u8], tag: u64, mapping: u64) -> Result<(), Error> {
        self.mapped.push((id, tag, mapping));
        self.syndrome.extend_from_slice(syndrome);
        Ok(())
    }

    fn corrections(&mut self, _id: u64, width: usize, reset: bool) -> Result<Vec<u8>, Error> {
        self.logical_measurements(0, 0, width, reset)
    }

    fn logical_measurements(
        &mut self,
        _id: u64,
        first: u64,
        width: usize,
        reset: bool,
    ) -> Result<Vec<u8>, Error> {
        let first = first as usize;
        let bits = self.syndrome[first..first + width].to_vec();
        if reset {
            self.syndrome.clear();
        }
        Ok(bits)
    }
}

fn number(value: i64) -> Value {
    Value::I64(vec![value])
}

fn bits(values: &[u8]) -> Value {
    Value::U8(values.to_vec())
}

fn call(name: &str, arguments: Vec<Value>) -> CallRecord {
    CallRecord {
        function: name.to_owned(),
        start_ns: 0.0,
        timing: ClassicalCallTiming {
            minimum_ns: 0.0,
            nominal_ns: 0.0,
            maximum_ns: 0.0,
            timeout_ns: None,
            due_ns: 0.0,
            taken_ns: None,
        },
        in_time: true,
        arguments,
        answer: Vec::new(),
    }
}

#[test]
fn decoder_replays_only_the_selected_branch_and_wire_id() -> Result<(), Error> {
    let mut decoder = RecordingDecoder::default();
    let enqueue = |id, tag, mapping, syndrome: &[u8]| {
        call(
            if id == 0 {
                "enqueue_syndromes_mapped__0_2"
            } else {
                "enqueue_syndromes__1_2"
            },
            vec![
                number(id),
                number(tag),
                number(mapping),
                number(2),
                bits(syndrome),
            ],
        )
    };
    let read = [number(0), number(2), bits(&[0])];
    let branch = [enqueue(1, 0, 0, &[1, 1]), enqueue(0, 3, 7, &[0, 1])];
    let other = [enqueue(0, 4, 9, &[1, 0])];
    for (history, answer) in [(branch.as_slice(), [0, 1]), (other.as_slice(), [1, 0])] {
        assert_eq!(
            answer_from_history(&mut decoder, "get_corrections__0_2", &read, history)?,
            [bits(&answer)],
        );
    }
    assert_eq!(decoder.mapped, [(0, 3, 7), (0, 4, 9)]);

    let logical = call(
        "get_logical_measurements__0_1",
        vec![number(0), number(1), number(1), bits(&[1])],
    );
    assert_eq!(
        answer_from_history(&mut decoder, &logical.function, &logical.arguments, &branch)?,
        [bits(&[1])],
    );
    for consume in [logical, call("reset_decoder__0", vec![number(0)])] {
        let history = [branch[1].clone(), consume];
        let answer = answer_from_history(&mut decoder, "get_corrections__0_2", &read, &history);
        assert!(matches!(answer, Err(Error::ClassicalNotReady)));
    }

    let mismatched = [number(0), number(3), bits(&[0])];
    let answer = answer_from_history(&mut decoder, "get_corrections__0_2", &mismatched, &branch);
    assert!(matches!(answer, Err(Error::InvalidWireInput(_))));
    Ok(())
}
