// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use cudaq_pulse_sys::packed_schema::{
    EXTENDED_PAYLOAD, OPCODE_MASK, PAYLOAD_LEN_MASK, PAYLOAD_LEN_SHIFT,
};

pub fn report(case: &str, mut words: &[i64]) {
    if std::env::var_os("CUDAQ_PULSE_REPORT_PACKED_OPCODES").is_none() {
        return;
    }
    let mut opcodes = BTreeSet::new();
    while let Some((&header, payload)) = words.split_first() {
        opcodes.insert(header & OPCODE_MASK);
        let length = ((header >> PAYLOAD_LEN_SHIFT) & PAYLOAD_LEN_MASK) as usize;
        words = if length == EXTENDED_PAYLOAD {
            let (&extended, payload) = payload.split_first().expect("extended record size");
            &payload[usize::try_from(extended).expect("nonnegative record size")..]
        } else {
            &payload[length..]
        };
    }
    println!(
        "packed-opcodes {case} {}",
        serde_json::to_string(&opcodes).unwrap()
    );
}
