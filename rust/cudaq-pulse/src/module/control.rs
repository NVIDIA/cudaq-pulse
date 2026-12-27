// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::mem;

use cudaq_pulse_sys as sys;
use serde::Deserialize;

use super::{Module, check_status};
use crate::{Error, Target};

type LineAttributes = (bool, i64, i64, i64, f64);
type ControllerAttributes = (
    i64,
    i64,
    i64,
    i64,
    Option<i64>,
    Vec<(i64, i64)>,
    i64,
    bool,
    bool,
);
type LinkAttributes = (i64, f64, f64, f64, f64, i64, i64, bool, String);

#[derive(Clone, Debug, Default, Deserialize)]
pub(crate) struct ControlAttributes {
    lines: Vec<LineAttributes>,
    controllers: Vec<ControllerAttributes>,
    program_limits: Vec<(i64, f64, String)>,
    links: Vec<LinkAttributes>,
}

impl ControlAttributes {
    pub(crate) fn line_delay_cycles(&self, readout: bool, qudit: i64) -> i64 {
        self.lines
            .iter()
            .find_map(|&(is_readout, carrier, _, cycles, _)| {
                (is_readout == readout && carrier == qudit).then_some(cycles)
            })
            .unwrap_or_default()
    }

    pub(crate) fn readout_fine_delay_ns(&self, qudit: i64) -> f64 {
        self.lines
            .iter()
            .find_map(|&(readout, carrier, _, _, fine)| {
                (readout && carrier == qudit).then_some(fine)
            })
            .unwrap_or_default()
    }

    pub(crate) fn has_line_delays(&self) -> bool {
        self.lines
            .iter()
            .any(|&(_, _, _, cycles, fine)| cycles != 0 || fine != 0.0)
    }
}

fn control_text(name: &str) -> sys::cqp_control_text {
    sys::cqp_control_text {
        data: name.as_ptr().cast(),
        size: name.len(),
    }
}

impl Module {
    /// Attach the target's controller placement, program limits, and costs for the used links.
    pub fn apply_target(
        &self,
        target: &Target,
        max_duration_cycles: Option<i64>,
        used_links: &[i64],
    ) -> Result<(), Error> {
        let facts = target.native_control();
        if max_duration_cycles.is_none()
            && used_links.is_empty()
            && facts.lines.is_empty()
            && facts.controllers.is_empty()
            && facts.program_limits.is_empty()
        {
            return Ok(());
        }

        let lines = facts
            .lines
            .iter()
            .map(|&(readout, qudit, owner, delay_cycles, fine_delay_ns)| {
                sys::cqp_control_line_input {
                    kind: if readout {
                        sys::CQP_CONTROL_LINE_READOUT
                    } else {
                        sys::CQP_CONTROL_LINE_DRIVE
                    } as u8,
                    qudit,
                    owner,
                    delay_cycles,
                    fine_delay_ns,
                }
            })
            .collect::<Vec<_>>();
        let peers = facts
            .controllers
            .iter()
            .map(|row| {
                row.5
                    .iter()
                    .map(
                        |&(controller, latency_cycles)| sys::cqp_control_peer_input {
                            controller,
                            latency_cycles,
                        },
                    )
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let controllers = facts
            .controllers
            .iter()
            .zip(&peers)
            .map(|(row, peers)| {
                let &(
                    grid_cycles,
                    clock_ratio_numerator,
                    clock_ratio_denominator,
                    feedback_latency_cycles,
                    peer_latency_cycles,
                    _,
                    start_uncertainty_cycles,
                    persistent,
                    blocks,
                ) = row;
                let peer =
                    u32::from(peer_latency_cycles.is_some()) * sys::CQP_CONTROL_PEER_LATENCY_STATED;
                let persistent = u32::from(persistent) * sys::CQP_CONTROL_PERSISTENT_FRAMES;
                let blocks = u32::from(blocks) * sys::CQP_CONTROL_BLOCKS_ON_CALLS;
                sys::cqp_control_controller_input {
                    grid_cycles,
                    clock_ratio_numerator,
                    clock_ratio_denominator,
                    feedback_latency_cycles,
                    peer_latency_cycles: peer_latency_cycles.unwrap_or_default(),
                    peers: peers.as_ptr(),
                    peer_count: peers.len(),
                    start_uncertainty_cycles,
                    flags: peer | persistent | blocks,
                }
            })
            .collect::<Vec<_>>();
        let program_limits = facts
            .program_limits
            .iter()
            .map(
                |(controller, duration_ns, name)| sys::cqp_control_program_limit_input {
                    controller: *controller,
                    duration_ns: *duration_ns,
                    name: control_text(name),
                },
            )
            .collect::<Vec<_>>();
        let links = facts
            .links
            .iter()
            .map(|row| {
                let (
                    id,
                    fixed_ns,
                    bytes_per_ns,
                    feedback_ns,
                    start_uncertainty_ns,
                    slots,
                    slot_bytes,
                    per_controller,
                    name,
                ) = row;
                sys::cqp_control_link_input {
                    id: *id,
                    fixed_ns: *fixed_ns,
                    bytes_per_ns: *bytes_per_ns,
                    feedback_ns: *feedback_ns,
                    start_uncertainty_ns: *start_uncertainty_ns,
                    slots: *slots,
                    slot_bytes: *slot_bytes,
                    flags: u32::from(*per_controller) * sys::CQP_CONTROL_PER_CONTROLLER_LINK,
                    name: control_text(name),
                }
            })
            .collect::<Vec<_>>();
        let control = target.export_control_system();
        let controller_rows = control["controllers"]
            .as_array()
            .filter(|rows| rows.len() > 1 && rows.len() == controllers.len());
        let unclocked_alignment_tolerances = controller_rows
            .filter(|_| control["reference_clock_ghz"].is_null())
            .map(|rows| {
                rows.iter()
                    .map(|row| {
                        row["limits"]["alignment_tolerance_cycles"]
                            .as_i64()
                            .unwrap_or(0)
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let outcome_forwarding_refusals = controller_rows
            .into_iter()
            .flatten()
            .enumerate()
            .filter_map(|(index, row)| {
                let supports = row["limits"]["supports"].as_array()?;
                (!supports.iter().any(|word| word == "forward_outcome")).then(|| {
                    sys::cqp_control_outcome_forwarding_refusal_input {
                        controller: index as i64,
                        name: control_text(row["name"].as_str().unwrap_or_default()),
                    }
                })
            })
            .collect::<Vec<_>>();
        let options = sys::cqp_control_system_input {
            size: mem::size_of::<sys::cqp_control_system_input>(),
            version: sys::CQP_CONTROL_SYSTEM_INPUT_VERSION,
            clock_ghz: target.clock_ghz(),
            max_duration_cycles: max_duration_cycles.unwrap_or(-1),
            lines: lines.as_ptr(),
            line_count: lines.len(),
            controllers: controllers.as_ptr(),
            controller_count: controllers.len(),
            program_limits: program_limits.as_ptr(),
            program_limit_count: program_limits.len(),
            used_links: used_links.as_ptr(),
            used_link_count: used_links.len(),
            links: links.as_ptr(),
            link_count: links.len(),
            unclocked_alignment_tolerances: sys::cqp_span_i64 {
                data: unclocked_alignment_tolerances.as_ptr(),
                size: unclocked_alignment_tolerances.len(),
            },
        };
        let capabilities = sys::cqp_control_capabilities_input {
            size: mem::size_of::<sys::cqp_control_capabilities_input>(),
            outcome_forwarding_refusals: outcome_forwarding_refusals.as_ptr(),
            outcome_forwarding_refusal_count: outcome_forwarding_refusals.len(),
        };
        // SAFETY: The module and option record are live. Every pointer in the
        // option record borrows a slice or string kept alive until the call ends.
        check_status(unsafe {
            sys::cqp_control_system_attributes_with_capabilities(
                self.raw.as_ptr(),
                &options,
                &capabilities,
            )
        })
    }
}
