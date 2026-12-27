// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

use super::{LoopTiming, ReservedAnswer, Segment, Timing};
use crate::formatting::{PythonOption, PythonString};

impl fmt::Display for Timing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.breaks.len() {
            0 => f.write_str("<Timing exact>"),
            1 => f.write_str("<Timing elastic: 1 break>"),
            count => write!(f, "<Timing elastic: {count} breaks>"),
        }
    }
}

impl fmt::Display for LoopTiming {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "LoopTiming(source_file={}, source_line={}, trips={}, period_cycles={}, held_cycles={})",
            PythonOption(self.source_file.as_deref().map(PythonString)),
            self.source_line.unwrap_or(0),
            self.trips.unwrap_or(-1),
            PythonOption(self.period_cycles),
            self.held_cycles,
        )
    }
}

impl fmt::Display for ReservedAnswer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ReservedAnswer(function={}, calls={}, cycles={})",
            PythonString(&self.function),
            self.calls,
            self.cycles,
        )
    }
}

impl fmt::Display for Segment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Segment(index={}, opened_by={}, line={}, start_cycles={}, min_shift_cycles={}, \
             max_shift_cycles={})",
            self.index,
            PythonString(&self.opened_by),
            self.line_or_link.unwrap_or(-1),
            self.start_cycles,
            self.min_shift_cycles,
            PythonOption(self.max_shift_cycles),
        )
    }
}
