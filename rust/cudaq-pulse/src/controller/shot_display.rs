// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

use super::{ProgramCut, Shot, ShotTones};
use crate::formatting::{PythonFloat, PythonOption};

impl fmt::Display for Shot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let options = self.options();
        let tones = options.tones_across_programs.map(|tones| match tones {
            ShotTones::Continue => "'continue'",
            ShotTones::Restart => "'restart'",
        });
        let outcomes = if options.outcomes_across_programs {
            "True"
        } else {
            "False"
        };
        let cut = match options.cut_at {
            ProgramCut::Round => "'round'",
            ProgramCut::Idle => "'idle'",
        };
        write!(
            f,
            "Shot(overhead={}, result_transfer={}, period={}, programs_per_shot={}, \
             program_gap={}, tones_across_programs={}, outcomes_across_programs={outcomes}, \
             cut_at={cut})",
            PythonFloat(options.overhead),
            PythonFloat(options.result_transfer),
            PythonOption(options.period.map(PythonFloat)),
            PythonOption(options.programs_per_shot),
            PythonOption(options.program_gap.map(PythonFloat)),
            PythonOption(tones),
        )
    }
}
