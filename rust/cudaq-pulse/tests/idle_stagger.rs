// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileOptions, IdleReplacementError, IdleWindowStatus, StaggeredIdleReplacement,
    compile, kernel, system::QuantumSystem,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    system: serde_json::Value,
    qudits: Option<Vec<i64>>,
    groups: Vec<Vec<i64>>,
    busy: bool,
    windows: Vec<(i64, i64, i64, usize, usize)>,
    pulses: Vec<(i64, i64, i64)>,
}

#[test]
fn weighted_staggered_idle_replacement_matches_python() {
    let cases: Vec<Case> =
        serde_json::from_str(include_str!("../../../tests/parity/idle_stagger.json")).unwrap();
    #[kernel]
    fn fill(carrier: i64, _window: i64, colour: usize) -> BuildResult<()> {
        let qudit = qudit(carrier)?;
        let mut line = drive_line(&qudit)?;
        let pulse = square(40 + 8 * i64::try_from(colour).unwrap(), 0.2)?;
        drive(&mut line, pulse)
    }
    #[kernel]
    fn host(clock_busy: bool) -> BuildResult<()> {
        let a = qudit(0)?;
        let b = qudit(1)?;
        let c = qudit(2)?;
        let d = qudit(3)?;
        let clock = qudit(4)?;
        let mut a = drive_line(&a)?;
        let mut b = drive_line(&b)?;
        let mut c = drive_line(&c)?;
        let mut d = drive_line(&d)?;
        if clock_busy {
            let mut busy = drive_line(&clock)?;
            let pulse = square(400, 0.1)?;
            drive(&mut busy, pulse)?;
        }
        let mut clock = readout_line(&clock)?;
        let pulse = square(40, 0.1)?;
        for line in [&mut a, &mut b, &mut c, &mut d] {
            drive(line, pulse)?;
        }
        sync(&mut a, &mut b, &mut c, &mut d, &mut clock)?;
        wait(&mut clock, 320)?;
        sync(&mut a, &mut b, &mut c, &mut d, &mut clock)?;
        for line in [&mut a, &mut b, &mut c, &mut d] {
            drive(line, pulse)?;
        }
        Ok(())
    }
    for case in cases {
        let system = QuantumSystem::from_dict(&case.system).unwrap();
        let target = system.target().unwrap();
        let kernel = host(&target, case.busy).unwrap();
        let scheduled = compile(&kernel, &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        let groups: Vec<_> = case.groups.iter().map(Vec::as_slice).collect();
        let rule = StaggeredIdleReplacement {
            threshold_cycles: 160,
            qudits: case.qudits.as_deref(),
            groups: &groups,
            ..StaggeredIdleReplacement::new(&fill)
        };
        let result = scheduled.replace_staggered_idle(&system, &rule).unwrap();
        let windows: Vec<_> = result
            .windows
            .iter()
            .map(|window| {
                let colour = window.colour.unwrap();
                assert_eq!(window.status, IdleWindowStatus::Filled);
                (
                    window.interval.qudit,
                    window.interval.start_cycles,
                    window.interval.end_cycles,
                    colour.index,
                    colour.count,
                )
            })
            .collect();
        let mut pulses: Vec<_> = result
            .schedule
            .detail()
            .unwrap()
            .pulses
            .iter()
            .map(|pulse| {
                (
                    pulse.qudit.unwrap(),
                    pulse.start_cycles.unwrap(),
                    pulse.duration_cycles.unwrap(),
                )
            })
            .collect();
        pulses.sort_unstable();
        assert_eq!(windows, case.windows, "{}", system.name());
        assert_eq!(pulses, case.pulses, "{}", system.name());
        assert_eq!(result.schedule.duration_cycles().unwrap(), 400);

        let overlapping = StaggeredIdleReplacement {
            groups: &[&[0, 1], &[1, 2]],
            ..rule
        };
        assert!(matches!(
            scheduled.replace_staggered_idle(&system, &overlapping),
            Err(IdleReplacementError::InvalidFill(_))
        ));
    }
}
