// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    CompileOptions, IdleReplacementError, IdleWindowStatus, Kernel, KernelBuilder, Qudit,
    StaggeredIdleReplacement, compile, system::QuantumSystem,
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
    let fill = |builder: &mut KernelBuilder<'_>, qudit: Qudit, _, colour: usize| {
        let mut line = builder.drive_line(&qudit)?;
        let pulse = builder.square(40 + 8 * i64::try_from(colour).unwrap(), 0.2)?;
        builder.drive(&mut line, pulse)
    };
    for case in cases {
        let system = QuantumSystem::from_dict(&case.system).unwrap();
        let target = system.target().unwrap();
        let kernel = Kernel::new("host", &target, |builder| {
            let a = builder.qudit(0)?;
            let b = builder.qudit(1)?;
            let c = builder.qudit(2)?;
            let d = builder.qudit(3)?;
            let clock = builder.qudit(4)?;
            let mut a = builder.drive_line(&a)?;
            let mut b = builder.drive_line(&b)?;
            let mut c = builder.drive_line(&c)?;
            let mut d = builder.drive_line(&d)?;
            if case.busy {
                let mut busy = builder.drive_line(&clock)?;
                let pulse = builder.square(400, 0.1)?;
                builder.drive(&mut busy, pulse)?;
            }
            let mut clock = builder.readout_line(&clock)?;
            let pulse = builder.square(40, 0.1)?;
            for line in [&mut a, &mut b, &mut c, &mut d] {
                builder.drive(line, pulse)?;
            }
            builder.sync(&mut [
                (&mut a).into(),
                (&mut b).into(),
                (&mut c).into(),
                (&mut d).into(),
                (&mut clock).into(),
            ])?;
            builder.wait(&mut clock, 320)?;
            builder.sync(&mut [
                (&mut a).into(),
                (&mut b).into(),
                (&mut c).into(),
                (&mut d).into(),
                (&mut clock).into(),
            ])?;
            for line in [&mut a, &mut b, &mut c, &mut d] {
                builder.drive(line, pulse)?;
            }
            Ok(())
        })
        .unwrap();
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
