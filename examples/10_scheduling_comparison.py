# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Side-by-side comparison of ASAP, ALAP, and RCP scheduling policies.

Compiles a 4-qubit kernel with varying drive durations and a sync under
each policy, then prints the resulting timelines.
"""

import cudaq_pulse as pulse


@pulse.kernel
def four_qudit(qs, base_duration, duration_step, sigma):
    """Qubit i's pulses last base_duration + i * duration_step."""
    lines, tones = [], []
    for i in range(4):
        line = get_drive_line(qs[i])
        lines.append(line)
        tones.append(line.tone)
    durations = [base_duration + i * duration_step for i in range(4)]
    for i in range(4):
        drive(lines[i], gaussian(durations[i], 0.25, sigma), tone=tones[i])
    sync(lines[0], lines[1], lines[2], lines[3])
    for i in range(4):
        drive(lines[i], gaussian(durations[i], 0.25, sigma), tone=tones[i])


def print_timeline(scheduled: pulse.ScheduledKernel, label: str) -> int:
    """Pretty-print the scheduled drives and return the makespan."""
    print(f"\n  --- {label} ---")
    events = sorted(scheduled.schedule, key=lambda e: (e.start, e.line))
    for ev in events:
        end = ev.end
        print(f"    [{ev.start:5d} - {end:5d}]  line {ev.line}  {ev.kind}")
    return max(e.end for e in events)


def main():
    base_duration = 20 * pulse.ns
    duration_step = 10 * pulse.ns
    sigma = 5 * pulse.ns
    args = [qs.qudits[:4], base_duration, duration_step, sigma]
    # Past the two lanes ASAP and ALAP would be placed as RCP places the
    # kernel: they are compiled without lanes, RCP with them.
    lanes = pulse.ControlSystem(max_concurrent_drives=2, line_switch_penalty_cycles=5)
    totals = {}
    schedules = {}
    for policy in ("asap", "alap", "rcp"):
        control_system = lanes if policy == "rcp" else pulse.ControlSystem()
        scheduled = pulse.compile(
            four_qudit, schedule=policy, control_system=control_system, quantum_system=qs
        ).lower(*args)
        label = policy.upper()
        if policy == "rcp":
            label += f" (max {control_system.max_concurrent_drives} concurrent drives)"
        totals[policy] = (print_timeline(scheduled, label), scheduled.metrics.schedule_ms)
        schedules[policy] = list(scheduled.schedule)

    print("\n  Policy   Total cycles  Schedule ms")
    for policy, (total, ms) in totals.items():
        print(f"  {policy.upper():<8} {total:>9d}   {ms:>11.3f}")

    # ASAP and ALAP both finish in 200 cycles; RCP takes longer with only 2 lanes.
    assert totals["asap"][0] == 200
    assert totals["alap"][0] == 200
    assert totals["rcp"][0] > totals["asap"][0]

    # In RCP, no instant has more than max_concurrent_drives (2) drives active.
    rcp_drives = [ev for ev in schedules["rcp"] if ev.kind == "drive"]
    for instant in {ev.start for ev in rcp_drives}:
        active = sum(1 for ev in rcp_drives if ev.start <= instant < ev.end)
        assert active <= lanes.max_concurrent_drives

    # In ALAP, the four drives before the sync all end at the same cycle.
    alap_by_line: dict = {}
    for ev in schedules["alap"]:
        if ev.kind == "drive":
            alap_by_line.setdefault(ev.line, []).append(ev)
    assert len(alap_by_line) == 4
    first_ends = {min(evs, key=lambda e: e.start).end for evs in alap_by_line.values()}
    assert len(first_ends) == 1


if __name__ == "__main__":
    qs = pulse.quantum_system("transmon_surface17")
    main()
