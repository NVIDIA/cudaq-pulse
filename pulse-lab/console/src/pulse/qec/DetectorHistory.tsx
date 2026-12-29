// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { StarterFixture } from "../starterDetectors";

type Props = {
  fixture: StarterFixture; roundIndex: number; selected: string; hovered?: string;
  choose: (roundIndex: number, check: string) => void; hover: (id?: string) => void;
  /** Checks whose current-round outcome differs from the recording because of user-injected faults. */
  injected?: ReadonlySet<string>; injectedNote?: string;
};

export default function DetectorHistory({ fixture, roundIndex, selected, hovered, choose, hover, injected, injectedNote }: Props) {
  return <div className="qec-history">
    <h3 className="qec-subhead">Detector history</h3>
    <div className="qec-history__scroll">
      <table aria-label="Detector history" className="qec-history__table">
        <thead>
          <tr>
            <th scope="col">Check</th>
            {fixture.rounds.map((round, index) => <th key={round.number} scope="col" className={index === roundIndex ? "is-current" : undefined}
              aria-current={index === roundIndex ? "step" : undefined}>
              <span className="sr-only">Round </span>{round.number}
            </th>)}
          </tr>
        </thead>
        <tbody>{fixture.checks.map((check, rowIndex) => <tr key={check.id}
          className={`${check.id === selected ? "is-selected" : ""}${check.id === hovered ? " is-hovered" : ""}`}
          onMouseEnter={() => hover(check.id)} onMouseLeave={() => hover(undefined)}>
          <th scope="row"><span className={`qec-basis qec-basis--${check.basis.toLowerCase()}`}>{check.id}</span></th>
          {fixture.rounds.map((round, index) => {
            const row = round.rows[rowIndex];
            const active = index === roundIndex && check.id === selected;
            const changed = index === roundIndex && injected?.has(check.id);
            return <td key={round.number} className={index === roundIndex ? "is-current" : undefined}>
              <button type="button" className={`qec-cell${row.detector ? " is-event" : ""}${changed ? " is-injected" : ""}`} aria-pressed={active}
                aria-label={`Round ${round.number} check ${check.id}: syndrome ${row.syndrome}, ${row.detector ? "detector event" : "no event"}`}
                aria-describedby={changed ? injectedNote : undefined}
                onClick={() => choose(index, check.id)}>
                <span className="qec-cell__bit">{row.syndrome}</span>
                <span className="qec-cell__dot" aria-hidden="true" />
                {changed && <span className="qec-cell__injected" aria-hidden="true">*</span>}
              </button>
            </td>;
          })}
        </tr>)}</tbody>
      </table>
    </div>
    <p className="qec-hint">Rows are checks, columns are rounds. A dot marks a detector event: the check changed since the previous round.
      {injected?.size ? " * marks an outcome changed by user-injected faults." : ""}</p>
  </div>;
}
