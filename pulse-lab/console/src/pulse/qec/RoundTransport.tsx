// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Icon, type IconName } from "../../design/icons";
import type { DetectorRound } from "../starterDetectors";

export const playbackSpeeds = [0.5, 1, 2] as const;
export const roundInterval = 1200;

type Props = {
  rounds: DetectorRound[]; index: number; go: (index: number) => void;
  playing: boolean; togglePlay: () => void; speed: number; setSpeed: (speed: number) => void;
};

export default function RoundTransport({ rounds, index, go, playing, togglePlay, speed, setSpeed }: Props) {
  const last = rounds.length - 1;
  const counts = rounds.map(round => round.rows.filter(row => row.detector).length);
  const peak = Math.max(1, ...counts);
  const step = (label: string, icon: IconName, target: number, blocked: boolean) =>
    <button type="button" className="pl-button pl-button--quiet qec-transport__button" aria-label={label} title={label}
      aria-disabled={blocked || undefined} onClick={() => { if (!blocked) go(target); }}>
      <Icon name={icon} size={15} />
    </button>;

  return <div className="qec-transport">
    <div className="qec-transport__buttons">
      {step("First round", "skipStart", 0, index === 0)}
      {step("Previous round", "stepBack", index - 1, index === 0)}
      <button type="button" className="pl-button pl-button--primary qec-transport__play" aria-label={playing ? "Pause rounds" : "Play rounds"}
        title={playing ? "Pause rounds" : "Play rounds"} onClick={togglePlay}>
        <Icon name={playing ? "pause" : "play"} size={14} />
      </button>
      {step("Next round", "stepForward", index + 1, index === last)}
      {step("Last round", "skipEnd", last, index === last)}
    </div>
    <div className="qec-scrubber">
      <div className="qec-scrubber__marks" aria-hidden="true">
        {counts.map((count, round) => <span key={round} className={`qec-scrubber__mark${round === index ? " is-current" : ""}`}
          style={{ left: `calc(var(--qec-thumb) / 2 + (100% - var(--qec-thumb)) * ${last ? round / last : 0.5})` }}>
          <span className="qec-scrubber__bar" style={{ height: `${0.15 + count / peak}rem` }} data-empty={count ? undefined : ""} />
          <span className="qec-scrubber__count">{count}</span>
        </span>)}
      </div>
      <input type="range" className="qec-scrubber__input" aria-label="Round scrubber" min={1} max={rounds.length} step={1}
        value={index + 1} aria-valuetext={`Round ${index + 1} of ${rounds.length}`}
        onChange={event => go(Number(event.target.value) - 1)} />
      <div className="qec-scrubber__ticks" aria-hidden="true">
        {rounds.map((round, position) => <span key={round.number} className={position === index ? "is-current" : undefined}
          style={{ left: `calc(var(--qec-thumb) / 2 + (100% - var(--qec-thumb)) * ${last ? position / last : 0.5})` }}>{round.number}</span>)}
      </div>
    </div>
    <select className="qec-transport__speed" aria-label="Playback speed" value={speed} onChange={event => setSpeed(Number(event.target.value))}>
      {playbackSpeeds.map(value => <option key={value} value={value}>{value}×</option>)}
    </select>
  </div>;
}
