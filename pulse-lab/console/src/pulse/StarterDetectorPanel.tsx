// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useId, useMemo, useState, type KeyboardEvent } from "react";
import Panel from "../components/common/Panel";
import { Icon } from "../design/icons";
import { prefersReducedMotion } from "../design/motion";
import DetectorHistory from "./qec/DetectorHistory";
import { injectFaults, nextInjectedPauli, noInjectedFaults, type InjectedFaults } from "./qec/geometry";
import QecLattice, { QecLegend } from "./qec/QecLattice";
import RoundTransport, { roundInterval } from "./qec/RoundTransport";
import "./qec/qec.css";
import { demSource, detectorSupport, memoryCircuitSource, type StarterFixture } from "./starterDetectors";

const muted = "text-xs text-[var(--pl-fg-muted)]";
const link = "text-[var(--pl-accent-fg)] underline underline-offset-2";

function EventBit({ bit }: { bit: 0 | 1 }) {
  return <span className={`qec-event${bit ? " is-event" : ""}`}>{bit}<span className="sr-only sm:not-sr-only sm:ml-1">· {bit === 1 ? "Event" : "No event"}</span></span>;
}

export default function StarterDetectorPanel({ fixture }: { fixture: StarterFixture }) {
  const [roundIndex, setRound] = useState(1);
  const [selection, setSelection] = useState<string>();
  const [hovered, setHovered] = useState<string>();
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [pop, setPop] = useState(false);
  const [faultMode, setFaultMode] = useState(false);
  const [userFaults, setUserFaults] = useState<InjectedFaults & { fixture?: StarterFixture }>(noInjectedFaults);
  const faultHint = useId();
  const injectedNote = useId();
  const last = fixture.rounds.length - 1;
  const recorded = fixture.rounds[roundIndex];
  const injected = userFaults.fixture === fixture ? userFaults : noInjectedFaults;
  const hasInjected = injected.data.size > 0 || injected.readout.size > 0;
  const rows = useMemo(() => injectFaults(recorded.rows, injected), [recorded, injected]);
  const round = hasInjected ? { ...recorded, rows } : recorded;
  const rounds = hasInjected ? fixture.rounds.map((item, index) => index === roundIndex ? round : item) : fixture.rounds;
  const changed = new Set(rows.filter((row, index) => row.syndrome !== recorded.rows[index].syndrome).map(row => row.check.id));
  const selected = rows.find(row => row.check.id === selection) ?? rows.find(row => row.detector) ?? rows[0];
  const eventCount = rows.filter(row => row.detector).length;
  const injectedSummary = [
    ...[...injected.data].sort(([a], [b]) => a - b).map(([qubit, pauli]) => `${pauli} on q${qubit}`),
    ...[...injected.readout].sort().map(check => `readout flip on ${check}`),
  ].join(" · ");

  function updateFaults(change: (faults: InjectedFaults) => InjectedFaults) {
    setUserFaults(current => ({ ...change(current.fixture === fixture ? current : noInjectedFaults), fixture }));
  }

  function cycleDataFault(qubit: number) {
    updateFaults(({ data, readout }) => {
      const next = new Map(data);
      const pauli = nextInjectedPauli(next.get(qubit));
      if (pauli) next.set(qubit, pauli);
      else next.delete(qubit);
      return { data: next, readout };
    });
  }

  function toggleReadoutFault(check: string) {
    updateFaults(({ data, readout }) => {
      const next = new Set(readout);
      if (!next.delete(check)) next.add(check);
      return { data, readout: next };
    });
  }

  function go(index: number) {
    const next = Math.max(0, Math.min(last, index));
    if (next === roundIndex) return;
    setPop(!prefersReducedMotion());
    setRound(next);
  }

  function togglePlay() {
    if (playing) return setPlaying(false);
    if (roundIndex >= last) go(0);
    setPlaying(true);
  }

  useEffect(() => {
    if (!playing) return;
    const timer = window.setTimeout(() => {
      setPop(!prefersReducedMotion());
      setRound(Math.min(last, roundIndex + 1));
      if (roundIndex + 1 >= last) setPlaying(false);
    }, roundInterval / speed);
    return () => window.clearTimeout(timer);
  }, [last, playing, roundIndex, speed]);

  function onKeyDown(event: KeyboardEvent<HTMLElement>) {
    if (event.altKey || event.ctrlKey || event.metaKey || event.defaultPrevented) return;
    const target = event.target as HTMLElement;
    if (target.closest("input, select, textarea, [contenteditable='true']")) return;
    const actions: Record<string, () => void> = {
      ArrowLeft: () => go(roundIndex - 1), ArrowRight: () => go(roundIndex + 1), Home: () => go(0), End: () => go(last),
    };
    if (event.key === " " && !target.closest("button, a, summary, [role='button']")) actions[" "] = togglePlay;
    const action = actions[event.key];
    if (!action) return;
    event.preventDefault();
    action();
  }

  return <section id="detector-examples" className="qec min-w-0 scroll-mt-24" aria-label="Simulated detector examples" onKeyDown={onKeyDown}>
    <Panel title={`Detector examples · ${fixture.name}`} actions={<span className="pl-badge">Simulated</span>}>
      <div className="min-w-0 space-y-4 text-xs">
        <div className="space-y-1">
          <h3 className="text-sm font-semibold">{fixture.experiment}</h3>
          <p className="text-[var(--pl-fg-muted)]">{fixture.description}</p>
        </div>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
          <div className="pl-segmented" role="group" aria-label="Simulation round">
            {fixture.rounds.map((item, index) => <button key={item.number} type="button" aria-pressed={index === roundIndex}
              onClick={() => { go(index); setSelection(undefined); }}>Round {item.number}</button>)}
          </div>
          <span role="status" className={muted}>
            {round.label}{hasInjected ? " + user-injected faults" : ""} · {eventCount} detector {eventCount === 1 ? "event" : "events"}
          </span>
          <div className="qec-faults">
            <button type="button" className="pl-button pl-button--sm qec-fault-toggle" aria-pressed={faultMode}
              onClick={() => setFaultMode(on => !on)}>
              <Icon name="alert" size={13} aria-hidden="true" />Inject faults
            </button>
            {(faultMode || hasInjected) && <button type="button" className="pl-button pl-button--sm pl-button--quiet" disabled={!hasInjected}
              onClick={() => updateFaults(() => noInjectedFaults)}>Clear faults</button>}
          </div>
        </div>
        {faultMode && <p id={faultHint} className="qec-fault-hint">
          Fault injection is on. Activate a data qubit to cycle its Pauli fault X → Z → Y → none, or a check to toggle a readout fault.
        </p>}
        {hasInjected && <p id={injectedNote} className="qec-injected-note">
          <strong>User-injected</strong>, not part of the recorded example. Applied to Round {round.number}: {injectedSummary}.
        </p>}

        <RoundTransport rounds={rounds} index={roundIndex} go={go} playing={playing} togglePlay={togglePlay}
          speed={speed} setSpeed={setSpeed} />

        <div className="qec-layout">
          <div className="qec-layout__lattice space-y-2">
            <h3 className="qec-subhead">Stabilizer support</h3>
            <QecLattice fixture={fixture} roundIndex={roundIndex} rows={rows} selected={selected.check.id} hovered={hovered}
              pop={pop} select={setSelection} hover={setHovered} faultMode={faultMode} injected={injected} faultHint={faultHint}
              cycleDataFault={cycleDataFault} toggleReadoutFault={toggleReadoutFault} />
            <QecLegend injected={faultMode || hasInjected} />
          </div>
          <div className="qec-layout__data min-w-0 space-y-4">
            <DetectorHistory fixture={hasInjected ? { ...fixture, rounds } : fixture} roundIndex={roundIndex} selected={selected.check.id}
              hovered={hovered} hover={setHovered} choose={(index, check) => { go(index); setSelection(check); }}
              injected={changed} injectedNote={hasInjected ? injectedNote : undefined} />
            <div className="space-y-2">
              <h3 className="qec-subhead">Round {round.number} syndromes{hasInjected ? " · with user-injected faults" : ""}</h3>
              <div className="qec-table-wrap">
                <table aria-label="Simulated detector syndromes" className="qec-table">
                  <thead>
                    <tr>{["Check", "Pauli support", "Prior", "Syndrome", "Detector"].map(title =>
                      <th key={title} scope="col" className={title === "Pauli support" ? "hidden sm:table-cell" : undefined}>{title}</th>)}</tr>
                  </thead>
                  <tbody>{rows.map(row => <tr key={row.check.id}
                    className={`${row === selected ? "is-selected" : ""}${row.check.id === hovered ? " is-hovered" : ""}`}
                    onMouseEnter={() => setHovered(row.check.id)} onMouseLeave={() => setHovered(undefined)}>
                    <th scope="row">
                      <button type="button" aria-label={`Inspect check ${row.check.id}`} aria-pressed={row === selected}
                        onClick={() => setSelection(row.check.id)}
                        className={`qec-check-button qec-basis qec-basis--${row.check.basis.toLowerCase()}`}>{row.check.id}</button>
                      {changed.has(row.check.id) && <span className="qec-injected-tag">Injected</span>}
                    </th>
                    <td className="hidden font-mono sm:table-cell">{detectorSupport(row.check)}</td>
                    <td className="font-mono">{row.previous}</td>
                    <td className="font-mono">{row.syndrome}</td>
                    <td><EventBit bit={row.detector} /></td>
                  </tr>)}</tbody>
                </table>
              </div>
            </div>
            <dl aria-label="Selected simulated detector" className="qec-selected">
              <div>
                <dt className={muted}>Selected check</dt>
                <dd className="mt-1 font-mono">{selected.check.id} · {detectorSupport(selected.check)}</dd>
              </div>
              <div>
                <dt className={muted}>Round {round.number} comparison</dt>
                <dd className="mt-1 font-mono">{selected.previous} ⊕ {selected.syndrome} = {selected.detector}</dd>
              </div>
            </dl>
          </div>
        </div>

        <details className="qec-details">
          <summary className="font-semibold">CUDA-Q QEC detector definitions</summary>
          <p className={muted}>This deterministic parity model starts with a zero reference syndrome and applies the faults listed for each round. Check labels identify rows in this example. A detector fires when a check changes between consecutive outcomes. CUDA-Q QEC’s memory circuit also defines preparation and readout boundaries for the matching basis.</p>
          <p className={muted}>The stock check supports come from <code className="break-all">cudaq_qec.{fixture.code}</code>. For circuit-level noise, <code>dem_from_memory_circuit()</code> builds a <code>DetectorErrorModel</code> relating faults to detector events and logical observables.</p>
          <ul className="flex flex-wrap gap-x-3 gap-y-1">
            <li><a className={link} href={fixture.source} target="_blank" rel="noreferrer">Stock stabilizer source</a></li>
            <li><a className={link} href={memoryCircuitSource} target="_blank" rel="noreferrer">Detector construction</a></li>
            <li><a className={link} href={demSource} target="_blank" rel="noreferrer">Detector error model reference</a></li>
          </ul>
        </details>
      </div>
    </Panel>
  </section>;
}
