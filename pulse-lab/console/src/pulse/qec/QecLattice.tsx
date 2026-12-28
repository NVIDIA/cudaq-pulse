// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useMemo, type KeyboardEvent } from "react";
import type { DetectorRow, StarterFixture } from "../starterDetectors";
import { isPlanarLattice, latticeBounds, plaquettes, roundFaults, type InjectedFaults } from "./geometry";

type Props = {
  fixture: StarterFixture; roundIndex: number; rows: DetectorRow[]; selected: string; hovered?: string;
  pop: boolean; select: (id: string) => void; hover: (id?: string) => void;
  faultMode?: boolean; injected?: InjectedFaults; faultHint?: string;
  cycleDataFault?: (qubit: number) => void; toggleReadoutFault?: (check: string) => void;
};

export default function QecLattice({
  fixture, roundIndex, rows, selected, hovered, pop, select, hover, faultMode = false, injected, faultHint, cycleDataFault, toggleReadoutFault,
}: Props) {
  const layout = useMemo(() => {
    const shapes = plaquettes(fixture);
    const spacing = Math.min(...fixture.qubits.flatMap((a, i) => fixture.qubits.slice(i + 1).map(b => Math.hypot(a[0] - b[0], a[1] - b[1]))));
    const planar = isPlanarLattice(fixture);
    const edges = planar ? fixture.qubits.flatMap((a, i) => fixture.qubits.slice(i + 1).flatMap((b, j) =>
      Math.hypot(a[0] - b[0], a[1] - b[1]) <= spacing * 1.01 ? [[i, i + 1 + j] as const] : [])) : [];
    return { shapes, edges, bounds: latticeBounds(fixture), radius: Math.min(4.6, spacing * 0.21), font: Math.min(4, spacing * 0.17) };
  }, [fixture]);
  const faults = roundFaults(fixture, roundIndex);
  const { shapes, edges, bounds, radius, font } = layout;
  const detector = new Map(rows.map(row => [row.check.id, row.detector]));
  const selectedShape = shapes.find(shape => shape.check.id === selected);
  const hoveredShape = hovered && hovered !== selected ? shapes.find(shape => shape.check.id === hovered) : undefined;
  const support = new Set(selectedShape?.check.support);
  const roundNumber = fixture.rounds[roundIndex]?.number;

  function activateCheck(id: string) {
    if (faultMode) toggleReadoutFault?.(id);
    select(id);
  }

  function onKey(event: KeyboardEvent<SVGGElement>, activate: () => void) {
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    event.stopPropagation();
    activate();
  }

  return <div className={`qec-lattice${faultMode ? " is-injecting" : ""}`} role="group" aria-label="Stabilizer support diagram">
    <svg className="qec-lattice__svg" viewBox={`${bounds.x} ${bounds.y} ${bounds.width} ${bounds.height}`}
      preserveAspectRatio="xMidYMid meet">
      <g aria-hidden="true">
        {edges.map(([a, b]) => <line key={`${a}-${b}`} className="qec-edge" x1={fixture.qubits[a][0]} y1={fixture.qubits[a][1]}
          x2={fixture.qubits[b][0]} y2={fixture.qubits[b][1]} />)}
      </g>
      {shapes.map(({ check, path, label, spokes }) => {
        const fired = detector.get(check.id) === 1;
        const readout = faults.measurement === check.id;
        const injectedReadout = injected?.readout.has(check.id) ?? false;
        const basis = check.basis.toLowerCase();
        return <g key={check.id} role="button" tabIndex={0} aria-label={`Select check ${check.id} on diagram`}
          aria-pressed={check.id === selected} aria-describedby={faultMode ? faultHint : undefined}
          onClick={() => activateCheck(check.id)} onKeyDown={event => onKey(event, () => activateCheck(check.id))}
          onMouseEnter={() => hover(check.id)} onMouseLeave={() => hover(undefined)}
          className={`qec-check qec-check--${basis}${fired ? " is-fired" : ""}${check.id === hovered ? " is-hovered" : ""}${check.id === selected ? " is-selected" : ""}`}>
          <g key={pop && fired ? roundNumber : "static"} className={pop && fired ? "qec-pop" : undefined}>
            {fired && <path className="qec-glow" d={path} />}
            <path className="qec-plaquette" d={path} />
            {readout && <path className="qec-readout" d={path} />}
            {injectedReadout && <path className="qec-readout qec-readout--injected" d={path} />}
            <path className="qec-focus" d={path} />
          </g>
          {spokes && <rect className="qec-marker" x={label[0] - font * 1.45} y={label[1] - font * 0.95} width={font * 2.9} height={font * 1.9} rx={font * 0.45} />}
          <text className="qec-check__label" x={label[0]} y={label[1]} fontSize={font}>{check.id}</text>
          {readout && <g className="qec-flag">
            <rect x={label[0] + font * 1.1} y={label[1] - font * 2.1} width={font * 1.3} height={font * 1.3} rx={font * 0.25} />
            <text x={label[0] + font * 1.75} y={label[1] - font * 1.45} fontSize={font * 0.85}>M</text>
          </g>}
          {injectedReadout && <g className="qec-injected qec-injected--readout">
            <rect x={label[0] - font * 2.4} y={label[1] - font * 2.1} width={font * 1.3} height={font * 1.3} rx={font * 0.25} />
            <text x={label[0] - font * 1.75} y={label[1] - font * 1.45} fontSize={font * 0.85}>M</text>
          </g>}
        </g>;
      })}
      <g aria-hidden="true" className="qec-overlay">
        {[hoveredShape, selectedShape].map(shape => shape && <g key={shape.check.id}
          className={shape === selectedShape ? "qec-overlay--selected" : "qec-overlay--hovered"}>
          <path d={shape.path} />
          {shape.check.support.map(qubit => {
            const [x, y] = fixture.qubits[qubit];
            const [dx, dy] = [x - shape.label[0], y - shape.label[1]];
            const gap = Math.min(0.45, font * 1.5 / (Math.hypot(dx, dy) || 1));
            const end = Math.max(gap, 1 - radius / (Math.hypot(dx, dy) || 1));
            return <line key={qubit} x1={shape.label[0] + dx * gap} y1={shape.label[1] + dy * gap}
              x2={shape.label[0] + dx * end} y2={shape.label[1] + dy * end} />;
          })}
        </g>)}
      </g>
      {fixture.qubits.map(([x, y], index) => {
        const active = support.has(index);
        const paulis = [...faults.data.get(index) ?? []].sort();
        const userPauli = injected?.data.get(index);
        const label = `q${index}, data qubit ${index}${active ? " in this check" : ""}${userPauli ? `, injected ${userPauli} fault` : ""}`;
        const interactive = faultMode && cycleDataFault ? {
          role: "button", tabIndex: 0, "aria-describedby": faultHint,
          onClick: () => cycleDataFault(index), onKeyDown: (event: KeyboardEvent<SVGGElement>) => onKey(event, () => cycleDataFault(index)),
        } : { role: "img" };
        return <g key={index} {...interactive} aria-label={label}
          className={`qec-qubit${active ? " is-active" : ""}${paulis.length ? " is-faulted" : ""}${userPauli ? " is-injected" : ""}`}>
          <circle cx={x} cy={y} r={radius} />
          <text x={x} y={y} fontSize={font * 0.9}>q{index}</text>
          {paulis.length > 0 && <g key={faults.introduced === index ? roundNumber : "held"}
            className={`qec-badge qec-badge--${paulis.length > 1 ? "y" : paulis[0].toLowerCase()}${faults.introduced === index && pop ? " qec-pop" : ""}`}>
            <rect x={x + radius * 0.45} y={y - radius * 1.55} width={font * (0.75 + paulis.length * 0.65)} height={font * 1.3} rx={font * 0.3} />
            <text x={x + radius * 0.45 + font * (0.75 + paulis.length * 0.65) / 2} y={y - radius * 1.55 + font * 0.65} fontSize={font * 0.85}>{paulis.join("")}</text>
          </g>}
          {userPauli && <g className="qec-injected qec-injected--data">
            <rect x={x + radius * 0.45} y={y + radius * 0.25} width={font * 1.4} height={font * 1.3} rx={font * 0.3} />
            <text x={x + radius * 0.45 + font * 0.7} y={y + radius * 0.25 + font * 0.65} fontSize={font * 0.85}>{userPauli}</text>
          </g>}
        </g>;
      })}
    </svg>
  </div>;
}

export function QecLegend({ injected = false }: { injected?: boolean }) {
  const swatch = (className: string, content?: string) => <svg viewBox="0 0 16 12" className={`qec-legend__swatch ${className}`} aria-hidden="true">
    <rect x="1.5" y="1.5" width="13" height="9" rx="2.5" />
    {content && <text x="8" y="6.2">{content}</text>}
  </svg>;
  return <ul className="qec-legend" aria-label="Diagram legend">
    <li>{swatch("qec-legend--x")}X check</li>
    <li>{swatch("qec-legend--z")}Z check</li>
    <li>{swatch("qec-legend--event")}Detector event</li>
    <li>{swatch("qec-legend--fault", "X")}Data fault</li>
    <li>{swatch("qec-legend--readout", "M")}Readout fault</li>
    {injected && <>
      <li>{swatch("qec-legend--injected-data", "X")}Injected data fault</li>
      <li>{swatch("qec-legend--injected-readout", "M")}Injected readout fault</li>
    </>}
  </ul>;
}
