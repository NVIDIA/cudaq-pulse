// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { DetectorRow, Stabilizer, StarterFixture } from "../starterDetectors";

export type Point = readonly [x: number, y: number];
export type Plaquette = { check: Stabilizer; path: string; label: Point; spokes: boolean };

const sub = (a: Point, b: Point): Point => [a[0] - b[0], a[1] - b[1]];
const cross = (o: Point, a: Point, b: Point) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
const length = ([x, y]: Point) => Math.hypot(x, y);
const centroid = (points: readonly Point[]): Point =>
  [points.reduce((sum, p) => sum + p[0], 0) / points.length, points.reduce((sum, p) => sum + p[1], 0) / points.length];
const fmt = (value: number) => Number(value.toFixed(2));

/** Convex hull ordered by angle around `center`; collinear points collapse to the two extremes. */
export function hullAround(points: readonly Point[], center: Point = centroid(points)): Point[] {
  const sorted = [...points].sort((a, b) => Math.atan2(a[1] - center[1], a[0] - center[0]) - Math.atan2(b[1] - center[1], b[0] - center[0]));
  const hull: Point[] = [];
  for (const point of sorted) {
    while (hull.length >= 2 && cross(hull[hull.length - 2], hull[hull.length - 1], point) <= 1e-9) hull.pop();
    hull.push(point);
  }
  while (hull.length >= 3 && cross(hull[hull.length - 2], hull[hull.length - 1], hull[0]) <= 1e-9) hull.pop();
  return hull;
}

function inside(point: Point, polygon: readonly Point[]) {
  if (polygon.length < 3) return false;
  const signs = polygon.map((vertex, index) => Math.sign(cross(vertex, polygon[(index + 1) % polygon.length], point)));
  return signs.every(sign => sign >= 0) || signs.every(sign => sign <= 0);
}

function roundedPolygon(points: readonly Point[], radius: number) {
  const corners = points.map((vertex, index) => {
    const before = points[(index + points.length - 1) % points.length];
    const after = points[(index + 1) % points.length];
    const r = Math.min(radius, length(sub(before, vertex)) / 2, length(sub(after, vertex)) / 2);
    const toward = (target: Point): Point => {
      const delta = sub(target, vertex);
      const scale = r / (length(delta) || 1);
      return [vertex[0] + delta[0] * scale, vertex[1] + delta[1] * scale];
    };
    return { vertex, enter: toward(before), exit: toward(after) };
  });
  return corners.map(({ vertex, enter, exit }, index) =>
    `${index ? "L" : "M"}${fmt(enter[0])} ${fmt(enter[1])}Q${fmt(vertex[0])} ${fmt(vertex[1])} ${fmt(exit[0])} ${fmt(exit[1])}`).join("") + "Z";
}

function capsule(a: Point, b: Point, radius: number) {
  const delta = sub(b, a);
  const unit = length(delta) || 1;
  const [nx, ny] = [-delta[1] / unit * radius, delta[0] / unit * radius];
  return `M${fmt(a[0] + nx)} ${fmt(a[1] + ny)}L${fmt(b[0] + nx)} ${fmt(b[1] + ny)}A${radius} ${radius} 0 0 0 ${fmt(b[0] - nx)} ${fmt(b[1] - ny)}`
    + `L${fmt(a[0] - nx)} ${fmt(a[1] - ny)}A${radius} ${radius} 0 0 0 ${fmt(a[0] + nx)} ${fmt(a[1] + ny)}Z`;
}

function halfDisc(a: Point, b: Point, toward: Point) {
  const radius = fmt(length(sub(b, a)) / 2);
  const sweep = cross(a, b, toward) < 0 ? 1 : 0;
  return `M${fmt(a[0])} ${fmt(a[1])}A${radius} ${radius} 0 0 ${sweep} ${fmt(b[0])} ${fmt(b[1])}Z`;
}

function extremes(points: readonly Point[]): [Point, Point] {
  let best: [Point, Point] = [points[0], points[0]];
  for (const a of points) for (const b of points) if (length(sub(a, b)) > length(sub(best[0], best[1]))) best = [a, b];
  return best;
}

/** True when every weight ≥ 3 check sits inside its own support, as in planar surface-code layouts. */
export function isPlanarLattice(fixture: StarterFixture) {
  const heavy = fixture.checks.filter(check => check.support.length >= 3);
  return heavy.length > 0 && heavy.every(check => inside(check.position, hullAround(check.support.map(q => fixture.qubits[q]))));
}

export function plaquettes(fixture: StarterFixture): Plaquette[] {
  const planar = isPlanarLattice(fixture);
  const spacing = Math.min(...fixture.qubits.flatMap((a, i) => fixture.qubits.slice(i + 1).map(b => length(sub(a, b)))));
  return fixture.checks.map(check => {
    const points = check.support.map(qubit => fixture.qubits[qubit] as Point);
    const position = check.position as Point;
    if (planar && points.length === 2) {
      const middle = centroid(points);
      return { check, path: halfDisc(points[0], points[1], position), spokes: false,
        label: [middle[0] + (position[0] - middle[0]) * 0.55, middle[1] + (position[1] - middle[1]) * 0.55] };
    }
    if (planar) return { check, path: roundedPolygon(hullAround(points, position), spacing * 0.06), label: position, spokes: false };
    // Codes whose checks share a support (Steane X/Z) are nudged toward their own marker so both stay visible.
    const center = centroid(points);
    const offset = sub(position, center);
    const nudge = Math.min(spacing * 0.16, length(offset)) / (length(offset) || 1);
    const shift = (p: Point): Point => [p[0] + offset[0] * nudge, p[1] + offset[1] * nudge];
    const hull = hullAround(points);
    if (hull.length < 3) {
      const [a, b] = extremes(points);
      return { check, path: capsule(shift(a), shift(b), spacing * (points.length === 2 ? 0.3 : 0.24)), label: position, spokes: true };
    }
    const inset = hull.map(p => shift([center[0] + (p[0] - center[0]) * 0.86, center[1] + (p[1] - center[1]) * 0.86]));
    return { check, path: roundedPolygon(inset, spacing * 0.2), label: position, spokes: true };
  });
}

export function latticeBounds(fixture: StarterFixture) {
  const points = [...fixture.qubits, ...fixture.checks.map(check => check.position)];
  const pad = 8;
  const xs = points.map(p => p[0]);
  const ys = points.map(p => p[1]);
  const [x, y] = [Math.min(...xs) - pad, Math.min(...ys) - pad];
  return { x, y, width: Math.max(...xs) + pad - x, height: Math.max(...ys) + pad - y };
}

export type RoundFaults = { data: Map<number, Set<"X" | "Z">>; introduced?: number; measurement?: string };

/** Data errors accumulated up to and including `roundIndex`, plus this round's readout fault. */
export function roundFaults(fixture: StarterFixture, roundIndex: number): RoundFaults {
  const data = new Map<number, Set<"X" | "Z">>();
  let introduced: number | undefined;
  for (const [index, round] of fixture.rounds.slice(0, roundIndex + 1).entries()) {
    const fault = round.fault;
    if (fault?.kind !== "data") continue;
    const paulis = data.get(fault.qubit) ?? new Set();
    if (paulis.has(fault.pauli)) paulis.delete(fault.pauli);
    else paulis.add(fault.pauli);
    if (paulis.size) data.set(fault.qubit, paulis);
    else data.delete(fault.qubit);
    if (index === roundIndex) introduced = fault.qubit;
  }
  const fault = fixture.rounds[roundIndex]?.fault;
  return { data, introduced, measurement: fault?.kind === "measurement" ? fault.check : undefined };
}

export type InjectedPauli = "X" | "Z" | "Y";
export type InjectedFaults = { data: ReadonlyMap<number, InjectedPauli>; readout: ReadonlySet<string> };
export const noInjectedFaults: InjectedFaults = { data: new Map(), readout: new Set() };

/** Cycles a user-injected data fault none → X → Z → Y → none. */
export function nextInjectedPauli(pauli?: InjectedPauli): InjectedPauli | undefined {
  return pauli === undefined ? "X" : pauli === "X" ? "Z" : pauli === "Z" ? "Y" : undefined;
}

/** Re-derives one round's rows with user-injected faults layered on the recorded outcomes. */
export function injectFaults(rows: DetectorRow[], { data, readout }: InjectedFaults): DetectorRow[] {
  if (!data.size && !readout.size) return rows;
  return rows.map(row => {
    const { check } = row;
    let parity = 0;
    for (const qubit of check.support) {
      const pauli = data.get(qubit);
      if (check.basis === "X" && (pauli === "Z" || pauli === "Y")) parity ^= 1;
      if (check.basis === "Z" && (pauli === "X" || pauli === "Y")) parity ^= 1;
    }
    const syndrome = (row.syndrome ^ parity ^ Number(readout.has(check.id))) as DetectorRow["syndrome"];
    return { ...row, syndrome, detector: (row.previous ^ syndrome) as DetectorRow["detector"] };
  });
}
