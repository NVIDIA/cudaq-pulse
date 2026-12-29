// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { formatValue } from "../../components/sweeps/sweepData";
import { SERIES_COLORS } from "./format";
import "./calibration.css";

export interface RevisionPoint {
  id: string;
  parameter: string;
  status: string;
  value: number;
  unit?: string;
  createdAt?: string;
}

function timeOf(point: RevisionPoint) {
  const time = point.createdAt ? Date.parse(point.createdAt) : NaN;
  return Number.isFinite(time) ? time : undefined;
}

/** One lane per parameter (each with its own value range) on a shared creation-time or revision-order axis. */
export default function RevisionsChart({ points, onOpen }: { points: RevisionPoint[]; onOpen: (id: string) => void }) {
  if (!points.length) return null;
  const times = points.map(timeOf);
  const timed = times.every(time => time !== undefined);
  const xs = timed ? times as number[] : points.map((_, index) => index);
  const first = Math.min(...xs), last = Math.max(...xs);
  const xAt = (index: number) => last > first ? 4 + (xs[index] - first) / (last - first) * 92 : 50;
  const parameters = [...new Set(points.map(point => point.parameter))];
  const describeX = (x: number) => timed ? new Date(x).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })
    : `Revision ${x + 1}`;

  return (
    <div className="revisions-chart" role="group" aria-label="Calibrated values by revision">
      {parameters.map((parameter, lane) => {
        const color = SERIES_COLORS[lane % SERIES_COLORS.length];
        const members = points.flatMap((point, index) => point.parameter === parameter ? [{ point, index }] : [])
          .sort((left, right) => xs[left.index] - xs[right.index]);
        const values = members.map(({ point }) => point.value);
        const min = Math.min(...values), max = Math.max(...values);
        const yAt = (value: number) => max > min ? 88 - (value - min) / (max - min) * 76 : 50;
        const unit = members.find(({ point }) => point.unit)?.point.unit ?? "";
        return (
          <div key={parameter} className="revisions-lane">
            <div className="revisions-lane__head">
              <span className="revisions-lane__swatch" style={{ background: color }} aria-hidden="true" />
              <span className="revisions-lane__name">{parameter}</span>
              <span className="revisions-lane__range">
                {min === max ? formatValue(min, 4) : `${formatValue(min, 4)} – ${formatValue(max, 4)}`}{unit ? " " + unit : ""}
              </span>
            </div>
            <div className="revisions-lane__plot">
              <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
                <polyline fill="none" stroke={color} strokeWidth="1.5" vectorEffect="non-scaling-stroke"
                  points={members.map(({ point, index }) => `${xAt(index)},${yAt(point.value)}`).join(" ")} />
              </svg>
              {members.map(({ point, index }) => (
                <button key={point.id} type="button"
                  className={`revisions-point ${point.status === "proposed" ? "is-proposed" : ""}`}
                  style={{ left: `${xAt(index)}%`, top: `${yAt(point.value)}%`, color }}
                  aria-label={`${parameter} = ${[formatValue(point.value), point.unit].filter(Boolean).join(" ")}, ${point.status}, open record`}
                  title={`${formatValue(point.value)}${point.unit ? " " + point.unit : ""} · ${point.status} · ${describeX(xs[index])}`}
                  onClick={() => onOpen(point.id)} />
              ))}
            </div>
          </div>
        );
      })}
      <div className="revisions-chart__axis" aria-hidden="true">
        <span>{describeX(first)}</span>
        <span>{timed ? "Created" : "Revision order"}</span>
        <span>{describeX(last)}</span>
      </div>
    </div>
  );
}
