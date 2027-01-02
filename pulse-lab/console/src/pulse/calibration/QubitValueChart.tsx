// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef, useState } from "react";
import type { QubitField } from "../calibrationData";
import { formatQuantity } from "./format";
import "./calibration.css";

/** Dot per qudit for one numeric field. A dot selects its qudit. */
export default function QubitValueChart({ fields, ids, labels, selected, onSelect }: {
  fields: QubitField[]; ids: number[]; labels: ReadonlyMap<string | number, string | undefined>;
  selected?: number; onSelect: (id: number) => void;
}) {
  const [choice, setChoice] = useState<string>();
  const [hasOverflow, setHasOverflow] = useState(false);
  const plotRef = useRef<HTMLDivElement>(null);
  const field = fields.find(item => item.field === choice) ?? fields.find(item => /frequency/.test(item.field)) ?? fields[0];
  const shown = field ? ids.filter(id => field.values.has(id)) : [];
  const numbers = field ? shown.map(id => field.values.get(id)!) : [];
  const min = Math.min(...numbers), max = Math.max(...numbers);
  const pad = max > min ? (max - min) * 0.12 : Math.abs(max) * 0.1 || 1;
  const low = min - pad, high = max + pad;
  const height = (value: number) => (value - low) / (high - low) * 100;

  useEffect(() => {
    const plot = plotRef.current;
    if (!plot) return;
    // Only columns past the right edge need the fade and hint.
    const measure = () => setHasOverflow(plot.scrollLeft + plot.clientWidth < plot.scrollWidth - 1);
    measure();
    window.addEventListener("resize", measure);
    plot.addEventListener("scroll", measure, { passive: true });
    const observer = typeof ResizeObserver === "undefined" ? undefined : new ResizeObserver(measure);
    observer?.observe(plot);
    return () => {
      window.removeEventListener("resize", measure);
      plot.removeEventListener("scroll", measure);
      observer?.disconnect();
    };
  }, [shown.length]);

  useEffect(() => {
    if (selected === undefined || !plotRef.current) return;
    const plot = plotRef.current;
    const active = plot.querySelector<HTMLElement>(".qubit-chart__dot.is-active");
    if (!active) return;
    const plotBounds = plot.getBoundingClientRect();
    const activeBounds = active.getBoundingClientRect();
    if (activeBounds.left < plotBounds.left) {
      plot.scrollLeft += activeBounds.left - plotBounds.left;
    } else if (activeBounds.right > plotBounds.right) {
      plot.scrollLeft += activeBounds.right - plotBounds.right;
    }
  }, [selected]);

  if (!field) return null;

  return (
    <div className="qubit-chart">
      <div className="qubit-chart__head">
        <span className="pl-eyebrow">Per-qudit values</span>
        <select className="qubit-chart__select" aria-label="Chart field" value={field.field} onChange={event => setChoice(event.target.value)}>
          {fields.map(item => <option key={item.field} value={item.field}>{item.label}{item.unit ? ` (${item.unit})` : ""}</option>)}
        </select>
      </div>
      <div className="qubit-chart__body">
        <div className="qubit-chart__scale" aria-hidden="true">
          <span>{formatQuantity(max, field.unit)}</span>
          <span>{formatQuantity(min, field.unit)}</span>
        </div>
        <div className={`qubit-chart__scroll ${hasOverflow ? "has-overflow" : ""}`}>
          <div className="qubit-chart__plot" ref={plotRef}>
            {shown.map((id, index) => {
            const value = numbers[index];
            const active = selected === id;
            const label = labels.get(id) ?? `q${id}`;
            const name = label === `q${id}` ? label : `${label} (q${id})`;
            return (
              <div key={id} className="qubit-chart__column">
                <div className="qubit-chart__lane">
                  <span className="qubit-chart__stem" style={{ height: `${height(value)}%` }} aria-hidden="true" />
                  <button type="button" className={`qubit-chart__dot ${active ? "is-active" : ""}`} aria-pressed={active}
                    aria-label={`Select ${name}, ${field.label} ${formatQuantity(value, field.unit)}`}
                    title={`${name} · ${formatQuantity(value, field.unit)}`}
                    style={{ bottom: `${height(value)}%` }} onClick={() => onSelect(id)} />
                </div>
                <span className="qubit-chart__label" aria-hidden="true">{label}</span>
              </div>
            );
            })}
          </div>
        </div>
      </div>
      {hasOverflow && <span className="qubit-chart__scroll-hint">Scroll to see more qudits</span>}
    </div>
  );
}
