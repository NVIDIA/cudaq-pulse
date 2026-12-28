// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useState } from "react";
import type { QubitField } from "../calibrationData";
import { formatQuantity } from "./format";
import "./calibration.css";

/** Dot per qubit for one numeric field; clicking a dot selects that qubit. */
export default function QubitValueChart({ fields, ids, selected, onSelect }: {
  fields: QubitField[]; ids: number[]; selected?: number; onSelect: (id: number) => void;
}) {
  const [choice, setChoice] = useState<string>();
  const field = fields.find(item => item.field === choice) ?? fields.find(item => /frequency/.test(item.field)) ?? fields[0];
  if (!field) return null;
  const shown = ids.filter(id => field.values.has(id));
  const numbers = shown.map(id => field.values.get(id)!);
  const min = Math.min(...numbers), max = Math.max(...numbers);
  const pad = max > min ? (max - min) * 0.12 : Math.abs(max) * 0.1 || 1;
  const low = min - pad, high = max + pad;
  const height = (value: number) => (value - low) / (high - low) * 100;

  return (
    <div className="qubit-chart">
      <div className="qubit-chart__head">
        <span className="pl-eyebrow">Per-qubit values</span>
        <select className="qubit-chart__select" aria-label="Chart field" value={field.field} onChange={event => setChoice(event.target.value)}>
          {fields.map(item => <option key={item.field} value={item.field}>{item.label}{item.unit ? ` (${item.unit})` : ""}</option>)}
        </select>
      </div>
      <div className="qubit-chart__body">
        <div className="qubit-chart__scale" aria-hidden="true">
          <span>{formatQuantity(max, field.unit)}</span>
          <span>{formatQuantity(min, field.unit)}</span>
        </div>
        <div className="qubit-chart__plot">
          {shown.map((id, index) => {
            const value = numbers[index];
            const active = selected === id;
            return (
              <div key={id} className="qubit-chart__column">
                <div className="qubit-chart__lane">
                  <span className="qubit-chart__stem" style={{ height: `${height(value)}%` }} aria-hidden="true" />
                  <button type="button" className={`qubit-chart__dot ${active ? "is-active" : ""}`} aria-pressed={active}
                    aria-label={`Select q${id}, ${field.label} ${formatQuantity(value, field.unit)}`}
                    title={`q${id} · ${formatQuantity(value, field.unit)}`}
                    style={{ bottom: `${height(value)}%` }} onClick={() => onSelect(id)} />
                </div>
                <span className="qubit-chart__label" aria-hidden="true">q{id}</span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
