// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { RecordedReadoutRoute } from "./recordedTypes";

export default function RecordedReadoutRouting({ routes }: { routes: RecordedReadoutRoute[] }) {
  if (!routes.length) return null;
  return <div className="space-y-2 border-b border-[var(--border)] pb-3 text-xs">
    <h3 className="font-semibold">Recorded readout routing</h3>
    <p className="text-[var(--muted)]">The physical line place is the zero-based readout ordinal on its qudit.</p>
    <div role="region" aria-label="Recorded readout routing" tabIndex={0}
      className="max-h-56 overflow-auto rounded border border-[var(--border)] bg-[var(--bg)]">
      <table className="w-full text-left" aria-label="Recorded readout routes">
        <thead className="sticky top-0 bg-[var(--panel)] text-[var(--muted)]"><tr>
          {["Logical line", "Physical line place", "Qudit", "Controller", "Driver"].map(label =>
            <th key={label} scope="col" className="px-1.5 py-1.5 leading-tight sm:px-2">{label}</th>)}
        </tr></thead>
        <tbody className="font-mono tabular-nums">
          {routes.map((route, index) => <tr key={`${route.logicalLine}:${index}`} className="border-t border-[var(--border)]">
            <th scope="row" className="px-1.5 py-1 font-medium sm:px-2">{route.logicalLine}</th>
            <td className={`px-1.5 py-1 sm:px-2 ${route.physicalPlace === undefined ? "text-[var(--muted)]" : "font-semibold text-[var(--accent)]"}`}>
              {route.physicalPlace ?? "Unreported"}
            </td>
            {[route.qudit, route.controller, route.driver].map((value, column) =>
              <td key={column} className={`break-words px-1.5 py-1 sm:px-2${value === undefined ? " text-[var(--muted)]" : ""}`}>
                {value ?? "Unreported"}
              </td>)}
          </tr>)}
        </tbody>
      </table>
    </div>
  </div>;
}
