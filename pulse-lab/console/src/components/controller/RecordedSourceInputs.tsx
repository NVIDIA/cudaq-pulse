// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Link } from "react-router-dom";
import type { RecordedRun } from "./recordedTypes";

export default function RecordedSourceInputs({ run, point }: { run: RecordedRun; point?: number }) {
  if (!run.source_inputs?.length) return null;

  return <details className="border-t border-[var(--border)] pt-3 text-xs">
    <summary className="cursor-pointer font-semibold">Captured source inputs ({run.source_inputs.length})</summary>
    <ul className="mt-2 divide-y divide-[var(--border)]" aria-label="Captured source inputs">
      {run.source_inputs.map(({ path, revision }) => {
        const params = new URLSearchParams({ run: run.id, source: path, source_input: "1" });
        if (point !== undefined) params.set("point", String(point));
        return <li key={path} className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 py-2">
          <Link className="min-w-0 break-all font-mono text-[var(--accent)] underline underline-offset-2"
            to={{ pathname: "/", search: params.toString() }}>{path}</Link>
          <span className="font-mono text-[var(--muted)]" title={`SHA-256 ${revision}`}>{revision.slice(0, 12)}</span>
        </li>;
      })}
    </ul>
  </details>;
}
