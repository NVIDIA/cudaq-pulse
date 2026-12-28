// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef, useState } from "react";
import "./calibration.css";

/** Short monospace hash with a copy button; the full value stays in the title and accessible text. */
export default function ShaBadge({ value, kind = "revision" }: { value: string; kind?: string }) {
  const [status, setStatus] = useState<"" | "copied" | "failed">("");
  const timer = useRef<number>();
  useEffect(() => () => window.clearTimeout(timer.current), []);
  const short = value.slice(0, 8);

  async function copy() {
    try {
      if (!navigator.clipboard) throw new Error("Clipboard unavailable");
      await navigator.clipboard.writeText(value);
      setStatus("copied");
    } catch {
      setStatus("failed");
    }
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setStatus(""), 1600);
  }

  return <span className="sha-badge">
    <code className="sha-badge__value" title={value}>{short}</code>
    {short !== value && <span className="sr-only">{value}</span>}
    <button type="button" className="sha-badge__copy" aria-label={`Copy ${kind} ${short}`} title={`Copy full ${kind} ${value}`}
      onClick={() => void copy()}>
      {status === "copied" ? "Copied" : status === "failed" ? "Copy failed" : "Copy"}
    </button>
    <span role="status" className="sr-only">
      {status === "copied" ? `Copied ${kind} ${short}.` : status === "failed" ? "Copy unavailable. Select the hash text instead." : ""}
    </span>
  </span>;
}
