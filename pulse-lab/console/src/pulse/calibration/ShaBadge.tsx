// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import CopyButton from "../../design/CopyButton";
import "./calibration.css";

/** Short monospace hash with a copy button; the full value stays in the title and accessible text. */
export default function ShaBadge({ value, kind = "revision" }: { value: string; kind?: string }) {
  const short = value.slice(0, 8);

  return <span className="sha-badge flex-wrap">
    <code className="sha-badge__value" title={value}>{short}</code>
    {short !== value && <span className="sr-only">{value}</span>}
    <CopyButton className="sha-badge__copy" text={value}
      aria-label={`Copy ${kind} ${short}`} title={`Copy full ${kind} ${value}`} />
  </span>;
}
