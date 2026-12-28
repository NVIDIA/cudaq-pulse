// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from "react";
import { rpc } from "./rpc";

export interface ToolchainAccess {
  version: number;
  openSettings: (field?: string) => void;
}

type Readiness = {
  status: "ready" | "missing" | "unchecked";
  adapter: string;
  checks: Array<{ id: string; field?: string; status: Readiness["status"]; message: string }>;
};

export default function ToolchainReadiness({ path, revision, action, access }: {
  path?: string;
  revision?: string;
  action: "compile" | "run";
  access: ToolchainAccess;
}) {
  const [refresh, setRefresh] = useState(0);
  const [result, setResult] = useState<{ key: string; value?: Readiness; error?: string }>();
  const key = JSON.stringify([path, revision, action, access.version, refresh]);

  useEffect(() => {
    if (!path) return;
    let current = true;
    rpc<Readiness>("toolchain_readiness", { path, action }).then(value => {
      if (current) setResult({ key, value });
    }).catch(error => {
      if (current) setResult({ key, error: error instanceof Error ? error.message : String(error) });
    });
    return () => { current = false; };
  }, [key, path, action]);

  const current = result?.key === key ? result : undefined;
  const missing = current?.value?.checks.filter(check => check.status === "missing") ?? [];
  if (!missing.length && !current?.error) return null;

  return <div className="min-w-0 space-y-2 rounded-md border border-amber-500/50 bg-[var(--panel)] px-3 py-2 text-xs">
    <div aria-live="polite">
      <p className="font-semibold">{missing.length ? "Project toolchain needs setup" : "Toolchain check unavailable"}</p>
      {missing.map(check => <p className="break-words text-[var(--muted)]" key={check.id}>{check.message}</p>)}
      {current?.error && <p className="break-words text-[var(--muted)]">{current.error}</p>}
    </div>
    <div className="flex flex-wrap gap-3">
      <button type="button" className="font-semibold text-[var(--accent)] hover:underline"
        onClick={() => access.openSettings(missing[0]?.field)}>Open project environment</button>
      <button type="button" className="text-[var(--muted)] hover:underline"
        onClick={() => setRefresh(value => value + 1)}>Check again</button>
    </div>
  </div>;
}
