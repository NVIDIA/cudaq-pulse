// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import Panel from "../components/common/Panel";
import { prefersReducedMotion } from "../design/motion";
import RevisionsChart, { type RevisionPoint } from "./calibration/RevisionsChart";
import ShaBadge from "./calibration/ShaBadge";
import "./calibration/calibration.css";
import { rpc } from "./rpc";

interface Calibration {
  id: string;
  parameter: string;
  status: string;
  run_id: string;
  backend: string;
  target: string;
  created_at?: string;
  analysis: { value?: number; unit?: string; method?: string; point_index?: number };
}

export default function PulseCalibration({ refreshKey = 0 }: { refreshKey?: number }) {
  const [records, setRecords] = useState<Calibration[]>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState("");
  const [search] = useSearchParams();
  const selected = search.get("revision");
  const [highlight, setHighlight] = useState("");
  const highlightTimer = useRef<number>();
  useEffect(() => {
    let active = true;
    setError("");
    rpc<Calibration[]>("list_calibrations").then(items => {
      if (active) setRecords(items);
    }).catch(cause => {
      if (active) setError(cause instanceof Error ? cause.message : String(cause));
    });
    return () => { active = false; };
  }, [refreshKey]);
  useEffect(() => {
    if (selected && records?.some(record => record.id === selected)) {
      document.getElementById(`calibration-record-${selected}`)?.scrollIntoView?.({ block: "nearest" });
    }
  }, [records, selected]);
  useEffect(() => () => window.clearTimeout(highlightTimer.current), []);

  const points = useMemo<RevisionPoint[]>(() => (records ?? []).flatMap(record => {
    const value = record.analysis.value;
    return typeof value === "number" && Number.isFinite(value) ? [{
      id: record.id, parameter: record.parameter, status: record.status, value, unit: record.analysis.unit, createdAt: record.created_at,
    }] : [];
  }), [records]);

  async function promote(id: string) {
    setBusy(id);
    setError("");
    try {
      const change = await rpc<Calibration>("promote_calibration", { id });
      setRecords(items => items?.map(item => item.id === id ? change : item));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setBusy("");
    }
  }

  function openRecord(id: string) {
    const element = document.getElementById(`calibration-record-${id}`);
    if (!element) return;
    element.scrollIntoView({ block: "nearest", behavior: prefersReducedMotion() ? "auto" : "smooth" });
    element.focus({ preventScroll: true });
    setHighlight(id);
    window.clearTimeout(highlightTimer.current);
    highlightTimer.current = window.setTimeout(() => setHighlight(""), 2400);
  }

  return <div id="archive" className="min-w-0 scroll-mt-24">
      <Panel title="Calibration revisions">
        {error && <p role="alert" className="text-xs text-[var(--pl-danger-fg)]">{error}</p>}
        {!records && !error && <p role="status" className="text-sm text-[var(--muted)]">Loading revisions…</p>}
        {records?.length === 0 && <div className="pl-empty">
          <p>No calibration revisions are recorded in this project.</p>
        </div>}
        {points.length > 0 && <div className="mb-3"><RevisionsChart points={points} onOpen={openRecord} /></div>}
        <ul className="space-y-2">
          {records?.map(record => <li key={record.id} id={`calibration-record-${record.id}`} tabIndex={-1}
            aria-current={record.id === selected ? true : undefined}
            className={`calibration-record space-y-2 text-xs ${(highlight === record.id || selected === record.id) ? "is-highlighted" : ""}`}>
            <strong className="break-all">{record.parameter}</strong>
            <p className="text-[var(--muted)]">{[record.analysis.value, record.analysis.unit, record.target, record.backend, record.status].filter(value => value !== undefined).join(" · ")}</p>
            <div className="calibration-record__hashes">
              <span>Revision <ShaBadge value={record.id} /></span>
              <span>Run <ShaBadge value={record.run_id} kind="run" /></span>
            </div>
            <div className="flex flex-wrap gap-3">
              <Link className="text-[var(--accent-text)]" to={{ pathname: "/run",
                search: new URLSearchParams({ run: record.run_id,
                  ...(record.analysis.point_index !== undefined ? { point: String(record.analysis.point_index) } : {}) }).toString(),
                hash: "recorded-run" }}>Source run</Link>
              {record.status === "proposed" && <button type="button" disabled={Boolean(busy)} className="text-[var(--accent-text)]"
                onClick={() => void promote(record.id)}>Promote calibration</button>}
            </div>
          </li>)}
        </ul>
      </Panel>
  </div>;
}
