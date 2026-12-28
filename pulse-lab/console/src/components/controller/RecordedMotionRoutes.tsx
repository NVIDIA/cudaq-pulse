// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useId, useRef, useState } from "react";
import ReactFlow, { Background, MarkerType, type Edge, type Node, type ReactFlowInstance } from "reactflow";
import "reactflow/dist/style.css";
import { rpc } from "../../pulse/rpc";
import { parseTargetProfile, type HardwareSite } from "../topology/workspaceHardware";
import { formatValue, operationTone, record, scalar, type RecordedRun, type ScheduleEvent } from "./recordedTypes";

const noSites: HardwareSite[] = [];
const fit = { maxZoom: 1.25, padding: 0.24 };
const tone = operationTone("move");
const id = (value: unknown) =>
  typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
const site = (value: number | undefined) => value === undefined ? "Unknown site" : `Site ${value}`;
const carrier = (value: number | undefined) => value === undefined ? "Unknown carrier" : `Carrier ${value}`;

interface Transfer {
  carrier?: number;
  from?: number;
  to?: number;
}

function useRecordedSites(run: RecordedRun) {
  const options = run.recipe?.routine?.options;
  const path = [options?.system_file, options?.target_profile, options?.target_json].find(
    (name): name is string => typeof name === "string" && Object.prototype.hasOwnProperty.call(run.files ?? {}, name),
  );
  const key = path === undefined ? undefined : JSON.stringify([run.id, path]);
  const [state, setState] = useState<{ key: string; sites: HardwareSite[] }>();
  useEffect(() => {
    if (!key || !path) return;
    const snapshot = { key, path };
    let current = true;
    async function readSites() {
      let sites = noSites;
      try {
        const profile = await rpc<{ text: string }>("read_snapshot_file", { id: run.id, path: snapshot.path });
        sites = parseTargetProfile(JSON.parse(profile.text))?.sites ?? noSites;
      } catch { /* The recorded endpoints remain available without site geometry. */ }
      if (current) setState({ key: snapshot.key, sites });
    }
    void readSites();
    return () => { current = false; };
  }, [key, path, run.id]);
  return { sites: key && state?.key === key ? state.sites : noSites, loading: Boolean(key && state?.key !== key) };
}

function siteGraph(sites: HardwareSite[], transfers: Transfer[]) {
  const positions = sites.flatMap(site => {
    const siteId = id(site.id);
    const [x, y] = site.coordinates ?? [];
    return siteId !== undefined && Number.isFinite(x) && Number.isFinite(y)
      ? [{ id: siteId, x, y, zone: site.zones?.join(", ") }] : [];
  });
  if (!positions.length) return;
  const minX = positions.reduce((value, row) => Math.min(value, row.x), Infinity);
  const minY = positions.reduce((value, row) => Math.min(value, row.y), Infinity);
  const maxX = positions.reduce((value, row) => Math.max(value, row.x), -Infinity);
  const maxY = positions.reduce((value, row) => Math.max(value, row.y), -Infinity);
  const span = Math.max(maxX - minX, maxY - minY, 1);
  if (!Number.isFinite(span)) return;
  const scale = Math.max(172, Math.sqrt(positions.length) * 65) / span;
  const endpoints = new Set(transfers.flatMap(({ from, to }) => [from, to]));
  const byId = new Map(positions.map(row => [row.id, row]));
  const nodes: Node[] = positions.map(row => ({
    id: String(row.id), position: { x: (row.x - minX) * scale, y: (maxY - row.y) * scale },
    data: { label: <span title={`${site(row.id)} · (${formatValue(row.x)}, ${formatValue(row.y)}) µm${row.zone ? ` · ${row.zone}` : ""}`}>
      {row.id}
    </span> },
    style: {
      width: 42, padding: 3, borderRadius: 20, fontSize: 14,
      background: "var(--panel)", borderColor: endpoints.has(row.id) ? tone : "var(--border)",
      color: endpoints.has(row.id) ? tone : "var(--text)",
    },
    ariaLabel: `${site(row.id)}${row.zone ? ` · ${row.zone}` : ""}`,
  }));
  const edges: Edge[] = transfers.flatMap((transfer, index) => {
    if (transfer.from === undefined || transfer.to === undefined) return [];
    const origin = byId.get(transfer.from);
    const destination = byId.get(transfer.to);
    if (!origin || !destination || (origin.x === destination.x && origin.y === destination.y)) return [];
    return [{
      id: `move-${index}`, source: String(origin.id), target: String(destination.id), type: "straight",
      markerEnd: { type: MarkerType.ArrowClosed, color: tone },
      style: { stroke: tone, strokeWidth: 2.5 },
      ariaLabel: `${carrier(transfer.carrier)} from ${site(origin.id)} to ${site(destination.id)}`,
    }];
  });
  return { nodes, edges };
}

function durationRange(start: number | undefined, duration: number | undefined, unit: string) {
  if (start === undefined) return undefined;
  const format = unit === "cycles" ? (value: number) => String(value) : formatValue;
  const end = duration === undefined ? undefined : start + duration;
  if (end === undefined || !Number.isFinite(end) || (unit === "cycles" && !Number.isSafeInteger(end))) return `Starts at ${format(start)} ${unit}`;
  return `${format(start)}–${format(end)} ${unit}`;
}

function contextLabel(value: unknown) {
  const row = record(value);
  if (row.kind === "loop") {
    const trips = id(row.trips);
    const shift = scalar(row.shift_cycles);
    return trips === undefined ? undefined :
      `First iteration · ${trips} ${trips === 1 ? "trip" : "trips"}${shift === undefined ? "" : ` · shift ${formatValue(shift)} cycles`}`;
  }
  return row.kind === "branch" && (row.arm === "then" || row.arm === "else") ? `Conditional · ${row.arm} arm` : undefined;
}

export default function RecordedMotionRoutes({ run, schedule, moves, selected, onSelect }: {
  run: RecordedRun;
  schedule: unknown;
  moves: ScheduleEvent[];
  selected?: ScheduleEvent;
  onSelect: (index: number) => void;
}) {
  const heading = useId();
  const map = useRef<HTMLDivElement>(null);
  const flow = useRef<ReactFlowInstance>();
  const { sites, loading } = useRecordedSites(run);
  const move = selected?.kind === "move" ? selected : moves[0];
  const rows = Array.isArray(move.raw.moves) ? move.raw.moves : [];
  const transfers: Transfer[] = rows.map(value => {
    const row = record(value);
    return { carrier: id(row.carrier), from: id(row.from), to: id(row.to) };
  });
  const graph = siteGraph(sites, transfers);
  const recordedMotion = record(schedule).motion_events;
  const canonical = move.raw.id !== undefined && Array.isArray(recordedMotion)
    ? recordedMotion.find(row => record(row).id === move.raw.id) : undefined;
  const metadata = record(canonical ?? move.raw);
  const context = Array.isArray(metadata.context) ? metadata.context : [
    ...(Array.isArray(metadata.loop_trips) ? metadata.loop_trips.map(trips => ({ kind: "loop", trips })) : []),
    ...(Array.isArray(metadata.branch_arms) ? metadata.branch_arms.map(arm => ({ kind: "branch", arm })) : []),
  ];
  const details = context.map(contextLabel).filter(Boolean);
  const cycles = durationRange(id(move.raw.start_cycles), id(move.raw.duration_cycles), "cycles");
  const times = move.unit === "ns" ? durationRange(move.start, move.duration, "ns") : undefined;
  const nodeCount = graph?.nodes.length ?? 0;

  useEffect(() => {
    if (!map.current || typeof ResizeObserver === "undefined") return;
    let frame = 0;
    const observer = new ResizeObserver(() => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => { void flow.current?.fitView(fit); });
    });
    observer.observe(map.current);
    return () => { observer.disconnect(); cancelAnimationFrame(frame); };
  }, [nodeCount]);

  return <section aria-labelledby={heading} className="mt-2 min-w-0 space-y-3 rounded-lg border border-[var(--border)] bg-[var(--panel)] p-3 text-xs">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h3 id={heading} className="font-semibold">Recorded motion routes</h3>
      {moves.length > 1 && <label className="flex min-w-0 flex-wrap items-center gap-2 text-[var(--muted)]">Motion instruction
        <select value={move.index} onChange={event => onSelect(Number(event.currentTarget.value))}
          className="min-w-0 max-w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-[var(--text)]">
          {moves.map((entry, index) => <option key={entry.index} value={entry.index}>
            {`Move ${index + 1} · ${entry.lane}`}
          </option>)}
        </select>
      </label>}
    </div>
    <div className="grid min-w-0 gap-3 lg:grid-cols-2">
      <div className="min-w-0 space-y-2">
        <dl className="grid grid-cols-2 gap-2" aria-label="Recorded motion timing">
          <div className="min-w-0"><dt className="text-[var(--muted)]">Cycle range</dt><dd className="break-words font-mono">{cycles ?? "Unreported"}</dd></div>
          <div className="min-w-0"><dt className="text-[var(--muted)]">Time range</dt><dd className="break-words font-mono">{times ?? "Unreported"}</dd></div>
        </dl>
        {details.length > 0 && <p className="text-[var(--muted)]">{details.join(" · ")}</p>}
        {transfers.length ? <ul aria-label="Recorded site transfers" className="space-y-1">
          {transfers.map((transfer, index) => <li key={index} className="flex flex-wrap items-center gap-x-2 gap-y-1 rounded border border-[var(--border)] px-2 py-2">
            <span className="font-semibold">{carrier(transfer.carrier)}</span>
            <span className="break-words font-mono">{site(transfer.from)} → {site(transfer.to)}</span>
          </li>)}
        </ul> : <p className="text-[var(--muted)]">Transfer endpoints were unreported.</p>}
      </div>
      {graph ? <div className="min-w-0 space-y-1">
        <div ref={map} role="region" aria-label="Recorded site topology"
          className="h-48 overflow-hidden rounded border border-[var(--border)] bg-[var(--bg)] [&_[class*='handle']]:opacity-0">
          <ReactFlow nodes={graph.nodes} edges={graph.edges} fitView fitViewOptions={fit}
            onInit={instance => { flow.current = instance; }} nodesDraggable={false} nodesConnectable={false}
            nodesFocusable={false} edgesFocusable={false} elementsSelectable={false} zoomOnScroll={false}
            nodeOrigin={[0.5, 0.5]} onlyRenderVisibleElements>
            <Background color="var(--grid)" gap={16} />
          </ReactFlow>
        </div>
        <div className="flex items-center justify-between gap-2 text-[var(--muted)]">
          <span>Captured sites · XY plane (µm)</span>
          <button type="button" onClick={() => void flow.current?.fitView(fit)}
            className="shrink-0 rounded border border-[var(--border)] px-2 py-1 hover:border-[var(--accent)]">Fit map</button>
        </div>
      </div> : <p className="text-[var(--muted)]">{loading ? "Loading captured site coordinates…" : "Site coordinates are unavailable for this capture."}</p>}
    </div>
  </section>;
}
