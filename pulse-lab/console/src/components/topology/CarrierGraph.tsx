// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import ReactFlow, { Background, type Edge, type Node, type ReactFlowInstance, type XYPosition } from "reactflow";
import "reactflow/dist/style.css";
import { carrierGraphFitOptions, carrierGraphHeight, wideGraphQuery } from "./carrierGraphViewport";
import type { HardwareCarrier, HardwareCoupling, HardwareId, HardwareSite } from "./workspaceHardware";

const nodeId = (id: HardwareId) => JSON.stringify(id);
const label = (id: HardwareId) => typeof id === "number" ? `q${id}` : id;
const fitOptions = () => carrierGraphFitOptions(
  typeof window.matchMedia === "function" && window.matchMedia(wideGraphQuery).matches,
);
const button = "pl-button pl-button--sm min-w-[1.625rem]";
const proOptions = { hideAttribution: true };
// Every qudit stays a button in the page, reachable by keyboard and screen
// readers, even where the desktop zoom leaves it outside the visible pane.
// Only very large graphs render just what is in view.
const renderAllUpTo = 200;

function surfaceLayout(carriers: HardwareCarrier[], pairs: HardwareCoupling[]) {
  if (carriers.length !== 17) return;
  const data = new Map<HardwareId, XYPosition>();
  for (const carrier of carriers) {
    const match = carrier.label?.match(/^D([1-9])$/);
    if (!match) continue;
    const index = Number(match[1]) - 1;
    data.set(carrier.id, { x: index % 3, y: Math.floor(index / 3) });
  }
  if (data.size !== 9) return;
  const positions = new Map(data);
  for (const carrier of carriers) {
    if (data.has(carrier.id)) continue;
    const peers = [...new Set(pairs.filter(pair => pair.carriers.includes(carrier.id)).flatMap(pair => pair.carriers))]
      .flatMap(id => data.has(id) ? [data.get(id)!] : []);
    if (peers.length !== 2 && peers.length !== 4) return;
    const x = peers.reduce((sum, peer) => sum + peer.x, 0) / peers.length;
    const y = peers.reduce((sum, peer) => sum + peer.y, 0) / peers.length;
    positions.set(carrier.id, {
      x: peers.length === 2 && Number.isInteger(x) ? x + (x - 1) * 0.5 : x,
      y: peers.length === 2 && Number.isInteger(y) ? y + (y - 1) * 0.5 : y,
    });
  }
  return positions;
}

function catChainLayout(carriers: HardwareCarrier[], pairs: HardwareCoupling[]) {
  const storage = new Map<HardwareId, number>();
  const positions = new Map<HardwareId, XYPosition>();
  for (const carrier of carriers) {
    const match = carrier.label?.match(/^([CB])(\d+)$/);
    if (!match) continue;
    const x = Number(match[2]) * 130;
    if (match[1] === "C") storage.set(carrier.id, x);
    positions.set(carrier.id, { x, y: match[1] === "C" ? 88 : 176 });
  }
  if (storage.size < 2 || positions.size !== storage.size * 2) return;
  for (const carrier of carriers) {
    if (positions.has(carrier.id)) continue;
    const peers = [...new Set(pairs.filter(pair => pair.carriers.includes(carrier.id)).flatMap(pair => pair.carriers))]
      .flatMap(id => storage.has(id) ? [storage.get(id)!] : []);
    if (peers.length !== 2) return;
    positions.set(carrier.id, { x: (peers[0] + peers[1]) / 2, y: 0 });
  }
  return positions;
}

function layout(ids: HardwareId[], carriers: HardwareCarrier[], sites: HardwareSite[], pairs: HardwareCoupling[]) {
  const siteById = new Map(sites.map(site => [site.id, site.coordinates]));
  const carrierById = new Map(carriers.map(carrier => [carrier.id, carrier]));
  const coords = ids.map(id => {
    const site = carrierById.get(id)?.site;
    return site === undefined ? undefined : siteById.get(site);
  });
  if (ids.length > 1 && coords.every((point): point is number[] => Boolean(point))) {
    const points = coords.map(([x, y]) => ({ x, y }));
    if (new Set(points.map(point => `${point.x},${point.y}`)).size === ids.length) {
      const span = Math.max(
        Math.max(...points.map(point => point.x)) - Math.min(...points.map(point => point.x)),
        Math.max(...points.map(point => point.y)) - Math.min(...points.map(point => point.y)),
      );
      const columns = new Set(points.map(point => point.x)).size;
      const rows = new Set(points.map(point => point.y)).size;
      const scale = Math.max(200, (columns - 1) * 96, (rows - 1) * 68, Math.sqrt(ids.length) * 96) / span;
      return { points: points.map(({ x, y }) => ({ x: x * scale, y: y * scale })), physical: true };
    }
  }
  const surface = surfaceLayout(carriers, pairs);
  if (surface && ids.every(id => surface.has(id))) {
    return { points: ids.map(id => {
      const { x, y } = surface.get(id)!;
      return { x: x * 150, y: y * 126 };
    }), physical: false };
  }
  const cats = catChainLayout(carriers, pairs);
  if (cats && ids.every(id => cats.has(id))) {
    return { points: ids.map(id => cats.get(id)!), physical: false };
  }
  const width = Math.max(1, Math.min(8, Math.ceil(Math.sqrt(ids.length) * 1.35)));
  return { points: ids.map((_id, index) => ({ x: index % width * 100, y: Math.floor(index / width) * 68 })), physical: false };
}

interface Props {
  carriers: HardwareCarrier[];
  couplings: HardwareCoupling[];
  sites?: HardwareSite[];
  selected?: HardwareId[];
  activeCarriers?: HardwareId[];
  onSelect?: (ids: HardwareId[]) => void;
  countByCarrier?: Map<HardwareId, number>;
  title?: string;
  regionLabel?: string;
}

const noSites: HardwareSite[] = [];
const noSelection: HardwareId[] = [];

export default function CarrierGraph({
  carriers, couplings, sites = noSites, selected = noSelection, activeCarriers = noSelection, onSelect, countByCarrier,
  title, regionLabel = "Qudit connectivity graph",
}: Props) {
  const container = useRef<HTMLDivElement>(null);
  const flow = useRef<ReactFlowInstance>();
  const [moved, setMoved] = useState<Record<string, XYPosition>>({});
  const { pairs, ids, positions, labels } = useMemo(() => {
    const pairs = couplings.filter(coupling => coupling.carriers.length === 2);
    const ids = [...new Set([...carriers.map(carrier => carrier.id), ...pairs.flatMap(coupling => coupling.carriers)])];
    return { pairs, ids, positions: layout(ids, carriers, sites, pairs),
      labels: new Map(carriers.map(carrier => [carrier.id, carrier.label ?? label(carrier.id)])) };
  }, [carriers, couplings, sites]);
  const selectedId = (id: HardwareId) => selected.includes(id);
  const carrierLabel = (id: HardwareId) => labels.get(id) ?? label(id);
  const isPair = (ids: HardwareId[]) => selected.length === 2 && ids.every(selectedId);
  const nodes: Node[] = ids.map((id, index) => {
    const active = selectedId(id);
    const inSweep = activeCarriers.includes(id);
    const count = countByCarrier?.get(id) ?? 0;
    return {
      id: nodeId(id), position: moved[nodeId(id)] ?? positions.points[index], dragHandle: ".pulse-carrier-grip",
      data: { label: <div className="flex items-stretch">
        <span aria-hidden="true" title="Drag to arrange" className="pulse-carrier-grip flex cursor-grab items-center px-1 text-[var(--pl-fg-subtle)]">⠿</span>
        {onSelect
          ? <button type="button" aria-label={`${carrierLabel(id)}${count ? ` ${count}` : ''}, Qudit ${id}`} aria-pressed={active}
              title={[inSweep ? "Used by this sweep" : "", count ? `${count} calibration records` : ""].filter(Boolean).join(" · ") || undefined}
              className="nodrag nopan flex min-h-8 min-w-0 flex-1 items-center justify-center gap-1 px-1 font-mono text-xs font-semibold tabular-nums hover:bg-[var(--pl-surface-3)]"
              onClick={() => onSelect([id])}>
                {inSweep && <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--pl-accent)]" aria-hidden="true" />}
                {carrierLabel(id)}{count > 0 && <>{' '}<sup aria-hidden="true" className="text-[0.625rem]">{count}</sup></>}
              </button>
          : <span className="flex min-h-8 min-w-0 flex-1 items-center justify-center font-mono text-xs">{carrierLabel(id)}</span>}
      </div> },
      style: { width: 76, padding: 0, borderRadius: "var(--pl-radius-md)",
        background: active ? "color-mix(in srgb, var(--pl-accent) 14%, var(--pl-surface-1))" : "var(--pl-surface-1)",
        borderColor: active || inSweep ? "var(--pl-accent)" : "var(--pl-line-strong)", color: active ? "var(--pl-accent-fg)" : "var(--pl-fg)",
        boxShadow: active ? "0 0 0 2px var(--pl-accent-soft), 0 0 14px var(--pl-accent-soft)" : "var(--pl-shadow-1)" },
    };
  });
  const nodeY = new Map(nodes.map(node => [node.id, node.position.y]));
  const edges: Edge<HardwareId[]>[] = pairs.map((coupling, index) => {
    const first = nodeId(coupling.carriers[0]);
    const second = nodeId(coupling.carriers[1]);
    // The default handles leave at the bottom and enter at the top. Draw
    // these undirected edges top to bottom without changing the selected pair.
    const [source, target] = nodeY.get(first)! <= nodeY.get(second)! ? [first, second] : [second, first];
    return {
      id: `coupling-${index}`, source, target, data: coupling.carriers, type: "straight", interactionWidth: 18,
      ariaLabel: `${coupling.carriers.map(carrierLabel).join("–")}${coupling.name ? ` · ${coupling.name}` : ""}`,
      style: { stroke: isPair(coupling.carriers) ? "var(--pl-accent)" : "var(--pl-fg-subtle)",
        strokeWidth: isPair(coupling.carriers) ? 3 : 1.5, cursor: onSelect ? "pointer" : undefined },
    };
  });

  useEffect(() => {
    if (!container.current || typeof ResizeObserver === "undefined") return;
    let frame = 0;
    const scheduleFit = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => { void flow.current?.fitView(fitOptions()); });
    };
    const observer = new ResizeObserver(scheduleFit);
    const media = typeof window.matchMedia === "function" ? window.matchMedia(wideGraphQuery) : undefined;
    observer.observe(container.current);
    media?.addEventListener("change", scheduleFit);
    return () => {
      observer.disconnect();
      media?.removeEventListener("change", scheduleFit);
      cancelAnimationFrame(frame);
    };
  }, [nodes.length]);

  if (!nodes.length) return null;
  return <div className="min-w-0 space-y-2">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h3 className="text-xs font-semibold">{title ?? (edges.length ? "Qudit connectivity" : "Physical qudits")}</h3>
      <div className="flex flex-wrap gap-1" role="group" aria-label="Connectivity view controls">
        {onSelect && selected.length > 0 && <button type="button" className={button} onClick={() => onSelect([])}>All qudits</button>}
        {onSelect && pairs.length > 0 && <select aria-label="Select a coupling" className={`${button} min-w-0 bg-[var(--pl-surface-2)]`}
          value={String(pairs.findIndex(pair => isPair(pair.carriers)))} onChange={event => {
            const pair = pairs[Number(event.target.value)];
            if (pair) onSelect(pair.carriers);
          }}>
          <option value="-1">Couplings</option>
          {pairs.map((pair, index) => <option key={index} value={index}>{pair.carriers.map(carrierLabel).join("–")}{pair.name ? ` · ${pair.name}` : ""}</option>)}
        </select>}
        <button type="button" className={button} aria-label="Zoom out" onClick={() => void flow.current?.zoomOut()}>−</button>
        <button type="button" className={button} aria-label="Zoom in" onClick={() => void flow.current?.zoomIn()}>+</button>
        <button type="button" className={button} onClick={() => void flow.current?.fitView(fitOptions())}>Fit graph</button>
        {!!Object.keys(moved).length && <button type="button" className={button} onClick={() => {
          setMoved({}); requestAnimationFrame(() => { void flow.current?.fitView(fitOptions()); });
        }}>Reset arrangement</button>}
      </div>
    </div>
    <div ref={container} className="h-56 xl:h-[var(--carrier-graph-height)] overflow-hidden rounded-[var(--pl-radius-md)] border border-[var(--pl-line)] bg-[var(--pl-surface-0)]"
      style={{ "--carrier-graph-height": `${carrierGraphHeight(positions.points)}px` } as CSSProperties}
      role="region" aria-label={regionLabel}>
      <ReactFlow id="carrier-graph" nodes={nodes} edges={edges} minZoom={0.15} fitView fitViewOptions={fitOptions()} proOptions={proOptions}
        onInit={instance => { flow.current = instance; }}
        onEdgeClick={(_event, edge) => { if (edge.data) onSelect?.(edge.data); }}
        onNodeDragStop={(_event, node) => setMoved(current => ({ ...current, [node.id]: node.position }))}
        nodesConnectable={false} nodesFocusable={false} edgesFocusable={false} elementsSelectable={false}
        onlyRenderVisibleElements={nodes.length > renderAllUpTo} zoomOnScroll={false}>
        <Background color="var(--pl-line-strong)" gap={16} />
      </ReactFlow>
    </div>
    <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--pl-fg-muted)]">
      {positions.physical && <p>Positions come from the device sites.</p>}
      <p className="hidden xl:block">Drag the background to pan; zoom out to see more qudits.</p>
      <a href="https://reactflow.dev" target="_blank" rel="noopener noreferrer" aria-label="React Flow attribution"
        className="pl-graph-attribution ml-auto hover:underline">React Flow</a>
    </div>
  </div>;
}
