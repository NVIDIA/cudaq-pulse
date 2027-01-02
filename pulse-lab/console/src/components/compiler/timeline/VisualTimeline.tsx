// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent as ReactPointerEvent } from "react";
import { rpc } from "../../../pulse/rpc";
import { browserRuntime } from "../../../pulse/runtimeMode";
import { recordChange } from "../../../design/history";
import { Icon } from "../../../design/icons";
import {
  earliestStart, formatProgram, layoutProgram, moveBlock, parseProgram, resizeBlock, round, setAmplitude, snap,
  type Block, type Program, type SnapGrid,
} from "./model";
import "./timeline.css";

const LANE = 52;
const MIN_PX_PER_NS = 0.02;
const MAX_PX_PER_NS = 80;
const BASE_GRIDS: SnapGrid[] = [
  { label: "1 ns", step: 1, minimum: 1, source: "fixed" },
  { label: "0.5 ns", step: 0.5, minimum: 0.5, source: "fixed" },
  { label: "0.25 ns", step: 0.25, minimum: 0.25, source: "fixed" },
  { label: "No snapping", step: 0, minimum: 0, source: "off" },
];

type Preview = { key: string; start?: number; duration?: number; amplitude?: number };
type Drag = { key: string; mode: "move" | "resize" | "amplitude"; pointer: number; x: number; y: number; ampScale: number; preview?: Preview };

function laneTone(kind: string | undefined, block?: Block) {
  if (block?.kind === "wait") return "wait";
  if (block?.marker && block.kind !== "measure") return "control";
  if (block?.kind === "measure" || block?.kind === "acquire") return "acquire";
  if (kind && /readout|probe|measure/.test(kind)) return "probe";
  return "drive";
}

function niceStep(span: number, width: number) {
  const target = span * 80 / Math.max(1, width);
  const power = 10 ** Math.floor(Math.log10(Math.max(target, 1e-6)));
  return [1, 2, 5, 10].map(multiple => multiple * power).find(step => step >= target) ?? power * 10;
}

function envelopePath(block: Block, width: number, amplitude: number, ampScale: number) {
  const height = Math.min(LANE - 14, Math.abs(amplitude) * ampScale);
  const base = LANE - 8;
  const points: string[] = [];
  const steps = Math.max(8, Math.min(64, Math.round(width / 3)));
  for (let index = 0; index <= steps; index++) {
    const fraction = index / steps;
    let shape = 1;
    if (block.kind === "gaussian" || block.kind === "drag") {
      const sigma = block.sigma && block.duration ? block.sigma / block.duration : 0.25;
      shape = Math.exp(-((fraction - 0.5) ** 2) / (2 * sigma * sigma));
    } else if (block.kind === "cosine") shape = 0.5 - 0.5 * Math.cos(2 * Math.PI * fraction);
    points.push(`${(fraction * width).toFixed(1)},${(base - shape * height).toFixed(1)}`);
  }
  return `M0,${base} L${points.join(" L")} L${width.toFixed(1)},${base}`;
}

async function loadGrids(): Promise<SnapGrid[]> {
  const files = await rpc<Array<{ path: string }>>("list_files", browserRuntime ? { paths_only: true } : undefined);
  const compositions = files.map(file => file.path).filter(path => path.endsWith(".electronics.json")).slice(0, 6);
  const grids: SnapGrid[] = [];
  for (const path of compositions) {
    try {
      const file = await rpc<{ text: string }>("read_file", { path });
      const parts = (JSON.parse(file.text) as { parts?: Array<{ id: string; kind: string; fields: Record<string, unknown> }> }).parts ?? [];
      for (const part of parts) {
        if (part.kind !== "DAC") continue;
        const rate = Number(part.fields.rate_ghz);
        const gridSamples = Number(part.fields.grid_samples ?? 1);
        const minSamples = Number(part.fields.min_samples ?? 0);
        if (!(rate > 0) || !(gridSamples > 0)) continue;
        const step = round(gridSamples / rate);
        grids.push({
          label: `${part.id} · ${rate} GSa/s · ${gridSamples}-sample grid = ${step} ns`, step,
          minimum: Math.max(step, round(minSamples / rate)), source: path,
        });
      }
    } catch { /* A malformed composition simply contributes no grid. */ }
  }
  return grids;
}

export default function VisualTimeline({ text, path, readOnly, onEdit }: {
  text: string; path: string; readOnly: boolean; onEdit: (text: string) => void;
}) {
  const [grids, setGrids] = useState<SnapGrid[]>(BASE_GRIDS);
  const [gridLabel, setGridLabel] = useState("");
  const [pxPerNs, setPxPerNs] = useState<number>();
  const [selected, setSelected] = useState<string>();
  const [preview, setPreview] = useState<Preview>();
  const [width, setWidth] = useState(640);
  const scroller = useRef<HTMLDivElement>(null);
  const drag = useRef<Drag | null>(null);

  const parsed = useMemo(() => {
    try { return { program: parseProgram(text) }; } catch (error) { return { error: error instanceof Error ? error.message : String(error) }; }
  }, [text]);
  const program = parsed.program;
  const hasProgram = Boolean(program);
  const layout = useMemo(() => program ? layoutProgram(program) : undefined, [program]);
  const grid = grids.find(item => item.label === gridLabel) ?? grids[0];
  const end = Math.max(layout?.end ?? 0, 8);
  const fit = Math.min(MAX_PX_PER_NS, Math.max(MIN_PX_PER_NS, (width - 32) / (end * 1.08)));
  const scale = pxPerNs ?? fit;
  const canvasWidth = Math.max(width - 2, end * 1.08 * scale + 24);
  const tick = niceStep(end * 1.08, canvasWidth);
  const largest = Math.max(0.05, ...(layout?.blocks ?? []).map(block => Math.abs(block.amplitude?.value ?? 0)));
  const ampScale = (LANE - 16) / (largest * 1.25);

  useEffect(() => {
    setSelected(undefined);
    setPxPerNs(undefined);
  }, [path]);

  // A drag belongs to the text it started on. After an outside change its block may be gone or its
  // key may name another one, and a removed block never hears that it lost the pointer.
  useLayoutEffect(() => {
    drag.current = null;
    setPreview(undefined);
  }, [text]);

  useEffect(() => {
    let current = true;
    loadGrids().then(found => {
      if (!current) return;
      setGrids([...found, ...BASE_GRIDS]);
      setGridLabel(label => label || (found[0]?.label ?? BASE_GRIDS[0].label));
    }).catch(() => { if (current) setGridLabel(label => label || BASE_GRIDS[0].label); });
    return () => { current = false; };
  }, [path]);

  useEffect(() => {
    const element = scroller.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width > 0) setWidth(entry.contentRect.width);
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [hasProgram]);

  if (!program || !layout) {
    return <section className="pl-tl" aria-label="Pulse timeline editor">
      <p className="pl-tl__notice" role="status">Timeline paused: {parsed.error}</p>
    </section>;
  }

  const lanes = layout.channels;
  const blockFor = (key: string) => layout.blocks.find(block => block.key === key);
  const snapped = (value: number) => snap(value, grid);

  function commit(label: string, next: Program, mergeKey: string) {
    const after = formatProgram(next);
    if (after === text) return;
    recordChange(label, text, after, onEdit, mergeKey);
  }

  function applyPreview(block: Block, values: Preview) {
    if (!program) return;
    let next = program;
    if (values.start !== undefined && values.start !== block.start) next = moveBlock(next, block, round(values.start - block.start));
    if (values.duration !== undefined && values.duration !== block.duration) {
      const moved = layoutProgram(next).blocks.find(item => item.id === block.id) ?? block;
      next = resizeBlock(next, moved, values.duration);
    }
    if (values.amplitude !== undefined && values.amplitude !== block.amplitude?.value) {
      const moved = layoutProgram(next).blocks.find(item => item.id === block.id) ?? block;
      next = setAmplitude(next, moved, values.amplitude);
    }
    const label = values.amplitude !== undefined ? `set ${block.id} amplitude` : values.duration !== undefined ? `resize ${block.id}` : `move ${block.id}`;
    commit(label, next, `timeline:${block.id}:${values.amplitude !== undefined ? "amplitude" : values.duration !== undefined ? "duration" : "start"}`);
    if (values.start !== undefined && next !== program) {
      setSelected(layoutProgram(next).blocks.find(item => item.id === block.id)?.key);
    }
  }

  function startDrag(event: ReactPointerEvent<HTMLDivElement>, block: Block) {
    if (readOnly || event.button !== 0) return;
    const handle = (event.target as HTMLElement).dataset.handle;
    const mode = handle === "resize" && block.resizable ? "resize" : handle === "amplitude" && block.amplitude ? "amplitude" : block.movable ? "move" : null;
    setSelected(block.key);
    if (!mode) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { key: block.key, mode, pointer: event.pointerId, x: event.clientX, y: event.clientY, ampScale };
  }

  function moveDrag(event: ReactPointerEvent<HTMLDivElement>) {
    const active = drag.current;
    const block = active && blockFor(active.key);
    if (!active || !block || active.pointer !== event.pointerId || !program) return;
    const dx = (event.clientX - active.x) / scale;
    const dy = event.clientY - active.y;
    if (!active.preview && Math.abs(event.clientX - active.x) + Math.abs(dy) < 3) return;
    if (active.mode === "move") {
      active.preview = { key: block.key, start: Math.max(earliestStart(program, block), snapped(block.start + dx)) };
    } else if (active.mode === "resize") {
      active.preview = { key: block.key, duration: Math.max(grid.minimum || 0.25, snapped(block.duration + dx)) };
    } else if (block.amplitude) {
      active.preview = { key: block.key, amplitude: round(Math.max(-1, Math.min(1, Math.round((block.amplitude.value - dy / active.ampScale) / 0.005) * 0.005)), 4) };
    }
    setPreview(active.preview);
  }

  function endDrag(event: ReactPointerEvent<HTMLDivElement>) {
    const active = drag.current;
    if (!active || active.pointer !== event.pointerId) return;
    drag.current = null;
    const block = blockFor(active.key);
    // A release can arrive before React has rendered the final preview.
    if (block && active.preview) applyPreview(block, active.preview);
    setPreview(undefined);
  }

  function cancelDrag(event: ReactPointerEvent<HTMLDivElement>) {
    if (drag.current?.pointer !== event.pointerId) return;
    drag.current = null;
    setPreview(undefined);
  }

  function keyboard(event: KeyboardEvent<HTMLDivElement>, block: Block) {
    if (readOnly) return;
    const step = grid.step || 1;
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      const direction = event.key === "ArrowRight" ? 1 : -1;
      if (event.shiftKey && block.resizable) applyPreview(block, { key: block.key, duration: Math.max(grid.minimum || step, snapped(block.duration + direction * step)) });
      else if (block.movable && program) applyPreview(block, { key: block.key, start: Math.max(earliestStart(program, block), snapped(block.start + direction * step)) });
    } else if ((event.key === "ArrowUp" || event.key === "ArrowDown") && block.amplitude) {
      event.preventDefault();
      const delta = (event.key === "ArrowUp" ? 1 : -1) * (event.shiftKey ? 0.1 : 0.01);
      applyPreview(block, { key: block.key, amplitude: round(block.amplitude.value + delta, 4) });
    } else if (event.key === "Escape") {
      setSelected(undefined);
    }
  }

  function timingInput(block: Block, field: "start" | "duration", minimum: number) {
    const value = block[field];
    const label = field === "start" ? "Start (ns)" : "Duration (ns)";
    return <label className="flex items-center gap-1" key={field}>
      {label}
      <input key={`${block.key}:${value}`} type="number" min={minimum} step="any" defaultValue={value}
        disabled={field === "start" ? !block.movable : !block.resizable}
        className="w-20 rounded border border-[var(--pl-line)] bg-[var(--pl-surface-0)] px-1.5 py-0.5 font-mono text-[var(--pl-fg)]"
        onBlur={event => {
          const input = event.currentTarget;
          const next = input.valueAsNumber;
          input.value = String(value);
          if (Number.isFinite(next) && next !== value) {
            applyPreview(block, { key: block.key, [field]: Math.max(minimum, snapped(next)) });
          }
        }}
        onKeyDown={event => {
          if (event.key === "Enter" || event.key === "Escape") {
            event.preventDefault();
            if (event.key === "Escape") event.currentTarget.value = String(value);
            event.currentTarget.blur();
          }
        }} />
    </label>;
  }

  const ticks: number[] = [];
  for (let value = 0; value <= end * 1.08; value += tick) ticks.push(round(value));
  const gridPx = grid.step * scale;
  const active = selected ? blockFor(selected) : undefined;

  return <section className="pl-tl" aria-label="Pulse timeline editor">
    <header className="pl-tl__bar">
      <div className="pl-tl__title">
        <Icon name="wave" size={16} />
        <span>Timeline</span>
        <span className="pl-tl__meta">{program.label ?? program.name ?? path} · {round(layout.end, 3)} ns · {lanes.length} {lanes.length === 1 ? "channel" : "channels"}</span>
      </div>
      <label className="pl-tl__snap">
        <Icon name="magnet" size={14} />
        <span className="sr-only">Snap grid</span>
        <select aria-label="Snap grid" value={grid.label} onChange={event => setGridLabel(event.target.value)}>
          {grids.map(item => <option key={item.label} value={item.label}>{item.label}</option>)}
        </select>
      </label>
      <div className="pl-segmented" role="group" aria-label="Timeline zoom">
        <button type="button" aria-label="Zoom out timeline" onClick={() => setPxPerNs(Math.max(MIN_PX_PER_NS, scale / 1.5))}><Icon name="minus" size={14} /></button>
        <button type="button" aria-label="Fit timeline" aria-pressed={pxPerNs === undefined} onClick={() => setPxPerNs(undefined)}>Fit</button>
        <button type="button" aria-label="Zoom in timeline" onClick={() => setPxPerNs(Math.min(MAX_PX_PER_NS, scale * 1.5))}><Icon name="plus" size={14} /></button>
      </div>
    </header>
    <div className="pl-tl__body">
      <div className="pl-tl__lanes" aria-hidden="true">
        <div className="pl-tl__ruler-gap">ns</div>
        {lanes.map(channel => <div key={channel.id} className={`pl-tl__lane-label pl-tone-${laneTone(channel.kind)}`}>
          <span className="pl-tl__lane-dot" />
          <span className="pl-tl__lane-name">{channel.id}</span>
          <span className="pl-tl__lane-kind">{channel.kind}{channel.carrier !== undefined ? ` · q${channel.carrier}` : ""}</span>
        </div>)}
      </div>
      <div ref={scroller} className="pl-tl__scroller">
        <div className="pl-tl__canvas" style={{ width: canvasWidth, height: 24 + lanes.length * LANE }}
          onPointerDown={event => { if (event.target === event.currentTarget) setSelected(undefined); }}>
          <svg className="pl-tl__grid" width={canvasWidth} height={24 + lanes.length * LANE} aria-hidden="true">
            {gridPx >= 6 && Array.from({ length: Math.ceil(canvasWidth / gridPx) }, (_, index) =>
              <line key={index} x1={12 + index * gridPx} x2={12 + index * gridPx} y1={24} y2={24 + lanes.length * LANE} className="pl-tl__gridline" />)}
            {ticks.map(value => <g key={value}>
              <line x1={12 + value * scale} x2={12 + value * scale} y1={16} y2={24 + lanes.length * LANE} className="pl-tl__tick" />
              <text x={14 + value * scale} y={12} className="pl-tl__tick-label">{value}</text>
            </g>)}
            {lanes.map((channel, index) => <line key={channel.id} x1={0} x2={canvasWidth} y1={24 + (index + 1) * LANE} y2={24 + (index + 1) * LANE} className="pl-tl__lane-line" />)}
          </svg>
          {layout.blocks.map(block => {
            const lane = lanes.findIndex(channel => channel.id === block.channel);
            if (lane < 0) return null;
            const values = preview?.key === block.key ? preview : undefined;
            const start = values?.start ?? block.start;
            const duration = values?.duration ?? block.duration;
            const amplitude = values?.amplitude ?? block.amplitude?.value ?? 0.6;
            const left = 12 + start * scale;
            const blockWidth = block.marker ? 0 : Math.max(4, duration * scale);
            const tone = laneTone(lanes[lane].kind, block);
            const isSelected = selected === block.key;
            const description = block.marker
              ? `${block.id}: ${block.kind} on ${block.channel} at ${round(start, 3)} ns`
              : `${block.id}: ${block.kind} on ${block.channel}, ${round(start, 3)} to ${round(start + duration, 3)} ns` +
                (block.amplitude ? `, amplitude ${round(amplitude, 3)}${block.amplitude.parameter ? ` (parameter ${block.amplitude.parameter})` : ""}` : "");
            return <div key={block.key} role="button" tabIndex={0} aria-pressed={isSelected}
              aria-label={description + (readOnly ? "" : block.marker ? "" : ". Arrow keys move, Shift and arrows resize, Up and Down change amplitude.")}
              className={`pl-tl__block pl-tone-${tone}${block.marker ? " is-marker" : ""}${isSelected ? " is-selected" : ""}${values ? " is-dragging" : ""}${block.movable && !readOnly ? " is-movable" : ""}`}
              style={{ left, top: 24 + lane * LANE + 4, width: block.marker ? undefined : blockWidth, height: LANE - 8 }}
              onPointerDown={event => startDrag(event, block)} onPointerMove={moveDrag} onPointerUp={endDrag} onPointerCancel={cancelDrag}
              // A touch starts captured by the handle under it; only the block's own loss counts.
              onLostPointerCapture={event => { if (event.target === event.currentTarget) cancelDrag(event); }}
              onFocus={() => setSelected(block.key)} onKeyDown={event => keyboard(event, block)}>
              {block.marker ? <span className="pl-tl__marker-label">{block.kind}</span> : <>
                {block.kind !== "wait" && <svg className="pl-tl__envelope" width={blockWidth} height={LANE - 8} aria-hidden="true">
                  <path d={envelopePath(block, blockWidth, amplitude, ampScale)} transform="translate(0,-4)" />
                </svg>}
                <span className="pl-tl__block-label">{block.kind === "wait" ? `wait ${round(duration, 3)}` : block.id}</span>
                {block.amplitude && !readOnly && blockWidth > 18 && <span data-handle="amplitude" className="pl-tl__amp-handle" aria-hidden="true"
                  style={{ top: Math.max(2, LANE - 12 - Math.min(LANE - 14, Math.abs(amplitude) * ampScale) - 5) }} title="Drag to set amplitude" />}
                {block.resizable && !readOnly && <span data-handle="resize" className="pl-tl__resize" aria-hidden="true" title="Drag to change duration" />}
              </>}
              {values && <span className="pl-tl__readout" aria-hidden="true">
                {values.start !== undefined && `${round(values.start, 3)} ns (${values.start - block.start >= 0 ? "+" : ""}${round(values.start - block.start, 3)})`}
                {values.duration !== undefined && `${round(values.duration, 3)} ns`}
                {values.amplitude !== undefined && `amp ${values.amplitude}`}
              </span>}
            </div>;
          })}
        </div>
      </div>
    </div>
    <footer className="pl-tl__foot">
      {readOnly ? <span>Recorded program · read only</span> : active
        ? <span role="status">{active.id} · {active.kind} · {round(active.start, 3)}–{round(active.start + active.duration, 3)} ns
          {active.amplitude && ` · amplitude ${active.amplitude.value}${active.amplitude.parameter ? ` (default of ${active.amplitude.parameter})` : ""}`}
          {!active.resizable && !active.marker && active.kind !== "wait" && " · duration is bound to a parameter"}</span>
        : <span>Drag a pulse to retime it · drag its right edge to resize · drag the dot to set amplitude · snapped to {grid.label} · <kbd>⌘</kbd><kbd>Z</kbd> undoes</span>}
      {active && !readOnly && <div className="flex flex-wrap gap-x-3 gap-y-1" role="group" aria-label="Selected pulse timing">
        {timingInput(active, "start", earliestStart(program, active))}
        {timingInput(active, "duration", grid.minimum || 0.25)}
      </div>}
      {!readOnly && <span className="pl-tl__foot-note">Edits update the source draft. Save to keep them.</span>}
    </footer>
  </section>;
}
