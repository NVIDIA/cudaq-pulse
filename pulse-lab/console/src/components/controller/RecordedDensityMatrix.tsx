// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useRef, useState } from "react";
import { browserRuntime } from "../../pulse/runtimeMode";
import { record, type RecordedArtifact } from "./recordedTypes";

const sources = {
  direct: "Final simulator state",
  "exact-ensemble": "Exact measurement ensemble",
  "sampled-ensemble": "Shot-weighted measurement ensemble",
} as const;
const components = ["Magnitude", "Real", "Imaginary"] as const;
type Component = typeof components[number];
type Complex = [number, number];
type Mode = { carrier: number; levels: number };

const finite = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const integer = (value: unknown): value is number => finite(value) && Number.isSafeInteger(value);
const complex = (value: unknown): value is Complex =>
  Array.isArray(value) && value.length === 2 && value.every(finite);
const format = (value: number) => String(Number(value.toPrecision(9)));

function parseMatrix(artifact?: RecordedArtifact) {
  if (artifact?.encoding !== "utf-8") return;
  try {
    const matrix = record(JSON.parse(artifact.text));
    const { dimension, row_major: entries, modes_fastest_first: modes, source } = matrix;
    if (matrix.format !== "cudaq-pulse.lab.density-matrix/1" || !integer(dimension) ||
      dimension < 1 || dimension > 81 || !Array.isArray(entries) ||
      entries.length !== dimension * dimension || !entries.every(complex) ||
      typeof source !== "string" || !Object.prototype.hasOwnProperty.call(sources, source)) return;
    const shapedModes = Array.isArray(modes) ? modes.map(record) : [];
    const basis = shapedModes.every((mode): mode is Mode =>
      integer(mode.carrier) && mode.carrier >= 0 && integer(mode.levels) && mode.levels >= 1) &&
      new Set(shapedModes.map(mode => mode.carrier)).size === shapedModes.length &&
      shapedModes.reduce((product, mode) => product * mode.levels, 1) === dimension ? shapedModes : [];
    return { dimension, entries, basis, source: sources[source as keyof typeof sources] };
  } catch {
    return;
  }
}

function basisLabel(index: number, modes: Mode[]) {
  let remaining = index;
  const labels = modes.map(({ carrier, levels }) => {
    const level = remaining % levels;
    remaining = Math.floor(remaining / levels);
    return `q${carrier}=${level}`;
  });
  return labels.length ? `${index} · ${labels.join(", ")}` : String(index);
}

function DensityMatrix({ matrix }: { matrix: NonNullable<ReturnType<typeof parseMatrix>> }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [component, setComponent] = useState<Component>("Magnitude");
  const [row, setRow] = useState(0);
  const [column, setColumn] = useState(0);
  const { dimension, entries, basis } = matrix;
  const labels = useMemo(() => Array.from({ length: dimension }, (_, index) => basisLabel(index, basis)), [dimension, basis]);
  const [real, imaginary] = entries[row * dimension + column];
  const magnitude = Math.hypot(real, imaginary);

  useEffect(() => {
    const plot = canvas.current;
    const context = plot?.getContext("2d");
    if (!plot || !context) return;
    const step = plot.width / dimension;
    context.fillStyle = "#10151a";
    context.fillRect(0, 0, plot.width, plot.height);
    entries.forEach(([realPart, imaginaryPart], index) => {
      const value = component === "Real" ? realPart : component === "Imaginary" ? imaginaryPart : Math.hypot(realPart, imaginaryPart);
      const alpha = Math.sqrt(Math.min(1, Math.abs(value)));
      context.fillStyle = value < 0 ? `rgba(255,174,88,${alpha})` : `rgba(74,220,206,${alpha})`;
      const x = Math.floor(index % dimension * step);
      const y = Math.floor(Math.floor(index / dimension) * step);
      context.fillRect(x, y, Math.ceil(step), Math.ceil(step));
    });
    context.strokeStyle = "#fff";
    context.lineWidth = Math.max(1, Math.min(2, step / 4));
    context.strokeRect(column * step + 1, row * step + 1, step - 2, step - 2);
  }, [column, component, dimension, entries, row]);

  const selectClass = "w-full min-w-0 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-[var(--text)]";
  return <div className="grid gap-3 sm:grid-cols-[minmax(0,16rem)_minmax(0,1fr)]">
    <canvas ref={canvas} width={324} height={324} role="img"
      aria-label={`${dimension} by ${dimension} density matrix heatmap, ${component.toLowerCase()}`}
      className="aspect-square w-full max-w-64 cursor-crosshair rounded border border-[var(--border)]"
      onClick={event => {
        const box = event.currentTarget.getBoundingClientRect();
        const index = (coordinate: number, origin: number, size: number) =>
          Math.min(dimension - 1, Math.max(0, Math.floor((coordinate - origin) * dimension / size)));
        setRow(index(event.clientY, box.top, box.height));
        setColumn(index(event.clientX, box.left, box.width));
      }} />
    <div className="min-w-0 space-y-2">
      <label className="block text-[var(--muted)]">Heatmap component
        <select className={selectClass} value={component} onChange={event => setComponent(event.target.value as Component)}>
          {components.map(value => <option key={value}>{value}</option>)}
        </select>
      </label>
      <div className="flex flex-wrap gap-x-3 gap-y-1 text-[var(--muted)]">
        {component !== "Magnitude" && <span><span aria-hidden="true" className="text-[#ffae58]">■ </span>−1</span>}
        <span><span aria-hidden="true" className="text-[#10151a]">■ </span>0</span>
        <span><span aria-hidden="true" className="text-[#4adcce]">■ </span>1</span>
      </div>
      <div className="grid gap-2 lg:grid-cols-2">
        <label className="block min-w-0 text-[var(--muted)]">Row basis state
          <select className={selectClass} value={row} onChange={event => setRow(Number(event.target.value))}>
            {labels.map((label, index) => <option key={index} value={index}>{label}</option>)}
          </select>
        </label>
        <label className="block min-w-0 text-[var(--muted)]">Column basis state
          <select className={selectClass} value={column} onChange={event => setColumn(Number(event.target.value))}>
            {labels.map((label, index) => <option key={index} value={index}>{label}</option>)}
          </select>
        </label>
      </div>
      <dl className="grid grid-cols-3 gap-2 rounded border border-[var(--border)] p-2" aria-label="Selected density matrix entry">
        {([["Real", real], ["Imaginary", imaginary], ["Magnitude", magnitude]] as const).map(([label, value]) =>
          <div key={label} className="min-w-0"><dt className="text-[var(--muted)]">{label}</dt>
            <dd className="break-words font-mono">{format(value)}</dd></div>)}
      </dl>
    </div>
  </div>;
}

export default function RecordedDensityMatrix({ artifact, loading, error, download }: {
  artifact?: RecordedArtifact;
  loading: boolean;
  error?: string;
  download: string;
}) {
  const matrix = useMemo(() => parseMatrix(artifact), [artifact]);
  return <section aria-label="Final density matrix" className="space-y-2 border-t border-[var(--border)] pt-3 text-xs">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h3 className="font-semibold">Final density matrix</h3>
      <a href={download} download={browserRuntime ? undefined : true}
        className="text-[var(--accent)] underline underline-offset-2">Download density matrix</a>
    </div>
    {loading ? <p role="status">Loading density matrix…</p> : !matrix
      ? <p role="alert" className="text-[var(--danger)]">{error ?? "The recorded density matrix is unavailable."}</p>
      : <>
        <p className="text-[var(--muted)]">{matrix.source} · simulation reference · {matrix.dimension} basis states</p>
        <DensityMatrix matrix={matrix} />
      </>}
  </section>;
}
