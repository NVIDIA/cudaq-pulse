// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useId, useMemo, useState } from "react";
import LearnButton from "../common/LearnButton";

type PulseKind = "square" | "gaussian";
type Parameter = "duration" | "amplitude" | "sigma";
type Range = { start: number; end: number };
type Constant = { value: number; type: "i64" | "f64"; ranges: Range[] };
type Operand = { parameter: Parameter; symbol: string; constant?: Constant; reason?: string };
type Waveform = { id: string; result: string; line: number; kind: PulseKind; operands: Operand[] };

const ssa = String.raw`%[A-Za-z0-9_.$-]+`;
const numeric = String.raw`[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?`;
const numberPattern = new RegExp(`^${numeric}$`);
const scalar = new RegExp(String.raw`^([\t ]*(${ssa})[\t ]*=[\t ]*arith\.constant[\t ]+)(${numeric})[\t ]*:[\t ]*(i64|f64)[\t ]*(?=\r?$)`, "gm");
const waveform = new RegExp(String.raw`^[\t ]*(${ssa})[\t ]*=[\t ]*pulse\.(square|gaussian)\s+(${ssa})\s*,\s*(${ssa})\s*,\s*(${ssa})\s*:\s*i64\s*,\s*f64\s*,\s*f64\s*->\s*!pulse\.waveform\b`, "gm");
const directDrive = new RegExp(String.raw`^[\t ]*${ssa}\s*,\s*${ssa}\s*=\s*pulse\.drive\s+${ssa}\s*,\s*(${ssa})\s*,\s*${ssa}\s*<\{([^{}]*)\}>`, "gm");
const control = "min-w-0 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-xs text-[var(--text)]";

function sourceWithoutComments(source: string) {
  return source.replace(/"(?:[^"\\]|\\[\s\S])*"|\/\/[^\r\n]*|\/\*[\s\S]*?\*\//g, token => token.replace(/[^\r\n]/g, " "));
}

function validValue(parameter: Parameter, value: number) {
  if (!Number.isFinite(value)) return false;
  if (parameter === "duration") return Number.isSafeInteger(value) && value > 0;
  return parameter === "amplitude" || value > 0;
}

function timingRange(source: string, timingFields: number, result: string, uses: Map<string, number>, duration: number): Range[] | undefined {
  if (!timingFields) return [];
  // Changing a timed waveform is local only for a single direct drive at cycle zero.
  if (timingFields !== 2 || uses.get(result) !== 2) return;
  const drive = [...source.matchAll(directDrive)].find(match => match[1] === result);
  const attrs = drive?.[2].match(/^\s*(?:start_cycles\s*=\s*0\s*:\s*i64\s*,\s*duration_cycles\s*=\s*(\d+)\s*:\s*i64|duration_cycles\s*=\s*(\d+)\s*:\s*i64\s*,\s*start_cycles\s*=\s*0\s*:\s*i64)\s*$/);
  const scheduled = attrs?.[1] ?? attrs?.[2];
  if (!drive || scheduled === undefined || Number(scheduled) !== duration) return;
  const attribute = drive[0].match(/duration_cycles\s*=\s*/);
  if (!attribute) return;
  const start = drive.index! + attribute.index! + attribute[0].length;
  return [{ start, end: start + scheduled.length }];
}

function waveformsFor(source: string): Waveform[] {
  const code = sourceWithoutComments(source);
  const uses = new Map<string, number>();
  for (const [name] of code.matchAll(new RegExp(ssa, "g"))) uses.set(name, (uses.get(name) ?? 0) + 1);
  const constants = new Map<string, Constant>();
  for (const match of code.matchAll(scalar)) {
    const [, prefix, symbol, literal, type] = match;
    if (type === "i64" && !/^[+-]?\d+$/.test(literal)) continue;
    const start = match.index! + prefix.length;
    constants.set(symbol, { value: Number(literal), type: type as Constant["type"], ranges: [{ start, end: start + literal.length }] });
  }

  const timingFields = [...code.matchAll(/\b(?:start_cycles|duration_cycles|period_cycles)\s*=/g)].length;
  let previous = 0;
  let line = 1;
  return [...code.matchAll(waveform)].map(match => {
    const [, result, operation, duration, amplitude, sigma] = match;
    const kind = operation as PulseKind;
    line += code.slice(previous, match.index!).split("\n").length - 1;
    previous = match.index!;
    const operands: Array<[Parameter, string]> = [["duration", duration], ["amplitude", amplitude]];
    if (kind === "gaussian") operands.push(["sigma", sigma]);
    return { id: `${line}:${result}`, result, line, kind, operands: operands.map(([parameter, symbol]) => {
      const constant = constants.get(symbol);
      if (!constant) return { parameter, symbol, reason: "Set in MLIR or by an experiment binding." };
      if (uses.get(symbol) !== 2) return { parameter, symbol, reason: "Shared SSA value. Edit it in MLIR." };
      if (constant.type !== (parameter === "duration" ? "i64" : "f64") || !validValue(parameter, constant.value)) {
        return { parameter, symbol, reason: "Unsupported constant. Edit it in MLIR." };
      }
      if (parameter !== "duration") return { parameter, symbol, constant };
      const timing = timingRange(code, timingFields, result, uses, constant.value);
      return timing
        ? { parameter, symbol, constant: { ...constant, ranges: [...constant.ranges, ...timing] } }
        : { parameter, symbol, reason: "Duration is part of a timed sequence. Edit it in MLIR." };
    }) };
  });
}

function fieldLabel(parameter: Parameter, kind: PulseKind) {
  switch (parameter) {
    case "duration": return "Duration (cycles)";
    case "sigma": return "Sigma (cycles)";
    case "amplitude": return kind === "square" ? "Real amplitude" : "Peak amplitude";
  }
}

function sliderFor(parameter: Parameter, value: number) {
  if (parameter === "duration") return { min: 1, max: Math.min(Number.MAX_SAFE_INTEGER, Math.max(256, 2 ** Math.ceil(Math.log2(value)))), step: 1 };
  const magnitude = Math.max(parameter === "sigma" ? 64 : 1, Math.abs(value));
  const max = 2 ** Math.ceil(Math.log2(magnitude));
  if (!Number.isFinite(max)) return;
  if (parameter === "sigma") return { min: .01, max, step: Math.max(.01, max / 6400) };
  if (!Number.isFinite(2 * max)) return;
  return { min: -max, max, step: max / 1000 };
}

function ConstantControl({ operand, kind, disabled, onChange }: {
  operand: Operand; kind: PulseKind; disabled: boolean; onChange: (constant: Constant, value: number) => void;
}) {
  const inputId = useId();
  const [typed, setTyped] = useState<string>();
  const [dragScale, setDragScale] = useState<ReturnType<typeof sliderFor>>();
  const { parameter, symbol, constant, reason } = operand;
  const label = fieldLabel(parameter, kind);
  if (!constant) return <div className="min-w-0 space-y-1">
    <div className="flex flex-wrap justify-between gap-x-2"><span className="font-medium">{label}</span><code className="break-all text-[var(--muted)]">{symbol}</code></div>
    <p className="text-[var(--muted)]">{reason}</p>
  </div>;
  const slider = dragScale ?? sliderFor(parameter, constant.value);
  const invalid = typed !== undefined && (!numberPattern.test(typed.trim()) || !validValue(parameter, Number(typed)));
  const message = parameter === "duration" ? "Enter a positive whole number." :
    parameter === "sigma" ? "Enter a positive number." : "Enter a finite number.";
  const change = (edited: string) => {
    setTyped(edited);
    if (numberPattern.test(edited.trim()) && validValue(parameter, Number(edited))) onChange(constant, Number(edited));
  };
  return <div className="min-w-0 space-y-1">
    <label className="flex flex-wrap justify-between gap-x-2" htmlFor={inputId}>
      <span className="font-medium">{label}</span><code className="break-all text-[var(--muted)]" aria-hidden="true">{symbol}</code>
    </label>
    <input id={inputId} type="text" inputMode={parameter === "duration" ? "numeric" : "decimal"}
      className={`${control} w-full font-mono`} disabled={disabled} aria-invalid={invalid || undefined}
      aria-describedby={invalid ? `${inputId}-error` : undefined} value={typed ?? constant.value}
      onChange={event => change(event.target.value)} onBlur={() => setTyped(undefined)}
      onKeyDown={event => { if (event.key === "Escape" || event.key === "Enter") event.currentTarget.blur(); }} />
    {slider && <input className="block h-5 w-full min-w-0 cursor-ew-resize accent-[var(--accent)]" type="range" {...slider}
      value={constant.value} disabled={disabled} aria-label={`${label} slider`}
      onPointerDown={() => setDragScale(slider)} onPointerUp={() => setDragScale(undefined)}
      onPointerCancel={() => setDragScale(undefined)} onBlur={() => setDragScale(undefined)}
      onChange={event => { setTyped(undefined); onChange(constant, event.currentTarget.valueAsNumber); }} />}
    <p id={`${inputId}-error`} className="h-4 truncate text-[var(--danger)]" title={invalid ? message : undefined}>
      {invalid ? message : ""}
    </p>
  </div>;
}

export default function BrowserPulseControls({ source, disabled, onEdit }: {
  source: string; disabled: boolean; onEdit: (source: string) => void;
}) {
  const waveforms = useMemo(() => waveformsFor(source), [source]);
  const [selection, select] = useState("");
  const chosen = waveforms.find(entry => entry.id === selection) ?? waveforms[0];
  const apply = (constant: Constant, value: number) => {
    if (disabled || constant.value === value) return;
    const scalarValue = String(value);
    const text = constant.type === "f64" && !/[.e]/i.test(scalarValue) ? `${scalarValue}.0` : scalarValue;
    const updated = [...constant.ranges].sort((a, b) => b.start - a.start).reduce((current, range) =>
      current.slice(0, range.start) + text + current.slice(range.end), source);
    onEdit(updated);
  };

  return <section id="browser-pulse-controls" aria-label="Pulse controls"
    className="max-h-64 min-w-0 shrink-0 space-y-2 overflow-auto border-b border-[var(--border)] bg-[var(--panel)] p-3 text-xs">
    <div className="flex flex-wrap items-center justify-between gap-2">
      {chosen && <label className="flex min-w-0 flex-wrap items-center gap-2 font-medium">Waveform
        <select className={`${control} max-w-full`} disabled={disabled} value={chosen.id} onChange={event => select(event.target.value)}>
          {waveforms.map(entry => <option key={entry.id} value={entry.id}>
            {entry.kind === "square" ? "Square" : "Gaussian"} · {entry.result} · line {entry.line}
          </option>)}
        </select>
      </label>}
      <div className="flex flex-wrap items-center gap-2">
        <p className="text-[var(--muted)]">{chosen ? "Edits update the MLIR draft." :
          "This source has no supported square or Gaussian waveform definition."}</p>
        <LearnButton topic="pulse_lab_waveform_controls" compact />
      </div>
    </div>
    {chosen && <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,8rem),1fr))] gap-3">
      {chosen.operands.map(operand => <ConstantControl key={`${chosen.id}:${operand.parameter}:${operand.symbol}`}
        operand={operand} kind={chosen.kind} disabled={disabled} onChange={apply} />)}
    </div>}
  </section>;
}
