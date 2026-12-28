// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useId, useRef, useState, type CSSProperties, type DragEvent, type ReactNode } from "react";
import ScrubNumber from "../../design/ScrubNumber";
import DacSampleGrid from "./DacSampleGrid";
import { dacBadge, formatDelayNs, lineDelayBadges, partAccent, partDelayBadge, wireDelayNs } from "./partCatalog";
import "./controlWiring.css";
import {
  lineLabels, measurementLabels, partFields, stageKinds,
  type Composition, type Line, type LineKind, type Measurement, type Part, type PartField, type PartKind, type Wire,
} from "./controlComposition";

export const controlInput = "min-w-0 w-full rounded-[var(--pl-radius-sm)] border border-[var(--pl-line)] bg-[var(--pl-surface-2)] px-2.5 py-1.5 text-xs text-[var(--pl-fg)] disabled:opacity-50";
export const controlButton = "pl-button touch-manipulation";
export const controlPrimary = "pl-button pl-button--primary touch-manipulation";
export const controlMuted = "text-xs text-[var(--pl-fg-muted)]";
const card = "control-card min-w-0 space-y-3";
const row = "grid min-w-0 gap-3 sm:grid-cols-2 lg:grid-cols-3";

export function Field({ label, children, className = "" }: { label: string; children: ReactNode; className?: string }) {
  return <label className={`grid min-w-0 content-start gap-1 ${controlMuted} ${className}`}>
    <span>{label}</span>
    {children}
  </label>;
}

const units = ["GHz", "ns", "dB", "Hz", "samples"];

function unitOf(label: string, name = "") {
  const unit = /\(([^)]+)\)$/.exec(label)?.[1];
  if (unit && units.includes(unit)) return unit;
  return name.endsWith("samples") ? "samples" : undefined;
}

function scrubStep(unit: string | undefined, initial: number | undefined, integer?: boolean) {
  if (integer) return 1;
  if (unit === "GHz") return initial !== undefined && initial > 0 && initial < 0.1 ? 0.001 : 0.01;
  if (unit === "Hz") return 1e6;
  if (unit === "dB") return 0.5;
  return 0.1;
}

function parseDraft(text: string) {
  const trimmed = text.trim();
  if (!trimmed) return null;
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : undefined;
}

function Numeric({ value, label, min, integer, change, placeholder, choices, unit, step }: {
  value: unknown; label: string; min?: number; integer?: boolean; change: (value: number | null) => void;
  placeholder?: string; choices?: number[]; unit?: string; step?: number;
}) {
  const id = useId();
  const listId = useId();
  const [draft, setDraft] = useState<string>();
  const current = typeof value === "number" && Number.isFinite(value) ? value : null;
  const parsed = draft === undefined ? undefined : parseDraft(draft);
  const shown = draft !== undefined && (parsed === undefined || parsed === current) ? draft : current ?? "";
  return <div className={`grid min-w-0 content-start gap-1 ${controlMuted}`}>
    <label htmlFor={id}>{label}</label>
    <ScrubNumber id={id} type="number" value={shown} unit={unit} integer={integer} min={min}
      step={step ?? scrubStep(unit, current ?? undefined, integer)} placeholder={placeholder}
      list={choices?.length ? listId : undefined} inputClassName="tabular-nums"
      onValueChange={text => {
        setDraft(text);
        const next = parseDraft(text);
        if (next !== undefined) change(next);
      }} />
    {Boolean(choices?.length) && <datalist id={listId}>{choices?.map(choice => <option key={choice} value={choice} />)}</datalist>}
  </div>;
}

function PartRef({ label, parts, kinds, value, optional, change }: {
  label: string; parts: Part[]; kinds: PartKind[]; value: unknown; optional?: boolean; change: (value: string) => void;
}) {
  const selected = typeof value === "string" ? value : "";
  const choices = parts.filter(part => kinds.includes(part.kind));
  return <Field label={label}>
    <select className={controlInput} value={selected} onChange={event => change(event.target.value)}>
      <option value="">{optional ? "None" : `Choose ${kinds.join(" or ")}`}</option>
      {selected && !choices.some(part => part.id === selected) && <option value={selected}>{selected} (unavailable)</option>}
      {choices.map(part => <option key={part.id} value={part.id}>{part.id}</option>)}
    </select>
  </Field>;
}

const reorderType = "application/x-pulse-stage-order";

function occurrenceKeys(values: string[]) {
  const seen = new Map<string, number>();
  return values.map(id => {
    const count = seen.get(id) ?? 0;
    seen.set(id, count + 1);
    return `${id}#${count}`;
  });
}

function OrderedChoices({ label, values, parts, kinds, change, reorderable }: {
  label: string; values: string[]; parts: Part[]; kinds: PartKind[]; change: (values: string[], action?: string) => void;
  reorderable?: boolean;
}) {
  const [selected, setSelected] = useState("");
  const [dragging, setDragging] = useState<number>();
  const [over, setOver] = useState<number>();
  const [announcement, setAnnouncement] = useState("");
  const [refocus, setRefocus] = useState<{ key: string; direction: "earlier" | "later" }>();
  const list = useRef<HTMLOListElement>(null);
  const choices = parts.filter(part => kinds.includes(part.kind) && !values.includes(part.id));
  const current = choices.some(part => part.id === selected) ? selected : "";
  const keys = occurrenceKeys(values);

  useEffect(() => {
    if (!refocus || !list.current) return;
    const item = Array.from(list.current.children).find(child => child instanceof HTMLElement && child.dataset.key === refocus.key);
    const buttons = item ? Array.from(item.querySelectorAll<HTMLButtonElement>("button[data-move]")) : [];
    const target = buttons.find(button => button.dataset.move === refocus.direction && !button.disabled)
      ?? buttons.find(button => !button.disabled);
    target?.focus();
    setRefocus(undefined);
  }, [refocus]);

  function moveTo(from: number, to: number, direction?: "earlier" | "later") {
    if (from === to || from < 0 || to < 0 || from >= values.length || to >= values.length) return;
    const next = values.slice();
    const [item] = next.splice(from, 1);
    next.splice(to, 0, item);
    change(next, `move ${item} to position ${to + 1}`);
    setAnnouncement(`Moved ${item} to position ${to + 1} of ${values.length}.`);
    if (direction) setRefocus({ key: keys[from], direction });
  }

  function endDrag() {
    setDragging(undefined);
    setOver(undefined);
  }

  return <fieldset className="min-w-0 space-y-2 sm:col-span-full">
    <legend className={controlMuted}>{label}</legend>
    {values.length > 0 && <ol ref={list} className="control-order space-y-1">
      {values.map((id, index) => {
        const drag = reorderable && values.length > 1 ? {
          draggable: true,
          onDragStart: (event: DragEvent<HTMLLIElement>) => {
            event.dataTransfer?.setData(reorderType, String(index));
            if (event.dataTransfer) event.dataTransfer.effectAllowed = "move";
            setDragging(index);
          },
          onDragOver: (event: DragEvent<HTMLLIElement>) => {
            if (dragging === undefined) return;
            event.preventDefault();
            if (event.dataTransfer) event.dataTransfer.dropEffect = "move";
            setOver(index);
          },
          onDrop: (event: DragEvent<HTMLLIElement>) => {
            if (dragging === undefined) return;
            event.preventDefault();
            event.stopPropagation();
            moveTo(dragging, index);
            endDrag();
          },
          onDragEnd: endDrag,
        } : {};
        return <li key={keys[index]} data-key={keys[index]} {...drag}
          className={`control-order__item flex min-w-0 flex-wrap items-center gap-1 text-xs${drag.draggable ? " is-draggable" : ""}${dragging === index ? " is-dragging" : ""}${
            over === index && dragging !== undefined && dragging !== index ? " is-drop-target" : ""}`}>
          {drag.draggable && <span aria-hidden="true" className="control-order__grip" title="Drag to reorder">⠿</span>}
          <span className="mr-auto break-all font-mono">{id}{!parts.some(part => part.id === id && kinds.includes(part.kind)) && " (unavailable)"}</span>
          <button type="button" className={controlButton} data-move="earlier" onClick={() => moveTo(index, index - 1, "earlier")}
            disabled={index === 0} aria-label={`Move ${id} earlier`}>↑</button>
          <button type="button" className={controlButton} data-move="later" onClick={() => moveTo(index, index + 1, "later")}
            disabled={index === values.length - 1} aria-label={`Move ${id} later`}>↓</button>
          <button type="button" className={controlButton} onClick={() => change(values.filter((_, i) => i !== index), `remove ${id}`)}
            aria-label={`Remove ${id} from ${label}`}>Remove</button>
        </li>;
      })}
    </ol>}
    {reorderable && <p className="sr-only" role="status">{announcement}</p>}
    <div className="flex items-center gap-2">
      <select className={controlInput} aria-label={`Choose for ${label}`} value={current} onChange={event => setSelected(event.target.value)}>
        <option value="">Choose {kinds.join(", ")}</option>
        {choices.map(part => <option key={part.id} value={part.id}>{part.id}</option>)}
      </select>
      <button type="button" className={controlButton} disabled={!current} onClick={() => {
        change([...values, current], `add ${current}`);
        setSelected("");
      }}>Add</button>
    </div>
  </fieldset>;
}

function Identifier({ value, rename }: { value: string; rename: (value: string) => void }) {
  const [draft, setDraft] = useState(value);
  const commit = () => {
    if (draft.trim() !== value) rename(draft.trim());
    setDraft(value);
  };
  return <Field label="ID">
    <input className={`${controlInput} font-mono`} value={draft} onChange={event => setDraft(event.target.value)}
      onBlur={commit} onKeyDown={event => { if (event.key === "Enter") event.currentTarget.blur(); }} />
  </Field>;
}

function PartEditorField({ field, part, parts, change }: { field: PartField; part: Part; parts: Part[]; change: (value: unknown) => void }) {
  const value = part.fields[field.name];
  if (field.type === "number") {
    const unit = unitOf(field.label, field.name);
    return <Numeric label={field.label} value={value} min={field.min} integer={field.integer} unit={unit}
      step={scrubStep(unit, field.initial, field.integer)} placeholder={String(field.initial)} change={next => change(next ?? undefined)} />;
  };
  if (field.type === "ref") return <PartRef label={field.label} parts={parts} kinds={field.kinds} value={value}
    optional={field.optional} change={next => change(next || undefined)} />;
  if (field.type === "refs") return <OrderedChoices label={field.label} values={Array.isArray(value) ? value.filter(id => typeof id === "string") : []}
    parts={parts} kinds={field.kinds} change={change} />;
  const limits: unknown[] = Array.isArray(value) ? value : [];
  function setLimit(index: number, next: number | null) {
    const values = [limits[0] ?? null, limits[1] ?? null];
    values[index] = next;
    change(values.every(item => item === null) ? undefined : values);
  }
  return <fieldset className="grid min-w-0 gap-2 sm:col-span-full sm:grid-cols-2">
    <legend className={controlMuted}>{field.label}</legend>
    <Numeric label="Low edge" value={limits[0]} min={0} unit="Hz" change={next => setLimit(0, next)} />
    <Numeric label="High edge" value={limits[1]} min={0} unit="Hz" change={next => setLimit(1, next)} />
  </fieldset>;
}

function partBadge(part: Part) {
  return part.kind === "DAC" ? dacBadge(part.fields) : partDelayBadge(part.fields);
}

export function PartsEditor({ parts, selected, select, change, rename, remove }: {
  parts: Part[]; selected?: string; select: (id: string) => void; change: (part: Part, field: PartField) => void;
  rename: (current: string, next: string) => boolean; remove: (id: string) => void;
}) {
  const part = parts.find(part => part.id === selected) ?? parts[0];
  return <div className="grid min-w-0 items-start gap-3 md:grid-cols-[minmax(0,13rem)_minmax(0,1fr)]">
      <ul aria-label="Parts" className="max-h-60 min-w-0 space-y-1 overflow-auto">
        {parts.map(item => <li key={item.id}>
          <button type="button" style={{ "--part-accent": partAccent(item.kind) } as CSSProperties}
            className={`control-part-row ${item === part ? "is-current" : ""}`} aria-pressed={item === part} onClick={() => select(item.id)}>
            <span className="break-all font-mono">{item.id}</span><span className="shrink-0 text-[var(--pl-fg-subtle)]">{item.kind}</span>
            {partBadge(item) && <span className="control-part-row__badge pl-badge">{partBadge(item)}</span>}
          </button>
        </li>)}
      </ul>
    {part && <div key={part.id} role="group" aria-label={`Part ${part.id}`} className={card}
      style={{ "--part-accent": partAccent(part.kind) } as CSSProperties}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <h3 className="control-part-title">{part.kind}</h3>
          {partBadge(part) && <span className="pl-badge tabular-nums">{partBadge(part)}</span>}
        </div>
        <button type="button" className={controlButton} onClick={() => remove(part.id)}>Remove part</button>
      </div>
      <div className={row}>
        <Identifier value={part.id} rename={id => { if (rename(part.id, id)) select(id); }} />
        {partFields[part.kind].map(field => <PartEditorField key={field.name} field={field} part={part} parts={parts} change={value => {
          const fields = { ...part.fields };
          if (value === undefined) delete fields[field.name];
          else fields[field.name] = value;
          change({ ...part, fields }, field);
        }} />)}
        {part.kind === "DAC" && <DacSampleGrid fields={part.fields} />}
      </div>
    </div>}
  </div>;
}

function LineEditor({ line, document, carriers, change, rename, remove }: {
  line: Line; document: Composition; carriers: number[]; change: (line: Line, field?: string, label?: string) => void;
  rename: (value: string) => void; remove: () => void;
}) {
  const parts = document.parts;
  return <fieldset className={card} aria-label={`Line ${line.id}`}>
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="flex min-w-0 flex-wrap items-center gap-2">
        <h3 className="text-xs font-semibold">{lineLabels[line.kind]} · {line.id}</h3>
        {lineDelayBadges(document, line).map(text => <span key={text} className="pl-badge tabular-nums">Measured {text}</span>)}
      </div>
      <button type="button" className={controlButton} onClick={remove}>Remove line</button>
    </div>
    <div className={row}>
      <Identifier value={line.id} rename={rename} />
      <Field label="Line kind">
        <select className={controlInput} value={line.kind} onChange={event => {
          const kind = event.target.value as LineKind;
          const terminal = kind === "return" ? "Input" : "Output";
          change({ ...line, kind, terminal: parts.some(part => part.id === line.terminal && part.kind === terminal) ? line.terminal : "" });
        }}>
          {Object.entries(lineLabels).map(([kind, title]) => <option value={kind} key={kind}>{title}</option>)}
        </select>
      </Field>
      <Numeric label="Physical carrier ID" min={0} integer value={line.carrier} choices={carriers} change={carrier => change({ ...line, carrier }, "carrier")} />
      <PartRef label={line.kind === "return" ? "Input" : "Output"} parts={parts} kinds={[line.kind === "return" ? "Input" : "Output"]}
        value={line.terminal} change={terminal => change({ ...line, terminal })} />
      <OrderedChoices label="Analog stages in signal order" parts={parts} kinds={stageKinds} values={line.stages} reorderable
        change={(stages, action) => change({ ...line, stages }, undefined, action && `${action} on ${line.id} line`)} />
    </div>
  </fieldset>;
}

export function LinesEditor({ document, carriers, selected, select, add, replace, rename, remove }: {
  document: Composition; carriers: number[]; add: (kind: LineKind) => void; replace: (line: Line, field?: string, label?: string) => void;
  selected?: string; select: (id: string) => void;
  rename: (current: string, value: string) => void; remove: (id: string) => void;
}) {
  const current = document.lines.find(line => line.id === selected);
  return <div className="space-y-3">
    <div className="flex flex-wrap gap-2">
      {Object.entries(lineLabels).map(([kind, label]) => <button type="button" className={controlButton}
        key={kind} onClick={() => add(kind as LineKind)}>Add {label.toLowerCase()} line</button>)}
    </div>
    {current && <Field label="Analog lines"><select className={controlInput} value={current.id} onChange={event => select(event.target.value)}>
      <option value="">All analog lines</option>
      {document.lines.map(line => <option key={line.id} value={line.id}>{lineLabels[line.kind]} · {line.id}</option>)}
    </select></Field>}
    {(current ? [current] : document.lines).map(line => <LineEditor key={line.id} line={line} document={document} carriers={carriers}
      change={replace} rename={value => rename(line.id, value)} remove={() => remove(line.id)} />)}
  </div>;
}

export function WiresEditor({ document, selected, select, add, replace, rename, remove }: {
  document: Composition; add: () => void; replace: (wire: Wire) => void;
  selected?: string; select: (id: string) => void;
  rename: (current: string, value: string) => void; remove: (id: string) => void;
}) {
  const current = document.wires.find(wire => wire.id === selected);
  return <div className="space-y-3">
    <button type="button" className={controlButton} onClick={add}>Add feedback wire</button>
    {current && <Field label="Feedback wires"><select className={controlInput} value={current.id} onChange={event => select(event.target.value)}>
      <option value="">All feedback wires</option>
      {document.wires.map(wire => <option key={wire.id} value={wire.id}>{wire.id}</option>)}
    </select></Field>}
    {(current ? [current] : document.wires).map(wire => <fieldset key={wire.id} className={card} aria-label={`Wire ${wire.id}`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <h3 className="text-xs font-semibold">{wire.id}</h3>
          {wireDelayNs(document, wire.id) !== undefined
            && <span className="pl-badge tabular-nums">Measured {formatDelayNs(wireDelayNs(document, wire.id) as number)}</span>}
        </div>
        <button type="button" className={controlButton} onClick={() => remove(wire.id)}>Remove wire</button>
      </div>
      <div className={row}>
        <Identifier value={wire.id} rename={value => rename(wire.id, value)} />
        <PartRef label="Source" parts={document.parts} kinds={["Input", "Discriminator"]} value={wire.source}
          change={source => replace({ ...wire, source })} />
        <PartRef label="Target" parts={document.parts} kinds={["Sequencer", "Output"]} value={wire.target}
          change={target => replace({ ...wire, target })} />
        <PartRef label="Digital link" parts={document.parts} kinds={["DigitalLink"]} value={wire.via} optional
          change={via => replace({ ...wire, via: via || undefined })} />
      </div>
    </fieldset>)}
  </div>;
}

export function MeasurementsEditor({ document, carriers, add, replace, remove }: {
  document: Composition; carriers: number[]; add: () => void;
  replace: (index: number, measurement: Measurement, field?: string) => void; remove: (index: number) => void;
}) {
  return <div className="space-y-3">
    <button type="button" className={controlButton} onClick={add}>Add measured delay</button>
    {document.measurements.map((measurement, index) => <fieldset key={index} className={card} aria-label={`Measured delay ${index + 1}`}>
      <div className="flex justify-end gap-2">
        <button type="button" className={controlButton} onClick={() => remove(index)}>Remove measured delay</button>
      </div>
      <div className={row}>
        <Field label="Measurement kind">
          <select className={controlInput} value={measurement.kind} onChange={event => {
            const kind = event.target.value as Measurement["kind"];
            replace(index, kind === "wire" ? { kind, ns: measurement.ns, wire: "" }
              : { kind, ns: measurement.ns, carrier: measurement.kind === "wire" ? 0 : measurement.carrier });
          }}>
            {Object.entries(measurementLabels).map(([kind, title]) => <option value={kind} key={kind}>{title}</option>)}
          </select>
        </Field>
        {measurement.kind === "wire" ? <Field label="Feedback wire">
          <select className={controlInput} value={measurement.wire} onChange={event => replace(index, { ...measurement, wire: event.target.value })}>
            <option value="">Choose a wire</option>
            {measurement.wire && !document.wires.some(wire => wire.id === measurement.wire) &&
              <option value={measurement.wire}>{measurement.wire} (unavailable)</option>}
            {document.wires.map(wire => <option key={wire.id}>{wire.id}</option>)}
          </select>
        </Field> : <Numeric label="Physical carrier ID" min={0} integer value={measurement.carrier} choices={carriers}
          change={carrier => replace(index, { ...measurement, carrier }, "carrier")} />}
        <Numeric label="Measured time (ns)" min={0} unit="ns" value={measurement.ns} change={ns => replace(index, { ...measurement, ns }, "ns")} />
      </div>
    </fieldset>)}
  </div>;
}
