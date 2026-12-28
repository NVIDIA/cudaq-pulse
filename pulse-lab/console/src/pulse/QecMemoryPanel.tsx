// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useId, useState, type FormEvent } from "react";
import Panel from "../components/common/Panel";
import { detectorCodeOptions, starterDetectorFixture, type Basis } from "./starterDetectors";
import type { MemoryResult, MemorySettings } from "./detectorSimulation";
import { rpc } from "./rpc";
import { browserRuntime } from "./runtimeMode";
import { readWorkspaceMemoryCode, workspaceMemoryPath, type WorkspaceMemoryCode } from "./workspaceMemoryCode";

const muted = "text-[var(--muted)]";
const field = "block h-8 w-full min-w-0 rounded border border-[var(--border)] bg-[var(--bg)] px-2 text-xs";
const percent = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 2 });

function defaultSettings(fixture: WorkspaceMemoryCode): MemorySettings {
  return { rounds: 8, shots: 256, seed: 1, gateError: 0.002, readoutError: 0.005, basis: fixture.memoryBasis };
}

type SdkReport = {
  decoder: string;
  code: string;
  checks: number[][];
  check_ids?: string[];
  cases: { qubit: number; syndrome: number[]; correction: number[]; matched: boolean; time_ns: number;
    logical_flip?: boolean | null }[];
};

function FaultParity({ checks, checkIds, fault, id }: {
  checks: number[][];
  checkIds?: string[];
  fault: SdkReport["cases"][number];
  id: string;
}) {
  const correction = new Set(fault.correction);
  return <section id={id} aria-label={`Fault q${fault.qubit} parity checks`} className="space-y-1.5 border-t border-[var(--border)] pt-2">
    <h3 className="font-semibold">Fault q{fault.qubit} parity checks</h3>
    <div className="overflow-x-auto">
      <table className="w-full text-left tabular-nums" aria-label="Stock decoder parity comparison">
        <thead><tr className={muted}>{["Check", "Support", "Fault bit", "Correction bit"].map(label =>
          <th key={label} scope="col" className="px-1.5 py-1 font-medium sm:px-2">{label}</th>)}</tr></thead>
        <tbody>{checks.map((support, index) => {
          const bit = support.filter(qubit => correction.has(qubit)).length % 2;
          const mismatch = fault.syndrome[index] !== bit;
          return <tr key={index} className={`border-t border-[var(--border)] font-mono ${mismatch ? "text-[var(--danger)]" : ""}`}>
            <th scope="row" className="px-1.5 py-1 font-normal sm:px-2">{checkIds?.[index] ?? index}</th>
            <td className="px-1.5 py-1 sm:px-2">{support.map(qubit => `q${qubit}`).join(", ")}</td>
            <td className="px-1.5 py-1 sm:px-2">{fault.syndrome[index]}</td>
            <td className="px-1.5 py-1 sm:px-2">{bit}</td>
          </tr>;
        })}</tbody>
      </table>
    </div>
  </section>;
}

function StockDecoderCheck({ code, basis, codeRevision, onInterpreterSettings }: {
  code: string;
  basis: Basis;
  codeRevision?: string;
  onInterpreterSettings?: () => void;
}) {
  const [result, setResult] = useState<{ report?: SdkReport; error?: string }>();
  const [checking, setChecking] = useState(false);
  const [selected, select] = useState<number>();
  const parityId = useId();
  async function check() {
    setChecking(true);
    setResult(undefined);
    select(undefined);
    try {
      setResult({ report: await rpc<SdkReport>("check_qec_decoder", { code, basis, ...(codeRevision && { revision: codeRevision }) }) });
    } catch (error) {
      setResult({ error: error instanceof Error ? error.message : String(error) });
    } finally {
      setChecking(false);
    }
  }
  const report = result?.report;
  const fault = report?.cases.find(item => item.qubit === selected) ??
    report?.cases.find(item => !item.matched || item.logical_flip) ?? report?.cases[0];
  const logicalFlips = report?.check_ids ? report.cases.filter(item => item.logical_flip).length : undefined;
  const showLogicalFlips = logicalFlips !== undefined;
  return <details className="rounded border border-[var(--border)] px-3 py-2">
    <summary className="cursor-pointer font-semibold">CUDA-Q QEC SDK check</summary>
    <div className="mt-2 space-y-2">
      <p className={muted}>Check each detectable one-qubit fault with the stock decoder. The check uses the workspace Python by default.</p>
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" disabled={checking} onClick={check} className="h-8 rounded border border-[var(--border)] px-2 text-xs hover:border-[var(--accent)] disabled:opacity-50">
          {checking ? "Checking decoder…" : "Check stock decoder"}
        </button>
        {onInterpreterSettings && <button type="button" onClick={onInterpreterSettings}
          className="min-h-8 px-2 text-xs text-[var(--accent)] underline underline-offset-2">QEC Python settings</button>}
      </div>
      {result?.error && <p role="alert" className="text-[var(--danger)]">{result.error}</p>}
      {report && <div className="space-y-2">
        <p role="status"><code>{report.code} · {report.decoder}</code> · {report.cases.filter(item => item.matched).length} / {report.cases.length} syndromes matched
          {showLogicalFlips && ` · ${logicalFlips} residual logical ${logicalFlips === 1 ? "flip" : "flips"}`}
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-left tabular-nums" aria-label="Stock decoder check results">
            <thead><tr className={muted}>{["Fault", "Syndrome", "Correction", "Match", ...(showLogicalFlips ? ["Logical flip"] : []), "Decode time"].map(label =>
              <th scope="col" className="px-1.5 py-1 font-medium sm:px-2" key={label}>{label}</th>)}</tr></thead>
            <tbody>{report.cases.map(item => <tr key={item.qubit} className="border-t border-[var(--border)] font-mono">
              <th scope="row" className="px-1.5 py-1 font-normal sm:px-2">
                <button type="button" aria-label={`Inspect fault q${item.qubit}`} aria-controls={parityId}
                  aria-pressed={fault?.qubit === item.qubit} onClick={() => select(item.qubit)}
                  className={`rounded border px-1.5 py-0.5 hover:border-[var(--accent)] ${fault?.qubit === item.qubit
                    ? "border-[var(--accent)] text-[var(--accent)]" : "border-transparent"}`}>q{item.qubit}</button>
              </th>
              <td className="px-1.5 py-1 sm:px-2">{item.syndrome.join("")}</td>
              <td className="px-1.5 py-1 sm:px-2">{item.correction.map(qubit => `q${qubit}`).join(", ") || "—"}</td>
              <td className="px-1.5 py-1 sm:px-2">{item.matched ? "Yes" : "No"}</td>
              {showLogicalFlips && <td className="px-1.5 py-1 sm:px-2">
                {item.logical_flip == null ? "—" : item.logical_flip ? "Yes" : "No"}
              </td>}
              <td className="whitespace-nowrap px-1.5 py-1 sm:px-2">{(item.time_ns / 1000).toFixed(1)} µs</td>
            </tr>)}</tbody>
          </table>
        </div>
        {fault && <FaultParity id={parityId} checks={report.checks} checkIds={report.check_ids} fault={fault} />}
      </div>}
    </div>
  </details>;
}

function SimulationResult({ fixture, settings, result }: {
  fixture: WorkspaceMemoryCode; settings: MemorySettings; result: MemoryResult;
}) {
  const [selected, select] = useState(0);
  const index = Math.min(selected, result.counts.length - 1);
  const trace = result.firstShot[index];
  const scale = Math.max(1, ...result.counts.flat());
  const caption = (round: number) => round === settings.rounds ? "Final boundary" : `Round ${round + 1}`;
  const metrics = [
    { label: "Raw logical flips", count: result.logicalErrors },
    { label: "After local decoder", count: result.decodedErrors },
    { label: "Shots without a match", count: result.unmatched },
  ];
  return <div className="space-y-3">
    <dl className="grid gap-2 sm:grid-cols-3">
      {metrics.map(({ label, count }) => <div key={label} className="rounded border border-[var(--border)] px-3 py-2">
        <dt className={muted}>{label}</dt>
        <dd className="mt-0.5 font-mono tabular-nums">{count} / {settings.shots} · {percent.format(count / settings.shots)}</dd>
      </div>)}
    </dl>
    <div className="space-y-1.5">
      <h3 className="font-semibold">Detector events by round</h3>
      <div className="overflow-x-auto rounded border border-[var(--border)] bg-[var(--bg)]">
        <table aria-label="Detector event counts by check and round" className="text-center font-mono tabular-nums">
          <thead><tr>
            <th scope="col" className="sticky left-0 bg-[var(--panel)] px-2 py-1 text-left font-medium">Check</th>
            {result.counts.map((_, round) => <th scope="col" key={round} className="min-w-9 px-0.5 py-0.5 font-normal">
              <button type="button" aria-label={`Inspect ${caption(round).toLowerCase()}`} aria-pressed={index === round}
                onClick={() => select(round)} className={`h-7 w-full rounded border ${index === round ? "border-[var(--accent)] text-[var(--accent)]" : "border-transparent hover:border-[var(--border)]"}`}>
                {round === settings.rounds ? "End" : round + 1}
              </button>
            </th>)}
          </tr></thead>
          <tbody>{fixture.checks.map((check, checkIndex) => <tr key={check.id}>
            <th scope="row" className="sticky left-0 bg-[var(--panel)] px-2 py-0.5 text-left font-normal">{check.id}</th>
            {result.counts.map((counts, round) => <td key={round} className="px-0.5 py-0.5">
              <span className={`relative isolate block rounded px-0.5 py-0.5 ${round === index ? "outline outline-1 outline-[var(--border)]" : ""}`}>
                <span aria-hidden="true" className="absolute inset-0 -z-10 rounded bg-[var(--accent)]"
                  style={{ opacity: counts[checkIndex] ? 0.1 + (0.24 * counts[checkIndex]) / scale : 0 }} />
                {counts[checkIndex]}
              </span>
            </td>)}
          </tr>)}</tbody>
        </table>
      </div>
      <p className={muted}>{caption(index)} · shot 1 · {trace.events.length
        ? `Fired ${trace.events.map(check => fixture.checks[check].id).join(", ")}` : "No detectors fired"}</p>
    </div>
    <details className="rounded border border-[var(--border)] px-3 py-2">
      <summary className="cursor-pointer font-semibold">Circuit and decoder</summary>
      <p className={`mt-2 ${muted}`}>The simulation starts in the +1 stabilizer sector. Each round prepares a check ancilla, propagates faults through its CNOTs, and measures it. The final ideal syndrome closes the detector record. Logical {settings.basis} acts on {fixture.logical[settings.basis].map(index => `q${index}`).join(", ")}.</p>
      <p className={`mt-1 ${muted}`}>The local decoder compares detector signatures with weighted single faults in this circuit. It reports missing matches from compound faults. Rates use the artificial noise entered above.</p>
    </details>
  </div>;
}

function MemoryExperiment({ fixture, code, codeRevision, onInterpreterSettings }: {
  fixture: WorkspaceMemoryCode;
  code: string;
  codeRevision?: string;
  onInterpreterSettings?: () => void;
}) {
  const [draft, setDraft] = useState(() => defaultSettings(fixture));
  const [settings, setSettings] = useState(draft);
  const [completed, setCompleted] = useState<{ settings: MemorySettings; result?: MemoryResult; error?: string }>();
  const current = completed?.settings === settings ? completed : undefined;
  const active = current?.result || current?.error;
  useEffect(() => {
    if (typeof Worker === "undefined") {
      setCompleted({ settings, error: "Detector simulation needs browser worker support." });
      return;
    }
    const worker = new Worker(new URL("./detectorSimulation.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = ({ data }: MessageEvent<{ result?: MemoryResult; error?: string }>) => {
      setCompleted({ settings, ...data });
      worker.terminate();
    };
    worker.onerror = () => {
      setCompleted({ settings, error: "The detector simulation worker could not start." });
      worker.terminate();
    };
    worker.postMessage({ settings, code: fixture });
    return () => worker.terminate();
  }, [fixture, settings]);

  function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSettings({ ...draft });
  }
  const fields = [
    { key: "rounds", label: "Rounds", min: 1, max: 32, step: 1, scale: 1 },
    { key: "shots", label: "Shots", min: 1, max: 2048, step: 1, scale: 1 },
    { key: "seed", label: "Seed", min: 0, max: 0xffffffff, step: 1, scale: 1 },
    { key: "gateError", label: "CNOT error (%)", min: 0, max: 50, step: "any", scale: 100 },
    { key: "readoutError", label: "Readout error (%)", min: 0, max: 50, step: "any", scale: 100 },
  ] as const;
  const hasChecksInBasis = fixture.checks.some(check => check.basis === draft.basis);

  return <>
    <form onSubmit={run} className="grid grid-cols-2 items-end gap-2 md:grid-cols-4 xl:grid-cols-7">
      {fields.map(({ key, label, min, max, step, scale }) => <label key={key} className={muted}>{label}
        <input required className={`${field} mt-1 text-[var(--text)]`} type="number" min={min} max={max} step={step}
          value={Number.isFinite(draft[key]) ? Number((draft[key] * scale).toPrecision(14)) : ""}
          onChange={event => setDraft(values => ({ ...values, [key]: event.target.valueAsNumber / scale }))} />
      </label>)}
      <label className={muted}>Logical basis
        <select className={`${field} mt-1 text-[var(--text)]`} value={draft.basis}
          onChange={event => setDraft(values => ({ ...values, basis: event.target.value as Basis }))}>
          <option value="X">X memory</option>
          <option value="Z">Z memory</option>
        </select>
      </label>
      <button type="submit" className="h-8 rounded border border-[var(--accent)] px-2 text-xs font-medium text-[var(--accent)] disabled:opacity-50"
        disabled={!active}>Simulate</button>
    </form>
    {current?.result ? <SimulationResult fixture={fixture} settings={settings} result={current.result} />
      : current?.error ? <p role="alert" className="text-[var(--danger)]">{current.error}</p>
      : <p role="status" className={muted}>Simulating detector rounds…</p>}
    {!browserRuntime && (hasChecksInBasis
      ? <StockDecoderCheck key={draft.basis} code={code} codeRevision={codeRevision} basis={draft.basis}
        onInterpreterSettings={onInterpreterSettings} />
      : <p className={muted}>This code has no {draft.basis}-basis checks for the SDK comparison.</p>)}
  </>;
}

const starterCodes = new Map(detectorCodeOptions.map(([key, fixture]) => [key, { ...fixture, qubits: fixture.qubits.length }]));

export default function QecMemoryPanel({ starter, workspaceRevision, onInterpreterSettings }: {
  starter?: string;
  workspaceRevision?: number;
  onInterpreterSettings?: () => void;
}) {
  const initial = starterDetectorFixture(starter);
  const fallback = detectorCodeOptions.find(([, fixture]) => fixture === initial)?.[0] ?? "transmons";
  const [selection, select] = useState<string>();
  const [workspace, setWorkspace] = useState<{ code?: WorkspaceMemoryCode; revision?: string; error?: string }>();
  useEffect(() => {
    let active = true;
    async function load() {
      try {
        const file = await rpc<{ text: string; revision: string }>("read_file", { path: workspaceMemoryPath });
        if (active) setWorkspace({ code: readWorkspaceMemoryCode(file.text), revision: file.revision });
      } catch (error) {
        if (!active) return;
        if (error && typeof error === "object" && "code" in error && error.code === "not_found") setWorkspace(undefined);
        else setWorkspace({ error: error instanceof Error ? error.message : String(error) });
      }
    }
    void load();
    return () => { active = false; };
  }, [workspaceRevision]);
  const selected = selection ?? (workspace?.code ? "workspace" : fallback);
  const code = selected === "workspace" && !workspace?.code ? fallback : selected;
  const fixture = code === "workspace" && workspace?.code ? workspace.code : (starterCodes.get(code) ?? starterCodes.get(fallback)!);
  return <section id="detector-simulation" className="min-w-0 scroll-mt-24" aria-label="QEC memory simulation">
    <Panel title="Memory simulation" actions={<span className="rounded border border-[var(--border)] px-2 py-0.5 text-xs">Simulated</span>}>
      <div className="min-w-0 space-y-3 text-xs">
        <label className={`block max-w-xs ${muted}`}>Detector code
          <select value={code}
            onChange={event => select(event.target.value)} className={`${field} mt-1 text-[var(--text)]`}>
            {workspace?.code && <option value="workspace">{workspace.code.experiment} · Workspace</option>}
            {detectorCodeOptions.map(([key, item]) => <option key={key} value={key}>{item.experiment}</option>)}
          </select>
        </label>
        {workspace?.error && <p role="alert" className="text-[var(--danger)]"><code>{workspaceMemoryPath}</code> · {workspace.error}</p>}
        <MemoryExperiment key={code === "workspace" ? workspace?.revision ?? fallback : code}
          fixture={fixture} code={code} codeRevision={code === "workspace" ? workspace?.revision : undefined}
          onInterpreterSettings={onInterpreterSettings} />
      </div>
    </Panel>
  </section>;
}
