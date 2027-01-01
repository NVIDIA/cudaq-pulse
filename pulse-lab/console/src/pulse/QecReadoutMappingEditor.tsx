// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { formatValue, record, type RecordedArtifact, type RecordedRun } from "../components/controller/recordedTypes";
import type { RecipeFile } from "../components/sweeps/sweepData";
import { recordedQecMeasurements, recordedQecShotData, resolveQecRounds, type RecordedQecMeasurement } from "./recordedQecReadouts";
import { rpc } from "./rpc";
import { readWorkspaceMemoryCode, workspaceMemoryPath, type WorkspaceMemoryCode } from "./workspaceMemoryCode";

const muted = "text-[var(--muted)]";
const field = "h-8 min-w-0 max-w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2 text-xs text-[var(--text)]";
const button = "min-h-8 rounded border border-[var(--border)] px-2 text-xs hover:border-[var(--accent)] disabled:opacity-40";
const link = "text-[var(--accent)] underline underline-offset-2";

type Draft = Array<Array<number | undefined>>;
type WorkingInputs = {
  file: RecipeFile;
  code: WorkspaceMemoryCode;
  codeSpec: unknown;
  measurements: RecordedQecMeasurement[];
};

const message = (error: unknown) => error instanceof Error ? error.message : String(error);

async function verifySource(run: RecordedRun, source: string) {
  const current = await rpc<{ revision: string }>("read_file", { path: source });
  if (!run.source_revision || run.source_revision !== current.revision) {
    throw new Error("Record the current pulse source before mapping its readouts.");
  }
}

async function workingRecipe(run: RecordedRun, path: string) {
  const file = await rpc<RecipeFile>("read_recipe", { path });
  const recorded = run.recipe?.routine;
  const routine = file.recipe.routine;
  if (!recorded || recorded.kind !== routine.kind || recorded.entry !== routine.entry ||
    recorded.source !== routine.source || run.recipe?.target !== file.recipe.target) {
    throw new Error("Record the current experiment routine and target before mapping its readouts.");
  }
  if (run.execution?.backend && run.execution.backend !== (file.recipe.backend || "simulator")) {
    throw new Error("Record the current experiment backend before mapping its readouts.");
  }
  await verifySource(run, routine.source);
  return file;
}

async function memoryCode(file: RecipeFile) {
  try {
    const source = await rpc<{ text: string }>("read_file", { path: workspaceMemoryPath });
    return { code: readWorkspaceMemoryCode(source.text), codeSpec: JSON.parse(source.text) as unknown };
  } catch (error) {
    if (record(error).code !== "not_found") throw error;
    const embedded = record(file.recipe.routine.options?.qec_readouts).code;
    if (embedded === undefined) throw new Error(`Add ${workspaceMemoryPath} in Compiler to define the checks for this mapping.`);
    return { code: readWorkspaceMemoryCode(JSON.stringify(embedded)), codeSpec: embedded };
  }
}

function initialDraft({ file, code, measurements }: WorkingInputs): Draft {
  const saved = file.recipe.routine.options?.qec_readouts;
  if (saved !== undefined) {
    try {
      const resolved = resolveQecRounds(saved, measurements);
      if (JSON.stringify(resolved.code) === JSON.stringify(code)) return resolved.rounds;
    } catch {
      // A mapping for a different capture needs explicit assignments for this point.
    }
  }
  return [code.checks.map(() => undefined), code.checks.map(() => undefined)];
}

function measurementLabel({ identity, start, end }: RecordedQecMeasurement) {
  return `Readout ${identity.readout} · q${identity.qudit} · [${identity.iteration.join(", ")}] · ${formatValue(start)}–${formatValue(end)} ns`;
}

function MappingForm({ input, run, path }: { input: WorkingInputs; run: RecordedRun; path: string }) {
  const [file, setFile] = useState(input.file);
  const [rounds, setRounds] = useState(() => initialDraft(input));
  const [selectedRound, setSelectedRound] = useState(0);
  const [pending, setPending] = useState(false);
  const writing = useRef(false);
  const [result, setResult] = useState<{ saved?: boolean; error?: string; conflict?: boolean }>();
  const { code, codeSpec, measurements } = input;
  const checks = code.checks;
  const occupied = new Set(rounds.flat().filter(column => column !== undefined));
  const capacity = Math.floor(measurements.length / checks.length);

  const validation = useMemo(() => {
    if (rounds.some(round => round.some(column => column === undefined))) return {};
    const mapping = {
      version: 1, code: codeSpec,
      rounds: rounds.map(round => Object.fromEntries(checks.map((check, index) => [
        check.id, measurements[round[index] ?? -1]?.identity,
      ]))),
    };
    try {
      resolveQecRounds(mapping, measurements);
      return { mapping };
    } catch (error) {
      return { error: message(error) };
    }
  }, [checks, codeSpec, measurements, rounds]);

  function choose(check: number, column: string) {
    setRounds(previous => previous.map((round, index) => index === selectedRound
      ? round.map((value, slot) => slot === check ? (column === "" ? undefined : Number(column)) : value)
      : round));
    setResult(undefined);
  }

  async function update(operation: "save" | "reload") {
    if (writing.current || (operation === "save" && !validation.mapping)) return;
    writing.current = true;
    setPending(true);
    setResult(undefined);
    try {
      if (operation === "reload") {
        setFile(await workingRecipe(run, path));
      } else {
        const { recipe, revision } = file;
        await verifySource(run, recipe.routine.source);
        const options = { ...recipe.routine.options, qec_readouts: validation.mapping };
        setFile(await rpc<RecipeFile>("write_recipe", {
          path, revision, recipe: { ...recipe, routine: { ...recipe.routine, options } },
        }));
        setResult({ saved: true });
      }
    } catch (error) {
      setResult({ error: message(error), conflict: record(error).code === "conflict" });
    } finally {
      writing.current = false;
      setPending(false);
    }
  }

  if (capacity < 2) return <p className={muted}>
    {code.experiment} needs at least {checks.length * 2} measurements for two rounds. This point has {measurements.length}.
  </p>;

  return <div className="space-y-2">
    <p className={muted}>{code.experiment} · {file.recipe.name}</p>
    <p className={muted}>Choose an acquisition for each check in each round. Saving updates the working experiment. Run it again to capture the mapping.</p>
    <fieldset disabled={pending} className="min-w-0 space-y-2">
      <div className="flex flex-wrap items-baseline gap-2">
        <label className="flex flex-wrap items-baseline gap-2">Mapping round
          <select className={field} value={selectedRound} onChange={event => setSelectedRound(Number(event.currentTarget.value))}>
            {rounds.map((round, index) => <option key={index} value={index}>
              {index + 1} · {round.filter(column => column !== undefined).length}/{checks.length} assigned
            </option>)}
          </select>
        </label>
        <button type="button" className={button} disabled={rounds.length >= capacity} onClick={() => {
          setRounds([...rounds, checks.map(() => undefined)]);
          setSelectedRound(rounds.length);
          setResult(undefined);
        }}>Add round</button>
        {rounds.length > 2 && <button type="button" className={button} onClick={() => {
          setRounds(rounds.filter((_, index) => index !== selectedRound));
          setSelectedRound(Math.min(selectedRound, rounds.length - 2));
          setResult(undefined);
        }}>Remove round</button>}
      </div>
      <div className="grid gap-2 md:grid-cols-2">
        {checks.map((check, index) => {
          const selected = rounds[selectedRound][index];
          return <label className="grid min-w-0 gap-1" key={check.id}>
            <span className="font-mono">{check.id} · {check.support.map(qubit => `${check.basis}${qubit}`).join(" ")}</span>
            <select aria-label={`Round ${selectedRound + 1}, check ${check.id} readout`} className={field}
              value={selected ?? ""} onChange={event => choose(index, event.currentTarget.value)}>
              <option value="">Choose a recorded measurement</option>
              {measurements.map(measurement => <option key={measurement.column} value={measurement.column}
                disabled={measurement.column !== selected && occupied.has(measurement.column)}>
                {measurementLabel(measurement)}
              </option>)}
            </select>
          </label>;
        })}
      </div>
      <button type="button" className={button} disabled={!validation.mapping} onClick={() => void update("save")}>
        {pending ? "Working…" : "Save readout mapping"}
      </button>
    </fieldset>
    {validation.error && <p role="status" className={muted}>{validation.error}</p>}
    {result?.error && <p role="alert" className="break-words text-[var(--danger)]">{result.error}</p>}
    {result?.conflict && <button type="button" className={button} disabled={pending} onClick={() => void update("reload")}>
      Reload working experiment
    </button>}
    {result?.saved && <p role="status">
      Mapping saved. <Link className={link} to={`/run?${new URLSearchParams({ recipe: path })}`}>Open saved experiment in Run</Link>
    </p>}
  </div>;
}

type MappingSource = { run: RecordedRun; point: number; path: string; pointMeasurements?: unknown };

function MappingLoader({ run, point, path, pointMeasurements }: MappingSource) {
  const [state, setState] = useState<{ input?: WorkingInputs; error?: string }>();
  useEffect(() => {
    let current = true;
    async function load() {
      try {
        const [file, artifact] = await Promise.all([
          workingRecipe(run, path),
          rpc<RecordedArtifact>("read_artifact", { id: run.id, index: point, name: "shot_records" }),
        ]);
        if (!current) return;
        if (artifact.encoding !== "utf-8") throw new Error("This point has no inline shot metadata.");
        const measurements = recordedQecMeasurements(recordedQecShotData(artifact.text, pointMeasurements).measurements);
        const memory = await memoryCode(file);
        if (current) setState({ input: { file, measurements, ...memory } });
      } catch (error) {
        if (current) setState({ error: message(error) });
      }
    }
    void load();
    return () => { current = false; };
  }, [path, point, pointMeasurements, run]);

  if (state?.error) return <p role="alert" className="break-words text-[var(--danger)]">{state.error}</p>;
  if (!state?.input) return <p role="status" className={muted}>Loading the working experiment and captured readouts…</p>;
  return <MappingForm input={state.input} run={run} path={path} />;
}

export default function QecReadoutMappingEditor(source: MappingSource) {
  const [opened, setOpened] = useState(false);
  return <details id="qec-readout-mapping" className="scroll-mt-24 rounded border border-[var(--border)] px-3 py-2 text-xs"
    onToggle={event => { if (event.currentTarget.open) setOpened(true); }}>
    <summary className="cursor-pointer font-semibold">Map recorded readouts</summary>
    {opened && <div className="mt-2"><MappingLoader {...source} /></div>}
  </details>;
}
