// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import type { DeviceView } from "../../config/navigation";
import { readExperimentFile, readExperimentVisual } from "../../pulse/experimentInputs";
import { browserRuntime } from "../../pulse/runtimeMode";
import type { Workspace } from "../../pulse/Workspace";
import Panel from "../common/Panel";
import type { Recipe, RecipeFile, SweepRun } from "../sweeps/sweepData";
import CarrierGraph from "./CarrierGraph";
import ControlComposer from "./ControlComposer";
import HardwareAdapterPanel from "./HardwareAdapterPanel";
import { parseTargetProfile, parseVisualChannels, type HardwareChannel, type HardwareId, type TargetProfile } from "./workspaceHardware";

type Profile = { path: string; target?: TargetProfile; error?: string };
type RecipeHardware = {
  profile?: Profile;
  execution?: Profile;
  inventory?: Profile;
  programChannels: HardwareChannel[];
  programError?: string;
};

const muted = "text-xs text-[var(--pl-fg-muted)]";
const cardLink = "pl-button";
const alertText = "break-words text-xs text-[var(--pl-danger-fg)]";
const message = (reason: unknown) => reason instanceof Error ? reason.message : String(reason);
const joined = (values?: Array<number | string>) => values?.length ? values.join(", ") : undefined;

function executionProfilePath(recipe: Recipe) {
  const routine = recipe.routine;
  const options = routine?.options;
  const language = routine?.kind === "visual" ? options?.language : routine?.kind;
  if (language === "mlir" && typeof options?.target_profile === "string" && options.target_profile) return options.target_profile;
  return language === "python" && typeof options?.system_file === "string" ? options.system_file || undefined : undefined;
}

function profilePath(recipe: Recipe) {
  const device = recipe.routine?.options?.device_profile;
  return typeof device === "string" && device ? device : executionProfilePath(recipe);
}

function sweepCarriers(recipe: Recipe | undefined, execution: TargetProfile | undefined, run?: SweepRun | null): number[] {
  if (!recipe || (recipe.backend && recipe.backend !== "simulator")) return [];
  const recorded = run?.results?.find(point => point.simulation_modes?.length)?.simulation_modes;
  if (recorded) return recorded;
  const options = recipe.routine?.options;
  const modes = options?.modes;
  if (Array.isArray(modes) && modes.every(id => Number.isSafeInteger(id) && id >= 0)) return modes;
  const configuredQudits = options?.qudits;
  const carriers = execution?.carriers ?? [];
  if (Array.isArray(configuredQudits)) {
    return configuredQudits.flatMap(index => {
      const id = carriers.find(carrier => carrier.logicalIndex === index)?.id;
      return typeof id === "number" ? [id] : [];
    });
  }
  return carriers.length === 1 && typeof carriers[0].id === "number" ? [carriers[0].id] : [];
}

async function readProfile(path: string, runId?: string): Promise<Profile> {
  try {
    const file = await readExperimentFile(path, runId);
    const target = parseTargetProfile(JSON.parse(file.text));
    return target ? { path, target } : { path, error: "This document uses an unrecognized device schema." };
  } catch (error) {
    return { path, error: message(error) };
  }
}

async function readRecipeHardware(recipe: Recipe, runId?: string): Promise<RecipeHardware> {
  const profile = profilePath(recipe);
  const execution = executionProfilePath(recipe);
  const source = recipe.routine?.kind === "visual" ? recipe.routine.source : undefined;
  const inventory = recipe.routine?.options?.target_profile;
  const [resolvedProfile, program, resolvedInventory, resolvedExecution] = await Promise.allSettled([
    profile ? readProfile(profile, runId) : undefined,
    source ? readExperimentVisual(source, runId) : undefined,
    typeof inventory === "string" && inventory !== profile && inventory !== execution ? readProfile(inventory, runId) : undefined,
    execution && execution !== profile ? readProfile(execution, runId) : undefined,
  ]);
  return {
    profile: resolvedProfile.status === "fulfilled" ? resolvedProfile.value : undefined,
    execution: execution === profile && resolvedProfile.status === "fulfilled" ? resolvedProfile.value
      : resolvedExecution.status === "fulfilled" ? resolvedExecution.value : undefined,
    inventory: resolvedInventory.status === "fulfilled" ? resolvedInventory.value : undefined,
    programChannels: program.status === "fulfilled" ? parseVisualChannels(program.value?.program) : [],
    programError: program.status === "rejected" ? message(program.reason) : undefined,
  };
}

function Facts({ values }: { values: Record<string, unknown> }) {
  return (
    <dl className="grid gap-x-5 gap-y-2 sm:grid-cols-2 xl:grid-cols-3">
      {Object.entries(values).filter(([, value]) => value !== undefined && value !== "").map(([title, value]) => (
        <div key={title} className="min-w-0">
          <dt className={muted}>{title}</dt>
          <dd className="break-words text-sm font-medium tabular-nums">{String(value)}</dd>
        </div>
      ))}
    </dl>
  );
}

type Cell = string | number | undefined;

function HardwareTable({ title, columns, rows }: { title: string; columns: string[]; rows: Cell[][] }) {
  const [filter, setFilter] = useState("");
  if (rows.length === 0) return null;
  const query = filter.trim().toLowerCase();
  const visible = query ? rows.filter(row => row.some(cell => String(cell ?? "").toLowerCase().includes(query))) : rows;
  return (
    <div className="min-w-0 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold">{title} <span className={muted}>({rows.length})</span></h3>
        {rows.length > 12 && <input type="search" aria-label={`Filter ${title.toLowerCase()}`} placeholder="Filter" value={filter}
          onChange={event => setFilter(event.target.value)}
          className="min-w-0 max-w-full rounded-[var(--pl-radius-sm)] border border-[var(--pl-line)] bg-[var(--pl-surface-2)] px-2 py-1 text-xs" />}
      </div>
      {visible.length > 0 ? (
        <div className="max-h-72 overflow-auto rounded-[var(--pl-radius-md)] border border-[var(--pl-line)]" tabIndex={0} role="region" aria-label={title}>
          <table className="w-full text-left text-xs tabular-nums">
            <thead className="sticky top-0 bg-[var(--pl-surface-2)]">
              <tr>{columns.map(column => <th key={column} scope="col" className="border-b border-[var(--pl-line)] px-2 py-1.5 font-medium text-[var(--pl-fg-subtle)]">{column}</th>)}</tr>
            </thead>
            <tbody>{visible.map((row, index) => (
              <tr key={index} className="border-b border-[var(--pl-line)] last:border-b-0 hover:bg-[var(--pl-surface-2)]">
                {row.map((cell, column) => <td key={columns[column]} className="break-words px-2 py-1.5 align-top">{cell ?? "—"}</td>)}
              </tr>
            ))}</tbody>
          </table>
        </div>
      ) : <p className={muted}>No entries match the filter.</p>}
    </div>
  );
}

const lineKinds = new Map([
  ["drive", "Drive line"], ["readout", "Readout line"], ["coupling", "Coupling line"],
  ["move", "Move line"], ["broadcast_drive", "Broadcast drive line"],
]);

function Channels({ title, channels }: { title: string; channels: HardwareChannel[] }) {
  const bound = channels.some(line => line.targetLine !== undefined);
  const columns = ["Line", "Kind", "Qudits", "Controller", ...(bound ? ["Target line"] : [])];
  return <HardwareTable title={title} columns={columns}
    rows={channels.map(line => [line.name, lineKinds.get(line.kind) ?? line.kind, joined(line.carriers), line.controller,
      ...(bound ? [line.targetLine] : [])])} />;
}

const ghz = (value?: number) => value === undefined ? undefined : `${Number(value.toPrecision(8))} GHz`;
const hz = (value?: number) => value === undefined ? undefined : ghz(value / 1e9);

export default function WorkspaceHardwareTab({
  view, workspace, experiment, run, recorded, experimentPending, targetEditor, rackNotice, onAttached, onAdaptersChanged, starter,
}: {
  view: DeviceView;
  workspace: Workspace;
  starter?: string;
  experiment: RecipeFile | null;
  run: SweepRun | null;
  recorded: boolean;
  experimentPending?: boolean;
  targetEditor?: ReactNode;
  rackNotice?: ReactNode;
  onAttached?: () => void;
  onAdaptersChanged?: () => void;
}) {
  const [detail, setDetail] = useState<{ key: string; value?: RecipeHardware; error?: string }>();
  const [refreshVersion, setRefreshVersion] = useState(0);
  const [selection, setSelection] = useState<{ key: string; carriers: HardwareId[] }>();
  const overview = view === "all";
  const controlVisible = view !== "quantum";
  const [controlOpened, setControlOpened] = useState(controlVisible);
  const path = experiment?.path;
  const recipe = experiment?.recipe;
  const runId = recorded ? run?.id : undefined;
  const deviceKey = JSON.stringify([workspace.root, path, experiment?.revision, runId]);
  const recordedPath = run?.recipe ? profilePath(run.recipe) : undefined;
  const recordedProfile = run && recordedPath && run.files && Object.prototype.hasOwnProperty.call(run.files, recordedPath)
    ? `/?${new URLSearchParams({ run: run.id, source: recordedPath })}`
    : undefined;
  const current = detail?.key === deviceKey ? detail : undefined;
  const profile = current?.value?.profile;
  const execution = current?.value?.execution;
  const inventory = current?.value?.inventory;
  const target = recorded && profile ? profile.target : profile?.target ?? inventory?.target;
  const selected = selection?.key === deviceKey ? selection.carriers : [];
  const physical = selected.filter(id => typeof id === "number");
  const calibrationQuery = path ? new URLSearchParams({ recipe: path }) : undefined;
  if (runId) calibrationQuery?.set("run", runId);
  if (physical.length) calibrationQuery?.set("carrier", String(physical[0]));
  if (physical.length > 1) calibrationQuery?.set("peer", String(physical[1]));
  const channels = profile?.target?.controllers?.length ? profile.target.channels : inventory?.target?.channels ?? target?.channels;
  const controllers = profile?.target?.controllers ?? inventory?.target?.controllers;
  const links = profile?.target?.links ?? inventory?.target?.links;
  const composition = run?.recipe?.routine?.options?.control_composition;
  const recordedComposition = run && typeof composition === "string" && run.files &&
    Object.prototype.hasOwnProperty.call(run.files, composition)
    ? `/?${new URLSearchParams({ run: run.id, source: composition })}`
    : undefined;
  const declaredChannels = current?.value?.programChannels ?? [];
  const hasResources = Boolean(channels?.length || controllers?.length || links?.length);
  const hasTopology = Boolean(target?.carriers?.length || target?.couplings?.length || target?.sites?.length);
  const physicalCarriers = target?.carriers ?? [];
  const workingRun = run?.recipe_revision === experiment?.revision ? run : undefined;
  const configuredCarriers = sweepCarriers(recipe, execution?.target, workingRun);
  const active = typeof recipe?.routine?.options?.device_profile === "string" && (recipe.backend ?? "simulator") === "simulator"
    ? [...new Set(configuredCarriers.length ? configuredCarriers : declaredChannels.flatMap(channel =>
      channel.carriers?.filter(id => typeof id === "number") ?? []))]
      .filter(id => physicalCarriers.some(carrier => carrier.id === id))
    : [];

  useEffect(() => {
    const refresh = () => setRefreshVersion(version => version + 1);
    window.addEventListener("focus", refresh);
    return () => window.removeEventListener("focus", refresh);
  }, []);

  useEffect(() => {
    if (controlVisible) setControlOpened(true);
  }, [controlVisible]);

  useEffect(() => {
    if (!path || !recipe) return;
    let active = true;
    readRecipeHardware(recipe, runId).then(value => {
      if (active) setDetail({ key: deviceKey, value });
    }).catch(error => {
      if (active) setDetail({ key: deviceKey, error: message(error) });
    });
    return () => { active = false; };
  }, [path, recipe, runId, deviceKey, refreshVersion]);

  return (
    <div id="device" role="region" className="min-w-0 space-y-4 scroll-mt-24" aria-label="Device configuration">
      <div id="device-quantum" role="region" aria-label="Quantum" hidden={view === "control-system"} className="min-w-0 space-y-4 scroll-mt-24">
        {overview && <h2 className="text-base font-semibold text-[var(--pl-fg)]">Quantum</h2>}
        <section id="target" className="scroll-mt-24">
          <Panel title={recorded ? "Recorded target profile" : "Current target profile"} actions={<div className="flex flex-wrap gap-2">
            {recordedProfile && <Link className={cardLink} to={recordedProfile}>View recorded profile</Link>}
            {calibrationQuery && <Link className={cardLink}
              to={`/calibration?${calibrationQuery}#calibration-database`}>Calibration database</Link>}
          </div>}>
            <div className="min-w-0 space-y-3">
              {current?.error && <p role="alert" className={alertText}>{current.error}</p>}
              {path && !current && <div role="status" className="grid gap-2">
                <span className="sr-only">Loading device profile…</span>
                <div aria-hidden="true" className="pl-skeleton h-4 w-2/3" />
                <div aria-hidden="true" className="pl-skeleton h-4 w-1/2" />
              </div>}
              {!recipe && !experimentPending && <p className="pl-empty">{recorded ? "Open a recorded run to see its device profile." : "No working device profile is open."}</p>}
              {recipe && <Facts values={{
                Run: runId?.slice(0, 8),
                Source: recipe.routine?.source,
                Calibration: recipe.calibration,
                "Device profile": profile?.path,
                "Device model": target?.model,
                "Device name": target?.name,
                "Physical qudits": target?.carriers?.length,
                "Simulated qudits": active.length ? `${active.length} of ${physicalCarriers.length} · ${active.map(id => physicalCarriers.find(carrier => carrier.id === id)?.label ?? `q${id}`).join(", ")}` : undefined,
                Clock: ghz(target?.clockGHz),
              }} />}
              {profile?.error && <p role="alert" className={alertText}>{profile.error}</p>}
              {execution?.path !== profile?.path && execution?.error && <p role="alert" className={alertText}>{execution.error}</p>}
              {targetEditor}
            </div>
          </Panel>
        </section>

        <section id="topology" className="scroll-mt-24">
          <Panel title="Device topology">
            <div key={path} className="min-w-0 space-y-4">
              {!hasTopology && <p className={muted}>{recorded ? "No topology was captured for this selection." : recipe && !profile
                ? "This recipe resolves its target through the toolchain. Attach a saved system or target profile to inspect its topology here."
                : "No qudit, coupling, or site data is available for the selected recipe."}</p>}
              {hasTopology && <CarrierGraph key={deviceKey} carriers={physicalCarriers} couplings={target?.couplings ?? []}
                sites={target?.sites} selected={selected} activeCarriers={active} onSelect={carriers => setSelection({ key: deviceKey, carriers })} />}
              {calibrationQuery && physical.length > 0 && <Link className={cardLink}
                to={`/calibration?${calibrationQuery}#calibration-database`}>
                {physical.length === 1 ? `Open calibrations for q${physical[0]}` : `Open calibrations for q${physical[0]}–q${physical[1]}`}
              </Link>}
              <HardwareTable title="Qudits" columns={["Qudit ID", "Label", "Logical index", "Site", "Qudit frequency", "Readout frequency"]}
                rows={physicalCarriers.map(carrier => [carrier.id, carrier.label, carrier.logicalIndex, carrier.site, hz(carrier.frequencyHz), hz(carrier.readoutFrequencyHz)])} />
              <HardwareTable title="Couplings" columns={["Qudits", "Kind", "Name", "Controller", "Strength"]}
                rows={(target?.couplings ?? []).map(coupling => [joined(coupling.carriers), coupling.kind, coupling.name, coupling.controller, hz(coupling.strengthHz)])} />
              <HardwareTable title="Sites" columns={["ID", "Coordinates (µm)", "Zones"]}
                rows={(target?.sites ?? []).map(site => [site.id, joined(site.coordinates), joined(site.zones) ?? site.zone])} />
            </div>
          </Panel>
        </section>
      </div>

      {(controlVisible || controlOpened) && <div id="device-control-system" role="region" aria-label="Control System"
        hidden={!controlVisible} className="min-w-0 space-y-4 scroll-mt-24">
        {overview && <h2 className="text-base font-semibold text-[var(--pl-fg)]">Control System</h2>}
        {!recorded && <section id="control-composition" className="space-y-2 scroll-mt-24">
          <ControlComposer key={workspace.root} workspace={workspace} starter={starter} experiment={experiment}
            experimentPending={experimentPending} onAttached={onAttached} attachmentHint={rackNotice}
            deviceCarriers={target?.carriers?.flatMap(carrier => typeof carrier.id === "number" ? [carrier.id] : [])}
            quditLabels={target?.carriers && Object.fromEntries(physicalCarriers.flatMap(carrier =>
              typeof carrier.id === "number" && carrier.label ? [[carrier.id, carrier.label] as const] : []))} />
        </section>}

        <section id="resources" className="scroll-mt-24">
          <Panel title="Control resources" actions={recordedComposition &&
            <Link className={cardLink} to={recordedComposition}>View recorded composition</Link>}>
            <div key={path} className="min-w-0 space-y-4">
              {!overview && current?.error && <p role="alert" className={alertText}>{current.error}</p>}
              {inventory && <Facts values={{ "Resource inventory": inventory.path }} />}
              {!hasResources && <p className={muted}>The selected recipe has no inspectable device resource inventory.</p>}
              <Channels title="Device lines" channels={channels ?? []} />
              <HardwareTable title="Controllers" columns={["Name", "ID", "Kind"]}
                rows={(controllers ?? []).map(controller => [controller.name, controller.id, controller.kind])} />
              <HardwareTable title="Classical links" columns={["Name", "Source", "Target", "Controllers"]}
                rows={(links ?? []).map(link => [link.name, link.source, link.target, joined(link.controllers)])} />
              {inventory?.error && <p role="alert" className={alertText}>{inventory.error}</p>}
              {declaredChannels.length > 0 && <Channels title="Program lines" channels={declaredChannels} />}
              {current?.value?.programError && <p role="alert" className={alertText}>{current.value.programError}</p>}
            </div>
          </Panel>
        </section>

        {!recorded && !browserRuntime && <section id="adapters" className="scroll-mt-24">
          <HardwareAdapterPanel key={workspace.root} workspace={workspace} experiment={experiment}
            onChanged={onAdaptersChanged} onSelected={onAttached} />
        </section>}
      </div>}
    </div>
  );
}
