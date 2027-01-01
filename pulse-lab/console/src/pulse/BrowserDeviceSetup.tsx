// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import LearnButton from "../components/common/LearnButton";
import type { RecipeFile } from "../components/sweeps/sweepData";
import type { BrowserDeviceProfile } from "./browser/workspace";
import { rpc } from "./rpc";

type ModeDraft = { key: number; carrier: string; levels: string; driveScale: string };

const control = "min-w-0 w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1.5 text-xs text-[var(--text)] disabled:opacity-60";
const secondary = "inline-block rounded border border-[var(--border)] px-2 py-1.5 text-xs hover:border-[var(--accent)] disabled:opacity-50";
const messageOf = (error: unknown) => error instanceof Error ? error.message : String(error);

function modeDrafts(experiment: RecipeFile): ModeDraft[] {
  const options = experiment.recipe.routine.options;
  const levelCounts = Array.isArray(options?.level_counts) ? options.level_counts : [];
  const driveScales = Array.isArray(options?.drive_scale_rad_per_ns) ? options.drive_scale_rad_per_ns : [];
  if (!Array.isArray(options?.modes)) return [];
  return options.modes.map((carrier: number, key: number) => ({ key, carrier: String(carrier),
    levels: String(levelCounts[carrier] ?? 2), driveScale: String(driveScales[carrier] ?? "") }));
}

function attachedProfile(experiment: RecipeFile) {
  const path = experiment.recipe.routine.options?.target_profile;
  return typeof path === "string" ? path : "";
}

export default function BrowserDeviceSetup({ experiment, onSaved }: { experiment: RecipeFile; onSaved: () => void }) {
  const [profiles, setProfiles] = useState<BrowserDeviceProfile[]>([]);
  const [profilePath, setProfilePath] = useState(() => attachedProfile(experiment));
  const [modes, setModes] = useState(() => modeDrafts(experiment));
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const changedProfile = profilePath !== attachedProfile(experiment);
  const changedModes = JSON.stringify(modes.map(({ key: _, ...mode }) => mode)) !==
    JSON.stringify(modeDrafts(experiment).map(({ key: _, ...mode }) => mode));
  const profile = profiles.find(entry => entry.path === profilePath);

  useEffect(() => {
    let current = true;
    rpc<BrowserDeviceProfile[]>("browser_device_profiles").then(value => {
      if (current) setProfiles(value);
    }).catch(reason => { if (current) setError(messageOf(reason)); })
      .finally(() => { if (current) setLoading(false); });
    return () => { current = false; };
  }, []);

  useEffect(() => {
    setProfilePath(attachedProfile(experiment));
    setModes(modeDrafts(experiment));
  }, [experiment]);

  async function importProfile(file: File | undefined) {
    if (!file || busy) return;
    setBusy(true);
    setNotice("");
    setError("");
    try {
      if (file.size > 2 * 1024 * 1024) throw new Error("Device profiles can contain at most 2 MiB.");
      const text = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
      const imported = await rpc<BrowserDeviceProfile>("import_browser_device_profile", { path: `devices/${file.name}`, text });
      setProfiles(current => [...current, imported].sort((a, b) => a.path.localeCompare(b.path)));
      setProfilePath(imported.path);
      setNotice("Profile imported. Save the device setup to attach it.");
    } catch (reason) { setError(messageOf(reason)); }
    finally { setBusy(false); }
  }

  function updateMode(key: number, field: "carrier" | "levels" | "driveScale", value: string) {
    setModes(current => current.map(row => row.key === key ? { ...row, [field]: value } : row));
  }

  function addMode() {
    setModes(current => {
      const used = new Set(current.filter(mode => mode.carrier !== "").map(mode => Number(mode.carrier)));
      const next = profile?.carriers.find(carrier => !used.has(carrier)) ?? Array.from({ length: current.length + 1 }, (_, id) => id)
        .find(id => !used.has(id));
      const key = current.reduce((max, mode) => Math.max(max, mode.key), -1) + 1;
      return [...current, { key, carrier: String(next ?? 0), levels: "2", driveScale: current.some(row => row.driveScale !== "") ? "1" : "" }];
    });
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || (!changedModes && !changedProfile)) return;
    setBusy(true);
    setNotice("");
    setError("");
    try {
      await rpc<RecipeFile>("configure_browser_device", { path: experiment.path, revision: experiment.revision,
        profile: changedProfile ? profilePath || null : undefined,
        modes: changedModes ? modes.map(row => ({ carrier: Number(row.carrier), levels: Number(row.levels),
          driveScale: row.driveScale === "" ? undefined : Number(row.driveScale) })) : undefined });
      setNotice("Device setup saved. The next run uses these simulator settings.");
      onSaved();
    } catch (reason) { setError(messageOf(reason)); }
    finally { setBusy(false); }
  }

  return <form aria-label="Browser device setup" className="min-w-0 space-y-3 border-t border-[var(--border)] pt-3" onSubmit={save}>
    <fieldset disabled={busy} className="grid min-w-0 gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
      <div className="min-w-0 space-y-2">
        <label className="grid min-w-0 gap-1 text-xs font-semibold">Device profile
          <select className={control} value={profilePath} onChange={event => setProfilePath(event.target.value)} disabled={loading}>
            <option value="">No saved profile</option>
            {profilePath && !profile && <option value={profilePath}>{profilePath} · {loading ? "Loading" : "Unavailable"}</option>}
            {profiles.map(entry => <option key={entry.path} value={entry.path}>{entry.name ? `${entry.name} · ${entry.path}` : entry.path}</option>)}
          </select>
        </label>
        <p className="text-xs text-[var(--muted)]">The profile supplies topology and control resources.</p>
        <div className="flex flex-wrap items-center gap-2">
          <label className={`${secondary} cursor-pointer focus-within:outline focus-within:outline-1 focus-within:outline-[var(--accent)]`}>
            Import profile<input className="sr-only" type="file" accept=".json,application/json" onChange={event => {
              const file = event.currentTarget.files?.[0];
              event.currentTarget.value = "";
              void importProfile(file);
            }} />
          </label>
          {profile && <Link className={secondary} to={`/?${new URLSearchParams({ source: profile.path })}`}>Edit profile JSON</Link>}
        </div>
      </div>

      <div className="min-w-0 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold">CPU simulation scope</h3>
          <LearnButton topic="pulse_lab_simulation_scope" compact />
        </div>
        <p className="text-xs text-[var(--muted)]">Select physical qudits and their level counts. Leave all drive scales blank to use the MLIR settings.</p>
        {modes.length === 0 && <p className="text-xs text-[var(--muted)]">Using the experiment’s current mode settings.</p>}
        {modes.map((row, index) => <div key={row.key} className="grid min-w-0 grid-cols-2 items-end gap-2 sm:grid-cols-[repeat(3,minmax(0,1fr))_auto]">
          <label className="grid min-w-0 gap-1 text-[var(--muted)] text-xs">Physical qudit ID
            <input className={control} aria-label={`Physical qudit ID ${index + 1}`} type="number" min="0" step="1" required
              value={row.carrier} onChange={event => updateMode(row.key, "carrier", event.target.value)} />
          </label>
          <label className="grid min-w-0 gap-1 text-[var(--muted)] text-xs">Levels
            <input className={control} aria-label={`Levels for mode ${index + 1}`} type="number" min="1" max="81" step="1" required
              value={row.levels} onChange={event => updateMode(row.key, "levels", event.target.value)} />
          </label>
          <label className="grid min-w-0 gap-1 text-[var(--muted)] text-xs">Drive scale (rad/ns)
            <input className={control} aria-label={`Drive scale for mode ${index + 1}`} type="number" step="any" placeholder="MLIR"
              value={row.driveScale} onChange={event => updateMode(row.key, "driveScale", event.target.value)} />
          </label>
          <button type="button" className={secondary} aria-label={`Remove mode ${index + 1}`}
            onClick={() => setModes(current => current.filter(mode => mode.key !== row.key))}>Remove</button>
        </div>)}
        <button type="button" className={secondary} onClick={addMode}>Include qudit</button>
      </div>
    </fieldset>
    <div className="flex flex-wrap items-center gap-2">
      <button type="submit" className="rounded bg-[var(--accent)] px-3 py-1.5 text-xs font-bold text-black disabled:opacity-50"
        disabled={busy || (!changedProfile && !changedModes)}>Save device setup</button>
      {notice && <p role="status" className="min-w-0 break-words text-xs text-[var(--muted)]">{notice}</p>}
      {error && <p role="alert" className="min-w-0 break-words text-xs text-[var(--danger)]">{error}</p>}
    </div>
  </form>;
}
