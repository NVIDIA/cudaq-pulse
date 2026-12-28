// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef, useState } from "react";
import { PulseRpcError, rpc } from "./rpc";

const CONFIG_PATH = "pulse-lab.json";
const input = "w-full rounded-md border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-sm text-[var(--text)]";
const action = "rounded-md border border-[var(--border)] px-3 py-2 text-xs font-semibold text-[var(--text)] hover:bg-[var(--bg)] disabled:opacity-50";

const toolchains = [
  {
    name: "Python",
    fields: [
      { key: "python", label: "Interpreter", placeholder: "Uses the service's Python when unset" },
      { key: "qec_python", label: "CUDA-Q QEC interpreter", placeholder: "Uses the workspace Python when unset" },
    ],
  },
  {
    name: "Rust",
    fields: [
      { key: "rust_crate", label: "CUDA-Q Pulse crate", placeholder: "Path to the directory containing Cargo.toml" },
      { key: "rust_capi_library", label: "Rust C ABI library", placeholder: "Uses the shared C ABI library when unset" },
      { key: "cargo", label: "Cargo executable", placeholder: "cargo" },
      { key: "cargo_home", label: "Cargo home", placeholder: "CARGO_HOME" },
      { key: "cargo_target_dir", label: "Cargo target directory", placeholder: "CARGO_TARGET_DIR" },
    ],
  },
  {
    name: "Pulse C ABI",
    fields: [
      { key: "capi_library", label: "Shared library", placeholder: "CUDAQ_PULSE_CAPI_LIBRARY" },
    ],
  },
] as const;

interface FileRecord {
  text: string;
  revision: string;
}

interface RecipeEntry {
  name: string;
  path: string;
}

type Profile = Record<string, unknown> & { environment?: Record<string, unknown> };

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseProfile(text: string): Profile {
  const value: unknown = JSON.parse(text);
  if (!record(value)) throw new Error("The project profile must be a JSON object.");
  if (value.environment !== undefined && !record(value.environment)) {
    throw new Error("The project's environment must be a JSON object.");
  }
  return value as Profile;
}

function asText(value: unknown) {
  return typeof value === "string" ? value : "";
}

interface ProjectEnvironmentProps {
  visible: boolean;
  focusField?: string;
  onSaved: () => void;
}

export default function ProjectEnvironment({ visible, focusField, onSaved }: ProjectEnvironmentProps) {
  const [profile, setProfile] = useState<Profile>();
  const [recipes, setRecipes] = useState<RecipeEntry[]>([]);
  const [revision, setRevision] = useState("");
  const [saved, setSaved] = useState("");
  const [raw, setRaw] = useState("");
  const [advanced, setAdvanced] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [conflict, setConflict] = useState(false);
  const [busy, setBusy] = useState(false);
  const [version, setVersion] = useState(0);
  const loadedVersion = useRef<number>();
  const proposed = advanced ? raw : profile ? JSON.stringify(profile, null, 2) : "";
  const dirty = proposed !== saved;
  const readyToFocus = visible && Boolean(profile) && !busy;

  useEffect(() => {
    if (!readyToFocus || focusField === undefined) return;
    const field = document.getElementById(advanced ? "pulse-environment-json" : `pulse-environment-${focusField}`);
    (field ?? document.getElementById("environment-title"))?.focus();
  }, [focusField, readyToFocus, advanced]);

  useEffect(() => {
    if (!visible || loadedVersion.current === version) return;
    let active = true;
    setBusy(true);
    setError("");
    Promise.all([
      rpc<FileRecord>("read_file", { path: CONFIG_PATH }),
      rpc<RecipeEntry[]>("list_recipes"),
    ]).then(([file, nextRecipes]) => {
      if (!active) return;
      const config = parseProfile(file.text);
      const normalized = JSON.stringify(config, null, 2);
      setProfile(config);
      setRecipes(nextRecipes);
      setRevision(file.revision);
      setSaved(normalized);
      setRaw(normalized);
      setConflict(false);
      loadedVersion.current = version;
    }).catch(cause => {
      if (active) setError(cause instanceof Error ? cause.message : "Unable to load project settings.");
    }).finally(() => {
      if (active) setBusy(false);
    });
    return () => { active = false; };
  }, [visible, version]);

  useEffect(() => {
    if (!dirty) return;
    function confirmLeave(event: BeforeUnloadEvent) {
      event.preventDefault();
    }
    window.addEventListener("beforeunload", confirmLeave);
    return () => window.removeEventListener("beforeunload", confirmLeave);
  }, [dirty]);

  function setProperty(key: string, value: string) {
    setProfile(config => {
      if (!config) return config;
      const next = { ...config };
      if (value) next[key] = value;
      else delete next[key];
      return next;
    });
    setNotice("");
  }

  function setToolchain(key: string, value: string) {
    setProfile(config => {
      if (!config) return config;
      const environment = { ...config.environment };
      if (value) environment[key] = value;
      else delete environment[key];
      return { ...config, environment };
    });
    setNotice("");
  }

  function advancedMode(next: boolean) {
    setError("");
    try {
      if (next && profile) setRaw(JSON.stringify(profile, null, 2));
      else setProfile(parseProfile(raw));
      setAdvanced(next);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to read the profile JSON.");
    }
  }

  async function save(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setNotice("");
    setError("");
    try {
      const next = parseProfile(proposed);
      const text = JSON.stringify(next, null, 2);
      const result = await rpc<FileRecord>("write_file", { path: CONFIG_PATH, text: text + "\n", revision });
      setRevision(result.revision);
      setProfile(next);
      setSaved(text);
      setRaw(text);
      setNotice("Saved project environment.");
      onSaved();
    } catch (cause) {
      if (cause instanceof PulseRpcError && cause.code === "conflict") setConflict(true);
      setError(cause instanceof Error ? cause.message : "Unable to save project settings.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="space-y-3 border-t border-[var(--border)] pt-4" aria-labelledby="environment-title">
      <h2 id="environment-title" tabIndex={-1} className="text-sm font-semibold">Project environment</h2>
      {!profile && !error && <p role="status" className="text-xs text-[var(--muted)]">Loading project profile…</p>}
      {profile && (
        <form className="grid gap-3" onSubmit={save}>
          <div className="flex flex-wrap justify-between gap-2">
            <button type="button" className={action} onClick={() => advancedMode(!advanced)} disabled={busy}>
              {advanced ? "Toolchain fields" : "Edit profile JSON"}
            </button>
          </div>
          {advanced ? (
            <label className="grid gap-1 text-xs font-medium text-[var(--muted)]">
              pulse-lab.json
              <textarea id="pulse-environment-json" className={`${input} min-h-48 resize-y font-mono`} spellCheck={false} value={raw} disabled={busy}
                onChange={event => { setRaw(event.target.value); setNotice(""); }} />
            </label>
          ) : (
            <>
              <p className="text-xs text-[var(--muted)]">
                Set toolchain paths for this project. Relative paths resolve from its folder.
              </p>
              <label className="grid gap-1 text-xs font-medium text-[var(--muted)]">
                Project name
                <input className={input} value={asText(profile.name)} disabled={busy}
                  onChange={event => setProperty("name", event.target.value)} />
              </label>
              <label className="grid gap-1 text-xs font-medium text-[var(--muted)]">
                Default experiment
                <select className={input} value={asText(profile.default_recipe)} disabled={busy}
                  onChange={event => setProperty("default_recipe", event.target.value)}>
                  <option value="">Use first available</option>
                  {typeof profile.default_recipe === "string" && !recipes.some(recipe => recipe.path === profile.default_recipe)
                    && <option value={profile.default_recipe}>{profile.default_recipe}</option>}
                  {recipes.map(recipe => <option key={recipe.path} value={recipe.path}>{recipe.name}</option>)}
                </select>
              </label>
              {toolchains.map(toolchain => (
                <fieldset key={toolchain.name} className="grid min-w-0 gap-2 rounded-md border border-[var(--border)] p-2"
                  disabled={busy}>
                  <legend className="px-1 text-xs font-semibold">{toolchain.name}</legend>
                  {toolchain.fields.map(field => (
                    <label key={field.key} className="grid gap-1 text-xs text-[var(--muted)]">
                      {field.label}
                      <input id={`pulse-environment-${field.key}`} className={`${input} font-mono text-xs`} value={asText(profile.environment?.[field.key])}
                        placeholder={field.placeholder} autoComplete="off" spellCheck={false}
                        onChange={event => setToolchain(field.key, event.target.value)} />
                    </label>
                  ))}
                </fieldset>
              ))}
            </>
          )}
          <div className="flex flex-wrap gap-2">
            <button type="submit" className="rounded-md bg-[var(--accent)] px-3 py-2 text-xs font-bold text-black disabled:opacity-50"
              disabled={!dirty || busy || conflict}>Save environment</button>
            <button className={action} type="button" disabled={busy}
              onClick={() => {
                if (!dirty || window.confirm("Reload the saved profile and discard these edits?")) setVersion(current => current + 1);
              }}>Reload</button>
          </div>
        </form>
      )}
      {notice && <p role="status" className="break-words text-xs text-[var(--accent)]">{notice}</p>}
      {error && <p role="alert" className="break-words text-xs text-rose-400">{error}</p>}
    </section>
  );
}
