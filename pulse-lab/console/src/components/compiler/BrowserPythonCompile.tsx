// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { forwardRef, useCallback, useEffect, useImperativeHandle, useState } from "react";
import { createPortal } from "react-dom";
import { useNavigate } from "react-router-dom";
import { rpc } from "../../pulse/rpc";
import { captureBrowserPython, MAX_BROWSER_PYTHON_CARRIERS, prepareBrowserPython } from "../../pulse/browser/pythonCapture";
import { browserPythonExampleDevices, browserPythonExampleKernels } from "../../pulse/browser/pythonExamples";
import { pythonStarters } from "../../pulse/browser/pythonStarters";
import type { BrowserDeviceProfile } from "../../pulse/browser/workspace";
import type { PythonCaptureSettings } from "../../pulse/browser/portable";
import LearnButton from "../common/LearnButton";
import { describeError, type ProjectFile, type PythonCapture, type PythonCompiler } from "./pulseCompiler";
import BrowserPythonRun from "./BrowserPythonRun";

type BrowserPythonProps = {
  path: string;
  paths: string[];
  source: string;
  loading: boolean;
  compiling: boolean;
  visible: boolean;
  toolsHost: HTMLElement | null;
  reportHost: HTMLElement | null;
  onRunScript?: () => void;
  onJump?: (line: number) => void;
};

const BrowserPythonCompile = forwardRef<PythonCompiler, BrowserPythonProps>(function BrowserPythonCompile({
  path, paths, source, loading, compiling, visible, toolsHost, reportHost, onRunScript, onJump,
}, ref) {
  const navigate = useNavigate();
  const [latestCapture, setLatestCapture] = useState<{ path: string; draft: string; inputs: PythonCapture }>();
  const [opening, setOpening] = useState(false);
  const [error, setError] = useState("");
  const [profiles, setProfiles] = useState<BrowserDeviceProfile[]>([]);
  const [deviceBySource, setDeviceBySource] = useState<Record<string, string>>({});
  const [bindingsBySource, setBindingsBySource] = useState<Record<string, string>>({});
  const [runningScript, setRunningScript] = useState(false);
  const starter = pythonStarters.get(path);
  const defaultDevice = starter && paths.includes(starter.device) ? starter.device : browserPythonExampleDevices.get(path);
  const devicePath = deviceBySource[path] ?? defaultDevice ?? "";
  const bindingsText = bindingsBySource[path] ?? "";
  const preset = starter?.device === devicePath ? starter : undefined;
  const automatic = preset
    ? paths.includes(preset.device) && (!preset.inventory || paths.includes(preset.inventory))
    : browserPythonExampleKernels.has(path) && (!devicePath || paths.includes(devicePath));

  useEffect(() => {
    if (!visible) return;
    let current = true;
    rpc<BrowserDeviceProfile[]>("browser_device_profiles").then(result => {
      if (current) setProfiles(result.filter(profile => profile.format === "cudaq-pulse.system/1" &&
        profile.carriers.length >= 1 && profile.carriers.length <= MAX_BROWSER_PYTHON_CARRIERS));
    }).catch(() => { if (current) setProfiles([]); });
    return () => { current = false; };
  }, [path, paths, visible]);

  const capture = useCallback(async (draft: string, signal: AbortSignal) => {
    setLatestCapture(undefined);
    setError("");
    const overrides: unknown = bindingsText.trim() ? JSON.parse(bindingsText) : {};
    if (!overrides || typeof overrides !== "object" || Array.isArray(overrides) ||
        !Object.values(overrides).every(value => typeof value === "number" && Number.isFinite(value))) {
      throw new Error("Python parameter bindings use JSON names and finite numbers.");
    }
    const bindings = { ...preset?.bindings, ...overrides };
    const [device, inventory] = await Promise.all([
      devicePath ? rpc<ProjectFile>("read_file", { path: devicePath }) : undefined,
      preset?.inventory ? rpc<ProjectFile>("read_file", { path: preset.inventory }) : undefined,
    ]);
    signal.throwIfAborted();
    const { experiment, sources, locations } = await captureBrowserPython({
      source: draft, path, device: device?.text, inventory: inventory?.text, bindings,
      recipe: preset && {
        target: preset.target, projection: preset.projection, metricLevel: preset.metricLevel, dt: preset.dt,
        axes: preset.axes.filter(axis => !Object.prototype.hasOwnProperty.call(overrides, axis.name)),
      },
    }, signal);
    signal.throwIfAborted();
    const point_index = experiment.recipe.axes.reduce((index, axis) => {
      const count = axis.values?.length || axis.samples?.length || axis.count || 1;
      return index * count + Math.floor(count / 2);
    }, 0);
    const capture_settings: PythonCaptureSettings = {
      path, device: devicePath || undefined, inventory: preset?.inventory, bindings,
      recipe: preset && {
        target: preset.target, projection: preset.projection, metricLevel: preset.metricLevel, dt: preset.dt,
        axes: preset.axes.filter(axis => !Object.prototype.hasOwnProperty.call(overrides, axis.name)),
      },
    };
    const inputs = { payload: JSON.stringify(experiment), point_index, source_locations: locations, capture_settings,
      captured_sources: [...new Map([...sources, ...[device, inventory].flatMap(input =>
        input ? [{ path: input.path, text: input.text }] : [])].map(input => [input.path, input])).values()] };
    setLatestCapture({ path, draft, inputs });
    return inputs;
  }, [bindingsText, devicePath, path, preset]);

  useImperativeHandle(ref, () => ({
    path, key: JSON.stringify([devicePath, bindingsText]), automatic, runningScript, capture, prepare: prepareBrowserPython,
  }), [automatic, bindingsText, capture, devicePath, path, runningScript]);

  if (!visible) return null;
  const current = latestCapture?.path === path && latestCapture.draft === source ? latestCapture.inputs : undefined;
  async function openExperiment() {
    if (!current || opening) return;
    setOpening(true);
    setError("");
    try {
      const { path } = await rpc<{ path: string }>("import_browser_experiment", {
        payload: current.payload, captured_sources: current.captured_sources, capture_settings: current.capture_settings,
      });
      navigate({ pathname: "/run", search: new URLSearchParams({ recipe: path }).toString() });
    } catch (cause) {
      setError(describeError(cause));
    } finally {
      setOpening(false);
    }
  }
  const isBusy = loading || compiling || runningScript;
  return <>
    <BrowserPythonRun path={path} source={source} loading={loading || compiling} reportHost={reportHost} onJump={onJump}
      onRunning={running => {
        setRunningScript(running);
        if (running) onRunScript?.();
      }} />
    {reportHost && current && !compiling && createPortal(<div className="flex flex-wrap items-center gap-2 border-b border-[var(--pl-line)] p-2">
      <button type="button" className="pl-button" disabled={opening} onClick={() => void openExperiment()}>Open Python experiment</button>
      {error && <p className="text-xs text-[var(--pl-danger-fg)]" role="alert">{error}</p>}
    </div>, reportHost)}
    {toolsHost && createPortal(<details className="border-t border-[var(--pl-line)] px-2 py-1.5 text-xs">
      <summary className="cursor-pointer" data-command="python-settings">Python settings</summary>
      <div className="mt-2 grid min-w-0 gap-2">
        <label className="grid min-w-0 gap-1">Python device profile
          <select aria-label="Python device profile" className="pl-input min-w-0" value={devicePath} disabled={isBusy} onChange={event => {
            const next = event.target.value;
            setDeviceBySource(previous => ({ ...previous, [path]: next }));
            setLatestCapture(undefined);
          }}>
            <option value="">Built-in single-qudit system</option>
            {devicePath && !profiles.some(profile => profile.path === devicePath) && <option value={devicePath}>{devicePath}</option>}
            {profiles.map(profile => <option key={profile.path} value={profile.path} title={profile.path}>{profile.name ?? profile.path}</option>)}
          </select>
        </label>
        <label className="grid min-w-0 gap-1">Fixed values (JSON)
          <input className="pl-input min-w-0 font-mono" value={bindingsText} placeholder={'{"amplitude": 0.15}'} disabled={isBusy}
            onChange={event => {
              const value = event.currentTarget.value;
              setBindingsBySource(previous => ({ ...previous, [path]: value }));
              setLatestCapture(undefined);
            }} />
        </label>
        <div><LearnButton topic="pulse_lab_python_bindings" compact /></div>
      </div>
    </details>, toolsHost)}
  </>;
});

export default BrowserPythonCompile;
