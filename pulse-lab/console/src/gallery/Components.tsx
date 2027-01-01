// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from "react";
import Panel from "../components/common/Panel";
import { Icon, type IconName } from "../design/icons";

const BUTTONS = [
  { title: "Primary", className: "pl-button pl-button--primary", label: "Compile", busy: "Compiling…" },
  { title: "Secondary", className: "pl-button", label: "Reproduce", busy: "Starting…" },
];

function Sample({ state, children }: { state: string; children: ReactNode }) {
  return <div className="gallery-state">{children}<span>{state}</span></div>;
}

export function Buttons() {
  return <>
    {BUTTONS.map(({ title, className, label, busy }) => <div key={title}>
      <h4>{title}</h4>
      <div className="gallery-states">
        <Sample state="default"><button type="button" className={className}>{label}</button></Sample>
        <Sample state="hover"><button type="button" className={className} data-force="hover">{label}</button></Sample>
        <Sample state="focus-visible"><button type="button" className={className} data-force="focus-visible">{label}</button></Sample>
        <Sample state="disabled"><button type="button" className={className} disabled>{label}</button></Sample>
        {/* The app shows busy as a disabled button with a new label. */}
        <Sample state="busy"><button type="button" className={className} disabled>{busy}</button></Sample>
      </div>
    </div>)}
    <div>
      <h4>Icon</h4>
      <div className="gallery-states">
        <Sample state="default"><IconButton /></Sample>
        <Sample state="hover"><IconButton data-force="hover" /></Sample>
        <Sample state="focus-visible"><IconButton data-force="focus-visible" /></Sample>
        <Sample state="disabled"><IconButton disabled /></Sample>
        <Sample state="expanded"><IconButton aria-expanded /></Sample>
      </div>
    </div>
  </>;
}

function IconButton(props: { disabled?: boolean; "aria-expanded"?: boolean; "data-force"?: string }) {
  return <button type="button" className="pl-icon-button" aria-label="Settings" {...props}><Icon name="settings" /></button>;
}

const FIELD_STATES = [
  { state: "default" },
  { state: "hover", "data-force": "hover" },
  { state: "focus-visible", "data-force": "focus-visible" },
  { state: "disabled", disabled: true },
];

export function Fields() {
  return <>
    <div>
      <h4>Text field</h4>
      <div className="gallery-states">
        {FIELD_STATES.map(({ state, ...props }) => <Sample key={state} state={state}>
          <input className="gallery-field" aria-label={`Text field, ${state}`} defaultValue="4.85" {...props} />
        </Sample>)}
        <Sample state="placeholder"><input className="gallery-field" aria-label="Text field, placeholder" placeholder="GHz" /></Sample>
      </div>
    </div>
    <div>
      <h4>Select</h4>
      <div className="gallery-states">
        {FIELD_STATES.map(({ state, ...props }) => <Sample key={state} state={state}>
          <select className="gallery-field" aria-label={`Select, ${state}`} {...props}><option>Drive</option><option>Probe</option></select>
        </Sample>)}
      </div>
    </div>
    <div>
      <h4>Checkbox</h4>
      <div className="gallery-states">
        <Sample state="default"><input type="checkbox" aria-label="Checkbox, default" /></Sample>
        <Sample state="checked"><input type="checkbox" aria-label="Checkbox, checked" defaultChecked /></Sample>
        <Sample state="focus-visible"><input type="checkbox" aria-label="Checkbox, focus-visible" data-force="focus-visible" /></Sample>
        <Sample state="disabled"><input type="checkbox" aria-label="Checkbox, disabled" defaultChecked disabled /></Sample>
      </div>
    </div>
  </>;
}

const CHIPS = ["succeeded", "failed", "interrupted", "cancelled", "queued", "running"];

export function Badges() {
  return <>
    <div>
      <h4>Badge</h4>
      <span className="pl-badge">Simulated</span>
    </div>
    <div>
      <h4>Status chips</h4>
      <div className="gallery-states">
        {CHIPS.map(status => <span key={status} className={`pl-chip pl-chip--${status}`}>{status}</span>)}
      </div>
    </div>
  </>;
}

export function Panels() {
  return <>
    <Panel title="Panel">Content sits on the first surface.</Panel>
    <Panel title="Panel with a badge and an action" synthetic
      actions={<button type="button" className="pl-button pl-button--sm">Action</button>}>Content sits on the first surface.</Panel>
  </>;
}

export function Skeletons() {
  return <div className="gallery-skeletons" aria-hidden="true">
    <div className="pl-skeleton" />
    <div className="pl-skeleton" />
    <div className="pl-skeleton" />
  </div>;
}

const TOASTS = [
  { tone: "neutral", message: "Neutral, with an action", action: "Undo" },
  { tone: "success", message: "Success" },
  { tone: "danger", message: "Danger" },
];

// The markup of design/Toaster.tsx, which shows its toasts over the page and then removes them.
export function Toasts() {
  return <>
    {TOASTS.map(({ tone, message, action }) => <div key={tone} className={`pl-toast pl-toast--${tone}`}>
      <span className="pl-toast__message">{message}</span>
      {action && <button type="button" className="pl-toast__action">{action}</button>}
      <button type="button" className="pl-icon-button pl-toast__close" aria-label="Dismiss notification"><Icon name="close" size={14} /></button>
    </div>)}
    <p className="gallery-note">Success and danger have no styles of their own yet.</p>
  </>;
}

// A record, so that the type check reports an icon that is missing here.
const ICONS: Record<IconName, true> = {
  compiler: true, device: true, quantum: true, controlSystem: true, run: true, calibration: true,
  qec: true, search: true, undo: true, redo: true, settings: true, assistant: true,
  folder: true, chevronDown: true, chevronRight: true, close: true, play: true, pause: true,
  stepBack: true, stepForward: true, skipStart: true, skipEnd: true, plus: true, minus: true,
  magnet: true, grip: true, check: true, alert: true, keyboard: true, sun: true,
  moon: true, history: true, wave: true, link: true, command: true, dot: true,
};

export function Icons() {
  return <ul className="gallery-icons">
    {Object.keys(ICONS).map(name => <li key={name}><Icon name={name as IconName} /><span>{name}</span></li>)}
  </ul>;
}
