// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Field, controlButton, controlInput } from "../components/topology/ControlCompositionFields";

const kinds = {
  exchange_couplings: "Exchange coupling",
  static_zz: "Static ZZ",
  two_photon_couplings: "Two-photon exchange",
  flux_tunings: "Sampled flux response",
} as const;
type TermKind = keyof typeof kinds;
type Fields = Record<string, unknown>;

const rows = (value: unknown): Fields[] => Array.isArray(value)
  ? value.map(row => row && typeof row === "object" && !Array.isArray(row) ? row : {})
  : [];

function Numeric({ label, value, set, integer = false }: {
  label: string; value: unknown; set: (value: number | null) => void; integer?: boolean;
}) {
  return <Field label={label}>
    <input className={controlInput} type="number" required min={integer ? 0 : undefined}
      step={integer ? 1 : "any"} value={typeof value === "number" ? value : ""}
      onChange={event => set(Number.isFinite(event.target.valueAsNumber) ? event.target.valueAsNumber : null)} />
  </Field>;
}

function initialTerm(kind: TermKind, first: number, second: number): Fields {
  switch (kind) {
    case "exchange_couplings": return { carriers: [first, second], strength_hz: 0 };
    case "static_zz": return { carriers: [first, second], rate_hz: 0 };
    case "two_photon_couplings": return { storage: first, buffer: second, strength_hz: 0, pump_hz_per_amplitude: 0 };
    case "flux_tunings": return { carrier: first, points: [
      { amplitude: 0, frequency_hz: 0, anharmonicity_hz: 0 },
      { amplitude: 1, frequency_hz: 0, anharmonicity_hz: 0 },
    ] };
  }
}

function TermFields({ kind, term, update }: { kind: TermKind; term: Fields; update: (term: Fields) => void }) {
  const field = (label: string, key: string, integer = false, fallback?: number) => <Numeric label={label}
    value={term[key] === undefined ? fallback : term[key]} integer={integer} set={value => update({ ...term, [key]: value })} />;
  const pair = (key: "carriers" | "levels", defaults: number[], labels: string[]) => {
    const values = Array.isArray(term[key]) ? term[key] : defaults;
    return labels.map((label, index) => <Numeric key={label} label={label} value={values[index]} integer
      set={value => update({ ...term, [key]: labels.map((_, other) => other === index ? value : values[other]) })} />);
  };
  if (kind === "two_photon_couplings") return <>
    {field("Storage carrier", "storage", true)}{field("Buffer carrier", "buffer", true)}
    {field("Exchange strength (Hz)", "strength_hz")}{field("Pump strength (Hz per amplitude)", "pump_hz_per_amplitude", false, 0)}
  </>;
  if (kind === "flux_tunings") {
    const points = rows(term.points);
    return <>
      {field("Flux carrier", "carrier", true)}
      <div className="col-span-full grid gap-2">
        {points.map((point, index) => <div className="grid items-end gap-2 sm:grid-cols-[repeat(3,minmax(0,1fr))_auto]" key={index}>
          {(["amplitude", "frequency_hz", "anharmonicity_hz"] as const).map((key, column) => <Numeric key={key}
            label={["Amplitude", "Frequency (Hz)", "Anharmonicity (Hz)"][column]} value={point[key]}
            set={value => update({ ...term, points: points.map((row, other) => index === other ? { ...row, [key]: value } : row) })} />)}
          <button className={controlButton} type="button" disabled={points.length <= 2}
            aria-label={`Remove flux sample ${index + 1}`}
            onClick={() => update({ ...term, points: points.filter((_, other) => index !== other) })}>Remove</button>
        </div>)}
        <button className={`${controlButton} justify-self-start`} type="button"
          onClick={() => update({ ...term, points: [...points,
            { amplitude: Number(points[points.length - 1]?.amplitude ?? -1) + 1, frequency_hz: 0, anharmonicity_hz: 0 }] })}>Add flux sample</button>
      </div>
    </>;
  }
  return <>
    {pair("carriers", [0, 1], ["First carrier", "Second carrier"])}
    {kind === "exchange_couplings" ? field("Exchange strength (Hz)", "strength_hz") : <>
      {field("ZZ rate (Hz)", "rate_hz")}
      <label className="flex min-w-0 items-center gap-2 text-xs">
        <input type="checkbox" checked={Array.isArray(term.levels) && term.levels.length === 2} onChange={event =>
          update({ ...term, levels: event.target.checked ? [1, 1] : undefined })} />
        Select a specific level pair
      </label>
      {Array.isArray(term.levels) && term.levels.length === 2 && pair("levels", [1, 1], ["First level", "Second level"])}
    </>}
  </>;
}

export default function SimulationTerms({ options, change, disabled }: {
  options: Fields; change: (key: TermKind, terms: Fields[] | undefined) => void; disabled?: boolean;
}) {
  const modes = Array.isArray(options.modes) ? options.modes : [];
  const count = Object.keys(kinds).reduce((total, kind) => total + rows(options[kind]).length, 0);
  return <details className="rounded-md border border-[var(--border)]">
    <summary className="cursor-pointer px-3 py-2 text-xs font-semibold">
      Simulator interactions{count ? ` (${count})` : ""}
    </summary>
    <fieldset disabled={disabled} className="min-w-0 space-y-2 border-t border-[var(--border)] p-3">
      <div className="flex flex-wrap gap-2">
        {(Object.entries(kinds) as [TermKind, string][]).map(([kind, label]) => <button key={kind}
          type="button" className={controlButton} onClick={() => change(kind, [...rows(options[kind]),
            initialTerm(kind, modes[0] ?? 0, modes[1] ?? (modes[0] ?? 0) + 1)])}>Add {label.toLowerCase()}</button>)}
      </div>
      {(Object.entries(kinds) as [TermKind, string][]).flatMap(([kind, label]) => {
        const terms = rows(options[kind]);
        return terms.map((term, index) => <fieldset key={`${kind}-${index}`} className="min-w-0 rounded-md border border-[var(--border)] p-2">
          <legend className="px-1 text-xs font-semibold">{label} {index + 1}</legend>
          <div className="grid gap-2 sm:grid-cols-2">
            <TermFields kind={kind} term={term} update={updated => change(kind, terms.map((entry, other) => index === other ? updated : entry))} />
            <button type="button" className={`${controlButton} col-span-full justify-self-start`}
              aria-label={`Remove ${label.toLowerCase()} ${index + 1}`}
              onClick={() => change(kind, terms.length > 1 ? terms.filter((_, other) => index !== other) : undefined)}>Remove term</button>
          </div>
        </fieldset>);
      })}
    </fieldset>
  </details>;
}
