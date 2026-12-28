// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export type HardwareId = string | number;

export interface HardwareCarrier {
  /** Physical ID used by channel and coupling records. */
  id: HardwareId;
  label?: string;
  logicalIndex?: number;
  site?: HardwareId;
  frequencyHz?: number;
  readoutFrequencyHz?: number;
}

export interface HardwareCoupling {
  carriers: HardwareId[];
  kind?: "interaction" | "control";
  name?: string;
  controller?: HardwareId;
  strengthHz?: number;
}

export interface HardwareSite {
  id: HardwareId;
  /** Coordinates in micrometres, in the order in the source document. */
  coordinates?: number[];
  zone?: string;
  zones?: string[];
}

export interface HardwareChannel {
  name: string;
  kind: string;
  carriers?: HardwareId[];
  controller?: HardwareId;
  targetLine?: string;
}

export interface HardwareController {
  id?: HardwareId;
  name: string;
  kind?: string;
}

export interface HardwareLink {
  name: string;
  source?: HardwareId;
  target?: HardwareId;
  controllers?: HardwareId[];
}

export interface TargetProfile {
  format: string;
  name?: string;
  model?: string;
  clockGHz?: number;
  carriers?: HardwareCarrier[];
  couplings?: HardwareCoupling[];
  sites?: HardwareSite[];
  channels?: HardwareChannel[];
  controllers?: HardwareController[];
  links?: HardwareLink[];
}

type Fields = Record<string, unknown>;
const targetFormat = "cudaq-pulse.target/1";
const controlRoles = ["drive", "readout"] as const;

function isRecord(value: unknown): value is Fields {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function fields(value: unknown): Fields {
  return isRecord(value) ? value : {};
}

function list(value: unknown): unknown[] {
  return Array.isArray(value) ? value as unknown[] : [];
}

function label(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() ? value : undefined;
}

function finite(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function index(value: unknown): number | undefined {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
}

function hardwareId(value: unknown): HardwareId | undefined {
  return index(value) ?? label(value);
}

function carrierIds(value: unknown): number[] {
  const values = list(value).map(index);
  return values.every(id => id !== undefined) ? [...new Set(values as number[])] : [];
}

function derivedFrequencies(value: unknown): Map<number, number> {
  return new Map(list(value).flatMap(raw => {
    const row = fields(raw);
    const id = index(row.qudit);
    const frequency = finite(row.frequency_hz);
    return id === undefined || frequency === undefined ? [] : [[id, frequency]];
  }));
}

function profileCarriers(profile: Fields, isTarget: boolean): HardwareCarrier[] {
  const layout = new Map<number, number>();
  list(profile.layout).forEach((value, logicalIndex) => {
    const id = index(value);
    if (id !== undefined && !layout.has(id)) layout.set(id, logicalIndex);
  });
  const qudits = new Map(list(profile.qudits).flatMap(raw => {
    const qudit = fields(raw);
    const id = index(qudit.index);
    return id === undefined ? [] : [[id, qudit] as const];
  }));
  const driveFrequencies = list(profile.qudit_frequencies_hz);
  const readoutFrequencies = list(profile.readout_frequencies_hz);
  const ids = isTarget ? carrierIds(profile.carrier_ids) : [...qudits.keys()];
  const derived = fields(profile.derived_numeric);
  const derivedDrive = derivedFrequencies(derived.qudit_frequencies_hz);
  const derivedReadout = derivedFrequencies(derived.readout_frequencies_hz);
  return ids.map(id => {
    const logicalIndex = layout.get(id);
    const qudit = qudits.get(id);
    const name = label(qudit?.label);
    const site = !isTarget ? index(qudit?.site) : undefined;
    // The export's frequency arrays are indexed by physical ID, regardless of layout order.
    const frequencyHz = isTarget ? finite(driveFrequencies[id]) ?? derivedDrive.get(id) : finite(qudit?.frequency_hz);
    const readoutFrequencyHz = isTarget ? finite(readoutFrequencies[id]) ?? derivedReadout.get(id) : finite(fields(qudit?.readout).frequency_hz);
    return { id,
      ...(name ? { label: name } : {}),
      ...(logicalIndex !== undefined ? { logicalIndex } : {}),
      ...(site !== undefined ? { site } : {}),
      ...(frequencyHz !== undefined ? { frequencyHz } : {}),
      ...(readoutFrequencyHz !== undefined ? { readoutFrequencyHz } : {}),
    };
  });
}

function profileSites(profile: Fields): HardwareSite[] {
  const zones = new Map<number, string[]>();
  for (const [name, members] of Object.entries(fields(profile.zones))) {
    for (const id of carrierIds(members)) {
      zones.set(id, [...(zones.get(id) ?? []), name]);
    }
  }
  return list(profile.sites).flatMap((position, id) => {
    const coordinates = list(position).map(finite);
    if (![2, 3].includes(coordinates.length) || coordinates.some(value => value === undefined)) return [];
    const declaredZones = zones.get(id);
    return [{ id, coordinates: coordinates as number[],
      ...(declaredZones?.length === 1 ? { zone: declaredZones[0] } : {}),
      ...(declaredZones?.length ? { zones: declaredZones } : {}),
    }];
  });
}

function channel(name: string, kind: string, carriers: number[], controller?: HardwareId): HardwareChannel {
  return { name, kind, ...(carriers.length ? { carriers } : {}), ...(controller !== undefined ? { controller } : {}) };
}

function couplingLine(raw: unknown, fallbackController?: HardwareId) {
  const line = fields(raw);
  const carriers = carrierIds(line.qudits);
  const name = label(line.name) ?? label(fields(line.limits).name);
  const controller = hardwareId(line.controller) ?? fallbackController;
  return { carriers, name, controller };
}

function profileControl(profile: Fields, isTarget: boolean) {
  const control = fields(profile.control_system);
  const controllers: HardwareController[] = [];
  const channels: HardwareChannel[] = [];
  const couplings: HardwareCoupling[] = [];
  const explicitLines = new Set<string>();
  const ownership = new Map<string, HardwareId>();
  const lineKey = (kind: string, id: number) => kind + ":" + id;

  function addCoupling(raw: unknown, fallbackController?: HardwareId) {
    const { carriers, name, controller } = couplingLine(raw, fallbackController);
    if (!carriers.length) return;
    channels.push(channel(name ?? "Coupling " + carriers.join("–"), "coupling", carriers, controller));
    if (isTarget && carriers.length > 1) couplings.push({
      carriers, kind: "control", ...(name ? { name } : {}), ...(controller !== undefined ? { controller } : {}),
    });
  }

  function addMove(raw: unknown, position: number, fallbackController?: HardwareId) {
    const move = fields(raw);
    if (!Object.keys(move).length) return;
    const controller = hardwareId(move.controller) ?? fallbackController;
    channels.push(channel(label(move.name) ?? "Move " + (index(move.index) ?? position), "move", [], controller));
  }

  const lineOwners = isTarget ? list(control.line_owners) : [];
  for (const raw of lineOwners) {
    const row = fields(raw);
    const role = label(row.role);
    const id = index(row.qudit);
    const controller = hardwareId(row.controller);
    if ((role === "drive" || role === "readout") && id !== undefined && controller !== undefined) {
      ownership.set(lineKey(role, id), controller);
    }
  }

  list(control.controllers).forEach((row, position) => {
    if (!isRecord(row)) return;
    const limits = isTarget ? fields(row.limits) : row;
    const id = hardwareId(row.index) ?? position;
    const name = label(row.name) ?? "Controller " + id;
    const kind = label(limits.model) ?? label(limits.backend) ?? label(fields(limits.backend).name);
    controllers.push({ id, name, ...(kind ? { kind } : {}) });
    for (const role of controlRoles) {
      for (const raw of list(limits[role + "_lines"])) {
        const line = fields(raw);
        if (role === "drive" && line.broadcast === true) {
          const members = carrierIds(line.qudits);
          if (members.length < 2) continue;
          for (const member of members) explicitLines.add(lineKey(role, member));
          channels.push(channel(label(line.name) ?? "Broadcast " + members.map(member => "q" + member).join(", "),
            "broadcast_drive", members, id));
          continue;
        }
        const carrier = index(raw) ?? index(line.qudit);
        if (carrier === undefined) continue;
        explicitLines.add(lineKey(role, carrier));
        channels.push(channel(label(line.name) ?? role + " q" + carrier, role, [carrier], id));
      }
    }
    if (!isTarget) {
      list(limits.coupling_lines).forEach(raw => addCoupling(raw, id));
      list(limits.move_lines).forEach((raw, index) => addMove(raw, index, id));
    }
  });

  // A generated grid may cover every carrier; favor declared wiring when
  // the document supplies it.
  const defaultLines = isTarget && !explicitLines.size && !ownership.size ? list(profile.line_grids) : [];
  for (const raw of [...lineOwners, ...defaultLines]) {
    const row = fields(raw);
    const kind = row.role;
    const carrier = index(row.qudit);
    if ((kind !== "drive" && kind !== "readout") || carrier === undefined) continue;
    const key = lineKey(kind, carrier);
    if (explicitLines.has(key)) continue;
    explicitLines.add(key);
    channels.push(channel(kind + " q" + carrier, kind, [carrier], ownership.get(key)));
  }

  if (isTarget) {
    for (const raw of list(profile.line_tones)) {
      const tone = fields(raw);
      const carrier = index(tone.qudit);
      if (carrier === undefined || typeof tone.is_readout !== "boolean") continue;
      const kind = tone.is_readout ? "readout" : "drive";
      const key = lineKey(kind, carrier);
      if (explicitLines.has(key)) continue;
      explicitLines.add(key);
      channels.push(channel(kind + " q" + carrier, kind, [carrier], ownership.get(key)));
    }
    list(profile.coupling_lines).forEach(raw => addCoupling(raw));
    list(profile.move_lines).forEach((raw, index) => addMove(raw, index));
  } else {
    for (const raw of list(profile.qudits)) {
      const qudit = fields(raw);
      const id = index(qudit.index);
      if (id === undefined) continue;
      for (const kind of controlRoles) {
        const key = lineKey(kind, id);
        if (!explicitLines.has(key) && isRecord(qudit[kind])) {
          channels.push(channel(label(fields(qudit[kind]).name) ?? kind + " q" + id, kind, [id]));
        }
      }
    }
    for (const raw of list(profile.couplings)) {
      const row = fields(raw);
      const carriers = carrierIds(row.qudits);
      if (carriers.length < 2) continue;
      const strengthHz = finite(row.strength_hz);
      const name = label(row.name);
      couplings.push({ carriers, kind: "interaction",
        ...(name ? { name } : {}), ...(strengthHz !== undefined ? { strengthHz } : {}),
      });
    }
    for (const raw of list(profile.residual_zz)) {
      const row = fields(raw);
      const carriers = carrierIds(row.qudits);
      const strengthHz = finite(row.rate_hz);
      if (carriers.length === 2) couplings.push({ carriers, kind: "interaction", name: "Residual ZZ",
        ...(strengthHz !== undefined ? { strengthHz } : {}) });
    }
  }

  const linkRows = isTarget
    ? list(control.links).map(raw => fields(raw))
    : Object.entries(fields(control.links)).map(([name, raw]) => ({ ...fields(raw), name }));
  const links = linkRows.flatMap(raw => {
    const row = fields(raw);
    const id = index(row.id);
    const name = label(row.name) ?? (id === undefined ? undefined : "Link " + id);
    if (!name) return [];
    const controllers = list(row.controllers).map(hardwareId).filter(id => id !== undefined);
    return [{ name, ...(controllers.length ? { controllers } : {}) }];
  });

  return { controllers, channels, couplings, links };
}

export function parseTargetProfile(document: unknown): TargetProfile | null {
  const profile = fields(document);
  const format = profile.format;
  const isTarget = format === targetFormat;
  if (!isTarget && format !== "cudaq-pulse.system/1" && format !== "cudaq-pulse.system/2" && format !== "cudaq-pulse.system/3") return null;
  if (isTarget ? !Array.isArray(profile.carrier_ids) : !Array.isArray(profile.qudits) && !label(profile.name)) return null;

  const name = label(profile.name);
  const model = label(fields(profile.model).kind) ?? label(profile.model) ?? label(profile.simulation_model);
  const clockGHz = finite(profile.clock_ghz);
  const carriers = profileCarriers(profile, isTarget);
  const sites = profileSites(profile);
  const { controllers, channels, couplings, links } = profileControl(profile, isTarget);
  return {
    format,
    ...(name ? { name } : {}),
    ...(model ? { model } : {}),
    ...(clockGHz !== undefined && clockGHz > 0 ? { clockGHz } : {}),
    ...(carriers.length ? { carriers } : {}),
    ...(couplings.length ? { couplings } : {}),
    ...(sites.length ? { sites } : {}),
    ...(channels.length ? { channels } : {}),
    ...(controllers.length ? { controllers } : {}),
    ...(links.length ? { links } : {}),
  };
}

export function parseVisualChannels(program: unknown): HardwareChannel[] {
  return list(fields(program).channels).flatMap(raw => {
    const row = fields(raw);
    const name = label(row.id);
    const kind = label(row.kind);
    if (!name || !kind) return [];
    const carrier = index(row.carrier);
    const carriers = kind === "coupling" || kind === "broadcast_drive"
      ? carrierIds(row.carriers) : carrier === undefined ? [] : [carrier];
    const targetLine = label(row.line);
    return [{ ...channel(name, kind, carriers), ...(targetLine ? { targetLine } : {}) }];
  });
}
