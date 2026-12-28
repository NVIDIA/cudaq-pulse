import superconducting from "./control-stacks/superconducting.json";
import ionTrap from "./control-stacks/ion-trap.json";
import neutralAtom from "./control-stacks/neutral-atom.json";
import photonic from "./control-stacks/photonic.json";
import spinQubit from "./control-stacks/spin-qubit.json";
import catQubit from "./control-stacks/cat-qubit.json";
import nvCenter from "./control-stacks/nv-center.json";
import diamond from "./control-stacks/diamond.json";
import topological from "./control-stacks/topological.json";
import electronHelium from "./control-stacks/electron-helium.json";
import type { ArchitectureType } from "../stores/experimentStore";

export type DeviceStatus = "online" | "offline" | "warning";
export type DeviceType =
  | "host"
  | "fpga"
  | "dac"
  | "adc"
  | "mixer"
  | "amplifier"
  | "attenuator"
  | "fridge"
  | "qpu"
  | "laser"
  | "aom"
  | "rf"
  | "vacuum"
  | "camera"
  | "optics"
  | "tweezer"
  | "detector"
  | "source"
  | "waveguide";

export interface DeviceMetrics {
  calls: number;
  avgLatencyUs: number;
  packetSizeBytes: number;
  lastCall: string;
}

export interface Device {
  id: string;
  name: string;
  type: DeviceType;
  description: string;
  status: DeviceStatus;
  row: number;
  col: number;
  metrics: DeviceMetrics;
}

export interface Connection {
  from: string;
  to: string;
  direction: "down" | "up" | "bidirectional";
  protocol: string;
  active: boolean;
}

export interface ControlStackConfig {
  title: string;
  devices: Device[];
  connections: Connection[];
}

const CONTROL_STACKS: Record<ArchitectureType, ControlStackConfig> = {
  superconducting: superconducting as unknown as ControlStackConfig,
  "ion-trap": ionTrap as unknown as ControlStackConfig,
  "neutral-atom": neutralAtom as unknown as ControlStackConfig,
  photonic: photonic as unknown as ControlStackConfig,
  "spin-qubit": spinQubit as unknown as ControlStackConfig,
  "cat-qubit": catQubit as unknown as ControlStackConfig,
  "nv-center": nvCenter as unknown as ControlStackConfig,
  diamond: diamond as unknown as ControlStackConfig,
  topological: topological as unknown as ControlStackConfig,
  "electron-helium": electronHelium as unknown as ControlStackConfig,
};

export const getControlStack = (
  architecture: ArchitectureType
): ControlStackConfig => CONTROL_STACKS[architecture] ?? CONTROL_STACKS.superconducting;
