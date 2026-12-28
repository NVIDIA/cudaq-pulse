import type { ArchitectureType } from "../stores/experimentStore";

export const ENERGY_LABELS: Record<
  ArchitectureType,
  { control: string; rf: string; environment: string }
> = {
  superconducting: {
    control: "Control Stack",
    rf: "RF Chain",
    environment: "Cryostat",
  },
  "ion-trap": {
    control: "Timing/FPGA",
    rf: "Laser Systems",
    environment: "Vacuum + Pumps",
  },
  "neutral-atom": {
    control: "Timing/FPGA",
    rf: "Laser Systems",
    environment: "UHV Chamber",
  },
  photonic: {
    control: "Timing/Control",
    rf: "Optical Bench",
    environment: "Detector Cryo",
  },
  "spin-qubit": {
    control: "FPGA + DAC",
    rf: "RF Reflectometry",
    environment: "Dilution Fridge",
  },
  "cat-qubit": {
    control: "FPGA + AWG",
    rf: "Pump + Readout RF",
    environment: "Cryostat",
  },
  "nv-center": {
    control: "AWG + MW Source",
    rf: "Laser + AOM",
    environment: "Cryostat (optional)",
  },
  diamond: {
    control: "FPGA + Multi-AWG",
    rf: "MW Amp + Laser",
    environment: "Room Temp Module",
  },
  topological: {
    control: "FPGA + DAC Array",
    rf: "RF Parity Readout",
    environment: "Dilution Fridge (20 mK)",
  },
  "electron-helium": {
    control: "FPGA + DAC Array",
    rf: "MW + Cavity Probe",
    environment: "He Bath Cryostat (1.5 K)",
  },
};
