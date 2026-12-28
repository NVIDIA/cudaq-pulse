import type { ArchitectureType } from "../stores/experimentStore";

export type ArchitectureGroup = "core" | "advanced";

export interface ArchitectureInfo {
  id: ArchitectureType;
  label: string;
  shortLabel: string;
  group: ArchitectureGroup;
  readoutTitle: string;
  readoutLabel: string;
  hardwareLabel: string;
  hardwareDesc: string;
  hasSideBySideReadout: boolean;
  channelLabels?: string[];
}

export const ARCHITECTURES: ArchitectureInfo[] = [
  {
    id: "superconducting",
    label: "Superconducting (Transmon)",
    shortLabel: "Superconducting",
    group: "core",
    readoutTitle: "Dispersive Readout",
    readoutLabel: "I/Q scatter capture",
    hardwareLabel: "Transmon QPU",
    hardwareDesc: "Chip layout and drive lines",
    hasSideBySideReadout: true,
  },
  {
    id: "ion-trap",
    label: "Trapped Ion (QCCD)",
    shortLabel: "Ion Trap / QCCD",
    group: "core",
    readoutTitle: "Ion Imaging",
    readoutLabel: "Ion fluorescence capture",
    hardwareLabel: "QCCD Trap",
    hardwareDesc: "Ion trap zones and shuttling",
    hasSideBySideReadout: true,
  },
  {
    id: "neutral-atom",
    label: "Neutral Atom (Tweezer)",
    shortLabel: "Neutral Atom",
    group: "core",
    readoutTitle: "Atom Imaging",
    readoutLabel: "Fluorescence imaging",
    hardwareLabel: "Tweezer Array",
    hardwareDesc: "Optical tweezer sites and Rydberg interactions",
    hasSideBySideReadout: false,
  },
  {
    id: "photonic",
    label: "Photonic",
    shortLabel: "Photonic",
    group: "advanced",
    readoutTitle: "Photon Counting",
    readoutLabel: "Photon detection",
    hardwareLabel: "Photonic Chip",
    hardwareDesc: "Waveguide circuit and photon routing",
    hasSideBySideReadout: false,
  },
  {
    id: "spin-qubit",
    label: "Spin Qubit (Si/SiGe)",
    shortLabel: "Spin Qubit",
    group: "advanced",
    readoutTitle: "Dispersive Gate Sensing",
    readoutLabel: "RF reflectometry signal",
    hardwareLabel: "Si/SiGe QPU",
    hardwareDesc: "Quantum dot array and gate electrodes",
    hasSideBySideReadout: true,
    channelLabels: ["P1", "P2", "B1", "Sensor"],
  },
  {
    id: "cat-qubit",
    label: "Cat Qubit",
    shortLabel: "Cat Qubit",
    group: "advanced",
    readoutTitle: "Cavity Readout",
    readoutLabel: "Cavity state discrimination",
    hardwareLabel: "Cat Qubit Processor",
    hardwareDesc: "3D cavity array with transmon ancillas",
    hasSideBySideReadout: true,
    channelLabels: ["C1", "C2", "A1", "A2"],
  },
  {
    id: "nv-center",
    label: "NV Center (Single Defect)",
    shortLabel: "NV Center",
    group: "advanced",
    readoutTitle: "PL Readout",
    readoutLabel: "Photoluminescence readout",
    hardwareLabel: "NV Center (Single Defect)",
    hardwareDesc: "Single NV in diamond with confocal readout and nuclear registers",
    hasSideBySideReadout: true,
    channelLabels: ["MW", "Laser532", "Laser637", "RF"],
  },
  {
    id: "diamond",
    label: "Diamond Processor (Multi-NV)",
    shortLabel: "Diamond Processor",
    group: "advanced",
    readoutTitle: "Diamond Readout",
    readoutLabel: "Multi-NV fluorescence",
    hardwareLabel: "Diamond Processor (Multi-NV)",
    hardwareDesc: "Engineered multi-NV array with MW multiplexing",
    hasSideBySideReadout: true,
    channelLabels: ["MW_NV1", "MW_NV2", "Laser", "Readout"],
  },
  {
    id: "topological",
    label: "Topological (Majorana)",
    shortLabel: "Topological",
    group: "advanced",
    readoutTitle: "Parity Readout",
    readoutLabel: "Majorana parity measurement",
    hardwareLabel: "Topological QPU",
    hardwareDesc: "Majorana nanowire T-junction array",
    hasSideBySideReadout: true,
    channelLabels: ["G1", "G2", "G3", "Probe"],
  },
  {
    id: "electron-helium",
    label: "Electron-on-Helium",
    shortLabel: "Electrons on Helium",
    group: "advanced",
    readoutTitle: "Electron Readout",
    readoutLabel: "Image-charge detection",
    hardwareLabel: "Electron-on-Helium",
    hardwareDesc: "Electrons on superfluid helium surface",
    hasSideBySideReadout: true,
    channelLabels: ["Trap1", "Trap2", "MW", "Cavity"],
  },
];

export const ARCHITECTURE_MAP: Record<ArchitectureType, ArchitectureInfo> =
  Object.fromEntries(ARCHITECTURES.map((a) => [a.id, a])) as Record<
    ArchitectureType,
    ArchitectureInfo
  >;

export function getArchitectureInfo(arch: ArchitectureType): ArchitectureInfo {
  return ARCHITECTURE_MAP[arch] ?? ARCHITECTURE_MAP.superconducting;
}

export const CORE_ARCHITECTURES: ArchitectureInfo[] = ARCHITECTURES.filter(
  (a) => a.group === "core",
);

export const ADVANCED_ARCHITECTURES: ArchitectureInfo[] = ARCHITECTURES.filter(
  (a) => a.group === "advanced",
);
