import type { ArchitectureType } from "../stores/experimentStore";

export interface DeviceStats {
  id: string;
  name: string;
  calls: number;
  avgLatencyUs: number;
  totalBytes: number;
  errorRate: number;
  lastActivity: string;
}

export interface CommunicationLink {
  from: string;
  to: string;
  calls: number;
  avgLatencyUs: number;
  bytesTransferred: number;
  protocol: string;
}

export const DEVICE_STATS_BY_ARCH: Record<ArchitectureType, DeviceStats[]> = {
  superconducting: [
    { id: "host", name: "Control Host", calls: 15420, avgLatencyUs: 120, totalBytes: 31_580_160, errorRate: 0.0001, lastActivity: "2ms ago" },
    { id: "fpga-ctrl", name: "Control FPGA", calls: 892450, avgLatencyUs: 0.8, totalBytes: 228_467_200, errorRate: 0.0, lastActivity: "50μs ago" },
    { id: "fpga-readout", name: "Readout FPGA", calls: 445200, avgLatencyUs: 1.2, totalBytes: 1_823_539_200, errorRate: 0.0, lastActivity: "100μs ago" },
    { id: "dac-xy", name: "XY DAC", calls: 892450, avgLatencyUs: 0.1, totalBytes: 114_233_600, errorRate: 0.0, lastActivity: "50μs ago" },
    { id: "adc", name: "ADC", calls: 445200, avgLatencyUs: 0.15, totalBytes: 3_647_078_400, errorRate: 0.0001, lastActivity: "100μs ago" },
    { id: "fridge", name: "Dilution Fridge", calls: 24, avgLatencyUs: 5000, totalBytes: 1536, errorRate: 0.0, lastActivity: "1s ago" },
  ],
  "ion-trap": [
    { id: "host", name: "Control Host", calls: 18240, avgLatencyUs: 95, totalBytes: 28_900_000, errorRate: 0.0001, lastActivity: "3ms ago" },
    { id: "timing", name: "Timing FPGA", calls: 620000, avgLatencyUs: 0.7, totalBytes: 160_000_000, errorRate: 0.0, lastActivity: "80μs ago" },
    { id: "rf", name: "RF AWG/DDS", calls: 420000, avgLatencyUs: 1.5, totalBytes: 120_000_000, errorRate: 0.0001, lastActivity: "120μs ago" },
    { id: "laser", name: "Laser Rack", calls: 180000, avgLatencyUs: 2.1, totalBytes: 90_000_000, errorRate: 0.0002, lastActivity: "200μs ago" },
    { id: "aom", name: "AOM/EOM Bank", calls: 180000, avgLatencyUs: 0.5, totalBytes: 30_000_000, errorRate: 0.0, lastActivity: "200μs ago" },
    { id: "camera", name: "Imaging Camera", calls: 250000, avgLatencyUs: 4.2, totalBytes: 480_000_000, errorRate: 0.0001, lastActivity: "150μs ago" },
    { id: "vacuum", name: "UHV Chamber", calls: 12, avgLatencyUs: 4000, totalBytes: 1024, errorRate: 0.0, lastActivity: "2s ago" },
  ],
  "neutral-atom": [
    { id: "host", name: "Control Host", calls: 14000, avgLatencyUs: 110, totalBytes: 24_500_000, errorRate: 0.0001, lastActivity: "4ms ago" },
    { id: "timing", name: "Timing FPGA", calls: 510000, avgLatencyUs: 0.9, totalBytes: 140_000_000, errorRate: 0.0, lastActivity: "120μs ago" },
    { id: "laser", name: "Laser Rack", calls: 220000, avgLatencyUs: 1.8, totalBytes: 120_000_000, errorRate: 0.0002, lastActivity: "200μs ago" },
    { id: "aom", name: "AOM/EOM Bank", calls: 220000, avgLatencyUs: 0.6, totalBytes: 40_000_000, errorRate: 0.0, lastActivity: "200μs ago" },
    { id: "camera", name: "Imaging Camera", calls: 180000, avgLatencyUs: 4.8, totalBytes: 360_000_000, errorRate: 0.0002, lastActivity: "180μs ago" },
    { id: "vacuum", name: "UHV Chamber", calls: 8, avgLatencyUs: 4200, totalBytes: 860, errorRate: 0.0, lastActivity: "3s ago" },
  ],
  photonic: [
    { id: "host", name: "Control Host", calls: 8200, avgLatencyUs: 140, totalBytes: 18_500_000, errorRate: 0.0002, lastActivity: "5ms ago" },
    { id: "laser", name: "Pump Laser", calls: 120000, avgLatencyUs: 1.2, totalBytes: 35_000_000, errorRate: 0.0001, lastActivity: "400μs ago" },
    { id: "source", name: "Photon Source", calls: 0, avgLatencyUs: 0.0, totalBytes: 0, errorRate: 0.0, lastActivity: "N/A" },
    { id: "chip", name: "Photonic Chip", calls: 0, avgLatencyUs: 0.0, totalBytes: 0, errorRate: 0.0, lastActivity: "N/A" },
    { id: "detector", name: "SNSPD Array", calls: 260000, avgLatencyUs: 3.5, totalBytes: 210_000_000, errorRate: 0.0001, lastActivity: "220μs ago" },
  ],
  "spin-qubit": [
    { id: "host", name: "Control Host", calls: 12840, avgLatencyUs: 95, totalBytes: 26312704, errorRate: 0.0004, lastActivity: "3ms ago" },
    { id: "fpga", name: "FPGA Sequencer", calls: 620800, avgLatencyUs: 0.6, totalBytes: 317849600, errorRate: 0.00001, lastActivity: "20μs ago" },
    { id: "dac-array", name: "DC DAC Array", calls: 620800, avgLatencyUs: 0.05, totalBytes: 119193600, errorRate: 0.00002, lastActivity: "20μs ago" },
    { id: "rf-reflectometry", name: "RF Reflectometry", calls: 310400, avgLatencyUs: 0.3, totalBytes: 1271808000, errorRate: 0.00005, lastActivity: "40μs ago" },
    { id: "cryo-mux", name: "Cryo-CMOS Mux", calls: 310400, avgLatencyUs: 0.02, totalBytes: 19865600, errorRate: 0.0001, lastActivity: "40μs ago" },
    { id: "fridge", name: "Dilution Fridge", calls: 18, avgLatencyUs: 6000, totalBytes: 1152, errorRate: 0, lastActivity: "2s ago" },
  ],
  "cat-qubit": [
    { id: "host", name: "Control Host", calls: 14200, avgLatencyUs: 110, totalBytes: 29081600, errorRate: 0.0003, lastActivity: "2ms ago" },
    { id: "fpga", name: "Control FPGA", calls: 780600, avgLatencyUs: 0.7, totalBytes: 399667200, errorRate: 0.00001, lastActivity: "30μs ago" },
    { id: "pump-awg", name: "Pump AWG", calls: 780600, avgLatencyUs: 0.1, totalBytes: 199833600, errorRate: 0.00002, lastActivity: "30μs ago" },
    { id: "readout-dac", name: "Readout DAC", calls: 390300, avgLatencyUs: 0.12, totalBytes: 99916800, errorRate: 0.00003, lastActivity: "60μs ago" },
    { id: "adc", name: "ADC", calls: 390300, avgLatencyUs: 0.15, totalBytes: 3199257600, errorRate: 0.00004, lastActivity: "60μs ago" },
    { id: "fridge", name: "Dilution Fridge", calls: 22, avgLatencyUs: 5500, totalBytes: 1408, errorRate: 0, lastActivity: "1.5s ago" },
  ],
  "nv-center": [
    { id: "host", name: "Control Host", calls: 9820, avgLatencyUs: 110, totalBytes: 20_108_288, errorRate: 0.0003, lastActivity: "5ms ago" },
    { id: "awg", name: "AWG", calls: 490200, avgLatencyUs: 0.8, totalBytes: 502_444_800, errorRate: 0.00001, lastActivity: "15μs ago" },
    { id: "mw-source", name: "MW Source", calls: 245100, avgLatencyUs: 0.5, totalBytes: 62_745_600, errorRate: 0.00002, lastActivity: "30μs ago" },
    { id: "aom", name: "AOM Switch", calls: 490200, avgLatencyUs: 0.1, totalBytes: 31_372_800, errorRate: 0.00001, lastActivity: "15μs ago" },
    { id: "spad", name: "SPAD / APD", calls: 245100, avgLatencyUs: 0.02, totalBytes: 7_843_200, errorRate: 0.00005, lastActivity: "40μs ago" },
    { id: "cryo", name: "Cryostat", calls: 12, avgLatencyUs: 5000, totalBytes: 768, errorRate: 0, lastActivity: "5s ago" },
  ],
  diamond: [
    { id: "host", name: "Control Host", calls: 14200, avgLatencyUs: 85, totalBytes: 29_081_600, errorRate: 0.0002, lastActivity: "3ms ago" },
    { id: "fpga", name: "FPGA Controller", calls: 710400, avgLatencyUs: 0.5, totalBytes: 363_724_800, errorRate: 0.00001, lastActivity: "12μs ago" },
    { id: "multi-awg", name: "Multi-Ch AWG", calls: 710400, avgLatencyUs: 0.4, totalBytes: 545_587_200, errorRate: 0.00002, lastActivity: "12μs ago" },
    { id: "mw-amp", name: "MW Amplifier", calls: 710400, avgLatencyUs: 0.1, totalBytes: 90_931_200, errorRate: 0.00001, lastActivity: "12μs ago" },
    { id: "detector-array", name: "Detector Array", calls: 355200, avgLatencyUs: 0.02, totalBytes: 90_931_200, errorRate: 0.00003, lastActivity: "24μs ago" },
    { id: "laser", name: "Green Laser", calls: 355200, avgLatencyUs: 0.2, totalBytes: 22_732_800, errorRate: 0.00001, lastActivity: "24μs ago" },
  ],
  topological: [
    { id: "host", name: "Control Host", calls: 11600, avgLatencyUs: 100, totalBytes: 23_756_800, errorRate: 0.0003, lastActivity: "4ms ago" },
    { id: "fpga", name: "FPGA Sequencer", calls: 580800, avgLatencyUs: 0.6, totalBytes: 297_369_600, errorRate: 0.00001, lastActivity: "18μs ago" },
    { id: "dc-dac", name: "DC DAC Array", calls: 580800, avgLatencyUs: 0.05, totalBytes: 148_684_800, errorRate: 0.00002, lastActivity: "18μs ago" },
    { id: "rf-parity", name: "RF Parity Readout", calls: 290400, avgLatencyUs: 0.4, totalBytes: 1_189_478_400, errorRate: 0.00004, lastActivity: "36μs ago" },
    { id: "filters", name: "Cryogenic Filters", calls: 0, avgLatencyUs: 0, totalBytes: 0, errorRate: 0, lastActivity: "N/A (passive)" },
    { id: "fridge", name: "Dilution Fridge", calls: 20, avgLatencyUs: 6000, totalBytes: 1280, errorRate: 0, lastActivity: "2s ago" },
  ],
  "electron-helium": [
    { id: "host", name: "Control Host", calls: 10400, avgLatencyUs: 105, totalBytes: 21_299_200, errorRate: 0.0003, lastActivity: "4ms ago" },
    { id: "fpga", name: "FPGA Controller", calls: 520600, avgLatencyUs: 0.7, totalBytes: 266_547_200, errorRate: 0.00001, lastActivity: "20μs ago" },
    { id: "dac-array", name: "DAC Array", calls: 520600, avgLatencyUs: 0.05, totalBytes: 99_955_200, errorRate: 0.00002, lastActivity: "20μs ago" },
    { id: "mw-rydberg", name: "MW Source (Rydberg)", calls: 260300, avgLatencyUs: 0.5, totalBytes: 66_636_800, errorRate: 0.00003, lastActivity: "40μs ago" },
    { id: "cavity", name: "MW Cavity", calls: 260300, avgLatencyUs: 0.3, totalBytes: 1_066_188_800, errorRate: 0.00004, lastActivity: "40μs ago" },
    { id: "cryo", name: "Cryostat (1.5 K)", calls: 15, avgLatencyUs: 5500, totalBytes: 960, errorRate: 0, lastActivity: "3s ago" },
  ],
};

export const COMM_LINKS_BY_ARCH: Record<ArchitectureType, CommunicationLink[]> = {
  superconducting: [
    { from: "Control Host", to: "Control FPGA", calls: 15420, avgLatencyUs: 120, bytesTransferred: 31_580_160, protocol: "PCIe 4.0" },
    { from: "Control Host", to: "Readout FPGA", calls: 8540, avgLatencyUs: 115, bytesTransferred: 17_489_920, protocol: "PCIe 4.0" },
    { from: "Control FPGA", to: "XY DAC", calls: 892450, avgLatencyUs: 0.8, bytesTransferred: 228_467_200, protocol: "JESD204B" },
    { from: "Readout FPGA", to: "ADC", calls: 445200, avgLatencyUs: 1.2, bytesTransferred: 1_823_539_200, protocol: "JESD204B" },
    { from: "Control Host", to: "Dilution Fridge", calls: 24, avgLatencyUs: 5000, bytesTransferred: 1536, protocol: "TCP/IP" },
  ],
  "ion-trap": [
    { from: "Control Host", to: "Timing FPGA", calls: 18240, avgLatencyUs: 95, bytesTransferred: 28_900_000, protocol: "PCIe" },
    { from: "Timing FPGA", to: "RF AWG/DDS", calls: 420000, avgLatencyUs: 1.5, bytesTransferred: 120_000_000, protocol: "TTL" },
    { from: "Timing FPGA", to: "Laser Rack", calls: 180000, avgLatencyUs: 2.1, bytesTransferred: 90_000_000, protocol: "TTL" },
    { from: "Laser Rack", to: "AOM/EOM", calls: 180000, avgLatencyUs: 0.5, bytesTransferred: 30_000_000, protocol: "Analog" },
    { from: "Imaging Camera", to: "Control Host", calls: 250000, avgLatencyUs: 4.2, bytesTransferred: 480_000_000, protocol: "10GbE" },
  ],
  "neutral-atom": [
    { from: "Control Host", to: "Timing FPGA", calls: 14000, avgLatencyUs: 110, bytesTransferred: 24_500_000, protocol: "PCIe" },
    { from: "Timing FPGA", to: "Laser Rack", calls: 220000, avgLatencyUs: 1.8, bytesTransferred: 120_000_000, protocol: "TTL" },
    { from: "Laser Rack", to: "AOM/EOM", calls: 220000, avgLatencyUs: 0.6, bytesTransferred: 40_000_000, protocol: "Analog" },
    { from: "Imaging Camera", to: "Control Host", calls: 180000, avgLatencyUs: 4.8, bytesTransferred: 360_000_000, protocol: "10GbE" },
  ],
  photonic: [
    { from: "Control Host", to: "Pump Laser", calls: 8200, avgLatencyUs: 140, bytesTransferred: 18_500_000, protocol: "DAC" },
    { from: "Pump Laser", to: "Photon Source", calls: 120000, avgLatencyUs: 1.2, bytesTransferred: 35_000_000, protocol: "Optical" },
    { from: "Photon Source", to: "Photonic Chip", calls: 0, avgLatencyUs: 0.0, bytesTransferred: 0, protocol: "Fiber" },
    { from: "SNSPD Array", to: "Control Host", calls: 260000, avgLatencyUs: 3.5, bytesTransferred: 210_000_000, protocol: "10GbE" },
  ],
  "spin-qubit": [
    { from: "Control Host", to: "FPGA Sequencer", calls: 12840, avgLatencyUs: 95, bytesTransferred: 26312704, protocol: "PCIe 4.0" },
    { from: "FPGA Sequencer", to: "DC DAC Array", calls: 620800, avgLatencyUs: 0.6, bytesTransferred: 317849600, protocol: "JESD204B" },
    { from: "FPGA Sequencer", to: "RF Reflectometry", calls: 310400, avgLatencyUs: 0.3, bytesTransferred: 1271808000, protocol: "SPI + Digitizer" },
    { from: "Cryo-CMOS Mux", to: "Si/SiGe QPU", calls: 310400, avgLatencyUs: 0.02, bytesTransferred: 19865600, protocol: "Bond Wires" },
  ],
  "cat-qubit": [
    { from: "Control Host", to: "Control FPGA", calls: 14200, avgLatencyUs: 110, bytesTransferred: 29081600, protocol: "PCIe 4.0" },
    { from: "Control FPGA", to: "Pump AWG", calls: 780600, avgLatencyUs: 0.1, bytesTransferred: 199833600, protocol: "JESD204B" },
    { from: "Control FPGA", to: "Readout DAC", calls: 390300, avgLatencyUs: 0.12, bytesTransferred: 99916800, protocol: "JESD204B" },
    { from: "Readout Chain", to: "Control FPGA", calls: 390300, avgLatencyUs: 0.15, bytesTransferred: 3199257600, protocol: "JESD204B" },
  ],
  "nv-center": [
    { from: "Control Host", to: "AWG", calls: 9820, avgLatencyUs: 110, bytesTransferred: 20_108_288, protocol: "USB 3.0" },
    { from: "AWG", to: "AOM Switch", calls: 490200, avgLatencyUs: 0.1, bytesTransferred: 31_372_800, protocol: "TTL / Analog" },
    { from: "Confocal", to: "SPAD / APD", calls: 245100, avgLatencyUs: 0.02, bytesTransferred: 7_843_200, protocol: "PL Photons" },
    { from: "SPAD / APD", to: "Control Host", calls: 245100, avgLatencyUs: 60, bytesTransferred: 7_843_200, protocol: "TTL Counts" },
  ],
  diamond: [
    { from: "Control Host", to: "FPGA Controller", calls: 14200, avgLatencyUs: 85, bytesTransferred: 29_081_600, protocol: "PCIe 3.0" },
    { from: "FPGA Controller", to: "Multi-Ch AWG", calls: 710400, avgLatencyUs: 0.4, bytesTransferred: 545_587_200, protocol: "JESD204B" },
    { from: "Multi-Ch AWG", to: "MW Amplifier", calls: 710400, avgLatencyUs: 0.1, bytesTransferred: 90_931_200, protocol: "Analog (IQ)" },
    { from: "Detector Array", to: "FPGA Controller", calls: 355200, avgLatencyUs: 0.02, bytesTransferred: 90_931_200, protocol: "LVDS Counts" },
  ],
  topological: [
    { from: "Control Host", to: "FPGA Sequencer", calls: 11600, avgLatencyUs: 100, bytesTransferred: 23_756_800, protocol: "PCIe 4.0" },
    { from: "FPGA Sequencer", to: "DC DAC Array", calls: 580800, avgLatencyUs: 0.05, bytesTransferred: 148_684_800, protocol: "SPI Bus" },
    { from: "FPGA Sequencer", to: "RF Parity Readout", calls: 290400, avgLatencyUs: 0.4, bytesTransferred: 1_189_478_400, protocol: "Digitizer + LO" },
    { from: "Dilution Fridge", to: "Nanowire Device", calls: 20, avgLatencyUs: 6000, bytesTransferred: 1280, protocol: "Bond Wires" },
  ],
  "electron-helium": [
    { from: "Control Host", to: "FPGA Controller", calls: 10400, avgLatencyUs: 105, bytesTransferred: 21_299_200, protocol: "PCIe 3.0" },
    { from: "FPGA Controller", to: "DAC Array", calls: 520600, avgLatencyUs: 0.05, bytesTransferred: 99_955_200, protocol: "SPI Bus" },
    { from: "FPGA Controller", to: "MW Cavity", calls: 260300, avgLatencyUs: 0.3, bytesTransferred: 1_066_188_800, protocol: "Probe Tone (IQ)" },
    { from: "Cryostat", to: "Electrode Chip", calls: 15, avgLatencyUs: 5500, bytesTransferred: 960, protocol: "He Bath + Electrodes" },
  ],
};
