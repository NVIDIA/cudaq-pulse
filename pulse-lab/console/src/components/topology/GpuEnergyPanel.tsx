import { useEffect, useMemo, useState } from "react";
import Panel from "../common/Panel";
import { usePageVisible } from "../../hooks/usePageVisible";
import { apiBaseUrl } from "../../config";
import { isDemoMode } from "../../data/mockData";
import { useExperimentStore, type ArchitectureType } from "../../stores/experimentStore";
import LearnButton from "../common/LearnButton";

interface GpuMetrics {
  name: string;
  power_w: number;
  power_limit_w: number;
  temperature_c: number;
  utilization_gpu_pct: number;
  utilization_mem_pct: number;
  memory_used_mb: number;
  memory_total_mb: number;
  sm_clock_mhz: number;
  mem_clock_mhz: number;
}

interface EnergyDevice {
  name: string;
  power_w: number;
  voltage_v: number;
  current_a: number;
  status: "online" | "offline";
}

interface EnergySnapshot {
  timestamp: string;
  source: string;
  gpus: GpuMetrics[];
  system: {
    gpu_power_w: number;
    control_stack_w: number;
    rf_chain_w: number;
    cryostat_w: number;
    networking_w: number;
    supply_voltage_v: number;
    total_power_w: number;
    estimated_current_a: number;
  };
  devices: EnergyDevice[];
}

const buildDeviceList = (
  architecture: ArchitectureType,
  snapshot: EnergySnapshot
): EnergyDevice[] => {
  if (architecture === "superconducting") {
    return snapshot.devices;
  }

  const makeDevice = (name: string, power_w: number, voltage_v: number): EnergyDevice => ({
    name,
    power_w,
    voltage_v,
    current_a: voltage_v > 0 ? power_w / voltage_v : 0,
    status: "online",
  });

  const { control_stack_w, rf_chain_w, cryostat_w, networking_w } = snapshot.system;

  if (architecture === "ion-trap") {
    return [
      makeDevice("Timing FPGA", control_stack_w * 0.6, 12),
      makeDevice("RF AWG/DDS", control_stack_w * 0.4, 12),
      makeDevice("Laser Rack", rf_chain_w, 48),
      makeDevice("Vacuum Pumps", cryostat_w, 24),
      makeDevice("Imaging Camera", networking_w, 12),
    ];
  }

  if (architecture === "neutral-atom") {
    return [
      makeDevice("Timing FPGA", control_stack_w * 0.5, 12),
      makeDevice("AOM/EOM Bank", control_stack_w * 0.5, 12),
      makeDevice("Laser Rack", rf_chain_w, 48),
      makeDevice("UHV Pumps", cryostat_w, 24),
      makeDevice("Imaging Camera", networking_w, 12),
    ];
  }

  if (architecture === "spin-qubit") {
    return [
      makeDevice("FPGA Sequencer", control_stack_w * 0.5, 12),
      makeDevice("DC DAC Array", control_stack_w * 0.5, 12),
      makeDevice("RF Reflectometry", rf_chain_w, 12),
      makeDevice("Cryo-CMOS Mux", cryostat_w * 0.05, 3.3),
      makeDevice("Dilution Fridge", cryostat_w, 48),
    ];
  }

  if (architecture === "cat-qubit") {
    return [
      makeDevice("Control FPGA", control_stack_w * 0.4, 12),
      makeDevice("Pump AWG", control_stack_w * 0.35, 12),
      makeDevice("Readout DAC", control_stack_w * 0.25, 12),
      makeDevice("HEMT Amp", rf_chain_w * 0.3, 12),
      makeDevice("Dilution Fridge", cryostat_w, 48),
    ];
  }

  if (architecture === "nv-center") {
    return [
      makeDevice("AWG", control_stack_w * 0.5, 12),
      makeDevice("MW Source", control_stack_w * 0.5, 12),
      makeDevice("AOM Switch", rf_chain_w * 0.2, 5),
      makeDevice("Confocal Optics", rf_chain_w * 0.5, 24),
      makeDevice("SPAD Detector", rf_chain_w * 0.3, 5),
      makeDevice("Cryostat", cryostat_w, 24),
    ];
  }

  if (architecture === "diamond") {
    return [
      makeDevice("FPGA Controller", control_stack_w * 0.4, 12),
      makeDevice("Multi-Ch AWG", control_stack_w * 0.35, 12),
      makeDevice("MW Amplifier", control_stack_w * 0.25, 12),
      makeDevice("Green Laser", rf_chain_w * 0.6, 24),
      makeDevice("Detector Array", rf_chain_w * 0.4, 5),
    ];
  }

  if (architecture === "topological") {
    return [
      makeDevice("FPGA Sequencer", control_stack_w * 0.5, 12),
      makeDevice("DC DAC Array", control_stack_w * 0.5, 12),
      makeDevice("RF Parity Readout", rf_chain_w, 12),
      makeDevice("Cryo Filters", cryostat_w * 0.02, 3.3),
      makeDevice("Dilution Fridge", cryostat_w, 48),
    ];
  }

  if (architecture === "electron-helium") {
    return [
      makeDevice("FPGA Controller", control_stack_w * 0.5, 12),
      makeDevice("DAC Array", control_stack_w * 0.3, 12),
      makeDevice("MW Source (Rydberg)", control_stack_w * 0.2, 12),
      makeDevice("MW Cavity", rf_chain_w, 12),
      makeDevice("He-4 Cryostat", cryostat_w, 24),
    ];
  }

  return [
    makeDevice("Timing & Control", control_stack_w, 12),
    makeDevice("Pump Laser", rf_chain_w, 24),
    makeDevice("Detector Cryo", cryostat_w, 24),
    makeDevice("SNSPD Readout", networking_w, 12),
  ];
};

const buildMockSnapshot = (): EnergySnapshot => {
  const power = 170 + Math.random() * 60;
  const gpu: GpuMetrics = {
    name: "NVIDIA RTX 6000 Ada",
    power_w: power,
    power_limit_w: 300,
    temperature_c: 50 + Math.random() * 18,
    utilization_gpu_pct: 30 + Math.random() * 50,
    utilization_mem_pct: 25 + Math.random() * 40,
    memory_used_mb: 8000 + Math.random() * 9000,
    memory_total_mb: 24576,
    sm_clock_mhz: 1700 + Math.random() * 250,
    mem_clock_mhz: 7200 + Math.random() * 600,
  };

  const devices: EnergyDevice[] = [
    { name: "FPGA Control Plane", power_w: 22, voltage_v: 12, current_a: 1.8, status: "online" },
    { name: "RF DAC/ADC Rack", power_w: 150, voltage_v: 48, current_a: 3.1, status: "online" },
    { name: "Cryo Controller", power_w: 95, voltage_v: 24, current_a: 4.0, status: "online" },
    { name: "Timing & Trigger", power_w: 14, voltage_v: 12, current_a: 1.2, status: "online" },
  ];

  const system = {
    gpu_power_w: power,
    control_stack_w: 110,
    rf_chain_w: 160,
    cryostat_w: 950,
    networking_w: 75,
    supply_voltage_v: 12,
    total_power_w: power + 110 + 160 + 950 + 75,
    estimated_current_a: (power + 110 + 160 + 950 + 75) / 12,
  };

  return {
    timestamp: new Date().toISOString(),
    source: "mock",
    gpus: [gpu],
    system,
    devices,
  };
};

/**
 * Panel that fetches and renders GPU/system telemetry snapshots.
 *
 * @returns GPU energy panel.
 */
const GpuEnergyPanel = () => {
  const [snapshot, setSnapshot] = useState<EnergySnapshot | null>(null);
  const telemetry = useExperimentStore((state) => state.telemetry);
  const architecture = useExperimentStore((state) => state.architecture);
  const visible = usePageVisible();

  useEffect(() => {
    if (!visible) return;
    let cancelled = false;
    const fetchSnapshot = async () => {
      if (isDemoMode()) {
        if (!cancelled) setSnapshot(buildMockSnapshot());
        return;
      }
      try {
        const response = await fetch(`${apiBaseUrl}/api/energy`);
        if (!response.ok) throw new Error("Failed to load energy stats");
        const payload = (await response.json()) as EnergySnapshot;
        if (!cancelled) setSnapshot(payload);
      } catch {
        if (!cancelled) setSnapshot(buildMockSnapshot());
      }
    };

    fetchSnapshot();
    const interval = setInterval(fetchSnapshot, 2500);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [visible]);

  const gpu = snapshot?.gpus?.[0];
  const totalPower = snapshot?.system?.total_power_w ?? 0;
  const energyPerShot = useMemo(() => {
    if (!telemetry || !gpu) return null;
    const seconds = telemetry.total_evolution_time_us / 1_000_000;
    return gpu.power_w * seconds;
  }, [telemetry, gpu]);

  if (!snapshot || !gpu) {
    return (
      <Panel title="Energy & GPU Analytics" synthetic={isDemoMode()} actions={<LearnButton topic="dilution_refrigerator" />}>
        <div className="text-sm text-[var(--muted)]">Loading power telemetry...</div>
      </Panel>
    );
  }

  const gpuPowerPct = Math.min(100, (gpu.power_w / gpu.power_limit_w) * 100);
  const memPct = (gpu.memory_used_mb / gpu.memory_total_mb) * 100;

  const displayDevices = buildDeviceList(architecture, snapshot);

  return (
    <Panel title="Energy & GPU Analytics" synthetic={isDemoMode()} actions={<LearnButton topic="dilution_refrigerator" />}>
      <div className="grid grid-cols-12 gap-4 text-xs">
        <div className="col-span-12 lg:col-span-6 space-y-3">
          <div className="rounded-md border border-[var(--border)] bg-[var(--panel)]/60 p-3">
            <div className="flex items-center justify-between">
              <div className="text-sm font-semibold text-[var(--text)]">{gpu.name}</div>
              <span className="text-[10px] text-[var(--muted)]">
                Source: {snapshot.source}
              </span>
            </div>
            <div className="mt-2 space-y-2">
              <div>
                <div className="flex justify-between text-[10px] text-[var(--muted)]">
                  <span>GPU Power</span>
                  <span>{gpu.power_w.toFixed(1)} W / {gpu.power_limit_w.toFixed(0)} W</span>
                </div>
                <div className="h-2 bg-[var(--bg)] rounded-full overflow-hidden">
                  <div
                    className="h-full bg-[var(--accent)]"
                    style={{ width: `${gpuPowerPct}%` }}
                  />
                </div>
              </div>
              <div>
                <div className="flex justify-between text-[10px] text-[var(--muted)]">
                  <span>GPU Utilization</span>
                  <span>{gpu.utilization_gpu_pct.toFixed(0)}%</span>
                </div>
                <div className="h-2 bg-[var(--bg)] rounded-full overflow-hidden">
                  <div
                    className="h-full bg-[var(--accent-2)]"
                    style={{ width: `${gpu.utilization_gpu_pct}%` }}
                  />
                </div>
              </div>
              <div>
                <div className="flex justify-between text-[10px] text-[var(--muted)]">
                  <span>Memory</span>
                  <span>{gpu.memory_used_mb.toFixed(0)} / {gpu.memory_total_mb.toFixed(0)} MB</span>
                </div>
                <div className="h-2 bg-[var(--bg)] rounded-full overflow-hidden">
                  <div
                    className="h-full bg-blue-400"
                    style={{ width: `${memPct}%` }}
                  />
                </div>
              </div>
            </div>
            <div className="mt-3 grid grid-cols-3 gap-2 text-[10px] text-[var(--muted)]">
              <div>
                Temp<br />
                <span className="text-[var(--text)]">{gpu.temperature_c.toFixed(0)}°C</span>
              </div>
              <div>
                SM Clock<br />
                <span className="text-[var(--text)]">{gpu.sm_clock_mhz.toFixed(0)} MHz</span>
              </div>
              <div>
                Mem Clock<br />
                <span className="text-[var(--text)]">{gpu.mem_clock_mhz.toFixed(0)} MHz</span>
              </div>
            </div>
          </div>
          <div className="rounded-md border border-[var(--border)] bg-[var(--panel)]/60 p-3">
            <div className="text-[10px] text-[var(--muted)]">Estimated Energy</div>
            <div className="text-lg font-mono text-[var(--text)]">
              {totalPower.toFixed(0)} W total draw
            </div>
            <div className="mt-1 text-[10px] text-[var(--muted)]">
              Estimated current: {snapshot.system.estimated_current_a.toFixed(1)} A @ {snapshot.system.supply_voltage_v.toFixed(0)} V
            </div>
            {energyPerShot !== null && (
              <div className="mt-1 text-[10px] text-[var(--muted)]">
                GPU energy per shot: {energyPerShot.toFixed(3)} J
              </div>
            )}
          </div>
        </div>

        <div className="col-span-12 lg:col-span-6">
          <div className="rounded-md border border-[var(--border)] bg-[var(--panel)]/60 p-3">
            <div className="text-[10px] text-[var(--muted)] mb-2">Control Stack Power</div>
            <div className="space-y-2">
              {displayDevices.map((device) => (
                <div
                  key={device.name}
                  className="flex items-center justify-between rounded-md border border-[var(--border)] bg-[var(--bg)] px-3 py-2"
                >
                  <div>
                    <div className="text-[var(--text)]">{device.name}</div>
                    <div className="text-[10px] text-[var(--muted)]">
                      {device.power_w.toFixed(1)} W · {device.voltage_v.toFixed(0)} V · {device.current_a.toFixed(2)} A
                    </div>
                  </div>
                  <span
                    className={`h-2.5 w-2.5 rounded-full ${
                      device.status === "online" ? "bg-green-500" : "bg-red-500"
                    }`}
                  />
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default GpuEnergyPanel;
