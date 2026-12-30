export interface GpuMetrics {
  name: string;
  uuid?: string;
  driver_version?: string;
  temperature_c: number;
  utilization_gpu: number;
  utilization_mem: number;
  memory_total_mb: number;
  memory_used_mb: number;
  power_draw_w: number;
  power_limit_w: number;
  sm_clock_mhz?: number;
  mem_clock_mhz?: number;
  pstate?: string;
}

export interface GpuMetricsResponse {
  available: boolean;
  timestamp: string;
  source?: "nvidia-smi" | "mock";
  error?: string;
  gpus: GpuMetrics[];
}
export interface GpuStats {
  index: number;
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

export interface EnergyEstimate {
  total_power_w: number;
  gpu_power_w: number;
  control_stack_w: number;
  rf_chain_w: number;
  cryostat_w: number;
  networking_w: number;
  supply_voltage_v: number;
  estimated_current_a: number;
}

export interface GpuStatsResponse {
  timestamp: string;
  source: string;
  gpus: GpuStats[];
  system: EnergyEstimate;
}
