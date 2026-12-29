import { useCallback, useEffect, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { usePageVisible } from "./usePageVisible";
import { apiBaseUrl, wsUrl } from "../config";
import { useExperimentStore } from "../stores/experimentStore";
import { useWebSocket } from "./useWebSocket";
import { CudaqBackend } from "../services/cudaqBackend";
import type { WSMessage, DriveEvent } from "../types/pulse";
import type { ExperimentSummary } from "../types/experiment";
import {
  MOCK_SCHEDULE,
  MOCK_SPIN_QUBIT_SCHEDULE,
  MOCK_CAT_QUBIT_SCHEDULE,
  MOCK_NV_CENTER_SCHEDULE,
  MOCK_DIAMOND_SCHEDULE,
  MOCK_TOPOLOGICAL_SCHEDULE,
  MOCK_ELECTRON_HELIUM_SCHEDULE,
  MOCK_QPU_MODEL,
  MOCK_TELEMETRY,
  MOCK_EXPERIMENTS,
  isDemoMode,
  enableDemoMode,
} from "../data/mockData";
import type { ArchitectureType } from "../stores/experimentStore";

const cudaqBackend = new CudaqBackend(apiBaseUrl);

function scheduleForArchitecture(arch: ArchitectureType) {
  if (arch === "spin-qubit") return MOCK_SPIN_QUBIT_SCHEDULE;
  if (arch === "cat-qubit") return MOCK_CAT_QUBIT_SCHEDULE;
  if (arch === "nv-center") return MOCK_NV_CENTER_SCHEDULE;
  if (arch === "diamond") return MOCK_DIAMOND_SCHEDULE;
  if (arch === "topological") return MOCK_TOPOLOGICAL_SCHEDULE;
  if (arch === "electron-helium") return MOCK_ELECTRON_HELIUM_SCHEDULE;
  return MOCK_SCHEDULE;
}

// Check demo mode once at module load
const initialDemoMode = isDemoMode();
console.log("[NVQConsole] Demo mode check:", initialDemoMode);
console.log("[NVQConsole] MOCK_SCHEDULE segments:", MOCK_SCHEDULE?.segments?.length);

// Load demo data immediately into store at module initialization
if (initialDemoMode) {
  console.log("[NVQConsole] Initializing demo mode with embedded data");
  try {
    const store = useExperimentStore.getState();
    store.setSchedule(scheduleForArchitecture(store.architecture));
    store.setQpuModel(MOCK_QPU_MODEL);
    store.setTelemetry(MOCK_TELEMETRY);
    store.setExperiments(MOCK_EXPERIMENTS);
    store.setConnectionStatus("connected");
  } catch (e) {
    console.error("[NVQConsole] Error loading demo data:", e);
  }
}

// In demo mode, swap mock schedule when architecture changes
let _prevArch = useExperimentStore.getState().architecture;
useExperimentStore.subscribe((state) => {
  if (state.architecture !== _prevArch) {
    _prevArch = state.architecture;
    if (state.connectionStatus === "connected" && isDemoMode()) {
      state.setSchedule(scheduleForArchitecture(state.architecture));
    }
  }
});

/**
 * Hook that wires the experiment store to backend APIs.
 *
 * @returns Experiment connection state helpers.
 */
export const useExperiment = () => {
  const {
    setSchedule,
    setQpuModel,
    setTelemetry,
    setExperiments,
    setConnectionStatus,
    setSendControl,
    addError,
    applyWSMessage,
    setCudaqResult,
    setCudaqAvailable,
  } = useExperimentStore(
    useShallow((s) => ({
      setSchedule: s.setSchedule,
      setQpuModel: s.setQpuModel,
      setTelemetry: s.setTelemetry,
      setExperiments: s.setExperiments,
      setConnectionStatus: s.setConnectionStatus,
      setSendControl: s.setSendControl,
      addError: s.addError,
      applyWSMessage: s.applyWSMessage,
      setCudaqResult: s.setCudaqResult,
      setCudaqAvailable: s.setCudaqAvailable,
    })),
  );

  const [inDemoMode, setInDemoMode] = useState(initialDemoMode);
  const demoModeRef = useRef(initialDemoMode);
  const demoNoticeRef = useRef(false);

  // Only create WebSocket if not in demo mode
  const { status, connect, disconnect, sendJson } = useWebSocket({
    url: initialDemoMode ? "" : wsUrl, // Empty URL prevents connection attempt
    onMessage: (data) => {
      if (data && typeof data === "object" && "type" in (data as WSMessage)) {
        applyWSMessage(data as WSMessage);
      }
    },
  });

  // Set connection status based on mode
  useEffect(() => {
    if (demoModeRef.current) {
      setConnectionStatus("connected");
    } else {
      setConnectionStatus(status);
    }
  }, [status, setConnectionStatus]);

  // Only connect WebSocket if not in demo mode
  useEffect(() => {
    if (!demoModeRef.current) {
      connect();
      return () => disconnect();
    }
  }, [connect, disconnect]);

  const visible = usePageVisible();

  // Mock stream updates in demo mode (populations, IQ points, active drives)
  useEffect(() => {
    if (!inDemoMode || !visible) return;
    let timeNs = 0;

    const interval = setInterval(() => {
      const state = useExperimentStore.getState();
      const numQubits = state.qpuModel?.num_qubits ?? 4;
      const schedule = state.schedule;

      timeNs += 20;

      const populations = Array.from({ length: numQubits }, (_, q) => {
        const base = 0.5 + 0.45 * Math.sin(0.015 * timeNs + q);
        const noise = (Math.random() - 0.5) * 0.02;
        return Math.max(0, Math.min(1, base + noise));
      });

      let activeDrives: DriveEvent[] = [];
      if (schedule && schedule.segments.length > 0) {
        const totalSamples = schedule.segments.reduce(
          (sum, seg) => sum + seg.duration_samples,
          0
        );
        const timeInCycle = totalSamples > 0 ? timeNs % totalSamples : 0;
        let cursor = 0;
        for (const segment of schedule.segments) {
          const next = cursor + segment.duration_samples;
          if (timeInCycle >= cursor && timeInCycle < next) {
            activeDrives = segment.drives;
            break;
          }
          cursor = next;
        }
      }

      applyWSMessage({
        type: "state_update",
        time_ns: timeNs,
        populations,
        active_drives: activeDrives,
      });

      if (Math.random() < 0.35) {
        const qubit = 0;
        const result = Math.random() < populations[qubit] ? 1 : 0;
        const iq = {
          i: (result ? 0.2 : -0.2) + (Math.random() - 0.5) * 0.1,
          q: (result ? 0.1 : -0.1) + (Math.random() - 0.5) * 0.1,
        };
        applyWSMessage({
          type: "measurement",
          qubit,
          result,
          iq,
          time_ns: timeNs,
        });
      }
    }, 120);

    return () => clearInterval(interval);
  }, [applyWSMessage, inDemoMode, visible]);

  // Load embedded data when backend is unavailable (no error banner — this is normal for the static build)
  const switchToDemoMode = useCallback(() => {
    if (!demoModeRef.current) {
      console.log("[NVQConsole] Using embedded data (no backend connected)");
      demoModeRef.current = true;
      setInDemoMode(true);
      enableDemoMode();
      const arch = useExperimentStore.getState().architecture;
      setSchedule(scheduleForArchitecture(arch));
      setQpuModel(MOCK_QPU_MODEL);
      setTelemetry(MOCK_TELEMETRY);
      setExperiments(MOCK_EXPERIMENTS);
      setConnectionStatus("connected");
    }
  }, [setSchedule, setQpuModel, setTelemetry, setExperiments, setConnectionStatus]);

  const fetchSchedule = useCallback(async () => {
    if (demoModeRef.current) return; // Already loaded in demo mode
    try {
      const response = await fetch(`${apiBaseUrl}/api/schedule`);
      if (!response.ok) throw new Error("Failed to load schedule");
      const payload = await response.json();
      setSchedule(payload);
    } catch (error) {
      switchToDemoMode();
    }
  }, [setSchedule, switchToDemoMode]);

  const fetchTopology = useCallback(async () => {
    if (demoModeRef.current) return;
    try {
      const response = await fetch(`${apiBaseUrl}/api/topology`);
      if (!response.ok) throw new Error("Failed to load topology");
      const payload = await response.json();
      setQpuModel(payload);
    } catch (error) {
      switchToDemoMode();
    }
  }, [setQpuModel, switchToDemoMode]);

  const fetchTelemetry = useCallback(async () => {
    if (demoModeRef.current) return;
    try {
      const response = await fetch(`${apiBaseUrl}/api/telemetry`);
      if (!response.ok) throw new Error("Failed to load telemetry");
      const payload = await response.json();
      setTelemetry(payload);
    } catch (error) {
      switchToDemoMode();
    }
  }, [setTelemetry, switchToDemoMode]);

  const fetchExperiments = useCallback(async () => {
    if (demoModeRef.current) return;
    try {
      const response = await fetch(`${apiBaseUrl}/api/experiments`);
      if (!response.ok) throw new Error("Failed to load experiments");
      const payload = (await response.json()) as ExperimentSummary[];
      setExperiments(payload);
    } catch (error) {
      switchToDemoMode();
    }
  }, [setExperiments, switchToDemoMode]);

  // Fetch data from API (only if not in demo mode)
  useEffect(() => {
    if (!demoModeRef.current) {
      fetchSchedule();
      fetchTopology();
      fetchTelemetry();
      fetchExperiments();
    }
  }, [fetchExperiments, fetchSchedule, fetchTelemetry, fetchTopology]);

  const sendControl = useCallback(
    (action: "pause" | "resume" | "reset" | "run", speed?: number) => {
      if (demoModeRef.current) {
        console.log("[Demo Mode] Control action:", action, speed);
        return;
      }
      sendJson({ type: "control", action, speed });
    },
    [sendJson]
  );

  useEffect(() => {
    setSendControl(sendControl);
  }, [sendControl, setSendControl]);

  // Probe backend for CUDA-Q availability on first mount
  useEffect(() => {
    if (demoModeRef.current) return;
    cudaqBackend.getStatus().then((st) => {
      if (st.connected) {
        setCudaqAvailable(true);
        console.log("[NVQConsole] CUDA-Q backend detected:", st.backendName, st.version);
      }
    }).catch(() => {});
  }, [setCudaqAvailable]);

  // Provide experiment dispatch via the store
  const dispatchExperiment = useCallback(
    async (type: string, params: Record<string, unknown>) => {
      setCudaqResult({
        experiment_type: type,
        status: "running",
        progress: 0,
        receivedAt: Date.now(),
      });
      try {
        if (!demoModeRef.current) {
          // Try via WebSocket first (non-blocking), fall back to REST
          sendJson({ type: "run_experiment", experiment_type: type, params });
        } else {
          // In demo mode, call REST directly
          const result = await cudaqBackend.runCudaqExperiment({ type, params });
          setCudaqResult({
            experiment_type: result.experiment_type,
            status: result.status === "completed" ? "completed" : "error",
            data: result.data,
            error: result.error,
            receivedAt: Date.now(),
          });
        }
      } catch (err) {
        setCudaqResult({
          experiment_type: type,
          status: "error",
          error: err instanceof Error ? err.message : String(err),
          receivedAt: Date.now(),
        });
      }
    },
    [sendJson, setCudaqResult],
  );

  // Wire dispatch into the store so components can call it
  useEffect(() => {
    useExperimentStore.setState({ runCudaqExperiment: dispatchExperiment });
  }, [dispatchExperiment]);

  return { sendControl, isDemoMode: inDemoMode, dispatchExperiment };
};
