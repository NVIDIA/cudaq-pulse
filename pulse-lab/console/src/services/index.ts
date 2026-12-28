import type { BackendService } from "./backendService";
import { DemoBackend } from "./demoBackend";
import { CudaqBackend } from "./cudaqBackend";
import { isDemoMode } from "../data/mockData";

let _instance: BackendService | null = null;

export function getBackend(): BackendService {
  if (_instance) return _instance;

  if (isDemoMode()) {
    _instance = new DemoBackend();
  } else {
    const baseUrl = import.meta.env.VITE_API_URL || "http://localhost:8080";
    _instance = new CudaqBackend(baseUrl);
  }

  return _instance;
}

export function resetBackend(): void {
  _instance = null;
}

export type { BackendService } from "./backendService";
