/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** The Lab commit, the engine's compiler revision and its C ABI, set by vite.config.ts from the build. */
  readonly VITE_PULSE_LAB_COMMIT?: string;
  readonly VITE_PULSE_COMPILER_REVISION?: string;
  readonly VITE_PULSE_COMPILER_ABI?: string;
}
