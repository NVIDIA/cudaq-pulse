import { useCircuitStore, GATE_DEFS, type GateType } from "../../stores/circuitStore";

const PALETTE_GATES: GateType[] = ["h", "x", "cx", "mz"];

const GatePalette = () => {
  const placingGateType = useCircuitStore((s) => s.placingGateType);
  const setPlacingGateType = useCircuitStore((s) => s.setPlacingGateType);
  const addQubit = useCircuitStore((s) => s.addQubit);
  const removeQubit = useCircuitStore((s) => s.removeQubit);
  const numQubits = useCircuitStore((s) => s.numQubits);
  const clear = useCircuitStore((s) => s.clear);

  return (
    <div className="flex items-center gap-1.5 border-b border-[var(--border)] bg-[var(--panel)] px-3 py-1.5">
      <span className="text-[10px] font-medium uppercase tracking-wide text-[var(--muted)] mr-1">
        Gates
      </span>

      {PALETTE_GATES.map((type) => {
        const def = GATE_DEFS[type];
        const isActive = placingGateType === type;
        return (
          <button
            key={type}
            onClick={() => setPlacingGateType(isActive ? null : type)}
            className={`flex items-center gap-1 rounded px-2 py-1 text-[11px] font-bold transition-colors ${
              isActive
                ? "bg-[var(--accent)]/20 text-[var(--accent)] ring-1 ring-[var(--accent)]"
                : "bg-[var(--bg)] text-[var(--text)] hover:bg-[var(--border)]"
            }`}
            title={`${def.description} (${def.qubits}q)`}
          >
            <span
              className="inline-block h-4 w-4 rounded text-center text-[10px] font-bold leading-4"
              style={{
                border: `1.5px solid ${def.color}`,
                color: def.color,
              }}
            >
              {def.label}
            </span>
            {def.label}
          </button>
        );
      })}

      <div className="mx-1.5 h-4 w-px bg-[var(--border)]" />

      <span className="text-[10px] font-medium uppercase tracking-wide text-[var(--muted)] mr-1">
        Qubits
      </span>
      <button
        onClick={removeQubit}
        disabled={numQubits <= 1}
        className="rounded bg-[var(--bg)] px-1.5 py-0.5 text-xs text-[var(--muted)] hover:text-[var(--text)] disabled:opacity-30"
        title="Remove qubit"
      >
        -
      </button>
      <span className="w-4 text-center text-[11px] font-bold text-[var(--text)]">
        {numQubits}
      </span>
      <button
        onClick={addQubit}
        disabled={numQubits >= 8}
        className="rounded bg-[var(--bg)] px-1.5 py-0.5 text-xs text-[var(--muted)] hover:text-[var(--text)] disabled:opacity-30"
        title="Add qubit"
      >
        +
      </button>

      <div className="mx-1.5 h-4 w-px bg-[var(--border)]" />

      <button
        onClick={clear}
        className="rounded px-2 py-0.5 text-[10px] text-[var(--muted)] hover:text-rose-400 hover:bg-rose-500/10"
        title="Clear all gates"
      >
        Clear
      </button>
    </div>
  );
};

export default GatePalette;
