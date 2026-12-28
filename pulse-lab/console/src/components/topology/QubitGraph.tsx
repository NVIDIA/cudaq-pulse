import "reactflow/dist/style.css";
import { useCallback, useMemo, useState } from "react";
import ReactFlow, { Background, Controls, Edge, Node, NodeMouseHandler } from "reactflow";
import Panel from "../common/Panel";
import { useExperimentStore, type ArchitectureType } from "../../stores/experimentStore";
import { SYNTHETIC_QUBIT_PARAMS, SYNTHETIC_GATE_ERRORS } from "../../data/realDataSnapshots";
import LearnButton from "../common/LearnButton";

interface QubitDetails {
  id: number;
  t1: number;
  t2: number;
  frequency: number;
  anharmonicity: number;
  readoutFidelity: number;
  gateError1Q: number;
  gateError2Q: number;
}

interface GraphLabels {
  panelTitle: string;
  nodePrefix: string;
  nodeLabel: string;
  t1Label: string;
  t2Label: string;
  freqLabel: string;
  anhLabel: string;
  readoutLabel: string;
  gate1Label: string;
  gate2Label: string;
  neighborLabel: string;
}

const GRAPH_LABELS: Record<ArchitectureType, GraphLabels> = {
  superconducting: {
    panelTitle: "Qubit Connectivity Graph",
    nodePrefix: "Q",
    nodeLabel: "Qubit",
    t1Label: "T₁ (Relaxation)",
    t2Label: "T₂ (Dephasing)",
    freqLabel: "Frequency",
    anhLabel: "Anharmonicity",
    readoutLabel: "Readout Fidelity",
    gate1Label: "1Q Gate Error",
    gate2Label: "2Q Gate Error",
    neighborLabel: "Connected Couplers",
  },
  "ion-trap": {
    panelTitle: "Ion Connectivity Graph",
    nodePrefix: "I",
    nodeLabel: "Ion",
    t1Label: "Lifetime",
    t2Label: "Coherence",
    freqLabel: "Trap Frequency",
    anhLabel: "Interaction Shift",
    readoutLabel: "Imaging Fidelity",
    gate1Label: "1Q Gate Error",
    gate2Label: "2Q Gate Error",
    neighborLabel: "Neighbor Ions",
  },
  "neutral-atom": {
    panelTitle: "Atom Array Connectivity",
    nodePrefix: "A",
    nodeLabel: "Atom",
    t1Label: "Lifetime",
    t2Label: "Coherence",
    freqLabel: "Trap Frequency",
    anhLabel: "Interaction Shift",
    readoutLabel: "Imaging Fidelity",
    gate1Label: "1Q Gate Error",
    gate2Label: "2Q Gate Error",
    neighborLabel: "Neighbor Sites",
  },
  photonic: {
    panelTitle: "Photonic Mode Graph",
    nodePrefix: "M",
    nodeLabel: "Mode",
    t1Label: "Loss Time",
    t2Label: "Phase Coherence",
    freqLabel: "Mode Frequency",
    anhLabel: "Nonlinearity",
    readoutLabel: "Detection Fidelity",
    gate1Label: "1Q Gate Error",
    gate2Label: "2Q Gate Error",
    neighborLabel: "Waveguide Links",
  },
  "spin-qubit": {
    panelTitle: "Quantum Dot Connectivity",
    nodePrefix: "D",
    nodeLabel: "Dot",
    t1Label: "T₁ (Relaxation)",
    t2Label: "T₂* (Dephasing)",
    freqLabel: "Larmor Frequency",
    anhLabel: "Valley Splitting",
    readoutLabel: "PSB Fidelity",
    gate1Label: "1Q Gate Error",
    gate2Label: "2Q Gate Error",
    neighborLabel: "Tunnel Coupled Dots",
  },
  "cat-qubit": {
    panelTitle: "Cavity Mode Graph",
    nodePrefix: "C",
    nodeLabel: "Cavity",
    t1Label: "Bit-flip Time",
    t2Label: "Phase-flip Time",
    freqLabel: "Cavity Frequency",
    anhLabel: "Kerr / 2π",
    readoutLabel: "Ancilla Readout Fidelity",
    gate1Label: "1Q Gate Error",
    gate2Label: "2Q Gate Error",
    neighborLabel: "Coupled Cavities",
  },
  "nv-center": {
    panelTitle: "NV Center Graph",
    nodePrefix: "NV",
    nodeLabel: "NV Center",
    t1Label: "T₁ (Relaxation)",
    t2Label: "T₂ (Hahn Echo)",
    freqLabel: "ZPL Frequency",
    anhLabel: "Readout Contrast",
    readoutLabel: "PL Readout Fidelity",
    gate1Label: "1Q Gate Error",
    gate2Label: "2Q Gate Error",
    neighborLabel: "Coupled Nuclei",
  },
  diamond: {
    panelTitle: "Diamond NV Array Graph",
    nodePrefix: "NV",
    nodeLabel: "NV Site",
    t1Label: "T₁ (Relaxation)",
    t2Label: "T₂ (Dyn. Decoupling)",
    freqLabel: "MW Frequency",
    anhLabel: "Optical Contrast",
    readoutLabel: "PL Readout Fidelity",
    gate1Label: "1Q Gate Error",
    gate2Label: "2Q Gate Error",
    neighborLabel: "Coupled NVs",
  },
  topological: {
    panelTitle: "Majorana Mode Graph",
    nodePrefix: "M",
    nodeLabel: "Mode",
    t1Label: "Topological Gap",
    t2Label: "Coherence Time",
    freqLabel: "Chemical Potential",
    anhLabel: "Gap Stability",
    readoutLabel: "Parity Readout Fidelity",
    gate1Label: "Braiding Error",
    gate2Label: "Fusion Error",
    neighborLabel: "Coupled Modes",
  },
  "electron-helium": {
    panelTitle: "Electron Trap Graph",
    nodePrefix: "E",
    nodeLabel: "Electron",
    t1Label: "T₁ (Relaxation)",
    t2Label: "T₂ (Dephasing)",
    freqLabel: "Rydberg Frequency",
    anhLabel: "Motional Frequency",
    readoutLabel: "Image-Charge Fidelity",
    gate1Label: "1Q Gate Error",
    gate2Label: "2Q Gate Error",
    neighborLabel: "Coupled Electrons",
  },
};

const QubitDetailsModal = ({
  qubit,
  labels,
  onClose,
}: {
  qubit: QubitDetails;
  labels: GraphLabels;
  onClose: () => void;
}) => {
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60"
      onClick={onClose}
      onKeyDown={(e) => { if (e.key === "Escape") onClose(); }}
      role="dialog"
      aria-modal="true"
      aria-label="Qubit details"
      tabIndex={-1}
    >
      <div
        className="bg-[var(--panel)] border border-[var(--border)] rounded-xl p-5 max-w-md w-full mx-4 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex justify-between items-center mb-4">
          <h3 className="text-lg font-bold text-[var(--accent)]">
            {labels.nodeLabel} {labels.nodePrefix}
            {qubit.id}
          </h3>
          <button onClick={onClose} className="text-[var(--muted)] hover:text-[var(--text)] text-xl">×</button>
        </div>

        <div className="grid grid-cols-2 gap-3 text-sm">
          <div className="bg-[var(--bg)] rounded-lg p-3">
            <div className="text-[10px] text-[var(--muted)] uppercase">{labels.t1Label}</div>
            <div className="text-lg font-mono text-[var(--text)]">{qubit.t1.toFixed(1)} μs</div>
          </div>
          <div className="bg-[var(--bg)] rounded-lg p-3">
            <div className="text-[10px] text-[var(--muted)] uppercase">{labels.t2Label}</div>
            <div className="text-lg font-mono text-[var(--text)]">{qubit.t2.toFixed(1)} μs</div>
          </div>
          <div className="bg-[var(--bg)] rounded-lg p-3">
            <div className="text-[10px] text-[var(--muted)] uppercase">{labels.freqLabel}</div>
            <div className="text-lg font-mono text-[var(--text)]">{qubit.frequency.toFixed(3)} GHz</div>
          </div>
          <div className="bg-[var(--bg)] rounded-lg p-3">
            <div className="text-[10px] text-[var(--muted)] uppercase">{labels.anhLabel}</div>
            <div className="text-lg font-mono text-[var(--text)]">{(qubit.anharmonicity * 1000).toFixed(0)} MHz</div>
          </div>
          <div className="bg-[var(--bg)] rounded-lg p-3">
            <div className="text-[10px] text-[var(--muted)] uppercase">{labels.readoutLabel}</div>
            <div className="text-lg font-mono" style={{ color: qubit.readoutFidelity > 0.98 ? "#22c55e" : "#f59e0b" }}>
              {(qubit.readoutFidelity * 100).toFixed(2)}%
            </div>
          </div>
          <div className="bg-[var(--bg)] rounded-lg p-3">
            <div className="text-[10px] text-[var(--muted)] uppercase">{labels.gate1Label}</div>
            <div className="text-lg font-mono" style={{ color: qubit.gateError1Q < 0.001 ? "#22c55e" : "#f59e0b" }}>
              {(qubit.gateError1Q * 100).toFixed(3)}%
            </div>
          </div>
        </div>

        <div className="mt-4 pt-4 border-t border-[var(--border)]">
          <div className="text-xs text-[var(--muted)] mb-2">{labels.neighborLabel}</div>
          <div className="flex gap-2">
            {[qubit.id > 0 ? qubit.id - 1 : 3, (qubit.id + 1) % 4].map((neighbor) => (
              <div key={neighbor} className="px-3 py-1.5 rounded bg-[var(--bg)] border border-[var(--border)] text-xs">
                <span className="text-[var(--muted)]">→ {labels.nodePrefix}{neighbor}</span>
                <span className="ml-2 text-[var(--text)]">{(qubit.gateError2Q * 100).toFixed(2)}% err</span>
              </div>
            ))}
          </div>
        </div>

        <button
          onClick={onClose}
          className="w-full mt-4 py-2 rounded-lg border border-[var(--border)] text-[var(--muted)] hover:text-[var(--text)] text-sm"
        >
          Close
        </button>
      </div>
    </div>
  );
};

/**
 * Qubit connectivity graph with coupling metadata.
 *
 * @returns Qubit graph panel.
 */
const QubitGraph = () => {
  const architecture = useExperimentStore((state) => state.architecture);
  const qpuModel = useExperimentStore((state) => state.qpuModel);
  const populations = useExperimentStore((state) => state.populations);
  const [selectedQubit, setSelectedQubit] = useState<QubitDetails | null>(null);
  const [hoveredQubit, setHoveredQubit] = useState<string | null>(null);
  const labels = GRAPH_LABELS[architecture] ?? GRAPH_LABELS.superconducting;

  const { nodes, edges, qubitDetails } = useMemo(() => {
    const count = qpuModel?.num_qubits ?? 4;
    const radius = 140;
    const center = { x: 200, y: 160 };
    const builtNodes: Node[] = [];
    const builtEdges: Edge[] = [];
    const details: Map<number, QubitDetails> = new Map();

    for (let i = 0; i < count; i += 1) {
      const angle = (2 * Math.PI * i) / count - Math.PI / 2;
      const params = qpuModel?.qubit_params?.[i];
      const pop = populations[i] ?? 0;

      const demoQubit = SYNTHETIC_QUBIT_PARAMS.find(q => q.index === i);
      const demoSx = SYNTHETIC_GATE_ERRORS.find(g => g.gate === "sx" && g.qubits[0] === i && g.qubits.length === 1);
      const demoEcr = SYNTHETIC_GATE_ERRORS.find(g => g.gate === "ecr" && g.qubits.includes(i));

      const qubitDetail: QubitDetails = {
        id: i,
        t1: params?.t1_us ?? (demoQubit ? demoQubit.T1_us / 1e6 : 40 + Math.random() * 10),
        t2: params?.t2_us ?? (demoQubit ? demoQubit.T2_us / 1e6 : 32 + Math.random() * 8),
        frequency: params?.frequency_ghz ?? (demoQubit ? demoQubit.frequency_ghz : 5.0 + i * 0.1),
        anharmonicity: params?.anharmonicity_ghz ?? (demoQubit ? demoQubit.anharmonicity_ghz : -0.3),
        readoutFidelity: demoQubit ? 1 - demoQubit.readout_error : 0.97 + Math.random() * 0.025,
        gateError1Q: demoSx ? demoSx.error : 0.0005 + Math.random() * 0.001,
        gateError2Q: demoEcr ? demoEcr.error : 0.005 + Math.random() * 0.01,
      };
      details.set(i, qubitDetail);

      // Color based on population
      const popColor = pop > 0.7 ? "#ef4444" : pop > 0.3 ? "#f59e0b" : "#22c55e";

      builtNodes.push({
        id: `q${i}`,
        position: {
          x: center.x + radius * Math.cos(angle),
          y: center.y + radius * Math.sin(angle),
        },
        data: {
          label: (
            <div className="text-center">
              <div className="font-bold">{labels.nodePrefix}{i}</div>
              <div className="text-[9px] opacity-70">{(pop * 100).toFixed(0)}%</div>
            </div>
          )
        },
        style: {
          background: "var(--panel)",
          border: hoveredQubit === `q${i}` ? "2px solid var(--accent)" : `2px solid ${popColor}`,
          color: "var(--text)",
          width: 60,
          height: 50,
          borderRadius: 12,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          fontSize: 12,
          cursor: "pointer",
          transition: "all 0.2s ease",
          boxShadow: hoveredQubit === `q${i}` ? `0 0 15px ${popColor}50` : "none",
        },
      });
    }

    // Create edges with coupling strength visualization
    for (let i = 0; i < count; i += 1) {
      const next = (i + 1) % count;
      const coupling = 0.01 + Math.random() * 0.02; // Mock coupling strength
      builtEdges.push({
        id: `e${i}-${next}`,
        source: `q${i}`,
        target: `q${next}`,
        animated: true,
        style: {
          stroke: "var(--accent)",
          strokeWidth: 2,
        },
        label: `${(coupling * 1000).toFixed(1)} MHz`,
        labelStyle: { fill: "var(--muted)", fontSize: 9 },
        labelBgStyle: { fill: "var(--panel)", fillOpacity: 0.8 },
      });
    }

    return { nodes: builtNodes, edges: builtEdges, qubitDetails: details };
  }, [qpuModel, populations, hoveredQubit]);

  const onNodeClick: NodeMouseHandler = useCallback((_, node) => {
    const qId = parseInt(node.id.replace("q", ""));
    const details = qubitDetails.get(qId);
    if (details) {
      setSelectedQubit(details);
    }
  }, [qubitDetails]);

  const onNodeMouseEnter: NodeMouseHandler = useCallback((_, node) => {
    setHoveredQubit(node.id);
  }, []);

  const onNodeMouseLeave: NodeMouseHandler = useCallback(() => {
    setHoveredQubit(null);
  }, []);

  return (
    <Panel title={labels.panelTitle} synthetic actions={<LearnButton topic="coupling_map" />}>
      <div className="text-xs text-[var(--muted)] mb-2">
        Click qubits for detailed parameters · Coupling strengths on edges
      </div>
      <div className="h-80 rounded-lg border border-[var(--border)] overflow-hidden">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          fitView
          onNodeClick={onNodeClick}
          onNodeMouseEnter={onNodeMouseEnter}
          onNodeMouseLeave={onNodeMouseLeave}
          nodesDraggable={false}
          nodesConnectable={false}
        >
          <Background gap={20} color="var(--grid)" />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>

      {selectedQubit && (
        <QubitDetailsModal
          qubit={selectedQubit}
          labels={labels}
          onClose={() => setSelectedQubit(null)}
        />
      )}
    </Panel>
  );
};

export default QubitGraph;
