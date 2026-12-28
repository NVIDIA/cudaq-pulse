import { useMemo, useState, useEffect, useRef } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { useExperimentStore } from "../../stores/experimentStore";

interface Insight {
  title: string;
  detail: string;
  tag: string;
  action?: string;
  confidence?: number;
}

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  timestamp: Date;
}

interface DriftAlert {
  id: number;
  parameter: string;
  drift: string;
  severity: "warning" | "critical";
}

interface CalibrationRec {
  name: string;
  priority: "high" | "medium" | "low";
  estimatedMin: number;
  lastRun: string;
  done?: boolean;
}

const GENERAL_INSIGHTS: Insight[] = [
  {
    title: "Auto-tune DRAG β",
    detail: "Suggested β=0.36 for Q1 to reduce leakage by ~12%. Based on 847 similar calibrations.",
    tag: "Pulse",
    action: "Apply",
    confidence: 0.94,
  },
  {
    title: "Generate CUDA-Q pulse program",
    detail: "Draft a cudaq::pulse schedule for the current template sweep with GPU-optimized batching.",
    tag: "Codegen",
    action: "Generate",
    confidence: 0.91,
  },
  {
    title: "Surface code cycle optimization",
    detail: "Move readout windows to align with GPU decoder batch. Estimated 23% latency reduction.",
    tag: "QEC",
    action: "Apply",
    confidence: 0.88,
  },
  {
    title: "Spectroscopy sweep pruning",
    detail: "Skip low-utility frequency regions to save ~18% runtime. ML model trained on 12K sweeps.",
    tag: "Sweep",
    action: "Optimize",
    confidence: 0.86,
  },
  {
    title: "GPU kernel fusion",
    detail: "Fuse evolution + measurement kernels for 1.3x throughput on RTX 6000 Ada.",
    tag: "GPU",
    action: "Apply",
    confidence: 0.92,
  },
  {
    title: "Anomaly detected",
    detail: "Q2 readout drift suggests recalibration within 20 cycles. T1 degraded 8% vs baseline.",
    tag: "Health",
    action: "Investigate",
    confidence: 0.97,
  },
  {
    title: "Auto-report generation",
    detail: "Generate PRL-style plots and executive summary from current experiment batch.",
    tag: "Report",
    action: "Generate",
    confidence: 0.89,
  },
  {
    title: "Pulse library synthesis",
    detail: "Compile reusable pulse blocks from top-performing calibrations. 5 candidates identified.",
    tag: "Library",
    action: "Review",
    confidence: 0.85,
  },
  {
    title: "Two-qubit gate recommendation",
    detail: "CZ gate on Q0-Q1 shows 15% higher fidelity than CR. Consider switching.",
    tag: "Gate",
    action: "Compare",
    confidence: 0.82,
  },
  {
    title: "Crosstalk mitigation",
    detail: "Detected 3.2% crosstalk Q1→Q2. Suggest adding virtual-Z correction pulses.",
    tag: "Calibration",
    action: "Apply",
    confidence: 0.90,
  },
];

const SPIN_QUBIT_INSIGHTS: Insight[] = [
  { title: "Virtual gate matrix drift", detail: "Cross-capacitance shifted 3% on B2-P1 coupling. Suggest re-calibration of virtual gate compensation.", tag: "Calibration", action: "Recalibrate", confidence: 0.93 },
  { title: "Charge noise spike", detail: "Dot 3 showing elevated 1/f noise (2.1 ueV). Recommend re-tuning plunger P3 bias point.", tag: "Health", action: "Investigate", confidence: 0.96 },
  { title: "Exchange coupling drift", detail: "Barrier B2 exchange coupling J shifted 5% from target. Two-qubit gate fidelity may degrade.", tag: "Gate", action: "Retune", confidence: 0.89 },
  { title: "EDSR frequency shift", detail: "Larmor frequency on D1 shifted 2.3 MHz -- micromagnet gradient may have changed.", tag: "Calibration", action: "Measure", confidence: 0.91 },
  { title: "Cryo-CMOS mux optimization", detail: "Multiplexing schedule has 12% idle. Suggest interleaved readout for throughput.", tag: "GPU", action: "Optimize", confidence: 0.85 },
  { title: "PSB readout triangle tuning", detail: "Measurement triangle voltages drifted. Singlet-triplet contrast down 4%.", tag: "Calibration", action: "Retune", confidence: 0.94 },
  { title: "Valley splitting check", detail: "Valley splitting on D5 at 85 ueV -- borderline for reliable qubit operation at 1.5T.", tag: "Health", action: "Monitor", confidence: 0.87 },
];

const CAT_QUBIT_INSIGHTS: Insight[] = [
  { title: "Stabilization pump drift", detail: "n-bar drifted from 4.2 to 3.8 on C2. Increase two-photon pump amplitude by 8%.", tag: "Calibration", action: "Adjust", confidence: 0.95 },
  { title: "Bit-flip rate increase", detail: "Cavity C2 bit-flip time degraded 15% (now 1.2ms). Check thermal photon population.", tag: "Health", action: "Investigate", confidence: 0.97 },
  { title: "Repetition code threshold", detail: "Error rates support distance-5 repetition code. Phase-flip rate below threshold.", tag: "QEC", action: "Deploy", confidence: 0.88 },
  { title: "Ancilla T1 degradation", detail: "Ancilla A3 T1 dropped to 45us -- possible TLS coupling. Suggest frequency retune.", tag: "Health", action: "Retune", confidence: 0.92 },
  { title: "Pump phase calibration", detail: "Phase drift detected on parametric pump (d-phi = 0.04 rad). Schedule recalibration.", tag: "Calibration", action: "Schedule", confidence: 0.90 },
  { title: "Kerr nonlinearity shift", detail: "Self-Kerr K/2pi changed by 1.2 kHz on C1. May affect cat size optimization.", tag: "Calibration", action: "Measure", confidence: 0.86 },
  { title: "Buffer mode leakage", detail: "Buffer mode on cavity C4 showing elevated occupation. Check coupling quality.", tag: "Health", action: "Check", confidence: 0.83 },
];

const NV_CENTER_INSIGHTS: Insight[] = [
  { title: "Laser power drift detected on NV-3", detail: "532nm excitation laser power drifted 4.2% on NV-3 over last hour. PL count rate affected.", tag: "warning", action: "Recalibrate", confidence: 0.93 },
  { title: "ODMR contrast improvement available", detail: "ODMR contrast can increase from 18% to 24% by optimizing MW power and readout window timing.", tag: "optimization", action: "Optimize", confidence: 0.89 },
  { title: "T2 Hahn echo extension via DD sequences", detail: "XY-8 decoupling sequence can extend T2 from 12μs to 85μs based on noise spectral analysis.", tag: "info", action: "Review", confidence: 0.86 },
  { title: "Nuclear register coherence anomaly", detail: "13C nuclear register on NV-1 showing unexpected decoherence. T2n dropped 40% from baseline.", tag: "critical", action: "Investigate", confidence: 0.97 },
  { title: "Confocal alignment shift detected", detail: "PSF centroid shifted 120nm on NV-2. Galvo position feedback suggests thermal drift in objective mount.", tag: "warning", action: "Realign", confidence: 0.91 },
  { title: "Readout integration time sub-optimal", detail: "Current 300ns window captures only 78% of PL. Extending to 450ns improves SNR by 15%.", tag: "optimization", action: "Adjust", confidence: 0.88 },
  { title: "13C hyperfine splitting resolved", detail: "Two 13C nuclei with A_parallel = 12.8 MHz and 3.1 MHz identified in ESEEM. Usable as quantum memory.", tag: "info", action: "Monitor", confidence: 0.84 },
];

const DIAMOND_INSIGHTS: Insight[] = [
  { title: "Cross-resonance gate calibration needed", detail: "NV-NV dipolar coupling gate on pair 1-3 drifted 6° from target. Gate fidelity below 94%.", tag: "warning", action: "Recalibrate", confidence: 0.92 },
  { title: "Room-temp T2 exceeds 1ms with DD", detail: "T2 under XY-16 decoupling measured at 1.3ms for NV-4. Optimal for room-temperature sensing.", tag: "info", action: "Review", confidence: 0.87 },
  { title: "MW frequency multiplexing conflict on NV-2/NV-5", detail: "NV-2 and NV-5 ODMR lines overlap within 2 MHz. Address with B-field gradient or sequential driving.", tag: "critical", action: "Investigate", confidence: 0.96 },
  { title: "Photon collection efficiency improved by 12%", detail: "Solid immersion lens alignment improved collection from 5.2% to 5.8% on NV-1. Apply to all sites.", tag: "optimization", action: "Apply", confidence: 0.91 },
  { title: "Stripline impedance mismatch detected", detail: "MW stripline showing 8% reflected power. Smith chart indicates 58Ω mismatch at 2.87 GHz.", tag: "warning", action: "Check", confidence: 0.89 },
  { title: "Detection array dark count rate elevated", detail: "SPAD array dark counts at 142 cps vs 80 cps baseline. Check temperature stabilization.", tag: "warning", action: "Investigate", confidence: 0.93 },
  { title: "Parallel NV addressing enabled", detail: "AWG channels support simultaneous driving of 4 NV centers. Throughput gain ~3.2x for characterization.", tag: "optimization", action: "Deploy", confidence: 0.85 },
];

const TOPOLOGICAL_INSIGHTS: Insight[] = [
  { title: "Topological gap closing detected on wire-2", detail: "Tunneling spectroscopy shows gap reducing from 45μeV to 12μeV. Risk of quasiparticle poisoning.", tag: "critical", action: "Investigate", confidence: 0.97 },
  { title: "Braiding sequence optimizable", detail: "T-junction exchange sequence can be shortened 20% with optimized gate voltage trajectories.", tag: "optimization", action: "Optimize", confidence: 0.88 },
  { title: "Zero-bias peak splitting observed", detail: "ZBP on wire-3 showing 8μeV splitting. May indicate hybridization -- verify with length dependence.", tag: "warning", action: "Monitor", confidence: 0.91 },
  { title: "Parity readout contrast above 96%", detail: "Quantum dot charge sensor parity readout achieving 96.3% single-shot fidelity at 1μs integration.", tag: "info", action: "Review", confidence: 0.85 },
  { title: "Chemical potential tuning drift", detail: "Gate-defined chemical potential drifted 0.8mV over 2 hours. Charge offset instability suspected.", tag: "warning", action: "Retune", confidence: 0.93 },
  { title: "Gate voltage ramp rate optimization", detail: "Adiabatic ramp rate can increase from 0.1mV/μs to 0.3mV/μs while preserving ground state occupation.", tag: "optimization", action: "Apply", confidence: 0.86 },
  { title: "Majorana hybridization energy within bounds", detail: "Hybridization energy ε_M < 0.5μeV across all wires. Topological protection maintained.", tag: "info", action: "Monitor", confidence: 0.82 },
];

const ELECTRON_HELIUM_INSIGHTS: Insight[] = [
  { title: "Electron shuttling fidelity degraded", detail: "Shuttle fidelity E-2→E-5 dropped to 97.1% from 99.2%. Check CCD electrode timing sequence.", tag: "warning", action: "Recalibrate", confidence: 0.92 },
  { title: "Rydberg transition frequency shift detected", detail: "1s→2p transition shifted 3.4 MHz on E-3. Likely due to stray electric field drift.", tag: "warning", action: "Measure", confidence: 0.90 },
  { title: "Motional heating rate anomaly on E-4", detail: "Heating rate 12 quanta/s vs 3 quanta/s baseline. Suspect trap electrode surface contamination.", tag: "critical", action: "Investigate", confidence: 0.96 },
  { title: "Cavity-electron coupling strength optimizable", detail: "Electron-cavity g/2π can increase from 4.2 MHz to 5.8 MHz by repositioning trap center.", tag: "optimization", action: "Optimize", confidence: 0.88 },
  { title: "Helium level stability within 0.1mm", detail: "Superfluid helium level stable at ±0.08mm over 6 hours. Capillary action within spec.", tag: "info", action: "Monitor", confidence: 0.84 },
  { title: "Image-charge SNR improvement available", detail: "Image-charge detection SNR improvable from 4.1 to 5.7 by optimizing HEMT amplifier bias point.", tag: "optimization", action: "Apply", confidence: 0.87 },
  { title: "Trap voltage cross-talk on neighbors", detail: "E-3 plunger voltage showing 2.8% cross-talk to E-2 and E-4. Compensation matrix update recommended.", tag: "warning", action: "Compensate", confidence: 0.91 },
];

const INSIGHTS_BY_ARCH: Record<string, Insight[]> = {
  "superconducting": GENERAL_INSIGHTS,
  "ion-trap": GENERAL_INSIGHTS,
  "neutral-atom": GENERAL_INSIGHTS,
  "photonic": GENERAL_INSIGHTS,
  "spin-qubit": SPIN_QUBIT_INSIGHTS,
  "cat-qubit": CAT_QUBIT_INSIGHTS,
  "nv-center": NV_CENTER_INSIGHTS,
  "diamond": DIAMOND_INSIGHTS,
  "topological": TOPOLOGICAL_INSIGHTS,
  "electron-helium": ELECTRON_HELIUM_INSIGHTS,
};

const CALIBRATIONS_BY_ARCH: Record<string, CalibrationRec[]> = {
  "superconducting": [
    { name: "Rabi oscillation", priority: "high", estimatedMin: 3, lastRun: "1h ago" },
    { name: "T1 measurement", priority: "high", estimatedMin: 5, lastRun: "2h ago" },
    { name: "DRAG calibration", priority: "medium", estimatedMin: 8, lastRun: "4h ago" },
    { name: "Two-qubit gate tune-up", priority: "medium", estimatedMin: 12, lastRun: "6h ago" },
    { name: "Readout optimization", priority: "low", estimatedMin: 6, lastRun: "3h ago" },
  ],
  "ion-trap": [
    { name: "Carrier Rabi", priority: "high", estimatedMin: 4, lastRun: "1h ago" },
    { name: "Sideband cooling", priority: "high", estimatedMin: 6, lastRun: "3h ago" },
    { name: "MS gate calibration", priority: "medium", estimatedMin: 15, lastRun: "5h ago" },
    { name: "Micromotion compensation", priority: "medium", estimatedMin: 10, lastRun: "8h ago" },
    { name: "Imaging alignment", priority: "low", estimatedMin: 5, lastRun: "2h ago" },
  ],
  "neutral-atom": [
    { name: "Rydberg spectroscopy", priority: "high", estimatedMin: 8, lastRun: "2h ago" },
    { name: "Trap frequency tune", priority: "high", estimatedMin: 5, lastRun: "1h ago" },
    { name: "Rearrangement opt.", priority: "medium", estimatedMin: 10, lastRun: "4h ago" },
    { name: "Blockade gate cal.", priority: "medium", estimatedMin: 12, lastRun: "6h ago" },
    { name: "Imaging fidelity", priority: "low", estimatedMin: 4, lastRun: "1h ago" },
  ],
  "photonic": [
    { name: "Source brightness", priority: "high", estimatedMin: 3, lastRun: "1h ago" },
    { name: "Phase shifter cal.", priority: "high", estimatedMin: 6, lastRun: "3h ago" },
    { name: "Detector efficiency", priority: "medium", estimatedMin: 8, lastRun: "4h ago" },
    { name: "HOM visibility", priority: "medium", estimatedMin: 15, lastRun: "8h ago" },
    { name: "Loss characterization", priority: "low", estimatedMin: 10, lastRun: "6h ago" },
  ],
  "spin-qubit": [
    { name: "Charge stability scan", priority: "high", estimatedMin: 5, lastRun: "2h ago" },
    { name: "Virtual gate calibration", priority: "high", estimatedMin: 8, lastRun: "4h ago" },
    { name: "EDSR Rabi", priority: "medium", estimatedMin: 3, lastRun: "1h ago" },
    { name: "Exchange spectroscopy", priority: "medium", estimatedMin: 10, lastRun: "6h ago" },
    { name: "PSB readout tune-up", priority: "low", estimatedMin: 4, lastRun: "30min ago" },
  ],
  "cat-qubit": [
    { name: "Cavity spectroscopy", priority: "high", estimatedMin: 6, lastRun: "3h ago" },
    { name: "Pump power calibration", priority: "high", estimatedMin: 4, lastRun: "2h ago" },
    { name: "Wigner tomography", priority: "medium", estimatedMin: 15, lastRun: "8h ago" },
    { name: "Ancilla Rabi", priority: "medium", estimatedMin: 3, lastRun: "1h ago" },
    { name: "Repetition code benchmark", priority: "low", estimatedMin: 20, lastRun: "12h ago" },
  ],
  "nv-center": [
    { name: "Laser power calibration", priority: "high", estimatedMin: 4, lastRun: "2h ago" },
    { name: "ODMR frequency sweep", priority: "high", estimatedMin: 6, lastRun: "3h ago" },
    { name: "Readout contrast optimization", priority: "medium", estimatedMin: 8, lastRun: "5h ago" },
    { name: "Hahn echo T2 measurement", priority: "medium", estimatedMin: 10, lastRun: "4h ago" },
    { name: "Nuclear spin characterization", priority: "low", estimatedMin: 15, lastRun: "8h ago" },
  ],
  "diamond": [
    { name: "MW frequency calibration", priority: "high", estimatedMin: 5, lastRun: "2h ago" },
    { name: "Cross-resonance tuning", priority: "high", estimatedMin: 8, lastRun: "4h ago" },
    { name: "Optical alignment", priority: "medium", estimatedMin: 6, lastRun: "3h ago" },
    { name: "Detection threshold", priority: "medium", estimatedMin: 4, lastRun: "1h ago" },
    { name: "Stripline impedance matching", priority: "low", estimatedMin: 12, lastRun: "6h ago" },
  ],
  "topological": [
    { name: "Gate voltage calibration", priority: "high", estimatedMin: 6, lastRun: "2h ago" },
    { name: "Parity readout tuning", priority: "high", estimatedMin: 8, lastRun: "3h ago" },
    { name: "Topological gap measurement", priority: "medium", estimatedMin: 12, lastRun: "5h ago" },
    { name: "Braiding sequence verification", priority: "medium", estimatedMin: 15, lastRun: "8h ago" },
    { name: "Chemical potential sweep", priority: "low", estimatedMin: 10, lastRun: "4h ago" },
  ],
  "electron-helium": [
    { name: "Trap voltage calibration", priority: "high", estimatedMin: 5, lastRun: "2h ago" },
    { name: "Rydberg frequency sweep", priority: "high", estimatedMin: 8, lastRun: "4h ago" },
    { name: "Cavity resonance tuning", priority: "medium", estimatedMin: 6, lastRun: "3h ago" },
    { name: "Motional sideband cooling", priority: "medium", estimatedMin: 10, lastRun: "6h ago" },
    { name: "Image-charge sensitivity", priority: "low", estimatedMin: 4, lastRun: "1h ago" },
  ],
};

const DRIFT_PARAMS: Record<string, string[]> = {
  "superconducting": ["Q2 readout error", "T1 Q0", "Drive freq Q1"],
  "ion-trap": ["Trap secular freq", "Laser detuning", "Micromotion amp"],
  "neutral-atom": ["Trap depth", "Rydberg power", "Loading rate"],
  "photonic": ["Pump power", "Phase bias", "Dark count"],
  "spin-qubit": ["Plunger P2 bias", "Barrier B1 coupling", "Sensor offset", "Larmor freq D1"],
  "cat-qubit": ["Cavity C1 n-bar", "Pump phase", "Ancilla A2 freq", "Kerr K/2pi"],
  "nv-center": ["Laser power (NV-1)", "ODMR resonance", "PL contrast", "T2 Hahn NV-2"],
  "diamond": ["MW freq NV-3", "Cross-resonance J", "Laser alignment", "PL count rate"],
  "topological": ["Gate G3 voltage", "Topo gap wire-1", "Parity contrast", "Chemical potential"],
  "electron-helium": ["Trap V3 offset", "Rydberg ν", "Cavity κ", "Motional n̄"],
};

const MOCK_RESPONSES: Record<string, string> = {
  "default": "I can help optimize your quantum experiments. Try asking about pulse calibration, QEC strategies, or sweep optimization.",
  "rabi": "Rabi oscillation tips:\n- Amplitude range 0.1-0.5\n- 41 points for good resolution\n- Duration 10-120ns for transmon dynamics\n- GPU batching for 8x speedup",
  "t1": "T1 measurement:\n- Wait times: 0-200us log spacing\n- 1000+ shots for statistics\n- Monitor heating effects\n- Interleaved measurements help",
  "drag": "DRAG optimization:\n- beta range: -0.6 to 0.6\n- Focus on leakage to |2> state\n- ALLXY for validation\n- Best beta for your system: 0.36",
  "qec": "QEC for your setup:\n- Surface code distance 3 achievable\n- Decoder latency: 1.2us on GPU\n- Syndrome extraction every 1us\n- Logical error rate: ~2.3%",
  "gpu": "GPU optimization:\n- Batch 64 optimal for RTX 6000\n- Kernel fusion reduces overhead 30%\n- 18GB/49GB memory utilized\n- Throughput: ~1.2M shots/sec",
  "exchange": "Exchange gate tips:\n- Barrier rise time: 2-5 ns (adiabatic)\n- J coupling target: 1-10 MHz\n- Virtual gate corrections are critical\n- Monitor charge noise during cal",
  "charge": "Charge noise mitigation:\n- Symmetric operating point\n- 1/f noise dominates < 1 MHz\n- Randomized benchmarking to quantify\n- Sweet spots reduce sensitivity",
  "virtual": "Virtual gate calibration:\n- Measure cross-cap matrix via stability diagram\n- Cross-talk: 5-15% between adjacent gates\n- Update after any gate voltage retune\n- Automated fitting for >4 dots",
  "stabilization": "Stabilization drive:\n- Two-photon pump at 2*wc\n- Target n-bar = 4-8 for error bias\n- Bit-flip rate grows linearly with n-bar\n- Phase-flip suppressed exponentially",
  "wigner": "Wigner tomography:\n- Displace cavity by alpha, measure ancilla\n- Grid: 41x41 in phase space\n- Conditional pi-pulse on ancilla\n- Inverse Radon or direct sampling",
  "photon": "Photon number optimization:\n- Higher n-bar = better phase-flip suppression\n- Bit-flip grows as n-bar * kappa_1\n- Optimal depends on kappa_1/kappa_2\n- Sweet spot ~4.2 for your device",
};

const EDUCATIONAL_PRESETS = [
  { label: "Explain this experiment", prompt: "Explain what the current experiment is doing and what I should look for in the results." },
  { label: "Calibration guide", prompt: "What are the standard calibration steps I should follow for this qubit architecture? Walk me through the order." },
  { label: "How does readout work?", prompt: "Explain how the readout mechanism works for the currently selected qubit architecture." },
  { label: "QEC basics", prompt: "Give me a beginner-friendly explanation of quantum error correction and the surface code." },
  { label: "Interpret my data", prompt: "Help me interpret the data I'm seeing in the current view. What do the key metrics mean?" },
];

const PRIORITY_COLORS: Record<string, string> = {
  high: "text-red-400 border-red-400/50",
  medium: "text-amber-400 border-amber-400/50",
  low: "text-green-400 border-green-400/50",
};

const TAG_COLORS: Record<string, string> = {
  Pulse: "border-green-400 text-green-400",
  Codegen: "border-purple-400 text-purple-400",
  QEC: "border-amber-400 text-amber-400",
  Sweep: "border-blue-400 text-blue-400",
  GPU: "border-cyan-400 text-cyan-400",
  Health: "border-red-400 text-red-400",
  Report: "border-pink-400 text-pink-400",
  Library: "border-orange-400 text-orange-400",
  Gate: "border-indigo-400 text-indigo-400",
  Calibration: "border-teal-400 text-teal-400",
};

const NvidiaAIAssistant = () => {
  const [prompt, setPrompt] = useState("");
  const [chatHistory, setChatHistory] = useState<ChatMessage[]>([]);
  const [isTyping, setIsTyping] = useState(false);
  const [activeTab, setActiveTab] = useState<"insights" | "chat" | "calibrations">("insights");
  const [driftAlerts, setDriftAlerts] = useState<DriftAlert[]>([]);
  const [calibrations, setCalibrations] = useState<CalibrationRec[]>([]);
  const [selectedInsights, setSelectedInsights] = useState<Insight[]>([]);
  const architecture = useExperimentStore((s) => s.architecture);
  const expStatus = useExperimentStore((s) => s.status);
  const telemetry = useExperimentStore((s) => s.telemetry);
  const driftIdRef = useRef(0);
  const streamRef = useRef<ReturnType<typeof setInterval>>();

  const archInsights = INSIGHTS_BY_ARCH[architecture] ?? GENERAL_INSIGHTS;

  const shuffle = useMemo(
    () => () => {
      const copy = [...archInsights];
      for (let i = copy.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [copy[i], copy[j]] = [copy[j], copy[i]];
      }
      return copy.slice(0, 3);
    },
    [archInsights],
  );

  useEffect(() => { setSelectedInsights(shuffle()); }, [architecture, shuffle]);

  useEffect(() => {
    setCalibrations(
      (CALIBRATIONS_BY_ARCH[architecture] ?? CALIBRATIONS_BY_ARCH.superconducting).map((c) => ({ ...c })),
    );
  }, [architecture]);

  useEffect(() => {
    const params = DRIFT_PARAMS[architecture] ?? DRIFT_PARAMS.superconducting;
    const timer = setInterval(() => {
      const param = params[Math.floor(Math.random() * params.length)];
      const pct = (Math.random() * 5 + 0.5).toFixed(1);
      const sev: DriftAlert["severity"] = Math.random() > 0.7 ? "critical" : "warning";
      setDriftAlerts((prev) =>
        [{ id: ++driftIdRef.current, parameter: param, drift: `${pct}%`, severity: sev }, ...prev].slice(0, 3),
      );
    }, 12000);
    return () => clearInterval(timer);
  }, [architecture]);

  const streamResponse = (text: string) => {
    if (streamRef.current) clearInterval(streamRef.current);
    let idx = 0;
    const ts = new Date();
    setChatHistory((prev) => [...prev, { role: "assistant", content: "", timestamp: ts }]);
    setIsTyping(false);
    streamRef.current = setInterval(() => {
      idx += 1 + Math.floor(Math.random() * 2);
      if (idx >= text.length) { idx = text.length; clearInterval(streamRef.current); }
      setChatHistory((prev) => {
        const copy = [...prev];
        copy[copy.length - 1] = { role: "assistant", content: text.slice(0, idx), timestamp: ts };
        return copy;
      });
    }, 18);
  };

  const handleSendMessage = (message: string) => {
    if (!message.trim()) return;
    setChatHistory((prev) => [...prev, { role: "user", content: message, timestamp: new Date() }]);
    const lower = message.toLowerCase();
    setIsTyping(true);
    setActiveTab("chat");
    setTimeout(() => {
      let response = MOCK_RESPONSES.default;
      for (const [key, val] of Object.entries(MOCK_RESPONSES)) {
        if (key !== "default" && lower.includes(key)) { response = val; break; }
      }
      streamResponse(response);
    }, 600 + Math.random() * 300);
  };

  const handleSubmit = () => {
    handleSendMessage(prompt);
    setPrompt("");
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); handleSubmit(); }
  };

  const statusBanner = expStatus === "running" ? (
    <div className="p-2 rounded-md bg-green-500/10 border border-green-500/30 text-green-400 text-[10px] flex items-center gap-2">
      <span className="w-2 h-2 rounded-full bg-green-400 animate-pulse" />Monitoring experiment...
    </div>
  ) : expStatus === "completed" ? (
    <div className="p-2 rounded-md bg-blue-500/10 border border-blue-500/30 text-blue-400 text-[10px]">Analysis complete - review results</div>
  ) : expStatus === "error" ? (
    <div className="p-2 rounded-md bg-red-500/10 border border-red-500/30 text-red-400 text-[10px]">Error detected - check configuration</div>
  ) : null;

  return (
    <Panel title="Nsight Copilot" synthetic actions={<LearnButton topic="fidelity" />}>
      <div className="space-y-3 text-xs">
        <div className="rounded-md border border-[var(--border)] bg-[var(--bg)] p-3">
          <div className="flex items-center justify-between">
            <div>
              <div className="text-[var(--muted)]">Model</div>
              <div className="text-[var(--text)] font-semibold">NVQ Assistant &middot; NeMo 2.0</div>
            </div>
            <div className="flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-green-400 animate-pulse" />
              <span className="text-green-400 text-[10px]">Online</span>
            </div>
          </div>
          <div className="text-[10px] text-[var(--muted)] mt-1 flex items-center gap-2">
            <span>Quantum-optimized LLM</span><span>&middot;</span><span>NIM inference</span><span>&middot;</span>
            <span className="text-[var(--accent)]">{architecture}</span>
          </div>
        </div>

        {statusBanner}

        {driftAlerts.length > 0 && (
          <div className="space-y-1">
            {driftAlerts.map((a) => (
              <div key={a.id} className={`p-2 rounded-md text-[10px] flex items-center justify-between ${a.severity === "critical" ? "bg-red-500/10 border border-red-500/30 text-red-400" : "bg-amber-500/10 border border-amber-500/30 text-amber-400"}`}>
                <span><strong>{a.parameter}</strong> drifted {a.drift}</span>
                <button onClick={() => setDriftAlerts((p) => p.filter((x) => x.id !== a.id))} className="ml-2 opacity-60 hover:opacity-100 text-xs">x</button>
              </div>
            ))}
          </div>
        )}

        <div className="flex gap-1 p-1 bg-[var(--bg)] rounded-md">
          {(["insights", "chat", "calibrations"] as const).map((tab) => (
            <button key={tab} onClick={() => setActiveTab(tab)}
              className={`flex-1 py-1.5 rounded text-[10px] font-medium transition ${activeTab === tab ? "bg-[var(--accent)] text-black" : "text-[var(--muted)] hover:text-[var(--text)]"}`}>
              {tab === "insights" ? "Insights" : tab === "chat" ? "Chat" : "Calibrations"}
            </button>
          ))}
        </div>

        {activeTab === "insights" && (
          <>
            <button className="w-full rounded-md bg-[var(--accent)] px-3 py-2 text-black font-bold hover:opacity-90 transition" onClick={() => setSelectedInsights(shuffle())}>
              Generate New Insights
            </button>
            <div className="space-y-2 max-h-[280px] overflow-y-auto">
              {selectedInsights.map((insight, idx) => (
                <div key={`${insight.title}-${idx}`} className="rounded-md border border-[var(--border)] bg-[var(--panel)] p-3 hover:border-[var(--accent)]/50 transition">
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex-1">
                      <div className="font-semibold text-[var(--text)]">{insight.title}</div>
                      <div className="text-[var(--muted)] mt-1 leading-relaxed">{insight.detail}</div>
                    </div>
                    <span className={`text-[10px] rounded-full border px-2 py-0.5 whitespace-nowrap ${TAG_COLORS[insight.tag] || "border-[var(--border)] text-[var(--muted)]"}`}>{insight.tag}</span>
                  </div>
                  <div className="flex items-center justify-between mt-2 pt-2 border-t border-[var(--border)]">
                    <div className="flex items-center gap-2">
                      <div className="text-[10px] text-[var(--muted)]">Confidence</div>
                      <div className="w-16 h-1.5 bg-[var(--bg)] rounded-full overflow-hidden">
                        <div className="h-full bg-[var(--accent)] rounded-full" style={{ width: `${(insight.confidence || 0.8) * 100}%` }} />
                      </div>
                      <span className="text-[10px] font-mono text-[var(--accent)]">{((insight.confidence || 0.8) * 100).toFixed(0)}%</span>
                    </div>
                    {insight.action && (
                      <button className="text-[10px] px-2 py-1 rounded bg-[var(--accent)]/20 text-[var(--accent)] hover:bg-[var(--accent)]/30 transition">{insight.action}</button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </>
        )}

        {activeTab === "chat" && (
          <>
            <div className="flex flex-wrap gap-1.5 mb-3">
              {EDUCATIONAL_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  onClick={() => handleSendMessage(preset.prompt)}
                  className="rounded-md border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-[10px] text-[var(--muted)] hover:text-[var(--accent)] hover:border-[var(--accent)]/40 transition"
                >
                  {preset.label}
                </button>
              ))}
            </div>
            <div className="h-[200px] overflow-y-auto space-y-2 p-2 bg-[var(--bg)] rounded-md">
              {chatHistory.length === 0 ? (
                <div className="text-center text-[var(--muted)] py-8">
                  <div className="text-sm font-semibold mb-1">Ask Nsight Copilot</div>
                  <div>Pulse optimization, QEC, experiment design, and more</div>
                </div>
              ) : chatHistory.map((msg, idx) => (
                <div key={idx} className={`p-2 rounded-lg max-w-[85%] ${msg.role === "user" ? "bg-[var(--accent)]/20 text-[var(--text)] ml-auto" : "bg-[var(--panel)] border border-[var(--border)]"}`}>
                  <div className="whitespace-pre-wrap">{msg.content}</div>
                  <div className="text-[9px] text-[var(--muted)] mt-1">{msg.timestamp.toLocaleTimeString()}</div>
                </div>
              ))}
              {isTyping && (
                <div className="bg-[var(--panel)] border border-[var(--border)] p-2 rounded-lg max-w-[85%]">
                  <div className="flex gap-1">
                    <span className="w-2 h-2 rounded-full bg-[var(--accent)] animate-bounce" style={{ animationDelay: "0ms" }} />
                    <span className="w-2 h-2 rounded-full bg-[var(--accent)] animate-bounce" style={{ animationDelay: "150ms" }} />
                    <span className="w-2 h-2 rounded-full bg-[var(--accent)] animate-bounce" style={{ animationDelay: "300ms" }} />
                  </div>
                </div>
              )}
            </div>
            <div className="flex gap-2">
              <input value={prompt} onChange={(e) => setPrompt(e.target.value)} onKeyDown={handleKeyDown}
                placeholder="Ask about calibration, optimization, QEC..." className="flex-1 rounded-md border border-[var(--border)] bg-[var(--panel)] px-3 py-2" />
              <button onClick={handleSubmit} disabled={!prompt.trim() || isTyping}
                className="px-4 py-2 rounded-md bg-[var(--accent)] text-black font-bold disabled:opacity-50 disabled:cursor-not-allowed">Send</button>
            </div>
          </>
        )}

        {activeTab === "calibrations" && (
          <div className="space-y-2 max-h-[320px] overflow-y-auto">
            {calibrations.map((cal) => (
              <div key={cal.name} className={`rounded-md border p-3 transition ${cal.done ? "border-green-500/30 bg-green-500/5" : "border-[var(--border)] bg-[var(--panel)] hover:border-[var(--accent)]/50"}`}>
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <span className={`text-[10px] rounded-full border px-2 py-0.5 ${PRIORITY_COLORS[cal.priority]}`}>{cal.priority}</span>
                    <span className={`font-semibold ${cal.done ? "text-green-400 line-through" : "text-[var(--text)]"}`}>{cal.name}</span>
                  </div>
                  {!cal.done ? (
                    <button onClick={() => setCalibrations((p) => p.map((c) => c.name === cal.name ? { ...c, done: true, lastRun: "just now" } : c))}
                      className="text-[10px] px-2 py-1 rounded bg-[var(--accent)]/20 text-[var(--accent)] hover:bg-[var(--accent)]/30 transition">Run</button>
                  ) : <span className="text-[10px] text-green-400">Done</span>}
                </div>
                <div className="flex gap-3 mt-1 text-[10px] text-[var(--muted)]">
                  <span>~{cal.estimatedMin} min</span><span>Last: {cal.lastRun}</span>
                </div>
              </div>
            ))}
          </div>
        )}

        <div className="flex flex-wrap gap-1 pt-2 border-t border-[var(--border)]">
          <span className="text-[10px] text-[var(--muted)]">Quick:</span>
          {["Optimize pulses", "Check health", "Generate code", "QEC advice"].map((action) => (
            <button key={action} onClick={() => { setPrompt(action); setActiveTab("chat"); }}
              className="text-[10px] px-2 py-0.5 rounded border border-[var(--border)] text-[var(--muted)] hover:text-[var(--text)] hover:border-[var(--accent)]/50 transition">{action}</button>
          ))}
        </div>

        {telemetry && telemetry.hamiltonian_cache_misses > 10 && (
          <div className="p-2 rounded-md bg-amber-500/10 border border-amber-500/30 text-amber-400 text-[10px]">
            High cache misses ({telemetry.hamiltonian_cache_misses}). Consider pre-warming the Hamiltonian cache.
          </div>
        )}
      </div>
    </Panel>
  );
};

export default NvidiaAIAssistant;
