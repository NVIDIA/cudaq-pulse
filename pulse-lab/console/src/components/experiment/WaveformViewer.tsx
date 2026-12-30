import { useMemo, useState, useEffect, useRef, memo } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { useExperimentStore } from "../../stores/experimentStore";
import { isDemoMode } from "../../data/mockData";
import WaveformControls from "./WaveformControls";
import WaveformCanvas from "./WaveformCanvas";
import type { DriveLineData, ViewType } from "./WaveformCanvas";

const CHANNEL_LABELS: Record<string, string[]> = {
  "spin-qubit": ["P1", "P2", "B1", "Sensor"],
  "cat-qubit": ["C1", "C2", "A1", "A2"],
  "nv-center": ["MW", "Laser532", "Laser637", "RF"],
  diamond: ["MW_NV1", "MW_NV2", "Laser", "Readout"],
  topological: ["G1", "G2", "G3", "Probe"],
  "electron-helium": ["Trap1", "Trap2", "MW", "Cavity"],
};

const WaveformViewer = () => {
  const schedule = useExperimentStore((state) => state.schedule);
  const qpuModel = useExperimentStore((state) => state.qpuModel);
  const architecture = useExperimentStore((state) => state.architecture);
  const waveformFocus = useExperimentStore((state) => state.waveformFocus);
  const clearWaveformFocus = useExperimentStore((state) => state.clearWaveformFocus);

  const [visibleLines, setVisibleLines] = useState<Set<string>>(new Set());
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [viewMode, setViewMode] = useState<"static" | "scroll">("static");
  const [viewType, setViewType] = useState<ViewType>("qubit");
  const [windowSamples, setWindowSamples] = useState(200);
  const [showReadout, setShowReadout] = useState(true);
  const [showDrive, setShowDrive] = useState(true);
  const [showReadoutOverlay, setShowReadoutOverlay] = useState(true);

  // Refs for smooth animation without jitter
  const currentSampleRef = useRef(0);
  const displaySampleRef = useRef(0);
  const [displaySample, setDisplaySample] = useState(0);
  const animationRef = useRef<number>();
  const lastTimeRef = useRef<number>();

  const { readoutLines, driveOnlyLines, maxSamples, sampleRateGHz } = useMemo(() => {
    if (!schedule || !qpuModel) return {
      readoutLines: [] as DriveLineData[],
      driveOnlyLines: [] as DriveLineData[],
      maxSamples: 0,
      sampleRateGHz: 2
    };

    const driveLines: DriveLineData[] = [];
    const readout: DriveLineData[] = [];
    let accumulatedSamples = 0;
    const totalSamples = schedule.segments.reduce((sum, seg) => sum + seg.duration_samples, 0);

    const chLabels = CHANNEL_LABELS[architecture];
    for (let q = 0; q < qpuModel.num_qubits; q++) {
      const chName = chLabels?.[q] ?? `Q${q}`;
      driveLines.push({
        id: `drive_q${q}`,
        qubit: q,
        name: viewType === "qubit" ? chName : `Drive ${chName}`,
        lineType: "drive",
        envelope_i: new Array(totalSamples).fill(0),
        envelope_q: new Array(totalSamples).fill(0),
        duration_samples: totalSamples,
      });
      readout.push({
        id: `readout_q${q}`,
        qubit: q,
        name: viewType === "qubit" ? `${chName} RO` : `Readout ${chName}`,
        lineType: "readout",
        envelope_i: new Array(totalSamples).fill(0),
        envelope_q: new Array(totalSamples).fill(0),
        duration_samples: totalSamples,
      });
    }

    schedule.segments.forEach((segment) => {
      segment.drives.forEach((drive) => {
        const isReadout = segment.is_measurement || drive.frequency_ghz > 6.0;
        const targetList = isReadout ? readout : driveLines;
        const line = targetList.find(l => l.qubit === drive.qubit);
        if (!line) return;

        const startIdx = accumulatedSamples + drive.start_sample;
        const envelope_i = drive.envelope_i || [];
        const envelope_q = drive.envelope_q || [];

        for (let i = 0; i < drive.duration_samples; i++) {
          const globalIdx = startIdx + i;
          if (globalIdx < line.envelope_i.length) {
            line.envelope_i[globalIdx] = envelope_i[i] ?? drive.amplitude_ghz;
            line.envelope_q[globalIdx] = envelope_q[i] ?? drive.amplitude_q_ghz;
          }
        }
      });
      accumulatedSamples += segment.duration_samples;
    });

    return {
      readoutLines: readout,
      driveOnlyLines: driveLines,
      maxSamples: totalSamples,
      sampleRateGHz: qpuModel.sample_rate_ghz,
    };
  }, [schedule, qpuModel, viewType, architecture]);

  const filteredLines = useMemo(() => {
    if (viewType === "qubit") return driveOnlyLines;

    const qubits = [...new Set(driveOnlyLines.map(l => l.qubit))].sort((a, b) => a - b);
    const coupled: DriveLineData[] = [];

    for (const q of qubits) {
      const driveLine = driveOnlyLines.find(l => l.qubit === q);
      const readoutLine = readoutLines.find(l => l.qubit === q);
      if (showDrive && driveLine) coupled.push(driveLine);
      if (showReadout && readoutLine) coupled.push(readoutLine);
    }

    return coupled;
  }, [viewType, showDrive, showReadout, driveOnlyLines, readoutLines]);

  // Auto-switch to scroll mode for long schedules
  useEffect(() => {
    if (maxSamples > 300) {
      setViewMode("scroll");
      setWindowSamples(Math.min(150, Math.max(80, maxSamples / 8)));
    } else {
      setViewMode("static");
    }
  }, [maxSamples]);

  // Initialize visible lines
  useEffect(() => {
    if (filteredLines.length > 0 && visibleLines.size === 0) {
      setVisibleLines(new Set(filteredLines.slice(0, 4).map(l => l.id)));
    }
  }, [filteredLines]);

  // Track last processed focus to prevent re-processing
  const lastFocusIdRef = useRef<number | null>(null);

  // Focus waveform view from circuit/schedule interactions
  useEffect(() => {
    if (!waveformFocus || !schedule || maxSamples === 0) {
      return;
    }

    if (lastFocusIdRef.current === waveformFocus.issuedAt) {
      return;
    }
    lastFocusIdRef.current = waveformFocus.issuedAt;

    const segmentIndex = Math.max(
      0,
      Math.min(waveformFocus.segmentIndex, schedule.segments.length - 1)
    );
    const segment = schedule.segments[segmentIndex];
    if (!segment) return;

    const segmentStart = schedule.segments
      .slice(0, segmentIndex)
      .reduce((sum, seg) => sum + seg.duration_samples, 0);
    const segmentCenter = segmentStart + segment.duration_samples / 2;

    setIsPlaying(false);
    setViewMode("scroll");

    const desiredWindow = Math.min(
      Math.max(segment.duration_samples * 1.5, 200),
      Math.min(600, maxSamples)
    );
    setWindowSamples(desiredWindow);

    requestAnimationFrame(() => {
      currentSampleRef.current = segmentCenter;
      displaySampleRef.current = segmentCenter;
      setDisplaySample(segmentCenter);
    });

    if (waveformFocus.lineType === "readout") {
      setViewType("line");
      setShowDrive(false);
      setShowReadout(true);
      if (waveformFocus.qubit !== undefined) {
        setVisibleLines(new Set([`readout_q${waveformFocus.qubit}`]));
      } else {
        setVisibleLines(new Set(segment.affected_qubits.map(q => `readout_q${q}`)));
      }
    } else if (waveformFocus.lineType === "drive") {
      setViewType("line");
      setShowDrive(true);
      setShowReadout(false);
      if (waveformFocus.qubit !== undefined) {
        setVisibleLines(new Set([`drive_q${waveformFocus.qubit}`]));
      } else {
        setVisibleLines(new Set(segment.affected_qubits.map(q => `drive_q${q}`)));
      }
    } else {
      setViewType("qubit");
      setShowReadoutOverlay(true);
      if (segment.affected_qubits.length > 0) {
        setVisibleLines(
          new Set(segment.affected_qubits.map((q) => `drive_q${q}`))
        );
      } else {
        setVisibleLines(new Set(driveOnlyLines.map((l) => l.id)));
      }
    }

    const timeoutId = setTimeout(() => {
      clearWaveformFocus();
    }, 300);

    return () => clearTimeout(timeoutId);
  }, [waveformFocus, schedule, maxSamples, driveOnlyLines, clearWaveformFocus]);

  // Smooth animation loop using fixed timestep
  useEffect(() => {
    if (!isPlaying || maxSamples === 0) {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
      lastTimeRef.current = undefined;
      return;
    }

    const targetFrameTime = 16.67;
    let accumulator = 0;

    const animate = (timestamp: number) => {
      if (lastTimeRef.current !== undefined) {
        const delta = Math.min(timestamp - lastTimeRef.current, 100);
        accumulator += delta;

        while (accumulator >= targetFrameTime) {
          const samplesPerFrame = (sampleRateGHz * playbackSpeed) * targetFrameTime * 0.1;
          currentSampleRef.current = (currentSampleRef.current + samplesPerFrame) % maxSamples;
          accumulator -= targetFrameTime;
        }

        const newDisplaySample = Math.round(currentSampleRef.current);
        if (newDisplaySample !== displaySampleRef.current) {
          displaySampleRef.current = newDisplaySample;
          setDisplaySample(newDisplaySample);
        }
      }
      lastTimeRef.current = timestamp;
      animationRef.current = requestAnimationFrame(animate);
    };

    animationRef.current = requestAnimationFrame(animate);
    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
    };
  }, [isPlaying, playbackSpeed, maxSamples, sampleRateGHz]);

  const handleSliderChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const val = Number(e.target.value);
    currentSampleRef.current = val;
    displaySampleRef.current = val;
    setDisplaySample(val);
    setIsPlaying(false);
  };

  const handleReset = () => {
    currentSampleRef.current = 0;
    displaySampleRef.current = 0;
    setDisplaySample(0);
    setIsPlaying(false);
  };

  if (!schedule || !qpuModel) {
    return (
      <Panel title="Waveform Viewer" synthetic={isDemoMode()} actions={<LearnButton topic="iq_envelope" />}>
        <p className="text-sm text-[var(--muted)]">Waiting for schedule data...</p>
      </Panel>
    );
  }

  return (
    <Panel title="Waveform Viewer" synthetic={isDemoMode()} actions={<LearnButton topic="iq_envelope" />}>
      <WaveformControls
        viewMode={viewMode}
        setViewMode={setViewMode}
        viewType={viewType}
        setViewType={setViewType}
        isPlaying={isPlaying}
        setIsPlaying={setIsPlaying}
        playbackSpeed={playbackSpeed}
        setPlaybackSpeed={setPlaybackSpeed}
        windowSamples={windowSamples}
        setWindowSamples={setWindowSamples}
        showDrive={showDrive}
        setShowDrive={setShowDrive}
        showReadout={showReadout}
        setShowReadout={setShowReadout}
        showReadoutOverlay={showReadoutOverlay}
        setShowReadoutOverlay={setShowReadoutOverlay}
        visibleLines={visibleLines}
        setVisibleLines={setVisibleLines}
        filteredLines={filteredLines}
        maxSamples={maxSamples}
        onReset={handleReset}
      />

      {/* Scrub slider */}
      <div className="flex items-center gap-3 mb-3">
        <input
          type="range"
          min={0}
          max={maxSamples}
          value={displaySample}
          onChange={handleSliderChange}
          className="flex-1 h-2 accent-[var(--accent)] cursor-pointer"
        />
        <span className="text-xs font-mono text-[var(--text)] bg-[var(--panel)] px-2 py-1 rounded border border-[var(--border)] min-w-[120px] text-right">
          {(displaySample / sampleRateGHz).toFixed(1)} / {(maxSamples / sampleRateGHz).toFixed(0)} ns
        </span>
      </div>

      <WaveformCanvas
        filteredLines={filteredLines}
        readoutLines={readoutLines}
        visibleLines={visibleLines}
        maxSamples={maxSamples}
        sampleRateGHz={sampleRateGHz}
        displaySample={displaySample}
        windowSamples={windowSamples}
        viewMode={viewMode}
        viewType={viewType}
        showReadoutOverlay={showReadoutOverlay}
        schedule={schedule}
      />
    </Panel>
  );
};

export default memo(WaveformViewer);
