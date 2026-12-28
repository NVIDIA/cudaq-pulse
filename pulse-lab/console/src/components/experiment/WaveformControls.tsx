import { DRIVE_COLORS, READOUT_COLORS, Q_COLOR } from "./WaveformCanvas";
interface WaveformControlsProps {
  viewMode: "static" | "scroll";
  setViewMode: (mode: "static" | "scroll") => void;
  viewType: "qubit" | "line";
  setViewType: (type: "qubit" | "line") => void;
  isPlaying: boolean;
  setIsPlaying: (playing: boolean) => void;
  playbackSpeed: number;
  setPlaybackSpeed: (speed: number) => void;
  windowSamples: number;
  setWindowSamples: (samples: number) => void;
  showDrive: boolean;
  setShowDrive: (show: boolean) => void;
  showReadout: boolean;
  setShowReadout: (show: boolean) => void;
  showReadoutOverlay: boolean;
  setShowReadoutOverlay: (show: boolean) => void;
  visibleLines: Set<string>;
  setVisibleLines: (lines: Set<string>) => void;
  filteredLines: Array<{ id: string; name: string; lineType: string; qubit: number }>;
  maxSamples: number;
  onReset: () => void;
}

const WaveformControls = ({
  viewMode,
  setViewMode,
  viewType,
  setViewType,
  isPlaying,
  setIsPlaying,
  playbackSpeed,
  setPlaybackSpeed,
  windowSamples,
  setWindowSamples,
  showDrive,
  setShowDrive,
  showReadout,
  setShowReadout,
  showReadoutOverlay,
  setShowReadoutOverlay,
  visibleLines,
  setVisibleLines,
  filteredLines,
  maxSamples,
  onReset,
}: WaveformControlsProps) => {
  const toggleLine = (id: string) => {
    const next = new Set(visibleLines);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    setVisibleLines(next);
  };

  return (
    <>
      {/* Top Controls Row */}
      <div className="flex flex-wrap items-center gap-3 mb-3 pb-3 border-b border-[var(--border)]">
        {/* Playback */}
        <div className="flex items-center gap-1">
          <button
            onClick={() => setIsPlaying(!isPlaying)}
            className="px-3 py-1.5 rounded bg-[var(--accent)] text-black font-bold text-xs hover:opacity-90"
            title={isPlaying ? "Pause" : "Play"}
          >
            {isPlaying ? "⏸" : "▶"}
          </button>
          <button
            onClick={onReset}
            className="px-2 py-1.5 rounded border border-[var(--border)] text-[var(--muted)] text-xs hover:bg-[var(--border)]/20"
            title="Reset"
          >
            ⏮
          </button>
          <select
            value={playbackSpeed}
            onChange={(e) => setPlaybackSpeed(Number(e.target.value))}
            className="text-xs bg-[var(--panel)] border border-[var(--border)] rounded px-2 py-1"
          >
            <option value={0.1}>0.1x</option>
            <option value={0.25}>0.25x</option>
            <option value={0.5}>0.5x</option>
            <option value={1}>1x</option>
            <option value={2}>2x</option>
          </select>
        </div>

        <span className="text-[var(--border)]">|</span>

        {/* View Mode */}
        <div className="flex items-center gap-2">
          <span className="text-xs text-[var(--muted)]">View:</span>
          <select
            value={viewType}
            onChange={(e) => {
              setViewType(e.target.value as "qubit" | "line");
              setVisibleLines(new Set());
            }}
            className="text-xs bg-[var(--panel)] border border-[var(--border)] rounded px-2 py-1 font-medium"
          >
            <option value="qubit">Qubit View</option>
            <option value="line">Line View</option>
          </select>
        </div>

        {viewType === "qubit" && (
          <>
            <span className="text-[var(--border)]">|</span>
            <label className="flex items-center gap-1 text-xs cursor-pointer">
              <input
                type="checkbox"
                checked={showReadoutOverlay}
                onChange={(e) => setShowReadoutOverlay(e.target.checked)}
                className="accent-[var(--accent)]"
              />
              <span className="text-blue-400">Readout Overlay</span>
            </label>
          </>
        )}

        {/* Line type filters (only in Line View) */}
        {viewType === "line" && (
          <>
            <span className="text-[var(--border)]">|</span>
            <div className="flex items-center gap-2">
              <label className="flex items-center gap-1 text-xs cursor-pointer">
                <input
                  type="checkbox"
                  checked={showDrive}
                  onChange={(e) => setShowDrive(e.target.checked)}
                  className="accent-[var(--accent)]"
                />
                <span className="text-green-400">Drive</span>
              </label>
              <label className="flex items-center gap-1 text-xs cursor-pointer">
                <input
                  type="checkbox"
                  checked={showReadout}
                  onChange={(e) => setShowReadout(e.target.checked)}
                  className="accent-[var(--accent)]"
                />
                <span className="text-blue-400">Readout</span>
              </label>
            </div>
          </>
        )}

        <span className="text-[var(--border)]">|</span>

        {/* Scroll vs Static */}
        <div className="flex items-center gap-2">
            <select
              value={viewMode}
              onChange={(e) => setViewMode(e.target.value as "static" | "scroll")}
              className="text-xs bg-[var(--panel)] border border-[var(--border)] rounded px-2 py-1"
            >
              <option value="static">Full View</option>
              <option value="scroll">Zoomed View</option>
            </select>

            {viewMode === "scroll" && (
              <>
                <span className="text-xs text-[var(--muted)]">Zoom:</span>
                <input
                  type="range"
                  min={40}
                  max={Math.min(400, maxSamples)}
                  value={windowSamples}
                  onChange={(e) => setWindowSamples(Number(e.target.value))}
                  className="w-20 h-1 accent-[var(--accent)]"
                />
                <span className="text-xs font-mono text-[var(--muted)]">{windowSamples} samp</span>
              </>
            )}
        </div>
      </div>

      {/* Line toggles */}
      <div className="flex flex-wrap gap-1.5 mb-3">
        <button
          onClick={() => setVisibleLines(new Set(filteredLines.map(l => l.id)))}
          className="px-2 py-1 rounded text-[10px] border border-[var(--border)] text-[var(--muted)] hover:text-[var(--text)] hover:bg-[var(--border)]/20"
        >
          Show All
        </button>
        <button
          onClick={() => setVisibleLines(new Set())}
          className="px-2 py-1 rounded text-[10px] border border-[var(--border)] text-[var(--muted)] hover:text-[var(--text)] hover:bg-[var(--border)]/20"
        >
          Hide All
        </button>
        <span className="text-[var(--border)] mx-1">|</span>
        {filteredLines.map((line) => {
          const colors = line.lineType === "readout" ? READOUT_COLORS : DRIVE_COLORS;
          const color = colors[line.qubit % colors.length];
          const isVisible = visibleLines.has(line.id);
          return (
            <button
              key={line.id}
              onClick={() => toggleLine(line.id)}
              className={`px-2 py-1 rounded text-[10px] border-2 transition-all font-medium ${
                isVisible ? "text-black" : "bg-transparent"
              }`}
              style={{
                backgroundColor: isVisible ? color : "transparent",
                borderColor: color,
                color: isVisible ? "#000" : color,
              }}
            >
              {line.name}
            </button>
          );
        })}
      </div>

      {/* Legend */}
      <div className="flex items-center gap-4 mb-3 text-[10px] text-[var(--muted)]">
        <span className="flex items-center gap-1">
          <span className="inline-block w-4 h-0.5 bg-current"></span> I (In-phase)
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block w-4 h-0.5 border-t-2 border-dashed" style={{ borderColor: Q_COLOR }}></span>
          <span style={{ color: Q_COLOR }}>Q (Quadrature)</span>
        </span>
      </div>
    </>
  );
};

export default WaveformControls;
