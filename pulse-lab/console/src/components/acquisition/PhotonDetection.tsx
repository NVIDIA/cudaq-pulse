import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import { usePageVisible } from "../../hooks/usePageVisible";
import LearnButton from "../common/LearnButton";
import { EXP_PHOTON_ARRIVALS, EXP_HOM_DIP, EXP_G2 } from "../../data/experimentData";
import {
  BarChart, Bar, LineChart, Line,
  XAxis, YAxis, ResponsiveContainer, Tooltip, ReferenceLine,
} from "recharts";

const TICK_MS = 200;
const TICK_SCALE = 0.15;
const BLEND_ALPHA = 0.02;
const HOM_CMAX = Math.max(...EXP_HOM_DIP.coincidences);

function makeHomNoise(): number[] {
  return EXP_HOM_DIP.coincidences.map(
    () => HOM_CMAX + (Math.random() - 0.5) * HOM_CMAX * 0.3
  );
}

function makeG2Noise(): number[] {
  return EXP_G2.g2.map(() => 1.0 + (Math.random() - 0.5) * 0.4);
}

const PhotonDetection = () => {
  const [isStreaming, setIsStreaming] = useState(true);
  const [tick, setTick] = useState(0);
  const visible = usePageVisible();

  const arrivalRef = useRef<number[]>(
    new Array(EXP_PHOTON_ARRIVALS.counts.length).fill(0)
  );
  const homRef = useRef<number[]>(makeHomNoise());
  const g2Ref = useRef<number[]>(makeG2Noise());
  const tickRef = useRef(0);

  const reset = useCallback(() => {
    arrivalRef.current = new Array(EXP_PHOTON_ARRIVALS.counts.length).fill(0);
    homRef.current = makeHomNoise();
    g2Ref.current = makeG2Noise();
    tickRef.current = 0;
    setTick(0);
  }, []);

  useEffect(() => {
    if (!isStreaming || !visible) return;

    const id = setInterval(() => {
      const t = ++tickRef.current;
      const noiseDecay = 1 / Math.sqrt(t + 1);

      const arr = arrivalRef.current;
      for (let i = 0; i < arr.length; i++) {
        const base = EXP_PHOTON_ARRIVALS.counts[i];
        const delta = Math.round(
          base * TICK_SCALE +
            Math.sqrt(Math.max(base, 0.1)) * (Math.random() - 0.5) * 2
        );
        arr[i] += Math.max(0, delta);
      }

      const hom = homRef.current;
      for (let i = 0; i < hom.length; i++) {
        const target = EXP_HOM_DIP.coincidences[i];
        hom[i] = hom[i] * (1 - BLEND_ALPHA) + target * BLEND_ALPHA;
        hom[i] +=
          (Math.random() - 0.5) * Math.sqrt(Math.abs(target)) * noiseDecay * 4;
      }

      const g2 = g2Ref.current;
      for (let i = 0; i < g2.length; i++) {
        const target = EXP_G2.g2[i];
        g2[i] = g2[i] * (1 - BLEND_ALPHA) + target * BLEND_ALPHA;
        g2[i] += (Math.random() - 0.5) * 0.15 * noiseDecay;
        g2[i] = Math.max(0, g2[i]);
      }

      setTick(t);
    }, TICK_MS);

    return () => clearInterval(id);
  }, [isStreaming, visible]);

  const arrivalData = EXP_PHOTON_ARRIVALS.timeBins.map((t, i) => ({
    time: Math.round(t * 100) / 100,
    counts: arrivalRef.current[i],
  }));

  const homData = EXP_HOM_DIP.delay.map((d, i) => ({
    delay: Math.round(d * 100) / 100,
    coincidences: Math.round(homRef.current[i]),
  }));

  const g2Data = EXP_G2.delay.map((d, i) => ({
    delay: Math.round(d * 100) / 100,
    g2: Math.round(g2Ref.current[i] * 1000) / 1000,
  }));

  const totalCounts = arrivalRef.current.reduce((a, b) => a + b, 0);
  const intTime = tick * TICK_MS / 1000;
  const countRate = intTime > 0 ? totalCounts / intTime : 0;
  const g2Zero = g2Data.find((d) => Math.abs(d.delay) < 0.5)?.g2 ?? 0;
  const homMax = Math.max(...homData.map((d) => d.coincidences), 1);
  const homMin = Math.min(...homData.map((d) => d.coincidences));
  const homVisibility = homMax > 0 ? 1 - homMin / homMax : 0;

  return (
    <Panel title="Photon Detection" synthetic actions={<LearnButton topic="photonic_qubit" />}>
      <div className="flex items-center gap-3 mb-3 text-[10px]">
        <button
          onClick={() => setIsStreaming((s) => !s)}
          className="px-2 py-0.5 rounded border border-[var(--border)] bg-[var(--bg)]
                     hover:border-[var(--accent)] text-[var(--text)] transition-colors"
        >
          {isStreaming ? "⏸ Pause" : "▶ Play"}
        </button>
        <button
          onClick={reset}
          className="px-2 py-0.5 rounded border border-[var(--border)] bg-[var(--bg)]
                     hover:border-[var(--accent)] text-[var(--text)] transition-colors"
        >
          ↺ Reset
        </button>
        <span className="text-[var(--muted)] ml-auto">
          T ={" "}
          <span className="font-mono text-[var(--text)]">
            {intTime.toFixed(1)}s
          </span>
        </span>
        <span className="text-[var(--muted)]">
          <span className="font-mono text-[var(--text)]">
            {totalCounts.toLocaleString()}
          </span>{" "}
          counts
        </span>
        <span className="text-[var(--muted)]">
          <span className="font-mono text-[var(--text)]">
            {Math.round(countRate).toLocaleString()}
          </span>
          /s
        </span>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="space-y-2">
          <div className="text-[10px] text-[var(--muted)] uppercase">
            Photon Arrival Histogram
          </div>
          <div className="h-40 rounded-md border border-[var(--border)] bg-[var(--bg)] p-2">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={arrivalData}>
                <XAxis dataKey="time" tick={{ fontSize: 8 }} />
                <YAxis tick={{ fontSize: 8 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "var(--panel)",
                    border: "1px solid var(--border)",
                    fontSize: "10px",
                  }}
                />
                <Bar dataKey="counts" fill="#76b900" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="text-[10px] text-[var(--muted)]">
            Total: {totalCounts.toLocaleString()} counts
          </div>
        </div>

        <div className="space-y-2">
          <div className="text-[10px] text-[var(--muted)] uppercase">
            Hong-Ou-Mandel Dip
          </div>
          <div className="h-40 rounded-md border border-[var(--border)] bg-[var(--bg)] p-2">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={homData}>
                <XAxis
                  dataKey="delay"
                  tick={{ fontSize: 8 }}
                  label={{ value: "Delay (ps)", position: "bottom", fontSize: 9 }}
                />
                <YAxis tick={{ fontSize: 8 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "var(--panel)",
                    border: "1px solid var(--border)",
                    fontSize: "10px",
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="coincidences"
                  stroke="#00d4ff"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="text-[10px] text-[var(--muted)]">
            Visibility:{" "}
            <span className="font-mono text-[var(--accent)]">
              {(homVisibility * 100).toFixed(1)}%
            </span>
          </div>
        </div>

        <div className="space-y-2">
          <div className="text-[10px] text-[var(--muted)] uppercase">
            g⁽²⁾ Correlation
          </div>
          <div className="h-40 rounded-md border border-[var(--border)] bg-[var(--bg)] p-2">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={g2Data}>
                <XAxis
                  dataKey="delay"
                  tick={{ fontSize: 8 }}
                  label={{ value: "τ (ns)", position: "bottom", fontSize: 9 }}
                />
                <YAxis tick={{ fontSize: 8 }} domain={[0, 1.5]} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "var(--panel)",
                    border: "1px solid var(--border)",
                    fontSize: "10px",
                  }}
                />
                <ReferenceLine
                  y={1}
                  stroke="rgba(255,255,255,0.3)"
                  strokeDasharray="4 4"
                />
                <Line
                  type="monotone"
                  dataKey="g2"
                  stroke="#f59e0b"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="text-[10px] text-[var(--muted)]">
            g⁽²⁾(0) ={" "}
            <span className="font-mono text-amber-400">
              {g2Zero.toFixed(3)}
            </span>
            {g2Zero < 0.5 && (
              <span className="text-green-400 ml-2">Single-photon source ✓</span>
            )}
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default memo(PhotonDetection);
