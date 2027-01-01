// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const number = (value: unknown) => typeof value === "number" && Number.isFinite(value) ? value : undefined;
const ns = (value: number) => `${Number(value.toPrecision(4))} ns`;

export default function DacSampleGrid({ fields }: { fields: Record<string, unknown> }) {
  const rate = number(fields.rate_ghz);
  const grid = Math.max(1, Math.round(number(fields.grid_samples) ?? 1));
  const minimum = Math.max(0, Math.round(number(fields.min_samples) ?? 0));
  const count = Math.min(64, Math.max(16, grid * 4, minimum + grid));
  const pitch = 8;
  const width = count * pitch;
  const timed = rate !== undefined && rate > 0;
  const step = timed ? ns(grid / rate) : "—";
  const shortest = timed ? ns(minimum / rate) : "—";
  return <figure className="control-dac sm:col-span-full">
    <svg className="control-dac__ruler" viewBox={`-8 0 ${width + 16} 36`} role="img"
      aria-label={`DAC sample grid: ${grid} ${grid === 1 ? "sample" : "samples"} per grid step, minimum ${minimum} ${minimum === 1 ? "sample" : "samples"}`}>
      {minimum > 0 && <rect className="control-dac__minimum" x={0} y={4} width={Math.min(minimum, count) * pitch} height={20} rx={2} />}
      <line className="control-dac__axis" x1={0} x2={width} y1={24} y2={24} />
      {Array.from({ length: count + 1 }, (_, index) => {
        const major = index % grid === 0;
        return <line key={index} className={major ? "control-dac__tick control-dac__tick--grid" : "control-dac__tick"}
          x1={index * pitch} x2={index * pitch} y1={major ? 10 : 17} y2={24} />;
      })}
      {Array.from({ length: Math.floor(count / grid) + 1 }, (_, index) => index * grid).filter((_, index, all) =>
        all.length <= 9 || index % Math.ceil(all.length / 8) === 0).map(sample =>
        <text key={sample} className="control-dac__label" x={sample * pitch} y={33}>{sample}</text>)}
    </svg>
    <figcaption className="control-dac__readouts">
      <span>Grid step <span className="control-dac__formula">= {grid} / {rate ?? "—"} GHz =</span> <b>{step}</b></span>
      <span>Minimum pulse <span className="control-dac__formula">= {minimum} / {rate ?? "—"} GHz =</span> <b>{shortest}</b></span>
    </figcaption>
  </figure>;
}
