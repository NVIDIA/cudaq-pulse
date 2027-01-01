// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Small schematic per starter platform: a coupled transmon lattice, a tweezer array, a cat state's two lobes. */
export default function StarterArt({ id }: { id: string }) {
  if (id === "transmons") {
    const nodes = [0, 1, 2].flatMap(row => [0, 1, 2].map(column => [40 + column * 60, 22 + row * 30] as const));
    return <svg viewBox="0 0 240 104" className="pl-starter__art" aria-hidden="true">
      {nodes.map(([x, y], index) => <g key={index}>
        {index % 3 < 2 && <line x1={x} y1={y} x2={x + 60} y2={y} className="pl-art-edge" />}
        {index < 6 && <line x1={x} y1={y} x2={x} y2={y + 30} className="pl-art-edge" />}
      </g>)}
      {nodes.map(([x, y], index) => <g key={`q${index}`} className={index === 4 ? "pl-art-hot" : undefined}>
        <rect x={x - 7} y={y - 7} width={14} height={14} rx={3} className="pl-art-node" />
        {index === 4 && <path d={`M${x - 26} ${y} q 4 -9 8 0 t 8 0`} className="pl-art-wave" />}
      </g>)}
    </svg>;
  }
  if (id === "neutral-atoms") {
    const atoms = Array.from({ length: 18 }, (_, index) => [30 + (index % 6) * 36, 24 + Math.floor(index / 6) * 28] as const);
    return <svg viewBox="0 0 240 104" className="pl-starter__art" aria-hidden="true">
      <circle cx={102} cy={52} r={30} className="pl-art-blockade" />
      {atoms.map(([x, y], index) => <g key={index} className={index === 8 || index === 9 ? "pl-art-hot" : undefined}>
        <circle cx={x} cy={y} r={9} className="pl-art-trap" />
        <circle cx={x} cy={y} r={index % 5 === 3 ? 0 : 3.6} className="pl-art-atom" />
      </g>)}
    </svg>;
  }
  if (id === "cat-qubits") {
    return <svg viewBox="0 0 240 104" className="pl-starter__art" aria-hidden="true">
      <line x1={20} y1={52} x2={220} y2={52} className="pl-art-edge" />
      <line x1={120} y1={10} x2={120} y2={94} className="pl-art-edge" />
      {[1, 0.66, 0.36].map(scale => <g key={scale}>
        <ellipse cx={72} cy={52} rx={34 * scale} ry={26 * scale} className="pl-art-lobe" />
        <ellipse cx={168} cy={52} rx={34 * scale} ry={26 * scale} className="pl-art-lobe" />
      </g>)}
      {[-2, -1, 0, 1, 2].map(index => <line key={index} x1={120 + index * 7} y1={36} x2={120 + index * 7} y2={68}
        className={index % 2 ? "pl-art-fringe is-negative" : "pl-art-fringe"} />)}
    </svg>;
  }
  return <svg viewBox="0 0 240 104" className="pl-starter__art" aria-hidden="true">
    <path d="M10 52c25 0 25-30 50-30s25 60 50 60 25-60 50-60 25 30 50 30" className="pl-art-wave" />
  </svg>;
}
