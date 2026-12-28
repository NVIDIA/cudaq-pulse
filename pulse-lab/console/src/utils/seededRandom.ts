export function createSeededRandom(seed: number) {
  let s = seed;
  return () => {
    s = (s * 1664525 + 1013904223) & 0xffffffff;
    return (s >>> 0) / 0xffffffff;
  };
}

export function seededJitter(value: number, range: number, rng: () => number): number {
  return Math.max(0, value + (rng() - 0.5) * range);
}
