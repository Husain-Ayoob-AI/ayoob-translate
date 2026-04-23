/** Common metrics used across test-suite stages. */

export interface PrecisionResult {
  total: number;
  hits: Map<number, number>;
  fractions: Map<number, number>;
  rows: string[];
}

export function cosine(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let k = 0; k < a.length; k++) s += a[k] * b[k];
  return s;
}

export function pct(x: number, digits = 0): string {
  return `${(x * 100).toFixed(digits)}%`;
}

export function pad(s: string, n: number): string {
  return s.padEnd(n);
}

export function scoreTopK<T>(
  queryScores: ReadonlyArray<{ item: T; score: number }>,
  k: number,
): T[] {
  const sorted = [...queryScores].sort((a, b) => b.score - a.score);
  return sorted.slice(0, k).map((x) => x.item);
}
