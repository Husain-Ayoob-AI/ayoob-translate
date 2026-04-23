/**
 * Orthogonal Procrustes alignment between two embedding spaces.
 *
 * Given anchor pairs (X_i, Y_i) in R^d, find orthogonal W minimising
 *   ||X W - Y||_F
 * The closed-form solution is W = U V^T where USV^T = SVD(X^T Y).
 *
 * See Mikolov et al. 2013 "Exploiting Similarities among Languages" and
 * Artetxe et al. VecMap. This is the baseline satisfying AGENTS.md §2's
 * "orthogonal or near-orthogonal linear transform" requirement.
 *
 * Day 2 uses the ml-matrix CPU path. Day 3+ ports the SVD to a WGSL
 * compute shader under `src/gpu/` (Concept G).
 */
import { Matrix, SingularValueDecomposition } from "ml-matrix";

export interface AnchorPair {
  /** Source-language utterance embedding. */
  x: Float32Array;
  /** Target-language utterance embedding. */
  y: Float32Array;
}

export interface Mapping {
  /** Orthogonal d×d transform. Applied as xW to move source → target space. */
  W: Float32Array;
  dim: number;
  anchorCount: number;
  /** Ratio σ₁/σ_d of the SVD. Well-conditioned maps are near 1. */
  conditionNumber: number;
}

function stackRows(vecs: readonly Float32Array[], dim: number): Matrix {
  const m = new Matrix(vecs.length, dim);
  for (let i = 0; i < vecs.length; i++) {
    const row = vecs[i];
    if (row.length !== dim) {
      throw new Error(`Row ${i} has length ${row.length}, expected ${dim}`);
    }
    for (let j = 0; j < dim; j++) m.set(i, j, row[j]);
  }
  return m;
}

function flattenMatrix(m: Matrix): Float32Array {
  const rows = m.rows;
  const cols = m.columns;
  const out = new Float32Array(rows * cols);
  for (let i = 0; i < rows; i++)
    for (let j = 0; j < cols; j++) out[i * cols + j] = m.get(i, j);
  return out;
}

export interface FitOptions {
  /**
   * Weight λ of "virtual identity anchors." Equivalent to augmenting the
   * cross-correlation matrix with λ·I, as if λ additional (x_i = y_i = e_i)
   * anchors had been observed. Biases the map toward identity.
   *
   * When λ = 0 (default): unregularised orthogonal Procrustes.
   * When λ → ∞: W → I (we fall back to the baseline multilingual embedding).
   *
   * Empirical sweet spot for multilingual-e5-small appears to sit in [N, 2N]
   * at low anchor counts — tune per-model in the Day 3 eval.
   */
  identityPriorWeight?: number;
}

export function fitProcrustes(
  anchors: readonly AnchorPair[],
  opts: FitOptions = {},
): Mapping {
  if (anchors.length < 2) {
    throw new Error(`Need at least 2 anchor pairs, got ${anchors.length}`);
  }
  const lambda = opts.identityPriorWeight ?? 0;
  const dim = anchors[0].x.length;
  const X = stackRows(
    anchors.map((a) => a.x),
    dim,
  );
  const Y = stackRows(
    anchors.map((a) => a.y),
    dim,
  );

  // M = X^T Y  ∈ R^{d×d}
  const M = X.transpose().mmul(Y);
  if (lambda > 0) {
    // Virtual identity anchors: add λ·I to the cross-correlation. This is
    // algebraically equivalent to having observed λ identical (e_i, e_i)
    // pairs on every basis direction.
    for (let i = 0; i < dim; i++) M.set(i, i, M.get(i, i) + lambda);
  }

  const svd = new SingularValueDecomposition(M);
  const U = svd.leftSingularVectors;
  const V = svd.rightSingularVectors;
  const singular = svd.diagonal;

  // W = U V^T
  const W = U.mmul(V.transpose());

  const sigmaMax = singular[0] ?? 1;
  const sigmaMin = singular[singular.length - 1] ?? 1;
  const conditionNumber = sigmaMin > 0 ? sigmaMax / sigmaMin : Infinity;

  return {
    W: flattenMatrix(W),
    dim,
    anchorCount: anchors.length,
    conditionNumber,
  };
}

/**
 * Identity mapping — the baseline / "no alignment" case. Returned whenever
 * the anchor count is below the fit threshold so the system never regresses
 * below the raw multilingual embedding space.
 */
export function identityMapping(dim: number): Mapping {
  const W = new Float32Array(dim * dim);
  for (let i = 0; i < dim; i++) W[i * dim + i] = 1;
  return { W, dim, anchorCount: 0, conditionNumber: 1 };
}

/**
 * Monotonically decaying identity-prior schedule.
 *
 *   λ(N) = dim² / (N + dim)
 *
 * Derivation: λ counts as virtual identity anchors (see fitProcrustes
 * comment). We want λ ≈ dim at N=0 (safety net dominates), λ ≈ dim/2 at
 * N=dim (real data catches up), and λ → 0 as N ≫ dim (real data
 * dominates). The harmonic form `dim²/(N+dim)` satisfies all three
 * endpoints with one free parameter (dim, which we already have).
 *
 * Day-4f MUSE eval picked this over fixed λ=dim — see
 * `docs/eval/procrustes-day4f.md`.
 */
export function defaultLambdaSchedule(n: number, dim: number): number {
  return (dim * dim) / (n + dim);
}

/** Apply the mapping: returns x · W as a new Float32Array of length dim. */
export function applyMapping(mapping: Mapping, x: Float32Array): Float32Array {
  const { W, dim } = mapping;
  if (x.length !== dim) {
    throw new Error(`Vector length ${x.length} != mapping dim ${dim}`);
  }
  const out = new Float32Array(dim);
  for (let j = 0; j < dim; j++) {
    let s = 0;
    for (let i = 0; i < dim; i++) s += x[i] * W[i * dim + j];
    out[j] = s;
  }
  return out;
}

/** L2 normalise in place and return. */
export function l2Normalise(v: Float32Array): Float32Array {
  let sq = 0;
  for (const n of v) sq += n * n;
  const norm = Math.sqrt(sq);
  if (norm === 0) return v;
  for (let i = 0; i < v.length; i++) v[i] /= norm;
  return v;
}

export function cosine(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  const denom = Math.sqrt(aa) * Math.sqrt(bb);
  return denom > 0 ? dot / denom : 0;
}

/**
 * Top-k nearest neighbours by cosine similarity. Returns indices sorted by
 * descending similarity.
 */
export function topK(
  query: Float32Array,
  pool: readonly Float32Array[],
  k: number,
): number[] {
  const scored: Array<{ idx: number; sim: number }> = pool.map((v, idx) => ({
    idx,
    sim: cosine(query, v),
  }));
  scored.sort((a, b) => b.sim - a.sim);
  return scored.slice(0, k).map((s) => s.idx);
}
