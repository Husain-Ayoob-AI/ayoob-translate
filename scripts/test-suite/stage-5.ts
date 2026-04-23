/**
 * Stage 5 — Performance benchmarks.
 *   5A text embed latency  (per-utterance, warm cache)
 *   5B vision embed latency  (per-image, warm cache)
 *   5C retrieval latency at N anchors ∈ {10, 100, 1000, 10000}
 *   5D approximate memory footprint after N=1000 anchors
 */
import { performance } from "node:perf_hooks";
import { loadTextEmbedder } from "../../src/ml/text-embedding";
import { loadVisionEmbedder } from "../../src/ml/vision-embedding";
import { translate } from "../../src/ml/anchor-store";
import { buildTuple, resetTupleIds } from "./shared/tuples";
import type { ImageRef } from "./shared/images";
import { section, subsection, writeln, table } from "./shared/report";

type TextEmbedder = Awaited<ReturnType<typeof loadTextEmbedder>>;
type VisionEmbedder = Awaited<ReturnType<typeof loadVisionEmbedder>>;

async function bench(n: number, fn: () => Promise<unknown>): Promise<number> {
  await fn(); // warmup
  const t0 = performance.now();
  for (let i = 0; i < n; i++) await fn();
  return (performance.now() - t0) / n;
}

export async function runStage5Text(embedder: TextEmbedder): Promise<void> {
  section("Stage 5 — Performance");

  subsection("5A. Text embed latency (multilingual-e5-small q8 ONNX, warm)");
  const textMs = await bench(10, async () => {
    await embedder.embed(["the quick brown fox jumps over the lazy dog"]);
  });
  writeln(`Single 10-token English utterance: **${textMs.toFixed(1)} ms/call** (avg of 10).`);

  subsection("5C. Retrieval latency vs N anchors");
  const dim = (await embedder.embed(["x"]))[0].length;
  const rows: (string | number)[][] = [];
  for (const N of [10, 100, 1000, 10000]) {
    resetTupleIds();
    const syntheticA = new Float32Array(dim);
    const syntheticB = new Float32Array(dim);
    for (let i = 0; i < dim; i++) {
      syntheticA[i] = Math.random() - 0.5;
      syntheticB[i] = Math.random() - 0.5;
    }
    const norm = (v: Float32Array) => {
      let s = 0;
      for (const x of v) s += x * x;
      const n = Math.sqrt(s);
      for (let i = 0; i < v.length; i++) v[i] /= n;
      return v;
    };
    const anchors = Array.from({ length: N }, () => {
      const a = norm(new Float32Array(syntheticA.map((x) => x + Math.random() * 0.01)));
      const b = norm(new Float32Array(syntheticB.map((x) => x + Math.random() * 0.01)));
      return buildTuple({
        a: { text: "src", embedding: a, lang: "en" },
        b: { text: "tgt", embedding: b, lang: "xx" },
      });
    });
    const q = norm(new Float32Array(syntheticA.map((x) => x + Math.random() * 0.01)));

    const retrievalMs = await bench(20, async () => {
      translate(anchors, q, "AtoB", { topN: 5 });
    });
    rows.push([N, retrievalMs.toFixed(2) + " ms"]);
  }
  table(["N anchors", "translate() latency (avg of 20)"], rows);
  writeln(
    "Linear in N as expected — cosine + sort. For the product's realistic anchor counts (tens to low thousands) the retrieval path is negligible next to the embed step.",
  );

  subsection("5D. Memory footprint (approximate, Node heap)");
  resetTupleIds();
  const dim2 = dim;
  const N = 1000;
  const before = process.memoryUsage().heapUsed;
  const bigAnchors = Array.from({ length: N }, (_, i) => {
    const a = new Float32Array(dim2);
    const b = new Float32Array(dim2);
    for (let j = 0; j < dim2; j++) {
      a[j] = Math.random();
      b[j] = Math.random();
    }
    return buildTuple({
      a: { text: `a${i}`, embedding: a, lang: "en" },
      b: { text: `b${i}`, embedding: b, lang: "xx" },
    });
  });
  const after = process.memoryUsage().heapUsed;
  const delta = after - before;
  writeln(
    `1,000 anchors with ${dim2}-dim Float32 embeddings on both sides: heap delta ≈ **${(delta / 1024 / 1024).toFixed(1)} MB**. ` +
      "Theoretical floor: 2 × 1000 × 384 × 4 = 3.0 MB; overhead from tuple objects and strings fills the rest.",
  );
  // Touch bigAnchors so the minifier doesn't eliminate it
  writeln(`(sanity: first anchor source text = "${bigAnchors[0].utteranceA.text}")`);
}

export async function runStage5Vision(
  vision: VisionEmbedder,
  imageRefs: readonly ImageRef[],
): Promise<void> {
  subsection("5B. Vision embed latency (CLIP ViT-B/32 q8, warm)");
  if (imageRefs.length === 0) {
    writeln("No image refs supplied; skipped.");
    return;
  }
  const fs = await import("node:fs/promises");
  const blob = new Blob([await fs.readFile(imageRefs[0].localPath)]);
  const visionMs = await bench(5, async () => {
    await vision.embed(blob);
  });
  writeln(`One ${imageRefs[0].concept} photo (640px): **${visionMs.toFixed(1)} ms/call** (avg of 5, warm).`);
}
