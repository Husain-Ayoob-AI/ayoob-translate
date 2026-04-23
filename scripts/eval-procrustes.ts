/**
 * Offline Procrustes evaluation on MUSE bilingual dictionaries.
 *
 * Day-3 revision: adds identity-prior (regularised) Procrustes and
 * compares it head-to-head with unregularised Procrustes and the raw
 * multilingual-e5 baseline across realistic anchor counts.
 *
 * The product target is tens of anchors, so the goal is an online mapping
 * that (a) NEVER regresses below baseline at small N and (b) overtakes
 * baseline as N grows.
 *
 * Run:  npx tsx scripts/eval-procrustes.ts
 */
import fs from "node:fs/promises";
import path from "node:path";
import { performance } from "node:perf_hooks";

import { loadTextEmbedder, E5_PASSAGE_PREFIX } from "../src/ml/text-embedding";
import {
  fitProcrustes,
  identityMapping,
  applyMapping,
  defaultLambdaSchedule,
  topK,
  type AnchorPair,
  type Mapping,
} from "../src/ml/procrustes";

const MUSE_BASE = "https://dl.fbaipublicfiles.com/arrival/dictionaries";
const CACHE_DIR = path.resolve(".cache/muse");
const EMBED_DIM = 384; // multilingual-e5-small

interface Pair {
  src: string;
  tgt: string;
}

interface LangPairConfig {
  src: string;
  tgt: string;
  label: string;
}

const PAIRS: readonly LangPairConfig[] = [
  { src: "en", tgt: "es", label: "English → Spanish (same script)" },
  { src: "en", tgt: "ar", label: "English → Arabic (script change)" },
  { src: "en", tgt: "zh", label: "English → Chinese (typologically distant)" },
];

const ANCHOR_COUNTS = [10, 50, 100, 200, 500, 1000] as const;

type Method =
  | { kind: "baseline" }
  | { kind: "unregularised" }
  | { kind: "regularised"; lambda: number; label: string }
  | { kind: "annealed"; label: string };

/** The head-to-head methods, evaluated at every anchor count. */
const METHODS: readonly Method[] = [
  { kind: "unregularised" },
  { kind: "regularised", lambda: EMBED_DIM, label: "ridge·λ=dim" },
  { kind: "annealed", label: "annealed·λ(N)" },
];

async function ensureCacheDir(): Promise<void> {
  await fs.mkdir(CACHE_DIR, { recursive: true });
}

async function fetchDict(
  src: string,
  tgt: string,
  suffix: string,
): Promise<string> {
  await ensureCacheDir();
  const filename = `${src}-${tgt}.${suffix}.txt`;
  const cached = path.join(CACHE_DIR, filename);
  try {
    return await fs.readFile(cached, "utf8");
  } catch {
    // fall through
  }
  const url = `${MUSE_BASE}/${filename}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download failed ${url}: ${res.status}`);
  const text = await res.text();
  await fs.writeFile(cached, text, "utf8");
  return text;
}

function parsePairs(text: string): Pair[] {
  const out: Pair[] = [];
  for (const line of text.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const parts = trimmed.split(/\s+/);
    if (parts.length >= 2) out.push({ src: parts[0], tgt: parts[1] });
  }
  return out;
}

function sampleAnchors(pairs: readonly Pair[], n: number): Pair[] {
  const seen = new Set<string>();
  const out: Pair[] = [];
  for (const p of pairs) {
    if (seen.has(p.src)) continue;
    seen.add(p.src);
    out.push(p);
    if (out.length >= n) break;
  }
  return out;
}

async function embedBatch(
  embedder: Awaited<ReturnType<typeof loadTextEmbedder>>,
  texts: readonly string[],
  label: string,
): Promise<Map<string, Float32Array>> {
  const unique = Array.from(new Set(texts));
  const t0 = performance.now();
  const vecs = await embedder.embed(unique);
  const t1 = performance.now();
  console.log(
    `    embedded ${unique.length} ${label} in ${((t1 - t0) / 1000).toFixed(1)}s`,
  );
  const map = new Map<string, Float32Array>();
  unique.forEach((t, i) => map.set(t, vecs[i]));
  return map;
}

function dedupSourceGoldSet(pairs: readonly Pair[]): Map<string, Set<string>> {
  const gold = new Map<string, Set<string>>();
  for (const p of pairs) {
    if (!gold.has(p.src)) gold.set(p.src, new Set());
    gold.get(p.src)!.add(p.tgt);
  }
  return gold;
}

function precisionAtK(
  testSrcs: readonly string[],
  gold: Map<string, Set<string>>,
  srcVecs: Map<string, Float32Array>,
  tgtWords: readonly string[],
  tgtPool: readonly Float32Array[],
  mapping: Mapping,
  ks: readonly number[],
): Map<number, number> {
  const hits = new Map<number, number>(ks.map((k) => [k, 0]));
  let total = 0;

  for (const src of testSrcs) {
    const vec = srcVecs.get(src);
    const truthSet = gold.get(src);
    if (!vec || !truthSet || truthSet.size === 0) continue;

    const projected = applyMapping(mapping, vec);
    const maxK = Math.max(...ks);
    const idxs = topK(projected, tgtPool, maxK);
    const ranked = idxs.map((i) => tgtWords[i]);
    for (const k of ks) {
      if (ranked.slice(0, k).some((w) => truthSet.has(w))) {
        hits.set(k, (hits.get(k) ?? 0) + 1);
      }
    }
    total++;
  }

  const result = new Map<number, number>();
  for (const k of ks)
    result.set(k, total === 0 ? 0 : (hits.get(k) ?? 0) / total);
  return result;
}

function fitMapping(
  method: Method,
  anchors: readonly AnchorPair[],
  dim: number,
): Mapping {
  switch (method.kind) {
    case "baseline":
      return identityMapping(dim);
    case "unregularised":
      return fitProcrustes(anchors);
    case "regularised":
      return fitProcrustes(anchors, { identityPriorWeight: method.lambda });
    case "annealed":
      return fitProcrustes(anchors, {
        identityPriorWeight: defaultLambdaSchedule(anchors.length, dim),
      });
  }
}

function methodLabel(m: Method): string {
  if (m.kind === "baseline") return "baseline";
  if (m.kind === "unregularised") return "unreg";
  return m.label;
}

async function evalPair(cfg: LangPairConfig): Promise<void> {
  console.log(`\n══ ${cfg.label} ══`);
  const trainText = await fetchDict(cfg.src, cfg.tgt, "0-5000");
  const testText = await fetchDict(cfg.src, cfg.tgt, "5000-6500");
  const trainPairs = parsePairs(trainText);
  const testPairs = parsePairs(testText);
  console.log(
    `  train pairs: ${trainPairs.length}, test pairs: ${testPairs.length}`,
  );

  const embedder = await loadTextEmbedder();
  const trainAnchors = sampleAnchors(trainPairs, Math.max(...ANCHOR_COUNTS));
  const testSrcUnique = Array.from(new Set(testPairs.map((p) => p.src)));
  const tgtPoolWords = Array.from(
    new Set([
      ...trainPairs.map((p) => p.tgt),
      ...testPairs.map((p) => p.tgt),
    ]),
  );

  const srcVecs = await embedBatch(
    embedder,
    [...trainAnchors.map((p) => p.src), ...testSrcUnique],
    `${cfg.src} words`,
  );
  const tgtVecs = await embedBatch(embedder, tgtPoolWords, `${cfg.tgt} words`);
  const tgtPool = tgtPoolWords.map((w) => tgtVecs.get(w)!);
  const gold = dedupSourceGoldSet(testPairs);
  const dim = srcVecs.values().next().value!.length;

  // Baseline once.
  const basePrec = precisionAtK(
    testSrcUnique,
    gold,
    srcVecs,
    tgtPoolWords,
    tgtPool,
    identityMapping(dim),
    [1, 5, 10],
  );
  const basP1 = basePrec.get(1)! * 100;
  const basP5 = basePrec.get(5)! * 100;
  const basP10 = basePrec.get(10)! * 100;
  console.log(
    `  baseline            P@1=${basP1.toFixed(1)}%  P@5=${basP5.toFixed(1)}%  P@10=${basP10.toFixed(1)}%`,
  );

  // Header for method comparison table.
  const pad = (s: string, n: number) => s.padEnd(n);
  console.log(
    `  ${pad("N", 5)}${pad("method", 14)}${pad("P@1", 9)}${pad("P@5", 9)}${pad("P@10", 9)}ΔP@1 vs base`,
  );

  for (const n of ANCHOR_COUNTS) {
    const sampled = trainAnchors.slice(0, n);
    const anchorPairs: AnchorPair[] = sampled
      .map((p) => {
        const x = srcVecs.get(p.src);
        const y = tgtVecs.get(p.tgt);
        return x && y ? { x, y } : null;
      })
      .filter((v): v is AnchorPair => v !== null);
    if (anchorPairs.length < 2) continue;

    for (const method of METHODS) {
      const mapping = fitMapping(method, anchorPairs, dim);
      const prec = precisionAtK(
        testSrcUnique,
        gold,
        srcVecs,
        tgtPoolWords,
        tgtPool,
        mapping,
        [1, 5, 10],
      );
      const p1 = prec.get(1)! * 100;
      const p5 = prec.get(5)! * 100;
      const p10 = prec.get(10)! * 100;
      const delta = p1 - basP1;
      const deltaStr = `${delta >= 0 ? "+" : ""}${delta.toFixed(1)}pp`;
      console.log(
        `  ${pad(String(anchorPairs.length), 5)}${pad(methodLabel(method), 14)}` +
          `${pad(p1.toFixed(1) + "%", 9)}${pad(p5.toFixed(1) + "%", 9)}` +
          `${pad(p10.toFixed(1) + "%", 9)}${deltaStr}`,
      );
    }
  }
}

async function main(): Promise<void> {
  console.log("Ayoob Translate · Procrustes eval on MUSE (Day 3)");
  console.log(`model: Xenova/multilingual-e5-small (q8 ONNX)`);
  console.log(`passage prefix: "${E5_PASSAGE_PREFIX.trim()}"`);
  console.log(
    `methods: ${["baseline", ...METHODS.map(methodLabel)].join(" · ")}`,
  );
  for (const cfg of PAIRS) {
    try {
      await evalPair(cfg);
    } catch (err) {
      console.error(`  FAILED ${cfg.label}:`, err);
    }
  }
  console.log("\nDone.");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
