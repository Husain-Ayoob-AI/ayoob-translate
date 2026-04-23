/**
 * Eval Procrustes on captions that are co-referenced by shared images.
 *
 * Day 4a — sanity-check that the Day 3 finding (ridge Procrustes beats
 * unregularised at low N, never regresses below baseline) generalises from
 * clean MUSE word pairs to the messy phrase-level pairs that an image-
 * grounded anchor flow will actually produce.
 *
 * Dataset: XM3600 (Thapliyal et al. 2022) — 3600 Open-Images-sourced images,
 * human-written captions in 36 languages. For each image we take the first
 * English caption and the first target-language caption and treat that as a
 * single anchor pair (image itself isn't embedded here; it is the reason the
 * two captions co-occur).
 *
 *    download: https://google.github.io/crossmodal-3600/web-data/captions.zip
 *    licence: CC BY 4.0
 *
 * Run:  npx tsx scripts/eval-image-coref.ts
 */
import fs from "node:fs/promises";
import path from "node:path";
import { performance } from "node:perf_hooks";

import { loadTextEmbedder, E5_PASSAGE_PREFIX } from "../src/ml/text-embedding";
import {
  fitProcrustes,
  identityMapping,
  applyMapping,
  topK,
  type AnchorPair,
  type Mapping,
} from "../src/ml/procrustes";

const CAPTIONS_PATH = path.resolve(".cache/xm3600/captions.jsonl");
const EMBED_DIM = 384;

interface Xm3600Row {
  "image/key": string;
  "image/locale"?: string;
  [lang: string]:
    | string
    | undefined
    | { caption: string[]; "caption/tokenized"?: string[] };
}

interface CaptionPair {
  imageKey: string;
  en: string;
  tgt: string;
}

interface LangPair {
  code: string;
  label: string;
}

const PAIRS: readonly LangPair[] = [
  { code: "es", label: "English → Spanish (same script)" },
  { code: "ar", label: "English → Arabic (script change)" },
  { code: "zh", label: "English → Chinese (typologically distant)" },
];

const ANCHOR_COUNTS = [10, 50, 100, 200, 500, 1000] as const;

type Method =
  | { kind: "baseline" }
  | { kind: "unregularised" }
  | { kind: "regularised"; lambda: number; label: string };

const METHODS: readonly Method[] = [
  { kind: "unregularised" },
  { kind: "regularised", lambda: EMBED_DIM, label: "ridge·λ=dim" },
];

async function loadRows(): Promise<Xm3600Row[]> {
  const text = await fs.readFile(CAPTIONS_PATH, "utf8");
  const rows: Xm3600Row[] = [];
  for (const line of text.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    rows.push(JSON.parse(trimmed) as Xm3600Row);
  }
  return rows;
}

function firstCaption(row: Xm3600Row, lang: string): string | null {
  const entry = row[lang];
  if (!entry || typeof entry === "string") return null;
  const caps = entry.caption;
  return caps && caps.length > 0 ? caps[0] : null;
}

function buildPairs(rows: readonly Xm3600Row[], tgt: string): CaptionPair[] {
  const out: CaptionPair[] = [];
  for (const row of rows) {
    const en = firstCaption(row, "en");
    const t = firstCaption(row, tgt);
    if (en && t) {
      out.push({ imageKey: row["image/key"], en: en.trim(), tgt: t.trim() });
    }
  }
  return out;
}

/** Deterministic 80/20 split by image-key hash. */
function splitPairs(
  pairs: readonly CaptionPair[],
): { train: CaptionPair[]; test: CaptionPair[] } {
  const train: CaptionPair[] = [];
  const test: CaptionPair[] = [];
  for (const p of pairs) {
    let h = 0;
    for (let i = 0; i < p.imageKey.length; i++) {
      h = (h * 31 + p.imageKey.charCodeAt(i)) | 0;
    }
    if ((h & 0xf) < 3) test.push(p);
    else train.push(p);
  }
  return { train, test };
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

function precisionAtK(
  testPairs: readonly CaptionPair[],
  enVecs: Map<string, Float32Array>,
  tgtWords: readonly string[],
  tgtPool: readonly Float32Array[],
  tgtIndex: Map<string, number>,
  mapping: Mapping,
  ks: readonly number[],
): Map<number, number> {
  const hits = new Map<number, number>(ks.map((k) => [k, 0]));
  let total = 0;
  const maxK = Math.max(...ks);

  for (const p of testPairs) {
    const enVec = enVecs.get(p.en);
    const truthIdx = tgtIndex.get(p.tgt);
    if (!enVec || truthIdx === undefined) continue;

    const projected = applyMapping(mapping, enVec);
    const ranked = topK(projected, tgtPool, maxK);
    for (const k of ks) {
      if (ranked.slice(0, k).includes(truthIdx)) {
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
  }
}

function methodLabel(m: Method): string {
  if (m.kind === "baseline") return "baseline";
  if (m.kind === "unregularised") return "unreg";
  return m.label;
}

async function evalPair(
  cfg: LangPair,
  rows: readonly Xm3600Row[],
): Promise<void> {
  console.log(`\n══ ${cfg.label} ══`);
  const pairs = buildPairs(rows, cfg.code);
  console.log(`  pairs with both captions: ${pairs.length}`);
  if (pairs.length < 100) {
    console.log(`  skipping — insufficient coverage`);
    return;
  }
  const { train, test } = splitPairs(pairs);
  console.log(`  train: ${train.length}, test: ${test.length}`);

  const embedder = await loadTextEmbedder();

  // Unique strings on each side (duplicates across images exist).
  const enStrings = Array.from(new Set(pairs.map((p) => p.en)));
  const tgtStrings = Array.from(new Set(pairs.map((p) => p.tgt)));

  const enVecs = await embedBatch(embedder, enStrings, `en captions`);
  const tgtVecs = await embedBatch(embedder, tgtStrings, `${cfg.code} captions`);

  const tgtPool = tgtStrings.map((s) => tgtVecs.get(s)!);
  const tgtIndex = new Map(tgtStrings.map((s, i) => [s, i]));
  const dim = enVecs.values().next().value!.length;

  // Baseline: identity mapping.
  const basePrec = precisionAtK(
    test,
    enVecs,
    tgtStrings,
    tgtPool,
    tgtIndex,
    identityMapping(dim),
    [1, 5, 10],
  );
  const basP1 = basePrec.get(1)! * 100;
  const basP5 = basePrec.get(5)! * 100;
  const basP10 = basePrec.get(10)! * 100;
  console.log(
    `  baseline          P@1=${basP1.toFixed(1)}%  P@5=${basP5.toFixed(1)}%  P@10=${basP10.toFixed(1)}%`,
  );

  const pad = (s: string, n: number) => s.padEnd(n);
  console.log(
    `  ${pad("N", 5)}${pad("method", 14)}${pad("P@1", 9)}${pad("P@5", 9)}${pad("P@10", 9)}ΔP@1`,
  );

  for (const n of ANCHOR_COUNTS) {
    const sampled = train.slice(0, n);
    const anchorPairs: AnchorPair[] = sampled
      .map((p) => {
        const x = enVecs.get(p.en);
        const y = tgtVecs.get(p.tgt);
        return x && y ? { x, y } : null;
      })
      .filter((v): v is AnchorPair => v !== null);
    if (anchorPairs.length < 2) continue;

    for (const method of METHODS) {
      const mapping = fitMapping(method, anchorPairs, dim);
      const prec = precisionAtK(
        test,
        enVecs,
        tgtStrings,
        tgtPool,
        tgtIndex,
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
  console.log("Ayoob Translate · Procrustes eval on XM3600 captions (Day 4a)");
  console.log(`model: Xenova/multilingual-e5-small (q8 ONNX)`);
  console.log(`passage prefix: "${E5_PASSAGE_PREFIX.trim()}"`);
  console.log(`methods: baseline · unreg · ridge·λ=dim`);

  const rows = await loadRows();
  console.log(`loaded XM3600 rows: ${rows.length}`);

  for (const cfg of PAIRS) {
    try {
      await evalPair(cfg, rows);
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
