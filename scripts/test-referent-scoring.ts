/**
 * Sanity test for Day 4d referent-in-the-math wiring.
 *
 * The headless browser's canvas.captureStream didn't actually vary frames
 * between scene changes, so the in-preview "top candidate follows the
 * referent" test produced identical embeddings and couldn't demonstrate
 * disambiguation. This script bypasses the camera and drives translate()
 * directly with crafted unit-vector referents, proving the scoring math
 * routes correctly.
 *
 * Run:  npx tsx scripts/test-referent-scoring.ts
 *
 * Expected output: given three homograph anchors whose text embeddings are
 * nearly-identical (all "square" in different colours), the top candidate
 * under a text-only query is arbitrary; under a matching referent the top
 * candidate flips to the anchor whose referent vector matches.
 */
import {
  translate,
  confirmText,
  createKnownUtterance,
  defaultProvenance,
  type AnchorTuple,
} from "../src/ml/anchor-store";
import { charNgramEmbed } from "../src/ml/char-embedding";

const TEXT_DIM = 384;
const REF_DIM = 512;

function l2(v: Float32Array): Float32Array {
  let n = 0;
  for (const x of v) n += x * x;
  const k = Math.sqrt(n);
  if (k === 0) return v;
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / k;
  return out;
}

/** Text embedding: a shared "square" base plus a tiny colour-specific jitter. */
function textEmbed(color: "red" | "green" | "blue"): Float32Array {
  const v = new Float32Array(TEXT_DIM);
  // shared component
  for (let i = 0; i < TEXT_DIM; i++) v[i] = Math.sin(i * 0.1);
  // tiny colour-specific perturbation on a few dims
  const offset = { red: 0, green: 10, blue: 20 }[color];
  for (let i = 0; i < 3; i++) v[offset + i] += 0.05;
  return l2(v);
}

/** Referent embedding: strongly colour-distinct. */
function refEmbed(color: "red" | "green" | "blue"): Float32Array {
  const v = new Float32Array(REF_DIM);
  const axis = { red: 0, green: 100, blue: 200 }[color];
  v[axis] = 1; // one-hot per colour in a distinct region
  // some shared background
  for (let i = 300; i < 310; i++) v[i] = 0.1;
  return l2(v);
}

const anchors: AnchorTuple[] = (["red", "green", "blue"] as const).map(
  (color, i) => {
    const aText = `${color} square`;
    const bText = `cuadrado ${color === "red" ? "rojo" : color === "green" ? "verde" : "azul"}`;
    return {
      id: `${i}`,
      utteranceA: createKnownUtterance({
        text: confirmText(aText),
        embedding: textEmbed(color),
        charEmbedding: charNgramEmbed(aText),
        audioEmbedding: null,
        lang: "en",
        provenance: defaultProvenance("text"),
      }),
      utteranceB: createKnownUtterance({
        text: confirmText(bText),
        embedding: textEmbed(color),
        charEmbedding: charNgramEmbed(bText),
        audioEmbedding: null,
        lang: "es",
        provenance: defaultProvenance("text"),
      }),
      referent: {
        embeddings: [refEmbed(color)],
        thumbnailDataUrls: [""],
        modality: "vision",
      },
      createdAt: Date.now() + i,
    };
  },
);

function topLine(candidates: { text: string; score: number; textScore: number; referentScore: number | null }[]): string {
  return candidates
    .map(
      (c) =>
        `${c.text.padEnd(16)} text=${(c.textScore * 100).toFixed(1)}  ref=${
          c.referentScore === null ? "—" : (c.referentScore * 100).toFixed(1)
        }  score=${(c.score * 100).toFixed(1)}`,
    )
    .join("\n      ");
}

console.log("Ayoob Translate · Day 4d referent scoring sanity test\n");

// Query: a generic "square" vector somewhere between the three.
const queryText = (() => {
  const v = new Float32Array(TEXT_DIM);
  for (let i = 0; i < TEXT_DIM; i++) v[i] = Math.sin(i * 0.1);
  return l2(v);
})();

// (1) No query referent — pure text-space retrieval.
const a = translate(anchors, queryText, "AtoB");
console.log("── Query 'square' · no referent ──");
console.log("   usedReferent:", a.usedReferent);
console.log("   top candidate:", a.candidates[0].text);
console.log("      " + topLine(a.candidates));

// (2–4) Same text query, each referent.
for (const color of ["red", "green", "blue"] as const) {
  const res = translate(anchors, queryText, "AtoB", {
    queryReferent: refEmbed(color),
  });
  console.log(`\n── Query 'square' · referent=${color} ──`);
  console.log("   usedReferent:", res.usedReferent);
  console.log("   top candidate:", res.candidates[0].text);
  console.log("      " + topLine(res.candidates));
}
