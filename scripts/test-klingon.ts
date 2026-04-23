/**
 * Klingon acid test.
 *
 * Klingon (tlhIngan Hol) is a real constructed language with canonical
 * vocabulary and agglutinative morphology. It's exactly the kind of
 * corpus-less language the product claims to bootstrap for: multilingual-
 * e5 has tiny-to-zero training signal on it, canonical words use
 * non-standard capitalisation as phonological markers, and morphemes
 * like `-'a'` (augmentative) and `-mey` (plural) compose with stems.
 *
 * Four batteries:
 *   1. English → Klingon         (regression — known source, new target)
 *   2. English synonyms          (Day-4h semantic generalisation)
 *   3. Novel Klingon w/ shared stem  (Day-6 novel-word decoding)
 *   4. Unrelated Klingon         (confidence / margin gate check)
 *   5. Image-only query          (Stage-3B vision bridge at work)
 *
 * Each battery runs through the actual product `translate()` function.
 * Images come from the same Pexels corpus used in the test suite.
 *
 * Run:  npx tsx scripts/test-klingon.ts
 */
import fs from "node:fs/promises";
import { loadTextEmbedder } from "../src/ml/text-embedding";
import { loadVisionEmbedder } from "../src/ml/vision-embedding";
import {
  translate,
  confirmText,
  createKnownUtterance,
  createUnknownUtterance,
  defaultProvenance,
  type AnchorTuple,
} from "../src/ml/anchor-store";
import { charNgramEmbed } from "../src/ml/char-embedding";
import { fetchCorpus } from "./test-suite/shared/images";

/**
 * Canonical Klingon vocabulary (tlhIngan Hol). Sources: Klingon Dictionary
 * (Marc Okrand, 1985, Paramount), Klingon Language Institute. Capitalisation
 * is phonological, not stylistic — that's how the language is written.
 */
const ANCHORS = [
  { en: "rock", kl: "nagh" },
  { en: "water", kl: "bIQ" },
  { en: "tree", kl: "Sor" },
  { en: "cat", kl: "vIghro'" },
  { en: "dog", kl: "Ha'DIbaH" },
  { en: "fire", kl: "qul" },
  { en: "sun", kl: "jul" },
  { en: "bird", kl: "bo'Degh" },
  { en: "house", kl: "juH" },
  { en: "fish", kl: "ghotI'" },
];

/** English synonyms — not taught, but semantically near a taught anchor. */
const EN_SYNONYMS = [
  { en: "stone", expected: "nagh" },
  { en: "ocean", expected: "bIQ" },
  { en: "forest", expected: "Sor" },
  { en: "kitten", expected: "vIghro'" },
  { en: "puppy", expected: "Ha'DIbaH" },
  { en: "flame", expected: "qul" },
  { en: "star", expected: "jul" },
  { en: "sparrow", expected: "bo'Degh" },
  { en: "home", expected: "juH" },
  { en: "salmon", expected: "ghotI'" },
];

/**
 * Novel Klingon words composed with canonical affixes on taught stems:
 *   -'a'  augmentative (big / great)
 *   -mey  plural (inanimate)
 *   -pu'  plural (animate)
 *   -Hom  diminutive
 *   -wI'  doer/agent
 */
const NOVEL_STEM = [
  { kl: "nagh'a'", expected: "nagh", why: "great rock (boulder)" },
  { kl: "naghmey", expected: "nagh", why: "rocks (pl.)" },
  { kl: "Sor'a'", expected: "Sor", why: "great tree" },
  { kl: "Sormey", expected: "Sor", why: "trees (pl.)" },
  { kl: "juH'a'", expected: "juH", why: "great house / homeland" },
  { kl: "juHmey", expected: "juH", why: "houses" },
  { kl: "bIQ'a'", expected: "bIQ", why: "great water (sea)" },
  { kl: "qulHom", expected: "qul", why: "small fire" },
  { kl: "julwI'", expected: "jul", why: "sun-er (not canonical; morphological)" },
  { kl: "bo'Deghpu'", expected: "bo'Degh", why: "birds (animate pl.)" },
];

/** Real canonical Klingon words for CONCEPTS NOT in the anchor set. Should trigger low-margin elicit. */
const UNRELATED_KL = [
  { kl: "QIp", note: "stupid" },
  { kl: "chuq", note: "distance" },
  { kl: "quv", note: "honor" },
  { kl: "yay", note: "victory" },
  { kl: "batlh", note: "honor (formal)" },
  { kl: "jIH", note: "I, me (pronoun)" },
  { kl: "Dochvetlh", note: "that thing" },
];

function pct(x: number, d = 0): string {
  return `${(x * 100).toFixed(d)}%`;
}
function pad(s: string, n: number): string {
  return s.padEnd(n);
}

type TextEmbedder = Awaited<ReturnType<typeof loadTextEmbedder>>;
type VisionEmbedder = Awaited<ReturnType<typeof loadVisionEmbedder>>;

async function main(): Promise<void> {
  console.log("╭─── Klingon acid test ───╮");
  console.log("│ Real constructed lang, canonical Marc-Okrand vocab.");
  console.log(`│ ${ANCHORS.length} English→Klingon anchors, each with 2 Pexels reference images.`);
  console.log("╰─────────────────────────╯\n");

  const embedder = await loadTextEmbedder();
  const vision = await loadVisionEmbedder();

  // Image corpus
  console.log("fetching Pexels images (10 concepts × 4)…");
  const refs = await fetchCorpus();
  const visionVecs = new Map<string, Float32Array>();
  for (const r of refs) {
    const blob = new Blob([await fs.readFile(r.localPath)]);
    visionVecs.set(r.localPath, await vision.embed(blob));
  }
  console.log(`embedded ${visionVecs.size} images with CLIP ViT-B/32\n`);

  // Text embeddings
  const allText = [
    ...ANCHORS.map((a) => a.en),
    ...ANCHORS.map((a) => a.kl),
    ...EN_SYNONYMS.map((s) => s.en),
    ...NOVEL_STEM.map((n) => n.kl),
    ...UNRELATED_KL.map((u) => u.kl),
  ];
  const uniqueText = Array.from(new Set(allText));
  const embs = await embedder.embed(uniqueText);
  const textVec = new Map<string, Float32Array>();
  uniqueText.forEach((t, i) => textVec.set(t, embs[i]));

  // Build anchors — 2 reference images per concept
  const anchors: AnchorTuple[] = ANCHORS.map((a, i) => {
    const imgs = refs.filter((r) => r.concept === a.en).slice(0, 2);
    return {
      id: `${i}`,
      utteranceA: createKnownUtterance({
        text: confirmText(a.en),
        embedding: textVec.get(a.en)!,
        charEmbedding: charNgramEmbed(a.en),
        audioEmbedding: null,
        lang: "en",
        provenance: defaultProvenance("text"),
      }),
      utteranceB: createUnknownUtterance({
        text: confirmText(a.kl),
        charEmbedding: charNgramEmbed(a.kl),
        audioEmbedding: null,
        lang: "klingon",
        provenance: defaultProvenance("text"),
      }),
      referent: {
        embeddings: imgs.map((r) => visionVecs.get(r.localPath)!),
        thumbnailDataUrls: imgs.map(() => ""),
        modality: "vision",
      },
      createdAt: Date.now() + i,
    };
  });

  // Battery 1: English → Klingon (direct recall)
  console.log("── Battery 1: English → Klingon (direct recall) ──");
  let b1Hit = 0;
  for (const a of ANCHORS) {
    const v = textVec.get(a.en)!;
    const c = charNgramEmbed(a.en);
    const { candidates } = translate(anchors, v, "AtoB", { inputCharEmbedding: c, topN: 1 });
    const ok = candidates[0]?.text === a.kl;
    if (ok) b1Hit++;
    console.log(`  ${pad(a.en, 8)} → ${pad(candidates[0]?.text ?? "—", 10)} ${ok ? "✓" : `(exp ${a.kl})`}`);
  }
  console.log(`  → ${b1Hit}/${ANCHORS.length} (${pct(b1Hit / ANCHORS.length)})\n`);

  // Battery 2: English synonyms → Klingon (Day-4h semantic generalisation)
  console.log("── Battery 2: English synonyms → Klingon (semantic gen.) ──");
  let b2Hit = 0;
  for (const s of EN_SYNONYMS) {
    const v = textVec.get(s.en)!;
    const c = charNgramEmbed(s.en);
    const { candidates } = translate(anchors, v, "AtoB", { inputCharEmbedding: c, topN: 1 });
    const ok = candidates[0]?.text === s.expected;
    if (ok) b2Hit++;
    console.log(`  ${pad(s.en, 10)} → ${pad(candidates[0]?.text ?? "—", 10)} ${ok ? "✓" : `(exp ${s.expected})`}`);
  }
  console.log(`  → ${b2Hit}/${EN_SYNONYMS.length} (${pct(b2Hit / EN_SYNONYMS.length)})\n`);

  // Battery 3: Novel Klingon with shared stem → English
  console.log("── Battery 3: Novel Klingon (shared stem) → English ──");
  let b3Hit = 0;
  for (const n of NOVEL_STEM) {
    const v = textVec.get(n.kl)!;
    const c = charNgramEmbed(n.kl);
    const { candidates } = translate(anchors, v, "BtoA", { inputCharEmbedding: c, topN: 1 });
    const top = candidates[0];
    const expectedEn = ANCHORS.find((a) => a.kl === n.expected)?.en;
    const ok = top?.text === expectedEn;
    if (ok) b3Hit++;
    const margin = ((top?.confidence ?? 0) * 100).toFixed(1);
    const signal = top?.textSignal;
    console.log(
      `  ${pad(n.kl, 12)} → ${pad(top?.text ?? "—", 8)} ${ok ? "✓" : `(exp ${expectedEn}, ${n.why})`}` +
        `  [signal=${signal} margin=${margin}pp score=${((top?.score ?? 0) * 100).toFixed(0)}%]`,
    );
  }
  console.log(`  → ${b3Hit}/${NOVEL_STEM.length} (${pct(b3Hit / NOVEL_STEM.length)})\n`);

  // Battery 4: Unrelated canonical Klingon → elicit banner should fire
  console.log("── Battery 4: Unrelated Klingon (expect low-margin / elicit) ──");
  let b4Trigger = 0;
  for (const u of UNRELATED_KL) {
    const v = textVec.get(u.kl)!;
    const c = charNgramEmbed(u.kl);
    const { candidates } = translate(anchors, v, "BtoA", { inputCharEmbedding: c, topN: 1 });
    const top = candidates[0];
    const margin = top?.confidence ?? 0;
    const fires = margin < 0.02;
    if (fires) b4Trigger++;
    console.log(
      `  ${pad(u.kl, 10)} (${u.note.padEnd(18)}) → ${pad(top?.text ?? "—", 8)}  margin=${(margin * 100).toFixed(1)}pp  ${fires ? "✓ elicit fires" : "⚠ missed"}`,
    );
  }
  console.log(`  → ${b4Trigger}/${UNRELATED_KL.length} (${pct(b4Trigger / UNRELATED_KL.length)}) correctly flagged low-margin\n`);

  // Battery 5: Image-only query → Klingon
  console.log("── Battery 5: Image-only query → Klingon ──");
  let b5Hit = 0;
  let b5Total = 0;
  const [emptyVec] = await embedder.embed([""]);
  for (const a of ANCHORS) {
    const held = refs.filter((r) => r.concept === a.en).slice(2);
    for (const q of held) {
      const { candidates } = translate(anchors, emptyVec, "AtoB", {
        inputCharEmbedding: charNgramEmbed(""),
        queryReferent: visionVecs.get(q.localPath),
        topN: 1,
        textWeight: 0,
        referentWeight: 1,
      });
      const ok = candidates[0]?.text === a.kl;
      if (ok) b5Hit++;
      b5Total++;
      console.log(
        `  ${pad(a.en + ":" + q.index, 12)} → ${pad(candidates[0]?.text ?? "—", 10)} ${ok ? "✓" : `(exp ${a.kl})`}`,
      );
    }
  }
  console.log(`  → ${b5Hit}/${b5Total} (${pct(b5Hit / b5Total)})\n`);

  console.log("╭─── Summary ───╮");
  console.log(
    `│ Battery 1 recall:           ${b1Hit}/${ANCHORS.length} (${pct(b1Hit / ANCHORS.length)})`,
  );
  console.log(
    `│ Battery 2 semantic gen:     ${b2Hit}/${EN_SYNONYMS.length} (${pct(b2Hit / EN_SYNONYMS.length)})`,
  );
  console.log(
    `│ Battery 3 novel Klingon:    ${b3Hit}/${NOVEL_STEM.length} (${pct(b3Hit / NOVEL_STEM.length)})`,
  );
  console.log(
    `│ Battery 4 elicit on unknown:${b4Trigger}/${UNRELATED_KL.length} (${pct(b4Trigger / UNRELATED_KL.length)})`,
  );
  console.log(
    `│ Battery 5 image-only:       ${b5Hit}/${b5Total} (${pct(b5Hit / b5Total)})`,
  );
  console.log("╰───────────────╯");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
