/**
 * Stage 2 — Vision grounded tests.
 *   2A. CLIP sanity: intra-class cosine >> inter-class cosine
 *   2B. Homonym disambiguation: same text, two anchor images, query image flips top-1
 *   2C. Unseen-image generalisation: train on 2 per class, test on 2 new per class
 *   2D. Unseen-category honesty: query with an out-of-distribution class
 *   2E. Vision + text ensemble
 */
import fs from "node:fs/promises";
import { loadTextEmbedder } from "../../src/ml/text-embedding";
import { loadVisionEmbedder } from "../../src/ml/vision-embedding";
import { translate } from "../../src/ml/anchor-store";
import { buildTuple, resetTupleIds } from "./shared/tuples";
import { fetchCorpus, CORPUS, type ImageRef } from "./shared/images";
import { cosine, pct, pad } from "./shared/metrics";
import { section, subsection, writeln, table, codeBlock } from "./shared/report";

type TextEmbedder = Awaited<ReturnType<typeof loadTextEmbedder>>;
type VisionEmbedder = Awaited<ReturnType<typeof loadVisionEmbedder>>;

async function embedImages(
  vision: VisionEmbedder,
  refs: readonly ImageRef[],
): Promise<Map<string, Float32Array>> {
  const m = new Map<string, Float32Array>();
  for (const r of refs) {
    const blob = new Blob([await fs.readFile(r.localPath)]);
    const v = await vision.embed(blob);
    m.set(r.localPath, v);
  }
  return m;
}

export async function runStage2A(
  vision: VisionEmbedder,
  refs: readonly ImageRef[],
  vecs: Map<string, Float32Array>,
): Promise<void> {
  section("Stage 2 — Vision grounded");
  subsection("2A. CLIP sanity — intra- vs inter-class cosine");
  writeln(
    "Embed every corpus image with CLIP ViT-B/32 (q8 ONNX). For each concept, measure mean pairwise cosine within its images (intra) " +
      "and mean cosine against every other class's images (inter). Intra should be substantially higher than inter.",
  );

  const byConcept = new Map<string, Float32Array[]>();
  for (const r of refs) {
    const v = vecs.get(r.localPath)!;
    if (!byConcept.has(r.concept)) byConcept.set(r.concept, []);
    byConcept.get(r.concept)!.push(v);
  }

  const rows: (string | number)[][] = [];
  for (const [concept, ownVecs] of byConcept.entries()) {
    // Intra: mean pairwise cosine within
    let intraSum = 0;
    let intraCount = 0;
    for (let i = 0; i < ownVecs.length; i++) {
      for (let j = i + 1; j < ownVecs.length; j++) {
        intraSum += cosine(ownVecs[i], ownVecs[j]);
        intraCount++;
      }
    }
    const intra = intraCount > 0 ? intraSum / intraCount : 0;

    // Inter: mean cosine against each image from every other concept
    let interSum = 0;
    let interCount = 0;
    for (const [other, others] of byConcept.entries()) {
      if (other === concept) continue;
      for (const v of ownVecs) {
        for (const o of others) {
          interSum += cosine(v, o);
          interCount++;
        }
      }
    }
    const inter = interCount > 0 ? interSum / interCount : 0;

    rows.push([
      concept,
      ownVecs.length,
      intra.toFixed(3),
      inter.toFixed(3),
      (intra - inter).toFixed(3),
    ]);
  }
  table(
    ["Concept", "N imgs", "intra cos (higher = better)", "inter cos (lower = better)", "Δ"],
    rows,
  );
  writeln(
    "Positive Δ everywhere = CLIP can tell these classes apart. Larger Δ = cleaner separation for downstream retrieval.",
  );
}

/**
 * Stage 2B — homonym disambiguation with real images.
 * Reuses two visually distinct concept classes (rock and fire) as two
 * "senses" of the same fake homograph "klump". The mechanism under test
 * is whether the referent score flips the top-1 when the text is a tie.
 */
export async function runStage2B(
  text: TextEmbedder,
  refs: readonly ImageRef[],
  vecs: Map<string, Float32Array>,
): Promise<void> {
  subsection("2B. Homonym disambiguation with real images");
  writeln(
    "Teach a fake homograph `klump` with two different image contexts — rock photos → `stoney`, fire photos → `flameus`. " +
      "Query with new rock and fire photos (not used in teaching); text scores for `klump` tie at 100% across all anchors, " +
      "so a correct top-1 proves the referent is actually flipping the ranking.",
  );

  const rocks = refs.filter((r) => r.concept === "rock");
  const fires = refs.filter((r) => r.concept === "fire");
  if (rocks.length < 3 || fires.length < 3) {
    writeln(`Insufficient images: rocks=${rocks.length} fires=${fires.length}. Skipping.`);
    return;
  }

  // 2 anchor images per sense, remainder held out as queries
  const anchorRocks = rocks.slice(0, 2);
  const anchorFires = fires.slice(0, 2);
  const heldRocks = rocks.slice(2);
  const heldFires = fires.slice(2);

  const [klumpVec] = await text.embed(["klump"]);
  resetTupleIds();
  const anchors = [
    ...anchorRocks.map((r) =>
      buildTuple({
        a: { text: "klump", embedding: klumpVec, lang: "en" },
        b: { text: "stoney", embedding: klumpVec, lang: "xx" },
        referent: {
          embeddings: [vecs.get(r.localPath)!],
          thumbnailDataUrls: [""],
          modality: "vision",
        },
      }),
    ),
    ...anchorFires.map((r) =>
      buildTuple({
        a: { text: "klump", embedding: klumpVec, lang: "en" },
        b: { text: "flameus", embedding: klumpVec, lang: "xx" },
        referent: {
          embeddings: [vecs.get(r.localPath)!],
          thumbnailDataUrls: [""],
          modality: "vision",
        },
      }),
    ),
  ];

  let rockHit = 0;
  let fireHit = 0;
  const rows: string[] = [];
  for (const q of heldRocks) {
    const res = translate(anchors, klumpVec, "AtoB", {
      queryReferent: vecs.get(q.localPath),
      topN: 1,
    });
    const ok = res.candidates[0]?.text === "stoney";
    if (ok) rockHit++;
    rows.push(`rock image ${q.index} → ${res.candidates[0]?.text} ${ok ? "✓" : "(expected stoney)"}`);
  }
  for (const q of heldFires) {
    const res = translate(anchors, klumpVec, "AtoB", {
      queryReferent: vecs.get(q.localPath),
      topN: 1,
    });
    const ok = res.candidates[0]?.text === "flameus";
    if (ok) fireHit++;
    rows.push(`fire image ${q.index} → ${res.candidates[0]?.text} ${ok ? "✓" : "(expected flameus)"}`);
  }

  table(
    ["Sense", "Held-out queries", "Top-1 correct"],
    [
      ["rock → stoney", heldRocks.length, `${rockHit}/${heldRocks.length} (${pct(rockHit / heldRocks.length)})`],
      ["fire → flameus", heldFires.length, `${fireHit}/${heldFires.length} (${pct(fireHit / heldFires.length)})`],
    ],
  );
  codeBlock(rows.join("\n"), "text");
}

/**
 * Stage 2C — unseen-image generalisation.
 * Teach 2 anchors per concept with the first 2 images of the concept.
 * Test the remaining images (pure image queries, no text). The system
 * must return the correct concept's target text purely from image NN.
 */
export async function runStage2C(
  text: TextEmbedder,
  refs: readonly ImageRef[],
  vecs: Map<string, Float32Array>,
): Promise<void> {
  subsection("2C. Unseen-image generalisation");
  writeln(
    "For each concept, teach 2 anchors using the first 2 images. Query with the remaining images (unseen during teaching) using an image-only query. " +
      "translate() scores by text+referent; with an empty source text we rely entirely on referent cosine.",
  );

  // Build target words — one Lorem-style string per concept
  const conceptTarget: Record<string, string> = {
    rock: "zarl",
    water: "mel",
    tree: "brane",
    cat: "kal",
    dog: "pen",
    fire: "burn",
    sun: "vin",
    bird: "quel",
    house: "skor",
    fish: "nath",
  };

  const enWords = Object.keys(conceptTarget);
  const enEmbeds = await text.embed(enWords);
  const enVec = new Map<string, Float32Array>();
  enWords.forEach((w, i) => enVec.set(w, enEmbeds[i]));

  const anchorRefs: ImageRef[] = [];
  const queryRefs: ImageRef[] = [];
  for (const concept of enWords) {
    const cRefs = refs.filter((r) => r.concept === concept).slice(0, 4);
    anchorRefs.push(...cRefs.slice(0, 2));
    queryRefs.push(...cRefs.slice(2));
  }

  resetTupleIds();
  const anchors = anchorRefs.map((r) =>
    buildTuple({
      a: { text: r.concept, embedding: enVec.get(r.concept)!, lang: "en" },
      b: {
        text: conceptTarget[r.concept],
        embedding: enVec.get(r.concept)!,
        lang: "xx",
      },
      referent: {
        embeddings: [vecs.get(r.localPath)!],
        thumbnailDataUrls: [""],
        modality: "vision",
      },
    }),
  );

  // Query with image + empty text (using the English concept's embedding is too helpful —
  // we want vision-only signal to prove it works). Use a generic query text embedding.
  const [emptyQuery] = await text.embed([""]);

  let hit = 0;
  const perConcept: Record<string, { h: number; n: number }> = {};
  const rows: string[] = [];
  for (const q of queryRefs) {
    const res = translate(anchors, emptyQuery, "AtoB", {
      queryReferent: vecs.get(q.localPath),
      topN: 3,
    });
    const top = res.candidates[0]?.text ?? "";
    const expected = conceptTarget[q.concept];
    const ok = top === expected;
    if (ok) hit++;
    if (!perConcept[q.concept]) perConcept[q.concept] = { h: 0, n: 0 };
    perConcept[q.concept].n++;
    if (ok) perConcept[q.concept].h++;
    rows.push(
      `${pad(q.concept + ":" + q.index, 12)} → ${pad(top, 8)} ${ok ? "✓" : `(exp ${expected})`}  top3: ${res.candidates.map((c) => c.text).join(", ")}`,
    );
  }

  table(
    ["Concept", "N queries", "top-1 correct"],
    Object.entries(perConcept).map(([c, v]) => [c, v.n, `${v.h}/${v.n} (${pct(v.h / v.n)})`]),
  );
  writeln(
    `**Overall: ${hit}/${queryRefs.length} (${pct(hit / queryRefs.length)})** on held-out images across ${enWords.length} concepts.`,
  );
  codeBlock(rows.join("\n"), "text");
}

/**
 * Stage 2D — unseen-category honesty.
 * Query with an image of a concept that was NOT taught. Document where the
 * system sends it and how confident it looks. This is the honesty check:
 * an always-wrong answer is worse than an "I don't know" signal.
 */
export async function runStage2D(
  text: TextEmbedder,
  refs: readonly ImageRef[],
  vecs: Map<string, Float32Array>,
): Promise<void> {
  subsection("2D. Unseen-category honesty");
  writeln(
    "Teach anchors on only HALF the concepts (rock/water/tree/cat/dog). " +
      "Query with images from the excluded concepts (fire/sun/bird/house/fish). " +
      "Document where each gets routed and how high the top-1 referent score is.",
  );

  const taught = ["rock", "water", "tree", "cat", "dog"];
  const excluded = ["fire", "sun", "bird", "house", "fish"];
  const conceptTarget: Record<string, string> = {
    rock: "zarl", water: "mel", tree: "brane", cat: "kal", dog: "pen",
  };

  const enEmbeds = await text.embed(taught);
  const enVec = new Map<string, Float32Array>();
  taught.forEach((w, i) => enVec.set(w, enEmbeds[i]));

  resetTupleIds();
  const anchors = refs
    .filter((r) => taught.includes(r.concept) && r.index < 2)
    .map((r) =>
      buildTuple({
        a: { text: r.concept, embedding: enVec.get(r.concept)!, lang: "en" },
        b: {
          text: conceptTarget[r.concept],
          embedding: enVec.get(r.concept)!,
          lang: "xx",
        },
        referent: {
          embeddings: [vecs.get(r.localPath)!],
          thumbnailDataUrls: [""],
          modality: "vision",
        },
      }),
    );

  const queryRefs = refs.filter((r) => excluded.includes(r.concept));
  const [emptyQuery] = await text.embed([""]);
  const rows: (string | number)[][] = [];
  for (const q of queryRefs) {
    const res = translate(anchors, emptyQuery, "AtoB", {
      queryReferent: vecs.get(q.localPath),
      topN: 1,
    });
    const top = res.candidates[0];
    rows.push([
      q.concept,
      q.index,
      top?.text ?? "—",
      top ? pct(top.referentScore ?? 0, 1) : "—",
    ]);
  }
  table(
    ["Out-of-distribution concept", "img idx", "Top-1 text", "referentScore"],
    rows,
  );
  writeln(
    "There is no way for the system to produce a correct target — those concepts were never taught. The `referentScore` column is the honest signal: when it's below the threshold a wiser UI would mark the result as untrusted and prompt the user to teach the concept (Concept B: active elicitation).",
  );
}

/**
 * Stage 2E — vision + text ensemble.
 * For a single query, compare top-1 accuracy under (text only), (vision only), (both combined).
 */
export async function runStage2E(
  text: TextEmbedder,
  refs: readonly ImageRef[],
  vecs: Map<string, Float32Array>,
): Promise<void> {
  subsection("2E. Vision + text ensemble");
  writeln(
    "Teach 2 anchors per concept (5 concepts, 10 anchors total). Query with held-out images + corresponding English word. " +
      "Compare (text only), (vision only), (0.7·text + 0.3·vision) top-1 accuracy.",
  );

  const concepts = ["rock", "water", "tree", "cat", "dog"];
  const conceptTarget: Record<string, string> = {
    rock: "zarl", water: "mel", tree: "brane", cat: "kal", dog: "pen",
  };
  const enEmbeds = await text.embed(concepts);
  const enVec = new Map<string, Float32Array>();
  concepts.forEach((w, i) => enVec.set(w, enEmbeds[i]));

  resetTupleIds();
  const anchors = refs
    .filter((r) => concepts.includes(r.concept) && r.index < 2)
    .map((r) =>
      buildTuple({
        a: { text: r.concept, embedding: enVec.get(r.concept)!, lang: "en" },
        b: {
          text: conceptTarget[r.concept],
          embedding: enVec.get(r.concept)!,
          lang: "xx",
        },
        referent: {
          embeddings: [vecs.get(r.localPath)!],
          thumbnailDataUrls: [""],
          modality: "vision",
        },
      }),
    );

  const queries = refs.filter((r) => concepts.includes(r.concept) && r.index >= 2);
  const [emptyQuery] = await text.embed([""]);
  let textOnly = 0;
  let visionOnly = 0;
  let both = 0;
  for (const q of queries) {
    const expected = conceptTarget[q.concept];
    // text only — use correct concept word, no referent
    const r1 = translate(anchors, enVec.get(q.concept)!, "AtoB", { topN: 1 });
    if (r1.candidates[0]?.text === expected) textOnly++;
    // vision only — empty text, only referent
    const r2 = translate(anchors, emptyQuery, "AtoB", {
      queryReferent: vecs.get(q.localPath),
      topN: 1,
    });
    if (r2.candidates[0]?.text === expected) visionOnly++;
    // both
    const r3 = translate(anchors, enVec.get(q.concept)!, "AtoB", {
      queryReferent: vecs.get(q.localPath),
      topN: 1,
    });
    if (r3.candidates[0]?.text === expected) both++;
  }
  table(
    ["Regime", "top-1 correct"],
    [
      ["text only (concept word, no image)", `${textOnly}/${queries.length} (${pct(textOnly / queries.length)})`],
      ["vision only (image, empty text)", `${visionOnly}/${queries.length} (${pct(visionOnly / queries.length)})`],
      ["text + vision ensemble (0.7·t + 0.3·r)", `${both}/${queries.length} (${pct(both / queries.length)})`],
    ],
  );
}

export async function runStage2(
  text: TextEmbedder,
  vision: VisionEmbedder,
): Promise<{ refs: ImageRef[]; vecs: Map<string, Float32Array> }> {
  console.log("[stage-2] fetching image corpus…");
  const refs = await fetchCorpus();
  console.log(`[stage-2] ${refs.length} images cached; embedding with CLIP…`);
  const vecs = await embedImages(vision, refs);
  await runStage2A(vision, refs, vecs);
  await runStage2B(text, refs, vecs);
  await runStage2C(text, refs, vecs);
  await runStage2D(text, refs, vecs);
  await runStage2E(text, refs, vecs);
  return { refs, vecs };
}
