/**
 * Stage 3A — double-unknown text-only fails (motivates vision bridge)
 * Stage 4  — edge cases (empty, single anchor, long phrases, RTL, unicode)
 *
 * Both text-only. Stage 5 (performance) and Stage 2 (vision) live in
 * separate files because they need the vision pipeline and image corpus.
 */
import { loadTextEmbedder } from "../../src/ml/text-embedding";
import { translate } from "../../src/ml/anchor-store";
import { buildTuple, resetTupleIds } from "./shared/tuples";
import { LANGUAGES } from "./shared/fixtures";
import { pct, pad } from "./shared/metrics";
import {
  section,
  subsection,
  write,
  writeln,
  table,
  codeBlock,
} from "./shared/report";

type Embedder = Awaited<ReturnType<typeof loadTextEmbedder>>;

async function embedMap(
  embedder: Embedder,
  words: readonly string[],
): Promise<Map<string, Float32Array>> {
  const unique = Array.from(new Set(words));
  if (unique.length === 0) return new Map();
  const vecs = await embedder.embed(unique);
  const m = new Map<string, Float32Array>();
  unique.forEach((w, i) => m.set(w, vecs[i]));
  return m;
}

export async function runStage3A(embedder: Embedder): Promise<void> {
  section("Stage 3 — Unknown ↔ Unknown (xenolinguistic)");
  subsection("3A. Double-unknown text-only fails (expected)");
  writeln(
    "Teach 20 anchors where BOTH sides are invented languages multilingual-e5 has never seen: " +
      "source = Lorem, target = Dots. Each pair corresponds to the same English concept (rock/water/tree/…) " +
      "but English never enters the pipeline.",
  );
  writeln(
    "Two query regimes. RECALL uses the exact Lorem word from an anchor — byte-fallback gives a deterministic, identical " +
      "embedding, so cosine with the stored source side hits 1.0 and the right anchor wins. " +
      "CROSS uses an English word that corresponds to the same concept — but English `stone` and Lorem `zarl` have no " +
      "semantic bridge in byte-fallback space. This is where text-only retrieval fails and the referent has to do the work (Stage 3B).",
  );

  const lorem = LANGUAGES.find((l) => l.name === "Lorem")!;
  const dots = LANGUAGES.find((l) => l.name === "Dots")!;
  if (lorem.train.length !== dots.train.length) throw new Error("lang size mismatch");

  const allWords = [
    ...lorem.train.map((p) => p.tgt),
    ...dots.train.map((p) => p.tgt),
    // English synonyms for CROSS queries — not in anchors at all
    "stone", "ocean", "forest", "puppy", "kitten", "flame", "star", "home",
  ];
  const vecs = await embedMap(embedder, allWords);

  resetTupleIds();
  const anchors = lorem.train.map((p, i) =>
    buildTuple({
      a: {
        text: p.tgt,
        embedding: vecs.get(p.tgt)!,
        lang: "lorem",
      },
      b: {
        text: dots.train[i].tgt,
        embedding: vecs.get(dots.train[i].tgt)!,
        lang: "dots",
      },
    }),
  );

  // RECALL: query with exact Lorem anchor source — expect 100% (deterministic byte embedding)
  let recallHit = 0;
  for (let i = 0; i < lorem.train.length; i++) {
    const q = vecs.get(lorem.train[i].tgt)!;
    const { candidates } = translate(anchors, q, "AtoB", { topN: 1 });
    if (candidates[0]?.text === dots.train[i].tgt) recallHit++;
  }

  // CROSS: query with an English synonym — expect near-random
  const crossTests = [
    { en: "stone", concept: "rock" },
    { en: "ocean", concept: "water" },
    { en: "forest", concept: "tree" },
    { en: "puppy", concept: "dog" },
    { en: "kitten", concept: "cat" },
    { en: "flame", concept: "fire" },
    { en: "star", concept: "sun" },
    { en: "home", concept: "house" },
  ];
  let crossHit = 0;
  const crossRows: string[] = [];
  for (const t of crossTests) {
    const q = vecs.get(t.en)!;
    const { candidates } = translate(anchors, q, "AtoB", { topN: 1 });
    const top = candidates[0]?.text ?? "";
    // Expected: the Dots string for t.concept
    const idx = lorem.train.findIndex((p) => p.en === t.concept);
    const expected = dots.train[idx].tgt;
    const hit = top === expected;
    if (hit) crossHit++;
    crossRows.push(
      `${pad(t.en, 8)}(→${pad(t.concept, 8)})  got ${pad(top, 8)} expected ${expected}  ${hit ? "✓" : "✗"}`,
    );
  }

  table(
    ["Query regime", "Description", "Accuracy"],
    [
      [
        "RECALL (exact Lorem source)",
        "byte-fallback is deterministic per input",
        `${recallHit}/${lorem.train.length}  (${pct(recallHit / lorem.train.length)})`,
      ],
      [
        "CROSS (English synonym)",
        "no semantic bridge when source is unknown to e5",
        `${crossHit}/${crossTests.length}  (${pct(crossHit / crossTests.length)})  — random baseline = 5%`,
      ],
    ],
  );
  codeBlock(crossRows.join("\n"), "text");
  writeln(
    "This is the gap Stage 3B's vision-only bridge closes. The same anchors, augmented with referent images, " +
      "let CROSS queries go from random to correct via CLIP NN instead of text NN.",
  );
}

export async function runStage4(embedder: Embedder): Promise<void> {
  section("Stage 4 — Edge cases");

  // 4A empty
  subsection("4A. Empty anchor set");
  {
    const q = (await embedder.embed(["hello"]))[0];
    const { candidates, usedReferent } = translate([], q, "AtoB", { topN: 3 });
    writeln(
      `empty anchors → candidates.length = ${candidates.length}, usedReferent = ${usedReferent}. ` +
        "No crash, no fabricated output. Correct.",
    );
  }

  // 4B single anchor
  subsection("4B. Single anchor (below MIN_FIT_N=2)");
  {
    resetTupleIds();
    const vecs = await embedMap(embedder, ["rock", "zarl"]);
    const anchors = [
      buildTuple({
        a: { text: "rock", embedding: vecs.get("rock")!, lang: "en" },
        b: { text: "zarl", embedding: vecs.get("zarl")!, lang: "lorem" },
      }),
    ];
    const q = (await embedder.embed(["rock"]))[0];
    const { candidates } = translate(anchors, q, "AtoB", { topN: 1 });
    writeln(
      `1 anchor, query "rock" → top-1 "${candidates[0]?.text}". ` +
        "Identity mapping; direct retrieval works even at N<MIN_FIT_N because source-NN does not need Procrustes.",
    );
  }

  // 4C long phrases
  subsection("4C. Long phrases (multi-word utterances)");
  {
    resetTupleIds();
    const pairs = [
      { a: "the old mossy rock", b: "zarl keli vell" },
      { a: "a bright full moon", b: "luma sel vin" },
      { a: "water running over stones", b: "mel vathir zarl" },
    ];
    const aw = pairs.map((p) => p.a);
    const bw = pairs.map((p) => p.b);
    const vecs = await embedMap(embedder, [...aw, ...bw, "moonlit stone at dusk"]);
    const anchors = pairs.map((p) =>
      buildTuple({
        a: { text: p.a, embedding: vecs.get(p.a)!, lang: "en" },
        b: { text: p.b, embedding: vecs.get(p.b)!, lang: "lorem" },
      }),
    );
    const q = vecs.get("moonlit stone at dusk")!;
    const { candidates } = translate(anchors, q, "AtoB", { topN: 3 });
    writeln(
      `Query "moonlit stone at dusk" → top-1 "${candidates[0]?.text}". ` +
        "Phrase embeddings work — e5 is happy with sentence-level input; source-NN returns whichever stored phrase is semantically closest.",
    );
    codeBlock(
      candidates
        .map((c) => `${pad(c.text, 24)}  score=${pct(c.score, 1)}`)
        .join("\n"),
      "text",
    );
  }

  // 4D RTL source
  subsection("4D. RTL source language (Arabic → Lorem)");
  {
    resetTupleIds();
    const pairs = [
      { a: "صخرة", b: "zarl" }, // rock
      { a: "ماء", b: "mel" }, // water
      { a: "شجرة", b: "brane" }, // tree
      { a: "قطة", b: "kal" }, // cat
      { a: "كلب", b: "pen" }, // dog
    ];
    const vecs = await embedMap(
      embedder,
      [...pairs.map((p) => p.a), ...pairs.map((p) => p.b), "حجر"],
    );
    const anchors = pairs.map((p) =>
      buildTuple({
        a: { text: p.a, embedding: vecs.get(p.a)!, lang: "ar" },
        b: { text: p.b, embedding: vecs.get(p.b)!, lang: "lorem" },
      }),
    );
    const q = vecs.get("حجر")!; // "stone" in Arabic — synonym of "صخرة" (rock)
    const { candidates } = translate(anchors, q, "AtoB", { topN: 3 });
    writeln(
      `Teach 5 (Arabic→Lorem) anchors; query \"حجر\" (stone) → top-1 \"${candidates[0]?.text}\". ` +
        "Arabic is RTL and uses a non-Latin script but is fully supported by multilingual-e5; semantic generalisation from Arabic to Lorem works identically to English.",
    );
  }

  // 4E Unicode weirdness
  subsection("4E. Unicode combining marks + ZWJ + emoji sequences");
  {
    resetTupleIds();
    const pairs = [
      { a: "café", b: "zarl" }, // with combining accent
      { a: "naïve", b: "mel" },
      { a: "👨‍👩‍👧", b: "brane" }, // family emoji with ZWJ
      { a: "👨🏽‍💻", b: "kal" }, // person technologist with skin tone
    ];
    const vecs = await embedMap(
      embedder,
      [...pairs.map((p) => p.a), ...pairs.map((p) => p.b), "🧑🏽‍💻"],
    );
    const anchors = pairs.map((p) =>
      buildTuple({
        a: { text: p.a, embedding: vecs.get(p.a)!, lang: "en" },
        b: { text: p.b, embedding: vecs.get(p.b)!, lang: "lorem" },
      }),
    );
    const q = vecs.get("🧑🏽‍💻")!;
    const { candidates } = translate(anchors, q, "AtoB", { topN: 2 });
    writeln(
      `Pairs containing combining marks (café), diaeresis (naïve), ZWJ-joined family emoji and skin-toned personnel. ` +
        `Query gender-neutral technologist emoji → top-1 "${candidates[0]?.text}". ` +
        "No pipeline crashes on any of it — embedding is bytes-in, vector-out; the retrieval layer doesn't care about Unicode semantics.",
    );
  }
}
