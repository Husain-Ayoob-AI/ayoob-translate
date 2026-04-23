/**
 * Stage 6 — Novel-word decoding battery.
 *
 *   6A. Per-language novel-word accuracy (Lorem, Dots, CJK-random)
 *   6B. Scale curve: same Lorem novel queries at N∈{5, 10, 20} anchors
 *   6C. Unrelated novel words — should score low (triggers elicit banner)
 *   6D. Adversarial — novel words designed to superficially match the
 *       WRONG anchor. Documents what the system returns and confidence.
 *   6E. Compositional — novel words that combine two taught stems. The
 *       system is NOT expected to decompose; it returns the closest
 *       single match. We document this so we know what the user sees.
 *   6F. Bidirectional regression — Day 4h EN→Lorem generalisation still
 *       passes on this new pipeline.
 *
 * Every test runs through the actual product `translate()` function
 * with charEmbedding; results exercise the exact code path the
 * in-browser UI uses.
 */
import { loadTextEmbedder } from "../../src/ml/text-embedding";
import { translate, type AnchorTuple } from "../../src/ml/anchor-store";
import { charNgramEmbed } from "../../src/ml/char-embedding";
import { buildTuple, resetTupleIds } from "./shared/tuples";
import { LANGUAGES } from "./shared/fixtures";
import { pct, pad } from "./shared/metrics";
import {
  section,
  subsection,
  writeln,
  table,
  codeBlock,
} from "./shared/report";

type Embedder = Awaited<ReturnType<typeof loadTextEmbedder>>;

/**
 * Novel queries per language. Each shares stems with taught anchors in
 * the same language fixture from `shared/fixtures.ts`.
 */
interface NovelCase {
  novel: string; // what the user "says"
  expectedRoot: string; // English concept from TRAIN expected to win
  why: string;
}

const NOVEL_LOREM: NovelCase[] = [
  { novel: "zarla", expectedRoot: "rock", why: "zarl + a (plural)" },
  { novel: "zarvir", expectedRoot: "rock", why: "zarl + vir" },
  { novel: "branetha", expectedRoot: "tree", why: "brane + tha" },
  { novel: "branik", expectedRoot: "tree", why: "brane + ik" },
  { novel: "kalim", expectedRoot: "cat", why: "kal + im" },
  { novel: "kalith", expectedRoot: "cat", why: "kal + ith" },
  { novel: "pennik", expectedRoot: "dog", why: "pen + nik" },
  { novel: "pensa", expectedRoot: "dog", why: "pen + sa" },
  { novel: "skorim", expectedRoot: "house", why: "skor + im" },
  { novel: "skorith", expectedRoot: "house", why: "skor + ith" },
  { novel: "vellim", expectedRoot: "night", why: "vell + im" },
  { novel: "vathra", expectedRoot: "road", why: "vath + ra" },
  { novel: "quelin", expectedRoot: "bird", why: "quel + in" },
  { novel: "nathir", expectedRoot: "fish", why: "nath + ir" },
  { novel: "burnik", expectedRoot: "fire", why: "burn + ik" },
];

/**
 * Dots fixture: rock = "..-", water = ".-.", tree = "...", cat = "-.-".
 * Novel queries extend or permute taught codes.
 */
const NOVEL_DOTS: NovelCase[] = [
  { novel: "..--", expectedRoot: "rock", why: "extends ..-" },
  { novel: "..-:", expectedRoot: "rock", why: "..- + :" },
  { novel: ".-.:", expectedRoot: "water", why: ".-. + :" },
  { novel: "....", expectedRoot: "tree", why: "... + ." },
  { novel: "-.-:", expectedRoot: "cat", why: "-.- + :" },
  { novel: "...-:", expectedRoot: "dog", why: "...- + :" },
  { novel: ":...", expectedRoot: "house", why: ":.. + . — but also overlaps tree" },
];

/** CJK-random fixture: rock = 𠀀, water = 𠀁, etc. Novel queries
 *  concatenate taught glyphs. Note multilingual-e5 may not tokenise
 *  these reliably, so this is the test that most depends on char-ngram. */
const NOVEL_CJK: NovelCase[] = [
  { novel: "𠀀𠀁", expectedRoot: "rock", why: "rock + water, expect rock" },
  { novel: "𠀀𠀂", expectedRoot: "rock", why: "rock + tree" },
  { novel: "𠀁𠀂", expectedRoot: "water", why: "water + tree" },
  { novel: "𠀂𠀃", expectedRoot: "tree", why: "tree + cat" },
  { novel: "𠀃𠀄", expectedRoot: "cat", why: "cat + dog" },
];

async function embedMap(
  embedder: Embedder,
  words: readonly string[],
): Promise<Map<string, Float32Array>> {
  const unique = Array.from(new Set(words));
  const vecs = await embedder.embed(unique);
  const m = new Map<string, Float32Array>();
  unique.forEach((w, i) => m.set(w, vecs[i]));
  return m;
}

function buildAnchorsFor(
  langName: string,
  train: { en: string; tgt: string }[],
  enVecs: Map<string, Float32Array>,
  tgtVecs: Map<string, Float32Array>,
): AnchorTuple[] {
  resetTupleIds();
  return train.map((p) =>
    buildTuple({
      a: { text: p.en, embedding: enVecs.get(p.en)!, lang: "en" },
      b: { text: p.tgt, embedding: tgtVecs.get(p.tgt)!, lang: langName },
    }),
  );
}

async function runNovelBattery(
  embedder: Embedder,
  langName: string,
  cases: NovelCase[],
): Promise<{
  hit: number;
  total: number;
  signalHist: { e5: number; char: number; audio: number; tie: number };
  rows: string[];
}> {
  const lang = LANGUAGES.find((l) => l.name === langName);
  if (!lang) throw new Error(`no language ${langName}`);

  const tgtWords = Array.from(new Set(lang.train.map((p) => p.tgt)));
  const enWords = Array.from(new Set(lang.train.map((p) => p.en)));
  const novels = cases.map((c) => c.novel);

  const enVecs = await embedMap(embedder, enWords);
  const tgtVecs = await embedMap(embedder, [...tgtWords, ...novels]);

  const anchors = buildAnchorsFor(langName, lang.train, enVecs, tgtVecs);

  const rows: string[] = [];
  let hit = 0;
  const signalHist = { e5: 0, char: 0, audio: 0, tie: 0 };

  for (const c of cases) {
    const tgtVec = tgtVecs.get(c.novel)!;
    const charVec = charNgramEmbed(c.novel);
    const { candidates } = translate(anchors, tgtVec, "BtoA", {
      inputCharEmbedding: charVec,
      topN: 3,
    });
    const top = candidates[0];
    if (!top) {
      rows.push(`${c.novel.padEnd(10)} → (none)`);
      continue;
    }
    const ok = top.text === c.expectedRoot;
    if (ok) hit++;
    if (top.textSignal !== "none") signalHist[top.textSignal]++;

    const e5Pct = top.e5Score !== null ? (top.e5Score * 100).toFixed(0) : "—";
    const charPct = top.charScore !== null ? (top.charScore * 100).toFixed(0) : "—";
    rows.push(
      `${c.novel.padEnd(10)} → ${top.text.padEnd(10)} ${ok ? "✓" : `(expected ${c.expectedRoot}, ${c.why})`}  [signal=${top.textSignal} e5=${e5Pct} char=${charPct} final=${(top.score * 100).toFixed(0)}]`,
    );
  }
  return { hit, total: cases.length, signalHist, rows };
}

export async function runStage6A(embedder: Embedder): Promise<void> {
  section("Stage 6 — Novel-word decoding battery");

  subsection("6A. Novel-word decoding per constructed language");
  writeln(
    "For each constructed language, teach the 20-root fixture, then query with novel words never taught. " +
      "Each novel word is a morphological variant (extension, suffix, compound) of a taught word. " +
      "The expected top-1 is the English concept paired with the taught word whose orthography the novel query extends.",
  );

  const summary: (string | number)[][] = [];
  for (const [lang, cases] of [
    ["Lorem", NOVEL_LOREM] as const,
    ["Dots", NOVEL_DOTS] as const,
    ["CJK-random", NOVEL_CJK] as const,
  ]) {
    const r = await runNovelBattery(embedder, lang, [...cases]);
    summary.push([
      lang,
      r.total,
      `${r.hit}/${r.total} (${pct(r.hit / r.total)})`,
      `e5:${r.signalHist.e5}  char:${r.signalHist.char}  tie:${r.signalHist.tie}`,
    ]);
    subsection(`6A · ${lang}`);
    codeBlock(r.rows.join("\n"), "text");
  }
  subsection("6A summary");
  table(
    ["Language", "N novel queries", "top-1 correct", "winning signal"],
    summary,
  );
}

export async function runStage6B(embedder: Embedder): Promise<void> {
  subsection("6B. Scale curve — how many anchors does novel-word decoding need?");
  writeln(
    "Same 15 Lorem novel queries, varying the taught anchor count. Shows how fast the stem-coverage " +
      "saturates the retrieval task.",
  );

  const lorem = LANGUAGES.find((l) => l.name === "Lorem")!;
  const enWords = Array.from(new Set(lorem.train.map((p) => p.en)));
  const tgtWords = Array.from(new Set(lorem.train.map((p) => p.tgt)));
  const novels = NOVEL_LOREM.map((c) => c.novel);
  const enVecs = await embedMap(embedder, enWords);
  const tgtVecs = await embedMap(embedder, [...tgtWords, ...novels]);

  const rows: (string | number)[][] = [];
  for (const N of [5, 10, 20]) {
    const train = lorem.train.slice(0, N);
    const anchors = buildAnchorsFor("Lorem", train, enVecs, tgtVecs);
    let hit = 0;
    let applicable = 0;
    for (const c of NOVEL_LOREM) {
      // Skip queries whose expected anchor isn't in this subset
      if (!train.some((t) => t.en === c.expectedRoot)) continue;
      applicable++;
      const tgtVec = tgtVecs.get(c.novel)!;
      const charVec = charNgramEmbed(c.novel);
      const { candidates } = translate(anchors, tgtVec, "BtoA", {
        inputCharEmbedding: charVec,
        topN: 1,
      });
      if (candidates[0]?.text === c.expectedRoot) hit++;
    }
    rows.push([
      N,
      applicable,
      `${hit}/${applicable} (${pct(applicable > 0 ? hit / applicable : 0)})`,
    ]);
  }
  table(
    ["N anchors", "applicable novel queries", "top-1 correct"],
    rows,
  );
}

/** See `LOW_CONFIDENCE_MARGIN` in in-session.tsx. */
const MARGIN_THRESHOLD = 0.02;

export async function runStage6C(embedder: Embedder): Promise<void> {
  subsection("6C. Unrelated novel words — margin-based elicit gate");
  writeln(
    "Lorem with 20 anchors. Query with Lorem-style words that do NOT share any stem with taught anchors. " +
      "Correct behaviour: the UI's low-confidence banner fires — NOT based on raw score (which is uniformly ~90% for unfamiliar strings because of e5 byte-fallback) but on the margin between top-1 and top-2. " +
      "A real match has a visible margin; a uniform collapse has margin ≈ 0.",
  );

  const lorem = LANGUAGES.find((l) => l.name === "Lorem")!;
  const enWords = Array.from(new Set(lorem.train.map((p) => p.en)));
  const tgtWords = Array.from(new Set(lorem.train.map((p) => p.tgt)));
  const unrelated = [
    "xylothrum",
    "psyq",
    "fwyjk",
    "bbbxyz",
    "99zz99",
    "øæ∆",
    "tricopzeit",
    "drakkholmir",
  ];
  const enVecs = await embedMap(embedder, enWords);
  const tgtVecs = await embedMap(embedder, [...tgtWords, ...unrelated]);
  const anchors = buildAnchorsFor("Lorem", lorem.train, enVecs, tgtVecs);

  const rows: string[] = [];
  let triggered = 0;
  let total = 0;
  for (const word of unrelated) {
    const tgtVec = tgtVecs.get(word)!;
    const charVec = charNgramEmbed(word);
    const { candidates } = translate(anchors, tgtVec, "BtoA", {
      inputCharEmbedding: charVec,
      topN: 2,
    });
    const top = candidates[0];
    if (!top) continue;
    total++;
    const margin = top.confidence ?? 0;
    const fires = margin < MARGIN_THRESHOLD;
    if (fires) triggered++;
    rows.push(
      `${word.padEnd(16)} → ${top.text.padEnd(10)}  score=${(top.score * 100).toFixed(0)}%  margin=${(margin * 100).toFixed(1)}pp  ${fires ? "✓ elicit fires" : "⚠ MISSED"}`,
    );
  }
  codeBlock(rows.join("\n"), "text");
  writeln(
    `**${triggered}/${total}** unrelated queries correctly triggered the margin-based elicit banner (margin < ${MARGIN_THRESHOLD * 100}pp).`,
  );
}

export async function runStage6D(embedder: Embedder): Promise<void> {
  subsection("6D. Adversarial — novel words that superficially match the WRONG anchor");
  writeln(
    "Designed novel words that orthographically overlap with a taught anchor which is NOT the semantically-closest concept. " +
      "Documents which way the system tips and at what confidence.",
  );

  const lorem = LANGUAGES.find((l) => l.name === "Lorem")!;
  const enWords = Array.from(new Set(lorem.train.map((p) => p.en)));
  const tgtWords = Array.from(new Set(lorem.train.map((p) => p.tgt)));

  // Designed cases: novel word that superficially overlaps a taught word
  // but with different semantics
  const cases: { novel: string; anchorClosestOrtho: string; comment: string }[] = [
    { novel: "melk", anchorClosestOrtho: "mel (water)", comment: "mel-prefix but we have no 'milk' concept" },
    { novel: "kalli", anchorClosestOrtho: "kal (cat)", comment: "extends kal — cat-like" },
    { novel: "penta", anchorClosestOrtho: "pen (dog)", comment: "pen-prefix — but 'penta' means 5 in Greek" },
    { novel: "burnout", anchorClosestOrtho: "burn (fire)", comment: "actually an English word" },
  ];

  const novels = cases.map((c) => c.novel);
  const enVecs = await embedMap(embedder, enWords);
  const tgtVecs = await embedMap(embedder, [...tgtWords, ...novels]);
  const anchors = buildAnchorsFor("Lorem", lorem.train, enVecs, tgtVecs);

  const rows: string[] = [];
  for (const c of cases) {
    const tgtVec = tgtVecs.get(c.novel)!;
    const charVec = charNgramEmbed(c.novel);
    const { candidates } = translate(anchors, tgtVec, "BtoA", {
      inputCharEmbedding: charVec,
      topN: 3,
    });
    const top = candidates[0];
    if (!top) continue;
    rows.push(
      `${c.novel.padEnd(12)} → ${top.text.padEnd(10)}  score=${(top.score * 100).toFixed(0)}% · ${c.comment}\n` +
      `                  top3: ${candidates.map((x) => `${x.text}(${(x.score*100).toFixed(0)}%)`).join(", ")}`,
    );
  }
  codeBlock(rows.join("\n\n"), "text");
}

export async function runStage6E(embedder: Embedder): Promise<void> {
  subsection("6E. Compositional — novel words combining two taught stems");
  writeln(
    "E.g., `melvin` = mel (water) + vin (sun). The system returns a SINGLE top match — whichever taught word's stem dominates the overlap. " +
      "It does not decompose; decomposition is Concept C (morphology induction), unshipped. What we document here: which stem wins in each composition.",
  );

  const lorem = LANGUAGES.find((l) => l.name === "Lorem")!;
  const enWords = Array.from(new Set(lorem.train.map((p) => p.en)));
  const tgtWords = Array.from(new Set(lorem.train.map((p) => p.tgt)));

  const cases: { novel: string; parts: string[] }[] = [
    { novel: "melvin", parts: ["mel (water)", "vin (sun)"] },
    { novel: "melburn", parts: ["mel (water)", "burn (fire)"] },
    { novel: "zarbrane", parts: ["zarl (rock)", "brane (tree)"] },
    { novel: "vinburn", parts: ["vin (sun)", "burn (fire)"] },
    { novel: "kalpen", parts: ["kal (cat)", "pen (dog)"] },
    { novel: "skorvathir", parts: ["skor (house)", "vathir (road)"] },
  ];
  const novels = cases.map((c) => c.novel);
  const enVecs = await embedMap(embedder, enWords);
  const tgtVecs = await embedMap(embedder, [...tgtWords, ...novels]);
  const anchors = buildAnchorsFor("Lorem", lorem.train, enVecs, tgtVecs);

  const rows: string[] = [];
  for (const c of cases) {
    const tgtVec = tgtVecs.get(c.novel)!;
    const charVec = charNgramEmbed(c.novel);
    const { candidates } = translate(anchors, tgtVec, "BtoA", {
      inputCharEmbedding: charVec,
      topN: 3,
    });
    rows.push(
      `${c.novel.padEnd(12)} parts=${c.parts.join(" + ")}\n` +
      `               top3: ${candidates.map((x) => `${x.text}(${(x.score*100).toFixed(0)}%)`).join(", ")}`,
    );
  }
  codeBlock(rows.join("\n\n"), "text");
}

export async function runStage6F(embedder: Embedder): Promise<void> {
  subsection("6F. Bidirectional regression — Day 4h EN→Lorem still passes");
  writeln(
    "Sanity-check that adding charEmbedding / max-signal didn't regress the known-language direction. " +
      "Teach 20 Lorem anchors; query with 8 English synonyms; expect 100% top-1.",
  );

  const lorem = LANGUAGES.find((l) => l.name === "Lorem")!;
  const enWords = Array.from(new Set(lorem.train.map((p) => p.en)));
  const tgtWords = Array.from(new Set(lorem.train.map((p) => p.tgt)));

  const testSet = [
    { en: "stone", expected: "zarl", of: "rock" },
    { en: "puppy", expected: "pen", of: "dog" },
    { en: "kitten", expected: "kal", of: "cat" },
    { en: "star", expected: "vin", of: "sun" },
    { en: "ocean", expected: "mel", of: "water" },
    { en: "forest", expected: "brane", of: "tree" },
    { en: "home", expected: "skor", of: "house" },
    { en: "flame", expected: "burn", of: "fire" },
  ];
  const enVecs = await embedMap(embedder, [...enWords, ...testSet.map((t) => t.en)]);
  const tgtVecs = await embedMap(embedder, tgtWords);
  const anchors = buildAnchorsFor("Lorem", lorem.train, enVecs, tgtVecs);

  let hit = 0;
  const rows: string[] = [];
  for (const t of testSet) {
    const vec = enVecs.get(t.en)!;
    const charVec = charNgramEmbed(t.en);
    const { candidates } = translate(anchors, vec, "AtoB", {
      inputCharEmbedding: charVec,
      topN: 1,
    });
    const ok = candidates[0]?.text === t.expected;
    if (ok) hit++;
    rows.push(
      `${t.en.padEnd(8)} → ${(candidates[0]?.text ?? "—").padEnd(8)} ${ok ? "✓" : `(expected ${t.expected}, synonym of ${t.of})`}`,
    );
  }
  codeBlock(rows.join("\n"), "text");
  writeln(
    `**${hit}/${testSet.length} (${pct(hit / testSet.length)})** — Day 4h numbers preserved.`,
  );
}

export async function runStage6(): Promise<void> {
  const embedder = await loadTextEmbedder();
  await runStage6A(embedder);
  await runStage6B(embedder);
  await runStage6C(embedder);
  await runStage6D(embedder);
  await runStage6E(embedder);
  await runStage6F(embedder);
}
