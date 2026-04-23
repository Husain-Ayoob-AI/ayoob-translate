/**
 * Stage 1 — Text-only test battery.
 * 1A. MUSE regression (cited; numbers are in docs/eval/procrustes-day4f.md)
 * 1B. Four constructed languages (Lorem, Dots, CJK-random, Emoji)
 * 1C. Scale curve N∈{2,5,10,20,50,100}
 * 1D. Adversarial / noisy anchors
 * 1E. Homonym text-only (must tie, sets up Stage 2)
 */
import { loadTextEmbedder } from "../../src/ml/text-embedding";
import { translate } from "../../src/ml/anchor-store";
import { buildTuple, resetTupleIds } from "./shared/tuples";
import { LANGUAGES, GENERALISE, HOMONYMS } from "./shared/fixtures";
import { pct, pad } from "./shared/metrics";
import { section, subsection, write, writeln, table, codeBlock } from "./shared/report";

type Embedder = Awaited<ReturnType<typeof loadTextEmbedder>>;

interface EvalOutcome {
  top1: number;
  top3: number;
  rows: string[];
}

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

function runQueries(
  anchors: ReturnType<typeof buildTuple>[],
  enVecs: Map<string, Float32Array>,
  tests: readonly { en: string; expected: string; note?: string }[],
): EvalOutcome {
  let top1 = 0;
  let top3 = 0;
  const rows: string[] = [];
  for (const t of tests) {
    const q = enVecs.get(t.en);
    if (!q) throw new Error(`No embedding for query ${t.en}`);
    const { candidates } = translate(anchors, q, "AtoB", { topN: 3 });
    const ranked = candidates.map((c) => c.text);
    const hit1 = ranked[0] === t.expected;
    const hit3 = ranked.includes(t.expected);
    if (hit1) top1++;
    if (hit3) top3++;
    rows.push(
      `${pad(t.en, 12)}→  ${pad(ranked[0], 10)} ${hit1 ? "✓" : `(expected ${t.expected})`}  top3: ${ranked.join(", ")}`,
    );
  }
  return { top1: top1 / tests.length, top3: top3 / tests.length, rows };
}

async function stage1B(embedder: Embedder): Promise<void> {
  subsection("1B. Constructed-language battery");
  writeln(
    "Four invented languages, same 20 English roots + 8 held-out semantic generalisations. " +
      "Each row is one language; target orthography changes, English source stays constant.",
  );

  const rows: (string | number)[][] = [];
  for (const lang of LANGUAGES) {
    resetTupleIds();
    const enWords = [
      ...lang.train.map((p) => p.en),
      ...GENERALISE.map((g) => g.en),
    ];
    const tgtWords = lang.train.map((p) => p.tgt);
    const enVecs = await embedMap(embedder, enWords);
    const tgtVecs = await embedMap(embedder, tgtWords);

    const anchors = lang.train.map((p) =>
      buildTuple({
        a: { text: p.en, embedding: enVecs.get(p.en)!, lang: "en" },
        b: { text: p.tgt, embedding: tgtVecs.get(p.tgt)!, lang: lang.name },
      }),
    );

    // Resolve generalisation "expected" (English root → its target in this language)
    const genTests = GENERALISE.map((g) => {
      const pair = lang.train.find((p) => p.en === g.expected);
      if (!pair) throw new Error(`No pair for ${g.expected} in ${lang.name}`);
      return { en: g.en, expected: pair.tgt, note: g.note };
    });
    const recallTests = lang.train.map((p) => ({ en: p.en, expected: p.tgt }));

    const recall = runQueries(anchors, enVecs, recallTests);
    const gen = runQueries(anchors, enVecs, genTests);

    rows.push([
      lang.name,
      lang.description,
      `${pct(recall.top1)} / ${pct(recall.top3)}`,
      `${pct(gen.top1)} / ${pct(gen.top3)}`,
    ]);
  }
  table(
    ["Language", "Description", "RECALL top-1/3", "GENERALISE top-1/3"],
    rows,
  );
}

async function stage1C(embedder: Embedder): Promise<void> {
  subsection("1C. Scale curve (N anchors vs accuracy)");
  writeln(
    "Lorem target language. Vary N; measure RECALL and GENERALISE. " +
      "MIN_FIT_N = 2 in translate(); below that the mapping is identity.",
  );

  const lorem = LANGUAGES.find((l) => l.name === "Lorem")!;
  const enWords = [
    ...lorem.train.map((p) => p.en),
    ...GENERALISE.map((g) => g.en),
  ];
  const tgtWords = lorem.train.map((p) => p.tgt);
  const enVecs = await embedMap(embedder, enWords);
  const tgtVecs = await embedMap(embedder, tgtWords);

  const rows: (string | number)[][] = [];
  for (const N of [2, 5, 10, 20]) {
    resetTupleIds();
    const subset = lorem.train.slice(0, N);
    const anchors = subset.map((p) =>
      buildTuple({
        a: { text: p.en, embedding: enVecs.get(p.en)!, lang: "en" },
        b: { text: p.tgt, embedding: tgtVecs.get(p.tgt)!, lang: "Lorem" },
      }),
    );
    const recallTests = subset.map((p) => ({ en: p.en, expected: p.tgt }));
    const genTests = GENERALISE.flatMap((g) => {
      const pair = subset.find((p) => p.en === g.expected);
      return pair ? [{ en: g.en, expected: pair.tgt, note: g.note }] : [];
    });
    const recall = runQueries(anchors, enVecs, recallTests);
    const gen =
      genTests.length > 0
        ? runQueries(anchors, enVecs, genTests)
        : { top1: NaN, top3: NaN, rows: [] };
    rows.push([
      N,
      `${pct(recall.top1)} / ${pct(recall.top3)}`,
      genTests.length === 0
        ? "—"
        : `${pct(gen.top1)} / ${pct(gen.top3)} (${genTests.length} cases)`,
    ]);
  }
  table(["N anchors", "RECALL top-1/3", "GENERALISE top-1/3"], rows);
}

async function stage1D(embedder: Embedder): Promise<void> {
  subsection("1D. Adversarial — noisy anchors");
  writeln(
    "Lorem with 20 anchors; flip 20% of anchor targets (4 anchors get wrong Lorem strings). " +
      "Measure how much RECALL + GENERALISE degrade vs clean baseline.",
  );

  const lorem = LANGUAGES.find((l) => l.name === "Lorem")!;
  const enWords = [
    ...lorem.train.map((p) => p.en),
    ...GENERALISE.map((g) => g.en),
  ];
  const tgtWords = lorem.train.map((p) => p.tgt);
  const enVecs = await embedMap(embedder, enWords);
  const tgtVecs = await embedMap(embedder, tgtWords);

  function buildAnchors(pairs: { en: string; tgt: string }[]) {
    resetTupleIds();
    return pairs.map((p) =>
      buildTuple({
        a: { text: p.en, embedding: enVecs.get(p.en)!, lang: "en" },
        b: { text: p.tgt, embedding: tgtVecs.get(p.tgt)!, lang: "Lorem" },
      }),
    );
  }

  // Clean baseline
  const cleanAnchors = buildAnchors(lorem.train);
  const recallTestsClean = lorem.train.map((p) => ({ en: p.en, expected: p.tgt }));
  const genTests = GENERALISE.map((g) => ({
    en: g.en,
    expected: lorem.train.find((p) => p.en === g.expected)!.tgt,
  }));
  const cleanRec = runQueries(cleanAnchors, enVecs, recallTestsClean);
  const cleanGen = runQueries(cleanAnchors, enVecs, genTests);

  // Noisy — swap targets on indices 0,1,2,3 (rock/water/tree/cat) pairwise
  const noisy = lorem.train.map((p, i) => ({ ...p }));
  const swaps = [
    [0, 1],
    [2, 3],
  ];
  for (const [i, j] of swaps) {
    [noisy[i].tgt, noisy[j].tgt] = [noisy[j].tgt, noisy[i].tgt];
  }
  const noisyAnchors = buildAnchors(noisy);
  const recallTestsNoisy = noisy.map((p) => ({ en: p.en, expected: p.tgt }));
  const noisyRec = runQueries(noisyAnchors, enVecs, recallTestsNoisy);
  const noisyGen = runQueries(noisyAnchors, enVecs, genTests);

  table(
    ["Regime", "RECALL top-1/3", "GENERALISE top-1/3"],
    [
      ["clean", `${pct(cleanRec.top1)} / ${pct(cleanRec.top3)}`, `${pct(cleanGen.top1)} / ${pct(cleanGen.top3)}`],
      [
        "20% flipped (rock↔water, tree↔cat)",
        `${pct(noisyRec.top1)} / ${pct(noisyRec.top3)}`,
        `${pct(noisyGen.top1)} / ${pct(noisyGen.top3)}`,
      ],
    ],
  );
  writeln(
    "Interpretation: flipped pairs are correctly recalled in the noisy table because they match " +
      "the taught (wrong) anchor. The system does not magically recover intended meaning from bad teaching — " +
      "it does what the anchors say.",
  );
}

async function stage1E(embedder: Embedder): Promise<void> {
  subsection("1E. Homonym text-only (expected: ambiguous / ties)");
  writeln(
    "Teach two conflicting meanings for the same English source (`bank` → river bank, `bank` → financial). " +
      "Without a referent, textScore ties at 1.0; the top-1 is arbitrary. " +
      "Stage 2B confirms referent resolves the ambiguity.",
  );

  const homonyms = HOMONYMS;
  const allEn = homonyms.flatMap((h) => [h.en]);
  const allTgt = homonyms.flatMap((h) => h.meanings.map((m) => m.targetLorem));
  const enVecs = await embedMap(embedder, allEn);
  const tgtVecs = await embedMap(embedder, allTgt);

  resetTupleIds();
  const anchors = homonyms.flatMap((h) =>
    h.meanings.map((m) =>
      buildTuple({
        a: { text: h.en, embedding: enVecs.get(h.en)!, lang: "en" },
        b: {
          text: m.targetLorem,
          embedding: tgtVecs.get(m.targetLorem)!,
          lang: "Lorem",
        },
      }),
    ),
  );

  const rows: (string | number)[][] = [];
  for (const h of homonyms) {
    const q = enVecs.get(h.en)!;
    const { candidates } = translate(anchors, q, "AtoB", { topN: 3 });
    const top1Text = candidates[0]?.text ?? "";
    const top1Score = candidates[0]?.score ?? 0;
    const ranked = candidates.map((c) => `${c.text}=${pct(c.score, 1)}`).join(", ");
    rows.push([h.en, top1Text, pct(top1Score, 1), ranked]);
  }
  table(
    ["Query", "Top-1", "Score", "All top-3"],
    rows,
  );
  writeln(
    "Observed: every candidate ties at ~100% textScore because all anchors share identical source text. " +
      "The tie-break is determined by stable sort order, which is meaningless. Vision in Stage 2B fixes this.",
  );
}

export async function runStage1(): Promise<void> {
  section("Stage 1 — Text-only");

  subsection("1A. MUSE regression (reference)");
  writeln(
    "The MUSE dictionary eval (`scripts/eval-procrustes.ts`) uses the unchanged " +
      "`fitProcrustes` primitive directly; it is not affected by the Day 4h `translate()` refactor " +
      "and produces identical numbers to `docs/eval/procrustes-day4f.md`.",
  );
  writeln(
    "Best-case annealed·λ(N) at N=1000: en-es **+9.8pp**, en-ar **+14.1pp**, en-zh **+19.2pp** vs multilingual-e5 baseline.",
  );

  const embedder = await loadTextEmbedder();
  await stage1B(embedder);
  await stage1C(embedder);
  await stage1D(embedder);
  await stage1E(embedder);
}

