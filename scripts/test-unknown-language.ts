/**
 * Unknown-language bootstrap — Day 4h.
 *
 * Drives the actual product `translate()` function (source-side NN retrieval
 * with referent weighting) against a constructed language ("Lorem") that
 * multilingual-e5 has never seen. The target embedding on each anchor is
 * whatever e5 hallucinates from byte-fallback — total nonsense — but
 * source-NN never reads it, so recall + semantic generalisation come through
 * clean.
 *
 * Run:  npx tsx scripts/test-unknown-language.ts
 */
import { loadTextEmbedder } from "../src/ml/text-embedding";
import {
  translate,
  confirmText,
  createKnownUtterance,
  createUnknownUtterance,
  defaultProvenance,
  type AnchorTuple,
} from "../src/ml/anchor-store";
import { charNgramEmbed } from "../src/ml/char-embedding";

interface Pair {
  en: string;
  lorem: string;
}

/** Invented language with simple suffix morphology. e5 has never seen these. */
const TRAIN: Pair[] = [
  { en: "rock", lorem: "zarl" },
  { en: "water", lorem: "mel" },
  { en: "tree", lorem: "brane" },
  { en: "cat", lorem: "kal" },
  { en: "dog", lorem: "pen" },
  { en: "house", lorem: "skor" },
  { en: "fire", lorem: "burn" },
  { en: "sun", lorem: "vin" },
  { en: "moon", lorem: "luma" },
  { en: "road", lorem: "vathir" },
  { en: "bird", lorem: "quel" },
  { en: "fish", lorem: "nath" },
  { en: "mountain", lorem: "krumm" },
  { en: "river", lorem: "melvath" },
  { en: "child", lorem: "keli" },
  { en: "eye", lorem: "ast" },
  { en: "hand", lorem: "dren" },
  { en: "foot", lorem: "spor" },
  { en: "night", lorem: "vell" },
  { en: "day", lorem: "sel" },
];

const RECALL: { en: string; expected: string }[] = TRAIN.map((t) => ({
  en: t.en,
  expected: t.lorem,
}));

const GENERALISE: { en: string; expected: string; note: string }[] = [
  { en: "stone", expected: "zarl", note: "synonym of rock" },
  { en: "puppy", expected: "pen", note: "young dog" },
  { en: "kitten", expected: "kal", note: "young cat" },
  { en: "star", expected: "vin", note: "closest to sun" },
  { en: "ocean", expected: "mel", note: "closest to water" },
  { en: "forest", expected: "brane", note: "closest to tree" },
  { en: "home", expected: "skor", note: "synonym of house" },
  { en: "flame", expected: "burn", note: "synonym of fire" },
];

async function main(): Promise<void> {
  console.log("Ayoob Translate · Unknown-language bootstrap (Day 4h)\n");
  console.log(
    `Anchors (English → Lorem, a language multilingual-e5 has never seen): ${TRAIN.length}`,
  );
  console.log(
    `RECALL queries: ${RECALL.length}   GENERALISE queries: ${GENERALISE.length}\n`,
  );

  const embedder = await loadTextEmbedder();
  const uniqueEn = Array.from(
    new Set([...TRAIN.map((t) => t.en), ...GENERALISE.map((t) => t.en)]),
  );
  const uniqueLorem = Array.from(new Set(TRAIN.map((t) => t.lorem)));

  const enEmbeds = await embedder.embed(uniqueEn);
  const loremEmbeds = await embedder.embed(uniqueLorem); // byte-fallback noise — unused by source-NN
  const enVec = new Map<string, Float32Array>();
  uniqueEn.forEach((w, i) => enVec.set(w, enEmbeds[i]));
  const loremVec = new Map<string, Float32Array>();
  uniqueLorem.forEach((w, i) => loremVec.set(w, loremEmbeds[i]));

  const now = Date.now();
  const anchors: AnchorTuple[] = TRAIN.map((t, i) => ({
    id: `${i}`,
    utteranceA: createKnownUtterance({
      text: confirmText(t.en),
      embedding: enVec.get(t.en)!,
      charEmbedding: charNgramEmbed(t.en),
      audioEmbedding: null,
      lang: "en",
      provenance: defaultProvenance("text"),
    }),
    utteranceB: createUnknownUtterance({
      text: confirmText(t.lorem),
      charEmbedding: charNgramEmbed(t.lorem),
      audioEmbedding: null,
      lang: "unknown",
      provenance: defaultProvenance("text"),
    }),
    referent: null,
    createdAt: now + i,
  }));
  void loremVec;

  async function evalSet(
    title: string,
    tests: readonly { en: string; expected: string; note?: string }[],
  ): Promise<{ top1: number; top3: number }> {
    let top1 = 0;
    let top3 = 0;
    const rows: string[] = [];
    for (const t of tests) {
      const q = enVec.get(t.en) ?? (await embedder.embed([t.en]))[0];
      const { candidates } = translate(anchors, q, "AtoB", { topN: 3 });
      const ranked = candidates.map((c) => c.text);
      const hit1 = ranked[0] === t.expected;
      const hit3 = ranked.includes(t.expected);
      if (hit1) top1++;
      if (hit3) top3++;
      const tail = hit1
        ? "✓"
        : `(expected ${t.expected}${t.note ? `, ${t.note}` : ""}, got top3 ${ranked.join("/")})`;
      rows.push(`    ${t.en.padEnd(10)} → ${ranked[0].padEnd(8)} ${tail}`);
    }
    console.log(`  ${title}`);
    for (const r of rows) console.log(r);
    console.log(
      `    top-1 ${top1}/${tests.length} (${((top1 / tests.length) * 100).toFixed(0)}%)  top-3 ${top3}/${tests.length} (${((top3 / tests.length) * 100).toFixed(0)}%)\n`,
    );
    return { top1: top1 / tests.length, top3: top3 / tests.length };
  }

  console.log("══ RECALL — query the exact taught word ══\n");
  const rc = await evalSet("translate() (source-NN)", RECALL);
  console.log("══ GENERALISE — query an unseen synonym/relation ══\n");
  const gn = await evalSet("translate() (source-NN)", GENERALISE);

  console.log("─────────────────────────────────────────────");
  console.log("Summary (source-NN on an unknown target language):");
  console.log(
    `  RECALL      top-1 ${(rc.top1 * 100).toFixed(0)}%   top-3 ${(rc.top3 * 100).toFixed(0)}%`,
  );
  console.log(
    `  GENERALISE  top-1 ${(gn.top1 * 100).toFixed(0)}%   top-3 ${(gn.top3 * 100).toFixed(0)}%`,
  );
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
