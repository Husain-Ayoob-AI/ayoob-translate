/**
 * Day-6 novel-word test — your scenario.
 *
 * User teaches 20 (English, Lorem) pairs by pointing at things. Later
 * the user says the 21st (or 50th) word in Lorem that was NEVER paired
 * with any anchor. Expected behaviour: if the new Lorem word shares
 * stems / morphemes with taught Lorem words, the system identifies
 * which taught concept(s) it's related to by char-ngram orthographic
 * similarity — and returns the English meaning of the closest match.
 *
 * This is the mechanism that lets the system "pick up patterns" from
 * the first 20 anchors and decode words it was never explicitly taught.
 *
 * Run:  npx tsx scripts/test-novel-word.ts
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

const TRAIN: { en: string; lorem: string }[] = [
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
  { en: "river", lorem: "melvath" }, // mel + vath(ir) compositional
  { en: "child", lorem: "keli" },
  { en: "eye", lorem: "ast" },
  { en: "hand", lorem: "dren" },
  { en: "foot", lorem: "spor" },
  { en: "night", lorem: "vell" },
  { en: "day", lorem: "sel" },
];

/**
 * Held-out Lorem words the user "says" after teaching. None of these
 * are in the anchor set. Expected result is based on which taught
 * Lorem word shares the most characters — which in a natural pidgin
 * would be the closest meaning.
 */
const NOVEL: { lorem: string; expectedHint: string; why: string }[] = [
  // Morphological suffixes — a plural-like or inflected form of a taught word
  { lorem: "zarla", expectedHint: "rock", why: "zarl + a (possibly plural 'rocks')" },
  { lorem: "melvin", expectedHint: "water", why: "mel (water) + vin (sun) — water of sun?" },
  { lorem: "branetha", expectedHint: "tree", why: "brane + tha — 'trees' or 'tree-like'" },
  { lorem: "pennik", expectedHint: "dog", why: "pen + nik — dog-like / little dog" },
  { lorem: "kalim", expectedHint: "cat", why: "kal + im — cat-like" },

  // Compound / novel combinations from taught stems
  { lorem: "melburn", expectedHint: "water", why: "mel + burn — water + fire → steam?" },
  { lorem: "zarvin", expectedHint: "rock", why: "zar + vin — rock + sun" },
  { lorem: "vellvin", expectedHint: "night", why: "vell (night) + vin (sun) — moonlight?" },

  // Substring insertions
  { lorem: "skorim", expectedHint: "house", why: "skor (house) + im" },
  { lorem: "vathiros", expectedHint: "road", why: "vathir (road) + os suffix" },
];

async function main(): Promise<void> {
  console.log("Day-6 novel-word test — 20 taught + 10 never-taught queries\n");
  const embedder = await loadTextEmbedder();
  const now = Date.now();

  const loremEmbeds = await embedder.embed(TRAIN.map((t) => t.lorem));
  const enEmbeds = await embedder.embed(TRAIN.map((t) => t.en));
  const novelEmbeds = await embedder.embed(NOVEL.map((n) => n.lorem));

  const anchors: AnchorTuple[] = TRAIN.map((t, i) => ({
    id: `${i}`,
    utteranceA: createKnownUtterance({
      text: confirmText(t.en),
      embedding: enEmbeds[i],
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
  void loremEmbeds;

  console.log(
    `Anchors taught: ${TRAIN.map((t) => `${t.lorem}=${t.en}`).join(", ")}\n`,
  );
  console.log(
    `Querying direction: BtoA (user says a Lorem word, expects English back)\n`,
  );

  let stemMatchHit = 0;
  const rows: string[] = [];
  for (let i = 0; i < NOVEL.length; i++) {
    const n = NOVEL[i];
    const vec = novelEmbeds[i];
    const charVec = charNgramEmbed(n.lorem);

    const { candidates } = translate(anchors, vec, "BtoA", {
      inputCharEmbedding: charVec,
      topN: 3,
    });
    const top1 = candidates[0];
    const top1EN = top1?.text ?? "—";
    const top1Signal = top1?.textSignal ?? "—";
    const top1Score = top1?.score ?? 0;
    const e5 = top1?.e5Score ?? 0;
    const ch = top1?.charScore ?? 0;

    const ok = top1EN === n.expectedHint;
    if (ok) stemMatchHit++;

    rows.push(
      `${n.lorem.padEnd(10)} → ${top1EN.padEnd(9)} ${ok ? "✓" : `(expected ${n.expectedHint} — ${n.why})`}\n` +
      `            signal=${top1Signal} e5=${(e5 * 100).toFixed(0)}% char=${(ch * 100).toFixed(0)}% final=${(top1Score * 100).toFixed(0)}%\n` +
      `            top3: ${candidates
        .map((c) => `${c.text}[${c.textSignal}:${(c.score * 100).toFixed(0)}%]`)
        .join(", ")}`,
    );
  }

  console.log(rows.join("\n\n"));
  console.log(
    `\nStem match on top-1: **${stemMatchHit}/${NOVEL.length} (${((stemMatchHit / NOVEL.length) * 100).toFixed(0)}%)**`,
  );
  console.log(
    "\nInterpretation: for novel Lorem words that share substrings with",
  );
  console.log(
    "taught anchors, the char-ngram signal dominates the max-signal score",
  );
  console.log(
    "and the top-1 points to the taught concept whose Lorem string shares",
  );
  console.log(
    "the most morphology. This is the 'picks up patterns' behaviour —",
  );
  console.log(
    "not synthesis of new meanings, but retrieval-by-substring-match.",
  );
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
