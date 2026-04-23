/**
 * Fixture data for the test suite — constructed languages.
 *
 * Four invented languages, each mapping the same 20 English roots + 8
 * held-out semantic generalisations. Only the target orthography changes
 * across languages; English source stays constant so source-side NN
 * retrieval semantics are identical across tests.
 */

export interface LangPair {
  en: string;
  tgt: string;
}

export interface HeldOutCase {
  en: string;
  expected: string;
  note: string;
}

/** 20 roots shared by every constructed language. */
const ROOTS = [
  "rock",
  "water",
  "tree",
  "cat",
  "dog",
  "house",
  "fire",
  "sun",
  "moon",
  "road",
  "bird",
  "fish",
  "mountain",
  "river",
  "child",
  "eye",
  "hand",
  "foot",
  "night",
  "day",
] as const;

// Each language defines its own target strings in the same order as ROOTS.

const LOREM_TARGETS: readonly string[] = [
  "zarl",
  "mel",
  "brane",
  "kal",
  "pen",
  "skor",
  "burn",
  "vin",
  "luma",
  "vathir",
  "quel",
  "nath",
  "krumm",
  "melvath",
  "keli",
  "ast",
  "dren",
  "spor",
  "vell",
  "sel",
];

/**
 * Dots — orthography is only `. - : ;` and spaces. Pure ASCII-punctuation;
 * multilingual-e5 almost certainly tokenises these as end-of-sentence noise.
 * Strongest stress test for Latin-script bias.
 */
const DOTS_TARGETS: readonly string[] = [
  "..-",
  ".-.",
  "...",
  "-.-",
  "...-",
  ":..",
  ".-",
  "-",
  ".:",
  "--.",
  "--.-",
  ".-.-",
  "-..-",
  ".-..",
  "-.:",
  ":-",
  ":.-",
  ":-.",
  ":.:",
  "-:-",
];

/**
 * CJK-random — random CJK unicode characters e5 has seen almost nothing of.
 * All drawn from the CJK Unified Ideographs Extension B block (20000–2A6DF)
 * so they're guaranteed out-of-distribution.
 */
const CJK_TARGETS: readonly string[] = [
  "𠀀",
  "𠀁",
  "𠀂",
  "𠀃",
  "𠀄",
  "𠀅",
  "𠀆",
  "𠀇",
  "𠀈",
  "𠀉",
  "𠁌",
  "𠁍",
  "𠁎",
  "𠁏",
  "𠁐",
  "𠂀",
  "𠂁",
  "𠂂",
  "𠂃",
  "𠂄",
];

/**
 * Emoji — pictographic target orthography. Not random: each emoji
 * semantically matches its English root, so e5's byte-fallback might
 * accidentally give structured embeddings here. Included as a
 * contrastive case.
 */
const EMOJI_TARGETS: readonly string[] = [
  "🗿",
  "💧",
  "🌳",
  "🐈",
  "🐕",
  "🏠",
  "🔥",
  "☀️",
  "🌙",
  "🛣️",
  "🐦",
  "🐟",
  "⛰️",
  "🏞️",
  "🧒",
  "👁️",
  "🖐️",
  "🦶",
  "🌃",
  "☀️",
];

function makePairs(targets: readonly string[]): LangPair[] {
  return ROOTS.map((en, i) => ({ en, tgt: targets[i] }));
}

export const LANGUAGES: {
  name: string;
  description: string;
  train: LangPair[];
}[] = [
  {
    name: "Lorem",
    description: "Latin-letter invented language, phonotactic-sounding",
    train: makePairs(LOREM_TARGETS),
  },
  {
    name: "Dots",
    description: "Punctuation-only orthography (. - : ; and combinations)",
    train: makePairs(DOTS_TARGETS),
  },
  {
    name: "CJK-random",
    description: "CJK Unified Ideographs Extension B (out-of-distribution for e5)",
    train: makePairs(CJK_TARGETS),
  },
  {
    name: "Emoji",
    description: "Pictographic orthography — semantic match to English root",
    train: makePairs(EMOJI_TARGETS),
  },
];

/** Held-out semantic generalisations. Same for every language. */
export const GENERALISE: HeldOutCase[] = [
  { en: "stone", expected: "rock", note: "synonym" },
  { en: "puppy", expected: "dog", note: "young dog" },
  { en: "kitten", expected: "cat", note: "young cat" },
  { en: "star", expected: "sun", note: "closest to sun" },
  { en: "ocean", expected: "water", note: "closest to water" },
  { en: "forest", expected: "tree", note: "closest to tree" },
  { en: "home", expected: "house", note: "synonym" },
  { en: "flame", expected: "fire", note: "synonym" },
];

/** Homonyms for Stage 1E / 2B — same English, two meanings. */
export interface HomonymCase {
  en: string;
  meanings: { senseLabel: string; targetLorem: string; imageHint: string }[];
}
export const HOMONYMS: HomonymCase[] = [
  {
    en: "bank",
    meanings: [
      {
        senseLabel: "river edge",
        targetLorem: "ruber",
        imageHint: "river bank",
      },
      {
        senseLabel: "financial",
        targetLorem: "kurz",
        imageHint: "money/bills",
      },
    ],
  },
  {
    en: "mouse",
    meanings: [
      {
        senseLabel: "animal",
        targetLorem: "norzu",
        imageHint: "mouse animal",
      },
      {
        senseLabel: "computer",
        targetLorem: "klikki",
        imageHint: "computer mouse",
      },
    ],
  },
];
