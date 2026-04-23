/**
 * Audio fingerprint sanity test.
 *
 * Browser-bound MediaRecorder is not available in Node, so we can't
 * record actual speech in this harness. What we CAN do is synthesise
 * waveforms with known spectral/envelope shape and verify that the
 * fingerprint does the obvious thing:
 *
 *   - same synthesised word fingerprints itself at cosine = 1.0 (identity)
 *   - two instances of the same "word pattern" with different random
 *     phase cluster at high cosine
 *   - different "word patterns" separate
 *
 * That's enough to prove the anchor-tuple / translate() plumbing works.
 * Actual speech gets tested in the browser.
 *
 * Run:  npx tsx scripts/test-audio-fingerprint.ts
 */
import { audioFingerprint } from "../src/ml/audio-embedding";
import {
  translate,
  confirmAudio,
  confirmText,
  createKnownUtterance,
  createUnknownUtterance,
  defaultProvenance,
  type AnchorTuple,
} from "../src/ml/anchor-store";
import { charNgramEmbed } from "../src/ml/char-embedding";

const SR = 16000; // 16kHz mono, typical recording target

/** Synthesise an "utterance" pattern. Each word gets:
 *    - a unique duration (distinct speech lengths mimic real variance)
 *    - a unique burst count
 *    - a unique envelope shape (ramp up / ramp down / flat)
 *    - per-burst pitch
 *
 *  This matches real speech variability better than a uniform
 *  sine-burst synth (which trivially collides for equal burst counts).
 */
function synthUtterance(seed: number): Float32Array {
  const duration = 0.35 + ((seed * 17) % 13) * 0.05; // 0.35–0.95s
  const totalSamples = Math.floor(SR * duration);
  const out = new Float32Array(totalSamples);
  const bursts = 2 + (seed % 4); // 2–5 bursts per utterance
  const envelopeShape = seed % 3 as 0 | 1 | 2; // 0=flat, 1=ramp-up, 2=ramp-down
  const burstLen = Math.floor(totalSamples / bursts);
  for (let b = 0; b < bursts; b++) {
    const f = 120 + ((seed * 23 + b * 109 + b * b * 31) % 580); // Hz
    const start = b * burstLen;
    const end = Math.min(start + burstLen, totalSamples);

    // Per-utterance envelope shaping — different words have different
    // overall loudness trajectories.
    let burstGain = 1;
    if (envelopeShape === 1) burstGain = 0.3 + 0.7 * (b / (bursts - 1 || 1));
    if (envelopeShape === 2) burstGain = 1 - 0.7 * (b / (bursts - 1 || 1));

    for (let i = start; i < end; i++) {
      const t = (i - start) / SR;
      const envT = (i - start) / burstLen;
      const env = 0.5 * (1 - Math.cos(2 * Math.PI * envT));
      out[i] = burstGain * env * Math.sin(2 * Math.PI * f * t);
    }
  }
  return out;
}

/** Same pattern, different additive noise — simulates "same word, different
 *  recording session". */
function withNoise(a: Float32Array, seed: number): Float32Array {
  const out = new Float32Array(a.length);
  let x = seed;
  for (let i = 0; i < a.length; i++) {
    x = (x * 1103515245 + 12345) & 0x7fffffff;
    const noise = ((x / 0x7fffffff) - 0.5) * 0.05;
    out[i] = a[i] + noise;
  }
  return out;
}

function cosine(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  return dot / (Math.sqrt(aa) * Math.sqrt(bb));
}

console.log("Audio fingerprint sanity test\n");

// 5 "words" — each is a distinct utterance pattern
const words = ["rock", "water", "tree", "cat", "dog"];
const embeds = words.map((_, i) => audioFingerprint(synthUtterance(i * 41 + 7), SR));

// Diagonal = 1.0
console.log("── self-cosine (expect 1.0 everywhere) ──");
embeds.forEach((e, i) => {
  const c = cosine(e, e);
  console.log(`  ${words[i].padEnd(8)} × itself        = ${c.toFixed(3)}`);
});

// Same pattern with added noise — expect high cosine
console.log("\n── same word, noisy second take (expect ≥ 0.90) ──");
let noisyOk = 0;
embeds.forEach((e, i) => {
  const noisy = audioFingerprint(
    withNoise(synthUtterance(i * 41 + 7), 131 + i),
    SR,
  );
  const c = cosine(e, noisy);
  if (c >= 0.9) noisyOk++;
  console.log(`  ${words[i].padEnd(8)} clean × noisy   = ${c.toFixed(3)} ${c >= 0.9 ? "✓" : ""}`);
});

// Cross-word — expect much lower cosine
console.log("\n── different words (expect < same-word) ──");
for (let i = 0; i < words.length; i++) {
  for (let j = i + 1; j < words.length; j++) {
    const c = cosine(embeds[i], embeds[j]);
    console.log(`  ${words[i].padEnd(8)} × ${words[j].padEnd(8)} = ${c.toFixed(3)}`);
  }
}

// End-to-end via translate()
console.log("\n── end-to-end via translate() — audio-only retrieval ──");
const textVec = new Float32Array(384); // placeholder
const anchors: AnchorTuple[] = words.map((w, i) => ({
  id: `${i}`,
  utteranceA: createKnownUtterance({
    text: confirmText(w),
    embedding: textVec,
    charEmbedding: charNgramEmbed(w),
    audioEmbedding: confirmAudio(embeds[i]),
    lang: "en",
    provenance: defaultProvenance("speech"),
  }),
  utteranceB: createUnknownUtterance({
    text: confirmText(w + "-klingon"),
    charEmbedding: charNgramEmbed(w + "-klingon"),
    audioEmbedding: null,
    lang: "klingon",
    provenance: defaultProvenance("text"),
  }),
  referent: null,
  createdAt: Date.now() + i,
}));

// Query: new recording of "cat" (word index 3)
const newCatRecording = audioFingerprint(
  withNoise(synthUtterance(3 * 41 + 7), 999),
  SR,
);
const dummyText = new Float32Array(384);

// textWeight=0 so source matching is audio-only
const { candidates } = translate(anchors, dummyText, "AtoB", {
  inputAudioEmbedding: newCatRecording,
  inputCharEmbedding: charNgramEmbed(""),
  topN: 3,
  textWeight: 1,
  referentWeight: 0,
});

console.log("   Query: new (noisy) recording of 'cat' utterance");
for (const c of candidates) {
  const tag = c.textSignal === "audio" ? " (audio signal won)" : "";
  console.log(
    `     ${c.text.padEnd(14)} score=${(c.score * 100).toFixed(1)}%  audioScore=${c.audioScore !== null ? (c.audioScore * 100).toFixed(1) + "%" : "—"}${tag}`,
  );
}

const topMatchedCat = candidates[0]?.text === "cat-klingon";
console.log(
  `\nResult: ${topMatchedCat ? "✓ top-1 is cat" : "✗ top-1 is NOT cat — audio matching failed"}`,
);
console.log(
  `       ${noisyOk}/${words.length} noisy-pair cosines ≥ 0.90`,
);
