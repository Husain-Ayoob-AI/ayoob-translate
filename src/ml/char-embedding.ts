/**
 * Character n-gram hashing embedder — the "unknown language" fallback.
 *
 * Motivation. Multilingual-e5-small has never seen Eridian, an undocumented
 * Amazonian language, or the made-up pidgin two aid workers speak to each
 * other in a refugee camp. For those cases the pretrained encoder hands
 * back essentially-random vectors (driven by byte-level subword fallback,
 * not semantics) and Procrustes has nothing to align. We need a structured
 * representation that works on *any* Unicode input without pretraining.
 *
 * Approach. For each utterance, enumerate character n-grams (2/3/4) with
 * word-boundary padding, hash each to a bucket of a fixed-dim vector via
 * a deterministic FNV-1a hash, increment counts, L2-normalise. This is the
 * hashing trick (Weinberger et al. 2009) applied at character level — same
 * idea as fastText's subword features without the pretrained embedding.
 *
 * Properties:
 *   - Orthographically similar words get similar vectors (shared n-grams).
 *   - Morphologically related words (singular/plural, tense) cluster by
 *     shared root n-grams automatically — no morfology induction needed.
 *   - Works on any script: Latin, CJK, Arabic, Devanagari, Cherokee, made-up.
 *   - Deterministic, side-effect-free, synchronous. No model to download.
 *
 * This is NOT a substitute for a real language model once a language has
 * a corpus. It's the cold-start embedding for a language that has nothing.
 * When an unknown language accumulates enough anchors + monolingual text
 * within a session, Day-6+ work will replace this with a per-session
 * online-trained subword model. For now, char-ngram is enough to prove
 * that the mechanism from AGENTS.md §2 works from zero pretrained priors.
 */

export const CHAR_EMBED_DIM = 384; // matches multilingual-e5-small so Procrustes math is dim-consistent
const PAD = "\u0001"; // non-printing sentinel used only for n-gram padding

/** FNV-1a 32-bit over a string. Deterministic, fast, zero-dep. */
function fnv1a(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

/** Second hash for sign, as in the standard hashing-trick formulation. */
function fnv1aSign(s: string): 1 | -1 {
  const h = fnv1a("+" + s);
  return (h & 1) === 0 ? 1 : -1;
}

/**
 * Character n-gram hashing embedding. L2-normalised; dim-compatible with
 * multilingual-e5-small so it drops into the same Procrustes pipeline.
 *
 * `ns` default 2/3/4 balances morpheme-ish grain with generalisation.
 */
export function charNgramEmbed(
  text: string,
  dim: number = CHAR_EMBED_DIM,
  ns: readonly number[] = [2, 3, 4],
): Float32Array {
  const normalised = (PAD + text.trim().toLowerCase() + PAD).normalize("NFC");
  const vec = new Float32Array(dim);
  for (const n of ns) {
    if (n <= 0 || n > normalised.length) continue;
    for (let i = 0; i + n <= normalised.length; i++) {
      const gram = normalised.slice(i, i + n);
      const idx = fnv1a(gram) % dim;
      vec[idx] += fnv1aSign(gram);
    }
  }
  let sq = 0;
  for (const x of vec) sq += x * x;
  const norm = Math.sqrt(sq);
  if (norm === 0) return vec;
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i++) out[i] = vec[i] / norm;
  return out;
}

/**
 * True when the language should use the char-ngram fallback instead of a
 * pretrained multilingual encoder. Today: only "unknown".
 *
 * Later, this can also trigger on (a) an explicit low-confidence signal
 * from the pretrained encoder, (b) a user-declared "this language is not
 * in the list" flag, or (c) a sufficient monolingual-corpus threshold to
 * train a per-session subword model.
 */
export function shouldUseCharEmbedding(lang: string): boolean {
  return lang === "unknown";
}
