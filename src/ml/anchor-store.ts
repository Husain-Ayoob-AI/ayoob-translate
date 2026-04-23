/**
 * Anchor store — pure logic, UI-independent.
 *
 * Implements claim 1 and claim 1B of the provisional filing (v4). Each
 * construct is annotated with the claim clause it maps to.
 *
 *   ConfirmedText / ConfirmedAudio        — claim 1(b) confirmation gate
 *   UtteranceProvenance                   — claim 1(d)(iv) metadata
 *   Utterance (discriminated union)       — claim 1(d) + dependent 5
 *   AnchorTuple                           — claim 1(d) storage
 *   translate()                           — claim 1(e) + wherein 1 + dep 2, 3, 4
 *   fitMappingFromAnchors                 — retained for future extended-pool
 *                                           retrieval (not on critical path)
 */
import {
  fitProcrustes,
  identityMapping,
  defaultLambdaSchedule,
  type Mapping,
} from "@/ml/procrustes";

/* ────────────────────────────────────────────────────────────────
 * Claim 1(b) — confirmation gate as branded types.
 *
 * A string reaches ConfirmedText status only via confirmText(), called
 * (i) when the UI receives explicit user confirmation of an ASR
 * transcription, or (ii) when the user types directly — per claim 1(b),
 * "the act of typed submission shall constitute said confirmation."
 *
 * A Float32Array reaches ConfirmedAudio status only via confirmAudio(),
 * called after the user confirms a recording corresponds to the intended
 * utterance (the PHM pure-audio case, claim 1(b) second disjunct).
 * ──────────────────────────────────────────────────────────────── */

export type ConfirmedText = string & { readonly __confirmedText: unique symbol };
export type ConfirmedAudio = Float32Array & { readonly __confirmedAudio: unique symbol };

export function confirmText(raw: string): ConfirmedText {
  const s = raw.trim();
  if (!s) throw new Error("ConfirmedText requires non-empty string");
  return s as ConfirmedText;
}

export function confirmAudio(fingerprint: Float32Array): ConfirmedAudio {
  if (fingerprint.length === 0) {
    throw new Error("ConfirmedAudio requires non-empty fingerprint");
  }
  return fingerprint as ConfirmedAudio;
}

/* ────────────────────────────────────────────────────────────────
 * Claim 1(d)(iv) — per-utterance metadata.
 *
 * `inputModality` disambiguates "typed, no ASR ran" from "spoke, ASR
 * failed" — structural input for dependent claim 3.
 * ──────────────────────────────────────────────────────────────── */

export interface UtteranceProvenance {
  sessionId: string;
  participantUid: string;
  communityId: string | null;
  inputModality: "speech" | "text" | "sign" | "gesture";
  /** Null iff inputModality !== "speech". */
  asrConfidence: number | null;
  wasEdited: boolean;
  confirmedAt: number;
}

/** Stub provenance for local/single-user mode. Replaced with real
 *  session/participant identifiers when Firebase sync lands. */
export function defaultProvenance(
  inputModality: UtteranceProvenance["inputModality"],
): UtteranceProvenance {
  return {
    sessionId: "local",
    participantUid: "local-user",
    communityId: null,
    inputModality,
    asrConfidence: null,
    wasEdited: false,
    confirmedAt: Date.now(),
  };
}

/* ────────────────────────────────────────────────────────────────
 * Claim 1(d) — Utterance as discriminated union.
 *
 *   kind: "known"   — a pretrained encoder is available for this
 *                     language, so a pretrained semantic embedding is
 *                     stored alongside the character-n-gram and audio
 *                     fingerprint source-side components.
 *   kind: "unknown" — dependent claim 5: language has NO pretrained
 *                     encoder. The `embedding` field does not exist on
 *                     this variant — no code path can read byte-fallback
 *                     noise as meaningful semantics.
 *
 * `lang` is a free label on both variants. A field linguist bootstrapping
 * Pirahã: kind="unknown", lang="Pirahã". Unspecified: kind="unknown",
 * lang="unspecified". Structural fact (encoder presence) is carried by
 * `kind`, not by the label.
 * ──────────────────────────────────────────────────────────────── */

interface UtteranceCommon {
  /** Null iff audio-only (claim 1(b) second disjunct). */
  text: ConfirmedText | null;
  /** Null iff text is null. */
  charEmbedding: Float32Array | null;
  audioEmbedding: ConfirmedAudio | null;
  provenance: UtteranceProvenance;
}

export type Utterance =
  | (UtteranceCommon & { kind: "known"; lang: string; embedding: Float32Array })
  | (UtteranceCommon & { kind: "unknown"; lang: string });

/**
 * Factories require pre-branded ConfirmedText and ConfirmedAudio. This
 * forces every call-site — UI, tests, scripts — to explicitly call
 * confirmText() / confirmAudio() before constructing an Utterance.
 * The confirm act is therefore visible at every storage boundary,
 * not hidden inside the factory.
 */
export function createKnownUtterance(args: {
  text: ConfirmedText;
  embedding: Float32Array;
  charEmbedding: Float32Array;
  audioEmbedding: ConfirmedAudio | null;
  lang: string;
  provenance: UtteranceProvenance;
}): Utterance {
  return {
    kind: "known",
    text: args.text,
    embedding: args.embedding,
    charEmbedding: args.charEmbedding,
    audioEmbedding: args.audioEmbedding,
    lang: args.lang,
    provenance: args.provenance,
  };
}

export function createUnknownUtterance(args: {
  text: ConfirmedText | null;
  charEmbedding: Float32Array | null;
  audioEmbedding: ConfirmedAudio | null;
  lang: string;
  provenance: UtteranceProvenance;
}): Utterance {
  if (args.text === null && args.audioEmbedding === null) {
    throw new Error(
      "Utterance must carry at least one of: confirmed text, confirmed audio",
    );
  }
  if ((args.text === null) !== (args.charEmbedding === null)) {
    throw new Error("charEmbedding must be non-null iff text is non-null");
  }
  return {
    kind: "unknown",
    text: args.text,
    charEmbedding: args.charEmbedding,
    audioEmbedding: args.audioEmbedding,
    lang: args.lang,
    provenance: args.provenance,
  };
}

/* ────────────────────────────────────────────────────────────────
 * Claim 1(c) — referent captured in response to a user-indication.
 *
 * Multi-photo per anchor: the user captures 2–3 views of the same
 * referent; retrieval uses max-over-views which is cleaner than any
 * single-photo prototype.
 * ──────────────────────────────────────────────────────────────── */

export interface Referent {
  embeddings: Float32Array[];
  thumbnailDataUrls: string[];
  modality: "vision" | "audio" | "haptic" | "sensor" | "location";
}

export interface AnchorTuple {
  id: string;
  utteranceA: Utterance;
  utteranceB: Utterance;
  referent: Referent | null;
  createdAt: number;
}

/* ────────────────────────────────────────────────────────────────
 * Translation output shape.
 * ──────────────────────────────────────────────────────────────── */

export interface TranslationCandidate {
  text: string;
  /** Final ranking score in [−1, 1]. */
  score: number;
  /** Margin (top1 − top2) on the first candidate; null on the rest. */
  confidence: number | null;
  /** Source-side max-signal score (dependent claim 2). */
  textScore: number;
  /** Which source-side lane won. "none" when no lane available. */
  textSignal: "e5" | "char" | "audio" | "tie" | "none";
  /** Per-lane cosines; null when the lane is unavailable on this pair. */
  e5Score: number | null;
  charScore: number | null;
  audioScore: number | null;
  /** Referent-space cosine (wherein 1); null when unavailable. */
  referentScore: number | null;
  source: "grounded" | "pretrained";
}

export interface TranslationResult {
  input: string;
  fromLang: string;
  toLang: string;
  candidates: TranslationCandidate[];
  usedMapping: boolean;
  anchorCount: number;
  usedReferent: boolean;
}

export const TEXT_WEIGHT = 0.7;
export const REFERENT_WEIGHT = 0.3;
export const MIN_FIT_N = 2;

/* ────────────────────────────────────────────────────────────────
 * Legacy fit path — retained for future extended-pool retrieval
 * (monolingual target corpus, subword lexicon). Skips anchors whose
 * either side is "unknown" since Procrustes needs embeddings.
 * ──────────────────────────────────────────────────────────────── */

type KnownUtterance = Extract<Utterance, { kind: "known" }>;

export function fitMappingFromAnchors(
  anchors: readonly AnchorTuple[],
  direction: "AtoB" | "BtoA",
  dim: number,
): Mapping {
  const eligible = anchors.filter(
    (a): a is AnchorTuple & {
      utteranceA: KnownUtterance;
      utteranceB: KnownUtterance;
    } => a.utteranceA.kind === "known" && a.utteranceB.kind === "known",
  );
  if (eligible.length < MIN_FIT_N) {
    return identityMapping(dim);
  }
  const pairs = eligible.map((a) =>
    direction === "AtoB"
      ? { x: a.utteranceA.embedding, y: a.utteranceB.embedding }
      : { x: a.utteranceB.embedding, y: a.utteranceA.embedding },
  );
  return fitProcrustes(pairs, {
    identityPriorWeight: defaultLambdaSchedule(pairs.length, dim),
  });
}

function cosine(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let k = 0; k < a.length; k++) s += a[k] * b[k];
  return s;
}

/**
 * Translate a query through the current anchor set.
 *
 * Claim 1(e) + wherein 1 + dependent claims 2, 3, 4. Retrieval is
 * per-anchor source-side nearest-neighbour over whichever source-side
 * lanes (e5, char-ngram, audio) happen to be available.
 *
 * Four (sourceKind, targetKind) branches are asserted exhaustive below.
 * The math is shared: a branch has a missing lane when its source kind
 * is "unknown" (no e5), so the max-signal aggregation naturally falls
 * through to char-ngram or audio. Target kind only affects what text
 * is returned, never how ranking is computed — per dependent claim 4,
 * target-side embedding is never read in any branch.
 *
 *   known→known     — claim 1 standard path (tourist, both languages
 *                     have pretrained encoders)
 *   known→unknown   — claim 1 + dep 5 (user's side has encoder; PHM
 *                     target does not; returning the undocumented text)
 *   unknown→known   — dep 5 (alien query side; no e5 on source; char +
 *                     audio drive retrieval)
 *   unknown→unknown — dep 5 (double-alien; no equivalent in any cited
 *                     BLI prior art — both sides lose pretrained encoder)
 */
export function translate(
  anchors: readonly AnchorTuple[],
  inputEmbedding: Float32Array | null,
  direction: "AtoB" | "BtoA",
  opts: {
    inputCharEmbedding?: Float32Array | null;
    inputAudioEmbedding?: Float32Array | null;
    queryReferent?: Float32Array | null;
    topN?: number;
    textWeight?: number;
    referentWeight?: number;
  } = {},
): { candidates: TranslationCandidate[]; usedReferent: boolean } {
  const topN = opts.topN ?? 5;
  const queryReferent = opts.queryReferent ?? null;
  const queryCharEmb = opts.inputCharEmbedding ?? null;
  const queryAudioEmb = opts.inputAudioEmbedding ?? null;
  const textWeight = opts.textWeight ?? TEXT_WEIGHT;
  const referentWeight = opts.referentWeight ?? REFERENT_WEIGHT;

  if (anchors.length === 0) {
    return { candidates: [], usedReferent: false };
  }

  type Branch =
    | "known→known"
    | "known→unknown"
    | "unknown→known"
    | "unknown→unknown";

  const scored = anchors
    .map((a) => {
      const source = direction === "AtoB" ? a.utteranceA : a.utteranceB;
      const target = direction === "AtoB" ? a.utteranceB : a.utteranceA;

      // Exhaustive-branch assertion: TS fails here if Utterance.kind
      // ever gains a new variant without this function updating.
      const branch: Branch = `${source.kind}→${target.kind}`;
      void branch;

      const e5Score =
        source.kind === "known" && inputEmbedding !== null
          ? cosine(inputEmbedding, source.embedding)
          : null;
      const charScore =
        queryCharEmb !== null && source.charEmbedding !== null
          ? cosine(queryCharEmb, source.charEmbedding)
          : null;
      const audioScore =
        queryAudioEmb !== null && source.audioEmbedding !== null
          ? cosine(queryAudioEmb, source.audioEmbedding)
          : null;

      // Dependent claim 2 — max-signal aggregation over available lanes.
      let textScore = -Infinity;
      let textSignal: TranslationCandidate["textSignal"] = "none";
      if (e5Score !== null && e5Score > textScore) {
        textScore = e5Score;
        textSignal = "e5";
      }
      if (charScore !== null && charScore > textScore) {
        textScore = charScore;
        textSignal = "char";
      }
      if (audioScore !== null && audioScore > textScore) {
        textScore = audioScore;
        textSignal = "audio";
      }
      if (
        e5Score !== null &&
        charScore !== null &&
        Math.abs(e5Score - charScore) < 1e-6 &&
        textSignal !== "audio"
      ) {
        textSignal = "tie";
      }
      if (textScore === -Infinity) textScore = 0;

      // Wherein 1 — referent similarity when both query and anchor
      // carry a referent embedding from a compatible sensor modality.
      let referentScore: number | null = null;
      if (queryReferent && a.referent && a.referent.embeddings.length > 0) {
        let best = -Infinity;
        for (const e of a.referent.embeddings) {
          const s = cosine(queryReferent, e);
          if (s > best) best = s;
        }
        referentScore = best;
      }
      const finalScore =
        referentScore === null
          ? textScore
          : textWeight * textScore + referentWeight * referentScore;

      // Skip audio-only target anchors — TranslationCandidate is a
      // text-returning shape and audio-only candidates need a different
      // UI path. Rare in practice (the UI always requires typed text).
      if (target.text === null) return null;

      return {
        text: target.text as string,
        score: finalScore,
        textScore,
        textSignal,
        e5Score,
        charScore,
        audioScore,
        referentScore,
      };
    })
    .filter(
      (c): c is NonNullable<typeof c> => c !== null,
    );

  scored.sort((a, b) => b.score - a.score);

  const usedReferent =
    queryReferent !== null && scored.some((c) => c.referentScore !== null);

  // Margin over the runner-up — gated by the UI for elicitation.
  // Raw top-1 score is noisy (e5 byte-fallback flattens to ~0.90 on
  // random inputs); margin reliably catches the uniform-collapse case.
  const topScore = scored[0]?.score ?? 0;
  const runnerUp = scored[1]?.score ?? topScore;
  const margin = topScore - runnerUp;

  return {
    candidates: scored.slice(0, topN).map((c, i) => ({
      text: c.text,
      score: c.score,
      confidence: i === 0 ? margin : null,
      textScore: c.textScore,
      textSignal: c.textSignal,
      e5Score: c.e5Score,
      charScore: c.charScore,
      audioScore: c.audioScore,
      referentScore: c.referentScore,
      source: c.score > 0.5 ? "grounded" : "pretrained",
    })),
    usedReferent,
  };
}
