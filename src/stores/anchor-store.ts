/**
 * Zustand store for the in-session anchor list.
 *
 * Pure state + pure actions; all embedding work is delegated to
 * `@/ml/embed-client` and all mapping math to `@/ml/anchor-store`.
 */
"use client";

import { create } from "zustand";
import {
  translate,
  confirmAudio,
  createKnownUtterance,
  createUnknownUtterance,
  defaultProvenance,
  type AnchorTuple,
  type ConfirmedText,
  type Referent,
  type TranslationCandidate,
  type Utterance,
} from "@/ml/anchor-store";
import { getEmbedder, getVisionEmbedder } from "@/ml/embed-client";
import { charNgramEmbed } from "@/ml/char-embedding";
import {
  audioFingerprint,
  blobToMonoPCM,
} from "@/ml/audio-embedding";

export interface CapturedReferent {
  /**
   * JPEG blobs — one per camera tap. Source of truth for vision embedding.
   * The anchor path embeds all of them and stores the list; the query path
   * embeds all of them, L2-normalises the mean, and queries with that
   * prototype vector.
   */
  blobs: Blob[];
  /** UI data-URLs for each blob, parallel to `blobs`. */
  thumbnailDataUrls: string[];
}

export interface CapturedAudio {
  /** WebM/Opus (or whatever the browser chose) recording from MediaRecorder. */
  blob: Blob;
  /** Duration in seconds, for the UI. */
  durationSec: number;
}

function appendCapture(
  prev: CapturedReferent | null,
  blob: Blob,
  thumbnailDataUrl: string,
): CapturedReferent {
  return {
    blobs: [...(prev?.blobs ?? []), blob],
    thumbnailDataUrls: [...(prev?.thumbnailDataUrls ?? []), thumbnailDataUrl],
  };
}

export function captureAsSingle(
  blob: Blob,
  thumbnailDataUrl: string,
): CapturedReferent {
  return { blobs: [blob], thumbnailDataUrls: [thumbnailDataUrl] };
}

export function appendToCapture(
  prev: CapturedReferent | null,
  blob: Blob,
  thumbnailDataUrl: string,
): CapturedReferent {
  return appendCapture(prev, blob, thumbnailDataUrl);
}

/** Return `null` if no captures would remain, otherwise a new referent with the last capture popped. */
export function popLastCapture(
  r: CapturedReferent | null,
): CapturedReferent | null {
  if (!r || r.blobs.length <= 1) return null;
  return {
    blobs: r.blobs.slice(0, -1),
    thumbnailDataUrls: r.thumbnailDataUrls.slice(0, -1),
  };
}

interface AnchorStoreState {
  anchors: AnchorTuple[];
  textModelLoading: boolean;
  textModelReady: boolean;
  textModelError: string | null;
  visionModelLoading: boolean;
  visionModelReady: boolean;
  visionModelError: string | null;
  /** Last translation attempt, kept for display. */
  lastResult:
    | {
        input: string;
        direction: "AtoB" | "BtoA";
        candidates: TranslationCandidate[];
        usedReferent: boolean;
      }
    | null;

  preloadTextModel: () => Promise<void>;
  preloadVisionModel: () => Promise<void>;
  /**
   * Write an anchor tuple.
   *
   * Callers must pre-confirm both utterance texts via `confirmText(...)`
   * — per claim 1(b), the confirmation act is a precondition for storage
   * and must be visible at the call site, not hidden inside the store.
   * The typed-submission UI path satisfies this by calling `confirmText()`
   * in its submit handler before invoking `addAnchor`.
   */
  addAnchor: (
    textA: ConfirmedText,
    textB: ConfirmedText,
    langA: string,
    langB: string,
    referent?: CapturedReferent | null,
    /**
     * Pair of optional audio recordings — one per side. The Project-Hail-
     * Mary scenario: the A-side is the known-language speaker's recording,
     * the B-side is the alien/undocumented-language speaker's recording
     * of the same referent. Either side may be null.
     */
    audioA?: CapturedAudio | null,
    audioB?: CapturedAudio | null,
  ) => Promise<void>;
  removeAnchor: (id: string) => void;
  /**
   * Translate a query utterance. `text` must be `ConfirmedText` or `null`
   * (for audio-only queries). The UI's translate submit calls
   * `confirmText(...)` before invoking this — same precondition as
   * `addAnchor` per claim 1(b) and clause (e)'s requirement that the
   * query be computed in the same manner as stored utterances.
   */
  translateText: (
    text: ConfirmedText | null,
    direction: "AtoB" | "BtoA",
    queryReferent?: CapturedReferent | null,
    /** Optional recording of the user speaking the query text. */
    queryAudio?: CapturedAudio | null,
  ) => Promise<TranslationCandidate[]>;
  clear: () => void;
}

function newId(): string {
  return (
    Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8)
  );
}

export const useAnchors = create<AnchorStoreState>((set, get) => ({
  anchors: [],
  textModelLoading: false,
  textModelReady: false,
  textModelError: null,
  visionModelLoading: false,
  visionModelReady: false,
  visionModelError: null,
  lastResult: null,

  async preloadTextModel() {
    if (get().textModelReady || get().textModelLoading) return;
    set({ textModelLoading: true, textModelError: null });
    try {
      await getEmbedder();
      set({ textModelLoading: false, textModelReady: true });
    } catch (e) {
      set({
        textModelLoading: false,
        textModelError: e instanceof Error ? e.message : String(e),
      });
      throw e;
    }
  },

  async preloadVisionModel() {
    if (get().visionModelReady || get().visionModelLoading) return;
    set({ visionModelLoading: true, visionModelError: null });
    try {
      await getVisionEmbedder();
      set({ visionModelLoading: false, visionModelReady: true });
    } catch (e) {
      set({
        visionModelLoading: false,
        visionModelError: e instanceof Error ? e.message : String(e),
      });
      throw e;
    }
  },

  async addAnchor(textA, textB, langA, langB, referent, audioA, audioB) {
    // textA, textB are ConfirmedText — confirmation happened at the UI
    // submit boundary before we got here. No trim or emptiness check
    // needed; confirmText already guarantees both invariants.
    const embedder = await getEmbedder();
    const [va, vb] = await embedder.embed([textA, textB]);
    const ca = charNgramEmbed(textA);
    const cb = charNgramEmbed(textB);
    const audioEmbA = audioA
      ? confirmAudio(
          audioFingerprint((await blobToMonoPCM(audioA.blob)).audio, 16000),
        )
      : null;
    const audioEmbB = audioB
      ? confirmAudio(
          audioFingerprint((await blobToMonoPCM(audioB.blob)).audio, 16000),
        )
      : null;

    let refFinal: Referent | null = null;
    if (referent && referent.blobs.length > 0) {
      const vision = await getVisionEmbedder();
      const refEmbeddings: Float32Array[] = [];
      for (const blob of referent.blobs) {
        refEmbeddings.push(await vision.embed(blob));
      }
      refFinal = {
        embeddings: refEmbeddings,
        thumbnailDataUrls: [...referent.thumbnailDataUrls],
        modality: "vision",
      };
    }

    const buildSide = (
      lang: string,
      text: ConfirmedText,
      embedding: Float32Array,
      charEmb: Float32Array,
      audioEmb: ReturnType<typeof confirmAudio> | null,
    ): Utterance =>
      lang === "unknown"
        ? createUnknownUtterance({
            text,
            charEmbedding: charEmb,
            audioEmbedding: audioEmb,
            lang,
            provenance: defaultProvenance("text"),
          })
        : createKnownUtterance({
            text,
            embedding,
            charEmbedding: charEmb,
            audioEmbedding: audioEmb,
            lang,
            provenance: defaultProvenance("text"),
          });

    set({
      anchors: [
        ...get().anchors,
        {
          id: newId(),
          utteranceA: buildSide(langA, textA, va, ca, audioEmbA),
          utteranceB: buildSide(langB, textB, vb, cb, audioEmbB),
          referent: refFinal,
          createdAt: Date.now(),
        },
      ],
    });
  },

  removeAnchor(id) {
    set({ anchors: get().anchors.filter((a) => a.id !== id) });
  },

  async translateText(text, direction, queryReferent, queryAudio) {
    // text is ConfirmedText | null — pre-confirmed at the UI boundary.
    // Null means audio-only query (claim 1(b) second disjunct).
    if (!text && !queryAudio) return [];
    const embedder = await getEmbedder();
    const vec = text ? (await embedder.embed([text]))[0] : null;
    const queryCharEmb = text ? charNgramEmbed(text) : null;
    const queryAudioEmb = queryAudio
      ? audioFingerprint(
          (await blobToMonoPCM(queryAudio.blob)).audio,
          16000,
        )
      : null;

    let queryReferentEmbedding: Float32Array | null = null;
    if (queryReferent && queryReferent.blobs.length > 0) {
      const vision = await getVisionEmbedder();
      // Embed every query image and L2-normalise the mean — gives a cleaner
      // prototype than any single photo when the user captured several views.
      const vecs: Float32Array[] = [];
      for (const blob of queryReferent.blobs) {
        vecs.push(await vision.embed(blob));
      }
      const dim = vecs[0].length;
      const sum = new Float32Array(dim);
      for (const v of vecs) for (let i = 0; i < dim; i++) sum[i] += v[i];
      let sq = 0;
      for (let i = 0; i < dim; i++) {
        sum[i] /= vecs.length;
        sq += sum[i] * sum[i];
      }
      const norm = Math.sqrt(sq);
      if (norm > 0) for (let i = 0; i < dim; i++) sum[i] /= norm;
      queryReferentEmbedding = sum;
    }

    const { candidates, usedReferent } = translate(
      get().anchors,
      vec,
      direction,
      {
        inputCharEmbedding: queryCharEmb,
        inputAudioEmbedding: queryAudioEmb,
        queryReferent: queryReferentEmbedding,
        topN: 5,
      },
    );
    set({
      lastResult: { input: text ?? "(audio-only)", direction, candidates, usedReferent },
    });
    return candidates;
  },

  clear() {
    set({ anchors: [], lastResult: null });
  },
}));
