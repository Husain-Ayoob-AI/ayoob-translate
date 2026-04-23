/**
 * Helpers for constructing AnchorTuples in test code.
 *
 * Note: the anchor tuple shape lives in `src/ml/anchor-store.ts`; we
 * import the type and build instances. Embeddings come from the test's
 * own embedders (text or vision).
 */
import {
  confirmText,
  createKnownUtterance,
  createUnknownUtterance,
  defaultProvenance,
  type AnchorTuple,
  type Referent,
} from "../../../src/ml/anchor-store";
import { charNgramEmbed } from "../../../src/ml/char-embedding";

let autoId = 1;
export function resetTupleIds(): void {
  autoId = 1;
}

export interface BuildTupleInput {
  a: {
    text: string;
    embedding?: Float32Array;
    lang: string;
    kind?: "known" | "unknown";
  };
  b: {
    text: string;
    embedding?: Float32Array;
    lang: string;
    kind?: "known" | "unknown";
  };
  referent?: Referent | null;
}

function side(s: BuildTupleInput["a"]) {
  const kind = s.kind ?? (s.embedding ? "known" : "unknown");
  const provenance = defaultProvenance("text");
  if (kind === "known") {
    if (!s.embedding) {
      throw new Error(
        `buildTuple: known-kind side needs an embedding (lang=${s.lang})`,
      );
    }
    return createKnownUtterance({
      text: confirmText(s.text),
      embedding: s.embedding,
      charEmbedding: charNgramEmbed(s.text),
      audioEmbedding: null,
      lang: s.lang,
      provenance,
    });
  }
  return createUnknownUtterance({
    text: confirmText(s.text),
    charEmbedding: charNgramEmbed(s.text),
    audioEmbedding: null,
    lang: s.lang,
    provenance,
  });
}

export function buildTuple(i: BuildTupleInput): AnchorTuple {
  return {
    id: String(autoId++),
    utteranceA: side(i.a),
    utteranceB: side(i.b),
    referent: i.referent ?? null,
    createdAt: Date.now() + autoId,
  };
}
