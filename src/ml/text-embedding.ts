/**
 * Multilingual text embedding via transformers.js.
 *
 * Default model: `Xenova/multilingual-e5-small` (ONNX, ~120MB quantised).
 * Works in Node (onnxruntime-node) and browsers (WebGPU / WASM).
 *
 * Per AGENTS.md §6 ("ML boundary escape hatch"), transformers.js output is
 * wrapped in local types rather than `any`-annotated.
 */
import { pipeline, type FeatureExtractionPipeline } from "@huggingface/transformers";

export const DEFAULT_TEXT_MODEL = "Xenova/multilingual-e5-small";
export const E5_QUERY_PREFIX = "query: ";
export const E5_PASSAGE_PREFIX = "passage: ";

export interface TextEmbedder {
  /** Embed a batch of texts. Returns a 2-D array [n, dim] of L2-normalised Float32. */
  embed(texts: readonly string[]): Promise<Float32Array[]>;
  dim(): number;
}

type NumericTensor = { data: Float32Array; dims: number[] };

function isNumericTensor(x: unknown): x is NumericTensor {
  return (
    typeof x === "object" &&
    x !== null &&
    "data" in x &&
    (x as { data: unknown }).data instanceof Float32Array &&
    "dims" in x &&
    Array.isArray((x as { dims: unknown }).dims)
  );
}

async function createPipeline(
  model: string,
): Promise<FeatureExtractionPipeline> {
  const fe = await pipeline("feature-extraction", model, {
    dtype: "q8",
  });
  return fe;
}

export async function loadTextEmbedder(
  model: string = DEFAULT_TEXT_MODEL,
): Promise<TextEmbedder> {
  const fe = await createPipeline(model);
  let cachedDim: number | null = null;

  async function embedOnce(text: string): Promise<Float32Array> {
    const prefixed = E5_PASSAGE_PREFIX + text;
    const output: unknown = await fe(prefixed, {
      pooling: "mean",
      normalize: true,
    });
    if (!isNumericTensor(output)) {
      throw new Error("Unexpected embedder output shape");
    }
    if (cachedDim === null) cachedDim = output.dims[output.dims.length - 1];
    // Tensor is [1, dim] after mean pooling; slice just the dim-sized vector.
    return new Float32Array(output.data);
  }

  return {
    async embed(texts) {
      const vecs: Float32Array[] = [];
      for (const t of texts) vecs.push(await embedOnce(t));
      return vecs;
    },
    dim() {
      if (cachedDim === null)
        throw new Error("dim() not available until first embed() call");
      return cachedDim;
    },
  };
}
