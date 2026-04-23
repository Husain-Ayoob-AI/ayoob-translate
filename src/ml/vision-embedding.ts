/**
 * Pure vision-embedder loader. Lives on both sides of the worker boundary —
 * the worker calls `loadVisionEmbedder()` to build the pipeline; the main
 * thread imports the `VisionEmbedder` type only.
 *
 * Model: `Xenova/clip-vit-base-patch32` (q8 ONNX). Output is L2-normalised
 * Float32 of dim = 512 (CLIP image projection).
 */
import {
  pipeline,
  RawImage,
  type ImageFeatureExtractionPipeline,
} from "@huggingface/transformers";

/**
 * Default vision encoder — CLIP ViT-B/32 (q8 ONNX, ~150MB).
 *
 * Day-5 refinement pass benchmarked three alternatives against CLIP
 * ViT-B/32 on our 41-photo Pexels corpus. SigLIP-base-256 got lower Δ
 * values (per-concept separation regressed) and CLIP-L/14 was a
 * wash (3B up, 3C down, 2C unchanged) at ~2× the model size. ViT-B/32
 * stayed the best size/accuracy tradeoff for the field tier.
 *
 * The bigger ceiling on casual-photo retrieval is corpus variance, not
 * model capacity — Day-5 addresses that with multi-referent per anchor
 * (averaging several captures of the same thing gives a cleaner
 * prototype embedding than any single photo).
 */
export const DEFAULT_VISION_MODEL = "Xenova/clip-vit-base-patch32";
/** Kept so the loader can try an alternate when first choice 401s. */
export const FALLBACK_VISION_MODEL = "Xenova/clip-vit-base-patch32";

export interface VisionEmbedder {
  /** Embed one image. Returns L2-normalised Float32Array. */
  embed(image: Blob | string | RawImage): Promise<Float32Array>;
  dim(): number;
}

type NumericTensor = { data: Float32Array; dims: number[] };

function isNumericTensor(x: unknown): x is NumericTensor {
  return (
    typeof x === "object" &&
    x !== null &&
    "data" in x &&
    (x as { data: unknown }).data instanceof Float32Array
  );
}

function l2Normalise(v: Float32Array): Float32Array {
  let sq = 0;
  for (const n of v) sq += n * n;
  const norm = Math.sqrt(sq);
  if (norm === 0) return v;
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / norm;
  return out;
}

async function loadImage(source: Blob | string | RawImage): Promise<RawImage> {
  if (source instanceof RawImage) return source;
  if (typeof source === "string") return RawImage.fromURL(source);
  const url = URL.createObjectURL(source);
  try {
    return await RawImage.fromURL(url);
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function tryLoadPipeline(
  model: string,
): Promise<ImageFeatureExtractionPipeline | null> {
  try {
    return await pipeline("image-feature-extraction", model, { dtype: "q8" });
  } catch (err) {
    // eslint-disable-next-line no-console
    console.warn(`[vision-embedder] ${model} failed to load:`, err);
    return null;
  }
}

export async function loadVisionEmbedder(
  model: string = DEFAULT_VISION_MODEL,
): Promise<VisionEmbedder> {
  let fe = await tryLoadPipeline(model);
  if (!fe && model !== FALLBACK_VISION_MODEL) {
    // eslint-disable-next-line no-console
    console.warn(
      `[vision-embedder] falling back to ${FALLBACK_VISION_MODEL}`,
    );
    fe = await tryLoadPipeline(FALLBACK_VISION_MODEL);
  }
  if (!fe) {
    throw new Error(`Could not load any vision encoder (tried ${model}, ${FALLBACK_VISION_MODEL})`);
  }
  let cachedDim: number | null = null;

  return {
    async embed(source: Blob | string | RawImage) {
      const img = await loadImage(source);
      const result: unknown = await fe(img);
      if (!isNumericTensor(result)) {
        throw new Error("Vision embedder returned unexpected tensor shape");
      }
      if (cachedDim === null) cachedDim = result.dims[result.dims.length - 1];
      return l2Normalise(new Float32Array(result.data));
    },
    dim() {
      if (cachedDim === null)
        throw new Error("dim() available after first embed()");
      return cachedDim;
    },
  };
}
