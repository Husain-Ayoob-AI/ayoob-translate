/**
 * Main-thread proxy to the embed Web Worker.
 *
 * Exposes two singletons:
 *   getEmbedder()        — TextEmbedder over multilingual-e5-small
 *   getVisionEmbedder()  — VisionEmbedder over CLIP ViT-B/32
 *
 * Both lazy-load on first call and share a single worker instance so we
 * pay the model-download cost once. Embeddings come back as ArrayBuffer
 * (zero-copy transfer) and get wrapped in Float32Array client-side.
 */
"use client";

import type { TextEmbedder } from "@/ml/text-embedding";
import type { VisionEmbedder } from "@/ml/vision-embedding";

type WarmResult = { id: string; kind: "warm-result"; which: "text" | "vision" };
type TextResult = {
  id: string;
  kind: "embed-text-result";
  buffers: ArrayBuffer[];
  dim: number;
};
type ImageResult = {
  id: string;
  kind: "embed-image-result";
  buffer: ArrayBuffer;
  dim: number;
};
type ErrorResult = { id: string; kind: "error"; message: string };
type AnyResult = WarmResult | TextResult | ImageResult | ErrorResult;

type Pending = {
  resolve: (value: AnyResult) => void;
  reject: (reason: Error) => void;
};

let worker: Worker | null = null;
const pending = new Map<string, Pending>();

function ensureWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL("../workers/embed-worker.ts", import.meta.url), {
    type: "module",
    name: "ayoob-embed",
  });
  worker.addEventListener("message", (event: MessageEvent<AnyResult>) => {
    const msg = event.data;
    const p = pending.get(msg.id);
    if (!p) return;
    pending.delete(msg.id);
    if (msg.kind === "error") {
      p.reject(new Error(msg.message));
    } else {
      p.resolve(msg);
    }
  });
  worker.addEventListener("error", (event) => {
    // Reject everything in flight; the client can retry.
    const err = new Error(event.message || "Embed worker crashed");
    for (const [id, p] of pending.entries()) {
      pending.delete(id);
      p.reject(err);
    }
  });
  return worker;
}

function nextId(): string {
  return Math.random().toString(36).slice(2, 10);
}

function send<T extends AnyResult>(
  req: Record<string, unknown> & { kind: string },
): Promise<T> {
  const w = ensureWorker();
  const id = nextId();
  return new Promise<T>((resolve, reject) => {
    pending.set(id, {
      resolve: (v) => resolve(v as T),
      reject,
    });
    w.postMessage({ id, ...req });
  });
}

// ── Text ────────────────────────────────────────────────────────────────

let textPromise: Promise<TextEmbedder> | null = null;

export function getEmbedder(): Promise<TextEmbedder> {
  if (!textPromise) {
    textPromise = (async () => {
      const warm = await send<WarmResult>({ kind: "warm", which: "text" });
      if (warm.kind !== "warm-result") throw new Error("unexpected warm reply");
      let cachedDim: number | null = null;

      return {
        async embed(texts: readonly string[]): Promise<Float32Array[]> {
          const res = await send<TextResult>({
            kind: "embed-text",
            texts: [...texts],
          });
          cachedDim = res.dim;
          return res.buffers.map((b) => new Float32Array(b));
        },
        dim() {
          if (cachedDim === null)
            throw new Error("dim() available after first embed()");
          return cachedDim;
        },
      };
    })().catch((e) => {
      textPromise = null;
      throw e;
    });
  }
  return textPromise;
}

// ── Vision ──────────────────────────────────────────────────────────────

let visionPromise: Promise<VisionEmbedder> | null = null;

export function getVisionEmbedder(): Promise<VisionEmbedder> {
  if (!visionPromise) {
    visionPromise = (async () => {
      const warm = await send<WarmResult>({ kind: "warm", which: "vision" });
      if (warm.kind !== "warm-result") throw new Error("unexpected warm reply");
      let cachedDim: number | null = null;

      return {
        async embed(source: Blob | string | unknown) {
          if (!(source instanceof Blob)) {
            throw new Error(
              "Worker-side vision embedder only accepts Blob input. Convert URL/RawImage to Blob on the main thread first.",
            );
          }
          const res = await send<ImageResult>({
            kind: "embed-image",
            blob: source,
          });
          cachedDim = res.dim;
          return new Float32Array(res.buffer);
        },
        dim() {
          if (cachedDim === null)
            throw new Error("dim() available after first embed()");
          return cachedDim;
        },
      };
    })().catch((e) => {
      visionPromise = null;
      throw e;
    });
  }
  return visionPromise;
}
