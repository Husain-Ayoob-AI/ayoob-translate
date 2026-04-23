/**
 * Web Worker hosting the text + vision embedders.
 *
 * Runs in a module worker (`type: "module"`). Loads both pipelines lazily
 * on first request of the relevant kind. Responds to typed messages with
 * Float32Array embeddings transferred as ArrayBuffer to avoid copies.
 *
 * Client: `src/ml/embed-client.ts` — opens the worker and proxies embed
 * calls through it so the UI thread never blocks on ONNX inference.
 *
 * Protocol (stable; version with field `v` if it ever needs to change):
 *   in    { id, kind: "embed-text",  texts }    out { id, kind: "embed-text-result",  buffers, dim }
 *   in    { id, kind: "embed-image", blob  }    out { id, kind: "embed-image-result", buffer, dim }
 *   in    { id, kind: "warm", which }           out { id, kind: "warm-result" }
 *                                              out { id, kind: "error", message }
 */
/// <reference lib="webworker" />

import { loadTextEmbedder, type TextEmbedder } from "@/ml/text-embedding";
import {
  loadVisionEmbedder,
  type VisionEmbedder,
} from "@/ml/vision-embedding";

type Request =
  | { id: string; kind: "embed-text"; texts: string[] }
  | { id: string; kind: "embed-image"; blob: Blob }
  | { id: string; kind: "warm"; which: "text" | "vision" };

type Response =
  | { id: string; kind: "embed-text-result"; buffers: ArrayBuffer[]; dim: number }
  | { id: string; kind: "embed-image-result"; buffer: ArrayBuffer; dim: number }
  | { id: string; kind: "warm-result"; which: "text" | "vision" }
  | { id: string; kind: "error"; message: string };

let textPromise: Promise<TextEmbedder> | null = null;
let visionPromise: Promise<VisionEmbedder> | null = null;

function getText(): Promise<TextEmbedder> {
  if (!textPromise) {
    textPromise = loadTextEmbedder().catch((e) => {
      textPromise = null;
      throw e;
    });
  }
  return textPromise;
}

function getVision(): Promise<VisionEmbedder> {
  if (!visionPromise) {
    visionPromise = loadVisionEmbedder().catch((e) => {
      visionPromise = null;
      throw e;
    });
  }
  return visionPromise;
}

function post(msg: Response, transfer: Transferable[] = []): void {
  (self as unknown as DedicatedWorkerGlobalScope).postMessage(msg, transfer);
}

self.addEventListener("message", async (event: MessageEvent<Request>) => {
  const req = event.data;
  try {
    if (req.kind === "warm") {
      if (req.which === "text") await getText();
      if (req.which === "vision") await getVision();
      post({ id: req.id, kind: "warm-result", which: req.which });
      return;
    }
    if (req.kind === "embed-text") {
      const embedder = await getText();
      const vecs = await embedder.embed(req.texts);
      const buffers = vecs.map((v) => v.buffer as ArrayBuffer);
      post(
        { id: req.id, kind: "embed-text-result", buffers, dim: embedder.dim() },
        buffers,
      );
      return;
    }
    if (req.kind === "embed-image") {
      const embedder = await getVision();
      const vec = await embedder.embed(req.blob);
      const buffer = vec.buffer as ArrayBuffer;
      post(
        {
          id: req.id,
          kind: "embed-image-result",
          buffer,
          dim: embedder.dim(),
        },
        [buffer],
      );
      return;
    }
  } catch (e) {
    post({
      id: req.id,
      kind: "error",
      message: e instanceof Error ? e.message : String(e),
    });
  }
});
