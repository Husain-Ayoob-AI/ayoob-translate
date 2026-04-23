"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import {
  type CapturedReferent,
  appendToCapture,
  popLastCapture,
} from "@/stores/anchor-store";

/** Referent crop dimensions. CLIP ViT-B/32 sees 224×224 after its own preprocessor. */
const CROP_SIZE = 224;
const THUMB_SIZE = 64;
const CROP_JPEG_QUALITY = 0.85;
const THUMB_JPEG_QUALITY = 0.55;

interface Props {
  value: CapturedReferent | null;
  onChange: (referent: CapturedReferent | null) => void;
  /** Disable capture (e.g. while the vision model is loading). */
  disabled?: boolean;
  /**
   * Suggested number of images to capture for a reliable anchor. Shown as
   * a soft hint in the UI; the user can submit with any count ≥ 1.
   * Day-5 refinement: CLIP on a single casual photo of "rock" is noisy;
   * 3 captures averaged gives a materially cleaner prototype.
   */
  suggestedCount?: number;
}

export function CameraReferent({
  value,
  onChange,
  disabled,
  suggestedCount = 3,
}: Props) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let cancelled = false;
    async function start() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "environment" },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        const v = videoRef.current;
        if (!v) return;
        v.srcObject = stream;
        v.setAttribute("playsinline", "true");
        await v.play();
        setStreaming(true);
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      }
    }
    void start();
    return () => {
      cancelled = true;
      if (stream) stream.getTracks().forEach((t) => t.stop());
    };
  }, []);

  const captureAtPoint = useCallback(
    async (clientX: number, clientY: number) => {
      const video = videoRef.current;
      const container = containerRef.current;
      if (!video || !container) return;
      if (video.videoWidth === 0 || video.videoHeight === 0) return;

      const rect = container.getBoundingClientRect();
      const scaleX = video.videoWidth / rect.width;
      const scaleY = video.videoHeight / rect.height;
      const cx = (clientX - rect.left) * scaleX;
      const cy = (clientY - rect.top) * scaleY;

      const half = CROP_SIZE / 2;
      const sx = Math.max(
        0,
        Math.min(video.videoWidth - CROP_SIZE, Math.round(cx - half)),
      );
      const sy = Math.max(
        0,
        Math.min(video.videoHeight - CROP_SIZE, Math.round(cy - half)),
      );

      const cropCanvas = document.createElement("canvas");
      cropCanvas.width = CROP_SIZE;
      cropCanvas.height = CROP_SIZE;
      const cctx = cropCanvas.getContext("2d");
      if (!cctx) return;
      cctx.drawImage(video, sx, sy, CROP_SIZE, CROP_SIZE, 0, 0, CROP_SIZE, CROP_SIZE);
      const blob: Blob = await new Promise((resolve, reject) => {
        cropCanvas.toBlob(
          (b) => (b ? resolve(b) : reject(new Error("toBlob returned null"))),
          "image/jpeg",
          CROP_JPEG_QUALITY,
        );
      });

      const thumbCanvas = document.createElement("canvas");
      thumbCanvas.width = THUMB_SIZE;
      thumbCanvas.height = THUMB_SIZE;
      const tctx = thumbCanvas.getContext("2d");
      if (!tctx) return;
      tctx.drawImage(cropCanvas, 0, 0, THUMB_SIZE, THUMB_SIZE);
      const thumbnailDataUrl = thumbCanvas.toDataURL(
        "image/jpeg",
        THUMB_JPEG_QUALITY,
      );

      onChange(appendToCapture(value, blob, thumbnailDataUrl));
    },
    [onChange, value],
  );

  function handleTap(e: React.PointerEvent<HTMLDivElement>) {
    if (disabled || !streaming) return;
    void captureAtPoint(e.clientX, e.clientY);
  }

  const count = value?.thumbnailDataUrls.length ?? 0;
  const hint =
    count === 0
      ? "Tap on the object you’re about to name"
      : count < suggestedCount
        ? `Tap again to add another view (${count}/${suggestedCount}+ suggested)`
        : `Captured ${count} views — ready when you are`;

  return (
    <div className="space-y-2">
      <div
        ref={containerRef}
        onPointerDown={handleTap}
        className="relative aspect-[4/3] w-full cursor-crosshair overflow-hidden rounded-lg bg-black"
      >
        <video
          ref={videoRef}
          className="absolute inset-0 h-full w-full object-cover"
          muted
          playsInline
        />
        {!streaming && !error && (
          <div className="absolute inset-0 flex items-center justify-center text-sm text-white/80">
            Starting camera…
          </div>
        )}
        {error && (
          <div className="absolute inset-0 flex items-center justify-center p-4 text-center text-sm text-white">
            {error}
          </div>
        )}
        {streaming && (
          <div className="pointer-events-none absolute inset-0 flex items-end justify-center pb-3">
            <span className="rounded-full bg-black/60 px-3 py-1 text-xs text-white">
              {hint}
            </span>
          </div>
        )}
      </div>

      {value && value.thumbnailDataUrls.length > 0 && (
        <div className="flex flex-wrap items-center gap-2">
          {value.thumbnailDataUrls.map((url, i) => (
            <img
              key={i}
              src={url}
              alt={`Referent ${i + 1}`}
              width={40}
              height={40}
              className="rounded border"
            />
          ))}
          <div className="ml-auto flex items-center gap-1">
            {value.thumbnailDataUrls.length > 1 && (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                onClick={() => onChange(popLastCapture(value))}
              >
                Undo last
              </Button>
            )}
            <Button
              type="button"
              variant="ghost"
              size="sm"
              onClick={() => onChange(null)}
            >
              Clear
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
