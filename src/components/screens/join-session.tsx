"use client";

import { useEffect, useRef, useState } from "react";
import jsQR from "jsqr";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useSession } from "@/stores/session-store";
import {
  createLocalSession,
  openLocalPairChannel,
  parseSessionCodeFromUrl,
} from "@/lib/session-handshake";

export function JoinSessionScreen() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [scannedCode, setScannedCode] = useState<string | null>(null);
  const [cameraReady, setCameraReady] = useState(false);
  const existingSession = useSession((s) => s.session);
  const setSession = useSession((s) => s.setSession);
  const setStage = useSession((s) => s.setStage);
  const markPeerConnected = useSession((s) => s.markPeerConnected);
  const isDeepLink =
    existingSession?.role === "join" && !existingSession.peerConnected;

  useEffect(() => {
    // Deep-link path: session already populated (user opened `?s=CODE`). Skip
    // scanner; go straight to pair channel. The deep-link branch below
    // renders its own UI, so no scannedCode state needed.
    if (isDeepLink && existingSession) {
      const close = openLocalPairChannel(existingSession.code, "join", () => {
        markPeerConnected();
        setStage("session");
      });
      return close;
    }

    let stream: MediaStream | null = null;
    let rafId = 0;
    let cancelled = false;
    let closePair: (() => void) | null = null;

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
        const video = videoRef.current;
        if (!video) return;
        video.srcObject = stream;
        video.setAttribute("playsinline", "true");
        await video.play();
        setCameraReady(true);
        loop();
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      }
    }

    function loop() {
      if (cancelled) return;
      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (
        video &&
        canvas &&
        video.readyState === video.HAVE_ENOUGH_DATA &&
        video.videoWidth > 0
      ) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        const ctx = canvas.getContext("2d", { willReadFrequently: true });
        if (ctx) {
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          const data = ctx.getImageData(0, 0, canvas.width, canvas.height);
          const code = jsQR(data.data, data.width, data.height, {
            inversionAttempts: "dontInvert",
          });
          if (code?.data) {
            const sessionCode = parseSessionCodeFromUrl(code.data);
            if (sessionCode) {
              handleScanned(sessionCode);
              return;
            }
          }
        }
      }
      rafId = requestAnimationFrame(loop);
    }

    function handleScanned(code: string) {
      if (cancelled) return;
      cancelled = true;
      setScannedCode(code);
      const handshake = createLocalSession("join", code);
      setSession(handshake);
      closePair = openLocalPairChannel(code, "join", () => {
        markPeerConnected();
        setStage("session");
      });
      if (stream) stream.getTracks().forEach((t) => t.stop());
    }

    start();

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      if (stream) stream.getTracks().forEach((t) => t.stop());
      if (closePair) closePair();
    };
  }, [setSession, setStage, markPeerConnected, isDeepLink, existingSession]);

  function cancel() {
    setSession(null);
    setStage("home");
  }

  if (isDeepLink) {
    return (
      <div className="flex min-h-dvh flex-col items-center justify-center gap-6 bg-background p-6">
        <Card className="w-full max-w-md">
          <CardHeader>
            <CardTitle>Joining session</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <p className="font-mono text-center text-lg tracking-widest">
              {existingSession?.code}
            </p>
            <p className="text-center text-sm text-muted-foreground">
              Waiting for the host device to acknowledge…
            </p>
            <Button variant="ghost" className="w-full" onClick={cancel}>
              Cancel
            </Button>
          </CardContent>
        </Card>
      </div>
    );
  }

  return (
    <div className="flex min-h-dvh flex-col items-center justify-center gap-6 bg-background p-6">
      <Card className="w-full max-w-md">
        <CardHeader>
          <CardTitle>Point at the other screen&rsquo;s QR code</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="relative aspect-square w-full overflow-hidden rounded-lg bg-black">
            <video
              ref={videoRef}
              className="absolute inset-0 h-full w-full object-cover"
              muted
              playsInline
            />
            <canvas ref={canvasRef} className="hidden" />
            {!cameraReady && !error && (
              <div className="absolute inset-0 flex items-center justify-center text-sm text-white/80">
                Starting camera…
              </div>
            )}
            {cameraReady && !scannedCode && (
              <div className="pointer-events-none absolute inset-8 rounded-lg border-2 border-white/70" />
            )}
            {scannedCode && (
              <div className="absolute inset-0 flex items-center justify-center bg-emerald-600/90 text-sm text-white">
                Got it — connecting…
              </div>
            )}
          </div>
          {error && (
            <p className="text-sm text-destructive">
              Camera error: {error}. Grant camera access and try again.
            </p>
          )}
          <Button variant="ghost" className="w-full" onClick={cancel}>
            Cancel
          </Button>
        </CardContent>
      </Card>
    </div>
  );
}
