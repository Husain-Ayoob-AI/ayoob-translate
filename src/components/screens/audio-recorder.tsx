"use client";

import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import type { CapturedAudio } from "@/stores/anchor-store";

interface Props {
  label: string;
  value: CapturedAudio | null;
  onChange: (a: CapturedAudio | null) => void;
  disabled?: boolean;
}

/**
 * Minimal push-to-record widget. Press and hold (or press to start, press
 * again to stop) the Record button to capture a monophonic audio sample
 * from the mic. Produces a WebM/Opus Blob via MediaRecorder; upstream
 * decodes and fingerprints.
 */
export function AudioRecorder({ label, value, onChange, disabled }: Props) {
  const [recording, setRecording] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const recRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const startTimeRef = useRef<number>(0);

  useEffect(() => {
    return () => {
      recRef.current?.stop();
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  async function start() {
    if (disabled || recording) return;
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: true,
        video: false,
      });
      streamRef.current = stream;
      const mr = new MediaRecorder(stream);
      chunksRef.current = [];
      mr.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      mr.onstop = () => {
        const blob = new Blob(chunksRef.current, {
          type: mr.mimeType || "audio/webm",
        });
        const durationSec = (performance.now() - startTimeRef.current) / 1000;
        onChange({ blob, durationSec });
        stream.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      };
      recRef.current = mr;
      startTimeRef.current = performance.now();
      mr.start();
      setRecording(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  function stop() {
    if (!recording) return;
    recRef.current?.stop();
    recRef.current = null;
    setRecording(false);
  }

  return (
    <div className="flex items-center gap-2 text-xs">
      <span className="text-muted-foreground">{label}</span>
      {!recording ? (
        <Button
          type="button"
          variant={value ? "secondary" : "outline"}
          size="sm"
          onClick={start}
          disabled={disabled}
          aria-label={`Record ${label}`}
        >
          {value
            ? `${value.durationSec.toFixed(1)}s · re-record`
            : "● Record"}
        </Button>
      ) : (
        <Button
          type="button"
          variant="destructive"
          size="sm"
          onClick={stop}
          aria-label="Stop recording"
        >
          ■ Stop
        </Button>
      )}
      {value && !recording && (
        <button
          type="button"
          className="text-muted-foreground hover:text-destructive"
          onClick={() => onChange(null)}
        >
          clear
        </button>
      )}
      {error && <span className="text-destructive">{error}</span>}
    </div>
  );
}
