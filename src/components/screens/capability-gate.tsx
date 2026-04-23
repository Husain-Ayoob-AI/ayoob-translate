"use client";

import { useEffect, useState } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { detectCapabilities, meetsMinimumBar, type Capabilities } from "@/lib/capabilities";
import { useSession } from "@/stores/session-store";

type Row = { label: string; value: string; ok: boolean | null };

function tierBadgeVariant(tier: Capabilities["recommendedTier"]) {
  if (tier === "desktop") return "default" as const;
  if (tier === "field") return "secondary" as const;
  return "outline" as const;
}

function rowsFor(c: Capabilities): Row[] {
  return [
    {
      label: "Camera",
      value: c.camera.present ? "detected" : "not detected",
      ok: c.camera.present,
    },
    {
      label: "Microphone",
      value: c.mic.present ? "detected" : "not detected",
      ok: c.mic.present,
    },
    {
      label: "WebGPU",
      value: c.webgpu.available
        ? c.webgpu.adapterInfo ?? "available"
        : "not available (CPU fallback)",
      ok: c.webgpu.available ? true : null,
    },
    {
      label: "Memory",
      value: c.deviceMemoryGb ? `${c.deviceMemoryGb} GB` : "unknown",
      ok: c.deviceMemoryGb && c.deviceMemoryGb >= 4 ? true : null,
    },
    {
      label: "Connection",
      value: c.connection.effectiveType
        ? `${c.connection.effectiveType}${c.connection.saveData ? " · save-data" : ""}`
        : "unknown",
      ok: null,
    },
  ];
}

export function CapabilityGateScreen() {
  const [caps, setCaps] = useState<Capabilities | null>(null);
  const [error, setError] = useState<string | null>(null);
  const setCapabilities = useSession((s) => s.setCapabilities);
  const setStage = useSession((s) => s.setStage);

  useEffect(() => {
    let cancelled = false;
    detectCapabilities()
      .then((c) => {
        if (!cancelled) setCaps(c);
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const canProceed = caps !== null && meetsMinimumBar(caps);

  return (
    <div className="flex min-h-dvh flex-col items-center justify-center gap-6 bg-background p-6">
      <Card className="w-full max-w-md">
        <CardHeader>
          <CardTitle className="flex items-center justify-between gap-2">
            <span>Device check</span>
            {caps && (
              <Badge variant={tierBadgeVariant(caps.recommendedTier)}>
                {caps.recommendedTier} tier
              </Badge>
            )}
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          {error ? (
            <p className="text-sm text-destructive">Detection failed: {error}</p>
          ) : !caps ? (
            <p className="text-sm text-muted-foreground">Probing capabilities…</p>
          ) : (
            <>
              <ul className="space-y-2">
                {rowsFor(caps).map((row) => (
                  <li
                    key={row.label}
                    className="flex items-center justify-between gap-4 text-sm"
                  >
                    <span className="text-muted-foreground">{row.label}</span>
                    <span className="flex items-center gap-2">
                      <span
                        aria-hidden
                        className={
                          row.ok === true
                            ? "h-2 w-2 rounded-full bg-emerald-500"
                            : row.ok === false
                              ? "h-2 w-2 rounded-full bg-destructive"
                              : "h-2 w-2 rounded-full bg-muted-foreground/50"
                        }
                      />
                      <span className="font-mono text-xs">{row.value}</span>
                    </span>
                  </li>
                ))}
              </ul>
              {!canProceed && (
                <p className="text-xs text-destructive">
                  Camera and microphone are required. Grant access in your
                  browser and reload.
                </p>
              )}
              <Button
                className="w-full"
                disabled={!canProceed}
                onClick={() => {
                  setCapabilities(caps);
                  setStage("language-select");
                }}
              >
                Continue
              </Button>
            </>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
