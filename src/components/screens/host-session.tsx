"use client";

import { useEffect, useState } from "react";
import { QRCodeSVG } from "qrcode.react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useSession } from "@/stores/session-store";
import { openLocalPairChannel } from "@/lib/session-handshake";

export function HostSessionScreen() {
  const session = useSession((s) => s.session);
  const markPeerConnected = useSession((s) => s.markPeerConnected);
  const setStage = useSession((s) => s.setStage);
  const setSession = useSession((s) => s.setSession);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!session) return;
    const close = openLocalPairChannel(session.code, "host", () => {
      markPeerConnected();
      setStage("session");
    });
    return close;
  }, [session, markPeerConnected, setStage]);

  const url = session?.joinUrl ?? "";
  const displayCode = session?.code ? chunk(session.code, 4).join(" ") : "";

  function cancel() {
    setSession(null);
    setStage("home");
  }

  async function copy() {
    if (!url) return;
    await navigator.clipboard.writeText(url);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }

  return (
    <div className="flex min-h-dvh flex-col items-center justify-center gap-6 bg-background p-6">
      <Card className="w-full max-w-md">
        <CardHeader>
          <CardTitle>Hand this code to your partner</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex items-center justify-center rounded-lg border bg-white p-6">
            {url ? (
              <QRCodeSVG value={url} size={256} level="M" marginSize={1} />
            ) : (
              <div className="h-64 w-64 animate-pulse rounded bg-muted" />
            )}
          </div>
          <div className="text-center">
            <p className="font-mono text-xl tracking-widest">{displayCode}</p>
            <p className="mt-1 text-xs text-muted-foreground">
              Ask them to open Ayoob Translate, tap <em>Join</em>, and scan.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Button variant="outline" className="flex-1" onClick={copy}>
              {copied ? "Link copied" : "Copy link"}
            </Button>
            <Button variant="ghost" className="flex-1" onClick={cancel}>
              Cancel
            </Button>
          </div>
          <p className="text-center text-xs text-muted-foreground">
            Waiting for partner to join…
          </p>
        </CardContent>
      </Card>
    </div>
  );
}

function chunk(s: string, size: number): string[] {
  const out: string[] = [];
  for (let i = 0; i < s.length; i += size) out.push(s.slice(i, i + size));
  return out;
}
