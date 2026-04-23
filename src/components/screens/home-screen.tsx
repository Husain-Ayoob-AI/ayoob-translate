"use client";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { findLanguage } from "@/lib/languages";
import { useSession } from "@/stores/session-store";
import { createLocalSession } from "@/lib/session-handshake";

export function HomeScreen() {
  const myLanguage = useSession((s) => s.myLanguage);
  const setStage = useSession((s) => s.setStage);
  const setSession = useSession((s) => s.setSession);

  const lang = myLanguage ? findLanguage(myLanguage) : null;

  function host() {
    setSession(createLocalSession("host"));
    setStage("hosting");
  }

  function join() {
    setStage("joining");
  }

  return (
    <div className="flex min-h-dvh flex-col items-center justify-center gap-6 bg-background p-6">
      <div className="flex items-center gap-2 text-sm text-muted-foreground">
        <span>I speak</span>
        <span className="font-medium text-foreground" dir={lang?.dir}>
          {lang?.flag} {lang?.nativeName}
        </span>
        <button
          type="button"
          className="underline underline-offset-2 hover:text-foreground"
          onClick={() => setStage("language-select")}
        >
          change
        </button>
      </div>
      <Card className="w-full max-w-md">
        <CardHeader>
          <CardTitle>Start a session</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <Button className="h-14 w-full text-base" onClick={host}>
            Host · show QR code
          </Button>
          <Button
            variant="outline"
            className="h-14 w-full text-base"
            onClick={join}
          >
            Join · scan a QR code
          </Button>
          <p className="text-xs text-muted-foreground">
            One device hosts, one joins. Both sides will see every anchor
            built during the session.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}
