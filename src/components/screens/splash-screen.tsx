"use client";

import { useEffect } from "react";
import { useSession } from "@/stores/session-store";

export function SplashScreen() {
  const setStage = useSession((s) => s.setStage);

  useEffect(() => {
    const t = setTimeout(() => setStage("capability-gate"), 600);
    return () => clearTimeout(t);
  }, [setStage]);

  return (
    <div className="flex min-h-dvh flex-col items-center justify-center gap-4 bg-background text-foreground">
      <div className="flex items-center gap-3">
        <div
          aria-hidden
          className="h-10 w-10 rounded-full bg-foreground"
          style={{
            mask: "radial-gradient(circle at 70% 30%, transparent 22%, black 24%)",
            WebkitMask:
              "radial-gradient(circle at 70% 30%, transparent 22%, black 24%)",
          }}
        />
        <span className="text-2xl font-semibold tracking-tight">
          Ayoob Translate
        </span>
      </div>
      <p className="text-sm text-muted-foreground">
        Point. Say. Teach.
      </p>
    </div>
  );
}
