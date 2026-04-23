"use client";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { LANGUAGES, UNKNOWN_LANGUAGE, type Language } from "@/lib/languages";
import { useSession } from "@/stores/session-store";

export function LanguageSelectScreen() {
  const myLanguage = useSession((s) => s.myLanguage);
  const setMyLanguage = useSession((s) => s.setMyLanguage);
  const setStage = useSession((s) => s.setStage);

  const named = LANGUAGES.filter((l) => l.code !== UNKNOWN_LANGUAGE);
  const unknown = LANGUAGES.find((l) => l.code === UNKNOWN_LANGUAGE);

  return (
    <div className="flex min-h-dvh flex-col items-center bg-background p-6">
      <Card className="w-full max-w-2xl">
        <CardHeader>
          <CardTitle>Your language</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div
            role="radiogroup"
            aria-label="Select your language"
            className="grid grid-cols-2 gap-2 sm:grid-cols-3"
          >
            {named.map((l) => (
              <LanguageButton
                key={l.code}
                lang={l}
                selected={myLanguage === l.code}
                onSelect={() => setMyLanguage(l.code)}
              />
            ))}
          </div>
          {unknown && (
            <div className="pt-2">
              <LanguageButton
                lang={unknown}
                selected={myLanguage === unknown.code}
                onSelect={() => setMyLanguage(unknown.code)}
                wide
              />
              <p className="mt-2 text-xs text-muted-foreground">
                Choose &ldquo;?&rdquo; if your language is not listed or you
                prefer not to say. The system works either way.
              </p>
            </div>
          )}
          <Button
            className="w-full"
            disabled={!myLanguage}
            onClick={() => setStage("home")}
          >
            Continue
          </Button>
        </CardContent>
      </Card>
    </div>
  );
}

function LanguageButton({
  lang,
  selected,
  onSelect,
  wide = false,
}: {
  lang: Language;
  selected: boolean;
  onSelect: () => void;
  wide?: boolean;
}) {
  return (
    <button
      type="button"
      role="radio"
      aria-checked={selected}
      onClick={onSelect}
      dir={lang.dir}
      className={[
        "flex items-center gap-3 rounded-md border px-3 py-2 text-left transition-colors",
        "hover:bg-accent hover:text-accent-foreground focus-visible:outline-2",
        "focus-visible:outline-ring",
        selected
          ? "border-primary bg-primary/5"
          : "border-input bg-background",
        wide ? "w-full justify-center" : "",
      ].join(" ")}
    >
      <span aria-hidden className="text-2xl leading-none">
        {lang.flag ?? "?"}
      </span>
      <span className="text-base font-medium">{lang.nativeName}</span>
    </button>
  );
}
