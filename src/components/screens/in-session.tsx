"use client";

import { useEffect, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  findLanguage,
  LANGUAGES,
  UNKNOWN_LANGUAGE,
  type LanguageCodeOrUnknown,
  type Language,
} from "@/lib/languages";
import { useSession } from "@/stores/session-store";
import {
  useAnchors,
  type CapturedReferent,
  type CapturedAudio,
} from "@/stores/anchor-store";
import { MIN_FIT_N, confirmText, type ConfirmedText } from "@/ml/anchor-store";
import { CameraReferent } from "@/components/screens/camera-referent";
import { AudioRecorder } from "@/components/screens/audio-recorder";

/**
 * Active-elicitation threshold. Uses the top-1-minus-top-2 MARGIN, not
 * the raw score — multilingual-e5's byte-fallback gives uniformly high
 * cosines (~0.85–0.92) to unfamiliar strings, so absolute score is not
 * a valid confidence signal for out-of-vocabulary queries. A real match
 * has BOTH a decent absolute score AND a clear margin over the
 * runner-up. Stage 6C of the test suite quantified this: 8/8 nonsense
 * queries scored ≥0.85 on raw score but all had margin ≤0.04.
 */
const LOW_CONFIDENCE_MARGIN = 0.02;

export function InSessionScreen() {
  const session = useSession((s) => s.session);
  const myLanguage = useSession((s) => s.myLanguage);
  const tier = useSession((s) => s.tier);
  const reset = useSession((s) => s.reset);

  const [partnerLang, setPartnerLang] = useState<LanguageCodeOrUnknown>(() =>
    myLanguage === "es" ? "en" : "es",
  );
  const [referent, setReferent] = useState<CapturedReferent | null>(null);
  const [audioA, setAudioA] = useState<CapturedAudio | null>(null);
  const [audioB, setAudioB] = useState<CapturedAudio | null>(null);
  const [queryAudio, setQueryAudio] = useState<CapturedAudio | null>(null);
  const [prefillRequest, setPrefillRequest] = useState<{
    text: string;
    side: "A" | "B";
    nonce: number;
  } | null>(null);
  const [anchorsExpanded, setAnchorsExpanded] = useState(false);

  const anchors = useAnchors((s) => s.anchors);
  const textModelLoading = useAnchors((s) => s.textModelLoading);
  const textModelReady = useAnchors((s) => s.textModelReady);
  const textModelError = useAnchors((s) => s.textModelError);
  const visionModelLoading = useAnchors((s) => s.visionModelLoading);
  const visionModelReady = useAnchors((s) => s.visionModelReady);
  const visionModelError = useAnchors((s) => s.visionModelError);
  const preloadTextModel = useAnchors((s) => s.preloadTextModel);
  const preloadVisionModel = useAnchors((s) => s.preloadVisionModel);
  const addAnchor = useAnchors((s) => s.addAnchor);
  const removeAnchor = useAnchors((s) => s.removeAnchor);
  const translateText = useAnchors((s) => s.translateText);
  const lastResult = useAnchors((s) => s.lastResult);
  const clearAnchors = useAnchors((s) => s.clear);

  useEffect(() => {
    void preloadTextModel().catch(() => {});
    void preloadVisionModel().catch(() => {});
  }, [preloadTextModel, preloadVisionModel]);

  const myLang = myLanguage ? findLanguage(myLanguage) : undefined;
  const theirLang = findLanguage(partnerLang);
  const mappingActive = anchors.length >= MIN_FIT_N;

  function endSession() {
    clearAnchors();
    reset();
  }

  return (
    <div className="min-h-dvh bg-gradient-to-b from-amber-50/60 via-background to-background dark:from-amber-950/20 dark:via-background dark:to-background">
      <div className="mx-auto max-w-3xl space-y-5 px-4 py-6 md:py-8">
        <AppHeader
          code={session?.code ?? ""}
          role={session?.role ?? "—"}
          tier={tier}
          anchorCount={anchors.length}
          myLang={myLang}
          theirLang={theirLang}
          onChangePartnerLang={setPartnerLang}
          onEnd={endSession}
        />

        <ModelStatus
          textLoading={textModelLoading}
          textReady={textModelReady}
          textError={textModelError}
          visionLoading={visionModelLoading}
          visionReady={visionModelReady}
          visionError={visionModelError}
        />

        <TranslateHero
          myLang={myLang}
          theirLang={theirLang}
          disabled={!textModelReady || anchors.length === 0}
          mappingActive={mappingActive}
          anchorCount={anchors.length}
          referent={referent}
          queryAudio={queryAudio}
          onQueryAudioChange={setQueryAudio}
          translateText={translateText}
          lastResult={lastResult}
          onElicit={(queryText, direction) => {
            setPrefillRequest({
              text: queryText,
              side: direction === "AtoB" ? "A" : "B",
              nonce: Date.now(),
            });
            document.getElementById("teach-text-a")?.scrollIntoView({
              behavior: "smooth",
              block: "center",
            });
          }}
        />

        <TeachSection
          myLang={myLang}
          theirLang={theirLang}
          disabled={!textModelReady}
          referent={referent}
          onReferentChange={setReferent}
          visionReady={visionModelReady}
          audioA={audioA}
          audioB={audioB}
          onAudioAChange={setAudioA}
          onAudioBChange={setAudioB}
          prefillRequest={prefillRequest}
          onAdd={async (a, b, la, lb) => {
            await addAnchor(a, b, la, lb, referent, audioA, audioB);
            setReferent(null);
            setAudioA(null);
            setAudioB(null);
            setPrefillRequest(null);
          }}
        />

        {anchors.length > 0 && (
          <AnchorList
            anchors={anchors}
            myLang={myLang}
            theirLang={theirLang}
            onRemove={removeAnchor}
            expanded={anchorsExpanded}
            onToggle={() => setAnchorsExpanded((s) => !s)}
          />
        )}
      </div>
    </div>
  );
}

/* ─────────────────────────────────────────────────────────────
 *  Header
 * ──────────────────────────────────────────────────────────── */

function AppHeader({
  code,
  role,
  tier,
  anchorCount,
  myLang,
  theirLang,
  onChangePartnerLang,
  onEnd,
}: {
  code: string;
  role: string;
  tier: string;
  anchorCount: number;
  myLang?: Language;
  theirLang?: Language;
  onChangePartnerLang: (code: LanguageCodeOrUnknown) => void;
  onEnd: () => void;
}) {
  return (
    <header className="flex flex-wrap items-center justify-between gap-3">
      <div className="flex items-center gap-3">
        <BrandMark />
        <div className="leading-tight">
          <div className="text-lg font-semibold tracking-tight">
            Ayoob Translate
          </div>
          <div className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
            {code && (
              <span className="font-mono uppercase tracking-wider">{code}</span>
            )}
            {code && <Dot />}
            <span className="capitalize">{role}</span>
            <Dot />
            <span className="capitalize">{tier}</span>
            <Dot />
            <span>{anchorCount} anchor{anchorCount === 1 ? "" : "s"}</span>
          </div>
        </div>
      </div>

      <div className="flex items-center gap-2">
        <div className="flex items-center gap-1 rounded-full border bg-background/80 px-1 py-1 text-xs shadow-sm backdrop-blur">
          <LanguagePill lang={myLang} />
          <span aria-hidden className="text-muted-foreground">
            ⇄
          </span>
          <PartnerLanguageSelect lang={theirLang} onChange={onChangePartnerLang} />
        </div>
        <Button
          variant="ghost"
          size="sm"
          onClick={onEnd}
          className="text-xs text-muted-foreground hover:text-foreground"
        >
          End
        </Button>
      </div>
    </header>
  );
}

function Dot() {
  return <span aria-hidden className="text-muted-foreground/50">·</span>;
}

function BrandMark() {
  return (
    <svg
      viewBox="0 0 36 36"
      className="h-9 w-9 shrink-0"
      aria-label="Ayoob Translate mark"
    >
      <circle
        cx="14"
        cy="18"
        r="9.5"
        className="fill-amber-500/60 dark:fill-amber-400/60"
      />
      <circle
        cx="22"
        cy="18"
        r="9.5"
        className="fill-emerald-500/60 dark:fill-emerald-400/60"
      />
      <circle cx="18" cy="18" r="1.4" className="fill-foreground/80" />
    </svg>
  );
}

function LanguagePill({ lang }: { lang?: Language }) {
  return (
    <span
      dir={lang?.dir}
      className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium"
    >
      <span>{lang?.flag ?? "?"}</span>
      <span className="max-w-[7rem] truncate">{lang?.nativeName ?? "—"}</span>
    </span>
  );
}

function PartnerLanguageSelect({
  lang,
  onChange,
}: {
  lang?: Language;
  onChange: (code: LanguageCodeOrUnknown) => void;
}) {
  return (
    <select
      value={lang?.code ?? "en"}
      onChange={(e) => onChange(e.target.value as LanguageCodeOrUnknown)}
      dir={lang?.dir}
      className="rounded-full bg-transparent px-2 py-0.5 text-xs font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      aria-label="Partner language"
    >
      {LANGUAGES.filter((l) => l.code !== UNKNOWN_LANGUAGE).map((l) => (
        <option key={l.code} value={l.code}>
          {l.flag} {l.nativeName}
        </option>
      ))}
    </select>
  );
}

/* ─────────────────────────────────────────────────────────────
 *  Model status (only visible while loading / on error)
 * ──────────────────────────────────────────────────────────── */

function ModelStatus({
  textLoading,
  textReady,
  textError,
  visionLoading,
  visionReady,
  visionError,
}: {
  textLoading: boolean;
  textReady: boolean;
  textError: string | null;
  visionLoading: boolean;
  visionReady: boolean;
  visionError: string | null;
}) {
  if (textReady && visionReady && !textError && !visionError) return null;
  const items = [
    {
      label: "Text · multilingual-e5-small",
      state: textError
        ? ("error" as const)
        : textReady
          ? ("ready" as const)
          : textLoading
            ? ("loading" as const)
            : ("loading" as const),
      detail: textError ?? undefined,
    },
    {
      label: "Vision · CLIP ViT-B/32",
      state: visionError
        ? ("error" as const)
        : visionReady
          ? ("ready" as const)
          : visionLoading
            ? ("loading" as const)
            : ("loading" as const),
      detail: visionError ?? undefined,
    },
  ];
  return (
    <div className="space-y-1.5 rounded-xl border bg-background/60 p-3 text-xs shadow-sm backdrop-blur">
      {items.map((it) => (
        <div key={it.label} className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span
              className={
                it.state === "ready"
                  ? "h-1.5 w-1.5 rounded-full bg-emerald-500"
                  : it.state === "error"
                    ? "h-1.5 w-1.5 rounded-full bg-destructive"
                    : "h-1.5 w-1.5 animate-pulse rounded-full bg-amber-500"
              }
            />
            <span className="text-muted-foreground">{it.label}</span>
          </div>
          <span
            className={
              it.state === "ready"
                ? "text-emerald-600 dark:text-emerald-400"
                : it.state === "error"
                  ? "text-destructive"
                  : "text-muted-foreground"
            }
          >
            {it.state === "ready"
              ? "ready"
              : it.state === "error"
                ? `error${it.detail ? `: ${it.detail}` : ""}`
                : "loading…"}
          </span>
        </div>
      ))}
    </div>
  );
}

/* ─────────────────────────────────────────────────────────────
 *  Hero: the translate card
 * ──────────────────────────────────────────────────────────── */

function TranslateHero({
  myLang,
  theirLang,
  disabled,
  mappingActive,
  anchorCount,
  referent,
  queryAudio,
  onQueryAudioChange,
  translateText,
  lastResult,
  onElicit,
}: {
  myLang?: Language;
  theirLang?: Language;
  disabled: boolean;
  mappingActive: boolean;
  anchorCount: number;
  referent: CapturedReferent | null;
  queryAudio: CapturedAudio | null;
  onQueryAudioChange: (a: CapturedAudio | null) => void;
  translateText: (
    text: ConfirmedText | null,
    direction: "AtoB" | "BtoA",
    queryReferent?: CapturedReferent | null,
    queryAudio?: CapturedAudio | null,
  ) => Promise<unknown>;
  lastResult: ReturnType<typeof useAnchors.getState>["lastResult"];
  onElicit: (queryText: string, direction: "AtoB" | "BtoA") => void;
}) {
  const [text, setText] = useState("");
  const [direction, setDirection] = useState<"AtoB" | "BtoA">("AtoB");
  const [useReferentQuery, setUseReferentQuery] = useState(true);
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    try {
      // Claim 1(e) requires the query's source-side representation to
      // be computed in the same manner as stored utterances — including
      // the claim 1(b) confirmation gate. Promote typed query text to
      // ConfirmedText here; pass null when the query is audio-only.
      const confirmedText = text.trim() ? confirmText(text) : null;
      await translateText(
        confirmedText,
        direction,
        useReferentQuery ? referent : null,
        queryAudio,
      );
    } finally {
      setBusy(false);
    }
  }

  const inputLang = direction === "AtoB" ? myLang : theirLang;
  const outputLang = direction === "AtoB" ? theirLang : myLang;
  const topCandidate = lastResult?.candidates[0];
  const margin = topCandidate?.confidence ?? 1;
  const isLowConfidence = topCandidate !== undefined && margin < LOW_CONFIDENCE_MARGIN;

  return (
    <Card className="overflow-hidden border-foreground/10 shadow-md">
      <form onSubmit={submit}>
        {/* Direction bar */}
        <div className="flex items-center justify-between gap-2 border-b bg-muted/40 px-4 py-2">
          <DirectionSegmented
            value={direction}
            myLang={myLang}
            theirLang={theirLang}
            onChange={setDirection}
          />
          <Badge
            variant={mappingActive ? "secondary" : "outline"}
            className="font-mono text-[10px]"
          >
            {mappingActive ? `N=${anchorCount}` : `needs ${MIN_FIT_N}`}
          </Badge>
        </div>

        {/* Input pane */}
        <div className="space-y-3 px-4 pb-3 pt-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
            <span dir={inputLang?.dir}>
              {inputLang?.flag} {inputLang?.nativeName ?? "…"}
            </span>
          </div>
          <Input
            dir={inputLang?.dir ?? "ltr"}
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder={`Type a word in ${inputLang?.nativeName ?? "…"}`}
            disabled={disabled || busy}
            className="h-auto border-0 px-0 py-1 text-xl font-medium shadow-none focus-visible:ring-0 md:text-2xl"
          />
          <div className="flex flex-wrap items-center justify-between gap-2">
            <AudioRecorder
              label="or say"
              value={queryAudio}
              onChange={onQueryAudioChange}
              disabled={disabled || busy}
            />
            {referent && referent.thumbnailDataUrls.length > 0 && (
              <label className="flex cursor-pointer items-center gap-1.5 rounded-full border bg-background px-2 py-1 text-[11px] text-muted-foreground hover:text-foreground">
                <input
                  type="checkbox"
                  checked={useReferentQuery}
                  onChange={(e) => setUseReferentQuery(e.target.checked)}
                  className="h-3 w-3 accent-emerald-500"
                />
                <img
                  src={referent.thumbnailDataUrls[0]}
                  alt=""
                  width={16}
                  height={16}
                  className="h-4 w-4 rounded object-cover"
                />
                ground with referent
              </label>
            )}
          </div>
        </div>

        {/* Output pane — the payoff */}
        <div className="min-h-[140px] border-t bg-gradient-to-b from-muted/20 to-muted/50 px-4 py-5">
          <div className="flex items-center justify-between">
            <span
              dir={outputLang?.dir}
              className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground"
            >
              {outputLang?.flag} {outputLang?.nativeName ?? "…"}
            </span>
            {topCandidate && (
              <div className="flex items-center gap-1.5">
                {lastResult?.usedReferent && (
                  <Badge
                    variant="outline"
                    className="gap-1 border-emerald-500/40 bg-emerald-500/10 text-[10px] text-emerald-800 dark:text-emerald-300"
                  >
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                    grounded
                  </Badge>
                )}
                <ConfidencePill score={topCandidate.score} />
              </div>
            )}
          </div>

          {topCandidate ? (
            <>
              <p
                dir={outputLang?.dir ?? "ltr"}
                className="mt-3 text-3xl font-semibold leading-tight tracking-tight md:text-4xl"
              >
                {topCandidate.text}
              </p>
              {lastResult && lastResult.candidates.length > 1 && (
                <ul
                  dir={outputLang?.dir ?? "ltr"}
                  className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground"
                >
                  {lastResult.candidates.slice(1).map((c, i) => (
                    <li key={i} className="flex items-baseline gap-1.5">
                      <span>{c.text}</span>
                      <span className="font-mono text-[10px] opacity-60">
                        {(c.score * 100).toFixed(0)}%
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </>
          ) : (
            <p className="mt-3 text-2xl font-medium text-muted-foreground/50 md:text-3xl">
              {disabled && anchorCount === 0
                ? "Teach an anchor below to start"
                : "Translation appears here"}
            </p>
          )}
        </div>

        {/* Submit + low-confidence elicit */}
        <div className="space-y-2 border-t px-4 py-3">
          <Button
            type="submit"
            disabled={disabled || busy || (!text.trim() && !queryAudio)}
            className="w-full"
          >
            {busy ? "Translating…" : "Translate"}
          </Button>
          {lastResult && isLowConfidence && topCandidate && (
            <div className="flex items-center justify-between gap-3 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-900 dark:text-amber-100">
              <div className="min-w-0">
                <span className="font-medium">Ambiguous.</span>{" "}
                <span className="opacity-80">
                  Candidates tie within {Math.round(margin * 100)}pp — not confident about &ldquo;{lastResult.input}&rdquo;.
                </span>
              </div>
              <Button
                type="button"
                size="sm"
                variant="outline"
                className="shrink-0 border-amber-500/40 bg-background"
                onClick={() => onElicit(lastResult.input, lastResult.direction)}
              >
                Teach →
              </Button>
            </div>
          )}
        </div>
      </form>
    </Card>
  );
}

function DirectionSegmented({
  value,
  myLang,
  theirLang,
  onChange,
}: {
  value: "AtoB" | "BtoA";
  myLang?: Language;
  theirLang?: Language;
  onChange: (v: "AtoB" | "BtoA") => void;
}) {
  return (
    <div className="flex items-center rounded-full bg-background p-0.5 text-xs shadow-sm">
      <button
        type="button"
        onClick={() => onChange("AtoB")}
        className={`rounded-full px-3 py-1 font-medium transition-colors ${
          value === "AtoB"
            ? "bg-foreground text-background"
            : "text-muted-foreground hover:text-foreground"
        }`}
        aria-pressed={value === "AtoB"}
      >
        {myLang?.flag ?? "?"} → {theirLang?.flag ?? "?"}
      </button>
      <button
        type="button"
        onClick={() => onChange("BtoA")}
        className={`rounded-full px-3 py-1 font-medium transition-colors ${
          value === "BtoA"
            ? "bg-foreground text-background"
            : "text-muted-foreground hover:text-foreground"
        }`}
        aria-pressed={value === "BtoA"}
      >
        {theirLang?.flag ?? "?"} → {myLang?.flag ?? "?"}
      </button>
    </div>
  );
}

function ConfidencePill({ score }: { score: number }) {
  const pct = Math.round(score * 100);
  const tone =
    score > 0.7
      ? "bg-emerald-500/15 text-emerald-800 dark:text-emerald-300"
      : score > 0.5
        ? "bg-amber-500/15 text-amber-800 dark:text-amber-300"
        : "bg-muted text-muted-foreground";
  return (
    <span className={`rounded-full px-2 py-0.5 text-[11px] font-mono ${tone}`}>
      {pct}%
    </span>
  );
}

/* ─────────────────────────────────────────────────────────────
 *  Teach section — merges camera + input capture
 * ──────────────────────────────────────────────────────────── */

function TeachSection({
  myLang,
  theirLang,
  disabled,
  referent,
  onReferentChange,
  visionReady,
  audioA,
  audioB,
  onAudioAChange,
  onAudioBChange,
  prefillRequest,
  onAdd,
}: {
  myLang?: Language;
  theirLang?: Language;
  disabled: boolean;
  referent: CapturedReferent | null;
  onReferentChange: (r: CapturedReferent | null) => void;
  visionReady: boolean;
  audioA: CapturedAudio | null;
  audioB: CapturedAudio | null;
  onAudioAChange: (a: CapturedAudio | null) => void;
  onAudioBChange: (a: CapturedAudio | null) => void;
  prefillRequest: { text: string; side: "A" | "B"; nonce: number } | null;
  onAdd: (
    textA: ConfirmedText,
    textB: ConfirmedText,
    langA: string,
    langB: string,
  ) => Promise<void>;
}) {
  const [textA, setTextA] = useState("");
  const [textB, setTextB] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  // Idiomatic React-19 pattern: sync prop to local state during render
  // guarded by a nonce so duplicate props don't re-fire.
  const [lastPrefillNonce, setLastPrefillNonce] = useState<number | null>(null);
  if (prefillRequest && prefillRequest.nonce !== lastPrefillNonce) {
    setLastPrefillNonce(prefillRequest.nonce);
    if (prefillRequest.side === "A") setTextA(prefillRequest.text);
    else setTextB(prefillRequest.text);
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setErr(null);
    setBusy(true);
    try {
      // Claim 1(b): the act of submitting the form constitutes explicit
      // human confirmation of the typed text — promote both sides to
      // ConfirmedText at this boundary before anything else sees them.
      if (!textA.trim() || !textB.trim()) {
        throw new Error("Both utterances must be non-empty.");
      }
      const confirmedA = confirmText(textA);
      const confirmedB = confirmText(textB);
      await onAdd(
        confirmedA,
        confirmedB,
        myLang?.code ?? "unknown",
        theirLang?.code ?? "unknown",
      );
      setTextA("");
      setTextB("");
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const referentCount = referent?.thumbnailDataUrls.length ?? 0;

  return (
    <Card>
      <CardHeader className="pb-3">
        <div className="flex items-center justify-between gap-2">
          <CardTitle className="text-sm font-semibold">
            Teach an anchor
          </CardTitle>
          <Badge
            variant={referentCount > 0 ? "secondary" : "outline"}
            className="text-[10px]"
          >
            {referentCount > 1
              ? `${referentCount} views`
              : referentCount === 1
                ? "referent captured"
                : "text-only"}
          </Badge>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <CameraReferent
          value={referent}
          onChange={onReferentChange}
          disabled={!visionReady}
        />
        <form className="space-y-3" onSubmit={submit}>
          <TeachSide
            id="teach-text-a"
            lang={myLang}
            value={textA}
            onChange={setTextA}
            audio={audioA}
            onAudioChange={onAudioAChange}
            audioLabel="you say"
            disabled={disabled || busy}
          />
          <TeachSide
            id="teach-text-b"
            lang={theirLang}
            value={textB}
            onChange={setTextB}
            audio={audioB}
            onAudioChange={onAudioBChange}
            audioLabel="they say"
            disabled={disabled || busy}
          />
          {err && <p className="text-xs text-destructive">{err}</p>}
          <Button
            type="submit"
            disabled={disabled || busy || !textA.trim() || !textB.trim()}
            className="w-full"
          >
            {busy ? "Embedding…" : "Add anchor"}
          </Button>
        </form>
      </CardContent>
    </Card>
  );
}

function TeachSide({
  id,
  lang,
  value,
  onChange,
  audio,
  onAudioChange,
  audioLabel,
  disabled,
}: {
  id: string;
  lang?: Language;
  value: string;
  onChange: (v: string) => void;
  audio: CapturedAudio | null;
  onAudioChange: (a: CapturedAudio | null) => void;
  audioLabel: string;
  disabled: boolean;
}) {
  return (
    <div className="space-y-2 rounded-lg border bg-muted/20 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Label htmlFor={id} className="text-xs font-medium">
          <span dir={lang?.dir}>
            {lang?.flag ?? "?"} {lang?.nativeName ?? "You"}
          </span>
        </Label>
        <AudioRecorder
          label={audioLabel}
          value={audio}
          onChange={onAudioChange}
          disabled={disabled}
        />
      </div>
      <Input
        id={id}
        dir={lang?.dir ?? "ltr"}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="A word or short phrase"
        disabled={disabled}
        className="bg-background"
      />
    </div>
  );
}

/* ─────────────────────────────────────────────────────────────
 *  Anchor list — collapsible
 * ──────────────────────────────────────────────────────────── */

function AnchorList({
  anchors,
  myLang,
  theirLang,
  onRemove,
  expanded,
  onToggle,
}: {
  anchors: readonly ReturnType<typeof useAnchors.getState>["anchors"][number][];
  myLang?: Language;
  theirLang?: Language;
  onRemove: (id: string) => void;
  expanded: boolean;
  onToggle: () => void;
}) {
  const recent = anchors.slice().reverse();
  const visible = expanded ? recent : recent.slice(0, 3);
  const hidden = anchors.length - visible.length;
  const collapsible = anchors.length > 3;
  return (
    <Card>
      <CardHeader className="pb-3">
        <button
          type="button"
          onClick={onToggle}
          disabled={!collapsible}
          className="flex w-full items-center justify-between text-left disabled:cursor-default"
          aria-expanded={expanded}
        >
          <CardTitle className="text-sm font-semibold">
            Anchors{" "}
            <span className="font-normal text-muted-foreground">
              ({anchors.length})
            </span>
          </CardTitle>
          {collapsible && (
            <span className="text-xs text-muted-foreground">
              {expanded ? "collapse" : `show ${hidden} more`}
            </span>
          )}
        </button>
      </CardHeader>
      <CardContent className="space-y-2">
        {visible.map((a) => (
          <div
            key={a.id}
            className="group flex items-center gap-3 rounded-lg border bg-background p-2 text-sm transition-colors hover:border-muted-foreground/30"
          >
            {a.referent && a.referent.thumbnailDataUrls.length > 0 ? (
              <div className="relative shrink-0">
                <img
                  src={a.referent.thumbnailDataUrls[0]}
                  alt="Referent"
                  width={40}
                  height={40}
                  className="h-10 w-10 rounded-md object-cover"
                />
                {a.referent.thumbnailDataUrls.length > 1 && (
                  <span className="absolute -right-1 -top-1 rounded-full bg-foreground px-1.5 text-[10px] font-semibold leading-4 text-background">
                    ×{a.referent.thumbnailDataUrls.length}
                  </span>
                )}
              </div>
            ) : (
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-md border bg-muted/40 text-[10px] font-medium text-muted-foreground">
                Aa
              </div>
            )}
            <div className="flex min-w-0 flex-1 flex-col gap-0.5">
              <span
                dir={myLang?.dir}
                className="truncate text-sm font-medium"
              >
                {myLang?.flag} {a.utteranceA.text ?? "(audio only)"}
              </span>
              <span
                dir={theirLang?.dir}
                className="truncate text-sm text-muted-foreground"
              >
                {theirLang?.flag} {a.utteranceB.text ?? "(audio only)"}
              </span>
            </div>
            <button
              type="button"
              className="shrink-0 rounded p-1 text-muted-foreground opacity-0 transition-opacity hover:bg-muted hover:text-destructive group-hover:opacity-100"
              onClick={() => onRemove(a.id)}
              aria-label="Remove anchor"
            >
              ×
            </button>
          </div>
        ))}
      </CardContent>
    </Card>
  );
}
