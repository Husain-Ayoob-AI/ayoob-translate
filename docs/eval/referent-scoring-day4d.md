# Day 4d — Referent in the retrieval math

Run: `npx tsx scripts/test-referent-scoring.ts`

## Why this matters

AGENTS.md §2 describes the mechanism as

> binding the two utterance embeddings through the referent embedding

Day 4c stored the referent embedding on every anchor but didn't actually use it at retrieval time — the referent was merely indexing decoration, not a structural part of the translation. Day 4d closes that gap by wiring the referent into the candidate scoring step.

## Scoring function (`src/ml/anchor-store.ts`, `translate()`)

```
textScore       = cosine(W · query_text_emb, anchor_text_emb)
referentScore   = cosine(query_referent_emb, anchor_referent_emb)  // or null
finalScore      = textScore                                        // if no referent available
                | TEXT_WEIGHT · textScore + REFERENT_WEIGHT · referentScore   // otherwise

TEXT_WEIGHT = 0.7
REFERENT_WEIGHT = 0.3
```

`W` is still the Day 3 ridge Procrustes mapping (`fitProcrustes(anchors, { identityPriorWeight: dim })`). The text path is untouched — an anchor or query without a referent sees pure text retrieval and never regresses below the Day 4b behaviour. The referent only *breaks ties* or reorders near-ties.

## Proof of the mechanism

The headless browser's `canvas.captureStream` stalled on a single frame across multiple mock captures, so the preview eval could not demonstrate that the top candidate follows the referent. `scripts/test-referent-scoring.ts` drives the scoring directly with crafted unit-vector referents in a clean synthetic case:

- Three anchors with *nearly identical* text embeddings (all "square" / "cuadrado X"); `textScore` ties at 100% across all candidates for a bare text query.
- Three orthogonal referent vectors (red / green / blue on separate axes of the 512-dim CLIP projection space).

Output:

```
── Query 'square' · no referent ──
   top candidate: cuadrado verde          (arbitrary — text ties)
   all candidates text=100  ref=—  score=100

── Query 'square' · referent=red ──
   top candidate: cuadrado rojo
     cuadrado rojo    text=100  ref=100   score=100.0
     cuadrado verde   text=100  ref=9.1   score=72.7
     cuadrado azul    text=100  ref=9.1   score=72.7

── Query 'square' · referent=green ──
   top candidate: cuadrado verde  (same query text; ranking flipped by referent)

── Query 'square' · referent=blue ──
   top candidate: cuadrado azul   (flipped again)
```

Same 384-dim text query, three different referents, three different top candidates. The referent embedding is genuinely in the retrieval path.

## Product UX

- The anchor-capture flow stays the same (CameraReferent → staged `referent` state → consumed on "Add anchor").
- The translate card now exposes a checkbox: "Use captured referent in retrieval (30% weight)". Disabled when no referent is staged; checked by default when one is.
- Per-candidate scoring breakdown now shows `t{textScore}·r{referentScore}` next to the percent for each candidate, so it's visible when the referent is re-ranking.
- A `grounded by referent` badge appears on the top candidate when `usedReferent: true`.

## Outstanding

- Day 4e: λ annealing schedule (carried over from Day 3).
- Day 4f: Web Worker for both embedders (main thread still blocks).
- Day 5: Firebase cross-device sync.
- Day 6: (separate ML concern) a more sophisticated triangular loss at fit time — `min ||W_A · textA − referent||² + ||W_B · textB − referent||²` — to make the referent load-bearing during training, not only at retrieval. Parked pending evidence this is necessary; retrieval-time scoring is defensible as-is.
