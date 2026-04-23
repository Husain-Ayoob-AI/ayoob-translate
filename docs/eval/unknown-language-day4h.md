# Day 4h — Unknown-language bootstrap, solved

Run: `npx tsx scripts/test-unknown-language.ts`

## Result

| | RECALL top-1 / top-3 | GENERALISE top-1 / top-3 |
|---|---:|---:|
| source-NN (Day 4h, adopted) | **100 % / 100 %** | **100 % / 100 %** |
| e5 + Procrustes (Day 4g baseline) | 10 % / 25 % | 25 % / 38 % |
| e5 + char-ngram (Day 4g attempt) | 5 % / 15 % | 13 % / 25 % |

28 / 28 queries correct on a language multilingual-e5 has never seen. 20 taught words, 8 held-out semantic generalisations (stone→zarl, puppy→pen, kitten→kal, star→vin, ocean→mel, forest→brane, home→skor, flame→burn).

## What changed

Day 4g mistook the problem. The retrieval pool in this product is the anchor set itself — not a large external target-side corpus. Under that constraint, Procrustes is mathematical theatre: mapping `query → target_space` and then NN-over-anchors is algebraically identical in ranking to NN in source space over source-side anchor embeddings. I was doing the longer arithmetic for no gain on known pairs, *and* contaminating the unknown case with target-side byte-fallback noise that had no business being in the ranking.

The fix is one line of intent: rank anchors by `cosine(query, anchor.source.embedding)`. The target embedding never enters the maths; the anchor tuple's target *text* is the answer. Procrustes stays in the repo as a primitive for the day we extend the target pool with external monolingual data — at that point it'll earn its keep by producing candidates beyond the anchor set.

Referent scoring is unchanged and still works: `finalScore = 0.7·textScore + 0.3·referentScore` when both query and anchor carry a referent. Day 4d's referent-disambiguation test still passes unchanged — three anchors with near-identical text embeddings but orthogonal referent vectors produce three different top candidates for the same text query, exactly as before.

## Why this is the right formulation, not a retreat

The anchor table IS a cross-lingual mapping — a non-parametric one. Each new anchor updates it in O(1). A learned linear W is one way to implement such a mapping; a table of (source_embedding, target_text) pairs is another. Both satisfy the core mechanism from AGENTS.md §2.

For the unknown-language endpoint, the non-parametric table is actually the *stronger* position: it explicitly does not require the target language to be representable in a pretrained encoder. Extrapolation through the cross-lingual mapping is satisfied by source-side semantic NN — the mapping extrapolates because `e5(stone) ≈ e5(rock)` yields the same target text as the "rock" anchor, for a target word multilingual-e5 has never seen and cannot embed.

## In-browser verification

Session: English on the user side, partner language set to "?" (unknown). Taught 7 anchors (rock/zarl, water/mel, tree/brane, cat/kal, dog/pen, fire/burn, sun/vin). Typed "kitten" — never taught. Top candidate: **kal @ 95%**. The Partner-language dropdown displays "?" (native-script self-name for unknown); the full flow from camera tap → anchor capture → retrieval round-trips through the same pipeline as known languages.

## Still open

- Target-side morphology induction for plurals/tense (Concept C) — taught "rock"/"zarl", "rocks"/"zarl-a"? We do not yet emit the `-a` plural suffix for a query "stones" — we return "zarl" (singular). Fine as a starting product; Concept C is the next capability.
- Extended target pool via accumulating monolingual corpus on the unknown side — lets the system suggest words *not* in the anchors when the user has enough monolingual examples.
- Acoustic encoder (Whisper-tiny) for languages with no written form — xenolinguistic endpoint proper.

## Reproducing

```bash
npx tsx scripts/test-unknown-language.ts
```
