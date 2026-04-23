# Day 4g — Unknown-language bootstrap: negative result and the real roadmap

Run: `npx tsx scripts/test-unknown-language.ts`

## The setup

A constructed language "Lorem" — 20 invented (English, Lorem) anchor pairs. `multilingual-e5-small` has never seen any Lorem token, so the target language is genuinely out-of-vocabulary for the pretrained encoder. Two regimes:

- **A. e5 on both sides.** Source e5(English) and target e5(Lorem). Procrustes aligns them. Lorem embeddings come from e5's byte-level subword fallback — weak but present signal.
- **B. e5 on source, char-ngram on target.** Target gets a deterministic character-n-gram hash (FNV-1a, n=2/3/4, dim=384). Idea: give each Lorem word a structured, retrievable fingerprint that doesn't depend on pretraining.

Two tests per regime:

- **RECALL** — query the exact English anchor word. Should be a gimme (direct retrieval of a stored pair).
- **GENERALISE** — query an unseen English synonym/relation (e.g. "stone" after teaching "rock"/"zarl"). Needs source-side semantic clustering to carry to the right target.

## Numbers

|   | RECALL top-1 | RECALL top-3 | GENERALISE top-1 | GENERALISE top-3 |
|---|---:|---:|---:|---:|
| e5 on both sides | 10% | 25% | 25% | 38% |
| e5 / char-ngram fallback | 5% | 15% | 13% | 25% |

## What this actually means

**The char-ngram fallback is worse than doing nothing.** On Latin-script invented words, e5's byte-level subword fallback produces more usable vectors than a from-scratch character-hashing embedding, at least under the anchor counts our product targets.

Both regimes are dismal on absolute numbers. At N=20 with our annealed prior `λ(N) = dim²/(N+dim) = 365`, Procrustes is 18:1 dominated by the identity prior — the mapping is approximately `W = I`. With `W ≈ I`, the projected query vector is just the source embedding itself, and retrieval reduces to "which target word's embedding is closest to the source query in the raw encoder space." For a language the encoder has *never seen*, that question has no meaningful answer — all out-of-vocabulary targets look like byte-fallback noise, so one of them (here, the shortest: "mel") dominates spuriously.

The contradiction sitting at the centre of this:

- **Low-N regime needs a strong identity prior** so we never collapse below baseline on languages the encoder knows. This is what Day 3's ridge and Day 4f's annealed schedule buy us.
- **Unknown-language regime needs Procrustes to *actually learn* the mapping** because the source and target don't share pretrained geometry; there's no useful baseline to fall back on.

Those two requirements fight each other. A single fixed schedule can't satisfy both.

## What was reverted

`src/stores/anchor-store.ts` is back to using multilingual-e5 on both sides unconditionally. The char-ngram path was a strictly worse default. `src/ml/char-embedding.ts` stays in the tree as a primitive for future work (online corpus accumulation, morphology induction — see below), but nothing calls it on the product path.

## What actually solves it — roadmap

The real unknown-language capability needs **two** things, not one:

### 1. A target-side representation that doesn't require pretraining

Candidates, ordered by amount-of-work:

- **Character-level pretrained encoder**: CANINE, ByT5, or Xenova/mT5 byte encoder. ONNX-convertible, ~100 MB in q8. Gives structured representations for any Unicode input without a character-hashing ceiling.
- **Session-local subword learner**: train a tiny unigram LM on the accumulating unknown-language corpus (every utterance the user has ever typed on that side), derive BPE/SentencePiece merges online, build embeddings from co-occurrence. This is the Concept C direction.
- **Acoustic-level encoder**: when Whisper-tiny lands, we can use its encoder outputs directly as target-side embeddings even for a language with no written form. For the xenolinguistic / Project-Hail-Mary endpoint, this is actually the right answer.

### 2. A switching schedule that lets Procrustes *learn* when the prior is wrong

The annealed `λ(N) = dim²/(N+dim)` schedule assumes the identity prior is a safe baseline. For known-language pairs it is. For unknown-language pairs it isn't — identity has no meaning when the two spaces have no pretrained alignment. Options:

- **Detect the prior-is-wrong regime and disable annealing.** Signal: target-side embedding variance across anchors is near-random (they're not actually learned representations, just byte noise). When that holds, drop λ to 0 or use a *different* prior (e.g. minimum-norm instead of identity).
- **Switch to nearest-anchor lookup with no Procrustes at all** for truly novel targets. Retrieval becomes: "which taught word is the closest source-side neighbour of my query?" — direct dictionary lookup, no alignment maths. Loses morphological generalisation but gains recall correctness.
- **Triangular-loss fit through the referent** (already mentioned as parked in AGENTS.md §5). The vision embedding is a pivot that *does* have cross-language meaning even when the text encoder doesn't. Learn `W_A: textA → ref` and `W_B: textB → ref` separately; each of those is a well-posed problem because the referent space is grounded.

### 3. Accumulating monolingual corpus on the unknown side

Every anchor contributes one utterance to the unknown-language corpus. Over a session, that corpus grows — and its distribution of characters / phonemes / subword units becomes statistically useful for encoding *other* words in the same language. Concept C (morphology induction) sits on top of this: once we can tokenise the unknown side into stable units, we can detect that "zarl → zarla" and "mel → mela" share a morphological transformation, and apply it to unseen roots.

## Recommendation

Promote this to the top of Day 5's work:

1. Whisper-tiny integration (unlocks acoustic-level target-side encoding + completes DNA rule 8)
2. Session-local subword learner for the unknown-language corpus
3. Regime-switching for Procrustes — identity prior when known pair, minimum-norm / zero prior / triangular-through-referent when unknown pair
4. Concept C: morphology induction from anchor subtype contrasts

What the current product CAN do faithfully: languages multilingual-e5 already knows something about, including the ~100 languages in its pretrained set — that covers most real deployment scenarios (refugee aid, diplomatic liaison, tourism). What it *cannot* yet do: bootstrap a genuinely undocumented language from zero pretrained knowledge. That's Day 5+ work and the piece this codebase is honestly not shipping today.

## Reproducing

```bash
npx tsx scripts/test-unknown-language.ts
```

Full raw output included above.
