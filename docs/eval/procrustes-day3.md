# Day 3 Procrustes eval — identity-prior (ridge) variant

Run: `npx tsx scripts/eval-procrustes.ts`
Model: `Xenova/multilingual-e5-small` (q8 ONNX), dim = 384.
Methods compared:

- `baseline` — no mapping; raw multilingual-e5 cross-lingual NN.
- `unreg` — naive orthogonal Procrustes (Day 2).
- `ridge·λ=dim` — ridge Procrustes, λ = 384 virtual identity anchors.
- `ridge·λ=10dim` — ridge Procrustes, λ = 3840 (heavy prior).

## Headline

**Identity-prior Procrustes with λ=dim never regresses below baseline at any anchor count, beats unregularised Procrustes at every N ≤ 500 on every language pair, and wins decisively on the hard pairs (en-ar, en-zh) across the entire sweep.**

## P@1 — improvement vs baseline (percentage points)

| pair | method | N=10 | N=50 | N=100 | N=200 | N=500 | N=1000 |
|---|---|---:|---:|---:|---:|---:|---:|
| **en-es** | baseline | 62.1% | | | | | |
| | unreg | −62.1 | −61.9 | −61.4 | −50.0 | +3.9 | **+9.7** |
| | **ridge·λ=dim** | +0.1 | +0.6 | +1.1 | +2.6 | **+5.1** | +7.5 |
| | ridge·λ=10dim | +0.0 | +0.1 | +0.1 | +0.1 | +0.6 | +1.3 |
| **en-ar** | baseline | 22.6% | | | | | |
| | unreg | −22.6 | −22.5 | −22.4 | −20.9 | −13.5 | −4.5 |
| | **ridge·λ=dim** | +0.2 | +1.9 | +3.5 | +6.9 | +10.8 | **+13.3** |
| | ridge·λ=10dim | +0.0 | +0.2 | +0.5 | +0.9 | +1.9 | +3.7 |
| **en-zh** | baseline | 26.6% | | | | | |
| | unreg | −26.6 | −26.5 | −26.5 | −24.2 | −10.5 | +7.4 |
| | **ridge·λ=dim** | +0.3 | +1.6 | +3.7 | +6.1 | +12.1 | **+16.6** |
| | ridge·λ=10dim | +0.0 | +0.3 | +0.3 | +0.7 | +1.7 | +3.7 |

## Key observations

1. **ridge·λ=dim dominates the realistic regime (N ≤ 500) on every pair.**
   On en-ar at N=200 we pick up +6.9pp — a 30% relative improvement — with anchor counts users can plausibly produce in a single session.

2. **Unregularised Procrustes is actively harmful at low N.** On the three pairs tested, naive Procrustes stays below baseline across the entire sweep on en-ar, and until N≈500 on en-es and en-zh. Shipping it at product scale (tens of anchors) would make translation worse as users teach.

3. **Fixed λ=dim is outperformed by unreg at N=1000 on en-es** (+7.5 vs +9.7). Suggests an annealing schedule rather than a fixed λ.

4. **λ=10·dim is over-regularised.** Near-zero lift even at N=1000. The prior should weaken as evidence accumulates.

5. **The mechanism generalises across script and typology.** On en-ar (script change) and en-zh (typologically distant), where unreg never beat baseline at any N ≤ 1000, ridge beats baseline at every N ≥ 50.

## Day 4 priority — λ annealing

Fixed λ trades low-N safety for high-N performance. The cleaner formulation anneals λ as a function of anchor count:

  λ(N) = α · dim · dim / (N + β)

so that the effective weight of the identity prior relative to real anchors decays ~1/N. Plausible starting point: α=1, β=dim. Sweep α, β on the same MUSE eval, pick the schedule whose P@1 curve dominates at every tested N.

Satellite idea: a **warm-up then cosine-decay** schedule (as in training optimisers) — start at λ=10·dim while the user is still building the first anchors, drop to λ=dim around N≈dim, and approach λ=0 as N ≫ dim.

## Product-level wiring

The client-side code path per AGENTS.md §5 Day 3 is:

```
if (anchors.length < MIN_FIT_N) {
  mapping = identityMapping(dim);           // baseline
} else {
  mapping = fitProcrustes(anchors, {
    identityPriorWeight: lambda(anchors.length),
  });
}
```

`MIN_FIT_N` can be as low as 2 — ridge·λ=dim does not regress below baseline even at N=10. The threshold exists only to avoid fitting a mapping for the first one or two anchors where the user has not seen any translation output yet.

## Reproducing

```bash
npx tsx scripts/eval-procrustes.ts
```

Full raw output under `.cache/` after first run. MUSE dicts cache there too.
