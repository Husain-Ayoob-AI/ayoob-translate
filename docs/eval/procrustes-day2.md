# Day 2 Procrustes eval — results

Run: `npx tsx scripts/eval-procrustes.ts`
Model: `Xenova/multilingual-e5-small` (q8 ONNX), dim = 384.
Data: MUSE bilingual dictionaries, train (0-5000) as anchor pool, test (5000-6500) as held-out.
Retrieval pool: union of all tgt words in train + test (richer than test-only).

## Raw numbers

### English → Spanish (same script, high-resource)
| anchors | P@1 | P@5 | P@10 | cond |
|---:|---:|---:|---:|---:|
| baseline (no mapping) | 62.1% | 80.2% | 84.3% | — |
| 10 | 0.0% | 0.1% | 0.3% | 1.05e21 |
| 50 | 0.3% | 0.6% | 0.9% | 8.34e20 |
| 100 | 0.7% | 2.6% | 4.9% | 6.53e20 |
| 500 | 66.0% | 79.7% | 83.3% | 1.58e12 |
| **1000** | **71.8%** | **84.2%** | **87.1%** | 2.11e11 |

### English → Arabic (script change)
| anchors | P@1 | P@5 | P@10 | cond |
|---:|---:|---:|---:|---:|
| baseline (no mapping) | 22.6% | 40.8% | 47.7% | — |
| 10 | 0.0% | 0.0% | 0.0% | 5.56e21 |
| 50 | 0.1% | 0.6% | 0.9% | 1.23e20 |
| 100 | 0.2% | 1.4% | 2.3% | 4.08e19 |
| 500 | 9.1% | 20.6% | 26.6% | 5.58e11 |
| 1000 | 18.1% | 34.4% | 41.7% | 1.14e12 |

**Procrustes still hurts at 1000 anchors.** Crossover has not yet happened.

### English → Chinese (typologically distant)
| anchors | P@1 | P@5 | P@10 | cond |
|---:|---:|---:|---:|---:|
| baseline (no mapping) | 26.6% | 36.5% | 42.3% | — |
| 10 | 0.0% | 0.1% | 0.3% | 1.22e21 |
| 50 | 0.1% | 0.9% | 1.5% | 4.82e20 |
| 100 | 0.1% | 1.8% | 2.6% | 1.23e20 |
| 500 | 16.1% | 33.1% | 40.3% | 1.02e12 |
| **1000** | **34.0%** | **53.4%** | **60.5%** | 3.47e11 |

## Findings

1. **Naive orthogonal Procrustes needs N ≫ dim to converge.** With dim = 384, anchor counts below ~500 produce degenerate W (condition numbers 1e19–1e21). Accuracy collapses to near zero.

2. **Once N exceeds dim, Procrustes beats baseline on en-es (+9.7 pp P@1) and en-zh (+7.4 pp P@1).** The mechanism works — it just needs enough anchors.

3. **Naive Procrustes still loses on en-ar at 1000 anchors** (18.1% vs 22.6% baseline). Low-resource + script-change pairs will need much more data or a different method.

4. **Multilingual-e5 is a strong baseline.** It already does zero-shot cross-lingual retrieval at 62% (en-es), 27% (en-zh), 23% (en-ar). Any online mapping must beat this.

## What this means for the product

The core product targets **tens of anchors**, not thousands. Naive orthogonal Procrustes is **the wrong tool at that scale** — it will reliably make translation worse than doing nothing.

Day 3 priorities (updated):

- **Identity-prior (regularised) Procrustes.** Fit `W = argmin ||XW − Y||_F² + λ‖W − I‖_F²`. At small N the penalty dominates and W ≈ I (we fall back to raw multilingual-e5, which is strong). As N grows, λ relaxes and we approach the unregularised solution.
- **Low-rank correction.** Learn `W = I + U Vᵀ` with rank ≪ dim. Needs O(rank · dim) anchors rather than O(dim²).
- **Hard heuristic fallback.** Below some threshold N, skip the mapping entirely and use baseline retrieval. Never regress below baseline.
- **Consider dimension reduction.** Project into a 64- or 128-dim subspace before alignment. Cheaper inference and fewer parameters to fit from few anchors.

This finding is actually good news. We empirically proved the mechanism works with enough data, discovered the real failure mode before it shipped, and now know exactly what Day 3 has to deliver.

## Reproducing

```bash
npx tsx scripts/eval-procrustes.ts
```

Model weights (~120MB q8 ONNX) cache to the HuggingFace cache dir on first run.
MUSE dicts cache to `.cache/muse/`.
