# Ayoob Translate

A few-shot translator that learns new languages from a handful of user-taught
word-anchor pairs and generalises to words it has never seen — including words
in languages no pretrained model has ever encountered.

## The idea

Every shipping translator is **system-as-teacher**: the model knows the
vocabulary, you pick from it. This inverts the relationship. You are the
teacher. You point at a referent — a rock, a cup, a colour — speak or type a
word in language A and a word in language B, and the system stores the tuple.
After a handful of tuples it can translate words it was never taught, in both
directions, because the anchor set itself becomes the cross-lingual map.

The core mechanism is deliberately small: retrieval over grounded anchor
tuples, with a multilingual-e5 text encoder on known languages and character
n-gram fallback on unknown ones. A vision referent (CLIP ViT-B/32) can be
attached to disambiguate homonyms and bridge languages that have no written
form pretrained models can embed.

## The Klingon experiment

Klingon (tlhIngan Hol) is a real constructed language with canonical
vocabulary, agglutinative morphology, and phonological capitalisation.
The multilingual-e5 encoder has essentially no pretraining signal on it,
which makes it a clean test for the "teach a new language" use case.

**Setup.** 10 English ↔ Klingon anchors using canonical Okrand vocabulary
(rock/nagh, water/bIQ, tree/Sor, cat/vIghro', dog/Ha'DIbaH, fire/qul,
sun/jul, bird/bo'Degh, house/juH, fish/ghotI').

**The headline test.** Ask the system to decode Klingon words it was *never
taught*, formed by applying canonical Klingon affixes (`-'a'` augmentative,
`-mey` plural, `-Hom` diminutive, `-pu'` animate plural, `-wI'` agent) to
the taught stems:

```
nagh'a'      → rock     (boulder)
naghmey      → rock     (rocks, plural)
Sor'a'       → tree     (great tree)
Sormey       → tree     (trees, plural)
juH'a'       → house    (homeland)
juHmey       → house    (houses)
bIQ'a'       → water    (sea — literally "great water")
qulHom       → fire     (small fire)
julwI'       → sun      (sun-agent)
bo'Deghpu'   → bird     (birds, animate plural)
```

**10 out of 10.** Every novel Klingon word correctly decoded from 10
taught anchors, all well above the margin threshold. Run the script
yourself with `npx tsx scripts/test-klingon.ts`; full write-up in
[`docs/eval/klingon-day6.md`](docs/eval/klingon-day6.md).

### Full Klingon battery (reproducible)

| Battery | What it tests | Result |
|---|---|---|
| Direct recall | query the exact anchor word | **10/10 (100%)** |
| Synonym generalisation | English synonyms → Klingon | **9/10 (90%)** |
| **Novel Klingon** | affixed stems → English | **10/10 (100%)** |
| Elicit-on-unknown | low-margin gate on out-of-vocab | 3/7 flagged |
| Image-only query | photo → Klingon word | 8/21 (38%) |

### Bonus: invented language, 20 anchors

Same test with an invented target language ("Lorem") that no pretrained
model has ever seen:

- **RECALL** (query the exact taught word): 20/20 (100%)
- **GENERALISE** (query an unseen synonym): 8/8 (100%)

Run with `npx tsx scripts/test-unknown-language.ts`.

## Approach

- **Text retrieval over anchors.** Given a query in language A, embed it
  with multilingual-e5, rank anchor sources by cosine similarity, return the
  paired language-B text. No parametric cross-lingual mapping needed — the
  anchor table *is* the mapping.
- **Character n-grams for novel stems.** Lets a Klingon suffix on a taught
  stem still hit the right anchor. The `max(e5_cosine, char_cosine)` signal
  means known languages use semantic similarity and unknown languages fall
  back to orthographic similarity without any config switch.
- **Optional vision referent.** Tap a camera frame to attach a CLIP
  embedding to an anchor; at query time the referent breaks ties between
  anchors with near-identical text.
- **All inference runs in the browser.** transformers.js in a Web Worker,
  WebGPU when available, CPU fallback otherwise. No server round-trip on
  the critical path.

## Stack

Next.js 16 (App Router), React 19, TypeScript strict, Tailwind v4,
shadcn/ui, Zustand for state, Firebase for optional cross-device sync.
ML via `@huggingface/transformers` (transformers.js v3) in a dedicated
Web Worker.

## Running it locally

```bash
npm install
npm run dev
```

Open <http://localhost:3000>. First session downloads the text and vision
models (~200 MB total, cached in OPFS after).

Evaluation scripts:

```bash
npx tsx scripts/test-klingon.ts            # the Klingon battery above
npx tsx scripts/test-unknown-language.ts   # 100% on an invented language
npx tsx scripts/test-novel-word.ts         # generalisation to unseen morphology
npx tsx scripts/test-referent-scoring.ts   # referent disambiguation
```

## Motivation and status

This is a personal side-project, built on personal time as an open
exploration of few-shot cross-lingual learning. It is not a commercial
product and has no roadmap other than my own curiosity.

**Current state.** The text-side and novel-word mechanisms work end-to-end
(the Klingon result above is reproducible from a fresh clone). The
vision-bridge path works where CLIP ViT-B/32 gives clean separation
(cats, dogs, houses) and is encoder-limited on harder concepts (rocks,
birds, water). Cross-device Firebase sync is scaffolded but not wired up.
Audio capture exists as a fourth signal path, recorded but not yet used
in retrieval.

An ongoing project — published as it develops.
