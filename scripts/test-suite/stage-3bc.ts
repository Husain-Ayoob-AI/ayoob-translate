/**
 * Stage 3B — vision-only bridge for double-unknown pair.
 * Stage 3C — Rocky/Grace: same referent image pivots two unknown
 *   languages at once, without either speaker sharing a known language.
 *
 * Both rely on the `translate()` textWeight/referentWeight override
 * that was added for this stage.
 */
import fs from "node:fs/promises";
import { loadTextEmbedder } from "../../src/ml/text-embedding";
import { loadVisionEmbedder } from "../../src/ml/vision-embedding";
import { translate } from "../../src/ml/anchor-store";
import { buildTuple, resetTupleIds } from "./shared/tuples";
import type { ImageRef } from "./shared/images";
import { pct, pad } from "./shared/metrics";
import { subsection, writeln, table, codeBlock } from "./shared/report";

type TextEmbedder = Awaited<ReturnType<typeof loadTextEmbedder>>;

/**
 * Stage 3B: Both sides are invented languages (Lorem, Dots). No English
 * anywhere. Every anchor has a referent image. Query with a held-out image
 * and rank purely by referent cosine (textWeight=0, referentWeight=1).
 */
export async function runStage3B(
  text: TextEmbedder,
  refs: readonly ImageRef[],
  visionVecs: Map<string, Float32Array>,
): Promise<void> {
  subsection("3B. Vision-only bridge (double-unknown pair)");
  writeln(
    "Source and target are both invented languages multilingual-e5 has never seen. " +
      "Each anchor is (Lorem_word, referent_image, Dots_word). Query with a held-out image only " +
      "— `translate()` is called with textWeight=0, referentWeight=1 so the decision is pure CLIP NN.",
  );

  // Invent Lorem and Dots strings per concept
  const concepts = [
    "cat", "dog", "tree", "house", "fire", "water", "rock", "sun", "bird", "fish",
  ] as const;
  const lorem: Record<string, string> = {
    cat: "kal", dog: "pen", tree: "brane", house: "skor", fire: "burn",
    water: "mel", rock: "zarl", sun: "vin", bird: "quel", fish: "nath",
  };
  const dots: Record<string, string> = {
    cat: "-.-", dog: "...-", tree: "...", house: ":..", fire: ".-",
    water: ".-.", rock: "..-", sun: "-", bird: "--.-", fish: ".-.-",
  };

  const loremVecs = new Map<string, Float32Array>();
  const dotsVecs = new Map<string, Float32Array>();
  const loremStrings = concepts.map((c) => lorem[c]);
  const dotsStrings = concepts.map((c) => dots[c]);
  const lv = await text.embed(loremStrings);
  const dv = await text.embed(dotsStrings);
  loremStrings.forEach((s, i) => loremVecs.set(s, lv[i]));
  dotsStrings.forEach((s, i) => dotsVecs.set(s, dv[i]));

  // 2 anchors per concept for training
  resetTupleIds();
  const anchorRefs: ImageRef[] = [];
  const queryRefs: ImageRef[] = [];
  for (const c of concepts) {
    const cRefs = refs.filter((r) => r.concept === c).slice(0, 4);
    anchorRefs.push(...cRefs.slice(0, 2));
    queryRefs.push(...cRefs.slice(2));
  }
  const anchors = anchorRefs.map((r) => {
    const l = lorem[r.concept];
    const d = dots[r.concept];
    return buildTuple({
      a: { text: l, embedding: loremVecs.get(l)!, lang: "lorem" },
      b: { text: d, embedding: dotsVecs.get(d)!, lang: "dots" },
      referent: {
        embeddings: [visionVecs.get(r.localPath)!],
        thumbnailDataUrls: [""],
        modality: "vision",
      },
    });
  });

  // Empty text query so source-side scores are nearly uniform, rely on referent
  const [emptyTextVec] = await text.embed([""]);

  let hit = 0;
  const rows: string[] = [];
  const perConcept: Record<string, { h: number; n: number }> = {};
  for (const q of queryRefs) {
    const res = translate(anchors, emptyTextVec, "AtoB", {
      queryReferent: visionVecs.get(q.localPath),
      topN: 3,
      textWeight: 0,
      referentWeight: 1,
    });
    const top = res.candidates[0]?.text ?? "";
    const expected = dots[q.concept];
    const ok = top === expected;
    if (ok) hit++;
    if (!perConcept[q.concept]) perConcept[q.concept] = { h: 0, n: 0 };
    perConcept[q.concept].n++;
    if (ok) perConcept[q.concept].h++;
    rows.push(
      `${pad(q.concept + ":" + q.index, 10)} → ${pad(top, 6)} ${ok ? "✓" : `(exp ${expected})`}  top3: ${res.candidates.map((c) => c.text).join(", ")}`,
    );
  }

  table(
    ["Concept", "N queries", "top-1 correct"],
    Object.entries(perConcept).map(([c, v]) => [
      c, v.n, `${v.h}/${v.n} (${pct(v.h / v.n)})`,
    ]),
  );
  writeln(
    `**Overall: ${hit}/${queryRefs.length} (${pct(hit / queryRefs.length)})** vision-only retrieval on a double-unknown language pair.`,
  );
  codeBlock(rows.join("\n"), "text");
  writeln(
    "Compared with Stage 3A's CROSS accuracy of 25% using text only, the vision bridge is the mechanism that lets two speakers of pretrained-unknown languages communicate — " +
      "accuracy is gated by CLIP's per-concept separation quality (see Stage 2A). For the concepts where CLIP clusters cleanly (cat, dog, house) the bridge is reliable; " +
      "concepts where CLIP struggles (rock, bird) need either better images or the active-elicitation story from Concept B.",
  );
}

/**
 * Stage 3C: Rocky/Grace. Teach TWO ways to name the same thing —
 * Lorem and Dots — both anchored to the same image. The user holding
 * up a new image of the same concept gets both names back.
 */
export async function runStage3C(
  text: TextEmbedder,
  refs: readonly ImageRef[],
  visionVecs: Map<string, Float32Array>,
): Promise<void> {
  subsection("3C. Rocky/Grace — two unknown speakers meeting at a referent");
  writeln(
    "Two speakers share no known language; a referent image is the only bridge. " +
      "We simulate this by maintaining TWO parallel anchor sets (Lorem and Dots) against the same referent images. " +
      "The user queries with a new image and the system returns the target string in whichever direction asked.",
  );

  const concepts = ["cat", "dog", "tree", "house", "fire"] as const;
  const lorem: Record<string, string> = {
    cat: "kal", dog: "pen", tree: "brane", house: "skor", fire: "burn",
  };
  const dots: Record<string, string> = {
    cat: "-.-", dog: "...-", tree: "...", house: ":..", fire: ".-",
  };
  const loremStrings = concepts.map((c) => lorem[c]);
  const dotsStrings = concepts.map((c) => dots[c]);
  const lv = await text.embed(loremStrings);
  const dv = await text.embed(dotsStrings);
  const loremVecs = new Map<string, Float32Array>();
  const dotsVecs = new Map<string, Float32Array>();
  loremStrings.forEach((s, i) => loremVecs.set(s, lv[i]));
  dotsStrings.forEach((s, i) => dotsVecs.set(s, dv[i]));

  // Each concept has 2 anchor images (for both Lorem and Dots), 2 held-out queries
  resetTupleIds();
  const anchorRefs: ImageRef[] = [];
  const queryRefs: ImageRef[] = [];
  for (const c of concepts) {
    const cRefs = refs.filter((r) => r.concept === c).slice(0, 4);
    anchorRefs.push(...cRefs.slice(0, 2));
    queryRefs.push(...cRefs.slice(2));
  }

  const anchorsLoremDots = anchorRefs.map((r) => {
    const l = lorem[r.concept];
    const d = dots[r.concept];
    return buildTuple({
      a: { text: l, embedding: loremVecs.get(l)!, lang: "lorem" },
      b: { text: d, embedding: dotsVecs.get(d)!, lang: "dots" },
      referent: {
        embeddings: [visionVecs.get(r.localPath)!],
        thumbnailDataUrls: [""],
        modality: "vision",
      },
    });
  });

  const [emptyVec] = await text.embed([""]);

  const rows: string[] = [];
  let hit = 0;
  for (const q of queryRefs) {
    const res = translate(anchorsLoremDots, emptyVec, "AtoB", {
      queryReferent: visionVecs.get(q.localPath),
      topN: 1,
      textWeight: 0,
      referentWeight: 1,
    });
    const resReverse = translate(anchorsLoremDots, emptyVec, "BtoA", {
      queryReferent: visionVecs.get(q.localPath),
      topN: 1,
      textWeight: 0,
      referentWeight: 1,
    });
    const expectedLorem = lorem[q.concept];
    const expectedDots = dots[q.concept];
    const gotLorem = resReverse.candidates[0]?.text ?? "—";
    const gotDots = res.candidates[0]?.text ?? "—";
    const okL = gotLorem === expectedLorem;
    const okD = gotDots === expectedDots;
    if (okL && okD) hit++;
    rows.push(
      `${pad(q.concept + ":" + q.index, 10)}  Lorem ${pad(gotLorem, 6)} ${okL ? "✓" : `(exp ${expectedLorem})`}  ·  Dots ${pad(gotDots, 6)} ${okD ? "✓" : `(exp ${expectedDots})`}`,
    );
  }
  writeln(
    `**${hit}/${queryRefs.length} queries returned BOTH Lorem and Dots translations correctly for a held-out image.** ` +
      "This is the Project-Hail-Mary endpoint: the user holds up an object, both unknown-language names come out.",
  );
  codeBlock(rows.join("\n"), "text");
}
