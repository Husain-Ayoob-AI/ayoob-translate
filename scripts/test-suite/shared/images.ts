/**
 * Image corpus fetcher for vision stages.
 *
 * Pexels direct-CDN URLs — all verified HEAD 200 before commit. Pexels
 * photos are CC-licensed (free for any use, no attribution required).
 * Cached under `.cache/images/<concept>-<idx>.jpg` after first download.
 */
import fs from "node:fs/promises";
import path from "node:path";

export interface ImageRef {
  concept: string;
  index: number;
  url: string;
  localPath: string;
}

const UA =
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36";

function pexels(id: number): string {
  return `https://images.pexels.com/photos/${id}/pexels-photo-${id}.jpeg?auto=compress&cs=tinysrgb&w=640`;
}

export const CORPUS: Record<string, string[]> = {
  cat: [
    pexels(1170986),
    pexels(416160),
    pexels(208984),
    pexels(326875),
    pexels(1741205),
  ],
  dog: [
    pexels(356378),
    pexels(825949),
    pexels(1108099),
    pexels(1390361),
  ],
  rock: [
    pexels(1624438),
    pexels(1592387),
    pexels(207142),
    pexels(3861969),
  ],
  water: [
    pexels(416528),
    pexels(1295138),
    pexels(2422916),
    pexels(2071873),
  ],
  tree: [
    pexels(38136),
    pexels(1563356),
    pexels(235574),
    pexels(1108701),
  ],
  fire: [
    pexels(176342),
    pexels(113338),
    pexels(1749900),
    pexels(672636),
  ],
  sun: [
    pexels(414171),
    pexels(417173),
    pexels(2088170),
    pexels(1169084),
  ],
  bird: [
    pexels(416978),
    pexels(2662434),
    pexels(1618606),
    pexels(1661535),
  ],
  house: [
    pexels(106399),
    pexels(259600),
    pexels(2102587),
    pexels(259588),
  ],
  fish: [
    pexels(128756),
    pexels(1001682),
    pexels(326900),
    pexels(1145274),
  ],
};

const CACHE_DIR = path.resolve(".cache/images");

async function ensureDir(): Promise<void> {
  await fs.mkdir(CACHE_DIR, { recursive: true });
}

function localPathFor(concept: string, idx: number): string {
  return path.join(CACHE_DIR, `${concept}-${idx}.jpg`);
}

async function fileExists(p: string): Promise<boolean> {
  try {
    await fs.stat(p);
    return true;
  } catch {
    return false;
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

export async function fetchCorpus(
  subset?: Record<string, number>,
): Promise<ImageRef[]> {
  await ensureDir();
  const refs: ImageRef[] = [];
  for (const [concept, urls] of Object.entries(CORPUS)) {
    const limit = subset?.[concept] ?? urls.length;
    for (let i = 0; i < Math.min(limit, urls.length); i++) {
      const url = urls[i];
      const local = localPathFor(concept, i);
      if (!(await fileExists(local))) {
        let lastErr: unknown = null;
        for (let attempt = 0; attempt < 3; attempt++) {
          try {
            const res = await fetch(url, { headers: { "User-Agent": UA } });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const buf = Buffer.from(await res.arrayBuffer());
            if (buf.byteLength < 1000) {
              throw new Error(`suspiciously small (${buf.byteLength} bytes)`);
            }
            await fs.writeFile(local, buf);
            lastErr = null;
            break;
          } catch (e) {
            lastErr = e;
            await sleep(500 + attempt * 1000);
          }
        }
        if (lastErr) {
          throw new Error(
            `Image download failed after retries: ${concept}/${i} ${url}: ${
              lastErr instanceof Error ? lastErr.message : String(lastErr)
            }`,
          );
        }
        // Small delay between fresh downloads to be friendly to the CDN.
        await sleep(150);
      }
      refs.push({ concept, index: i, url, localPath: local });
    }
  }
  return refs;
}
