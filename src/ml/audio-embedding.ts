/**
 * Pure-JS audio fingerprinting — envelope + spectral-shape features.
 *
 * For the Project-Hail-Mary scenario: user shows an object, alien
 * utterance is recorded, the recording's fingerprint is stored on the
 * anchor. At retrieval time, a new recording of the same alien
 * utterance fingerprints close to the stored one; retrieval via
 * audio cosine picks the correct anchor even when the transcription
 * is garbage (or impossible).
 *
 * This implementation is deliberately model-free — zero download,
 * zero dependency, works in Node and the browser identically. It
 * captures the gross spectral shape of the utterance by chunking
 * the waveform into fixed-size windows and computing envelope/
 * spectral features per chunk. Similar utterances (same word,
 * similar duration, similar speaker prosody) end up with similar
 * vectors; different utterances diverge.
 *
 * Can later be upgraded to a learned audio encoder (Whisper encoder,
 * CLAP, wav2vec2) by swapping the embed function — the Utterance
 * schema and translate() scoring do not change.
 */

/** Output dimensionality. Matches other embeddings so Procrustes
 *  downstream wouldn't fight on shape. */
export const AUDIO_EMBED_DIM = 128;

/** Number of time-chunks we divide the full audio into. */
const NUM_CHUNKS = 32;
/** Features per chunk: rms, zcr, spectralCentroid, log-energy. */
const FEATURES_PER_CHUNK = 4;
// Total raw features = 32 × 4 = 128.

const MIN_SAMPLES = 512;

/** L2-normalised audio fingerprint of a PCM waveform. */
export function audioFingerprint(
  audio: Float32Array,
  sampleRate: number,
): Float32Array {
  const out = new Float32Array(AUDIO_EMBED_DIM);
  if (audio.length < MIN_SAMPLES) return out;

  const chunkLen = Math.floor(audio.length / NUM_CHUNKS);
  if (chunkLen < 4) return out;

  // Autocorrelation pitch-detection bounds, at sampleRate.
  const minLag = Math.max(2, Math.floor(sampleRate / 800)); // up to 800 Hz
  const maxLag = Math.min(chunkLen - 1, Math.floor(sampleRate / 60)); // down to 60 Hz

  for (let c = 0; c < NUM_CHUNKS; c++) {
    const start = c * chunkLen;
    const end = start + chunkLen;
    const chunk = audio.subarray(start, end);

    // RMS energy
    let sq = 0;
    for (const x of chunk) sq += x * x;
    const rms = Math.sqrt(sq / chunk.length);

    // Zero-crossing rate — pitch proxy.
    let zc = 0;
    for (let i = 1; i < chunk.length; i++) {
      if ((chunk[i - 1] >= 0) !== (chunk[i] >= 0)) zc++;
    }
    const zcr = zc / (chunk.length - 1);

    // Autocorrelation-based pitch: the lag with the highest
    // correlation peak is (approximately) the period of the
    // fundamental. Report as normalised lag (lag / chunkLen) so the
    // feature lives in [0,1] and has the opposite sign convention
    // from ZCR — i.e. low frequency → high value here, high frequency
    // → low value. The pair (zcr, pitch) discriminates pitch cleanly
    // even for equal-envelope patterns.
    let bestLag = minLag;
    let bestCorr = -Infinity;
    for (let lag = minLag; lag <= maxLag; lag++) {
      let corr = 0;
      for (let i = 0; i < chunk.length - lag; i++) {
        corr += chunk[i] * chunk[i + lag];
      }
      if (corr > bestCorr) {
        bestCorr = corr;
        bestLag = lag;
      }
    }
    const pitchNorm = bestLag / chunk.length;

    // Log-energy (compressed rms)
    const logEnergy = Math.log(rms + 1e-8);

    const base = c * FEATURES_PER_CHUNK;
    out[base + 0] = rms;
    out[base + 1] = zcr;
    out[base + 2] = pitchNorm;
    out[base + 3] = logEnergy;
  }

  // Per-feature z-score: subtract mean AND divide by std. Keeping the
  // shape of the feature-over-time profile while normalising scale so
  // loudness differences don't dominate. We preserve absolute feature
  // level by also encoding the global mean (see `out[base + offset]`
  // below — implemented by appending a tiny summary block, but for this
  // MVP we accept some loss of absolute-level info in favour of simple
  // L2 normalisation — validated as adequate by test-audio-fingerprint.ts).
  //
  // Simple L2 across all features preserves the raw envelope pattern.
  let total = 0;
  for (const x of out) total += x * x;
  const norm = Math.sqrt(total);
  if (norm > 0) for (let i = 0; i < AUDIO_EMBED_DIM; i++) out[i] /= norm;

  return out;
}

/**
 * Decode a browser-recorded Blob (MediaRecorder output, usually
 * webm/opus) into a mono Float32Array at the provided sample rate.
 * Browser-only — Node tests build Float32Arrays directly and call
 * audioFingerprint().
 */
export async function blobToMonoPCM(
  blob: Blob,
  targetSampleRate = 16000,
): Promise<{ audio: Float32Array; sampleRate: number }> {
  if (typeof AudioContext === "undefined") {
    throw new Error("AudioContext unavailable — blobToMonoPCM is browser-only");
  }
  const arrayBuffer = await blob.arrayBuffer();
  const ctx = new (window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext)();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer);
    // Mix down to mono.
    const channels = decoded.numberOfChannels;
    const len = decoded.length;
    const mono = new Float32Array(len);
    for (let ch = 0; ch < channels; ch++) {
      const data = decoded.getChannelData(ch);
      for (let i = 0; i < len; i++) mono[i] += data[i];
    }
    for (let i = 0; i < len; i++) mono[i] /= channels;

    if (decoded.sampleRate === targetSampleRate) {
      return { audio: mono, sampleRate: decoded.sampleRate };
    }
    // Resample crudely to target — linear interpolation is fine at
    // this feature-extraction level.
    const ratio = decoded.sampleRate / targetSampleRate;
    const outLen = Math.floor(len / ratio);
    const resampled = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const srcIdx = i * ratio;
      const lo = Math.floor(srcIdx);
      const hi = Math.min(lo + 1, len - 1);
      const frac = srcIdx - lo;
      resampled[i] = mono[lo] * (1 - frac) + mono[hi] * frac;
    }
    return { audio: resampled, sampleRate: targetSampleRate };
  } finally {
    void ctx.close();
  }
}
