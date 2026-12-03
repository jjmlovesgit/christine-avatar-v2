// Paradee-8M (af_heart / bf_isabella / am_puck / bm_fable) 100% In-Browser CPU TTS Engine
// Zero server, zero SAPI, zero GPU contention — runs on WASM CPU threads while LiteRT owns WebGPU!
// Model: paradee_int8.onnx (8.46 MB, Apache-2.0, distilled from Kokoro-82M) -> 24 kHz Float32 PCM.

import * as ort from 'onnxruntime-web';
import { phonemize as espeakPhonemize } from 'phonemizer';

let session = null;
let config = null;
let vocab = null;
let voices = ['af_heart', 'bf_isabella', 'am_puck', 'bm_fable'];
let sampleRate = 24000;
let initPromise = null;

// Text cleanup before eSpeak-NG phonemization (matches Kokoro / Paradee conventions)
function normalizeText(raw) {
  return String(raw || '')
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201C\u201D]/g, '"')
    .replace(/\u2014|\u2013/g, ', ')
    .replace(/\.{3,}/g, '…')
    .replace(/[^\S\r\n]+/g, ' ')
    .replace(/\s*\n+\s*/g, '. ')
    .trim();
}

// Convert eSpeak-NG IPA output to Kokoro / Paradee Misaki 178-token phoneme alphabet
function espeakToMisaki(ipa, isBritish = false) {
  let s = ipa;
  // Strip tie-bars & non-vocab combining marks
  s = s.replace(/[\u0361\u035C\u200D\uFE0F]/g, '');
  // Affricates & multi-character clusters (order matters!)
  s = s.replace(/k͡?p/g, 'k');
  s = s.replace(/[ɡg]͡?b/g, 'ɡ');
  s = s.replace(/tʃ/g, 'ʧ');
  s = s.replace(/dʒ/g, 'ʤ');
  s = s.replace(/ts/g, 'ʦ');
  s = s.replace(/dz/g, 'ʣ');
  // Diphthongs & r-colored vowels -> Misaki single-char symbols
  s = s.replace(/aɪ/g, 'I');
  s = s.replace(/eɪ/g, 'A');
  s = s.replace(/ɔɪ/g, 'Y');
  s = s.replace(/aʊ/g, 'W');
  s = s.replace(/oʊ/g, isBritish ? 'Q' : 'O');
  s = s.replace(/əʊ/g, 'Q');
  // Long vowels, rhotics & syllabic consonants (match Misaki / Kokoro-82M US/GB vocab)
  s = s.replace(/iː/g, 'i');
  s = s.replace(/uː/g, 'u');
  s = s.replace(/eː/g, 'A');
  s = s.replace(/oː/g, isBritish ? 'ɔː' : 'O');
  s = s.replace(/l\u0329/g, 'ᵊl');
  s = s.replace(/n\u0329/g, 'ᵊn');
  s = s.replace(/m\u0329/g, 'ᵊm');
  s = s.replace(/əl/g, 'ᵊl');
  s = s.replace(/ᵻ/g, 'ᵻ');
  // ASCII 'g' -> IPA 'ɡ' (vocab only has U+0261)
  s = s.replace(/g/g, 'ɡ');
  // US English Misaki conventions (Kokoro-82M / Paradee-8M training alphabet)
  if (!isBritish) {
    s = s.replace(/r/g, 'ɹ');
    // American alveolar flap (utterly, literally, water, better) -> Misaki 'T' (token 36), NOT 'ɾ' (125)
    s = s.replace(/ɾ/g, 'T');
    // Paradee-8M INT8 swallows single-token 'ɚ' on -ers/-ering (shimmers -> "shims"); expand to explicit 'əɹ'
    s = s.replace(/ɚɹ/g, 'əɹ');
    s = s.replace(/ɚ/g, 'əɹ');
    // US English Misaki does not use eSpeak length marks on ɑː / ɔː / ɜː
    s = s.replace(/ɜː/g, 'ɜɹ');
    s = s.replace(/ɑː/g, 'ɑ');
    s = s.replace(/ɔː/g, 'ɔ');
  }
  return s;
}

// Split keeping punctuation so Paradee receives exact prosody / pause cues
async function textToPhonemes(text, isBritish = false) {
  const norm = normalizeText(text);
  if (!norm) return '';
  const lang = isBritish ? 'en-gb' : 'en-us';
  // Split into alternating [text, punct, text, punct, ...]
  const parts = norm.split(/([,.;:!?…]+)/);
  const out = [];
  for (let i = 0; i < parts.length; i++) {
    const part = parts[i];
    if (!part) continue;
    if (/^[,.;:!?…]+$/.test(part)) {
      out.push(part);
    } else {
      const trimmed = part.trim();
      if (!trimmed) continue;
      const phArr = await espeakPhonemize(trimmed, lang);
      const joined = Array.isArray(phArr) ? phArr.join(' ') : String(phArr || '');
      const mapped = espeakToMisaki(joined, isBritish).trim();
      if (mapped) {
        if (out.length > 0 && !/^\s$/.test(out[out.length - 1])) out.push(' ');
        out.push(mapped);
      }
    }
  }
  return out.join('').replace(/\s+([,.;:!?…])/g, '$1').replace(/\s+/g, ' ').trim();
}

function phonemesToIds(phonemes) {
  const ids = [0];
  for (const ch of phonemes) {
    const id = vocab[ch];
    if (id !== undefined) {
      ids.push(id);
      if (ids.length >= 511) break; // Max 512 including trailing 0
    }
  }
  ids.push(0);
  return BigInt64Array.from(ids, (v) => BigInt(v));
}

// High-quality linear resampling from 24 kHz -> 16 kHz for Whisper Tiny
function resample24kTo16k(pcm24k) {
  const outLen = Math.max(1, Math.floor((pcm24k.length * 16000) / 24000));
  const out = new Float32Array(outLen);
  const ratio = 24000 / 16000; // 1.5 exact
  const last = pcm24k.length - 1;
  for (let i = 0; i < outLen; i++) {
    const srcPos = i * ratio;
    const i0 = Math.floor(srcPos);
    const i1 = i0 < last ? i0 + 1 : last;
    const frac = srcPos - i0;
    out[i] = pcm24k[i0] * (1 - frac) + pcm24k[i1] * frac;
  }
  return out;
}

// Gently trim excessive leading/trailing dead silence while keeping natural breath margin
function trimSilence(pcm, sr) {
  const thresh = 0.004;
  let start = 0;
  while (start < pcm.length && Math.abs(pcm[start]) < thresh) start++;
  let end = pcm.length - 1;
  while (end > start && Math.abs(pcm[end]) < thresh) end--;
  if (end <= start) return pcm;
  const padStart = Math.max(0, start - Math.floor(sr * 0.03));
  const padEnd = Math.min(pcm.length, end + Math.floor(sr * 0.08));
  return pcm.slice(padStart, padEnd);
}

export async function initParadeeTts(onStatus) {
  if (session && config) return { voices, sampleRate };
  if (initPromise) return initPromise;

  initPromise = (async () => {
    onStatus?.('Loading Paradee-8M CPU TTS (8.5 MB)…');
    ort.env.wasm.wasmPaths = new URL('./vendor/ort/', import.meta.url).href;
    // Run Paradee-8M in a dedicated background WASM Web Worker so it NEVER blocks main-thread audio/WebGPU lip-sync!
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = true;

    const [cfgResp, modelResp] = await Promise.all([
      fetch(new URL('./models/paradee/config.json', import.meta.url).href),
      fetch(new URL('./models/paradee/paradee_int8.onnx', import.meta.url).href),
    ]);
    if (!cfgResp.ok) throw new Error(`Failed to load Paradee config.json (${cfgResp.status})`);
    if (!modelResp.ok) throw new Error(`Failed to load paradee_int8.onnx (${modelResp.status})`);

    config = await cfgResp.json();
    vocab = config.vocab;
    voices = Array.isArray(config.voices) && config.voices.length ? config.voices : voices;
    sampleRate = config.sample_rate || 24000;

    const modelBytes = new Uint8Array(await modelResp.arrayBuffer());
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });

    // Warm up eSpeak-NG WASM + ONNX Runtime once so first real sentence is instant
    await textToPhonemes('Hi.', false);
    console.log(`[Paradee-8M] Ready in-browser (${(modelBytes.byteLength / 1e6).toFixed(2)} MB, ${voices.length} voices, ${sampleRate} Hz)`);
    return { voices, sampleRate };
  })();

  try {
    return await initPromise;
  } catch (e) {
    initPromise = null;
    throw e;
  }
}

export function getParadeeVoices() {
  return voices.slice();
}

export async function synthesizeParadee(text, voiceName = 'af_heart', speed = 1.0) {
  if (!session || !config) await initParadeeTts();
  const t0 = performance.now();

  const vIdx = Math.max(0, voices.indexOf(voiceName));
  const isBritish = voiceName.startsWith('bf_') || voiceName.startsWith('bm_');
  const phonemes = await textToPhonemes(text, isBritish);
  const idArr = phonemesToIds(phonemes);

  const feeds = {
    input_ids: new ort.Tensor('int64', idArr, [1, idArr.length]),
    speed: new ort.Tensor('float32', new Float32Array([speed]), [1]),
    voice: new ort.Tensor('int64', BigInt64Array.from([BigInt(vIdx)]), [1]),
  };

  const results = await session.run(feeds);
  const rawWave = results.waveform.data; // Float32Array @ 24 kHz
  const pcm24k = trimSilence(new Float32Array(rawWave), sampleRate);
  const pcm16k = resample24kTo16k(pcm24k);
  const ms = performance.now() - t0;

  return {
    pcm24k,
    pcm16k,
    sampleRate,
    duration: pcm24k.length / sampleRate,
    ms,
    phonemes,
    voice: voices[vIdx],
  };
}

export function releaseParadeeTts() {
  try { session?.release?.(); } catch {}
  session = null;
  initPromise = null;
}
