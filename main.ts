import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync } from 'node:zlib';
import { decodePng } from './png.mjs';
import { formsOf, pngOfForm, screen } from './scale.mjs';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const wasmBytes = readFileSync(new URL('./squeeze.wasm', import.meta.url));
const wasmModule = new WebAssembly.Module(wasmBytes);
const wasmInstance = new WebAssembly.Instance(wasmModule);
const { memory, wasm_alloc, wasm_free, compress_zlib, filter_adaptive_entropy, filter_lz_context } = wasmInstance.exports as {
  memory: WebAssembly.Memory;
  wasm_alloc: (size: number) => number;
  wasm_free: (ptr: number, size: number) => void;
  compress_zlib: (inPtr: number, inLen: number, outPtr: number, iterations: number, maxChain: number) => number;
  filter_adaptive_entropy: (samplesPtr: number, width: number, height: number, bpp: number, outPtr: number) => void;
  filter_lz_context: (samplesPtr: number, width: number, height: number, bpp: number, outPtr: number) => void;
};

function runWasmFilter(
  fn: (samplesPtr: number, width: number, height: number, bpp: number, outPtr: number) => void,
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
): Uint8Array {
  const sLen = samples.length;
  const outLen = height * (width * bpp + 1);
  const sPtr = wasm_alloc(sLen);
  const outPtr = wasm_alloc(outLen);
  new Uint8Array(memory.buffer, sPtr, sLen).set(samples);
  fn(sPtr, width, height, bpp, outPtr);
  const res = new Uint8Array(memory.buffer, outPtr, outLen).slice();
  wasm_free(sPtr, sLen);
  wasm_free(outPtr, outLen);
  return res;
}

function compressWasmZlib(data: Uint8Array, iterations: number, maxChain: number): Uint8Array {
  const inLen = data.length;
  const outCap = inLen + 4096 + (inLen >> 6);
  const inPtr = wasm_alloc(inLen);
  const outPtr = wasm_alloc(outCap);
  new Uint8Array(memory.buffer, inPtr, inLen).set(data);
  const outLen = compress_zlib(inPtr, inLen, outPtr, iterations, maxChain);
  const res = new Uint8Array(memory.buffer, outPtr, outLen).slice();
  wasm_free(inPtr, inLen);
  wasm_free(outPtr, outCap);
  return res;
}

function formOverhead(form: { plte: Uint8Array | null; trns: Uint8Array | null }): number {
  return (form.plte ? form.plte.length + 12 : 0) + (form.trns ? form.trns.length + 12 : 0);
}

function buildSpatialPaletteForm(
  form: { colourType: number; bpp: number; samples: Uint8Array; plte: Uint8Array | null; trns: Uint8Array | null; filters: readonly (number | string)[] },
  width: number,
  height: number,
) {
  if (form.colourType !== 3 || !form.plte) return null;
  const k = form.plte.length / 3;
  const transCount = form.trns ? form.trns.length : 0;
  if (k - transCount < 3) return null;

  const samples = form.samples;
  const counts = new Uint32Array(k);
  const adj = new Uint32Array(k * k);

  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const idx = rowOff + x;
      const c = samples[idx];
      counts[c]++;
      if (x + 1 < width) {
        const r = samples[idx + 1];
        if (r !== c) { adj[c * k + r]++; adj[r * k + c]++; }
      }
      if (y + 1 < height) {
        const d = samples[idx + width];
        if (d !== c) { adj[c * k + d]++; adj[d * k + c]++; }
      }
    }
  }

  const order = new Uint8Array(k);
  const used = new Uint8Array(k);
  for (let i = 0; i < transCount; i++) {
    order[i] = i;
    used[i] = 1;
  }

  let cur = transCount;
  let maxC = -1;
  for (let i = transCount; i < k; i++) {
    if (counts[i] > maxC) {
      maxC = counts[i];
      cur = i;
    }
  }
  order[transCount] = cur;
  used[cur] = 1;

  for (let step = transCount + 1; step < k; step++) {
    let bestNext = -1;
    let bestScore = -1;
    const base = cur * k;
    for (let j = transCount; j < k; j++) {
      if (used[j]) continue;
      const w = adj[base + j];
      if (w > bestScore) {
        bestScore = w;
        bestNext = j;
      }
    }
    if (bestNext === -1) {
      for (let j = transCount; j < k; j++) {
        if (!used[j]) { bestNext = j; break; }
      }
    }
    order[step] = bestNext;
    used[bestNext] = 1;
    cur = bestNext;
  }

  const inv = new Uint8Array(k);
  const newPlte = new Uint8Array(form.plte.length);
  for (let newIdx = 0; newIdx < k; newIdx++) {
    const oldIdx = order[newIdx];
    inv[oldIdx] = newIdx;
    newPlte[newIdx * 3] = form.plte[oldIdx * 3];
    newPlte[newIdx * 3 + 1] = form.plte[oldIdx * 3 + 1];
    newPlte[newIdx * 3 + 2] = form.plte[oldIdx * 3 + 2];
  }

  const newSamples = new Uint8Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    newSamples[i] = inv[samples[i]];
  }

  return {
    colourType: 3,
    bpp: 1,
    samples: newSamples,
    plte: newPlte,
    trns: form.trns,
    filters: form.filters,
  };
}

const STRATEGIES = [
  constants.Z_DEFAULT_STRATEGY,
  constants.Z_FILTERED,
  constants.Z_RLE,
];

for (const id of readdirSync(INPUT_DIR).sort()) {
  const inputBytes = readFileSync(join(INPUT_DIR, id, 'image.png'));
  const decoded = decodePng(new Uint8Array(inputBytes));
  if (!decoded.ok) {
    throw new Error(`${id}: ${decoded.why}`);
  }

  const { width, height, rgba } = decoded;
  const bestScreen = screen(rgba, width, height, { brute: false });

  let bestForm = bestScreen.form;
  let bestData = bestScreen.data;
  let bestZlib = deflateSync(bestData, { level: 9, memLevel: 9 });
  let bestTotal = bestZlib.length + formOverhead(bestForm);

  for (const st of STRATEGIES) {
    if (st === constants.Z_DEFAULT_STRATEGY) continue;
    const z = deflateSync(bestData, { level: 9, memLevel: 9, strategy: st });
    if (z.length + formOverhead(bestForm) < bestTotal) {
      bestZlib = z;
      bestTotal = z.length + formOverhead(bestForm);
    }
  }

  const forms = formsOf(rgba);
  const candidateForms = [...forms];
  for (const form of forms) {
    if (form.colourType === 3 && form.filters.includes('brute')) {
      const sp = buildSpatialPaletteForm(form, width, height);
      if (sp) candidateForms.push(sp);
      break;
    }
  }

  for (const form of candidateForms) {
    if (!form.filters.includes('brute')) continue;
    const overhead = formOverhead(form);

    const raw = runWasmFilter(filter_lz_context, form.samples, width, height, form.bpp);
    const z = deflateSync(raw, { level: 9, memLevel: 9 });
    if (z.length + overhead < bestTotal) {
      bestForm = form;
      bestData = raw;
      bestZlib = z;
      bestTotal = z.length + overhead;
    }
  }

  // Test alternative zlib strategies on the winning filtered buffer
  for (const st of STRATEGIES) {
    if (st === constants.Z_DEFAULT_STRATEGY) continue;
    const z = deflateSync(bestData, { level: 9, memLevel: 9, strategy: st });
    if (z.length + formOverhead(bestForm) < bestTotal) {
      bestZlib = z;
      bestTotal = z.length + formOverhead(bestForm);
    }
  }

  // Tune DP iterations and chain depth by payload size to stay safely within 60s wall budget
  const iters = bestData.length > 1000000 ? 2 : 4;
  const chain = bestData.length > 1000000 ? 36 : 64;
  const optZlib = compressWasmZlib(bestData, iters, chain);
  if (optZlib.length < bestZlib.length) {
    bestZlib = optZlib;
  }

  const finalPng = pngOfForm(width, height, bestForm, bestZlib);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), finalPng);
}
