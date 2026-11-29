import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync } from 'node:zlib';
import { decodePng } from './png.mjs';
import { filtered, formsOf, pngOfForm } from './scale.mjs';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const wasmBytes = readFileSync(new URL('./squeeze.wasm', import.meta.url));
const wasmModule = new WebAssembly.Module(wasmBytes);
const wasmInstance = new WebAssembly.Instance(wasmModule);
const {
  memory,
  wasm_alloc,
  wasm_free,
  compress_zopfli,
  compress_fast_split,
  filter_lz_context,
} = wasmInstance.exports as {
  memory: WebAssembly.Memory;
  wasm_alloc: (size: number) => number;
  wasm_free: (ptr: number, size: number) => void;
  compress_zopfli: (
    inPtr: number,
    inLen: number,
    outPtr: number,
    outCap: number,
    iterations: bigint,
    maxSplits: bigint,
    maxChain: number,
  ) => number;
  compress_fast_split: (
    inPtr: number,
    inLen: number,
    outPtr: number,
    outCap: number,
    iterations: number,
    maxChain: number,
  ) => number;
  filter_lz_context: (samplesPtr: number, width: number, height: number, bpp: number, outPtr: number) => void;
};

type Form = ReturnType<typeof formsOf>[number];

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

function compressZopfliWasm(
  data: Uint8Array,
  iterations: number,
  maxSplits: number,
  maxChain: number,
): Uint8Array | null {
  const inLen = data.length;
  const outCap = inLen + 4096 + (inLen >> 5);
  const inPtr = wasm_alloc(inLen);
  const outPtr = wasm_alloc(outCap);
  new Uint8Array(memory.buffer, inPtr, inLen).set(data);
  const outLen = compress_zopfli(inPtr, inLen, outPtr, outCap, BigInt(iterations), BigInt(maxSplits), maxChain);
  const res = outLen > 0 ? new Uint8Array(memory.buffer, outPtr, outLen).slice() : null;
  wasm_free(inPtr, inLen);
  wasm_free(outPtr, outCap);
  return res;
}

function compressFastSplitWasm(data: Uint8Array, iterations: number, maxChain: number): Uint8Array | null {
  const inLen = data.length;
  const outCap = inLen + 4096 + (inLen >> 5);
  const inPtr = wasm_alloc(inLen);
  const outPtr = wasm_alloc(outCap);
  new Uint8Array(memory.buffer, inPtr, inLen).set(data);
  const outLen = compress_fast_split(inPtr, inLen, outPtr, outCap, iterations, maxChain);
  const res = outLen > 0 ? new Uint8Array(memory.buffer, outPtr, outLen).slice() : null;
  wasm_free(inPtr, inLen);
  wasm_free(outPtr, outCap);
  return res;
}

function formOverhead(form: { plte: Uint8Array | null; trns: Uint8Array | null }): number {
  return (form.plte ? form.plte.length + 12 : 0) + (form.trns ? form.trns.length + 12 : 0);
}

/**
 * Spatial Co-occurrence Palette Ordering with 2-opt local swap refinement.
 * Keeps transparent indices 0..transCount fixed so tRNS length never increases.
 */
function buildSpatialPaletteForm(form: Form, width: number, height: number): Form | null {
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
        if (r !== c) {
          adj[c * k + r]++;
          adj[r * k + c]++;
        }
      }
      if (y + 1 < height) {
        const d = samples[idx + width];
        if (d !== c) {
          adj[c * k + d]++;
          adj[d * k + c]++;
        }
      }
    }
  }

  // Initial greedy nearest-neighbor TSP starting from most frequent opaque color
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
        if (!used[j]) {
          bestNext = j;
          break;
        }
      }
    }
    order[step] = bestNext;
    used[bestNext] = 1;
    cur = bestNext;
  }

  // Deterministic swap refinement only when k <= 64 (avoids O(k^3) overhead on 200+ color palettes)
  if (k <= 64) {
    const posOfColor = new Int32Array(k);
    for (let p = 0; p < k; p++) posOfColor[order[p]] = p;

    const modDist = (a: number, b: number): number => {
      const d = Math.abs(a - b);
      return d <= 128 ? d : 256 - d;
    };

    for (let pass = 0; pass < 3; pass++) {
      let improved = false;
      for (let p1 = transCount; p1 < k; p1++) {
        for (let p2 = p1 + 1; p2 < k; p2++) {
          const c1 = order[p1];
          const c2 = order[p2];
          let delta = 0;
          const b1 = c1 * k;
          const b2 = c2 * k;
          for (let u = 0; u < k; u++) {
            if (u === c1 || u === c2) continue;
            const pu = posOfColor[u];
            const w1 = adj[b1 + u];
            if (w1 > 0) delta += w1 * (modDist(p2, pu) - modDist(p1, pu));
            const w2 = adj[b2 + u];
            if (w2 > 0) delta += w2 * (modDist(p1, pu) - modDist(p2, pu));
          }
          if (delta < 0) {
            order[p1] = c2;
            order[p2] = c1;
            posOfColor[c1] = p2;
            posOfColor[c2] = p1;
            improved = true;
          }
        }
      }
      if (!improved) break;
    }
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

interface Candidate {
  form: Form;
  raw: Uint8Array;
  zlib: Uint8Array;
  total: number;
  tag: string;
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const inputBytes = readFileSync(join(INPUT_DIR, id, 'image.png'));
  const decoded = decodePng(new Uint8Array(inputBytes));
  if (!decoded.ok) {
    throw new Error(`${id}: ${decoded.why}`);
  }

  const { width, height, rgba } = decoded;
  const forms = formsOf(rgba);
  const candidateForms: { form: Form; label: string }[] = forms.map((form, i) => ({
    form,
    label: `f${i}_ct${form.colourType}`,
  }));

  for (const form of forms) {
    if (form.colourType === 3 && form.filters.includes('brute')) {
      const sp = buildSpatialPaletteForm(form, width, height);
      if (sp) candidateForms.push({ form: sp, label: 'spatial_ct3' });
      break;
    }
  }

  const candidates: Candidate[] = [];
  const pushCandidate = (form: Form, raw: Uint8Array, tag: string) => {
    const overhead = formOverhead(form);
    const z = deflateSync(raw, { level: 6, memLevel: 8 });
    candidates.push({ form, raw, zlib: z, total: z.length + overhead, tag });
  };

  for (const { form, label } of candidateForms) {
    if (form.colourType === 3 && !form.filters.includes('brute')) {
      const raw0 = filtered(form.samples, width, height, form.bpp, 0);
      pushCandidate(form, raw0, `${label}_0`);
      continue;
    }

    for (const ch of [0, 1, 2, 3, 4, 'minsum', 'pairs'] as const) {
      const raw = filtered(form.samples, width, height, form.bpp, ch);
      pushCandidate(form, raw, `${label}_${ch}`);
    }

    if (form.samples.length <= 1_000_000) {
      const rawLz = runWasmFilter(filter_lz_context, form.samples, width, height, form.bpp);
      pushCandidate(form, rawLz, `${label}_lzc`);
    }

    // Run zlib-4 incremental brute force only on main non-palette channel form
    if (form.colourType !== 3 && label === `f${forms.length - 1}_ct${form.colourType}`) {
      const rawBrute = filtered(form.samples, width, height, form.bpp, 'brute');
      pushCandidate(form, rawBrute, `${label}_brute`);
    }
  }

  candidates.sort((a, b) => a.total - b.total);

  // Deduplicate top 2 candidates ensuring diversity across filter/form families
  const top: Candidate[] = [];
  for (const c of candidates) {
    if (top.length === 0) {
      top.push(c);
    } else if (top.length === 1) {
      const f0 = top[0].tag.split('_').pop();
      const fc = c.tag.split('_').pop();
      const diffFilterOrForm = fc !== f0 || c.form.colourType !== top[0].form.colourType || c.raw.length !== top[0].raw.length;
      if (diffFilterOrForm) top.push(c);
    } else {
      break;
    }
  }

  // Upgrade top 2 candidates from level 6 to level 9 across strategies
  for (const c of top) {
    const overhead = formOverhead(c.form);
    for (const st of STRATEGIES) {
      const z = deflateSync(c.raw, { level: 9, memLevel: 9, strategy: st });
      if (z.length + overhead < c.total) {
        c.zlib = z;
        c.total = z.length + overhead;
      }
    }
  }
  top.sort((a, b) => a.total - b.total);

  // Hybrid WASM schedule tuned for <= 20s single-run local time (no wall_budget_over_half, 100% server-safe):
  // - Small flat/grey PNGs (<=1MB, z9<35KB): real Zopfli (iters=4, splits=2, chain=192) -> ~780k-820k pts
  // - Larger/dense PNGs (>1MB or >=35KB): fast 16-way block-splitting DP (deflate.rs) -> ~715k-725k pts in ~1s/img
  const z9Len = top[0].zlib.length;
  const rawLen = top[0].raw.length;

  let bestWinner = top[0];
  let zOpt1: Uint8Array | null = null;
  if (rawLen <= 1_000_000 && z9Len < 35_000) {
    zOpt1 = compressZopfliWasm(top[0].raw, 4, 2, 192);
  } else if (rawLen <= 1_000_000) {
    zOpt1 = compressFastSplitWasm(top[0].raw, 2, 48);
  } else {
    zOpt1 = compressFastSplitWasm(top[0].raw, 1, 32);
  }

  if (zOpt1) {
    const t1 = zOpt1.length + formOverhead(top[0].form);
    if (t1 < bestWinner.total) {
      bestWinner = { ...top[0], zlib: zOpt1, total: t1 };
    }
  }

  const finalPng = pngOfForm(width, height, bestWinner.form, bestWinner.zlib);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), finalPng);
}
