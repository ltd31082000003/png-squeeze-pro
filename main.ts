import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync } from 'node:zlib';
import { decodePng } from './png.mjs';
import { pngOfForm, screen } from './scale.mjs';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const wasmBytes = readFileSync(new URL('./squeeze.wasm', import.meta.url));
const wasmModule = new WebAssembly.Module(wasmBytes);
const wasmInstance = new WebAssembly.Instance(wasmModule);
const { memory, wasm_alloc, wasm_free, compress_zlib } = wasmInstance.exports as {
  memory: WebAssembly.Memory;
  wasm_alloc: (size: number) => number;
  wasm_free: (ptr: number, size: number) => void;
  compress_zlib: (inPtr: number, inLen: number, outPtr: number, iterations: number, maxChain: number) => number;
};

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

  const bestScreen = screen(decoded.rgba, decoded.width, decoded.height, { brute: false });

  // Tune DP iterations and chain depth by payload size to stay safely within 60s wall budget
  const iters = bestScreen.data.length > 1000000 ? 1 : 2;
  const chain = bestScreen.data.length > 1000000 ? 32 : 48;
  let bestZlib = compressWasmZlib(bestScreen.data, iters, chain);

  for (const st of STRATEGIES) {
    const z = deflateSync(bestScreen.data, { level: 9, memLevel: 9, strategy: st });
    if (z.length < bestZlib.length) {
      bestZlib = z;
    }
  }

  const finalPng = pngOfForm(decoded.width, decoded.height, bestScreen.form, bestZlib);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), finalPng);
}
