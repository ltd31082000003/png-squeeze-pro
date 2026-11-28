import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync } from 'node:zlib';
import { decodePng } from './png.mjs';
import { pngOfForm, screen } from './scale.mjs';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const STRATEGIES = [
  constants.Z_DEFAULT_STRATEGY,
  constants.Z_FILTERED,
  constants.Z_RLE
];

for (const id of readdirSync(INPUT_DIR).sort()) {
  const inputBytes = readFileSync(join(INPUT_DIR, id, 'image.png'));
  const decoded = decodePng(new Uint8Array(inputBytes));
  if (!decoded.ok) {
    throw new Error(`${id}: ${decoded.why}`);
  }

  // Find optimal color type reduction (palette, grayscale, rgb) and filter choice
  const bestScreen = screen(decoded.rgba, decoded.width, decoded.height, { brute: false });

  // Deflate candidate data at level 9 across multiple compression strategies
  let bestZlib = null;
  for (const st of STRATEGIES) {
    const z = deflateSync(bestScreen.data, { level: 9, memLevel: 9, strategy: st });
    if (bestZlib === null || z.length < bestZlib.length) {
      bestZlib = z;
    }
  }

  const finalPng = pngOfForm(decoded.width, decoded.height, bestScreen.form, bestZlib);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), finalPng);
}
