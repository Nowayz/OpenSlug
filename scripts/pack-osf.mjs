#!/usr/bin/env node
/**
 * Batch packer converting `.slug` v7.6 assets into lossless `.osf` v1 binaries
 * using maximum level-9 raw DEFLATE compression.
 *
 * Usage:
 *   node scripts/pack-osf.mjs                      # Pack demo assets from ../Fonts & ../Albums -> public/slug-assets/
 *   node scripts/pack-osf.mjs <in.slug> [out.osf]  # Pack a single .slug file
 */

import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const libPath = path.join(root, 'dist', 'index.js');
if (!fs.existsSync(libPath)) {
  console.error('dist/index.js not found — run `npm run build:lib` first.');
  process.exit(1);
}
const { encodeOsf, decodeOsf } = await import(pathToFileURL(libPath).href);

const deflateRaw = (d) => zlib.deflateRawSync(d, { level: 9 });
const inflateRaw = (d) => zlib.inflateRawSync(d);

async function packOne(srcPath, dstPath) {
  const raw = fs.readFileSync(srcPath);
  const slugBytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  const osfBytes = await encodeOsf(slugBytes, { deflateRaw });

  // Quick sanity decode check
  await decodeOsf(osfBytes, { inflateRaw });

  fs.mkdirSync(path.dirname(dstPath), { recursive: true });
  fs.writeFileSync(dstPath, osfBytes);
  return { srcLen: slugBytes.byteLength, dstLen: osfBytes.byteLength };
}

const args = process.argv.slice(2);
if (args.length >= 1) {
  const src = path.resolve(args[0]);
  const dst = args[1]
    ? path.resolve(args[1])
    : src.replace(/\.slug$/i, '') + '.osf';
  const { srcLen, dstLen } = await packOne(src, dst);
  console.log(
    `${path.basename(src)} -> ${path.basename(dst)}: ` +
    `${(srcLen / 1024).toFixed(1)} KiB -> ${(dstLen / 1024).toFixed(1)} KiB (${(srcLen / dstLen).toFixed(2)}x)`
  );
  process.exit(0);
}

// Default: pack the 26 used demo assets from ../Fonts & ../Albums into public/slug-assets/
// (skips story.slug which is byte-identical to arial.slug, and unused logo.slug)
const parentDir = path.resolve(root, '..');
const outBase = path.join(root, 'public', 'slug-assets');
const skip = new Set(['story.slug', 'logo.slug']);

let totSrc = 0;
let totDst = 0;
let count = 0;

for (const sub of ['Fonts', 'Albums']) {
  const srcDir = path.join(parentDir, sub);
  if (!fs.existsSync(srcDir)) {
    console.error(`Missing source directory: ${srcDir}`);
    process.exit(1);
  }
  const files = fs
    .readdirSync(srcDir)
    .filter((f) => f.endsWith('.slug') && !skip.has(f))
    .sort();

  for (const f of files) {
    const srcPath = path.join(srcDir, f);
    const dstPath = path.join(outBase, sub, f.replace(/\.slug$/i, '.osf'));
    const { srcLen, dstLen } = await packOne(srcPath, dstPath);
    totSrc += srcLen;
    totDst += dstLen;
    count++;
    console.log(
      `  ${(sub + '/' + f).padEnd(26)} ${(srcLen / 1048576).toFixed(2).padStart(6)} MiB -> ` +
      `${(dstLen / 1048576).toFixed(2).padStart(6)} MiB (${(srcLen / dstLen).toFixed(2)}x)`
    );
  }
}

console.log(
  `\nPacked ${count} assets -> public/slug-assets/: ` +
  `${(totSrc / 1048576).toFixed(2)} MiB -> ${(totDst / 1048576).toFixed(2)} MiB ` +
  `(${(totSrc / totDst).toFixed(2)}x compression)`
);
