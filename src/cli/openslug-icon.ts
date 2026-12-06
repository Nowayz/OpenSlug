#!/usr/bin/env node
/**
 * `openslug-icon` — Ahead-of-Time SVG -> `.slug` v7.6 Icon & Vector Album Compiler CLI.
 *
 * Compatible with Terathon `slugicon.exe` flags (`-pict`, `-float`, `-no-compress`,
 * `-max-band-count`, `-poly-vertex-count`, `-poly-edge-factor`) and `.slug` v7.6 output format.
 */

import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { compileSvgToSlug, type CompileSlugIconOptions } from '../formats/iconCompiler';
import { encodeOsf } from '../formats/osfCodec';

function printHelp(): void {
  console.log(`openslug-icon — Open-Source Slug v7.6 SVG Icon & Vector Album Compiler (.svg -> .slug)

Usage:
  openslug-icon <input1.svg> [input2.svg ...] [options]

Options:
  -o <file>                Output .slug file path (default: <first-input-basename>.slug)
  -pict                    Picture/Album mode: fills, direct strokes, gradients, multiple pictures
                           (default without -pict: Icon/Shape mode with SLUG_MULTICOLOR layers)
  -float                   Use FLT4 (float32) curve texture in -pict mode instead of HLF4 (float16)
  -max-band-count <1..32>  Max bands per axis (default: 32)
  -poly-vertex-count <0..6> Max bounding polygon vertices; 0 disables (default: 4)
  -poly-edge-factor <f>    Polygon diagonal penalty factor >= 0 (default: 1.0)
  -no-flip-y               Keep raw SVG Y-down coordinates instead of flipping to Slug Y-up
  -no-compress             Disable .slug LZ77 ('COMP') texture compression
  -osf                     Emit compact lossless .osf (OpenSlug Format) output (also auto-enabled if -o ends with .osf)
  -verbose                 Print detailed compilation statistics
  -h, --help               Show this help message
`);
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  if (args.length === 0) {
    console.error('Error: No input SVG file specified. Run with --help for usage.');
    process.exit(1);
  }

  const inputPaths: string[] = [];
  let outputPath = '';
  let emitOsf = false;
  let verbose = false;
  const opts: CompileSlugIconOptions = {};

  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '-h' || a === '--help') {
      printHelp();
      process.exit(0);
    } else if (a === '-o' && i + 1 < args.length) {
      outputPath = args[++i];
    } else if (a === '-pict') {
      opts.pictureMode = true;
    } else if (a === '-float') {
      opts.curveFormat = 'rgba32float';
    } else if (a === '-max-band-count' && i + 1 < args.length) {
      opts.maxBands = parseInt(args[++i], 10);
    } else if (a === '-poly-vertex-count' && i + 1 < args.length) {
      opts.polyVertexCount = parseInt(args[++i], 10);
    } else if (a === '-poly-edge-factor' && i + 1 < args.length) {
      opts.polyEdgeFactor = parseFloat(args[++i]);
    } else if (a === '-no-flip-y') {
      opts.flipY = false;
    } else if (a === '-no-compress') {
      opts.compress = false;
    } else if (a === '-osf') {
      emitOsf = true;
    } else if (a === '-verbose' || a === '-v') {
      verbose = true;
    } else if (!a.startsWith('-')) {
      inputPaths.push(a);
    } else {
      console.error(`Error: Unknown option "${a}"`);
      process.exit(1);
    }
  }

  if (inputPaths.length === 0) {
    console.error('Error: No input SVG file specified.');
    process.exit(1);
  }
  if (!outputPath) {
    const parsed = path.parse(inputPaths[0]);
    outputPath = path.join(parsed.dir, `${parsed.name}.${emitOsf ? 'osf' : 'slug'}`);
  } else if (outputPath.toLowerCase().endsWith('.osf')) {
    emitOsf = true;
  }

  const t0 = performance.now();
  const sources = inputPaths.map((p) => fs.readFileSync(p, 'utf8'));
  if (emitOsf) opts.compress = false;
  const res = compileSvgToSlug(sources, opts);
  const finalBytes = emitOsf
    ? await encodeOsf(res.bytes, { deflateRaw: (d) => zlib.deflateRawSync(d, { level: 9 }) })
    : res.bytes;
  fs.mkdirSync(path.dirname(path.resolve(outputPath)), { recursive: true });
  fs.writeFileSync(outputPath, finalBytes);
  const ms = (performance.now() - t0).toFixed(1);

  if (verbose) {
    const s = res.stats;
    console.log(
      `Compiled ${inputPaths.length} SVG(s) -> ${outputPath} (${(finalBytes.byteLength / 1024).toFixed(1)} KiB in ${ms} ms)\n` +
      `  Mode: ${s.mode} [${s.curveFormat}]\n` +
      `  Shapes: ${s.shapeCount}, Pictures: ${s.pictureCount}, Stroke Mesh: ${s.meshVertexCount} verts / ${s.meshTriangleCount} tris\n` +
      `  Shader Flags: 0x${s.requiredShaderFlags.toString(16)}\n` +
      `  Textures: curve=${s.curveTexSize[0]}x${s.curveTexSize[1]}, band=${s.bandTexSize[0]}x${s.bandTexSize[1]}`
    );
  } else {
    console.log(
      `openslug-icon: ${inputPaths.length} SVG(s) [${res.stats.mode}] -> ${outputPath} (${finalBytes.byteLength} bytes, ${ms} ms)`
    );
  }
}

void main();
