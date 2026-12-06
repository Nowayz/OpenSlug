#!/usr/bin/env node
/**
 * `openslug-font` — Ahead-of-Time OpenType/TrueType (`.ttf` / `.otf` / `.ttc`) -> `.slug` v7.6 Compiler CLI.
 *
 * Compatible with Terathon `slugfont.exe` flags and binary `.slug` v7.6 output specification.
 */

import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { compileFontToSlug, type CompileSlugFontOptions } from '../formats/fontCompiler';
import { encodeOsf } from '../formats/osfCodec';

function printHelp(): void {
  console.log(`openslug-font — Open-Source Slug v7.6 Font Compiler (.ttf / .otf / .ttc -> .slug)

Usage:
  openslug-font <input.ttf|otf|ttc> [options]

Options:
  -o <file>                Output .slug file path (default: <input-basename>.slug)
  -max-band-count <1..32>  Max bands per axis (default: 32)
  -poly-vertex-count <0..6> Max bounding polygon vertices; 0 disables (default: 4)
  -poly-edge-factor <f>    Polygon diagonal penalty factor >= 0 (default: 1.0)
  -outline <emSize>        Precompile parallel expanded outline glyph table
  -miter <limit>           Outline miter limit >= 1.0 (default: 4.0)
  -bevel                   Use beveled outline corners (default)
  -round                   Use rounded quadratic-arc outline corners
  -contours                Embed RLE raw contour table for runtime curve access
  -float                   Use FLT4 (float32) curve texture instead of HLF4 (float16)
  -face <index>            Font face index inside a .ttc collection (default: 0)
  -no-kern                 Skip kerning table extraction
  -no-mark                 Skip mark anchor table extraction
  -no-seq                  Skip OpenType sequence/ligature extraction
  -no-alt                  Skip OpenType alternate extraction
  -no-layer                Skip COLR/CPAL color layer extraction
  -no-compress             Disable .slug LZ77 ('COMP') texture compression
  -osf                     Emit compact lossless .osf (OpenSlug Format) output (also auto-enabled if -o ends with .osf)
  -verbose                 Print detailed compilation statistics
  -h, --help               Show this help message
`);
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  if (args.length === 0) {
    console.error('Error: No input font file specified. Run with --help for usage.');
    process.exit(1);
  }

  let inputPath = '';
  let outputPath = '';
  let emitOsf = false;
  let verbose = false;
  const opts: CompileSlugFontOptions = {};

  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '-h' || a === '--help') {
      printHelp();
      process.exit(0);
    } else if (a === '-o' && i + 1 < args.length) {
      outputPath = args[++i];
    } else if (a === '-max-band-count' && i + 1 < args.length) {
      opts.maxBands = parseInt(args[++i], 10);
    } else if (a === '-poly-vertex-count' && i + 1 < args.length) {
      opts.polyVertexCount = parseInt(args[++i], 10);
    } else if (a === '-poly-edge-factor' && i + 1 < args.length) {
      opts.polyEdgeFactor = parseFloat(args[++i]);
    } else if (a === '-outline' && i + 1 < args.length) {
      opts.outlineSize = parseFloat(args[++i]);
    } else if (a === '-miter' && i + 1 < args.length) {
      opts.outlineMiterLimit = parseFloat(args[++i]);
    } else if (a === '-bevel') {
      opts.outlineJoin = 'bevel';
    } else if (a === '-round') {
      opts.outlineJoin = 'round';
    } else if (a === '-contours') {
      opts.embedContours = true;
    } else if (a === '-float') {
      opts.curveFormat = 'rgba32float';
    } else if (a === '-face' && i + 1 < args.length) {
      opts.faceIndex = parseInt(args[++i], 10);
    } else if (a === '-no-kern') {
      opts.enableKern = false;
    } else if (a === '-no-mark') {
      opts.enableMark = false;
    } else if (a === '-no-seq') {
      opts.enableSeq = false;
    } else if (a === '-no-alt') {
      opts.enableAlt = false;
    } else if (a === '-no-layer') {
      opts.enableLayer = false;
    } else if (a === '-no-compress') {
      opts.compress = false;
    } else if (a === '-osf') {
      emitOsf = true;
    } else if (a === '-verbose' || a === '-v') {
      verbose = true;
    } else if (!a.startsWith('-')) {
      inputPath = a;
    } else {
      console.error(`Error: Unknown option "${a}"`);
      process.exit(1);
    }
  }

  if (!inputPath) {
    console.error('Error: No input font file specified.');
    process.exit(1);
  }
  if (!outputPath) {
    const parsed = path.parse(inputPath);
    outputPath = path.join(parsed.dir, `${parsed.name}.${emitOsf ? 'osf' : 'slug'}`);
  } else if (outputPath.toLowerCase().endsWith('.osf')) {
    emitOsf = true;
  }

  const t0 = performance.now();
  const raw = new Uint8Array(fs.readFileSync(inputPath));
  if (emitOsf) opts.compress = false;
  const res = compileFontToSlug(raw, opts);
  const finalBytes = emitOsf
    ? await encodeOsf(res.bytes, { deflateRaw: (d) => zlib.deflateRawSync(d, { level: 9 }) })
    : res.bytes;
  fs.mkdirSync(path.dirname(path.resolve(outputPath)), { recursive: true });
  fs.writeFileSync(outputPath, finalBytes);
  const ms = (performance.now() - t0).toFixed(1);

  if (verbose) {
    const s = res.stats;
    console.log(
      `Compiled ${path.basename(inputPath)} -> ${outputPath} (${(finalBytes.byteLength / 1024).toFixed(1)} KiB in ${ms} ms)\n` +
      `  Font: ${s.familyName} (${s.styleName}) [${s.outlineFormat}]\n` +
      `  Glyphs: ${s.glyphCount} total (${s.nonEmptyGlyphs} outlined, ${s.mappedCodePoints} code points)\n` +
      `  OpenType: kern=${s.kernPairs}, vkern=${s.vkernPairs}, anchors=${s.baseAnchorGlyphs}/${s.markAnchorGlyphs}, ` +
      `seq=${s.sequenceGlyphs}, alt=${s.alternateGlyphs}, decomp=${s.decompGlyphs}, colr=${s.colorLayerGlyphs}, carets=${s.caretGlyphs}\n` +
      `  Textures: curve=${s.curveTexSize[0]}x${s.curveTexSize[1]}, band=${s.bandTexSize[0]}x${s.bandTexSize[1]}`
    );
  } else {
    console.log(
      `openslug-font: ${res.stats.familyName} (${res.stats.glyphCount} glyphs) -> ${outputPath} (${finalBytes.byteLength} bytes, ${ms} ms)`
    );
  }
}

void main();
