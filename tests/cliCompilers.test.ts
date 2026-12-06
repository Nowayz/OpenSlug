import { describe, expect, it } from 'vitest';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  buildAlbumMesh,
  compileFontToSlug,
  compileSvgToSlug,
  compressSlugBlock,
  decompressSlugBlock,
  layoutText,
  parseSlugAlbum,
  parseSlugFont,
  ShaderFlags,
} from '../src/index';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const DIST_CLI_FONT = path.join(REPO_ROOT, 'dist-cli', 'openslug-font.mjs');
const DIST_CLI_ICON = path.join(REPO_ROOT, 'dist-cli', 'openslug-icon.mjs');

const SAMPLE_ICON_SVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100" height="100">
  <rect x="8" y="8" width="84" height="84" rx="16" ry="12" fill="#2255cc"/>
  <circle cx="50" cy="46" r="24" fill="#ffaa11"/>
  <circle cx="50" cy="46" r="10" fill="#ffaa11"/>
  <polygon points="50,30 62,62 38,62" fill="#ee2233"/>
</svg>`;

const SAMPLE_PICT_SVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 160" width="200" height="160">
  <defs>
    <linearGradient id="linU" gradientUnits="userSpaceOnUse" x1="10" y1="10" x2="90" y2="70">
      <stop offset="0%" stop-color="#ff4422"/>
      <stop offset="100%" stop-color="#2266ff"/>
    </linearGradient>
    <radialGradient id="radObb" cx="0.5" cy="0.5" r="0.5">
      <stop offset="0%" stop-color="#ffee44"/>
      <stop offset="100%" stop-color="#11aa55"/>
    </radialGradient>
    <circle id="reusableDot" cx="0" cy="0" r="6"/>
  </defs>
  <rect x="10" y="10" width="80" height="60" rx="12" ry="8" fill="url(#linU)" stroke="#222222" stroke-width="4" stroke-linejoin="round"/>
  <circle cx="150" cy="45" r="32" fill="url(#radObb)" stroke="#113355" stroke-width="5"/>
  <polygon points="50,90 62,135 20,108 80,108 38,135" fill="#9922cc" fill-rule="evenodd"/>
  <path d="M 105 140 C 115 90, 145 90, 155 120 S 185 150, 190 100" fill="none" stroke="#dd3311" stroke-width="6" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="14 6"/>
  <g transform="translate(175, 140)" opacity="0.8">
    <use href="#reusableDot" x="0" y="0" fill="#00bbff"/>
  </g>
</svg>`;

describe('OpenSlug .slug v7.6 LZ77 Compressor (COMP)', () => {
  it('round-trips empty, RLE, repetitive, long-literal, long-match, and pseudo-random buffers bit-exactly', () => {
    const cases: Uint8Array[] = [
      new Uint8Array(0),
      new Uint8Array([42]),
      new Uint8Array(512).fill(0), // pure zero RLE (code 4 / 5)
      (() => {
        // Long uncompressible literal > 300 bytes (exercises code 1 extended literal length)
        const buf = new Uint8Array(600);
        let s = 0x12345678;
        for (let i = 0; i < buf.length; i++) {
          s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
          buf[i] = (s >>> 24) & 0xff;
        }
        return buf;
      })(),
      (() => {
        // Mixed literals + short/medium/far matches (exercises codes 0, 2, 3, 4, 5)
        const buf = new Uint8Array(4096);
        for (let i = 0; i < 4096; i++) {
          if (i < 64) buf[i] = (i * 7 + 13) & 0xff;
          else if (i < 512) buf[i] = buf[i - 64]; // dist=64
          else if (i < 1600) buf[i] = (i * 31) & 0xff;
          else if (i < 2400) buf[i] = buf[i - 1024]; // dist=1024 (> 256!)
          else buf[i] = buf[i - 16];
        }
        return buf;
      })(),
    ];

    for (const raw of cases) {
      const comp = compressSlugBlock(raw);
      const dec = decompressSlugBlock(comp, 0, comp.length, raw.length);
      expect(dec.length).toBe(raw.length);
      expect(Buffer.compare(Buffer.from(dec), Buffer.from(raw))).toBe(0);
    }

    // Verify real compression ratio on repetitive texture-like payload
    const rep = new Uint8Array(8192);
    for (let i = 0; i < rep.length; i++) rep[i] = (i & 15) < 4 ? 0 : (i & 7);
    const compRep = compressSlugBlock(rep);
    expect(compRep.length).toBeLessThan(rep.length * 0.25);
  });
});

describe('openslug-icon SVG -> .slug v7.6 Compiler', () => {
  it('compiles Icon mode (SLUG_MULTICOLOR) with consecutive color merging & zero alpha-byte header parity', () => {
    const res = compileSvgToSlug(SAMPLE_ICON_SVG, { pictureMode: false });
    expect(res.stats.mode).toBe('icon');
    expect(res.stats.shapeCount).toBe(1);
    expect(res.stats.pictureCount).toBe(0);
    expect(res.album.shapes.length).toBe(1);
    expect(res.album.pictures.length).toBe(0);
    expect(res.album.shapes[0].isMulticolor).toBe(true);
    expect(res.album.requiredShaderFlags & ShaderFlags.Multicolor).not.toBe(0);

    // Check consecutive same-color circles merged: 4 SVG shapes -> 3 multicolor layers!
    const sh = res.album.shapes[0];
    const mcIdx = (sh.colorBandLocY ?? 0) * res.album.textures.bandWidth + (sh.colorBandLocX ?? 0);
    const layerCount = res.album.textures.bandData[mcIdx * 2];
    expect(layerCount).toBe(3);

    // Check SLUG_MULTICOLOR top byte is 0 (matching slugicon.exe)
    for (let i = 0; i < layerCount; i++) {
      const colorTexIdx = mcIdx + 1 + i * 2 + 1;
      const baWord = res.album.textures.bandData[colorTexIdx * 2 + 1];
      expect(baWord >>> 8).toBe(0);
    }

    // Round-trip through parseSlugAlbum & buildAlbumMesh
    const parsed = parseSlugAlbum(res.bytes);
    expect(parsed.shapes.length).toBe(1);
    expect(parsed.shapes[0].isMulticolor).toBe(true);
    const mesh = buildAlbumMesh(parsed, { scaleX: 128, scaleY: 128 });
    expect(mesh.vertexCount).toBeGreaterThanOrEqual(3);
    expect(mesh.indexCount).toBeGreaterThanOrEqual(3);
    expect(mesh.shaderFlags & ShaderFlags.Multicolor).not.toBe(0);
  });

  it('compiles Picture mode (-pict) in both HLF4 & FLT4 with gradients, even-odd, <use>, and dashed direct-stroke meshes', () => {
    for (const curveFormat of ['rgba16float', 'rgba32float'] as const) {
      const res = compileSvgToSlug(SAMPLE_PICT_SVG, { pictureMode: true, curveFormat });
      expect(res.stats.mode).toBe('picture');
      expect(res.stats.curveFormat).toBe(curveFormat);
      expect(res.stats.pictureCount).toBe(1);
      expect(res.stats.shapeCount).toBe(4); // rect, circle, star, <use> dot
      expect(res.stats.meshVertexCount).toBeGreaterThan(200);
      expect(res.stats.meshTriangleCount).toBeGreaterThan(150);

      const parsed = parseSlugAlbum(res.bytes);
      expect(parsed.textures.curveFormat).toBe(curveFormat);
      expect(parsed.pictures.length).toBe(1);
      expect(parsed.pictures[0].elements.length).toBe(7); // 4 fills + 3 direct strokes
      expect(parsed.pictures[0].meshes.length).toBe(3);
      expect(parsed.requiredShaderFlags & ShaderFlags.Gradient).not.toBe(0);
      expect(parsed.requiredShaderFlags & ShaderFlags.EvenOdd).not.toBe(0);
      expect(parsed.requiredShaderFlags & ShaderFlags.Linear).not.toBe(0);

      const mesh = buildAlbumMesh(parsed, { pictureIndex: 0 });
      expect(mesh.vertexCount).toBeGreaterThan(250);
      expect(mesh.indexCount).toBeGreaterThan(450);
      expect(mesh.shaderFlags & ShaderFlags.Stroke).not.toBe(0);
      expect(mesh.shaderFlags & ShaderFlags.Gradient).not.toBe(0);
      expect(mesh.shaderFlags & ShaderFlags.EvenOdd).not.toBe(0);
    }
  });

  it('compiles multi-SVG albums with multiple pictures and uncompressed mode', () => {
    const res = compileSvgToSlug([SAMPLE_ICON_SVG, SAMPLE_PICT_SVG], {
      pictureMode: true,
      compress: false,
      polyVertexCount: 5,
    });
    const parsed = parseSlugAlbum(res.bytes);
    expect(parsed.pictures.length).toBe(2);
    expect(buildAlbumMesh(parsed, { pictureIndex: 0 }).vertexCount).toBeGreaterThan(0);
    expect(buildAlbumMesh(parsed, { pictureIndex: 1 }).vertexCount).toBeGreaterThan(0);
  });

  it('compiles assets/openslug-mascot.svg ("Sluggy") with gradients, even-odd sparkles, and direct strokes', () => {
    const mascotPath = path.join(REPO_ROOT, 'assets', 'openslug-mascot.svg');
    const svgXml = fs.readFileSync(mascotPath, 'utf8');
    const res = compileSvgToSlug(svgXml, {
      pictureMode: true,
      curveFormat: 'rgba32float',
      polyVertexCount: 6,
    });
    expect(res.stats.shapeCount).toBeGreaterThanOrEqual(40);
    expect(res.stats.meshTriangleCount).toBeGreaterThan(500);

    const parsed = parseSlugAlbum(res.bytes);
    expect(parsed.pictures.length).toBe(1);
    expect(parsed.requiredShaderFlags & ShaderFlags.Gradient).not.toBe(0);
    expect(parsed.requiredShaderFlags & ShaderFlags.EvenOdd).not.toBe(0);
    expect(parsed.requiredShaderFlags & ShaderFlags.Linear).not.toBe(0);

    const mesh = buildAlbumMesh(parsed, { pictureIndex: 0 });
    expect(mesh.vertexCount).toBeGreaterThan(1000);
    expect(mesh.indexCount).toBeGreaterThan(2000);
    expect(mesh.shaderFlags & ShaderFlags.Stroke).not.toBe(0);
  });
});

describe('openslug-font TTF/OTF -> .slug v7.6 Compiler (host fonts)', () => {
  const arialPath = 'C:\\Windows\\Fonts\\arial.ttf';
  const otfPath = 'C:\\Windows\\Fonts\\CommitMono-400-Regular.otf';
  const hasArial = fs.existsSync(arialPath);
  const hasOtf = fs.existsSync(otfPath);

  it.skipIf(!hasArial)('compiles TrueType arial.ttf with -outline, -contours, kerning, contextual ccmp, and ligature carets', () => {
    const raw = new Uint8Array(fs.readFileSync(arialPath));
    const res = compileFontToSlug(raw, {
      outlineSize: 0.04,
      outlineJoin: 'round',
      embedContours: true,
      polyVertexCount: 4,
    });
    expect(res.stats.outlineFormat).toBe('glyf');
    expect(res.stats.familyName).toBe('Arial');
    expect(res.stats.kernPairs).toBeGreaterThan(3000);
    expect(res.stats.baseAnchorGlyphs).toBeGreaterThan(1500);
    expect(res.stats.sequenceGlyphs).toBeGreaterThan(150);
    expect(res.stats.alternateGlyphs).toBeGreaterThan(600);
    expect(res.stats.caretGlyphs).toBeGreaterThan(20);

    const parsed = parseSlugFont(res.bytes);
    expect(parsed.outlineGlyphs?.length).toBe(parsed.glyphs.length);
    expect(parsed.metrics.outlineSize).toBeCloseTo(0.04, 4);
    expect(parsed.metrics.outlineJoin).toBe('round');
    expect(parsed.metrics.mathAxisHeight).toBeCloseTo(0.35327, 4);
    expect(parsed.metrics.underlinePosition).toBeCloseTo(-0.1792, 3);
    expect(parsed.metrics.strikethroughPosition).toBeCloseTo(0.2090, 3);

    // Check embedded -contours RLE extraction on 'A'
    const gidA = parsed.getGlyphIndex(0x41);
    expect(gidA).toBeGreaterThan(0);
    const curvesA = parsed.getContourCurves?.(gidA) ?? null;
    expect(curvesA).not.toBeNull();
    expect(curvesA!.length).toBeGreaterThan(6);

    // Check kerning ('A','V') & contextual ccmp ('i' + combining acute U+0301 -> dotless 'ı')
    const gidV = parsed.getGlyphIndex(0x56);
    const gidI = parsed.getGlyphIndex(0x69);
    const dotlessI = parsed.getGlyphIndex(0x0131);
    expect(parsed.getKerning(gidA, gidV)).toBeLessThan(0);
    const seqI = parsed.getSequenceRules(gidI);
    expect(seqI.some((r) => r.actionCode === 1 && r.outputGlyphs[0] === dotlessI)).toBe(true);
    const shaped = layoutText(parsed, 'AV i\u0301 OpenSlug');
    expect(shaped.glyphCount).toBeGreaterThan(10);
    expect(shaped.batches.length).toBe(1);
    expect(shaped.batches[0].mesh.vertexCount).toBeGreaterThan(30);
  });

  it.skipIf(!hasOtf)('compiles OpenType CFF (.otf) CommitMono cubic->quadratic curves and round-trips cleanly', () => {
    const raw = new Uint8Array(fs.readFileSync(otfPath));
    const res = compileFontToSlug(raw, { polyVertexCount: 4 });
    expect(res.stats.outlineFormat).toBe('CFF');
    expect(res.stats.familyName).toBe('CommitMono');
    expect(res.stats.nonEmptyGlyphs).toBeGreaterThan(1100);
    expect(res.stats.alternateGlyphs).toBeGreaterThanOrEqual(4); // built-in hmin/frac/dtls

    const parsed = parseSlugFont(res.bytes);
    expect(parsed.metrics.mathAxisHeight).toBeCloseTo(0.31, 3);
    const gidG = parsed.getGlyphIndex(0x67);
    expect(gidG).toBeGreaterThan(0);
    expect(parsed.glyphs[gidG].bandCountX).toBeGreaterThan(0);
    expect(parsed.glyphs[gidG].bandCountY).toBeGreaterThan(0);
    const shaped = layoutText(parsed, 'fn main() => 42;');
    expect(shaped.glyphCount).toBeGreaterThan(10);
    expect(shaped.batches.length).toBe(1);
    expect(shaped.batches[0].mesh.vertexCount).toBeGreaterThan(30);
  });
});

describe('Standalone CLI binaries (dist-cli/openslug-font.mjs & openslug-icon.mjs)', () => {
  const hasBuiltClis = fs.existsSync(DIST_CLI_FONT) && fs.existsSync(DIST_CLI_ICON);

  it.skipIf(!hasBuiltClis)('prints usage on --help and compiles SVGs end-to-end via openslug-icon CLI', () => {
    const fontHelp = execFileSync(process.execPath, [DIST_CLI_FONT, '--help'], { encoding: 'utf8' });
    expect(fontHelp).toContain('openslug-font');
    expect(fontHelp).toContain('-outline');

    const iconHelp = execFileSync(process.execPath, [DIST_CLI_ICON, '--help'], { encoding: 'utf8' });
    expect(iconHelp).toContain('openslug-icon');
    expect(iconHelp).toContain('-pict');

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'openslug-cli-test-'));
    try {
      const iconSvgPath = path.join(tmpDir, 'icon.svg');
      const pictSvgPath = path.join(tmpDir, 'pict.svg');
      const outIcon = path.join(tmpDir, 'icon.slug');
      const outPict = path.join(tmpDir, 'pict.slug');
      fs.writeFileSync(iconSvgPath, SAMPLE_ICON_SVG, 'utf8');
      fs.writeFileSync(pictSvgPath, SAMPLE_PICT_SVG, 'utf8');

      execFileSync(process.execPath, [DIST_CLI_ICON, iconSvgPath, '-o', outIcon], { encoding: 'utf8' });
      execFileSync(process.execPath, [DIST_CLI_ICON, pictSvgPath, '-pict', '-float', '-o', outPict], { encoding: 'utf8' });

      const iconAlbum = parseSlugAlbum(new Uint8Array(fs.readFileSync(outIcon)));
      expect(iconAlbum.shapes.length).toBe(1);
      expect(iconAlbum.shapes[0].isMulticolor).toBe(true);

      const pictAlbum = parseSlugAlbum(new Uint8Array(fs.readFileSync(outPict)));
      expect(pictAlbum.textures.curveFormat).toBe('rgba32float');
      expect(pictAlbum.pictures.length).toBe(1);
      expect(pictAlbum.pictures[0].meshes.length).toBe(3);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

describe('Unicorn SlugVulkan.exe CLI Cross-Compatibility Oracle (optional local gate)', () => {
  const oracleDir = process.env.OPENSLUG_ORACLE_DIR;
  const oraclePath = oracleDir ? path.join(oracleDir, 'unicorn_cli_parity_results.json') : '';
  const hasOracle = Boolean(oraclePath && fs.existsSync(oraclePath));

  it.skipIf(!hasOracle)('verifies 100% SlugVulkan.exe DecompressBlock, API, and >=99.5% pixel parity across all compiled assets', () => {
    const data = JSON.parse(fs.readFileSync(oraclePath, 'utf8'));

    // 1. All 7 OpenSlug CLI binaries decompressed natively by SlugVulkan.exe::DecompressBlock
    const decompEntries = Object.entries(data.decompress) as Array<[string, { ok: boolean }]>;
    expect(decompEntries.length).toBe(7);
    for (const [, entry] of decompEntries) {
      expect(entry.ok).toBe(true);
    }

    // 2. Fonts: TTF (Arial + outline), OTF (CommitMono CFF), Times, Emoji (COLR/CPAL)
    expect(data.fonts.arial.cmap_mismatches).toBe(0);
    expect(data.fonts.arial.geom_diffs.length).toBe(0);
    expect(data.fonts.arial.avg_pix_match).toBe(100);
    expect(data.fonts.otf.cmap_mismatches).toBe(0);
    expect(data.fonts.otf.geom_diffs.length).toBe(0);
    expect(data.fonts.otf.avg_pix_match).toBe(100);
    expect(data.fonts.times.cmap_mismatches).toBe(0);
    expect(data.fonts.times.geom_diffs.length).toBe(0);
    expect(data.fonts.times.avg_pix_match).toBe(100);
    expect(data.fonts.emoji.prop_diffs.length).toBe(0);
    expect(data.fonts.emoji.cmap_mismatches).toBe(0);
    expect(data.fonts.emoji.geom_diffs.length).toBe(0);
    expect(data.fonts.emoji.avg_pix_match).toBeGreaterThanOrEqual(99.9);

    // 3. Picture Albums (-pict HLF4 & FLT4): fills, gradients, even-odd, and direct-stroke meshes
    for (const key of ['pict_hlf', 'pict_flt']) {
      expect(data.albums[key].stroke_match_pct).toBeGreaterThanOrEqual(99.5);
      for (const sd of data.albums[key].shape_diffs) {
        expect(sd[3]).toBe(100);
      }
    }

    // 4. Icon Mode (SLUG_MULTICOLOR 3-layer RGBA)
    expect(data.icon_mc.match_pct).toBe(100);
    expect(data.icon_mc.mad).toBeLessThan(1e-5);
  });
});
