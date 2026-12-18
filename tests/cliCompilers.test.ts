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
  encodeSlugAlbum,
  layoutText,
  makeEllipseContour,
  OpenSlugVectorBuilder,
  parseSlugAlbum,
  parseSlugFont,
  parseSvgDocument,
  parseSVGPath,
  resolveSvgGradientToNorm,
  ShaderFlags,
  SLUG_VERTEX_WORDS,
  strokeContours,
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

  it('compiles assets/openslug-mascot.svg ("Sluggy") with gradients and direct strokes', () => {
    const mascotPath = path.join(REPO_ROOT, 'assets', 'openslug-mascot.svg');
    const svgXml = fs.readFileSync(mascotPath, 'utf8');
    const res = compileSvgToSlug(svgXml, {
      pictureMode: true,
      curveFormat: 'rgba32float',
      polyVertexCount: 6,
    });
    expect(res.stats.shapeCount).toBeGreaterThanOrEqual(20);
    expect(res.stats.meshTriangleCount).toBeGreaterThan(500);

    const parsed = parseSlugAlbum(res.bytes);
    expect(parsed.pictures.length).toBe(1);
    expect(parsed.requiredShaderFlags & ShaderFlags.Gradient).not.toBe(0);
    expect(parsed.requiredShaderFlags & ShaderFlags.Linear).not.toBe(0);

    const mesh = buildAlbumMesh(parsed, { pictureIndex: 0 });
    expect(mesh.vertexCount).toBeGreaterThan(1000);
    expect(mesh.indexCount).toBeGreaterThan(2000);
    expect(mesh.shaderFlags & ShaderFlags.Stroke).not.toBe(0);
  });

  it('never emits fills for <line> or single-segment open paths and implicitly closes open <polyline> fills', () => {
    const lineSvg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
      <line x1="10" y1="20" x2="80" y2="55" stroke="#221d17" stroke-width="2" stroke-linecap="round"/>
      <line x1="20" y1="80" x2="70" y2="30" fill="#ff0000" stroke="#221d17" stroke-width="2"/>
      <path d="M 15 15 L 85 45" stroke="#221d17" stroke-width="2"/>
    </svg>`;
    const lineRes = compileSvgToSlug(lineSvg, { pictureMode: true });
    expect(lineRes.stats.shapeCount).toBe(0);
    expect(lineRes.album.pictures[0].meshes.length).toBe(3);
    expect(lineRes.album.pictures[0].elements.every((e) => e.shapeIndex < 0)).toBe(true);

    // Icon mode should also skip non-fillable <line> elements
    const iconLineRes = compileSvgToSlug(lineSvg, { pictureMode: false });
    expect(iconLineRes.stats.shapeCount).toBe(0);

    // Open <polyline> with fill implicitly closes for fill (3 edges) while remaining open for stroke
    const polySvg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
      <polyline points="10,10 90,10 90,90" fill="#336699" stroke="#111111" stroke-width="2"/>
    </svg>`;
    const polyRes = compileSvgToSlug(polySvg, { pictureMode: true });
    expect(polyRes.stats.shapeCount).toBe(1);
    expect(polyRes.album.pictures[0].meshes.length).toBe(1);
    expect(polyRes.album.pictures[0].elements.length).toBe(2);
    // Linear fast path packs 3 segment texels + 1 closing endpoint texel = 4 curve texels for the closed triangle fill
    const sh = polyRes.album.shapes[0];
    expect(sh.bandCountX).toBeGreaterThanOrEqual(1);
    expect(sh.bandCountY).toBeGreaterThanOrEqual(1);
    const hLoc = sh.bandLocY * polyRes.album.textures.bandWidth + sh.bandLocX;
    // Closed triangle has 2 non-horizontal edges (vertical + closing diagonal) crossing horizontal rays
    expect(polyRes.album.textures.bandData[hLoc * 2]).toBe(2);

    // OpenSlugVectorBuilder.fillSVGPath also implicitly closes open subpaths and skips single lines
    const vb = new OpenSlugVectorBuilder();
    vb.fillSVGPath('M 0 0 L 20 10');
    expect(vb.build().shapes.length).toBe(0);
    vb.fillSVGPath('M 0 0 L 20 0 L 20 20');
    expect(vb.build().shapes.length).toBe(1);
  });

  it('preserves exact stroke alpha without squaring (no double-alpha) and supports gradient strokes', () => {
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
      <defs>
        <linearGradient id="sg" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="20%" stop-color="#ff0000" stop-opacity="50%"/>
          <stop offset="80%" stop-color="#0000ff" stop-opacity="100%"/>
        </linearGradient>
      </defs>
      <line x1="10" y1="20" x2="90" y2="20" stroke="#ff0000" stroke-width="4" stroke-opacity="50%"/>
      <path d="M 10 60 L 90 60" fill="none" stroke="url(#sg)" stroke-width="6"/>
    </svg>`;
    const res = compileSvgToSlug(svg, { pictureMode: true });
    // Element 0: direct-stroke <line> (alpha must be 0.5, NOT 0.25!)
    // Element 1: gradient-stroked <path> (tessellated into filled gradient shape)
    expect(res.album.pictures[0].meshes.length).toBe(1);
    expect(res.stats.shapeCount).toBe(1);
    expect(res.album.requiredShaderFlags & ShaderFlags.Stroke).not.toBe(0);
    expect(res.album.requiredShaderFlags & ShaderFlags.Gradient).not.toBe(0);

    const mesh = buildAlbumMesh(res.album, { pictureIndex: 0 });
    const u32 = new Uint32Array(mesh.vertices);
    // First vertex belongs to the direct-stroke line; its packed RGBA alpha byte must be ~128 (0.5 * 255)
    const packedColor = u32[16];
    const alphaByte = packedColor >>> 24;
    expect(alphaByte).toBeGreaterThanOrEqual(127);
    expect(alphaByte).toBeLessThanOrEqual(128);
    // Applying buildAlbumMesh({ opacity: 0.5 }) should halve it to ~64 (0.25 * 255)
    const halfMesh = buildAlbumMesh(res.album, { pictureIndex: 0, opacity: 0.5 });
    const halfAlpha = new Uint32Array(halfMesh.vertices)[16] >>> 24;
    expect(halfAlpha).toBeGreaterThanOrEqual(63);
    expect(halfAlpha).toBeLessThanOrEqual(64);
    expect(SLUG_VERTEX_WORDS).toBe(17);
  });

  it('parses SVG-spec compact arc flags, exact arc endpoints, namespaced tags, currentColor, hsl(), symbols, and gradient href inheritance', () => {
    // 1. Compact SVGO-style arc flags with zero whitespace between flags and coordinates
    const arcParsed = parseSVGPath('M10 20A10 10 0 0120 30a5 5 0 10-5 5a5 5 0 01.5.5');
    expect(arcParsed.contours.length).toBe(1);
    const curves = arcParsed.contours[0].curves;
    expect(curves.length).toBeGreaterThanOrEqual(3);
    for (const q of curves) {
      expect(Number.isFinite(q.x1) && Number.isFinite(q.y1)).toBe(true);
      expect(Number.isFinite(q.x2) && Number.isFinite(q.y2)).toBe(true);
      expect(Number.isFinite(q.x3) && Number.isFinite(q.y3)).toBe(true);
    }
    // Exact endpoint continuity across chained arcs (required for curve texel endpoint sharing)
    expect(curves[0].x1).toBe(10);
    expect(curves[0].y1).toBe(20);
    for (let i = 1; i < curves.length; i++) {
      expect(curves[i].x1).toBe(curves[i - 1].x3);
      expect(curves[i].y1).toBe(curves[i - 1].y3);
    }
    expect(curves[curves.length - 1].x3).toBeCloseTo(15.5, 6);
    expect(curves[curves.length - 1].y3).toBeCloseTo(35.5, 6);

    // 2. Closed strokeContours() must not collapse a seam vertex onto the center of a circle
    const circ = makeEllipseContour(50, 50, 20);
    const strokedCirc = strokeContours([circ], [true], { width: 4 });
    expect(strokedCirc.length).toBe(2);
    for (const c of strokedCirc) {
      for (const q of c.curves) {
        const d1 = Math.hypot(q.x1 - 50, q.y1 - 50);
        const d3 = Math.hypot(q.x3 - 50, q.y3 - 50);
        expect(d1).toBeGreaterThan(17.5);
        expect(d3).toBeGreaterThan(17.5);
      }
    }

    // 3. Namespaced </svg:g>, <symbol> + <use>, <script> ignore, currentColor, hsl(), percentage opacity, compact translate(10-20), gradient href + offsets
    const specSvg = `<svg:svg xmlns:svg="http://www.w3.org/2000/svg" viewBox="0 0 100 100" color="hsl(120, 100%, 50%)">
      <svg:script>const x = 1 < 2;</svg:script>
      <svg:defs>
        <svg:linearGradient id="baseG" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="100" y2="0">
          <svg:stop offset="20%" stop-color="rgba(255 0 0 / 50%)"/>
          <svg:stop offset="80%" stop-color="#0000ff"/>
        </svg:linearGradient>
        <svg:linearGradient id="childG" href="#baseG"/>
        <svg:symbol id="badge">
          <svg:rect x="0" y="0" width="10" height="10" fill="currentColor"/>
        </svg:symbol>
      </svg:defs>
      <svg:g transform="translate(10-20)" opacity="50%">
        <svg:rect x="0" y="20" width="20" height="20" fill="currentColor"/>
      </svg:g>
      <svg:rect x="30" y="10" width="40" height="40" fill="url(#childG)" fill-opacity="80%"/>
      <svg:use href="#badge" x="70" y="70"/>
    </svg:svg>`;
    const doc = parseSvgDocument(specSvg);
    // 3 drawn geometries: translated rect, gradient rect (NOT affected by </svg:g>!), and <use> of <symbol> (symbol itself not drawn directly)
    expect(doc.geometries.length).toBe(3);

    // First rect: translate(10, -20), color=hsl(120,100%,50%)=green, opacity=50%
    expect(doc.geometries[0].worldTransform.tx).toBe(10);
    expect(doc.geometries[0].worldTransform.ty).toBe(-20);
    expect(doc.geometries[0].fill?.color.g).toBeCloseTo(1, 5);
    expect(doc.geometries[0].fill?.color.r).toBeCloseTo(0, 5);
    expect(doc.geometries[0].fill?.color.a).toBeCloseTo(0.5, 5);

    // Second rect: </svg:g> properly popped, so transform is identity and opacity is NOT 0.5*0.8!
    expect(doc.geometries[1].worldTransform.tx).toBe(0);
    expect(doc.geometries[1].fill?.color.a).toBeCloseTo(0.8, 5);
    const childGrad = doc.geometries[1].fill?.gradient;
    expect(childGrad?.objectBoundingBox).toBe(false); // inherited userSpaceOnUse from #baseG!
    expect(childGrad?.x2).toBe(100);
    expect(childGrad?.stops[0].color.a).toBeCloseTo(0.5, 5); // rgba(255 0 0 / 50%)
    // 2-stop offset remapping [20%, 80%] over x=[0..100] -> x0=20, x1=80
    const resolved = resolveSvgGradientToNorm(childGrad!, doc.geometries[1].localBounds, doc.geometries[1].worldTransform, 1, 0, 0);
    expect(resolved.x0).toBeCloseTo(20, 5);
    expect(resolved.x1).toBeCloseTo(80, 5);

    // Third geometry: <use href="#badge" x="70" y="70"/>
    expect(doc.geometries[2].worldTransform.tx).toBe(70);
    expect(doc.geometries[2].worldTransform.ty).toBe(70);
    expect(doc.geometries[2].fill?.color.g).toBeCloseTo(1, 5);
  });

  it('guards encodeSlugAlbum against uint16 mesh index overflow instead of silently truncating', () => {
    const dummyVert = { x: 0, y: 0, nx: 0, ny: 0, u: 0, v: 0, glyphLoc: 0, bandMaxFlags: 0, invScale: 1, r: 1, g: 1, b: 1, a: 1 };
    const overflowAlbum = {
      kind: 'album' as const,
      version: 0x0760,
      textures: {
        curveFormat: 'rgba16float' as const,
        curveWidth: 1,
        curveHeight: 1,
        curveData: new Uint16Array(4),
        bandWidth: 1,
        bandHeight: 1,
        bandData: new Uint16Array(2),
      },
      shapes: [],
      pictures: [],
      meshVertices: new Array(65536).fill(dummyVert),
      meshIndices: new Uint32Array([0, 1, 65535]),
      requiredShaderFlags: 0,
    };
    expect(() => encodeSlugAlbum(overflowAlbum)).toThrow(RangeError);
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
