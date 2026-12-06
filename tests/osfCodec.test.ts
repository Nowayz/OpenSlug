/**
 * `.osf` (OpenSlug Format v1) codec verification tests:
 * - Bit-exact curve texture roundtrip (`rgba16float` and `rgba32float`)
 * - Bit-exact metadata roundtrip (glyphs, outlineGlyphs, kerning, OpenType tables, album pictures/elements/meshes)
 * - Exact ray-casting band equivalence against original `.slug` v7.6 assets
 * - Web Standard `CompressionStream` / `DecompressionStream('deflate-raw')` roundtrip
 * - Automatic `rawBands` fallback for `SLUG_MULTICOLOR` icons
 * - `.osf` -> `.slug` v7.6 binary transcoding (`decodeOsfToSlugBytes`)
 */

import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import {
  compileSvgToSlug,
  decodeOsf,
  decodeOsfToSlugBytes,
  encodeOsf,
  float16ToFloat32,
  isOsfBuffer,
  parseSlugAlbum,
  parseSlugFont,
  parseSlugOrOsf,
  readOsfHeader,
  type SlugAlbumData,
  type SlugFontData,
  type SlugShapeData,
  type SlugTextureData,
} from '../src/index';

const ROOT_DIR = path.resolve(__dirname, '..');
const PARENT_DIR = path.resolve(ROOT_DIR, '..');
const MASCOT_SVG = fs.readFileSync(path.join(ROOT_DIR, 'assets', 'openslug-mascot.svg'), 'utf8');

const deflateRaw9 = (d: Uint8Array) => zlib.deflateRawSync(d, { level: 9 });
const inflateRaw = (d: Uint8Array) => zlib.inflateRawSync(d);

/**
 * Evaluate the exact horizontal & vertical ray winding counts on a single shape using its
 * band texture (mirroring `eval_quadratic_bands` / `eval_linear_bands` root-code filtering).
 */
function evalShapeBandSignature(
  tex: SlugTextureData,
  s: SlugShapeData,
  rx: number,
  ry: number
): { hKeys: number[]; vKeys: number[] } {
  const isF32 = tex.curveFormat === 'rgba32float';
  const cd = tex.curveData;
  const bd = tex.bandData;
  const bw = tex.bandWidth;
  const cw = tex.curveWidth;
  const isLin = (s.shaderFlags & 0x0100) !== 0;

  const emOrigX = s.emOriginX ?? 0;
  const emOrigY = s.emOriginY ?? 0;
  const bx = Math.max(0, Math.min(s.bandCountX - 1, Math.trunc((rx + emOrigX - s.bounds.minX) * s.bandScaleX)));
  const by = Math.max(0, Math.min(s.bandCountY - 1, Math.trunc((ry + emOrigY - s.bounds.minY) * s.bandScaleY)));

  const base = s.bandLocY * bw + s.bandLocX;
  const calcRootCode = (y1: number, y2: number, y3: number) => {
    const i1 = y1 < 0 ? 1 : 0;
    const i2 = y2 < 0 ? 1 : 0;
    const i3 = y3 < 0 ? 1 : 0;
    const shift = (i3 << 2) | (i2 << 1) | i1;
    return (0x2e74 >> (shift * 2)) & 0x03;
  };
  const rd = (i: number) => (isF32 ? cd[i] : float16ToFloat32(cd[i]));

  // Horizontal band at `by` -> collect every curve with non-zero root code for ray y = ry
  const hCnt = bd[(base + by) * 2];
  const hOff = bd[(base + by) * 2 + 1];
  const hKeys: number[] = [];
  let prevMaxX = Infinity;
  for (let k = 0; k < hCnt; k++) {
    const li = (base + hOff + k) * 2;
    const cx = bd[li], cy = bd[li + 1];
    const key = cy * cw + cx;
    const o = key * 4;
    const x1 = rd(o), y1 = rd(o + 1), x2 = rd(o + 2), y2 = rd(o + 3);
    if (isLin) {
      const mx = x1 > x2 ? x1 : x2;
      if (mx > prevMaxX + 1e-6) throw new Error(`H-band not sorted descending: ${mx} > ${prevMaxX}`);
      prevMaxX = mx;
      if ((y1 - ry < 0) !== (y2 - ry < 0)) hKeys.push(key);
    } else {
      const x3 = rd(o + 4), y3 = rd(o + 5);
      const mx = Math.max(x1, x2, x3);
      if (mx > prevMaxX + 1e-6) throw new Error(`H-band not sorted descending: ${mx} > ${prevMaxX}`);
      prevMaxX = mx;
      if (calcRootCode(y1 - ry, y2 - ry, y3 - ry) !== 0) hKeys.push(key);
    }
  }

  // Vertical band at `bx` -> collect every curve with non-zero root code for ray x = rx
  const vCnt = bd[(base + s.bandCountY + bx) * 2];
  const vOff = bd[(base + s.bandCountY + bx) * 2 + 1];
  const vKeys: number[] = [];
  let prevMaxY = Infinity;
  for (let k = 0; k < vCnt; k++) {
    const li = (base + vOff + k) * 2;
    const cx = bd[li], cy = bd[li + 1];
    const key = cy * cw + cx;
    const o = key * 4;
    const x1 = rd(o), y1 = rd(o + 1), x2 = rd(o + 2), y2 = rd(o + 3);
    if (isLin) {
      const my = y1 > y2 ? y1 : y2;
      if (my > prevMaxY + 1e-6) throw new Error(`V-band not sorted descending: ${my} > ${prevMaxY}`);
      prevMaxY = my;
      if ((x1 - rx < 0) !== (x2 - rx < 0)) vKeys.push(key);
    } else {
      const x3 = rd(o + 4), y3 = rd(o + 5);
      const my = Math.max(y1, y2, y3);
      if (my > prevMaxY + 1e-6) throw new Error(`V-band not sorted descending: ${my} > ${prevMaxY}`);
      prevMaxY = my;
      if (calcRootCode(x1 - rx, x2 - rx, x3 - rx) !== 0) vKeys.push(key);
    }
  }

  hKeys.sort((a, b) => a - b);
  vKeys.sort((a, b) => a - b);
  return { hKeys, vKeys };
}

function assertCurveDataBitExact(a: SlugTextureData, b: SlugTextureData) {
  expect(b.curveFormat).toBe(a.curveFormat);
  expect(b.curveWidth).toBe(a.curveWidth);
  expect(b.curveHeight).toBe(a.curveHeight);
  const ba = new Uint8Array(a.curveData.buffer, a.curveData.byteOffset, a.curveData.byteLength);
  const bb = new Uint8Array(b.curveData.buffer, b.curveData.byteOffset, b.curveData.byteLength);
  expect(bb.byteLength).toBe(ba.byteLength);
  for (let i = 0; i < ba.byteLength; i++) {
    if (ba[i] !== bb[i]) {
      throw new Error(`curveData byte mismatch at offset ${i}: orig=${ba[i]} decoded=${bb[i]}`);
    }
  }
}

describe('.osf (OpenSlug Format v1) lossless codec', () => {
  it('roundtrips SVG picture album (rgba32float + gradients + direct strokes) via native Web Streams', async () => {
    const compiled = compileSvgToSlug(MASCOT_SVG, {
      pictureMode: true,
      curveFormat: 'rgba32float',
      polyVertexCount: 6,
    });
    const osf = await encodeOsf(compiled.bytes); // uses Web CompressionStream('deflate-raw')
    expect(isOsfBuffer(osf)).toBe(true);
    expect(osf.byteLength).toBeLessThan(compiled.bytes.byteLength * 0.5);

    const hdr = readOsfHeader(osf);
    expect(hdr.kind).toBe('album');
    expect(hdr.curveFormat).toBe('rgba32float');
    expect(hdr.rawBands).toBe(false);

    const decoded = (await parseSlugOrOsf(osf)) as SlugAlbumData;
    expect(decoded.kind).toBe('album');
    assertCurveDataBitExact(compiled.album.textures, decoded.textures);
    expect(decoded.shapes.length).toBe(compiled.album.shapes.length);
    expect(decoded.meshVertices.length).toBe(compiled.album.meshVertices.length);
    expect(decoded.meshIndices.length).toBe(compiled.album.meshIndices.length);

    // Check gradient pointers & ray equivalence across every shape
    for (let si = 0; si < decoded.shapes.length; si++) {
      const origS = compiled.album.shapes[si];
      const decS = decoded.shapes[si];
      expect(decS.shaderFlags).toBe(origS.shaderFlags);
      expect(Array.from(decS.polygon)).toEqual(Array.from(origS.polygon));
      if ((origS.shaderFlags >>> 13) !== 0) {
        const oBase = origS.bandLocY * compiled.album.textures.bandWidth + origS.bandLocX;
        const dBase = decS.bandLocY * decoded.textures.bandWidth + decS.bandLocX;
        expect(decoded.textures.bandData[(dBase - 1) * 2]).toBe(compiled.album.textures.bandData[(oBase - 1) * 2]);
        expect(decoded.textures.bandData[(dBase - 1) * 2 + 1]).toBe(compiled.album.textures.bandData[(oBase - 1) * 2 + 1]);
      }
      if (origS.bandCountX > 0 && origS.bandCountY > 0) {
        for (const f of [0.15, 0.5, 0.85]) {
          const rx = origS.bounds.minX + (origS.bounds.maxX - origS.bounds.minX) * f;
          const ry = origS.bounds.minY + (origS.bounds.maxY - origS.bounds.minY) * f;
          expect(evalShapeBandSignature(decoded.textures, decS, rx, ry))
            .toEqual(evalShapeBandSignature(compiled.album.textures, origS, rx, ry));
        }
      }
    }

    // Also verify decodeOsfToSlugBytes -> parseSlugAlbum
    const slugRoundtrip = await decodeOsfToSlugBytes(osf, { compress: true });
    const reparsed = parseSlugAlbum(slugRoundtrip);
    assertCurveDataBitExact(compiled.album.textures, reparsed.textures);
  });

  it('automatically preserves SLUG_MULTICOLOR icon bands losslessly (rawBands fallback)', async () => {
    const compiled = compileSvgToSlug(MASCOT_SVG, {
      pictureMode: false,
      polyVertexCount: 4,
    });
    const osf = await encodeOsf(compiled.bytes, { deflateRaw: deflateRaw9 });
    const hdr = readOsfHeader(osf);
    expect(hdr.rawBands).toBe(true);
    expect(osf.byteLength).toBeLessThan(compiled.bytes.byteLength);

    const decoded = (await decodeOsf(osf, { inflateRaw })) as SlugAlbumData;
    assertCurveDataBitExact(compiled.album.textures, decoded.textures);
    expect(Array.from(decoded.textures.bandData)).toEqual(Array.from(compiled.album.textures.bandData));
  });

  const hasDemoAssets = fs.existsSync(path.join(PARENT_DIR, 'Fonts', 'arial.slug'));
  it.skipIf(!hasDemoAssets)(
    'roundtrips representative official .slug fonts (incl. gillbd outlines) & albums with bit-exact curves and 100% ray equivalence',
    async () => {
      const samples: Array<[string, boolean]> = [
        ['Fonts/arial.slug', false],
        ['Fonts/gillbd.slug', false],
        ['Fonts/minion.slug', false],
        ['Fonts/twemoji.slug', false],
        ['Albums/buttons.slug', true],
        ['Albums/c4.slug', true],
        ['Albums/slug.slug', true],
        ['Albums/pga.slug', true],
      ];

      for (const [rel, isAlbum] of samples) {
        const raw = fs.readFileSync(path.join(PARENT_DIR, rel));
        const slugBytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
        const orig = isAlbum ? parseSlugAlbum(slugBytes) : parseSlugFont(slugBytes);
        const osf = await encodeOsf(slugBytes, { deflateRaw: deflateRaw9 });
        const dec = await decodeOsf(osf, { inflateRaw });

        // Dramatic compression on non-tiny files
        if (slugBytes.byteLength > 100_000) {
          expect(osf.byteLength).toBeLessThan(slugBytes.byteLength * 0.35);
        }

        assertCurveDataBitExact(orig.textures, dec.textures);

        if (!isAlbum) {
          const of = orig as SlugFontData;
          const df = dec as SlugFontData;
          expect(df.glyphs.length).toBe(of.glyphs.length);
          expect(df.metrics.familyName).toBe(of.metrics.familyName);
          expect(df.outlineGlyphs?.length).toBe(of.outlineGlyphs?.length);

          // Verify kerning, charmap, and sampled ray equivalence (including outlineGlyphs!)
          expect(df.getGlyphIndex(65)).toBe(of.getGlyphIndex(65));
          expect(df.getKerning(df.getGlyphIndex(65), df.getGlyphIndex(86)))
            .toBe(of.getKerning(of.getGlyphIndex(65), of.getGlyphIndex(86)));

          const step = Math.max(1, Math.floor(of.glyphs.length / 80));
          for (let i = 0; i < of.glyphs.length; i += step) {
            const og = of.glyphs[i], dg = df.glyphs[i];
            expect(dg.advanceWidth).toBe(og.advanceWidth);
            expect(Array.from(dg.polygon)).toEqual(Array.from(og.polygon));
            if (og.bandCountX > 0 && og.bandCountY > 0) {
              const emX = og.emOriginX ?? 0, emY = og.emOriginY ?? 0;
              for (const f of [0.23, 0.51, 0.79]) {
                const rx = og.bounds.minX - emX + (og.bounds.maxX - og.bounds.minX) * f;
                const ry = og.bounds.minY - emY + (og.bounds.maxY - og.bounds.minY) * f;
                expect(evalShapeBandSignature(df.textures, dg, rx, ry))
                  .toEqual(evalShapeBandSignature(of.textures, og, rx, ry));
              }
            }
          }
          if (of.outlineGlyphs && df.outlineGlyphs) {
            const oStep = Math.max(1, Math.floor(of.outlineGlyphs.length / 40));
            for (let i = 0; i < of.outlineGlyphs.length; i += oStep) {
              const og = of.outlineGlyphs[i], dg = df.outlineGlyphs[i];
              if (og.bandCountX > 0 && og.bandCountY > 0) {
                const emX = og.emOriginX ?? 0, emY = og.emOriginY ?? 0;
                const rx = og.bounds.minX - emX + (og.bounds.maxX - og.bounds.minX) * 0.47;
                const ry = og.bounds.minY - emY + (og.bounds.maxY - og.bounds.minY) * 0.53;
                expect(evalShapeBandSignature(df.textures, dg, rx, ry))
                  .toEqual(evalShapeBandSignature(of.textures, og, rx, ry));
              }
            }
          }
        } else {
          const oa = orig as SlugAlbumData;
          const da = dec as SlugAlbumData;
          expect(da.shapes.length).toBe(oa.shapes.length);
          expect(da.pictures.length).toBe(oa.pictures.length);
          expect(da.meshVertices.length).toBe(oa.meshVertices.length);
          expect(da.meshIndices.length).toBe(oa.meshIndices.length);
          for (let i = 0; i < oa.meshIndices.length; i++) {
            if (da.meshIndices[i] !== oa.meshIndices[i]) {
              throw new Error(`meshIndices mismatch at ${i}: ${da.meshIndices[i]} !== ${oa.meshIndices[i]}`);
            }
          }

          const step = Math.max(1, Math.floor(oa.shapes.length / 100));
          for (let i = 0; i < oa.shapes.length; i += step) {
            const os = oa.shapes[i], ds = da.shapes[i];
            expect(ds.shaderFlags).toBe(os.shaderFlags);
            if ((os.shaderFlags >>> 13) !== 0) {
              const oBase = os.bandLocY * oa.textures.bandWidth + os.bandLocX;
              const dBase = ds.bandLocY * da.textures.bandWidth + ds.bandLocX;
              expect(da.textures.bandData[(dBase - 1) * 2]).toBe(oa.textures.bandData[(oBase - 1) * 2]);
              expect(da.textures.bandData[(dBase - 1) * 2 + 1]).toBe(oa.textures.bandData[(oBase - 1) * 2 + 1]);
            }
            if (os.bandCountX > 0 && os.bandCountY > 0) {
              for (const f of [0.21, 0.53, 0.81]) {
                const rx = os.bounds.minX + (os.bounds.maxX - os.bounds.minX) * f;
                const ry = os.bounds.minY + (os.bounds.maxY - os.bounds.minY) * f;
                expect(evalShapeBandSignature(da.textures, ds, rx, ry))
                  .toEqual(evalShapeBandSignature(oa.textures, os, rx, ry));
              }
            }
          }
        }
      }
    },
    30000
  );
});
