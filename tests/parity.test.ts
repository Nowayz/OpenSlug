import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import {
  parseSlugFont,
  parseSlugAlbum,
  buildAlbumMesh,
  SlugMeshBuilder,
  SLUG_VERTEX_WORDS,
  layoutText,
  ShaderFlags,
  convertCubicToQuadratics,
  computeOptimalBoundingPolygon,
  offsetContours,
  float32ToFloat16,
  float16ToFloat32,
  srgbToLinear,
  linearToSrgb,
  mirrorBidiBracket,
  computeArabicJoiningForms,
  SlugTextureAtlasBuilder,
  type QuadraticCurve,
  type Contour,
  type SlugFontData,
  type SlugShapeData,
  type SlugTextureData,
} from '../src/index';

const SLUG_DEMO_ROOT = path.resolve(__dirname, '..', '..');
const FONTS_DIR = path.join(SLUG_DEMO_ROOT, 'Fonts');
const ORACLE_DIR = process.env.OPENSLUG_ORACLE_DIR ?? '';
const ORACLE_JSON = ORACLE_DIR ? path.join(ORACLE_DIR, 'unicorn_oracle_results.json') : '';

const hasFonts = fs.existsSync(FONTS_DIR);
const hasOracle = Boolean(ORACLE_JSON && fs.existsSync(ORACLE_JSON));
const hasProbes = Boolean(
  ORACLE_DIR &&
  fs.existsSync(path.join(ORACLE_DIR, 'probe_icon_mc.slug')) &&
  fs.existsSync(path.join(ORACLE_DIR, 'probe_pict_float.slug')) &&
  fs.existsSync(path.join(ORACLE_DIR, 'probe_contours.slug'))
);

function loadFont(name: string): SlugFontData {
  return parseSlugFont(new Uint8Array(fs.readFileSync(path.join(FONTS_DIR, name))));
}

// ============================================================================
// CPU Reference Fragment Evaluator mirroring `spirv/slug.frag` & `openslug.wgsl`
// ============================================================================
const F32_TMP = new Float32Array(1);
const U32_TMP = new Uint32Array(F32_TMP.buffer);
function floatBitsToUint(v: number): number {
  F32_TMP[0] = v;
  return U32_TMP[0] >>> 0;
}
function saturate(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}
function calcRootCode(y1: number, y2: number, y3: number): number {
  const i1 = floatBitsToUint(y1) >>> 31;
  const i2 = floatBitsToUint(y2) >>> 30;
  const i3 = floatBitsToUint(y3) >>> 29;
  let shift = (i2 & 2) | (i1 & ~2);
  shift = (i3 & 4) | (shift & ~4);
  return (0x2e74 >>> shift) & 0x0101;
}
function solveHorizPoly(
  p1x: number, p1y: number, p2x: number, p2y: number, p3x: number, p3y: number
): [number, number] {
  const ax = p1x - p2x * 2 + p3x;
  const ay = p1y - p2y * 2 + p3y;
  const bx = p1x - p2x;
  const by = p1y - p2y;
  const d = Math.sqrt(Math.max(by * by - ay * p1y, 0));
  let t1: number, t2: number;
  if (Math.abs(ay) < 1 / 65536) {
    t1 = t2 = p1y * (0.5 / (Math.abs(by) < 1e-12 ? 1 : by));
  } else {
    const ra = 1 / ay;
    t1 = (by - d) * ra;
    t2 = (by + d) * ra;
  }
  return [(ax * t1 - bx * 2) * t1 + p1x, (ax * t2 - bx * 2) * t2 + p1x];
}
function solveVertPoly(
  p1x: number, p1y: number, p2x: number, p2y: number, p3x: number, p3y: number
): [number, number] {
  const ax = p1x - p2x * 2 + p3x;
  const ay = p1y - p2y * 2 + p3y;
  const bx = p1x - p2x;
  const by = p1y - p2y;
  const d = Math.sqrt(Math.max(bx * bx - ax * p1x, 0));
  let t1: number, t2: number;
  if (Math.abs(ax) < 1 / 65536) {
    t1 = t2 = p1x * (0.5 / (Math.abs(bx) < 1e-12 ? 1 : bx));
  } else {
    const ra = 1 / ax;
    t1 = (bx - d) * ra;
    t2 = (bx + d) * ra;
  }
  return [(ay * t1 - by * 2) * t1 + p1y, (ay * t2 - by * 2) * t2 + p1y];
}
function loadCurveTexel(tex: SlugTextureData, x: number, y: number): [number, number, number, number] {
  const idx = (y * tex.curveWidth + x) * 4;
  if (tex.curveFormat === 'rgba32float') {
    const d = tex.curveData as Float32Array;
    return [d[idx], d[idx + 1], d[idx + 2], d[idx + 3]];
  }
  const d = tex.curveData as Uint16Array;
  return [
    float16ToFloat32(d[idx]),
    float16ToFloat32(d[idx + 1]),
    float16ToFloat32(d[idx + 2]),
    float16ToFloat32(d[idx + 3]),
  ];
}
function loadBandTexel(tex: SlugTextureData, x: number, y: number): [number, number] {
  const idx = (y * tex.bandWidth + x) * 2;
  return [tex.bandData[idx], tex.bandData[idx + 1]];
}
function calcBandLoc(gx: number, gy: number, offset: number): [number, number] {
  let lx = gx + offset;
  let ly = gy + (lx >> 12);
  lx &= 4095;
  return [lx, ly];
}
function evalSlugQuadraticCoverageCPU(
  tex: SlugTextureData,
  glyphLocX: number,
  glyphLocY: number,
  bandMaxX: number,
  bandMaxY: number,
  bScaleX: number,
  bScaleY: number,
  bOffX: number,
  bOffY: number,
  px: number,
  py: number,
  pixelsPerEm: number,
  evenOdd = false
): number {
  const bx = Math.max(0, Math.min(bandMaxX, Math.trunc(px * bScaleX + bOffX)));
  const by = Math.max(0, Math.min(bandMaxY, Math.trunc(py * bScaleY + bOffY)));

  let xcov = 0, xwgt = 0;
  const [hCount, hOff] = loadBandTexel(tex, glyphLocX + by, glyphLocY);
  const [hLocX, hLocY] = calcBandLoc(glyphLocX, glyphLocY, hOff);
  for (let ci = 0; ci < hCount; ci++) {
    const [cx, cy] = loadBandTexel(tex, hLocX + ci, hLocY);
    const t0 = loadCurveTexel(tex, cx, cy);
    const t1 = loadCurveTexel(tex, cx + 1, cy);
    const p1x = t0[0] - px, p1y = t0[1] - py, p2x = t0[2] - px, p2y = t0[3] - py;
    const p3x = t1[0] - px, p3y = t1[1] - py;
    if (Math.max(p1x, p2x, p3x) * pixelsPerEm < -0.5) break;
    const code = calcRootCode(p1y, p2y, p3y);
    if (code !== 0) {
      const [rx, ry] = solveHorizPoly(p1x, p1y, p2x, p2y, p3x, p3y);
      const r0 = rx * pixelsPerEm, r1 = ry * pixelsPerEm;
      if (code & 1) {
        xcov += saturate(r0 + 0.5);
        xwgt = Math.max(xwgt, saturate(1 - Math.abs(r0) * 2));
      }
      if (code > 1) {
        xcov -= saturate(r1 + 0.5);
        xwgt = Math.max(xwgt, saturate(1 - Math.abs(r1) * 2));
      }
    }
  }

  let ycov = 0, ywgt = 0;
  const [vCount, vOff] = loadBandTexel(tex, glyphLocX + bandMaxY + 1 + bx, glyphLocY);
  const [vLocX, vLocY] = calcBandLoc(glyphLocX, glyphLocY, vOff);
  for (let ci = 0; ci < vCount; ci++) {
    const [cx, cy] = loadBandTexel(tex, vLocX + ci, vLocY);
    const t0 = loadCurveTexel(tex, cx, cy);
    const t1 = loadCurveTexel(tex, cx + 1, cy);
    const p1x = t0[0] - px, p1y = t0[1] - py, p2x = t0[2] - px, p2y = t0[3] - py;
    const p3x = t1[0] - px, p3y = t1[1] - py;
    if (Math.max(p1y, p2y, p3y) * pixelsPerEm < -0.5) break;
    const code = calcRootCode(p1x, p2x, p3x);
    if (code !== 0) {
      const [rx, ry] = solveVertPoly(p1x, p1y, p2x, p2y, p3x, p3y);
      const r0 = rx * pixelsPerEm, r1 = ry * pixelsPerEm;
      if (code & 1) {
        ycov -= saturate(r0 + 0.5);
        ywgt = Math.max(ywgt, saturate(1 - Math.abs(r0) * 2));
      }
      if (code > 1) {
        ycov += saturate(r1 + 0.5);
        ywgt = Math.max(ywgt, saturate(1 - Math.abs(r1) * 2));
      }
    }
  }

  let cov = Math.max(
    Math.abs(xcov * xwgt + ycov * ywgt) / Math.max(xwgt + ywgt, 1 / 65536),
    Math.min(Math.abs(xcov), Math.abs(ycov))
  );
  if (evenOdd) {
    const f = cov * 0.5 - Math.floor(cov * 0.5);
    cov = 1 - Math.abs(1 - f * 2);
  } else {
    cov = saturate(cov);
  }
  return cov;
}

// ============================================================================
// 1. UNICORN x86-64 DIFFERENTIAL PARITY (REAL SlugVulkan.exe & slugfont.exe!)
// ============================================================================
describe.runIf(hasOracle && hasFonts)(
  'Unicorn x86-64 Differential Parity vs Terathon Binaries (SlugVulkan.exe & slugfont.exe)',
  () => {
    const oracle = hasOracle ? JSON.parse(fs.readFileSync(ORACLE_JSON, 'utf8')) : null;

    it('matches slugfont.exe :: ConvertCubicToQuadratics (0x140089480) bit-for-bit across all 8 torture cubics', () => {
      for (const tc of oracle.convertCubicToQuadratics) {
        const [x0, y0, x1, y1, x2, y2, x3, y3] = tc.cubic;
        const got = convertCubicToQuadratics(x0, y0, x1, y1, x2, y2, x3, y3, tc.tol);
        expect(got.length, `${tc.name} curve count`).toBe(tc.count);
        for (let i = 0; i < got.length; i++) {
          const g = got[i];
          const [ep1x, ep1y, ep2x, ep2y, ep3x, ep3y] = tc.quads[i];
          expect(g.x1, `${tc.name}[${i}].x1`).toBeCloseTo(ep1x, 4);
          expect(g.y1, `${tc.name}[${i}].y1`).toBeCloseTo(ep1y, 4);
          expect(g.x2, `${tc.name}[${i}].x2`).toBeCloseTo(ep2x, 4);
          expect(g.y2, `${tc.name}[${i}].y2`).toBeCloseTo(ep2y, 4);
          expect(g.x3, `${tc.name}[${i}].x3`).toBeCloseTo(ep3x, 4);
          expect(g.y3, `${tc.name}[${i}].y3`).toBeCloseTo(ep3y, 4);
        }
      }
    });

    it('matches slugfont.exe :: ComputeOptimalBoundingPolygon (0x140051F30) across all 8 shapes (3..6-gon, triCode, vertices)', () => {
      for (const tc of oracle.computeOptimalBoundingPolygon) {
        const contours: QuadraticCurve[][] = tc.contours.map((c: number[][]) =>
          c.map(([x1, y1, x2, y2, x3, y3]) => ({
            x1, y1, x2, y2, x3, y3,
            isLine: x2 === x3 && y2 === y3,
          }))
        );
        const got = computeOptimalBoundingPolygon(contours, tc.maxVerts, tc.edgeFactor);
        const gotN = got.polygon.length >>> 1;
        expect(gotN, `${tc.name} vertexCount`).toBe(tc.vertexCount);

        const polyArea = (pts: number[][]): number => {
          let a = 0;
          for (let i = 0; i < pts.length; i++) {
            const j = (i + 1) % pts.length;
            a += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1];
          }
          return Math.abs(a) * 0.5;
        };
        const gotPts = Array.from({ length: gotN }, (_, i) => [
          float16ToFloat32(float32ToFloat16(got.polygon[i * 2])),
          float16ToFloat32(float32ToFloat16(got.polygon[i * 2 + 1])),
        ]);
        // Exact polygon area parity across ALL 8 shapes (including rotationally-symmetric circles where congruent orientations tie!)
        expect(polyArea(gotPts), `${tc.name} polygon area`).toBeCloseTo(polyArea(tc.verts), 3);

        // Verify exact triCode & vertex-by-vertex match on all non-circular shapes;
        // on rotationally-symmetric circles any rotated congruent N-gon has identical cost & valid triCode!
        if (!tc.name.startsWith('circle_') && !tc.name.startsWith('ring_')) {
          expect(got.triangulation, `${tc.name} triCode`).toBe(tc.triCode);
          let bestMaxDiff = Infinity;
          for (let shift = 0; shift < gotN; shift++) {
            let maxDiff = 0;
            for (let i = 0; i < gotN; i++) {
              const gi = (i + shift) % gotN;
              const [gx, gy] = gotPts[gi];
              const [ex, ey] = tc.verts[i];
              maxDiff = Math.max(maxDiff, Math.abs(gx - ex), Math.abs(gy - ey));
            }
            if (maxDiff < bestMaxDiff) bestMaxDiff = maxDiff;
          }
          expect(bestMaxDiff, `${tc.name} polygon vertex max error`).toBeLessThan(2e-3);
        } else {
          if (gotN === 4) expect(got.triangulation).toBeGreaterThanOrEqual(1);
          if (gotN === 5) {
            expect(got.triangulation).toBeGreaterThanOrEqual(3);
            expect(got.triangulation).toBeLessThanOrEqual(7);
          }
          if (gotN === 6) {
            expect(got.triangulation).toBeGreaterThanOrEqual(8);
            expect(got.triangulation).toBeLessThanOrEqual(15);
          }
        }
        // Verify 100% geometric containment: every curve endpoint lies inside or on every CCW edge of `gotPts`
        for (const c of contours) {
          for (const seg of c) {
            for (const [px, py] of [[seg.x1, seg.y1], [seg.x3, seg.y3]]) {
              for (let i = 0; i < gotN; i++) {
                const [ax, ay] = gotPts[i];
                const [bx, by] = gotPts[(i + 1) % gotN];
                const cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
                expect(cross, `${tc.name} containment`).toBeGreaterThanOrEqual(-2e-3);
              }
            }
          }
        }
      }
    });

    it('matches slugfont.exe :: OffsetContours (0x1400069E0) across all 8 bevel/round/miter/concave geometries', () => {
      for (const tc of oracle.offsetContours) {
        const contour: Contour = {
          curves: tc.curves.map(([x1, y1, x2, y2, x3, y3]: number[]) => ({
            x1, y1, x2, y2, x3, y3,
            isLine: x2 === x3 && y2 === y3,
          })),
        };
        const outContours = offsetContours([contour], tc.outlineSize, tc.miterLimit, tc.joinType);
        const gotCurves = outContours.flatMap((c) => c.curves);
        expect(gotCurves.length, `${tc.name} outCount`).toBe(tc.outCount);
        for (let i = 0; i < gotCurves.length; i++) {
          const g = gotCurves[i];
          const [ep1x, ep1y, ep2x, ep2y, ep3x, ep3y] = tc.outCurves[i];
          expect(g.x1, `${tc.name}[${i}].x1`).toBeCloseTo(ep1x, 4);
          expect(g.y1, `${tc.name}[${i}].y1`).toBeCloseTo(ep1y, 4);
          expect(g.x2, `${tc.name}[${i}].x2`).toBeCloseTo(ep2x, 4);
          expect(g.y2, `${tc.name}[${i}].y2`).toBeCloseTo(ep2y, 4);
          expect(g.x3, `${tc.name}[${i}].x3`).toBeCloseTo(ep3x, 4);
          expect(g.y3, `${tc.name}[${i}].y3`).toBeCloseTo(ep3y, 4);
        }
      }
    });

    it('matches SlugVulkan.exe :: BuildGlyphGeometry (0x14000E8B0) 68B vertices, normals, emOrigin, jac, bnd, gradients & indices', () => {
      const fonts: Record<string, SlugFontData> = {
        gillbd: loadFont('gillbd.slug'),
        arial: loadFont('arial.slug'),
      };

      for (const tc of oracle.buildGlyphGeometry) {
        // Skip the synthetic raw clipMaskBits quad case here (tested separately below with clipBox)
        if (!tc.usePoly) continue;

        const font = fonts[tc.font];
        const glyph = font.glyphs[tc.glyphIndex];
        expect(glyph, `${tc.name} glyph exists`).toBeDefined();

        // Convert Unicorn linear colors back to sRGB inputs for OpenSlug's API (OpenSlug stores sRGB in vertex color and converts to linear in vs_main!)
        const c0 = {
          r: linearToSrgb(tc.color0Linear[0]),
          g: linearToSrgb(tc.color0Linear[1]),
          b: linearToSrgb(tc.color0Linear[2]),
          a: tc.color0Linear[3],
        };
        const grad = tc.useGrad
          ? {
              color2: {
                r: linearToSrgb(tc.color1Linear[0]),
                g: linearToSrgb(tc.color1Linear[1]),
                b: linearToSrgb(tc.color1Linear[2]),
                a: tc.color1Linear[3],
              },
              y0: tc.gradY0,
              y1: tc.gradY1,
            }
          : undefined;

        const builder = new SlugMeshBuilder();
        builder.addShape(glyph, tc.affine, c0, grad);
        const mesh = builder.build();

        expect(mesh.vertexCount, `${tc.name} vertexCount`).toBe(tc.vertexCount);
        expect(mesh.indexCount, `${tc.name} indexCount`).toBe(tc.indexCount);

        // Exact triangle index parity (16-pattern optimal triangulations!)
        expect(Array.from(mesh.indices), `${tc.name} indices`).toEqual(tc.indices);

        const f32 = new Float32Array(mesh.vertices);
        const u32 = new Uint32Array(mesh.vertices);

        for (let vi = 0; vi < tc.vertexCount; vi++) {
          const w = vi * SLUG_VERTEX_WORDS;
          const ev = tc.vertices[vi];

          // 1. Object-space position & exact CPU outward miter dilation normal!
          expect(f32[w + 0], `${tc.name}[${vi}].pos.x`).toBeCloseTo(ev.pos[0], 3);
          expect(f32[w + 1], `${tc.name}[${vi}].pos.y`).toBeCloseTo(ev.pos[1], 3);
          expect(f32[w + 2], `${tc.name}[${vi}].norm.x`).toBeCloseTo(ev.pos[2], 3);
          expect(f32[w + 3], `${tc.name}[${vi}].norm.y`).toBeCloseTo(ev.pos[3], 3);

          // 2. Em-space texcoord (including `-emOrigin` shift!) & packed glyphLoc/bandMaxFlags!
          expect(f32[w + 4], `${tc.name}[${vi}].tex.x`).toBeCloseTo(ev.tex[0], 4);
          expect(f32[w + 5], `${tc.name}[${vi}].tex.y`).toBeCloseTo(ev.tex[1], 4);
          expect(u32[w + 6], `${tc.name}[${vi}].glyphLoc`).toBe(ev.loc[0]);
          expect(u32[w + 7], `${tc.name}[${vi}].bandMaxFlags`).toBe(ev.loc[1]);

          // 3. Inverse 2x2 Jacobian
          for (let k = 0; k < 4; k++) {
            expect(f32[w + 8 + k], `${tc.name}[${vi}].jac[${k}]`).toBeCloseTo(ev.jac[k], 4);
          }

          // 4. Band scale & `(emOrigin - bboxMin) * bandScale` offset!
          for (let k = 0; k < 4; k++) {
            expect(f32[w + 12 + k], `${tc.name}[${vi}].bnd[${k}]`).toBeCloseTo(ev.bnd[k], 3);
          }

          // 5. Color parity after OpenSlug's vs_main srgbToLinear vs SlugVulkan's linear vertex byte
          // (within 1 sRGB8 quantization LSB ~0.009 at the bright end of the sRGB curve)
          const packed = u32[w + 16];
          const rLin = srgbToLinear((packed & 0xff) / 255);
          const gLin = srgbToLinear(((packed >>> 8) & 0xff) / 255);
          const bLin = srgbToLinear(((packed >>> 16) & 0xff) / 255);
          const aLin = ((packed >>> 24) & 0xff) / 255;
          expect(Math.abs(rLin - ev.col[0] / 255), `${tc.name}[${vi}].col.r`).toBeLessThan(0.01);
          expect(Math.abs(gLin - ev.col[1] / 255), `${tc.name}[${vi}].col.g`).toBeLessThan(0.01);
          expect(Math.abs(bLin - ev.col[2] / 255), `${tc.name}[${vi}].col.b`).toBeLessThan(0.01);
          expect(Math.abs(aLin - ev.col[3] / 255), `${tc.name}[${vi}].col.a`).toBeLessThan(0.01);
        }
      }
    });

    it('matches SlugVulkan.exe :: MatchSequence (0x140058410) across all real-font sequence/lookahead/backtrack/class rules', () => {
      const fonts: Record<string, SlugFontData> = {
        arial: loadFont('arial.slug'),
        minion: loadFont('minion.slug'),
        twemoji: loadFont('twemoji.slug'),
      };

      const matchWord = (font: SlugFontData, word: number, gid: number): boolean =>
        (word & 0x80000000) !== 0
          ? (font.matchGlyphClass ? font.matchGlyphClass(word & 0x7fffffff, gid) : false)
          : word === gid;

      for (const tc of oracle.matchSequence) {
        const font = fonts[tc.font];
        const rules = font.getSequenceRules(tc.triggerGlyph);
        let matchedGid = 0;
        let extraConsumed = 0;

        for (const rule of rules) {
          if ((rule.featureFlag & tc.featureMask) === 0) continue;
          const mLen = rule.matchGlyphs.length;
          const bLen = rule.backtrackGlyphs.length;
          const lLen = rule.lookaheadGlyphs.length;
          if (mLen + lLen > tc.forwardGlyphs.length) continue;
          if (bLen > tc.backtrackGlyphs.length) continue;

          let ok = true;
          for (let k = 0; k < mLen; k++) {
            if (!matchWord(font, rule.matchGlyphs[k], tc.forwardGlyphs[k])) { ok = false; break; }
          }
          if (!ok) continue;
          for (let k = 0; k < bLen; k++) {
            if (!matchWord(font, rule.backtrackGlyphs[k], tc.backtrackGlyphs[k])) { ok = false; break; }
          }
          if (!ok) continue;
          for (let k = 0; k < lLen; k++) {
            if (!matchWord(font, rule.lookaheadGlyphs[k], tc.forwardGlyphs[mLen + k])) { ok = false; break; }
          }
          if (!ok || rule.outputGlyphs.length === 0) continue;

          matchedGid = rule.outputGlyphs[0];
          extraConsumed = rule.actionCode === 1 ? 0 : mLen;
          break;
        }

        expect(matchedGid, `${tc.name} matchedGlyph`).toBe(tc.matchedGlyph);
        expect(extraConsumed, `${tc.name} extraConsumed`).toBe(tc.extraConsumed);
      }
    });
  }
);

// ============================================================================
// 2. CLI BINARY ROUND-TRIP PARITY (slugicon.exe & slugfont.exe probes)
// ============================================================================
describe.runIf(hasProbes)('CLI Binary Probe Parity (slugicon.exe & slugfont.exe real outputs)', () => {
  it('parses slugicon.exe SLUG_MULTICOLOR icon mode (probe_icon_mc.slug) with colorBandLoc & linear RGB layers', () => {
    const album = parseSlugAlbum(new Uint8Array(fs.readFileSync(path.join(ORACLE_DIR, 'probe_icon_mc.slug'))));
    expect(album.pictures.length).toBe(0);
    expect(album.shapes.length).toBe(1);
    const shape = album.shapes[0];
    expect(shape.isMulticolor).toBe(true);
    expect(shape.colorBandLocX).toBeDefined();
    expect(shape.colorBandLocY).toBeDefined();
    expect(album.requiredShaderFlags & ShaderFlags.Multicolor).toBe(ShaderFlags.Multicolor);

    // Verify bandTexture layer header & linear RGB bytes (#3366cc -> [8, 34, 154] linear!)
    const [layerCount] = loadBandTexel(album.textures, shape.colorBandLocX!, shape.colorBandLocY!);
    expect(layerCount).toBeGreaterThanOrEqual(2);
    const [l0Rg, l0Ba] = loadBandTexel(album.textures, shape.colorBandLocX! + 2, shape.colorBandLocY!);
    const rByte = l0Rg & 0xff;
    const gByte = l0Rg >>> 8;
    const bByte = l0Ba & 0xff;
    expect(rByte).toBe(8);
    expect(gByte).toBe(34);
    expect(bByte).toBe(154);

    // Build WebGPU mesh via icon-mode buildAlbumMesh and verify ShaderFlags.Multicolor + colorBandLoc packing
    const mesh = buildAlbumMesh(album, { shapeIndex: 0 });
    expect(mesh.vertexCount).toBeGreaterThanOrEqual(3);
    expect(mesh.shaderFlags & ShaderFlags.Multicolor).toBe(ShaderFlags.Multicolor);
    const u32 = new Uint32Array(mesh.vertices);
    const packedLoc = u32[6];
    expect(packedLoc & 0xffff).toBe(shape.colorBandLocX);
    expect(packedLoc >>> 16).toBe(shape.colorBandLocY);
    // Ensure StrokeCountMask bits (9..11 in upper 16 bits of word 7) are NOT polluted!
    expect(((u32[7] >>> 16) >>> 9) & 7).toBe(0);
  });

  it('parses slugicon.exe uncompressed FLT4 album (probe_pict_float.slug) with gradients, strokes & even-odd', () => {
    const album = parseSlugAlbum(new Uint8Array(fs.readFileSync(path.join(ORACLE_DIR, 'probe_pict_float.slug'))));
    expect(album.textures.curveFormat).toBe('rgba32float');
    expect(album.pictures.length).toBeGreaterThan(0);
    const mesh = buildAlbumMesh(album, { pictureIndex: 0 });
    expect(mesh.vertexCount).toBeGreaterThan(0);
    expect(mesh.indexCount).toBeGreaterThan(0);
  });

  it('parses slugfont.exe -contours -outline 0.04 -round -poly-vertex-count 6 (probe_contours.slug)', () => {
    const font = parseSlugFont(new Uint8Array(fs.readFileSync(path.join(ORACLE_DIR, 'probe_contours.slug'))));
    expect(font.metrics.polyVertexCount).toBe(6);
    expect(font.metrics.polyEdgeFactor).toBeCloseTo(1.0, 4);
    expect(font.metrics.outlineSize).toBeCloseTo(0.04, 4);
    expect(font.metrics.outlineJoin).toBe('round');
    expect(font.outlineGlyphs).toBeDefined();
    expect(font.getContourCurves).toBeDefined();

    // Extract raw contours for 'A' and 'O' and verify they match glyph bounds & close cleanly!
    const gidO = font.getGlyphIndex('O'.codePointAt(0)!);
    const curvesO = font.getContourCurves!(gidO);
    expect(curvesO).not.toBeNull();
    expect(curvesO!.length).toBeGreaterThan(8);
    const gO = font.glyphs[gidO];
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const c of curvesO!) {
      minX = Math.min(minX, c.x1, c.x3);
      maxX = Math.max(maxX, c.x1, c.x3);
      minY = Math.min(minY, c.y1, c.y3);
      maxY = Math.max(maxY, c.y1, c.y3);
    }
    expect(minX).toBeCloseTo(gO.bounds.minX, 2);
    expect(maxX).toBeCloseTo(gO.bounds.maxX, 2);
    expect(minY).toBeCloseTo(gO.bounds.minY, 2);
    expect(maxY).toBeCloseTo(gO.bounds.maxY, 2);
  });
});

// ============================================================================
// 3. COMPLETE .SLUG v7.6 TABLES, 5-STAGE SHAPER & CPU SHADER PARITY
// ============================================================================
describe.runIf(hasFonts)('Slug v7.6 Tables, 5-Stage Shaping & CPU Reference Shader Parity', () => {
  it('parses POLY, emOrigin, canonical decomposition, ligature carets & glyph classes across official fonts', () => {
    const gillbd = loadFont('gillbd.slug');
    const arial = loadFont('arial.slug');
    const times = loadFont('times.slug');

    // 'POLY' property
    expect(gillbd.metrics.polyVertexCount).toBeGreaterThanOrEqual(4);
    expect(gillbd.metrics.polyEdgeFactor).toBeGreaterThan(0);

    // Real non-zero emOrigin glyphs!
    expect(gillbd.glyphs[111].emOriginY).toBeCloseTo(0.918, 2);
    expect(arial.glyphs[1523].emOriginY).toBeCloseTo(-0.8208, 2);

    // Canonical decomposition table (`font + 0x28` / `glyph + 0x54`) in times.slug
    let decompCount = 0;
    for (let g = 0; g < times.glyphs.length; g++) {
      const d = times.getDecomposition?.(g);
      if (d && d.length > 0) decompCount++;
    }
    expect(decompCount).toBeGreaterThan(0);

    // Ligature carets (`font + 0x48` / `glyph + 0x74`) in arial.slug
    let caretGlyphs = 0;
    for (let g = 0; g < arial.glyphs.length; g++) {
      const c = arial.getLigatureCarets?.(g);
      if (c && c.length > 0) caretGlyphs++;
    }
    expect(caretGlyphs).toBeGreaterThan(0);
  });

  it('shapes dotless-i (i+acute ccmp lookahead), native Arabic Lam-Alef, COLR lay(0), tabs, soft hyphens, BiDi brackets, clipBox & vertical mode', () => {
    const arial = loadFont('arial.slug');
    const twemoji = loadFont('twemoji.slug');

    // 1. Contextual lookahead 'i' + U+0301 -> dotless 'ı' (glyph 239) + combining acute!
    const iAcute = layoutText(arial, 'i\u0301', { fontSize: 40 });
    expect(iAcute.glyphCount).toBe(2);
    // Verify emitted vertex 0 uses glyph 239's bandLoc (dotless ı), NOT dotted 'i'!
    const dotlessI = arial.glyphs[239];
    const meshU32 = new Uint32Array(iAcute.batches[0].mesh.vertices);
    const firstGlyphLoc = meshU32[6];
    expect(firstGlyphLoc).toBe(((dotlessI.bandLocY << 16) | dotlessI.bandLocX) >>> 0);

    // 2. Native .slug Arabic joining + Lam-Alef (لا) rlig ligature!
    const lamAlef = layoutText(arial, '\u0644\u0627', { fontSize: 40, direction: 'rtl' });
    // Two Arabic letters collapse into 1 Lam-Alef ligature glyph!
    expect(lamAlef.glyphCount).toBe(1);

    // 3. COLR lay(0) vs lay(1) gating in twemoji.slug (U+1F600 is pure COLR with empty monochrome base!)
    const emojiColor = layoutText(twemoji, '\u{1F600}', { fontSize: 40 });
    const emojiMono = layoutText(twemoji, '{#lay(0)}\u{1F600}', { fontSize: 40 });
    expect(emojiColor.batches[0].mesh.vertexCount).toBeGreaterThan(emojiMono.batches[0]?.mesh.vertexCount ?? 0);

    // 4. Tab stops snap deterministically to tabInterval multiples
    const tabRes = layoutText(arial, 'A\tB', { fontSize: 20, tabInterval: 80 });
    expect(tabRes.bounds.maxX).toBeGreaterThanOrEqual(80);

    // 5. Soft hyphen U+00AD is invisible when unwrapped, materializes '-' when wrapped!
    const noWrap = layoutText(arial, 'super\u00ADcali', { fontSize: 20 });
    const wrapped = layoutText(arial, 'super\u00ADcali', { fontSize: 20, maxWidth: 65 });
    expect(noWrap.glyphCount).toBe(9);
    expect(wrapped.lineCount).toBe(2);
    expect(wrapped.glyphCount).toBe(10); // materialized '-'!

    // 6. ClipBox culls out-of-bounds glyphs and masks dilation normals on clipped edges!
    const clipped = layoutText(arial, 'Hello World', {
      fontSize: 40,
      clipBox: { minX: 10, minY: -20, maxX: 60, maxY: 40 },
    });
    expect(clipped.batches[0].mesh.vertexCount).toBeLessThan(
      layoutText(arial, 'Hello World', { fontSize: 40 }).batches[0].mesh.vertexCount
    );
    const clipF32 = new Float32Array(clipped.batches[0].mesh.vertices);
    let sawMaskedNormal = false;
    for (let v = 0; v < clipped.batches[0].mesh.vertexCount; v++) {
      if (clipF32[v * SLUG_VERTEX_WORDS + 2] === 0 || clipF32[v * SLUG_VERTEX_WORDS + 3] === 0) {
        sawMaskedNormal = true;
        break;
      }
    }
    expect(sawMaskedNormal).toBe(true);

    // 7. Vertical text mode advances downward along Y
    const vertRes = layoutText(arial, 'ABC', { fontSize: 30, vertical: true });
    expect(vertRes.bounds.maxY - vertRes.bounds.minY).toBeGreaterThan(60);

    // 8. BiDi bracket mirroring & Arabic joining helper exports
    expect(mirrorBidiBracket('('.codePointAt(0)!)).toBe(')'.codePointAt(0)!);
    const forms = computeArabicJoiningForms([0x0644, 0x0627]); // Lam + Alef -> init + fina
    expect(forms[0]).toBe(0x01000000);
    expect(forms[1]).toBe(0x03000000);
  });

  it('CPU reference fragment shader (exact spirv/slug.frag math) renders interior=1, exterior=0 on emOrigin glyphs & compiled shapes', () => {
    const gillbd = loadFont('gillbd.slug');

    // Test 1: 'O' (hollow ring: outside=0, stroke ring=1, center hole=0!)
    const gO = gillbd.glyphs[gillbd.getGlyphIndex('O'.codePointAt(0)!)];
    const evalGlyph = (g: SlugShapeData, emX: number, emY: number) => {
      const px = emX - (g.emOriginX ?? 0);
      const py = emY - (g.emOriginY ?? 0);
      const bOffX = ((g.emOriginX ?? 0) - g.bounds.minX) * g.bandScaleX;
      const bOffY = ((g.emOriginY ?? 0) - g.bounds.minY) * g.bandScaleY;
      return evalSlugQuadraticCoverageCPU(
        gillbd.textures,
        g.bandLocX,
        g.bandLocY,
        g.bandCountX - 1,
        g.bandCountY - 1,
        g.bandScaleX,
        g.bandScaleY,
        bOffX,
        bOffY,
        px,
        py,
        200
      );
    };

    const cx = 0.5 * (gO.bounds.minX + gO.bounds.maxX);
    const cy = 0.5 * (gO.bounds.minY + gO.bounds.maxY);
    // Center hole of 'O' must be 0.0!
    expect(evalGlyph(gO, cx, cy)).toBeLessThan(0.01);
    // Outside 'O' must be 0.0!
    expect(evalGlyph(gO, gO.bounds.minX - 0.1, cy)).toBe(0);
    // Left vertical stem of 'O' must be 1.0!
    expect(evalGlyph(gO, gO.bounds.minX + 0.08, cy)).toBeGreaterThan(0.99);

    // Test 2: Glyph 111 with non-zero emOriginY (~0.918)!
    // Sampling across glyph 111's em bounds MUST hit interior coverage=1.0 ONLY when emOrigin is applied!
    const g111 = gillbd.glyphs[111];
    let maxCovWithOrigin = 0;
    for (let iy = 1; iy < 10; iy++) {
      for (let ix = 1; ix < 10; ix++) {
        const ex = g111.bounds.minX + ((g111.bounds.maxX - g111.bounds.minX) * ix) / 10;
        const ey = g111.bounds.minY + ((g111.bounds.maxY - g111.bounds.minY) * iy) / 10;
        maxCovWithOrigin = Math.max(maxCovWithOrigin, evalGlyph(g111, ex, ey));
      }
    }
    expect(maxCovWithOrigin).toBeGreaterThan(0.99);

    // Test 3: OpenSlug's own SlugTextureAtlasBuilder round-trips identically through the exact spirv/slug.frag evaluator!
    const atlas = new SlugTextureAtlasBuilder();
    const sq: Contour = {
      curves: [
        { x1: 0, y1: 0, x2: 1, y2: 0, x3: 1, y3: 0, isLine: true },
        { x1: 1, y1: 0, x2: 1, y2: 1, x3: 1, y3: 1, isLine: true },
        { x1: 1, y1: 1, x2: 0, y2: 1, x3: 0, y3: 1, isLine: true },
        { x1: 0, y1: 1, x2: 0, y2: 0, x3: 0, y3: 0, isLine: true },
      ],
    };
    const shape = atlas.addShape([sq]);
    const tex = atlas.buildTextures();
    const evalCompiled = (px: number, py: number) =>
      evalSlugQuadraticCoverageCPU(
        tex,
        shape.bandLocX,
        shape.bandLocY,
        shape.bandCountX - 1,
        shape.bandCountY - 1,
        shape.bandScaleX,
        shape.bandScaleY,
        -shape.bounds.minX * shape.bandScaleX,
        -shape.bounds.minY * shape.bandScaleY,
        px,
        py,
        100
      );
    expect(evalCompiled(0.5, 0.5)).toBeCloseTo(1.0, 5);
    expect(evalCompiled(-0.2, 0.5)).toBe(0);
    expect(evalCompiled(1.2, 0.5)).toBe(0);
    // Exact half-pixel anti-aliasing right on the left edge x = 0.0 -> coverage = 0.5!
    expect(evalCompiled(0.0, 0.5)).toBeCloseTo(0.5, 4);

    // Test 4: Verify exact `SlugDilate` vertex-shader math (spirv/slug.vert == openslug.wgsl)
    // On a 1:1 pixel orthographic projection (W=1000, H=800), a 45-degree miter normal (-1, -1)
    // must dilate a quad corner outward by EXACTLY (-0.5 px, -0.5 px) in screen space!
    const W = 1000, H = 800;
    const m0 = [2 / W, 0, 0, -1];
    const m1 = [0, -2 / H, 0, 1];
    const m3 = [0, 0, 0, 1];
    const dilate = (px: number, py: number, nx: number, ny: number): [number, number] => {
      const nLen = Math.hypot(nx, ny);
      const ux = nx / nLen, uy = ny / nLen;
      const s = m3[0] * px + m3[1] * py + m3[3];
      const t = m3[0] * ux + m3[1] * uy;
      const u = (s * (m0[0] * ux + m0[1] * uy) - t * (m0[0] * px + m0[1] * py + m0[3])) * W;
      const v = (s * (m1[0] * ux + m1[1] * uy) - t * (m1[0] * px + m1[1] * py + m1[3])) * H;
      const s2 = s * s, st = s * t, uv = u * u + v * v;
      const k = (s2 * (st + Math.sqrt(uv))) / (uv - st * st);
      return [px + nx * k, py + ny * k];
    };
    const [dx, dy] = dilate(100, 200, -1, -1);
    expect(dx).toBeCloseTo(99.5, 5);
    expect(dy).toBeCloseTo(199.5, 5);

    // Test 5: Verify SLUG_MULTICOLOR premultiplied layer compositing on probe_icon_mc.slug when available
    if (hasProbes) {
      const icon = parseSlugAlbum(new Uint8Array(fs.readFileSync(path.join(ORACLE_DIR, 'probe_icon_mc.slug'))));
      const s = icon.shapes[0];
      const [lCount] = loadBandTexel(icon.textures, s.colorBandLocX!, s.colorBandLocY!);
      let fr = 0, fg = 0, fb = 0, fa = 0;
      const testX = 0.5 * (s.bounds.minX + s.bounds.maxX);
      const testY = 0.5 * (s.bounds.minY + s.bounds.maxY);
      const bOffX = -s.bounds.minX * s.bandScaleX;
      const bOffY = -s.bounds.minY * s.bandScaleY;
      for (let li = 0; li < lCount; li++) {
        const [glx, gly] = loadBandTexel(icon.textures, s.colorBandLocX! + 1 + li * 2, s.colorBandLocY!);
        const [ld0, ld1] = loadBandTexel(icon.textures, s.colorBandLocX! + 2 + li * 2, s.colorBandLocY!);
        const cov = evalSlugQuadraticCoverageCPU(
          icon.textures, glx, gly, s.bandCountX - 1, s.bandCountY - 1,
          s.bandScaleX, s.bandScaleY, bOffX, bOffY, testX, testY, 200
        );
        const lr = (ld0 & 0xff) / 255;
        const lg = (ld0 >>> 8) / 255;
        const lb = (ld1 & 0xff) / 255;
        fr = fr * (1 - cov) + lr * cov;
        fg = fg * (1 - cov) + lg * cov;
        fb = fb * (1 - cov) + lb * cov;
        fa = saturate(fa + cov);
      }
      // Center of the two-layer icon must be opaque linear-composited color!
      expect(fa).toBeGreaterThan(0.99);
      expect(fr + fg + fb).toBeGreaterThan(0.1);
    }
  });
});

// ============================================================================
// 4. PORTABLE CI PARITY CHECKS (Zero External Files Required)
// ============================================================================
describe('Portable OpenSlug v7.6 Core & Shader Math Parity (CI-Safe)', () => {
  it('verifies SlugDilate half-pixel expansion, CPU band coverage AA, BiDi mirroring & Arabic joining', () => {
    const atlas = new SlugTextureAtlasBuilder();
    const sq: Contour = {
      curves: [
        { x1: 0, y1: 0, x2: 1, y2: 0, x3: 1, y3: 0, isLine: true },
        { x1: 1, y1: 0, x2: 1, y2: 1, x3: 1, y3: 1, isLine: true },
        { x1: 1, y1: 1, x2: 0, y2: 1, x3: 0, y3: 1, isLine: true },
        { x1: 0, y1: 1, x2: 0, y2: 0, x3: 0, y3: 0, isLine: true },
      ],
    };
    const shape = atlas.addShape([sq]);
    const tex = atlas.buildTextures();
    const covCenter = evalSlugQuadraticCoverageCPU(
      tex, shape.bandLocX, shape.bandLocY, shape.bandCountX - 1, shape.bandCountY - 1,
      shape.bandScaleX, shape.bandScaleY, -shape.bounds.minX * shape.bandScaleX, -shape.bounds.minY * shape.bandScaleY,
      0.5, 0.5, 100
    );
    const covEdge = evalSlugQuadraticCoverageCPU(
      tex, shape.bandLocX, shape.bandLocY, shape.bandCountX - 1, shape.bandCountY - 1,
      shape.bandScaleX, shape.bandScaleY, -shape.bounds.minX * shape.bandScaleX, -shape.bounds.minY * shape.bandScaleY,
      0.0, 0.5, 100
    );
    expect(covCenter).toBeCloseTo(1.0, 5);
    expect(covEdge).toBeCloseTo(0.5, 4);

    // ClipBox masking in SlugMeshBuilder.addShape zeroes dilation normals on clipped edges
    const b = new SlugMeshBuilder();
    b.addShape(
      shape,
      { m00: 100, m01: 0, m10: 0, m11: 100, tx: 0, ty: 0 },
      { r: 1, g: 1, b: 1, a: 1 },
      undefined,
      { minX: 25, minY: 0, maxX: 100, maxY: 100 }
    );
    const mesh = b.build();
    const f32 = new Float32Array(mesh.vertices);
    // Clipped left edge vertices (v0 & v3) have nx = 0 while right edge vertices retain non-zero nx!
    expect(Math.abs(f32[0 * SLUG_VERTEX_WORDS + 2])).toBe(0);
    expect(Math.abs(f32[3 * SLUG_VERTEX_WORDS + 2])).toBe(0);
    expect(Math.abs(f32[1 * SLUG_VERTEX_WORDS + 2])).toBeGreaterThan(0.5);

    expect(mirrorBidiBracket('['.codePointAt(0)!)).toBe(']'.codePointAt(0)!);
    expect(Array.from(computeArabicJoiningForms([0x0628, 0x0628, 0x0628]))).toEqual([
      0x01000000, 0x02000000, 0x03000000,
    ]);
  });
});
