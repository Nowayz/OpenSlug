/**
 * OpenSlug Curve & Band Texture Compiler.
 *
 * Implements the exact optimization strategies reverse-engineered from `slugfont.exe` and `slugicon.exe`:
 * - Exact quadratic Bézier extremum bounds (`quadAxisBounds`) for AABB & band overlap
 * - Control-point hull bounds for flat-line culling & descending max-X / max-Y shader early-out sort
 * - Independent X/Y minimax band-count optimization over `{1..8, 10, 12, 14, 16, 20, 24, 28, 32}`
 * - Exact `1/1024` em-space overlap epsilon on band boundaries
 * - Per-shape contiguous-subarray band curve-list deduplication (`sub_1400080a0`)
 * - Global cross-shape curve hash deduplication (`sub_140001aa0`) + connected-endpoint texel sharing
 * - Exact `SLUG_LINEAR` linear-only fast path (1 texel per straight segment)
 * - Direct-stroke sequential curve packing (`allocDirectStrokeCurves` for `SLUG_STROKE` ribbons)
 * - Linear & radial gradient packing (`glyphLoc.x - 1`, linear RGB stop conversion)
 * - Exact 128-normal Bézier-tangent optimal bounding polygon solver (3..6 verts + 16 triangulations)
 */

import {
  GlyphShaderFlags,
  SLUG_BAND_TEXTURE_WIDTH,
  type BoundingBox,
  type Contour,
  type CurveTextureFormat,
  type GradientSpec,
  type QuadraticCurve,
  type SlugShapeData,
  type SlugTextureData,
} from './types';
import {
  computeOptimalBoundingPolygon,
  float16ToFloat32,
  float32ToFloat16,
  quadAxisBounds,
  srgbToLinear,
} from './math';

export interface CompileShapeOptions {
  evenOdd?: boolean;
  gradient?: GradientSpec;
  /** Maximum bands per axis (1..32). Default: 32 (matching slugfont.exe / slugicon.exe). */
  maxBands?: number;
  /** Generate tight convex bounding polygons (default: true). */
  tightPolygon?: boolean;
  /** Maximum polygon vertices (0 = AABB, 3..6). Default: 4 (matching slugfont.exe `-poly-vertex-count`). */
  polyVertexCount?: number;
  /** Diagonal penalty multiplier (`0.025 * polyEdgeFactor`). Default: 1.0. */
  polyEdgeFactor?: number;
  /** Force full quadratic evaluation even if all segments are straight lines. Default: false. */
  disableLinearFastPath?: boolean;
  /** Enable cross-shape curve hash deduplication in curveTexture. Default: true. */
  dedupCurves?: boolean;
  /** Explicit em-space curve origin shift `(emOriginX, emOriginY)` for fp16 precision. */
  emOrigin?: [number, number];
  /** Automatically shift high-offset fp16 curves (`|coord| > 1.5`) by bounding center. Default: false. */
  autoEmOrigin?: boolean;
  /** Optional callback receiving packed `(runLen << 24) | baseTexel` RLE contour words (`-contours`). */
  onContourRuns?: (rleWords: number[], totalCurves: number) => void;
}

export interface MulticolorLayerInput {
  contours: Contour[];
  /** sRGB color channels in `[0, 1]`. */
  r: number;
  g: number;
  b: number;
  a?: number;
}

interface PlacedCurve {
  texX: number;
  texY: number;
  exactMinX: number;
  exactMaxX: number;
  exactMinY: number;
  exactMaxY: number;
  hullMinX: number;
  hullMaxX: number;
  hullMinY: number;
  hullMaxY: number;
  isHorizFlat: boolean;
  isVertFlat: boolean;
}

interface CurveDedupEntry {
  x: number;
  y: number;
  p1x: number;
  p1y: number;
  p2x: number;
  p2y: number;
  p3x: number;
  p3y: number;
}

const BAND_EPSILON = 1 / 1024; // 0x1400b641c / 0x1400a84c8
const FLAT_EPSILON = 1e-6;
const BAND_SCHEDULE = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32] as const;

const _f32Scratch = new Float32Array(1);
const _u32Scratch = new Uint32Array(_f32Scratch.buffer);

function f32Bits(v: number): number {
  _f32Scratch[0] = v;
  return _u32Scratch[0];
}

function ror32(v: number, r: number): number {
  return ((v >>> r) | (v << (32 - r))) >>> 0;
}

/**
 * Choose optimal band count independently along one axis by minimizing the worst-case curve count
 * in any single band across Terathon's schedule `{1..8, 10, 12, 14, 16, 20, 24, 28, 32}`
 * (`slugfont.exe` `sub_140007470` / `slugicon.exe` `sub_140069f80`).
 */
function selectOptimalBandCount(
  placed: PlacedCurve[],
  minC: number,
  maxC: number,
  maxBands: number,
  axis: 'x' | 'y',
  eps: number
): number {
  const span = maxC - minC;
  if (!(span > 1e-9) || placed.length <= 1 || maxBands <= 1) return 1;

  let bestCount = 1;
  let bestMax = Infinity;
  const counts = new Int32Array(32);

  for (let si = 0; si < BAND_SCHEDULE.length; si++) {
    const n = BAND_SCHEDULE[si];
    if (n > maxBands) break;

    counts.fill(0, 0, n);
    const bandStep = span / n;
    for (let i = 0; i < placed.length; i++) {
      const pc = placed[i];
      if (axis === 'y') {
        if (pc.isHorizFlat) continue;
        const b0 = Math.max(0, Math.min(n - 1, Math.floor((pc.exactMinY - eps - minC) / bandStep)));
        const b1 = Math.max(0, Math.min(n - 1, Math.floor((pc.exactMaxY + eps - minC) / bandStep)));
        for (let b = b0; b <= b1; b++) counts[b]++;
      } else {
        if (pc.isVertFlat) continue;
        const b0 = Math.max(0, Math.min(n - 1, Math.floor((pc.exactMinX - eps - minC) / bandStep)));
        const b1 = Math.max(0, Math.min(n - 1, Math.floor((pc.exactMaxX + eps - minC) / bandStep)));
        for (let b = b0; b <= b1; b++) counts[b]++;
      }
    }

    let maxInBand = 0;
    for (let b = 0; b < n; b++) {
      if (counts[b] > maxInBand) maxInBand = counts[b];
    }
    // Strict '<' keeps the smallest band count on ties (matching Terathon!)
    if (maxInBand < bestMax) {
      bestMax = maxInBand;
      bestCount = n;
    }
  }
  return bestCount;
}

/**
 * Per-shape contiguous-subarray band deduplication (`slugfont.exe` `sub_1400080a0`).
 * Finds if band `b`'s exact curve-texel list appears as a contiguous slice inside any earlier band
 * (length >= L_b) or later strictly longer band (length > L_b) on the same axis.
 */
function deduplicateBandsAxis(bands: PlacedCurve[][]): Array<{ target: number; subOffset: number }> {
  const n = bands.length;
  const links = new Array<{ target: number; subOffset: number }>(n);
  for (let i = 0; i < n; i++) links[i] = { target: i, subOffset: 0 };

  for (let b = 0; b < n; b++) {
    const listB = bands[b];
    const lenB = listB.length;
    if (lenB === 0) continue;

    let foundTarget = -1;
    let foundOff = 0;

    // 1. Search earlier bands k < b with lenK >= lenB
    for (let k = 0; k < b && foundTarget < 0; k++) {
      const listK = bands[k];
      const lenK = listK.length;
      if (lenK < lenB) continue;
      for (let s = 0; s <= lenK - lenB; s++) {
        let match = true;
        for (let j = 0; j < lenB; j++) {
          if (listK[s + j].texX !== listB[j].texX || listK[s + j].texY !== listB[j].texY) {
            match = false;
            break;
          }
        }
        if (match) {
          foundTarget = k;
          foundOff = s;
          break;
        }
      }
    }

    // 2. Search later bands k > b with STRICTLY longer lenK > lenB (prevents cycles!)
    for (let k = b + 1; k < n && foundTarget < 0; k++) {
      const listK = bands[k];
      const lenK = listK.length;
      if (lenK <= lenB) continue;
      for (let s = 0; s <= lenK - lenB; s++) {
        let match = true;
        for (let j = 0; j < lenB; j++) {
          if (listK[s + j].texX !== listB[j].texX || listK[s + j].texY !== listB[j].texY) {
            match = false;
            break;
          }
        }
        if (match) {
          foundTarget = k;
          foundOff = s;
          break;
        }
      }
    }

    if (foundTarget >= 0) {
      links[b] = { target: foundTarget, subOffset: foundOff };
    }
  }

  return links;
}

/**
 * Stateful builder that packs multiple glyphs/shapes (and optional direct-stroke curve sequences)
 * into a single shared pair of curve + band textures (4096-wide rows, exact Slug 7.6 memory layout).
 */
export class SlugTextureAtlasBuilder {
  private readonly curveFormat: CurveTextureFormat;
  private readonly curveTexels: number[] = []; // 4 floats per texel
  private readonly bandTexels: number[] = [];  // 2 uint16s per texel
  private readonly width = SLUG_BAND_TEXTURE_WIDTH;

  /** Global 512-bucket curve hash table for cross-glyph curve deduplication (`sub_140001aa0`). */
  private readonly curveHashBuckets: CurveDedupEntry[][] = Array.from({ length: 512 }, () => []);

  constructor(curveFormat: CurveTextureFormat = 'rgba16float') {
    this.curveFormat = curveFormat;
  }

  /** Reset cross-shape curve hash table (e.g. before compiling a separate outline glyph pass). */
  resetCurveDedupCache(): void {
    for (let i = 0; i < 512; i++) this.curveHashBuckets[i].length = 0;
  }

  private currentCurveIndex(): number {
    return this.curveTexels.length >>> 2;
  }

  private currentBandIndex(): number {
    return this.bandTexels.length >>> 1;
  }

  private pushCurveTexel(x: number, y: number, z: number, w: number): number {
    const idx = this.currentCurveIndex();
    this.curveTexels.push(x, y, z, w);
    return idx;
  }

  private pushBandTexel(x: number, y: number): number {
    const idx = this.currentBandIndex();
    this.bandTexels.push(x & 0xffff, y & 0xffff);
    return idx;
  }

  /**
   * Ensure `count` contiguous curve texels fit on the current 4096-wide row so
   * `int2(curveLoc.x + k, curveLoc.y)` NEVER crosses a row boundary!
   */
  private ensureCurveRowSpace(count: number): void {
    const col = this.currentCurveIndex() % this.width;
    if (col + count > this.width) {
      const pad = this.width - col;
      for (let i = 0; i < pad; i++) {
        this.curveTexels.push(0, 0, 0, 0);
      }
    }
  }

  /**
   * Ensure `count` contiguous band texels fit on the current 4096-wide row so
   * `int2(glyphLoc.x + bandIndex, glyphLoc.y)` and `int2(hbandLoc.x + curveIndex, hbandLoc.y)`
   * NEVER cross a row boundary!
   */
  private ensureBandRowSpace(count: number): void {
    const col = this.currentBandIndex() % this.width;
    if (col + count > this.width) {
      const pad = this.width - col;
      for (let i = 0; i < pad; i++) {
        this.bandTexels.push(0, 0);
      }
    }
  }

  private quantizeCoord(v: number): number {
    return this.curveFormat === 'rgba16float' ? float16ToFloat32(float32ToFloat16(v)) : Math.fround(v);
  }

  private curveHash(p1x: number, p1y: number, p2x: number, p2y: number, p3x: number, p3y: number): number {
    let u1: number, u2: number, u3: number;
    if (this.curveFormat === 'rgba16float') {
      u1 = (float32ToFloat16(p1x) | (float32ToFloat16(p1y) << 16)) >>> 0;
      u2 = (float32ToFloat16(p2x) | (float32ToFloat16(p2y) << 16)) >>> 0;
      u3 = (float32ToFloat16(p3x) | (float32ToFloat16(p3y) << 16)) >>> 0;
    } else {
      u1 = (f32Bits(p1x) ^ ror32(f32Bits(p1y), 13)) >>> 0;
      u2 = (f32Bits(p2x) ^ ror32(f32Bits(p2y), 13)) >>> 0;
      u3 = (f32Bits(p3x) ^ ror32(f32Bits(p3y), 13)) >>> 0;
    }
    let h = Math.imul(ror32(u1, 17), 3) >>> 0;
    h = Math.imul(ror32(h ^ u2, 17), 3) >>> 0;
    h = Math.imul(ror32(h ^ u3, 17), 3) >>> 0;
    return h & 0x1ff;
  }

  /**
   * Allocate `curves.length + 1` consecutive texels in `curveTexture` for a direct-stroke ribbon
   * primitive (`eval_direct_stroke`, 1..7 closed sequential quadratic curves with zero band lookups!).
   * Returns packed `glyphLoc = (row << 16) | col`.
   */
  allocDirectStrokeCurves(curves: ReadonlyArray<QuadraticCurve>): number {
    const n = curves.length;
    if (n === 0 || n > 7) {
      throw new Error(`Direct stroke expects 1..7 sequential curves, got ${n}`);
    }
    this.ensureCurveRowSpace(n + 1);
    const startIdx = this.currentCurveIndex();
    const col = startIdx % this.width;
    const row = (startIdx / this.width) | 0;

    for (let i = 0; i < n; i++) {
      const c = curves[i];
      this.pushCurveTexel(c.x1, c.y1, c.x2, c.y2);
    }
    const last = curves[n - 1];
    this.pushCurveTexel(last.x3, last.y3, 0, 0);
    return ((row & 0xffff) << 16) | (col & 0xffff);
  }

  /**
   * Compile a set of closed quadratic Bézier contours into the atlas and return its SlugShapeData.
   */
  addShape(contours: Contour[], options: CompileShapeOptions = {}): SlugShapeData {
    const maxBands = Math.max(1, Math.min(32, options.maxBands ?? 32));
    const useTightPoly = options.tightPolygon ?? true;
    const polyVertexCount = useTightPoly ? (options.polyVertexCount ?? 4) : 0;
    const polyEdgeFactor = options.polyEdgeFactor ?? 1.0;
    const dedupCurves = options.dedupCurves ?? true;

    // Collect non-degenerate curves and check if the entire shape is purely linear
    const cleanContours: QuadraticCurve[][] = [];
    let allLinear = !options.disableLinearFastPath;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;

    for (const contour of contours) {
      const segs: QuadraticCurve[] = [];
      for (const c of contour.curves) {
        const dx13 = c.x3 - c.x1;
        const dy13 = c.y3 - c.y1;
        const dx12 = c.x2 - c.x1;
        const dy12 = c.y2 - c.y1;
        const dx23 = c.x3 - c.x2;
        const dy23 = c.y3 - c.y2;

        // Skip zero-length point curves
        if (Math.hypot(dx12, dy12) < FLAT_EPSILON && Math.hypot(dx23, dy23) < FLAT_EPSILON) {
          continue;
        }

        // Exact line test: p2 == p3, p2 == p1, or collinear within flat epsilon
        const cross = Math.abs(dx12 * dy13 - dy12 * dx13);
        const chordLen = Math.hypot(dx13, dy13);
        const isLine =
          c.isLine ||
          (c.x2 === c.x3 && c.y2 === c.y3) ||
          (c.x2 === c.x1 && c.y2 === c.y1) ||
          cross <= FLAT_EPSILON * Math.max(1, chordLen);

        if (!isLine) allLinear = false;

        const clean: QuadraticCurve = isLine
          ? { x1: c.x1, y1: c.y1, x2: c.x3, y2: c.y3, x3: c.x3, y3: c.y3, isLine: true }
          : { x1: c.x1, y1: c.y1, x2: c.x2, y2: c.y2, x3: c.x3, y3: c.y3, isLine: false };
        segs.push(clean);

        // Exact quadratic Bézier extremum bounding box (`sub_1400880e0`/`sub_1400881b0`)
        const [exMinX, exMaxX] = isLine
          ? [Math.min(clean.x1, clean.x3), Math.max(clean.x1, clean.x3)]
          : quadAxisBounds(clean.x1, clean.x2, clean.x3);
        const [exMinY, exMaxY] = isLine
          ? [Math.min(clean.y1, clean.y3), Math.max(clean.y1, clean.y3)]
          : quadAxisBounds(clean.y1, clean.y2, clean.y3);

        if (exMinX < minX) minX = exMinX;
        if (exMaxX > maxX) maxX = exMaxX;
        if (exMinY < minY) minY = exMinY;
        if (exMaxY > maxY) maxY = exMaxY;
      }
      if (segs.length > 0) cleanContours.push(segs);
    }

    if (cleanContours.length === 0 || !Number.isFinite(minX)) {
      return {
        bounds: { minX: 0, minY: 0, maxX: 0, maxY: 0 },
        bandLocX: 0,
        bandLocY: 0,
        bandCountX: 0,
        bandCountY: 0,
        bandScaleX: 0,
        bandScaleY: 0,
        shaderFlags: 0,
        polygon: new Float32Array(0),
        polygonTriangulation: 1,
      };
    }

    // Optional emOrigin shift for high-offset fp16 glyphs (matching slugfont.exe glyph + 0x40/+0x44)
    let emOriginX = options.emOrigin?.[0] ?? 0;
    let emOriginY = options.emOrigin?.[1] ?? 0;
    if (
      !options.emOrigin &&
      options.autoEmOrigin &&
      this.curveFormat === 'rgba16float' &&
      Math.max(Math.abs(minX), Math.abs(maxX), Math.abs(minY), Math.abs(maxY)) > 1.5
    ) {
      emOriginX = 0.5 * (minX + maxX);
      emOriginY = 0.5 * (minY + maxY);
    }

    // 1. Pack curves into curveTexture (with global hash dedup & connected-endpoint sharing!)
    const placed: PlacedCurve[] = [];
    const rleWords: number[] = [];
    let curRunBase = -1;
    let curRunLen = 0;
    const recordContourTexel = (tIdx: number): void => {
      if (!options.onContourRuns) return;
      if (curRunBase >= 0 && tIdx === curRunBase + curRunLen && curRunLen < 255) {
        curRunLen++;
      } else {
        if (curRunBase >= 0) {
          rleWords.push(((curRunLen & 0xff) << 24) | (curRunBase & 0x00ffffff));
        }
        curRunBase = tIdx;
        curRunLen = 1;
      }
    };

    if (allLinear) {
      // Linear-only fast path (`SLUG_LINEAR`): each segment stores `(p1.x, p1.y, p3.x, p3.y)`.
      // Append 1 closing endpoint texel `(last.x3, last.y3, 0, 0)` per contour matching `slugicon.exe`
      // so linear shapes also evaluate cleanly under standard quadratic shaders!
      for (const segs of cleanContours) {
        if (segs.length === 0) continue;
        this.ensureCurveRowSpace(segs.length + 1);
        for (const c of segs) {
          const sx1 = c.x1 - emOriginX, sy1 = c.y1 - emOriginY;
          const sx3 = c.x3 - emOriginX, sy3 = c.y3 - emOriginY;
          const idx = this.pushCurveTexel(sx1, sy1, sx3, sy3);
          recordContourTexel(idx);
          const xMin = Math.min(c.x1, c.x3), xMax = Math.max(c.x1, c.x3);
          const yMin = Math.min(c.y1, c.y3), yMax = Math.max(c.y1, c.y3);
          placed.push({
            texX: idx % this.width,
            texY: (idx / this.width) | 0,
            exactMinX: xMin, exactMaxX: xMax,
            exactMinY: yMin, exactMaxY: yMax,
            hullMinX: xMin, hullMaxX: xMax,
            hullMinY: yMin, hullMaxY: yMax,
            isHorizFlat: yMin === yMax || Math.abs(yMax - yMin) <= FLAT_EPSILON,
            isVertFlat: xMin === xMax || Math.abs(xMax - xMin) <= FLAT_EPSILON,
          });
        }
        const last = segs[segs.length - 1];
        this.pushCurveTexel(last.x3 - emOriginX, last.y3 - emOriginY, 0, 0);
      }
    } else {
      // Quadratic curve packing with Terathon's exact `sub_140001aa0` hash dedup + endpoint sharing (`cursorX -= 1`)!
      let prevP3x = 65536.0;
      let prevP3y = 65536.0;

      for (const segs of cleanContours) {
        for (const c of segs) {
          const sx1 = c.x1 - emOriginX, sy1 = c.y1 - emOriginY;
          const sx2 = c.x2 - emOriginX, sy2 = c.y2 - emOriginY;
          const sx3 = c.x3 - emOriginX, sy3 = c.y3 - emOriginY;

          const q1x = this.quantizeCoord(sx1), q1y = this.quantizeCoord(sy1);
          const q2x = this.quantizeCoord(sx2), q2y = this.quantizeCoord(sy2);
          const q3x = this.quantizeCoord(sx3), q3y = this.quantizeCoord(sy3);

          let texX = -1;
          let texY = -1;
          let bucketIdx = 0;

          if (dedupCurves) {
            bucketIdx = this.curveHash(sx1, sy1, sx2, sy2, sx3, sy3);
            const bucket = this.curveHashBuckets[bucketIdx];
            for (let b = 0; b < bucket.length; b++) {
              const e = bucket[b];
              if (
                e.p1x === q1x && e.p1y === q1y &&
                e.p2x === q2x && e.p2y === q2y &&
                e.p3x === q3x && e.p3y === q3y
              ) {
                texX = e.x;
                texY = e.y;
                break;
              }
            }
          }

          if (texX < 0) {
            const connected = sx1 === prevP3x && sy1 === prevP3y;
            const curTotal = this.currentCurveIndex();
            const col = curTotal % this.width;

            if (connected && curTotal > 0 && col > 0 && col < this.width) {
              // Overwrite previous trailing `(prevP3, 0, 0)` texel -> +1 texel/curve!
              const shareIdx = curTotal - 1;
              const baseF = shareIdx * 4;
              this.curveTexels[baseF + 0] = sx1;
              this.curveTexels[baseF + 1] = sy1;
              this.curveTexels[baseF + 2] = sx2;
              this.curveTexels[baseF + 3] = sy2;
              this.pushCurveTexel(sx3, sy3, 0, 0);
              texX = shareIdx % this.width;
              texY = (shareIdx / this.width) | 0;
            } else {
              // Ensure 2 contiguous texels on the same row
              this.ensureCurveRowSpace(2);
              const idx = this.pushCurveTexel(sx1, sy1, sx2, sy2);
              this.pushCurveTexel(sx3, sy3, 0, 0);
              texX = idx % this.width;
              texY = (idx / this.width) | 0;
            }

            prevP3x = sx3;
            prevP3y = sy3;

            if (dedupCurves) {
              this.curveHashBuckets[bucketIdx].push({
                x: texX, y: texY,
                p1x: q1x, p1y: q1y,
                p2x: q2x, p2y: q2y,
                p3x: q3x, p3y: q3y,
              });
            }
          }

          recordContourTexel(texY * this.width + texX);

          const [exMinX, exMaxX] = c.isLine
            ? [Math.min(c.x1, c.x3), Math.max(c.x1, c.x3)]
            : quadAxisBounds(c.x1, c.x2, c.x3);
          const [exMinY, exMaxY] = c.isLine
            ? [Math.min(c.y1, c.y3), Math.max(c.y1, c.y3)]
            : quadAxisBounds(c.y1, c.y2, c.y3);
          const hMinX = Math.min(c.x1, c.x2, c.x3);
          const hMaxX = Math.max(c.x1, c.x2, c.x3);
          const hMinY = Math.min(c.y1, c.y2, c.y3);
          const hMaxY = Math.max(c.y1, c.y2, c.y3);

          placed.push({
            texX,
            texY,
            exactMinX: exMinX, exactMaxX: exMaxX,
            exactMinY: exMinY, exactMaxY: exMaxY,
            hullMinX: hMinX, hullMaxX: hMaxX,
            hullMinY: hMinY, hullMaxY: hMaxY,
            isHorizFlat: hMinY === hMaxY || Math.abs(hMaxY - hMinY) <= FLAT_EPSILON,
            isVertFlat: hMinX === hMaxX || Math.abs(hMaxX - hMinX) <= FLAT_EPSILON,
          });
        }
      }
    }

    if (options.onContourRuns) {
      if (curRunBase >= 0) {
        rleWords.push(((curRunLen & 0xff) << 24) | (curRunBase & 0x00ffffff));
      }
      options.onContourRuns(rleWords, placed.length);
    }

    // 2. Pack optional gradient (3 contiguous curve texels: geom, color1_linear, color2_linear)
    let gradCurveX = 0;
    let gradCurveY = 0;
    let shaderFlags = 0;
    if (allLinear) shaderFlags |= GlyphShaderFlags.Linear;
    if (options.evenOdd) shaderFlags |= GlyphShaderFlags.EvenOdd;

    if (options.gradient) {
      const g = options.gradient;
      this.ensureCurveRowSpace(3);
      let gIdx: number;
      if (g.kind === 'linear') {
        shaderFlags |= GlyphShaderFlags.GradientLinear;
        const dx = g.x1 - g.x0;
        const dy = g.y1 - g.y0;
        const lenSq = dx * dx + dy * dy || 1;
        const gx = dx / lenSq;
        const gy = dy / lenSq;
        const gz = -(gx * g.x0 + gy * g.y0);
        gIdx = this.pushCurveTexel(gx, gy, gz, 0);
      } else {
        shaderFlags |= GlyphShaderFlags.GradientRadial;
        const invR = 1 / Math.max(g.radius ?? Math.hypot(g.x1 - g.x0, g.y1 - g.y0), 1e-6);
        gIdx = this.pushCurveTexel(g.x0 * invR, g.y0 * invR, invR, 0);
      }
      const c1 = g.color1;
      const c2 = g.color2;
      if (g.linearColors) {
        this.pushCurveTexel(c1.r, c1.g, c1.b, c1.a);
        this.pushCurveTexel(c2.r, c2.g, c2.b, c2.a);
      } else {
        // Convert sRGB stop colors to linear float RGB matching `slugicon.exe` (`0x1400beac0`)!
        this.pushCurveTexel(srgbToLinear(c1.r), srgbToLinear(c1.g), srgbToLinear(c1.b), c1.a);
        this.pushCurveTexel(srgbToLinear(c2.r), srgbToLinear(c2.g), srgbToLinear(c2.b), c2.a);
      }
      gradCurveX = gIdx % this.width;
      gradCurveY = (gIdx / this.width) | 0;
    }

    // 3. Optimize horizontal & vertical band counts INDEPENDENTLY (`sub_140007470` / `sub_140069f80`)
    const bounds: BoundingBox = { minX, minY, maxX, maxY };
    const spanX = Math.max(maxX - minX, 1e-6);
    const spanY = Math.max(maxY - minY, 1e-6);
    const epsX = Math.max(BAND_EPSILON, spanX * BAND_EPSILON);
    const epsY = Math.max(BAND_EPSILON, spanY * BAND_EPSILON);

    const bandCountY = selectOptimalBandCount(placed, minY, maxY, maxBands, 'y', epsY);
    const bandCountX = selectOptimalBandCount(placed, minX, maxX, maxBands, 'x', epsX);
    const bandScaleX = bandCountX / spanX;
    const bandScaleY = bandCountY / spanY;

    // 4. Populate & sort horizontal bands (descending hullMaxX) and vertical bands (descending hullMaxY)
    const hBands: PlacedCurve[][] = Array.from({ length: bandCountY }, () => []);
    const vBands: PlacedCurve[][] = Array.from({ length: bandCountX }, () => []);

    for (const pc of placed) {
      if (!pc.isHorizFlat) {
        const b0 = Math.max(0, Math.min(bandCountY - 1, Math.floor((pc.exactMinY - epsY - minY) * bandScaleY)));
        const b1 = Math.max(0, Math.min(bandCountY - 1, Math.floor((pc.exactMaxY + epsY - minY) * bandScaleY)));
        for (let b = b0; b <= b1; b++) hBands[b].push(pc);
      }
      if (!pc.isVertFlat) {
        const b0 = Math.max(0, Math.min(bandCountX - 1, Math.floor((pc.exactMinX - epsX - minX) * bandScaleX)));
        const b1 = Math.max(0, Math.min(bandCountX - 1, Math.floor((pc.exactMaxX + epsX - minX) * bandScaleX)));
        for (let b = b0; b <= b1; b++) vBands[b].push(pc);
      }
    }

    // Descending sort by CONTROL-POINT hull maxX / maxY (matches GPU early-out!)
    for (const band of hBands) band.sort((a, b) => b.hullMaxX - a.hullMaxX);
    for (const band of vBands) band.sort((a, b) => b.hullMaxY - a.hullMaxY);

    // 5. Pack band headers + per-axis contiguous-subarray deduplicated curve lists (`sub_1400080a0`, `sub_140001df0`)
    const totalHeaderSlots = bandCountY + bandCountX;
    const needGradPrefix = options.gradient ? 1 : 0;
    this.ensureBandRowSpace(needGradPrefix + totalHeaderSlots);

    if (needGradPrefix) {
      this.pushBandTexel(gradCurveX, gradCurveY);
    }

    const glyphBandIdx = this.currentBandIndex();
    const bandLocX = glyphBandIdx % this.width;
    const bandLocY = (glyphBandIdx / this.width) | 0;

    const headerStartIdx = this.currentBandIndex();
    for (let i = 0; i < totalHeaderSlots; i++) {
      this.pushBandTexel(0, 0);
    }

    const packAxisBands = (bands: PlacedCurve[][], headerBase: number): void => {
      const links = deduplicateBandsAxis(bands);
      const writtenOffsets = new Int32Array(bands.length).fill(-1);

      // Write all root (non-subsumed) bands first
      for (let b = 0; b < bands.length; b++) {
        if (bands[b].length === 0) {
          writtenOffsets[b] = 0;
          continue;
        }
        if (links[b].target === b) {
          this.ensureBandRowSpace(bands[b].length);
          const listStart = this.currentBandIndex();
          for (let j = 0; j < bands[b].length; j++) {
            this.pushBandTexel(bands[b][j].texX, bands[b][j].texY);
          }
          writtenOffsets[b] = listStart - glyphBandIdx;
        }
      }

      // Resolve target chains and write all header texels `(count, relOffset)`
      for (let b = 0; b < bands.length; b++) {
        const count = bands[b].length;
        let offset = 0;
        if (count > 0) {
          let cur = b;
          let extra = 0;
          while (links[cur].target !== cur) {
            extra += links[cur].subOffset;
            cur = links[cur].target;
          }
          offset = writtenOffsets[cur] + extra;
        }
        const tPos = (headerBase + b) * 2;
        this.bandTexels[tPos] = count & 0xffff;
        this.bandTexels[tPos + 1] = offset & 0xffff;
      }
    };

    packAxisBands(hBands, headerStartIdx);
    packAxisBands(vBands, headerStartIdx + bandCountY);

    // 6. Compute Terathon's exact optimal convex bounding polygon (3..6 verts + optimal triangulation code)
    const polyRes =
      polyVertexCount > 0
        ? computeOptimalBoundingPolygon(cleanContours, polyVertexCount, polyEdgeFactor)
        : { polygon: new Float32Array(0), triangulation: 1 };

    return {
      bounds,
      bandLocX,
      bandLocY,
      bandCountX,
      bandCountY,
      bandScaleX,
      bandScaleY,
      emOriginX,
      emOriginY,
      shaderFlags,
      polygon: polyRes.polygon,
      polygonTriangulation: polyRes.triangulation,
    };
  }

  /**
   * Compile a multi-layer `SLUG_MULTICOLOR` icon shape (`slugicon.exe` icon mode without `-pict`).
   * Packs each color layer's bands using a shared bounding box and shared band count, then emits the
   * exact `spirv/slug.frag` multicolor layer header `[layerCount, 0] + layerCount * [(bandLoc), (linRG, linBA)]`
   * in `bandTexture` with sRGB->linear byte quantization matching `slugicon.exe` `0x1400be8c0`.
   */
  addMulticolorShape(
    layers: MulticolorLayerInput[],
    options: CompileShapeOptions = {}
  ): SlugShapeData {
    if (layers.length === 0) {
      return {
        bounds: { minX: 0, minY: 0, maxX: 0, maxY: 0 },
        bandLocX: 0, bandLocY: 0, bandCountX: 0, bandCountY: 0,
        bandScaleX: 0, bandScaleY: 0, shaderFlags: 0, polygon: new Float32Array(0),
      };
    }
    if (layers.length === 1) {
      return this.addShape(layers[0].contours, options);
    }

    const maxBands = Math.max(1, Math.min(32, options.maxBands ?? 32));
    const useTightPoly = options.tightPolygon ?? true;
    const polyVertexCount = useTightPoly ? (options.polyVertexCount ?? 4) : 0;
    const polyEdgeFactor = options.polyEdgeFactor ?? 1.0;

    let allLinear = !options.disableLinearFastPath;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    const allCleanContours: QuadraticCurve[][] = [];
    const layerCleaned: QuadraticCurve[][][] = [];

    for (const layer of layers) {
      const cleanedLayer: QuadraticCurve[][] = [];
      for (const contour of layer.contours) {
        const segs: QuadraticCurve[] = [];
        for (const c of contour.curves) {
          const dx13 = c.x3 - c.x1, dy13 = c.y3 - c.y1;
          const dx12 = c.x2 - c.x1, dy12 = c.y2 - c.y1;
          const dx23 = c.x3 - c.x2, dy23 = c.y3 - c.y2;
          if (Math.hypot(dx12, dy12) < FLAT_EPSILON && Math.hypot(dx23, dy23) < FLAT_EPSILON) continue;
          const cross = Math.abs(dx12 * dy13 - dy12 * dx13);
          const chordLen = Math.hypot(dx13, dy13);
          const isLine =
            c.isLine ||
            (c.x2 === c.x3 && c.y2 === c.y3) ||
            (c.x2 === c.x1 && c.y2 === c.y1) ||
            cross <= FLAT_EPSILON * Math.max(1, chordLen);
          if (!isLine) allLinear = false;
          const clean: QuadraticCurve = isLine
            ? { x1: c.x1, y1: c.y1, x2: c.x3, y2: c.y3, x3: c.x3, y3: c.y3, isLine: true }
            : { x1: c.x1, y1: c.y1, x2: c.x2, y2: c.y2, x3: c.x3, y3: c.y3, isLine: false };
          segs.push(clean);
          const [exMinX, exMaxX] = isLine
            ? [Math.min(clean.x1, clean.x3), Math.max(clean.x1, clean.x3)]
            : quadAxisBounds(clean.x1, clean.x2, clean.x3);
          const [exMinY, exMaxY] = isLine
            ? [Math.min(clean.y1, clean.y3), Math.max(clean.y1, clean.y3)]
            : quadAxisBounds(clean.y1, clean.y2, clean.y3);
          if (exMinX < minX) minX = exMinX;
          if (exMaxX > maxX) maxX = exMaxX;
          if (exMinY < minY) minY = exMinY;
          if (exMaxY > maxY) maxY = exMaxY;
        }
        if (segs.length > 0) {
          cleanedLayer.push(segs);
          allCleanContours.push(segs);
        }
      }
      layerCleaned.push(cleanedLayer);
    }

    if (allCleanContours.length === 0 || !Number.isFinite(minX)) {
      return {
        bounds: { minX: 0, minY: 0, maxX: 0, maxY: 0 },
        bandLocX: 0, bandLocY: 0, bandCountX: 0, bandCountY: 0,
        bandScaleX: 0, bandScaleY: 0, shaderFlags: 0, polygon: new Float32Array(0),
      };
    }

    const bounds: BoundingBox = { minX, minY, maxX, maxY };
    const spanX = Math.max(maxX - minX, 1e-6);
    const spanY = Math.max(maxY - minY, 1e-6);
    const epsX = Math.max(BAND_EPSILON, spanX * BAND_EPSILON);
    const epsY = Math.max(BAND_EPSILON, spanY * BAND_EPSILON);

    const layerPlaced: PlacedCurve[][] = [];
    const allPlaced: PlacedCurve[] = [];

    for (const cleanedLayer of layerCleaned) {
      const placed: PlacedCurve[] = [];
      let prevP3x = 65536.0;
      let prevP3y = 65536.0;
      for (const segs of cleanedLayer) {
        for (const c of segs) {
          let texX: number;
          let texY: number;
          if (allLinear) {
            const idx = this.pushCurveTexel(c.x1, c.y1, c.x3, c.y3);
            texX = idx % this.width;
            texY = (idx / this.width) | 0;
          } else {
            const curTotal = this.currentCurveIndex();
            const curCol = curTotal % this.width;
            if (c.x1 === prevP3x && c.y1 === prevP3y && curTotal > 0 && curCol > 0) {
              const shareIdx = curTotal - 1;
              const baseF = shareIdx * 4;
              this.curveTexels[baseF + 0] = c.x1;
              this.curveTexels[baseF + 1] = c.y1;
              this.curveTexels[baseF + 2] = c.x2;
              this.curveTexels[baseF + 3] = c.y2;
              this.pushCurveTexel(c.x3, c.y3, 0, 0);
              texX = shareIdx % this.width;
              texY = (shareIdx / this.width) | 0;
            } else {
              this.ensureCurveRowSpace(2);
              const idx = this.pushCurveTexel(c.x1, c.y1, c.x2, c.y2);
              this.pushCurveTexel(c.x3, c.y3, 0, 0);
              texX = idx % this.width;
              texY = (idx / this.width) | 0;
            }
            prevP3x = c.x3;
            prevP3y = c.y3;
          }
          const [exMinX, exMaxX] = c.isLine
            ? [Math.min(c.x1, c.x3), Math.max(c.x1, c.x3)]
            : quadAxisBounds(c.x1, c.x2, c.x3);
          const [exMinY, exMaxY] = c.isLine
            ? [Math.min(c.y1, c.y3), Math.max(c.y1, c.y3)]
            : quadAxisBounds(c.y1, c.y2, c.y3);
          const hMinX = Math.min(c.x1, c.x2, c.x3);
          const hMaxX = Math.max(c.x1, c.x2, c.x3);
          const hMinY = Math.min(c.y1, c.y2, c.y3);
          const hMaxY = Math.max(c.y1, c.y2, c.y3);
          const pc: PlacedCurve = {
            texX, texY,
            exactMinX: exMinX, exactMaxX: exMaxX,
            exactMinY: exMinY, exactMaxY: exMaxY,
            hullMinX: hMinX, hullMaxX: hMaxX,
            hullMinY: hMinY, hullMaxY: hMaxY,
            isHorizFlat: hMinY === hMaxY || Math.abs(hMaxY - hMinY) <= FLAT_EPSILON,
            isVertFlat: hMinX === hMaxX || Math.abs(hMaxX - hMinX) <= FLAT_EPSILON,
          };
          placed.push(pc);
          allPlaced.push(pc);
        }
      }
      layerPlaced.push(placed);
    }

    const bandCountY = selectOptimalBandCount(allPlaced, minY, maxY, maxBands, 'y', epsY);
    const bandCountX = selectOptimalBandCount(allPlaced, minX, maxX, maxBands, 'x', epsX);
    const bandScaleX = bandCountX / spanX;
    const bandScaleY = bandCountY / spanY;

    const layerBandLocs: Array<[number, number]> = [];
    for (let li = 0; li < layerPlaced.length; li++) {
      const placed = layerPlaced[li];
      const hBands: PlacedCurve[][] = Array.from({ length: bandCountY }, () => []);
      const vBands: PlacedCurve[][] = Array.from({ length: bandCountX }, () => []);
      for (const pc of placed) {
        if (!pc.isHorizFlat) {
          const b0 = Math.max(0, Math.min(bandCountY - 1, Math.floor((pc.exactMinY - epsY - minY) * bandScaleY)));
          const b1 = Math.max(0, Math.min(bandCountY - 1, Math.floor((pc.exactMaxY + epsY - minY) * bandScaleY)));
          for (let b = b0; b <= b1; b++) hBands[b].push(pc);
        }
        if (!pc.isVertFlat) {
          const b0 = Math.max(0, Math.min(bandCountX - 1, Math.floor((pc.exactMinX - epsX - minX) * bandScaleX)));
          const b1 = Math.max(0, Math.min(bandCountX - 1, Math.floor((pc.exactMaxX + epsX - minX) * bandScaleX)));
          for (let b = b0; b <= b1; b++) vBands[b].push(pc);
        }
      }
      for (const band of hBands) band.sort((a, b) => b.hullMaxX - a.hullMaxX);
      for (const band of vBands) band.sort((a, b) => b.hullMaxY - a.hullMaxY);

      const totalHeaderSlots = bandCountY + bandCountX;
      this.ensureBandRowSpace(totalHeaderSlots);
      const glyphBandIdx = this.currentBandIndex();
      layerBandLocs.push([glyphBandIdx % this.width, (glyphBandIdx / this.width) | 0]);
      const headerStartIdx = glyphBandIdx;
      for (let i = 0; i < totalHeaderSlots; i++) this.pushBandTexel(0, 0);

      const packAxis = (bands: PlacedCurve[][], headerBase: number) => {
        const links = deduplicateBandsAxis(bands);
        const writtenOffsets = new Int32Array(bands.length).fill(-1);
        for (let b = 0; b < bands.length; b++) {
          if (bands[b].length === 0) { writtenOffsets[b] = 0; continue; }
          if (links[b].target === b) {
            this.ensureBandRowSpace(bands[b].length);
            const listStart = this.currentBandIndex();
            for (let j = 0; j < bands[b].length; j++) {
              this.pushBandTexel(bands[b][j].texX, bands[b][j].texY);
            }
            writtenOffsets[b] = listStart - glyphBandIdx;
          }
        }
        for (let b = 0; b < bands.length; b++) {
          const count = bands[b].length;
          let offset = 0;
          if (count > 0) {
            let cur = b, extra = 0;
            while (links[cur].target !== cur) { extra += links[cur].subOffset; cur = links[cur].target; }
            offset = writtenOffsets[cur] + extra;
          }
          const tPos = (headerBase + b) * 2;
          this.bandTexels[tPos] = count & 0xffff;
          this.bandTexels[tPos + 1] = offset & 0xffff;
        }
      };
      packAxis(hBands, headerStartIdx);
      packAxis(vBands, headerStartIdx + bandCountY);
    }

    const headerLen = 1 + layers.length * 2;
    this.ensureBandRowSpace(headerLen);
    const colorHeaderIdx = this.currentBandIndex();
    const colorBandLocX = colorHeaderIdx % this.width;
    const colorBandLocY = (colorHeaderIdx / this.width) | 0;
    this.pushBandTexel(layers.length, 0);
    for (let li = 0; li < layers.length; li++) {
      const l = layers[li];
      const [lx, ly] = layerBandLocs[li];
      const linR = Math.max(0, Math.min(255, Math.floor(srgbToLinear(l.r) * 255 + 0.5)));
      const linG = Math.max(0, Math.min(255, Math.floor(srgbToLinear(l.g) * 255 + 0.5)));
      const linB = Math.max(0, Math.min(255, Math.floor(srgbToLinear(l.b) * 255 + 0.5)));
      this.pushBandTexel(lx, ly);
      this.pushBandTexel((linG << 8) | linR, linB);
    }

    const polyRes =
      polyVertexCount > 0
        ? computeOptimalBoundingPolygon(allCleanContours, polyVertexCount, polyEdgeFactor)
        : { polygon: new Float32Array(0), triangulation: 1 };

    let shaderFlags = 0;
    if (allLinear) shaderFlags |= GlyphShaderFlags.Linear;
    if (options.evenOdd) shaderFlags |= GlyphShaderFlags.EvenOdd;

    return {
      bounds,
      bandLocX: layerBandLocs[0][0],
      bandLocY: layerBandLocs[0][1],
      bandCountX,
      bandCountY,
      bandScaleX,
      bandScaleY,
      shaderFlags,
      isMulticolor: true,
      colorBandLocX,
      colorBandLocY,
      polygon: polyRes.polygon,
      polygonTriangulation: polyRes.triangulation,
    };
  }

  /**
   * Bake Terathon's precompiled 1×1 unit `[0,1]×[0,1]` bar glyph used by `.slug` font
   * `'UNDR'` and `'STRK'` properties (`SlugVulkan.exe` `BuildBarGeometry`).
   */
  addUnitBarShape(): { bandLocX: number; bandLocY: number } {
    const unitBar: Contour = {
      curves: [
        { x1: 0, y1: 0, x2: 1, y2: 0, x3: 1, y3: 0, isLine: true },
        { x1: 1, y1: 0, x2: 1, y2: 1, x3: 1, y3: 1, isLine: true },
        { x1: 1, y1: 1, x2: 0, y2: 1, x3: 0, y3: 1, isLine: true },
        { x1: 0, y1: 1, x2: 0, y2: 0, x3: 0, y3: 0, isLine: true },
      ],
    };
    const shape = this.addShape([unitBar], {
      maxBands: 1,
      tightPolygon: false,
      disableLinearFastPath: true,
      dedupCurves: false,
    });
    return { bandLocX: shape.bandLocX, bandLocY: shape.bandLocY };
  }

  /**
   * Finalize and build the packed WebGPU texture buffers.
   */
  buildTextures(): SlugTextureData {
    const curveCount = Math.max(1, this.currentCurveIndex());
    const bandCount = Math.max(1, this.currentBandIndex());

    const curveHeight = Math.ceil(curveCount / this.width);
    const curveWidth = curveHeight === 1 ? curveCount : this.width;
    const totalCurveTexels = curveWidth * curveHeight;

    const bandHeight = Math.ceil(bandCount / this.width);
    const bandWidth = bandHeight === 1 ? bandCount : this.width;
    const totalBandTexels = bandWidth * bandHeight;

    let curveData: Uint16Array | Float32Array;
    if (this.curveFormat === 'rgba16float') {
      const arr = new Uint16Array(totalCurveTexels * 4);
      const len = this.curveTexels.length;
      for (let i = 0; i < len; i++) {
        arr[i] = float32ToFloat16(this.curveTexels[i]);
      }
      curveData = arr;
    } else {
      const arr = new Float32Array(totalCurveTexels * 4);
      arr.set(this.curveTexels);
      curveData = arr;
    }

    const bandData = new Uint16Array(totalBandTexels * 2);
    bandData.set(this.bandTexels);

    return {
      curveFormat: this.curveFormat,
      curveWidth,
      curveHeight,
      curveData,
      bandWidth,
      bandHeight,
      bandData,
    };
  }
}
