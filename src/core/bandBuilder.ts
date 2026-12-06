/**
 * OpenSlug Curve & Band Texture Compiler.
 *
 * Implements the exact optimization strategies reverse-engineered from `slugfont.exe` and `slugicon.exe`:
 * - Exact quadratic Bézier extremum bounds for AABB & band overlap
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
  float32ToFloat16,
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

const BAND_EPSILON = 1 / 1024; // 0x1400b641c / 0x1400a84c8
const FLAT_EPSILON = 1e-6;
const FLAT_EPSILON_SQ = FLAT_EPSILON * FLAT_EPSILON;
const BAND_SCHEDULE = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32] as const;

const _f32Scratch = new Float32Array(1);
const _u32Scratch = new Uint32Array(_f32Scratch.buffer);
const _EMPTY_F32 = new Float32Array(0);

function f32Bits(v: number): number {
  _f32Scratch[0] = v;
  return _u32Scratch[0];
}

function ror32(v: number, r: number): number {
  return ((v >>> r) | (v << (32 - r))) >>> 0;
}

// ============================================================================
// Reusable module-level SoA scratch buffers (synchronous, non-reentrant)
// Eliminates per-curve PlacedCurve/tuple allocations and per-band JS array sorts.
// ============================================================================

let _pcCap = 256;
let _pcTexLoc = new Uint32Array(_pcCap);     // (texY << 16) | texX
let _pcExMinX = new Float64Array(_pcCap);
let _pcExMaxX = new Float64Array(_pcCap);
let _pcExMinY = new Float64Array(_pcCap);
let _pcExMaxY = new Float64Array(_pcCap);
let _pcHullMaxX = new Float64Array(_pcCap);
let _pcHullMaxY = new Float64Array(_pcCap);
let _pcFlags = new Uint8Array(_pcCap);       // bit 0: isHorizFlat, bit 1: isVertFlat
let _pcX1 = new Float64Array(_pcCap);
let _pcY1 = new Float64Array(_pcCap);
let _pcX2 = new Float64Array(_pcCap);
let _pcY2 = new Float64Array(_pcCap);
let _pcX3 = new Float64Array(_pcCap);
let _pcY3 = new Float64Array(_pcCap);
let _pcContourEnd = new Uint8Array(_pcCap);  // 1 if last curve in its contour

// Scratch for selectOptimalBandCount & stable index sorting
let _scMin = new Float64Array(_pcCap);
let _scMax = new Float64Array(_pcCap);
let _sortIdx = new Int32Array(_pcCap);
let _sortTmp = new Int32Array(_pcCap);
let _b0Arr = new Uint8Array(_pcCap);
let _b1Arr = new Uint8Array(_pcCap);

function ensurePlacedCap(need: number): void {
  if (need <= _pcCap) return;
  let next = _pcCap * 2;
  while (next < need) next *= 2;
  const growU32 = (a: Uint32Array) => { const b = new Uint32Array(next); b.set(a); return b; };
  const growF64 = (a: Float64Array) => { const b = new Float64Array(next); b.set(a); return b; };
  const growU8 = (a: Uint8Array) => { const b = new Uint8Array(next); b.set(a); return b; };
  _pcTexLoc = growU32(_pcTexLoc);
  _pcExMinX = growF64(_pcExMinX);
  _pcExMaxX = growF64(_pcExMaxX);
  _pcExMinY = growF64(_pcExMinY);
  _pcExMaxY = growF64(_pcExMaxY);
  _pcHullMaxX = growF64(_pcHullMaxX);
  _pcHullMaxY = growF64(_pcHullMaxY);
  _pcFlags = growU8(_pcFlags);
  _pcX1 = growF64(_pcX1);
  _pcY1 = growF64(_pcY1);
  _pcX2 = growF64(_pcX2);
  _pcY2 = growF64(_pcY2);
  _pcX3 = growF64(_pcX3);
  _pcY3 = growF64(_pcY3);
  _pcContourEnd = growU8(_pcContourEnd);
  _scMin = new Float64Array(next);
  _scMax = new Float64Array(next);
  _sortIdx = new Int32Array(next);
  _sortTmp = new Int32Array(next);
  _b0Arr = new Uint8Array(next);
  _b1Arr = new Uint8Array(next);
  _pcCap = next;
}

// Flat scratch for packed band curve lists (up to 32 bands per axis)
let _flatBandCap = 1024;
let _flatBandLocs = new Uint32Array(_flatBandCap);
const _bandDiff = new Int32Array(33);
const _bandOff = new Int32Array(32);
const _bandLen = new Int32Array(32);
const _bandCur = new Int32Array(32);
const _dedupTarget = new Int32Array(32);
const _dedupSubOff = new Int32Array(32);
const _writtenOffsets = new Int32Array(32);

function ensureFlatBandCap(need: number): void {
  if (need <= _flatBandCap) return;
  let next = _flatBandCap * 2;
  while (next < need) next *= 2;
  _flatBandLocs = new Uint32Array(next);
  _flatBandCap = next;
}

/**
 * Stable descending sort of indices `order[0..count-1]` by `keys[idx]`.
 * Uses zero-allocation insertion sort for small shapes (`count <= 28`) and
 * bottom-up stable merge sort for larger shapes — preserves exact ES2019 stable tie order!
 */
function stableSortDescIndices(order: Int32Array, count: number, keys: Float64Array): void {
  for (let i = 0; i < count; i++) order[i] = i;
  if (count <= 1) return;

  if (count <= 28) {
    for (let i = 1; i < count; i++) {
      const idx = order[i];
      const key = keys[idx];
      let j = i - 1;
      while (j >= 0 && keys[order[j]] < key) {
        order[j + 1] = order[j];
        j--;
      }
      order[j + 1] = idx;
    }
    return;
  }

  // Insertion sort runs of 16, then bottom-up stable merge
  const RUN = 16;
  for (let start = 0; start < count; start += RUN) {
    const end = start + RUN < count ? start + RUN : count;
    for (let i = start + 1; i < end; i++) {
      const idx = order[i];
      const key = keys[idx];
      let j = i - 1;
      while (j >= start && keys[order[j]] < key) {
        order[j + 1] = order[j];
        j--;
      }
      order[j + 1] = idx;
    }
  }

  let src: Int32Array = order;
  let dst: Int32Array = _sortTmp;
  for (let width = RUN; width < count; width <<= 1) {
    const step = width << 1;
    for (let left = 0; left < count; left += step) {
      const mid = left + width < count ? left + width : count;
      const right = left + step < count ? left + step : count;
      let i = left;
      let j = mid;
      let k = left;
      while (i < mid && j < right) {
        // `>=` preserves stability (left element wins ties)
        if (keys[src[i]] >= keys[src[j]]) {
          dst[k++] = src[i++];
        } else {
          dst[k++] = src[j++];
        }
      }
      while (i < mid) dst[k++] = src[i++];
      while (j < right) dst[k++] = src[j++];
    }
    const tmp = src;
    src = dst;
    dst = tmp;
  }
  if (src !== order) {
    order.set(src.subarray(0, count), 0);
  }
}

/**
 * Choose optimal band count independently along one axis by minimizing the worst-case curve count
 * in any single band across Terathon's schedule `{1..8, 10, 12, 14, 16, 20, 24, 28, 32}`
 * (`slugfont.exe` `sub_140007470` / `slugicon.exe` `sub_140069f80`).
 *
 * Uses O(1) difference-array range increments (`diff[b0]++; diff[b1+1]--`) and pre-filtered
 * shifted intervals to reduce work from O(16 * P * avgBandSpan) to O(16 * P_active).
 */
function selectOptimalBandCountSoA(
  start: number,
  count: number,
  minC: number,
  maxC: number,
  maxBands: number,
  isY: boolean,
  eps: number
): number {
  const span = maxC - minC;
  if (!(span > 1e-9) || count <= 1 || maxBands <= 1) return 1;

  const flatMask = isY ? 1 : 2;
  const exMin = isY ? _pcExMinY : _pcExMinX;
  const exMax = isY ? _pcExMaxY : _pcExMaxX;
  const flags = _pcFlags;

  let active = 0;
  const end = start + count;
  for (let i = start; i < end; i++) {
    if (flags[i] & flatMask) continue;
    _scMin[active] = exMin[i] - eps - minC;
    _scMax[active] = exMax[i] + eps - minC;
    active++;
  }
  if (active <= 1) return 1;

  let bestCount = 1;
  let bestMax = active; // n = 1 always puts all `active` non-flat curves in band 0
  const diff = _bandDiff;

  for (let si = 1; si < BAND_SCHEDULE.length; si++) {
    const n = BAND_SCHEDULE[si];
    if (n > maxBands) break;

    diff.fill(0, 0, n + 1);
    const bandStep = span / n;
    const nMinus1 = n - 1;

    for (let i = 0; i < active; i++) {
      const f0 = _scMin[i] / bandStep;
      const f1 = _scMax[i] / bandStep;
      const b0 = f0 <= 0 ? 0 : (f0 >= nMinus1 ? nMinus1 : f0 | 0);
      const b1 = f1 <= 0 ? 0 : (f1 >= nMinus1 ? nMinus1 : f1 | 0);
      diff[b0]++;
      diff[b1 + 1]--;
    }

    let maxInBand = 0;
    let cur = 0;
    for (let b = 0; b < n; b++) {
      cur += diff[b];
      if (cur > maxInBand) maxInBand = cur;
    }
    // Strict '<' keeps the smallest band count on ties (matching Terathon!)
    if (maxInBand < bestMax) {
      bestMax = maxInBand;
      bestCount = n;
      if (bestMax <= 1) break;
    }
  }
  return bestCount;
}

/**
 * Per-shape contiguous-subarray band deduplication (`slugfont.exe` `sub_1400080a0`)
 * operating directly on flat packed `Uint32Array` band lists (`texLoc = (texY << 16) | texX`).
 * Writes results into `_dedupTarget[0..bandCount-1]` and `_dedupSubOff[0..bandCount-1]`.
 */
function deduplicateFlatBandsAxis(
  bandCount: number,
  locs: Uint32Array,
  offs: Int32Array,
  lens: Int32Array
): void {
  for (let i = 0; i < bandCount; i++) {
    _dedupTarget[i] = i;
    _dedupSubOff[i] = 0;
  }

  for (let b = 0; b < bandCount; b++) {
    const lenB = lens[b];
    if (lenB === 0) continue;
    const offB = offs[b];
    const firstB = locs[offB];
    const lastB = locs[offB + lenB - 1];
    const lastOff = lenB - 1;

    let foundTarget = -1;
    let foundOff = 0;

    // 1. Search earlier bands k < b with lenK >= lenB
    for (let k = 0; k < b && foundTarget < 0; k++) {
      const lenK = lens[k];
      if (lenK < lenB) continue;
      const offK = offs[k];
      if (lenK === lenB) {
        if (locs[offK] !== firstB || locs[offK + lastOff] !== lastB) continue;
        let match = true;
        for (let j = 1; j < lastOff; j++) {
          if (locs[offK + j] !== locs[offB + j]) { match = false; break; }
        }
        if (match) { foundTarget = k; foundOff = 0; break; }
      } else {
        const maxS = lenK - lenB;
        for (let s = 0; s <= maxS; s++) {
          const base = offK + s;
          if (locs[base] !== firstB || locs[base + lastOff] !== lastB) continue;
          let match = true;
          for (let j = 1; j < lastOff; j++) {
            if (locs[base + j] !== locs[offB + j]) {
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
    }

    // 2. Search later bands k > b with STRICTLY longer lenK > lenB (prevents cycles!)
    for (let k = b + 1; k < bandCount && foundTarget < 0; k++) {
      const lenK = lens[k];
      if (lenK <= lenB) continue;
      const offK = offs[k];
      const maxS = lenK - lenB;
      for (let s = 0; s <= maxS; s++) {
        const base = offK + s;
        if (locs[base] !== firstB || locs[base + lastOff] !== lastB) continue;
        let match = true;
        for (let j = 1; j < lastOff; j++) {
          if (locs[base + j] !== locs[offB + j]) {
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
      _dedupTarget[b] = foundTarget;
      _dedupSubOff[b] = foundOff;
    }
  }
}

/**
 * Stateful builder that packs multiple glyphs/shapes (and optional direct-stroke curve sequences)
 * into a single shared pair of curve + band textures (4096-wide rows, exact Slug 7.6 memory layout).
 */
export class SlugTextureAtlasBuilder {
  private readonly curveFormat: CurveTextureFormat;
  private readonly isF16: boolean;
  private readonly width = SLUG_BAND_TEXTURE_WIDTH;

  // Growable typed-array backing stores (zero boxed JS number[] pushes & zero final fp16 conversion pass!)
  private curveU16: Uint16Array;
  private curveF32: Float32Array;
  private curveTexelCount = 0;
  private curveCapTexels: number;

  private bandU16: Uint16Array;
  private bandTexelCount = 0;
  private bandCapTexels: number;

  // Global 16384-bucket flat chained hash table for cross-glyph curve deduplication (`sub_140001aa0`).
  // Larger table size preserves exact dedup semantics (every unique curve still maps to its first texel)
  // while cutting chain length ~32× on large fonts (4000+ glyphs / 100k+ curves).
  private readonly hashHead = new Int32Array(16384).fill(-1);
  private dedupCount = 0;
  private dedupCap = 4096;
  private dedupNext: Int32Array;
  private dedupLoc: Uint32Array;
  private dedupK1: Uint32Array;
  private dedupK2: Uint32Array;
  private dedupK3: Uint32Array;
  private dedupF32: Float32Array;

  constructor(curveFormat: CurveTextureFormat = 'rgba16float') {
    this.curveFormat = curveFormat;
    this.isF16 = curveFormat === 'rgba16float';
    this.curveCapTexels = 4096;
    this.curveU16 = this.isF16 ? new Uint16Array(this.curveCapTexels * 4) : new Uint16Array(0);
    this.curveF32 = this.isF16 ? new Float32Array(0) : new Float32Array(this.curveCapTexels * 4);
    this.bandCapTexels = 4096;
    this.bandU16 = new Uint16Array(this.bandCapTexels * 2);

    this.dedupNext = new Int32Array(this.dedupCap);
    this.dedupLoc = new Uint32Array(this.dedupCap);
    this.dedupK1 = this.isF16 ? new Uint32Array(this.dedupCap) : new Uint32Array(0);
    this.dedupK2 = this.isF16 ? new Uint32Array(this.dedupCap) : new Uint32Array(0);
    this.dedupK3 = this.isF16 ? new Uint32Array(this.dedupCap) : new Uint32Array(0);
    this.dedupF32 = this.isF16 ? new Float32Array(0) : new Float32Array(this.dedupCap * 6);
  }

  /** Reset cross-shape curve hash table (e.g. before compiling a separate outline glyph pass). */
  resetCurveDedupCache(): void {
    this.hashHead.fill(-1);
    this.dedupCount = 0;
  }

  private ensureCurveCapacity(extraTexels: number): void {
    const need = this.curveTexelCount + extraTexels;
    if (need <= this.curveCapTexels) return;
    let next = this.curveCapTexels * 2;
    while (next < need) next *= 2;
    if (this.isF16) {
      const grown = new Uint16Array(next * 4);
      grown.set(this.curveU16.subarray(0, this.curveTexelCount * 4));
      this.curveU16 = grown;
    } else {
      const grown = new Float32Array(next * 4);
      grown.set(this.curveF32.subarray(0, this.curveTexelCount * 4));
      this.curveF32 = grown;
    }
    this.curveCapTexels = next;
  }

  private ensureBandCapacity(extraTexels: number): void {
    const need = this.bandTexelCount + extraTexels;
    if (need <= this.bandCapTexels) return;
    let next = this.bandCapTexels * 2;
    while (next < need) next *= 2;
    const grown = new Uint16Array(next * 2);
    grown.set(this.bandU16.subarray(0, this.bandTexelCount * 2));
    this.bandU16 = grown;
    this.bandCapTexels = next;
  }

  private growDedupTable(): void {
    const next = this.dedupCap * 2;
    const nextNext = new Int32Array(next); nextNext.set(this.dedupNext); this.dedupNext = nextNext;
    const nextLoc = new Uint32Array(next); nextLoc.set(this.dedupLoc); this.dedupLoc = nextLoc;
    if (this.isF16) {
      const k1 = new Uint32Array(next); k1.set(this.dedupK1); this.dedupK1 = k1;
      const k2 = new Uint32Array(next); k2.set(this.dedupK2); this.dedupK2 = k2;
      const k3 = new Uint32Array(next); k3.set(this.dedupK3); this.dedupK3 = k3;
    } else {
      const f = new Float32Array(next * 6); f.set(this.dedupF32); this.dedupF32 = f;
    }
    this.dedupCap = next;
  }

  private pushCurveTexelFloat(x: number, y: number, z: number, w: number): number {
    const idx = this.curveTexelCount;
    if (idx >= this.curveCapTexels) this.ensureCurveCapacity(1);
    const base = idx * 4;
    if (this.isF16) {
      const arr = this.curveU16;
      arr[base] = float32ToFloat16(x);
      arr[base + 1] = float32ToFloat16(y);
      arr[base + 2] = float32ToFloat16(z);
      arr[base + 3] = float32ToFloat16(w);
    } else {
      const arr = this.curveF32;
      arr[base] = x;
      arr[base + 1] = y;
      arr[base + 2] = z;
      arr[base + 3] = w;
    }
    this.curveTexelCount = idx + 1;
    return idx;
  }

  private pushCurveTexelF16(h0: number, h1: number, h2: number, h3: number): number {
    const idx = this.curveTexelCount;
    if (idx >= this.curveCapTexels) this.ensureCurveCapacity(1);
    const base = idx * 4;
    const arr = this.curveU16;
    arr[base] = h0;
    arr[base + 1] = h1;
    arr[base + 2] = h2;
    arr[base + 3] = h3;
    this.curveTexelCount = idx + 1;
    return idx;
  }

  private pushBandTexel(x: number, y: number): number {
    const idx = this.bandTexelCount;
    if (idx >= this.bandCapTexels) this.ensureBandCapacity(1);
    const base = idx * 2;
    this.bandU16[base] = x & 0xffff;
    this.bandU16[base + 1] = y & 0xffff;
    this.bandTexelCount = idx + 1;
    return idx;
  }

  /**
   * Ensure `count` contiguous curve texels fit on the current 4096-wide row so
   * `int2(curveLoc.x + k, curveLoc.y)` NEVER crosses a row boundary!
   */
  private ensureCurveRowSpace(count: number): void {
    const col = this.curveTexelCount & (this.width - 1);
    if (col + count > this.width) {
      const pad = this.width - col;
      this.ensureCurveCapacity(pad + count);
      // Newly grown typed arrays are already zero-initialized; advance cursor past row padding.
      this.curveTexelCount += pad;
    } else {
      this.ensureCurveCapacity(count);
    }
  }

  /**
   * Ensure `count` contiguous band texels fit on the current 4096-wide row so
   * `int2(glyphLoc.x + bandIndex, glyphLoc.y)` and `int2(hbandLoc.x + curveIndex, hbandLoc.y)`
   * NEVER cross a row boundary!
   */
  private ensureBandRowSpace(count: number): void {
    const col = this.bandTexelCount & (this.width - 1);
    if (col + count > this.width) {
      const pad = this.width - col;
      this.ensureBandCapacity(pad + count);
      this.bandTexelCount += pad;
    } else {
      this.ensureBandCapacity(count);
    }
  }

  /**
   * Populate flat band lists for one axis (pre-sorted stably by descending hullMax),
   * run contiguous-subarray deduplication, write root band lists & patch header texels.
   */
  private packAxisBandsSoA(
    placedStart: number,
    placedCount: number,
    bandCount: number,
    minC: number,
    eps: number,
    bandScale: number,
    isY: boolean,
    headerBase: number,
    glyphBandIdx: number
  ): void {
    const flatMask = isY ? 1 : 2;
    const exMin = isY ? _pcExMinY : _pcExMinX;
    const exMax = isY ? _pcExMaxY : _pcExMaxX;
    const sortKeys = isY ? _pcHullMaxX : _pcHullMaxY;
    const flags = _pcFlags;
    const texLocs = _pcTexLoc;
    const maxBand = bandCount - 1;

    _bandLen.fill(0, 0, bandCount);
    let totalEntries = 0;

    // Pass 1: compute band intervals [b0, b1] for each placed curve and count band sizes
    for (let i = 0; i < placedCount; i++) {
      const pi = placedStart + i;
      if (flags[pi] & flatMask) {
        _b0Arr[i] = 255;
        continue;
      }
      let b0 = Math.floor((exMin[pi] - eps - minC) * bandScale);
      let b1 = Math.floor((exMax[pi] + eps - minC) * bandScale);
      if (b0 < 0) b0 = 0;
      else if (b0 > maxBand) b0 = maxBand;
      if (b1 < 0) b1 = 0;
      else if (b1 > maxBand) b1 = maxBand;
      _b0Arr[i] = b0;
      _b1Arr[i] = b1;
      for (let b = b0; b <= b1; b++) _bandLen[b]++;
      totalEntries += b1 - b0 + 1;
    }

    // Prefix sum band offsets into flat buffer
    let runOff = 0;
    for (let b = 0; b < bandCount; b++) {
      _bandOff[b] = runOff;
      _bandCur[b] = runOff;
      runOff += _bandLen[b];
    }
    ensureFlatBandCap(totalEntries);
    const flat = _flatBandLocs;

    // Pass 2: stably sort curve indices ONCE by descending hullMax (exact equivalence to per-band sort!)
    // For placedStart > 0 (multicolor layers), populate relative keys in `_scMin` so indices stay 0..placedCount-1.
    let keyArr = sortKeys;
    if (placedStart > 0) {
      for (let i = 0; i < placedCount; i++) _scMin[i] = sortKeys[placedStart + i];
      keyArr = _scMin;
    }
    stableSortDescIndices(_sortIdx, placedCount, keyArr);

    for (let oi = 0; oi < placedCount; oi++) {
      const i = _sortIdx[oi];
      const b0 = _b0Arr[i];
      if (b0 === 255) continue;
      const b1 = _b1Arr[i];
      const loc = texLocs[placedStart + i];
      for (let b = b0; b <= b1; b++) {
        flat[_bandCur[b]++] = loc;
      }
    }

    // Pass 3: contiguous-subarray deduplication + emit root band lists + patch headers
    deduplicateFlatBandsAxis(bandCount, flat, _bandOff, _bandLen);
    _writtenOffsets.fill(-1, 0, bandCount);

    for (let b = 0; b < bandCount; b++) {
      const lenB = _bandLen[b];
      if (lenB === 0) {
        _writtenOffsets[b] = 0;
        continue;
      }
      if (_dedupTarget[b] === b) {
        this.ensureBandRowSpace(lenB);
        const listStart = this.bandTexelCount;
        const offB = _bandOff[b];
        let dst = listStart * 2;
        const u16 = this.bandU16;
        for (let j = 0; j < lenB; j++) {
          const loc = flat[offB + j];
          u16[dst++] = loc & 0xffff;
          u16[dst++] = loc >>> 16;
        }
        this.bandTexelCount = listStart + lenB;
        _writtenOffsets[b] = listStart - glyphBandIdx;
      }
    }

    const u16 = this.bandU16;
    for (let b = 0; b < bandCount; b++) {
      const count = _bandLen[b];
      let offset = 0;
      if (count > 0) {
        let cur = b;
        let extra = 0;
        while (_dedupTarget[cur] !== cur) {
          extra += _dedupSubOff[cur];
          cur = _dedupTarget[cur];
        }
        offset = _writtenOffsets[cur] + extra;
      }
      const tPos = (headerBase + b) * 2;
      u16[tPos] = count & 0xffff;
      u16[tPos + 1] = offset & 0xffff;
    }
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
    const startIdx = this.curveTexelCount;
    const col = startIdx & (this.width - 1);
    const row = startIdx >>> 12;

    for (let i = 0; i < n; i++) {
      const c = curves[i];
      this.pushCurveTexelFloat(c.x1, c.y1, c.x2, c.y2);
    }
    const last = curves[n - 1];
    this.pushCurveTexelFloat(last.x3, last.y3, 0, 0);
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

    // 0. Collect non-degenerate curves into flat SoA scratch + single-pass exact Bézier bounds!
    const cleanContours: QuadraticCurve[][] | null = polyVertexCount > 0 ? [] : null;
    let allLinear = !options.disableLinearFastPath;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    let placedCount = 0;

    for (let ci = 0; ci < contours.length; ci++) {
      const curves = contours[ci].curves;
      const cLen = curves.length;
      if (cLen === 0) continue;
      ensurePlacedCap(placedCount + cLen);
      const segs: QuadraticCurve[] | null = cleanContours ? [] : null;
      const contourStart = placedCount;

      for (let i = 0; i < cLen; i++) {
        const c = curves[i];
        const x1 = c.x1, y1 = c.y1, x2 = c.x2, y2 = c.y2, x3 = c.x3, y3 = c.y3;
        const dx12 = x2 - x1, dy12 = y2 - y1;
        const dx23 = x3 - x2, dy23 = y3 - y2;

        // Skip zero-length point curves
        if (dx12 * dx12 + dy12 * dy12 < FLAT_EPSILON_SQ && dx23 * dx23 + dy23 * dy23 < FLAT_EPSILON_SQ) {
          continue;
        }

        const dx13 = x3 - x1, dy13 = y3 - y1;
        const cross = Math.abs(dx12 * dy13 - dy12 * dx13);
        const chordLenSq = dx13 * dx13 + dy13 * dy13;
        const chordLen = chordLenSq > 1 ? Math.sqrt(chordLenSq) : 1;
        const isLine =
          c.isLine ||
          (x2 === x3 && y2 === y3) ||
          (x2 === x1 && y2 === y1) ||
          cross <= FLAT_EPSILON * chordLen;

        if (!isLine) allLinear = false;

        const cx2 = isLine ? x3 : x2;
        const cy2 = isLine ? y3 : y2;

        if (segs) {
          if (isLine && c.isLine && x2 === x3 && y2 === y3) {
            segs.push(c);
          } else if (!isLine && c.isLine === false) {
            segs.push(c);
          } else {
            segs.push({ x1, y1, x2: cx2, y2: cy2, x3, y3, isLine });
          }
        }

        // Exact quadratic Bézier extremum bounding box (inlined scalar, computed ONCE per curve!)
        let exMinX = x1 < x3 ? x1 : x3;
        let exMaxX = x1 > x3 ? x1 : x3;
        let exMinY = y1 < y3 ? y1 : y3;
        let exMaxY = y1 > y3 ? y1 : y3;
        let hMinX = exMinX, hMaxX = exMaxX, hMinY = exMinY, hMaxY = exMaxY;

        if (!isLine) {
          if (x2 < hMinX) hMinX = x2;
          if (x2 > hMaxX) hMaxX = x2;
          if (y2 < hMinY) hMinY = y2;
          if (y2 > hMaxY) hMaxY = y2;

          const ax = x1 - 2 * x2 + x3;
          if (Math.abs(ax) > 1e-12) {
            const tx = (x1 - x2) / ax;
            if (tx > 0 && tx < 1) {
              const ux = 1 - tx;
              const vx = ux * ux * x1 + 2 * ux * tx * x2 + tx * tx * x3;
              if (vx < exMinX) exMinX = vx;
              if (vx > exMaxX) exMaxX = vx;
            }
          }
          const ay = y1 - 2 * y2 + y3;
          if (Math.abs(ay) > 1e-12) {
            const ty = (y1 - y2) / ay;
            if (ty > 0 && ty < 1) {
              const uy = 1 - ty;
              const vy = uy * uy * y1 + 2 * uy * ty * y2 + ty * ty * y3;
              if (vy < exMinY) exMinY = vy;
              if (vy > exMaxY) exMaxY = vy;
            }
          }
        }

        if (exMinX < minX) minX = exMinX;
        if (exMaxX > maxX) maxX = exMaxX;
        if (exMinY < minY) minY = exMinY;
        if (exMaxY > maxY) maxY = exMaxY;

        const idx = placedCount++;
        _pcX1[idx] = x1; _pcY1[idx] = y1;
        _pcX2[idx] = cx2; _pcY2[idx] = cy2;
        _pcX3[idx] = x3; _pcY3[idx] = y3;
        _pcExMinX[idx] = exMinX; _pcExMaxX[idx] = exMaxX;
        _pcExMinY[idx] = exMinY; _pcExMaxY[idx] = exMaxY;
        _pcHullMaxX[idx] = hMaxX;
        _pcHullMaxY[idx] = hMaxY;
        _pcContourEnd[idx] = 0;

        const isHorizFlat = hMinY === hMaxY || (hMaxY - hMinY) <= FLAT_EPSILON;
        const isVertFlat = hMinX === hMaxX || (hMaxX - hMinX) <= FLAT_EPSILON;
        _pcFlags[idx] = (isHorizFlat ? 1 : 0) | (isVertFlat ? 2 : 0);
      }

      if (placedCount > contourStart) {
        _pcContourEnd[placedCount - 1] = 1;
        if (cleanContours && segs && segs.length > 0) cleanContours.push(segs);
      }
    }

    if (placedCount === 0 || !Number.isFinite(minX)) {
      return {
        bounds: { minX: 0, minY: 0, maxX: 0, maxY: 0 },
        bandLocX: 0,
        bandLocY: 0,
        bandCountX: 0,
        bandCountY: 0,
        bandScaleX: 0,
        bandScaleY: 0,
        shaderFlags: 0,
        polygon: _EMPTY_F32,
        polygonTriangulation: 1,
      };
    }

    // Optional emOrigin shift for high-offset fp16 glyphs (matching slugfont.exe glyph + 0x40/+0x44)
    let emOriginX = options.emOrigin?.[0] ?? 0;
    let emOriginY = options.emOrigin?.[1] ?? 0;
    if (
      !options.emOrigin &&
      options.autoEmOrigin &&
      this.isF16 &&
      Math.max(Math.abs(minX), Math.abs(maxX), Math.abs(minY), Math.abs(maxY)) > 1.5
    ) {
      emOriginX = 0.5 * (minX + maxX);
      emOriginY = 0.5 * (minY + maxY);
    }

    // 1. Pack curves into curveTexture (with global hash dedup & connected-endpoint sharing!)
    const onContourRuns = options.onContourRuns;
    const rleWords: number[] | null = onContourRuns ? [] : null;
    let curRunBase = -1;
    let curRunLen = 0;

    if (allLinear) {
      // Linear-only fast path (`SLUG_LINEAR`): each segment stores `(p1.x, p1.y, p3.x, p3.y)`.
      // Append 1 closing endpoint texel `(last.x3, last.y3, 0, 0)` per contour matching `slugicon.exe`.
      let cStart = 0;
      while (cStart < placedCount) {
        let cEnd = cStart;
        while (cEnd < placedCount && _pcContourEnd[cEnd] === 0) cEnd++;
        const segLen = cEnd - cStart + 1;
        this.ensureCurveRowSpace(segLen + 1);
        for (let i = cStart; i <= cEnd; i++) {
          const idx = this.pushCurveTexelFloat(
            _pcX1[i] - emOriginX, _pcY1[i] - emOriginY,
            _pcX3[i] - emOriginX, _pcY3[i] - emOriginY
          );
          if (rleWords) {
            if (curRunBase >= 0 && idx === curRunBase + curRunLen && curRunLen < 255) {
              curRunLen++;
            } else {
              if (curRunBase >= 0) rleWords.push(((curRunLen & 0xff) << 24) | (curRunBase & 0x00ffffff));
              curRunBase = idx;
              curRunLen = 1;
            }
          }
          _pcTexLoc[i] = ((idx >>> 12) << 16) | (idx & 0xfff);
        }
        this.pushCurveTexelFloat(_pcX3[cEnd] - emOriginX, _pcY3[cEnd] - emOriginY, 0, 0);
        cStart = cEnd + 1;
      }
    } else if (this.isF16) {
      // Quadratic fp16 path: quantize each coordinate ONCE to uint16, reuse for both hash dedup & texture store!
      let prevP3x = 65536.0;
      let prevP3y = 65536.0;
      const hashHead = this.hashHead;

      for (let i = 0; i < placedCount; i++) {
        const sx1 = _pcX1[i] - emOriginX, sy1 = _pcY1[i] - emOriginY;
        const sx2 = _pcX2[i] - emOriginX, sy2 = _pcY2[i] - emOriginY;
        const sx3 = _pcX3[i] - emOriginX, sy3 = _pcY3[i] - emOriginY;

        const h1x = float32ToFloat16(sx1), h1y = float32ToFloat16(sy1);
        const h2x = float32ToFloat16(sx2), h2y = float32ToFloat16(sy2);
        const h3x = float32ToFloat16(sx3), h3y = float32ToFloat16(sy3);

        let texLoc = -1;
        let bucketIdx = 0;
        let k1 = 0, k2 = 0, k3 = 0;

        if (dedupCurves) {
          const c1x = h1x === 0x8000 ? 0 : h1x, c1y = h1y === 0x8000 ? 0 : h1y;
          const c2x = h2x === 0x8000 ? 0 : h2x, c2y = h2y === 0x8000 ? 0 : h2y;
          const c3x = h3x === 0x8000 ? 0 : h3x, c3y = h3y === 0x8000 ? 0 : h3y;
          k1 = (c1x | (c1y << 16)) >>> 0;
          k2 = (c2x | (c2y << 16)) >>> 0;
          k3 = (c3x | (c3y << 16)) >>> 0;

          // Hash on canonicalized fp16 keys so -0 and +0 always land in the same bucket (matching JS `===`)
          let h = Math.imul(ror32(k1, 17), 3) >>> 0;
          h = Math.imul(ror32(h ^ k2, 17), 3) >>> 0;
          h = Math.imul(ror32(h ^ k3, 17), 3) >>> 0;
          bucketIdx = h & 0x3fff;

          const dk1 = this.dedupK1, dk2 = this.dedupK2, dk3 = this.dedupK3;
          const dNext = this.dedupNext;
          for (let e = hashHead[bucketIdx]; e >= 0; e = dNext[e]) {
            if (dk1[e] === k1 && dk2[e] === k2 && dk3[e] === k3) {
              texLoc = this.dedupLoc[e];
              break;
            }
          }
        }

        if (texLoc < 0) {
          const connected = sx1 === prevP3x && sy1 === prevP3y;
          const curTotal = this.curveTexelCount;
          const col = curTotal & 0xfff;

          let idx: number;
          if (connected && curTotal > 0 && col > 0) {
            // Overwrite previous trailing `(prevP3, 0, 0)` texel -> +1 texel/curve!
            idx = curTotal - 1;
            const baseU = idx * 4;
            const arr = this.curveU16;
            arr[baseU] = h1x;
            arr[baseU + 1] = h1y;
            arr[baseU + 2] = h2x;
            arr[baseU + 3] = h2y;
            this.pushCurveTexelF16(h3x, h3y, 0, 0);
          } else {
            this.ensureCurveRowSpace(2);
            idx = this.pushCurveTexelF16(h1x, h1y, h2x, h2y);
            this.pushCurveTexelF16(h3x, h3y, 0, 0);
          }

          texLoc = ((idx >>> 12) << 16) | (idx & 0xfff);
          prevP3x = sx3;
          prevP3y = sy3;

          if (dedupCurves) {
            if (this.dedupCount >= this.dedupCap) this.growDedupTable();
            const slot = this.dedupCount++;
            this.dedupK1[slot] = k1;
            this.dedupK2[slot] = k2;
            this.dedupK3[slot] = k3;
            this.dedupLoc[slot] = texLoc;
            this.dedupNext[slot] = hashHead[bucketIdx];
            hashHead[bucketIdx] = slot;
          }
        }

        _pcTexLoc[i] = texLoc;
        if (rleWords) {
          const tIdx = (texLoc >>> 16) * this.width + (texLoc & 0xffff);
          if (curRunBase >= 0 && tIdx === curRunBase + curRunLen && curRunLen < 255) {
            curRunLen++;
          } else {
            if (curRunBase >= 0) rleWords.push(((curRunLen & 0xff) << 24) | (curRunBase & 0x00ffffff));
            curRunBase = tIdx;
            curRunLen = 1;
          }
        }
      }
    } else {
      // Quadratic rgba32float path
      let prevP3x = 65536.0;
      let prevP3y = 65536.0;
      const hashHead = this.hashHead;

      for (let i = 0; i < placedCount; i++) {
        const sx1 = _pcX1[i] - emOriginX, sy1 = _pcY1[i] - emOriginY;
        const sx2 = _pcX2[i] - emOriginX, sy2 = _pcY2[i] - emOriginY;
        const sx3 = _pcX3[i] - emOriginX, sy3 = _pcY3[i] - emOriginY;

        const q1x = Math.fround(sx1), q1y = Math.fround(sy1);
        const q2x = Math.fround(sx2), q2y = Math.fround(sy2);
        const q3x = Math.fround(sx3), q3y = Math.fround(sy3);

        let texLoc = -1;
        let bucketIdx = 0;

        if (dedupCurves) {
          // Canonicalize -0 -> +0 before hashing so f32Bits(-0) and f32Bits(+0) share the same bucket
          const u1 = (f32Bits(q1x === 0 ? 0 : q1x) ^ ror32(f32Bits(q1y === 0 ? 0 : q1y), 13)) >>> 0;
          const u2 = (f32Bits(q2x === 0 ? 0 : q2x) ^ ror32(f32Bits(q2y === 0 ? 0 : q2y), 13)) >>> 0;
          const u3 = (f32Bits(q3x === 0 ? 0 : q3x) ^ ror32(f32Bits(q3y === 0 ? 0 : q3y), 13)) >>> 0;
          let h = Math.imul(ror32(u1, 17), 3) >>> 0;
          h = Math.imul(ror32(h ^ u2, 17), 3) >>> 0;
          h = Math.imul(ror32(h ^ u3, 17), 3) >>> 0;
          bucketIdx = h & 0x3fff;

          const df = this.dedupF32;
          const dNext = this.dedupNext;
          for (let e = hashHead[bucketIdx]; e >= 0; e = dNext[e]) {
            const o = e * 6;
            if (
              df[o] === q1x && df[o + 1] === q1y &&
              df[o + 2] === q2x && df[o + 3] === q2y &&
              df[o + 4] === q3x && df[o + 5] === q3y
            ) {
              texLoc = this.dedupLoc[e];
              break;
            }
          }
        }

        if (texLoc < 0) {
          const connected = sx1 === prevP3x && sy1 === prevP3y;
          const curTotal = this.curveTexelCount;
          const col = curTotal & 0xfff;

          let idx: number;
          if (connected && curTotal > 0 && col > 0) {
            idx = curTotal - 1;
            const baseF = idx * 4;
            const arr = this.curveF32;
            arr[baseF] = sx1;
            arr[baseF + 1] = sy1;
            arr[baseF + 2] = sx2;
            arr[baseF + 3] = sy2;
            this.pushCurveTexelFloat(sx3, sy3, 0, 0);
          } else {
            this.ensureCurveRowSpace(2);
            idx = this.pushCurveTexelFloat(sx1, sy1, sx2, sy2);
            this.pushCurveTexelFloat(sx3, sy3, 0, 0);
          }

          texLoc = ((idx >>> 12) << 16) | (idx & 0xfff);
          prevP3x = sx3;
          prevP3y = sy3;

          if (dedupCurves) {
            if (this.dedupCount >= this.dedupCap) this.growDedupTable();
            const slot = this.dedupCount++;
            const o = slot * 6;
            const df = this.dedupF32;
            df[o] = q1x; df[o + 1] = q1y;
            df[o + 2] = q2x; df[o + 3] = q2y;
            df[o + 4] = q3x; df[o + 5] = q3y;
            this.dedupLoc[slot] = texLoc;
            this.dedupNext[slot] = hashHead[bucketIdx];
            hashHead[bucketIdx] = slot;
          }
        }

        _pcTexLoc[i] = texLoc;
        if (rleWords) {
          const tIdx = (texLoc >>> 16) * this.width + (texLoc & 0xffff);
          if (curRunBase >= 0 && tIdx === curRunBase + curRunLen && curRunLen < 255) {
            curRunLen++;
          } else {
            if (curRunBase >= 0) rleWords.push(((curRunLen & 0xff) << 24) | (curRunBase & 0x00ffffff));
            curRunBase = tIdx;
            curRunLen = 1;
          }
        }
      }
    }

    if (onContourRuns && rleWords) {
      if (curRunBase >= 0) {
        rleWords.push(((curRunLen & 0xff) << 24) | (curRunBase & 0x00ffffff));
      }
      onContourRuns(rleWords, placedCount);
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
        gIdx = this.pushCurveTexelFloat(gx, gy, gz, 0);
      } else {
        shaderFlags |= GlyphShaderFlags.GradientRadial;
        const dx = g.x1 - g.x0;
        const dy = g.y1 - g.y0;
        const rad = g.radius ?? Math.sqrt(dx * dx + dy * dy);
        const invR = 1 / (rad > 1e-6 ? rad : 1e-6);
        gIdx = this.pushCurveTexelFloat(g.x0 * invR, g.y0 * invR, invR, 0);
      }
      const c1 = g.color1;
      const c2 = g.color2;
      if (g.linearColors) {
        this.pushCurveTexelFloat(c1.r, c1.g, c1.b, c1.a);
        this.pushCurveTexelFloat(c2.r, c2.g, c2.b, c2.a);
      } else {
        // Convert sRGB stop colors to linear float RGB matching `slugicon.exe` (`0x1400beac0`)!
        this.pushCurveTexelFloat(srgbToLinear(c1.r), srgbToLinear(c1.g), srgbToLinear(c1.b), c1.a);
        this.pushCurveTexelFloat(srgbToLinear(c2.r), srgbToLinear(c2.g), srgbToLinear(c2.b), c2.a);
      }
      gradCurveX = gIdx & 0xfff;
      gradCurveY = gIdx >>> 12;
    }

    // 3. Optimize horizontal & vertical band counts INDEPENDENTLY (`sub_140007470` / `sub_140069f80`)
    const bounds: BoundingBox = { minX, minY, maxX, maxY };
    const spanX = maxX - minX > 1e-6 ? maxX - minX : 1e-6;
    const spanY = maxY - minY > 1e-6 ? maxY - minY : 1e-6;
    const epsX = spanX * BAND_EPSILON > BAND_EPSILON ? spanX * BAND_EPSILON : BAND_EPSILON;
    const epsY = spanY * BAND_EPSILON > BAND_EPSILON ? spanY * BAND_EPSILON : BAND_EPSILON;

    const bandCountY = selectOptimalBandCountSoA(0, placedCount, minY, maxY, maxBands, true, epsY);
    const bandCountX = selectOptimalBandCountSoA(0, placedCount, minX, maxX, maxBands, false, epsX);
    const bandScaleX = bandCountX / spanX;
    const bandScaleY = bandCountY / spanY;

    // 4 & 5. Pack band headers + sorted & deduplicated horizontal/vertical band curve lists
    const totalHeaderSlots = bandCountY + bandCountX;
    const needGradPrefix = options.gradient ? 1 : 0;
    this.ensureBandRowSpace(needGradPrefix + totalHeaderSlots);

    if (needGradPrefix) {
      this.pushBandTexel(gradCurveX, gradCurveY);
    }

    const glyphBandIdx = this.bandTexelCount;
    const bandLocX = glyphBandIdx & 0xfff;
    const bandLocY = glyphBandIdx >>> 12;

    const headerStartIdx = this.bandTexelCount;
    this.bandTexelCount += totalHeaderSlots;

    this.packAxisBandsSoA(0, placedCount, bandCountY, minY, epsY, bandScaleY, true, headerStartIdx, glyphBandIdx);
    this.packAxisBandsSoA(0, placedCount, bandCountX, minX, epsX, bandScaleX, false, headerStartIdx + bandCountY, glyphBandIdx);

    // 6. Compute Terathon's exact optimal convex bounding polygon (3..6 verts + optimal triangulation code)
    const polyRes =
      polyVertexCount > 0 && cleanContours
        ? computeOptimalBoundingPolygon(cleanContours, polyVertexCount, polyEdgeFactor)
        : { polygon: _EMPTY_F32, triangulation: 1 };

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
        bandScaleX: 0, bandScaleY: 0, shaderFlags: 0, polygon: _EMPTY_F32,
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
    const allCleanContours: QuadraticCurve[][] | null = polyVertexCount > 0 ? [] : null;
    const layerStarts = new Int32Array(layers.length);
    const layerCounts = new Int32Array(layers.length);
    let totalPlaced = 0;

    for (let li = 0; li < layers.length; li++) {
      const layer = layers[li];
      layerStarts[li] = totalPlaced;
      for (let ci = 0; ci < layer.contours.length; ci++) {
        const curves = layer.contours[ci].curves;
        if (curves.length === 0) continue;
        ensurePlacedCap(totalPlaced + curves.length);
        const segs: QuadraticCurve[] | null = allCleanContours ? [] : null;

        for (let i = 0; i < curves.length; i++) {
          const c = curves[i];
          const x1 = c.x1, y1 = c.y1, x2 = c.x2, y2 = c.y2, x3 = c.x3, y3 = c.y3;
          const dx12 = x2 - x1, dy12 = y2 - y1;
          const dx23 = x3 - x2, dy23 = y3 - y2;
          if (dx12 * dx12 + dy12 * dy12 < FLAT_EPSILON_SQ && dx23 * dx23 + dy23 * dy23 < FLAT_EPSILON_SQ) continue;

          const dx13 = x3 - x1, dy13 = y3 - y1;
          const cross = Math.abs(dx12 * dy13 - dy12 * dx13);
          const chordLenSq = dx13 * dx13 + dy13 * dy13;
          const chordLen = chordLenSq > 1 ? Math.sqrt(chordLenSq) : 1;
          const isLine =
            c.isLine ||
            (x2 === x3 && y2 === y3) ||
            (x2 === x1 && y2 === y1) ||
            cross <= FLAT_EPSILON * chordLen;
          if (!isLine) allLinear = false;

          const cx2 = isLine ? x3 : x2;
          const cy2 = isLine ? y3 : y2;
          if (segs) segs.push({ x1, y1, x2: cx2, y2: cy2, x3, y3, isLine });

          let exMinX = x1 < x3 ? x1 : x3;
          let exMaxX = x1 > x3 ? x1 : x3;
          let exMinY = y1 < y3 ? y1 : y3;
          let exMaxY = y1 > y3 ? y1 : y3;
          let hMinX = exMinX, hMaxX = exMaxX, hMinY = exMinY, hMaxY = exMaxY;

          if (!isLine) {
            if (x2 < hMinX) hMinX = x2;
            if (x2 > hMaxX) hMaxX = x2;
            if (y2 < hMinY) hMinY = y2;
            if (y2 > hMaxY) hMaxY = y2;

            const ax = x1 - 2 * x2 + x3;
            if (Math.abs(ax) > 1e-12) {
              const tx = (x1 - x2) / ax;
              if (tx > 0 && tx < 1) {
                const ux = 1 - tx;
                const vx = ux * ux * x1 + 2 * ux * tx * x2 + tx * tx * x3;
                if (vx < exMinX) exMinX = vx;
                if (vx > exMaxX) exMaxX = vx;
              }
            }
            const ay = y1 - 2 * y2 + y3;
            if (Math.abs(ay) > 1e-12) {
              const ty = (y1 - y2) / ay;
              if (ty > 0 && ty < 1) {
                const uy = 1 - ty;
                const vy = uy * uy * y1 + 2 * uy * ty * y2 + ty * ty * y3;
                if (vy < exMinY) exMinY = vy;
                if (vy > exMaxY) exMaxY = vy;
              }
            }
          }

          if (exMinX < minX) minX = exMinX;
          if (exMaxX > maxX) maxX = exMaxX;
          if (exMinY < minY) minY = exMinY;
          if (exMaxY > maxY) maxY = exMaxY;

          const idx = totalPlaced++;
          _pcX1[idx] = x1; _pcY1[idx] = y1;
          _pcX2[idx] = cx2; _pcY2[idx] = cy2;
          _pcX3[idx] = x3; _pcY3[idx] = y3;
          _pcExMinX[idx] = exMinX; _pcExMaxX[idx] = exMaxX;
          _pcExMinY[idx] = exMinY; _pcExMaxY[idx] = exMaxY;
          _pcHullMaxX[idx] = hMaxX;
          _pcHullMaxY[idx] = hMaxY;
          const isHorizFlat = hMinY === hMaxY || (hMaxY - hMinY) <= FLAT_EPSILON;
          const isVertFlat = hMinX === hMaxX || (hMaxX - hMinX) <= FLAT_EPSILON;
          _pcFlags[idx] = (isHorizFlat ? 1 : 0) | (isVertFlat ? 2 : 0);
        }
        if (allCleanContours && segs && segs.length > 0) {
          allCleanContours.push(segs);
        }
      }
      layerCounts[li] = totalPlaced - layerStarts[li];
    }

    if (totalPlaced === 0 || !Number.isFinite(minX)) {
      return {
        bounds: { minX: 0, minY: 0, maxX: 0, maxY: 0 },
        bandLocX: 0, bandLocY: 0, bandCountX: 0, bandCountY: 0,
        bandScaleX: 0, bandScaleY: 0, shaderFlags: 0, polygon: _EMPTY_F32,
      };
    }

    const bounds: BoundingBox = { minX, minY, maxX, maxY };
    const spanX = maxX - minX > 1e-6 ? maxX - minX : 1e-6;
    const spanY = maxY - minY > 1e-6 ? maxY - minY : 1e-6;
    const epsX = spanX * BAND_EPSILON > BAND_EPSILON ? spanX * BAND_EPSILON : BAND_EPSILON;
    const epsY = spanY * BAND_EPSILON > BAND_EPSILON ? spanY * BAND_EPSILON : BAND_EPSILON;

    // Pack curve texels per layer
    for (let li = 0; li < layers.length; li++) {
      const start = layerStarts[li];
      const end = start + layerCounts[li];
      let prevP3x = 65536.0;
      let prevP3y = 65536.0;
      for (let i = start; i < end; i++) {
        const x1 = _pcX1[i], y1 = _pcY1[i], x2 = _pcX2[i], y2 = _pcY2[i], x3 = _pcX3[i], y3 = _pcY3[i];
        let idx: number;
        if (allLinear) {
          idx = this.pushCurveTexelFloat(x1, y1, x3, y3);
        } else {
          const curTotal = this.curveTexelCount;
          const curCol = curTotal & 0xfff;
          if (x1 === prevP3x && y1 === prevP3y && curTotal > 0 && curCol > 0) {
            idx = curTotal - 1;
            const base = idx * 4;
            if (this.isF16) {
              this.curveU16[base] = float32ToFloat16(x1);
              this.curveU16[base + 1] = float32ToFloat16(y1);
              this.curveU16[base + 2] = float32ToFloat16(x2);
              this.curveU16[base + 3] = float32ToFloat16(y2);
            } else {
              this.curveF32[base] = x1;
              this.curveF32[base + 1] = y1;
              this.curveF32[base + 2] = x2;
              this.curveF32[base + 3] = y2;
            }
            this.pushCurveTexelFloat(x3, y3, 0, 0);
          } else {
            this.ensureCurveRowSpace(2);
            idx = this.pushCurveTexelFloat(x1, y1, x2, y2);
            this.pushCurveTexelFloat(x3, y3, 0, 0);
          }
          prevP3x = x3;
          prevP3y = y3;
        }
        _pcTexLoc[i] = ((idx >>> 12) << 16) | (idx & 0xfff);
      }
    }

    const bandCountY = selectOptimalBandCountSoA(0, totalPlaced, minY, maxY, maxBands, true, epsY);
    const bandCountX = selectOptimalBandCountSoA(0, totalPlaced, minX, maxX, maxBands, false, epsX);
    const bandScaleX = bandCountX / spanX;
    const bandScaleY = bandCountY / spanY;

    const layerBandLocX = new Uint16Array(layers.length);
    const layerBandLocY = new Uint16Array(layers.length);
    const totalHeaderSlots = bandCountY + bandCountX;

    for (let li = 0; li < layers.length; li++) {
      this.ensureBandRowSpace(totalHeaderSlots);
      const glyphBandIdx = this.bandTexelCount;
      layerBandLocX[li] = glyphBandIdx & 0xfff;
      layerBandLocY[li] = glyphBandIdx >>> 12;
      const headerStartIdx = glyphBandIdx;
      this.bandTexelCount += totalHeaderSlots;

      this.packAxisBandsSoA(
        layerStarts[li], layerCounts[li], bandCountY, minY, epsY, bandScaleY, true, headerStartIdx, glyphBandIdx
      );
      this.packAxisBandsSoA(
        layerStarts[li], layerCounts[li], bandCountX, minX, epsX, bandScaleX, false, headerStartIdx + bandCountY, glyphBandIdx
      );
    }

    const headerLen = 1 + layers.length * 2;
    this.ensureBandRowSpace(headerLen);
    const colorHeaderIdx = this.bandTexelCount;
    const colorBandLocX = colorHeaderIdx & 0xfff;
    const colorBandLocY = colorHeaderIdx >>> 12;
    this.pushBandTexel(layers.length, 0);
    for (let li = 0; li < layers.length; li++) {
      const l = layers[li];
      const linR = Math.max(0, Math.min(255, Math.floor(srgbToLinear(l.r) * 255 + 0.5)));
      const linG = Math.max(0, Math.min(255, Math.floor(srgbToLinear(l.g) * 255 + 0.5)));
      const linB = Math.max(0, Math.min(255, Math.floor(srgbToLinear(l.b) * 255 + 0.5)));
      this.pushBandTexel(layerBandLocX[li], layerBandLocY[li]);
      this.pushBandTexel((linG << 8) | linR, linB);
    }

    const polyRes =
      polyVertexCount > 0 && allCleanContours
        ? computeOptimalBoundingPolygon(allCleanContours, polyVertexCount, polyEdgeFactor)
        : { polygon: _EMPTY_F32, triangulation: 1 };

    let shaderFlags = 0;
    if (allLinear) shaderFlags |= GlyphShaderFlags.Linear;
    if (options.evenOdd) shaderFlags |= GlyphShaderFlags.EvenOdd;

    return {
      bounds,
      bandLocX: layerBandLocX[0],
      bandLocY: layerBandLocY[0],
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
    const curveCount = this.curveTexelCount > 1 ? this.curveTexelCount : 1;
    const bandCount = this.bandTexelCount > 1 ? this.bandTexelCount : 1;

    const curveHeight = Math.ceil(curveCount / this.width);
    const curveWidth = curveHeight === 1 ? curveCount : this.width;
    const totalCurveTexels = curveWidth * curveHeight;

    const bandHeight = Math.ceil(bandCount / this.width);
    const bandWidth = bandHeight === 1 ? bandCount : this.width;
    const totalBandTexels = bandWidth * bandHeight;

    let curveData: Uint16Array | Float32Array;
    if (this.isF16) {
      const arr = new Uint16Array(totalCurveTexels * 4);
      if (this.curveTexelCount > 0) {
        arr.set(this.curveU16.subarray(0, this.curveTexelCount * 4));
      }
      curveData = arr;
    } else {
      const arr = new Float32Array(totalCurveTexels * 4);
      if (this.curveTexelCount > 0) {
        arr.set(this.curveF32.subarray(0, this.curveTexelCount * 4));
      }
      curveData = arr;
    }

    const bandData = new Uint16Array(totalBandTexels * 2);
    if (this.bandTexelCount > 0) {
      bandData.set(this.bandU16.subarray(0, this.bandTexelCount * 2));
    }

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
