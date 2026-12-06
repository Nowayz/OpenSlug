/**
 * Zero-dependency TrueType (.ttf) to OpenSlug Runtime Compiler.
 *
 * Parses standard TrueType SFNT tables (`head`, `maxp`, `hhea`, `hmtx`, `loca`, `glyf`,
 * `cmap` Format 4 & Format 12, `OS/2`, `post`, `name`, `kern` Format 0) directly in the browser
 * and compiles glyph outlines into Slug curve & band textures via `SlugTextureAtlasBuilder`.
 */

import {
  type Contour,
  type CurveTextureFormat,
  type QuadraticCurve,
  type SlugFontData,
  type SlugFontMetrics,
  type SlugGlyphData,
} from '../core/types';
import { SlugTextureAtlasBuilder } from '../core/bandBuilder';
import { offsetContours } from '../core/math';

export interface CompileTTFOptions {
  /** Curve texture precision. Default: 'rgba16float'. */
  curveFormat?: CurveTextureFormat;
  /** Maximum bands per axis per glyph (1..32). Default: 32 (matching slugfont.exe). */
  maxBands?: number;
  /** Maximum convex bounding polygon vertices (0 = AABB, 3..6). Default: 4 (matching slugfont.exe). */
  polyVertexCount?: number;
  /** Polygon internal-diagonal cost multiplier (`0.025 * polyEdgeFactor`). Default: 1.0. */
  polyEdgeFactor?: number;
  /** Optional precompiled geometric outline thickness in em units (`slugfont.exe -outline`, e.g. 0.04). */
  outlineSize?: number;
  /** Outline miter limit (>= 1.0). Default: 4.0. */
  outlineMiterLimit?: number;
  /** Outline corner join ('bevel' or 'round'). Default: 'bevel'. */
  outlineJoin?: 'bevel' | 'round';
  /** Optional subset of Unicode code points to compile (omitting compiles all mapped BMP/Unicode glyphs up to maxGlyphs). */
  codePoints?: Iterable<number>;
  /** Safety limit on compiled glyphs when compiling huge CJK fonts in browser. Default: 4096. */
  maxGlyphs?: number;
}

interface SFNTTable {
  offset: number;
  length: number;
}

function parseTableDirectory(view: DataView): Map<string, SFNTTable> {
  const numTables = view.getUint16(4, false);
  const map = new Map<string, SFNTTable>();
  for (let i = 0; i < numTables; i++) {
    const off = 12 + i * 16;
    const tag = String.fromCharCode(
      view.getUint8(off),
      view.getUint8(off + 1),
      view.getUint8(off + 2),
      view.getUint8(off + 3)
    );
    map.set(tag, {
      offset: view.getUint32(off + 8, false),
      length: view.getUint32(off + 12, false),
    });
  }
  return map;
}

function parseCmap(view: DataView, offset: number): Map<number, number> {
  const map = new Map<number, number>();
  const numTables = view.getUint16(offset + 2, false);
  let bestFormat12 = -1;
  let bestFormat4 = -1;

  for (let i = 0; i < numTables; i++) {
    const recOff = offset + 4 + i * 8;
    const platformId = view.getUint16(recOff, false);
    const encodingId = view.getUint16(recOff + 2, false);
    const subOff = offset + view.getUint32(recOff + 4, false);
    const fmt = view.getUint16(subOff, false);
    if (fmt === 12 && (platformId === 3 || platformId === 0)) {
      bestFormat12 = subOff;
    } else if (fmt === 4 && (platformId === 3 && encodingId === 1 || platformId === 0)) {
      bestFormat4 = subOff;
    }
  }

  if (bestFormat12 >= 0) {
    const numGroups = view.getUint32(bestFormat12 + 12, false);
    for (let i = 0; i < numGroups; i++) {
      const go = bestFormat12 + 16 + i * 12;
      const startChar = view.getUint32(go, false);
      const endChar = view.getUint32(go + 4, false);
      const startGlyph = view.getUint32(go + 8, false);
      for (let cp = startChar; cp <= endChar; cp++) {
        map.set(cp, startGlyph + (cp - startChar));
      }
    }
    return map;
  }

  if (bestFormat4 >= 0) {
    const segCountX2 = view.getUint16(bestFormat4 + 6, false);
    const segCount = segCountX2 >>> 1;
    const endCodesOff = bestFormat4 + 14;
    const startCodesOff = endCodesOff + segCountX2 + 2;
    const idDeltaOff = startCodesOff + segCountX2;
    const idRangeOff = idDeltaOff + segCountX2;

    for (let s = 0; s < segCount; s++) {
      const endCode = view.getUint16(endCodesOff + s * 2, false);
      const startCode = view.getUint16(startCodesOff + s * 2, false);
      if (startCode === 0xffff) break;
      const idDelta = view.getInt16(idDeltaOff + s * 2, false);
      const rangeOff = view.getUint16(idRangeOff + s * 2, false);

      for (let cp = startCode; cp <= endCode; cp++) {
        let gid = 0;
        if (rangeOff === 0) {
          gid = (cp + idDelta) & 0xffff;
        } else {
          const ptr = idRangeOff + s * 2 + rangeOff + (cp - startCode) * 2;
          gid = view.getUint16(ptr, false);
          if (gid !== 0) gid = (gid + idDelta) & 0xffff;
        }
        if (gid !== 0) map.set(cp, gid);
      }
    }
  }

  return map;
}

function parseNameString(view: DataView, offset: number, nameIdTarget: number): string | null {
  const count = view.getUint16(offset + 2, false);
  const strStorageOff = offset + view.getUint16(offset + 4, false);
  for (let i = 0; i < count; i++) {
    const ro = offset + 6 + i * 12;
    const platformId = view.getUint16(ro, false);
    const nameId = view.getUint16(ro + 6, false);
    if (nameId !== nameIdTarget) continue;
    const length = view.getUint16(ro + 8, false);
    const strOff = strStorageOff + view.getUint16(ro + 10, false);

    if (platformId === 3 || platformId === 0) {
      // UTF-16BE
      let out = '';
      for (let j = 0; j < length; j += 2) {
        out += String.fromCharCode(view.getUint16(strOff + j, false));
      }
      return out;
    }
    if (platformId === 1) {
      let out = '';
      for (let j = 0; j < length; j++) {
        out += String.fromCharCode(view.getUint8(strOff + j));
      }
      return out;
    }
  }
  return null;
}

interface RawPoint {
  x: number;
  y: number;
  onCurve: boolean;
}

// Reusable scratch buffers for `extractGlyphContours` simple-glyph decoding (synchronous)
let _ttfPtCap = 256;
let _ttfFlags = new Uint8Array(_ttfPtCap);
let _ttfXs = new Int32Array(_ttfPtCap);
let _ttfYs = new Int32Array(_ttfPtCap);
function ensureTtfPtScratch(need: number): void {
  if (need <= _ttfPtCap) return;
  let next = _ttfPtCap * 2;
  while (next < need) next *= 2;
  _ttfFlags = new Uint8Array(next);
  _ttfXs = new Int32Array(next);
  _ttfYs = new Int32Array(next);
  _ttfPtCap = next;
}

function extractGlyphContours(
  view: DataView,
  glyfOff: number,
  locaOffsets: Uint32Array,
  glyphId: number,
  unitsPerEm: number,
  depth = 0
): Contour[] {
  if (depth > 8 || glyphId < 0 || glyphId + 1 >= locaOffsets.length) return [];
  const start = locaOffsets[glyphId];
  const end = locaOffsets[glyphId + 1];
  if (end <= start) return [];

  const off = glyfOff + start;
  const numberOfContours = view.getInt16(off, false);
  const invEm = 1 / unitsPerEm;

  if (numberOfContours >= 0) {
    if (numberOfContours === 0) return [];
    const endPts = new Uint16Array(numberOfContours);
    for (let i = 0; i < numberOfContours; i++) {
      endPts[i] = view.getUint16(off + 10 + i * 2, false);
    }
    const numPoints = endPts[numberOfContours - 1] + 1;
    let p = off + 10 + numberOfContours * 2;
    const instructionLength = view.getUint16(p, false);
    p += 2 + instructionLength;

    ensureTtfPtScratch(numPoints);
    const flags = _ttfFlags;
    for (let i = 0; i < numPoints; ) {
      const f = view.getUint8(p++);
      flags[i++] = f;
      if (f & 0x08) {
        const repeat = view.getUint8(p++);
        for (let r = 0; r < repeat && i < numPoints; r++) flags[i++] = f;
      }
    }

    const xs = _ttfXs;
    let curX = 0;
    for (let i = 0; i < numPoints; i++) {
      const f = flags[i];
      if (f & 0x02) {
        const dx = view.getUint8(p++);
        curX += f & 0x10 ? dx : -dx;
      } else if (!(f & 0x10)) {
        curX += view.getInt16(p, false);
        p += 2;
      }
      xs[i] = curX;
    }

    const ys = _ttfYs;
    let curY = 0;
    for (let i = 0; i < numPoints; i++) {
      const f = flags[i];
      if (f & 0x04) {
        const dy = view.getUint8(p++);
        curY += f & 0x20 ? dy : -dy;
      } else if (!(f & 0x20)) {
        curY += view.getInt16(p, false);
        p += 2;
      }
      ys[i] = curY;
    }

    const contours: Contour[] = [];
    let cStart = 0;
    for (let c = 0; c < numberOfContours; c++) {
      const cEnd = endPts[c];
      const len = cEnd - cStart + 1;
      if (len < 2) {
        cStart = cEnd + 1;
        continue;
      }
      const pts: RawPoint[] = new Array(len);
      for (let i = 0; i < len; i++) {
        const si = cStart + i;
        pts[i] = { x: xs[si] * invEm, y: ys[si] * invEm, onCurve: (flags[si] & 1) !== 0 };
      }
      cStart = cEnd + 1;

      const curves = trueTypePointsToQuadraticCurves(pts);
      if (curves.length > 0) contours.push({ curves });
    }
    return contours;
  }

  // Compound glyph
  const contours: Contour[] = [];
  let p = off + 10;
  while (true) {
    const flags = view.getUint16(p, false);
    const compGid = view.getUint16(p + 2, false);
    p += 4;

    let arg1: number;
    let arg2: number;
    if (flags & 0x0001) {
      arg1 = flags & 0x0002 ? view.getInt16(p, false) : view.getUint16(p, false);
      arg2 = flags & 0x0002 ? view.getInt16(p + 2, false) : view.getUint16(p + 2, false);
      p += 4;
    } else {
      arg1 = flags & 0x0002 ? view.getInt8(p) : view.getUint8(p);
      arg2 = flags & 0x0002 ? view.getInt8(p + 1) : view.getUint8(p + 1);
      p += 2;
    }

    let m00 = 1, m01 = 0, m10 = 0, m11 = 1;
    if (flags & 0x0008) {
      m00 = m11 = view.getInt16(p, false) / 16384;
      p += 2;
    } else if (flags & 0x0040) {
      m00 = view.getInt16(p, false) / 16384;
      m11 = view.getInt16(p + 2, false) / 16384;
      p += 4;
    } else if (flags & 0x0080) {
      m00 = view.getInt16(p, false) / 16384;
      m10 = view.getInt16(p + 2, false) / 16384;
      m01 = view.getInt16(p + 4, false) / 16384;
      m11 = view.getInt16(p + 6, false) / 16384;
      p += 8;
    }

    const dx = flags & 0x0002 ? arg1 * invEm : 0;
    const dy = flags & 0x0002 ? arg2 * invEm : 0;

    const subContours = extractGlyphContours(view, glyfOff, locaOffsets, compGid, unitsPerEm, depth + 1);
    for (const sc of subContours) {
      contours.push({
        curves: sc.curves.map((c) => ({
          x1: m00 * c.x1 + m01 * c.y1 + dx,
          y1: m10 * c.x1 + m11 * c.y1 + dy,
          x2: m00 * c.x2 + m01 * c.y2 + dx,
          y2: m10 * c.x2 + m11 * c.y2 + dy,
          x3: m00 * c.x3 + m01 * c.y3 + dx,
          y3: m10 * c.x3 + m11 * c.y3 + dy,
        })),
      });
    }

    if (!(flags & 0x0020)) break;
  }
  return contours;
}

function trueTypePointsToQuadraticCurves(pts: RawPoint[]): QuadraticCurve[] {
  const n = pts.length;
  const curves: QuadraticCurve[] = [];

  // Find first on-curve point; if none, synthesize midpoint between last and first off-curve points
  let startIdx = pts.findIndex((p) => p.onCurve);
  let startX: number;
  let startY: number;
  let iterStart: number;

  if (startIdx >= 0) {
    startX = pts[startIdx].x;
    startY = pts[startIdx].y;
    iterStart = startIdx + 1;
  } else {
    startX = (pts[n - 1].x + pts[0].x) * 0.5;
    startY = (pts[n - 1].y + pts[0].y) * 0.5;
    startIdx = 0;
    iterStart = 0;
  }

  let curX = startX;
  let curY = startY;
  let pendingOff: RawPoint | null = null;

  const steps = iterStart === 0 ? n : n - 1;
  for (let s = 0; s < steps; s++) {
    const pt = pts[(iterStart + s) % n];
    if (pt.onCurve) {
      if (pendingOff) {
        curves.push({ x1: curX, y1: curY, x2: pendingOff.x, y2: pendingOff.y, x3: pt.x, y3: pt.y });
        pendingOff = null;
      } else {
        curves.push({ x1: curX, y1: curY, x2: pt.x, y2: pt.y, x3: pt.x, y3: pt.y, isLine: true });
      }
      curX = pt.x;
      curY = pt.y;
    } else {
      if (pendingOff) {
        const midX = (pendingOff.x + pt.x) * 0.5;
        const midY = (pendingOff.y + pt.y) * 0.5;
        curves.push({ x1: curX, y1: curY, x2: pendingOff.x, y2: pendingOff.y, x3: midX, y3: midY });
        curX = midX;
        curY = midY;
      }
      pendingOff = pt;
    }
  }

  // Close contour back to (startX, startY)
  if (pendingOff) {
    curves.push({ x1: curX, y1: curY, x2: pendingOff.x, y2: pendingOff.y, x3: startX, y3: startY });
  } else if (curX !== startX || curY !== startY) {
    curves.push({ x1: curX, y1: curY, x2: startX, y2: startY, x3: startX, y3: startY, isLine: true });
  }
  return curves;
}

/**
 * Compile a TrueType `.ttf` binary into a full `SlugFontData` ready for WebGPU upload.
 */
export function compileTTFFont(buffer: ArrayBuffer | Uint8Array, options: CompileTTFOptions = {}): SlugFontData {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  const sfntVersion = view.getUint32(0, false);
  if (sfntVersion === 0x4f54544f) {
    throw new Error('OpenType CFF (.otf) outlines are not supported by compileTTFFont; use a TrueType (.ttf) or precompiled .slug font.');
  }
  if (sfntVersion !== 0x00010000 && sfntVersion !== 0x74727565) {
    throw new Error(`Invalid TrueType SFNT signature: 0x${sfntVersion.toString(16)}`);
  }

  const tables = parseTableDirectory(view);
  const head = tables.get('head');
  const maxp = tables.get('maxp');
  const hhea = tables.get('hhea');
  const hmtx = tables.get('hmtx');
  const loca = tables.get('loca');
  const glyf = tables.get('glyf');
  const cmap = tables.get('cmap');
  if (!head || !maxp || !hhea || !hmtx || !loca || !glyf || !cmap) {
    throw new Error('TrueType font is missing one or more required tables (head, maxp, hhea, hmtx, loca, glyf, cmap)');
  }

  const unitsPerEm = view.getUint16(head.offset + 18, false);
  const invEm = 1 / unitsPerEm;
  const xMin = view.getInt16(head.offset + 36, false) * invEm;
  const yMin = view.getInt16(head.offset + 38, false) * invEm;
  const xMax = view.getInt16(head.offset + 40, false) * invEm;
  const yMax = view.getInt16(head.offset + 42, false) * invEm;
  const indexToLocFormat = view.getInt16(head.offset + 50, false);

  const numGlyphs = view.getUint16(maxp.offset + 4, false);
  const ascent = view.getInt16(hhea.offset + 4, false) * invEm;
  const descent = view.getInt16(hhea.offset + 6, false) * invEm;
  const lineGap = view.getInt16(hhea.offset + 8, false) * invEm;
  const numberOfHMetrics = view.getUint16(hhea.offset + 34, false);

  // Parse loca
  const locaOffsets = new Uint32Array(numGlyphs + 1);
  if (indexToLocFormat === 0) {
    for (let i = 0; i <= numGlyphs; i++) {
      locaOffsets[i] = view.getUint16(loca.offset + i * 2, false) * 2;
    }
  } else {
    for (let i = 0; i <= numGlyphs; i++) {
      locaOffsets[i] = view.getUint32(loca.offset + i * 4, false);
    }
  }

  // Parse hmtx
  const advances = new Float32Array(numGlyphs);
  const lsbs = new Float32Array(numGlyphs);
  let lastAdv = 0;
  for (let i = 0; i < numGlyphs; i++) {
    if (i < numberOfHMetrics) {
      lastAdv = view.getUint16(hmtx.offset + i * 4, false) * invEm;
      advances[i] = lastAdv;
      lsbs[i] = view.getInt16(hmtx.offset + i * 4 + 2, false) * invEm;
    } else {
      advances[i] = lastAdv;
      lsbs[i] = view.getInt16(hmtx.offset + numberOfHMetrics * 4 + (i - numberOfHMetrics) * 2, false) * invEm;
    }
  }

  // Parse optional metrics (OS/2, post, name, kern)
  const nameTable = tables.get('name');
  const familyName = (nameTable && parseNameString(view, nameTable.offset, 1)) || 'TrueType Font';
  const styleName = (nameTable && parseNameString(view, nameTable.offset, 2)) || 'Regular';

  const metrics: SlugFontMetrics = {
    familyName,
    styleName,
    ascent,
    descent,
    lineGap,
    typoAscent: ascent,
    typoDescent: descent,
    typoLineGap: lineGap,
    capHeight: ascent * 0.72,
    exHeight: ascent * 0.5,
    mathAxisHeight: ascent * 0.3,
    bounds: { minX: xMin, minY: yMin, maxX: xMax, maxY: yMax },
    underlineSize: 0.05,
    underlinePosition: -0.15,
    strikethroughSize: 0.05,
    strikethroughPosition: 0.25,
    slantAngle: 0,
    subScaleX: 0.65,
    subScaleY: 0.65,
    subOffsetX: 0,
    subOffsetY: -0.14,
    superScaleX: 0.65,
    superScaleY: 0.65,
    superOffsetX: 0,
    superOffsetY: 0.45,
    weightClass: 400,
    widthClass: 5,
    familyClass: 0,
  };

  const os2 = tables.get('OS/2');
  if (os2 && os2.length >= 78) {
    const ver = view.getUint16(os2.offset, false);
    metrics.weightClass = view.getUint16(os2.offset + 4, false);
    metrics.widthClass = view.getUint16(os2.offset + 6, false);
    metrics.subScaleX = view.getInt16(os2.offset + 10, false) * invEm || 0.65;
    metrics.subScaleY = view.getInt16(os2.offset + 12, false) * invEm || 0.65;
    metrics.subOffsetX = view.getInt16(os2.offset + 14, false) * invEm;
    metrics.subOffsetY = -Math.abs(view.getInt16(os2.offset + 16, false) * invEm);
    metrics.superScaleX = view.getInt16(os2.offset + 18, false) * invEm || 0.65;
    metrics.superScaleY = view.getInt16(os2.offset + 20, false) * invEm || 0.65;
    metrics.superOffsetX = view.getInt16(os2.offset + 22, false) * invEm;
    metrics.superOffsetY = Math.abs(view.getInt16(os2.offset + 24, false) * invEm);
    metrics.strikethroughSize = view.getInt16(os2.offset + 26, false) * invEm || 0.05;
    metrics.strikethroughPosition = view.getInt16(os2.offset + 28, false) * invEm || 0.25;
    metrics.typoAscent = view.getInt16(os2.offset + 68, false) * invEm;
    metrics.typoDescent = view.getInt16(os2.offset + 70, false) * invEm;
    metrics.typoLineGap = view.getInt16(os2.offset + 72, false) * invEm;
    if (ver >= 2 && os2.length >= 90) {
      const sxHeight = view.getInt16(os2.offset + 86, false);
      const sCapHeight = view.getInt16(os2.offset + 88, false);
      if (sxHeight > 0) metrics.exHeight = sxHeight * invEm;
      if (sCapHeight > 0) metrics.capHeight = sCapHeight * invEm;
    }
  }

  const post = tables.get('post');
  if (post && post.length >= 12) {
    metrics.slantAngle = view.getInt32(post.offset + 4, false) / 65536;
    metrics.underlinePosition = view.getInt16(post.offset + 8, false) * invEm;
    metrics.underlineSize = view.getInt16(post.offset + 10, false) * invEm || 0.05;
  }

  // Parse cmap & determine which glyphs to compile
  const fullCmap = parseCmap(view, cmap.offset);
  const activeCmap = new Map<number, number>();
  const glyphSet = new Set<number>([0]);
  const maxGlyphs = options.maxGlyphs ?? 4096;

  if (options.codePoints) {
    for (const cp of options.codePoints) {
      const gid = fullCmap.get(cp);
      if (gid !== undefined && gid < numGlyphs) {
        activeCmap.set(cp, gid);
        glyphSet.add(gid);
      }
    }
  } else {
    for (const [cp, gid] of fullCmap) {
      if (gid < numGlyphs && glyphSet.size < maxGlyphs) {
        activeCmap.set(cp, gid);
        glyphSet.add(gid);
      }
    }
  }

  // Parse optional kern Format 0 table
  const kernMap = new Map<number, number>(); // key = (left << 16) | right
  const kern = tables.get('kern');
  if (kern && kern.length >= 4) {
    const nTables = view.getUint16(kern.offset + 2, false);
    let kOff = kern.offset + 4;
    for (let t = 0; t < nTables && kOff + 6 <= kern.offset + kern.length; t++) {
      const len = view.getUint16(kOff + 2, false);
      const cov = view.getUint16(kOff + 4, false);
      const format = cov >>> 8;
      if (format === 0 && (cov & 1) !== 0 && kOff + 14 <= kern.offset + kern.length) {
        const nPairs = view.getUint16(kOff + 6, false);
        let pOff = kOff + 14;
        for (let i = 0; i < nPairs && pOff + 6 <= kOff + len; i++) {
          const left = view.getUint16(pOff, false);
          const right = view.getUint16(pOff + 2, false);
          const val = view.getInt16(pOff + 4, false) * invEm;
          if (val !== 0) kernMap.set(((left << 16) | right) >>> 0, val);
          pOff += 6;
        }
      }
      kOff += len;
    }
  }

  // Compile glyphs into Slug curve & band textures using slugfont.exe's exact strategy
  const atlas = new SlugTextureAtlasBuilder(options.curveFormat ?? 'rgba16float');
  const glyphs = new Array<SlugGlyphData>(numGlyphs);
  const maxBands = options.maxBands ?? 32;
  const polyVertexCount = options.polyVertexCount ?? 4;
  const polyEdgeFactor = options.polyEdgeFactor ?? 1.0;
  const outlineSize = options.outlineSize && options.outlineSize > 0 ? options.outlineSize : 0;
  const outlineMiterLimit = Math.max(1.0, options.outlineMiterLimit ?? 4.0);
  const outlineJoin = options.outlineJoin ?? 'bevel';
  const savedContours = outlineSize > 0 ? new Map<number, Contour[]>() : null;

  const emptyGlyph = (gid: number): SlugGlyphData => ({
    glyphIndex: gid,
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
    advanceWidth: advances[gid] ?? 0,
    verticalAdvance: 0,
    leftSideBearing: lsbs[gid] ?? 0,
    verticalOriginY: 0,
    topSideBearing: 0,
    kernStart: 0,
    kernCount: 0,
    baseAnchorStart: 0,
    baseAnchorCount: 0,
    markAnchorStart: 0,
    markAnchorCount: 0,
    sequenceStartWord: 0,
    sequenceCount: 0,
    alternateStart: 0,
    alternateCount: 0,
  });

  for (let gid = 0; gid < numGlyphs; gid++) {
    if (!glyphSet.has(gid)) {
      glyphs[gid] = emptyGlyph(gid);
      continue;
    }
    const contours = extractGlyphContours(view, glyf.offset, locaOffsets, gid, unitsPerEm);
    if (contours.length === 0) {
      glyphs[gid] = emptyGlyph(gid);
      continue;
    }
    if (savedContours) savedContours.set(gid, contours);
    const shape = atlas.addShape(contours, {
      maxBands,
      tightPolygon: polyVertexCount > 0,
      polyVertexCount,
      polyEdgeFactor,
      dedupCurves: true,
      // Font rendering uses standard quadratic pipeline by default for uniform batching
      disableLinearFastPath: true,
    });
    glyphs[gid] = {
      ...shape,
      glyphIndex: gid,
      advanceWidth: advances[gid],
      verticalAdvance: 0,
      leftSideBearing: lsbs[gid],
      verticalOriginY: shape.bounds.maxY,
      topSideBearing: shape.bounds.maxY,
      kernStart: 0,
      kernCount: 0,
      baseAnchorStart: 0,
      baseAnchorCount: 0,
      markAnchorStart: 0,
      markAnchorCount: 0,
      sequenceStartWord: 0,
      sequenceCount: 0,
      alternateStart: 0,
      alternateCount: 0,
    };
  }

  // Optional second pass: precompiled geometric outline glyph table (`slugfont.exe -outline`, `sub_1400069e0`)
  let outlineGlyphs: SlugGlyphData[] | undefined;
  if (outlineSize > 0 && savedContours) {
    metrics.outlineSize = outlineSize;
    metrics.outlineMiterLimit = outlineMiterLimit;
    metrics.outlineJoin = outlineJoin;
    atlas.resetCurveDedupCache();
    outlineGlyphs = new Array<SlugGlyphData>(numGlyphs);
    for (let gid = 0; gid < numGlyphs; gid++) {
      const contours = savedContours.get(gid);
      if (!contours) {
        outlineGlyphs[gid] = emptyGlyph(gid);
        continue;
      }
      const expanded = offsetContours(contours, outlineSize, outlineMiterLimit, outlineJoin);
      if (expanded.length === 0) {
        outlineGlyphs[gid] = emptyGlyph(gid);
        continue;
      }
      const oShape = atlas.addShape(expanded, {
        maxBands,
        tightPolygon: polyVertexCount > 0,
        polyVertexCount,
        polyEdgeFactor,
        dedupCurves: true,
        disableLinearFastPath: true,
      });
      outlineGlyphs[gid] = {
        ...glyphs[gid],
        ...oShape,
      };
    }
  }

  const textures = atlas.buildTextures();

  return {
    kind: 'font',
    version: 0x0760,
    metrics,
    textures,
    glyphs,
    outlineGlyphs,
    getGlyphIndex(codePoint: number): number {
      return activeCmap.get(codePoint) ?? 0;
    },
    getKerning(leftGlyph: number, rightGlyph: number): number {
      return kernMap.get(((leftGlyph << 16) | rightGlyph) >>> 0) ?? 0;
    },
    getColorLayers(): null {
      return null;
    },
    getBaseAnchors() {
      return [];
    },
    getMarkAnchors() {
      return [];
    },
    getSequenceRules() {
      return [];
    },
    getAlternates() {
      return [];
    },
  };
}
