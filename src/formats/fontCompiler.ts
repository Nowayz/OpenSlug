/**
 * Full Ahead-of-Time OpenType/TrueType (`.ttf` / `.otf` / `.ttc`) -> `.slug` v7.6 Font Compiler.
 *
 * Clean-room TypeScript implementation of Terathon `slugfont.exe`:
 * - Supports BOTH TrueType (`glyf` simple + composite) and OpenType CFF (`CFF ` v1 Type 2 CharStrings)
 * - Extracts full `cmap` (fmt 12 + fmt 4), metrics (`head`/`hhea`/`OS/2`/`post`/`name`/`vhea`/`vmtx`/`VORG`/`MATH`),
 *   `GPOS` (`kern`/`vkrn`/`mark`/`abvm`/`blwm`/`mkmk`), legacy `kern`, `GSUB` (alternates, `ccmp` decompositions,
 *   ligatures, contextual lookahead/backtrack `ccmp` with sorted glyph class pool), `GDEF` ligature carets,
 *   and `COLR` v0 + `CPAL` v0/v1 multi-layer color emoji!
 * - Compiles optimal 3..6-vertex convex bounding polygons, independent minimax bands, 512-bucket curve dedup,
 *   automatic `emOrigin` fp16 precision shifting, pre-baked unit bar glyph (`UNDR`/`STRK`),
 *   optional `-outline` parallel glyph table (`offsetContours`), optional `-contours` RLE table,
 *   and `.slug` v7.6 `'COMP'` LZ77 compression!
 */

import type {
  Contour,
  CurveTextureFormat,
  QuadraticCurve,
  SlugFontData,
  SlugFontMetrics,
  SlugShapeData,
} from '../core/types';
import { SlugTextureAtlasBuilder } from '../core/bandBuilder';
import { offsetContours } from '../core/math';
import { parseCffTable } from './cffParser';
import { extractOpenTypeTables, type SfntTableEntry } from './opentypeTables';
import { encodeSlugFont, type FontGlyphEncodeRecord } from './slugWriter';
import { parseSlugFont } from './slugParser';

export interface CompileSlugFontOptions {
  /** Curve texture precision (`'rgba16float'` = `'HLF4'` default, or `'rgba32float'` = `'FLT4'`). */
  curveFormat?: CurveTextureFormat;
  /** Maximum bands per axis (`1..32`). Default: `32`. */
  maxBands?: number;
  /** Maximum bounding polygon vertices (`0` = AABB, `3..6`). Default: `4`. */
  polyVertexCount?: number;
  /** Diagonal cost penalty multiplier (`>= 0`). Default: `1.0`. */
  polyEdgeFactor?: number;
  /** Optional precompiled outline expansion radius in em units (`-outline`). Default: `0` (off). */
  outlineSize?: number;
  /** Outline miter limit (`>= 1.0`, `-miter`). Default: `4.0`. */
  outlineMiterLimit?: number;
  /** Outline corner join style (`'bevel'` or `'round'`). Default: `'bevel'`. */
  outlineJoin?: 'bevel' | 'round';
  /** Embed RLE contour curve table (`-contours`, `font + 0x24`). Default: `false`. */
  embedContours?: boolean;
  /** Extract horizontal & vertical kerning (`GPOS` / `kern`). Default: `true`. */
  enableKern?: boolean;
  /** Extract `GPOS` mark-to-base & mark-to-mark anchors. Default: `true`. */
  enableMark?: boolean;
  /** Extract `GSUB` ligature/composition sequences & decompositions. Default: `true`. */
  enableSeq?: boolean;
  /** Extract `GSUB` typographic/Arabic/vertical alternates. Default: `true`. */
  enableAlt?: boolean;
  /** Extract `COLR`/`CPAL` color emoji layers. Default: `true`. */
  enableLayer?: boolean;
  /** Compress curve & band texture blobs with `.slug` LZ77 `'COMP'`. Default: `true`. */
  compress?: boolean;
  /** Font face index inside a `.ttc` TrueType Collection. Default: `0`. */
  faceIndex?: number;
}

export interface FontCompileStats {
  familyName: string;
  styleName: string;
  outlineFormat: 'glyf' | 'CFF';
  glyphCount: number;
  mappedCodePoints: number;
  nonEmptyGlyphs: number;
  kernPairs: number;
  vkernPairs: number;
  baseAnchorGlyphs: number;
  markAnchorGlyphs: number;
  sequenceGlyphs: number;
  alternateGlyphs: number;
  decompGlyphs: number;
  colorLayerGlyphs: number;
  caretGlyphs: number;
  curveTexSize: [number, number];
  bandTexSize: [number, number];
  outputBytes: number;
}

export interface CompileSlugFontResult {
  bytes: Uint8Array;
  font: SlugFontData;
  stats: FontCompileStats;
}

function readTag4(bytes: Uint8Array, off: number): string {
  return String.fromCharCode(bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]);
}

function readNameString(bytes: Uint8Array, view: DataView, nameOff: number, targetId: number): string | null {
  if (nameOff + 6 > bytes.length) return null;
  const count = view.getUint16(nameOff + 2, false);
  const strOff = nameOff + view.getUint16(nameOff + 4, false);
  let fallback: string | null = null;
  for (let i = 0; i < count; i++) {
    const rec = nameOff + 6 + i * 12;
    if (rec + 12 > bytes.length) break;
    const plat = view.getUint16(rec, false);
    const enc = view.getUint16(rec + 2, false);
    const lang = view.getUint16(rec + 4, false);
    const nameId = view.getUint16(rec + 6, false);
    const len = view.getUint16(rec + 8, false);
    const off = strOff + view.getUint16(rec + 10, false);
    if (nameId !== targetId || off + len > bytes.length) continue;

    if (plat === 3 && (enc === 1 || enc === 10)) {
      let s = '';
      for (let k = 0; k + 1 < len; k += 2) {
        s += String.fromCharCode(view.getUint16(off + k, false));
      }
      if (lang === 0x0409) return s;
      if (!fallback) fallback = s;
    } else if (plat === 1 && enc === 0 && !fallback) {
      let s = '';
      for (let k = 0; k < len; k++) s += String.fromCharCode(bytes[off + k]);
      fallback = s;
    }
  }
  return fallback;
}

function parseCmapFull(view: DataView, cmapOff: number, glyphCount: number): Map<number, number> {
  const map = new Map<number, number>();
  const numTables = view.getUint16(cmapOff + 2, false);
  let fmt12Off = -1;
  let fmt4Off = -1;

  for (let i = 0; i < numTables; i++) {
    const rec = cmapOff + 4 + i * 8;
    const plat = view.getUint16(rec, false);
    const enc = view.getUint16(rec + 2, false);
    const subOff = cmapOff + view.getUint32(rec + 4, false);
    const fmt = view.getUint16(subOff, false);
    if (fmt === 12 && (plat === 0 || (plat === 3 && enc === 10))) fmt12Off = subOff;
    if (fmt === 4 && (plat === 0 || (plat === 3 && enc === 1)) && fmt4Off < 0) fmt4Off = subOff;
  }

  if (fmt12Off >= 0) {
    const nGroups = view.getUint32(fmt12Off + 12, false);
    for (let i = 0; i < nGroups; i++) {
      const go = fmt12Off + 16 + i * 12;
      const startC = view.getUint32(go, false);
      const endC = view.getUint32(go + 4, false);
      const startG = view.getUint32(go + 8, false);
      const span = Math.min(endC - startC, 0x10ffff - startC);
      for (let d = 0; d <= span; d++) {
        const gid = startG + d;
        if (gid > 0 && gid < glyphCount) map.set(startC + d, gid);
      }
    }
  } else if (fmt4Off >= 0) {
    const segCount = view.getUint16(fmt4Off + 6, false) >>> 1;
    const endOff = fmt4Off + 14;
    const startOff = endOff + segCount * 2 + 2;
    const deltaOff = startOff + segCount * 2;
    const rangeOff = deltaOff + segCount * 2;

    for (let s = 0; s < segCount; s++) {
      const endCode = view.getUint16(endOff + s * 2, false);
      const startCode = view.getUint16(startOff + s * 2, false);
      if (startCode === 0xffff) break;
      const idDelta = view.getInt16(deltaOff + s * 2, false);
      const idRangeOffset = view.getUint16(rangeOff + s * 2, false);

      for (let cp = startCode; cp <= endCode; cp++) {
        let gid = 0;
        if (idRangeOffset === 0) {
          gid = (cp + idDelta) & 0xffff;
        } else {
          const ro = rangeOff + s * 2 + idRangeOffset + (cp - startCode) * 2;
          const raw = view.getUint16(ro, false);
          if (raw !== 0) gid = (raw + idDelta) & 0xffff;
        }
        if (gid > 0 && gid < glyphCount) map.set(cp, gid);
      }
    }
  }
  return map;
}

interface RawPoint {
  x: number;
  y: number;
  onCurve: boolean;
}

function buildContoursFromTrueTypePoints(
  pts: RawPoint[],
  endPts: number[],
  scale: number
): Contour[] {
  const contours: Contour[] = [];
  let start = 0;
  for (const end of endPts) {
    const n = end - start + 1;
    if (n >= 2) {
      const cPts = pts.slice(start, end + 1);
      const curves: QuadraticCurve[] = [];

      let firstOn = -1;
      for (let i = 0; i < n; i++) {
        if (cPts[i].onCurve) { firstOn = i; break; }
      }

      let curX: number;
      let curY: number;
      let idx: number;
      if (firstOn >= 0) {
        curX = cPts[firstOn].x * scale;
        curY = cPts[firstOn].y * scale;
        idx = (firstOn + 1) % n;
      } else {
        curX = 0.5 * (cPts[n - 1].x + cPts[0].x) * scale;
        curY = 0.5 * (cPts[n - 1].y + cPts[0].y) * scale;
        idx = 0;
      }

      const startX = curX;
      const startY = curY;
      let steps = 0;

      while (steps < n) {
        const p = cPts[idx];
        const px = p.x * scale;
        const py = p.y * scale;
        if (p.onCurve) {
          if (Math.hypot(px - curX, py - curY) > 1e-7) {
            curves.push({ x1: curX, y1: curY, x2: px, y2: py, x3: px, y3: py, isLine: true });
          }
          curX = px;
          curY = py;
          idx = (idx + 1) % n;
          steps++;
        } else {
          const nextIdx = (idx + 1) % n;
          const np = cPts[nextIdx];
          if (np.onCurve) {
            const nx = np.x * scale;
            const ny = np.y * scale;
            curves.push({ x1: curX, y1: curY, x2: px, y2: py, x3: nx, y3: ny });
            curX = nx;
            curY = ny;
            idx = (nextIdx + 1) % n;
            steps += 2;
          } else {
            const mx = 0.5 * (p.x + np.x) * scale;
            const my = 0.5 * (p.y + np.y) * scale;
            curves.push({ x1: curX, y1: curY, x2: px, y2: py, x3: mx, y3: my });
            curX = mx;
            curY = my;
            idx = nextIdx;
            steps++;
          }
        }
      }

      if (Math.hypot(startX - curX, startY - curY) > 1e-6) {
        curves.push({ x1: curX, y1: curY, x2: startX, y2: startY, x3: startX, y3: startY, isLine: true });
      }
      if (curves.length > 0) contours.push({ curves });
    }
    start = end + 1;
  }
  return contours;
}

// Reusable scratch buffers for `readGlyfRaw` simple-glyph decoding (synchronous)
let _fcGlyfCap = 256;
let _fcGlyfFlags = new Uint8Array(_fcGlyfCap);
let _fcGlyfXs = new Int32Array(_fcGlyfCap);
let _fcGlyfYs = new Int32Array(_fcGlyfCap);

function readGlyfRaw(
  bytes: Uint8Array,
  view: DataView,
  glyfOff: number,
  locaOff: number,
  isLongLoca: boolean,
  gid: number,
  depth = 0
): { pts: RawPoint[]; endPts: number[] } | null {
  if (depth > 8) return null;
  const gStart = isLongLoca
    ? view.getUint32(locaOff + gid * 4, false)
    : view.getUint16(locaOff + gid * 2, false) * 2;
  const gEnd = isLongLoca
    ? view.getUint32(locaOff + (gid + 1) * 4, false)
    : view.getUint16(locaOff + (gid + 1) * 2, false) * 2;
  if (gEnd <= gStart || glyfOff + gEnd > bytes.length) return null;

  const off = glyfOff + gStart;
  const numContours = view.getInt16(off, false);

  if (numContours > 0) {
    const endPts: number[] = new Array(numContours);
    for (let i = 0; i < numContours; i++) endPts[i] = view.getUint16(off + 10 + i * 2, false);
    const numPts = endPts[numContours - 1] + 1;
    let p = off + 10 + numContours * 2;
    const instrLen = view.getUint16(p, false);
    p += 2 + instrLen;

    if (numPts > _fcGlyfCap) {
      let next = _fcGlyfCap * 2;
      while (next < numPts) next *= 2;
      _fcGlyfFlags = new Uint8Array(next);
      _fcGlyfXs = new Int32Array(next);
      _fcGlyfYs = new Int32Array(next);
      _fcGlyfCap = next;
    }
    const flags = _fcGlyfFlags;
    for (let i = 0; i < numPts; i++) {
      const f = bytes[p++];
      flags[i] = f;
      if (f & 8) {
        const rep = bytes[p++];
        for (let r = 0; r < rep && i + 1 < numPts; r++) flags[++i] = f;
      }
    }

    const xs = _fcGlyfXs;
    let x = 0;
    for (let i = 0; i < numPts; i++) {
      const f = flags[i];
      if (f & 2) {
        const dx = bytes[p++];
        x += (f & 16) ? dx : -dx;
      } else if (!(f & 16)) {
        x += view.getInt16(p, false);
        p += 2;
      }
      xs[i] = x;
    }

    const ys = _fcGlyfYs;
    let y = 0;
    for (let i = 0; i < numPts; i++) {
      const f = flags[i];
      if (f & 4) {
        const dy = bytes[p++];
        y += (f & 32) ? dy : -dy;
      } else if (!(f & 32)) {
        y += view.getInt16(p, false);
        p += 2;
      }
      ys[i] = y;
    }

    const pts: RawPoint[] = new Array(numPts);
    for (let i = 0; i < numPts; i++) {
      pts[i] = { x: xs[i], y: ys[i], onCurve: (flags[i] & 1) !== 0 };
    }
    return { pts, endPts };
  }

  if (numContours < 0) {
    // Composite glyph
    let p = off + 10;
    const allPts: RawPoint[] = [];
    const allEnds: number[] = [];

    for (;;) {
      if (p + 4 > glyfOff + gEnd) break;
      const flags = view.getUint16(p, false);
      const compGid = view.getUint16(p + 2, false);
      p += 4;

      let arg1 = 0, arg2 = 0;
      if (flags & 1) {
        arg1 = (flags & 2) ? view.getInt16(p, false) : view.getUint16(p, false);
        arg2 = (flags & 2) ? view.getInt16(p + 2, false) : view.getUint16(p + 2, false);
        p += 4;
      } else {
        arg1 = (flags & 2) ? view.getInt8(p) : bytes[p];
        arg2 = (flags & 2) ? view.getInt8(p + 1) : bytes[p + 1];
        p += 2;
      }

      let a = 1, b = 0, c = 0, d = 1;
      if (flags & 8) {
        a = d = view.getInt16(p, false) / 16384;
        p += 2;
      } else if (flags & 64) {
        a = view.getInt16(p, false) / 16384;
        d = view.getInt16(p + 2, false) / 16384;
        p += 4;
      } else if (flags & 128) {
        a = view.getInt16(p, false) / 16384;
        b = view.getInt16(p + 2, false) / 16384;
        c = view.getInt16(p + 4, false) / 16384;
        d = view.getInt16(p + 6, false) / 16384;
        p += 8;
      }

      const sub = readGlyfRaw(bytes, view, glyfOff, locaOff, isLongLoca, compGid, depth + 1);
      if (sub) {
        let tx = 0, ty = 0;
        if (flags & 2) {
          tx = arg1;
          ty = arg2;
        } else if (arg1 < allPts.length && arg2 < sub.pts.length) {
          // Point-to-point alignment
          const basePt = allPts[arg1];
          const compPt = sub.pts[arg2];
          tx = basePt.x - (a * compPt.x + c * compPt.y);
          ty = basePt.y - (b * compPt.x + d * compPt.y);
        }
        const ptBase = allPts.length;
        for (const pt of sub.pts) {
          allPts.push({
            x: a * pt.x + c * pt.y + tx,
            y: b * pt.x + d * pt.y + ty,
            onCurve: pt.onCurve,
          });
        }
        for (const e of sub.endPts) allEnds.push(ptBase + e);
      }
      if (!(flags & 32)) break;
    }

    return allPts.length > 0 ? { pts: allPts, endPts: allEnds } : null;
  }

  return null;
}

/**
 * Compile any TrueType (`.ttf`), OpenType CFF (`.otf`), or TrueType Collection (`.ttc`) buffer
 * into a complete `.slug` v7.6 binary font file!
 */
export function compileFontToSlug(
  buffer: ArrayBuffer | Uint8Array,
  options: CompileSlugFontOptions = {}
): CompileSlugFontResult {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  // Handle TrueType Collection ('.ttc') header ('ttcf')
  let sfntOff = 0;
  if (bytes.length >= 16 && readTag4(bytes, 0) === 'ttcf') {
    const numFonts = view.getUint32(8, false);
    const faceIdx = Math.max(0, Math.min(numFonts - 1, options.faceIndex ?? 0));
    sfntOff = view.getUint32(12 + faceIdx * 4, false);
  }

  const numTables = view.getUint16(sfntOff + 4, false);
  const tables = new Map<string, SfntTableEntry>();
  for (let i = 0; i < numTables; i++) {
    const rec = sfntOff + 12 + i * 16;
    const tag = readTag4(bytes, rec);
    tables.set(tag, {
      offset: view.getUint32(rec + 8, false),
      length: view.getUint32(rec + 12, false),
    });
  }

  const head = tables.get('head');
  const hhea = tables.get('hhea');
  const maxp = tables.get('maxp');
  const hmtx = tables.get('hmtx');
  const cmapTab = tables.get('cmap');
  if (!head || !hhea || !maxp || !hmtx || !cmapTab) {
    throw new Error('Missing required SFNT tables (head, hhea, maxp, hmtx, cmap)');
  }

  const unitsPerEm = view.getUint16(head.offset + 18, false) || 1000;
  const invUpm = 1 / unitsPerEm;
  const bboxMinX = view.getInt16(head.offset + 36, false) * invUpm;
  const bboxMinY = view.getInt16(head.offset + 38, false) * invUpm;
  const bboxMaxX = view.getInt16(head.offset + 40, false) * invUpm;
  const bboxMaxY = view.getInt16(head.offset + 42, false) * invUpm;
  const isLongLoca = view.getInt16(head.offset + 50, false) !== 0;

  const glyphCount = view.getUint16(maxp.offset + 4, false);
  const ascent = view.getInt16(hhea.offset + 4, false) * invUpm;
  const descent = view.getInt16(hhea.offset + 6, false) * invUpm;
  const lineGap = view.getInt16(hhea.offset + 8, false) * invUpm;
  const numHMetrics = view.getUint16(hhea.offset + 34, false);

  // Horizontal advances
  const advances = new Float32Array(glyphCount);
  let lastAdv = 0.5;
  for (let i = 0; i < glyphCount; i++) {
    if (i < numHMetrics) {
      lastAdv = view.getUint16(hmtx.offset + i * 4, false) * invUpm;
    }
    advances[i] = lastAdv;
  }

  // Optional vertical metrics (`vhea`, `vmtx`, `VORG`)
  const vAdvances = new Float32Array(glyphCount).fill(1.0);
  const vOriginsY = new Float32Array(glyphCount).fill(ascent);
  const vhea = tables.get('vhea');
  const vmtx = tables.get('vmtx');
  if (vhea && vmtx && vhea.length >= 36) {
    const numVMetrics = view.getUint16(vhea.offset + 34, false);
    let lastVAdv = 1.0;
    for (let i = 0; i < glyphCount; i++) {
      if (i < numVMetrics && i * 4 + 2 <= vmtx.length) {
        lastVAdv = view.getUint16(vmtx.offset + i * 4, false) * invUpm;
      }
      vAdvances[i] = lastVAdv;
    }
  }
  const vorg = tables.get('VORG');
  if (vorg && vorg.length >= 8) {
    const defOriginY = view.getInt16(vorg.offset + 4, false) * invUpm;
    vOriginsY.fill(defOriginY);
    const numVertOrigins = view.getUint16(vorg.offset + 6, false);
    for (let i = 0; i < numVertOrigins && 8 + (i + 1) * 4 <= vorg.length; i++) {
      const gid = view.getUint16(vorg.offset + 8 + i * 4, false);
      const oy = view.getInt16(vorg.offset + 10 + i * 4, false) * invUpm;
      if (gid < glyphCount) vOriginsY[gid] = oy;
    }
  }

  // OS/2, post, name metrics
  const os2 = tables.get('OS/2');
  let typoAscent = ascent, typoDescent = descent, typoLineGap = lineGap;
  let capHeight = ascent * 0.72, exHeight = ascent * 0.52;
  let weightClass = 400, widthClass = 5, familyClass = 0;
  let subScaleX = 0.65, subScaleY = 0.65, subOffsetX = 0, subOffsetY = -0.14;
  let superScaleX = 0.65, superScaleY = 0.65, superOffsetX = 0, superOffsetY = 0.45;
  let strikeSize = 0.05, strikePos = 0.28;

  if (os2 && os2.length >= 78) {
    const o = os2.offset;
    const ver = view.getUint16(o, false);
    weightClass = view.getUint16(o + 4, false);
    widthClass = view.getUint16(o + 6, false);
    subScaleX = view.getInt16(o + 10, false) * invUpm || 0.65;
    subScaleY = view.getInt16(o + 12, false) * invUpm || 0.65;
    subOffsetX = view.getInt16(o + 14, false) * invUpm;
    subOffsetY = -view.getInt16(o + 16, false) * invUpm;
    superScaleX = view.getInt16(o + 18, false) * invUpm || 0.65;
    superScaleY = view.getInt16(o + 20, false) * invUpm || 0.65;
    superOffsetX = view.getInt16(o + 22, false) * invUpm;
    superOffsetY = view.getInt16(o + 24, false) * invUpm;
    strikeSize = Math.abs(view.getInt16(o + 26, false) * invUpm) || 0.05;
    // OpenType OS/2.yStrikeoutPosition is the TOP edge; `.slug` STRK stores the BOTTOM edge (`top - size`)!
    strikePos = view.getInt16(o + 28, false) * invUpm - strikeSize;
    familyClass = 0;
    typoAscent = view.getInt16(o + 68, false) * invUpm;
    typoDescent = view.getInt16(o + 70, false) * invUpm;
    typoLineGap = view.getInt16(o + 72, false) * invUpm;
    if (ver >= 2 && os2.length >= 90) {
      const sx = view.getInt16(o + 86, false) * invUpm;
      const sc = view.getInt16(o + 88, false) * invUpm;
      if (sx > 0) exHeight = sx;
      if (sc > 0) capHeight = sc;
    }
  }

  let underlinePos = -0.15, underlineSize = 0.05, slantAngle = 0;
  const post = tables.get('post');
  if (post && post.length >= 12) {
    // OpenType `post.italicAngle` is negative degrees CCW; `.slug` SLNT stores positive radians!
    const italicDeg = view.getInt32(post.offset + 4, false) / 65536;
    slantAngle = italicDeg !== 0 ? (-italicDeg * Math.PI) / 180 : 0;
    underlineSize = Math.abs(view.getInt16(post.offset + 10, false) * invUpm) || 0.05;
    // OpenType `post.underlinePosition` is the TOP edge; `.slug` UNDR stores the BOTTOM edge (`top - size`)!
    underlinePos = view.getInt16(post.offset + 8, false) * invUpm - underlineSize;
  }

  const nameTab = tables.get('name');
  const familyName = (nameTab && readNameString(bytes, view, nameTab.offset, 1)) || 'OpenSlugFont';
  const styleName = (nameTab && readNameString(bytes, view, nameTab.offset, 2)) || 'Regular';

  // Outline source: TrueType `glyf` + `loca` OR OpenType `CFF `
  const glyfTab = tables.get('glyf');
  const locaTab = tables.get('loca');
  const cffTab = tables.get('CFF ');
  let outlineFormat: 'glyf' | 'CFF';
  let cffParsed: ReturnType<typeof parseCffTable> = null;
  if (glyfTab && locaTab) {
    outlineFormat = 'glyf';
  } else if (cffTab) {
    outlineFormat = 'CFF';
    cffParsed = parseCffTable(bytes, view, cffTab.offset, cffTab.length);
    if (!cffParsed) throw new Error('Failed to parse CFF table');
  } else {
    throw new Error('Font has neither glyf/loca (TrueType) nor CFF (OpenType) outlines');
  }

  // Extract cmap & all OpenType GPOS/GSUB/GDEF/COLR/CPAL/MATH tables
  const rawCmap = parseCmapFull(view, cmapTab.offset, glyphCount);
  const ot = extractOpenTypeTables(bytes, view, tables, glyphCount, unitsPerEm, {
    enableKern: options.enableKern,
    enableMark: options.enableMark,
    enableSeq: options.enableSeq,
    enableAlt: options.enableAlt,
    enableLayer: options.enableLayer,
    cmap: rawCmap,
  });

  // Live-glyph reachability compaction (matching `slugfont.exe`: keeps `.notdef`, `cmap`,
  // and all transitively reachable `COLR`, `GSUB` alternate/decomposition/sequence glyphs!)
  const live = new Uint8Array(glyphCount);
  live[0] = 1; // .notdef
  const queue: number[] = [0];
  const markLive = (g: number) => {
    if (g >= 0 && g < glyphCount && !live[g]) {
      live[g] = 1;
      queue.push(g);
    }
  };
  for (const g of rawCmap.values()) markLive(g);

  // Iterative closure across alternates, decompositions, COLR layers, and triggered sequences
  let changed = true;
  while (changed) {
    changed = false;
    while (queue.length > 0) {
      const g = queue.pop()!;
      const layers = ot.colorLayers.get(g);
      if (layers) {
        for (const l of layers) markLive(l.glyphIndex);
      }
      const dec = ot.decompositions.get(g);
      if (dec) {
        for (const dg of dec) markLive(dg);
      }
      const alts = ot.alternates.get(g);
      if (alts) {
        for (const a of alts) markLive(a.glyphIndex);
      }
    }
    for (const [triggerG, rules] of ot.sequences) {
      if (!live[triggerG]) continue;
      for (const r of rules) {
        let allInputsLive = true;
        for (const mg of r.matchGlyphs) {
          if ((mg & 0x80000000) === 0 && (mg >= glyphCount || !live[mg])) {
            allInputsLive = false;
            break;
          }
        }
        if (allInputsLive) {
          for (const og of r.outputGlyphs) {
            if (og >= 0 && og < glyphCount && !live[og]) {
              markLive(og);
              changed = true;
            }
          }
        }
      }
    }
  }

  const oldToNew = new Int32Array(glyphCount).fill(-1);
  const newToOld: number[] = [];
  for (let g = 0; g < glyphCount; g++) {
    if (live[g]) {
      oldToNew[g] = newToOld.length;
      newToOld.push(g);
    }
  }
  const compactCount = newToOld.length;

  // Remap cmap & glyphClassPool to compacted glyph IDs
  const cmap = new Map<number, number>();
  const glyphCodePoint = new Int32Array(compactCount).fill(-1);
  for (const [cp, oldG] of rawCmap) {
    const ng = oldToNew[oldG];
    if (ng > 0) {
      cmap.set(cp, ng);
      if (glyphCodePoint[ng] < 0) glyphCodePoint[ng] = cp;
    }
  }

  const remappedClassPoolWords: number[] = [];
  const oldClassOffToNew = new Map<number, number>();
  {
    const rawPool = ot.glyphClassPool;
    let p = 0;
    while (p < rawPool.length) {
      const len = rawPool[p];
      const remapped: number[] = [];
      for (let k = 0; k < len && p + 1 + k < rawPool.length; k++) {
        const ng = oldToNew[rawPool[p + 1 + k]];
        if (ng >= 0) remapped.push(ng);
      }
      remapped.sort((a, b) => a - b);
      // Deduplicate sorted glyph IDs
      const uniq: number[] = [];
      for (let k = 0; k < remapped.length; k++) {
        if (k === 0 || remapped[k] !== remapped[k - 1]) uniq.push(remapped[k]);
      }
      const newOff = remappedClassPoolWords.length;
      oldClassOffToNew.set(p, newOff);
      remappedClassPoolWords.push(uniq.length);
      for (const ug of uniq) remappedClassPoolWords.push(ug);
      p += 1 + len;
    }
  }
  const remapRef = (w: number): number => {
    if ((w & 0x80000000) !== 0) {
      const oldOff = w & 0x7fffffff;
      const newOff = oldClassOffToNew.get(oldOff);
      return newOff !== undefined ? ((0x80000000 | newOff) >>> 0) : -1;
    }
    return w < glyphCount ? oldToNew[w] : -1;
  };

  // Synthesize ligature carets when `GDEF.LigCaretList` is empty (matching `slugfont.exe`)
  const synthesizedCarets = new Map<number, number[]>();
  const isRtlCp = (cp: number) =>
    (cp >= 0x0590 && cp <= 0x08ff) || (cp >= 0xfb1d && cp <= 0xfdff) || (cp >= 0xfe70 && cp <= 0xfeff);

  // Compile all live glyph contours into Slug curve & band textures!
  const curveFormat = options.curveFormat ?? 'rgba16float';
  const maxBands = Math.max(1, Math.min(32, options.maxBands ?? 32));
  const polyVertexCount = Math.max(0, Math.min(6, options.polyVertexCount ?? 4));
  const polyEdgeFactor = Math.max(0, options.polyEdgeFactor ?? 1.0);
  const outlineSize = Math.max(0, options.outlineSize ?? 0);
  const outlineMiterLimit = Math.max(1.0, options.outlineMiterLimit ?? 4.0);
  const outlineJoin = options.outlineJoin ?? 'bevel';
  const embedContours = options.embedContours ?? false;
  const hasOutline = outlineSize > 0;

  const atlas = new SlugTextureAtlasBuilder(curveFormat);
  const allContours: Array<Contour[] | null> = new Array(compactCount).fill(null);
  const records: FontGlyphEncodeRecord[] = new Array(compactCount);
  let nonEmptyGlyphs = 0;
  let unionMinX = Infinity, unionMinY = Infinity, unionMaxX = -Infinity, unionMaxY = -Infinity;

  const emptyShape = (): SlugShapeData => ({
    bounds: { minX: 0, minY: 0, maxX: 0, maxY: 0 },
    bandLocX: 0, bandLocY: 0, bandCountX: 0, bandCountY: 0,
    bandScaleX: 0, bandScaleY: 0, shaderFlags: 0,
    polygon: new Float32Array(0),
  });

  for (let ngid = 0; ngid < compactCount; ngid++) {
    const oldGid = newToOld[ngid];
    let contours: Contour[] = [];
    if (outlineFormat === 'glyf') {
      const raw = readGlyfRaw(bytes, view, glyfTab!.offset, locaTab!.offset, isLongLoca, oldGid);
      if (raw) contours = buildContoursFromTrueTypePoints(raw.pts, raw.endPts, invUpm);
    } else if (cffParsed) {
      contours = cffParsed.getGlyphContours(oldGid, invUpm);
    }

    let shape: SlugShapeData;
    let contourCurveCount = 0;
    let contourRleWords: number[] | undefined;

    if (contours.length > 0) {
      allContours[ngid] = contours;
      nonEmptyGlyphs++;
      shape = atlas.addShape(contours, {
        maxBands,
        tightPolygon: polyVertexCount > 0,
        polyVertexCount,
        polyEdgeFactor,
        disableLinearFastPath: true, // Font text shader uses quadratic curve path
        dedupCurves: true,
        autoEmOrigin: true,
        onContourRuns: embedContours
          ? (runs, total) => {
              contourRleWords = runs;
              contourCurveCount = total;
            }
          : undefined,
      });
      if (shape.bounds.maxX > shape.bounds.minX || shape.bounds.maxY > shape.bounds.minY) {
        if (shape.bounds.minX < unionMinX) unionMinX = shape.bounds.minX;
        if (shape.bounds.minY < unionMinY) unionMinY = shape.bounds.minY;
        if (shape.bounds.maxX > unionMaxX) unionMaxX = shape.bounds.maxX;
        if (shape.bounds.maxY > unionMaxY) unionMaxY = shape.bounds.maxY;
      }
    } else {
      shape = emptyShape();
    }

    // Remap per-glyph OpenType references from `oldGid` to compacted IDs
    const rawKMap = ot.kerning.get(oldGid);
    const kerning: Array<{ rightGlyph: number; value: number }> = [];
    if (rawKMap) {
      for (const [rg, val] of rawKMap) {
        const nrg = oldToNew[rg];
        if (nrg >= 0) kerning.push({ rightGlyph: nrg, value: val });
      }
    }
    const rawVKMap = ot.verticalKerning.get(oldGid);
    const verticalKerning: Array<{ bottomGlyph: number; value: number }> = [];
    if (rawVKMap) {
      for (const [bg, val] of rawVKMap) {
        const nbg = oldToNew[bg];
        if (nbg >= 0) verticalKerning.push({ bottomGlyph: nbg, value: val });
      }
    }
    const rawDecomp = ot.decompositions.get(oldGid);
    const decomposition = rawDecomp
      ? rawDecomp.map((g) => oldToNew[g]).filter((g) => g >= 0)
      : undefined;
    const rawLayers = ot.colorLayers.get(oldGid);
    const colorLayers = rawLayers
      ? rawLayers
          .map((l) => ({ glyphIndex: oldToNew[l.glyphIndex], color: l.color }))
          .filter((l) => l.glyphIndex >= 0)
      : undefined;
    const rawAlts = ot.alternates.get(oldGid);
    const alternates = rawAlts
      ? rawAlts
          .map((a) => ({ featureMask: a.featureMask, glyphIndex: oldToNew[a.glyphIndex] }))
          .filter((a) => a.glyphIndex >= 0)
      : undefined;
    const rawSeqs = ot.sequences.get(oldGid);
    const sequences: typeof rawSeqs = [];
    if (rawSeqs) {
      for (const r of rawSeqs) {
        const matchGlyphs = r.matchGlyphs.map(remapRef);
        const backtrackGlyphs = r.backtrackGlyphs.map(remapRef);
        const lookaheadGlyphs = r.lookaheadGlyphs.map(remapRef);
        const outputGlyphs = r.outputGlyphs.map((g) => oldToNew[g]);
        if (
          matchGlyphs.every((x) => x !== -1) &&
          backtrackGlyphs.every((x) => x !== -1) &&
          lookaheadGlyphs.every((x) => x !== -1) &&
          outputGlyphs.every((x) => x >= 0)
        ) {
          sequences.push({
            featureFlag: r.featureFlag,
            matchGlyphs,
            backtrackGlyphs,
            lookaheadGlyphs,
            actionCode: r.actionCode,
            outputGlyphs,
          });
          // Synthesize carets for multi-glyph ligatures if GDEF didn't supply explicit carets
          if (
            r.actionCode === 0 &&
            outputGlyphs.length === 1 &&
            matchGlyphs.length >= 1 &&
            matchGlyphs.every((x) => (x & 0x80000000) === 0)
          ) {
            const ligG = outputGlyphs[0];
            if (!ot.ligatureCarets.has(newToOld[ligG]) && !synthesizedCarets.has(ligG)) {
              const compOldIds = [oldGid, ...r.matchGlyphs];
              const compAdvs = compOldIds.map((g) => Math.max(0.01, advances[g]));
              const sumAdv = compAdvs.reduce((a, b) => a + b, 0);
              const ligAdv = advances[newToOld[ligG]];
              if (sumAdv > 0 && ligAdv > 0) {
                const rtl = isRtlCp(glyphCodePoint[ngid]) || isRtlCp(glyphCodePoint[ligG]);
                const carets: number[] = [];
                let acc = 0;
                for (let k = 0; k < compAdvs.length - 1; k++) {
                  acc += compAdvs[k];
                  const frac = acc / sumAdv;
                  carets.push(rtl ? ligAdv * (1 - frac) : ligAdv * frac);
                }
                synthesizedCarets.set(ligG, carets);
              }
            }
          }
        }
      }
    }

    records[ngid] = {
      shape,
      advanceWidth: advances[oldGid],
      verticalAdvance: vAdvances[oldGid],
      verticalOriginY: vOriginsY[oldGid],
      contourCurveCount,
      contourRleWords,
      decomposition: decomposition && decomposition.length > 0 ? decomposition : undefined,
      colorLayers: colorLayers && colorLayers.length > 0 ? colorLayers : undefined,
      baseAnchors: ot.baseAnchors.get(oldGid),
      markAnchors: ot.markAnchors.get(oldGid),
      kerning: kerning.length > 0 ? kerning : undefined,
      verticalKerning: verticalKerning.length > 0 ? verticalKerning : undefined,
      sequences: sequences.length > 0 ? sequences : undefined,
      alternates: alternates && alternates.length > 0 ? alternates : undefined,
      ligatureCarets: ot.ligatureCarets.get(oldGid),
    };
  }

  // Attach synthesized ligature carets where explicit GDEF carets weren't present
  let caretGlyphCount = ot.ligatureCarets.size;
  for (const [ligG, carets] of synthesizedCarets) {
    if (!records[ligG].ligatureCarets) {
      records[ligG].ligatureCarets = carets;
      caretGlyphCount++;
    }
  }

  // Optional parallel precompiled `-outline` glyph table (reset curve dedup bucket matching slugfont.exe!)
  if (hasOutline) {
    atlas.resetCurveDedupCache();
    for (let ngid = 0; ngid < compactCount; ngid++) {
      const contours = allContours[ngid];
      if (!contours || contours.length === 0) {
        records[ngid].outlineShape = emptyShape();
        continue;
      }
      const expanded = offsetContours(contours, outlineSize, outlineMiterLimit, outlineJoin);
      let outCurveCount = 0;
      let outRleWords: number[] | undefined;
      records[ngid].outlineShape =
        expanded.length > 0
          ? atlas.addShape(expanded, {
              maxBands,
              tightPolygon: polyVertexCount > 0,
              polyVertexCount,
              polyEdgeFactor,
              disableLinearFastPath: true,
              dedupCurves: true,
              autoEmOrigin: true,
              onContourRuns: embedContours
                ? (runs, total) => {
                    outRleWords = runs;
                    outCurveCount = total;
                  }
                : undefined,
            })
          : emptyShape();
      records[ngid].outlineContourCurveCount = outCurveCount;
      records[ngid].outlineContourRleWords = outRleWords;
    }
  }

  // Bake precompiled 1×1 unit bar glyph for `'UNDR'` / `'STRK'` (`SlugVulkan.exe` BuildBarGeometry)
  const unitBarLoc = atlas.addUnitBarShape();
  const textures = atlas.buildTextures();

  // Compute Terathon-exact `AXIS` fallback from `'='` (`U+003D`) vertical midpoint when `MATH` table is absent!
  let mathAxisHeight = ot.mathAxisHeight;
  if (mathAxisHeight === undefined) {
    const eqGid = cmap.get(0x003d);
    if (eqGid !== undefined && eqGid < compactCount) {
      const eb = records[eqGid].shape.bounds;
      mathAxisHeight = eb.maxY > eb.minY ? 0.5 * (eb.minY + eb.maxY) : 0;
    } else {
      mathAxisHeight = 0;
    }
  }

  const finalBounds = Number.isFinite(unionMinX)
    ? { minX: unionMinX, minY: unionMinY, maxX: unionMaxX, maxY: unionMaxY }
    : { minX: bboxMinX, minY: bboxMinY, maxX: bboxMaxX, maxY: bboxMaxY };

  const metrics: SlugFontMetrics = {
    familyName,
    styleName,
    ascent,
    descent,
    lineGap,
    typoAscent,
    typoDescent,
    typoLineGap,
    capHeight,
    exHeight,
    mathAxisHeight,
    bounds: finalBounds,
    underlineSize,
    underlinePosition: underlinePos,
    underlineBandLoc: [unitBarLoc.bandLocX, unitBarLoc.bandLocY],
    strikethroughSize: strikeSize,
    strikethroughPosition: strikePos,
    strikethroughBandLoc: [unitBarLoc.bandLocX, unitBarLoc.bandLocY],
    slantAngle,
    subScaleX,
    subScaleY,
    subOffsetX,
    subOffsetY,
    superScaleX,
    superScaleY,
    superOffsetX,
    superOffsetY,
    weightClass,
    widthClass,
    familyClass,
    polyVertexCount,
    polyEdgeFactor,
    ...(hasOutline ? { outlineSize, outlineMiterLimit, outlineJoin } : {}),
  };

  const outBytes = encodeSlugFont(
    {
      metrics,
      textures,
      cmap,
      glyphs: records,
      glyphClassPool: new Uint32Array(remappedClassPoolWords),
      hasOutlineTable: hasOutline,
      hasContourTable: embedContours,
    },
    { compress: options.compress ?? true }
  );

  // Parse back through `parseSlugFont` so caller gets a verified `SlugFontData` handle immediately!
  const font = parseSlugFont(outBytes);

  let kernPairs = 0;
  let vkernPairs = 0;
  let baseAnchorGlyphs = 0;
  let markAnchorGlyphs = 0;
  let sequenceGlyphs = 0;
  let alternateGlyphs = 0;
  let decompGlyphs = 0;
  let colorLayerGlyphs = 0;
  for (const rec of records) {
    if (rec.kerning) kernPairs += rec.kerning.length;
    if (rec.verticalKerning) vkernPairs += rec.verticalKerning.length;
    if (rec.baseAnchors?.length) baseAnchorGlyphs++;
    if (rec.markAnchors?.length) markAnchorGlyphs++;
    if (rec.sequences?.length) sequenceGlyphs++;
    if (rec.alternates?.length) alternateGlyphs++;
    if (rec.decomposition?.length) decompGlyphs++;
    if (rec.colorLayers?.length) colorLayerGlyphs++;
  }

  return {
    bytes: outBytes,
    font,
    stats: {
      familyName,
      styleName,
      outlineFormat,
      glyphCount: compactCount,
      mappedCodePoints: cmap.size,
      nonEmptyGlyphs,
      kernPairs,
      vkernPairs,
      baseAnchorGlyphs,
      markAnchorGlyphs,
      sequenceGlyphs,
      alternateGlyphs,
      decompGlyphs,
      colorLayerGlyphs,
      caretGlyphs: caretGlyphCount,
      curveTexSize: [textures.curveWidth, textures.curveHeight],
      bandTexSize: [textures.bandWidth, textures.bandHeight],
      outputBytes: outBytes.length,
    },
  };
}
