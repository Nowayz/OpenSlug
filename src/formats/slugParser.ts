/**
 * Complete binary parser for `.slug` v7.6 Font and Vector Album files.
 *
 * Binary specification reverse-engineered and verified against all 28 official SlugDemo assets:
 * - Header (0x00..0x4F):
 *   +0x00: magic 'slug' (0x736c7567 LE)
 *   +0x04: version (e.g. 0x0760 = 7.6.0)
 *   +0x08: kind ('fnt\0' = 0x00746e66, 'alb\0' = 0x00626c61)
 *   +0x20: Curve texture descriptor (format FourCC HLF4/FLT4, width, height, comp, compSize, fileOffset)
 *   +0x38: Band texture descriptor (format FourCC 16U2, width, height, comp, compSize, fileOffset)
 * - Body starts at +0x50 (`bodyBase = 0x50`). All table offsets in the body header are relative to `0x50`.
 */

import {
  GlyphShaderFlags,
  ShaderFlags,
  type AlbumElement,
  type AlbumMeshRecord,
  type AlbumMeshVertex,
  type AlbumPicture,
  type CurveTextureFormat,
  type QuadraticCurve,
  type SlugAlbumData,
  type SlugAlternate,
  type SlugAnchor,
  type SlugColorLayer,
  type SlugFontData,
  type SlugFontMetrics,
  type SlugGlyphData,
  type SlugSequenceRule,
  type SlugShapeData,
  type SlugTextureData,
} from '../core/types';
import { decompressSlugBlock } from '../core/decompress';
import { float16ToFloat32, unpackColorU32 } from '../core/math';

const MAGIC_SLUG = 0x736c7567;
const KIND_FONT = 0x00746e66;  // 'fnt\0'
const KIND_ALBUM = 0x00626c61; // 'alb\0'
const FMT_HLF4 = 0x484c4634;   // rgba16float
const FMT_FLT4 = 0x464c5434;   // rgba32float

function readNullTerminatedAscii(bytes: Uint8Array, offset: number, maxLen = 128): string {
  let end = offset;
  const limit = Math.min(bytes.length, offset + maxLen);
  while (end < limit && bytes[end] !== 0) end++;
  let out = '';
  for (let i = offset; i < end; i++) out += String.fromCharCode(bytes[i]);
  return out;
}

function readTag4(bytes: Uint8Array, offset: number): string {
  // Stored little-endian in `.slug` files (e.g. 'CRTM' on disk -> 'MTRC')
  return String.fromCharCode(
    bytes[offset + 3],
    bytes[offset + 2],
    bytes[offset + 1],
    bytes[offset]
  );
}

function parseTextures(bytes: Uint8Array, view: DataView): SlugTextureData {
  const cFmt = view.getUint32(0x20, true);
  const cWidth = view.getUint32(0x24, true);
  const cHeight = view.getUint32(0x28, true);
  const cComp = view.getUint32(0x2c, true);
  const cCompSize = view.getUint32(0x30, true);
  const cOff = view.getUint32(0x34, true);

  const bWidth = view.getUint32(0x3c, true);
  const bHeight = view.getUint32(0x40, true);
  const bComp = view.getUint32(0x44, true);
  const bCompSize = view.getUint32(0x48, true);
  const bOff = view.getUint32(0x4c, true);

  let curveFormat: CurveTextureFormat;
  let curveBytesPerTexel: number;
  if (cFmt === FMT_FLT4) {
    curveFormat = 'rgba32float';
    curveBytesPerTexel = 16;
  } else if (cFmt === FMT_HLF4) {
    curveFormat = 'rgba16float';
    curveBytesPerTexel = 8;
  } else {
    throw new Error(`Unsupported .slug curve texture format: 0x${cFmt.toString(16)}`);
  }

  const curveUncompSize = cWidth * cHeight * curveBytesPerTexel;
  const curveRaw = cComp !== 0
    ? decompressSlugBlock(bytes, cOff, cCompSize, curveUncompSize)
    : bytes.slice(cOff, cOff + curveUncompSize);

  const bandUncompSize = bWidth * bHeight * 4;
  const bandRaw = bComp !== 0
    ? decompressSlugBlock(bytes, bOff, bCompSize, bandUncompSize)
    : bytes.slice(bOff, bOff + bandUncompSize);

  const curveData =
    curveFormat === 'rgba32float'
      ? new Float32Array(curveRaw.buffer, curveRaw.byteOffset, curveRaw.byteLength >>> 2)
      : new Uint16Array(curveRaw.buffer, curveRaw.byteOffset, curveRaw.byteLength >>> 1);

  const bandData = new Uint16Array(bandRaw.buffer, bandRaw.byteOffset, bandRaw.byteLength >>> 1);

  return {
    curveFormat,
    curveWidth: cWidth,
    curveHeight: cHeight,
    curveData,
    bandWidth: bWidth,
    bandHeight: bHeight,
    bandData,
  };
}

/**
 * Parse shared 64-byte geometric shape prefix (used by both 96B Album shapes & 128B Font glyphs).
 */
function parseShapeBase(view: DataView, offset: number, albumShapeFlags = 0): SlugShapeData {
  const minX = view.getFloat32(offset + 0x00, true);
  const minY = view.getFloat32(offset + 0x04, true);
  const maxX = view.getFloat32(offset + 0x08, true);
  const maxY = view.getFloat32(offset + 0x0c, true);

  const locPacked = view.getUint32(offset + 0x10, true);
  const bandLocX = locPacked & 0xffff;
  const bandLocY = locPacked >>> 16;

  const bandCountPacked = view.getUint32(offset + 0x14, true);
  const bandCountX = bandCountPacked & 0xffff;
  const bandCountY = (bandCountPacked >>> 16) & 0xff;

  const bandScaleX = view.getFloat32(offset + 0x18, true);
  const bandScaleY = view.getFloat32(offset + 0x1c, true);

  const polyInfo = view.getUint16(offset + 0x22, true);
  const polyVerts = polyInfo & 0x0f;
  const polygonTriangulation = polyInfo >>> 8;

  let polygon: Float32Array;
  if (polyVerts >= 3 && polyVerts <= 6) {
    polygon = new Float32Array(polyVerts * 2);
    for (let i = 0; i < polyVerts; i++) {
      const hx = view.getUint16(offset + 0x28 + i * 4, true);
      const hy = view.getUint16(offset + 0x28 + i * 4 + 2, true);
      polygon[i * 2] = float16ToFloat32(hx);
      polygon[i * 2 + 1] = float16ToFloat32(hy);
    }
  } else {
    polygon = new Float32Array(0);
  }

  let shaderFlags = 0;
  if (albumShapeFlags & 0x0001) shaderFlags |= GlyphShaderFlags.Linear;
  if (albumShapeFlags & 0x0004) shaderFlags |= GlyphShaderFlags.EvenOdd;
  const gradType = (albumShapeFlags >>> 16) & 0x03;
  if (gradType === 1) shaderFlags |= GlyphShaderFlags.GradientLinear;
  else if (gradType === 2) shaderFlags |= GlyphShaderFlags.GradientRadial;

  return {
    bounds: { minX, minY, maxX, maxY },
    bandLocX,
    bandLocY,
    bandCountX,
    bandCountY,
    bandScaleX,
    bandScaleY,
    shaderFlags,
    isMulticolor: (albumShapeFlags & 0x0002) !== 0,
    polygon,
    polygonTriangulation,
  };
}

function parseFontMetrics(bytes: Uint8Array, view: DataView, base: number, count: number, relOff: number): SlugFontMetrics {
  const metrics: SlugFontMetrics = {
    familyName: 'Unknown',
    styleName: 'Regular',
    ascent: 0.8,
    descent: -0.2,
    lineGap: 0.1,
    typoAscent: 0.8,
    typoDescent: -0.2,
    typoLineGap: 0.1,
    capHeight: 0.7,
    exHeight: 0.5,
    mathAxisHeight: 0.25,
    bounds: { minX: 0, minY: -0.25, maxX: 1, maxY: 1 },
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

  const tableBase = base + relOff;
  for (let i = 0; i < count; i++) {
    const entryOff = tableBase + i * 8;
    const tag = readTag4(bytes, entryOff);
    const dataRel = view.getUint32(entryOff + 4, true);
    const valOff = entryOff + dataRel;

    switch (tag) {
      case 'MTRC':
        metrics.ascent = view.getFloat32(valOff, true);
        metrics.descent = view.getFloat32(valOff + 4, true);
        metrics.lineGap = view.getFloat32(valOff + 8, true);
        break;
      case 'TYPO':
        metrics.typoAscent = view.getFloat32(valOff, true);
        metrics.typoDescent = view.getFloat32(valOff + 4, true);
        metrics.typoLineGap = view.getFloat32(valOff + 8, true);
        break;
      case 'HITE':
        metrics.capHeight = view.getFloat32(valOff, true);
        metrics.exHeight = view.getFloat32(valOff + 4, true);
        break;
      case 'AXIS':
        metrics.mathAxisHeight = view.getFloat32(valOff, true);
        break;
      case 'BBOX':
        metrics.bounds = {
          minX: view.getFloat32(valOff, true),
          minY: view.getFloat32(valOff + 4, true),
          maxX: view.getFloat32(valOff + 8, true),
          maxY: view.getFloat32(valOff + 12, true),
        };
        break;
      case 'SUBS':
        metrics.subScaleX = view.getFloat32(valOff, true);
        metrics.subScaleY = view.getFloat32(valOff + 4, true);
        metrics.subOffsetX = view.getFloat32(valOff + 8, true);
        metrics.subOffsetY = view.getFloat32(valOff + 12, true);
        break;
      case 'SUPS':
        metrics.superScaleX = view.getFloat32(valOff, true);
        metrics.superScaleY = view.getFloat32(valOff + 4, true);
        metrics.superOffsetX = view.getFloat32(valOff + 8, true);
        metrics.superOffsetY = view.getFloat32(valOff + 12, true);
        break;
      case 'CLAS':
        metrics.weightClass = view.getUint32(valOff, true);
        metrics.widthClass = view.getUint32(valOff + 4, true);
        metrics.familyClass = view.getUint32(valOff + 8, true);
        break;
      case 'SLNT':
        metrics.slantAngle = view.getFloat32(valOff, true);
        break;
      case 'NAME':
        metrics.familyName = readNullTerminatedAscii(bytes, valOff);
        break;
      case 'SNAM':
        metrics.styleName = readNullTerminatedAscii(bytes, valOff);
        break;
      case 'UNDR':
        metrics.underlineSize = view.getFloat32(valOff, true);
        metrics.underlinePosition = view.getFloat32(valOff + 4, true);
        if (valOff + 12 <= bytes.byteLength) {
          metrics.underlineBandLoc = [
            view.getUint16(valOff + 8, true),
            view.getUint16(valOff + 10, true),
          ];
        }
        break;
      case 'STRK':
        metrics.strikethroughSize = view.getFloat32(valOff, true);
        metrics.strikethroughPosition = view.getFloat32(valOff + 4, true);
        if (valOff + 12 <= bytes.byteLength) {
          metrics.strikethroughBandLoc = [
            view.getUint16(valOff + 8, true),
            view.getUint16(valOff + 10, true),
          ];
        }
        break;
      case 'OTLN': {
        metrics.outlineSize = view.getFloat32(valOff, true);
        metrics.outlineMiterLimit = view.getFloat32(valOff + 4, true);
        const joinFourCC = view.getUint32(valOff + 8, true);
        metrics.outlineJoin = joinFourCC === 0x524f4e44 ? 'round' : 'bevel';
        break;
      }
      case 'POLY':
        metrics.polyVertexCount = view.getUint32(valOff, true);
        metrics.polyEdgeFactor = view.getFloat32(valOff + 4, true);
        break;
    }
  }
  return metrics;
}

/**
 * Parse a `.slug` v7.6 binary Font buffer (`Fonts/*.slug`) into a `SlugFontData`.
 */
export function parseSlugFont(buffer: ArrayBuffer | Uint8Array): SlugFontData {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  const magic = view.getUint32(0x00, true);
  if (magic !== MAGIC_SLUG) {
    throw new Error(`Invalid .slug magic: 0x${magic.toString(16)}`);
  }
  const version = view.getUint32(0x04, true);
  const kind = view.getUint32(0x08, true);
  if (kind !== KIND_FONT) {
    throw new Error(`Expected .slug font ('fnt'), got kind 0x${kind.toString(16)}`);
  }

  const textures = parseTextures(bytes, view);
  const base = 0x50;

  const metricCount = view.getUint32(base + 0x00, true);
  const metricOffset = view.getUint32(base + 0x04, true);
  const pageCount = view.getUint32(base + 0x08, true);
  const pageDirOffset = view.getUint32(base + 0x0c, true);
  const charPagesOffset = view.getUint32(base + 0x10, true);
  const glyphCount = view.getUint32(base + 0x14, true);
  const glyphArrayOffset = view.getUint32(base + 0x18, true);
  const outlineGlyphArrayOffset = view.getUint32(base + 0x1c, true);
  const glyphClassTableRel = view.getUint32(base + 0x20, true);
  const contourTableRel = view.getUint32(base + 0x24, true);
  const decompTableRel = view.getUint32(base + 0x28, true);
  const colorLayerTableRel = view.getUint32(base + 0x2c, true);
  const baseAnchorTableRel = view.getUint32(base + 0x30, true);
  const markAnchorTableRel = view.getUint32(base + 0x34, true);
  const kernTableRel = view.getUint32(base + 0x38, true);
  const vkernTableRel = view.getUint32(base + 0x3c, true);
  const seqTableRel = view.getUint32(base + 0x40, true);
  const altTableRel = view.getUint32(base + 0x44, true);
  const caretTableRel = view.getUint32(base + 0x48, true);

  const metrics = parseFontMetrics(bytes, view, base, metricCount, metricOffset);

  // 2-level Unicode charmap (each non-empty page is 256 uint32 glyph indices = 1024 bytes)
  const pageDir = new Uint16Array(pageCount);
  for (let i = 0; i < pageCount; i++) {
    pageDir[i] = view.getUint16(base + pageDirOffset + i * 2, true);
  }
  const charPagesAbs = base + charPagesOffset;

  // Parse all 128-byte glyph records
  const glyphs = new Array<SlugGlyphData>(glyphCount);
  const glyphTableAbs = base + glyphArrayOffset;
  const glyphClassAbs = glyphClassTableRel ? base + glyphClassTableRel : 0;
  const contourTableAbs = contourTableRel ? base + contourTableRel : 0;
  const decompTableAbs = decompTableRel ? base + decompTableRel : 0;
  const colorTableAbs = colorLayerTableRel ? base + colorLayerTableRel : 0;
  const baseAnchorAbs = baseAnchorTableRel ? base + baseAnchorTableRel : 0;
  const markAnchorAbs = markAnchorTableRel ? base + markAnchorTableRel : 0;
  const kernTableAbs = kernTableRel ? base + kernTableRel : 0;
  const vkernTableAbs = vkernTableRel ? base + vkernTableRel : 0;
  const seqTableAbs = seqTableRel ? base + seqTableRel : 0;
  const altTableAbs = altTableRel ? base + altTableRel : 0;
  const caretTableAbs = caretTableRel ? base + caretTableRel : 0;

  for (let i = 0; i < glyphCount; i++) {
    const go = glyphTableAbs + i * 128;
    const shape = parseShapeBase(view, go, 0);

    const contourCurveCount = view.getUint16(go + 0x20, true);
    const contourStartWord = view.getUint32(go + 0x24, true);

    // Exact SlugVulkan.exe glyph + 0x40..0x54 layout:
    // +0x40: emOriginX, +0x44: emOriginY (curveTexture shift for fp16 precision!)
    // +0x48: advanceWidth, +0x4C: verticalAdvance, +0x50: verticalOriginY, +0x54: decompPacked
    const emOriginX = view.getFloat32(go + 0x40, true);
    const emOriginY = view.getFloat32(go + 0x44, true);
    const advanceWidth = view.getFloat32(go + 0x48, true);
    const verticalAdvance = view.getFloat32(go + 0x4c, true);
    const verticalOriginY = view.getFloat32(go + 0x50, true);
    const decompPacked = view.getUint32(go + 0x54, true);

    const colorPacked = view.getUint32(go + 0x58, true);
    const colorCount = colorPacked >>> 24;
    const colorStart = colorPacked & 0x00ffffff;
    let colorLayers: SlugColorLayer[] | undefined;
    if (colorCount > 0 && colorTableAbs > 0) {
      colorLayers = new Array<SlugColorLayer>(colorCount);
      for (let l = 0; l < colorCount; l++) {
        const lo = colorTableAbs + (colorStart + l) * 8;
        const layerGlyph = view.getUint32(lo, true);
        const layerColorU32 = view.getUint32(lo + 4, true);
        colorLayers[l] = {
          glyphIndex: layerGlyph,
          color: unpackColorU32(layerColorU32),
        };
      }
    }

    const baseAnchorPacked = view.getUint32(go + 0x5c, true);
    const markAnchorPacked = view.getUint32(go + 0x60, true);
    const kernPacked = view.getUint32(go + 0x64, true);
    const vkernPacked = view.getUint32(go + 0x68, true);
    const seqPacked = view.getUint32(go + 0x6c, true);
    const altPacked = view.getUint32(go + 0x70, true);
    const caretPacked = view.getUint32(go + 0x74, true);

    glyphs[i] = {
      ...shape,
      emOriginX,
      emOriginY,
      contourCurveCount,
      contourStartWord,
      glyphIndex: i,
      advanceWidth,
      verticalAdvance,
      leftSideBearing: shape.bounds.minX,
      verticalOriginY,
      topSideBearing: verticalOriginY,
      colorLayers,
      decompCount: decompPacked >>> 24,
      decompStart: decompPacked & 0x00ffffff,
      baseAnchorCount: baseAnchorPacked >>> 24,
      baseAnchorStart: baseAnchorPacked & 0x00ffffff,
      markAnchorCount: markAnchorPacked >>> 24,
      markAnchorStart: markAnchorPacked & 0x00ffffff,
      kernCount: kernPacked >>> 20,
      kernStart: kernPacked & 0x000fffff,
      vkernCount: vkernPacked >>> 20,
      vkernStart: vkernPacked & 0x000fffff,
      sequenceCount: seqPacked >>> 20,
      sequenceStartWord: seqPacked & 0x000fffff,
      alternateCount: altPacked >>> 20,
      alternateStart: altPacked & 0x000fffff,
      caretCount: caretPacked >>> 24,
      caretStart: caretPacked & 0x00ffffff,
    };
  }

  // Parse optional precompiled parallel outline glyph table (`font + *(font + 0x1C)`, e.g. gillbd.slug!)
  let outlineGlyphs: SlugGlyphData[] | undefined;
  if (outlineGlyphArrayOffset > 0) {
    const outlineTableAbs = base + outlineGlyphArrayOffset;
    if (outlineTableAbs + glyphCount * 128 <= bytes.byteLength) {
      outlineGlyphs = new Array<SlugGlyphData>(glyphCount);
      for (let i = 0; i < glyphCount; i++) {
        const oo = outlineTableAbs + i * 128;
        const oShape = parseShapeBase(view, oo, 0);
        outlineGlyphs[i] = {
          ...glyphs[i],
          ...oShape,
          emOriginX: view.getFloat32(oo + 0x40, true),
          emOriginY: view.getFloat32(oo + 0x44, true),
          contourCurveCount: view.getUint16(oo + 0x20, true),
          contourStartWord: view.getUint32(oo + 0x24, true),
        };
      }
    }
  }

  // Lazy caches for anchors, sequences, alternates
  const seqCache = new Map<number, SlugSequenceRule[]>();
  const altCache = new Map<number, SlugAlternate[]>();
  const baseAnchorCache = new Map<number, SlugAnchor[]>();
  const markAnchorCache = new Map<number, SlugAnchor[]>();

  return {
    kind: 'font',
    version,
    metrics,
    textures,
    glyphs,
    outlineGlyphs,

    getGlyphIndex(codePoint: number): number {
      const page = codePoint >>> 8;
      if (page >= pageCount) return 0;
      const pidx = pageDir[page];
      if (pidx === 0xffff) return 0;
      const g = view.getUint32(charPagesAbs + pidx * 1024 + (codePoint & 0xff) * 4, true);
      return g < glyphCount ? g : 0;
    },

    getKerning(leftGlyph: number, rightGlyph: number): number {
      if (kernTableAbs === 0 || leftGlyph < 0 || leftGlyph >= glyphCount) return 0;
      const g = glyphs[leftGlyph];
      if (g.kernCount === 0) return 0;
      // Binary search sorted kerning pairs `(u32 rightGlyph, f32 kerning)`
      let lo = g.kernStart;
      let hi = g.kernStart + g.kernCount - 1;
      while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        const off = kernTableAbs + mid * 8;
        const rg = view.getUint32(off, true);
        if (rg === rightGlyph) {
          return view.getFloat32(off + 4, true);
        }
        if (rg < rightGlyph) lo = mid + 1;
        else hi = mid - 1;
      }
      return 0;
    },

    getColorLayers(glyphIndex: number): SlugColorLayer[] | null {
      const g = glyphs[glyphIndex];
      return g?.colorLayers && g.colorLayers.length > 0 ? g.colorLayers : null;
    },

    getBaseAnchors(glyphIndex: number): SlugAnchor[] {
      if (baseAnchorAbs === 0 || glyphIndex < 0 || glyphIndex >= glyphCount) return [];
      const cached = baseAnchorCache.get(glyphIndex);
      if (cached) return cached;
      const g = glyphs[glyphIndex];
      const out: SlugAnchor[] = [];
      for (let i = 0; i < g.baseAnchorCount; i++) {
        const off = baseAnchorAbs + (g.baseAnchorStart + i) * 12;
        if (off + 12 > bytes.byteLength) break;
        out.push({
          anchorClass: view.getUint32(off, true),
          x: view.getFloat32(off + 4, true),
          y: view.getFloat32(off + 8, true),
        });
      }
      baseAnchorCache.set(glyphIndex, out);
      return out;
    },

    getMarkAnchors(glyphIndex: number): SlugAnchor[] {
      if (markAnchorAbs === 0 || glyphIndex < 0 || glyphIndex >= glyphCount) return [];
      const cached = markAnchorCache.get(glyphIndex);
      if (cached) return cached;
      const g = glyphs[glyphIndex];
      const out: SlugAnchor[] = [];
      for (let i = 0; i < g.markAnchorCount; i++) {
        const off = markAnchorAbs + (g.markAnchorStart + i) * 12;
        if (off + 12 > bytes.byteLength) break;
        out.push({
          anchorClass: view.getUint32(off, true),
          x: view.getFloat32(off + 4, true),
          y: view.getFloat32(off + 8, true),
        });
      }
      markAnchorCache.set(glyphIndex, out);
      return out;
    },

    getSequenceRules(glyphIndex: number): SlugSequenceRule[] {
      if (seqTableAbs === 0 || glyphIndex < 0 || glyphIndex >= glyphCount) return [];
      const cached = seqCache.get(glyphIndex);
      if (cached) return cached;
      const g = glyphs[glyphIndex];
      const out: SlugSequenceRule[] = [];
      let pos = seqTableAbs + g.sequenceStartWord * 4;
      for (let i = 0; i < g.sequenceCount; i++) {
        if (pos + 8 > bytes.byteLength) break;
        const w0 = view.getUint32(pos, true);
        const recWords = w0 >>> 16;
        const featureFlag = w0 & 0xffff;
        if (recWords < 3 || pos + recWords * 4 > bytes.byteLength) break;
        const w1 = view.getUint32(pos + 4, true);
        const matchCount = w1 & 0xff;
        const backtrackCount = (w1 >>> 8) & 0xff;
        const lookaheadCount = (w1 >>> 16) & 0xff;
        const outCount = w1 >>> 24;

        let cursor = 2;
        const matchGlyphs: number[] = [];
        for (let m = 0; m < matchCount && cursor < recWords; m++, cursor++) {
          matchGlyphs.push(view.getUint32(pos + cursor * 4, true));
        }
        const backtrackGlyphs: number[] = [];
        for (let b = 0; b < backtrackCount && cursor < recWords; b++, cursor++) {
          backtrackGlyphs.push(view.getUint32(pos + cursor * 4, true));
        }
        const lookaheadGlyphs: number[] = [];
        for (let l = 0; l < lookaheadCount && cursor < recWords; l++, cursor++) {
          lookaheadGlyphs.push(view.getUint32(pos + cursor * 4, true));
        }
        // Exact SlugVulkan.exe 0x140058623 layout: 1 actionCode word (0=consume match, 1=single replace) before outputs
        const hasActionWord = cursor + 1 + outCount <= recWords;
        const actionCode = hasActionWord ? (view.getUint32(pos + cursor * 4, true) & 0xffff) : 0;
        if (hasActionWord) cursor++;

        const outputGlyphs: number[] = [];
        for (let o = 0; o < outCount && cursor < recWords; o++, cursor++) {
          outputGlyphs.push(view.getUint32(pos + cursor * 4, true));
        }
        out.push({
          featureFlag,
          matchGlyphs,
          backtrackGlyphs,
          lookaheadGlyphs,
          actionCode,
          outputGlyphs,
        });
        pos += recWords * 4;
      }
      seqCache.set(glyphIndex, out);
      return out;
    },

    getAlternates(glyphIndex: number): SlugAlternate[] {
      if (altTableAbs === 0 || glyphIndex < 0 || glyphIndex >= glyphCount) return [];
      const cached = altCache.get(glyphIndex);
      if (cached) return cached;
      const g = glyphs[glyphIndex];
      const out: SlugAlternate[] = [];
      for (let i = 0; i < g.alternateCount; i++) {
        const off = altTableAbs + (g.alternateStart + i) * 8;
        if (off + 8 > bytes.byteLength) break;
        out.push({
          featureMask: view.getUint32(off, true),
          glyphIndex: view.getUint32(off + 4, true),
        });
      }
      altCache.set(glyphIndex, out);
      return out;
    },

    getDecomposition(glyphIndex: number): number[] | null {
      if (decompTableAbs === 0 || glyphIndex < 0 || glyphIndex >= glyphCount) return null;
      const g = glyphs[glyphIndex];
      const cnt = g.decompCount ?? 0;
      if (cnt === 0) return null;
      const start = g.decompStart ?? 0;
      const out = new Array<number>(cnt);
      for (let i = 0; i < cnt; i++) {
        const off = decompTableAbs + (start + i) * 4;
        if (off + 4 > bytes.byteLength) return null;
        out[i] = view.getUint32(off, true);
      }
      return out;
    },

    getVerticalKerning(topGlyph: number, bottomGlyph: number): number {
      if (vkernTableAbs === 0 || topGlyph < 0 || topGlyph >= glyphCount) return 0;
      const g = glyphs[topGlyph];
      const cnt = g.vkernCount ?? 0;
      if (cnt === 0) return 0;
      let lo = g.vkernStart ?? 0;
      let hi = lo + cnt - 1;
      while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        const off = vkernTableAbs + mid * 8;
        const bg = view.getUint32(off, true);
        if (bg === bottomGlyph) return view.getFloat32(off + 4, true);
        if (bg < bottomGlyph) lo = mid + 1;
        else hi = mid - 1;
      }
      return 0;
    },

    matchGlyphClass(wordOffset: number, glyphIndex: number): boolean {
      if (glyphClassAbs === 0) return false;
      const off = glyphClassAbs + wordOffset * 4;
      if (off + 4 > bytes.byteLength) return false;
      const len = view.getInt32(off, true);
      if (len <= 0 || off + (len + 1) * 4 > bytes.byteLength) return false;
      // Sorted ascending glyph IDs -> binary search (exact match to SlugVulkan.exe 0x1400584e0)
      let lo = 0;
      let hi = len - 1;
      while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        const v = view.getUint32(off + (mid + 1) * 4, true);
        if (v === glyphIndex) return true;
        if (v < glyphIndex) lo = mid + 1;
        else hi = mid - 1;
      }
      return false;
    },

    getLigatureCarets(glyphIndex: number): number[] {
      if (caretTableAbs === 0 || glyphIndex < 0 || glyphIndex >= glyphCount) return [];
      const g = glyphs[glyphIndex];
      const cnt = g.caretCount ?? 0;
      if (cnt === 0) return [];
      const start = g.caretStart ?? 0;
      const out = new Array<number>(cnt);
      for (let i = 0; i < cnt; i++) {
        const off = caretTableAbs + (start + i) * 4;
        if (off + 4 > bytes.byteLength) break;
        out[i] = view.getFloat32(off, true);
      }
      return out;
    },

    getContourCurves(glyphIndex: number): QuadraticCurve[] | null {
      if (contourTableAbs === 0 || glyphIndex < 0 || glyphIndex >= glyphCount) return null;
      const g = glyphs[glyphIndex];
      const totalCurves = g.contourCurveCount ?? 0;
      if (totalCurves === 0) return null;
      const startWord = g.contourStartWord ?? 0;
      const curves: QuadraticCurve[] = [];
      const emOrigX = g.emOriginX ?? 0;
      const emOrigY = g.emOriginY ?? 0;
      const isF32 = textures.curveFormat === 'rgba32float';
      const cData = textures.curveData;
      const readTexel = (tIdx: number): [number, number, number, number] => {
        const baseF = tIdx * 4;
        if (isF32) {
          return [cData[baseF], cData[baseF + 1], cData[baseF + 2], cData[baseF + 3]];
        }
        return [
          float16ToFloat32(cData[baseF]),
          float16ToFloat32(cData[baseF + 1]),
          float16ToFloat32(cData[baseF + 2]),
          float16ToFloat32(cData[baseF + 3]),
        ];
      };

      let wOff = startWord;
      while (curves.length < totalCurves) {
        const byteOff = contourTableAbs + wOff * 4;
        if (byteOff + 4 > bytes.byteLength) break;
        const word = view.getUint32(byteOff, true);
        const runLen = (word >>> 24) || 1;
        const baseTexel = word & 0x00ffffff;
        for (let r = 0; r < runLen && curves.length < totalCurves; r++) {
          const [x1, y1, x2, y2] = readTexel(baseTexel + r);
          const [x3, y3] = readTexel(baseTexel + r + 1);
          curves.push({
            x1: x1 + emOrigX,
            y1: y1 + emOrigY,
            x2: x2 + emOrigX,
            y2: y2 + emOrigY,
            x3: x3 + emOrigX,
            y3: y3 + emOrigY,
          });
        }
        wOff++;
      }
      return curves;
    },
  };
}

/**
 * Parse a `.slug` v7.6 binary Vector Album buffer (`Albums/*.slug`) into a `SlugAlbumData`.
 */
export function parseSlugAlbum(buffer: ArrayBuffer | Uint8Array): SlugAlbumData {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  const magic = view.getUint32(0x00, true);
  if (magic !== MAGIC_SLUG) {
    throw new Error(`Invalid .slug magic: 0x${magic.toString(16)}`);
  }
  const version = view.getUint32(0x04, true);
  const kind = view.getUint32(0x08, true);
  if (kind !== KIND_ALBUM) {
    throw new Error(`Expected .slug album ('alb'), got kind 0x${kind.toString(16)}`);
  }

  const textures = parseTextures(bytes, view);
  const base = 0x50;

  const shapeCount = view.getUint32(base + 0x00, true);
  const shapeArrayRel = view.getUint32(base + 0x04, true);
  const pictureCount = view.getUint32(base + 0x08, true);
  const pictureArrayRel = view.getUint32(base + 0x0c, true);
  const meshVertexArrayRel = view.getUint32(base + 0x10, true);
  const meshIndexArrayRel = view.getUint32(base + 0x14, true);

  let requiredShaderFlags = 0;

  // Parse 96-byte Shapes
  const shapes = new Array<SlugShapeData>(shapeCount);
  const shapeTableAbs = base + shapeArrayRel;
  for (let i = 0; i < shapeCount; i++) {
    const so = shapeTableAbs + i * 96;
    const rawFlags = view.getUint32(so + 0x40, true);
    const shape = parseShapeBase(view, so, rawFlags);
    if (rawFlags & 0x0002) {
      // Exact SlugVulkan.exe 0x140013954..0x14001397c: multicolor header loc is at shape + 0x44/+0x46!
      shape.colorBandLocX = view.getUint16(so + 0x44, true);
      shape.colorBandLocY = view.getUint16(so + 0x46, true);
    }
    shapes[i] = shape;

    if (shape.shaderFlags & GlyphShaderFlags.Linear) requiredShaderFlags |= ShaderFlags.Linear;
    if (shape.isMulticolor) requiredShaderFlags |= ShaderFlags.Multicolor;
    if (shape.shaderFlags & GlyphShaderFlags.EvenOdd) requiredShaderFlags |= ShaderFlags.EvenOdd;
    if (shape.shaderFlags >>> GlyphShaderFlags.GradientShift) requiredShaderFlags |= ShaderFlags.Gradient;
  }

  // Parse 64-byte Pictures, their 32-byte Elements, and 16-byte Mesh records
  const pictures = new Array<AlbumPicture>(pictureCount);
  const pictureTableAbs = base + pictureArrayRel;
  let maxMeshVertexEnd = 0;
  let maxMeshTriEnd = 0;

  for (let p = 0; p < pictureCount; p++) {
    const po = pictureTableAbs + p * 64;
    const flags = view.getUint32(po + 0x00, true);
    const canvasBounds = {
      minX: view.getFloat32(po + 0x04, true),
      minY: view.getFloat32(po + 0x08, true),
      maxX: view.getFloat32(po + 0x0c, true),
      maxY: view.getFloat32(po + 0x10, true),
    };
    const contentBounds = {
      minX: view.getFloat32(po + 0x14, true),
      minY: view.getFloat32(po + 0x18, true),
      maxX: view.getFloat32(po + 0x1c, true),
      maxY: view.getFloat32(po + 0x20, true),
    };

    const elemCount = view.getUint32(po + 0x24, true);
    const elemRel = view.getUint32(po + 0x28, true);
    const meshRel = view.getUint32(po + 0x2c, true);

    const elements = new Array<AlbumElement>(elemCount);
    let maxMeshIndex = -1;
    const elemAbs = po + elemRel;

    for (let e = 0; e < elemCount; e++) {
      const eo = elemAbs + e * 32;
      const shapeIndex = view.getInt32(eo, true);
      const colorU32 = view.getUint32(eo + 4, true);
      const m00 = view.getFloat32(eo + 8, true);
      const m10 = view.getFloat32(eo + 12, true);
      const m01 = view.getFloat32(eo + 16, true);
      const m11 = view.getFloat32(eo + 20, true);
      const tx = view.getFloat32(eo + 24, true);
      const ty = view.getFloat32(eo + 28, true);

      if (shapeIndex < 0) {
        const midx = ~shapeIndex;
        if (midx > maxMeshIndex) maxMeshIndex = midx;
      }

      elements[e] = {
        shapeIndex,
        color: unpackColorU32(colorU32),
        transform: { m00, m01, m10, m11, tx, ty },
      };
    }

    const meshes: AlbumMeshRecord[] = [];
    if (maxMeshIndex >= 0 && meshRel > 0) {
      const meshAbs = po + meshRel;
      for (let m = 0; m <= maxMeshIndex; m++) {
        const mo = meshAbs + m * 16;
        const firstVertex = view.getUint32(mo, true);
        const vertexCount = view.getUint32(mo + 4, true);
        const firstTriangle = view.getUint32(mo + 8, true);
        const triangleCount = view.getUint32(mo + 12, true);
        meshes.push({ firstVertex, vertexCount, firstTriangle, triangleCount });
        maxMeshVertexEnd = Math.max(maxMeshVertexEnd, firstVertex + vertexCount);
        maxMeshTriEnd = Math.max(maxMeshTriEnd, firstTriangle + triangleCount);
      }
    }

    pictures[p] = { flags, canvasBounds, contentBounds, elements, meshes };
  }

  // Parse pre-baked 40-byte Album Mesh vertices (e.g. SLUG_STROKE curves) & 16-bit indices
  const meshVertices = new Array<AlbumMeshVertex>(maxMeshVertexEnd);
  if (maxMeshVertexEnd > 0 && meshVertexArrayRel > 0) {
    const mvAbs = base + meshVertexArrayRel;
    for (let i = 0; i < maxMeshVertexEnd; i++) {
      const vo = mvAbs + i * 40;
      const bandMaxFlags = view.getUint32(vo + 0x1c, true);
      const hiFlags = bandMaxFlags >>> 16;
      if ((hiFlags & GlyphShaderFlags.StrokeCountMask) !== 0) requiredShaderFlags |= ShaderFlags.Stroke;
      if ((hiFlags & GlyphShaderFlags.EvenOdd) !== 0) requiredShaderFlags |= ShaderFlags.EvenOdd;
      if ((hiFlags >>> GlyphShaderFlags.GradientShift) !== 0) requiredShaderFlags |= ShaderFlags.Gradient;

      meshVertices[i] = {
        x: view.getFloat32(vo + 0x00, true),
        y: view.getFloat32(vo + 0x04, true),
        nx: view.getFloat32(vo + 0x08, true),
        ny: view.getFloat32(vo + 0x0c, true),
        u: view.getFloat32(vo + 0x10, true),
        v: view.getFloat32(vo + 0x14, true),
        glyphLoc: view.getUint32(vo + 0x18, true),
        bandMaxFlags,
        invScale: view.getFloat32(vo + 0x20, true),
        r: bytes[vo + 0x24] / 255,
        g: bytes[vo + 0x25] / 255,
        b: bytes[vo + 0x26] / 255,
        a: bytes[vo + 0x27] / 255,
      };
    }
  }

  const meshIndices = new Uint16Array(maxMeshTriEnd * 3);
  if (maxMeshTriEnd > 0 && meshIndexArrayRel > 0) {
    const miAbs = base + meshIndexArrayRel;
    for (let i = 0; i < maxMeshTriEnd * 3; i++) {
      meshIndices[i] = view.getUint16(miAbs + i * 2, true);
    }
  }

  return {
    kind: 'album',
    version,
    textures,
    shapes,
    pictures,
    meshVertices,
    meshIndices,
    requiredShaderFlags,
  };
}

/**
 * Auto-detect and parse any `.slug` binary file (Font or Album).
 */
export function parseSlugFile(buffer: ArrayBuffer | Uint8Array): SlugFontData | SlugAlbumData {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const kind = view.getUint32(0x08, true);
  if (kind === KIND_FONT) return parseSlugFont(bytes);
  if (kind === KIND_ALBUM) return parseSlugAlbum(bytes);
  throw new Error(`Unknown .slug file kind: 0x${kind.toString(16)}`);
}
