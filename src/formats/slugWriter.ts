/**
 * Complete Binary Encoder for `.slug` v7.6 Font (`'fnt\0'`) and Vector Album (`'alb\0'`) Files.
 *
 * Emits 64-byte section-aligned `.slug` v7.6 binaries 100% compatible with both
 * OpenSlug (`parseSlugFont` / `parseSlugAlbum`) and Terathon's native `SlugVulkan.exe`!
 */

import {
  GlyphShaderFlags,
  type SlugAlbumData,
  type SlugAlternate,
  type SlugAnchor,
  type SlugColorLayer,
  type SlugFontMetrics,
  type SlugSequenceRule,
  type SlugShapeData,
  type SlugTextureData,
} from '../core/types';
import { compressSlugBlock } from '../core/compress';
import { float32ToFloat16, packColorU32 } from '../core/math';

const MAGIC_SLUG = 0x736c7567; // 'slug'
const VERSION_76 = 0x00000760; // v7.6.0
const KIND_FONT = 0x00746e66;  // 'fnt\0'
const KIND_ALBUM = 0x00626c61; // 'alb\0'
const FMT_HLF4 = 0x484c4634;   // 'HLF4'
const FMT_FLT4 = 0x464c5434;   // 'FLT4'
const FMT_16U2 = 0x31365532;   // '16U2'
const TAG_COMP = 0x434f4d50;   // 'COMP'

export interface EncodeSlugOptions {
  /** Compress curve and band texture payloads using `.slug` LZ77 `'COMP'`. Default: true. */
  compress?: boolean;
}

export interface FontGlyphEncodeRecord {
  shape: SlugShapeData;
  outlineShape?: SlugShapeData;
  advanceWidth: number;
  verticalAdvance: number;
  verticalOriginY: number;
  contourCurveCount?: number;
  contourRleWords?: number[];
  outlineContourCurveCount?: number;
  outlineContourRleWords?: number[];
  decomposition?: number[];
  colorLayers?: SlugColorLayer[];
  baseAnchors?: SlugAnchor[];
  markAnchors?: SlugAnchor[];
  kerning?: Array<{ rightGlyph: number; value: number }>;
  verticalKerning?: Array<{ bottomGlyph: number; value: number }>;
  sequences?: SlugSequenceRule[];
  alternates?: SlugAlternate[];
  ligatureCarets?: number[];
}

export interface SlugFontEncodeInput {
  metrics: SlugFontMetrics;
  textures: SlugTextureData;
  /** Map from Unicode code point -> glyph index (0..glyphs.length - 1). */
  cmap: Map<number, number>;
  glyphs: FontGlyphEncodeRecord[];
  /** Sorted glyph class sets referenced by `0x80000000 | wordOffset` in sequence rules. */
  glyphClassPool?: Uint32Array;
  /** True if `outlineShape` parallel table should be emitted (`font + 0x1C`). */
  hasOutlineTable?: boolean;
  /** True if `-contours` RLE table should be emitted (`font + 0x24`). */
  hasContourTable?: boolean;
}

class BinaryBuilder {
  private buf: ArrayBuffer;
  private u8: Uint8Array;
  private view: DataView;
  private pos = 0;

  constructor(initialCapacity = 4096) {
    this.buf = new ArrayBuffer(Math.max(256, initialCapacity));
    this.u8 = new Uint8Array(this.buf);
    this.view = new DataView(this.buf);
  }

  get offset(): number {
    return this.pos;
  }

  private ensure(extra: number): void {
    const need = this.pos + extra;
    if (need <= this.buf.byteLength) return;
    let next = this.buf.byteLength * 2;
    while (next < need) next *= 2;
    const grown = new ArrayBuffer(next);
    new Uint8Array(grown).set(this.u8.subarray(0, this.pos));
    this.buf = grown;
    this.u8 = new Uint8Array(this.buf);
    this.view = new DataView(this.buf);
  }

  align(boundary: number): number {
    const mask = boundary - 1;
    const pad = (boundary - (this.pos & mask)) & mask;
    if (pad > 0) {
      this.ensure(pad);
      this.u8.fill(0, this.pos, this.pos + pad);
      this.pos += pad;
    }
    return this.pos;
  }

  reserve(bytes: number): number {
    this.ensure(bytes);
    const start = this.pos;
    this.u8.fill(0, start, start + bytes);
    this.pos += bytes;
    return start;
  }

  writeU8(v: number): void {
    this.ensure(1);
    this.u8[this.pos++] = v & 0xff;
  }

  writeU16(v: number): void {
    this.ensure(2);
    this.view.setUint16(this.pos, v & 0xffff, true);
    this.pos += 2;
  }

  writeU32(v: number): void {
    this.ensure(4);
    this.view.setUint32(this.pos, v >>> 0, true);
    this.pos += 4;
  }

  writeI32(v: number): void {
    this.ensure(4);
    this.view.setInt32(this.pos, v | 0, true);
    this.pos += 4;
  }

  writeF32(v: number): void {
    this.ensure(4);
    this.view.setFloat32(this.pos, v, true);
    this.pos += 4;
  }

  writeTag4(tag: string): void {
    // Stored little-endian in .slug files (e.g. 'MTRC' -> 0x4d545243 LE -> bytes 'C','R','T','M')
    const val =
      ((tag.charCodeAt(0) & 0xff) << 24) |
      ((tag.charCodeAt(1) & 0xff) << 16) |
      ((tag.charCodeAt(2) & 0xff) << 8) |
      (tag.charCodeAt(3) & 0xff);
    this.writeU32(val >>> 0);
  }

  writeAsciiZ(str: string): void {
    this.ensure(str.length + 1);
    for (let i = 0; i < str.length; i++) {
      const code = str.charCodeAt(i);
      this.u8[this.pos++] = code < 0x80 ? code : 0x3f;
    }
    this.u8[this.pos++] = 0;
  }

  writeBytes(bytes: Uint8Array): void {
    this.ensure(bytes.length);
    this.u8.set(bytes, this.pos);
    this.pos += bytes.length;
  }

  patchU16(at: number, v: number): void {
    this.view.setUint16(at, v & 0xffff, true);
  }

  patchU32(at: number, v: number): void {
    this.view.setUint32(at, v >>> 0, true);
  }

  patchI32(at: number, v: number): void {
    this.view.setInt32(at, v | 0, true);
  }

  patchF32(at: number, v: number): void {
    this.view.setFloat32(at, v, true);
  }

  finish(): Uint8Array {
    return this.u8.slice(0, this.pos);
  }
}

/**
 * Write shared 64-byte geometric shape prefix (`+0x00..+0x3F`) into `bb` at `at`.
 */
function writeShapeBaseAt(
  bb: BinaryBuilder,
  at: number,
  shape: SlugShapeData,
  contourCurveCount = 0,
  contourStartWord = 0
): void {
  bb.patchF32(at + 0x00, shape.bounds.minX);
  bb.patchF32(at + 0x04, shape.bounds.minY);
  bb.patchF32(at + 0x08, shape.bounds.maxX);
  bb.patchF32(at + 0x0c, shape.bounds.maxY);

  const locPacked = ((shape.bandLocY & 0xffff) << 16) | (shape.bandLocX & 0xffff);
  bb.patchU32(at + 0x10, locPacked >>> 0);

  const countPacked = ((shape.bandCountY & 0xff) << 16) | (shape.bandCountX & 0xffff);
  bb.patchU32(at + 0x14, countPacked >>> 0);

  bb.patchF32(at + 0x18, shape.bandScaleX);
  bb.patchF32(at + 0x1c, shape.bandScaleY);

  bb.patchU16(at + 0x20, contourCurveCount & 0xffff);

  const polyN = shape.polygon.length >>> 1;
  if (polyN >= 3 && polyN <= 6) {
    const triCode = shape.polygonTriangulation ?? (polyN === 3 ? 0 : 1);
    const polyInfo = ((triCode & 0xff) << 8) | (polyN & 0x0f);
    bb.patchU16(at + 0x22, polyInfo);
    for (let i = 0; i < polyN; i++) {
      bb.patchU16(at + 0x28 + i * 4, float32ToFloat16(shape.polygon[i * 2]));
      bb.patchU16(at + 0x28 + i * 4 + 2, float32ToFloat16(shape.polygon[i * 2 + 1]));
    }
  } else {
    bb.patchU16(at + 0x22, 0);
  }

  bb.patchU32(at + 0x24, contourStartWord >>> 0);
}

/**
 * Append texture payloads (64-byte aligned, optionally `'COMP'` compressed) and patch the 80-byte file header.
 */
function appendTexturesAndPatchHeader(
  bb: BinaryBuilder,
  textures: SlugTextureData,
  compress: boolean
): void {
  const curveRaw = new Uint8Array(
    textures.curveData.buffer,
    textures.curveData.byteOffset,
    textures.curveData.byteLength
  );
  const bandRaw = new Uint8Array(
    textures.bandData.buffer,
    textures.bandData.byteOffset,
    textures.bandData.byteLength
  );

  const curvePayload = compress ? compressSlugBlock(curveRaw) : curveRaw;
  const useCurveComp = compress && curvePayload.length < curveRaw.length;
  const curveBytes = useCurveComp ? curvePayload : curveRaw;

  const bandPayload = compress ? compressSlugBlock(bandRaw) : bandRaw;
  const useBandComp = compress && bandPayload.length < bandRaw.length;
  const bandBytes = useBandComp ? bandPayload : bandRaw;

  const curveOff = bb.align(64);
  bb.writeBytes(curveBytes);
  const bandOff = bb.align(64);
  bb.writeBytes(bandBytes);
  bb.align(64);

  // Patch curve texture descriptor (+0x20..+0x37)
  bb.patchU32(0x20, textures.curveFormat === 'rgba32float' ? FMT_FLT4 : FMT_HLF4);
  bb.patchU32(0x24, textures.curveWidth);
  bb.patchU32(0x28, textures.curveHeight);
  bb.patchU32(0x2c, useCurveComp ? TAG_COMP : 0);
  bb.patchU32(0x30, useCurveComp ? curveBytes.length : 0);
  bb.patchU32(0x34, curveOff);

  // Patch band texture descriptor (+0x38..+0x4F)
  bb.patchU32(0x38, FMT_16U2);
  bb.patchU32(0x3c, textures.bandWidth);
  bb.patchU32(0x40, textures.bandHeight);
  bb.patchU32(0x44, useBandComp ? TAG_COMP : 0);
  bb.patchU32(0x48, useBandComp ? bandBytes.length : 0);
  bb.patchU32(0x4c, bandOff);
}

/**
 * Serialize a compiled font into a complete `.slug` v7.6 binary font file (`'fnt\0'`).
 */
export function encodeSlugFont(
  input: SlugFontEncodeInput,
  options: EncodeSlugOptions = {}
): Uint8Array {
  const compress = options.compress ?? true;
  const bb = new BinaryBuilder(Math.max(16384, input.glyphs.length * 160));

  // 1. 80-byte file header (0x00..0x4F)
  bb.writeU32(MAGIC_SLUG);
  bb.writeU32(VERSION_76);
  bb.writeU32(KIND_FONT);
  bb.writeU32(1);
  bb.reserve(0x40); // +0x10..+0x4F (patched at end)

  // 2. Font body header at base = 0x50 (padded to 0x70 = 112B matching Terathon sizeof(FontHeader))
  const base = 0x50;
  bb.reserve(0x70);

  // 3. Metric property directory & payloads (`MTRC`..`OTLN`)
  const m = input.metrics;
  interface PropItem { tag: string; write: () => void; }
  const props: PropItem[] = [
    { tag: 'MTRC', write: () => { bb.writeF32(m.ascent); bb.writeF32(m.descent); bb.writeF32(m.lineGap); } },
    { tag: 'TYPO', write: () => { bb.writeF32(m.typoAscent); bb.writeF32(m.typoDescent); bb.writeF32(m.typoLineGap); } },
    { tag: 'HITE', write: () => { bb.writeF32(m.capHeight); bb.writeF32(m.exHeight); } },
    { tag: 'AXIS', write: () => { bb.writeF32(m.mathAxisHeight); } },
    { tag: 'BBOX', write: () => { bb.writeF32(m.bounds.minX); bb.writeF32(m.bounds.minY); bb.writeF32(m.bounds.maxX); bb.writeF32(m.bounds.maxY); } },
    { tag: 'SUBS', write: () => { bb.writeF32(m.subScaleX); bb.writeF32(m.subScaleY); bb.writeF32(m.subOffsetX); bb.writeF32(m.subOffsetY); } },
    { tag: 'SUPS', write: () => { bb.writeF32(m.superScaleX); bb.writeF32(m.superScaleY); bb.writeF32(m.superOffsetX); bb.writeF32(m.superOffsetY); } },
    { tag: 'CLAS', write: () => { bb.writeU32(m.weightClass); bb.writeU32(m.widthClass); bb.writeF32(m.slantAngle); } },
    { tag: 'SLNT', write: () => { bb.writeF32(m.slantAngle); } },
    { tag: 'NAME', write: () => { bb.writeAsciiZ(m.familyName); bb.align(4); } },
    { tag: 'SNAM', write: () => { bb.writeAsciiZ(m.styleName); bb.align(4); } },
    {
      tag: 'UNDR',
      write: () => {
        bb.writeF32(m.underlineSize);
        bb.writeF32(m.underlinePosition);
        bb.writeU16(m.underlineBandLoc?.[0] ?? 0);
        bb.writeU16(m.underlineBandLoc?.[1] ?? 0);
      },
    },
    {
      tag: 'STRK',
      write: () => {
        bb.writeF32(m.strikethroughSize);
        bb.writeF32(m.strikethroughPosition);
        bb.writeU16(m.strikethroughBandLoc?.[0] ?? 0);
        bb.writeU16(m.strikethroughBandLoc?.[1] ?? 0);
      },
    },
  ];
  if (m.polyVertexCount !== undefined) {
    props.push({
      tag: 'POLY',
      write: () => {
        bb.writeU32(m.polyVertexCount!);
        bb.writeF32(m.polyEdgeFactor ?? 1.0);
      },
    });
  }
  if (m.outlineSize !== undefined && m.outlineSize > 0) {
    props.push({
      tag: 'OTLN',
      write: () => {
        bb.writeF32(m.outlineSize!);
        bb.writeF32(m.outlineMiterLimit ?? 4.0);
        bb.writeU32(m.outlineJoin === 'round' ? 0x524f4e44 : 0x4245564c);
      },
    });
  }

  const metricDirAbs = bb.align(4);
  for (const p of props) {
    bb.writeTag4(p.tag);
    bb.writeU32(0); // patched relative to entry offset
  }
  for (let i = 0; i < props.length; i++) {
    const payloadAbs = bb.align(4);
    const entryAbs = metricDirAbs + i * 8;
    bb.patchU32(entryAbs + 4, payloadAbs - entryAbs);
    props[i].write();
  }
  bb.align(4);

  bb.patchU32(base + 0x00, props.length);
  bb.patchU32(base + 0x04, metricDirAbs - base);

  // 4. Two-level Unicode charmap (`pageDir` + `charPages`)
  let maxPage = 0;
  const pageMap = new Map<number, Uint32Array>();
  for (const [cp, gid] of input.cmap) {
    if (cp < 0 || cp > 0x10ffff || gid <= 0 || gid >= input.glyphs.length) continue;
    const page = cp >>> 8;
    if (page > maxPage) maxPage = page;
    let arr = pageMap.get(page);
    if (!arr) {
      arr = new Uint32Array(256);
      pageMap.set(page, arr);
    }
    arr[cp & 0xff] = gid;
  }
  const pageCount = pageMap.size > 0 ? maxPage + 1 : 1;
  const activePages = Array.from(pageMap.keys()).sort((a, b) => a - b);
  const pageIndexLookup = new Map<number, number>();
  activePages.forEach((p, idx) => pageIndexLookup.set(p, idx));

  const pageDirAbs = bb.align(4);
  for (let p = 0; p < pageCount; p++) {
    const idx = pageIndexLookup.get(p);
    bb.writeU16(idx !== undefined ? idx : 0xffff);
  }
  const charPagesAbs = bb.align(4);
  for (const p of activePages) {
    const arr = pageMap.get(p)!;
    for (let c = 0; c < 256; c++) bb.writeU32(arr[c]);
  }
  bb.patchU32(base + 0x08, pageCount);
  bb.patchU32(base + 0x0c, pageDirAbs - base);
  bb.patchU32(base + 0x10, charPagesAbs - base);

  // 5. Reserve 128-byte glyph array (+ optional parallel outline glyph array)
  const glyphCount = input.glyphs.length;
  const glyphTableAbs = bb.align(16);
  bb.reserve(glyphCount * 128);
  bb.patchU32(base + 0x14, glyphCount);
  bb.patchU32(base + 0x18, glyphTableAbs - base);

  let outlineTableAbs = 0;
  if (input.hasOutlineTable) {
    outlineTableAbs = bb.align(16);
    bb.reserve(glyphCount * 128);
    bb.patchU32(base + 0x1c, outlineTableAbs - base);
  }

  // 6. Emit auxiliary font tables and track per-glyph packed descriptors!
  // 6a. Glyph class pool (`+0x20`)
  if (input.glyphClassPool && input.glyphClassPool.length > 0) {
    const abs = bb.align(4);
    for (let i = 0; i < input.glyphClassPool.length; i++) {
      bb.writeU32(input.glyphClassPool[i]);
    }
    bb.patchU32(base + 0x20, abs - base);
  }

  // 6b. Embedded `-contours` RLE table (`+0x24`)
  const glyphContourStart = new Uint32Array(glyphCount);
  const outlineContourStart = new Uint32Array(glyphCount);
  if (input.hasContourTable) {
    const rleAll: number[] = [];
    for (let i = 0; i < glyphCount; i++) {
      const g = input.glyphs[i];
      if (g.contourRleWords && g.contourRleWords.length > 0) {
        glyphContourStart[i] = rleAll.length;
        for (const w of g.contourRleWords) rleAll.push(w >>> 0);
      }
    }
    if (input.hasOutlineTable) {
      for (let i = 0; i < glyphCount; i++) {
        const g = input.glyphs[i];
        if (g.outlineContourRleWords && g.outlineContourRleWords.length > 0) {
          outlineContourStart[i] = rleAll.length;
          for (const w of g.outlineContourRleWords) rleAll.push(w >>> 0);
        }
      }
    }
    if (rleAll.length > 0) {
      const abs = bb.align(4);
      for (const w of rleAll) bb.writeU32(w);
      bb.patchU32(base + 0x24, abs - base);
    }
  }

  // 6c. Canonical decomposition table (`+0x28`)
  const decompPacked = new Uint32Array(glyphCount);
  {
    const allDecomp: number[] = [];
    for (let i = 0; i < glyphCount; i++) {
      const d = input.glyphs[i].decomposition;
      if (d && d.length > 0) {
        const start = allDecomp.length;
        const cnt = Math.min(255, d.length);
        for (let k = 0; k < cnt; k++) allDecomp.push(d[k] >>> 0);
        decompPacked[i] = ((cnt << 24) | (start & 0x00ffffff)) >>> 0;
      }
    }
    if (allDecomp.length > 0) {
      const abs = bb.align(4);
      for (const gid of allDecomp) bb.writeU32(gid);
      bb.patchU32(base + 0x28, abs - base);
    }
  }

  // 6d. COLR/CPAL color layers table (`+0x2C`)
  const colorPacked = new Uint32Array(glyphCount);
  {
    const allLayers: SlugColorLayer[] = [];
    for (let i = 0; i < glyphCount; i++) {
      const layers = input.glyphs[i].colorLayers;
      if (layers && layers.length > 0) {
        const start = allLayers.length;
        const cnt = Math.min(255, layers.length);
        for (let k = 0; k < cnt; k++) allLayers.push(layers[k]);
        colorPacked[i] = ((cnt << 24) | (start & 0x00ffffff)) >>> 0;
      }
    }
    if (allLayers.length > 0) {
      const abs = bb.align(4);
      for (const l of allLayers) {
        bb.writeU32(l.glyphIndex);
        bb.writeU32(packColorU32(l.color));
      }
      bb.patchU32(base + 0x2c, abs - base);
    }
  }

  // 6e. Base anchors (`+0x30`) & Mark anchors (`+0x34`)
  const baseAnchorPacked = new Uint32Array(glyphCount);
  const markAnchorPacked = new Uint32Array(glyphCount);
  {
    const allBase: SlugAnchor[] = [];
    const allMark: SlugAnchor[] = [];
    for (let i = 0; i < glyphCount; i++) {
      const ba = input.glyphs[i].baseAnchors;
      if (ba && ba.length > 0) {
        const start = allBase.length;
        const cnt = Math.min(255, ba.length);
        for (let k = 0; k < cnt; k++) allBase.push(ba[k]);
        baseAnchorPacked[i] = ((cnt << 24) | (start & 0x00ffffff)) >>> 0;
      }
      const ma = input.glyphs[i].markAnchors;
      if (ma && ma.length > 0) {
        const start = allMark.length;
        const cnt = Math.min(255, ma.length);
        for (let k = 0; k < cnt; k++) allMark.push(ma[k]);
        markAnchorPacked[i] = ((cnt << 24) | (start & 0x00ffffff)) >>> 0;
      }
    }
    if (allBase.length > 0) {
      const abs = bb.align(4);
      for (const a of allBase) {
        bb.writeU32(a.anchorClass);
        bb.writeF32(a.x);
        bb.writeF32(a.y);
      }
      bb.patchU32(base + 0x30, abs - base);
    }
    if (allMark.length > 0) {
      const abs = bb.align(4);
      for (const a of allMark) {
        bb.writeU32(a.anchorClass);
        bb.writeF32(a.x);
        bb.writeF32(a.y);
      }
      bb.patchU32(base + 0x34, abs - base);
    }
  }

  // 6f. Horizontal kerning (`+0x38`) & Vertical kerning (`+0x3C`) with slice deduplication (`sub_140003550`)
  const serializeKernAxis = (
    isVertical: boolean,
    headerRelOff: number
  ): Uint32Array => {
    const packed = new Uint32Array(glyphCount);
    const allOther: number[] = [];
    const allVal: number[] = [];
    const allQuant: number[] = [];
    const hashBuckets = new Map<number, number[]>(); // hash -> list of packed `(cnt << 20) | start`

    for (let i = 0; i < glyphCount; i++) {
      const g = input.glyphs[i];
      const rawH = isVertical ? undefined : g.kerning;
      const rawV = isVertical ? g.verticalKerning : undefined;
      const rawLen = isVertical ? (rawV ? rawV.length : 0) : (rawH ? rawH.length : 0);
      if (rawLen === 0) continue;

      // Sort by target glyph ID without allocating wrapper objects when already sorted
      const cnt = rawLen < 4095 ? rawLen : 4095;
      let sortedOther: Int32Array;
      let sortedVal: Float32Array;
      let sortedQuant: Int32Array;
      if (isVertical) {
        const list = rawV!;
        let inOrder = true;
        for (let k = 1; k < rawLen; k++) {
          if (list[k].bottomGlyph < list[k - 1].bottomGlyph) { inOrder = false; break; }
        }
        const src = inOrder ? list : list.slice().sort((a, b) => a.bottomGlyph - b.bottomGlyph);
        sortedOther = new Int32Array(cnt);
        sortedVal = new Float32Array(cnt);
        sortedQuant = new Int32Array(cnt);
        for (let k = 0; k < cnt; k++) {
          sortedOther[k] = src[k].bottomGlyph;
          sortedVal[k] = src[k].value;
          sortedQuant[k] = Math.round(src[k].value * 1e6);
        }
      } else {
        const list = rawH!;
        let inOrder = true;
        for (let k = 1; k < rawLen; k++) {
          if (list[k].rightGlyph < list[k - 1].rightGlyph) { inOrder = false; break; }
        }
        const src = inOrder ? list : list.slice().sort((a, b) => a.rightGlyph - b.rightGlyph);
        sortedOther = new Int32Array(cnt);
        sortedVal = new Float32Array(cnt);
        sortedQuant = new Int32Array(cnt);
        for (let k = 0; k < cnt; k++) {
          sortedOther[k] = src[k].rightGlyph;
          sortedVal[k] = src[k].value;
          sortedQuant[k] = Math.round(src[k].value * 1e6);
        }
      }

      // Hash slice without string concatenation; verify exact equality on bucket hit
      let h = (0x811c9dc5 ^ cnt) >>> 0;
      for (let k = 0; k < cnt; k++) {
        h = Math.imul(h ^ sortedOther[k], 0x01000193) >>> 0;
        h = Math.imul(h ^ sortedQuant[k], 0x01000193) >>> 0;
      }

      let foundStart = -1;
      let bucket = hashBuckets.get(h);
      if (bucket) {
        for (let bi = 0; bi < bucket.length; bi++) {
          const entry = bucket[bi];
          if ((entry >>> 20) !== cnt) continue;
          const s = entry & 0x000fffff;
          let eq = true;
          for (let k = 0; k < cnt; k++) {
            if (allOther[s + k] !== sortedOther[k] || allQuant[s + k] !== sortedQuant[k]) {
              eq = false;
              break;
            }
          }
          if (eq) {
            foundStart = s;
            break;
          }
        }
      }

      if (foundStart < 0) {
        foundStart = allOther.length;
        for (let k = 0; k < cnt; k++) {
          allOther.push(sortedOther[k]);
          allVal.push(sortedVal[k]);
          allQuant.push(sortedQuant[k]);
        }
        const entry = ((cnt << 20) | (foundStart & 0x000fffff)) >>> 0;
        if (!bucket) {
          bucket = [entry];
          hashBuckets.set(h, bucket);
        } else {
          bucket.push(entry);
        }
        packed[i] = entry;
      } else {
        packed[i] = ((cnt << 20) | (foundStart & 0x000fffff)) >>> 0;
      }
    }

    if (allOther.length > 0) {
      const abs = bb.align(4);
      for (let k = 0; k < allOther.length; k++) {
        bb.writeU32(allOther[k]);
        bb.writeF32(allVal[k]);
      }
      bb.patchU32(base + headerRelOff, abs - base);
    }
    return packed;
  };

  const kernPacked = serializeKernAxis(false, 0x38);
  const vkernPacked = serializeKernAxis(true, 0x3c);

  // 6g. OpenType contextual/ligature sequence table (`+0x40`)
  const seqPacked = new Uint32Array(glyphCount);
  {
    const words: number[] = [];
    for (let i = 0; i < glyphCount; i++) {
      const rules = input.glyphs[i].sequences;
      if (!rules || rules.length === 0) continue;
      const startWord = words.length;
      const cnt = Math.min(4095, rules.length);
      for (let r = 0; r < cnt; r++) {
        const rule = rules[r];
        const mLen = rule.matchGlyphs.length;
        const bLen = rule.backtrackGlyphs.length;
        const lLen = rule.lookaheadGlyphs.length;
        const oLen = rule.outputGlyphs.length;
        const recWords = 2 + mLen + bLen + lLen + 1 + oLen;
        const w0 = ((recWords & 0xffff) << 16) | (rule.featureFlag & 0xffff);
        const w1 =
          ((oLen & 0xff) << 24) |
          ((lLen & 0xff) << 16) |
          ((bLen & 0xff) << 8) |
          (mLen & 0xff);
        words.push(w0 >>> 0, w1 >>> 0);
        for (const g of rule.matchGlyphs) words.push(g >>> 0);
        for (const g of rule.backtrackGlyphs) words.push(g >>> 0);
        for (const g of rule.lookaheadGlyphs) words.push(g >>> 0);
        words.push((rule.actionCode & 0xffff) >>> 0);
        for (const g of rule.outputGlyphs) words.push(g >>> 0);
      }
      seqPacked[i] = ((cnt << 20) | (startWord & 0x000fffff)) >>> 0;
    }
    if (words.length > 0) {
      const abs = bb.align(4);
      for (const w of words) bb.writeU32(w);
      bb.patchU32(base + 0x40, abs - base);
    }
  }

  // 6h. Alternates table (`+0x44`)
  const altPacked = new Uint32Array(glyphCount);
  {
    const allAlts: SlugAlternate[] = [];
    for (let i = 0; i < glyphCount; i++) {
      const alts = input.glyphs[i].alternates;
      if (!alts || alts.length === 0) continue;
      const start = allAlts.length;
      const cnt = Math.min(4095, alts.length);
      for (let k = 0; k < cnt; k++) allAlts.push(alts[k]);
      altPacked[i] = ((cnt << 20) | (start & 0x000fffff)) >>> 0;
    }
    if (allAlts.length > 0) {
      const abs = bb.align(4);
      for (const a of allAlts) {
        bb.writeU32(a.featureMask >>> 0);
        bb.writeU32(a.glyphIndex >>> 0);
      }
      bb.patchU32(base + 0x44, abs - base);
    }
  }

  // 6i. Ligature carets table (`+0x48`)
  const caretPacked = new Uint32Array(glyphCount);
  {
    const allCarets: number[] = [];
    for (let i = 0; i < glyphCount; i++) {
      const carets = input.glyphs[i].ligatureCarets;
      if (!carets || carets.length === 0) continue;
      const start = allCarets.length;
      const cnt = Math.min(255, carets.length);
      for (let k = 0; k < cnt; k++) allCarets.push(carets[k]);
      caretPacked[i] = ((cnt << 24) | (start & 0x00ffffff)) >>> 0;
    }
    if (allCarets.length > 0) {
      const abs = bb.align(4);
      for (const c of allCarets) bb.writeF32(c);
      bb.patchU32(base + 0x48, abs - base);
    }
  }

  // 7. Populate all 128-byte glyph records (+ optional outline glyph records)
  for (let i = 0; i < glyphCount; i++) {
    const g = input.glyphs[i];
    const go = glyphTableAbs + i * 128;
    writeShapeBaseAt(bb, go, g.shape, g.contourCurveCount ?? 0, glyphContourStart[i]);
    bb.patchF32(go + 0x40, g.shape.emOriginX ?? 0);
    bb.patchF32(go + 0x44, g.shape.emOriginY ?? 0);
    bb.patchF32(go + 0x48, g.advanceWidth);
    bb.patchF32(go + 0x4c, g.verticalAdvance);
    bb.patchF32(go + 0x50, g.verticalOriginY);
    bb.patchU32(go + 0x54, decompPacked[i]);
    bb.patchU32(go + 0x58, colorPacked[i]);
    bb.patchU32(go + 0x5c, baseAnchorPacked[i]);
    bb.patchU32(go + 0x60, markAnchorPacked[i]);
    bb.patchU32(go + 0x64, kernPacked[i]);
    bb.patchU32(go + 0x68, vkernPacked[i]);
    bb.patchU32(go + 0x6c, seqPacked[i]);
    bb.patchU32(go + 0x70, altPacked[i]);
    bb.patchU32(go + 0x74, caretPacked[i]);

    if (outlineTableAbs > 0) {
      const oo = outlineTableAbs + i * 128;
      const oShape = g.outlineShape ?? g.shape;
      writeShapeBaseAt(
        bb,
        oo,
        oShape,
        g.outlineContourCurveCount ?? 0,
        outlineContourStart[i]
      );
      bb.patchF32(oo + 0x40, oShape.emOriginX ?? 0);
      bb.patchF32(oo + 0x44, oShape.emOriginY ?? 0);
      bb.patchF32(oo + 0x48, g.advanceWidth);
      bb.patchF32(oo + 0x4c, g.verticalAdvance);
      bb.patchF32(oo + 0x50, g.verticalOriginY);
    }
  }

  // 8. Append 64-byte aligned curve & band textures
  appendTexturesAndPatchHeader(bb, input.textures, compress);
  return bb.finish();
}

/**
 * Serialize a `SlugAlbumData` (Picture Album `-pict` OR Icon/Multicolor mode `pictures.length === 0`)
 * into a complete `.slug` v7.6 binary album file (`'alb\0'`).
 */
export function encodeSlugAlbum(
  album: SlugAlbumData,
  options: EncodeSlugOptions = {}
): Uint8Array {
  const compress = options.compress ?? true;
  const bb = new BinaryBuilder(4096 + album.shapes.length * 128 + album.meshVertices.length * 44);

  // 1. 80-byte file header (0x00..0x4F)
  bb.writeU32(MAGIC_SLUG);
  bb.writeU32(VERSION_76);
  bb.writeU32(KIND_ALBUM);
  bb.writeU32(1);
  bb.reserve(0x40);

  // 2. Album body header at base = 0x50 (padded to 0x70 = 112B matching Terathon sizeof(AlbumHeader))
  const base = 0x50;
  bb.reserve(0x70);

  // 3. 96-byte ShapeData array (`shapeCount * 96`)
  const shapeCount = album.shapes.length;
  const shapeTableAbs = bb.align(16);
  if (shapeCount > 0) {
    bb.reserve(shapeCount * 96);
    for (let i = 0; i < shapeCount; i++) {
      const s = album.shapes[i];
      const so = shapeTableAbs + i * 96;
      writeShapeBaseAt(bb, so, s, s.contourCurveCount ?? 0, s.contourStartWord ?? 0);

      let rawFlags = 0;
      if (s.shaderFlags & GlyphShaderFlags.Linear) rawFlags |= 0x0001;
      if (s.isMulticolor) rawFlags |= 0x0002;
      if (s.shaderFlags & GlyphShaderFlags.EvenOdd) rawFlags |= 0x0004;
      const gradType = (s.shaderFlags >>> GlyphShaderFlags.GradientShift) & 0x03;
      rawFlags |= (gradType & 0x03) << 16;

      bb.patchU32(so + 0x40, rawFlags >>> 0);
      if (s.isMulticolor) {
        bb.patchU16(so + 0x44, (s.colorBandLocX ?? s.bandLocX) & 0xffff);
        bb.patchU16(so + 0x46, (s.colorBandLocY ?? s.bandLocY) & 0xffff);
      }
    }
    bb.patchU32(base + 0x00, shapeCount);
    bb.patchU32(base + 0x04, shapeTableAbs - base);
  }

  // 4. 64-byte PictureData array + per-picture ElementData (32B) & MeshRecord (16B)
  const picCount = album.pictures.length;
  if (picCount > 0) {
    const picTableAbs = bb.align(16);
    bb.reserve(picCount * 64);
    bb.patchU32(base + 0x08, picCount);
    bb.patchU32(base + 0x0c, picTableAbs - base);

    for (let p = 0; p < picCount; p++) {
      const pic = album.pictures[p];
      const po = picTableAbs + p * 64;

      // Derive picture flags if omitted
      let pFlags = pic.flags ?? 0;
      if (pFlags === 0) {
        for (const el of pic.elements) {
          if (el.shapeIndex < 0) {
            pFlags |= 0x02; // SLUG_STROKE
          } else {
            const sh = album.shapes[el.shapeIndex];
            if (sh) {
              if (sh.shaderFlags & GlyphShaderFlags.Linear) pFlags |= 0x01;
              if (sh.shaderFlags >>> GlyphShaderFlags.GradientShift) pFlags |= 0x04;
              if (sh.shaderFlags & GlyphShaderFlags.EvenOdd) pFlags |= 0x08;
            }
          }
        }
      }

      bb.patchU32(po + 0x00, pFlags >>> 0);
      bb.patchF32(po + 0x04, pic.canvasBounds.minX);
      bb.patchF32(po + 0x08, pic.canvasBounds.minY);
      bb.patchF32(po + 0x0c, pic.canvasBounds.maxX);
      bb.patchF32(po + 0x10, pic.canvasBounds.maxY);
      bb.patchF32(po + 0x14, pic.contentBounds.minX);
      bb.patchF32(po + 0x18, pic.contentBounds.minY);
      bb.patchF32(po + 0x1c, pic.contentBounds.maxX);
      bb.patchF32(po + 0x20, pic.contentBounds.maxY);
      bb.patchU32(po + 0x24, pic.elements.length);

      if (pic.elements.length > 0) {
        const elemAbs = bb.align(4);
        bb.patchU32(po + 0x28, elemAbs - po);
        for (const el of pic.elements) {
          bb.writeI32(el.shapeIndex);
          bb.writeU32(packColorU32(el.color));
          bb.writeF32(el.transform.m00);
          bb.writeF32(el.transform.m10);
          bb.writeF32(el.transform.m01);
          bb.writeF32(el.transform.m11);
          bb.writeF32(el.transform.tx);
          bb.writeF32(el.transform.ty);
        }
      }

      if (pic.meshes.length > 0) {
        const meshAbs = bb.align(4);
        bb.patchU32(po + 0x2c, meshAbs - po);
        for (const mr of pic.meshes) {
          bb.writeU32(mr.firstVertex);
          bb.writeU32(mr.vertexCount);
          bb.writeU32(mr.firstTriangle);
          bb.writeU32(mr.triangleCount);
        }
      }
    }
  }

  // 5. 40-byte AlbumMeshVertex array & uint16 meshIndices array
  if (album.meshVertices.length > 0) {
    const mvAbs = bb.align(4);
    bb.patchU32(base + 0x10, mvAbs - base);
    for (const v of album.meshVertices) {
      bb.writeF32(v.x);
      bb.writeF32(v.y);
      bb.writeF32(v.nx);
      bb.writeF32(v.ny);
      bb.writeF32(v.u);
      bb.writeF32(v.v);
      bb.writeU32(v.glyphLoc >>> 0);
      bb.writeU32(v.bandMaxFlags >>> 0);
      bb.writeF32(v.invScale);
      bb.writeU8(Math.max(0, Math.min(255, Math.floor(v.r * 255 + 0.5))));
      bb.writeU8(Math.max(0, Math.min(255, Math.floor(v.g * 255 + 0.5))));
      bb.writeU8(Math.max(0, Math.min(255, Math.floor(v.b * 255 + 0.5))));
      bb.writeU8(Math.max(0, Math.min(255, Math.floor(v.a * 255 + 0.5))));
    }
  }

  if (album.meshIndices.length > 0) {
    if (album.meshVertices.length > 0xffff) {
      throw new RangeError(
        `Slug v7.6 album mesh index overflow: ${album.meshVertices.length} mesh vertices exceed uint16 max (65535)`
      );
    }
    const miAbs = bb.align(4);
    bb.patchU32(base + 0x14, miAbs - base);
    for (let i = 0; i < album.meshIndices.length; i++) {
      bb.writeU16(album.meshIndices[i]);
    }
  }

  // 6. Append 64-byte aligned curve & band textures
  appendTexturesAndPatchHeader(bb, album.textures, compress);
  return bb.finish();
}
