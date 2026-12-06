/**
 * Zero-Dependency OpenType Layout & Color Table Extractor (`GPOS`, `GSUB`, `GDEF`, `COLR`, `CPAL`, `MATH`).
 *
 * Implements Terathon `slugfont.exe`'s exact OpenType feature extraction rules (verified from
 * `re_slugfont.md` Section 3.3):
 * - `GPOS`: LookupType 2 (PairPos fmt 1 & 2 for `kern` & `vkrn`), LookupType 4 (MarkToBase for
 *   `mark`/`abvm`/`blwm`), LookupType 6 (MarkToMark for `mkmk`), LookupType 9 Extension.
 * - `GSUB`: LookupType 1 (SingleSubst fmt 1 & 2), Type 2 (MultipleSubst -> `ccmp` decomp),
 *   Type 3 (AlternateSubst), Type 4 (LigatureSubst -> sequences), Type 6 (ChainingContextSubst
 *   fmt 1 & 3 -> contextual lookahead/backtrack `ccmp` with sorted glyph class pool & `actionCode=1`),
 *   Type 7 Extension.
 * - `GDEF`: `LigCaretList` -> per-glyph ligature carets.
 * - `COLR` v0 + `CPAL` v0/v1: multi-layer color emoji with BGRA -> RGBA swizzle.
 */

import type {
  SlugAlternate,
  SlugAnchor,
  SlugColorLayer,
  SlugSequenceRule,
} from '../core/types';

export interface SfntTableEntry {
  offset: number;
  length: number;
}

export interface ExtractedOpenTypeTables {
  kerning: Map<number, Map<number, number>>;
  verticalKerning: Map<number, Map<number, number>>;
  baseAnchors: Map<number, SlugAnchor[]>;
  markAnchors: Map<number, SlugAnchor[]>;
  alternates: Map<number, SlugAlternate[]>;
  decompositions: Map<number, number[]>;
  sequences: Map<number, SlugSequenceRule[]>;
  glyphClassPool: Uint32Array;
  ligatureCarets: Map<number, number[]>;
  colorLayers: Map<number, SlugColorLayer[]>;
  mathAxisHeight?: number;
}

export interface OpenTypeExtractOptions {
  enableKern?: boolean;
  enableMark?: boolean;
  enableSeq?: boolean;
  enableAlt?: boolean;
  enableLayer?: boolean;
  /** Optional `cmap` map (codePoint -> glyphId) for Terathon built-in Unicode fallback alternates (`hmin`/`frac`/`dtls`). */
  cmap?: Map<number, number>;
}

function readTag4(bytes: Uint8Array, off: number): string {
  return String.fromCharCode(bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]);
}

function parseCoverage(view: DataView, covOff: number): number[] {
  if (covOff <= 0 || covOff + 4 > view.byteLength) return [];
  const fmt = view.getUint16(covOff, false);
  const out: number[] = [];
  if (fmt === 1) {
    const count = view.getUint16(covOff + 2, false);
    for (let i = 0; i < count; i++) {
      out.push(view.getUint16(covOff + 4 + i * 2, false));
    }
  } else if (fmt === 2) {
    const rangeCount = view.getUint16(covOff + 2, false);
    for (let r = 0; r < rangeCount; r++) {
      const startG = view.getUint16(covOff + 4 + r * 6, false);
      const endG = view.getUint16(covOff + 6 + r * 6, false);
      for (let g = startG; g <= endG; g++) out.push(g);
    }
  }
  return out;
}

function parseClassDef(view: DataView, cdOff: number, glyphCount: number): Map<number, number[]> {
  const byClass = new Map<number, number[]>();
  const assigned = new Uint8Array(glyphCount);
  if (cdOff <= 0 || cdOff + 4 > view.byteLength) return byClass;
  const fmt = view.getUint16(cdOff, false);
  if (fmt === 1) {
    const startG = view.getUint16(cdOff + 2, false);
    const count = view.getUint16(cdOff + 4, false);
    for (let i = 0; i < count; i++) {
      const gid = startG + i;
      if (gid >= glyphCount) break;
      const cls = view.getUint16(cdOff + 6 + i * 2, false);
      assigned[gid] = 1;
      if (cls !== 0) {
        let arr = byClass.get(cls);
        if (!arr) { arr = []; byClass.set(cls, arr); }
        arr.push(gid);
      }
    }
  } else if (fmt === 2) {
    const rangeCount = view.getUint16(cdOff + 2, false);
    for (let r = 0; r < rangeCount; r++) {
      const startG = view.getUint16(cdOff + 4 + r * 6, false);
      const endG = Math.min(glyphCount - 1, view.getUint16(cdOff + 6 + r * 6, false));
      const cls = view.getUint16(cdOff + 8 + r * 6, false);
      for (let g = startG; g <= endG; g++) {
        assigned[g] = 1;
        if (cls !== 0) {
          let arr = byClass.get(cls);
          if (!arr) { arr = []; byClass.set(cls, arr); }
          arr.push(g);
        }
      }
    }
  }
  return byClass;
}

function valueRecordSize(vf: number): number {
  let bits = 0;
  let v = vf & 0xff;
  while (v) {
    bits += v & 1;
    v >>>= 1;
  }
  return bits * 2;
}

function readValueRecordXAdvance(view: DataView, off: number, vf: number): number {
  if ((vf & 0x0004) === 0) return 0;
  let pos = off;
  if (vf & 0x0001) pos += 2; // XPlacement
  if (vf & 0x0002) pos += 2; // YPlacement
  return view.getInt16(pos, false);
}

function readValueRecordYAdvance(view: DataView, off: number, vf: number): number {
  if ((vf & 0x0008) === 0) return 0;
  let pos = off;
  if (vf & 0x0001) pos += 2;
  if (vf & 0x0002) pos += 2;
  if (vf & 0x0004) pos += 2;
  return view.getInt16(pos, false);
}

function readAnchor(view: DataView, anchorOff: number, invUpm: number): [number, number] | null {
  if (anchorOff <= 0 || anchorOff + 6 > view.byteLength) return null;
  const x = view.getInt16(anchorOff + 2, false) * invUpm;
  const y = view.getInt16(anchorOff + 4, false) * invUpm;
  return [x, y];
}

/** Collect map of `lookupIndex -> Set<featureTag>` from a GPOS or GSUB FeatureList. */
function mapLookupsToFeatures(
  bytes: Uint8Array,
  view: DataView,
  tableOff: number
): { lookupListOff: number; lookupTags: Map<number, Set<string>> } | null {
  if (tableOff + 10 > bytes.length) return null;
  const featListRel = view.getUint16(tableOff + 6, false);
  const lookupListRel = view.getUint16(tableOff + 8, false);
  const featListOff = tableOff + featListRel;
  const lookupListOff = tableOff + lookupListRel;
  if (featListOff + 2 > bytes.length || lookupListOff + 2 > bytes.length) return null;

  const featCount = view.getUint16(featListOff, false);
  const lookupTags = new Map<number, Set<string>>();
  for (let i = 0; i < featCount; i++) {
    const recOff = featListOff + 2 + i * 6;
    if (recOff + 6 > bytes.length) break;
    const tag = readTag4(bytes, recOff);
    const featOff = featListOff + view.getUint16(recOff + 4, false);
    if (featOff + 4 > bytes.length) continue;
    const liCount = view.getUint16(featOff + 2, false);
    for (let k = 0; k < liCount; k++) {
      const lIdx = view.getUint16(featOff + 4 + k * 2, false);
      let set = lookupTags.get(lIdx);
      if (!set) { set = new Set(); lookupTags.set(lIdx, set); }
      set.add(tag);
    }
  }
  return { lookupListOff, lookupTags };
}

/** Terathon's exact `.slug` v7.6 alternate feature mask mapping (`slugfont.exe` `sub_140001640`). */
function mapAlternateFeatureTag(tag: string): number | null {
  switch (tag) {
    case 'hist': return 0x00000002;
    case 'smcp': return 0x00000004;
    case 'c2sc': return 0x00000008;
    case 'titl': return 0x00000010;
    case 'unic': return 0x00000020;
    case 'case': return 0x00000040;
    case 'zero': return 0x00000080;
    case 'hmin': return 0x00000100;
    case 'frac': return 0x01000200;
    case 'numr': return 0x02000200;
    case 'dnom': return 0x03000200;
    case 'dtls': return 0x00000400;
    case 'rtlm': return 0x00004000;
    case 'rvrn': return 0x00008000;
    case 'lnum': return 0x00010000;
    case 'onum': return 0x00020000;
    case 'tnum': return 0x00040000;
    case 'pnum': return 0x00080000;
    case 'subs': return 0x00100000;
    case 'sups': return 0x00200000;
    case 'sinf': return 0x00400000;
    case 'ordn': return 0x00800000;
    case 'init': return 0x01000000;
    case 'medi': return 0x02000000;
    case 'fina': return 0x03000000;
    case 'isol': return 0x04000000;
    case 'vert': return 0x08000000;
    default: {
      if (tag.startsWith('ss')) {
        const n = parseInt(tag.slice(2), 10);
        if (n >= 1 && n <= 20) return (((n & 0xff) << 24) | 0x00000001) >>> 0;
      }
      if (tag.startsWith('ms')) {
        const n = parseInt(tag.slice(2), 10);
        if (n >= 1 && n <= 13) return (((n & 0xff) << 24) | 0x00000800) >>> 0;
      }
      return null;
    }
  }
}

/** Terathon's exact `.slug` v7.6 6-feature sequence mask (`slugfont.exe` `sub_140005b03`). */
function mapSequenceFeatureTag(tag: string): number {
  switch (tag) {
    case 'ccmp': return 0x0001;
    case 'liga': return 0x0002;
    case 'rlig': return 0x0004;
    case 'dlig': return 0x0008;
    case 'hlig': return 0x0010;
    case 'afrc': return 0x0100;
    default: return 0;
  }
}

/**
 * Extract all `.slug` v7.6 OpenType layout & color tables from an SFNT font buffer.
 */
export function extractOpenTypeTables(
  bytes: Uint8Array,
  view: DataView,
  tables: Map<string, SfntTableEntry>,
  glyphCount: number,
  unitsPerEm: number,
  options: OpenTypeExtractOptions = {}
): ExtractedOpenTypeTables {
  const enableKern = options.enableKern ?? true;
  const enableMark = options.enableMark ?? true;
  const enableSeq = options.enableSeq ?? true;
  const enableAlt = options.enableAlt ?? true;
  const enableLayer = options.enableLayer ?? true;

  const invUpm = 1 / unitsPerEm;
  const kerning = new Map<number, Map<number, number>>();
  const verticalKerning = new Map<number, Map<number, number>>();
  const baseAnchors = new Map<number, SlugAnchor[]>();
  const markAnchors = new Map<number, SlugAnchor[]>();
  const alternates = new Map<number, SlugAlternate[]>();
  const decompositions = new Map<number, number[]>();
  const sequences = new Map<number, SlugSequenceRule[]>();
  const ligatureCarets = new Map<number, number[]>();
  const colorLayers = new Map<number, SlugColorLayer[]>();

  // Deduplicated sorted glyph-class pool (`font + 0x20`)
  const classPoolWords: number[] = [];
  const classPoolMap = new Map<string, number>();
  const internGlyphClass = (gids: number[]): number => {
    const uniq = Array.from(new Set(gids)).sort((a, b) => a - b);
    if (uniq.length === 1) return uniq[0] >>> 0;
    const key = uniq.join(',');
    let wordOff = classPoolMap.get(key);
    if (wordOff === undefined) {
      wordOff = classPoolWords.length;
      classPoolMap.set(key, wordOff);
      classPoolWords.push(uniq.length >>> 0);
      for (const g of uniq) classPoolWords.push(g >>> 0);
    }
    return (0x80000000 | (wordOff & 0x7fffffff)) >>> 0;
  };

  // ============================================================================
  // 1. GPOS: Kerning (`kern`, `vkrn`) + Mark Attachment (`mark`, `abvm`, `blwm`, `mkmk`)
  // ============================================================================
  const gposTab = tables.get('GPOS');
  if (gposTab && (enableKern || enableMark)) {
    const info = mapLookupsToFeatures(bytes, view, gposTab.offset);
    if (info) {
      const { lookupListOff, lookupTags } = info;
      const lookupCount = view.getUint16(lookupListOff, false);
      let nextBaseAnchorClass = 0;
      let nextMarkAnchorClass = 0x10000;

      const setKern = (map: Map<number, Map<number, number>>, g1: number, g2: number, val: number) => {
        if (val === 0 || g1 >= glyphCount || g2 >= glyphCount) return;
        let row = map.get(g1);
        if (!row) { row = new Map(); map.set(g1, row); }
        if (!row.has(g2)) row.set(g2, val * invUpm);
      };

      const addAnchor = (map: Map<number, SlugAnchor[]>, gid: number, cls: number, x: number, y: number) => {
        if (gid >= glyphCount) return;
        let arr = map.get(gid);
        if (!arr) { arr = []; map.set(gid, arr); }
        arr.push({ anchorClass: cls, x, y });
      };

      const processGposSubtable = (lType: number, subOff: number, tags: Set<string>) => {
        if (lType === 9) {
          const extType = view.getUint16(subOff + 2, false);
          const extOff = subOff + view.getUint32(subOff + 4, false);
          processGposSubtable(extType, extOff, tags);
          return;
        }
        if (lType === 2 && enableKern && (tags.has('kern') || tags.has('vkrn'))) {
          const isVert = tags.has('vkrn') && !tags.has('kern');
          const targetMap = isVert ? verticalKerning : kerning;
          const fmt = view.getUint16(subOff, false);
          const cov = parseCoverage(view, subOff + view.getUint16(subOff + 2, false));
          const vf1 = view.getUint16(subOff + 4, false);
          const vf2 = view.getUint16(subOff + 6, false);
          const sz1 = valueRecordSize(vf1);
          const sz2 = valueRecordSize(vf2);
          if (fmt === 1) {
            const pairSetCount = view.getUint16(subOff + 8, false);
            const recStride = 2 + sz1 + sz2;
            for (let i = 0; i < Math.min(cov.length, pairSetCount); i++) {
              const leftG = cov[i];
              const psOff = subOff + view.getUint16(subOff + 10 + i * 2, false);
              const pairCount = view.getUint16(psOff, false);
              for (let j = 0; j < pairCount; j++) {
                const pOff = psOff + 2 + j * recStride;
                const rightG = view.getUint16(pOff, false);
                const val = isVert
                  ? readValueRecordYAdvance(view, pOff + 2, vf1)
                  : readValueRecordXAdvance(view, pOff + 2, vf1);
                if (val !== 0) setKern(targetMap, leftG, rightG, val);
              }
            }
          } else if (fmt === 2) {
            const cd1 = parseClassDef(view, subOff + view.getUint16(subOff + 8, false), glyphCount);
            const cd2 = parseClassDef(view, subOff + view.getUint16(subOff + 10, false), glyphCount);
            const c1Count = view.getUint16(subOff + 12, false);
            const c2Count = view.getUint16(subOff + 14, false);
            const recSize = sz1 + sz2;
            const matBase = subOff + 16;

            // Only emit pairs where left glyph is in coverage (class 0 left glyphs = cov glyphs not in cd1)
            const covSet = new Set(cov);
            const c1Lists: number[][] = Array.from({ length: c1Count }, () => []);
            const assigned1 = new Set<number>();
            for (const [cls, list] of cd1) {
              if (cls < c1Count) {
                for (const g of list) {
                  assigned1.add(g);
                  if (covSet.has(g)) c1Lists[cls].push(g);
                }
              }
            }
            for (const g of cov) {
              if (!assigned1.has(g) && c1Count > 0) c1Lists[0].push(g);
            }

            // Limit ClassDef expansion only to non-zero cells (fast even on large fonts!)
            for (let c1 = 0; c1 < c1Count; c1++) {
              const leftList = c1Lists[c1];
              if (leftList.length === 0) continue;
              for (let c2 = 1; c2 < c2Count; c2++) {
                const rightList = cd2.get(c2);
                if (!rightList || rightList.length === 0) continue;
                const cellOff = matBase + (c1 * c2Count + c2) * recSize;
                const val = isVert
                  ? readValueRecordYAdvance(view, cellOff, vf1)
                  : readValueRecordXAdvance(view, cellOff, vf1);
                if (val === 0) continue;
                for (let a = 0; a < leftList.length; a++) {
                  for (let b = 0; b < rightList.length; b++) {
                    setKern(targetMap, leftList[a], rightList[b], val);
                  }
                }
              }
            }
          }
        } else if (
          (lType === 4 && enableMark && (tags.has('mark') || tags.has('abvm') || tags.has('blwm'))) ||
          (lType === 6 && enableMark && tags.has('mkmk'))
        ) {
          const fmt = view.getUint16(subOff, false);
          if (fmt !== 1) return;
          const markCov = parseCoverage(view, subOff + view.getUint16(subOff + 2, false));
          const baseCov = parseCoverage(view, subOff + view.getUint16(subOff + 4, false));
          const classCount = view.getUint16(subOff + 6, false);
          const markArrOff = subOff + view.getUint16(subOff + 8, false);
          const baseArrOff = subOff + view.getUint16(subOff + 10, false);

          const classBaseId = lType === 4 ? nextBaseAnchorClass : nextMarkAnchorClass;
          if (lType === 4) nextBaseAnchorClass += classCount;
          else nextMarkAnchorClass += classCount;

          const markCount = view.getUint16(markArrOff, false);
          for (let m = 0; m < Math.min(markCount, markCov.length); m++) {
            const cls = view.getUint16(markArrOff + 2 + m * 4, false);
            const ancRel = view.getUint16(markArrOff + 4 + m * 4, false);
            if (ancRel === 0 || cls >= classCount) continue;
            const anc = readAnchor(view, markArrOff + ancRel, invUpm);
            if (anc) addAnchor(markAnchors, markCov[m], classBaseId + cls, anc[0], anc[1]);
          }

          const baseCount = view.getUint16(baseArrOff, false);
          for (let b = 0; b < Math.min(baseCount, baseCov.length); b++) {
            const rowOff = baseArrOff + 2 + b * classCount * 2;
            for (let c = 0; c < classCount; c++) {
              const ancRel = view.getUint16(rowOff + c * 2, false);
              if (ancRel === 0) continue;
              const anc = readAnchor(view, baseArrOff + ancRel, invUpm);
              if (anc) addAnchor(baseAnchors, baseCov[b], classBaseId + c, anc[0], anc[1]);
            }
          }
        }
      };

      for (let li = 0; li < lookupCount; li++) {
        const tags = lookupTags.get(li);
        if (!tags) continue;
        const lOff = lookupListOff + view.getUint16(lookupListOff + 2 + li * 2, false);
        const lType = view.getUint16(lOff, false);
        const subCount = view.getUint16(lOff + 4, false);
        for (let s = 0; s < subCount; s++) {
          const subOff = lOff + view.getUint16(lOff + 6 + s * 2, false);
          processGposSubtable(lType, subOff, tags);
        }
      }
    }
  }

  // Merge legacy TrueType `kern` Format 0 pairs (GPOS takes precedence via `!row.has(right)`)
  const kernTab = tables.get('kern');
  if (enableKern && kernTab && kernTab.length >= 18) {
    const base = kernTab.offset;
    const version = view.getUint16(base, false);
    if (version === 0) {
      const nTables = view.getUint16(base + 2, false);
      let stOff = base + 4;
      for (let t = 0; t < nTables && stOff + 6 <= base + kernTab.length; t++) {
        const stLen = view.getUint16(stOff + 2, false);
        const cov = view.getUint16(stOff + 4, false);
        const fmt = cov >>> 8;
        if (fmt === 0 && (cov & 1) !== 0 && stOff + 14 <= base + kernTab.length) {
          const nPairs = view.getUint16(stOff + 6, false);
          let p = stOff + 14;
          for (let i = 0; i < nPairs && p + 6 <= base + kernTab.length; i++) {
            const left = view.getUint16(p, false);
            const right = view.getUint16(p + 2, false);
            const val = view.getInt16(p + 4, false);
            p += 6;
            if (val !== 0 && left < glyphCount && right < glyphCount) {
              let row = kerning.get(left);
              if (!row) { row = new Map(); kerning.set(left, row); }
              if (!row.has(right)) row.set(right, val * invUpm);
            }
          }
        }
        stOff += Math.max(6, stLen);
      }
    }
  }

  // ============================================================================
  // 2. GSUB: Alternates, Decompositions, Ligatures & Contextual `ccmp` Sequences
  // ============================================================================
  const gsubTab = tables.get('GSUB');
  if (gsubTab && (enableAlt || enableSeq)) {
    const info = mapLookupsToFeatures(bytes, view, gsubTab.offset);
    if (info) {
      const { lookupListOff, lookupTags } = info;
      const lookupCount = view.getUint16(lookupListOff, false);

      // Helper to read a SingleSubst lookup (`lookupIndex`) into a Map<inGid, outGid> (used by ChainingContextSubst!)
      const extractSingleSubstMap = (lIdx: number): Map<number, number> => {
        const map = new Map<number, number>();
        if (lIdx >= lookupCount) return map;
        const lOff = lookupListOff + view.getUint16(lookupListOff + 2 + lIdx * 2, false);
        let lType = view.getUint16(lOff, false);
        const subCount = view.getUint16(lOff + 4, false);
        for (let s = 0; s < subCount; s++) {
          let subOff = lOff + view.getUint16(lOff + 6 + s * 2, false);
          let curType = lType;
          if (curType === 7) {
            curType = view.getUint16(subOff + 2, false);
            subOff = subOff + view.getUint32(subOff + 4, false);
          }
          if (curType !== 1) continue;
          const fmt = view.getUint16(subOff, false);
          const cov = parseCoverage(view, subOff + view.getUint16(subOff + 2, false));
          if (fmt === 1) {
            const delta = view.getInt16(subOff + 4, false);
            for (const g of cov) {
              const outG = (g + delta) & 0xffff;
              if (outG < glyphCount) map.set(g, outG);
            }
          } else if (fmt === 2) {
            const cnt = view.getUint16(subOff + 4, false);
            for (let i = 0; i < Math.min(cnt, cov.length); i++) {
              const outG = view.getUint16(subOff + 6 + i * 2, false);
              if (outG < glyphCount) map.set(cov[i], outG);
            }
          }
        }
        return map;
      };

      const addAlt = (gid: number, mask: number, altGid: number) => {
        if (gid >= glyphCount || altGid >= glyphCount) return;
        // Keep identity mappings for Arabic joining forms (`init`/`medi`/`fina`/`isol`, matching `slugfont.exe`)
        const isArabicForm =
          mask === 0x01000000 || mask === 0x02000000 || mask === 0x03000000 || mask === 0x04000000;
        if (altGid === gid && !isArabicForm) return;
        let arr = alternates.get(gid);
        if (!arr) { arr = []; alternates.set(gid, arr); }
        if (!arr.some((x) => x.featureMask === mask)) {
          arr.push({ featureMask: mask, glyphIndex: altGid });
        }
      };

      const addSeq = (gid: number, rule: SlugSequenceRule) => {
        if (gid >= glyphCount) return;
        let arr = sequences.get(gid);
        if (!arr) { arr = []; sequences.set(gid, arr); }
        arr.push(rule);
      };

      const processGsubSubtable = (lType: number, subOff: number, tags: Set<string>) => {
        if (lType === 7) {
          const extType = view.getUint16(subOff + 2, false);
          const extOff = subOff + view.getUint32(subOff + 4, false);
          processGsubSubtable(extType, extOff, tags);
          return;
        }

        if (lType === 1 && enableAlt) {
          // SingleSubst -> alternates for whitelisted tags
          const altMasks: number[] = [];
          for (const t of tags) {
            const m = mapAlternateFeatureTag(t);
            if (m !== null) altMasks.push(m);
          }
          if (altMasks.length === 0) return;

          const fmt = view.getUint16(subOff, false);
          const cov = parseCoverage(view, subOff + view.getUint16(subOff + 2, false));
          if (fmt === 1) {
            const delta = view.getInt16(subOff + 4, false);
            for (const g of cov) {
              const outG = (g + delta) & 0xffff;
              for (const mask of altMasks) addAlt(g, mask, outG);
            }
          } else if (fmt === 2) {
            const cnt = view.getUint16(subOff + 4, false);
            for (let i = 0; i < Math.min(cnt, cov.length); i++) {
              const outG = view.getUint16(subOff + 6 + i * 2, false);
              for (const mask of altMasks) addAlt(cov[i], mask, outG);
            }
          }
        } else if (lType === 2 && enableSeq && tags.has('ccmp')) {
          // MultipleSubst -> canonical decomposition (`font + 0x28` / `glyph + 0x54`)
          const fmt = view.getUint16(subOff, false);
          if (fmt !== 1) return;
          const cov = parseCoverage(view, subOff + view.getUint16(subOff + 2, false));
          const seqCount = view.getUint16(subOff + 4, false);
          for (let i = 0; i < Math.min(seqCount, cov.length); i++) {
            const sOff = subOff + view.getUint16(subOff + 6 + i * 2, false);
            const gCnt = view.getUint16(sOff, false);
            if (gCnt >= 2 && gCnt <= 254 && !decompositions.has(cov[i])) {
              const out: number[] = [];
              for (let k = 0; k < gCnt; k++) out.push(view.getUint16(sOff + 2 + k * 2, false));
              decompositions.set(cov[i], out);
            }
          }
        } else if (lType === 3 && enableAlt) {
          // AlternateSubst -> first alternate for whitelisted tags
          const altMasks: number[] = [];
          for (const t of tags) {
            const m = mapAlternateFeatureTag(t);
            if (m !== null) altMasks.push(m);
          }
          if (altMasks.length === 0) return;
          const cov = parseCoverage(view, subOff + view.getUint16(subOff + 2, false));
          const setCount = view.getUint16(subOff + 4, false);
          for (let i = 0; i < Math.min(setCount, cov.length); i++) {
            const aOff = subOff + view.getUint16(subOff + 6 + i * 2, false);
            const aCnt = view.getUint16(aOff, false);
            if (aCnt > 0) {
              const outG = view.getUint16(aOff + 2, false);
              for (const mask of altMasks) addAlt(cov[i], mask, outG);
            }
          }
        } else if (lType === 4 && enableSeq) {
          // LigatureSubst -> sequences under 6 whitelisted tags
          let seqMask = 0;
          for (const t of tags) seqMask |= mapSequenceFeatureTag(t);
          if (seqMask === 0) return;

          const cov = parseCoverage(view, subOff + view.getUint16(subOff + 2, false));
          const setCount = view.getUint16(subOff + 4, false);
          for (let i = 0; i < Math.min(setCount, cov.length); i++) {
            const firstG = cov[i];
            const lsOff = subOff + view.getUint16(subOff + 6 + i * 2, false);
            const ligCount = view.getUint16(lsOff, false);
            for (let l = 0; l < ligCount; l++) {
              const ligOff = lsOff + view.getUint16(lsOff + 2 + l * 2, false);
              const ligG = view.getUint16(ligOff, false);
              const compCount = view.getUint16(ligOff + 2, false);
              if (compCount < 2 || ligG >= glyphCount) continue;
              const matchGlyphs: number[] = [];
              for (let c = 0; c < compCount - 1; c++) {
                matchGlyphs.push(view.getUint16(ligOff + 4 + c * 2, false));
              }
              addSeq(firstG, {
                featureFlag: seqMask,
                matchGlyphs,
                backtrackGlyphs: [],
                lookaheadGlyphs: [],
                actionCode: 0,
                outputGlyphs: [ligG],
              });
            }
          }
        } else if (lType === 6 && enableSeq && tags.has('ccmp')) {
          // ChainingContextSubst Format 3 (coverage-based contextual `ccmp`, e.g. `i` + combining mark -> dotless `ı`!)
          const fmt = view.getUint16(subOff, false);
          if (fmt === 3) {
            let p = subOff + 2;
            const btCount = view.getUint16(p, false); p += 2;
            const btCovs: number[][] = [];
            for (let i = 0; i < btCount; i++) {
              btCovs.push(parseCoverage(view, subOff + view.getUint16(p, false)));
              p += 2;
            }
            const inCount = view.getUint16(p, false); p += 2;
            const inCovs: number[][] = [];
            for (let i = 0; i < inCount; i++) {
              inCovs.push(parseCoverage(view, subOff + view.getUint16(p, false)));
              p += 2;
            }
            const laCount = view.getUint16(p, false); p += 2;
            const laCovs: number[][] = [];
            for (let i = 0; i < laCount; i++) {
              laCovs.push(parseCoverage(view, subOff + view.getUint16(p, false)));
              p += 2;
            }
            const substCount = view.getUint16(p, false); p += 2;
            if (inCount === 1 && substCount === 1 && (btCount > 0 || laCount > 0)) {
              const seqIndex = view.getUint16(p, false);
              const lookupIdx = view.getUint16(p + 2, false);
              if (seqIndex === 0) {
                const subMap = extractSingleSubstMap(lookupIdx);
                const btWords = btCovs.map((c) => internGlyphClass(c));
                const laWords = laCovs.map((c) => internGlyphClass(c));
                for (const triggerG of inCovs[0]) {
                  const outG = subMap.get(triggerG);
                  if (outG !== undefined && outG !== triggerG) {
                    addSeq(triggerG, {
                      featureFlag: 0x0001, // ccmp
                      matchGlyphs: [],
                      backtrackGlyphs: btWords,
                      lookaheadGlyphs: laWords,
                      actionCode: 1, // single-glyph contextual replace!
                      outputGlyphs: [outG],
                    });
                  }
                }
              }
            }
          }
        }
      };

      for (let li = 0; li < lookupCount; li++) {
        const tags = lookupTags.get(li);
        if (!tags) continue;
        const lOff = lookupListOff + view.getUint16(lookupListOff + 2 + li * 2, false);
        const lType = view.getUint16(lOff, false);
        const subCount = view.getUint16(lOff + 4, false);
        for (let s = 0; s < subCount; s++) {
          const subOff = lOff + view.getUint16(lOff + 6 + s * 2, false);
          processGsubSubtable(lType, subOff, tags);
        }
      }

      // Sort each glyph's sequence rules so longer matches (e.g. ffi before fi) and contextual rules test first
      for (const list of sequences.values()) {
        list.sort((a, b) => b.matchGlyphs.length - a.matchGlyphs.length || b.lookaheadGlyphs.length - a.lookaheadGlyphs.length);
      }
    }
  }

  // Synthesize Terathon's built-in Unicode fallback alternates from `cmap` (`slugfont.exe`):
  // '-' (U+002D) & soft hyphen (U+00AD) -> U+2212 minus (`hmin` 0x00000100)
  // '/' (U+002F) -> U+2044 fraction slash (`frac` 0x01000200)
  // 'i' (U+0069) -> U+0131 dotless i (`dtls` 0x00000400)
  // 'j' (U+006A) -> U+0237 dotless j (`dtls` 0x00000400)
  if (enableAlt && options.cmap) {
    const cm = options.cmap;
    const addFallbackAlt = (srcCp: number, mask: number, dstCp: number) => {
      const gSrc = cm.get(srcCp);
      const gDst = cm.get(dstCp);
      if (!gSrc || !gDst || gSrc === gDst || gSrc >= glyphCount || gDst >= glyphCount) return;
      let arr = alternates.get(gSrc);
      if (!arr) { arr = []; alternates.set(gSrc, arr); }
      if (!arr.some((x) => x.featureMask === mask)) {
        arr.push({ featureMask: mask, glyphIndex: gDst });
      }
    };
    addFallbackAlt(0x002d, 0x00000100, 0x2212);
    addFallbackAlt(0x00ad, 0x00000100, 0x2212);
    addFallbackAlt(0x002f, 0x01000200, 0x2044);
    addFallbackAlt(0x0069, 0x00000400, 0x0131);
    addFallbackAlt(0x006a, 0x00000400, 0x0237);
  }

  // ============================================================================
  // 3. GDEF: LigCaretList (`font + 0x48` / `glyph + 0x74`)
  // ============================================================================
  const gdefTab = tables.get('GDEF');
  if (gdefTab && gdefTab.length >= 12) {
    const ligCaretListRel = view.getUint16(gdefTab.offset + 8, false);
    if (ligCaretListRel > 0) {
      const lclOff = gdefTab.offset + ligCaretListRel;
      if (lclOff + 4 <= bytes.length) {
        const cov = parseCoverage(view, lclOff + view.getUint16(lclOff, false));
        const ligCount = view.getUint16(lclOff + 2, false);
        for (let i = 0; i < Math.min(ligCount, cov.length); i++) {
          const lgOff = lclOff + view.getUint16(lclOff + 4 + i * 2, false);
          const caretCount = view.getUint16(lgOff, false);
          if (caretCount === 0) continue;
          const carets: number[] = [];
          for (let c = 0; c < caretCount; c++) {
            const cvOff = lgOff + view.getUint16(lgOff + 2 + c * 2, false);
            const cvFmt = view.getUint16(cvOff, false);
            if (cvFmt === 1 || cvFmt === 3) {
              carets.push(view.getInt16(cvOff + 2, false) * invUpm);
            }
          }
          if (carets.length > 0 && cov[i] < glyphCount) {
            ligatureCarets.set(cov[i], carets);
          }
        }
      }
    }
  }

  // ============================================================================
  // 4. COLR v0 + CPAL v0/v1 (`font + 0x2C` / `glyph + 0x58`)
  // ============================================================================
  const colrTab = tables.get('COLR');
  const cpalTab = tables.get('CPAL');
  if (enableLayer && colrTab && cpalTab && colrTab.length >= 14 && cpalTab.length >= 12) {
    // Parse CPAL palette 0 (BGRA -> RGBA!)
    const cOff = cpalTab.offset;
    const numEntries = view.getUint16(cOff + 2, false);
    const numColors = view.getUint16(cOff + 6, false);
    const colorRecsOff = cOff + view.getUint32(cOff + 8, false);
    const palette: Array<{ r: number; g: number; b: number; a: number }> = [];
    for (let i = 0; i < Math.min(numEntries, numColors); i++) {
      const p = colorRecsOff + i * 4;
      if (p + 4 > bytes.length) break;
      const b = bytes[p] / 255;
      const g = bytes[p + 1] / 255;
      const r = bytes[p + 2] / 255;
      const a = bytes[p + 3] / 255;
      palette.push({ r, g, b, a });
    }

    const rOff = colrTab.offset;
    const numBase = view.getUint16(rOff + 2, false);
    const baseRecsOff = rOff + view.getUint32(rOff + 4, false);
    const layerRecsOff = rOff + view.getUint32(rOff + 8, false);
    const numLayers = view.getUint16(rOff + 12, false);

    for (let i = 0; i < numBase; i++) {
      const bo = baseRecsOff + i * 6;
      if (bo + 6 > bytes.length) break;
      const baseGid = view.getUint16(bo, false);
      const firstLayer = view.getUint16(bo + 2, false);
      const layerCount = view.getUint16(bo + 4, false);
      if (baseGid >= glyphCount || firstLayer + layerCount > numLayers || layerCount === 0) continue;

      const layers: SlugColorLayer[] = [];
      for (let l = 0; l < layerCount; l++) {
        const lo = layerRecsOff + (firstLayer + l) * 4;
        const lGid = view.getUint16(lo, false);
        const palIdx = view.getUint16(lo + 2, false);
        const col =
          palIdx < palette.length
            ? palette[palIdx]
            : { r: 0, g: 0, b: 0, a: 1 }; // 0xFFFF foreground sentinel
        layers.push({ glyphIndex: lGid, color: col });
      }
      colorLayers.set(baseGid, layers);
    }
  }

  // ============================================================================
  // 5. MATH table (`MathConstants.axisHeight` for `'AXIS'` property)
  // ============================================================================
  let mathAxisHeight: number | undefined;
  const mathTab = tables.get('MATH');
  if (mathTab && mathTab.length >= 10) {
    const constRel = view.getUint16(mathTab.offset + 4, false);
    if (constRel > 0 && mathTab.offset + constRel + 16 <= bytes.length) {
      // MathConstants: 2× int16 + 2× MathValueRecord(4B) -> axisHeight is 5th field (+12 bytes)
      // Spec: scriptPercentScaleDown(0), scriptScriptPercentScaleDown(2),
      //       delimitedSubFormulaMinHeight(4), displayOperatorMinHeight(6),
      //       mathLeading(8..11), axisHeight(12..15)
      mathAxisHeight = view.getInt16(mathTab.offset + constRel + 12, false) * invUpm;
    }
  }

  return {
    kerning,
    verticalKerning,
    baseAnchors,
    markAnchors,
    alternates,
    decompositions,
    sequences,
    glyphClassPool: new Uint32Array(classPoolWords),
    ligatureCarets,
    colorLayers,
    mathAxisHeight,
  };
}
