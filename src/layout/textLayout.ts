/**
 * Complete OpenSlug Typographic Shaping & Layout Engine.
 *
 * Implements:
 * - Rich text markup (`{#font, #size, #color, #skew, #stretch, #track, #lead, #under, #strike, ...}`)
 * - Font family mapping & automatic fallback font chains (CJK, Math, Color Emoji!)
 * - Full `.slug` OpenType shaping:
 *     - Sequences / Ligatures (`fi`, `fl`, `ffi`) & Emoji ZWJ + Skin-Tone Modifier sequences!
 *     - Stylistic & Typographic Alternates (small caps, stylistic sets, case-sensitive forms,
 *       old-style/lining & tabular/proportional figures, superscripts, subscripts, ordinals, fractions)
 *     - Combining diacritic mark attachment via `.slug` Base & Mark Anchor tables
 *     - Horizontal kerning (binary-searched from `.slug` kerning table)
 *     - Arabic cursive joining & Bidirectional LTR/RTL line reordering
 *     - Multi-layer COLR/CPAL color emoji compositing
 * - Word wrapping, alignment (`left`, `center`, `right`, `justify`), first-line indents, paragraph spacing
 * - Pixel-aligned small text snapping (`capHeight` & baseline alignment for UI sharpness)
 * - Underline & strikethrough decorations (rendered analytically in the same GPU pass!)
 * - Drop shadows & geometric outlines
 * - Per-glyph custom transforms (text along circles/paths/waves)
 */

import {
  TextFeatureFlags,
  type Affine2D,
  type BoundingBox,
  type ColorRGBA,
  type OpenSlugMeshData,
  type SlugFontData,
  type SlugGlyphData,
  type TextLayoutOptions,
} from '../core/types';
import {
  parseRichText,
  type RichTextStyleState,
  type StyledTextRun,
} from './markup';
import {
  arabicPresentationFormFallback,
  computeArabicJoiningForms,
  isRTLCodePoint,
  isTransparentMark,
  mirrorBidiBracket,
  reorderBidiLine,
} from './bidi';
import { SlugMeshBuilder, type VerticalTextGradient } from '../gpu/geometry';

export interface PositionedGlyphInstance {
  font: SlugFontData;
  glyph: SlugGlyphData;
  color: ColorRGBA;
  transform: Affine2D;
  gradient?: VerticalTextGradient;
  isColorLayer?: boolean;
}

export interface DecorationQuad {
  font: SlugFontData;
  x: number;
  y: number;
  width: number;
  height: number;
  color: ColorRGBA;
  skew: number;
  gradient?: VerticalTextGradient;
  emY0?: number;
  emY1?: number;
}

export interface TextLayoutBatch {
  font: SlugFontData;
  mesh: OpenSlugMeshData;
}

export interface TextLayoutResult {
  /** One batched GPU-ready mesh per distinct SlugFontData used in the laid-out text. */
  batches: TextLayoutBatch[];
  /** Total bounding box of all laid-out glyphs. */
  bounds: BoundingBox;
  /** Number of lines laid out. */
  lineCount: number;
  /** Total number of positioned glyphs (before color layers / effects). */
  glyphCount: number;
}

interface CharAtom {
  codePoint: number;
  charIndex: number;
  font: SlugFontData;
  glyphIndex: number;
  style: RichTextStyleState;
  isSpace: boolean;
  isTab?: boolean;
  isSoftHyphen?: boolean;
  isCombiningMark: boolean;
  /** Anchor-computed attachment offset relative to base glyph (in ems). */
  markOffsetX: number;
  markOffsetY: number;
  /** Extra fraction/script vertical & scale adjustments. */
  extraScaleX: number;
  extraScaleY: number;
  extraOffsetX: number;
  extraOffsetY: number;
  advanceEm: number;
}

const EMPTY_SEQ_RULES: ReadonlyArray<never> = [];

// Bitmask of all TextFeatureFlags bits that can trigger non-RTL OpenType alternates
const ALT_FEATURE_BITS =
  TextFeatureFlags.Historical |
  TextFeatureFlags.SmallCaps |
  TextFeatureFlags.CapsToSmallCaps |
  TextFeatureFlags.Titling |
  TextFeatureFlags.Unicase |
  TextFeatureFlags.CaseSensitive |
  TextFeatureFlags.SlashedZero |
  TextFeatureFlags.HyphenMinus |
  TextFeatureFlags.Dotless |
  TextFeatureFlags.LiningFigures |
  TextFeatureFlags.OldStyleFigures |
  TextFeatureFlags.TabularFigures |
  TextFeatureFlags.ProportionalFigures |
  TextFeatureFlags.Subscript |
  TextFeatureFlags.Superscript |
  TextFeatureFlags.Ordinals;

// Reusable scratch SlugMeshBuilder for single-font direct layout calls (HUD/UI labels).
// Guarded by `_directPoolInUse` so reentrant `glyphTransform` callbacks stay 100% safe.
const _directPoolBuilder = new SlugMeshBuilder(512, 768);
let _directPoolInUse = false;

interface OutlineRingInstance {
  font: SlugFontData;
  glyph: SlugGlyphData;
  color: ColorRGBA;
  m00: number;
  m01: number;
  m10: number;
  m11: number;
  tx: number;
  ty: number;
  radius: number;
  samples: number;
  gradient?: VerticalTextGradient;
}

function toCodePoints(str: string): number[] {
  const len = str.length;
  // Fast scan: pure BMP strings (no UTF-16 surrogates) map 1:1 with exact pre-sized array
  for (let i = 0; i < len; i++) {
    const c = str.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdbff) {
      const out: number[] = [];
      for (let j = 0; j < len; j++) {
        const cp = str.codePointAt(j)!;
        out.push(cp);
        if (cp > 0xffff) j++;
      }
      return out;
    }
  }
  const out = new Array<number>(len);
  for (let i = 0; i < len; i++) out[i] = str.charCodeAt(i);
  return out;
}

function isUnicodeCombiningMark(cp: number): boolean {
  return (
    (cp >= 0x0300 && cp <= 0x036f) ||
    (cp >= 0x1ab0 && cp <= 0x1aff) ||
    (cp >= 0x1dc0 && cp <= 0x1dff) ||
    (cp >= 0x20d0 && cp <= 0x20ff) ||
    (cp >= 0xfe20 && cp <= 0xfe2f)
  );
}

/**
 * Resolve which font should render `codePoint`, respecting named `{#font(...)}` overrides
 * and automatic fallback chains (e.g. Emoji & CJK).
 */
function resolveFontForCodePoint(
  cp: number,
  primaryFont: SlugFontData,
  fontKey: string | null,
  namedFonts: Record<string, SlugFontData> | undefined,
  fallbackFonts: SlugFontData[] | undefined
): { font: SlugFontData; glyphIndex: number } {
  // Always keep ZWJ/Variation Selectors/Skin Tones with an emoji fallback if present
  const preferred = fontKey && namedFonts && namedFonts[fontKey] ? namedFonts[fontKey] : primaryFont;
  let gid = preferred.getGlyphIndex(cp);
  if (gid !== 0) return { font: preferred, glyphIndex: gid };

  // Try primary if preferred was a named sub-font (e.g. italic/math missing a symbol)
  if (preferred !== primaryFont) {
    gid = primaryFont.getGlyphIndex(cp);
    if (gid !== 0) return { font: primaryFont, glyphIndex: gid };
  }

  // Try explicit fallback chain
  if (fallbackFonts) {
    for (const fb of fallbackFonts) {
      gid = fb.getGlyphIndex(cp);
      if (gid !== 0) return { font: fb, glyphIndex: gid };
    }
  }

  // Try any remaining named fonts as last resort (skipping primary)
  if (namedFonts) {
    for (const key of Object.keys(namedFonts)) {
      const f = namedFonts[key];
      if (f === preferred || f === primaryFont) continue;
      gid = f.getGlyphIndex(cp);
      if (gid !== 0) return { font: f, glyphIndex: gid };
    }
  }

  return { font: preferred, glyphIndex: 0 };
}

/**
 * Map OpenSlug `TextFeatureFlags` + `styleSet` onto `.slug` v7.6 alternate table `featureMask` entries.
 * Exact bit assignments verified from `Fonts/minion.slug`, `Fonts/arial.slug`, `Fonts/times.slug`,
 * and `Fonts/story.slug` `u[17]` alternate tables:
 * - 0x00000002: historical (hist)
 * - 0x00000004: smallcap (smcp)
 * - 0x00000008: capsmall (c2sc)
 * - 0x00000010: titling (titl)
 * - 0x00000020: unicase (unic)
 * - 0x00000040: caseform (case)
 * - 0x00000080: slashzero (zero)
 * - 0x00010000: lining figures (lnum)
 * - 0x00020000: old-style figures (onum)
 * - 0x00040000: tabular figures (tnum)
 * - 0x00080000: proportional figures (pnum)
 * - 0x00100000: subscript (subs)
 * - 0x00200000: superscript (sups)
 * - 0x00400000: scientific inferior (sinf)
 * - 0x00800000: ordinals (ordn)
 * - 0x01000200 / 0x02000200: fraction numerator (numr) & fraction slash
 * - 0x03000200: fraction denominator (dnom)
 * - (styleSet << 24) | 0x01: stylistic set N (ss01..ss20)
 */
function findAlternate(font: SlugFontData, glyphIndex: number, mask: number): number | null {
  const alts = font.getAlternates(glyphIndex);
  for (let i = 0; i < alts.length; i++) {
    if (alts[i].featureMask === mask) return alts[i].glyphIndex;
  }
  return null;
}

/**
 * Exact `SlugVulkan.exe` iterative OpenType alternate selector (`0x14005B749..0x14005B8D5`):
 * - Builds active 32-bit `.slug` alternate mask from `features`, `styleSet`, `mathSet`, and `isRtlRun`.
 * - Iteratively scans `font.getAlternates(gid)`, matching `(activeAlts & mask) != 0` AND
 *   `(mask < 0x01000000 || (mask >>> 24) === altSet)`, clearing matched bits and restarting on the
 *   substituted glyph so multiple alternates compose cleanly!
 */
function selectAlternateGlyph(
  font: SlugFontData,
  glyphIndex: number,
  features: number,
  styleSet: number,
  mathSet: number,
  fractionRole: 'none' | 'numr' | 'dnom' | 'slash',
  allowOrdinal: boolean,
  isRtlRun: boolean
): number {
  let gid = glyphIndex;
  // Fast reject before calling `getAlternates`: no alternate-triggering feature active
  if (
    fractionRole === 'none' &&
    styleSet === 0 &&
    mathSet === 0 &&
    (features & ALT_FEATURE_BITS) === 0 &&
    !(isRtlRun && (features & TextFeatureFlags.RtlMirror))
  ) {
    return gid;
  }
  if (font.getAlternates(gid).length === 0) return gid;

  // 1. Fraction pass (`0x14005BFD0`): explicit numr/slash/dnom tags take priority on fraction runs
  if (fractionRole === 'numr' || fractionRole === 'slash') {
    const hit = findAlternate(font, gid, 0x02000200) ?? findAlternate(font, gid, 0x01000200);
    if (hit !== null) return hit;
  } else if (fractionRole === 'dnom') {
    const hit = findAlternate(font, gid, 0x03000200);
    if (hit !== null) return hit;
  }

  // 2. Build exact 32-bit `SlugVulkan.exe` alternateFlags bitmask
  let activeAlts = 0;
  let altSet = 0;
  if (styleSet > 0) {
    activeAlts |= 0x00000001;
    altSet = styleSet;
  } else if (mathSet > 0) {
    activeAlts |= 0x00000800;
    altSet = mathSet;
  }
  if (features & TextFeatureFlags.Historical) activeAlts |= 0x00000002;
  if (features & TextFeatureFlags.SmallCaps) activeAlts |= 0x00000004;
  if (features & TextFeatureFlags.CapsToSmallCaps) activeAlts |= 0x00000008;
  if (features & TextFeatureFlags.Titling) activeAlts |= 0x00000010;
  if (features & TextFeatureFlags.Unicase) activeAlts |= 0x00000020;
  if (features & TextFeatureFlags.CaseSensitive) activeAlts |= 0x00000040;
  if (features & TextFeatureFlags.SlashedZero) activeAlts |= 0x00000080;
  if (features & TextFeatureFlags.HyphenMinus) activeAlts |= 0x00000100;
  if (features & TextFeatureFlags.Dotless) activeAlts |= 0x00000400;
  if (isRtlRun && (features & TextFeatureFlags.RtlMirror)) activeAlts |= 0x00004000;
  if (features & TextFeatureFlags.LiningFigures) activeAlts |= 0x00010000;
  if (features & TextFeatureFlags.OldStyleFigures) activeAlts |= 0x00020000;
  if (features & TextFeatureFlags.TabularFigures) activeAlts |= 0x00040000;
  if (features & TextFeatureFlags.ProportionalFigures) activeAlts |= 0x00080000;
  if (features & TextFeatureFlags.Subscript) activeAlts |= 0x00100000 | 0x00400000;
  if (features & TextFeatureFlags.Superscript) activeAlts |= 0x00200000;
  if (allowOrdinal && (features & TextFeatureFlags.Ordinals)) activeAlts |= 0x00800000;

  if (activeAlts === 0) return gid;

  // Iterative scan matching `SlugVulkan.exe` 0x14005B780..0x14005B8DA (guard max 8 hops)
  for (let hop = 0; hop < 8 && activeAlts !== 0; hop++) {
    const alts = font.getAlternates(gid);
    let substituted = false;
    for (let i = 0; i < alts.length; i++) {
      const mask = alts[i].featureMask;
      if ((activeAlts & mask) === 0) continue;
      if (mask >= 0x01000000 && (mask >>> 24) !== altSet) continue;
      gid = alts[i].glyphIndex;
      activeAlts &= ~mask;
      substituted = true;
      break;
    }
    if (!substituted) break;
  }

  return gid;
}

/** Compute exact `.slug` 16-bit sequence feature mask (`comp|slig|rlig|dlig|hlig|afrc`). */
function computeSequenceMask(features: number): number {
  let m = 0;
  if (features & TextFeatureFlags.Composition) m |= 0x0001;
  if (features & TextFeatureFlags.Ligatures) m |= 0x0002;
  if (features & TextFeatureFlags.RequiredLigatures) m |= 0x0004;
  if (features & TextFeatureFlags.DiscretionaryLigatures) m |= 0x0008;
  if (features & TextFeatureFlags.HistoricalLigatures) m |= 0x0010;
  if (features & TextFeatureFlags.Fractions) m |= 0x0100;
  return m;
}

/** Match a sequence pattern word against `glyphIndex` (exact glyph OR `0x80000000` class in `font + 0x20`). */
function matchSequenceWord(font: SlugFontData, word: number, glyphIndex: number): boolean {
  if ((word & 0x80000000) !== 0) {
    return font.matchGlyphClass ? font.matchGlyphClass(word & 0x7fffffff, glyphIndex) : false;
  }
  return word === glyphIndex;
}

/**
 * Execute a single OpenType sequence sub-pass matching `SlugVulkan.exe` `0x140058410` + `0x14005B1F0`:
 * supports match, backtrack (`font + 0x20` class sets), lookahead, feature bitmasks, and
 * `actionCode` (`0` = consume `1 + matchCount`; `1` = contextual single-glyph replace, e.g. dotless `ı` + accent!).
 */
function runSequencePass(atoms: CharAtom[], passMask: number, stripControls: boolean): CharAtom[] {
  const out: CharAtom[] = [];
  let i = 0;

  while (i < atoms.length) {
    const a = atoms[i];
    let activeMask = computeSequenceMask(a.style.features) & passMask;
    // Always preserve emoji ZWJ/skin-tone composition sequences even if user disables Latin ligatures
    if (a.codePoint >= 0x2000 && (passMask & 0x0001)) {
      activeMask |= 0x0001;
    }

    const rules = activeMask !== 0 && a.glyphIndex >= 0 ? a.font.getSequenceRules(a.glyphIndex) : EMPTY_SEQ_RULES;
    let matched = false;

    for (let r = 0; r < rules.length; r++) {
      const rule = rules[r];
      if ((rule.featureFlag & activeMask) === 0) continue;

      const mLen = rule.matchGlyphs.length;
      const bLen = rule.backtrackGlyphs.length;
      const lLen = rule.lookaheadGlyphs.length;

      if (i + mLen + lLen >= atoms.length) continue;
      if (bLen > out.length) continue;

      let ok = true;
      // 1. Match forward glyphs
      for (let k = 0; k < mLen; k++) {
        const nextAtom = atoms[i + 1 + k];
        if (nextAtom.font !== a.font || !matchSequenceWord(a.font, rule.matchGlyphs[k], nextAtom.glyphIndex)) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;

      // 2. Match backtrack glyphs (walking backwards in already-emitted `out`, matching 0x140058528)
      for (let k = 0; k < bLen; k++) {
        const prevAtom = out[out.length - 1 - k];
        if (prevAtom.font !== a.font || !matchSequenceWord(a.font, rule.backtrackGlyphs[k], prevAtom.glyphIndex)) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;

      // 3. Match lookahead glyphs (following `i + mLen`)
      for (let k = 0; k < lLen; k++) {
        const laAtom = atoms[i + 1 + mLen + k];
        if (laAtom.font !== a.font || !matchSequenceWord(a.font, rule.lookaheadGlyphs[k], laAtom.glyphIndex)) {
          ok = false;
          break;
        }
      }
      if (!ok || rule.outputGlyphs.length === 0) continue;

      for (const outGid of rule.outputGlyphs) {
        const g = a.font.glyphs[outGid];
        if (!g) continue;
        out.push({
          ...a,
          glyphIndex: outGid,
          advanceEm: g.advanceWidth,
        });
      }
      // Exact SlugVulkan.exe 0x140058623 actionCode: 1 replaces ONLY triggering glyph `i`; 0 consumes `1 + mLen`
      i += rule.actionCode === 1 ? 1 : 1 + mLen;
      matched = true;
      break;
    }

    if (!matched) {
      if (
        stripControls &&
        (a.codePoint === 0x200d || a.codePoint === 0x200c || a.codePoint === 0xfe0f || a.codePoint === 0x200e || a.codePoint === 0x200f)
      ) {
        i++;
        continue;
      }
      out.push(a);
      i++;
    }
  }
  return out;
}

/**
 * Two-pass OpenType contextual sequence & ligature shaper matching `SlugVulkan.exe` `0x14005B1F0`:
 * - Sub-pass 1 (`0x0001`): `comp`/`ccmp` required glyph compositions & contextual substitutions
 * - Sub-pass 2 (`0xFFFE`): `slig`, `rlig`, `dlig`, `hlig`, `afrc` ligatures & fractions
 */
function applySequenceSubstitutions(atoms: CharAtom[]): CharAtom[] {
  const afterComp = runSequencePass(atoms, 0x0001, false);
  return runSequencePass(afterComp, 0xfffe, true);
}

/**
 * Apply combining diacritic mark attachment using `SlugVulkan.exe`'s 16-deep mark anchor stack
 * (`0x140055F10..0x140056086`): walks the stack backwards so mark-to-mark attachments compose
 * accurately on top of mark-to-base attachments, with clean geometric fallback when anchor tables
 * are absent.
 */
function attachCombiningMarks(atoms: CharAtom[]): void {
  interface AnchorStackEntry {
    font: SlugFontData;
    glyphIndex: number;
    x: number;
    y: number;
  }

  let baseIdx = -1;
  let stack: AnchorStackEntry[] | null = null;
  let fallbackStackY = 0;

  for (let i = 0; i < atoms.length; i++) {
    const a = atoms[i];
    if (!a.isCombiningMark) {
      baseIdx = i;
      if (stack !== null) stack.length = 0;
      fallbackStackY = 0;
      continue;
    }
    if (baseIdx < 0 || !(a.style.features & TextFeatureFlags.CombiningMarks)) continue;
    const base = atoms[baseIdx];
    const markGlyph = a.font.glyphs[a.glyphIndex];
    const baseGlyph = base.font.glyphs[base.glyphIndex];
    if (!markGlyph || !baseGlyph) continue;

    // Lazily populate anchor stack ONLY when a combining mark is actually encountered (0 allocs on normal text!)
    if (stack === null) {
      stack = [{ font: base.font, glyphIndex: base.glyphIndex, x: 0, y: 0 }];
    } else if (stack.length === 0) {
      stack.push({ font: base.font, glyphIndex: base.glyphIndex, x: 0, y: 0 });
    }

    // Walk anchor stack backwards (mark-to-mark first, then mark-to-base)
    let attached = false;
    const markAnchors = a.font.getMarkAnchors(a.glyphIndex);
    if (markAnchors.length > 0) {
      for (let s = stack.length - 1; s >= 0 && !attached; s--) {
        const target = stack[s];
        if (target.font !== a.font) continue;
        const baseAnchors = target.font.getBaseAnchors(target.glyphIndex);
        if (baseAnchors.length === 0) continue;

        for (let mi = 0; mi < markAnchors.length; mi++) {
          const ma = markAnchors[mi];
          for (let bi = 0; bi < baseAnchors.length; bi++) {
            const ba = baseAnchors[bi];
            if (ba.anchorClass === ma.anchorClass) {
              const relX = target.x + ba.x - ma.x;
              const relY = target.y + ba.y - ma.y;
              a.markOffsetX = relX - base.advanceEm;
              a.markOffsetY = relY;
              a.advanceEm = 0;
              if (stack.length < 16) {
                stack.push({ font: a.font, glyphIndex: a.glyphIndex, x: relX, y: relY });
              }
              attached = true;
              break;
            }
          }
          if (attached) break;
        }
      }
    }

    if (!attached) {
      // Geometric center-over-base fallback
      const baseCx = (baseGlyph.bounds.minX + baseGlyph.bounds.maxX) * 0.5;
      const markCx = (markGlyph.bounds.minX + markGlyph.bounds.maxX) * 0.5;
      const relX = baseCx - markCx;
      const relY = fallbackStackY;
      a.markOffsetX = relX - base.advanceEm;
      a.markOffsetY = relY;
      fallbackStackY += Math.max(0.16, (markGlyph.bounds.maxY - markGlyph.bounds.minY) * 1.15);
      a.advanceEm = 0;
      if (stack.length < 16) {
        stack.push({ font: a.font, glyphIndex: a.glyphIndex, x: relX, y: relY });
      }
    }
  }
}

/**
 * Layout rich/plain text with full OpenSlug shaping and compile into WebGPU-ready mesh batches!
 */
export function layoutText(
  primaryFont: SlugFontData,
  text: string,
  options: TextLayoutOptions = {}
): TextLayoutResult {
  const dpiScale = options.dpiScale ?? 1;
  let baseFontSize = options.fontSize ?? 32;

  // Exact `SlugVulkan.exe` cap-height pixel alignment:
  // explicit `capHeightPx` overrides `fontSize` directly via `capHeightPx / capHeight`;
  // otherwise `pixelAlign` snaps `fontSize * capHeight * dpiScale` to an exact integer pixel!
  if (options.capHeightPx !== undefined && options.capHeightPx > 0 && primaryFont.metrics.capHeight > 0) {
    baseFontSize = options.capHeightPx / primaryFont.metrics.capHeight;
  } else if (options.pixelAlign && primaryFont.metrics.capHeight > 0) {
    const capPx = Math.max(1, Math.round(baseFontSize * primaryFont.metrics.capHeight * dpiScale));
    baseFontSize = capPx / (primaryFont.metrics.capHeight * dpiScale);
  }

  const baseColor = options.color ?? { r: 1, g: 1, b: 1, a: 1 };
  const baseShadowColor = options.effects?.shadowColor ?? { r: 0, g: 0, b: 0, a: 0.45 };
  const baseOutlineColor = options.effects?.outlineColor ?? { r: 0, g: 0, b: 0, a: 1 };

  const baseState: RichTextStyleState = {
    fontKey: null,
    fontSize: baseFontSize,
    color: baseColor,
    color2: options.color2 ?? baseColor,
    gradY0: options.gradY0 ?? 0,
    gradY1: options.gradY1 ?? (primaryFont.metrics.capHeight > 0 ? primaryFont.metrics.capHeight : 1),
    useGradient: options.useGradient ?? false,
    stretch: options.stretch ?? 1.0,
    skew: options.skew ?? 0.0,
    tracking: options.tracking ?? 0.0,
    lineHeight: options.lineHeight ?? 1.25,
    offsetX: 0,
    offsetY: 0,
    scriptLevel: 0,
    underline: false,
    strikethrough: false,
    features: options.features ?? TextFeatureFlags.Default,
    styleSet: options.styleSet ?? 0,
    mathSet: options.mathSet ?? 0,
    align: options.align ?? 'left',
    indent: options.indent ?? 0,
    leftMargin: options.leftMargin ?? 0,
    rightMargin: options.rightMargin ?? 0,
    paragraphSpacing: options.paragraphSpacing ?? 1.0,
    laymul: options.laymul ?? false,
    gridMode: options.gridMode ?? false,
    vertical: options.vertical ?? false,
    shadowOffsetX: options.effects?.shadowOffsetX ?? 0,
    shadowOffsetY: options.effects?.shadowOffsetY ?? 0,
    shadowColor: baseShadowColor,
    shadowColor2: baseShadowColor,
    shadowGradY0: 0,
    shadowGradY1: primaryFont.metrics.capHeight > 0 ? primaryFont.metrics.capHeight : 1,
    shadowUseGradient: false,
    outlineWidth: options.effects?.outlineWidth ?? 0,
    outlineOffsetX: options.effects?.outlineOffsetX ?? 0,
    outlineOffsetY: options.effects?.outlineOffsetY ?? 0,
    outlineColor: baseOutlineColor,
    outlineColor2: baseOutlineColor,
    outlineGradY0: 0,
    outlineGradY1: primaryFont.metrics.capHeight > 0 ? primaryFont.metrics.capHeight : 1,
    outlineUseGradient: false,
  };

  const enableRich = options.richText ?? true;
  const runs: StyledTextRun[] =
    !enableRich || !text.includes('{#')
      ? [{ text, style: baseState }]
      : parseRichText(text, baseState, true);

  // Check up front if ANY run uses shadows or outlines so plain text can emit fills directly
  // without allocating per-glyph `PositionedGlyphInstance` or `Affine2D` wrappers!
  let anyDeferredEffect = false;
  for (let ri = 0; ri < runs.length; ri++) {
    const st = runs[ri].style;
    if (st.shadowOffsetX !== 0 || st.shadowOffsetY !== 0 || st.outlineWidth > 0) {
      anyDeferredEffect = true;
      break;
    }
  }

  // Split runs into paragraphs separated by '\n' (fast-path runs without newlines)
  const paragraphs: StyledTextRun[][] = [[]];
  for (let ri = 0; ri < runs.length; ri++) {
    const run = runs[ri];
    if (!run.text.includes('\n')) {
      if (run.text.length > 0) {
        paragraphs[paragraphs.length - 1].push(run);
      }
    } else {
      const lines = run.text.split('\n');
      for (let li = 0; li < lines.length; li++) {
        if (li > 0) paragraphs.push([]);
        if (lines[li].length > 0) {
          paragraphs[paragraphs.length - 1].push({ text: lines[li], style: run.style });
        }
      }
    }
  }

  // Per-font builders for batched GPU output
  const builders = new Map<SlugFontData, SlugMeshBuilder>();
  let primaryBuilder: SlugMeshBuilder | null = null;
  let borrowedPool = false;
  const getBuilderDirect = (font: SlugFontData): SlugMeshBuilder => {
    if (font === primaryFont && primaryBuilder) return primaryBuilder;
    let b = builders.get(font);
    if (!b) {
      if (!anyDeferredEffect && !options.glyphTransform && font === primaryFont && !_directPoolInUse && text.length <= 256) {
        _directPoolInUse = true;
        borrowedPool = true;
        _directPoolBuilder.reset();
        b = _directPoolBuilder;
      } else {
        const initV = font === primaryFont ? Math.max(64, Math.min(text.length * 4, 65535)) : 64;
        b = new SlugMeshBuilder(initV, (initV * 3) >>> 1);
      }
      builders.set(font, b);
      if (font === primaryFont) primaryBuilder = b;
    }
    return b;
  };

  const ySign = options.yDown ? -1 : 1;
  let cursorY = options.originY ?? 0;
  const originX = options.originX ?? 0;
  const maxWidth = options.maxWidth ?? 0;
  const baseDir = options.direction ?? 'ltr';
  const tabInterval = options.tabInterval ?? 64;
  const minTabWidth = options.minTabWidth ?? 0;
  const clipBox = options.clipBox;
  const enableSoftHyphen = options.enableSoftHyphen ?? true;
  const namedFonts = options.fonts;
  const fallbackFonts = options.fallbackFonts;

  let globalCharIndex = 0;
  let totalLines = 0;
  let totalGlyphs = 0;
  const totalBounds: BoundingBox = {
    minX: Infinity,
    minY: Infinity,
    maxX: -Infinity,
    maxY: -Infinity,
  };

  // Deferred foreground/shadow/outline/decoration emit lists per font so effects ALWAYS draw behind fills!
  const shadowGlyphs: PositionedGlyphInstance[] = [];
  const outlineGlyphs: PositionedGlyphInstance[] = [];
  const outlineRings: OutlineRingInstance[] = [];
  const fillGlyphs: PositionedGlyphInstance[] = [];
  const shadowDecorations: DecorationQuad[] = [];
  const outlineDecorations: DecorationQuad[] = [];
  const decorations: DecorationQuad[] = [];

  for (let pIdx = 0; pIdx < paragraphs.length; pIdx++) {
    const paraRuns = paragraphs[pIdx];
    const paraStyle = paraRuns[0]?.style ?? baseState;

    // 1. Convert paragraph runs into shaped CharAtoms (exact 5-stage SlugVulkan.exe pipeline!)
    const rawAtoms: CharAtom[] = [];
    let lastBaseFont: SlugFontData | null = null;
    let paraHasRtl = baseDir === 'rtl';

    for (let ri = 0; ri < paraRuns.length; ri++) {
      const run = paraRuns[ri];
      const st = run.style;
      const cps = toCodePoints(run.text);
      const cpLen = cps.length;

      // Single pass over `cps` detects Arabic joining chars & RTL presence (avoids Uint32Array alloc on Latin/CJK!)
      let hasArabic = false;
      let runHasRtl = baseDir === 'rtl';
      for (let k = 0; k < cpLen; k++) {
        const c = cps[k];
        if (!hasArabic && (c === 0x0640 || (c >= 0x0620 && c <= 0x064a && c !== 0x0621) || (c >= 0x0671 && c <= 0x06d3))) {
          hasArabic = true;
        }
        if (!runHasRtl && isRTLCodePoint(c)) {
          runHasRtl = true;
        }
        if (hasArabic && runHasRtl) break;
      }
      if (runHasRtl) paraHasRtl = true;

      const arabicJoinForms =
        hasArabic && (st.features & TextFeatureFlags.CursiveJoining)
          ? computeArabicJoiningForms(cps)
          : null;

      // Detect simple ASCII/Unicode fraction runs ONLY when `Fractions` feature is active
      let fracRoles: Array<'none' | 'numr' | 'dnom' | 'slash'> | null = null;
      if (st.features & TextFeatureFlags.Fractions) {
        for (let k = 0; k < cpLen; k++) {
          if (cps[k] === 0x2f /* '/' */ || cps[k] === 0x2044 /* '⁄' */) {
            if (!fracRoles) fracRoles = new Array<'none' | 'numr' | 'dnom' | 'slash'>(cpLen).fill('none');
            let l = k - 1;
            while (l >= 0 && cps[l] >= 0x30 && cps[l] <= 0x39) fracRoles[l--] = 'numr';
            let r = k + 1;
            while (r < cpLen && cps[r] >= 0x30 && cps[r] <= 0x39) fracRoles[r++] = 'dnom';
            if (l < k - 1 && r > k + 1) {
              fracRoles[k] = 'slash';
            }
          }
        }
      }

      const preferredFont =
        st.fontKey && namedFonts && namedFonts[st.fontKey] ? namedFonts[st.fontKey] : primaryFont;
      const feat = st.features;
      const checkBidiMirror = runHasRtl && (feat & TextFeatureFlags.Bidi) !== 0;
      const checkOrd = (feat & TextFeatureFlags.Ordinals) !== 0;
      const checkVert = st.vertical || (feat & TextFeatureFlags.VerticalForms) !== 0;
      const checkDecomp = (feat & TextFeatureFlags.Decomposition) !== 0;

      for (let k = 0; k < cpLen; k++) {
        let cp = cps[k];
        // Strip ZWNJ after computing Arabic joining forms so it never draws a tofu glyph
        if (cp === 0x200c) continue;

        const isMark = cp >= 0x0300 && (isUnicodeCombiningMark(cp) || isTransparentMark(cp));
        const isSoftHyphen = cp === 0x00ad;

        // BiDi paired bracket mirroring in RTL runs (`SlugVulkan.exe` 0x14004CB60)
        if (checkBidiMirror) {
          const mirrored = mirrorBidiBracket(cp);
          if (mirrored !== cp && (baseDir === 'rtl' || (k > 0 && isRTLCodePoint(cps[k - 1])) || (k + 1 < cpLen && isRTLCodePoint(cps[k + 1])))) {
            cp = mirrored;
          }
        }

        // Combining marks first try the preceding base's font so mark anchors stay in the same font (`0x14005b7de`)
        let font: SlugFontData;
        let rawGid: number;
        if (isMark && lastBaseFont) {
          const markInBase = lastBaseFont.getGlyphIndex(cp);
          if (markInBase !== 0) {
            font = lastBaseFont;
            rawGid = markInBase;
          } else {
            const prefGid = preferredFont.getGlyphIndex(cp);
            if (prefGid !== 0) {
              font = preferredFont;
              rawGid = prefGid;
            } else {
              const resolved = resolveFontForCodePoint(cp, primaryFont, st.fontKey, namedFonts, fallbackFonts);
              font = resolved.font;
              rawGid = resolved.glyphIndex;
            }
          }
        } else {
          // Inline fast path for primary/preferred font hit (zero `{ font, glyphIndex }` alloc on 99% of chars!)
          const prefGid = preferredFont.getGlyphIndex(cp);
          if (prefGid !== 0) {
            font = preferredFont;
            rawGid = prefGid;
          } else {
            const resolved = resolveFontForCodePoint(cp, primaryFont, st.fontKey, namedFonts, fallbackFonts);
            font = resolved.font;
            rawGid = resolved.glyphIndex;
          }
          if (!isMark) lastBaseFont = font;
        }

        let gid = rawGid;
        let extraScaleX = 1;
        let extraScaleY = 1;
        let extraOffsetX = 0;
        let extraOffsetY = 0;

        // Detect contextual ordinal letter suffix immediately following digits (e.g. 1st, 2nd, 3rd, 4th)
        let isOrdinalLetter = false;
        if (
          checkOrd &&
          k > 0 &&
          ((cp >= 0x61 && cp <= 0x7a) || (cp >= 0x41 && cp <= 0x5a))
        ) {
          for (let p = k - 1; p >= 0; p--) {
            if (cps[p] >= 0x30 && cps[p] <= 0x39) { isOrdinalLetter = true; break; }
            if (!((cps[p] >= 0x61 && cps[p] <= 0x7a) || (cps[p] >= 0x41 && cps[p] <= 0x5a))) break;
          }
        }

        const fRole = fracRoles ? fracRoles[k] : 'none';

        // Pass 2a: Iterative OpenType alternates (`0x14005B749`)
        if (gid !== 0) {
          const altGid = selectAlternateGlyph(
            font,
            gid,
            feat,
            st.styleSet,
            st.mathSet,
            fRole,
            isOrdinalLetter,
            runHasRtl
          );
          if (altGid !== gid) {
            gid = altGid;
          } else if (
            fRole !== 'none' ||
            (feat & (TextFeatureFlags.Superscript | TextFeatureFlags.Subscript | TextFeatureFlags.SmallCaps)) !== 0 ||
            isOrdinalLetter
          ) {
            // Synthesize clean typographic fallback when a font lacks dedicated alternates
            if (fRole === 'slash') {
              const fracSlash = font.getGlyphIndex(0x2044);
              if (fracSlash !== 0) gid = fracSlash;
            } else if (fRole === 'numr') {
              extraScaleX = extraScaleY = 0.62;
              extraOffsetY = 0.34;
            } else if (fRole === 'dnom') {
              extraScaleX = extraScaleY = 0.62;
              extraOffsetY = -0.04;
            } else if (feat & TextFeatureFlags.Superscript) {
              extraScaleX = font.metrics.superScaleX;
              extraScaleY = font.metrics.superScaleY;
              extraOffsetY = font.metrics.superOffsetY;
            } else if (feat & TextFeatureFlags.Subscript) {
              extraScaleX = font.metrics.subScaleX;
              extraScaleY = font.metrics.subScaleY;
              extraOffsetY = font.metrics.subOffsetY;
            } else if ((feat & TextFeatureFlags.SmallCaps) && cp >= 0x61 && cp <= 0x7a) {
              const upperGid = font.getGlyphIndex(cp - 32);
              if (upperGid !== 0) {
                gid = upperGid;
                extraScaleX = 0.78;
                extraScaleY = 0.75;
              }
            } else if (isOrdinalLetter) {
              extraScaleX = extraScaleY = 0.62;
              extraOffsetY = 0.35;
            }
          }
        }

        // Pass 2c: Vertical forms (`0x14005BA86`, `vert` tag `0x08000000`)
        if (gid !== 0 && checkVert) {
          const vertAlt = findAlternate(font, gid, 0x08000000);
          if (vertAlt !== null) gid = vertAlt;
        }

        // Pass 3: Native `.slug` Arabic contextual joining (`0x14005BE54`: init/medi/fina/isol alternates),
        // with Unicode Presentation Forms-B fallback for runtime TTFs lacking GSUB alternates!
        const joinTag = arabicJoinForms ? arabicJoinForms[k] : 0;
        if (joinTag !== 0 && gid !== 0) {
          const nativeAlt = findAlternate(font, gid, joinTag);
          if (nativeAlt !== null) {
            gid = nativeAlt;
          } else if (joinTag !== 0x04000000) {
            const pfbCp = arabicPresentationFormFallback(cp, joinTag);
            if (pfbCp !== null) {
              const pfbGid = font.getGlyphIndex(pfbCp);
              if (pfbGid !== 0) gid = pfbGid;
            }
          }
        }

        // Apply multi-level script transforms (`{#script(-1)}`, `{#script(2)}`, etc.)
        if (st.scriptLevel !== 0) {
          const depth = Math.abs(st.scriptLevel);
          const isSup = st.scriptLevel > 0;
          let sc = 1;
          let offY = 0;
          for (let d = 0; d < depth; d++) {
            const stepScale = isSup ? font.metrics.superScaleY || 0.68 : font.metrics.subScaleY || 0.68;
            const stepOff = isSup ? font.metrics.superOffsetY || 0.42 : font.metrics.subOffsetY || -0.18;
            offY += stepOff * sc;
            sc *= stepScale;
          }
          extraScaleX *= sc;
          extraScaleY *= sc;
          extraOffsetY += offY;
        }

        // Pass 2b: Canonical glyph decomposition (`0x14005B902`, `font + 0x28` / `glyph + 0x54`)
        const decomp =
          gid !== 0 && checkDecomp && font.getDecomposition
            ? font.getDecomposition(gid)
            : null;
        const hasDecomp = decomp !== null && decomp.length > 0;
        const expLen = hasDecomp ? decomp.length : 1;

        const isTab = cp === 0x09;
        const isSpace = cp === 0x20 || isTab;
        const charIdx = globalCharIndex++;

        for (let di = 0; di < expLen; di++) {
          const curGid = hasDecomp ? decomp![di] : gid;
          const g = font.glyphs[curGid];
          const effectiveGid = (isSpace || isSoftHyphen) && curGid === 0 ? -1 : isSoftHyphen ? -1 : curGid;
          const decompIsMark =
            di === 0 ? isMark : (isMark || (effectiveGid > 0 && font.getMarkAnchors(effectiveGid).length > 0));
          const effectiveAdv =
            isSoftHyphen
              ? 0
              : effectiveGid < 0
                ? isTab ? 1.2 : 0.32
                : g
                  ? g.advanceWidth
                  : 0;
          rawAtoms.push({
            codePoint: cp,
            charIndex: charIdx,
            font,
            glyphIndex: effectiveGid,
            style: st,
            isSpace,
            isTab,
            isSoftHyphen,
            isCombiningMark: decompIsMark,
            markOffsetX: 0,
            markOffsetY: 0,
            extraScaleX,
            extraScaleY,
            extraOffsetX,
            extraOffsetY,
            advanceEm: effectiveAdv,
          });
        }
      }
    }

    // 2. Two-pass OpenType sequence substitutions (`comp`/`ccmp` -> `slig`/`rlig`/`dlig`/`hlig`/`afrc`) & 16-deep mark anchoring
    const shaped = applySequenceSubstitutions(rawAtoms);
    attachCombiningMarks(shaped);

    // 3. Word wrapping into lines (respecting leftMargin, rightMargin, firstLineIndent, and soft hyphens U+00AD!)
    const effMaxWidth = maxWidth > 0 ? Math.max(1, maxWidth - paraStyle.leftMargin - paraStyle.rightMargin) : 0;
    const wrappedLines: CharAtom[][] = [];
    if (effMaxWidth > 0 && shaped.length > 0) {
      let line: CharAtom[] = [];
      let lineW = paraStyle.indent * paraStyle.fontSize;
      let lastBreakIdx = -1;
      let lastBreakIsSoftHyphen = false;

      for (let i = 0; i < shaped.length; i++) {
        const a = shaped[i];
        const prev = line.length > 0 ? line[line.length - 1] : null;
        let kernEm = 0;
        if (prev && prev.font === a.font && (a.style.features & TextFeatureFlags.Kerning)) {
          kernEm = a.font.getKerning(prev.glyphIndex, a.glyphIndex);
        }
        const adv = (a.advanceEm * a.extraScaleX + kernEm + (prev && !a.isCombiningMark ? a.style.tracking : 0))
          * a.style.fontSize * a.style.stretch;

        if (a.isSpace) {
          lastBreakIdx = line.length;
          lastBreakIsSoftHyphen = false;
        } else if (a.isSoftHyphen && enableSoftHyphen) {
          lastBreakIdx = line.length;
          lastBreakIsSoftHyphen = true;
        }

        if (lineW + adv > effMaxWidth && line.length > 0 && !a.isSpace && !a.isCombiningMark && !a.isSoftHyphen) {
          if (lastBreakIdx > 0) {
            const brokenLine = line.slice(0, lastBreakIdx);
            if (lastBreakIsSoftHyphen) {
              // Materialize visible hyphen at wrapped soft-hyphen break (`SlugVulkan.exe` bit 19!)
              const sh = line[lastBreakIdx];
              const hyphGid = sh.font.getGlyphIndex(0x002d);
              if (hyphGid !== 0) {
                brokenLine.push({
                  ...sh,
                  codePoint: 0x002d,
                  glyphIndex: hyphGid,
                  isSoftHyphen: false,
                  advanceEm: sh.font.glyphs[hyphGid]?.advanceWidth ?? 0.33,
                });
              }
            }
            wrappedLines.push(brokenLine);
            const rest = line.slice(lastBreakIdx + 1);
            line = rest;
            line.push(a);
            // Recompute wrapped line width
            lineW = 0;
            for (let r = 0; r < line.length; r++) {
              const ra = line[r];
              lineW += ra.advanceEm * ra.extraScaleX * ra.style.fontSize * ra.style.stretch;
            }
            lastBreakIdx = -1;
            lastBreakIsSoftHyphen = false;
            continue;
          } else {
            // Hard break long word
            wrappedLines.push(line);
            line = [a];
            lineW = adv;
            lastBreakIdx = -1;
            lastBreakIsSoftHyphen = false;
            continue;
          }
        }

        line.push(a);
        lineW += adv;
      }
      if (line.length > 0) wrappedLines.push(line);
    } else {
      wrappedLines.push(shaped);
    }

    // 4. Position each wrapped line (BiDi reordering, alignment, justification, decorations, effects)
    for (let lIdx = 0; lIdx < wrappedLines.length; lIdx++) {
      let lineAtoms = wrappedLines[lIdx];
      // Trim trailing whitespace on wrapped lines in O(k) instead of O(k^2) `.slice(0, -1)`
      let lineEnd = lineAtoms.length;
      while (lineEnd > 0 && lineAtoms[lineEnd - 1].isSpace) lineEnd--;
      if (lineEnd < lineAtoms.length) lineAtoms.length = lineEnd;

      let lineFontSize = paraStyle.fontSize;
      let lineLeading = paraStyle.lineHeight;
      for (let i = 0; i < lineAtoms.length; i++) {
        const st = lineAtoms[i].style;
        if (st.fontSize > lineFontSize) lineFontSize = st.fontSize;
        if (st.lineHeight > lineLeading) lineLeading = st.lineHeight;
      }

      if (totalLines > 0) {
        const step = lineFontSize * lineLeading * (lIdx === 0 ? paraStyle.paragraphSpacing : 1.0);
        cursorY -= ySign * step;
      }
      if (options.pixelAlign) {
        cursorY = Math.round(cursorY * dpiScale) / dpiScale;
      }

      // Apply BiDi visual reordering ONLY when paragraph contains RTL chars or base direction is RTL!
      if (paraHasRtl && (paraStyle.features & TextFeatureFlags.Bidi) && lineAtoms.length > 1) {
        const bidiInput = new Array<{ item: CharAtom; codePoint: number }>(lineAtoms.length);
        for (let i = 0; i < lineAtoms.length; i++) {
          bidiInput[i] = { item: lineAtoms[i], codePoint: lineAtoms[i].codePoint };
        }
        const reordered = reorderBidiLine(bidiInput, baseDir);
        const outAtoms = new Array<CharAtom>(reordered.length);
        for (let i = 0; i < reordered.length; i++) outAtoms[i] = reordered[i].item;
        lineAtoms = outAtoms;
      }

      // Measure visual line width & space count for alignment / justification
      let lineWidth = lIdx === 0 ? paraStyle.indent * paraStyle.fontSize : 0;
      let spaceCount = 0;
      const align = lineAtoms[0]?.style.align ?? paraStyle.align;
      const needLineWidth =
        !paraStyle.vertical &&
        (align !== 'left' || options.glyphTransform !== undefined);
      if (needLineWidth) {
        for (let i = 0; i < lineAtoms.length; i++) {
          const a = lineAtoms[i];
          const prev = i > 0 ? lineAtoms[i - 1] : null;
          let kern = 0;
          if (!a.style.gridMode && prev && prev.font === a.font && (a.style.features & TextFeatureFlags.Kerning)) {
            kern = a.font.getKerning(prev.glyphIndex, a.glyphIndex);
          }
          const track = !a.style.gridMode && i > 0 && !a.isCombiningMark ? a.style.tracking : 0;
          const scaleX = a.style.fontSize * a.style.stretch;
          const dx = (kern + track) * scaleX;
          const adv = a.style.gridMode
            ? (a.style.tracking !== 0 ? a.style.tracking : 1.0) * scaleX
            : a.advanceEm * a.extraScaleX * scaleX;
          lineWidth += dx + adv;
          if (a.isSpace) spaceCount++;
        }
      }
      const lineOriginX = originX + paraStyle.leftMargin;
      let penX = lineOriginX + (lIdx === 0 ? paraStyle.indent * paraStyle.fontSize : 0);
      let penY = cursorY;
      let extraSpaceWidth = 0;

      if (!paraStyle.vertical) {
        if (effMaxWidth > 0) {
          if (align === 'center') penX += (effMaxWidth - lineWidth) * 0.5;
          else if (align === 'right') penX += effMaxWidth - lineWidth;
          else if (align === 'justify' && lIdx < wrappedLines.length - 1 && spaceCount > 0 && lineWidth < effMaxWidth) {
            extraSpaceWidth = (effMaxWidth - lineWidth) / spaceCount;
          }
        } else {
          if (align === 'center') penX -= lineWidth * 0.5;
          else if (align === 'right') penX -= lineWidth;
        }
      }

      // Emit positioned glyphs and track underline / strikethrough spans
      let underStartX: number | null = null;
      let underStyle: RichTextStyleState | null = null;
      let strikeStartX: number | null = null;
      let strikeStyle: RichTextStyleState | null = null;

      const flushDecoration = (
        kind: 'under' | 'strike',
        startX: number,
        endX: number,
        st: RichTextStyleState
      ) => {
        if (endX <= startX + 1e-4) return;
        const m = primaryFont.metrics;
        const emThick = kind === 'under' ? m.underlineSize : m.strikethroughSize;
        const emPos = kind === 'under' ? m.underlinePosition : m.strikethroughPosition;
        const thickness = emThick * st.fontSize;
        const posY = cursorY + ySign * emPos * st.fontSize;
        const barY = posY - ySign * thickness * 0.5;
        const emY0 = emPos - emThick * 0.5;
        const emY1 = emPos + emThick * 0.5;
        const barW = endX - startX;

        const hasOutline = st.outlineWidth > 0;
        const fontOutlineSize = primaryFont.metrics.outlineSize;
        const outlinePad = hasOutline
          ? (fontOutlineSize && fontOutlineSize > 0 ? fontOutlineSize : st.outlineWidth) * st.fontSize
          : 0;

        if (st.shadowOffsetX !== 0 || st.shadowOffsetY !== 0) {
          const sxOff = st.shadowOffsetX * st.fontSize;
          const syOff = ySign * st.shadowOffsetY * st.fontSize;
          shadowDecorations.push({
            font: primaryFont,
            x: startX + sxOff - outlinePad,
            y: barY + syOff - ySign * outlinePad,
            width: barW + outlinePad * 2,
            height: thickness + outlinePad * 2,
            color: st.shadowColor,
            skew: st.skew,
            gradient: st.shadowUseGradient
              ? { color2: st.shadowColor2, y0: st.shadowGradY0, y1: st.shadowGradY1 }
              : undefined,
            emY0,
            emY1,
          });
        }

        if (hasOutline) {
          outlineDecorations.push({
            font: primaryFont,
            x: startX + st.outlineOffsetX * st.fontSize - outlinePad,
            y: barY + ySign * st.outlineOffsetY * st.fontSize - ySign * outlinePad,
            width: barW + outlinePad * 2,
            height: thickness + outlinePad * 2,
            color: st.outlineColor,
            skew: st.skew,
            gradient: st.outlineUseGradient
              ? { color2: st.outlineColor2, y0: st.outlineGradY0, y1: st.outlineGradY1 }
              : undefined,
            emY0,
            emY1,
          });
        }

        decorations.push({
          font: primaryFont,
          x: startX,
          y: barY,
          width: barW,
          height: thickness,
          color: st.color,
          skew: st.skew,
          gradient: st.useGradient
            ? { color2: st.color2, y0: st.gradY0, y1: st.gradY1 }
            : undefined,
          emY0,
          emY1,
        });
      };

      for (let i = 0; i < lineAtoms.length; i++) {
        const a = lineAtoms[i];
        const prev = i > 0 ? lineAtoms[i - 1] : null;
        let kern = 0;
        if (!a.style.gridMode && prev && prev.font === a.font && (a.style.features & TextFeatureFlags.Kerning)) {
          kern = a.style.vertical
            ? (a.font.getVerticalKerning ? a.font.getVerticalKerning(prev.glyphIndex, a.glyphIndex) : 0)
            : a.font.getKerning(prev.glyphIndex, a.glyphIndex);
        }
        const track = !a.style.gridMode && i > 0 && !a.isCombiningMark ? a.style.tracking : 0;
        if (a.style.vertical) {
          penY -= ySign * (kern + track) * a.style.fontSize;
        } else {
          penX += (kern + track) * a.style.fontSize * a.style.stretch;
        }

        // Track underline & strikethrough spans
        if (a.style.underline) {
          if (underStartX === null) { underStartX = penX; underStyle = a.style; }
        } else if (underStartX !== null && underStyle) {
          flushDecoration('under', underStartX, penX, underStyle);
          underStartX = null;
          underStyle = null;
        }
        if (a.style.strikethrough) {
          if (strikeStartX === null) { strikeStartX = penX; strikeStyle = a.style; }
        } else if (strikeStartX !== null && strikeStyle) {
          flushDecoration('strike', strikeStartX, penX, strikeStyle);
          strikeStartX = null;
          strikeStyle = null;
        }

        // Exact SlugVulkan.exe tab-stop snapping (`0x140052C69..0x140052D33`)
        if (a.isTab && tabInterval > 0) {
          const xRel = Math.abs(penX + a.style.fontSize * a.style.stretch * minTabWidth - lineOriginX);
          penX = lineOriginX + (Math.floor(xRel / tabInterval) + 1) * tabInterval;
          continue;
        }
        if (a.isSoftHyphen) continue;

        const glyph = a.glyphIndex >= 0 ? a.font.glyphs[a.glyphIndex] : undefined;
        const gridStep = (a.style.tracking !== 0 ? a.style.tracking : 1.0) * a.style.fontSize * a.style.stretch;
        const adv = a.style.gridMode
          ? gridStep
          : a.advanceEm * a.extraScaleX * a.style.fontSize * a.style.stretch;
        const vAdvEm = glyph && glyph.verticalAdvance > 0 ? glyph.verticalAdvance : 1.0;
        const vAdv = vAdvEm * a.extraScaleY * a.style.fontSize;

        let gx =
          penX +
          (a.style.offsetX + a.extraOffsetX + a.markOffsetX) * a.style.fontSize * a.style.stretch +
          a.markOffsetY * a.style.fontSize * a.style.skew;
        if ((a.style.gridMode || a.style.vertical) && glyph) {
          const sxGrid = a.style.fontSize * a.style.stretch * a.extraScaleX;
          gx -= 0.5 * (glyph.bounds.minX + glyph.bounds.maxX) * sxGrid;
        }
        const vOrigY = a.style.vertical && glyph ? (glyph.verticalOriginY || 0) : 0;
        const gy =
          (a.style.vertical ? penY : cursorY) +
          ySign * (a.style.offsetY + a.extraOffsetY + a.markOffsetY - vOrigY) * a.style.fontSize;

        if (glyph && !a.isSpace) {
          let sx = a.style.fontSize * a.style.stretch * a.extraScaleX;
          let sy = a.style.fontSize * a.extraScaleY;
          let skewX = a.style.skew;
          let rot = 0;
          let posX = gx;
          let posY = gy;
          let color = a.style.color;

          // Optional custom per-glyph transform callback (e.g. text along a circle!)
          if (options.glyphTransform) {
            const custom = options.glyphTransform({
              glyphIndex: a.glyphIndex,
              charIndex: a.charIndex,
              codePoint: a.codePoint,
              x: posX,
              y: posY,
              advance: adv,
              fontSize: a.style.fontSize,
              lineIndex: totalLines,
              totalWidth: lineWidth,
            });
            if (custom) {
              if (custom.x !== undefined) posX = custom.x;
              if (custom.y !== undefined) posY = custom.y;
              if (custom.rotation !== undefined) rot = custom.rotation;
              if (custom.scaleX !== undefined) sx *= custom.scaleX;
              if (custom.scaleY !== undefined) sy *= custom.scaleY;
              if (custom.skewX !== undefined) skewX = custom.skewX;
              if (custom.color !== undefined) color = custom.color;
            }
          }

          // Compose 2D affine matrix: Translate(posX, posY) * Rotate(rot) * SkewX(skewX) * Scale(sx, ySign * sy)
          const sySigned = ySign * sy;
          let m00: number, m10: number, m01: number, m11: number;
          if (rot === 0) {
            m00 = sx;
            m10 = 0;
            m01 = skewX * sySigned;
            m11 = sySigned;
          } else {
            const cosR = Math.cos(rot);
            const sinR = Math.sin(rot);
            m00 = cosR * sx;
            m10 = sinR * sx;
            m01 = (cosR * skewX - sinR) * sySigned;
            m11 = (sinR * skewX + cosR) * sySigned;
          }

          // Check for COLR/CPAL multicolor emoji layers (gated by `lay(bool)` / `TextFeatureFlags.ColorLayers`)
          const layers =
            (a.style.features & TextFeatureFlags.ColorLayers) !== 0
              ? a.font.getColorLayers(a.glyphIndex)
              : null;
          if (layers && layers.length > 0) {
            const baseTransform: Affine2D | null = anyDeferredEffect
              ? { m00, m01, m10, m11, tx: posX, ty: posY }
              : null;
            const directB = anyDeferredEffect ? null : getBuilderDirect(a.font);
            for (let li = 0; li < layers.length; li++) {
              const layer = layers[li];
              const lg = a.font.glyphs[layer.glyphIndex];
              if (!lg || lg.bandCountX === 0 || lg.bandCountY === 0) continue;
              const layerColor: ColorRGBA = a.style.laymul
                ? {
                    r: layer.color.r * color.r,
                    g: layer.color.g * color.g,
                    b: layer.color.b * color.b,
                    a: layer.color.a * color.a,
                  }
                : {
                    r: layer.color.r,
                    g: layer.color.g,
                    b: layer.color.b,
                    a: layer.color.a * color.a,
                  };
              if (directB) {
                directB.addShapeParams(lg, m00, m01, m10, m11, posX, posY, layerColor, undefined, clipBox);
              } else {
                fillGlyphs.push({
                  font: a.font,
                  glyph: lg,
                  color: layerColor,
                  transform: baseTransform!,
                  isColorLayer: true,
                });
              }
            }
            totalGlyphs++;
          } else if (glyph.bandCountX > 0 && glyph.bandCountY > 0) {
            const fillGrad: VerticalTextGradient | undefined = a.style.useGradient
              ? { color2: a.style.color2, y0: a.style.gradY0, y1: a.style.gradY1 }
              : undefined;

            if (!anyDeferredEffect) {
              // Fast path: emit directly into per-font SlugMeshBuilder with zero intermediate wrapper allocations!
              getBuilderDirect(a.font).addShapeParams(
                glyph, m00, m01, m10, m11, posX, posY, color, fillGrad, clipBox
              );
              totalGlyphs++;
            } else {
              const baseTransform: Affine2D = { m00, m01, m10, m11, tx: posX, ty: posY };
              const shadowGrad: VerticalTextGradient | undefined = a.style.shadowUseGradient
                ? { color2: a.style.shadowColor2, y0: a.style.shadowGradY0, y1: a.style.shadowGradY1 }
                : undefined;
              const outlineGrad: VerticalTextGradient | undefined = a.style.outlineUseGradient
                ? { color2: a.style.outlineColor2, y0: a.style.outlineGradY0, y1: a.style.outlineGradY1 }
                : undefined;

              const precompiledOutline = a.font.outlineGlyphs?.[a.glyphIndex];
              const hasPrecompiledOutline =
                precompiledOutline !== undefined &&
                precompiledOutline.bandCountX > 0 &&
                precompiledOutline.bandCountY > 0;

              // Hard drop shadow pass (uses precompiled outline silhouette when both shadow & outline are active,
              // matching SlugVulkan.exe 0x140056c20!)
              if (a.style.shadowOffsetX !== 0 || a.style.shadowOffsetY !== 0) {
                const shadowGlyph = a.style.outlineWidth > 0 && hasPrecompiledOutline ? precompiledOutline : glyph;
                shadowGlyphs.push({
                  font: a.font,
                  glyph: shadowGlyph,
                  color: a.style.shadowColor,
                  gradient: shadowGrad,
                  transform: {
                    m00, m01, m10, m11,
                    tx: posX + a.style.shadowOffsetX * a.style.fontSize,
                    ty: posY + ySign * a.style.shadowOffsetY * a.style.fontSize,
                  },
                });
              }

              // Geometric outline pass: prefer Terathon's precompiled 1-polygon `outlineGlyphs`,
              // falling back to batched `addShapeRing` (1 deferred record instead of 8)!
              if (a.style.outlineWidth > 0) {
                const outTx = posX + a.style.outlineOffsetX * a.style.fontSize;
                const outTy = posY + ySign * a.style.outlineOffsetY * a.style.fontSize;
                if (hasPrecompiledOutline) {
                  outlineGlyphs.push({
                    font: a.font,
                    glyph: precompiledOutline,
                    color: a.style.outlineColor,
                    gradient: outlineGrad,
                    transform: { m00, m01, m10, m11, tx: outTx, ty: outTy },
                  });
                } else {
                  outlineRings.push({
                    font: a.font,
                    glyph,
                    color: a.style.outlineColor,
                    m00, m01, m10, m11,
                    tx: outTx,
                    ty: outTy,
                    radius: a.style.outlineWidth * a.style.fontSize,
                    samples: options.effects?.outlineSamples ?? 8,
                    gradient: outlineGrad,
                  });
                }
              }

              fillGlyphs.push({
                font: a.font,
                glyph,
                color,
                gradient: fillGrad,
                transform: baseTransform,
              });
              totalGlyphs++;
            }
          }

          // Expand layout bounds
          const bMinX = posX + glyph.bounds.minX * sx;
          const bMaxX = posX + Math.max(glyph.bounds.maxX, a.advanceEm) * sx;
          const bMinY = posY + Math.min(glyph.bounds.minY * sySigned, glyph.bounds.maxY * sySigned);
          const bMaxY = posY + Math.max(glyph.bounds.minY * sySigned, glyph.bounds.maxY * sySigned);
          if (bMinX < totalBounds.minX) totalBounds.minX = bMinX;
          if (bMaxX > totalBounds.maxX) totalBounds.maxX = bMaxX;
          if (bMinY < totalBounds.minY) totalBounds.minY = bMinY;
          if (bMaxY > totalBounds.maxY) totalBounds.maxY = bMaxY;
        }

        if (a.style.vertical) {
          penY -= ySign * vAdv;
        } else {
          penX += adv + (a.isSpace ? extraSpaceWidth : 0);
        }
      }

      if (underStartX !== null && underStyle) {
        flushDecoration('under', underStartX, penX, underStyle);
      }
      if (strikeStartX !== null && strikeStyle) {
        flushDecoration('strike', strikeStartX, penX, strikeStyle);
      }
      totalLines++;
    }
  }

  // 5. Pack vertices in back-to-front painter's order: Shadows -> Outlines -> Fills -> Decorations!
  if (anyDeferredEffect) {
    // Pre-size every per-font SlugMeshBuilder with exact vertex & index counts to eliminate growth reallocations!
    const estV = new Map<SlugFontData, number>();
    const estI = new Map<SlugFontData, number>();
    const addEst = (font: SlugFontData, nv: number, ni: number) => {
      estV.set(font, (estV.get(font) ?? 0) + nv);
      estI.set(font, (estI.get(font) ?? 0) + ni);
    };
    const countGlyph = (font: SlugFontData, g: SlugGlyphData, mult: number) => {
      const nv = g.polygon.length >= 6 ? g.polygon.length >>> 1 : 4;
      addEst(font, nv * mult, (nv - 2) * 3 * mult);
    };
    for (let i = 0; i < shadowGlyphs.length; i++) countGlyph(shadowGlyphs[i].font, shadowGlyphs[i].glyph, 1);
    for (let i = 0; i < shadowDecorations.length; i++) addEst(shadowDecorations[i].font, 4, 6);
    for (let i = 0; i < outlineGlyphs.length; i++) countGlyph(outlineGlyphs[i].font, outlineGlyphs[i].glyph, 1);
    for (let i = 0; i < outlineRings.length; i++) countGlyph(outlineRings[i].font, outlineRings[i].glyph, outlineRings[i].samples);
    for (let i = 0; i < outlineDecorations.length; i++) addEst(outlineDecorations[i].font, 4, 6);
    for (let i = 0; i < fillGlyphs.length; i++) countGlyph(fillGlyphs[i].font, fillGlyphs[i].glyph, 1);
    for (let i = 0; i < decorations.length; i++) addEst(decorations[i].font, 4, 6);

    for (const [font, nv] of estV) {
      const b = new SlugMeshBuilder(nv, estI.get(font) ?? ((nv * 3) >>> 1));
      builders.set(font, b);
      if (font === primaryFont) primaryBuilder = b;
    }

    for (let i = 0; i < shadowGlyphs.length; i++) {
      const inst = shadowGlyphs[i];
      getBuilderDirect(inst.font).addShape(inst.glyph, inst.transform, inst.color, inst.gradient, clipBox);
    }
    for (let i = 0; i < shadowDecorations.length; i++) {
      const dec = shadowDecorations[i];
      getBuilderDirect(dec.font).addSolidQuad(dec.x, dec.y, dec.width, dec.height, dec.color, dec.skew, dec.gradient, dec.emY0, dec.emY1);
    }
    for (let i = 0; i < outlineGlyphs.length; i++) {
      const inst = outlineGlyphs[i];
      getBuilderDirect(inst.font).addShape(inst.glyph, inst.transform, inst.color, inst.gradient, clipBox);
    }
    for (let i = 0; i < outlineRings.length; i++) {
      const ring = outlineRings[i];
      getBuilderDirect(ring.font).addShapeRing(
        ring.glyph, ring.m00, ring.m01, ring.m10, ring.m11, ring.tx, ring.ty,
        ring.radius, ring.samples, ring.color, ring.gradient, clipBox
      );
    }
    for (let i = 0; i < outlineDecorations.length; i++) {
      const dec = outlineDecorations[i];
      getBuilderDirect(dec.font).addSolidQuad(dec.x, dec.y, dec.width, dec.height, dec.color, dec.skew, dec.gradient, dec.emY0, dec.emY1);
    }
    for (let i = 0; i < fillGlyphs.length; i++) {
      const inst = fillGlyphs[i];
      getBuilderDirect(inst.font).addShape(inst.glyph, inst.transform, inst.color, inst.gradient, clipBox);
    }
  }

  for (let i = 0; i < decorations.length; i++) {
    const dec = decorations[i];
    getBuilderDirect(dec.font).addSolidQuad(dec.x, dec.y, dec.width, dec.height, dec.color, dec.skew, dec.gradient, dec.emY0, dec.emY1);
  }

  const batches: TextLayoutBatch[] = [];
  for (const [font, builder] of builders) {
    if (builder.vertexCount > 0) {
      // Transfer exact-sized buffers zero-copy for non-pooled single-use builders; slice for the shared pool!
      const consume = builder !== _directPoolBuilder;
      batches.push({ font, mesh: builder.build(consume) });
    }
  }
  if (borrowedPool) _directPoolInUse = false;

  return {
    batches,
    bounds: Number.isFinite(totalBounds.minX)
      ? totalBounds
      : { minX: originX, minY: options.originY ?? 0, maxX: originX, maxY: options.originY ?? 0 },
    lineCount: totalLines,
    glyphCount: totalGlyphs,
  };
}
