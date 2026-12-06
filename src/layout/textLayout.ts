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
import { isTransparentMark, reorderBidiLine, shapeArabicCodePoints } from './bidi';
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

function toCodePoints(str: string): number[] {
  const out: number[] = [];
  for (let i = 0; i < str.length; i++) {
    const cp = str.codePointAt(i)!;
    out.push(cp);
    if (cp > 0xffff) i++;
  }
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

function selectAlternateGlyph(
  font: SlugFontData,
  glyphIndex: number,
  features: number,
  styleSet: number,
  fractionRole: 'none' | 'numr' | 'dnom' | 'slash',
  allowOrdinal: boolean
): number {
  let gid = glyphIndex;
  if (font.getAlternates(gid).length === 0) return gid;

  // 1. Stylistic set (highest priority when explicitly selected)
  if (styleSet > 0) {
    const targetMask = ((styleSet << 24) | 0x01) >>> 0;
    const hit = findAlternate(font, gid, targetMask);
    if (hit !== null) return hit;
  }

  // 2. Fractions numerator / slash / denominator
  if (fractionRole === 'numr' || fractionRole === 'slash') {
    const hit = findAlternate(font, gid, 0x02000200) ?? findAlternate(font, gid, 0x01000200);
    if (hit !== null) return hit;
  } else if (fractionRole === 'dnom') {
    const hit = findAlternate(font, gid, 0x03000200);
    if (hit !== null) return hit;
  }

  // 3. Superscript / Subscript / Scientific Inferior alternates
  if (features & TextFeatureFlags.Superscript) {
    const hit = findAlternate(font, gid, 0x00200000);
    if (hit !== null) return hit;
  }
  if (features & TextFeatureFlags.Subscript) {
    const hit = findAlternate(font, gid, 0x00100000) ?? findAlternate(font, gid, 0x00400000);
    if (hit !== null) return hit;
  }

  // 4. Contextual Ordinals (e.g. st, nd, rd, th after digits)
  if (allowOrdinal && (features & TextFeatureFlags.Ordinals)) {
    const hit = findAlternate(font, gid, 0x00800000);
    if (hit !== null) return hit;
  }

  // 5. Small Caps / Caps to Small Caps / Case-Sensitive / Unicase / Titling / Historical / Slashed Zero
  if (features & TextFeatureFlags.SmallCaps) {
    const hit = findAlternate(font, gid, 0x00000004);
    if (hit !== null) gid = hit;
  }
  if (features & TextFeatureFlags.CapsToSmallCaps) {
    const hit = findAlternate(font, gid, 0x00000008);
    if (hit !== null) gid = hit;
  }
  if (features & TextFeatureFlags.CaseSensitive) {
    const hit = findAlternate(font, gid, 0x00000040);
    if (hit !== null) gid = hit;
  }
  if (features & TextFeatureFlags.Unicase) {
    const hit = findAlternate(font, gid, 0x00000020);
    if (hit !== null) gid = hit;
  }
  if (features & TextFeatureFlags.Titling) {
    const hit = findAlternate(font, gid, 0x00000010);
    if (hit !== null) gid = hit;
  }
  if (features & TextFeatureFlags.Historical) {
    const hit = findAlternate(font, gid, 0x00000002);
    if (hit !== null) gid = hit;
  }
  if (features & TextFeatureFlags.SlashedZero) {
    const hit = findAlternate(font, gid, 0x00000080);
    if (hit !== null) gid = hit;
  }
  if (features & TextFeatureFlags.HyphenMinus) {
    const hit = findAlternate(font, gid, 0x00000100);
    if (hit !== null) gid = hit;
  }
  if (features & TextFeatureFlags.Dotless) {
    const hit = findAlternate(font, gid, 0x00000400);
    if (hit !== null) gid = hit;
  }

  // 6. Figure styles — chained so Old-Style + Proportional combine cleanly (e.g. onum -> pnum)
  if (features & TextFeatureFlags.OldStyleFigures) {
    const hit = findAlternate(font, gid, 0x00020000);
    if (hit !== null) gid = hit;
  } else if (features & TextFeatureFlags.LiningFigures) {
    const hit = findAlternate(font, gid, 0x00010000);
    if (hit !== null) gid = hit;
  }
  if (features & TextFeatureFlags.ProportionalFigures) {
    const hit = findAlternate(font, gid, 0x00080000);
    if (hit !== null) gid = hit;
  } else if (features & TextFeatureFlags.TabularFigures) {
    const hit = findAlternate(font, gid, 0x00040000);
    if (hit !== null) gid = hit;
  }

  return gid;
}

/**
 * Shape a sequence of resolved CharAtoms belonging to the same font using `.slug` sequence rules
 * (handles standard ligatures like `fi`, `fl`, `ffi` AND multi-codepoint Emoji ZWJ & skin-tone modifiers!).
 */
function applySequenceSubstitutions(atoms: CharAtom[]): CharAtom[] {
  const out: CharAtom[] = [];
  let i = 0;

  while (i < atoms.length) {
    const a = atoms[i];
    const ligEnabled = (a.style.features & TextFeatureFlags.Ligatures) !== 0;

    // Even when ligatures are disabled, emoji ZWJ/skin-tone sequences (codepoints > 0x2000) still shape
    const rules =
      ligEnabled || a.codePoint >= 0x2000 ? a.font.getSequenceRules(a.glyphIndex) : [];

    let matched = false;
    if (rules.length > 0 && i + 1 < atoms.length) {
      // Rules in `.slug` are ordered longest-match-first
      for (const rule of rules) {
        const mLen = rule.matchGlyphs.length;
        if (mLen === 0 || i + mLen >= atoms.length) continue;

        let ok = true;
        for (let k = 0; k < mLen; k++) {
          const nextAtom = atoms[i + 1 + k];
          if (nextAtom.font !== a.font || nextAtom.glyphIndex !== rule.matchGlyphs[k]) {
            ok = false;
            break;
          }
        }
        if (ok && rule.outputGlyphs.length > 0) {
          for (const outGid of rule.outputGlyphs) {
            const g = a.font.glyphs[outGid];
            if (!g) continue;
            out.push({
              ...a,
              glyphIndex: outGid,
              advanceEm: g.advanceWidth,
            });
          }
          i += 1 + mLen;
          matched = true;
          break;
        }
      }
    }

    if (!matched) {
      // Skip bare ZWJ / variation selector U+FE0F if it wasn't consumed by a sequence
      if (a.codePoint === 0x200d || a.codePoint === 0xfe0f || a.codePoint === 0x200e || a.codePoint === 0x200f) {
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
  let stack: AnchorStackEntry[] = [];
  let fallbackStackY = 0;

  for (let i = 0; i < atoms.length; i++) {
    const a = atoms[i];
    if (!a.isCombiningMark) {
      baseIdx = i;
      stack = [{ font: a.font, glyphIndex: a.glyphIndex, x: 0, y: 0 }];
      fallbackStackY = 0;
      continue;
    }
    if (baseIdx < 0 || !(a.style.features & TextFeatureFlags.CombiningMarks)) continue;
    const base = atoms[baseIdx];
    const markGlyph = a.font.glyphs[a.glyphIndex];
    const baseGlyph = base.font.glyphs[base.glyphIndex];
    if (!markGlyph || !baseGlyph) continue;

    // Walk anchor stack backwards (mark-to-mark first, then mark-to-base)
    let attached = false;
    const markAnchors = a.font.getMarkAnchors(a.glyphIndex);
    if (markAnchors.length > 0) {
      for (let s = stack.length - 1; s >= 0 && !attached; s--) {
        const target = stack[s];
        if (target.font !== a.font) continue;
        const baseAnchors = target.font.getBaseAnchors(target.glyphIndex);
        if (baseAnchors.length === 0) continue;

        for (const ma of markAnchors) {
          const ba = baseAnchors.find((x) => x.anchorClass === ma.anchorClass);
          if (ba) {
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
    align: options.align ?? 'left',
    indent: options.indent ?? 0,
    paragraphSpacing: options.paragraphSpacing ?? 1.0,
    laymul: options.laymul ?? false,
    gridMode: options.gridMode ?? false,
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

  const runs = parseRichText(text, baseState, options.richText ?? true);

  // Split runs into paragraphs separated by '\n'
  const paragraphs: StyledTextRun[][] = [[]];
  for (const run of runs) {
    const lines = run.text.split('\n');
    for (let li = 0; li < lines.length; li++) {
      if (li > 0) paragraphs.push([]);
      if (lines[li].length > 0) {
        paragraphs[paragraphs.length - 1].push({ text: lines[li], style: run.style });
      }
    }
  }

  // Per-font builders for batched GPU output
  const builders = new Map<SlugFontData, SlugMeshBuilder>();
  const getBuilder = (font: SlugFontData): SlugMeshBuilder => {
    let b = builders.get(font);
    if (!b) {
      b = new SlugMeshBuilder();
      builders.set(font, b);
    }
    return b;
  };

  const ySign = options.yDown ? -1 : 1;
  let cursorY = options.originY ?? 0;
  const originX = options.originX ?? 0;
  const maxWidth = options.maxWidth ?? 0;
  const baseDir = options.direction ?? 'ltr';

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
  const fillGlyphs: PositionedGlyphInstance[] = [];
  const shadowDecorations: DecorationQuad[] = [];
  const outlineDecorations: DecorationQuad[] = [];
  const decorations: DecorationQuad[] = [];

  for (let pIdx = 0; pIdx < paragraphs.length; pIdx++) {
    const paraRuns = paragraphs[pIdx];
    const paraStyle = paraRuns[0]?.style ?? baseState;

    // 1. Convert paragraph runs into shaped CharAtoms
    const rawAtoms: CharAtom[] = [];
    for (const run of paraRuns) {
      let cps = toCodePoints(run.text);
      if (run.style.features & TextFeatureFlags.CursiveJoining) {
        cps = shapeArabicCodePoints(cps, true);
      }

      // Detect simple ASCII fraction runs when `Fractions` feature is active (e.g. `123/456`)
      const fracRoles = new Array<'none' | 'numr' | 'dnom' | 'slash'>(cps.length).fill('none');
      if (run.style.features & TextFeatureFlags.Fractions) {
        for (let k = 0; k < cps.length; k++) {
          if (cps[k] === 0x2f /* '/' */) {
            let l = k - 1;
            while (l >= 0 && cps[l] >= 0x30 && cps[l] <= 0x39) fracRoles[l--] = 'numr';
            let r = k + 1;
            while (r < cps.length && cps[r] >= 0x30 && cps[r] <= 0x39) fracRoles[r++] = 'dnom';
            if (l < k - 1 && r > k + 1) {
              fracRoles[k] = 'slash';
            }
          }
        }
      }

      for (let k = 0; k < cps.length; k++) {
        const cp = cps[k];
        const { font, glyphIndex: rawGid } = resolveFontForCodePoint(
          cp,
          primaryFont,
          run.style.fontKey,
          options.fonts,
          options.fallbackFonts
        );

        let gid = rawGid;
        let extraScaleX = 1;
        let extraScaleY = 1;
        let extraOffsetX = 0;
        let extraOffsetY = 0;

        // Detect contextual ordinal letter suffix immediately following digits (e.g. 1st, 2nd, 3rd, 4th)
        let isOrdinalLetter = false;
        if (
          (run.style.features & TextFeatureFlags.Ordinals) &&
          k > 0 &&
          ((cp >= 0x61 && cp <= 0x7a) || (cp >= 0x41 && cp <= 0x5a))
        ) {
          for (let p = k - 1; p >= 0; p--) {
            if (cps[p] >= 0x30 && cps[p] <= 0x39) { isOrdinalLetter = true; break; }
            if (!((cps[p] >= 0x61 && cps[p] <= 0x7a) || (cps[p] >= 0x41 && cps[p] <= 0x5a))) break;
          }
        }

        // Check OpenType alternates
        if (gid !== 0) {
          const altGid = selectAlternateGlyph(
            font,
            gid,
            run.style.features,
            run.style.styleSet,
            fracRoles[k],
            isOrdinalLetter
          );
          if (altGid !== gid) {
            gid = altGid;
          } else {
            // Synthesize clean typographic fallback when a font lacks dedicated alternates
            if (fracRoles[k] === 'slash') {
              const fracSlash = font.getGlyphIndex(0x2044);
              if (fracSlash !== 0) gid = fracSlash;
            } else if (fracRoles[k] === 'numr') {
              extraScaleX = extraScaleY = 0.62;
              extraOffsetY = 0.34;
            } else if (fracRoles[k] === 'dnom') {
              extraScaleX = extraScaleY = 0.62;
              extraOffsetY = -0.04;
            } else if (run.style.features & TextFeatureFlags.Superscript) {
              extraScaleX = font.metrics.superScaleX;
              extraScaleY = font.metrics.superScaleY;
              extraOffsetY = font.metrics.superOffsetY;
            } else if (run.style.features & TextFeatureFlags.Subscript) {
              extraScaleX = font.metrics.subScaleX;
              extraScaleY = font.metrics.subScaleY;
              extraOffsetY = font.metrics.subOffsetY;
            } else if (
              (run.style.features & TextFeatureFlags.SmallCaps) &&
              cp >= 0x61 && cp <= 0x7a
            ) {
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

        // Apply multi-level script transforms (`{#script(-1)}`, `{#script(2)}`, etc.)
        if (run.style.scriptLevel !== 0) {
          const depth = Math.abs(run.style.scriptLevel);
          const isSup = run.style.scriptLevel > 0;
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

        const g = font.glyphs[gid];
        const isSpace = cp === 0x20 || cp === 0x09;
        const isMark = isUnicodeCombiningMark(cp) || isTransparentMark(cp);
        // Never draw a .notdef tofu glyph for whitespace when an emoji/symbol font omits U+0020
        const effectiveGid = isSpace && gid === 0 ? -1 : gid;
        const effectiveAdv =
          effectiveGid < 0
            ? cp === 0x09 ? 1.2 : 0.32
            : g
              ? g.advanceWidth
              : 0;
        rawAtoms.push({
          codePoint: cp,
          charIndex: globalCharIndex++,
          font,
          glyphIndex: effectiveGid,
          style: run.style,
          isSpace,
          isCombiningMark: isMark,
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

    // 2. Apply sequence substitutions (ligatures, emoji ZWJ, skin-tone modifiers) & combining mark anchoring
    const shaped = applySequenceSubstitutions(rawAtoms);
    attachCombiningMarks(shaped);

    // 3. Word wrapping into lines
    const wrappedLines: CharAtom[][] = [];
    if (maxWidth > 0 && shaped.length > 0) {
      let line: CharAtom[] = [];
      let lineW = paraStyle.indent * paraStyle.fontSize;
      let lastBreakIdx = -1;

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
        }

        if (lineW + adv > maxWidth && line.length > 0 && !a.isSpace && !a.isCombiningMark) {
          if (lastBreakIdx > 0) {
            // Break cleanly at last space
            wrappedLines.push(line.slice(0, lastBreakIdx));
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
            continue;
          } else {
            // Hard break long word
            wrappedLines.push(line);
            line = [a];
            lineW = adv;
            lastBreakIdx = -1;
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
      // Trim trailing whitespace on wrapped lines
      while (lineAtoms.length > 0 && lineAtoms[lineAtoms.length - 1].isSpace) {
        lineAtoms = lineAtoms.slice(0, -1);
      }

      const lineFontSize = lineAtoms.reduce((m, a) => Math.max(m, a.style.fontSize), paraStyle.fontSize);
      const lineLeading = lineAtoms.reduce((m, a) => Math.max(m, a.style.lineHeight), paraStyle.lineHeight);

      if (totalLines > 0) {
        const step = lineFontSize * lineLeading * (lIdx === 0 ? paraStyle.paragraphSpacing : 1.0);
        cursorY -= ySign * step;
      }
      if (options.pixelAlign) {
        cursorY = Math.round(cursorY * dpiScale) / dpiScale;
      }

      // Apply BiDi visual reordering on this line
      if (paraStyle.features & TextFeatureFlags.Bidi) {
        const reordered = reorderBidiLine(
          lineAtoms.map((a) => ({ item: a, codePoint: a.codePoint })),
          baseDir
        );
        lineAtoms = reordered.map((x) => x.item);
      }

      // Measure visual line width & space count for alignment / justification
      let lineWidth = lIdx === 0 ? paraStyle.indent * paraStyle.fontSize : 0;
      let spaceCount = 0;
      const advances = new Float32Array(lineAtoms.length);
      for (let i = 0; i < lineAtoms.length; i++) {
        const a = lineAtoms[i];
        const prev = i > 0 ? lineAtoms[i - 1] : null;
        let kern = 0;
        if (!a.style.gridMode && prev && prev.font === a.font && (a.style.features & TextFeatureFlags.Kerning)) {
          kern = a.font.getKerning(prev.glyphIndex, a.glyphIndex);
        }
        const track = !a.style.gridMode && i > 0 && !a.isCombiningMark ? a.style.tracking : 0;
        const dx = (kern + track) * a.style.fontSize * a.style.stretch;
        const adv = a.style.gridMode
          ? (a.style.tracking !== 0 ? a.style.tracking : 1.0) * a.style.fontSize * a.style.stretch
          : a.advanceEm * a.extraScaleX * a.style.fontSize * a.style.stretch;
        advances[i] = dx + adv;
        lineWidth += advances[i];
        if (a.isSpace) spaceCount++;
      }

      const align = lineAtoms[0]?.style.align ?? paraStyle.align;
      let penX = originX + (lIdx === 0 ? paraStyle.indent * paraStyle.fontSize : 0);
      let extraSpaceWidth = 0;

      if (maxWidth > 0) {
        if (align === 'center') penX += (maxWidth - lineWidth) * 0.5;
        else if (align === 'right') penX += maxWidth - lineWidth;
        else if (align === 'justify' && lIdx < wrappedLines.length - 1 && spaceCount > 0 && lineWidth < maxWidth) {
          extraSpaceWidth = (maxWidth - lineWidth) / spaceCount;
        }
      } else {
        if (align === 'center') penX -= lineWidth * 0.5;
        else if (align === 'right') penX -= lineWidth;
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
          kern = a.font.getKerning(prev.glyphIndex, a.glyphIndex);
        }
        const track = !a.style.gridMode && i > 0 && !a.isCombiningMark ? a.style.tracking : 0;
        penX += (kern + track) * a.style.fontSize * a.style.stretch;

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

        const glyph = a.glyphIndex >= 0 ? a.font.glyphs[a.glyphIndex] : undefined;
        const gridStep = (a.style.tracking !== 0 ? a.style.tracking : 1.0) * a.style.fontSize * a.style.stretch;
        const adv = a.style.gridMode
          ? gridStep
          : a.advanceEm * a.extraScaleX * a.style.fontSize * a.style.stretch;

        let gx = penX + (a.style.offsetX + a.extraOffsetX + a.markOffsetX) * a.style.fontSize * a.style.stretch;
        if (a.style.gridMode && glyph) {
          const sxGrid = a.style.fontSize * a.style.stretch * a.extraScaleX;
          gx -= 0.5 * (glyph.bounds.minX + glyph.bounds.maxX) * sxGrid;
        }
        const gy = cursorY + ySign * (a.style.offsetY + a.extraOffsetY + a.markOffsetY) * a.style.fontSize;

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
          const cosR = Math.cos(rot);
          const sinR = Math.sin(rot);
          const sySigned = ySign * sy;
          const m00 = cosR * sx;
          const m10 = sinR * sx;
          const m01 = (cosR * skewX - sinR) * sySigned;
          const m11 = (sinR * skewX + cosR) * sySigned;

          const baseTransform: Affine2D = { m00, m01, m10, m11, tx: posX, ty: posY };

          // Check for COLR/CPAL multicolor emoji layers
          const layers = a.font.getColorLayers(a.glyphIndex);
          if (layers && layers.length > 0) {
            for (const layer of layers) {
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
              fillGlyphs.push({
                font: a.font,
                glyph: lg,
                color: layerColor,
                transform: baseTransform,
                isColorLayer: true,
              });
            }
            totalGlyphs++;
          } else if (glyph.bandCountX > 0 && glyph.bandCountY > 0) {
            const fillGrad: VerticalTextGradient | undefined = a.style.useGradient
              ? { color2: a.style.color2, y0: a.style.gradY0, y1: a.style.gradY1 }
              : undefined;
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
                  ...baseTransform,
                  tx: posX + a.style.shadowOffsetX * a.style.fontSize,
                  ty: posY + ySign * a.style.shadowOffsetY * a.style.fontSize,
                },
              });
            }

            // Geometric outline pass: prefer Terathon's precompiled 1-polygon `outlineGlyphs`
            // (e.g. `gillbd.slug` or TTF compiled with `outlineSize`), falling back to directional ring offsets!
            if (a.style.outlineWidth > 0) {
              const outTx = posX + a.style.outlineOffsetX * a.style.fontSize;
              const outTy = posY + ySign * a.style.outlineOffsetY * a.style.fontSize;
              if (hasPrecompiledOutline) {
                outlineGlyphs.push({
                  font: a.font,
                  glyph: precompiledOutline,
                  color: a.style.outlineColor,
                  gradient: outlineGrad,
                  transform: {
                    ...baseTransform,
                    tx: outTx,
                    ty: outTy,
                  },
                });
              } else {
                const samples = options.effects?.outlineSamples ?? 8;
                const r = a.style.outlineWidth * a.style.fontSize;
                for (let s = 0; s < samples; s++) {
                  const ang = (s / samples) * Math.PI * 2;
                  outlineGlyphs.push({
                    font: a.font,
                    glyph,
                    color: a.style.outlineColor,
                    gradient: outlineGrad,
                    transform: {
                      ...baseTransform,
                      tx: outTx + Math.cos(ang) * r,
                      ty: outTy + Math.sin(ang) * r,
                    },
                  });
                }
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

        penX += adv + (a.isSpace ? extraSpaceWidth : 0);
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
  for (const inst of shadowGlyphs) {
    getBuilder(inst.font).addShape(inst.glyph, inst.transform, inst.color, inst.gradient);
  }
  for (const dec of shadowDecorations) {
    getBuilder(dec.font).addSolidQuad(dec.x, dec.y, dec.width, dec.height, dec.color, dec.skew, dec.gradient, dec.emY0, dec.emY1);
  }
  for (const inst of outlineGlyphs) {
    getBuilder(inst.font).addShape(inst.glyph, inst.transform, inst.color, inst.gradient);
  }
  for (const dec of outlineDecorations) {
    getBuilder(dec.font).addSolidQuad(dec.x, dec.y, dec.width, dec.height, dec.color, dec.skew, dec.gradient, dec.emY0, dec.emY1);
  }
  for (const inst of fillGlyphs) {
    getBuilder(inst.font).addShape(inst.glyph, inst.transform, inst.color, inst.gradient);
  }
  for (const dec of decorations) {
    getBuilder(dec.font).addSolidQuad(dec.x, dec.y, dec.width, dec.height, dec.color, dec.skew, dec.gradient, dec.emY0, dec.emY1);
  }

  const batches: TextLayoutBatch[] = [];
  for (const [font, builder] of builders) {
    if (builder.vertexCount > 0) {
      batches.push({ font, mesh: builder.build() });
    }
  }

  return {
    batches,
    bounds: Number.isFinite(totalBounds.minX)
      ? totalBounds
      : { minX: originX, minY: options.originY ?? 0, maxX: originX, maxY: options.originY ?? 0 },
    lineCount: totalLines,
    glyphCount: totalGlyphs,
  };
}
