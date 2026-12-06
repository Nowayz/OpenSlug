/**
 * Complete Slug Rich-Text Markup Parser (`{#tag(args);tag2(args)}`).
 *
 * Supports all official Slug 7.6 inline formatting tags found in SlugDemo:
 * - font('bold' | 'ital' | 'code' | 'math' | 0)
 * - size(n), scale(sx, sy), stretch(v), skew(v), track(v), lead(v), offset(x, y)
 * - color(r, g, b [, a]) or color('#rrggbb')
 * - under(bool), strike(bool), script(level)
 * - kern(bool), seq(bool), mark(bool), smallcap(bool), capsmall(bool), caseform(bool)
 * - oldstyle(bool), propfig(bool), tabfig(bool), lining(bool)
 * - sup(bool), inf(bool), ord(bool), frac(bool), style(n), slashzero(bool)
 * - left, center, right, just, indent(v), pspace(v), reset
 * - shadow_offset(x, y), shadow_color(r, g, b [, a]), outline_width(w), outline_color(r, g, b [, a])
 */

import {
  TextFeatureFlags,
  type ColorRGBA,
  type TextAlignment,
} from '../core/types';
import { colorFromHex } from '../core/math';

export interface RichTextStyleState {
  fontKey: string | null; // null = default/primary font
  fontSize: number;
  color: ColorRGBA;
  color2: ColorRGBA;
  gradY0: number;
  gradY1: number;
  useGradient: boolean;
  stretch: number;
  skew: number;
  tracking: number;
  lineHeight: number;
  offsetX: number;
  offsetY: number;
  scriptLevel: number; // -3..+3 transform-based sub/superscript
  underline: boolean;
  strikethrough: boolean;
  features: number;
  styleSet: number;
  mathSet: number;
  align: TextAlignment;
  indent: number;
  leftMargin: number;
  rightMargin: number;
  paragraphSpacing: number;
  laymul: boolean;
  gridMode: boolean;
  vertical: boolean;
  shadowOffsetX: number;
  shadowOffsetY: number;
  shadowColor: ColorRGBA;
  shadowColor2: ColorRGBA;
  shadowGradY0: number;
  shadowGradY1: number;
  shadowUseGradient: boolean;
  outlineWidth: number;
  outlineOffsetX: number;
  outlineOffsetY: number;
  outlineColor: ColorRGBA;
  outlineColor2: ColorRGBA;
  outlineGradY0: number;
  outlineGradY1: number;
  outlineUseGradient: boolean;
}

export interface StyledTextRun {
  text: string;
  style: RichTextStyleState;
}

export function createDefaultStyleState(
  overrides: Partial<RichTextStyleState> = {}
): RichTextStyleState {
  const baseColor = overrides.color ?? { r: 1, g: 1, b: 1, a: 1 };
  const baseShadowColor = overrides.shadowColor ?? { r: 0, g: 0, b: 0, a: 0.45 };
  const baseOutlineColor = overrides.outlineColor ?? { r: 0, g: 0, b: 0, a: 1 };
  return {
    fontKey: null,
    fontSize: 32,
    color: { ...baseColor },
    color2: { ...(overrides.color2 ?? baseColor) },
    gradY0: 0,
    gradY1: 1,
    useGradient: false,
    stretch: 1,
    skew: 0,
    tracking: 0,
    lineHeight: 1.25,
    offsetX: 0,
    offsetY: 0,
    scriptLevel: 0,
    underline: false,
    strikethrough: false,
    features: TextFeatureFlags.Default,
    styleSet: 0,
    mathSet: 0,
    align: 'left',
    indent: 0,
    leftMargin: 0,
    rightMargin: 0,
    paragraphSpacing: 1,
    laymul: false,
    gridMode: false,
    vertical: false,
    shadowOffsetX: 0,
    shadowOffsetY: 0,
    shadowColor: { ...baseShadowColor },
    shadowColor2: { ...(overrides.shadowColor2 ?? baseShadowColor) },
    shadowGradY0: 0,
    shadowGradY1: 1,
    shadowUseGradient: false,
    outlineWidth: 0,
    outlineOffsetX: 0,
    outlineOffsetY: 0,
    outlineColor: { ...baseOutlineColor },
    outlineColor2: { ...(overrides.outlineColor2 ?? baseOutlineColor) },
    outlineGradY0: 0,
    outlineGradY1: 1,
    outlineUseGradient: false,
    ...overrides,
  };
}

export function cloneStyleState(s: RichTextStyleState): RichTextStyleState {
  return {
    ...s,
    color: { ...s.color },
    color2: { ...s.color2 },
    shadowColor: { ...s.shadowColor },
    shadowColor2: { ...s.shadowColor2 },
    outlineColor: { ...s.outlineColor },
    outlineColor2: { ...s.outlineColor2 },
  };
}

function parseBool(v: string | undefined, defaultVal = true): boolean {
  if (!v) return defaultVal;
  const t = v.trim().toLowerCase();
  return t === 'true' || t === '1' || t === 'yes' || t === 'on';
}

function parseColorArgs(args: string[]): ColorRGBA | null {
  if (args.length === 1) {
    const raw = args[0].trim().replace(/^['"]|['"]$/g, '');
    if (raw.startsWith('#')) return colorFromHex(raw);
    const v = parseFloat(raw);
    if (!Number.isNaN(v)) {
      const c = v > 1 ? v / 255 : v;
      return { r: c, g: c, b: c, a: 1 };
    }
    return null;
  }
  if (args.length >= 3) {
    const r = parseFloat(args[0]);
    const g = parseFloat(args[1]);
    const b = parseFloat(args[2]);
    const a = args.length >= 4 ? parseFloat(args[3]) : 255;
    const scale = r > 1 || g > 1 || b > 1 || (args.length >= 4 && a > 1) ? 1 / 255 : 1;
    return {
      r: Math.max(0, Math.min(1, r * scale)),
      g: Math.max(0, Math.min(1, g * scale)),
      b: Math.max(0, Math.min(1, b * scale)),
      a: Math.max(0, Math.min(1, args.length >= 4 ? a * scale : 1)),
    };
  }
  return null;
}

/**
 * Parse either 1 color or 2 vertical gradient colors (`SlugVulkan.exe` `0x140059350`):
 * - `color('#hex')` or `color(r,g,b[,a])` -> `[c1, null]`
 * - `color('#hex1', '#hex2')` or `color(r1,g1,b1, r2,g2,b2)` or `color(r1,g1,b1,a1, r2,g2,b2,a2)` -> `[c1, c2]`
 */
function parseColorPairArgs(args: string[]): [ColorRGBA | null, ColorRGBA | null] {
  if (args.length === 2) {
    const a0 = args[0].trim().replace(/^['"]|['"]$/g, '');
    const a1 = args[1].trim().replace(/^['"]|['"]$/g, '');
    if (a0.startsWith('#') && a1.startsWith('#')) {
      return [colorFromHex(a0), colorFromHex(a1)];
    }
  }
  if (args.length === 6) {
    return [parseColorArgs(args.slice(0, 3)), parseColorArgs(args.slice(3, 6))];
  }
  if (args.length === 8) {
    return [parseColorArgs(args.slice(0, 4)), parseColorArgs(args.slice(4, 8))];
  }
  return [parseColorArgs(args), null];
}

function setFeatureBit(state: RichTextStyleState, bit: number, enabled: boolean): void {
  if (enabled) state.features |= bit;
  else state.features &= ~bit;
}

function applyMarkupCommands(body: string, state: RichTextStyleState, baseState: RichTextStyleState): void {
  // Split commands by ';'
  const parts = body.split(';');
  for (const rawPart of parts) {
    const part = rawPart.trim();
    if (!part) continue;

    const parenIdx = part.indexOf('(');
    const name = (parenIdx >= 0 ? part.slice(0, parenIdx) : part).trim().toLowerCase();
    const argStr = parenIdx >= 0 ? part.slice(parenIdx + 1, part.lastIndexOf(')') >= 0 ? part.lastIndexOf(')') : undefined) : '';
    const args = argStr.trim() ? argStr.split(',').map((a) => a.trim()) : [];

    switch (name) {
      case 'reset': {
        const fresh = cloneStyleState(baseState);
        Object.assign(state, fresh);
        break;
      }
      case 'font': {
        const val = (args[0] ?? '0').replace(/^['"]|['"]$/g, '').trim();
        state.fontKey = val === '0' || val === '' || val === 'default' ? null : val;
        break;
      }
      case 'size': {
        const v = parseFloat(args[0] ?? '');
        if (!Number.isNaN(v) && v > 0) state.fontSize = v;
        break;
      }
      case 'scale': {
        const vx = parseFloat(args[0] ?? '');
        const vy = args.length >= 2 ? parseFloat(args[1] ?? '') : vx;
        if (!Number.isNaN(vx) && vx > 0 && !Number.isNaN(vy) && vy > 0) {
          state.fontSize = baseState.fontSize * vy;
          if (args.length >= 2) state.stretch = vx / vy;
        }
        break;
      }
      case 'color': {
        const [c1, c2] = parseColorPairArgs(args);
        if (c1) state.color = c1;
        if (c2) state.color2 = c2;
        break;
      }
      case 'grad':
        state.useGradient = parseBool(args[0], true);
        break;
      case 'gcoord': {
        const y0 = parseFloat(args[0] ?? '0');
        const y1 = parseFloat(args[1] ?? '1');
        if (!Number.isNaN(y0)) state.gradY0 = y0;
        if (!Number.isNaN(y1)) state.gradY1 = y1;
        break;
      }
      case 'laymul':
        state.laymul = parseBool(args[0], true);
        break;
      case 'grid':
        state.gridMode = parseBool(args[0], true);
        break;
      case 'vert': {
        const en = parseBool(args[0], true);
        state.vertical = en;
        setFeatureBit(state, TextFeatureFlags.VerticalForms, en);
        break;
      }
      case 'margin': {
        const lm = parseFloat(args[0] ?? '0');
        const rm = parseFloat(args[1] ?? args[0] ?? '0');
        if (!Number.isNaN(lm)) state.leftMargin = Math.max(0, lm);
        if (!Number.isNaN(rm)) state.rightMargin = Math.max(0, rm);
        break;
      }
      case 'decomp':
        setFeatureBit(state, TextFeatureFlags.Decomposition, parseBool(args[0], true));
        break;
      case 'lay':
        setFeatureBit(state, TextFeatureFlags.ColorLayers, parseBool(args[0], true));
        break;
      case 'stretch': {
        const v = parseFloat(args[0] ?? '');
        if (!Number.isNaN(v) && v > 0) state.stretch = v;
        break;
      }
      case 'skew': {
        const v = parseFloat(args[0] ?? '');
        if (!Number.isNaN(v)) state.skew = v;
        break;
      }
      case 'track': {
        const v = parseFloat(args[0] ?? '');
        if (!Number.isNaN(v)) state.tracking = v;
        break;
      }
      case 'lead': {
        const v = parseFloat(args[0] ?? '');
        if (!Number.isNaN(v) && v > 0) state.lineHeight = v;
        break;
      }
      case 'offset': {
        const ox = parseFloat(args[0] ?? '0');
        const oy = parseFloat(args[1] ?? '0');
        if (!Number.isNaN(ox)) state.offsetX = ox;
        if (!Number.isNaN(oy)) state.offsetY = oy;
        break;
      }
      case 'script': {
        const lvl = parseInt(args[0] ?? '0', 10);
        if (!Number.isNaN(lvl)) state.scriptLevel = Math.max(-3, Math.min(3, lvl));
        break;
      }
      case 'under':
        state.underline = parseBool(args[0], true);
        break;
      case 'strike':
        state.strikethrough = parseBool(args[0], true);
        break;
      case 'kern':
        setFeatureBit(state, TextFeatureFlags.Kerning, parseBool(args[0], true));
        break;
      case 'seq': {
        const en = parseBool(args[0], true);
        setFeatureBit(state, TextFeatureFlags.Ligatures, en);
        setFeatureBit(state, TextFeatureFlags.RequiredLigatures, en);
        setFeatureBit(state, TextFeatureFlags.Composition, en);
        break;
      }
      case 'comp':
        setFeatureBit(state, TextFeatureFlags.Composition, parseBool(args[0], true));
        break;
      case 'slig':
        setFeatureBit(state, TextFeatureFlags.Ligatures, parseBool(args[0], true));
        break;
      case 'rlig':
        setFeatureBit(state, TextFeatureFlags.RequiredLigatures, parseBool(args[0], true));
        break;
      case 'dlig':
        setFeatureBit(state, TextFeatureFlags.DiscretionaryLigatures, parseBool(args[0], true));
        break;
      case 'hlig':
        setFeatureBit(state, TextFeatureFlags.HistoricalLigatures, parseBool(args[0], true));
        break;
      case 'mark':
        setFeatureBit(state, TextFeatureFlags.CombiningMarks, parseBool(args[0], true));
        break;
      case 'smallcap':
        setFeatureBit(state, TextFeatureFlags.SmallCaps, parseBool(args[0], true));
        break;
      case 'capsmall':
        setFeatureBit(state, TextFeatureFlags.CapsToSmallCaps, parseBool(args[0], true));
        break;
      case 'caseform':
        setFeatureBit(state, TextFeatureFlags.CaseSensitive, parseBool(args[0], true));
        break;
      case 'oldstyle': {
        const en = parseBool(args[0], true);
        setFeatureBit(state, TextFeatureFlags.OldStyleFigures, en);
        if (en) setFeatureBit(state, TextFeatureFlags.LiningFigures, false);
        break;
      }
      case 'lining': {
        const en = parseBool(args[0], true);
        setFeatureBit(state, TextFeatureFlags.LiningFigures, en);
        if (en) setFeatureBit(state, TextFeatureFlags.OldStyleFigures, false);
        break;
      }
      case 'propfig': {
        const en = parseBool(args[0], true);
        setFeatureBit(state, TextFeatureFlags.ProportionalFigures, en);
        if (en) setFeatureBit(state, TextFeatureFlags.TabularFigures, false);
        break;
      }
      case 'tabfig': {
        const en = parseBool(args[0], true);
        setFeatureBit(state, TextFeatureFlags.TabularFigures, en);
        if (en) setFeatureBit(state, TextFeatureFlags.ProportionalFigures, false);
        break;
      }
      case 'sup':
        setFeatureBit(state, TextFeatureFlags.Superscript, parseBool(args[0], true));
        break;
      case 'inf':
        setFeatureBit(state, TextFeatureFlags.Subscript, parseBool(args[0], true));
        break;
      case 'ord':
        setFeatureBit(state, TextFeatureFlags.Ordinals, parseBool(args[0], true));
        break;
      case 'frac':
      case 'afrc':
        setFeatureBit(state, TextFeatureFlags.Fractions, parseBool(args[0], true));
        break;
      case 'slashzero':
        setFeatureBit(state, TextFeatureFlags.SlashedZero, parseBool(args[0], true));
        break;
      case 'titling':
        setFeatureBit(state, TextFeatureFlags.Titling, parseBool(args[0], true));
        break;
      case 'historical':
        setFeatureBit(state, TextFeatureFlags.Historical, parseBool(args[0], true));
        break;
      case 'unicase':
        setFeatureBit(state, TextFeatureFlags.Unicase, parseBool(args[0], true));
        break;
      case 'dtls':
        setFeatureBit(state, TextFeatureFlags.Dotless, parseBool(args[0], true));
        break;
      case 'hyphenminus':
        setFeatureBit(state, TextFeatureFlags.HyphenMinus, parseBool(args[0], true));
        break;
      case 'style': {
        const s = parseInt(args[0] ?? '0', 10);
        if (!Number.isNaN(s)) {
          state.styleSet = Math.max(0, Math.min(20, s));
          if (state.styleSet > 0) state.mathSet = 0;
        }
        break;
      }
      case 'math': {
        const m = parseInt(args[0] ?? '0', 10);
        if (!Number.isNaN(m)) {
          state.mathSet = Math.max(0, Math.min(13, m));
          if (state.mathSet > 0) state.styleSet = 0;
        }
        break;
      }
      case 'left':
        state.align = 'left';
        break;
      case 'center':
        state.align = 'center';
        break;
      case 'right':
        state.align = 'right';
        break;
      case 'just':
        state.align = 'justify';
        break;
      case 'indent': {
        const v = parseFloat(args[0] ?? '0');
        if (!Number.isNaN(v)) state.indent = v;
        break;
      }
      case 'pspace': {
        const v = parseFloat(args[0] ?? '1');
        if (!Number.isNaN(v)) state.paragraphSpacing = v;
        break;
      }
      case 'shadow_offset': {
        const sx = parseFloat(args[0] ?? '0');
        const sy = parseFloat(args[1] ?? '0');
        if (!Number.isNaN(sx)) state.shadowOffsetX = sx;
        if (!Number.isNaN(sy)) state.shadowOffsetY = sy;
        break;
      }
      case 'shadow_color': {
        const [c1, c2] = parseColorPairArgs(args);
        if (c1) state.shadowColor = c1;
        if (c2) state.shadowColor2 = c2;
        break;
      }
      case 'shadow_grad':
        state.shadowUseGradient = parseBool(args[0], true);
        break;
      case 'shadow_gcoord': {
        const y0 = parseFloat(args[0] ?? '0');
        const y1 = parseFloat(args[1] ?? '1');
        if (!Number.isNaN(y0)) state.shadowGradY0 = y0;
        if (!Number.isNaN(y1)) state.shadowGradY1 = y1;
        break;
      }
      case 'outline_width': {
        const w = parseFloat(args[0] ?? '0');
        if (!Number.isNaN(w)) state.outlineWidth = Math.max(0, w);
        break;
      }
      case 'outline_offset': {
        const ox = parseFloat(args[0] ?? '0');
        const oy = parseFloat(args[1] ?? '0');
        if (!Number.isNaN(ox)) state.outlineOffsetX = ox;
        if (!Number.isNaN(oy)) state.outlineOffsetY = oy;
        break;
      }
      case 'outline_color': {
        const [c1, c2] = parseColorPairArgs(args);
        if (c1) state.outlineColor = c1;
        if (c2) state.outlineColor2 = c2;
        break;
      }
      case 'outline_grad':
        state.outlineUseGradient = parseBool(args[0], true);
        break;
      case 'outline_gcoord': {
        const y0 = parseFloat(args[0] ?? '0');
        const y1 = parseFloat(args[1] ?? '1');
        if (!Number.isNaN(y0)) state.outlineGradY0 = y0;
        if (!Number.isNaN(y1)) state.outlineGradY1 = y1;
        break;
      }
    }
  }
}

/**
 * Parse a string containing optional Slug `{#...}` markup into flat styled runs.
 */
export function parseRichText(
  input: string,
  baseState: RichTextStyleState,
  enableMarkup = true
): StyledTextRun[] {
  if (!enableMarkup || !input.includes('{#')) {
    return [{ text: input, style: cloneStyleState(baseState) }];
  }

  const runs: StyledTextRun[] = [];
  const state = cloneStyleState(baseState);
  let i = 0;
  let chunkStart = 0;

  while (i < input.length) {
    if (input.charCodeAt(i) === 0x7b /* '{' */ && input.charCodeAt(i + 1) === 0x23 /* '#' */) {
      const close = input.indexOf('}', i + 2);
      if (close > i + 2) {
        if (i > chunkStart) {
          runs.push({ text: input.slice(chunkStart, i), style: cloneStyleState(state) });
        }
        const tagBody = input.slice(i + 2, close);
        applyMarkupCommands(tagBody, state, baseState);
        i = close + 1;
        chunkStart = i;
        continue;
      }
    }
    i++;
  }

  if (chunkStart < input.length) {
    runs.push({ text: input.slice(chunkStart), style: cloneStyleState(state) });
  }
  return runs;
}
