/**
 * Zero-Dependency SVG XML Document Parser & Geometry Extractor for `openslug-icon`.
 *
 * Supports:
 * - Full XML DOM parsing (`<svg>`, `<g>`, `<defs>`, `<use>`, `<path>`, `<rect>`, `<circle>`,
 *   `<ellipse>`, `<line>`, `<polyline>`, `<polygon>`, `<linearGradient>`, `<radialGradient>`, `<stop>`)
 * - Presentation attributes & inline CSS `style="..."` inheritance (`fill`, `fill-opacity`,
 *   `fill-rule`, `stroke`, `stroke-width`, `stroke-opacity`, `stroke-linecap`, `stroke-linejoin`,
 *   `stroke-miterlimit`, `stroke-dasharray`, `stroke-dashoffset`, `opacity`, `display`, `visibility`)
 * - Full SVG 2D transform chains (`matrix`, `translate`, `scale`, `rotate`, `skewX`, `skewY`)
 * - Linear & radial gradients with `href`/`xlink:href` inheritance, `gradientUnits`, `gradientTransform`
 * - Exact `#rgb/#rrggbb/#rrggbbaa`, `rgb()`, `rgba()`, and CSS named colors
 */

import type {
  Affine2D,
  BoundingBox,
  ColorRGBA,
  Contour,
  GradientSpec,
  QuadraticCurve,
  StrokeCap,
  StrokeJoin,
} from '../core/types';
import { identityAffine2D, multiplyAffine2D, quadAxisBounds } from '../core/math';
import { makeEllipseContour, makeRectContour, parseSVGPath } from './svgPath';

export interface SvgFillStyle {
  color: ColorRGBA;
  evenOdd: boolean;
  gradient?: SvgGradientDef;
}

export interface SvgStrokeStyle {
  color: ColorRGBA;
  gradient?: SvgGradientDef;
  width: number;
  cap: StrokeCap;
  join: StrokeJoin;
  miterLimit: number;
  dashArray?: number[];
  dashOffset: number;
}

export interface SvgGradientStop {
  offset: number;
  color: ColorRGBA;
}

export interface SvgGradientDef {
  kind: 'linear' | 'radial';
  objectBoundingBox: boolean;
  transform: Affine2D;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  cx: number;
  cy: number;
  r: number;
  stops: SvgGradientStop[];
  href?: string;
}

export interface SvgDrawnGeometry {
  contours: Contour[];
  closedFlags: boolean[];
  localBounds: BoundingBox;
  worldTransform: Affine2D;
  fill: SvgFillStyle | null;
  stroke: SvgStrokeStyle | null;
}

export interface ParsedSvgDocument {
  canvasBounds: BoundingBox;
  geometries: SvgDrawnGeometry[];
}

interface XmlNode {
  tag: string;
  attrs: Record<string, string>;
  children: XmlNode[];
}

// Essential CSS named colors (extended standard SVG 1.1 palette)
const NAMED_COLORS: Record<string, string> = {
  aliceblue: '#f0f8ff', antiquewhite: '#faebd7', aqua: '#00ffff', aquamarine: '#7fffd4',
  azure: '#f0ffff', beige: '#f5f5dc', bisque: '#ffe4c4', black: '#000000',
  blanchedalmond: '#ffebcd', blue: '#0000ff', blueviolet: '#8a2be2', brown: '#a52a2a',
  burlywood: '#deb887', cadetblue: '#5f9ea0', chartreuse: '#7fff00', chocolate: '#d2691e',
  coral: '#ff7f50', cornflowerblue: '#6495ed', cornsilk: '#fff8dc', crimson: '#dc143c',
  cyan: '#00ffff', darkblue: '#00008b', darkcyan: '#008b8b', darkgoldenrod: '#b8860b',
  darkgray: '#a9a9a9', darkgreen: '#006400', darkgrey: '#a9a9a9', darkkhaki: '#bdb76b',
  darkmagenta: '#8b008b', darkolivegreen: '#556b2f', darkorange: '#ff8c00', darkorchid: '#9932cc',
  darkred: '#8b0000', darksalmon: '#e9967a', darkseagreen: '#8fbc8f', darkslateblue: '#483d8b',
  darkslategray: '#2f4f4f', darkslategrey: '#2f4f4f', darkturquoise: '#00ced1', darkviolet: '#9400d3',
  deeppink: '#ff1493', deepskyblue: '#00bfff', dimgray: '#696969', dimgrey: '#696969',
  dodgerblue: '#1e90ff', firebrick: '#b22222', floralwhite: '#fffaf0', forestgreen: '#228b22',
  fuchsia: '#ff00ff', gainsboro: '#dcdcdc', ghostwhite: '#f8f8ff', gold: '#ffd700',
  goldenrod: '#daa520', gray: '#808080', green: '#008000', greenyellow: '#adff2f',
  grey: '#808080', honeydew: '#f0fff0', hotpink: '#ff69b4', indianred: '#cd5c5c',
  indigo: '#4b0082', ivory: '#fffff0', khaki: '#f0e68c', lavender: '#e6e6fa',
  lavenderblush: '#fff0f5', lawngreen: '#7cfc00', lemonchiffon: '#fffacd', lightblue: '#add8e6',
  lightcoral: '#f08080', lightcyan: '#e0ffff', lightgoldenrodyellow: '#fafad2', lightgray: '#d3d3d3',
  lightgreen: '#90ee90', lightgrey: '#d3d3d3', lightpink: '#ffb6c1', lightsalmon: '#ffa07a',
  lightseagreen: '#20b2aa', lightskyblue: '#87cefa', lightslategray: '#778899', lightsteelblue: '#b0c4de',
  lightyellow: '#ffffe0', lime: '#00ff00', limegreen: '#32cd32', linen: '#faf0e6',
  magenta: '#ff00ff', maroon: '#800000', mediumaquamarine: '#66cdaa', mediumblue: '#0000cd',
  mediumorchid: '#ba55d3', mediumpurple: '#9370db', mediumseagreen: '#3cb371', mediumslateblue: '#7b68ee',
  mediumspringgreen: '#00fa9a', mediumturquoise: '#48d1cc', mediumvioletred: '#c71585', midnightblue: '#191970',
  mintcream: '#f5fffa', mistyrose: '#ffe4e1', moccasin: '#ffe4b5', navajowhite: '#ffdead',
  navy: '#000080', oldlace: '#fdf5e6', olive: '#808000', olivedrab: '#6b8e23',
  orange: '#ffa500', orangered: '#ff4500', orchid: '#da70d6', palegoldenrod: '#eee8aa',
  palegreen: '#98fb98', paleturquoise: '#afeeee', palevioletred: '#db7093', papayawhip: '#ffefd5',
  peachpuff: '#ffdab9', peru: '#cd853f', pink: '#ffc0cb', plum: '#dda0dd',
  powderblue: '#b0e0e6', purple: '#800080', rebeccapurple: '#663399', red: '#ff0000',
  rosybrown: '#bc8f8f', royalblue: '#4169e1', saddlebrown: '#8b4513', salmon: '#fa8072',
  sandybrown: '#f4a460', seagreen: '#2e8b57', seashell: '#fff5ee', sienna: '#a0522d',
  silver: '#c0c0c0', skyblue: '#87ceeb', slateblue: '#6a5acd', slategray: '#708090',
  slategrey: '#708090', snow: '#fffafa', springgreen: '#00ff7f', steelblue: '#4682b4',
  tan: '#d2b48c', teal: '#008080', thistle: '#d8bfd8', tomato: '#ff6347',
  turquoise: '#40e0d0', violet: '#ee82ee', wheat: '#f5deb3', white: '#ffffff',
  whitesmoke: '#f5f5f5', yellow: '#ffff00', yellowgreen: '#9acd32',
};

function parseXml(xml: string): XmlNode | null {
  const root: XmlNode = { tag: '__root__', attrs: {}, children: [] };
  const stack: XmlNode[] = [root];
  let i = 0;
  const n = xml.length;

  while (i < n) {
    const lt = xml.indexOf('<', i);
    if (lt < 0) break;
    i = lt + 1;
    if (i >= n) break;

    // Skip comments, processing instructions, CDATA, DOCTYPE
    if (xml.startsWith('!--', i)) {
      const end = xml.indexOf('-->', i + 3);
      i = end < 0 ? n : end + 3;
      continue;
    }
    if (xml.startsWith('![CDATA[', i)) {
      const end = xml.indexOf(']]>', i + 8);
      i = end < 0 ? n : end + 3;
      continue;
    }
    if (xml[i] === '?' || xml[i] === '!') {
      const gt = xml.indexOf('>', i);
      i = gt < 0 ? n : gt + 1;
      continue;
    }

    // Closing tag
    if (xml[i] === '/') {
      const gt = xml.indexOf('>', i);
      const rawClose = xml.slice(i + 1, gt < 0 ? n : gt).trim();
      const closeColon = rawClose.indexOf(':');
      const closeTag = (closeColon >= 0 ? rawClose.slice(closeColon + 1) : rawClose).toLowerCase();
      for (let s = stack.length - 1; s >= 1; s--) {
        if (stack[s].tag === closeTag) {
          stack.length = s;
          break;
        }
      }
      i = gt < 0 ? n : gt + 1;
      continue;
    }

    // Opening tag name
    let nameEnd = i;
    while (nameEnd < n && !/[\s/>]/.test(xml[nameEnd])) nameEnd++;
    const rawTag = xml.slice(i, nameEnd);
    const colon = rawTag.indexOf(':');
    const tag = (colon >= 0 ? rawTag.slice(colon + 1) : rawTag).toLowerCase();
    i = nameEnd;

    const attrs: Record<string, string> = {};
    let selfClosing = false;

    while (i < n) {
      while (i < n && /\s/.test(xml[i])) i++;
      if (i >= n) break;
      if (xml[i] === '>') { i++; break; }
      if (xml[i] === '/' && xml[i + 1] === '>') {
        selfClosing = true;
        i += 2;
        break;
      }

      let aEnd = i;
      while (aEnd < n && !/[\s=/>]/.test(xml[aEnd])) aEnd++;
      if (aEnd === i) {
        // Guard against stray '/' or '=' characters so attribute scanning always advances
        i++;
        continue;
      }
      const aName = xml.slice(i, aEnd).toLowerCase();
      i = aEnd;
      while (i < n && /\s/.test(xml[i])) i++;
      let aVal = '';
      if (xml[i] === '=') {
        i++;
        while (i < n && /\s/.test(xml[i])) i++;
        if (xml[i] === '"' || xml[i] === "'") {
          const q = xml[i++];
          const vEnd = xml.indexOf(q, i);
          aVal = xml.slice(i, vEnd < 0 ? n : vEnd);
          i = vEnd < 0 ? n : vEnd + 1;
        } else {
          let vEnd = i;
          while (vEnd < n && !/[\s/>]/.test(xml[vEnd])) vEnd++;
          aVal = xml.slice(i, vEnd);
          i = vEnd;
        }
      }
      if (aName) attrs[aName] = aVal.trim();
    }

    const node: XmlNode = { tag, attrs, children: [] };
    stack[stack.length - 1].children.push(node);
    if (!selfClosing) {
      if (tag === 'script' || tag === 'style') {
        // Raw text elements may contain unescaped '<' or '>' (JS comparisons, CSS child combinators)
        const closeRe = new RegExp(`<\\/\\s*(?:[\\w-]+:)?${tag}\\s*>`, 'ig');
        closeRe.lastIndex = i;
        const m = closeRe.exec(xml);
        i = m ? m.index + m[0].length : n;
      } else {
        stack.push(node);
      }
    }
  }

  return root.children.find((c) => c.tag === 'svg') ?? root.children[0] ?? null;
}

function parseOpacity(raw: string | undefined, fallback = 1): number {
  if (raw === undefined) return fallback;
  const s = raw.trim();
  if (!s) return fallback;
  const v = s.endsWith('%') ? parseFloat(s) / 100 : parseFloat(s);
  return Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : fallback;
}

function hslToRgb(hDeg: number, s: number, l: number): [number, number, number] {
  const h = (((hDeg % 360) + 360) % 360) / 360;
  const sc = Math.max(0, Math.min(1, s));
  const lc = Math.max(0, Math.min(1, l));
  if (sc === 0) return [lc, lc, lc];
  const q = lc < 0.5 ? lc * (1 + sc) : lc + sc - lc * sc;
  const p = 2 * lc - q;
  const hue2rgb = (t: number): number => {
    let tt = t;
    if (tt < 0) tt += 1;
    if (tt > 1) tt -= 1;
    if (tt < 1 / 6) return p + (q - p) * 6 * tt;
    if (tt < 1 / 2) return q;
    if (tt < 2 / 3) return p + (q - p) * (2 / 3 - tt) * 6;
    return p;
  };
  return [hue2rgb(h + 1 / 3), hue2rgb(h), hue2rgb(h - 1 / 3)];
}

function parseColorStr(raw: string | undefined, currentColor?: ColorRGBA): ColorRGBA | null {
  if (!raw) return null;
  const s = raw.trim().toLowerCase();
  if (s === 'none' || s === 'transparent') return null;
  if (s === 'currentcolor') {
    return currentColor ? { ...currentColor } : { r: 0, g: 0, b: 0, a: 1 };
  }
  if (NAMED_COLORS[s]) return parseColorStr(NAMED_COLORS[s]);

  if (s.startsWith('#')) {
    const h = s.slice(1);
    if (!/^[0-9a-f]+$/.test(h)) return null;
    if (h.length === 3) {
      return {
        r: parseInt(h[0] + h[0], 16) / 255,
        g: parseInt(h[1] + h[1], 16) / 255,
        b: parseInt(h[2] + h[2], 16) / 255,
        a: 1,
      };
    }
    if (h.length === 4) {
      return {
        r: parseInt(h[0] + h[0], 16) / 255,
        g: parseInt(h[1] + h[1], 16) / 255,
        b: parseInt(h[2] + h[2], 16) / 255,
        a: parseInt(h[3] + h[3], 16) / 255,
      };
    }
    if (h.length === 6) {
      return {
        r: parseInt(h.slice(0, 2), 16) / 255,
        g: parseInt(h.slice(2, 4), 16) / 255,
        b: parseInt(h.slice(4, 6), 16) / 255,
        a: 1,
      };
    }
    if (h.length === 8) {
      return {
        r: parseInt(h.slice(0, 2), 16) / 255,
        g: parseInt(h.slice(2, 4), 16) / 255,
        b: parseInt(h.slice(4, 6), 16) / 255,
        a: parseInt(h.slice(6, 8), 16) / 255,
      };
    }
    return null;
  }

  const rgbMatch = s.match(/^rgba?\(([^)]+)\)$/);
  if (rgbMatch) {
    const parts = rgbMatch[1].split(/[\s,/]+/).filter(Boolean);
    const parseCh = (v: string): number =>
      v.endsWith('%') ? parseFloat(v) / 100 : parseFloat(v) / 255;
    if (parts.length >= 3) {
      const r = parseCh(parts[0]);
      const g = parseCh(parts[1]);
      const b = parseCh(parts[2]);
      if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) return null;
      return {
        r: Math.max(0, Math.min(1, r)),
        g: Math.max(0, Math.min(1, g)),
        b: Math.max(0, Math.min(1, b)),
        a: parts.length >= 4 ? parseOpacity(parts[3], 1) : 1,
      };
    }
  }

  const hslMatch = s.match(/^hsla?\(([^)]+)\)$/);
  if (hslMatch) {
    const parts = hslMatch[1].split(/[\s,/]+/).filter(Boolean);
    if (parts.length >= 3) {
      const rawH = parts[0];
      let hDeg = parseFloat(rawH);
      if (rawH.endsWith('rad')) hDeg = (hDeg * 180) / Math.PI;
      else if (rawH.endsWith('grad')) hDeg = hDeg * 0.9;
      else if (rawH.endsWith('turn')) hDeg = hDeg * 360;
      const sat = parts[1].endsWith('%') ? parseFloat(parts[1]) / 100 : parseFloat(parts[1]);
      const lig = parts[2].endsWith('%') ? parseFloat(parts[2]) / 100 : parseFloat(parts[2]);
      if (!Number.isFinite(hDeg) || !Number.isFinite(sat) || !Number.isFinite(lig)) return null;
      const [r, g, b] = hslToRgb(hDeg, sat, lig);
      return {
        r,
        g,
        b,
        a: parts.length >= 4 ? parseOpacity(parts[3], 1) : 1,
      };
    }
  }
  return null;
}

function parseLength(raw: string | undefined, fallback = 0, percentRef = 1): number {
  if (!raw) return fallback;
  const s = raw.trim();
  if (s.endsWith('%')) {
    const v = parseFloat(s);
    return Number.isFinite(v) ? (v / 100) * percentRef : fallback;
  }
  const v = parseFloat(s);
  return Number.isFinite(v) ? v : fallback;
}

function parseTransform(raw: string | undefined): Affine2D {
  let m = identityAffine2D();
  if (!raw) return m;
  const re = /([a-zA-Z]+)\s*\(([^)]*)\)/g;
  let match: RegExpExecArray | null;
  while ((match = re.exec(raw)) !== null) {
    const fn = match[1].toLowerCase();
    const numMatches = match[2].match(/[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g);
    const nums = numMatches ? numMatches.map(parseFloat) : [];
    let t: Affine2D = identityAffine2D();
    if (fn === 'matrix' && nums.length >= 6) {
      t = { m00: nums[0], m10: nums[1], m01: nums[2], m11: nums[3], tx: nums[4], ty: nums[5] };
    } else if (fn === 'translate' && nums.length >= 1) {
      t = { m00: 1, m01: 0, m10: 0, m11: 1, tx: nums[0], ty: nums[1] ?? 0 };
    } else if (fn === 'scale' && nums.length >= 1) {
      const sx = nums[0];
      const sy = nums.length >= 2 ? nums[1] : sx;
      t = { m00: sx, m01: 0, m10: 0, m11: sy, tx: 0, ty: 0 };
    } else if (fn === 'rotate' && nums.length >= 1) {
      const rad = (nums[0] * Math.PI) / 180;
      const c = Math.cos(rad);
      const s = Math.sin(rad);
      const rot: Affine2D = { m00: c, m01: -s, m10: s, m11: c, tx: 0, ty: 0 };
      if (nums.length >= 3) {
        const cx = nums[1], cy = nums[2];
        t = multiplyAffine2D(
          { m00: 1, m01: 0, m10: 0, m11: 1, tx: cx, ty: cy },
          multiplyAffine2D(rot, { m00: 1, m01: 0, m10: 0, m11: 1, tx: -cx, ty: -cy })
        );
      } else {
        t = rot;
      }
    } else if (fn === 'skewx' && nums.length >= 1) {
      t = { m00: 1, m01: Math.tan((nums[0] * Math.PI) / 180), m10: 0, m11: 1, tx: 0, ty: 0 };
    } else if (fn === 'skewy' && nums.length >= 1) {
      t = { m00: 1, m01: 0, m10: Math.tan((nums[0] * Math.PI) / 180), m11: 1, tx: 0, ty: 0 };
    }
    m = multiplyAffine2D(m, t);
  }
  return m;
}

function parseStyleMap(node: XmlNode): Record<string, string> {
  const out: Record<string, string> = { ...node.attrs };
  if (node.attrs.style) {
    for (const part of node.attrs.style.split(';')) {
      const colon = part.indexOf(':');
      if (colon < 0) continue;
      const k = part.slice(0, colon).trim().toLowerCase();
      const v = part.slice(colon + 1).trim();
      if (k) out[k] = v;
    }
  }
  return out;
}

function parsePointsList(raw: string | undefined): Array<[number, number]> {
  if (!raw) return [];
  const nums = raw.match(/[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g);
  if (!nums) return [];
  const pts: Array<[number, number]> = [];
  for (let i = 0; i + 1 < nums.length; i += 2) {
    pts.push([parseFloat(nums[i]), parseFloat(nums[i + 1])]);
  }
  return pts;
}

interface InheritedState {
  color: ColorRGBA;
  fillRaw: string;
  fillOpacity: number;
  fillRule: 'nonzero' | 'evenodd';
  strokeRaw: string;
  strokeWidth: number;
  strokeOpacity: number;
  strokeCap: StrokeCap;
  strokeJoin: StrokeJoin;
  strokeMiter: number;
  strokeDash?: number[];
  strokeDashOffset: number;
  opacity: number;
}

function parseUrlId(raw: string): string | null {
  const m = raw.match(/url\(\s*['"]?#([^)'"]+)['"]?\s*\)/i);
  return m ? m[1] : null;
}

function contoursBounds(contours: Contour[]): BoundingBox {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const c of contours) {
    for (const q of c.curves) {
      const [bx0, bx1] = q.isLine
        ? [Math.min(q.x1, q.x3), Math.max(q.x1, q.x3)]
        : quadAxisBounds(q.x1, q.x2, q.x3);
      const [by0, by1] = q.isLine
        ? [Math.min(q.y1, q.y3), Math.max(q.y1, q.y3)]
        : quadAxisBounds(q.y1, q.y2, q.y3);
      if (bx0 < minX) minX = bx0;
      if (bx1 > maxX) maxX = bx1;
      if (by0 < minY) minY = by0;
      if (by1 > maxY) maxY = by1;
    }
  }
  return Number.isFinite(minX)
    ? { minX, minY, maxX, maxY }
    : { minX: 0, minY: 0, maxX: 0, maxY: 0 };
}

/**
 * Parse an SVG XML document into flat world-transformed geometry items with resolved styles & gradients.
 */
export function parseSvgDocument(svgXml: string): ParsedSvgDocument {
  const root = parseXml(svgXml);
  if (!root) {
    return { canvasBounds: { minX: 0, minY: 0, maxX: 0, maxY: 0 }, geometries: [] };
  }

  // Determine exact canvasBounds (`width`/`height` if numeric non-percentage, else `viewBox`, matching slugicon.exe)
  let vbMinX = 0, vbMinY = 0, vbW = 0, vbH = 0;
  if (root.attrs.viewbox) {
    const vbMatches = root.attrs.viewbox.match(/[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g);
    const nums = vbMatches ? vbMatches.map(parseFloat) : [];
    if (nums.length >= 4 && nums.every(Number.isFinite)) {
      [vbMinX, vbMinY, vbW, vbH] = nums;
    }
  }
  const hasFixedW = root.attrs.width && !root.attrs.width.includes('%') && parseFloat(root.attrs.width) > 0;
  const hasFixedH = root.attrs.height && !root.attrs.height.includes('%') && parseFloat(root.attrs.height) > 0;
  const cX = hasFixedW ? parseLength(root.attrs.x, 0) : vbMinX;
  const cY = hasFixedH ? parseLength(root.attrs.y, 0) : vbMinY;
  const cW = hasFixedW ? parseFloat(root.attrs.width) : vbW;
  const cH = hasFixedH ? parseFloat(root.attrs.height) : vbH;
  const canvasBounds: BoundingBox = { minX: cX, minY: cY, maxX: cX + cW, maxY: cY + cH };

  // Pass 1: Index `<defs>`, `<linearGradient>`, `<radialGradient>`, and all `id="..."` elements
  const defsById = new Map<string, XmlNode>();
  interface RawGradientEntry {
    kind: 'linear' | 'radial';
    gradientUnitsRaw?: string;
    gradientTransformRaw?: string;
    x1Raw?: string;
    y1Raw?: string;
    x2Raw?: string;
    y2Raw?: string;
    cxRaw?: string;
    cyRaw?: string;
    rRaw?: string;
    stops: SvgGradientStop[];
    href?: string;
  }
  const rawGradients = new Map<string, RawGradientEntry>();

  const indexTree = (node: XmlNode) => {
    if (node.attrs.id) defsById.set(node.attrs.id, node);
    if (node.tag === 'lineargradient' || node.tag === 'radialgradient') {
      const id = node.attrs.id;
      if (id) {
        const isLinear = node.tag === 'lineargradient';
        const stops: SvgGradientStop[] = [];
        for (const ch of node.children) {
          if (ch.tag !== 'stop') continue;
          const st = parseStyleMap(ch);
          const col = parseColorStr(st['stop-color'] ?? '#000000') ?? { r: 0, g: 0, b: 0, a: 1 };
          const op = parseOpacity(st['stop-opacity'], 1);
          const offset = Math.max(0, Math.min(1, parseLength(st.offset, 0, 1)));
          stops.push({
            offset,
            color: { r: col.r, g: col.g, b: col.b, a: col.a * op },
          });
        }
        // Per SVG spec, stop offsets are monotonic non-decreasing (clamp each stop >= previous)
        let prevOff = 0;
        for (let i = 0; i < stops.length; i++) {
          if (stops[i].offset < prevOff) stops[i].offset = prevOff;
          else prevOff = stops[i].offset;
        }
        const hrefRaw = node.attrs.href ?? node.attrs['xlink:href'];
        rawGradients.set(id, {
          kind: isLinear ? 'linear' : 'radial',
          gradientUnitsRaw: node.attrs.gradientunits,
          gradientTransformRaw: node.attrs.gradienttransform,
          x1Raw: node.attrs.x1,
          y1Raw: node.attrs.y1,
          x2Raw: node.attrs.x2,
          y2Raw: node.attrs.y2,
          cxRaw: node.attrs.cx,
          cyRaw: node.attrs.cy,
          rRaw: node.attrs.r,
          stops,
          href: hrefRaw?.startsWith('#') ? hrefRaw.slice(1) : undefined,
        });
      }
    }
    for (const ch of node.children) indexTree(ch);
  };
  indexTree(root);

  // Resolve gradient `href` inheritance (inherits omitted geometry attributes, transform, units, and stops per SVG spec)
  const resolvedGradients = new Map<string, SvgGradientDef>();
  const resolveRawEntry = (id: string, depth = 0): RawGradientEntry | undefined => {
    if (depth > 8) return undefined;
    const g = rawGradients.get(id);
    if (!g) return undefined;
    if (!g.href) return g;
    const parent = resolveRawEntry(g.href, depth + 1);
    if (!parent) return g;
    return {
      kind: g.kind,
      gradientUnitsRaw: g.gradientUnitsRaw ?? parent.gradientUnitsRaw,
      gradientTransformRaw: g.gradientTransformRaw ?? parent.gradientTransformRaw,
      x1Raw: g.x1Raw ?? parent.x1Raw,
      y1Raw: g.y1Raw ?? parent.y1Raw,
      x2Raw: g.x2Raw ?? parent.x2Raw,
      y2Raw: g.y2Raw ?? parent.y2Raw,
      cxRaw: g.cxRaw ?? parent.cxRaw,
      cyRaw: g.cyRaw ?? parent.cyRaw,
      rRaw: g.rRaw ?? parent.rRaw,
      stops: g.stops.length > 0 ? g.stops : parent.stops,
      href: g.href,
    };
  };

  const resolveGradient = (id: string): SvgGradientDef | undefined => {
    const cached = resolvedGradients.get(id);
    if (cached) return cached;
    const merged = resolveRawEntry(id, 0);
    if (!merged) return undefined;
    const objectBoundingBox = (merged.gradientUnitsRaw ?? 'objectBoundingBox').toLowerCase() !== 'userspaceonuse';
    const refX = objectBoundingBox ? 1 : (cW || 1);
    const refY = objectBoundingBox ? 1 : (cH || 1);
    const def: SvgGradientDef = {
      kind: merged.kind,
      objectBoundingBox,
      transform: parseTransform(merged.gradientTransformRaw),
      x1: parseLength(merged.x1Raw, 0, refX),
      y1: parseLength(merged.y1Raw, 0, refY),
      x2: parseLength(merged.x2Raw, objectBoundingBox ? 1 : refX, refX),
      y2: parseLength(merged.y2Raw, 0, refY),
      cx: parseLength(merged.cxRaw, objectBoundingBox ? 0.5 : refX * 0.5, refX),
      cy: parseLength(merged.cyRaw, objectBoundingBox ? 0.5 : refY * 0.5, refY),
      r: parseLength(merged.rRaw, objectBoundingBox ? 0.5 : refX * 0.5, refX),
      stops: merged.stops,
      href: merged.href,
    };
    resolvedGradients.set(id, def);
    return def;
  };

  // Pass 2: Walk renderable tree accumulating transforms & inherited styles
  const geometries: SvgDrawnGeometry[] = [];
  const defaultState: InheritedState = {
    color: { r: 0, g: 0, b: 0, a: 1 },
    fillRaw: '#000000',
    fillOpacity: 1,
    fillRule: 'nonzero',
    strokeRaw: 'none',
    strokeWidth: 1,
    strokeOpacity: 1,
    strokeCap: 'flat',
    strokeJoin: 'miter',
    strokeMiter: 4.0,
    strokeDashOffset: 0,
    opacity: 1,
  };

  const walk = (node: XmlNode, parentXform: Affine2D, parentState: InheritedState, depth = 0, fromUse = false) => {
    if (depth > 32) return;
    if (
      node.tag === 'defs' ||
      node.tag === 'lineargradient' ||
      node.tag === 'radialgradient' ||
      node.tag === 'title' ||
      node.tag === 'desc' ||
      node.tag === 'metadata' ||
      node.tag === 'style' ||
      node.tag === 'script' ||
      node.tag === 'clippath' ||
      node.tag === 'mask' ||
      (node.tag === 'symbol' && !fromUse)
    ) {
      return;
    }

    const st = parseStyleMap(node);
    if (st.display === 'none' || st.visibility === 'hidden') return;

    const localXform = parseTransform(st.transform);
    let xform = multiplyAffine2D(parentXform, localXform);

    // Handle root `<svg>` viewBox -> width/height mapping if both present and different
    if (node === root && hasFixedW && hasFixedH && vbW > 0 && vbH > 0) {
      const sx = cW / vbW;
      const sy = cH / vbH;
      xform = multiplyAffine2D(xform, {
        m00: sx, m01: 0, m10: 0, m11: sy,
        tx: cX - vbMinX * sx, ty: cY - vbMinY * sy,
      });
    }

    const nodeColor = st.color !== undefined
      ? (parseColorStr(st.color, parentState.color) ?? parentState.color)
      : parentState.color;
    const nodeOpacity = parseOpacity(st.opacity, 1);
    const dashMatches = st['stroke-dasharray'] !== undefined && st['stroke-dasharray'].toLowerCase() !== 'none'
      ? st['stroke-dasharray'].match(/[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g)
      : null;
    const state: InheritedState = {
      color: nodeColor,
      fillRaw: st.fill !== undefined ? st.fill : parentState.fillRaw,
      fillOpacity: st['fill-opacity'] !== undefined ? parseOpacity(st['fill-opacity'], parentState.fillOpacity) : parentState.fillOpacity,
      fillRule: st['fill-rule'] !== undefined
        ? (st['fill-rule'].toLowerCase() === 'evenodd' ? 'evenodd' : 'nonzero')
        : parentState.fillRule,
      strokeRaw: st.stroke !== undefined ? st.stroke : parentState.strokeRaw,
      strokeWidth: st['stroke-width'] !== undefined ? parseLength(st['stroke-width'], 1) : parentState.strokeWidth,
      strokeOpacity: st['stroke-opacity'] !== undefined ? parseOpacity(st['stroke-opacity'], parentState.strokeOpacity) : parentState.strokeOpacity,
      strokeCap: st['stroke-linecap'] !== undefined
        ? (st['stroke-linecap'].toLowerCase() === 'round'
            ? 'round'
            : st['stroke-linecap'].toLowerCase() === 'square'
              ? 'square'
              : st['stroke-linecap'].toLowerCase() === 'triangle'
                ? 'triangle'
                : 'flat')
        : parentState.strokeCap,
      strokeJoin: st['stroke-linejoin'] !== undefined
        ? (st['stroke-linejoin'].toLowerCase() === 'round'
            ? 'round'
            : st['stroke-linejoin'].toLowerCase() === 'bevel'
              ? 'bevel'
              : 'miter')
        : parentState.strokeJoin,
      strokeMiter: st['stroke-miterlimit'] !== undefined ? Math.max(1, parseFloat(st['stroke-miterlimit'])) : parentState.strokeMiter,
      strokeDash: st['stroke-dasharray'] !== undefined
        ? (st['stroke-dasharray'].toLowerCase() === 'none'
            ? undefined
            : (dashMatches ? dashMatches.map(parseFloat).filter((v) => Number.isFinite(v) && v >= 0) : undefined))
        : parentState.strokeDash,
      strokeDashOffset: st['stroke-dashoffset'] !== undefined ? parseLength(st['stroke-dashoffset'], 0) : parentState.strokeDashOffset,
      opacity: parentState.opacity * nodeOpacity,
    };

    if (node.tag === 'use') {
      const hrefRaw = node.attrs.href ?? node.attrs['xlink:href'];
      const refId = hrefRaw?.startsWith('#') ? hrefRaw.slice(1) : undefined;
      const target = refId ? defsById.get(refId) : undefined;
      if (target) {
        const ux = parseLength(node.attrs.x, 0);
        const uy = parseLength(node.attrs.y, 0);
        const useXform = multiplyAffine2D(xform, { m00: 1, m01: 0, m10: 0, m11: 1, tx: ux, ty: uy });
        walk(target, useXform, state, depth + 1, true);
      }
      return;
    }

    let contours: Contour[] | null = null;
    let closedFlags: boolean[] = [];

    if (node.tag === 'path' && node.attrs.d) {
      const parsed = parseSVGPath(node.attrs.d);
      contours = parsed.contours;
      closedFlags = parsed.closedFlags;
    } else if (node.tag === 'rect') {
      const rx0 = parseLength(node.attrs.x, 0);
      const ry0 = parseLength(node.attrs.y, 0);
      const rw = parseLength(node.attrs.width, 0);
      const rh = parseLength(node.attrs.height, 0);
      if (rw > 0 && rh > 0) {
        let rx = parseLength(node.attrs.rx, -1);
        let ry = parseLength(node.attrs.ry, -1);
        if (rx < 0 && ry < 0) { rx = 0; ry = 0; }
        else if (rx < 0) rx = ry;
        else if (ry < 0) ry = rx;
        contours = [makeRectContour(rx0, ry0, rw, rh, rx, ry)];
        closedFlags = [true];
      }
    } else if (node.tag === 'circle') {
      const cx = parseLength(node.attrs.cx, 0);
      const cy = parseLength(node.attrs.cy, 0);
      const r = parseLength(node.attrs.r, 0);
      if (r > 0) {
        contours = [makeEllipseContour(cx, cy, r, r)];
        closedFlags = [true];
      }
    } else if (node.tag === 'ellipse') {
      const cx = parseLength(node.attrs.cx, 0);
      const cy = parseLength(node.attrs.cy, 0);
      const rx = parseLength(node.attrs.rx, 0);
      const ry = parseLength(node.attrs.ry, 0);
      if (rx > 0 && ry > 0) {
        contours = [makeEllipseContour(cx, cy, rx, ry)];
        closedFlags = [true];
      }
    } else if (node.tag === 'line') {
      const x1 = parseLength(node.attrs.x1, 0);
      const y1 = parseLength(node.attrs.y1, 0);
      const x2 = parseLength(node.attrs.x2, 0);
      const y2 = parseLength(node.attrs.y2, 0);
      if (Math.hypot(x2 - x1, y2 - y1) > 1e-7) {
        contours = [{ curves: [{ x1, y1, x2, y2, x3: x2, y3: y2, isLine: true }] }];
        closedFlags = [false];
      }
    } else if (node.tag === 'polyline' || node.tag === 'polygon') {
      const pts = parsePointsList(node.attrs.points);
      if (pts.length >= 2) {
        const curves: QuadraticCurve[] = [];
        for (let k = 0; k < pts.length - 1; k++) {
          const [x1, y1] = pts[k];
          const [x2, y2] = pts[k + 1];
          if (Math.hypot(x2 - x1, y2 - y1) > 1e-7) {
            curves.push({ x1, y1, x2, y2, x3: x2, y3: y2, isLine: true });
          }
        }
        const isClosed = node.tag === 'polygon';
        if (isClosed && pts.length >= 3) {
          const [lx, ly] = pts[pts.length - 1];
          const [fx, fy] = pts[0];
          if (Math.hypot(fx - lx, fy - ly) > 1e-7) {
            curves.push({ x1: lx, y1: ly, x2: fx, y2: fy, x3: fx, y3: fy, isLine: true });
          }
        }
        if (curves.length > 0) {
          contours = [{ curves }];
          closedFlags = [isClosed];
        }
      }
    }

    if (contours && contours.length > 0) {
      // Resolve fill (`<line>` has zero interior area per SVG spec and is never fillable)
      let fill: SvgFillStyle | null = null;
      if (node.tag !== 'line') {
        const gradId = parseUrlId(state.fillRaw);
        if (gradId) {
          const gDef = resolveGradient(gradId);
          if (gDef && gDef.stops.length > 0) {
            fill = {
              color: { r: 1, g: 1, b: 1, a: state.fillOpacity * state.opacity },
              evenOdd: state.fillRule === 'evenodd',
              gradient: gDef,
            };
          }
        } else {
          const fc = parseColorStr(state.fillRaw, state.color);
          if (fc && fc.a * state.fillOpacity * state.opacity > 0) {
            fill = {
              color: { r: fc.r, g: fc.g, b: fc.b, a: fc.a * state.fillOpacity * state.opacity },
              evenOdd: state.fillRule === 'evenodd',
            };
          }
        }
      }

      // Resolve stroke (solid color or `url(#gradient)` painted via stroked outline contours)
      let stroke: SvgStrokeStyle | null = null;
      if (state.strokeWidth > 0 && state.strokeOpacity * state.opacity > 0) {
        const sGradId = parseUrlId(state.strokeRaw);
        if (sGradId) {
          const gDef = resolveGradient(sGradId);
          if (gDef && gDef.stops.length > 0) {
            stroke = {
              color: { r: 1, g: 1, b: 1, a: state.strokeOpacity * state.opacity },
              gradient: gDef,
              width: state.strokeWidth,
              cap: state.strokeCap,
              join: state.strokeJoin,
              miterLimit: state.strokeMiter,
              dashArray: state.strokeDash && state.strokeDash.length > 0 ? state.strokeDash : undefined,
              dashOffset: state.strokeDashOffset,
            };
          }
        } else {
          const sc = parseColorStr(state.strokeRaw, state.color);
          if (sc && sc.a * state.strokeOpacity * state.opacity > 0) {
            stroke = {
              color: { r: sc.r, g: sc.g, b: sc.b, a: sc.a * state.strokeOpacity * state.opacity },
              width: state.strokeWidth,
              cap: state.strokeCap,
              join: state.strokeJoin,
              miterLimit: state.strokeMiter,
              dashArray: state.strokeDash && state.strokeDash.length > 0 ? state.strokeDash : undefined,
              dashOffset: state.strokeDashOffset,
            };
          }
        }
      }

      if (fill || stroke) {
        geometries.push({
          contours,
          closedFlags,
          localBounds: contoursBounds(contours),
          worldTransform: xform,
          fill,
          stroke,
        });
      }
    }

    for (const ch of node.children) {
      walk(ch, xform, state, depth + 1);
    }
  };

  walk(root, identityAffine2D(), defaultState, 0);
  return { canvasBounds, geometries };
}

/**
 * Resolve an `SvgGradientDef` into normalized `[0, 1]` geometry space for `SlugTextureAtlasBuilder`.
 */
export function resolveSvgGradientToNorm(
  grad: SvgGradientDef,
  localBounds: BoundingBox,
  worldTransform: Affine2D,
  normInvScale: number,
  normOffX: number,
  normOffY: number
): GradientSpec {
  // Effective transform from gradient definition space -> world space
  let M = multiplyAffine2D(worldTransform, grad.transform);
  if (grad.objectBoundingBox) {
    const bw = localBounds.maxX - localBounds.minX || 1;
    const bh = localBounds.maxY - localBounds.minY || 1;
    const bboxMat: Affine2D = {
      m00: bw, m01: 0, m10: 0, m11: bh,
      tx: localBounds.minX, ty: localBounds.minY,
    };
    M = multiplyAffine2D(worldTransform, multiplyAffine2D(bboxMat, grad.transform));
  }

  // Transform to normalized [0, 1] space
  const toNorm = (x: number, y: number): [number, number] => {
    const wx = M.m00 * x + M.m01 * y + M.tx;
    const wy = M.m10 * x + M.m11 * y + M.ty;
    return [wx * normInvScale + normOffX, wy * normInvScale + normOffY];
  };

  // Match slugicon.exe: first stop (0) and last stop (N - 1), honoring their offsets when distinct
  const firstStop = grad.stops[0];
  const lastStop = grad.stops[grad.stops.length - 1];
  const c1 = firstStop?.color ?? { r: 0, g: 0, b: 0, a: 1 };
  const c2 = lastStop?.color ?? c1;
  const o0 = firstStop?.offset ?? 0;
  const o1 = lastStop?.offset ?? 1;

  if (grad.kind === 'linear') {
    const [rawX0, rawY0] = toNorm(grad.x1, grad.y1);
    const [rawX1, rawY1] = toNorm(grad.x2, grad.y2);
    if (grad.stops.length >= 2 && (o0 > 0 || o1 < 1) && o1 - o0 > 1e-6) {
      const dx = rawX1 - rawX0;
      const dy = rawY1 - rawY0;
      return {
        kind: 'linear',
        x0: rawX0 + dx * o0,
        y0: rawY0 + dy * o0,
        x1: rawX0 + dx * o1,
        y1: rawY0 + dy * o1,
        color1: c1,
        color2: c2,
      };
    }
    return { kind: 'linear', x0: rawX0, y0: rawY0, x1: rawX1, y1: rawY1, color1: c1, color2: c2 };
  }

  const [cx, cy] = toNorm(grad.cx, grad.cy);
  const scaleX = Math.hypot(M.m00, M.m10);
  const scaleY = Math.hypot(M.m01, M.m11);
  const rScale = grad.stops.length >= 2 && o0 === 0 && o1 > 1e-6 && o1 < 1 ? o1 : 1;
  const radius = Math.max(grad.r * rScale * Math.max(scaleX, scaleY) * normInvScale, 1e-6);
  return { kind: 'radial', x0: cx, y0: cy, x1: cx + radius, y1: cy, radius, color1: c1, color2: c2 };
}
