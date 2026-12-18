/**
 * Complete SVG Path Parser, Cubic-to-Quadratic Converter, Stroke Tessellator
 * (Flat/Square/Round/Triangle caps, Miter/Bevel/Round joins, arbitrary dashing),
 * and Vector Album Builder (`OpenSlugVectorBuilder`).
 */

import {
  GlyphShaderFlags,
  ShaderFlags,
  type Affine2D,
  type AlbumElement,
  type AlbumMeshRecord,
  type AlbumMeshVertex,
  type BoundingBox,
  type ColorRGBA,
  type Contour,
  type CurveTextureFormat,
  type GradientSpec,
  type QuadraticCurve,
  type SlugAlbumData,
  type SlugShapeData,
  type StrokeStyle,
  type Vec2,
} from '../core/types';
import { SlugTextureAtlasBuilder } from '../core/bandBuilder';
import { convertCubicToQuadratics, identityAffine2D } from '../core/math';
import { compileDirectStrokeMesh } from './directStroke';

const EPS = 1e-6;

/**
 * Convert a cubic Bézier curve (p0, p1, p2, p3) into minimal quadratic Bézier curves using
 * Terathon's exact inflection/apex-splitting G1 cascade (`slugfont.exe`/`slugicon.exe`, tol = 1/1024).
 */
export function cubicToQuadratic(
  x0: number, y0: number,
  x1: number, y1: number,
  x2: number, y2: number,
  x3: number, y3: number,
  tolerance = 1 / 1024,
  out: QuadraticCurve[] = []
): QuadraticCurve[] {
  const quads = convertCubicToQuadratics(x0, y0, x1, y1, x2, y2, x3, y3, tolerance);
  for (let i = 0; i < quads.length; i++) out.push(quads[i]);
  return out;
}

/**
 * Convert an SVG elliptical arc segment to quadratic Bézier curves.
 */
function svgArcToQuadratic(
  x1: number, y1: number,
  rxIn: number, ryIn: number,
  xAxisRotDeg: number,
  largeArcFlag: number,
  sweepFlag: number,
  x2: number, y2: number,
  out: QuadraticCurve[]
): void {
  if (Math.hypot(x2 - x1, y2 - y1) < EPS) return;
  let rx = Math.abs(rxIn);
  let ry = Math.abs(ryIn);
  if (rx < EPS || ry < EPS) {
    out.push({ x1, y1, x2, y2, x3: x2, y3: y2, isLine: true });
    return;
  }

  const phi = (xAxisRotDeg * Math.PI) / 180;
  const cosPhi = Math.cos(phi);
  const sinPhi = Math.sin(phi);

  const dx2 = (x1 - x2) * 0.5;
  const dy2 = (y1 - y2) * 0.5;
  const x1p = cosPhi * dx2 + sinPhi * dy2;
  const y1p = -sinPhi * dx2 + cosPhi * dy2;

  let rxSq = rx * rx;
  let rySq = ry * ry;
  const x1pSq = x1p * x1p;
  const y1pSq = y1p * y1p;

  const lambda = x1pSq / rxSq + y1pSq / rySq;
  if (lambda > 1) {
    const s = Math.sqrt(lambda);
    rx *= s;
    ry *= s;
    rxSq = rx * rx;
    rySq = ry * ry;
  }

  const num = Math.max(0, rxSq * rySq - rxSq * y1pSq - rySq * x1pSq);
  const den = rxSq * y1pSq + rySq * x1pSq;
  const coef = (largeArcFlag === sweepFlag ? -1 : 1) * Math.sqrt(num / Math.max(den, EPS));
  const cxp = coef * ((rx * y1p) / ry);
  const cyp = coef * (-(ry * x1p) / rx);

  const cx = cosPhi * cxp - sinPhi * cyp + (x1 + x2) * 0.5;
  const cy = sinPhi * cxp + cosPhi * cyp + (y1 + y2) * 0.5;

  const vecAngle = (ux: number, uy: number, vx: number, vy: number) => {
    const dot = ux * vx + uy * vy;
    const len = Math.hypot(ux, uy) * Math.hypot(vx, vy) || 1;
    let ang = Math.acos(Math.max(-1, Math.min(1, dot / len)));
    if (ux * vy - uy * vx < 0) ang = -ang;
    return ang;
  };

  const theta1 = vecAngle(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry);
  let dTheta = vecAngle(
    (x1p - cxp) / rx,
    (y1p - cyp) / ry,
    (-x1p - cxp) / rx,
    (-y1p - cyp) / ry
  );
  if (!sweepFlag && dTheta > 0) dTheta -= Math.PI * 2;
  else if (sweepFlag && dTheta < 0) dTheta += Math.PI * 2;

  // Approximate each <= 30° arc segment with an exact tangent quadratic Bézier (matches slugicon.exe 12-arc precision!)
  const segments = Math.max(1, Math.ceil(Math.abs(dTheta) / (Math.PI / 6)));
  const step = dTheta / segments;
  const tanHalf = Math.tan(step * 0.5);

  const mapPt = (a: number): Vec2 => {
    const px = rx * Math.cos(a);
    const py = ry * Math.sin(a);
    return {
      x: cx + cosPhi * px - sinPhi * py,
      y: cy + sinPhi * px + cosPhi * py,
    };
  };

  let prevPt: Vec2 = { x: x1, y: y1 };
  for (let i = 0; i < segments; i++) {
    const a0 = theta1 + i * step;
    const a1 = a0 + step;
    const p0 = prevPt;
    const p2 = i === segments - 1 ? { x: x2, y: y2 } : mapPt(a1);
    const tx0 = -rx * Math.sin(a0);
    const ty0 = ry * Math.cos(a0);
    const cLocalX = rx * Math.cos(a0) + tanHalf * tx0;
    const cLocalY = ry * Math.sin(a0) + tanHalf * ty0;
    const c1x = cx + cosPhi * cLocalX - sinPhi * cLocalY;
    const c1y = cy + sinPhi * cLocalX + cosPhi * cLocalY;
    out.push({ x1: p0.x, y1: p0.y, x2: c1x, y2: c1y, x3: p2.x, y3: p2.y });
    prevPt = p2;
  }
}

export interface ParsedSVGPath {
  contours: Contour[];
  closedFlags: boolean[];
}

/**
 * Prepare contours for a filled Slug shape: per SVG spec, every open subpath is implicitly
 * closed with a straight line segment back to its start point during fill (while strokes stay
 * open), and degenerate single-line open subpaths enclose zero area and are omitted.
 */
export function closeContoursForFill(contours: Contour[]): Contour[] {
  const out: Contour[] = [];
  for (const c of contours) {
    const curves = c.curves;
    if (curves.length === 0) continue;
    const first = curves[0];
    const last = curves[curves.length - 1];
    const dx = last.x3 - first.x1;
    const dy = last.y3 - first.y1;
    if (dx * dx + dy * dy <= 1e-10) {
      out.push(c);
      continue;
    }
    if (curves.length === 1) {
      const q = first;
      const cross = Math.abs((q.x2 - q.x1) * (q.y3 - q.y1) - (q.y2 - q.y1) * (q.x3 - q.x1));
      const chordLen = Math.hypot(q.x3 - q.x1, q.y3 - q.y1);
      if (q.isLine || cross <= 1e-6 * Math.max(chordLen, 1)) {
        continue;
      }
    }
    out.push({
      curves: [
        ...curves,
        {
          x1: last.x3,
          y1: last.y3,
          x2: first.x1,
          y2: first.y1,
          x3: first.x1,
          y3: first.y1,
          isLine: true,
        },
      ],
    });
  }
  return out;
}

/**
 * Parse a standard SVG path `d` attribute string into quadratic Bézier contours.
 * Supports all SVG commands: M/m, L/l, H/h, V/v, C/c, S/s, Q/q, T/t, A/a, Z/z,
 * including SVG-spec compact arc flags (`A10 10 0 0120 30`, `a5 5 0 10-5 5`).
 */
export function parseSVGPath(d: string, flipY = false, cubicTolerance = 1 / 1024): ParsedSVGPath {
  const len = d.length;
  if (len === 0) return { contours: [], closedFlags: [] };

  const contours: Contour[] = [];
  const closedFlags: boolean[] = [];
  let current: QuadraticCurve[] = [];

  let pos = 0;
  let cmd = '';
  let cx = 0, cy = 0;
  let sx = 0, sy = 0;
  let lastCtrlX = 0, lastCtrlY = 0;
  let lastCmd = '';

  const fy = (y: number) => (flipY ? -y : y);

  const skipSep = () => {
    while (pos < len) {
      const ch = d.charCodeAt(pos);
      if (ch === 32 || ch === 9 || ch === 10 || ch === 13 || ch === 44) pos++;
      else break;
    }
  };

  const isAsciiLetter = (ch: number): boolean =>
    (ch >= 65 && ch <= 90) || (ch >= 97 && ch <= 122);

  const hasNumber = (): boolean => {
    skipSep();
    if (pos >= len) return false;
    const ch = d.charCodeAt(pos);
    return (ch >= 48 && ch <= 57) || ch === 43 || ch === 45 || ch === 46;
  };

  const readNumber = (): number => {
    skipSep();
    const start = pos;
    if (pos < len && (d.charCodeAt(pos) === 43 || d.charCodeAt(pos) === 45)) pos++;
    let hasDigits = false;
    while (pos < len && d.charCodeAt(pos) >= 48 && d.charCodeAt(pos) <= 57) {
      pos++;
      hasDigits = true;
    }
    if (pos < len && d.charCodeAt(pos) === 46) {
      pos++;
      while (pos < len && d.charCodeAt(pos) >= 48 && d.charCodeAt(pos) <= 57) {
        pos++;
        hasDigits = true;
      }
    }
    if (!hasDigits) return NaN;
    if (pos < len && (d.charCodeAt(pos) === 101 || d.charCodeAt(pos) === 69)) {
      const expSave = pos;
      pos++;
      if (pos < len && (d.charCodeAt(pos) === 43 || d.charCodeAt(pos) === 45)) pos++;
      let hasExpDigits = false;
      while (pos < len && d.charCodeAt(pos) >= 48 && d.charCodeAt(pos) <= 57) {
        pos++;
        hasExpDigits = true;
      }
      if (!hasExpDigits) pos = expSave;
    }
    return parseFloat(d.slice(start, pos));
  };

  const readFlag = (): number => {
    skipSep();
    if (pos >= len) return NaN;
    const ch = d.charCodeAt(pos);
    if (ch === 48 || ch === 49) {
      pos++;
      return ch - 48;
    }
    return NaN;
  };

  const flushSubpath = (closed: boolean) => {
    if (current.length > 0) {
      contours.push({ curves: current });
      closedFlags.push(closed);
      current = [];
    }
  };

  while (pos < len) {
    skipSep();
    if (pos >= len) break;

    const ch = d.charCodeAt(pos);
    if (isAsciiLetter(ch)) {
      cmd = d[pos++];
    } else if (!cmd || !hasNumber()) {
      break;
    }

    switch (cmd) {
      case 'M':
      case 'm': {
        const nx = readNumber();
        const ny = readNumber();
        if (!Number.isFinite(nx) || !Number.isFinite(ny)) { pos = len; break; }
        flushSubpath(false);
        const rel = cmd === 'm';
        const x = nx + (rel ? cx : 0);
        const y = ny + (rel ? cy : 0);
        cx = sx = x;
        cy = sy = y;
        lastCtrlX = cx;
        lastCtrlY = cy;
        lastCmd = cmd;
        cmd = rel ? 'l' : 'L'; // Subsequent coordinate pairs are implicit lineto
        break;
      }
      case 'L':
      case 'l': {
        const nx = readNumber();
        const ny = readNumber();
        if (!Number.isFinite(nx) || !Number.isFinite(ny)) { pos = len; break; }
        const rel = cmd === 'l';
        const x = nx + (rel ? cx : 0);
        const y = ny + (rel ? cy : 0);
        current.push({ x1: cx, y1: fy(cy), x2: x, y2: fy(y), x3: x, y3: fy(y), isLine: true });
        cx = x;
        cy = y;
        lastCtrlX = cx;
        lastCtrlY = cy;
        lastCmd = cmd;
        break;
      }
      case 'H':
      case 'h': {
        const nx = readNumber();
        if (!Number.isFinite(nx)) { pos = len; break; }
        const x = nx + (cmd === 'h' ? cx : 0);
        current.push({ x1: cx, y1: fy(cy), x2: x, y2: fy(cy), x3: x, y3: fy(cy), isLine: true });
        cx = x;
        lastCtrlX = cx;
        lastCtrlY = cy;
        lastCmd = cmd;
        break;
      }
      case 'V':
      case 'v': {
        const ny = readNumber();
        if (!Number.isFinite(ny)) { pos = len; break; }
        const y = ny + (cmd === 'v' ? cy : 0);
        current.push({ x1: cx, y1: fy(cy), x2: cx, y2: fy(y), x3: cx, y3: fy(y), isLine: true });
        cy = y;
        lastCtrlX = cx;
        lastCtrlY = cy;
        lastCmd = cmd;
        break;
      }
      case 'Q':
      case 'q': {
        const rel = cmd === 'q';
        const nqx = readNumber(), nqy = readNumber(), nx = readNumber(), ny = readNumber();
        if (!Number.isFinite(nqx) || !Number.isFinite(nqy) || !Number.isFinite(nx) || !Number.isFinite(ny)) {
          pos = len; break;
        }
        const qx = nqx + (rel ? cx : 0);
        const qy = nqy + (rel ? cy : 0);
        const x = nx + (rel ? cx : 0);
        const y = ny + (rel ? cy : 0);
        current.push({ x1: cx, y1: fy(cy), x2: qx, y2: fy(qy), x3: x, y3: fy(y) });
        lastCtrlX = qx;
        lastCtrlY = qy;
        cx = x;
        cy = y;
        lastCmd = cmd;
        break;
      }
      case 'T':
      case 't': {
        const rel = cmd === 't';
        const nx = readNumber(), ny = readNumber();
        if (!Number.isFinite(nx) || !Number.isFinite(ny)) { pos = len; break; }
        const isPrevQ = lastCmd === 'Q' || lastCmd === 'q' || lastCmd === 'T' || lastCmd === 't';
        const qx = isPrevQ ? 2 * cx - lastCtrlX : cx;
        const qy = isPrevQ ? 2 * cy - lastCtrlY : cy;
        const x = nx + (rel ? cx : 0);
        const y = ny + (rel ? cy : 0);
        current.push({ x1: cx, y1: fy(cy), x2: qx, y2: fy(qy), x3: x, y3: fy(y) });
        lastCtrlX = qx;
        lastCtrlY = qy;
        cx = x;
        cy = y;
        lastCmd = cmd;
        break;
      }
      case 'C':
      case 'c': {
        const rel = cmd === 'c';
        const n1 = readNumber(), n2 = readNumber(), n3 = readNumber(), n4 = readNumber(), n5 = readNumber(), n6 = readNumber();
        if (!Number.isFinite(n1) || !Number.isFinite(n2) || !Number.isFinite(n3) || !Number.isFinite(n4) || !Number.isFinite(n5) || !Number.isFinite(n6)) {
          pos = len; break;
        }
        const x1 = n1 + (rel ? cx : 0);
        const y1 = n2 + (rel ? cy : 0);
        const x2 = n3 + (rel ? cx : 0);
        const y2 = n4 + (rel ? cy : 0);
        const x = n5 + (rel ? cx : 0);
        const y = n6 + (rel ? cy : 0);
        cubicToQuadratic(cx, fy(cy), x1, fy(y1), x2, fy(y2), x, fy(y), cubicTolerance, current);
        lastCtrlX = x2;
        lastCtrlY = y2;
        cx = x;
        cy = y;
        lastCmd = cmd;
        break;
      }
      case 'S':
      case 's': {
        const rel = cmd === 's';
        const n3 = readNumber(), n4 = readNumber(), n5 = readNumber(), n6 = readNumber();
        if (!Number.isFinite(n3) || !Number.isFinite(n4) || !Number.isFinite(n5) || !Number.isFinite(n6)) {
          pos = len; break;
        }
        const isPrevC = lastCmd === 'C' || lastCmd === 'c' || lastCmd === 'S' || lastCmd === 's';
        const x1 = isPrevC ? 2 * cx - lastCtrlX : cx;
        const y1 = isPrevC ? 2 * cy - lastCtrlY : cy;
        const x2 = n3 + (rel ? cx : 0);
        const y2 = n4 + (rel ? cy : 0);
        const x = n5 + (rel ? cx : 0);
        const y = n6 + (rel ? cy : 0);
        cubicToQuadratic(cx, fy(cy), x1, fy(y1), x2, fy(y2), x, fy(y), cubicTolerance, current);
        lastCtrlX = x2;
        lastCtrlY = y2;
        cx = x;
        cy = y;
        lastCmd = cmd;
        break;
      }
      case 'A':
      case 'a': {
        const rel = cmd === 'a';
        const rx = readNumber();
        const ry = readNumber();
        const rot = readNumber();
        const largeArc = readFlag();
        const sweep = readFlag();
        const nx = readNumber();
        const ny = readNumber();
        if (
          !Number.isFinite(rx) || !Number.isFinite(ry) || !Number.isFinite(rot) ||
          !Number.isFinite(largeArc) || !Number.isFinite(sweep) ||
          !Number.isFinite(nx) || !Number.isFinite(ny)
        ) {
          pos = len; break;
        }
        const x = nx + (rel ? cx : 0);
        const y = ny + (rel ? cy : 0);
        svgArcToQuadratic(
          cx, fy(cy), rx, ry, flipY ? -rot : rot, largeArc, flipY ? 1 - sweep : sweep, x, fy(y), current
        );
        cx = x;
        cy = y;
        lastCtrlX = cx;
        lastCtrlY = cy;
        lastCmd = cmd;
        break;
      }
      case 'Z':
      case 'z': {
        const dx = cx - sx, dy = cy - sy;
        if (dx * dx + dy * dy > EPS * EPS) {
          current.push({ x1: cx, y1: fy(cy), x2: sx, y2: fy(sy), x3: sx, y3: fy(sy), isLine: true });
        }
        cx = sx;
        cy = sy;
        flushSubpath(true);
        lastCmd = cmd;
        cmd = '';
        break;
      }
      default:
        cmd = '';
        break;
    }
  }
  flushSubpath(false);
  return { contours, closedFlags };
}

/**
 * Create a closed rectangle contour (with optional corner radius `rx`/`ry`).
 * Matches `slugicon.exe`'s 16-curve rounded rect (`3 x 30°` exact tangent arcs per corner).
 */
export function makeRectContour(x: number, y: number, w: number, h: number, radiusX = 0, radiusY = radiusX): Contour {
  const rx = Math.max(0, Math.min(radiusX, w * 0.5));
  const ry = Math.max(0, Math.min(radiusY, h * 0.5));
  if (rx <= EPS || ry <= EPS) {
    return {
      curves: [
        { x1: x, y1: y, x2: x + w, y2: y, x3: x + w, y3: y, isLine: true },
        { x1: x + w, y1: y, x2: x + w, y2: y + h, x3: x + w, y3: y + h, isLine: true },
        { x1: x + w, y1: y + h, x2: x, y2: y + h, x3: x, y3: y + h, isLine: true },
        { x1: x, y1: y + h, x2: x, y2: y, x3: x, y3: y, isLine: true },
      ],
    };
  }
  const curves: QuadraticCurve[] = [];
  const line = (x1: number, y1: number, x2: number, y2: number) =>
    curves.push({ x1, y1, x2, y2, x3: x2, y3: y2, isLine: true });
  // Three 30° exact tangent quadratic arcs per 90° corner (`tan(15°) = 2 - sqrt(3) ≈ 0.26794919`)
  const step = Math.PI / 6;
  const kx = rx * 0.2679491924311227;
  const ky = ry * 0.2679491924311227;
  const arc90 = (cx: number, cy: number, aStart: number) => {
    for (let i = 0; i < 3; i++) {
      const a0 = aStart + i * step;
      const a1 = a0 + step;
      const x0 = cx + rx * Math.cos(a0), y0 = cy + ry * Math.sin(a0);
      const x2 = cx + rx * Math.cos(a1), y2 = cy + ry * Math.sin(a1);
      curves.push({
        x1: x0, y1: y0,
        x2: x0 - kx * Math.sin(a0), y2: y0 + ky * Math.cos(a0),
        x3: x2, y3: y2,
      });
    }
  };
  line(x + rx, y, x + w - rx, y);
  arc90(x + w - rx, y + ry, -Math.PI / 2);
  line(x + w, y + ry, x + w, y + h - ry);
  arc90(x + w - rx, y + h - ry, 0);
  line(x + w - rx, y + h, x + rx, y + h);
  arc90(x + rx, y + h - ry, Math.PI / 2);
  line(x, y + h - ry, x, y + ry);
  arc90(x + rx, y + ry, Math.PI);
  return { curves };
}

// `slugicon.exe` exact 12-arc (30°) unit-circle LUT (`0x1400bebdc`):
// tan(15°)=0.267950, cos(60°)=0.5, 1-tan(15°)=0.732050, cos(30°)=0.866026
const CIRCLE12_TAN15 = 0.2679491924311227;
const CIRCLE12_COS30 = 0.8660254037844386;
const CIRCLE12_ON_X = [
  1, CIRCLE12_COS30, 0.5, 0, -0.5, -CIRCLE12_COS30,
  -1, -CIRCLE12_COS30, -0.5, 0, 0.5, CIRCLE12_COS30,
];
const CIRCLE12_ON_Y = [
  0, 0.5, CIRCLE12_COS30, 1, CIRCLE12_COS30, 0.5,
  0, -0.5, -CIRCLE12_COS30, -1, -CIRCLE12_COS30, -0.5,
];
const CIRCLE12_OFF_X = [
  1, 0.7320508075688773, CIRCLE12_TAN15, -CIRCLE12_TAN15, -0.7320508075688773, -1,
  -1, -0.7320508075688773, -CIRCLE12_TAN15, CIRCLE12_TAN15, 0.7320508075688773, 1,
];
const CIRCLE12_OFF_Y = [
  CIRCLE12_TAN15, 0.7320508075688773, 1, 1, 0.7320508075688773, CIRCLE12_TAN15,
  -CIRCLE12_TAN15, -0.7320508075688773, -1, -1, -0.7320508075688773, -CIRCLE12_TAN15,
];

/** Create an exact 12-arc (30°) quadratic Bézier circle/ellipse contour matching `slugicon.exe`. */
export function makeEllipseContour(cx: number, cy: number, rx: number, ry = rx): Contour {
  const curves: QuadraticCurve[] = [];
  for (let i = 0; i < 12; i++) {
    const next = (i + 1) % 12;
    curves.push({
      x1: cx + rx * CIRCLE12_ON_X[i],
      y1: cy + ry * CIRCLE12_ON_Y[i],
      x2: cx + rx * CIRCLE12_OFF_X[i],
      y2: cy + ry * CIRCLE12_OFF_Y[i],
      x3: cx + rx * CIRCLE12_ON_X[next],
      y3: cy + ry * CIRCLE12_ON_Y[next],
    });
  }
  return { curves };
}

/**
 * Sample a quadratic Bézier contour into a smooth polyline for robust offsetting & dashing.
 */
function flattenContour(contour: Contour, tolerance = 0.05): Vec2[] {
  const pts: Vec2[] = [];
  for (let i = 0; i < contour.curves.length; i++) {
    const c = contour.curves[i];
    if (i === 0) pts.push({ x: c.x1, y: c.y1 });
    if (c.isLine) {
      pts.push({ x: c.x3, y: c.y3 });
      continue;
    }
    const devX = c.x1 - 2 * c.x2 + c.x3;
    const devY = c.y1 - 2 * c.y2 + c.y3;
    const steps = Math.max(2, Math.min(32, Math.ceil(Math.sqrt(Math.hypot(devX, devY) / (4 * tolerance)))));
    for (let s = 1; s <= steps; s++) {
      const t = s / steps;
      const mt = 1 - t;
      pts.push({
        x: mt * mt * c.x1 + 2 * mt * t * c.x2 + t * t * c.x3,
        y: mt * mt * c.y1 + 2 * mt * t * c.y2 + t * t * c.y3,
      });
    }
  }
  // Remove consecutive duplicate points
  const clean: Vec2[] = [];
  for (const p of pts) {
    const prev = clean[clean.length - 1];
    if (!prev || Math.hypot(p.x - prev.x, p.y - prev.y) > 1e-5) {
      clean.push(p);
    }
  }
  return clean;
}

/** Split a polyline into dashed sub-polylines using an arbitrary SVG dash array & offset. */
function applyDashPattern(pts: Vec2[], closed: boolean, dashArray: number[], dashOffset: number): Vec2[][] {
  if (pts.length < 2) return [];
  const pattern = dashArray.filter((d) => d > 0);
  if (pattern.length === 0) return [pts];
  const fullPat = pattern.length % 2 === 1 ? pattern.concat(pattern) : pattern;
  const patSum = fullPat.reduce((a, b) => a + b, 0);

  const src = closed ? [...pts, pts[0]] : pts;
  let off = ((dashOffset % patSum) + patSum) % patSum;
  let patIdx = 0;
  while (off >= fullPat[patIdx]) {
    off -= fullPat[patIdx];
    patIdx = (patIdx + 1) % fullPat.length;
  }
  let drawing = patIdx % 2 === 0;
  let remaining = fullPat[patIdx] - off;

  const result: Vec2[][] = [];
  let current: Vec2[] = drawing ? [src[0]] : [];

  for (let i = 0; i < src.length - 1; i++) {
    let ax = src[i].x, ay = src[i].y;
    const bx = src[i + 1].x, by = src[i + 1].y;
    let segLen = Math.hypot(bx - ax, by - ay);
    if (segLen < EPS) continue;
    const ux = (bx - ax) / segLen;
    const uy = (by - ay) / segLen;

    while (segLen > EPS) {
      const step = Math.min(segLen, remaining);
      ax += ux * step;
      ay += uy * step;
      segLen -= step;
      remaining -= step;

      if (drawing) {
        current.push({ x: ax, y: ay });
      }
      if (remaining <= EPS) {
        if (drawing && current.length >= 2) {
          result.push(current);
        }
        patIdx = (patIdx + 1) % fullPat.length;
        drawing = patIdx % 2 === 0;
        remaining = fullPat[patIdx];
        current = drawing ? [{ x: ax, y: ay }] : [];
      }
    }
  }
  if (drawing && current.length >= 2) result.push(current);
  return result;
}

/** Add a true quadratic Bézier circular arc between two points on a circle of radius `r` around `c`. */
function appendArcCurves(
  out: QuadraticCurve[],
  cx: number, cy: number, r: number,
  a0: number, a1: number
): void {
  let d = a1 - a0;
  while (d > Math.PI) d -= Math.PI * 2;
  while (d < -Math.PI) d += Math.PI * 2;
  if (Math.abs(d) < 1e-4) return;
  const segs = Math.max(1, Math.ceil(Math.abs(d) / (Math.PI / 3)));
  const step = d / segs;
  const tanHalf = Math.tan(step * 0.5);
  for (let i = 0; i < segs; i++) {
    const s0 = a0 + i * step;
    const s1 = s0 + step;
    const x1 = cx + r * Math.cos(s0), y1 = cy + r * Math.sin(s0);
    const x3 = cx + r * Math.cos(s1), y3 = cy + r * Math.sin(s1);
    const x2 = x1 - r * Math.sin(s0) * tanHalf;
    const y2 = y1 + r * Math.cos(s0) * tanHalf;
    out.push({ x1, y1, x2, y2, x3, y3 });
  }
}

/**
 * Convert a single open or closed polyline into filled Slug quadratic Bézier contours
 * with exact caps (`flat`, `square`, `round`, `triangle`) and joins (`miter`, `bevel`, `round`).
 */
function strokePolylineToContours(ptsIn: Vec2[], closed: boolean, style: StrokeStyle): Contour[] {
  let pts = ptsIn;
  if (closed && pts.length > 2) {
    const first = pts[0];
    const last = pts[pts.length - 1];
    if (Math.hypot(last.x - first.x, last.y - first.y) <= 1e-5) {
      pts = pts.slice(0, -1);
    }
  }
  if (pts.length < 2) return [];
  const halfW = style.width * 0.5;
  if (halfW <= EPS) return [];

  const cap = style.cap ?? 'flat';
  const join = style.join ?? 'miter';
  const miterLimit = style.miterLimit ?? 4.0;

  // Build unit tangents & left normals for every segment
  const segCount = closed ? pts.length : pts.length - 1;
  const dirs: Vec2[] = [];
  const norms: Vec2[] = [];
  for (let i = 0; i < segCount; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy) || 1;
    dirs.push({ x: dx / len, y: dy / len });
    norms.push({ x: -dy / len, y: dx / len });
  }

  const addLine = (out: QuadraticCurve[], a: Vec2, b: Vec2) => {
    if (Math.hypot(b.x - a.x, b.y - a.y) > 1e-5) {
      out.push({ x1: a.x, y1: a.y, x2: b.x, y2: b.y, x3: b.x, y3: b.y, isLine: true });
    }
  };

  // Helper to emit a join at vertex `v` from incoming normal `nIn` to outgoing normal `nOut` on side `side` (+1 left, -1 right)
  const emitJoin = (
    out: QuadraticCurve[],
    v: Vec2,
    nIn: Vec2,
    nOut: Vec2,
    dIn: Vec2,
    dOut: Vec2,
    side: number
  ) => {
    const pIn = { x: v.x + nIn.x * side * halfW, y: v.y + nIn.y * side * halfW };
    const pOut = { x: v.x + nOut.x * side * halfW, y: v.y + nOut.y * side * halfW };
    const cross = dIn.x * dOut.y - dIn.y * dOut.x;
    const isOuter = cross * side < -1e-4;

    if (!isOuter) {
      // Inner bend: bevel directly (self-overlapping fill resolves cleanly under nonzero rule!)
      addLine(out, pIn, pOut);
      return;
    }

    if (join === 'bevel') {
      addLine(out, pIn, pOut);
    } else if (join === 'round') {
      const a0 = Math.atan2(nIn.y * side, nIn.x * side);
      const a1 = Math.atan2(nOut.y * side, nOut.x * side);
      appendArcCurves(out, v.x, v.y, halfW, a0, a1);
    } else {
      // Miter with miterLimit check
      const dot = nIn.x * nOut.x + nIn.y * nOut.y;
      const denom = 1 + dot;
      if (denom > 1e-5) {
        const miterLen = Math.sqrt(2 / denom);
        if (miterLen <= miterLimit) {
          const mx = v.x + ((nIn.x + nOut.x) / denom) * side * halfW;
          const my = v.y + ((nIn.y + nOut.y) / denom) * side * halfW;
          addLine(out, pIn, { x: mx, y: my });
          addLine(out, { x: mx, y: my }, pOut);
          return;
        }
      }
      addLine(out, pIn, pOut);
    }
  };

  const emitCap = (out: QuadraticCurve[], tip: Vec2, dir: Vec2, norm: Vec2) => {
    // Transitions from left edge (tip + norm*halfW) to right edge (tip - norm*halfW) at forward end `dir`
    const pLeft = { x: tip.x + norm.x * halfW, y: tip.y + norm.y * halfW };
    const pRight = { x: tip.x - norm.x * halfW, y: tip.y - norm.y * halfW };

    if (cap === 'flat') {
      addLine(out, pLeft, pRight);
    } else if (cap === 'square') {
      const c1 = { x: pLeft.x + dir.x * halfW, y: pLeft.y + dir.y * halfW };
      const c2 = { x: pRight.x + dir.x * halfW, y: pRight.y + dir.y * halfW };
      addLine(out, pLeft, c1);
      addLine(out, c1, c2);
      addLine(out, c2, pRight);
    } else if (cap === 'triangle') {
      const apex = { x: tip.x + dir.x * halfW, y: tip.y + dir.y * halfW };
      addLine(out, pLeft, apex);
      addLine(out, apex, pRight);
    } else {
      // Round cap: 180° circular arc (3 smooth quadratic arcs)
      const a0 = Math.atan2(norm.y, norm.x);
      const aMid = Math.atan2(dir.y, dir.x);
      const a1 = Math.atan2(-norm.y, -norm.x);
      appendArcCurves(out, tip.x, tip.y, halfW, a0, aMid);
      appendArcCurves(out, tip.x, tip.y, halfW, aMid, a1);
    }
  };

  if (closed) {
    // Closed loop: emit outer left loop + reversed inner right loop as two contours
    const leftCurves: QuadraticCurve[] = [];
    const rightCurves: QuadraticCurve[] = [];
    for (let i = 0; i < segCount; i++) {
      const next = (i + 1) % segCount;
      const a = pts[i];
      const b = pts[next];
      addLine(
        leftCurves,
        { x: a.x + norms[i].x * halfW, y: a.y + norms[i].y * halfW },
        { x: b.x + norms[i].x * halfW, y: b.y + norms[i].y * halfW }
      );
      emitJoin(leftCurves, b, norms[i], norms[next], dirs[i], dirs[next], 1);
    }
    for (let i = segCount - 1; i >= 0; i--) {
      const prev = (i + segCount - 1) % segCount;
      const a = pts[i];
      const b = pts[(i + 1) % segCount];
      addLine(
        rightCurves,
        { x: b.x - norms[i].x * halfW, y: b.y - norms[i].y * halfW },
        { x: a.x - norms[i].x * halfW, y: a.y - norms[i].y * halfW }
      );
      emitJoin(
        rightCurves,
        a,
        { x: -norms[i].x, y: -norms[i].y },
        { x: -norms[prev].x, y: -norms[prev].y },
        { x: -dirs[i].x, y: -dirs[i].y },
        { x: -dirs[prev].x, y: -dirs[prev].y },
        1
      );
    }
    return [{ curves: leftCurves }, { curves: rightCurves }];
  }

  // Open stroke: single closed contour tracing left side -> end cap -> reversed right side -> start cap
  const curves: QuadraticCurve[] = [];
  for (let i = 0; i < segCount; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    addLine(
      curves,
      { x: a.x + norms[i].x * halfW, y: a.y + norms[i].y * halfW },
      { x: b.x + norms[i].x * halfW, y: b.y + norms[i].y * halfW }
    );
    if (i < segCount - 1) {
      emitJoin(curves, b, norms[i], norms[i + 1], dirs[i], dirs[i + 1], 1);
    }
  }
  // End cap
  emitCap(curves, pts[pts.length - 1], dirs[segCount - 1], norms[segCount - 1]);
  // Right side backward
  for (let i = segCount - 1; i >= 0; i--) {
    const a = pts[i];
    const b = pts[i + 1];
    addLine(
      curves,
      { x: b.x - norms[i].x * halfW, y: b.y - norms[i].y * halfW },
      { x: a.x - norms[i].x * halfW, y: a.y - norms[i].y * halfW }
    );
    if (i > 0) {
      emitJoin(
        curves,
        a,
        { x: -norms[i].x, y: -norms[i].y },
        { x: -norms[i - 1].x, y: -norms[i - 1].y },
        { x: -dirs[i].x, y: -dirs[i].y },
        { x: -dirs[i - 1].x, y: -dirs[i - 1].y },
        1
      );
    }
  }
  // Start cap
  emitCap(
    curves,
    pts[0],
    { x: -dirs[0].x, y: -dirs[0].y },
    { x: -norms[0].x, y: -norms[0].y }
  );

  return [{ curves }];
}

/**
 * Stroke an array of contours (with optional dashing, caps, and joins) into filled Slug contours.
 */
export function strokeContours(
  contours: Contour[],
  closedFlags: boolean[],
  style: StrokeStyle
): Contour[] {
  const out: Contour[] = [];
  const tol = Math.max(1e-4, Math.min(0.05, style.width * 0.02));
  for (let i = 0; i < contours.length; i++) {
    const pts = flattenContour(contours[i], tol);
    if (pts.length < 2) continue;
    const isClosed = closedFlags[i] ?? false;
    if (style.dashArray && style.dashArray.length > 0) {
      const dashes = applyDashPattern(pts, isClosed, style.dashArray, style.dashOffset ?? 0);
      for (const dash of dashes) {
        out.push(...strokePolylineToContours(dash, false, style));
      }
    } else {
      out.push(...strokePolylineToContours(pts, isClosed, style));
    }
  }
  return out;
}

export interface VectorFillOptions {
  color?: ColorRGBA;
  gradient?: GradientSpec;
  evenOdd?: boolean;
  transform?: Affine2D;
  /** Maximum bounding polygon vertices (0 = AABB, 3..6 = optimal tight convex polygon; default 6). */
  polyVertexCount?: number;
}

export interface VectorStrokeOptions extends StrokeStyle {
  color?: ColorRGBA;
  gradient?: GradientSpec;
  transform?: Affine2D;
  closed?: boolean;
}

/**
 * High-level Vector Graphics & Icon Album Builder for OpenSlug WebGPU.
 * Programmatically draw SVG paths, rects, circles, polygons, strokes (caps/joins/dashing),
 * and linear/radial gradients, then build a GPU-ready `SlugAlbumData`.
 */
export class OpenSlugVectorBuilder {
  private readonly atlas: SlugTextureAtlasBuilder;
  private readonly shapes: SlugShapeData[] = [];
  private readonly elements: AlbumElement[] = [];
  private readonly meshes: AlbumMeshRecord[] = [];
  private readonly meshVertices: AlbumMeshVertex[] = [];
  private readonly meshIndices: number[] = [];
  private requiredShaderFlags = 0;
  private minX = Infinity;
  private minY = Infinity;
  private maxX = -Infinity;
  private maxY = -Infinity;

  constructor(curveFormat: CurveTextureFormat = 'rgba32float') {
    this.atlas = new SlugTextureAtlasBuilder(curveFormat);
  }

  private trackTransformedPoint(x: number, y: number, transform: Affine2D): void {
    const wx = transform.m00 * x + transform.m01 * y + transform.tx;
    const wy = transform.m10 * x + transform.m11 * y + transform.ty;
    if (wx < this.minX) this.minX = wx;
    if (wy < this.minY) this.minY = wy;
    if (wx > this.maxX) this.maxX = wx;
    if (wy > this.maxY) this.maxY = wy;
  }

  private pushShape(
    contours: Contour[],
    color: ColorRGBA,
    options: { evenOdd?: boolean; gradient?: GradientSpec; transform?: Affine2D; polyVertexCount?: number }
  ): this {
    const shape = this.atlas.addShape(contours, {
      evenOdd: options.evenOdd,
      gradient: options.gradient,
      polyVertexCount: options.polyVertexCount ?? 6,
    });
    if (shape.bandCountX === 0 || shape.bandCountY === 0) return this;

    const shapeIndex = this.shapes.length;
    this.shapes.push(shape);

    if (shape.shaderFlags & GlyphShaderFlags.Linear) this.requiredShaderFlags |= ShaderFlags.Linear;
    if (shape.shaderFlags & GlyphShaderFlags.EvenOdd) this.requiredShaderFlags |= ShaderFlags.EvenOdd;
    if (shape.shaderFlags >>> GlyphShaderFlags.GradientShift) this.requiredShaderFlags |= ShaderFlags.Gradient;

    const transform = options.transform ?? identityAffine2D();
    // Gradient shapes multiply vertexColor * gradientColor -> default white if gradient provided without color tint
    const finalColor = options.gradient ? { r: color.r, g: color.g, b: color.b, a: color.a } : color;
    this.elements.push({ shapeIndex, color: finalColor, transform });

    // Update album content bounds
    this.trackTransformedPoint(shape.bounds.minX, shape.bounds.minY, transform);
    this.trackTransformedPoint(shape.bounds.maxX, shape.bounds.minY, transform);
    this.trackTransformedPoint(shape.bounds.maxX, shape.bounds.maxY, transform);
    this.trackTransformedPoint(shape.bounds.minX, shape.bounds.maxY, transform);
    return this;
  }

  /**
   * Stroke quadratic Bézier contours using Terathon's `SLUG_STROKE` direct-stroke ribbon compiler
   * (zero band-texture lookups, exact curved quadratic offset silhouettes, exact Gauss-Legendre dashing).
   * Automatically falls back to filled contour tessellation when a `gradient` fill is requested
   * or when `options.useDirectStroke === false`.
   */
  strokeContours(
    contours: Contour[],
    closedFlags: boolean[],
    options: VectorStrokeOptions
  ): this {
    const color = options.color ?? { r: 1, g: 1, b: 1, a: 1 };
    const useDirect = !options.gradient && options.useDirectStroke !== false;

    if (useDirect) {
      const rec = compileDirectStrokeMesh(
        this.atlas,
        contours,
        closedFlags,
        options,
        color,
        this.meshVertices,
        this.meshIndices
      );
      if (!rec) return this;

      const meshIndex = this.meshes.length;
      this.meshes.push(rec);
      this.requiredShaderFlags |= ShaderFlags.Stroke;

      const transform = options.transform ?? identityAffine2D();
      this.elements.push({
        shapeIndex: ~meshIndex,
        color: { r: 1, g: 1, b: 1, a: 1 }, // Vertex color already carries `color`; element alpha=1 avoids double-alpha
        transform,
      });

      for (let i = 0; i < rec.vertexCount; i++) {
        const mv = this.meshVertices[rec.firstVertex + i];
        this.trackTransformedPoint(mv.x, mv.y, transform);
      }
      return this;
    }

    const stroked = strokeContours(contours, closedFlags, options);
    return this.fillContours(stroked, {
      color,
      gradient: options.gradient,
      transform: options.transform,
    });
  }

  /** Fill an SVG path `d` string. */
  fillSVGPath(d: string, options: VectorFillOptions = {}, flipY = false): this {
    const { contours } = parseSVGPath(d, flipY);
    const fillContours = closeContoursForFill(contours);
    if (fillContours.length === 0) return this;
    return this.fillContours(fillContours, options);
  }

  /** Stroke an SVG path `d` string with caps, joins, miter limit, and dashing. */
  strokeSVGPath(d: string, options: VectorStrokeOptions, flipY = false): this {
    const { contours, closedFlags } = parseSVGPath(d, flipY);
    return this.strokeContours(contours, closedFlags, options);
  }

  /** Fill arbitrary quadratic Bézier contours. */
  fillContours(contours: Contour[], options: VectorFillOptions = {}): this {
    const color = options.color ?? { r: 1, g: 1, b: 1, a: 1 };
    return this.pushShape(contours, color, options);
  }

  /** Fill a rectangle (optionally rounded). */
  fillRect(x: number, y: number, w: number, h: number, options: VectorFillOptions & { radius?: number } = {}): this {
    return this.fillContours([makeRectContour(x, y, w, h, options.radius ?? 0)], options);
  }

  /** Stroke a rectangle (optionally rounded). */
  strokeRect(x: number, y: number, w: number, h: number, options: VectorStrokeOptions & { radius?: number }): this {
    return this.strokeContours([makeRectContour(x, y, w, h, options.radius ?? 0)], [true], options);
  }

  /** Fill a circle or ellipse. */
  fillCircle(cx: number, cy: number, rx: number, ry = rx, options: VectorFillOptions = {}): this {
    return this.fillContours([makeEllipseContour(cx, cy, rx, ry)], options);
  }

  /** Stroke a circle or ellipse. */
  strokeCircle(cx: number, cy: number, rx: number, ry = rx, options: VectorStrokeOptions): this {
    return this.strokeContours([makeEllipseContour(cx, cy, rx, ry)], [true], options);
  }

  /** Stroke a polyline with caps, joins, and optional dashing. */
  strokePolyline(points: Vec2[], options: VectorStrokeOptions): this {
    if (points.length < 2) return this;
    const curves: QuadraticCurve[] = [];
    for (let i = 0; i < points.length - 1; i++) {
      curves.push({
        x1: points[i].x,
        y1: points[i].y,
        x2: points[i + 1].x,
        y2: points[i + 1].y,
        x3: points[i + 1].x,
        y3: points[i + 1].y,
        isLine: true,
      });
    }
    if (options.closed) {
      const last = points[points.length - 1];
      const first = points[0];
      if (Math.hypot(last.x - first.x, last.y - first.y) > EPS) {
        curves.push({
          x1: last.x,
          y1: last.y,
          x2: first.x,
          y2: first.y,
          x3: first.x,
          y3: first.y,
          isLine: true,
        });
      }
    }
    return this.strokeContours([{ curves }], [options.closed ?? false], options);
  }

  /** Finalize and build a GPU-ready `SlugAlbumData`. */
  build(canvasBounds?: BoundingBox): SlugAlbumData {
    const textures = this.atlas.buildTextures();
    const contentBounds: BoundingBox = Number.isFinite(this.minX)
      ? { minX: this.minX, minY: this.minY, maxX: this.maxX, maxY: this.maxY }
      : { minX: 0, minY: 0, maxX: 0, maxY: 0 };

    const meshIndices =
      this.meshVertices.length <= 0xffff
        ? new Uint16Array(this.meshIndices)
        : new Uint32Array(this.meshIndices);

    return {
      kind: 'album',
      version: 0x0760,
      textures,
      shapes: this.shapes,
      pictures: [
        {
          canvasBounds: canvasBounds ?? contentBounds,
          contentBounds,
          elements: this.elements,
          meshes: this.meshes,
        },
      ],
      meshVertices: this.meshVertices,
      meshIndices,
      requiredShaderFlags: this.requiredShaderFlags,
    };
  }
}
