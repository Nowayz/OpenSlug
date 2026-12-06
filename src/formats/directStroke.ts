/**
 * Terathon `slugicon.exe` Direct-Stroke Ribbon Mesh Compiler (`SLUG_STROKE`).
 *
 * Faithfully ports `slugicon.exe`'s direct-curve ribbon tessellator (`sub_14002bdd0`,
 * `sub_14002c0c5`, `sub_14002c3e5`, `sub_140046ca0`, `sub_14005c900`, `sub_1400517c0`,
 * `sub_1400691b7`..`sub_140069eb0`):
 *
 * - Evaluates stroked contours directly via `eval_direct_stroke` (3/4/5 sequential curves
 *   in `curveTexture`, ZERO `bandTexture` lookups, exact curved quadratic offset silhouettes!).
 * - Recursive subdivision when turning angle > 60° (`dot(tStart, tEnd) < 0.5`, max depth 2)
 *   plus exact apex splitting on 180° hairpin folds.
 * - Tight curved ribbon envelopes (`sub_14006f700`, 5 tangents at step 0.25, 30° mask) with
 *   exact outward miter dilation normals.
 * - Outward-bowed non-flat closure curves eliminate floating-point hairline seam cracks.
 * - Exact Linear Joins (clipped inner miter, 3–4 curves) & Curved Joins (unclipped inner edge,
 *   4–5 curves) with miter-limit test, bevel, and round joins (switching to tangent-clipped
 *   pentagon/hexagon when `||M||^2 > 1` so hairpin turns never spike).
 * - Exact Caps: `flat`, `triangle` (3 curves), `square` (folded into straight / 4 curves on curved),
 *   and `round` (5 curves = seam + four 45° arcs using `sin(pi/8)` and `1/sqrt(2)`).
 * - Exact Dash Splitting via 16-interval 2-point Gauss-Legendre arc-length quadrature (`1/sqrt(3)`),
 *   quadratic blossom extraction, and closed-contour join preservation (`((dashIdx[0] | dashIdx[n]) & 1) == 0`).
 */

import {
  type AlbumMeshRecord,
  type AlbumMeshVertex,
  type ColorRGBA,
  type Contour,
  type QuadraticCurve,
  type StrokeCap,
  type StrokeJoin,
  type StrokeStyle,
  type Vec2,
} from '../core/types';
import { SlugTextureAtlasBuilder } from '../core/bandBuilder';
import { quadAxisBounds } from '../core/math';

const EPS_DEGEN = 1 / 4194304;            // 2^-22 (0x1400aec34)
const EPS_COLLINEAR = 1 / 16384;          // 2^-14 (0x1400aec3c)
const SIN_PI_8 = 0.3826834261417389;      // sin(pi/8) (0x1400aec58)
const INV_SQRT2 = 0.7071067690849304;     // 1/sqrt(2) (0x1400c0850)
const INV_SQRT3 = 0.5773502588272095;     // 1/sqrt(3) (0x1400c0860)

interface StrokeSegment {
  pStart: Vec2;
  tStart: Vec2;
  pLeftStart: Vec2;
  pRightStart: Vec2;
  pEnd: Vec2;
  tEnd: Vec2;
  pLeftEnd: Vec2;
  pRightEnd: Vec2;
  pMid: Vec2;
  cross: number;
  isDegenerate: boolean;
}

interface LocalFrame {
  invScale: number;
  offX: number;
  offY: number;
}

function add(a: Vec2, b: Vec2): Vec2 { return { x: a.x + b.x, y: a.y + b.y }; }
function sub(a: Vec2, b: Vec2): Vec2 { return { x: a.x - b.x, y: a.y - b.y }; }
function scl(a: Vec2, s: number): Vec2 { return { x: a.x * s, y: a.y * s }; }
function dot(a: Vec2, b: Vec2): number { return a.x * b.x + a.y * b.y; }
function crx(a: Vec2, b: Vec2): number { return a.x * b.y - a.y * b.x; }
function nLeft(t: Vec2): Vec2 { return { x: -t.y, y: t.x }; }
function nRight(t: Vec2): Vec2 { return { x: t.y, y: -t.x }; }

function evalQuad(c: QuadraticCurve, t: number): Vec2 {
  const u = 1 - t;
  return {
    x: u * u * c.x1 + 2 * t * u * c.x2 + t * t * c.x3,
    y: u * u * c.y1 + 2 * t * u * c.y2 + t * t * c.y3,
  };
}

function evalQuadTangent(c: QuadraticCurve, t: number): Vec2 {
  const u = 1 - t;
  const dx = 2 * u * (c.x2 - c.x1) + 2 * t * (c.x3 - c.x2);
  const dy = 2 * u * (c.y2 - c.y1) + 2 * t * (c.y3 - c.y2);
  const len = Math.hypot(dx, dy);
  return len > 1e-12 ? { x: dx / len, y: dy / len } : { x: 1, y: 0 };
}

function quadSpeed(c: QuadraticCurve, t: number): number {
  const u = 1 - t;
  const dx = 2 * u * (c.x2 - c.x1) + 2 * t * (c.x3 - c.x2);
  const dy = 2 * u * (c.y2 - c.y1) + 2 * t * (c.y3 - c.y2);
  return Math.hypot(dx, dy);
}

/** Exact quadratic blossom sub-curve extraction on `[t0, t1]` (`sub_14007f4f0`). */
function extractQuadSubcurve(c: QuadraticCurve, t0: number, t1: number): QuadraticCurve {
  const q1 = evalQuad(c, t0);
  const q3 = evalQuad(c, t1);
  if (c.isLine || (c.x2 === c.x3 && c.y2 === c.y3)) {
    return { x1: q1.x, y1: q1.y, x2: q3.x, y2: q3.y, x3: q3.x, y3: q3.y, isLine: true };
  }
  const u0 = 1 - t0, u1 = 1 - t1;
  const q2x = u0 * u1 * c.x1 + (u0 * t1 + t0 * u1) * c.x2 + t0 * t1 * c.x3;
  const q2y = u0 * u1 * c.y1 + (u0 * t1 + t0 * u1) * c.y2 + t0 * t1 * c.y3;
  return { x1: q1.x, y1: q1.y, x2: q2x, y2: q2y, x3: q3.x, y3: q3.y };
}

/** 16-interval 2-point Gauss-Legendre arc-length table (`sub_1400691b7`, `0x1400c0860`). */
function buildArcLengthTable(c: QuadraticCurve): Float32Array {
  const table = new Float32Array(17);
  const dt = 1 / 16;
  const half = 0.5 * dt;
  const d = half * INV_SQRT3;
  let accum = 0;
  for (let i = 0; i < 16; i++) {
    const mid = (i + 0.5) * dt;
    accum += half * (quadSpeed(c, mid - d) + quadSpeed(c, mid + d));
    table[i + 1] = accum;
  }
  return table;
}

/** Invert arc-length table via linear interpolation within the 16 intervals (`sub_140069eb0`). */
function invertArcLength(table: Float32Array, s: number): number {
  const total = table[16];
  if (s <= 0 || total <= 1e-12) return 0;
  if (s >= total) return 1;
  for (let i = 0; i < 16; i++) {
    const lo = table[i];
    const hi = table[i + 1];
    if (s <= hi) {
      const seg = hi - lo;
      const frac = seg > 1e-12 ? (s - lo) / seg : 0;
      return (i + frac) * (1 / 16);
    }
  }
  return 1;
}

function buildStrokeSegment(c: QuadraticCurve, h: number): StrokeSegment {
  const p1: Vec2 = { x: c.x1, y: c.y1 };
  const p2: Vec2 = { x: c.x2, y: c.y2 };
  const p3: Vec2 = { x: c.x3, y: c.y3 };
  let d1 = sub(p2, p1);
  let d2 = sub(p3, p2);
  let len1Sq = dot(d1, d1);
  let len2Sq = dot(d2, d2);
  let pMid = p2;
  let isDegenerate = false;

  if (c.isLine || len1Sq < EPS_DEGEN || len2Sq < EPS_DEGEN) {
    const chord = sub(p3, p1);
    const chordSq = dot(chord, chord);
    pMid = scl(add(p1, p3), 0.5);
    if (chordSq < EPS_DEGEN) {
      isDegenerate = true;
      const T = { x: 1, y: 0 };
      const N = { x: 0, y: 1 };
      return {
        pStart: p1, tStart: T, pLeftStart: add(p1, scl(N, h)), pRightStart: sub(p1, scl(N, h)),
        pEnd: p3, tEnd: T, pLeftEnd: add(p3, scl(N, h)), pRightEnd: sub(p3, scl(N, h)),
        pMid, cross: 0, isDegenerate: true,
      };
    }
    const inv = 1 / Math.sqrt(chordSq);
    const T = scl(chord, inv);
    const N = nLeft(T);
    return {
      pStart: p1, tStart: T, pLeftStart: add(p1, scl(N, h)), pRightStart: sub(p1, scl(N, h)),
      pEnd: p3, tEnd: T, pLeftEnd: add(p3, scl(N, h)), pRightEnd: sub(p3, scl(N, h)),
      pMid, cross: 0, isDegenerate: false,
    };
  }

  const tStart = scl(d1, 1 / Math.sqrt(len1Sq));
  const tEnd = scl(d2, 1 / Math.sqrt(len2Sq));
  const ns = nLeft(tStart);
  const ne = nLeft(tEnd);
  return {
    pStart: p1, tStart, pLeftStart: add(p1, scl(ns, h)), pRightStart: sub(p1, scl(ns, h)),
    pEnd: p3, tEnd, pLeftEnd: add(p3, scl(ne, h)), pRightEnd: sub(p3, scl(ne, h)),
    pMid,
    cross: crx(tStart, tEnd),
    isDegenerate,
  };
}

function makeSegmentFrame(seg: StrokeSegment, h: number): LocalFrame {
  const [xMin, xMax] = quadAxisBounds(seg.pStart.x, seg.pMid.x, seg.pEnd.x);
  const [yMin, yMax] = quadAxisBounds(seg.pStart.y, seg.pMid.y, seg.pEnd.y);
  const scale = Math.max(xMax - xMin, yMax - yMin, h, 1e-6);
  const invScale = 1 / scale;
  return { invScale, offX: -xMin * invScale, offY: -yMin * invScale };
}

function makePointFrame(p: Vec2, h: number): LocalFrame {
  const invScale = 1 / Math.max(h, 1e-6);
  return { invScale, offX: -p.x * invScale, offY: -p.y * invScale };
}

function toLocal(p: Vec2, f: LocalFrame): Vec2 {
  return { x: p.x * f.invScale + f.offX, y: p.y * f.invScale + f.offY };
}

function toLocalCurve(p1: Vec2, p2: Vec2, p3: Vec2, f: LocalFrame): QuadraticCurve {
  const a = toLocal(p1, f);
  const b = toLocal(p2, f);
  const c = toLocal(p3, f);
  return { x1: a.x, y1: a.y, x2: b.x, y2: b.y, x3: c.x, y3: c.y };
}

/**
 * Compile one or more quadratic Bézier contours with caps, joins, miter limit, and optional dashing
 * into a pre-baked `SLUG_STROKE` direct-stroke ribbon mesh (appending directly to `meshVertices` / `meshIndices`
 * and `atlas.curveTexture`).
 */
export function compileDirectStrokeMesh(
  atlas: SlugTextureAtlasBuilder,
  contours: Contour[],
  closedFlags: boolean[],
  style: StrokeStyle,
  color: ColorRGBA,
  meshVertices: AlbumMeshVertex[],
  meshIndices: number[]
): AlbumMeshRecord | null {
  const halfW = style.width * 0.5;
  if (!(halfW > 1e-6) || contours.length === 0) return null;

  const capStyle: StrokeCap = style.cap ?? 'flat';
  const rawJoin: StrokeJoin = style.join ?? 'miter';
  const joinKind: 'bevel' | 'round' = rawJoin === 'round' ? 'round' : 'bevel';
  const miterLimit = rawJoin === 'miter' ? Math.max(1.0, style.miterLimit ?? 4.0) : 1.0;

  const firstVertex = meshVertices.length;
  const firstTriangle = Math.floor(meshIndices.length / 3);

  const pushVert = (
    pos: Vec2,
    norm: Vec2,
    frame: LocalFrame,
    glyphLoc: number,
    curveCount: number
  ): number => {
    const idx = meshVertices.length;
    const uv = toLocal(pos, frame);
    meshVertices.push({
      x: pos.x,
      y: pos.y,
      nx: norm.x,
      ny: norm.y,
      u: uv.x,
      v: uv.y,
      glyphLoc,
      bandMaxFlags: ((curveCount & 7) << 25) >>> 0,
      invScale: frame.invScale,
      r: color.r,
      g: color.g,
      b: color.b,
      a: color.a,
    });
    return idx;
  };

  const pushTri = (a: number, b: number, c: number): void => {
    meshIndices.push(a, b, c);
  };

  /** Emit Stroke Cap (`sub_1400517c0`) with outward direction `T`, left normal `N = nLeft(T)`. */
  const emitCap = (cap: StrokeCap, p: Vec2, T: Vec2, pL: Vec2, pR: Vec2): void => {
    if (cap === 'flat') return;
    const N = nLeft(T);
    const frame = makePointFrame(p, halfW);
    const seamCtrl = sub(p, scl(T, halfW));
    const curves: QuadraticCurve[] = [];

    if (cap === 'triangle') {
      const tip = add(p, scl(T, halfW));
      curves.push(toLocalCurve(pL, seamCtrl, pR, frame));
      curves.push(toLocalCurve(pR, tip, tip, frame));
      curves.push(toLocalCurve(tip, pL, pL, frame));
    } else if (cap === 'square') {
      const cR = add(pR, scl(T, halfW));
      const cL = add(pL, scl(T, halfW));
      curves.push(toLocalCurve(pL, seamCtrl, pR, frame));
      curves.push(toLocalCurve(pR, cR, cR, frame));
      curves.push(toLocalCurve(cR, cL, cL, frame));
      curves.push(toLocalCurve(cL, pL, pL, frame));
    } else {
      // 'round': 5 curves = seam + 4 x 45° exact tangent arcs (`sin(pi/8)`, `1/sqrt(2)`)
      const a = halfW * SIN_PI_8;
      const b = halfW * INV_SQRT2;
      const tip = add(p, scl(T, halfW));
      const q1End = add(p, scl(sub(T, N), b));
      const q3End = add(p, scl(add(T, N), b));
      curves.push(toLocalCurve(pL, seamCtrl, pR, frame));
      curves.push(toLocalCurve(pR, add(pR, scl(T, a)), q1End, frame));
      curves.push(toLocalCurve(q1End, sub(tip, scl(N, a)), tip, frame));
      curves.push(toLocalCurve(tip, add(tip, scl(N, a)), q3End, frame));
      curves.push(toLocalCurve(q3End, add(pL, scl(T, a)), pL, frame));
    }

    const glyphLoc = atlas.allocDirectStrokeCurves(curves);
    const v0 = pushVert(pL, N, frame, glyphLoc, curves.length);
    const v1 = pushVert(pR, scl(N, -1), frame, glyphLoc, curves.length);
    const v2 = pushVert(add(pL, scl(T, halfW)), add(N, T), frame, glyphLoc, curves.length);
    const v3 = pushVert(add(pR, scl(T, halfW)), add(scl(N, -1), T), frame, glyphLoc, curves.length);
    pushTri(v0, v3, v1);
    pushTri(v0, v2, v3);
  };

  /** Emit Linear Join (`sub_140046ca0`) or Curved Join (`sub_14005c900`). */
  const emitJoin = (prev: StrokeSegment, curr: StrokeSegment, isLinearJoin: boolean): void => {
    const P = curr.pStart;
    const T1 = prev.tEnd;
    const T2 = curr.tStart;
    const cross = crx(T1, T2);
    if (Math.abs(cross) <= EPS_COLLINEAR) return;

    const M: Vec2 = { x: (T2.x - T1.x) / cross, y: (T2.y - T1.y) / cross };
    const mLenSq = dot(M, M);
    const D = scl(M, halfW);
    const mLen = Math.sqrt(mLenSq);

    let effKind: 'miter' | 'bevel' | 'round';
    let roundClipped = false;
    if (miterLimit * miterLimit > mLenSq) {
      effKind = 'miter';
    } else {
      effKind = joinKind;
      if (effKind === 'round' && mLenSq > 1.0) {
        roundClipped = true;
      }
    }

    const bow = isLinearJoin ? Math.max(halfW * mLen, halfW) : halfW;
    const frameScale = isLinearJoin || effKind === 'miter'
      ? Math.max(halfW, halfW * Math.min(mLen, Math.max(miterLimit, 2.0)))
      : halfW * 2.0;
    const frame = makePointFrame(P, frameScale);

    // cross > 0 (turning left): right side is outer, left side is inner
    // cross < 0 (turning right): left side is outer, right side is inner
    const turnRight = cross <= 0;
    const pOuter1 = turnRight ? prev.pLeftEnd : prev.pRightEnd;
    const pOuter2 = turnRight ? curr.pLeftStart : curr.pRightStart;
    const pInner1 = turnRight ? prev.pRightEnd : prev.pLeftEnd;
    const pInner2 = turnRight ? curr.pRightStart : curr.pLeftStart;
    const nOuter1 = turnRight ? nLeft(T1) : nRight(T1);
    const nOuter2 = turnRight ? nLeft(T2) : nRight(T2);
    const nInner1 = turnRight ? nRight(T1) : nLeft(T1);
    const nInner2 = turnRight ? nRight(T2) : nLeft(T2);

    const pMiter = turnRight ? add(P, D) : sub(P, D);
    const pInnerMiter = turnRight ? sub(P, D) : add(P, D);
    const seamCtrl1 = sub(P, scl(T1, bow));
    const seamCtrl2 = add(P, scl(T2, bow));

    const curves: QuadraticCurve[] = [];
    let qTan1: Vec2 | null = null;
    let qTan2: Vec2 | null = null;

    // 1. Outer boundary curves from pOuter1 -> pOuter2
    if (effKind === 'bevel') {
      curves.push(toLocalCurve(pOuter1, pOuter2, pOuter2, frame));
    } else if (effKind === 'miter') {
      curves.push(toLocalCurve(pOuter1, pMiter, pMiter, frame));
      curves.push(toLocalCurve(pMiter, pOuter2, pOuter2, frame));
    } else {
      // 'round': 2 quadratic circular arcs meeting at P_mid = P + sign * h * normalize(M)
      const invMLen = mLen > 1e-12 ? 1 / mLen : 1;
      const uM = scl(M, (turnRight ? 1 : -1) * invMLen);
      const pMid = add(P, scl(uM, halfW));
      // Tangent at pMid is perpendicular to uM; intersect with (pOuter1, T1) and (pOuter2, -T2)
      const tMid: Vec2 = { x: -uM.y, y: uM.x };
      const c1 = crx(T1, tMid);
      const s1 = Math.abs(c1) > 1e-9 ? crx(sub(pMid, pOuter1), tMid) / c1 : 0;
      qTan1 = add(pOuter1, scl(T1, s1));

      const c2 = crx(T2, tMid);
      const s2 = Math.abs(c2) > 1e-9 ? crx(sub(pMid, pOuter2), tMid) / c2 : 0;
      qTan2 = add(pOuter2, scl(T2, s2));

      curves.push(toLocalCurve(pOuter1, qTan1, pMid, frame));
      curves.push(toLocalCurve(pMid, qTan2, pOuter2, frame));
    }

    // 2. Seam closure curves back to pOuter1
    if (isLinearJoin) {
      curves.push(toLocalCurve(pOuter2, seamCtrl2, pInnerMiter, frame));
      curves.push(toLocalCurve(pInnerMiter, seamCtrl1, pOuter1, frame));
    } else {
      curves.push(toLocalCurve(pOuter2, seamCtrl2, pInner2, frame));
      curves.push(toLocalCurve(pInner2, pInner1, pInner1, frame));
      curves.push(toLocalCurve(pInner1, seamCtrl1, pOuter1, frame));
    }

    const glyphLoc = atlas.allocDirectStrokeCurves(curves);
    const nOutSum = add(nOuter1, nOuter2);
    const nInSum = add(nInner1, nInner2);

    if (isLinearJoin) {
      const vO1 = pushVert(pOuter1, nOuter1, frame, glyphLoc, curves.length);
      const vO2 = pushVert(pOuter2, nOuter2, frame, glyphLoc, curves.length);
      const vIn = pushVert(pInnerMiter, nInSum, frame, glyphLoc, curves.length);

      if (effKind === 'bevel') {
        pushTri(vO1, vO2, vIn);
      } else if (roundClipped && qTan1 && qTan2) {
        const vQ1 = pushVert(qTan1, add(nOuter1, T1), frame, glyphLoc, curves.length);
        const vQ2 = pushVert(qTan2, sub(nOuter2, T2), frame, glyphLoc, curves.length);
        pushTri(vO1, vQ1, vIn);
        pushTri(vQ1, vQ2, vIn);
        pushTri(vQ2, vO2, vIn);
      } else {
        const vM = pushVert(pMiter, nOutSum, frame, glyphLoc, curves.length);
        pushTri(vO1, vM, vIn);
        pushTri(vM, vO2, vIn);
      }
    } else {
      const vO1 = pushVert(pOuter1, nOuter1, frame, glyphLoc, curves.length);
      const vO2 = pushVert(pOuter2, nOuter2, frame, glyphLoc, curves.length);
      const vI1 = pushVert(pInner1, nInner1, frame, glyphLoc, curves.length);
      const vI2 = pushVert(pInner2, nInner2, frame, glyphLoc, curves.length);

      if (effKind === 'bevel') {
        pushTri(vO1, vO2, vI2);
        pushTri(vO1, vI2, vI1);
      } else if (roundClipped && qTan1 && qTan2) {
        const vQ1 = pushVert(qTan1, add(nOuter1, T1), frame, glyphLoc, curves.length);
        const vQ2 = pushVert(qTan2, sub(nOuter2, T2), frame, glyphLoc, curves.length);
        pushTri(vO1, vQ1, vI1);
        pushTri(vQ1, vQ2, vI1);
        pushTri(vQ2, vI2, vI1);
        pushTri(vQ2, vO2, vI2);
      } else {
        const vM = pushVert(pMiter, nOutSum, frame, glyphLoc, curves.length);
        pushTri(vO1, vM, vI1);
        pushTri(vM, vI2, vI1);
        pushTri(vM, vO2, vI2);
      }
    }
  };

  /** True when both segments are straight AND the inner miter lies inside both segments. */
  const canUseLinearJoin = (a: StrokeSegment, b: StrokeSegment): boolean => {
    if (Math.max(Math.abs(a.cross), Math.abs(b.cross)) > EPS_COLLINEAR) return false;
    const c = crx(a.tEnd, b.tStart);
    const absC = Math.abs(c);
    if (absC <= EPS_COLLINEAR) return false;
    const d = dot(a.tEnd, b.tStart);
    const proj = halfW * (1 - d) / absC;
    const lenA = Math.hypot(a.pEnd.x - a.pStart.x, a.pEnd.y - a.pStart.y);
    const lenB = Math.hypot(b.pEnd.x - b.pStart.x, b.pEnd.y - b.pStart.y);
    return Number.isFinite(proj) && proj <= 0.98 * Math.min(lenA, lenB);
  };

  /** Emit a single leaf segment (with turning angle <= 60°) + start join + caps (`sub_14002c0c5`, `sub_14002c3e5`). */
  const emitLeafSegment = (
    origCurve: QuadraticCurve,
    segIn: StrokeSegment,
    prevSeg: StrokeSegment | null,
    nextSeg: StrokeSegment | null,
    startCapIn: StrokeCap | null,
    endCapIn: StrokeCap | null
  ): void => {
    const seg: StrokeSegment = {
      ...segIn,
      pStart: { ...segIn.pStart },
      tStart: { ...segIn.tStart },
      pLeftStart: { ...segIn.pLeftStart },
      pRightStart: { ...segIn.pRightStart },
      pEnd: { ...segIn.pEnd },
      tEnd: { ...segIn.tEnd },
      pLeftEnd: { ...segIn.pLeftEnd },
      pRightEnd: { ...segIn.pRightEnd },
    };
    let startCap = startCapIn;
    let endCap = endCapIn;

    // 1. Start-join dispatch (`sub_14002c0c5`)
    let startLinearJoin = false;
    if (startCap === null && prevSeg) {
      const joinCross = crx(prevSeg.tEnd, seg.tStart);
      if (Math.abs(joinCross) <= EPS_COLLINEAR) {
        if (dot(prevSeg.tEnd, seg.tStart) > 0) {
          seg.pStart = { ...prevSeg.pEnd };
          seg.tStart = { ...prevSeg.tEnd };
          seg.pLeftStart = { ...prevSeg.pLeftEnd };
          seg.pRightStart = { ...prevSeg.pRightEnd };
        } else {
          // 180° reversal
          seg.tStart = scl(prevSeg.tEnd, -1);
          seg.pLeftStart = { ...prevSeg.pRightEnd };
          seg.pRightStart = { ...prevSeg.pLeftEnd };
          startCap = joinKind === 'round' ? 'round' : 'flat';
        }
      } else {
        startLinearJoin = canUseLinearJoin(prevSeg, seg);
        emitJoin(prevSeg, seg, startLinearJoin);
      }
    }

    const endLinearJoin =
      endCap === null &&
      nextSeg !== null &&
      canUseLinearJoin(seg, nextSeg);

    // 2. Offset control points (`sub_14002c3e5`)
    const isStraight = Math.abs(seg.cross) <= EPS_COLLINEAR;
    let cLeft: Vec2;
    let cRight: Vec2;

    if (isStraight) {
      // Fold square caps directly into straight segments (matches slugicon.exe!)
      if (startCap === 'square') {
        const shift = scl(seg.tStart, halfW);
        seg.pStart = sub(seg.pStart, shift);
        seg.pLeftStart = sub(seg.pLeftStart, shift);
        seg.pRightStart = sub(seg.pRightStart, shift);
        startCap = 'flat';
      }
      if (endCap === 'square') {
        const shift = scl(seg.tEnd, halfW);
        seg.pEnd = add(seg.pEnd, shift);
        seg.pLeftEnd = add(seg.pLeftEnd, shift);
        seg.pRightEnd = add(seg.pRightEnd, shift);
        endCap = 'flat';
      }
      cLeft = seg.pLeftStart;
      cRight = seg.pRightEnd;
    } else {
      const invCross = 1 / seg.cross;
      const dL = sub(seg.pLeftEnd, seg.pLeftStart);
      const sL = crx(dL, seg.tEnd) * invCross;
      cLeft = add(seg.pLeftStart, scl(seg.tStart, sL));

      const dR = sub(seg.pRightStart, seg.pRightEnd);
      const sR = crx(seg.tStart, dR) * invCross;
      cRight = add(seg.pRightEnd, scl(seg.tEnd, sR));
    }

    // 3. Pack 4 curves (5 contiguous texels) into curveTexture
    if (!seg.isDegenerate) {
      const frame = makeSegmentFrame(seg, halfW);
      const endClosureCtrl = endCap === 'flat' ? seg.pLeftEnd : add(seg.pEnd, scl(seg.tEnd, halfW));
      const startClosureCtrl = startCap === 'flat' ? seg.pRightStart : sub(seg.pStart, scl(seg.tStart, halfW));

      const curves: QuadraticCurve[] = [
        toLocalCurve(seg.pRightStart, cRight, seg.pRightEnd, frame),
        toLocalCurve(seg.pRightEnd, endClosureCtrl, seg.pLeftEnd, frame),
        toLocalCurve(seg.pLeftEnd, cLeft, seg.pLeftStart, frame),
        toLocalCurve(seg.pLeftStart, startClosureCtrl, seg.pRightStart, frame),
      ];
      const glyphLoc = atlas.allocDirectStrokeCurves(curves);

      // Start vertex pair (left, right)
      let startLPos = seg.pLeftStart;
      let startLNorm = startCap === 'flat' ? sub(nLeft(seg.tStart), seg.tStart) : nLeft(seg.tStart);
      let startRPos = seg.pRightStart;
      let startRNorm = startCap === 'flat' ? sub(nRight(seg.tStart), seg.tStart) : nRight(seg.tStart);

      if (startLinearJoin && prevSeg) {
        const c = crx(prevSeg.tEnd, seg.tStart);
        const D = scl(sub(seg.tStart, prevSeg.tEnd), halfW / c);
        if (c > 0) {
          startLPos = add(prevSeg.pEnd, D);
          startLNorm = add(nLeft(seg.tStart), nLeft(prevSeg.tEnd));
        } else {
          startRPos = sub(prevSeg.pEnd, D);
          startRNorm = add(nRight(seg.tStart), nRight(prevSeg.tEnd));
        }
      }

      // End vertex pair (left, right)
      let endLPos = seg.pLeftEnd;
      let endLNorm = endCap === 'flat' ? add(nLeft(seg.tEnd), seg.tEnd) : nLeft(seg.tEnd);
      let endRPos = seg.pRightEnd;
      let endRNorm = endCap === 'flat' ? add(nRight(seg.tEnd), seg.tEnd) : nRight(seg.tEnd);

      if (endLinearJoin && nextSeg) {
        const c = crx(seg.tEnd, nextSeg.tStart);
        const D = scl(sub(nextSeg.tStart, seg.tEnd), halfW / c);
        if (c > 0) {
          endLPos = add(seg.pEnd, D);
          endLNorm = add(nLeft(seg.tEnd), nLeft(nextSeg.tStart));
        } else {
          endRPos = sub(seg.pEnd, D);
          endRNorm = add(nRight(seg.tEnd), nRight(nextSeg.tStart));
        }
      }

      const vStartL = pushVert(startLPos, startLNorm, frame, glyphLoc, 4);
      const vStartR = pushVert(startRPos, startRNorm, frame, glyphLoc, 4);

      if (isStraight) {
        const vEndL = pushVert(endLPos, endLNorm, frame, glyphLoc, 4);
        const vEndR = pushVert(endRPos, endRNorm, frame, glyphLoc, 4);
        pushTri(vStartL, vEndR, vStartR);
        pushTri(vStartL, vEndL, vEndR);
      } else {
        // Tight curved ribbon envelope (`sub_14006f700`, 5 tangents at step 0.25, 30° mask)
        const ts = [0, 0.25, 0.5, 0.75, 1.0];
        const tans = ts.map((t) => (t === 0 ? seg.tStart : t === 1 ? seg.tEnd : evalQuadTangent(origCurve, t)));
        const mask = [
          true,
          Math.abs(crx(tans[0], tans[2])) > 0.5,
          Math.abs(crx(tans[0], tans[4])) > 0.5,
          Math.abs(crx(tans[2], tans[4])) > 0.5,
          true,
        ];

        const turnRight = seg.cross <= 0;
        let prevL = vStartL;
        let prevR = vStartR;
        let prevPosL = startLPos;
        let prevPosR = startRPos;
        let prevT = seg.tStart;

        for (let k = 1; k <= 4; k++) {
          if (!mask[k]) continue;
          const isLast = k === 4;
          const curT = tans[k];
          let curPosL: Vec2, curPosR: Vec2, curL: number, curR: number;

          if (isLast) {
            curPosL = endLPos;
            curPosR = endRPos;
            curL = pushVert(endLPos, endLNorm, frame, glyphLoc, 4);
            curR = pushVert(endRPos, endRNorm, frame, glyphLoc, 4);
          } else {
            const pt = evalQuad(origCurve, ts[k]);
            const nL = nLeft(curT);
            curPosL = add(pt, scl(nL, halfW));
            curPosR = sub(pt, scl(nL, halfW));
            curL = pushVert(curPosL, nL, frame, glyphLoc, 4);
            curR = pushVert(curPosR, scl(nL, -1), frame, glyphLoc, 4);
          }

          // Compute outer tangent-intersection apex for strictly enclosing curved envelope
          const tc = crx(prevT, curT);
          let apexPos: Vec2;
          let apexNorm: Vec2;
          if (turnRight) {
            apexPos = Math.abs(tc) > 1e-8
              ? add(prevPosL, scl(prevT, crx(sub(curPosL, prevPosL), curT) / tc))
              : scl(add(prevPosL, curPosL), 0.5);
            apexNorm = add(nLeft(prevT), nLeft(curT));
            const vApex = pushVert(apexPos, apexNorm, frame, glyphLoc, 4);
            pushTri(prevL, vApex, prevR);
            pushTri(curL, curR, vApex);
            pushTri(prevR, vApex, curR);
          } else {
            apexPos = Math.abs(tc) > 1e-8
              ? add(prevPosR, scl(prevT, crx(sub(curPosR, prevPosR), curT) / tc))
              : scl(add(prevPosR, curPosR), 0.5);
            apexNorm = add(nRight(prevT), nRight(curT));
            const vApex = pushVert(apexPos, apexNorm, frame, glyphLoc, 4);
            pushTri(prevL, prevR, vApex);
            pushTri(curL, vApex, curR);
            pushTri(prevL, vApex, curL);
          }

          prevL = curL;
          prevR = curR;
          prevPosL = curPosL;
          prevPosR = curPosR;
          prevT = curT;
        }
      }
    }

    // 4. Emit caps (start cap uses reversed tangent & swapped L/R)
    if (startCap !== null && startCap !== 'flat') {
      emitCap(startCap, seg.pStart, scl(seg.tStart, -1), seg.pRightStart, seg.pLeftStart);
    }
    if (endCap !== null && endCap !== 'flat') {
      emitCap(endCap, seg.pEnd, seg.tEnd, seg.pLeftEnd, seg.pRightEnd);
    }
  };

  /** Recursive subdivision when turning angle > 60° (`sub_14002bdd0`, max depth 2 -> up to 4 pieces). */
  const emitSegmentRecursive = (
    curve: QuadraticCurve,
    seg: StrokeSegment,
    prevSeg: StrokeSegment | null,
    nextSeg: StrokeSegment | null,
    startCap: StrokeCap | null,
    endCap: StrokeCap | null,
    depth: number
  ): void => {
    if (!seg.isDegenerate && dot(seg.tStart, seg.tEnd) < 0.5 && depth <= 1) {
      let c0: QuadraticCurve;
      let c1: QuadraticCurve;
      if (Math.abs(seg.cross) <= EPS_COLLINEAR) {
        // 180° hairpin fold: split at exact turnaround apex into 2 straight lines
        const u = { x: curve.x1 - curve.x2, y: curve.y1 - curve.y2 };
        const uLen = Math.hypot(u.x, u.y) || 1;
        const uHat = { x: u.x / uLen, y: u.y / uLen };
        const a = { x: (curve.x1 - curve.x2) + (curve.x3 - curve.x2), y: (curve.y1 - curve.y2) + (curve.y3 - curve.y2) };
        const denom = dot(a, uHat);
        const t = Math.abs(denom) > 1e-12 ? Math.max(0, Math.min(1, dot(u, uHat) / denom)) : 0.5;
        const apex = evalQuad(curve, t);
        c0 = { x1: curve.x1, y1: curve.y1, x2: apex.x, y2: apex.y, x3: apex.x, y3: apex.y, isLine: true };
        c1 = { x1: apex.x, y1: apex.y, x2: curve.x3, y2: curve.y3, x3: curve.x3, y3: curve.y3, isLine: true };
      } else {
        c0 = extractQuadSubcurve(curve, 0, 0.5);
        c1 = extractQuadSubcurve(curve, 0.5, 1.0);
      }
      const s0 = buildStrokeSegment(c0, halfW);
      const s1 = buildStrokeSegment(c1, halfW);
      emitSegmentRecursive(c0, s0, prevSeg, s1, startCap, null, depth + 1);
      emitSegmentRecursive(c1, s1, s0, nextSeg, null, endCap, depth + 1);
      return;
    }
    emitLeafSegment(curve, seg, prevSeg, nextSeg, startCap, endCap);
  };

  /** Emit a single contiguous run of quadratic curves (either a full contour or one ON dash). */
  const emitCurveRun = (curves: QuadraticCurve[], closed: boolean): void => {
    const clean = curves.filter((c) => Math.hypot(c.x3 - c.x1, c.y3 - c.y1) > 1e-7 || Math.hypot(c.x2 - c.x1, c.y2 - c.y1) > 1e-7);
    const n = clean.length;
    if (n === 0) return;

    const segs = clean.map((c) => buildStrokeSegment(c, halfW));
    const isTrulyClosed =
      closed &&
      Math.hypot(clean[0].x1 - clean[n - 1].x3, clean[0].y1 - clean[n - 1].y3) <= 1e-5;

    for (let i = 0; i < n; i++) {
      const prevSeg = i > 0 ? segs[i - 1] : isTrulyClosed ? segs[n - 1] : null;
      const nextSeg = i + 1 < n ? segs[i + 1] : isTrulyClosed ? segs[0] : null;
      const sCap = prevSeg === null ? capStyle : null;
      const eCap = nextSeg === null ? capStyle : null;
      emitSegmentRecursive(clean[i], segs[i], prevSeg, nextSeg, sCap, eCap, 0);
    }
  };

  // Process each contour (with exact Gauss-Legendre dash splitting when dashArray is set!)
  const rawDash = style.dashArray?.filter((d) => d > 0) ?? [];
  const dashes = rawDash.length % 2 === 1 ? rawDash.concat(rawDash) : rawDash;
  const totalDashLen = dashes.reduce((a, b) => a + b, 0);

  for (let ci = 0; ci < contours.length; ci++) {
    const curves = contours[ci].curves;
    if (curves.length === 0) continue;
    const isClosed = closedFlags[ci] ?? false;

    if (dashes.length === 0 || totalDashLen <= 1e-9) {
      emitCurveRun(curves, isClosed);
      continue;
    }

    // Exact 16-interval Gauss-Legendre dash walk (`sub_1400691b7`..`sub_140069eb0`)
    const q = (style.dashOffset ?? 0) / totalDashLen;
    let phase = (q - Math.floor(q)) * totalDashLen;
    let dashIdx = 0;
    while (dashIdx + 1 < dashes.length && phase >= dashes[dashIdx]) {
      phase -= dashes[dashIdx];
      dashIdx++;
    }
    const startDashIdx = dashIdx;
    let remaining = dashes[dashIdx] - phase;

    const onRuns: QuadraticCurve[][] = [];
    let currentRun: QuadraticCurve[] = [];

    for (let k = 0; k < curves.length; k++) {
      const c = curves[k];
      const arcTable = buildArcLengthTable(c);
      const curveLen = arcTable[16];
      if (curveLen <= 1e-9) continue;

      let sPos = 0;
      while (sPos < curveLen - 1e-9) {
        const step = Math.min(curveLen - sPos, remaining);
        const sNext = sPos + step;
        const isOn = (dashIdx & 1) === 0;
        if (isOn) {
          const t0 = invertArcLength(arcTable, sPos);
          const t1 = invertArcLength(arcTable, sNext);
          if (t1 > t0 + 1e-7) {
            currentRun.push(extractQuadSubcurve(c, t0, t1));
          }
        }
        sPos = sNext;
        remaining -= step;
        if (remaining <= 1e-9) {
          if (isOn && currentRun.length > 0) {
            onRuns.push(currentRun);
            currentRun = [];
          }
          dashIdx = (dashIdx + 1) % dashes.length;
          remaining = dashes[dashIdx];
        }
      }
    }
    if (currentRun.length > 0) {
      onRuns.push(currentRun);
    }

    // Closed-contour closing join rule (`((dashIdx[0] | dashIdx[n]) & 1) == 0`):
    // If start and end are both inside ON dashes, merge last run + first run into one continuous run!
    const keepCloseJoin = isClosed && ((startDashIdx | dashIdx) & 1) === 0;
    if (keepCloseJoin && onRuns.length >= 2) {
      const merged = onRuns[onRuns.length - 1].concat(onRuns[0]);
      onRuns[0] = merged;
      onRuns.pop();
      for (const run of onRuns) emitCurveRun(run, false);
    } else if (keepCloseJoin && onRuns.length === 1) {
      emitCurveRun(onRuns[0], true);
    } else {
      for (const run of onRuns) emitCurveRun(run, false);
    }
  }

  const vertexCount = meshVertices.length - firstVertex;
  const triangleCount = Math.floor(meshIndices.length / 3) - firstTriangle;
  if (vertexCount === 0 || triangleCount === 0) return null;

  return { firstVertex, vertexCount, firstTriangle, triangleCount };
}
