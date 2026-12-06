/**
 * High-precision math utilities for OpenSlug WebGPU:
 * - Row-major 4x4 projection/view/model matrices (WebGPU Z in [0, 1], Y-up)
 * - IEEE-754 float16 encoding/decoding
 * - sRGB <-> Linear conversions
 * - 2D convex hull (Andrew's monotone chain) & dynamic polygon vertex miter normals
 */

import type { Affine2D, ColorRGBA, Contour, QuadraticCurve, Vec2 } from './types';

const FLT_MIN = 1.1754943508222875e-38;

// Reusable scratch buffers for float16 conversion without per-call heap allocations
const _f32Buf = new Float32Array(1);
const _u32Buf = new Uint32Array(_f32Buf.buffer);

/**
 * Decode an IEEE-754 binary16 (half-precision float) to a JS number.
 */
export function float16ToFloat32(h: number): number {
  const s = (h & 0x8000) << 16;
  let exp = (h >> 10) & 0x1f;
  let mant = h & 0x03ff;

  if (exp === 0) {
    if (mant === 0) {
      _u32Buf[0] = s;
      return _f32Buf[0];
    }
    // Subnormal half-float -> normalized float32
    exp = 1;
    while ((mant & 0x0400) === 0) {
      mant <<= 1;
      exp--;
    }
    mant &= 0x03ff;
    _u32Buf[0] = s | ((exp + 112) << 23) | (mant << 13);
    return _f32Buf[0];
  }

  if (exp === 31) {
    _u32Buf[0] = s | 0x7f800000 | (mant << 13);
    return _f32Buf[0];
  }

  _u32Buf[0] = s | ((exp + 112) << 23) | (mant << 13);
  return _f32Buf[0];
}

/**
 * Encode a JS number to IEEE-754 binary16 (round-to-nearest-even).
 */
export function float32ToFloat16(val: number): number {
  _f32Buf[0] = val;
  const x = _u32Buf[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127;
  const mant = x & 0x007fffff;

  if (exp === 128) {
    // Inf or NaN
    return sign | 0x7c00 | (mant ? 0x0200 | (mant >>> 13) : 0);
  }
  if (exp > 15) {
    // Overflow to max finite or Inf
    return sign | 0x7c00;
  }
  if (exp >= -14) {
    // Normal half
    const hExp = (exp + 15) << 10;
    const roundBit = 0x00001000;
    let hMant = mant + roundBit;
    if ((mant & 0x00001fff) === roundBit) {
      // Tie: round to even
      hMant -= 1 - ((mant >>> 13) & 1);
    }
    return sign | (hExp + (hMant >>> 13));
  }
  if (exp >= -24) {
    // Subnormal half
    const shift = -14 - exp;
    const m = (mant | 0x00800000) >>> (shift + 13);
    return sign | m;
  }
  return sign;
}

/** Precomputed sRGB byte [0..255] -> linear float [0..1] LUT (matches SlugVulkan.exe). */
export const SRGB_TO_LINEAR_LUT = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  SRGB_TO_LINEAR_LUT[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

export function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

export function linearToSrgb(c: number): number {
  const clamped = Math.max(0, Math.min(1, c));
  return clamped <= 0.0031308 ? clamped * 12.92 : 1.055 * Math.pow(clamped, 1 / 2.4) - 0.055;
}

/** Unpack a little-endian `.slug` RGBA8 u32 (byte0=R, byte1=G, byte2=B, byte3=A) to ColorRGBA. */
export function unpackColorU32(u: number): ColorRGBA {
  return {
    r: (u & 0xff) / 255,
    g: ((u >>> 8) & 0xff) / 255,
    b: ((u >>> 16) & 0xff) / 255,
    a: ((u >>> 24) & 0xff) / 255,
  };
}

/** Pack a ColorRGBA (0..1) into a little-endian RGBA8 u32 for unorm8x4 vertex attribute. */
export function packColorU32(c: ColorRGBA): number {
  const r = Math.max(0, Math.min(255, Math.round(c.r * 255)));
  const g = Math.max(0, Math.min(255, Math.round(c.g * 255)));
  const b = Math.max(0, Math.min(255, Math.round(c.b * 255)));
  const a = Math.max(0, Math.min(255, Math.round(c.a * 255)));
  return (r | (g << 8) | (b << 16) | (a << 24)) >>> 0;
}

export function colorRGB(r: number, g: number, b: number, a = 1): ColorRGBA {
  return { r, g, b, a };
}

export function colorFromHex(hex: string, alpha = 1): ColorRGBA {
  let s = hex.trim();
  if (s.startsWith('#')) s = s.slice(1);
  if (s.length === 3) {
    s = s[0] + s[0] + s[1] + s[1] + s[2] + s[2];
  }
  const n = parseInt(s, 16);
  if (s.length === 8) {
    return {
      r: ((n >>> 24) & 0xff) / 255,
      g: ((n >>> 16) & 0xff) / 255,
      b: ((n >>> 8) & 0xff) / 255,
      a: (n & 0xff) / 255,
    };
  }
  return {
    r: ((n >>> 16) & 0xff) / 255,
    g: ((n >>> 8) & 0xff) / 255,
    b: (n & 0xff) / 255,
    a: alpha,
  };
}

export function identityAffine2D(): Affine2D {
  return { m00: 1, m01: 0, m10: 0, m11: 1, tx: 0, ty: 0 };
}

export function multiplyAffine2D(a: Affine2D, b: Affine2D): Affine2D {
  return {
    m00: a.m00 * b.m00 + a.m01 * b.m10,
    m01: a.m00 * b.m01 + a.m01 * b.m11,
    m10: a.m10 * b.m00 + a.m11 * b.m10,
    m11: a.m10 * b.m01 + a.m11 * b.m11,
    tx: a.m00 * b.tx + a.m01 * b.ty + a.tx,
    ty: a.m10 * b.tx + a.m11 * b.ty + a.ty,
  };
}

/**
 * Invert the upper-left 2x2 Jacobian of an Affine2D matrix.
 * Returns [inv00, inv01, inv10, inv11].
 */
export function invert2x2(m00: number, m01: number, m10: number, m11: number): [number, number, number, number] {
  const det = m00 * m11 - m01 * m10;
  if (Math.abs(det) < 1e-12) {
    return [1, 0, 0, 1];
  }
  const invDet = 1 / det;
  return [m11 * invDet, -m01 * invDet, -m10 * invDet, m00 * invDet];
}

/**
 * 4x4 row-major matrix helpers (matching Slug vertex shader `slug_matrix[4]` row vectors!).
 * Note: Storing 4 row vec4s directly matches `dot(m0, p)`, `dot(m1, p)`, `dot(m2, p)`, `dot(m3, p)`.
 */
export type Mat4RowMajor = Float32Array; // 16 floats: row 0 = [0..3], row 1 = [4..7], row 2 = [8..11], row 3 = [12..15]

export function mat4Identity(): Mat4RowMajor {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
}

export function mat4Multiply(a: Mat4RowMajor, b: Mat4RowMajor, out = new Float32Array(16)): Mat4RowMajor {
  const res = out === a || out === b ? new Float32Array(16) : out;
  for (let r = 0; r < 4; r++) {
    const r4 = r * 4;
    const a0 = a[r4], a1 = a[r4 + 1], a2 = a[r4 + 2], a3 = a[r4 + 3];
    res[r4]     = a0 * b[0] + a1 * b[4] + a2 * b[8]  + a3 * b[12];
    res[r4 + 1] = a0 * b[1] + a1 * b[5] + a2 * b[9]  + a3 * b[13];
    res[r4 + 2] = a0 * b[2] + a1 * b[6] + a2 * b[10] + a3 * b[14];
    res[r4 + 3] = a0 * b[3] + a1 * b[7] + a2 * b[11] + a3 * b[15];
  }
  if (res !== out) out.set(res);
  return out;
}

/**
 * WebGPU orthographic projection matrix (row-major, Z mapped to [0, 1]).
 * Supports both Y-up (`bottom < top`) and Y-down (`top < bottom`).
 */
export function mat4Ortho(
  left: number,
  right: number,
  bottom: number,
  top: number,
  near = -1000,
  far = 1000
): Mat4RowMajor {
  const rl = 1 / (right - left);
  const tb = 1 / (top - bottom);
  const fn = 1 / (near - far);
  return new Float32Array([
    2 * rl, 0, 0, -(right + left) * rl,
    0, 2 * tb, 0, -(top + bottom) * tb,
    0, 0, fn, near * fn,
    0, 0, 0, 1,
  ]);
}

/**
 * WebGPU right-handed perspective projection matrix (row-major, Z mapped to [0, 1]).
 */
export function mat4Perspective(fovYRadians: number, aspect: number, near: number, far: number): Mat4RowMajor {
  const f = 1 / Math.tan(fovYRadians * 0.5);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far * nf, far * near * nf,
    0, 0, -1, 0,
  ]);
}

export function mat4Translation(x: number, y: number, z: number): Mat4RowMajor {
  return new Float32Array([
    1, 0, 0, x,
    0, 1, 0, y,
    0, 0, 1, z,
    0, 0, 0, 1,
  ]);
}

export function mat4Scale(sx: number, sy: number, sz = 1): Mat4RowMajor {
  return new Float32Array([
    sx, 0, 0, 0,
    0, sy, 0, 0,
    0, 0, sz, 0,
    0, 0, 0, 1,
  ]);
}

export function mat4RotationX(rad: number): Mat4RowMajor {
  const c = Math.cos(rad), s = Math.sin(rad);
  return new Float32Array([
    1, 0, 0, 0,
    0, c, -s, 0,
    0, s, c, 0,
    0, 0, 0, 1,
  ]);
}

export function mat4RotationY(rad: number): Mat4RowMajor {
  const c = Math.cos(rad), s = Math.sin(rad);
  return new Float32Array([
    c, 0, s, 0,
    0, 1, 0, 0,
    -s, 0, c, 0,
    0, 0, 0, 1,
  ]);
}

export function mat4RotationZ(rad: number): Mat4RowMajor {
  const c = Math.cos(rad), s = Math.sin(rad);
  return new Float32Array([
    c, -s, 0, 0,
    s, c, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
}

export function mat4LookAt(
  eyeX: number, eyeY: number, eyeZ: number,
  targetX: number, targetY: number, targetZ: number,
  upX = 0, upY = 1, upZ = 0
): Mat4RowMajor {
  let zx = eyeX - targetX, zy = eyeY - targetY, zz = eyeZ - targetZ;
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;

  let xx = upY * zz - upZ * zy;
  let xy = upZ * zx - upX * zz;
  let xz = upX * zy - upY * zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len; xy /= len; xz /= len;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  return new Float32Array([
    xx, xy, xz, -(xx * eyeX + xy * eyeY + xz * eyeZ),
    yx, yy, yz, -(yx * eyeX + yy * eyeY + yz * eyeZ),
    zx, zy, zz, -(zx * eyeX + zy * eyeY + zz * eyeZ),
    0, 0, 0, 1,
  ]);
}

/**
 * Exact quadratic Bézier 1D extremum bounds (matches `slugfont.exe` `sub_1400880e0`/`sub_1400881b0`).
 */
export function quadAxisBounds(p1: number, p2: number, p3: number): [number, number] {
  let lo = p1 < p3 ? p1 : p3;
  let hi = p1 > p3 ? p1 : p3;
  const a = p1 - 2 * p2 + p3;
  if (Math.abs(a) > FLT_MIN) {
    const t = (p1 - p2) / a;
    if (t > 0 && t < 1) {
      const u = 1 - t;
      const ext = u * u * p1 + 2 * t * u * p2 + t * t * p3;
      if (ext < lo) lo = ext;
      if (ext > hi) hi = ext;
    }
  }
  return [lo, hi];
}

/**
 * Exact 16-entry optimal polygon triangulation table verified from `SlugVulkan.exe` (`0x140073500`)
 * and `slugfont.exe` / `slugicon.exe` (`polyInfo >>> 8`).
 * Minimizes internal diagonal length sum to reduce 2x2 GPU quad-helper invocations!
 */
export const SLUG_POLYGON_TRIANGULATIONS: readonly (readonly number[])[] = [
  /*  0 (0x003, N=3) */ [0, 1, 2],
  /*  1 (0x104, N=4) */ [0, 1, 2, 0, 2, 3],
  /*  2 (0x204, N=4) */ [0, 1, 3, 1, 2, 3],
  /*  3 (0x305, N=5) */ [0, 1, 2, 0, 2, 3, 0, 3, 4],
  /*  4 (0x405, N=5) */ [1, 2, 3, 1, 3, 4, 1, 4, 0],
  /*  5 (0x505, N=5) */ [2, 3, 4, 2, 4, 0, 2, 0, 1],
  /*  6 (0x605, N=5) */ [3, 4, 0, 3, 0, 1, 3, 1, 2],
  /*  7 (0x705, N=5) */ [4, 0, 1, 4, 1, 2, 4, 2, 3],
  /*  8 (0x806, N=6) */ [0, 1, 2, 2, 3, 4, 0, 4, 5, 0, 2, 4],
  /*  9 (0x906, N=6) */ [1, 2, 3, 3, 4, 5, 1, 5, 0, 1, 3, 5],
  /* 10 (0xa06, N=6) */ [0, 1, 2, 0, 2, 3, 0, 3, 5, 3, 4, 5],
  /* 11 (0xb06, N=6) */ [0, 1, 2, 0, 2, 5, 2, 3, 5, 3, 4, 5],
  /* 12 (0xc06, N=6) */ [1, 2, 3, 1, 3, 4, 1, 4, 0, 4, 5, 0],
  /* 13 (0xd06, N=6) */ [1, 2, 3, 1, 3, 0, 3, 4, 0, 4, 5, 0],
  /* 14 (0xe06, N=6) */ [2, 3, 4, 2, 4, 5, 2, 5, 1, 5, 0, 1],
  /* 15 (0xf06, N=6) */ [2, 3, 4, 2, 4, 1, 4, 5, 1, 5, 0, 1],
];

/**
 * Compute exact CPU outward miter dilation normals in transformed object space,
 * faithfully porting `SlugVulkan.exe` `BuildGlyphGeometry` (`0x14000F060..0x14000F2B3`).
 *
 * - Skips degenerate adjacent edges (`|e|^2 < 1e-6`, `0x140073A78`).
 * - Transforms edges by `M` before normalizing (exact under skew, rotation, non-uniform scale).
 * - Scales by `sqrt(2 / max((dot(u1, u2) + 1) * |b|^2, 1/1024)) * copysign(1, det(M))`
 *   so reflections / Y-flips stay outward and extreme acute miters clamp smoothly (`<= sqrt(2048)`).
 */
export function computeTransformedMiterNormals(
  emPts: Float32Array,
  vertexCount: number,
  m00: number,
  m01: number,
  m10: number,
  m11: number,
  out?: Float32Array
): Float32Array {
  const normals = out ?? new Float32Array(vertexCount * 2);
  if (vertexCount < 3) return normals;

  // Determine polygon winding in em space and compose with det(M)
  let emArea2 = 0;
  for (let i = 0; i < vertexCount; i++) {
    const j = (i + 1) % vertexCount;
    emArea2 += emPts[i * 2] * emPts[j * 2 + 1] - emPts[j * 2] * emPts[i * 2 + 1];
  }
  const det = m00 * m11 - m01 * m10;
  const sgn = (det < 0 ? -1 : 1) * (emArea2 < 0 ? -1 : 1);

  const EPS_EDGE_SQ = 1e-6;       // 0x140073a78
  const MIN_MITER_DENOM = 1 / 1024; // 0x1400734c0

  for (let i = 0; i < vertexCount; i++) {
    const px = emPts[i * 2];
    const py = emPts[i * 2 + 1];
    let pi = (i + vertexCount - 1) % vertexCount;
    let ni = (i + 1) % vertexCount;

    // Skip degenerate collapsed edges after fp16 quantization or clipping
    let e1x = emPts[pi * 2] - px;
    let e1y = emPts[pi * 2 + 1] - py;
    if (e1x * e1x + e1y * e1y < EPS_EDGE_SQ) {
      pi = (pi + vertexCount - 1) % vertexCount;
      e1x = emPts[pi * 2] - px;
      e1y = emPts[pi * 2 + 1] - py;
    }

    let e2x = px - emPts[ni * 2];
    let e2y = py - emPts[ni * 2 + 1];
    if (e2x * e2x + e2y * e2y < EPS_EDGE_SQ) {
      ni = (ni + 1) % vertexCount;
      e2x = px - emPts[ni * 2];
      e2y = py - emPts[ni * 2 + 1];
    }

    // Transform edges by M into object space, then normalize
    const t1x = m00 * e1x + m01 * e1y;
    const t1y = m10 * e1x + m11 * e1y;
    const l1Sq = t1x * t1x + t1y * t1y;
    const invL1 = l1Sq > FLT_MIN ? 1 / Math.sqrt(l1Sq) : 0;
    const u1x = t1x * invL1;
    const u1y = t1y * invL1;

    const t2x = m00 * e2x + m01 * e2y;
    const t2y = m10 * e2x + m11 * e2y;
    const l2Sq = t2x * t2x + t2y * t2y;
    const invL2 = l2Sq > FLT_MIN ? 1 / Math.sqrt(l2Sq) : 0;
    const u2x = t2x * invL2;
    const u2y = t2y * invL2;

    const bx = -(u1y + u2y);
    const by = u1x + u2x;
    const bLenSq = bx * bx + by * by;
    const denom = Math.max((u1x * u2x + u1y * u2y + 1) * bLenSq, MIN_MITER_DENOM);
    const k = Math.sqrt(2 / denom) * sgn;

    normals[i * 2] = bx * k;
    normals[i * 2 + 1] = by * k;
  }
  return normals;
}

/**
 * Compute outward miter dilation normals for an already-transformed object-space convex polygon.
 */
export function computePolygonDilationNormals(pts: Float32Array, vertexCount: number): Float32Array {
  return computeTransformedMiterNormals(pts, vertexCount, 1, 0, 0, 1);
}

// ============================================================================
// Terathon Exact Optimal Bounding Polygon Solver (slugfont.exe / slugicon.exe)
// ============================================================================

const UNIT_DIR_128_X = new Float32Array(128);
const UNIT_DIR_128_Y = new Float32Array(128);
for (let i = 0; i < 128; i++) {
  const ang = (2 * Math.PI * i) / 128;
  UNIT_DIR_128_X[i] = Math.cos(ang);
  UNIT_DIR_128_Y[i] = Math.sin(ang);
}

export interface OptimalPolygonResult {
  /** Interleaved CCW polygon vertices [x0, y0, ...], or empty Float32Array to fall back to AABB. */
  polygon: Float32Array;
  /** Triangulation pattern code (0..15) indexing SLUG_POLYGON_TRIANGULATIONS. */
  triangulation: number;
}

/**
 * Compute Terathon's exact optimal tight convex bounding polygon (3..6 vertices)
 * faithfully porting `slugfont.exe` (`sub_140051f30`, `sub_140080c40`, `sub_140080530`,
 * `sub_14007fa70`, `sub_14007ec60`) and `slugicon.exe` (`sub_1400398c0`..`sub_1400685d0`):
 *
 * 1. Fast path for single-contour 3- or 4-segment straight polygons (`0x003`, `0x104`/`0x204`).
 * 2. Evaluates **exact quadratic Bézier extrema** along 128 inward unit normals (tangent support lines).
 * 3. Prunes redundant support lines where `|V_{i+1} - V_i|^2 <= 1e-6`.
 * 4. Runs bounded-angle exhaustive optimization across 3-gon (128 dirs) -> 4-gon (64 dirs) ->
 *    [5-gon if maxVerts >= 5] -> [6-gon if maxVerts >= 6] sharing a single `bestCost`:
 *      `Cost(P) = Area(P) + (0.025 * polyEdgeFactor) * minInteriorDiagonalLenSum`
 *    with exact sliver-edge rejection (`k_3 = k_4 = 1/16`, `k_5 = 1/8`, `k_6 = 3/8`) and all 16 triangulations!
 */
export function computeOptimalBoundingPolygon(
  contours: ReadonlyArray<ReadonlyArray<QuadraticCurve>>,
  polyVertexCount = 4,
  polyEdgeFactor = 1.0
): OptimalPolygonResult {
  if (polyVertexCount <= 0 || contours.length === 0) {
    return { polygon: new Float32Array(0), triangulation: 1 };
  }

  // Count total curves and check 3/4 straight-segment single-contour fast path
  let totalCurves = 0;
  let allStraight = true;
  for (let c = 0; c < contours.length; c++) {
    const segs = contours[c];
    totalCurves += segs.length;
    if (allStraight) {
      for (let i = 0; i < segs.length; i++) {
        const s = segs[i];
        if (!s.isLine && (s.x2 !== s.x3 || s.y2 !== s.y3)) {
          allStraight = false;
          break;
        }
      }
    }
  }
  if (contours.length === 1 && totalCurves < 3) {
    return { polygon: new Float32Array(0), triangulation: 1 };
  }

  if (contours.length === 1 && allStraight && (totalCurves === 3 || totalCurves === 4)) {
    const segs = contours[0];
    const vx = new Float32Array(totalCurves);
    const vy = new Float32Array(totalCurves);
    for (let i = 0; i < totalCurves; i++) {
      vx[i] = segs[i].x3;
      vy[i] = segs[i].y3;
    }
    let area2 = 0;
    for (let i = 0; i < totalCurves; i++) {
      const j = (i + 1) % totalCurves;
      area2 += vx[i] * vy[j] - vx[j] * vy[i];
    }
    if (area2 < 0) {
      // Reverse to CCW keeping v[0]
      for (let i = 1, j = totalCurves - 1; i < j; i++, j--) {
        const tx = vx[i]; vx[i] = vx[j]; vx[j] = tx;
        const ty = vy[i]; vy[i] = vy[j]; vy[j] = ty;
      }
    }
    if (totalCurves === 3) {
      return {
        polygon: new Float32Array([vx[0], vy[0], vx[1], vy[1], vx[2], vy[2]]),
        triangulation: 0,
      };
    }
    // Check convexity of 4-gon; if concave or self-intersecting, fall through to support-line hull
    let convex = true;
    for (let i = 0; i < 4; i++) {
      const i1 = (i + 1) & 3;
      const i2 = (i + 2) & 3;
      const cross = (vx[i1] - vx[i]) * (vy[i2] - vy[i1]) - (vy[i1] - vy[i]) * (vx[i2] - vx[i1]);
      if (cross <= 0) { convex = false; break; }
    }
    if (convex) {
      const d02 = (vx[2] - vx[0]) ** 2 + (vy[2] - vy[0]) ** 2;
      const d13 = (vx[3] - vx[1]) ** 2 + (vy[3] - vy[1]) ** 2;
      return {
        polygon: new Float32Array([vx[0], vy[0], vx[1], vy[1], vx[2], vy[2], vx[3], vy[3]]),
        triangulation: d02 <= d13 ? 1 : 2,
      };
    }
  }

  // 1. Evaluate exact quadratic Bézier tangent support lines across 128 unit directions
  const dist = new Float32Array(128);
  dist.fill(Infinity);

  for (let c = 0; c < contours.length; c++) {
    const segs = contours[c];
    for (let s = 0; s < segs.length; s++) {
      const cv = segs[s];
      const x1 = cv.x1, y1 = cv.y1;
      const x2 = cv.x2, y2 = cv.y2;
      const x3 = cv.x3, y3 = cv.y3;
      const isLine = cv.isLine || (x2 === x3 && y2 === y3);

      for (let i = 0; i < 64; i++) {
        const nx = UNIT_DIR_128_X[i];
        const ny = UNIT_DIR_128_Y[i];
        const s1 = nx * x1 + ny * y1;
        const s3 = nx * x3 + ny * y3;
        let dMin = -s1;
        if (-s3 < dMin) dMin = -s3;
        let dMax = s1;
        if (s3 < dMax) dMax = s3;

        if (!isLine) {
          const s2 = nx * x2 + ny * y2;
          const a = s1 - 2 * s2 + s3;
          if (Math.abs(a) > FLT_MIN) {
            const t = (s1 - s2) / a;
            if (t > 0 && t < 1) {
              const u = 1 - t;
              const sExt = u * u * s1 + 2 * t * u * s2 + t * t * s3;
              if (-sExt < dMin) dMin = -sExt;
              if (sExt < dMax) dMax = sExt;
            }
          }
        }
        if (dMin < dist[i]) dist[i] = dMin;
        if (dMax < dist[i + 64]) dist[i + 64] = dMax;
      }
    }
  }

  // Exact AABB from cardinal outward support directions (0=+X maxX, 32=+Y maxY, 64=-X minX, 96=-Y minY)
  const aabbMaxX = -dist[0];
  const aabbMaxY = -dist[32];
  const aabbMinX = dist[64];
  const aabbMinY = dist[96];
  const aabbW = aabbMaxX - aabbMinX;
  const aabbH = aabbMaxY - aabbMinY;
  if (!(aabbW > 1e-6 && aabbH > 1e-6)) {
    return { polygon: new Float32Array(0), triangulation: 1 };
  }

  // For em-space font glyphs (`max(aabbW, aabbH) <= 4`), evaluate in exact raw coordinates
  // matching `slugfont.exe` (`sub_140051f30`) bit-for-bit! For large pixel-space SVG paths
  // (`span > 4`, e.g. 0..2000px), normalize into unit-span coordinates so Terathon's `1e-6`,
  // `0.025`, and `k_N` thresholds stay well-conditioned.
  const rawSpan = aabbW > aabbH ? aabbW : aabbH;
  const needsNorm = rawSpan > 4.0;
  const cx = needsNorm ? (aabbMinX + aabbMaxX) * 0.5 : 0;
  const cy = needsNorm ? (aabbMinY + aabbMaxY) * 0.5 : 0;
  const scale = needsNorm ? rawSpan : 1.0;
  const invScale = 1 / scale;
  const normDist = new Float32Array(128);
  for (let i = 0; i < 128; i++) {
    normDist[i] = needsNorm
      ? (dist[i] + UNIT_DIR_128_X[i] * cx + UNIT_DIR_128_Y[i] * cy) * invScale
      : dist[i];
  }

  const edgeWeight = 0.025 * Math.max(0, polyEdgeFactor); // 0x1400c1ae8
  // Initialize bestCost to +Infinity matching slugfont.exe (`0x1402f1d0c`)
  let bestCost = Infinity;
  let bestN = 0;
  let bestTri = 1;
  const bestVx = new Float32Array(6);
  const bestVy = new Float32Array(6);

  // Helper: prune support lines with stride 1 (128 dirs) or stride 2 (64 dirs)
  const pruneLines = (stride: 1 | 2) => {
    const count = 128 / stride;
    const vx = new Float32Array(count);
    const vy = new Float32Array(count);
    for (let m = 0; m < count; m++) {
      const i0 = m * stride;
      const i1 = ((m + 1) % count) * stride;
      const nx0 = UNIT_DIR_128_X[i0], ny0 = UNIT_DIR_128_Y[i0], d0 = normDist[i0];
      const nx1 = UNIT_DIR_128_X[i1], ny1 = UNIT_DIR_128_Y[i1], d1 = normDist[i1];
      const invDet = 1 / (nx0 * ny1 - ny0 * nx1);
      vx[m] = (ny0 * d1 - ny1 * d0) * invDet;
      vy[m] = (nx1 * d0 - nx0 * d1) * invDet;
    }
    const keptIdx: number[] = [];
    for (let m = 0; m < count; m++) {
      // Line `m` runs from V[prev] = L[m-1] ∩ L[m] to V[m] = L[m] ∩ L[m+1]
      const prev = (m + count - 1) % count;
      const dx = vx[m] - vx[prev];
      const dy = vy[m] - vy[prev];
      if (dx * dx + dy * dy > 1e-6) { // 0x1400c1ae4
        keptIdx.push(m * stride);
      }
    }
    const kLen = keptIdx.length;
    const kNx = new Float32Array(kLen);
    const kNy = new Float32Array(kLen);
    const kD = new Float32Array(kLen);
    const kAng = new Uint16Array(kLen);
    for (let i = 0; i < kLen; i++) {
      const idx = keptIdx[i];
      kNx[i] = UNIT_DIR_128_X[idx];
      kNy[i] = UNIT_DIR_128_Y[idx];
      kD[i] = normDist[idx];
      kAng[i] = idx * 2; // angle byte in [0..254]
    }
    // Precompute pairwise line intersection lookup table (eliminates divisions in nested loops!)
    const interX = new Float32Array(kLen * kLen);
    const interY = new Float32Array(kLen * kLen);
    for (let a = 0; a < kLen; a++) {
      const nxa = kNx[a], nya = kNy[a], da = kD[a];
      const row = a * kLen;
      for (let b = 0; b < kLen; b++) {
        if (a === b) continue;
        const det = nxa * kNy[b] - nya * kNx[b];
        if (Math.abs(det) > 1e-7) {
          const inv = 1 / det;
          interX[row + b] = (nya * kD[b] - kNy[b] * da) * inv;
          interY[row + b] = (kNx[b] * da - nxa * kD[b]) * inv;
        }
      }
    }
    // Precompute angle -> first index >= angle LUT (eliminates O(m) linear skipping in nested loops!)
    const firstGe = new Uint16Array(257);
    let ptr = 0;
    for (let a = 0; a <= 256; a++) {
      while (ptr < kLen && kAng[ptr] < a) ptr++;
      firstGe[a] = ptr;
    }
    return { len: kLen, ang: kAng, interX, interY, firstGe };
  };

  // 2. Optimal 3-gon search (`sub_140080c40`, 128-dir pruned set)
  {
    const L = pruneLines(1);
    const m = L.len;
    const ang = L.ang, ix = L.interX, iy = L.interY;
    for (let i0 = 0; i0 < m; i0++) {
      const a0 = ang[i0];
      if (a0 > 0x70) break;
      const a1Lo = a0 + 0x20, a1Hi = Math.min(0xff, a0 + 0x70);
      const a2LoBase = a0 + 0x90, a2HiBase = Math.min(0xff, a0 + 0xe0);
      const r0 = i0 * m;

      for (let i1 = i0 + 1; i1 < m; i1++) {
        const a1 = ang[i1];
        if (a1 < a1Lo) continue;
        if (a1 > a1Hi) break;
        const v0x = ix[r0 + i1], v0y = iy[r0 + i1];
        const a2Lo = a1 + 0x20 > a2LoBase ? a1 + 0x20 : a2LoBase;
        const a2Hi = a1 + 0x70 < a2HiBase ? a1 + 0x70 : a2HiBase;
        const r1 = i1 * m;

        for (let i2 = i1 + 1; i2 < m; i2++) {
          const a2 = ang[i2];
          if (a2 < a2Lo) continue;
          if (a2 > a2Hi) break;
          const v1x = ix[r1 + i2], v1y = iy[r1 + i2];
          const v2x = ix[i2 * m + i0], v2y = iy[i2 * m + i0];

          const e0x = v1x - v0x, e0y = v1y - v0y;
          const e2x = v0x - v2x, e2y = v0y - v2y;
          const area = 0.5 * (e0x * (-e2y) - e0y * (-e2x));
          if (area <= 0 || area >= bestCost) continue;

          const e1x = v2x - v1x, e1y = v2y - v1y;
          const minSq = Math.min(e0x * e0x + e0y * e0y, e1x * e1x + e1y * e1y, e2x * e2x + e2y * e2y);
          const thresh = 0.0625 * area; // k_3 = 1/16
          if (minSq <= thresh * thresh) continue;

          bestCost = area;
          bestN = 3;
          bestTri = 0;
          bestVx[0] = v0x; bestVy[0] = v0y;
          bestVx[1] = v1x; bestVy[1] = v1y;
          bestVx[2] = v2x; bestVy[2] = v2y;
        }
      }
    }
  }

  // 3. 64-dir pruned set for 4-gon, 5-gon, and 6-gon
  const L64 = pruneLines(2);
  const m = L64.len;
  const ang = L64.ang, ix = L64.interX, iy = L64.interY, firstGe = L64.firstGe;

  // 3a. Optimal 4-gon search (`sub_140080530` / `sub_1400805f4`)
  for (let i0 = 0; i0 < m; i0++) {
    const a0 = ang[i0];
    if (a0 > 0x70) break;
    const a1Lo = a0 + 0x08, a1Hi = Math.min(0xff, a0 + 0x70);
    const a2LoBase = a0 + 0x20, a2HiBase = Math.min(0xff, a0 + 0xf0);
    const a3LoBase = a0 + 0x90, a3HiBase = Math.min(0xff, a0 + 0xf8);
    const r0 = i0 * m;

    const i1Start = Math.max(i0 + 1, firstGe[a1Lo]);
    for (let i1 = i1Start; i1 < m; i1++) {
      const a1 = ang[i1];
      if (a1 > a1Hi) break;
      const v0x = ix[r0 + i1], v0y = iy[r0 + i1];
      const a2Lo = a1 + 0x08 > a2LoBase ? a1 + 0x08 : a2LoBase;
      const a2Hi = a1 + 0x70 < a2HiBase ? a1 + 0x70 : a2HiBase;
      const r1 = i1 * m;

      const i2Start = Math.max(i1 + 1, firstGe[a2Lo]);
      for (let i2 = i2Start; i2 < m; i2++) {
        const a2 = ang[i2];
        if (a2 > a2Hi) break;
        const v1x = ix[r1 + i2], v1y = iy[r1 + i2];
        const a3Lo = a2 + 0x08 > a3LoBase ? a2 + 0x08 : a3LoBase;
        const a3Hi = a2 + 0x70 < a3HiBase ? a2 + 0x70 : a3HiBase;
        const r2 = i2 * m;

        const e0x = v1x - v0x, e0y = v1y - v0y;
        const e0Sq = e0x * e0x + e0y * e0y;

        const i3Start = Math.max(i2 + 1, firstGe[a3Lo]);
        for (let i3 = i3Start; i3 < m; i3++) {
          const a3 = ang[i3];
          if (a3 > a3Hi) break;
          const v2x = ix[r2 + i3], v2y = iy[r2 + i3];
          const v3x = ix[i3 * m + i0], v3y = iy[i3 * m + i0];

          const area = 0.5 * ((v2x - v0x) * (v3y - v1y) - (v2y - v0y) * (v3x - v1x));
          if (area <= 0 || area >= bestCost) continue;

          const e1x = v2x - v1x, e1y = v2y - v1y;
          const e2x = v3x - v2x, e2y = v3y - v2y;
          const e3x = v0x - v3x, e3y = v0y - v3y;
          const e1Sq = e1x * e1x + e1y * e1y;
          const e2Sq = e2x * e2x + e2y * e2y;
          const e3Sq = e3x * e3x + e3y * e3y;
          const thresh = 0.0625 * area; // k_4 = 1/16
          if (Math.min(e0Sq, e1Sq, e2Sq, e3Sq) <= thresh * thresh) continue;

          const d02x = v2x - v0x, d02y = v2y - v0y;
          const d13x = v3x - v1x, d13y = v3y - v1y;
          const d02Sq = d02x * d02x + d02y * d02y;
          const d13Sq = d13x * d13x + d13y * d13y;
          const minDiag = Math.sqrt(d02Sq <= d13Sq ? d02Sq : d13Sq);
          const cost = area + edgeWeight * minDiag;
          if (cost < bestCost) {
            bestCost = cost;
            bestN = 4;
            bestTri = d02Sq <= d13Sq ? 1 : 2;
            bestVx[0] = v0x; bestVy[0] = v0y;
            bestVx[1] = v1x; bestVy[1] = v1y;
            bestVx[2] = v2x; bestVy[2] = v2y;
            bestVx[3] = v3x; bestVy[3] = v3y;
          }
        }
      }
    }
  }

  // 3b. Optimal 5-gon search (`sub_14007fa70` / `sub_14007fb3f`)
  if (polyVertexCount >= 5) {
    for (let i0 = 0; i0 < m; i0++) {
      const a0 = ang[i0];
      if (a0 > 0x50) break;
      const a1Lo = a0 + 0x14, a1Hi = Math.min(0xff, a0 + 0x50);
      const a2LoBase = a0 + 0x10, a2HiBase = Math.min(0xff, a0 + 0xc4);
      const a3LoBase = a0 + 0x60, a3HiBase = Math.min(0xff, a0 + 0xd8);
      const a4LoBase = a0 + 0xb0, a4HiBase = Math.min(0xff, a0 + 0xec);
      const r0 = i0 * m;

      const i1Start = Math.max(i0 + 1, firstGe[a1Lo]);
      for (let i1 = i1Start; i1 < m; i1++) {
        const a1 = ang[i1];
        if (a1 > a1Hi) break;
        const v0x = ix[r0 + i1], v0y = iy[r0 + i1];
        const a2Lo = a1 + 0x14 > a2LoBase ? a1 + 0x14 : a2LoBase;
        const a2Hi = a1 + 0x50 < a2HiBase ? a1 + 0x50 : a2HiBase;
        const r1 = i1 * m;

        const i2Start = Math.max(i1 + 1, firstGe[a2Lo]);
        for (let i2 = i2Start; i2 < m; i2++) {
          const a2 = ang[i2];
          if (a2 > a2Hi) break;
          const v1x = ix[r1 + i2], v1y = iy[r1 + i2];
          const a3Lo = a2 + 0x14 > a3LoBase ? a2 + 0x14 : a3LoBase;
          const a3Hi = a2 + 0x50 < a3HiBase ? a2 + 0x50 : a3HiBase;
          const r2 = i2 * m;
          const e0x = v1x - v0x, e0y = v1y - v0y;
          const e0Sq = e0x * e0x + e0y * e0y;

          const i3Start = Math.max(i2 + 1, firstGe[a3Lo]);
          for (let i3 = i3Start; i3 < m; i3++) {
            const a3 = ang[i3];
            if (a3 > a3Hi) break;
            const v2x = ix[r2 + i3], v2y = iy[r2 + i3];
            const area012 = e0x * (v2y - v0y) - e0y * (v2x - v0x);
            // Lossless convex area bound: remaining CCW triangles have strictly positive area!
            if (area012 <= 0 || area012 >= 2 * bestCost) continue;

            const a4Lo = a3 + 0x14 > a4LoBase ? a3 + 0x14 : a4LoBase;
            const a4Hi = a3 + 0x50 < a4HiBase ? a3 + 0x50 : a4HiBase;
            const r3 = i3 * m;
            const e1x = v2x - v1x, e1y = v2y - v1y;
            const e1Sq = e1x * e1x + e1y * e1y;
            const minE01 = e0Sq < e1Sq ? e0Sq : e1Sq;
            const d02 = Math.hypot(v2x - v0x, v2y - v0y);

            const i4Start = Math.max(i3 + 1, firstGe[a4Lo]);
            for (let i4 = i4Start; i4 < m; i4++) {
              const a4 = ang[i4];
              if (a4 > a4Hi) break;
              const v3x = ix[r3 + i4], v3y = iy[r3 + i4];
              const v4x = ix[i4 * m + i0], v4y = iy[i4 * m + i0];

              const area = 0.5 * (
                area012 +
                (v2x - v0x) * (v3y - v0y) - (v2y - v0y) * (v3x - v0x) +
                (v3x - v0x) * (v4y - v0y) - (v3y - v0y) * (v4x - v0x)
              );
              if (area <= 0 || area >= bestCost) continue;

              const e2x = v3x - v2x, e2y = v3y - v2y;
              const e3x = v4x - v3x, e3y = v4y - v3y;
              const e4x = v0x - v4x, e4y = v0y - v4y;
              const threshSq = (0.125 * area) * (0.125 * area); // k_5 = 1/8
              if (
                minE01 <= threshSq ||
                e2x * e2x + e2y * e2y <= threshSq ||
                e3x * e3x + e3y * e3y <= threshSq ||
                e4x * e4x + e4y * e4y <= threshSq
              ) continue;

              const d03 = Math.hypot(v3x - v0x, v3y - v0y);
              const d13 = Math.hypot(v3x - v1x, v3y - v1y);
              const d14 = Math.hypot(v4x - v1x, v4y - v1y);
              const d24 = Math.hypot(v4x - v2x, v4y - v2y);

              let minSum = d02 + d03, tri = 3;
              let s = d13 + d14; if (s < minSum) { minSum = s; tri = 4; }
              s = d02 + d24; if (s < minSum) { minSum = s; tri = 5; }
              s = d03 + d13; if (s < minSum) { minSum = s; tri = 6; }
              s = d14 + d24; if (s < minSum) { minSum = s; tri = 7; }

              const cost = area + edgeWeight * minSum;
              if (cost < bestCost) {
                bestCost = cost;
                bestN = 5;
                bestTri = tri;
                bestVx[0] = v0x; bestVy[0] = v0y;
                bestVx[1] = v1x; bestVy[1] = v1y;
                bestVx[2] = v2x; bestVy[2] = v2y;
                bestVx[3] = v3x; bestVy[3] = v3y;
                bestVx[4] = v4x; bestVy[4] = v4y;
              }
            }
          }
        }
      }
    }
  }

  // 3c. Optimal 6-gon search (`sub_14007ec60` / `sub_14007ed2c`, 8 non-fan triangulations)
  if (polyVertexCount >= 6) {
    for (let i0 = 0; i0 < m; i0++) {
      const a0 = ang[i0];
      if (a0 > 0x40) break;
      const a1Lo = a0 + 0x14, a1Hi = Math.min(0xff, a0 + 0x40);
      const a2HiBase = Math.min(0xff, a0 + 0xb0);
      const a3LoBase = a0 + 0x40, a3HiBase = Math.min(0xff, a0 + 0xc4);
      const a4LoBase = a0 + 0x80, a4HiBase = Math.min(0xff, a0 + 0xd8);
      const a5LoBase = a0 + 0xc0, a5HiBase = Math.min(0xff, a0 + 0xec);
      const r0 = i0 * m;

      const i1Start = Math.max(i0 + 1, firstGe[a1Lo]);
      for (let i1 = i1Start; i1 < m; i1++) {
        const a1 = ang[i1];
        if (a1 > a1Hi) break;
        const v0x = ix[r0 + i1], v0y = iy[r0 + i1];
        const a2Lo = a1 + 0x14;
        const a2Hi = a1 + 0x40 < a2HiBase ? a1 + 0x40 : a2HiBase;
        const r1 = i1 * m;

        const i2Start = Math.max(i1 + 1, firstGe[a2Lo]);
        for (let i2 = i2Start; i2 < m; i2++) {
          const a2 = ang[i2];
          if (a2 > a2Hi) break;
          const v1x = ix[r1 + i2], v1y = iy[r1 + i2];
          const a3Lo = a2 + 0x14 > a3LoBase ? a2 + 0x14 : a3LoBase;
          const a3Hi = a2 + 0x40 < a3HiBase ? a2 + 0x40 : a3HiBase;
          const r2 = i2 * m;
          const e0x = v1x - v0x, e0y = v1y - v0y;
          const e0Sq = e0x * e0x + e0y * e0y;

          const i3Start = Math.max(i2 + 1, firstGe[a3Lo]);
          for (let i3 = i3Start; i3 < m; i3++) {
            const a3 = ang[i3];
            if (a3 > a3Hi) break;
            const v2x = ix[r2 + i3], v2y = iy[r2 + i3];
            const area012 = e0x * (v2y - v0y) - e0y * (v2x - v0x);
            if (area012 <= 0 || area012 >= 2 * bestCost) continue;

            const a4Lo = a3 + 0x14 > a4LoBase ? a3 + 0x14 : a4LoBase;
            const a4Hi = a3 + 0x40 < a4HiBase ? a3 + 0x40 : a4HiBase;
            const r3 = i3 * m;
            const e1x = v2x - v1x, e1y = v2y - v1y;
            const e1Sq = e1x * e1x + e1y * e1y;
            const minE01 = e0Sq < e1Sq ? e0Sq : e1Sq;
            const d02 = Math.hypot(v2x - v0x, v2y - v0y);

            const i4Start = Math.max(i3 + 1, firstGe[a4Lo]);
            for (let i4 = i4Start; i4 < m; i4++) {
              const a4 = ang[i4];
              if (a4 > a4Hi) break;
              const v3x = ix[r3 + i4], v3y = iy[r3 + i4];
              const tri023 = (v2x - v0x) * (v3y - v0y) - (v2y - v0y) * (v3x - v0x);
              const area0123 = area012 + tri023;
              // Lossless convex area bound: remaining 2 triangles have strictly positive area!
              if (tri023 <= 0 || area0123 >= 2 * bestCost) continue;

              const a5Lo = a4 + 0x14 > a5LoBase ? a4 + 0x14 : a5LoBase;
              const a5Hi = a4 + 0x40 < a5HiBase ? a4 + 0x40 : a5HiBase;
              const r4 = i4 * m;
              const e2x = v3x - v2x, e2y = v3y - v2y;
              const e2Sq = e2x * e2x + e2y * e2y;
              const minE012 = minE01 < e2Sq ? minE01 : e2Sq;
              // Lossless sliver bound: area >= 0.5*area0123 => threshSq >= (0.1875 * area0123)^2
              const minThreshSq = (0.1875 * area0123) * (0.1875 * area0123);
              if (minE012 <= minThreshSq) continue;

              let d03 = -1, d13 = -1;
              const i5Start = Math.max(i4 + 1, firstGe[a5Lo]);
              for (let i5 = i5Start; i5 < m; i5++) {
                const a5 = ang[i5];
                if (a5 > a5Hi) break;
                const v4x = ix[r4 + i5], v4y = iy[r4 + i5];
                const v5x = ix[i5 * m + i0], v5y = iy[i5 * m + i0];

                const area = 0.5 * (
                  area0123 +
                  (v3x - v0x) * (v4y - v0y) - (v3y - v0y) * (v4x - v0x) +
                  (v4x - v0x) * (v5y - v0y) - (v4y - v0y) * (v5x - v0x)
                );
                if (area <= 0 || area >= bestCost) continue;

                const threshSq = (0.375 * area) * (0.375 * area); // k_6 = 3/8
                if (minE012 <= threshSq) continue;
                const e3x = v4x - v3x, e3y = v4y - v3y;
                if (e3x * e3x + e3y * e3y <= threshSq) continue;
                const e4x = v5x - v4x, e4y = v5y - v4y;
                if (e4x * e4x + e4y * e4y <= threshSq) continue;
                const e5x = v0x - v5x, e5y = v0y - v5y;
                if (e5x * e5x + e5y * e5y <= threshSq) continue;

                if (d03 < 0) {
                  d03 = Math.hypot(v3x - v0x, v3y - v0y);
                  d13 = Math.hypot(v3x - v1x, v3y - v1y);
                }
                const d04 = Math.hypot(v4x - v0x, v4y - v0y);
                const d14 = Math.hypot(v4x - v1x, v4y - v1y);
                const d15 = Math.hypot(v5x - v1x, v5y - v1y);
                const d24 = Math.hypot(v4x - v2x, v4y - v2y);
                const d25 = Math.hypot(v5x - v2x, v5y - v2y);
                const d35 = Math.hypot(v5x - v3x, v5y - v3y);

                let minSum = d02 + d04 + d24, tri = 8;
                let s = d13 + d15 + d35; if (s < minSum) { minSum = s; tri = 9; }
                s = d02 + d03 + d35; if (s < minSum) { minSum = s; tri = 10; }
                s = d02 + d25 + d35; if (s < minSum) { minSum = s; tri = 11; }
                s = d04 + d13 + d14; if (s < minSum) { minSum = s; tri = 12; }
                s = d03 + d04 + d13; if (s < minSum) { minSum = s; tri = 13; }
                s = d15 + d24 + d25; if (s < minSum) { minSum = s; tri = 14; }
                s = d14 + d15 + d24; if (s < minSum) { minSum = s; tri = 15; }

                const cost = area + edgeWeight * minSum;
                if (cost < bestCost) {
                  bestCost = cost;
                  bestN = 6;
                  bestTri = tri;
                  bestVx[0] = v0x; bestVy[0] = v0y;
                  bestVx[1] = v1x; bestVy[1] = v1y;
                  bestVx[2] = v2x; bestVy[2] = v2y;
                  bestVx[3] = v3x; bestVy[3] = v3y;
                  bestVx[4] = v4x; bestVy[4] = v4y;
                  bestVx[5] = v5x; bestVy[5] = v5y;
                }
              }
            }
          }
        }
      }
    }
  }

  if (bestN < 3) {
    return { polygon: new Float32Array(0), triangulation: 1 };
  }
  const poly = new Float32Array(bestN * 2);
  for (let i = 0; i < bestN; i++) {
    poly[i * 2] = bestVx[i] * scale + cx;
    poly[i * 2 + 1] = bestVy[i] * scale + cy;
  }
  return { polygon: poly, triangulation: bestTri };
}

/**
 * Compute CCW 2D convex hull from raw points (backward-compatible helper).
 */
export function computeConvexBoundingPolygon(points: Vec2[], maxVertices = 6): Float32Array {
  if (points.length < 3) return new Float32Array(0);
  const segs: QuadraticCurve[] = [];
  for (let i = 0; i < points.length; i++) {
    const a = points[i];
    const b = points[(i + 1) % points.length];
    segs.push({ x1: a.x, y1: a.y, x2: b.x, y2: b.y, x3: b.x, y3: b.y, isLine: true });
  }
  return computeOptimalBoundingPolygon([segs], Math.min(6, Math.max(3, maxVertices)), 1.0).polygon;
}

// ============================================================================
// Terathon Exact Inflection-Splitting Cubic -> Quadratic Bézier Converter
// Verified from `slugfont.exe` (`sub_140089480`..`sub_14008b260`) & `slugicon.exe` (`sub_140080420`..`sub_140082200`)
// ============================================================================

interface Cubic2D {
  x0: number; y0: number;
  x1: number; y1: number;
  x2: number; y2: number;
  x3: number; y3: number;
}

function evalCubicPt(c: Cubic2D, t: number): [number, number] {
  const u = 1 - t;
  const u2 = u * u, t2 = t * t;
  return [
    u2 * u * c.x0 + 3 * u2 * t * c.x1 + 3 * u * t2 * c.x2 + t2 * t * c.x3,
    u2 * u * c.y0 + 3 * u2 * t * c.y1 + 3 * u * t2 * c.y2 + t2 * t * c.y3,
  ];
}

function evalCubicDeriv(c: Cubic2D, t: number): [number, number] {
  const u = 1 - t;
  return [
    3 * (u * u * (c.x1 - c.x0) + 2 * u * t * (c.x2 - c.x1) + t * t * (c.x3 - c.x2)),
    3 * (u * u * (c.y1 - c.y0) + 2 * u * t * (c.y2 - c.y1) + t * t * (c.y3 - c.y2)),
  ];
}

function extractCubicInterval(c: Cubic2D, t0: number, t1: number): Cubic2D {
  const [p0x, p0y] = evalCubicPt(c, t0);
  const [p3x, p3y] = evalCubicPt(c, t1);
  const [d0x, d0y] = evalCubicDeriv(c, t0);
  const [d1x, d1y] = evalCubicDeriv(c, t1);
  const s = (t1 - t0) / 3;
  return {
    x0: p0x, y0: p0y,
    x1: p0x + d0x * s, y1: p0y + d0y * s,
    x2: p3x - d1x * s, y2: p3y - d1y * s,
    x3: p3x, y3: p3y,
  };
}

function fitTangentQuad(c: Cubic2D): QuadraticCurve {
  const EPS_TAN = 1 / 4194304; // 2^-22
  let t0x = c.x1 - c.x0, t0y = c.y1 - c.y0;
  if (t0x * t0x + t0y * t0y < EPS_TAN) {
    t0x = c.x2 - c.x0; t0y = c.y2 - c.y0;
  }
  let t1x = c.x2 - c.x3, t1y = c.y2 - c.y3;
  if (t1x * t1x + t1y * t1y < EPS_TAN) {
    t1x = c.x1 - c.x3; t1y = c.y1 - c.y3;
  }
  const denom = t1x * t0y - t1y * t0x;
  if (Math.abs(denom) < 1e-12) {
    return { x1: c.x0, y1: c.y0, x2: c.x3, y2: c.y3, x3: c.x3, y3: c.y3, isLine: true };
  }
  const c0 = c.x0 * t0y - c.y0 * t0x;
  const c1 = c.x3 * t1y - c.y3 * t1x;
  const inv = 1 / denom;
  return {
    x1: c.x0, y1: c.y0,
    x2: (c0 * t1x - c1 * t0x) * inv,
    y2: (c0 * t1y - c1 * t0y) * inv,
    x3: c.x3, y3: c.y3,
  };
}

function cubicQuadAreaError(c: Cubic2D, q: QuadraticCurve): number {
  let lenC = 0, lenQ = 0, area2C = 0, area2Q = 0;
  let prevCx = c.x0, prevCy = c.y0;
  let prevQx = q.x1, prevQy = q.y1;
  for (let i = 1; i <= 8; i++) {
    const t = i * 0.125;
    const u = 1 - t;
    const [cx, cy] = evalCubicPt(c, t);
    const qx = u * u * q.x1 + 2 * t * u * q.x2 + t * t * q.x3;
    const qy = u * u * q.y1 + 2 * t * u * q.y2 + t * t * q.y3;
    lenC += Math.hypot(cx - prevCx, cy - prevCy);
    lenQ += Math.hypot(qx - prevQx, qy - prevQy);
    area2C += prevCx * cy - prevCy * cx;
    area2Q += prevQx * qy - prevQy * qx;
    prevCx = cx; prevCy = cy;
    prevQx = qx; prevQy = qy;
  }
  const sumL = lenC + lenQ;
  return sumL > FLT_MIN ? Math.abs(area2C - area2Q) / sumL : 0;
}

function approxMonotoneCubic(c: Cubic2D, tol: number): QuadraticCurve[] {
  const q1 = fitTangentQuad(c);
  if (cubicQuadAreaError(c, q1) < tol) return [q1];

  const cL = extractCubicInterval(c, 0, 0.5);
  const cR = extractCubicInterval(c, 0.5, 1);
  const qL = fitTangentQuad(cL);
  const qR = fitTangentQuad(cR);
  if (Math.max(cubicQuadAreaError(cL, qL), cubicQuadAreaError(cR, qR)) < tol) {
    return [qL, qR];
  }

  const c0 = extractCubicInterval(c, 0, 1 / 3);
  const c1 = extractCubicInterval(c, 1 / 3, 2 / 3);
  const c2 = extractCubicInterval(c, 2 / 3, 1);
  return [fitTangentQuad(c0), fitTangentQuad(c1), fitTangentQuad(c2)];
}

/**
 * Convert an arbitrary cubic Bézier `(P0, P1, P2, P3)` into 1..12 G1-continuous quadratic Béziers
 * matching `slugfont.exe` (`sub_140089480`) and `slugicon.exe` (`sub_140080420`, default `tol = 1/1024`).
 */
export function convertCubicToQuadratics(
  x0: number, y0: number,
  x1: number, y1: number,
  x2: number, y2: number,
  x3: number, y3: number,
  tol = 1 / 1024
): QuadraticCurve[] {
  const EPS = 1 / 65536;
  const SPLIT_MIN = 1 / 64;
  const SPLIT_MAX = 63 / 64;

  const minX = Math.min(x0, x1, x2, x3), maxX = Math.max(x0, x1, x2, x3);
  const minY = Math.min(y0, y1, y2, y3), maxY = Math.max(y0, y1, y2, y3);
  const w = maxX - minX, h = maxY - minY;
  if (Math.min(w, h) < EPS) {
    return [{ x1: x0, y1: y0, x2: x3, y2: y3, x3, y3, isLine: true }];
  }

  const scale = Math.max(w, h);
  const invScale = 1 / scale;
  const q1x = (x1 - x0) * invScale, q1y = (y1 - y0) * invScale;
  const q2x = (x2 - x0) * invScale, q2y = (y2 - y0) * invScale;
  const q3x = (x3 - x0) * invScale, q3y = (y3 - y0) * invScale;

  // Exact degree-2 shortcut
  const c3x = q3x + 3 * (q1x - q2x);
  const c3y = q3y + 3 * (q1y - q2y);
  if (Math.max(Math.abs(c3x), Math.abs(c3y)) < EPS) {
    return [{
      x1: x0, y1: y0,
      x2: 1.5 * x1 - 0.5 * x0,
      y2: 1.5 * y1 - 0.5 * y0,
      x3, y3,
    }];
  }

  // Exact inflection polynomial A*t^2 + B*t + C = 0
  const d0 = q1x * q2y - q1y * q2x;
  const d1 = q3x * q1y - q3y * q1x;
  const d2 = q2x * q3y - q2y * q3x;
  const A = 3 * d0 + 2 * d1 + d2;
  const B = -3 * d0 - d1;
  const C = d0;
  if (Math.max(Math.abs(A), Math.abs(B), Math.abs(C)) < EPS) {
    return [{ x1: x0, y1: y0, x2: x3, y2: y3, x3, y3, isLine: true }];
  }

  const splits: number[] = [];
  if (Math.abs(A) > EPS) {
    const tMid = -0.5 * B / A;
    const disc = B * B - 4 * A * C;
    if (disc > FLT_MIN) {
      const s = Math.sqrt(disc);
      const r1 = (-B - s) / (2 * A);
      const r2 = (-B + s) / (2 * A);
      const lo = r1 < r2 ? r1 : r2;
      const hi = r1 < r2 ? r2 : r1;
      if (hi - lo > SPLIT_MIN) {
        if (lo > SPLIT_MIN && lo < SPLIT_MAX) splits.push(lo);
        if (tMid > SPLIT_MIN && tMid < SPLIT_MAX) splits.push(tMid);
        if (hi > SPLIT_MIN && hi < SPLIT_MAX) splits.push(hi);
      } else if (tMid > SPLIT_MIN && tMid < SPLIT_MAX) {
        splits.push(tMid);
      }
    } else if (tMid > SPLIT_MIN && tMid < SPLIT_MAX) {
      splits.push(tMid);
    }
  } else if (Math.abs(B) > EPS) {
    const r = -C / B;
    if (r > SPLIT_MIN && r < SPLIT_MAX) splits.push(r);
  }

  const normCubic: Cubic2D = { x0: 0, y0: 0, x1: q1x, y1: q1y, x2: q2x, y2: q2y, x3: q3x, y3: q3y };
  const knots = [0, ...splits, 1];
  const out: QuadraticCurve[] = [];
  for (let i = 0; i < knots.length - 1; i++) {
    const subC = extractCubicInterval(normCubic, knots[i], knots[i + 1]);
    const quads = approxMonotoneCubic(subC, tol);
    for (const q of quads) {
      out.push({
        x1: q.x1 * scale + x0,
        y1: q.y1 * scale + y0,
        x2: q.x2 * scale + x0,
        y2: q.y2 * scale + y0,
        x3: q.x3 * scale + x0,
        y3: q.y3 * scale + y0,
        isLine: q.isLine,
      });
    }
  }
  if (out.length > 0) {
    out[0].x1 = x0;
    out[0].y1 = y0;
    out[out.length - 1].x3 = x3;
    out[out.length - 1].y3 = y3;
    if (out[out.length - 1].isLine) {
      out[out.length - 1].x2 = x3;
      out[out.length - 1].y2 = y3;
    }
  }
  return out;
}

// ============================================================================
// Terathon Exact Geometric Contour Offsetter (`slugfont.exe` `sub_1400069e0`)
// ============================================================================

/**
 * Expand closed quadratic Bézier contours outward by `outlineSize` with exact miter/bevel/round joins,
 * faithfully porting `slugfont.exe` `sub_1400069e0` (`-outline`, `-miter`, `-bevel`/`-round`).
 * Automatically detects CW vs CCW winding via signed shoelace area so expansion is always outward.
 */
export function offsetContours(
  contours: Contour[],
  outlineSize: number,
  miterLimit = 4.0,
  join: 'bevel' | 'round' = 'bevel'
): Contour[] {
  if (outlineSize <= 0 || contours.length === 0) return [];

  const miter = Math.max(1.0, miterLimit);
  const miterDist = outlineSize * miter;
  const miterThreshSq = miterDist * miterDist - outlineSize * outlineSize;

  // Pass 1: Signed shoelace area across all contours to auto-detect winding
  let signedArea = 0;
  for (const contour of contours) {
    for (const c of contour.curves) {
      signedArea += c.x1 * c.y3 - c.y1 * c.x3;
    }
  }
  // Left normal N(T) = (-Ty, Tx): negate d if CCW (signedArea > 0) so d*N always points outward
  const d = signedArea > 0 ? -outlineSize : outlineSize;

  const unitTan = (dx: number, dy: number): [number, number] => {
    const l = Math.hypot(dx, dy);
    return l > FLT_MIN ? [dx / l, dy / l] : [1, 0];
  };

  const result: Contour[] = [];
  for (const contour of contours) {
    const segs = contour.curves.filter((c) => Math.hypot(c.x3 - c.x1, c.y3 - c.y1) > 1e-7 || Math.hypot(c.x2 - c.x1, c.y2 - c.y1) > 1e-7);
    const n = segs.length;
    if (n === 0) continue;

    // Precompute incoming/outgoing unit tangents for each curve
    const t0x = new Float32Array(n), t0y = new Float32Array(n);
    const t1x = new Float32Array(n), t1y = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const c = segs[i];
      const deg = (c.x2 === c.x1 && c.y2 === c.y1) || (c.x2 === c.x3 && c.y2 === c.y3) || c.isLine;
      const mx = deg ? 0.5 * (c.x1 + c.x3) : c.x2;
      const my = deg ? 0.5 * (c.y1 + c.y3) : c.y2;
      [t0x[i], t0y[i]] = unitTan(mx - c.x1, my - c.y1);
      [t1x[i], t1y[i]] = unitTan(c.x3 - mx, c.y3 - my);
    }

    const outCurves: QuadraticCurve[] = [];
    const firstN0x = -t0y[0], firstN0y = t0x[0];
    let prevEndX = segs[0].x1 + d * firstN0x;
    let prevEndY = segs[0].y1 + d * firstN0y;

    for (let i = 0; i < n; i++) {
      const c = segs[i];
      const T0x = t0x[i], T0y = t0y[i];
      const T1x = t1x[i], T1y = t1y[i];
      const N0x = -T0y, N0y = T0x;
      const N1x = -T1y, N1y = T1x;

      const q1x = c.x1 + d * N0x, q1y = c.y1 + d * N0y;
      const q3x = c.x3 + d * N1x, q3y = c.y3 + d * N1y;
      const cross = T0x * T1y - T0y * T1x;
      let q2x = q1x, q2y = q1y;
      let isLine = true;
      if (Math.abs(cross) > 1 / 65536) {
        const s = ((q3x - q1x) * T1y - (q3y - q1y) * T1x) / cross;
        q2x = q1x + s * T0x;
        q2y = q1y + s * T0y;
        isLine = false;
      }

      outCurves.push(
        isLine
          ? { x1: prevEndX, y1: prevEndY, x2: q1x, y2: q1y, x3: q3x, y3: q3y, isLine: true }
          : { x1: prevEndX, y1: prevEndY, x2: q2x, y2: q2y, x3: q3x, y3: q3y }
      );

      // Join to next curve
      const next = (i + 1) % n;
      const T2x = t0x[next], T2y = t0y[next];
      const N2x = -T2y, N2y = T2x;
      const q1NextX = c.x3 + d * N2x;
      const q1NextY = c.y3 + d * N2y;

      const dotT = T1x * T2x + T1y * T2y;
      if (dotT >= 63 / 64) {
        prevEndX = q3x;
        prevEndY = q3y;
      } else {
        const jCross = T1x * T2y - T1y * T2x;
        const t = Math.abs(jCross) > FLT_MIN
          ? ((q1NextX - q3x) * N1x + (q1NextY - q3y) * N1y) / jCross
          : 0;
        if (t <= 0) {
          // Concave inner corner: straight connector (`Q2 = Q1`, matching slugfont.exe 0x1400069e0)
          outCurves.push({ x1: q3x, y1: q3y, x2: q3x, y2: q3y, x3: q1NextX, y3: q1NextY, isLine: true });
        } else if (t * t < miterThreshSq) {
          // Miter within limit
          const mx = q1NextX - t * T2x;
          const my = q1NextY - t * T2y;
          outCurves.push({ x1: q3x, y1: q3y, x2: q3x, y2: q3y, x3: mx, y3: my, isLine: true });
          outCurves.push({ x1: mx, y1: my, x2: q1NextX, y2: q1NextY, x3: q1NextX, y3: q1NextY, isLine: true });
        } else {
          // Miter limit exceeded -> bevel or round fillet
          const [Bx, By] = unitTan(T1x - T2x, T1y - T2y);
          const denom = T1x * Bx + T1y * By;
          const s = Math.abs(denom) > FLT_MIN ? (miterDist - d * (N1x * Bx + N1y * By)) / denom : 0;
          const b1x = q3x + s * T1x, b1y = q3y + s * T1y;
          const b2x = q1NextX - s * T2x, b2y = q1NextY - s * T2y;
          if (join === 'bevel') {
            outCurves.push({ x1: q3x, y1: q3y, x2: q3x, y2: q3y, x3: b1x, y3: b1y, isLine: true });
            outCurves.push({ x1: b1x, y1: b1y, x2: b1x, y2: b1y, x3: b2x, y3: b2y, isLine: true });
            outCurves.push({ x1: b2x, y1: b2y, x2: q1NextX, y2: q1NextY, x3: q1NextX, y3: q1NextY, isLine: true });
          } else {
            const hx = 0.5 * (b1x + b2x), hy = 0.5 * (b1y + b2y);
            const halfChord = Math.hypot(hx - b1x, hy - b1y);
            const r = s - halfChord;
            if (r <= 1 / 1024) {
              outCurves.push({ x1: q3x, y1: q3y, x2: b1x, y2: b1y, x3: hx, y3: hy });
              outCurves.push({ x1: hx, y1: hy, x2: b2x, y2: b2y, x3: q1NextX, y3: q1NextY });
            } else {
              const a1x = q3x + r * T1x, a1y = q3y + r * T1y;
              const a2x = q1NextX - r * T2x, a2y = q1NextY - r * T2y;
              outCurves.push({ x1: q3x, y1: q3y, x2: q3x, y2: q3y, x3: a1x, y3: a1y, isLine: true });
              outCurves.push({ x1: a1x, y1: a1y, x2: b1x, y2: b1y, x3: hx, y3: hy });
              outCurves.push({ x1: hx, y1: hy, x2: b2x, y2: b2y, x3: a2x, y3: a2y });
              outCurves.push({ x1: a2x, y1: a2y, x2: q1NextX, y2: q1NextY, x3: q1NextX, y3: q1NextY, isLine: true });
            }
          }
        }
        prevEndX = q1NextX;
        prevEndY = q1NextY;
      }
    }

    // Patch first curve start point with final join endpoint for bit-exact closure
    if (outCurves.length > 0) {
      outCurves[0].x1 = prevEndX;
      outCurves[0].y1 = prevEndY;
      result.push({ curves: outCurves });
    }
  }
  return result;
}
