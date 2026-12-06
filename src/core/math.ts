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

// Lazily initialized exact 65536-entry IEEE-754 binary16 -> float32 lookup table (256 KiB).
let _f16ToF32Lut: Float32Array | null = null;

function buildF16ToF32Lut(): Float32Array {
  const lut = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = h & 0x03ff;
    if (exp === 0) {
      if (mant === 0) {
        _u32Buf[0] = s;
      } else {
        exp = 1;
        while ((mant & 0x0400) === 0) {
          mant <<= 1;
          exp--;
        }
        mant &= 0x03ff;
        _u32Buf[0] = s | ((exp + 112) << 23) | (mant << 13);
      }
    } else if (exp === 31) {
      _u32Buf[0] = s | 0x7f800000 | (mant << 13);
    } else {
      _u32Buf[0] = s | ((exp + 112) << 23) | (mant << 13);
    }
    lut[h] = _f32Buf[0];
  }
  _f16ToF32Lut = lut;
  return lut;
}

/**
 * Decode an IEEE-754 binary16 (half-precision float) to a JS number.
 */
export function float16ToFloat32(h: number): number {
  return (_f16ToF32Lut ?? buildF16ToF32Lut())[h & 0xffff];
}

/**
 * Encode a JS number to IEEE-754 binary16 (round-to-nearest-even).
 */
export function float32ToFloat16(val: number): number {
  _f32Buf[0] = val;
  const x = _u32Buf[0];
  const sign = (x >>> 16) & 0x8000;
  const rawExp = (x >>> 23) & 0xff;
  const mant = x & 0x007fffff;

  // Fast path (~99.9% of inputs): normal half-precision range rawExp in [113..142] (exp in [-14..15])
  if (((rawExp - 113) >>> 0) <= 29) {
    const hExp = (rawExp - 112) << 10;
    let hMant = mant + 0x00001000;
    if ((mant & 0x00001fff) === 0x00001000) {
      // Tie: round to even
      hMant -= 1 - ((mant >>> 13) & 1);
    }
    return sign | (hExp + (hMant >>> 13));
  }

  if (rawExp === 255) {
    // Inf or NaN
    return sign | 0x7c00 | (mant ? 0x0200 | (mant >>> 13) : 0);
  }
  if (rawExp > 142) {
    // Overflow to Inf
    return sign | 0x7c00;
  }
  if (rawExp >= 103) {
    // Subnormal half (exp in [-24..-15])
    const shift = 113 - rawExp;
    return sign | ((mant | 0x00800000) >>> (shift + 13));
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
  const cr = c.r;
  const cg = c.g;
  const cb = c.b;
  const ca = c.a;
  const r = cr <= 0 ? 0 : cr >= 1 ? 255 : (cr * 255 + 0.5) | 0;
  const g = cg <= 0 ? 0 : cg >= 1 ? 255 : (cg * 255 + 0.5) | 0;
  const b = cb <= 0 ? 0 : cb >= 1 ? 255 : (cb * 255 + 0.5) | 0;
  const a = ca <= 0 ? 0 : ca >= 1 ? 255 : (ca * 255 + 0.5) | 0;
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
  const lastIdx = vertexCount - 1;
  for (let i = 0; i < lastIdx; i++) {
    const i2 = i * 2;
    emArea2 += emPts[i2] * emPts[i2 + 3] - emPts[i2 + 2] * emPts[i2 + 1];
  }
  emArea2 += emPts[lastIdx * 2] * emPts[1] - emPts[0] * emPts[lastIdx * 2 + 1];

  const det = m00 * m11 - m01 * m10;
  const sgn = (det < 0 ? -1 : 1) * (emArea2 < 0 ? -1 : 1);

  const EPS_EDGE_SQ = 1e-6;       // 0x140073a78
  const MIN_MITER_DENOM = 1 / 1024; // 0x1400734c0

  // Fast path: normalize each polygon edge ONCE (instead of twice per adjacent vertex) when
  // no edge is collapsed (< 1e-6) — bit-identical to per-vertex evaluation, 1/3 fewer sqrts!
  if (vertexCount <= 16) {
    let anyCollapsed = false;
    for (let i = 0; i < vertexCount; i++) {
      const i2 = i * 2;
      const n2 = i === lastIdx ? 0 : i2 + 2;
      const ex = emPts[i2] - emPts[n2];
      const ey = emPts[i2 + 1] - emPts[n2 + 1];
      if (ex * ex + ey * ey < EPS_EDGE_SQ) {
        anyCollapsed = true;
        break;
      }
      const tx = m00 * ex + m01 * ey;
      const ty = m10 * ex + m11 * ey;
      const lSq = tx * tx + ty * ty;
      const invL = lSq > FLT_MIN ? 1 / Math.sqrt(lSq) : 0;
      _miterUx[i] = tx * invL;
      _miterUy[i] = ty * invL;
    }

    if (!anyCollapsed) {
      for (let i = 0; i < vertexCount; i++) {
        const pi = i === 0 ? lastIdx : i - 1;
        const u1x = _miterUx[pi];
        const u1y = _miterUy[pi];
        const u2x = _miterUx[i];
        const u2y = _miterUy[i];

        const bx = -(u1y + u2y);
        const by = u1x + u2x;
        const bLenSq = bx * bx + by * by;
        const denom = (u1x * u2x + u1y * u2y + 1) * bLenSq;
        const clampedDenom = denom > MIN_MITER_DENOM ? denom : MIN_MITER_DENOM;
        const k = Math.sqrt(2 / clampedDenom) * sgn;

        const i2 = i * 2;
        normals[i2] = bx * k;
        normals[i2 + 1] = by * k;
      }
      return normals;
    }
  }

  for (let i = 0; i < vertexCount; i++) {
    const i2 = i * 2;
    const px = emPts[i2];
    const py = emPts[i2 + 1];
    let pi = i === 0 ? lastIdx : i - 1;
    let ni = i === lastIdx ? 0 : i + 1;

    // Skip degenerate collapsed edges after fp16 quantization or clipping
    let e1x = emPts[pi * 2] - px;
    let e1y = emPts[pi * 2 + 1] - py;
    if (e1x * e1x + e1y * e1y < EPS_EDGE_SQ) {
      pi = pi === 0 ? lastIdx : pi - 1;
      e1x = emPts[pi * 2] - px;
      e1y = emPts[pi * 2 + 1] - py;
    }

    let e2x = px - emPts[ni * 2];
    let e2y = py - emPts[ni * 2 + 1];
    if (e2x * e2x + e2y * e2y < EPS_EDGE_SQ) {
      ni = ni === lastIdx ? 0 : ni + 1;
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
    const denom = (u1x * u2x + u1y * u2y + 1) * bLenSq;
    const clampedDenom = denom > MIN_MITER_DENOM ? denom : MIN_MITER_DENOM;
    const k = Math.sqrt(2 / clampedDenom) * sgn;

    normals[i2] = bx * k;
    normals[i2 + 1] = by * k;
  }
  return normals;
}

const _miterUx = new Float64Array(16);
const _miterUy = new Float64Array(16);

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
const SIN_128 = new Float64Array(128);
for (let i = 0; i < 128; i++) {
  const ang = (2 * Math.PI * i) / 128;
  UNIT_DIR_128_X[i] = Math.cos(ang);
  UNIT_DIR_128_Y[i] = Math.sin(ang);
  SIN_128[i] = Math.sin(ang);
}

/** Exact lossless lower bound on 6-gon minDiagSum(P) for any valid 6-gon with Area(P) >= A.
 *  All 6-gon angle steps satisfy Δa <= 0x40 (90°), so every interior angle is >= 90°,
 *  and sliver rejection enforces |e_k| > 0.375 * A => ear chords >= sqrt(2)*0.375*A (> 0.53*A). */
function diagLowerBound6(area: number): number {
  const m6 = 0.53 * area;
  const rem = area - 0.5 * m6 * m6;
  const zig = rem > 0 ? m6 + 2 * Math.sqrt(rem) : 2 * Math.sqrt(area);
  const cen = 2.75 * Math.sqrt(area);
  return zig < cen ? zig : cen;
}

/** Invert `A + w * diagLowerBound6(A) <= cost` to an upper bound on feasible Area(P). */
function maxAreaFromCost6(cost: number, w: number): number {
  if (!(w > 0) || !Number.isFinite(cost) || cost <= 0) return cost;
  let lo = 0;
  let hi = cost;
  for (let it = 0; it < 26; it++) {
    const mid = 0.5 * (lo + hi);
    if (mid + w * diagLowerBound6(mid) <= cost) lo = mid;
    else hi = mid;
  }
  return hi;
}

/** Exact inverse of `A + 1.634 * w * sqrt(A) <= cost` for valid 5-gons (all interior angles >= 67.5°). */
function maxAreaFromCost5(cost: number, w: number): number {
  if (!(w > 0) || !Number.isFinite(cost) || cost <= 0) return cost;
  const b = 0.817 * w;
  const s = Math.sqrt(b * b + cost) - b;
  return s * s;
}

export interface OptimalPolygonResult {
  /** Interleaved CCW polygon vertices [x0, y0, ...], or empty Float32Array to fall back to AABB. */
  polygon: Float32Array;
  /** Triangulation pattern code (0..15) indexing SLUG_POLYGON_TRIANGULATIONS. */
  triangulation: number;
}

// Reusable module-level scratch buffers for `computeOptimalBoundingPolygon` (synchronous, non-reentrant)
const _polyDist = new Float32Array(128);
const _polyNormDist = new Float32Array(128);
const _polyBestVx = new Float32Array(6);
const _polyBestVy = new Float32Array(6);
const _pVx = new Float32Array(128);
const _pVy = new Float32Array(128);
const _pKeptIdx = new Int32Array(128);
const _pNx = new Float32Array(128);
const _pNy = new Float32Array(128);
const _pD = new Float32Array(128);
const _pAng = new Uint16Array(128);
const _pInterX = new Float32Array(128 * 128);
const _pInterY = new Float32Array(128 * 128);
const _pFirstGe = new Uint16Array(257);
const _hVertX = new Float32Array(128);
const _hVertY = new Float32Array(128);
const _hPrefCross = new Float64Array(257);
const _capArea = new Float64Array(64 * 64);
const _minCap1 = new Float64Array(64);
const _minCap2 = new Float64Array(64);
const _minCap3 = new Float64Array(64);
const _minCap4 = new Float64Array(64);
const _minCap5 = new Float64Array(64);
const _argCap2 = new Int32Array(64);
const _argCap3 = new Int32Array(64);
const _argCap4 = new Int32Array(64);
const _argCap5 = new Int32Array(64);
const _EMPTY_F32 = new Float32Array(0);

// Growable flat point/curve scratch buffers for support-line evaluation
let _ptCap = 256;
let _ptX = new Float64Array(_ptCap);
let _ptY = new Float64Array(_ptCap);
let _qCap = 256;
let _qX1 = new Float64Array(_qCap);
let _qY1 = new Float64Array(_qCap);
let _qX2 = new Float64Array(_qCap);
let _qY2 = new Float64Array(_qCap);
let _qX3 = new Float64Array(_qCap);
let _qY3 = new Float64Array(_qCap);

function ensurePolyPtCap(need: number): void {
  if (need <= _ptCap) return;
  let next = _ptCap * 2;
  while (next < need) next *= 2;
  const nx = new Float64Array(next); nx.set(_ptX);
  const ny = new Float64Array(next); ny.set(_ptY);
  _ptX = nx; _ptY = ny; _ptCap = next;
}

function ensurePolyQuadCap(need: number): void {
  if (need <= _qCap) return;
  let next = _qCap * 2;
  while (next < need) next *= 2;
  const x1 = new Float64Array(next); x1.set(_qX1);
  const y1 = new Float64Array(next); y1.set(_qY1);
  const x2 = new Float64Array(next); x2.set(_qX2);
  const y2 = new Float64Array(next); y2.set(_qY2);
  const x3 = new Float64Array(next); x3.set(_qX3);
  const y3 = new Float64Array(next); y3.set(_qY3);
  _qX1 = x1; _qY1 = y1; _qX2 = x2; _qY2 = y2; _qX3 = x3; _qY3 = y3; _qCap = next;
}

/**
 * Compute Terathon's exact optimal tight convex bounding polygon (3..6 vertices)
 * faithfully porting `slugfont.exe` (`sub_140051f30`, `sub_140080c40`, `sub_140080530`,
 * `sub_14007fa70`, `sub_14007ec60`) and `slugicon.exe` (`sub_1400398c0`..`sub_1400685d0`):
 *
 * 1. Fast path for single-contour 3- or 4-segment straight polygons (`0x003`, `0x104`/`0x204`).
 * 2. Evaluates **exact quadratic Bézier extrema** along 128 inward unit normals (tangent support lines).
 * 3. Prunes redundant support lines where `|V_{i+1} - V_i|^2 <= 1e-6`.
 * 4. Runs lossless cap-area DP branch-and-bound over 3-gon (128 dirs) -> 4-gon (64 dirs) ->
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
    return { polygon: _EMPTY_F32, triangulation: 1 };
  }

  // Count total curves, check 3/4 straight-segment fast path, and pack unique endpoints + non-line curves
  let totalCurves = 0;
  let allStraight = true;
  let ptCount = 0;
  let qCount = 0;

  for (let c = 0; c < contours.length; c++) {
    const segs = contours[c];
    const sLen = segs.length;
    totalCurves += sLen;
    ensurePolyPtCap(ptCount + sLen * 2);
    ensurePolyQuadCap(qCount + sLen);
    let prevX = NaN;
    let prevY = NaN;
    for (let i = 0; i < sLen; i++) {
      const s = segs[i];
      const x1 = s.x1, y1 = s.y1, x2 = s.x2, y2 = s.y2, x3 = s.x3, y3 = s.y3;
      if (x1 !== prevX || y1 !== prevY) {
        _ptX[ptCount] = x1;
        _ptY[ptCount] = y1;
        ptCount++;
      }
      _ptX[ptCount] = x3;
      _ptY[ptCount] = y3;
      ptCount++;
      prevX = x3;
      prevY = y3;

      const isLine = s.isLine || (x2 === x3 && y2 === y3);
      if (!isLine) {
        allStraight = false;
        _qX1[qCount] = x1; _qY1[qCount] = y1;
        _qX2[qCount] = x2; _qY2[qCount] = y2;
        _qX3[qCount] = x3; _qY3[qCount] = y3;
        qCount++;
      }
    }
  }
  if (contours.length === 1 && totalCurves < 3) {
    return { polygon: _EMPTY_F32, triangulation: 1 };
  }

  if (contours.length === 1 && allStraight && (totalCurves === 3 || totalCurves === 4)) {
    const segs = contours[0];
    const vx = _polyBestVx;
    const vy = _polyBestVy;
    for (let i = 0; i < totalCurves; i++) {
      vx[i] = segs[i].x3;
      vy[i] = segs[i].y3;
    }
    let area2 = 0;
    for (let i = 0; i < totalCurves; i++) {
      const j = i + 1 < totalCurves ? i + 1 : 0;
      area2 += vx[i] * vy[j] - vx[j] * vy[i];
    }
    if (area2 < 0) {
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
    let convex = true;
    for (let i = 0; i < 4; i++) {
      const i1 = (i + 1) & 3;
      const i2 = (i + 2) & 3;
      const cross = (vx[i1] - vx[i]) * (vy[i2] - vy[i1]) - (vy[i1] - vy[i]) * (vx[i2] - vx[i1]);
      if (cross <= 0) { convex = false; break; }
    }
    if (convex) {
      const dx02 = vx[2] - vx[0], dy02 = vy[2] - vy[0];
      const dx13 = vx[3] - vx[1], dy13 = vy[3] - vy[1];
      const d02 = dx02 * dx02 + dy02 * dy02;
      const d13 = dx13 * dx13 + dy13 * dy13;
      return {
        polygon: new Float32Array([vx[0], vy[0], vx[1], vy[1], vx[2], vy[2], vx[3], vy[3]]),
        triangulation: d02 <= d13 ? 1 : 2,
      };
    }
  }

  // 1. Evaluate exact quadratic Bézier tangent support lines across 128 unit directions.
  // Outer loop over 64 direction pairs keeps (nx, ny, dMin, dMax) in registers; quadratic interior
  // extrema are skipped whenever control point p2 cannot beat the endpoint hull (`sExt` lies in conv(s1,s2,s3)).
  const dist = _polyDist;
  const ptX = _ptX, ptY = _ptY;
  const qx1 = _qX1, qy1 = _qY1, qx2 = _qX2, qy2 = _qY2, qx3 = _qX3, qy3 = _qY3;

  for (let i = 0; i < 64; i++) {
    const nx = UNIT_DIR_128_X[i];
    const ny = UNIT_DIR_128_Y[i];
    let dMin = Infinity;
    let dMax = Infinity;

    for (let p = 0; p < ptCount; p++) {
      const s = nx * ptX[p] + ny * ptY[p];
      if (-s < dMin) dMin = -s;
      if (s < dMax) dMax = s;
    }

    for (let q = 0; q < qCount; q++) {
      const s2 = nx * qx2[q] + ny * qy2[q];
      // Exact convex-hull proof: B(t) in [min(s1,s2,s3), max(s1,s2,s3)], and s1/s3 already updated dMin/dMax.
      // Thus an interior extremum can improve dMin or dMax only when -s2 < dMin or s2 < dMax.
      if (-s2 < dMin + 1e-5 || s2 < dMax + 1e-5) {
        const s1 = nx * qx1[q] + ny * qy1[q];
        const s3 = nx * qx3[q] + ny * qy3[q];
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
    }

    dist[i] = dMin;
    dist[i + 64] = dMax;
  }

  // Exact AABB from cardinal outward support directions (0=+X maxX, 32=+Y maxY, 64=-X minX, 96=-Y minY)
  const aabbMaxX = -dist[0];
  const aabbMaxY = -dist[32];
  const aabbMinX = dist[64];
  const aabbMinY = dist[96];
  const aabbW = aabbMaxX - aabbMinX;
  const aabbH = aabbMaxY - aabbMinY;
  if (!(aabbW > 1e-6 && aabbH > 1e-6)) {
    return { polygon: _EMPTY_F32, triangulation: 1 };
  }

  // Normalize large pixel-space SVG paths (`span > 4`) into unit-span coordinates
  const rawSpan = aabbW > aabbH ? aabbW : aabbH;
  const needsNorm = rawSpan > 4.0;
  const cx = needsNorm ? (aabbMinX + aabbMaxX) * 0.5 : 0;
  const cy = needsNorm ? (aabbMinY + aabbMaxY) * 0.5 : 0;
  const scale = needsNorm ? rawSpan : 1.0;
  const invScale = 1 / scale;
  const normDist = _polyNormDist;
  if (needsNorm) {
    for (let i = 0; i < 128; i++) {
      normDist[i] = (dist[i] + UNIT_DIR_128_X[i] * cx + UNIT_DIR_128_Y[i] * cy) * invScale;
    }
  } else {
    normDist.set(dist);
  }

  const edgeWeight = 0.025 * (polyEdgeFactor > 0 ? polyEdgeFactor : 0); // 0x1400c1ae8
  let bestCost = Infinity;
  let bestN = 0;
  let bestTri = 1;
  const bestVx = _polyBestVx;
  const bestVy = _polyBestVy;

  // Helper: prune support lines with stride 1 (128 dirs) or stride 2 (64 dirs) into reusable scratch buffers.
  // Stride 1 skips building the 128×128 intersection matrix entirely — 3-gon uses the exact analytic
  // altitude formula `Area(L0,L1,L2) = h^2 * sin(a1-a0) / (2 * sin(a2-a1) * sin(a0-a2))` and computes
  // vertices only for candidates passing the filter!
  const pruneLines = (stride: 1 | 2): number => {
    const count = 128 / stride;
    const vx = _pVx;
    const vy = _pVy;
    for (let m = 0; m < count; m++) {
      const i0 = m * stride;
      const i1 = (m + 1 < count ? m + 1 : 0) * stride;
      const nx0 = UNIT_DIR_128_X[i0], ny0 = UNIT_DIR_128_Y[i0], d0 = normDist[i0];
      const nx1 = UNIT_DIR_128_X[i1], ny1 = UNIT_DIR_128_Y[i1], d1 = normDist[i1];
      const invDet = 1 / (nx0 * ny1 - ny0 * nx1);
      vx[m] = (ny0 * d1 - ny1 * d0) * invDet;
      vy[m] = (nx1 * d0 - nx0 * d1) * invDet;
    }
    let kLen = 0;
    for (let m = 0; m < count; m++) {
      const prev = m === 0 ? count - 1 : m - 1;
      const dx = vx[m] - vx[prev];
      const dy = vy[m] - vy[prev];
      if (dx * dx + dy * dy > 1e-6) { // 0x1400c1ae4
        _pKeptIdx[kLen++] = m * stride;
      }
    }
    const kNx = _pNx, kNy = _pNy, kD = _pD, kAng = _pAng;
    for (let i = 0; i < kLen; i++) {
      const idx = _pKeptIdx[i];
      kNx[i] = UNIT_DIR_128_X[idx];
      kNy[i] = UNIT_DIR_128_Y[idx];
      kD[i] = normDist[idx];
      kAng[i] = idx * 2; // angle byte in [0..254]
    }
    if (stride === 2) {
      const interX = _pInterX;
      const interY = _pInterY;
      for (let a = 0; a < kLen; a++) {
        const nxa = kNx[a], nya = kNy[a], da = kD[a];
        const rowA = a * kLen;
        interX[rowA + a] = 0;
        interY[rowA + a] = 0;
        for (let b = a + 1; b < kLen; b++) {
          const det = nxa * kNy[b] - nya * kNx[b];
          if (Math.abs(det) > 1e-7) {
            const inv = 1 / det;
            const x = (nya * kD[b] - kNy[b] * da) * inv;
            const y = (kNx[b] * da - nxa * kD[b]) * inv;
            interX[rowA + b] = x;
            interY[rowA + b] = y;
            interX[b * kLen + a] = x;
            interY[b * kLen + a] = y;
          } else {
            interX[rowA + b] = 0;
            interY[rowA + b] = 0;
            interX[b * kLen + a] = 0;
            interY[b * kLen + a] = 0;
          }
        }
      }
    }
    let ptr = 0;
    for (let a = 0; a <= 256; a++) {
      while (ptr < kLen && kAng[ptr] < a) ptr++;
      _pFirstGe[a] = ptr;
    }
    return kLen;
  };

  // Exact minimum directional width of the shape's 128-dir hull (lower bound on any 4-gon diagonal)
  let minWidthH = Infinity;
  for (let i = 0; i < 64; i++) {
    const w = -(normDist[i] + normDist[i + 64]);
    if (w < minWidthH) minWidthH = w;
  }
  if (!(minWidthH > 0)) minWidthH = 0;

  // 2. 64-dir pruned set first (4-gon -> 5-gon -> 6-gon), then 3-gon with tight `bestCost` bound!
  // Tie-breaking preserves exact 3-gon-first precedence: a 3-gon ties a 4-gon via `area <= bestCost`
  // when `bestN === 4`, and 5/6-gon still run after 3-gon and 4-gon.
  const m = pruneLines(2);
  const ang = _pAng, ix = _pInterX, iy = _pInterY, firstGe = _pFirstGe;
  const kNx = _pNx, kNy = _pNy, kD = _pD;

  // Precompute exact convex-hull cap decomposition:
  // For any circumscribed N-gon P of the m-line hull H with cyclic line indices i_0 < ... < i_{N-1},
  //   Area(P) = Area(H) + sum_k CapArea(i_k, i_{k+1}), with every CapArea >= 0.
  let areaH = 0;
  let boundEps = 0;
  let useCapBound = m >= 3;
  const cap = _capArea;
  if (useCapBound) {
    const hx = _hVertX, hy = _hVertY, pref = _hPrefCross;
    for (let k = 0; k < m; k++) {
      const next = k + 1 < m ? k + 1 : 0;
      const gap = (ang[next] - ang[k]) & 255;
      if (gap === 0 || gap >= 128) { useCapBound = false; break; }
      hx[k] = ix[k * m + next];
      hy[k] = iy[k * m + next];
    }
    if (useCapBound) {
      for (let k = 0; k < m; k++) {
        const prev = k === 0 ? m - 1 : k - 1;
        const dotT = -kNy[k] * (hx[k] - hx[prev]) + kNx[k] * (hy[k] - hy[prev]);
        if (dotT < -1e-5) { useCapBound = false; break; }
      }
    }
    if (useCapBound) {
      pref[0] = 0;
      for (let k = 0; k < m * 2; k++) {
        const a = k < m ? k : k - m;
        const b = a + 1 < m ? a + 1 : 0;
        pref[k + 1] = pref[k] + (hx[a] * hy[b] - hy[a] * hx[b]);
      }
      areaH = 0.5 * pref[m];
      if (!(areaH > 1e-9)) {
        useCapBound = false;
      } else {
        boundEps = 1e-5 * areaH + 1e-9;
        const negTol = -1e-4 * areaH - 1e-6;
        for (let a = 0; a < m && useCapBound; a++) {
          const row = a * m;
          const hax = hx[a], hay = hy[a];
          const pa = pref[a];
          const angA = ang[a];
          for (let b = 0; b < m; b++) {
            if (a === b) { cap[row + b] = Infinity; continue; }
            const gap = (ang[b] - angA) & 255;
            if (gap > 0 && gap < 128) {
              const bExt = b > a ? b : b + m;
              if (bExt === a + 1) {
                cap[row + b] = 0;
              } else {
                const vx = ix[row + b], vy = iy[row + b];
                const bPrev = b === 0 ? m - 1 : b - 1;
                const hbx = hx[bPrev], hby = hy[bPrev];
                const c = 0.5 * ((hax * vy - hay * vx) + (vx * hby - vy * hbx) - (pref[bExt - 1] - pa));
                if (c < negTol) { useCapBound = false; break; }
                cap[row + b] = c > 0 ? c : 0;
              }
            } else {
              cap[row + b] = Infinity;
            }
          }
        }
      }
    }
  }

  // 2a. Optimal 4-gon search (`sub_140080530` / `sub_1400805f4`)
  {
    const diagLB4 = edgeWeight * minWidthH;
    // Seed `bestCost` immediately with a valid cardinal 4-gon if present, so direct cap pruning
    // kicks in on iteration 0 without needing per-i0 O(m^2) DP tables on typical glyphs (`m <= 36`).
    {
      const c0 = firstGe[0], c1 = firstGe[64], c2 = firstGe[128], c3 = firstGe[192];
      if (c0 < c1 && c1 < c2 && c2 < c3 && c3 < m && ang[c0] <= 0x70) {
        const a0 = ang[c0], a1 = ang[c1], a2 = ang[c2], a3 = ang[c3];
        if (
          a1 >= a0 + 8 && a1 <= a0 + 0x70 &&
          a2 >= a1 + 8 && a2 <= a1 + 0x70 && a2 >= a0 + 0x20 && a2 <= a0 + 0xf0 &&
          a3 >= a2 + 8 && a3 <= a2 + 0x70 && a3 >= a0 + 0x90 && a3 <= a0 + 0xf8
        ) {
          const v0x = ix[c0 * m + c1], v0y = iy[c0 * m + c1];
          const v1x = ix[c1 * m + c2], v1y = iy[c1 * m + c2];
          const v2x = ix[c2 * m + c3], v2y = iy[c2 * m + c3];
          const v3x = ix[c3 * m + c0], v3y = iy[c3 * m + c0];
          const area = 0.5 * ((v2x - v0x) * (v3y - v1y) - (v2y - v0y) * (v3x - v1x));
          if (area > 0) {
            const t = 0.0625 * area, tSq = t * t;
            const e0x = v1x - v0x, e0y = v1y - v0y;
            const e1x = v2x - v1x, e1y = v2y - v1y;
            const e2x = v3x - v2x, e2y = v3y - v2y;
            const e3x = v0x - v3x, e3y = v0y - v3y;
            if (
              e0x * e0x + e0y * e0y > tSq &&
              e1x * e1x + e1y * e1y > tSq &&
              e2x * e2x + e2y * e2y > tSq &&
              e3x * e3x + e3y * e3y > tSq
            ) {
              const d02Sq = (v2x - v0x) * (v2x - v0x) + (v2y - v0y) * (v2y - v0y);
              const d13Sq = (v3x - v1x) * (v3x - v1x) + (v3y - v1y) * (v3y - v1y);
              const cost = area + edgeWeight * Math.sqrt(d02Sq <= d13Sq ? d02Sq : d13Sq);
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
    }

    const useDp4 = useCapBound && m > 36;
    let budget = useCapBound ? bestCost - diagLB4 - areaH + boundEps : Infinity;
    for (let i0 = 0; i0 < m; i0++) {
      const a0 = ang[i0];
      if (a0 > 0x70) break;
      const a1Lo = a0 + 0x08, a1Hi = a0 + 0x70 < 0xff ? a0 + 0x70 : 0xff;
      const a2LoBase = a0 + 0x20, a2HiBase = a0 + 0xf0 < 0xff ? a0 + 0xf0 : 0xff;
      const a3LoBase = a0 + 0x90, a3HiBase = a0 + 0xf8 < 0xff ? a0 + 0xf8 : 0xff;
      const r0 = i0 * m;

      const i1Start = i0 + 1 > firstGe[a1Lo] ? i0 + 1 : firstGe[a1Lo];
      if (i1Start >= m || ang[i1Start] > a1Hi) continue;

      if (useDp4) {
        for (let i = 0; i < m; i++) {
          _minCap1[i] = Infinity;
          _minCap2[i] = Infinity;
          _minCap3[i] = Infinity;
        }
        const i3MinIdx = firstGe[a3LoBase];
        for (let i3 = i3MinIdx; i3 < m; i3++) {
          if (ang[i3] > a3HiBase) break;
          _minCap1[i3] = cap[i3 * m + i0];
        }
        const i2MinIdx = firstGe[a2LoBase];
        for (let i2 = i2MinIdx; i2 < m; i2++) {
          const a2 = ang[i2];
          if (a2 > a2HiBase) break;
          const a3Lo = a2 + 0x08 > a3LoBase ? a2 + 0x08 : a3LoBase;
          const a3Hi = a2 + 0x70 < a3HiBase ? a2 + 0x70 : a3HiBase;
          const r2 = i2 * m;
          let best = Infinity, bestJ = -1;
          const fg = firstGe[a3Lo < 256 ? a3Lo : 256];
          for (let i3 = i2 + 1 > fg ? i2 + 1 : fg; i3 < m; i3++) {
            if (ang[i3] > a3Hi) break;
            const v = cap[r2 + i3] + _minCap1[i3];
            if (v < best) { best = v; bestJ = i3; }
          }
          _minCap2[i2] = best;
          _argCap2[i2] = bestJ;
        }
        let bestC0 = Infinity, bestI1 = -1;
        for (let i1 = i1Start; i1 < m; i1++) {
          const a1 = ang[i1];
          if (a1 > a1Hi) break;
          const a2Lo = a1 + 0x08 > a2LoBase ? a1 + 0x08 : a2LoBase;
          const a2Hi = a1 + 0x70 < a2HiBase ? a1 + 0x70 : a2HiBase;
          const r1 = i1 * m;
          let best = Infinity, bestJ = -1;
          const fg = firstGe[a2Lo < 256 ? a2Lo : 256];
          for (let i2 = i1 + 1 > fg ? i1 + 1 : fg; i2 < m; i2++) {
            if (ang[i2] > a2Hi) break;
            const v = cap[r1 + i2] + _minCap2[i2];
            if (v < best) { best = v; bestJ = i2; }
          }
          _minCap3[i1] = best;
          _argCap3[i1] = bestJ;
          const tot = cap[r0 + i1] + best;
          if (tot < bestC0) { bestC0 = tot; bestI1 = i1; }
        }
        if (bestC0 >= budget) continue;
        // Seed `bestCost` from the min-cap 4-gon for this `i0` to tighten pruning immediately
        if (bestI1 >= 0) {
          const s1 = bestI1, s2 = _argCap3[s1], s3 = s2 >= 0 ? _argCap2[s2] : -1;
          if (s3 >= 0) {
            const v0x = ix[r0 + s1], v0y = iy[r0 + s1];
            const v1x = ix[s1 * m + s2], v1y = iy[s1 * m + s2];
            const v2x = ix[s2 * m + s3], v2y = iy[s2 * m + s3];
            const v3x = ix[s3 * m + i0], v3y = iy[s3 * m + i0];
            const area = 0.5 * ((v2x - v0x) * (v3y - v1y) - (v2y - v0y) * (v3x - v1x));
            if (area > 0 && area < bestCost) {
              const t = 0.0625 * area, tSq = t * t;
              const e0x = v1x - v0x, e0y = v1y - v0y;
              const e1x = v2x - v1x, e1y = v2y - v1y;
              const e2x = v3x - v2x, e2y = v3y - v2y;
              const e3x = v0x - v3x, e3y = v0y - v3y;
              if (
                e0x * e0x + e0y * e0y > tSq &&
                e1x * e1x + e1y * e1y > tSq &&
                e2x * e2x + e2y * e2y > tSq &&
                e3x * e3x + e3y * e3y > tSq
              ) {
                const d02Sq = (v2x - v0x) * (v2x - v0x) + (v2y - v0y) * (v2y - v0y);
                const d13Sq = (v3x - v1x) * (v3x - v1x) + (v3y - v1y) * (v3y - v1y);
                const cost = area + edgeWeight * Math.sqrt(d02Sq <= d13Sq ? d02Sq : d13Sq);
                if (cost < bestCost) {
                  bestCost = cost;
                  budget = bestCost - diagLB4 - areaH + boundEps;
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
      }

      for (let i1 = i1Start; i1 < m; i1++) {
        const a1 = ang[i1];
        if (a1 > a1Hi) break;
        const c01 = useCapBound ? cap[r0 + i1] : 0;
        if (useCapBound && (useDp4 ? c01 + _minCap3[i1] : c01) >= budget) continue;

        const v0x = ix[r0 + i1], v0y = iy[r0 + i1];
        const a2Lo = a1 + 0x08 > a2LoBase ? a1 + 0x08 : a2LoBase;
        const a2Hi = a1 + 0x70 < a2HiBase ? a1 + 0x70 : a2HiBase;
        const r1 = i1 * m;

        const fg2 = firstGe[a2Lo < 256 ? a2Lo : 256];
        const i2Start = i1 + 1 > fg2 ? i1 + 1 : fg2;
        for (let i2 = i2Start; i2 < m; i2++) {
          const a2 = ang[i2];
          if (a2 > a2Hi) break;
          const c012 = useCapBound ? c01 + cap[r1 + i2] : 0;
          const rem2 = useDp4 ? _minCap2[i2] : 0;
          if (useCapBound && c012 + rem2 >= budget) continue;

          const v1x = ix[r1 + i2], v1y = iy[r1 + i2];
          const e0x = v1x - v0x, e0y = v1y - v0y;
          const e0Sq = e0x * e0x + e0y * e0y;
          if (useCapBound) {
            const minA2 = areaH + c012 + rem2 - boundEps;
            if (minA2 > 0) {
              const t0 = 0.0625 * minA2;
              if (e0Sq <= t0 * t0) continue;
            }
          }

          const a3Lo = a2 + 0x08 > a3LoBase ? a2 + 0x08 : a3LoBase;
          const a3Hi = a2 + 0x70 < a3HiBase ? a2 + 0x70 : a3HiBase;
          const r2 = i2 * m;

          const fg3 = firstGe[a3Lo < 256 ? a3Lo : 256];
          const i3Start = i2 + 1 > fg3 ? i2 + 1 : fg3;
          for (let i3 = i3Start; i3 < m; i3++) {
            const a3 = ang[i3];
            if (a3 > a3Hi) break;
            if (useCapBound && c012 + cap[r2 + i3] + cap[i3 * m + i0] >= budget) continue;

            const v2x = ix[r2 + i3], v2y = iy[r2 + i3];
            const v3x = ix[i3 * m + i0], v3y = iy[i3 * m + i0];

            const area = 0.5 * ((v2x - v0x) * (v3y - v1y) - (v2y - v0y) * (v3x - v1x));
            if (area <= 0 || area >= bestCost) continue;

            const thresh = 0.0625 * area; // k_4 = 1/16
            const threshSq = thresh * thresh;
            if (e0Sq <= threshSq) continue;
            const e1x = v2x - v1x, e1y = v2y - v1y;
            if (e1x * e1x + e1y * e1y <= threshSq) continue;
            const e2x = v3x - v2x, e2y = v3y - v2y;
            if (e2x * e2x + e2y * e2y <= threshSq) continue;
            const e3x = v0x - v3x, e3y = v0y - v3y;
            if (e3x * e3x + e3y * e3y <= threshSq) continue;

            const d02x = v2x - v0x, d02y = v2y - v0y;
            const d13x = v3x - v1x, d13y = v3y - v1y;
            const d02Sq = d02x * d02x + d02y * d02y;
            const d13Sq = d13x * d13x + d13y * d13y;
            const minDiag = Math.sqrt(d02Sq <= d13Sq ? d02Sq : d13Sq);
            const cost = area + edgeWeight * minDiag;
            if (cost < bestCost) {
              bestCost = cost;
              if (useCapBound) budget = bestCost - diagLB4 - areaH + boundEps;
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
  }

  // 2b. Optimal 5-gon search (`sub_14007fa70` / `sub_14007fb3f`)
  if (polyVertexCount >= 5) {
    let budget = useCapBound ? maxAreaFromCost5(bestCost, edgeWeight) - areaH + boundEps : Infinity;
    for (let i0 = 0; i0 < m; i0++) {
      const a0 = ang[i0];
      if (a0 > 0x50) break;
      const a1Lo = a0 + 0x14, a1Hi = a0 + 0x50 < 0xff ? a0 + 0x50 : 0xff;
      const a2LoBase = a0 + 0x10, a2HiBase = a0 + 0xc4 < 0xff ? a0 + 0xc4 : 0xff;
      const a3LoBase = a0 + 0x60, a3HiBase = a0 + 0xd8 < 0xff ? a0 + 0xd8 : 0xff;
      const a4LoBase = a0 + 0xb0, a4HiBase = a0 + 0xec < 0xff ? a0 + 0xec : 0xff;
      const r0 = i0 * m;

      const i1Start = i0 + 1 > firstGe[a1Lo] ? i0 + 1 : firstGe[a1Lo];
      if (i1Start >= m || ang[i1Start] > a1Hi) continue;

      if (useCapBound) {
        for (let i = 0; i < m; i++) {
          _minCap1[i] = Infinity;
          _minCap2[i] = Infinity;
          _minCap3[i] = Infinity;
          _minCap4[i] = Infinity;
        }
        for (let i4 = firstGe[a4LoBase]; i4 < m; i4++) {
          if (ang[i4] > a4HiBase) break;
          _minCap1[i4] = cap[i4 * m + i0];
        }
        for (let i3 = firstGe[a3LoBase]; i3 < m; i3++) {
          const a3 = ang[i3];
          if (a3 > a3HiBase) break;
          const a4Lo = a3 + 0x14 > a4LoBase ? a3 + 0x14 : a4LoBase;
          const a4Hi = a3 + 0x50 < a4HiBase ? a3 + 0x50 : a4HiBase;
          const r3 = i3 * m;
          let best = Infinity, bestJ = -1;
          const fg = firstGe[a4Lo < 256 ? a4Lo : 256];
          for (let i4 = i3 + 1 > fg ? i3 + 1 : fg; i4 < m; i4++) {
            if (ang[i4] > a4Hi) break;
            const v = cap[r3 + i4] + _minCap1[i4];
            if (v < best) { best = v; bestJ = i4; }
          }
          _minCap2[i3] = best;
          _argCap2[i3] = bestJ;
        }
        for (let i2 = firstGe[a2LoBase]; i2 < m; i2++) {
          const a2 = ang[i2];
          if (a2 > a2HiBase) break;
          const a3Lo = a2 + 0x14 > a3LoBase ? a2 + 0x14 : a3LoBase;
          const a3Hi = a2 + 0x50 < a3HiBase ? a2 + 0x50 : a3HiBase;
          const r2 = i2 * m;
          let best = Infinity, bestJ = -1;
          const fg = firstGe[a3Lo < 256 ? a3Lo : 256];
          for (let i3 = i2 + 1 > fg ? i2 + 1 : fg; i3 < m; i3++) {
            if (ang[i3] > a3Hi) break;
            const v = cap[r2 + i3] + _minCap2[i3];
            if (v < best) { best = v; bestJ = i3; }
          }
          _minCap3[i2] = best;
          _argCap3[i2] = bestJ;
        }
        let bestC0 = Infinity, bestI1 = -1;
        for (let i1 = i1Start; i1 < m; i1++) {
          const a1 = ang[i1];
          if (a1 > a1Hi) break;
          const a2Lo = a1 + 0x14 > a2LoBase ? a1 + 0x14 : a2LoBase;
          const a2Hi = a1 + 0x50 < a2HiBase ? a1 + 0x50 : a2HiBase;
          const r1 = i1 * m;
          let best = Infinity, bestJ = -1;
          const fg = firstGe[a2Lo < 256 ? a2Lo : 256];
          for (let i2 = i1 + 1 > fg ? i1 + 1 : fg; i2 < m; i2++) {
            if (ang[i2] > a2Hi) break;
            const v = cap[r1 + i2] + _minCap3[i2];
            if (v < best) { best = v; bestJ = i2; }
          }
          _minCap4[i1] = best;
          _argCap4[i1] = bestJ;
          const tot = cap[r0 + i1] + best;
          if (tot < bestC0) { bestC0 = tot; bestI1 = i1; }
        }
        if (bestC0 >= budget) continue;
        // Seed `bestCost` from the min-cap 5-gon for this `i0`
        if (bestI1 >= 0) {
          const s1 = bestI1, s2 = _argCap4[s1], s3 = s2 >= 0 ? _argCap3[s2] : -1, s4 = s3 >= 0 ? _argCap2[s3] : -1;
          if (s4 >= 0) {
            const v0x = ix[r0 + s1], v0y = iy[r0 + s1];
            const v1x = ix[s1 * m + s2], v1y = iy[s1 * m + s2];
            const v2x = ix[s2 * m + s3], v2y = iy[s2 * m + s3];
            const v3x = ix[s3 * m + s4], v3y = iy[s3 * m + s4];
            const v4x = ix[s4 * m + i0], v4y = iy[s4 * m + i0];
            const a012 = (v1x - v0x) * (v2y - v0y) - (v1y - v0y) * (v2x - v0x);
            const area = 0.5 * (
              a012 +
              (v2x - v0x) * (v3y - v0y) - (v2y - v0y) * (v3x - v0x) +
              (v3x - v0x) * (v4y - v0y) - (v3y - v0y) * (v4x - v0x)
            );
            if (a012 > 0 && area > 0 && area < bestCost) {
              const t = 0.125 * area, tSq = t * t;
              if (
                (v1x - v0x) * (v1x - v0x) + (v1y - v0y) * (v1y - v0y) > tSq &&
                (v2x - v1x) * (v2x - v1x) + (v2y - v1y) * (v2y - v1y) > tSq &&
                (v3x - v2x) * (v3x - v2x) + (v3y - v2y) * (v3y - v2y) > tSq &&
                (v4x - v3x) * (v4x - v3x) + (v4y - v3y) * (v4y - v3y) > tSq &&
                (v0x - v4x) * (v0x - v4x) + (v0y - v4y) * (v0y - v4y) > tSq
              ) {
                const d02 = Math.sqrt((v2x - v0x) * (v2x - v0x) + (v2y - v0y) * (v2y - v0y));
                const d03 = Math.sqrt((v3x - v0x) * (v3x - v0x) + (v3y - v0y) * (v3y - v0y));
                const d13 = Math.sqrt((v3x - v1x) * (v3x - v1x) + (v3y - v1y) * (v3y - v1y));
                const d14 = Math.sqrt((v4x - v1x) * (v4x - v1x) + (v4y - v1y) * (v4y - v1y));
                const d24 = Math.sqrt((v4x - v2x) * (v4x - v2x) + (v4y - v2y) * (v4y - v2y));
                let ms = d02 + d03, tri = 3;
                let s = d13 + d14; if (s < ms) { ms = s; tri = 4; }
                s = d02 + d24; if (s < ms) { ms = s; tri = 5; }
                s = d03 + d13; if (s < ms) { ms = s; tri = 6; }
                s = d14 + d24; if (s < ms) { ms = s; tri = 7; }
                const cost = area + edgeWeight * ms;
                if (cost < bestCost) {
                  bestCost = cost;
                  budget = maxAreaFromCost5(bestCost, edgeWeight) - areaH + boundEps;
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

      const nx0 = kNx[i0], ny0 = kNy[i0], d0 = kD[i0];
      const tx0 = -ny0, ty0 = nx0;

      for (let i1 = i1Start; i1 < m; i1++) {
        const a1 = ang[i1];
        if (a1 > a1Hi) break;
        const c01 = useCapBound ? cap[r0 + i1] : 0;
        if (useCapBound && c01 + _minCap4[i1] >= budget) continue;

        const v0x = ix[r0 + i1], v0y = iy[r0 + i1];
        const a2Lo = a1 + 0x14 > a2LoBase ? a1 + 0x14 : a2LoBase;
        const a2Hi = a1 + 0x50 < a2HiBase ? a1 + 0x50 : a2HiBase;
        const r1 = i1 * m;

        const fg2 = firstGe[a2Lo < 256 ? a2Lo : 256];
        const i2Start = i1 + 1 > fg2 ? i1 + 1 : fg2;
        for (let i2 = i2Start; i2 < m; i2++) {
          const a2 = ang[i2];
          if (a2 > a2Hi) break;
          const c012 = useCapBound ? c01 + cap[r1 + i2] : 0;
          if (useCapBound && c012 + _minCap3[i2] >= budget) continue;

          const v1x = ix[r1 + i2], v1y = iy[r1 + i2];
          const e0x = v1x - v0x, e0y = v1y - v0y;
          const e0Sq = e0x * e0x + e0y * e0y;
          if (useCapBound) {
            const minA2 = areaH + c012 + _minCap3[i2] - boundEps;
            if (minA2 > 0) {
              const t0 = 0.125 * minA2;
              if (e0Sq <= t0 * t0) continue;
            }
          }

          let p14 = -(nx0 * v1x + ny0 * v1y + d0); if (p14 < 0) p14 = 0;
          const t1_0 = tx0 * v1x + ty0 * v1y;

          const a3Lo = a2 + 0x14 > a3LoBase ? a2 + 0x14 : a3LoBase;
          const a3Hi = a2 + 0x50 < a3HiBase ? a2 + 0x50 : a3HiBase;
          const r2 = i2 * m;

          const fg3 = firstGe[a3Lo < 256 ? a3Lo : 256];
          const i3Start = i2 + 1 > fg3 ? i2 + 1 : fg3;
          for (let i3 = i3Start; i3 < m; i3++) {
            const a3 = ang[i3];
            if (a3 > a3Hi) break;
            const c0123 = useCapBound ? c012 + cap[r2 + i3] : 0;
            if (useCapBound && c0123 + _minCap2[i3] >= budget) continue;

            const v2x = ix[r2 + i3], v2y = iy[r2 + i3];
            const area012 = e0x * (v2y - v0y) - e0y * (v2x - v0x);
            if (area012 <= 0 || area012 >= 2 * bestCost) continue;

            const e1x = v2x - v1x, e1y = v2y - v1y;
            const e1Sq = e1x * e1x + e1y * e1y;
            const minE01 = e0Sq < e1Sq ? e0Sq : e1Sq;
            const minA3 = useCapBound ? areaH + c0123 + _minCap2[i3] - boundEps : 0;
            if (useCapBound && minA3 > 0) {
              const t1 = 0.125 * minA3;
              if (minE01 <= t1 * t1) continue;
            }

            const a4Lo = a3 + 0x14 > a4LoBase ? a3 + 0x14 : a4LoBase;
            const a4Hi = a3 + 0x50 < a4HiBase ? a3 + 0x50 : a4HiBase;
            const r3 = i3 * m;

            const fg4 = firstGe[a4Lo < 256 ? a4Lo : 256];
            let lo4 = i3 + 1 > fg4 ? i3 + 1 : fg4;
            let hi4 = firstGe[a4Hi + 1 < 256 ? a4Hi + 1 : 256] - 1;
            if (hi4 >= m) hi4 = m - 1;
            if (lo4 > hi4) continue;

            let d02 = -1;
            let minD3 = 0;
            if (useCapBound) {
              while (lo4 <= hi4 && c0123 + cap[r3 + lo4] + _minCap1[lo4] >= budget) lo4++;
              if (lo4 > hi4) continue;
              while (hi4 >= lo4 && c0123 + cap[r3 + hi4] + _minCap1[hi4] >= budget) hi4--;

              if (hi4 > lo4 && edgeWeight > 0) {
                const dx02 = v2x - v0x, dy02 = v2y - v0y;
                d02 = Math.sqrt(dx02 * dx02 + dy02 * dy02);
                const nx3 = kNx[i3], ny3 = kNy[i3], d3 = kD[i3];
                const tx3 = -ny3, ty3 = nx3;
                const t3A = tx3 * ix[r3 + lo4] + ty3 * iy[r3 + lo4];
                const t3B = tx3 * ix[r3 + hi4] + ty3 * iy[r3 + hi4];
                const t3Min = (t3A < t3B ? t3A : t3B) - 1e-4;
                const t3Max = (t3A > t3B ? t3A : t3B) + 1e-4;
                const t4A = tx0 * ix[lo4 * m + i0] + ty0 * iy[lo4 * m + i0];
                const t4B = tx0 * ix[hi4 * m + i0] + ty0 * iy[hi4 * m + i0];
                const t4Min = (t4A < t4B ? t4A : t4B) - 1e-4;
                const t4Max = (t4A > t4B ? t4A : t4B) + 1e-4;

                let p03 = -(nx3 * v0x + ny3 * v0y + d3); if (p03 < 0) p03 = 0;
                const t0_3 = tx3 * v0x + ty3 * v0y;
                const dt03 = t0_3 < t3Min ? t3Min - t0_3 : (t0_3 > t3Max ? t0_3 - t3Max : 0);
                const lb03 = dt03 > 0 ? Math.sqrt(p03 * p03 + dt03 * dt03) : p03;

                let p13 = -(nx3 * v1x + ny3 * v1y + d3); if (p13 < 0) p13 = 0;
                const t1_3 = tx3 * v1x + ty3 * v1y;
                const dt13 = t1_3 < t3Min ? t3Min - t1_3 : (t1_3 > t3Max ? t1_3 - t3Max : 0);
                const lb13 = dt13 > 0 ? Math.sqrt(p13 * p13 + dt13 * dt13) : p13;

                const dt14 = t1_0 < t4Min ? t4Min - t1_0 : (t1_0 > t4Max ? t1_0 - t4Max : 0);
                const lb14 = dt14 > 0 ? Math.sqrt(p14 * p14 + dt14 * dt14) : p14;

                let p24 = -(nx0 * v2x + ny0 * v2y + d0); if (p24 < 0) p24 = 0;
                const t2_0 = tx0 * v2x + ty0 * v2y;
                const dt24 = t2_0 < t4Min ? t4Min - t2_0 : (t2_0 > t4Max ? t2_0 - t4Max : 0);
                const lb24 = dt24 > 0 ? Math.sqrt(p24 * p24 + dt24 * dt24) : p24;

                minD3 = d02 + lb03;
                let s = lb13 + lb14; if (s < minD3) minD3 = s;
                s = d02 + lb24; if (s < minD3) minD3 = s;
                s = lb03 + lb13; if (s < minD3) minD3 = s;
                s = lb14 + lb24; if (s < minD3) minD3 = s;
                if (minA3 + edgeWeight * minD3 >= bestCost) continue;
              }
            }

            for (let i4 = lo4; i4 <= hi4; i4++) {
              if (useCapBound) {
                const aEst = areaH + c0123 + cap[r3 + i4] + _minCap1[i4] - boundEps;
                if (aEst + edgeWeight * minD3 >= bestCost) continue;
              }

              const v3x = ix[r3 + i4], v3y = iy[r3 + i4];
              const v4x = ix[i4 * m + i0], v4y = iy[i4 * m + i0];

              const area = 0.5 * (
                area012 +
                (v2x - v0x) * (v3y - v0y) - (v2y - v0y) * (v3x - v0x) +
                (v3x - v0x) * (v4y - v0y) - (v3y - v0y) * (v4x - v0x)
              );
              if (area <= 0 || area >= bestCost) continue;

              const thresh = 0.125 * area; // k_5 = 1/8
              const threshSq = thresh * thresh;
              if (minE01 <= threshSq) continue;
              const e2x = v3x - v2x, e2y = v3y - v2y;
              if (e2x * e2x + e2y * e2y <= threshSq) continue;
              const e3x = v4x - v3x, e3y = v4y - v3y;
              if (e3x * e3x + e3y * e3y <= threshSq) continue;
              const e4x = v0x - v4x, e4y = v0y - v4y;
              if (e4x * e4x + e4y * e4y <= threshSq) continue;

              if (d02 < 0) {
                const dx = v2x - v0x, dy = v2y - v0y;
                d02 = Math.sqrt(dx * dx + dy * dy);
              }
              const dx03 = v3x - v0x, dy03 = v3y - v0y;
              const dx13 = v3x - v1x, dy13 = v3y - v1y;
              const dx14 = v4x - v1x, dy14 = v4y - v1y;
              const dx24 = v4x - v2x, dy24 = v4y - v2y;
              const d03 = Math.sqrt(dx03 * dx03 + dy03 * dy03);
              const d13 = Math.sqrt(dx13 * dx13 + dy13 * dy13);
              const d14 = Math.sqrt(dx14 * dx14 + dy14 * dy14);
              const d24 = Math.sqrt(dx24 * dx24 + dy24 * dy24);

              let minSum = d02 + d03, tri = 3;
              let s = d13 + d14; if (s < minSum) { minSum = s; tri = 4; }
              s = d02 + d24; if (s < minSum) { minSum = s; tri = 5; }
              s = d03 + d13; if (s < minSum) { minSum = s; tri = 6; }
              s = d14 + d24; if (s < minSum) { minSum = s; tri = 7; }

              const cost = area + edgeWeight * minSum;
              if (cost < bestCost) {
                bestCost = cost;
                if (useCapBound) budget = maxAreaFromCost5(bestCost, edgeWeight) - areaH + boundEps;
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

  // 2c. Optimal 6-gon search (`sub_14007ec60` / `sub_14007ed2c`, 8 non-fan triangulations)
  if (polyVertexCount >= 6) {
    let budget = useCapBound ? maxAreaFromCost6(bestCost, edgeWeight) - areaH + boundEps : Infinity;
    for (let i0 = 0; i0 < m; i0++) {
      const a0 = ang[i0];
      if (a0 > 0x40) break;
      const a1Lo = a0 + 0x14, a1Hi = a0 + 0x40 < 0xff ? a0 + 0x40 : 0xff;
      const a2LoBase = a0 + 0x28, a2HiBase = a0 + 0xb0 < 0xff ? a0 + 0xb0 : 0xff;
      const a3LoBase = a0 + 0x40, a3HiBase = a0 + 0xc4 < 0xff ? a0 + 0xc4 : 0xff;
      const a4LoBase = a0 + 0x80, a4HiBase = a0 + 0xd8 < 0xff ? a0 + 0xd8 : 0xff;
      const a5LoBase = a0 + 0xc0, a5HiBase = a0 + 0xec < 0xff ? a0 + 0xec : 0xff;
      const r0 = i0 * m;

      const i1Start = i0 + 1 > firstGe[a1Lo] ? i0 + 1 : firstGe[a1Lo];
      if (i1Start >= m || ang[i1Start] > a1Hi) continue;

      if (useCapBound) {
        for (let i = 0; i < m; i++) {
          _minCap1[i] = Infinity;
          _minCap2[i] = Infinity;
          _minCap3[i] = Infinity;
          _minCap4[i] = Infinity;
          _minCap5[i] = Infinity;
        }
        for (let i5 = firstGe[a5LoBase]; i5 < m; i5++) {
          if (ang[i5] > a5HiBase) break;
          _minCap1[i5] = cap[i5 * m + i0];
        }
        for (let i4 = firstGe[a4LoBase]; i4 < m; i4++) {
          const a4 = ang[i4];
          if (a4 > a4HiBase) break;
          const a5Lo = a4 + 0x14 > a5LoBase ? a4 + 0x14 : a5LoBase;
          const a5Hi = a4 + 0x40 < a5HiBase ? a4 + 0x40 : a5HiBase;
          const r4 = i4 * m;
          let best = Infinity, bestJ = -1;
          const fg = firstGe[a5Lo < 256 ? a5Lo : 256];
          for (let i5 = i4 + 1 > fg ? i4 + 1 : fg; i5 < m; i5++) {
            if (ang[i5] > a5Hi) break;
            const v = cap[r4 + i5] + _minCap1[i5];
            if (v < best) { best = v; bestJ = i5; }
          }
          _minCap2[i4] = best;
          _argCap2[i4] = bestJ;
        }
        for (let i3 = firstGe[a3LoBase]; i3 < m; i3++) {
          const a3 = ang[i3];
          if (a3 > a3HiBase) break;
          const a4Lo = a3 + 0x14 > a4LoBase ? a3 + 0x14 : a4LoBase;
          const a4Hi = a3 + 0x40 < a4HiBase ? a3 + 0x40 : a4HiBase;
          const r3 = i3 * m;
          let best = Infinity, bestJ = -1;
          const fg = firstGe[a4Lo < 256 ? a4Lo : 256];
          for (let i4 = i3 + 1 > fg ? i3 + 1 : fg; i4 < m; i4++) {
            if (ang[i4] > a4Hi) break;
            const v = cap[r3 + i4] + _minCap2[i4];
            if (v < best) { best = v; bestJ = i4; }
          }
          _minCap3[i3] = best;
          _argCap3[i3] = bestJ;
        }
        for (let i2 = firstGe[a2LoBase]; i2 < m; i2++) {
          const a2 = ang[i2];
          if (a2 > a2HiBase) break;
          const a3Lo = a2 + 0x14 > a3LoBase ? a2 + 0x14 : a3LoBase;
          const a3Hi = a2 + 0x40 < a3HiBase ? a2 + 0x40 : a3HiBase;
          const r2 = i2 * m;
          let best = Infinity, bestJ = -1;
          const fg = firstGe[a3Lo < 256 ? a3Lo : 256];
          for (let i3 = i2 + 1 > fg ? i2 + 1 : fg; i3 < m; i3++) {
            if (ang[i3] > a3Hi) break;
            const v = cap[r2 + i3] + _minCap3[i3];
            if (v < best) { best = v; bestJ = i3; }
          }
          _minCap4[i2] = best;
          _argCap4[i2] = bestJ;
        }
        let bestC0 = Infinity, bestI1 = -1;
        for (let i1 = i1Start; i1 < m; i1++) {
          const a1 = ang[i1];
          if (a1 > a1Hi) break;
          const a2Lo = a1 + 0x14;
          const a2Hi = a1 + 0x40 < a2HiBase ? a1 + 0x40 : a2HiBase;
          const r1 = i1 * m;
          let best = Infinity, bestJ = -1;
          const fg = firstGe[a2Lo < 256 ? a2Lo : 256];
          for (let i2 = i1 + 1 > fg ? i1 + 1 : fg; i2 < m; i2++) {
            if (ang[i2] > a2Hi) break;
            const v = cap[r1 + i2] + _minCap4[i2];
            if (v < best) { best = v; bestJ = i2; }
          }
          _minCap5[i1] = best;
          _argCap5[i1] = bestJ;
          const tot = cap[r0 + i1] + best;
          if (tot < bestC0) { bestC0 = tot; bestI1 = i1; }
        }
        if (bestC0 >= budget) continue;
        // Seed `bestCost` from the min-cap 6-gon for this `i0`
        if (bestI1 >= 0) {
          const s1 = bestI1, s2 = _argCap5[s1], s3 = s2 >= 0 ? _argCap4[s2] : -1;
          const s4 = s3 >= 0 ? _argCap3[s3] : -1, s5 = s4 >= 0 ? _argCap2[s4] : -1;
          if (s5 >= 0) {
            const v0x = ix[r0 + s1], v0y = iy[r0 + s1];
            const v1x = ix[s1 * m + s2], v1y = iy[s1 * m + s2];
            const v2x = ix[s2 * m + s3], v2y = iy[s2 * m + s3];
            const v3x = ix[s3 * m + s4], v3y = iy[s3 * m + s4];
            const v4x = ix[s4 * m + s5], v4y = iy[s4 * m + s5];
            const v5x = ix[s5 * m + i0], v5y = iy[s5 * m + i0];
            const a012 = (v1x - v0x) * (v2y - v0y) - (v1y - v0y) * (v2x - v0x);
            const t023 = (v2x - v0x) * (v3y - v0y) - (v2y - v0y) * (v3x - v0x);
            const area = 0.5 * (
              a012 + t023 +
              (v3x - v0x) * (v4y - v0y) - (v3y - v0y) * (v4x - v0x) +
              (v4x - v0x) * (v5y - v0y) - (v4y - v0y) * (v5x - v0x)
            );
            if (a012 > 0 && t023 > 0 && area > 0 && area < bestCost) {
              const t = 0.375 * area, tSq = t * t;
              if (
                (v1x - v0x) * (v1x - v0x) + (v1y - v0y) * (v1y - v0y) > tSq &&
                (v2x - v1x) * (v2x - v1x) + (v2y - v1y) * (v2y - v1y) > tSq &&
                (v3x - v2x) * (v3x - v2x) + (v3y - v2y) * (v3y - v2y) > tSq &&
                (v4x - v3x) * (v4x - v3x) + (v4y - v3y) * (v4y - v3y) > tSq &&
                (v5x - v4x) * (v5x - v4x) + (v5y - v4y) * (v5y - v4y) > tSq &&
                (v0x - v5x) * (v0x - v5x) + (v0y - v5y) * (v0y - v5y) > tSq
              ) {
                const d02 = Math.sqrt((v2x - v0x) * (v2x - v0x) + (v2y - v0y) * (v2y - v0y));
                const d03 = Math.sqrt((v3x - v0x) * (v3x - v0x) + (v3y - v0y) * (v3y - v0y));
                const d04 = Math.sqrt((v4x - v0x) * (v4x - v0x) + (v4y - v0y) * (v4y - v0y));
                const d13 = Math.sqrt((v3x - v1x) * (v3x - v1x) + (v3y - v1y) * (v3y - v1y));
                const d14 = Math.sqrt((v4x - v1x) * (v4x - v1x) + (v4y - v1y) * (v4y - v1y));
                const d15 = Math.sqrt((v5x - v1x) * (v5x - v1x) + (v5y - v1y) * (v5y - v1y));
                const d24 = Math.sqrt((v4x - v2x) * (v4x - v2x) + (v4y - v2y) * (v4y - v2y));
                const d25 = Math.sqrt((v5x - v2x) * (v5x - v2x) + (v5y - v2y) * (v5y - v2y));
                const d35 = Math.sqrt((v5x - v3x) * (v5x - v3x) + (v5y - v3y) * (v5y - v3y));
                let ms = d02 + d04 + d24, tri = 8;
                let s = d13 + d15 + d35; if (s < ms) { ms = s; tri = 9; }
                s = d02 + d03 + d35; if (s < ms) { ms = s; tri = 10; }
                s = d02 + d25 + d35; if (s < ms) { ms = s; tri = 11; }
                s = d04 + d13 + d14; if (s < ms) { ms = s; tri = 12; }
                s = d03 + d04 + d13; if (s < ms) { ms = s; tri = 13; }
                s = d15 + d24 + d25; if (s < ms) { ms = s; tri = 14; }
                s = d14 + d15 + d24; if (s < ms) { ms = s; tri = 15; }
                const cost = area + edgeWeight * ms;
                if (cost < bestCost) {
                  bestCost = cost;
                  budget = maxAreaFromCost6(bestCost, edgeWeight) - areaH + boundEps;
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

      const nx0 = kNx[i0], ny0 = kNy[i0], d0 = kD[i0];
      const tx0 = -ny0, ty0 = nx0;

      for (let i1 = i1Start; i1 < m; i1++) {
        const a1 = ang[i1];
        if (a1 > a1Hi) break;
        const c01 = useCapBound ? cap[r0 + i1] : 0;
        if (useCapBound && c01 + _minCap5[i1] >= budget) continue;

        const v0x = ix[r0 + i1], v0y = iy[r0 + i1];
        const a2Lo = a1 + 0x14;
        const a2Hi = a1 + 0x40 < a2HiBase ? a1 + 0x40 : a2HiBase;
        const r1 = i1 * m;

        const fg2 = firstGe[a2Lo < 256 ? a2Lo : 256];
        const i2Start = i1 + 1 > fg2 ? i1 + 1 : fg2;
        for (let i2 = i2Start; i2 < m; i2++) {
          const a2 = ang[i2];
          if (a2 > a2Hi) break;
          const c012 = useCapBound ? c01 + cap[r1 + i2] : 0;
          if (useCapBound && c012 + _minCap4[i2] >= budget) continue;

          const v1x = ix[r1 + i2], v1y = iy[r1 + i2];
          const e0x = v1x - v0x, e0y = v1y - v0y;
          const e0Sq = e0x * e0x + e0y * e0y;
          if (useCapBound) {
            const minA2 = areaH + c012 + _minCap4[i2] - boundEps;
            if (minA2 > 0) {
              const t0 = 0.375 * minA2;
              if (e0Sq <= t0 * t0) continue;
            }
          }

          let p15 = -(nx0 * v1x + ny0 * v1y + d0); if (p15 < 0) p15 = 0;
          const t1_0 = tx0 * v1x + ty0 * v1y;

          const a3Lo = a2 + 0x14 > a3LoBase ? a2 + 0x14 : a3LoBase;
          const a3Hi = a2 + 0x40 < a3HiBase ? a2 + 0x40 : a3HiBase;
          const r2 = i2 * m;

          const fg3 = firstGe[a3Lo < 256 ? a3Lo : 256];
          const i3Start = i2 + 1 > fg3 ? i2 + 1 : fg3;
          for (let i3 = i3Start; i3 < m; i3++) {
            const a3 = ang[i3];
            if (a3 > a3Hi) break;
            const c0123 = useCapBound ? c012 + cap[r2 + i3] : 0;
            if (useCapBound && c0123 + _minCap3[i3] >= budget) continue;

            const v2x = ix[r2 + i3], v2y = iy[r2 + i3];
            const area012 = e0x * (v2y - v0y) - e0y * (v2x - v0x);
            if (area012 <= 0 || area012 >= 2 * bestCost) continue;

            const e1x = v2x - v1x, e1y = v2y - v1y;
            const e1Sq = e1x * e1x + e1y * e1y;
            const minE01 = e0Sq < e1Sq ? e0Sq : e1Sq;
            if (useCapBound) {
              const minA3 = areaH + c0123 + _minCap3[i3] - boundEps;
              if (minA3 > 0) {
                const t1 = 0.375 * minA3;
                if (minE01 <= t1 * t1) continue;
              }
            }

            let p25 = -(nx0 * v2x + ny0 * v2y + d0); if (p25 < 0) p25 = 0;
            const t2_0 = tx0 * v2x + ty0 * v2y;

            const a4Lo = a3 + 0x14 > a4LoBase ? a3 + 0x14 : a4LoBase;
            const a4Hi = a3 + 0x40 < a4HiBase ? a3 + 0x40 : a4HiBase;
            const r3 = i3 * m;
            let d02 = -1;

            const fg4 = firstGe[a4Lo < 256 ? a4Lo : 256];
            const i4Start = i3 + 1 > fg4 ? i3 + 1 : fg4;
            for (let i4 = i4Start; i4 < m; i4++) {
              const a4 = ang[i4];
              if (a4 > a4Hi) break;
              const c01234 = useCapBound ? c0123 + cap[r3 + i4] : 0;
              if (useCapBound && c01234 + _minCap2[i4] >= budget) continue;

              const v3x = ix[r3 + i4], v3y = iy[r3 + i4];
              const tri023 = (v2x - v0x) * (v3y - v0y) - (v2y - v0y) * (v3x - v0x);
              const area0123 = area012 + tri023;
              if (tri023 <= 0 || area0123 >= 2 * bestCost) continue;

              const e2x = v3x - v2x, e2y = v3y - v2y;
              const e2Sq = e2x * e2x + e2y * e2y;
              const minE012 = minE01 < e2Sq ? minE01 : e2Sq;
              const minA4 = useCapBound ? areaH + c01234 + _minCap2[i4] - boundEps : 0;
              if (useCapBound) {
                if (minA4 > 0) {
                  const t2 = 0.375 * minA4;
                  if (minE012 <= t2 * t2) continue;
                }
              } else {
                const minThreshSq = (0.1875 * area0123) * (0.1875 * area0123);
                if (minE012 <= minThreshSq) continue;
              }

              const a5Lo = a4 + 0x14 > a5LoBase ? a4 + 0x14 : a5LoBase;
              const a5Hi = a4 + 0x40 < a5HiBase ? a4 + 0x40 : a5HiBase;
              const r4 = i4 * m;

              const fg5 = firstGe[a5Lo < 256 ? a5Lo : 256];
              let lo5 = i4 + 1 > fg5 ? i4 + 1 : fg5;
              let hi5 = firstGe[a5Hi + 1 < 256 ? a5Hi + 1 : 256] - 1;
              if (hi5 >= m) hi5 = m - 1;
              if (lo5 > hi5) continue;

              let d03 = -1, d13 = -1;
              let minD4 = 0;

              if (useCapBound) {
                while (lo5 <= hi5 && c01234 + cap[r4 + lo5] + _minCap1[lo5] >= budget) lo5++;
                if (lo5 > hi5) continue;
                while (hi5 >= lo5 && c01234 + cap[r4 + hi5] + _minCap1[hi5] >= budget) hi5--;

                // Exact lossless segment-distance lower bound across all 8 non-fan triangulations:
                // v4 lies on line i4 within [inter(i4, lo5), inter(i4, hi5)]; v5 lies on line i0 within [inter(lo5, i0), inter(hi5, i0)].
                if (hi5 > lo5 && edgeWeight > 0) {
                  if (d02 < 0) {
                    const dx = v2x - v0x, dy = v2y - v0y;
                    d02 = Math.sqrt(dx * dx + dy * dy);
                  }
                  const dx03 = v3x - v0x, dy03 = v3y - v0y;
                  const dx13 = v3x - v1x, dy13 = v3y - v1y;
                  d03 = Math.sqrt(dx03 * dx03 + dy03 * dy03);
                  d13 = Math.sqrt(dx13 * dx13 + dy13 * dy13);

                  const nx4 = kNx[i4], ny4 = kNy[i4], d4 = kD[i4];
                  const tx4 = -ny4, ty4 = nx4;
                  const t4A = tx4 * ix[r4 + lo5] + ty4 * iy[r4 + lo5];
                  const t4B = tx4 * ix[r4 + hi5] + ty4 * iy[r4 + hi5];
                  const t4Min = (t4A < t4B ? t4A : t4B) - 1e-4;
                  const t4Max = (t4A > t4B ? t4A : t4B) + 1e-4;
                  const t5A = tx0 * ix[lo5 * m + i0] + ty0 * iy[lo5 * m + i0];
                  const t5B = tx0 * ix[hi5 * m + i0] + ty0 * iy[hi5 * m + i0];
                  const t5Min = (t5A < t5B ? t5A : t5B) - 1e-4;
                  const t5Max = (t5A > t5B ? t5A : t5B) + 1e-4;

                  let p04 = -(nx4 * v0x + ny4 * v0y + d4); if (p04 < 0) p04 = 0;
                  const t0_4 = tx4 * v0x + ty4 * v0y;
                  const dt04 = t0_4 < t4Min ? t4Min - t0_4 : (t0_4 > t4Max ? t0_4 - t4Max : 0);
                  const lb04 = dt04 > 0 ? Math.sqrt(p04 * p04 + dt04 * dt04) : p04;

                  let p14 = -(nx4 * v1x + ny4 * v1y + d4); if (p14 < 0) p14 = 0;
                  const t1_4 = tx4 * v1x + ty4 * v1y;
                  const dt14 = t1_4 < t4Min ? t4Min - t1_4 : (t1_4 > t4Max ? t1_4 - t4Max : 0);
                  const lb14 = dt14 > 0 ? Math.sqrt(p14 * p14 + dt14 * dt14) : p14;

                  let p24 = -(nx4 * v2x + ny4 * v2y + d4); if (p24 < 0) p24 = 0;
                  const t2_4 = tx4 * v2x + ty4 * v2y;
                  const dt24 = t2_4 < t4Min ? t4Min - t2_4 : (t2_4 > t4Max ? t2_4 - t4Max : 0);
                  const lb24 = dt24 > 0 ? Math.sqrt(p24 * p24 + dt24 * dt24) : p24;

                  const dt15 = t1_0 < t5Min ? t5Min - t1_0 : (t1_0 > t5Max ? t1_0 - t5Max : 0);
                  const lb15 = dt15 > 0 ? Math.sqrt(p15 * p15 + dt15 * dt15) : p15;

                  const dt25 = t2_0 < t5Min ? t5Min - t2_0 : (t2_0 > t5Max ? t2_0 - t5Max : 0);
                  const lb25 = dt25 > 0 ? Math.sqrt(p25 * p25 + dt25 * dt25) : p25;

                  let p35 = -(nx0 * v3x + ny0 * v3y + d0); if (p35 < 0) p35 = 0;
                  const t3_0 = tx0 * v3x + ty0 * v3y;
                  const dt35 = t3_0 < t5Min ? t5Min - t3_0 : (t3_0 > t5Max ? t3_0 - t5Max : 0);
                  const lb35 = dt35 > 0 ? Math.sqrt(p35 * p35 + dt35 * dt35) : p35;

                  minD4 = d02 + lb04 + lb24;
                  let s = d13 + lb15 + lb35; if (s < minD4) minD4 = s;
                  s = d02 + d03 + lb35; if (s < minD4) minD4 = s;
                  s = d02 + lb25 + lb35; if (s < minD4) minD4 = s;
                  s = lb04 + d13 + lb14; if (s < minD4) minD4 = s;
                  s = d03 + lb04 + d13; if (s < minD4) minD4 = s;
                  s = lb15 + lb24 + lb25; if (s < minD4) minD4 = s;
                  s = lb14 + lb15 + lb24; if (s < minD4) minD4 = s;
                  if (minA4 + edgeWeight * minD4 >= bestCost) continue;
                }
              }

              for (let i5 = lo5; i5 <= hi5; i5++) {
                if (useCapBound) {
                  const aEst = areaH + c01234 + cap[r4 + i5] + _minCap1[i5] - boundEps;
                  if (aEst + edgeWeight * minD4 >= bestCost) continue;
                }

                const v4x = ix[r4 + i5], v4y = iy[r4 + i5];
                const v5x = ix[i5 * m + i0], v5y = iy[i5 * m + i0];

                const area = 0.5 * (
                  area0123 +
                  (v3x - v0x) * (v4y - v0y) - (v3y - v0y) * (v4x - v0x) +
                  (v4x - v0x) * (v5y - v0y) - (v4y - v0y) * (v5x - v0x)
                );
                if (area <= 0 || area >= bestCost) continue;

                const thresh = 0.375 * area; // k_6 = 3/8
                const threshSq = thresh * thresh;
                if (minE012 <= threshSq) continue;
                const e3x = v4x - v3x, e3y = v4y - v3y;
                if (e3x * e3x + e3y * e3y <= threshSq) continue;
                const e4x = v5x - v4x, e4y = v5y - v4y;
                if (e4x * e4x + e4y * e4y <= threshSq) continue;
                const e5x = v0x - v5x, e5y = v0y - v5y;
                if (e5x * e5x + e5y * e5y <= threshSq) continue;

                if (d02 < 0) {
                  const dx = v2x - v0x, dy = v2y - v0y;
                  d02 = Math.sqrt(dx * dx + dy * dy);
                }
                if (d03 < 0) {
                  const dx0 = v3x - v0x, dy0 = v3y - v0y;
                  const dx1 = v3x - v1x, dy1 = v3y - v1y;
                  d03 = Math.sqrt(dx0 * dx0 + dy0 * dy0);
                  d13 = Math.sqrt(dx1 * dx1 + dy1 * dy1);
                }
                const dx04 = v4x - v0x, dy04 = v4y - v0y;
                const dx14 = v4x - v1x, dy14 = v4y - v1y;
                const dx15 = v5x - v1x, dy15 = v5y - v1y;
                const dx24 = v4x - v2x, dy24 = v4y - v2y;
                const dx25 = v5x - v2x, dy25 = v5y - v2y;
                const dx35 = v5x - v3x, dy35 = v5y - v3y;
                const d04 = Math.sqrt(dx04 * dx04 + dy04 * dy04);
                const d14 = Math.sqrt(dx14 * dx14 + dy14 * dy14);
                const d15 = Math.sqrt(dx15 * dx15 + dy15 * dy15);
                const d24 = Math.sqrt(dx24 * dx24 + dy24 * dy24);
                const d25 = Math.sqrt(dx25 * dx25 + dy25 * dy25);
                const d35 = Math.sqrt(dx35 * dx35 + dy35 * dy35);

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
                  if (useCapBound) budget = maxAreaFromCost6(bestCost, edgeWeight) - areaH + boundEps;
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

  // 3. Optimal 3-gon search (`sub_140080c40`, 128-dir pruned set) AFTER 4/5/6-gon.
  // Avoids building the 128×128 intersection matrix altogether: uses the exact analytic triangle area
  // `Area(L0, L1, L2) = h^2 * sin(a1 - a0) / (2 * sin(a2 - a1) * sin(a0 - a2))` with `h = -(n2·v0 + d2)`
  // on 1D L1-resident arrays, computing exact vertices `(v1, v2)` only for candidates passing the filter!
  {
    const m3 = pruneLines(1);
    const a3 = _pAng, fg3 = _pFirstGe, kept3 = _pKeptIdx;
    const kNx3 = _pNx, kNy3 = _pNy, kD3 = _pD;
    const hx3 = _hVertX, hy3 = _hVertY, pref3 = _hPrefCross;
    let useCap3 = m3 >= 3;
    let areaH3 = 0;
    let eps3 = 0;
    if (useCap3) {
      for (let k = 0; k < m3; k++) {
        const next = k + 1 < m3 ? k + 1 : 0;
        const gap = (a3[next] - a3[k]) & 255;
        if (gap === 0 || gap >= 128) { useCap3 = false; break; }
        const nxa = kNx3[k], nya = kNy3[k], da = kD3[k];
        const nxb = kNx3[next], nyb = kNy3[next], db = kD3[next];
        const det = nxa * nyb - nya * nxb;
        if (Math.abs(det) <= 1e-7) { useCap3 = false; break; }
        const inv = 1 / det;
        hx3[k] = (nya * db - nyb * da) * inv;
        hy3[k] = (nxb * da - nxa * db) * inv;
      }
      if (useCap3) {
        for (let k = 0; k < m3; k++) {
          const prev = k === 0 ? m3 - 1 : k - 1;
          const dotT = -kNy3[k] * (hx3[k] - hx3[prev]) + kNx3[k] * (hy3[k] - hy3[prev]);
          if (dotT < -1e-5) { useCap3 = false; break; }
        }
      }
      if (useCap3) {
        pref3[0] = 0;
        for (let k = 0; k < m3 * 2; k++) {
          const a = k < m3 ? k : k - m3;
          const b = a + 1 < m3 ? a + 1 : 0;
          pref3[k + 1] = pref3[k] + (hx3[a] * hy3[b] - hy3[a] * hx3[b]);
        }
        areaH3 = 0.5 * pref3[m3];
        if (!(areaH3 > 1e-9)) useCap3 = false;
        else eps3 = 1e-4 * areaH3 + 1e-8;
      }
    }

    for (let i0 = 0; i0 < m3; i0++) {
      const a0 = a3[i0];
      if (a0 > 0x70) break;
      const idx0 = kept3[i0];
      const nx0 = kNx3[i0], ny0 = kNy3[i0], d0 = kD3[i0];
      const a1Lo = a0 + 0x20, a1Hi = a0 + 0x70 < 0xff ? a0 + 0x70 : 0xff;
      const a2LoBase = a0 + 0x90, a2HiBase = a0 + 0xe0 < 0xff ? a0 + 0xe0 : 0xff;
      const h0x = useCap3 ? hx3[i0] : 0;
      const h0y = useCap3 ? hy3[i0] : 0;
      const p0 = useCap3 ? pref3[i0] : 0;

      const i1Start = i0 + 1 > fg3[a1Lo] ? i0 + 1 : fg3[a1Lo];
      for (let i1 = i1Start; i1 < m3; i1++) {
        const a1 = a3[i1];
        if (a1 > a1Hi) break;
        const idx1 = kept3[i1];
        const nx1 = kNx3[i1], ny1 = kNy3[i1], d1 = kD3[i1];
        const det01 = nx0 * ny1 - ny0 * nx1;
        if (Math.abs(det01) <= 1e-7) continue;
        const inv01 = 1 / det01;
        // Match Float32 intersection storage precision of `pruneLines` for exact bit parity
        const v0x = Math.fround((ny0 * d1 - ny1 * d0) * inv01);
        const v0y = Math.fround((nx1 * d0 - nx0 * d1) * inv01);

        if (useCap3) {
          const i1p = i1 - 1;
          const c01 = 0.5 * ((h0x * v0y - h0y * v0x) + (v0x * hy3[i1p] - v0y * hx3[i1p]) - (pref3[i1p] - p0));
          if (c01 > 0 && areaH3 + c01 - eps3 >= bestCost) continue;
        }

        const a2Lo = a1 + 0x20 > a2LoBase ? a1 + 0x20 : a2LoBase;
        const a2Hi = a1 + 0x70 < a2HiBase ? a1 + 0x70 : a2HiBase;
        const sin01 = SIN_128[idx1 - idx0];
        let maxHSqPerSin = Number.isFinite(bestCost) ? (2.001 * bestCost) / sin01 : Infinity;

        const i2Start = i1 + 1 > fg3[a2Lo] ? i1 + 1 : fg3[a2Lo];
        for (let i2 = i2Start; i2 < m3; i2++) {
          const a2 = a3[i2];
          if (a2 > a2Hi) break;

          // Analytic altitude filter: Area(L0,L1,L2) = h^2 * sin01 / (2 * sin12 * sin20)
          // Note `sin12 = sin(idx2 - idx1) > 0` and `sin20 = sin(128 + idx0 - idx2) > 0` for all valid 3-gon gaps!
          const nx2 = kNx3[i2], ny2 = kNy3[i2], d2 = kD3[i2];
          const h = -(nx2 * v0x + ny2 * v0y + d2);
          if (h <= 0) continue;
          const idx2 = kept3[i2];
          const sinProd = SIN_128[idx2 - idx1] * SIN_128[128 + idx0 - idx2];
          if (h * h >= maxHSqPerSin * sinProd) continue;

          const det12 = nx1 * ny2 - ny1 * nx2;
          const det20 = nx2 * ny0 - ny2 * nx0;
          if (Math.abs(det12) <= 1e-7 || Math.abs(det20) <= 1e-7) continue;
          const inv12 = 1 / det12;
          const inv20 = 1 / det20;
          const v1x = Math.fround((ny1 * d2 - ny2 * d1) * inv12);
          const v1y = Math.fround((nx2 * d1 - nx1 * d2) * inv12);
          const v2x = Math.fround((ny2 * d0 - ny0 * d2) * inv20);
          const v2y = Math.fround((nx0 * d2 - nx2 * d0) * inv20);

          const e0x = v1x - v0x, e0y = v1y - v0y;
          const e2x = v0x - v2x, e2y = v0y - v2y;
          const area = 0.5 * (e0x * (-e2y) - e0y * (-e2x));
          if (area <= 0 || (bestN === 3 ? area >= bestCost : area > bestCost)) continue;

          const e1x = v2x - v1x, e1y = v2y - v1y;
          const e0Sq = e0x * e0x + e0y * e0y;
          const e1Sq = e1x * e1x + e1y * e1y;
          const e2Sq = e2x * e2x + e2y * e2y;
          const minSq = e0Sq < e1Sq ? (e0Sq < e2Sq ? e0Sq : e2Sq) : (e1Sq < e2Sq ? e1Sq : e2Sq);
          const thresh = 0.0625 * area; // k_3 = 1/16
          if (minSq <= thresh * thresh) continue;

          bestCost = area;
          maxHSqPerSin = (2.001 * bestCost) / sin01;
          bestN = 3;
          bestTri = 0;
          bestVx[0] = v0x; bestVy[0] = v0y;
          bestVx[1] = v1x; bestVy[1] = v1y;
          bestVx[2] = v2x; bestVy[2] = v2y;
        }
      }
    }
  }

  if (bestN < 3) {
    return { polygon: _EMPTY_F32, triangulation: 1 };
  }
  const poly = new Float32Array(bestN * 2);
  if (needsNorm) {
    for (let i = 0; i < bestN; i++) {
      poly[i * 2] = bestVx[i] * scale + cx;
      poly[i * 2 + 1] = bestVy[i] * scale + cy;
    }
  } else {
    for (let i = 0; i < bestN; i++) {
      poly[i * 2] = bestVx[i];
      poly[i * 2 + 1] = bestVy[i];
    }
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

// Precomputed Bernstein basis weights at t = 1/8 .. 8/8 for `cubicQuadAreaError`
const _CB0 = new Float64Array(8);
const _CB1 = new Float64Array(8);
const _CB2 = new Float64Array(8);
const _CB3 = new Float64Array(8);
const _QB0 = new Float64Array(8);
const _QB1 = new Float64Array(8);
const _QB2 = new Float64Array(8);
for (let i = 0; i < 8; i++) {
  const t = (i + 1) * 0.125;
  const u = 1 - t;
  const u2 = u * u, t2 = t * t;
  _CB0[i] = u2 * u;
  _CB1[i] = 3 * u2 * t;
  _CB2[i] = 3 * u * t2;
  _CB3[i] = t2 * t;
  _QB0[i] = u2;
  _QB1[i] = 2 * t * u;
  _QB2[i] = t2;
}

function extractCubicInterval(c: Cubic2D, t0: number, t1: number): Cubic2D {
  const u0 = 1 - t0, u02 = u0 * u0, t02 = t0 * t0;
  const p0x = u02 * u0 * c.x0 + 3 * u02 * t0 * c.x1 + 3 * u0 * t02 * c.x2 + t02 * t0 * c.x3;
  const p0y = u02 * u0 * c.y0 + 3 * u02 * t0 * c.y1 + 3 * u0 * t02 * c.y2 + t02 * t0 * c.y3;

  const u1 = 1 - t1, u12 = u1 * u1, t12 = t1 * t1;
  const p3x = u12 * u1 * c.x0 + 3 * u12 * t1 * c.x1 + 3 * u1 * t12 * c.x2 + t12 * t1 * c.x3;
  const p3y = u12 * u1 * c.y0 + 3 * u12 * t1 * c.y1 + 3 * u1 * t12 * c.y2 + t12 * t1 * c.y3;

  const dx10 = c.x1 - c.x0, dy10 = c.y1 - c.y0;
  const dx21 = c.x2 - c.x1, dy21 = c.y2 - c.y1;
  const dx32 = c.x3 - c.x2, dy32 = c.y3 - c.y2;

  const s = t1 - t0; // (t1 - t0)/3 * 3 cancels cleanly!
  const d0x = u02 * dx10 + 2 * u0 * t0 * dx21 + t02 * dx32;
  const d0y = u02 * dy10 + 2 * u0 * t0 * dy21 + t02 * dy32;
  const d1x = u12 * dx10 + 2 * u1 * t1 * dx21 + t12 * dx32;
  const d1y = u12 * dy10 + 2 * u1 * t1 * dy21 + t12 * dy32;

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
  const cx0 = c.x0, cy0 = c.y0, cx1 = c.x1, cy1 = c.y1, cx2 = c.x2, cy2 = c.y2, cx3 = c.x3, cy3 = c.y3;
  const qx1 = q.x1, qy1 = q.y1, qx2 = q.x2, qy2 = q.y2, qx3 = q.x3, qy3 = q.y3;
  let lenC = 0, lenQ = 0, area2C = 0, area2Q = 0;
  let prevCx = cx0, prevCy = cy0;
  let prevQx = qx1, prevQy = qy1;
  for (let i = 0; i < 8; i++) {
    const b0 = _CB0[i], b1 = _CB1[i], b2 = _CB2[i], b3 = _CB3[i];
    const cx = b0 * cx0 + b1 * cx1 + b2 * cx2 + b3 * cx3;
    const cy = b0 * cy0 + b1 * cy1 + b2 * cy2 + b3 * cy3;
    const q0 = _QB0[i], q1 = _QB1[i], q2 = _QB2[i];
    const qx = q0 * qx1 + q1 * qx2 + q2 * qx3;
    const qy = q0 * qy1 + q1 * qy2 + q2 * qy3;
    const dcx = cx - prevCx, dcy = cy - prevCy;
    const dqx = qx - prevQx, dqy = qy - prevQy;
    lenC += Math.sqrt(dcx * dcx + dcy * dcy);
    lenQ += Math.sqrt(dqx * dqx + dqy * dqy);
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

// Reusable tangent scratch buffers for `offsetContours` (synchronous, non-reentrant)
let _offCap = 64;
let _offT0x = new Float32Array(_offCap);
let _offT0y = new Float32Array(_offCap);
let _offT1x = new Float32Array(_offCap);
let _offT1y = new Float32Array(_offCap);

function ensureOffCap(n: number): void {
  if (n <= _offCap) return;
  let next = _offCap * 2;
  while (next < n) next *= 2;
  _offT0x = new Float32Array(next);
  _offT0y = new Float32Array(next);
  _offT1x = new Float32Array(next);
  _offT1y = new Float32Array(next);
  _offCap = next;
}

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

  const miter = miterLimit > 1.0 ? miterLimit : 1.0;
  const miterDist = outlineSize * miter;
  const miterThreshSq = miterDist * miterDist - outlineSize * outlineSize;

  // Pass 1: Signed shoelace area across all contours to auto-detect winding
  let signedArea = 0;
  for (let ci = 0; ci < contours.length; ci++) {
    const curves = contours[ci].curves;
    for (let i = 0; i < curves.length; i++) {
      const c = curves[i];
      signedArea += c.x1 * c.y3 - c.y1 * c.x3;
    }
  }
  // Left normal N(T) = (-Ty, Tx): negate d if CCW (signedArea > 0) so d*N always points outward
  const d = signedArea > 0 ? -outlineSize : outlineSize;

  const result: Contour[] = [];
  const segs: QuadraticCurve[] = [];

  for (let ci = 0; ci < contours.length; ci++) {
    const rawCurves = contours[ci].curves;
    segs.length = 0;
    for (let i = 0; i < rawCurves.length; i++) {
      const c = rawCurves[i];
      const dx13 = c.x3 - c.x1, dy13 = c.y3 - c.y1;
      const dx12 = c.x2 - c.x1, dy12 = c.y2 - c.y1;
      if (dx13 * dx13 + dy13 * dy13 > 1e-14 || dx12 * dx12 + dy12 * dy12 > 1e-14) {
        segs.push(c);
      }
    }
    const n = segs.length;
    if (n === 0) continue;

    ensureOffCap(n);
    const t0x = _offT0x, t0y = _offT0y, t1x = _offT1x, t1y = _offT1y;
    for (let i = 0; i < n; i++) {
      const c = segs[i];
      const deg = (c.x2 === c.x1 && c.y2 === c.y1) || (c.x2 === c.x3 && c.y2 === c.y3) || c.isLine;
      const mx = deg ? 0.5 * (c.x1 + c.x3) : c.x2;
      const my = deg ? 0.5 * (c.y1 + c.y3) : c.y2;

      const d0x = mx - c.x1, d0y = my - c.y1;
      const l0 = Math.sqrt(d0x * d0x + d0y * d0y);
      if (l0 > FLT_MIN) { const inv = 1 / l0; t0x[i] = d0x * inv; t0y[i] = d0y * inv; }
      else { t0x[i] = 1; t0y[i] = 0; }

      const d1x = c.x3 - mx, d1y = c.y3 - my;
      const l1 = Math.sqrt(d1x * d1x + d1y * d1y);
      if (l1 > FLT_MIN) { const inv = 1 / l1; t1x[i] = d1x * inv; t1y[i] = d1y * inv; }
      else { t1x[i] = 1; t1y[i] = 0; }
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
      const next = i + 1 < n ? i + 1 : 0;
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
          outCurves.push({ x1: q3x, y1: q3y, x2: q3x, y2: q3y, x3: q1NextX, y3: q1NextY, isLine: true });
        } else if (t * t < miterThreshSq) {
          const mx = q1NextX - t * T2x;
          const my = q1NextY - t * T2y;
          outCurves.push({ x1: q3x, y1: q3y, x2: q3x, y2: q3y, x3: mx, y3: my, isLine: true });
          outCurves.push({ x1: mx, y1: my, x2: q1NextX, y2: q1NextY, x3: q1NextX, y3: q1NextY, isLine: true });
        } else {
          const bdx = T1x - T2x, bdy = T1y - T2y;
          const bl = Math.sqrt(bdx * bdx + bdy * bdy);
          const Bx = bl > FLT_MIN ? bdx / bl : 1;
          const By = bl > FLT_MIN ? bdy / bl : 0;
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
            const hdx = hx - b1x, hdy = hy - b1y;
            const halfChord = Math.sqrt(hdx * hdx + hdy * hdy);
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
