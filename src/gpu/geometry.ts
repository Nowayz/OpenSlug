/**
 * Compact 68-byte Slug Vertex Packer & Mesh Builders (Text, Shapes, Albums, Solid Quads).
 *
 * Vertex Layout (68 bytes = 17 x 4-byte words):
 * - bytes  0..15: pos (f32x4) — object-space xy, outward miter dilation normal zw
 * - bytes 16..31: tex (f32x4) — em-space xy, u32 glyphLoc, u32 bandMaxAndFlags
 * - bytes 32..47: jac (f32x4) — inverse 2x2 Jacobian (j00, j01, j10, j11)
 * - bytes 48..63: bnd (f32x4) — (bandScaleX, bandScaleY, bandOffsetX, bandOffsetY)
 * - bytes 64..67: col (unorm8x4) — RGBA8 packed u32
 */

import {
  GlyphShaderFlags,
  ShaderFlags,
  type Affine2D,
  type BoundingBox,
  type ColorRGBA,
  type OpenSlugMeshData,
  type SlugAlbumData,
  type SlugShapeData,
} from '../core/types';
import {
  SLUG_POLYGON_TRIANGULATIONS,
  computeTransformedMiterNormals,
  linearToSrgb,
  multiplyAffine2D,
  packColorU32,
  srgbToLinear,
} from '../core/math';

export interface VerticalTextGradient {
  color2: ColorRGBA;
  y0: number;
  y1: number;
}

function packRgbaScalars(r: number, g: number, b: number, a: number): number {
  const rb = r <= 0 ? 0 : r >= 1 ? 255 : (r * 255 + 0.5) | 0;
  const gb = g <= 0 ? 0 : g >= 1 ? 255 : (g * 255 + 0.5) | 0;
  const bb = b <= 0 ? 0 : b >= 1 ? 255 : (b * 255 + 0.5) | 0;
  const ab = a <= 0 ? 0 : a >= 1 ? 255 : (a * 255 + 0.5) | 0;
  return ((ab << 24) | (bb << 16) | (gb << 8) | rb) >>> 0;
}

function packVerticalGradientColor(
  c1: ColorRGBA,
  grad: VerticalTextGradient,
  emY: number
): number {
  const denom = grad.y1 - grad.y0;
  const rawT = Math.abs(denom) > 1e-6 ? (emY - grad.y0) / denom : 0;
  const t = rawT <= 0 ? 0 : rawT >= 1 ? 1 : rawT;
  if (t <= 0) return packColorU32(c1);
  if (t >= 1) return packColorU32(grad.color2);
  const inv = 1 - t;
  const r = linearToSrgb(srgbToLinear(c1.r) * inv + srgbToLinear(grad.color2.r) * t);
  const g = linearToSrgb(srgbToLinear(c1.g) * inv + srgbToLinear(grad.color2.g) * t);
  const b = linearToSrgb(srgbToLinear(c1.b) * inv + srgbToLinear(grad.color2.b) * t);
  const a = c1.a * inv + grad.color2.a * t;
  return packRgbaScalars(r, g, b, a);
}

export const SLUG_VERTEX_STRIDE = 68; // bytes
export const SLUG_VERTEX_WORDS = 17;  // 32-bit words per vertex

export const SLUG_VERTEX_BUFFER_LAYOUT: GPUVertexBufferLayout = {
  arrayStride: SLUG_VERTEX_STRIDE,
  stepMode: 'vertex',
  attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x4' },  // pos (xy, miter dilation normal zw)
    { shaderLocation: 1, offset: 16, format: 'float32x2' }, // tex (em-space xy)
    { shaderLocation: 2, offset: 24, format: 'uint32x2' },  // loc (glyphLoc, bandMaxFlags — immune to float FTZ)
    { shaderLocation: 3, offset: 32, format: 'float32x4' }, // jac (inverse 2x2 Jacobian)
    { shaderLocation: 4, offset: 48, format: 'float32x4' }, // bnd (bandScale xy, bandOffset zw)
    { shaderLocation: 5, offset: 64, format: 'unorm8x4' },  // col (RGBA8)
  ],
};

// Reusable module-level scratch buffers (synchronous, non-reentrant) eliminating all per-glyph allocations
const _UNIT_QUAD_EM = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]);
const _scratchEmPts = new Float32Array(12);
const _scratchClipX = new Float32Array(4);
const _scratchClipY = new Float32Array(4);
let _scratchVertCap = 16;
let _scratchObjPts = new Float32Array(_scratchVertCap * 2);
let _scratchNormals = new Float32Array(_scratchVertCap * 2);
let _scratchColors = new Uint32Array(_scratchVertCap);
let _scratchValidCap = 256;
let _scratchValidVert = new Uint8Array(_scratchValidCap);

function ensureScratchVerts(n: number): void {
  if (n <= _scratchVertCap) return;
  let next = _scratchVertCap * 2;
  while (next < n) next *= 2;
  _scratchObjPts = new Float32Array(next * 2);
  _scratchNormals = new Float32Array(next * 2);
  _scratchColors = new Uint32Array(next);
  _scratchVertCap = next;
}

function ensureScratchValid(n: number): void {
  if (n <= _scratchValidCap) return;
  let next = _scratchValidCap * 2;
  while (next < n) next *= 2;
  _scratchValidVert = new Uint8Array(next);
  _scratchValidCap = next;
}

// Precomputed 8-sample fallback outline ring directions (default `outlineSamples = 8`)
const _RING8_COS = new Float64Array(8);
const _RING8_SIN = new Float64Array(8);
for (let s = 0; s < 8; s++) {
  const a = (s / 8) * Math.PI * 2;
  _RING8_COS[s] = Math.cos(a);
  _RING8_SIN[s] = Math.sin(a);
}

/**
 * Dynamic, growable 68-byte Slug vertex & index buffer builder.
 * Supports tight convex polygons (3..6 verts), axis-aligned quads, pre-baked Album stroke meshes,
 * and analytic anti-aliased solid quads (for underlines/strikethroughs).
 */
export class SlugMeshBuilder {
  private buf: ArrayBuffer;
  private f32: Float32Array;
  private u32: Uint32Array;
  // Store uint16 indices directly while `vCap <= 65535` (halves memory and makes `build()` a direct slice!)
  private idxU16: Uint16Array | null;
  private idxU32: Uint32Array | null;
  private vCount = 0;
  private iCount = 0;
  private vCap: number;
  private iCap: number;

  private shaderFlags = 0;
  private minX = Infinity;
  private minY = Infinity;
  private maxX = -Infinity;
  private maxY = -Infinity;

  // Last 2x2 inverse Jacobian cache (shared across nearly all glyphs in a text run)
  private lastM00 = NaN;
  private lastM01 = NaN;
  private lastM10 = NaN;
  private lastM11 = NaN;
  private lastJ00 = 1;
  private lastJ01 = 0;
  private lastJ10 = 0;
  private lastJ11 = 1;

  constructor(initialVertices = 256, initialIndices = 384) {
    this.vCap = Math.max(16, initialVertices);
    this.iCap = Math.max(24, initialIndices);
    this.buf = new ArrayBuffer(this.vCap * SLUG_VERTEX_STRIDE);
    this.f32 = new Float32Array(this.buf);
    this.u32 = new Uint32Array(this.buf);
    if (this.vCap <= 0xffff) {
      this.idxU16 = new Uint16Array(this.iCap);
      this.idxU32 = null;
    } else {
      this.idxU16 = null;
      this.idxU32 = new Uint32Array(this.iCap);
    }
  }

  get vertexCount(): number {
    return this.vCount;
  }

  get indexCount(): number {
    return this.iCount;
  }

  /** Reset vertex/index counts and bounds for buffer reuse without reallocating backing arrays. */
  reset(): void {
    this.vCount = 0;
    this.iCount = 0;
    this.shaderFlags = 0;
    this.minX = Infinity;
    this.minY = Infinity;
    this.maxX = -Infinity;
    this.maxY = -Infinity;
  }

  private promoteIndicesToU32(): void {
    if (this.idxU32) return;
    const u16 = this.idxU16!;
    const u32 = new Uint32Array(this.iCap);
    u32.set(u16.subarray(0, this.iCount));
    this.idxU32 = u32;
    this.idxU16 = null;
  }

  private ensureVertices(extra: number): void {
    const needed = this.vCount + extra;
    if (needed > 0xffff && this.idxU16) {
      this.promoteIndicesToU32();
    }
    if (needed <= this.vCap) return;
    let nextCap = this.vCap * 2;
    while (nextCap < needed) nextCap *= 2;
    const nextBuf = new ArrayBuffer(nextCap * SLUG_VERTEX_STRIDE);
    new Uint8Array(nextBuf).set(new Uint8Array(this.buf, 0, this.vCount * SLUG_VERTEX_STRIDE));
    this.buf = nextBuf;
    this.f32 = new Float32Array(this.buf);
    this.u32 = new Uint32Array(this.buf);
    this.vCap = nextCap;
  }

  private ensureIndices(extra: number): void {
    const needed = this.iCount + extra;
    if (needed <= this.iCap) return;
    let nextCap = this.iCap * 2;
    while (nextCap < needed) nextCap *= 2;
    if (this.idxU16) {
      const nextIdx = new Uint16Array(nextCap);
      nextIdx.set(this.idxU16.subarray(0, this.iCount));
      this.idxU16 = nextIdx;
    } else {
      const nextIdx = new Uint32Array(nextCap);
      nextIdx.set(this.idxU32!.subarray(0, this.iCount));
      this.idxU32 = nextIdx;
    }
    this.iCap = nextCap;
  }

  private updateInvJacobian(m00: number, m01: number, m10: number, m11: number): void {
    if (m00 === this.lastM00 && m01 === this.lastM01 && m10 === this.lastM10 && m11 === this.lastM11) {
      return;
    }
    this.lastM00 = m00;
    this.lastM01 = m01;
    this.lastM10 = m10;
    this.lastM11 = m11;
    const det = m00 * m11 - m01 * m10;
    if (Math.abs(det) < 1e-12) {
      this.lastJ00 = 1; this.lastJ01 = 0; this.lastJ10 = 0; this.lastJ11 = 1;
    } else {
      const inv = 1 / det;
      this.lastJ00 = m11 * inv;
      this.lastJ01 = -m01 * inv;
      this.lastJ10 = -m10 * inv;
      this.lastJ11 = m00 * inv;
    }
  }

  /**
   * Append a single Slug shape (font glyph or album vector shape) transformed by `transform`.
   * Uses the shape's tight 3..6-vertex convex bounding polygon + exact Terathon 16-pattern
   * triangulation (`0x140073500`) and exact CPU miter dilation normals (`0x14000F060`).
   * Optional `gradient` interpolates linearly in em-space Y between `color` and `gradient.color2`.
   */
  addShape(
    shape: SlugShapeData,
    transform: Affine2D,
    color: ColorRGBA,
    gradient?: VerticalTextGradient,
    clipBox?: BoundingBox
  ): void {
    this.addShapeParams(
      shape,
      transform.m00, transform.m01, transform.m10, transform.m11, transform.tx, transform.ty,
      color,
      gradient,
      clipBox
    );
  }

  /**
   * Scalar-matrix overload of `addShape` avoiding per-glyph `Affine2D` object allocations.
   */
  addShapeParams(
    shape: SlugShapeData,
    m00: number,
    m01: number,
    m10: number,
    m11: number,
    tx: number,
    ty: number,
    color: ColorRGBA,
    gradient?: VerticalTextGradient,
    clipBox?: BoundingBox
  ): void {
    if (shape.bandCountX === 0 || shape.bandCountY === 0) return;

    const isMulticolor = shape.isMulticolor === true;
    const sFlags = shape.shaderFlags;
    if (sFlags & GlyphShaderFlags.Linear) this.shaderFlags |= ShaderFlags.Linear;
    if (isMulticolor) this.shaderFlags |= ShaderFlags.Multicolor;
    if (sFlags & GlyphShaderFlags.EvenOdd) this.shaderFlags |= ShaderFlags.EvenOdd;
    if (sFlags >>> GlyphShaderFlags.GradientShift) this.shaderFlags |= ShaderFlags.Gradient;

    const polyLen = shape.polygon.length >>> 1;
    let emPts: Float32Array;
    let nVerts: number;
    let useCustomTri = false;
    let hasClipMask = false;

    // Exact SlugVulkan.exe 0x140056770 clip-box handling
    if (clipBox && Math.abs(m01) < 1e-7 && Math.abs(m10) < 1e-7 && Math.abs(m00) > 1e-9 && Math.abs(m11) > 1e-9) {
      let x0 = shape.bounds.minX;
      let y0 = shape.bounds.minY;
      let x1 = shape.bounds.maxX;
      let y1 = shape.bounds.maxY;
      const ox0 = m00 * x0 + tx;
      const ox1 = m00 * x1 + tx;
      const oy0 = m11 * y0 + ty;
      const oy1 = m11 * y1 + ty;
      const minOX = ox0 < ox1 ? ox0 : ox1, maxOX = ox0 > ox1 ? ox0 : ox1;
      const minOY = oy0 < oy1 ? oy0 : oy1, maxOY = oy0 > oy1 ? oy0 : oy1;
      if (maxOX <= clipBox.minX || minOX >= clipBox.maxX || maxOY <= clipBox.minY || minOY >= clipBox.maxY) {
        return; // Completely clipped
      }
      const needsClip =
        minOX < clipBox.minX || maxOX > clipBox.maxX || minOY < clipBox.minY || maxOY > clipBox.maxY;
      if (needsClip) {
        _scratchClipX[0] = 1; _scratchClipX[1] = 1; _scratchClipX[2] = 1; _scratchClipX[3] = 1;
        _scratchClipY[0] = 1; _scratchClipY[1] = 1; _scratchClipY[2] = 1; _scratchClipY[3] = 1;
        if (ox0 < clipBox.minX) { _scratchClipX[0] = 0; _scratchClipX[3] = 0; x0 = (clipBox.minX - tx) / m00; }
        else if (ox0 > clipBox.maxX) { _scratchClipX[0] = 0; _scratchClipX[3] = 0; x0 = (clipBox.maxX - tx) / m00; }
        else { x0 = (ox0 - tx) / m00; }

        if (ox1 < clipBox.minX) { _scratchClipX[1] = 0; _scratchClipX[2] = 0; x1 = (clipBox.minX - tx) / m00; }
        else if (ox1 > clipBox.maxX) { _scratchClipX[1] = 0; _scratchClipX[2] = 0; x1 = (clipBox.maxX - tx) / m00; }
        else { x1 = (ox1 - tx) / m00; }

        if (oy0 < clipBox.minY) { _scratchClipY[0] = 0; _scratchClipY[1] = 0; y0 = (clipBox.minY - ty) / m11; }
        else if (oy0 > clipBox.maxY) { _scratchClipY[0] = 0; _scratchClipY[1] = 0; y0 = (clipBox.maxY - ty) / m11; }
        else { y0 = (oy0 - ty) / m11; }

        if (oy1 < clipBox.minY) { _scratchClipY[2] = 0; _scratchClipY[3] = 0; y1 = (clipBox.minY - ty) / m11; }
        else if (oy1 > clipBox.maxY) { _scratchClipY[2] = 0; _scratchClipY[3] = 0; y1 = (clipBox.maxY - ty) / m11; }
        else { y1 = (oy1 - ty) / m11; }

        _scratchEmPts[0] = x0; _scratchEmPts[1] = y0;
        _scratchEmPts[2] = x1; _scratchEmPts[3] = y0;
        _scratchEmPts[4] = x1; _scratchEmPts[5] = y1;
        _scratchEmPts[6] = x0; _scratchEmPts[7] = y1;
        emPts = _scratchEmPts;
        nVerts = 4;
        hasClipMask = true;
      } else if (polyLen >= 3) {
        emPts = shape.polygon;
        nVerts = polyLen;
        useCustomTri = true;
      } else {
        if (x1 <= x0 || y1 <= y0) return;
        _scratchEmPts[0] = x0; _scratchEmPts[1] = y0;
        _scratchEmPts[2] = x1; _scratchEmPts[3] = y0;
        _scratchEmPts[4] = x1; _scratchEmPts[5] = y1;
        _scratchEmPts[6] = x0; _scratchEmPts[7] = y1;
        emPts = _scratchEmPts;
        nVerts = 4;
      }
    } else if (polyLen >= 3) {
      emPts = shape.polygon;
      nVerts = polyLen;
      useCustomTri = true;
    } else {
      const b = shape.bounds;
      if (b.maxX <= b.minX || b.maxY <= b.minY) return;
      _scratchEmPts[0] = b.minX; _scratchEmPts[1] = b.minY;
      _scratchEmPts[2] = b.maxX; _scratchEmPts[3] = b.minY;
      _scratchEmPts[4] = b.maxX; _scratchEmPts[5] = b.maxY;
      _scratchEmPts[6] = b.minX; _scratchEmPts[7] = b.maxY;
      emPts = _scratchEmPts;
      nVerts = 4;
    }

    if (nVerts > _scratchVertCap) ensureScratchVerts(nVerts);
    const objPts = _scratchObjPts;

    // Transform polygon vertices to object space (skip degenerate non-finite shapes)
    for (let i = 0; i < nVerts; i++) {
      const i2 = i * 2;
      const ex = emPts[i2];
      const ey = emPts[i2 + 1];
      const ox = m00 * ex + m01 * ey + tx;
      const oy = m10 * ex + m11 * ey + ty;
      if (!Number.isFinite(ex) || !Number.isFinite(ey) || !Number.isFinite(ox) || !Number.isFinite(oy)) {
        return;
      }
      objPts[i2] = ox;
      objPts[i2 + 1] = oy;
    }

    const emOrigX = shape.emOriginX ?? 0;
    const emOrigY = shape.emOriginY ?? 0;
    const bScaleX = Number.isFinite(shape.bandScaleX) ? shape.bandScaleX : 0;
    const bScaleY = Number.isFinite(shape.bandScaleY) ? shape.bandScaleY : 0;
    const bOffX = Number.isFinite(shape.bounds.minX) ? (emOrigX - shape.bounds.minX) * bScaleX : 0;
    const bOffY = Number.isFinite(shape.bounds.minY) ? (emOrigY - shape.bounds.minY) * bScaleY : 0;
    if (!Number.isFinite(bOffX) || !Number.isFinite(bOffY)) return;

    let minX = this.minX, minY = this.minY, maxX = this.maxX, maxY = this.maxY;
    for (let i = 0; i < nVerts; i++) {
      const i2 = i * 2;
      const ox = objPts[i2];
      const oy = objPts[i2 + 1];
      if (ox < minX) minX = ox;
      if (oy < minY) minY = oy;
      if (ox > maxX) maxX = ox;
      if (oy > maxY) maxY = oy;
    }
    this.minX = minX; this.minY = minY; this.maxX = maxX; this.maxY = maxY;

    const normals = computeTransformedMiterNormals(emPts, nVerts, m00, m01, m10, m11, _scratchNormals);
    if (hasClipMask) {
      for (let i = 0; i < nVerts; i++) {
        const i2 = i * 2;
        normals[i2] *= _scratchClipX[i];
        normals[i2 + 1] *= _scratchClipY[i];
      }
    }
    this.updateInvJacobian(m00, m01, m10, m11);
    const j00 = this.lastJ00, j01 = this.lastJ01, j10 = this.lastJ10, j11 = this.lastJ11;

    const bandMaxX = shape.bandCountX > 0 ? shape.bandCountX - 1 : 0;
    const bandMaxY = shape.bandCountY > 0 ? shape.bandCountY - 1 : 0;
    const locX = isMulticolor && shape.colorBandLocX !== undefined ? shape.colorBandLocX : shape.bandLocX;
    const locY = isMulticolor && shape.colorBandLocY !== undefined ? shape.colorBandLocY : shape.bandLocY;
    const glyphLoc = (((locY & 0xffff) << 16) | (locX & 0xffff)) >>> 0;
    const bandMaxFlags = ((((bandMaxY & 0xff) | sFlags) << 16) | (bandMaxX & 0xffff)) >>> 0;

    const flatPackedColor = gradient ? 0 : packColorU32(color);

    const expectedIndices = (nVerts - 2) * 3;
    this.ensureVertices(nVerts);
    this.ensureIndices(expectedIndices);

    const baseV = this.vCount;
    const f32 = this.f32;
    const u32 = this.u32;
    let w = baseV * SLUG_VERTEX_WORDS;
    for (let i = 0; i < nVerts; i++) {
      const i2 = i * 2;
      const ex = emPts[i2];
      const ey = emPts[i2 + 1];
      f32[w] = objPts[i2];
      f32[w + 1] = objPts[i2 + 1];
      f32[w + 2] = normals[i2];
      f32[w + 3] = normals[i2 + 1];

      f32[w + 4] = ex - emOrigX;
      f32[w + 5] = ey - emOrigY;
      u32[w + 6] = glyphLoc;
      u32[w + 7] = bandMaxFlags;

      f32[w + 8] = j00;
      f32[w + 9] = j01;
      f32[w + 10] = j10;
      f32[w + 11] = j11;

      f32[w + 12] = bScaleX;
      f32[w + 13] = bScaleY;
      f32[w + 14] = bOffX;
      f32[w + 15] = bOffY;

      u32[w + 16] = gradient
        ? packVerticalGradientColor(color, gradient, ey)
        : flatPackedColor;
      w += SLUG_VERTEX_WORDS;
    }

    const triCode = useCustomTri ? shape.polygonTriangulation : undefined;
    const triPattern =
      triCode !== undefined && triCode >= 0 && triCode < SLUG_POLYGON_TRIANGULATIONS.length
        ? SLUG_POLYGON_TRIANGULATIONS[triCode]
        : undefined;

    const idxDst = this.idxU16 ?? this.idxU32!;
    let ic = this.iCount;
    // All entries in SLUG_POLYGON_TRIANGULATIONS of length `(nVerts-2)*3` have indices strictly `< nVerts`
    if (triPattern && triPattern.length === expectedIndices) {
      for (let k = 0; k < expectedIndices; k++) {
        idxDst[ic++] = baseV + triPattern[k];
      }
    } else {
      for (let t = 1; t < nVerts - 1; t++) {
        idxDst[ic++] = baseV;
        idxDst[ic++] = baseV + t;
        idxDst[ic++] = baseV + t + 1;
      }
    }
    this.iCount = ic;
    this.vCount = baseV + nVerts;
  }

  /**
   * Append `samples` ring-offset copies of a single shape (fallback geometric outline ring).
   * Computes polygon bounds, miter normals, inverse Jacobian, and packed vertex attributes ONCE
   * instead of `samples` times (8× less CPU work when `samples = 8`, bit-exact vertex parity!).
   */
  addShapeRing(
    shape: SlugShapeData,
    m00: number,
    m01: number,
    m10: number,
    m11: number,
    tx: number,
    ty: number,
    radius: number,
    samples: number,
    color: ColorRGBA,
    gradient?: VerticalTextGradient,
    clipBox?: BoundingBox
  ): void {
    if (samples <= 0 || shape.bandCountX === 0 || shape.bandCountY === 0) return;

    // If clipped, fall back per-sample to exact clip-box handling
    if (clipBox) {
      for (let s = 0; s < samples; s++) {
        const cosA = samples === 8 ? _RING8_COS[s] : Math.cos((s / samples) * Math.PI * 2);
        const sinA = samples === 8 ? _RING8_SIN[s] : Math.sin((s / samples) * Math.PI * 2);
        this.addShapeParams(
          shape, m00, m01, m10, m11, tx + cosA * radius, ty + sinA * radius, color, gradient, clipBox
        );
      }
      return;
    }

    const isMulticolor = shape.isMulticolor === true;
    const sFlags = shape.shaderFlags;
    if (sFlags & GlyphShaderFlags.Linear) this.shaderFlags |= ShaderFlags.Linear;
    if (isMulticolor) this.shaderFlags |= ShaderFlags.Multicolor;
    if (sFlags & GlyphShaderFlags.EvenOdd) this.shaderFlags |= ShaderFlags.EvenOdd;
    if (sFlags >>> GlyphShaderFlags.GradientShift) this.shaderFlags |= ShaderFlags.Gradient;

    const polyLen = shape.polygon.length >>> 1;
    let emPts: Float32Array;
    let nVerts: number;
    let useCustomTri = false;
    if (polyLen >= 3) {
      emPts = shape.polygon;
      nVerts = polyLen;
      useCustomTri = true;
    } else {
      const b = shape.bounds;
      if (b.maxX <= b.minX || b.maxY <= b.minY) return;
      _scratchEmPts[0] = b.minX; _scratchEmPts[1] = b.minY;
      _scratchEmPts[2] = b.maxX; _scratchEmPts[3] = b.minY;
      _scratchEmPts[4] = b.maxX; _scratchEmPts[5] = b.maxY;
      _scratchEmPts[6] = b.minX; _scratchEmPts[7] = b.maxY;
      emPts = _scratchEmPts;
      nVerts = 4;
    }

    if (nVerts > _scratchVertCap) ensureScratchVerts(nVerts);
    const baseObj = _scratchObjPts;
    let lMinX = Infinity, lMinY = Infinity, lMaxX = -Infinity, lMaxY = -Infinity;
    for (let i = 0; i < nVerts; i++) {
      const i2 = i * 2;
      const ex = emPts[i2];
      const ey = emPts[i2 + 1];
      const ox = m00 * ex + m01 * ey + tx;
      const oy = m10 * ex + m11 * ey + ty;
      if (!Number.isFinite(ex) || !Number.isFinite(ey) || !Number.isFinite(ox) || !Number.isFinite(oy)) {
        return;
      }
      baseObj[i2] = ox;
      baseObj[i2 + 1] = oy;
      if (ox < lMinX) lMinX = ox;
      if (oy < lMinY) lMinY = oy;
      if (ox > lMaxX) lMaxX = ox;
      if (oy > lMaxY) lMaxY = oy;
    }

    const emOrigX = shape.emOriginX ?? 0;
    const emOrigY = shape.emOriginY ?? 0;
    const bScaleX = Number.isFinite(shape.bandScaleX) ? shape.bandScaleX : 0;
    const bScaleY = Number.isFinite(shape.bandScaleY) ? shape.bandScaleY : 0;
    const bOffX = Number.isFinite(shape.bounds.minX) ? (emOrigX - shape.bounds.minX) * bScaleX : 0;
    const bOffY = Number.isFinite(shape.bounds.minY) ? (emOrigY - shape.bounds.minY) * bScaleY : 0;
    if (!Number.isFinite(bOffX) || !Number.isFinite(bOffY)) return;

    const normals = computeTransformedMiterNormals(emPts, nVerts, m00, m01, m10, m11, _scratchNormals);
    this.updateInvJacobian(m00, m01, m10, m11);
    const j00 = this.lastJ00, j01 = this.lastJ01, j10 = this.lastJ10, j11 = this.lastJ11;

    const bandMaxX = shape.bandCountX > 0 ? shape.bandCountX - 1 : 0;
    const bandMaxY = shape.bandCountY > 0 ? shape.bandCountY - 1 : 0;
    const locX = isMulticolor && shape.colorBandLocX !== undefined ? shape.colorBandLocX : shape.bandLocX;
    const locY = isMulticolor && shape.colorBandLocY !== undefined ? shape.colorBandLocY : shape.bandLocY;
    const glyphLoc = (((locY & 0xffff) << 16) | (locX & 0xffff)) >>> 0;
    const bandMaxFlags = ((((bandMaxY & 0xff) | sFlags) << 16) | (bandMaxX & 0xffff)) >>> 0;

    const colors = _scratchColors;
    if (gradient) {
      for (let i = 0; i < nVerts; i++) {
        colors[i] = packVerticalGradientColor(color, gradient, emPts[i * 2 + 1]);
      }
    } else {
      const c = packColorU32(color);
      for (let i = 0; i < nVerts; i++) colors[i] = c;
    }

    const expectedIndices = (nVerts - 2) * 3;
    const triCode = useCustomTri ? shape.polygonTriangulation : undefined;
    const triPattern =
      triCode !== undefined && triCode >= 0 && triCode < SLUG_POLYGON_TRIANGULATIONS.length &&
      SLUG_POLYGON_TRIANGULATIONS[triCode].length === expectedIndices
        ? SLUG_POLYGON_TRIANGULATIONS[triCode]
        : undefined;

    this.ensureVertices(nVerts * samples);
    this.ensureIndices(expectedIndices * samples);

    const f32 = this.f32;
    const u32 = this.u32;
    const idxDst = this.idxU16 ?? this.idxU32!;
    let baseV = this.vCount;
    let ic = this.iCount;
    let minX = this.minX, minY = this.minY, maxX = this.maxX, maxY = this.maxY;

    for (let s = 0; s < samples; s++) {
      const dx = (samples === 8 ? _RING8_COS[s] : Math.cos((s / samples) * Math.PI * 2)) * radius;
      const dy = (samples === 8 ? _RING8_SIN[s] : Math.sin((s / samples) * Math.PI * 2)) * radius;

      // Track bounds identically to per-sample addShape (using Float32-rounded objPts matches exact loop)
      if (lMinX + dx < minX) minX = lMinX + dx;
      if (lMinY + dy < minY) minY = lMinY + dy;
      if (lMaxX + dx > maxX) maxX = lMaxX + dx;
      if (lMaxY + dy > maxY) maxY = lMaxY + dy;

      let w = baseV * SLUG_VERTEX_WORDS;
      for (let i = 0; i < nVerts; i++) {
        const i2 = i * 2;
        const ex = emPts[i2];
        const ey = emPts[i2 + 1];
        // Compute `(m00*ex + m01*ey + (tx + dx))` in same order as addShape for exact Float32 parity
        f32[w] = m00 * ex + m01 * ey + (tx + dx);
        f32[w + 1] = m10 * ex + m11 * ey + (ty + dy);
        f32[w + 2] = normals[i2];
        f32[w + 3] = normals[i2 + 1];

        f32[w + 4] = ex - emOrigX;
        f32[w + 5] = ey - emOrigY;
        u32[w + 6] = glyphLoc;
        u32[w + 7] = bandMaxFlags;

        f32[w + 8] = j00;
        f32[w + 9] = j01;
        f32[w + 10] = j10;
        f32[w + 11] = j11;

        f32[w + 12] = bScaleX;
        f32[w + 13] = bScaleY;
        f32[w + 14] = bOffX;
        f32[w + 15] = bOffY;

        u32[w + 16] = colors[i];
        w += SLUG_VERTEX_WORDS;
      }

      if (triPattern) {
        for (let k = 0; k < expectedIndices; k++) {
          idxDst[ic++] = baseV + triPattern[k];
        }
      } else {
        for (let t = 1; t < nVerts - 1; t++) {
          idxDst[ic++] = baseV;
          idxDst[ic++] = baseV + t;
          idxDst[ic++] = baseV + t + 1;
        }
      }
      baseV += nVerts;
    }

    this.minX = minX; this.minY = minY; this.maxX = maxX; this.maxY = maxY;
    this.vCount = baseV;
    this.iCount = ic;
  }

  /**
   * Append an analytic anti-aliased solid quad (underlines, strikethroughs, highlights)
   * using the `SOLID_QUAD_SENTINEL (0xFFFF)` fast path in `openslug.wgsl`.
   */
  addSolidQuad(
    x: number,
    y: number,
    width: number,
    height: number,
    color: ColorRGBA,
    skewX = 0,
    gradient?: VerticalTextGradient,
    emY0 = 0,
    emY1 = 1
  ): void {
    if (width <= 0 || height <= 0) return;

    const m00 = width;
    const m01 = skewX * height;
    const m10 = 0;
    const m11 = height;
    this.updateInvJacobian(m00, m01, m10, m11);
    const j00 = this.lastJ00, j01 = this.lastJ01, j10 = this.lastJ10, j11 = this.lastJ11;

    const objPts = _scratchObjPts;
    objPts[0] = x;                  objPts[1] = y;
    objPts[2] = x + width;          objPts[3] = y;
    objPts[4] = x + width + m01;    objPts[5] = y + height;
    objPts[6] = x + m01;            objPts[7] = y + height;

    let minX = this.minX, minY = this.minY, maxX = this.maxX, maxY = this.maxY;
    for (let i = 0; i < 8; i += 2) {
      const ox = objPts[i], oy = objPts[i + 1];
      if (ox < minX) minX = ox;
      if (oy < minY) minY = oy;
      if (ox > maxX) maxX = ox;
      if (oy > maxY) maxY = oy;
    }
    this.minX = minX; this.minY = minY; this.maxX = maxX; this.maxY = maxY;

    const normals = computeTransformedMiterNormals(_UNIT_QUAD_EM, 4, m00, m01, m10, m11, _scratchNormals);
    const colBottom = gradient ? packVerticalGradientColor(color, gradient, emY0) : packColorU32(color);
    const colTop = gradient ? packVerticalGradientColor(color, gradient, emY1) : colBottom;

    this.ensureVertices(4);
    this.ensureIndices(6);
    const baseV = this.vCount;
    const f32 = this.f32;
    const u32 = this.u32;

    let w = baseV * SLUG_VERTEX_WORDS;
    for (let i = 0; i < 4; i++) {
      const i2 = i * 2;
      f32[w] = objPts[i2];
      f32[w + 1] = objPts[i2 + 1];
      f32[w + 2] = normals[i2];
      f32[w + 3] = normals[i2 + 1];

      f32[w + 4] = _UNIT_QUAD_EM[i2];
      f32[w + 5] = _UNIT_QUAD_EM[i2 + 1];
      u32[w + 6] = 0;
      u32[w + 7] = 0x0000ffff; // SOLID_QUAD_SENTINEL in glyph.z

      f32[w + 8] = j00;
      f32[w + 9] = j01;
      f32[w + 10] = j10;
      f32[w + 11] = j11;

      f32[w + 12] = 0;
      f32[w + 13] = 0;
      f32[w + 14] = 0;
      f32[w + 15] = 0;

      u32[w + 16] = i < 2 ? colBottom : colTop;
      w += SLUG_VERTEX_WORDS;
    }

    const idxDst = this.idxU16 ?? this.idxU32!;
    let ic = this.iCount;
    idxDst[ic++] = baseV;
    idxDst[ic++] = baseV + 1;
    idxDst[ic++] = baseV + 2;
    idxDst[ic++] = baseV;
    idxDst[ic++] = baseV + 2;
    idxDst[ic++] = baseV + 3;
    this.iCount = ic;
    this.vCount = baseV + 4;
  }

  /**
   * Append an axis-aligned solid or 1D-gradient quad `[x0, y0, x1, y1]` with packed RGBA8
   * corner colors (`c00` top-left, `c10` top-right, `c01` bottom-left, `c11` bottom-right)
   * using the `SOLID_QUAD_SENTINEL (0xFFFF)` fast path. Set `dilate = false` for exact
   * pixel-snapped UI rectangles (zero overdraw, zero clip bleed).
   */
  addSolidRectPacked(
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    c00: number,
    c10 = c00,
    c01 = c00,
    c11 = c10,
    dilate = false
  ): void {
    const width = x1 - x0;
    const height = y1 - y0;
    if (width <= 0 || height <= 0) return;

    if (x0 < this.minX) this.minX = x0;
    if (y0 < this.minY) this.minY = y0;
    if (x1 > this.maxX) this.maxX = x1;
    if (y1 > this.maxY) this.maxY = y1;

    const invW = 1 / width;
    const invH = 1 / height;
    const nx = dilate ? Math.SQRT2 : 0;

    this.ensureVertices(4);
    this.ensureIndices(6);
    const baseV = this.vCount;
    const f32 = this.f32;
    const u32 = this.u32;

    // Unrolled 4-vertex write (zero temporary array allocations)
    let w = baseV * SLUG_VERTEX_WORDS;
    // v0: (x0, y0)
    f32[w] = x0; f32[w + 1] = y0; f32[w + 2] = -nx; f32[w + 3] = -nx;
    f32[w + 4] = 0; f32[w + 5] = 0; u32[w + 6] = 0; u32[w + 7] = 0x0000ffff;
    f32[w + 8] = invW; f32[w + 9] = 0; f32[w + 10] = 0; f32[w + 11] = invH;
    f32[w + 12] = 0; f32[w + 13] = 0; f32[w + 14] = 0; f32[w + 15] = 0;
    u32[w + 16] = c00 >>> 0;
    w += SLUG_VERTEX_WORDS;

    // v1: (x1, y0)
    f32[w] = x1; f32[w + 1] = y0; f32[w + 2] = nx; f32[w + 3] = -nx;
    f32[w + 4] = 1; f32[w + 5] = 0; u32[w + 6] = 0; u32[w + 7] = 0x0000ffff;
    f32[w + 8] = invW; f32[w + 9] = 0; f32[w + 10] = 0; f32[w + 11] = invH;
    f32[w + 12] = 0; f32[w + 13] = 0; f32[w + 14] = 0; f32[w + 15] = 0;
    u32[w + 16] = c10 >>> 0;
    w += SLUG_VERTEX_WORDS;

    // v2: (x1, y1)
    f32[w] = x1; f32[w + 1] = y1; f32[w + 2] = nx; f32[w + 3] = nx;
    f32[w + 4] = 1; f32[w + 5] = 1; u32[w + 6] = 0; u32[w + 7] = 0x0000ffff;
    f32[w + 8] = invW; f32[w + 9] = 0; f32[w + 10] = 0; f32[w + 11] = invH;
    f32[w + 12] = 0; f32[w + 13] = 0; f32[w + 14] = 0; f32[w + 15] = 0;
    u32[w + 16] = c11 >>> 0;
    w += SLUG_VERTEX_WORDS;

    // v3: (x0, y1)
    f32[w] = x0; f32[w + 1] = y1; f32[w + 2] = -nx; f32[w + 3] = nx;
    f32[w + 4] = 0; f32[w + 5] = 1; u32[w + 6] = 0; u32[w + 7] = 0x0000ffff;
    f32[w + 8] = invW; f32[w + 9] = 0; f32[w + 10] = 0; f32[w + 11] = invH;
    f32[w + 12] = 0; f32[w + 13] = 0; f32[w + 14] = 0; f32[w + 15] = 0;
    u32[w + 16] = c01 >>> 0;

    const idxDst = this.idxU16 ?? this.idxU32!;
    let ic = this.iCount;
    idxDst[ic++] = baseV;
    idxDst[ic++] = baseV + 1;
    idxDst[ic++] = baseV + 2;
    idxDst[ic++] = baseV;
    idxDst[ic++] = baseV + 2;
    idxDst[ic++] = baseV + 3;
    this.iCount = ic;
    this.vCount = baseV + 4;
  }

  /**
   * Append a pre-baked `.slug` Album mesh record (used for direct `SLUG_STROKE` elements like `logo.slug`).
   */
  addAlbumMeshRecord(
    album: SlugAlbumData,
    meshIndex: number,
    pictureIndex: number,
    transform: Affine2D,
    tintColor: ColorRGBA
  ): void {
    const pic = album.pictures[pictureIndex];
    const rec = pic?.meshes[meshIndex];
    if (!rec || rec.vertexCount === 0 || rec.triangleCount === 0) return;

    this.shaderFlags |= ShaderFlags.Stroke;
    const { m00, m01, m10, m11, tx, ty } = transform;
    this.updateInvJacobian(m00, m01, m10, m11);
    const j00 = this.lastJ00, j01 = this.lastJ01, j10 = this.lastJ10, j11 = this.lastJ11;

    const vCnt = rec.vertexCount;
    const tCnt = rec.triangleCount;
    const firstVert = rec.firstVertex;
    const meshVerts = album.meshVertices;

    if (vCnt > _scratchValidCap) ensureScratchValid(vCnt);
    const validVert = _scratchValidVert;

    this.ensureVertices(vCnt);
    this.ensureIndices(tCnt * 3);

    const baseV = this.vCount;
    const f32 = this.f32;
    const u32 = this.u32;
    const tintA = tintColor.a;

    // Fast path for uniform axis-aligned scale (`m01===0 && m10===0 && |m00|===|m11|`):
    // skips 2× Math.sqrt per vertex while preserving exact normal direction and miter length!
    const uniformAxis = m01 === 0 && m10 === 0 && Math.abs(m00) === Math.abs(m11) && Math.abs(m00) > 1e-12;
    const signX = m00 < 0 ? -1 : 1;
    const signY = m11 < 0 ? -1 : 1;

    let anyValid = false;
    let minX = this.minX, minY = this.minY, maxX = this.maxX, maxY = this.maxY;
    let w = baseV * SLUG_VERTEX_WORDS;

    for (let i = 0; i < vCnt; i++) {
      const mv = meshVerts[firstVert + i];
      if (
        !mv ||
        !Number.isFinite(mv.x) ||
        !Number.isFinite(mv.y) ||
        !Number.isFinite(mv.nx) ||
        !Number.isFinite(mv.ny) ||
        !Number.isFinite(mv.u) ||
        !Number.isFinite(mv.v) ||
        !Number.isFinite(mv.invScale)
      ) {
        validVert[i] = 0;
        for (let k = 0; k < SLUG_VERTEX_WORDS; k++) u32[w + k] = 0;
        w += SLUG_VERTEX_WORDS;
        continue;
      }

      const ox = m00 * mv.x + m01 * mv.y + tx;
      const oy = m10 * mv.x + m11 * mv.y + ty;
      if (!Number.isFinite(ox) || !Number.isFinite(oy)) {
        validVert[i] = 0;
        for (let k = 0; k < SLUG_VERTEX_WORDS; k++) u32[w + k] = 0;
        w += SLUG_VERTEX_WORDS;
        continue;
      }

      validVert[i] = 1;
      anyValid = true;
      if (ox < minX) minX = ox;
      if (oy < minY) minY = oy;
      if (ox > maxX) maxX = ox;
      if (oy > maxY) maxY = oy;

      // Transform normal vector preserving original miter length (matches SlugVulkan.exe sub_140015640)
      let nx: number;
      let ny: number;
      if (uniformAxis) {
        const lenSq = mv.nx * mv.nx + mv.ny * mv.ny;
        if (lenSq * m00 * m00 > 1e-24) {
          nx = mv.nx === 0 ? 0 : mv.nx * signX;
          ny = mv.ny === 0 ? 0 : mv.ny * signY;
        } else {
          nx = 0;
          ny = 0;
        }
      } else {
        const origLen = Math.sqrt(mv.nx * mv.nx + mv.ny * mv.ny);
        const tnx = m00 * mv.nx + m01 * mv.ny;
        const tny = m10 * mv.nx + m11 * mv.ny;
        const tLen = Math.sqrt(tnx * tnx + tny * tny);
        if (tLen > 1e-12) {
          const s = origLen / tLen;
          nx = tnx * s;
          ny = tny * s;
        } else {
          nx = 0;
          ny = 0;
        }
      }

      const invS = mv.invScale;
      f32[w] = ox;
      f32[w + 1] = oy;
      f32[w + 2] = nx;
      f32[w + 3] = ny;

      f32[w + 4] = mv.u;
      f32[w + 5] = mv.v;
      u32[w + 6] = mv.glyphLoc >>> 0;
      u32[w + 7] = mv.bandMaxFlags >>> 0;

      f32[w + 8] = j00 * invS;
      f32[w + 9] = j01 * invS;
      f32[w + 10] = j10 * invS;
      f32[w + 11] = j11 * invS;

      f32[w + 12] = 0;
      f32[w + 13] = 0;
      f32[w + 14] = 0;
      f32[w + 15] = 0;

      u32[w + 16] = packRgbaScalars(mv.r, mv.g, mv.b, mv.a * tintA);
      w += SLUG_VERTEX_WORDS;
    }

    if (!anyValid) return;
    this.minX = minX; this.minY = minY; this.maxX = maxX; this.maxY = maxY;

    const meshIdx = album.meshIndices;
    const idxDst = this.idxU16 ?? this.idxU32!;
    let ic = this.iCount;
    let triOff = rec.firstTriangle * 3;
    for (let t = 0; t < tCnt; t++) {
      const i0 = meshIdx[triOff] - firstVert;
      const i1 = meshIdx[triOff + 1] - firstVert;
      const i2 = meshIdx[triOff + 2] - firstVert;
      triOff += 3;
      if (
        i0 >= 0 && i0 < vCnt && validVert[i0] &&
        i1 >= 0 && i1 < vCnt && validVert[i1] &&
        i2 >= 0 && i2 < vCnt && validVert[i2]
      ) {
        idxDst[ic++] = baseV + i0;
        idxDst[ic++] = baseV + i1;
        idxDst[ic++] = baseV + i2;
      }
    }
    this.iCount = ic;
    this.vCount = baseV + vCnt;
  }

  /**
   * Finalize and trim buffers into an `OpenSlugMeshData` ready for WebGPU upload.
   * When `consume` is true, transfers ownership of exact-sized backing buffers with zero copy
   * (caller must not use this builder instance again after `build(true)`).
   */
  build(consume = false): OpenSlugMeshData {
    const vertices =
      consume && this.vCount === this.vCap
        ? this.buf
        : this.buf.slice(0, this.vCount * SLUG_VERTEX_STRIDE);
    let indices: Uint16Array | Uint32Array;
    let indexFormat: GPUIndexFormat;

    if (this.vCount <= 0xffff) {
      if (this.idxU16) {
        indices = consume && this.iCount === this.iCap
          ? this.idxU16
          : this.idxU16.slice(0, this.iCount);
      } else {
        const u32 = this.idxU32!;
        const u16 = new Uint16Array(this.iCount);
        for (let i = 0; i < this.iCount; i++) u16[i] = u32[i];
        indices = u16;
      }
      indexFormat = 'uint16';
    } else {
      indices = consume && this.iCount === this.iCap
        ? this.idxU32!
        : this.idxU32!.slice(0, this.iCount);
      indexFormat = 'uint32';
    }

    const bounds: BoundingBox = Number.isFinite(this.minX)
      ? { minX: this.minX, minY: this.minY, maxX: this.maxX, maxY: this.maxY }
      : { minX: 0, minY: 0, maxX: 0, maxY: 0 };

    return {
      vertices,
      vertexCount: this.vCount,
      indices,
      indexCount: this.iCount,
      indexFormat,
      bounds,
      shaderFlags: this.shaderFlags,
    };
  }
}

export interface BuildAlbumMeshOptions {
  /** Which picture index in the album to build (default: 0). */
  pictureIndex?: number;
  /** Optional shape index for icon-mode `.slug` files (`pictures.length === 0`, e.g. `slugicon.exe` without `-pict`). */
  shapeIndex?: number;
  /** Optional tint color for icon-mode `.slug` shapes (default white). */
  color?: ColorRGBA;
  /** Optional world-space offset X/Y (default: 0, 0). */
  x?: number;
  y?: number;
  /** Uniform or non-uniform scale (default: 1, 1). */
  scaleX?: number;
  scaleY?: number;
  /** Optional full 2D affine transform applied on top of every element. */
  transform?: Affine2D;
  /** Optional global alpha multiplier (default: 1). */
  opacity?: number;
}

/**
 * Build a GPU-ready `OpenSlugMeshData` from any picture (or icon-mode shape) in a `SlugAlbumData`.
 */
export function buildAlbumMesh(
  album: SlugAlbumData,
  options: BuildAlbumMeshOptions = {}
): OpenSlugMeshData {
  const rootXform: Affine2D = options.transform ?? {
    m00: options.scaleX ?? 1,
    m01: 0,
    m10: 0,
    m11: options.scaleY ?? options.scaleX ?? 1,
    tx: options.x ?? 0,
    ty: options.y ?? 0,
  };
  const opacity = options.opacity ?? 1;

  // Support icon-only `.slug` files (`slugicon.exe` without `-pict`, `pictures.length === 0`)!
  if (album.pictures.length === 0 && album.shapes.length > 0) {
    const baseCol = options.color ?? { r: 1, g: 1, b: 1, a: 1 };
    const col: ColorRGBA = opacity === 1 ? baseCol : { r: baseCol.r, g: baseCol.g, b: baseCol.b, a: baseCol.a * opacity };
    const builder = new SlugMeshBuilder(16, 24);
    if (options.shapeIndex !== undefined) {
      const shape = album.shapes[options.shapeIndex];
      if (!shape) {
        throw new Error(`Album shape index ${options.shapeIndex} out of range (count=${album.shapes.length})`);
      }
      builder.addShape(shape, rootXform, col);
    } else {
      for (const shape of album.shapes) {
        builder.addShape(shape, rootXform, col);
      }
    }
    return builder.build();
  }

  const picIdx = options.pictureIndex ?? 0;
  const pic = album.pictures[picIdx];
  if (!pic) {
    throw new Error(`Album picture index ${picIdx} out of range (count=${album.pictures.length})`);
  }

  // Exact upfront vertex/index count avoids all `ensureVertices` / `ensureIndices` growth copies!
  const elems = pic.elements;
  const meshes = pic.meshes;
  const shapes = album.shapes;
  let estVerts = 0;
  let estIndices = 0;
  for (let i = 0; i < elems.length; i++) {
    const sIdx = elems[i].shapeIndex;
    if (sIdx < 0) {
      const rec = meshes[~sIdx];
      if (rec) {
        estVerts += rec.vertexCount;
        estIndices += rec.triangleCount * 3;
      }
    } else {
      const shape = shapes[sIdx];
      if (shape && shape.bandCountX > 0 && shape.bandCountY > 0) {
        const nv = shape.polygon.length >= 6 ? shape.polygon.length >>> 1 : 4;
        estVerts += nv;
        estIndices += (nv - 2) * 3;
      }
    }
  }

  const isIdentityRoot =
    rootXform.m00 === 1 && rootXform.m01 === 0 &&
    rootXform.m10 === 0 && rootXform.m11 === 1 &&
    rootXform.tx === 0 && rootXform.ty === 0;

  const builder = new SlugMeshBuilder(estVerts, estIndices);
  for (let i = 0; i < elems.length; i++) {
    const elem = elems[i];
    const xform = isIdentityRoot ? elem.transform : multiplyAffine2D(rootXform, elem.transform);
    const col = opacity === 1
      ? elem.color
      : { r: elem.color.r, g: elem.color.g, b: elem.color.b, a: elem.color.a * opacity };

    if (elem.shapeIndex < 0) {
      builder.addAlbumMeshRecord(album, ~elem.shapeIndex, picIdx, xform, col);
    } else {
      const shape = shapes[elem.shapeIndex];
      if (shape) {
        builder.addShape(shape, xform, col);
      }
    }
  }

  return builder.build(true);
}
