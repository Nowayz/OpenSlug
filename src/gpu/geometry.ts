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
  invert2x2,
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

function packVerticalGradientColor(
  c1: ColorRGBA,
  grad: VerticalTextGradient,
  emY: number
): number {
  const denom = grad.y1 - grad.y0;
  const rawT = Math.abs(denom) > 1e-6 ? (emY - grad.y0) / denom : 0;
  const t = Math.max(0, Math.min(1, rawT));
  if (t <= 0) return packColorU32(c1);
  if (t >= 1) return packColorU32(grad.color2);
  const inv = 1 - t;
  const r = linearToSrgb(srgbToLinear(c1.r) * inv + srgbToLinear(grad.color2.r) * t);
  const g = linearToSrgb(srgbToLinear(c1.g) * inv + srgbToLinear(grad.color2.g) * t);
  const b = linearToSrgb(srgbToLinear(c1.b) * inv + srgbToLinear(grad.color2.b) * t);
  const a = c1.a * inv + grad.color2.a * t;
  return packColorU32({ r, g, b, a });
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

/**
 * Dynamic, growable 68-byte Slug vertex & index buffer builder.
 * Supports tight convex polygons (3..6 verts), axis-aligned quads, pre-baked Album stroke meshes,
 * and analytic anti-aliased solid quads (for underlines/strikethroughs).
 */
export class SlugMeshBuilder {
  private buf: ArrayBuffer;
  private f32: Float32Array;
  private u32: Uint32Array;
  private idxBuf: Uint32Array;
  private vCount = 0;
  private iCount = 0;
  private vCap: number;
  private iCap: number;

  private shaderFlags = 0;
  private minX = Infinity;
  private minY = Infinity;
  private maxX = -Infinity;
  private maxY = -Infinity;

  constructor(initialVertices = 256, initialIndices = 384) {
    this.vCap = Math.max(16, initialVertices);
    this.iCap = Math.max(24, initialIndices);
    this.buf = new ArrayBuffer(this.vCap * SLUG_VERTEX_STRIDE);
    this.f32 = new Float32Array(this.buf);
    this.u32 = new Uint32Array(this.buf);
    this.idxBuf = new Uint32Array(this.iCap);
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

  private ensureVertices(extra: number): void {
    const needed = this.vCount + extra;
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
    const nextIdx = new Uint32Array(nextCap);
    nextIdx.set(this.idxBuf.subarray(0, this.iCount));
    this.idxBuf = nextIdx;
    this.iCap = nextCap;
  }

  private trackBounds(x: number, y: number): void {
    if (x < this.minX) this.minX = x;
    if (y < this.minY) this.minY = y;
    if (x > this.maxX) this.maxX = x;
    if (y > this.maxY) this.maxY = y;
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
    if (shape.bandCountX === 0 || shape.bandCountY === 0) return;

    const isMulticolor = shape.isMulticolor === true;
    if (shape.shaderFlags & GlyphShaderFlags.Linear) this.shaderFlags |= ShaderFlags.Linear;
    if (isMulticolor) this.shaderFlags |= ShaderFlags.Multicolor;
    if (shape.shaderFlags & GlyphShaderFlags.EvenOdd) this.shaderFlags |= ShaderFlags.EvenOdd;
    if (shape.shaderFlags >>> GlyphShaderFlags.GradientShift) this.shaderFlags |= ShaderFlags.Gradient;

    const { m00, m01, m10, m11, tx, ty } = transform;
    const polyLen = shape.polygon.length >>> 1;
    let emPts: Float32Array;
    let nVerts: number;
    let useCustomTri = false;
    let clipMaskX: Float32Array | null = null;
    let clipMaskY: Float32Array | null = null;

    // Exact SlugVulkan.exe 0x140056770 clip-box handling:
    // For axis-aligned clips (`m01 == 0 && m10 == 0`), clip bbox quad in em space and mask dilation on clipped edges!
    if (clipBox && Math.abs(m01) < 1e-7 && Math.abs(m10) < 1e-7 && Math.abs(m00) > 1e-9 && Math.abs(m11) > 1e-9) {
      let x0 = shape.bounds.minX;
      let y0 = shape.bounds.minY;
      let x1 = shape.bounds.maxX;
      let y1 = shape.bounds.maxY;
      let ox0 = m00 * x0 + tx;
      let ox1 = m00 * x1 + tx;
      let oy0 = m11 * y0 + ty;
      let oy1 = m11 * y1 + ty;
      const minOX = Math.min(ox0, ox1), maxOX = Math.max(ox0, ox1);
      const minOY = Math.min(oy0, oy1), maxOY = Math.max(oy0, oy1);
      if (maxOX <= clipBox.minX || minOX >= clipBox.maxX || maxOY <= clipBox.minY || minOY >= clipBox.maxY) {
        return; // Completely clipped
      }
      const needsClip =
        minOX < clipBox.minX || maxOX > clipBox.maxX || minOY < clipBox.minY || maxOY > clipBox.maxY;
      if (needsClip) {
        const mx = new Float32Array([1, 1, 1, 1]);
        const my = new Float32Array([1, 1, 1, 1]);
        const clampX = (ox: number, vIdxA: number, vIdxB: number): number => {
          if (ox < clipBox.minX) { mx[vIdxA] = 0; mx[vIdxB] = 0; return (clipBox.minX - tx) / m00; }
          if (ox > clipBox.maxX) { mx[vIdxA] = 0; mx[vIdxB] = 0; return (clipBox.maxX - tx) / m00; }
          return (ox - tx) / m00;
        };
        const clampY = (oy: number, vIdxA: number, vIdxB: number): number => {
          if (oy < clipBox.minY) { my[vIdxA] = 0; my[vIdxB] = 0; return (clipBox.minY - ty) / m11; }
          if (oy > clipBox.maxY) { my[vIdxA] = 0; my[vIdxB] = 0; return (clipBox.maxY - ty) / m11; }
          return (oy - ty) / m11;
        };
        // Quad vertices: 0=(x0,y0), 1=(x1,y0), 2=(x1,y1), 3=(x0,y1)
        x0 = clampX(ox0, 0, 3);
        x1 = clampX(ox1, 1, 2);
        y0 = clampY(oy0, 0, 1);
        y1 = clampY(oy1, 2, 3);
        emPts = new Float32Array([x0, y0, x1, y0, x1, y1, x0, y1]);
        nVerts = 4;
        clipMaskX = mx;
        clipMaskY = my;
      } else if (polyLen >= 3) {
        emPts = shape.polygon;
        nVerts = polyLen;
        useCustomTri = true;
      } else {
        if (x1 <= x0 || y1 <= y0) return;
        emPts = new Float32Array([x0, y0, x1, y0, x1, y1, x0, y1]);
        nVerts = 4;
      }
    } else if (polyLen >= 3) {
      emPts = shape.polygon;
      nVerts = polyLen;
      useCustomTri = true;
    } else {
      const { minX, minY, maxX, maxY } = shape.bounds;
      if (maxX <= minX || maxY <= minY) return;
      emPts = new Float32Array([minX, minY, maxX, minY, maxX, maxY, minX, maxY]);
      nVerts = 4;
    }

    // Transform polygon vertices to object space (skip degenerate non-finite shapes)
    const objPts = new Float32Array(nVerts * 2);
    for (let i = 0; i < nVerts; i++) {
      const ex = emPts[i * 2];
      const ey = emPts[i * 2 + 1];
      const ox = m00 * ex + m01 * ey + tx;
      const oy = m10 * ex + m11 * ey + ty;
      if (!Number.isFinite(ex) || !Number.isFinite(ey) || !Number.isFinite(ox) || !Number.isFinite(oy)) {
        return;
      }
      objPts[i * 2] = ox;
      objPts[i * 2 + 1] = oy;
    }

    // Exact SlugVulkan.exe 0x14000F001..0x14000F2D5 `emOrigin` precision offset:
    // Curves in `.slug` fonts with non-zero `(emOriginX, emOriginY)` are stored shifted by `-emOrigin`,
    // so `tex.xy = emPos - emOrigin` and `bnd.zw = (emOrigin - bboxMin) * bandScale`!
    const emOrigX = shape.emOriginX ?? 0;
    const emOrigY = shape.emOriginY ?? 0;
    const bScaleX = Number.isFinite(shape.bandScaleX) ? shape.bandScaleX : 0;
    const bScaleY = Number.isFinite(shape.bandScaleY) ? shape.bandScaleY : 0;
    const bOffX = Number.isFinite(shape.bounds.minX) ? (emOrigX - shape.bounds.minX) * bScaleX : 0;
    const bOffY = Number.isFinite(shape.bounds.minY) ? (emOrigY - shape.bounds.minY) * bScaleY : 0;
    if (!Number.isFinite(bOffX) || !Number.isFinite(bOffY)) return;

    for (let i = 0; i < nVerts; i++) {
      this.trackBounds(objPts[i * 2], objPts[i * 2 + 1]);
    }

    // Exact SlugVulkan.exe CPU outward miter dilation normals (`0x14000F060`):
    // transforms em edges through M before normalizing & scales by sqrt(2 / max((dot+1)|b|^2, 1/1024)) * sgn(det(M))
    const normals = computeTransformedMiterNormals(emPts, nVerts, m00, m01, m10, m11);
    if (clipMaskX && clipMaskY) {
      for (let i = 0; i < nVerts; i++) {
        normals[i * 2] *= clipMaskX[i];
        normals[i * 2 + 1] *= clipMaskY[i];
      }
    }
    const [j00, j01, j10, j11] = invert2x2(m00, m01, m10, m11);

    const bandMaxX = Math.max(0, shape.bandCountX - 1);
    const bandMaxY = Math.max(0, shape.bandCountY - 1);
    const locX = isMulticolor && shape.colorBandLocX !== undefined ? shape.colorBandLocX : shape.bandLocX;
    const locY = isMulticolor && shape.colorBandLocY !== undefined ? shape.colorBandLocY : shape.bandLocY;
    const glyphLoc = ((locY & 0xffff) << 16) | (locX & 0xffff);
    const bandMaxFlags = (((bandMaxY & 0xff) | shape.shaderFlags) << 16) | (bandMaxX & 0xffff);

    const flatPackedColor = gradient ? 0 : packColorU32(color);

    const expectedIndices = (nVerts - 2) * 3;
    this.ensureVertices(nVerts);
    this.ensureIndices(expectedIndices);

    const baseV = this.vCount;
    for (let i = 0; i < nVerts; i++) {
      const w = (baseV + i) * SLUG_VERTEX_WORDS;
      const ex = emPts[i * 2];
      const ey = emPts[i * 2 + 1];
      this.f32[w + 0] = objPts[i * 2];
      this.f32[w + 1] = objPts[i * 2 + 1];
      this.f32[w + 2] = normals[i * 2];
      this.f32[w + 3] = normals[i * 2 + 1];

      this.f32[w + 4] = ex - emOrigX;
      this.f32[w + 5] = ey - emOrigY;
      this.u32[w + 6] = glyphLoc >>> 0;
      this.u32[w + 7] = bandMaxFlags >>> 0;

      this.f32[w + 8] = j00;
      this.f32[w + 9] = j01;
      this.f32[w + 10] = j10;
      this.f32[w + 11] = j11;

      this.f32[w + 12] = bScaleX;
      this.f32[w + 13] = bScaleY;
      this.f32[w + 14] = bOffX;
      this.f32[w + 15] = bOffY;

      this.u32[w + 16] = gradient
        ? packVerticalGradientColor(color, gradient, ey)
        : flatPackedColor;
    }

    // Use Terathon's exact 16-entry optimal triangulation table (`0x140073500`) when available
    const triCode = useCustomTri ? shape.polygonTriangulation : undefined;
    const triPattern =
      triCode !== undefined && triCode >= 0 && triCode < SLUG_POLYGON_TRIANGULATIONS.length
        ? SLUG_POLYGON_TRIANGULATIONS[triCode]
        : undefined;

    if (triPattern && triPattern.length === expectedIndices) {
      let valid = true;
      for (let k = 0; k < expectedIndices; k++) {
        if (triPattern[k] >= nVerts) {
          valid = false;
          break;
        }
      }
      if (valid) {
        for (let k = 0; k < expectedIndices; k++) {
          this.idxBuf[this.iCount++] = baseV + triPattern[k];
        }
        this.vCount += nVerts;
        return;
      }
    }

    // Fallback triangle fan for convex polygons without a custom triangulation code
    for (let t = 1; t < nVerts - 1; t++) {
      this.idxBuf[this.iCount++] = baseV;
      this.idxBuf[this.iCount++] = baseV + t;
      this.idxBuf[this.iCount++] = baseV + t + 1;
    }
    this.vCount += nVerts;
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
    const [j00, j01, j10, j11] = invert2x2(m00, m01, m10, m11);

    const emPts = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]);
    const objPts = new Float32Array([
      x, y,
      x + width, y,
      x + width + skewX * height, y + height,
      x + skewX * height, y + height,
    ]);
    for (let i = 0; i < 4; i++) this.trackBounds(objPts[i * 2], objPts[i * 2 + 1]);
    const normals = computeTransformedMiterNormals(emPts, 4, m00, m01, m10, m11);
    const colBottom = gradient ? packVerticalGradientColor(color, gradient, emY0) : packColorU32(color);
    const colTop = gradient ? packVerticalGradientColor(color, gradient, emY1) : colBottom;

    this.ensureVertices(4);
    this.ensureIndices(6);
    const baseV = this.vCount;

    for (let i = 0; i < 4; i++) {
      const w = (baseV + i) * SLUG_VERTEX_WORDS;
      this.f32[w + 0] = objPts[i * 2];
      this.f32[w + 1] = objPts[i * 2 + 1];
      this.f32[w + 2] = normals[i * 2];
      this.f32[w + 3] = normals[i * 2 + 1];

      this.f32[w + 4] = emPts[i * 2];
      this.f32[w + 5] = emPts[i * 2 + 1];
      this.u32[w + 6] = 0;
      this.u32[w + 7] = 0x0000ffff; // SOLID_QUAD_SENTINEL in glyph.z

      this.f32[w + 8] = j00;
      this.f32[w + 9] = j01;
      this.f32[w + 10] = j10;
      this.f32[w + 11] = j11;

      this.f32[w + 12] = 0;
      this.f32[w + 13] = 0;
      this.f32[w + 14] = 0;
      this.f32[w + 15] = 0;

      this.u32[w + 16] = i < 2 ? colBottom : colTop;
    }

    this.idxBuf[this.iCount++] = baseV;
    this.idxBuf[this.iCount++] = baseV + 1;
    this.idxBuf[this.iCount++] = baseV + 2;
    this.idxBuf[this.iCount++] = baseV;
    this.idxBuf[this.iCount++] = baseV + 2;
    this.idxBuf[this.iCount++] = baseV + 3;
    this.vCount += 4;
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

    this.trackBounds(x0, y0);
    this.trackBounds(x1, y1);

    const invW = 1 / width;
    const invH = 1 / height;
    const nx = dilate ? Math.SQRT2 : 0;

    this.ensureVertices(4);
    this.ensureIndices(6);
    const baseV = this.vCount;

    // 0: (x0, y0), 1: (x1, y0), 2: (x1, y1), 3: (x0, y1)
    const xs = [x0, x1, x1, x0];
    const ys = [y0, y0, y1, y1];
    const us = [0, 1, 1, 0];
    const vs = [0, 0, 1, 1];
    const nxs = [-nx, nx, nx, -nx];
    const nys = [-nx, -nx, nx, nx];
    const cols = [c00 >>> 0, c10 >>> 0, c11 >>> 0, c01 >>> 0];

    for (let i = 0; i < 4; i++) {
      const w = (baseV + i) * SLUG_VERTEX_WORDS;
      this.f32[w + 0] = xs[i];
      this.f32[w + 1] = ys[i];
      this.f32[w + 2] = nxs[i];
      this.f32[w + 3] = nys[i];

      this.f32[w + 4] = us[i];
      this.f32[w + 5] = vs[i];
      this.u32[w + 6] = 0;
      this.u32[w + 7] = 0x0000ffff; // SOLID_QUAD_SENTINEL in glyph.z

      this.f32[w + 8] = invW;
      this.f32[w + 9] = 0;
      this.f32[w + 10] = 0;
      this.f32[w + 11] = invH;

      this.f32[w + 12] = 0;
      this.f32[w + 13] = 0;
      this.f32[w + 14] = 0;
      this.f32[w + 15] = 0;

      this.u32[w + 16] = cols[i];
    }

    this.idxBuf[this.iCount++] = baseV;
    this.idxBuf[this.iCount++] = baseV + 1;
    this.idxBuf[this.iCount++] = baseV + 2;
    this.idxBuf[this.iCount++] = baseV;
    this.idxBuf[this.iCount++] = baseV + 2;
    this.idxBuf[this.iCount++] = baseV + 3;
    this.vCount += 4;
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
    const [j00, j01, j10, j11] = invert2x2(m00, m01, m10, m11);

    // Pre-validate vertices so degenerate NaN stroke miter vertices in `.slug` albums
    // (e.g. pga.slug mesh 335 / cga.slug mesh 247) never enter GPU buffers or triangles.
    const validVert = new Uint8Array(rec.vertexCount);
    let anyValid = false;
    for (let i = 0; i < rec.vertexCount; i++) {
      const mv = album.meshVertices[rec.firstVertex + i];
      if (
        mv &&
        Number.isFinite(mv.x) &&
        Number.isFinite(mv.y) &&
        Number.isFinite(mv.nx) &&
        Number.isFinite(mv.ny) &&
        Number.isFinite(mv.u) &&
        Number.isFinite(mv.v) &&
        Number.isFinite(mv.invScale)
      ) {
        validVert[i] = 1;
        anyValid = true;
      }
    }
    if (!anyValid) return;

    this.ensureVertices(rec.vertexCount);
    this.ensureIndices(rec.triangleCount * 3);

    const baseV = this.vCount;
    for (let i = 0; i < rec.vertexCount; i++) {
      const w = (baseV + i) * SLUG_VERTEX_WORDS;
      if (!validVert[i]) {
        for (let k = 0; k < SLUG_VERTEX_WORDS; k++) this.u32[w + k] = 0;
        continue;
      }

      const mv = album.meshVertices[rec.firstVertex + i];
      const ox = m00 * mv.x + m01 * mv.y + tx;
      const oy = m10 * mv.x + m11 * mv.y + ty;
      if (!Number.isFinite(ox) || !Number.isFinite(oy)) {
        validVert[i] = 0;
        for (let k = 0; k < SLUG_VERTEX_WORDS; k++) this.u32[w + k] = 0;
        continue;
      }
      this.trackBounds(ox, oy);

      // Transform normal vector preserving original miter length (matches SlugVulkan.exe sub_140015640)
      const origLen = Math.hypot(mv.nx, mv.ny);
      const tnx = m00 * mv.nx + m01 * mv.ny;
      const tny = m10 * mv.nx + m11 * mv.ny;
      const tLen = Math.hypot(tnx, tny);
      const nx = tLen > 1e-12 ? (tnx / tLen) * origLen : 0;
      const ny = tLen > 1e-12 ? (tny / tLen) * origLen : 0;

      // Combine vertex color with tint alpha (or use vertex's baked color when element tint is opaque)
      const col: ColorRGBA = {
        r: mv.r,
        g: mv.g,
        b: mv.b,
        a: mv.a * tintColor.a,
      };

      this.f32[w + 0] = ox;
      this.f32[w + 1] = oy;
      this.f32[w + 2] = nx;
      this.f32[w + 3] = ny;

      this.f32[w + 4] = mv.u;
      this.f32[w + 5] = mv.v;
      this.u32[w + 6] = mv.glyphLoc >>> 0;
      this.u32[w + 7] = mv.bandMaxFlags >>> 0;

      this.f32[w + 8] = j00 * mv.invScale;
      this.f32[w + 9] = j01 * mv.invScale;
      this.f32[w + 10] = j10 * mv.invScale;
      this.f32[w + 11] = j11 * mv.invScale;

      this.f32[w + 12] = 0;
      this.f32[w + 13] = 0;
      this.f32[w + 14] = 0;
      this.f32[w + 15] = 0;

      this.u32[w + 16] = packColorU32(col);
    }

    const triStart = rec.firstTriangle * 3;
    for (let t = 0; t < rec.triangleCount; t++) {
      const i0 = album.meshIndices[triStart + t * 3 + 0] - rec.firstVertex;
      const i1 = album.meshIndices[triStart + t * 3 + 1] - rec.firstVertex;
      const i2 = album.meshIndices[triStart + t * 3 + 2] - rec.firstVertex;
      if (
        i0 >= 0 && i0 < rec.vertexCount && validVert[i0] &&
        i1 >= 0 && i1 < rec.vertexCount && validVert[i1] &&
        i2 >= 0 && i2 < rec.vertexCount && validVert[i2]
      ) {
        this.idxBuf[this.iCount++] = baseV + i0;
        this.idxBuf[this.iCount++] = baseV + i1;
        this.idxBuf[this.iCount++] = baseV + i2;
      }
    }
    this.vCount += rec.vertexCount;
  }

  /** Finalize and trim buffers into an `OpenSlugMeshData` ready for WebGPU upload. */
  build(): OpenSlugMeshData {
    const vertices = this.buf.slice(0, this.vCount * SLUG_VERTEX_STRIDE);
    let indices: Uint16Array | Uint32Array;
    let indexFormat: GPUIndexFormat;

    if (this.vCount <= 0xffff) {
      const u16 = new Uint16Array(this.iCount);
      for (let i = 0; i < this.iCount; i++) u16[i] = this.idxBuf[i];
      indices = u16;
      indexFormat = 'uint16';
    } else {
      indices = this.idxBuf.slice(0, this.iCount);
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
    const col: ColorRGBA = { r: baseCol.r, g: baseCol.g, b: baseCol.b, a: baseCol.a * opacity };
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

  const builder = new SlugMeshBuilder(pic.elements.length * 4, pic.elements.length * 6);
  for (const elem of pic.elements) {
    const xform = multiplyAffine2D(rootXform, elem.transform);
    const col: ColorRGBA = {
      r: elem.color.r,
      g: elem.color.g,
      b: elem.color.b,
      a: elem.color.a * opacity,
    };

    if (elem.shapeIndex < 0) {
      builder.addAlbumMeshRecord(album, ~elem.shapeIndex, picIdx, xform, col);
    } else {
      const shape = album.shapes[elem.shapeIndex];
      if (shape) {
        builder.addShape(shape, xform, col);
      }
    }
  }

  return builder.build();
}
