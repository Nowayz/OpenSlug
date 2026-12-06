/**
 * WebGPU Resource Wrappers for OpenSlug:
 * - `OpenSlugGPUTextures`: uploads `rgba16float`/`rgba32float` curve texture + `rg16uint` band texture
 *   with automatic WebGPU 256-byte row alignment padding.
 * - `OpenSlugGPUFont` / `OpenSlugGPUAlbum`: cached GPU textures + bind group paired with CPU metadata.
 * - `OpenSlugGPUMesh`: static GPU vertex + index buffer handle.
 * - `DynamicUniformPool`: 256-byte aligned dynamic-offset uniform ring buffer replacing Vulkan push constants.
 * - `TransientGeometryPool`: WebGPU-native per-frame dynamic geometry staging pool enabling
 *   zero-allocation dynamic HUD/UI text and cross-object draw-call coalescing.
 */

import type {
  BoundingBox,
  OpenSlugMeshData,
  SlugAlbumData,
  SlugFontData,
  SlugTextureData,
} from '../core/types';
import type { Mat4RowMajor } from '../core/math';
import { SLUG_VERTEX_STRIDE } from './geometry';

const UNIFORM_SLOT_ALIGNMENT = 256; // WebGPU spec guaranteed minUniformBufferOffsetAlignment <= 256
const UNIFORM_DATA_FLOATS = 20;     // 4x vec4 matrix + vec2 viewport + vec2 pad = 80 bytes

/**
 * Upload a 2D texture to WebGPU, automatically padding `bytesPerRow` to a multiple of 256
 * when `height > 1` (required by WebGPU `queue.writeTexture` for multi-row textures).
 */
function uploadAlignedTexture2D(
  device: GPUDevice,
  width: number,
  height: number,
  format: GPUTextureFormat,
  bytesPerTexel: number,
  srcData: ArrayBufferView,
  label: string
): GPUTexture {
  const texture = device.createTexture({
    label,
    size: { width, height, depthOrArrayLayers: 1 },
    format,
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });

  const rawRowBytes = width * bytesPerTexel;
  const alignedRowBytes = Math.ceil(rawRowBytes / 256) * 256;

  if (height === 1 || rawRowBytes === alignedRowBytes) {
    device.queue.writeTexture(
      { texture },
      srcData.buffer,
      {
        offset: srcData.byteOffset,
        bytesPerRow: rawRowBytes,
        rowsPerImage: height,
      },
      { width, height, depthOrArrayLayers: 1 }
    );
  } else {
    const padded = new Uint8Array(alignedRowBytes * height);
    const srcBytes = new Uint8Array(srcData.buffer, srcData.byteOffset, srcData.byteLength);
    for (let y = 0; y < height; y++) {
      padded.set(
        srcBytes.subarray(y * rawRowBytes, (y + 1) * rawRowBytes),
        y * alignedRowBytes
      );
    }
    device.queue.writeTexture(
      { texture },
      padded,
      {
        bytesPerRow: alignedRowBytes,
        rowsPerImage: height,
      },
      { width, height, depthOrArrayLayers: 1 }
    );
  }

  return texture;
}

export class OpenSlugGPUTextures {
  readonly curveTexture: GPUTexture;
  readonly bandTexture: GPUTexture;
  readonly bindGroup: GPUBindGroup;
  readonly gpuByteSize: number;

  constructor(
    device: GPUDevice,
    textureBindGroupLayout: GPUBindGroupLayout,
    data: SlugTextureData,
    label = 'OpenSlug'
  ) {
    const curveBpp = data.curveFormat === 'rgba32float' ? 16 : 8;
    this.curveTexture = uploadAlignedTexture2D(
      device,
      data.curveWidth,
      data.curveHeight,
      data.curveFormat,
      curveBpp,
      data.curveData,
      `${label}:curve(${data.curveFormat} ${data.curveWidth}x${data.curveHeight})`
    );
    this.bandTexture = uploadAlignedTexture2D(
      device,
      data.bandWidth,
      data.bandHeight,
      'rg16uint',
      4,
      data.bandData,
      `${label}:band(rg16uint ${data.bandWidth}x${data.bandHeight})`
    );
    this.bindGroup = device.createBindGroup({
      label: `${label}:texBindGroup`,
      layout: textureBindGroupLayout,
      entries: [
        { binding: 0, resource: this.curveTexture.createView() },
        { binding: 1, resource: this.bandTexture.createView() },
      ],
    });
    this.gpuByteSize =
      data.curveWidth * data.curveHeight * curveBpp +
      data.bandWidth * data.bandHeight * 4;
  }

  destroy(): void {
    this.curveTexture.destroy();
    this.bandTexture.destroy();
  }
}

export class OpenSlugGPUFont {
  readonly data: SlugFontData;
  readonly gpu: OpenSlugGPUTextures;

  constructor(
    device: GPUDevice,
    textureBindGroupLayout: GPUBindGroupLayout,
    data: SlugFontData
  ) {
    this.data = data;
    this.gpu = new OpenSlugGPUTextures(
      device,
      textureBindGroupLayout,
      data.textures,
      `Font:${data.metrics.familyName}`
    );
  }

  destroy(): void {
    this.gpu.destroy();
  }
}

export class OpenSlugGPUAlbum {
  readonly data: SlugAlbumData;
  readonly gpu: OpenSlugGPUTextures;

  constructor(
    device: GPUDevice,
    textureBindGroupLayout: GPUBindGroupLayout,
    data: SlugAlbumData,
    label = 'Album'
  ) {
    this.data = data;
    this.gpu = new OpenSlugGPUTextures(device, textureBindGroupLayout, data.textures, label);
  }

  destroy(): void {
    this.gpu.destroy();
  }
}

export class OpenSlugGPUMesh {
  readonly vertexBuffer: GPUBuffer;
  readonly indexBuffer: GPUBuffer;
  readonly vertexCount: number;
  readonly indexCount: number;
  readonly indexFormat: GPUIndexFormat;
  readonly bounds: BoundingBox;
  readonly shaderFlags: number;

  private readonly cpuIndices: Uint16Array | Uint32Array;
  private wireIndexBuffer: GPUBuffer | null = null;
  private wireIndexCount = 0;

  constructor(device: GPUDevice, data: OpenSlugMeshData, label = 'OpenSlugMesh') {
    this.vertexCount = data.vertexCount;
    this.indexCount = data.indexCount;
    this.indexFormat = data.indexFormat;
    this.bounds = data.bounds;
    this.shaderFlags = data.shaderFlags;
    this.cpuIndices = data.indices;

    // WebGPU requires buffer sizes to be multiples of 4 bytes
    const vSize = Math.max(4, Math.ceil(data.vertices.byteLength / 4) * 4);
    this.vertexBuffer = device.createBuffer({
      label: `${label}:vb`,
      size: vSize,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
    });
    new Uint8Array(this.vertexBuffer.getMappedRange()).set(new Uint8Array(data.vertices));
    this.vertexBuffer.unmap();

    const iByteLen = data.indices.byteLength;
    const iSize = Math.max(4, Math.ceil(iByteLen / 4) * 4);
    this.indexBuffer = device.createBuffer({
      label: `${label}:ib`,
      size: iSize,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
    });
    new Uint8Array(this.indexBuffer.getMappedRange()).set(
      new Uint8Array(data.indices.buffer, data.indices.byteOffset, iByteLen)
    );
    this.indexBuffer.unmap();
  }

  /**
   * Lazily build a `line-list` index buffer containing all 3 edges per triangle.
   * WebGPU does not expose `polygonMode = line`, so explicit edge indices provide
   * exact polygon wireframe visualization across every WebGPU backend.
   */
  getWireframeBuffer(device: GPUDevice): { buffer: GPUBuffer; count: number; format: GPUIndexFormat } {
    if (this.wireIndexBuffer) {
      return { buffer: this.wireIndexBuffer, count: this.wireIndexCount, format: this.indexFormat };
    }
    const triCount = Math.floor(this.indexCount / 3);
    this.wireIndexCount = triCount * 6;
    const edgeArr =
      this.indexFormat === 'uint16'
        ? new Uint16Array(this.wireIndexCount)
        : new Uint32Array(this.wireIndexCount);

    for (let t = 0; t < triCount; t++) {
      const a = this.cpuIndices[t * 3];
      const b = this.cpuIndices[t * 3 + 1];
      const c = this.cpuIndices[t * 3 + 2];
      const o = t * 6;
      edgeArr[o] = a;
      edgeArr[o + 1] = b;
      edgeArr[o + 2] = b;
      edgeArr[o + 3] = c;
      edgeArr[o + 4] = c;
      edgeArr[o + 5] = a;
    }

    const byteSize = Math.max(4, Math.ceil(edgeArr.byteLength / 4) * 4);
    this.wireIndexBuffer = device.createBuffer({
      label: 'OpenSlugMesh:wireIB',
      size: byteSize,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
    });
    new Uint8Array(this.wireIndexBuffer.getMappedRange()).set(
      new Uint8Array(edgeArr.buffer, edgeArr.byteOffset, edgeArr.byteLength)
    );
    this.wireIndexBuffer.unmap();
    return { buffer: this.wireIndexBuffer, count: this.wireIndexCount, format: this.indexFormat };
  }

  destroy(): void {
    this.vertexBuffer.destroy();
    this.indexBuffer.destroy();
    this.wireIndexBuffer?.destroy();
  }
}

/**
 * Dynamic-offset uniform buffer pool:
 * Lets a single frame submit hundreds of distinct MVP transforms & viewports
 * without recreating GPUBuffers or GPUBindGroups!
 */
export class DynamicUniformPool {
  private readonly device: GPUDevice;
  private readonly layout: GPUBindGroupLayout;
  private capacity: number;
  private count = 0;
  private cpuData: Float32Array;
  private gpuBuffer: GPUBuffer;
  private _bindGroup: GPUBindGroup;

  constructor(device: GPUDevice, layout: GPUBindGroupLayout, initialSlots = 256) {
    this.device = device;
    this.layout = layout;
    this.capacity = Math.max(16, initialSlots);
    this.cpuData = new Float32Array((this.capacity * UNIFORM_SLOT_ALIGNMENT) >>> 2);
    this.gpuBuffer = this.createBuffer(this.capacity);
    this._bindGroup = this.createBindGroup(this.gpuBuffer);
  }

  get bindGroup(): GPUBindGroup {
    return this._bindGroup;
  }

  private createBuffer(slots: number): GPUBuffer {
    return this.device.createBuffer({
      label: `OpenSlug:dynamicUniforms(${slots})`,
      size: slots * UNIFORM_SLOT_ALIGNMENT,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  private createBindGroup(buffer: GPUBuffer): GPUBindGroup {
    return this.device.createBindGroup({
      label: 'OpenSlug:uniformBindGroup',
      layout: this.layout,
      entries: [
        {
          binding: 0,
          resource: {
            buffer,
            offset: 0,
            size: UNIFORM_DATA_FLOATS * 4,
          },
        },
      ],
    });
  }

  reset(): void {
    this.count = 0;
  }

  /**
   * Reserve a 256-byte aligned uniform slot for `(mvpRowMajor, viewportW, viewportH)`
   * and return its dynamic byte offset.
   */
  allocate(mvpRowMajor: Mat4RowMajor, viewportWidth: number, viewportHeight: number): number {
    if (this.count >= this.capacity) {
      const nextCap = this.capacity * 2;
      const nextCpu = new Float32Array((nextCap * UNIFORM_SLOT_ALIGNMENT) >>> 2);
      nextCpu.set(this.cpuData);
      this.cpuData = nextCpu;
      this.gpuBuffer.destroy();
      this.gpuBuffer = this.createBuffer(nextCap);
      this._bindGroup = this.createBindGroup(this.gpuBuffer);
      this.capacity = nextCap;
    }

    const slot = this.count++;
    const fOff = (slot * UNIFORM_SLOT_ALIGNMENT) >>> 2;
    const dst = this.cpuData;
    // Direct unrolled 16-float copy avoids TypedArray.set call overhead on small 64-byte uniform slots
    dst[fOff] = mvpRowMajor[0];
    dst[fOff + 1] = mvpRowMajor[1];
    dst[fOff + 2] = mvpRowMajor[2];
    dst[fOff + 3] = mvpRowMajor[3];
    dst[fOff + 4] = mvpRowMajor[4];
    dst[fOff + 5] = mvpRowMajor[5];
    dst[fOff + 6] = mvpRowMajor[6];
    dst[fOff + 7] = mvpRowMajor[7];
    dst[fOff + 8] = mvpRowMajor[8];
    dst[fOff + 9] = mvpRowMajor[9];
    dst[fOff + 10] = mvpRowMajor[10];
    dst[fOff + 11] = mvpRowMajor[11];
    dst[fOff + 12] = mvpRowMajor[12];
    dst[fOff + 13] = mvpRowMajor[13];
    dst[fOff + 14] = mvpRowMajor[14];
    dst[fOff + 15] = mvpRowMajor[15];
    dst[fOff + 16] = viewportWidth;
    dst[fOff + 17] = viewportHeight;
    dst[fOff + 18] = 0;
    dst[fOff + 19] = 0;

    return slot * UNIFORM_SLOT_ALIGNMENT;
  }

  /** Upload all allocated uniform slots for this frame in ONE single `queue.writeBuffer` call! */
  flush(): void {
    if (this.count === 0) return;
    const byteLength = this.count * UNIFORM_SLOT_ALIGNMENT;
    this.device.queue.writeBuffer(this.gpuBuffer, 0, this.cpuData.buffer, 0, byteLength);
  }

  destroy(): void {
    this.gpuBuffer.destroy();
  }
}

export interface TransientMeshSpan {
  firstIndex: number;
  indexCount: number;
  firstWireIndex: number;
  wireIndexCount: number;
  vertexCount: number;
}

/**
 * Per-frame transient vertex + index buffer pool (WebGPU-native equivalent of
 * `SlugVulkan.exe`'s unified dynamic buffer suballocator).
 *
 * Allows dynamic text/HUD/vector geometry to be appended across an entire frame with
 * ZERO per-frame `GPUBuffer` creation/destruction, automatic draw-call coalescing across
 * consecutive draws sharing `(textures, shaderFlags, mvp)`, and at most 2–3 `queue.writeBuffer`
 * uploads per frame!
 */
export class TransientGeometryPool {
  private readonly device: GPUDevice;
  private vCap: number;
  private iCap: number;
  private wCap: number;

  private vCount = 0;
  private iCount = 0;
  private wCount = 0;

  private cpuVerts: Uint8Array;
  private cpuIndices: Uint32Array;
  private cpuWireIndices: Uint32Array;

  private gpuVerts: GPUBuffer;
  private gpuIndices: GPUBuffer;
  private gpuWireIndices: GPUBuffer | null = null;

  constructor(device: GPUDevice, initialVertices = 4096, initialIndices = 8192) {
    this.device = device;
    this.vCap = Math.max(64, initialVertices);
    this.iCap = Math.max(128, initialIndices);
    this.wCap = Math.max(256, initialIndices * 2);

    this.cpuVerts = new Uint8Array(this.vCap * SLUG_VERTEX_STRIDE);
    this.cpuIndices = new Uint32Array(this.iCap);
    this.cpuWireIndices = new Uint32Array(this.wCap);

    this.gpuVerts = this.createGpuBuffer(
      this.vCap * SLUG_VERTEX_STRIDE,
      GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      'OpenSlug:transientVB'
    );
    this.gpuIndices = this.createGpuBuffer(
      this.iCap * 4,
      GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      'OpenSlug:transientIB'
    );
  }

  get vertexBuffer(): GPUBuffer {
    return this.gpuVerts;
  }

  get indexBuffer(): GPUBuffer {
    return this.gpuIndices;
  }

  get wireIndexBuffer(): GPUBuffer | null {
    return this.gpuWireIndices;
  }

  private createGpuBuffer(size: number, usage: GPUBufferUsageFlags, label: string): GPUBuffer {
    return this.device.createBuffer({
      label: `${label}(${size}B)`,
      size: Math.max(4, Math.ceil(size / 4) * 4),
      usage,
    });
  }

  private ensureVerts(extra: number): void {
    const needed = this.vCount + extra;
    if (needed <= this.vCap) return;
    let nextCap = this.vCap * 2;
    while (nextCap < needed) nextCap *= 2;
    const nextCpu = new Uint8Array(nextCap * SLUG_VERTEX_STRIDE);
    nextCpu.set(this.cpuVerts.subarray(0, this.vCount * SLUG_VERTEX_STRIDE));
    this.cpuVerts = nextCpu;
    this.gpuVerts.destroy();
    this.gpuVerts = this.createGpuBuffer(
      nextCap * SLUG_VERTEX_STRIDE,
      GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      'OpenSlug:transientVB'
    );
    this.vCap = nextCap;
  }

  private ensureIndices(extra: number): void {
    const needed = this.iCount + extra;
    if (needed <= this.iCap) return;
    let nextCap = this.iCap * 2;
    while (nextCap < needed) nextCap *= 2;
    const nextCpu = new Uint32Array(nextCap);
    nextCpu.set(this.cpuIndices.subarray(0, this.iCount));
    this.cpuIndices = nextCpu;
    this.gpuIndices.destroy();
    this.gpuIndices = this.createGpuBuffer(
      nextCap * 4,
      GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      'OpenSlug:transientIB'
    );
    this.iCap = nextCap;
  }

  private ensureWireIndices(extra: number): void {
    const needed = this.wCount + extra;
    if (needed <= this.wCap && this.gpuWireIndices) return;
    let nextCap = this.wCap;
    while (nextCap < needed) nextCap *= 2;
    if (nextCap !== this.wCap) {
      const nextCpu = new Uint32Array(nextCap);
      nextCpu.set(this.cpuWireIndices.subarray(0, this.wCount));
      this.cpuWireIndices = nextCpu;
      this.wCap = nextCap;
    }
    this.gpuWireIndices?.destroy();
    this.gpuWireIndices = this.createGpuBuffer(
      this.wCap * 4,
      GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      'OpenSlug:transientWireIB'
    );
  }

  reset(): void {
    this.vCount = 0;
    this.iCount = 0;
    this.wCount = 0;
  }

  /** Append CPU mesh data into the per-frame pool with rebased `uint32` indices. */
  appendMesh(data: OpenSlugMeshData, includeWireframe: boolean): TransientMeshSpan {
    const out: TransientMeshSpan = {
      firstIndex: this.iCount,
      indexCount: 0,
      firstWireIndex: this.wCount,
      wireIndexCount: 0,
      vertexCount: 0,
    };
    this.appendMeshInto(data, includeWireframe, out);
    return out;
  }

  /** Zero-allocation internal variant of `appendMesh` writing directly into `outSpan`. */
  appendMeshInto(data: OpenSlugMeshData, includeWireframe: boolean, outSpan: TransientMeshSpan): void {
    const vCnt = data.vertexCount;
    const iCnt = data.indexCount;
    if (vCnt === 0 || iCnt === 0) {
      outSpan.firstIndex = this.iCount;
      outSpan.indexCount = 0;
      outSpan.firstWireIndex = this.wCount;
      outSpan.wireIndexCount = 0;
      outSpan.vertexCount = 0;
      return;
    }

    const srcVertBytes = new Uint8Array(data.vertices, 0, vCnt * SLUG_VERTEX_STRIDE);
    this.appendSubMeshInto(srcVertBytes, 0, vCnt, data.indices, 0, iCnt, 0, includeWireframe, outSpan);
  }

  /**
   * Append a slice of vertices and indices from a caller-owned buffer with zero intermediate
   * allocation, rebasing indices by `baseV - indexBase`.
   */
  appendSubMesh(
    srcVerts: Uint8Array,
    firstVertex: number,
    vertexCount: number,
    srcIndices: Uint16Array | Uint32Array,
    firstSrcIndex: number,
    indexCount: number,
    indexBase = firstVertex,
    includeWireframe = false
  ): TransientMeshSpan {
    const out: TransientMeshSpan = {
      firstIndex: this.iCount,
      indexCount: 0,
      firstWireIndex: this.wCount,
      wireIndexCount: 0,
      vertexCount: 0,
    };
    this.appendSubMeshInto(
      srcVerts,
      firstVertex,
      vertexCount,
      srcIndices,
      firstSrcIndex,
      indexCount,
      indexBase,
      includeWireframe,
      out
    );
    return out;
  }

  /** Zero-allocation internal variant of `appendSubMesh` writing directly into `outSpan`. */
  appendSubMeshInto(
    srcVerts: Uint8Array,
    firstVertex: number,
    vertexCount: number,
    srcIndices: Uint16Array | Uint32Array,
    firstSrcIndex: number,
    indexCount: number,
    indexBase: number,
    includeWireframe: boolean,
    outSpan: TransientMeshSpan
  ): void {
    if (vertexCount === 0 || indexCount === 0) {
      outSpan.firstIndex = this.iCount;
      outSpan.indexCount = 0;
      outSpan.firstWireIndex = this.wCount;
      outSpan.wireIndexCount = 0;
      outSpan.vertexCount = 0;
      return;
    }

    this.ensureVerts(vertexCount);
    this.ensureIndices(indexCount);

    const baseV = this.vCount;
    const firstIndex = this.iCount;
    const vByteStart = firstVertex * SLUG_VERTEX_STRIDE;
    const vByteLen = vertexCount * SLUG_VERTEX_STRIDE;
    if (vByteStart === 0 && vByteLen === srcVerts.byteLength) {
      this.cpuVerts.set(srcVerts, baseV * SLUG_VERTEX_STRIDE);
    } else {
      this.cpuVerts.set(srcVerts.subarray(vByteStart, vByteStart + vByteLen), baseV * SLUG_VERTEX_STRIDE);
    }

    const delta = baseV - indexBase;
    const dstIndices = this.cpuIndices;
    for (let i = 0; i < indexCount; i++) {
      dstIndices[firstIndex + i] = srcIndices[firstSrcIndex + i] + delta;
    }

    let firstWireIndex = this.wCount;
    let wireIndexCount = 0;
    if (includeWireframe) {
      const triCount = (indexCount / 3) | 0;
      wireIndexCount = triCount * 6;
      this.ensureWireIndices(wireIndexCount);
      firstWireIndex = this.wCount;
      const dstWire = this.cpuWireIndices;
      for (let t = 0; t < triCount; t++) {
        const idxOff = firstIndex + t * 3;
        const a = dstIndices[idxOff];
        const b = dstIndices[idxOff + 1];
        const c = dstIndices[idxOff + 2];
        const o = firstWireIndex + t * 6;
        dstWire[o] = a;
        dstWire[o + 1] = b;
        dstWire[o + 2] = b;
        dstWire[o + 3] = c;
        dstWire[o + 4] = c;
        dstWire[o + 5] = a;
      }
      this.wCount += wireIndexCount;
    }

    this.vCount = baseV + vertexCount;
    this.iCount = firstIndex + indexCount;

    outSpan.firstIndex = firstIndex;
    outSpan.indexCount = indexCount;
    outSpan.firstWireIndex = firstWireIndex;
    outSpan.wireIndexCount = wireIndexCount;
    outSpan.vertexCount = vertexCount;
  }

  /** Upload all appended transient geometry for this frame in 2–3 `queue.writeBuffer` calls. */
  flush(): void {
    if (this.vCount === 0 || this.iCount === 0) return;
    this.device.queue.writeBuffer(
      this.gpuVerts,
      0,
      this.cpuVerts.buffer,
      0,
      this.vCount * SLUG_VERTEX_STRIDE
    );
    this.device.queue.writeBuffer(
      this.gpuIndices,
      0,
      this.cpuIndices.buffer,
      0,
      this.iCount * 4
    );
    if (this.wCount > 0 && this.gpuWireIndices) {
      this.device.queue.writeBuffer(
        this.gpuWireIndices,
        0,
        this.cpuWireIndices.buffer,
        0,
        this.wCount * 4
      );
    }
  }

  destroy(): void {
    this.gpuVerts.destroy();
    this.gpuIndices.destroy();
    this.gpuWireIndices?.destroy();
  }
}
