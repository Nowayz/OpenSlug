/**
 * OpenSlugRenderer: Production WebGPU API for Resolution-Independent Vector Text & Graphics.
 *
 * Key WebGPU architectural optimizations:
 * - Lazy specialized pipeline cache keyed by `(shaderFlags, sampleCount, colorFormat, linearVertexColor, depth)`
 *   using WGSL `override` constants — ZERO runtime branch overhead, ZERO 256-file SPIR-V bloat!
 * - Single shared dynamic-offset uniform buffer pool per frame (replaces Vulkan push constants).
 * - Batched draw-list sorting/submission with wireframe overlay toggle and frame performance stats.
 * - Integrates cleanly into either standalone canvases (`createContext`) OR any existing WebGPU
 *   engine's `GPURenderPassEncoder` (`renderIntoPass`).
 */

import {
  ShaderFlags,
  type ColorRGBA,
  type OpenSlugMeshData,
  type SlugAlbumData,
  type SlugFontData,
  type TextLayoutOptions,
} from '../core/types';
import {
  mat4Identity,
  type Mat4RowMajor,
} from '../core/math';
import { OPENSLUG_WGSL, OPENSLUG_WIREFRAME_WGSL } from './shaders';
import { buildAlbumMesh, SLUG_VERTEX_BUFFER_LAYOUT, type BuildAlbumMeshOptions } from './geometry';
import {
  DynamicUniformPool,
  OpenSlugGPUAlbum,
  OpenSlugGPUFont,
  OpenSlugGPUMesh,
  TransientGeometryPool,
  type OpenSlugGPUTextures,
} from './resources';
import { layoutText, type TextLayoutResult } from '../layout/textLayout';

export interface OpenSlugRendererOptions {
  /** Target color attachment format (e.g. 'bgra8unorm-srgb' or 'bgra8unorm'). */
  format?: GPUTextureFormat;
  /** MSAA sample count (1 or 4). Default: 1 (Slug already provides analytic sub-pixel AA!). */
  sampleCount?: number;
  /** Optional depth-stencil attachment format when embedding in a 3D scene pass. */
  depthFormat?: GPUTextureFormat;
  /** Enable linear vertex color conversion (auto-enabled for *-srgb formats if omitted). */
  linearVertexColor?: boolean;
  /** Depth compare function when depthFormat is set (default: 'less-equal'). */
  depthCompare?: GPUCompareFunction;
  /** Depth write enable when depthFormat is set (default: false for transparent glyphs). */
  depthWriteEnabled?: boolean;
}

export interface DrawCallOptions {
  /** 4x4 row-major MVP matrix mapping mesh object coordinates to WebGPU clip space. */
  mvp: Mat4RowMajor;
  /** Viewport dimensions in physical pixels (used by SlugDilate for exact half-pixel expansion). */
  viewportWidth: number;
  viewportHeight: number;
  /** Additional fragment shader feature flags (e.g. ShaderFlags.Weight | ShaderFlags.Super). */
  shaderFlags?: number;
  /** Render wireframe overlay of dilated bounding polygons on top. */
  wireframe?: boolean;
}

export interface OpenSlugFrameStats {
  drawCalls: number;
  triangles: number;
  vertices: number;
  pipelinesCached: number;
  cpuSubmitMs: number;
  /** Number of consecutive dynamic draws coalesced into shared indexed draw calls this frame. */
  coalescedDraws: number;
}

export type QueuedDrawItem =
  | {
      kind: 'static';
      textures: OpenSlugGPUTextures;
      mesh: OpenSlugGPUMesh;
      mvp: Mat4RowMajor;
      viewportWidth: number;
      viewportHeight: number;
      shaderFlags: number;
      wireframe: boolean;
    }
  | {
      kind: 'dynamic';
      textures: OpenSlugGPUTextures;
      firstIndex: number;
      indexCount: number;
      firstWireIndex: number;
      wireIndexCount: number;
      vertexCount: number;
      mvp: Mat4RowMajor;
      viewportWidth: number;
      viewportHeight: number;
      shaderFlags: number;
      wireframe: boolean;
    };

function mat4Equal(a: Mat4RowMajor, b: Mat4RowMajor): boolean {
  if (a === b) return true;
  for (let i = 0; i < 16; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

/**
 * Convenience wrapper for a multi-font laid-out text object uploaded to the GPU.
 */
export class OpenSlugTextObject {
  readonly layout: TextLayoutResult;
  readonly meshes: Array<{ font: OpenSlugGPUFont; mesh: OpenSlugGPUMesh }>;

  constructor(
    layout: TextLayoutResult,
    meshes: Array<{ font: OpenSlugGPUFont; mesh: OpenSlugGPUMesh }>
  ) {
    this.layout = layout;
    this.meshes = meshes;
  }

  destroy(): void {
    for (const m of this.meshes) m.mesh.destroy();
  }
}

export class OpenSlugRenderer {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly sampleCount: number;
  readonly depthFormat?: GPUTextureFormat;
  readonly linearVertexColor: boolean;
  private readonly depthCompare: GPUCompareFunction;
  private readonly depthWriteEnabled: boolean;

  private readonly shaderModule: GPUShaderModule;
  private readonly wireShaderModule: GPUShaderModule;
  private readonly uniformLayout: GPUBindGroupLayout;
  private readonly textureLayout: GPUBindGroupLayout;
  private readonly pipelineLayout: GPUPipelineLayout;
  private readonly wirePipelineLayout: GPUPipelineLayout;

  private readonly pipelines = new Map<number, GPURenderPipeline>();
  private wirePipeline: GPURenderPipeline | null = null;
  private readonly uniformPool: DynamicUniformPool;
  private readonly transientPool: TransientGeometryPool;

  private readonly fontCache = new WeakMap<SlugFontData, OpenSlugGPUFont>();
  private readonly albumCache = new WeakMap<SlugAlbumData, OpenSlugGPUAlbum>();

  private readonly drawQueue: QueuedDrawItem[] = [];
  private coalescedDraws = 0;
  private lastStats: OpenSlugFrameStats = {
    drawCalls: 0,
    triangles: 0,
    vertices: 0,
    pipelinesCached: 0,
    cpuSubmitMs: 0,
    coalescedDraws: 0,
  };

  constructor(device: GPUDevice, options: OpenSlugRendererOptions = {}) {
    this.device = device;
    this.format = options.format ?? navigator.gpu.getPreferredCanvasFormat();
    this.sampleCount = options.sampleCount ?? 1;
    this.depthFormat = options.depthFormat;
    this.linearVertexColor =
      options.linearVertexColor ?? this.format.endsWith('-srgb');
    this.depthCompare = options.depthCompare ?? 'less-equal';
    this.depthWriteEnabled = options.depthWriteEnabled ?? false;

    this.shaderModule = device.createShaderModule({
      label: 'OpenSlug:mainWGSL',
      code: OPENSLUG_WGSL,
    });
    this.wireShaderModule = device.createShaderModule({
      label: 'OpenSlug:wireWGSL',
      code: OPENSLUG_WIREFRAME_WGSL,
    });

    this.uniformLayout = device.createBindGroupLayout({
      label: 'OpenSlug:uniformLayout',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX,
          buffer: {
            type: 'uniform',
            hasDynamicOffset: true,
            minBindingSize: 80,
          },
        },
      ],
    });

    this.textureLayout = device.createBindGroupLayout({
      label: 'OpenSlug:textureLayout',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'uint', viewDimension: '2d' },
        },
      ],
    });

    this.pipelineLayout = device.createPipelineLayout({
      label: 'OpenSlug:pipelineLayout',
      bindGroupLayouts: [this.uniformLayout, this.textureLayout],
    });

    this.wirePipelineLayout = device.createPipelineLayout({
      label: 'OpenSlug:wirePipelineLayout',
      bindGroupLayouts: [this.uniformLayout],
    });

    this.uniformPool = new DynamicUniformPool(device, this.uniformLayout, 256);
    this.transientPool = new TransientGeometryPool(device, 4096, 8192);
  }

  /**
   * Initialize WebGPU device + canvas context configured for optimal sRGB linear blending
   * when supported by the browser/adapter.
   */
  static async createWithCanvas(
    canvas: HTMLCanvasElement,
    options: Omit<OpenSlugRendererOptions, 'format'> & { preferSRGB?: boolean } = {}
  ): Promise<{
    renderer: OpenSlugRenderer;
    device: GPUDevice;
    context: GPUCanvasContext;
    format: GPUTextureFormat;
  }> {
    if (!navigator.gpu) {
      throw new Error('WebGPU is not supported in this browser.');
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error('Failed to acquire a WebGPU adapter.');
    }
    const device = await adapter.requestDevice();
    const context = canvas.getContext('webgpu');
    if (!context) {
      throw new Error('Failed to obtain WebGPU canvas context.');
    }

    const baseFormat = navigator.gpu.getPreferredCanvasFormat();
    const wantSRGB = options.preferSRGB ?? true;
    const srgbFormat =
      wantSRGB && (baseFormat === 'bgra8unorm' || baseFormat === 'rgba8unorm')
        ? (`${baseFormat}-srgb` as GPUTextureFormat)
        : baseFormat;

    let finalFormat: GPUTextureFormat = baseFormat;
    if (srgbFormat !== baseFormat) {
      try {
        context.configure({
          device,
          format: baseFormat,
          viewFormats: [srgbFormat],
          alphaMode: 'opaque',
        });
        finalFormat = srgbFormat;
      } catch {
        context.configure({ device, format: baseFormat, alphaMode: 'opaque' });
        finalFormat = baseFormat;
      }
    } else {
      context.configure({ device, format: baseFormat, alphaMode: 'opaque' });
    }

    const renderer = new OpenSlugRenderer(device, {
      ...options,
      format: finalFormat,
    });
    return { renderer, device, context, format: finalFormat };
  }

  /** Get or upload a `SlugFontData` to GPU textures (cached per font instance). */
  uploadFont(font: SlugFontData): OpenSlugGPUFont {
    let gpuFont = this.fontCache.get(font);
    if (!gpuFont) {
      gpuFont = new OpenSlugGPUFont(this.device, this.textureLayout, font);
      this.fontCache.set(font, gpuFont);
    }
    return gpuFont;
  }

  /** Get or upload a `SlugAlbumData` to GPU textures (cached per album instance). */
  uploadAlbum(album: SlugAlbumData, label?: string): OpenSlugGPUAlbum {
    let gpuAlbum = this.albumCache.get(album);
    if (!gpuAlbum) {
      gpuAlbum = new OpenSlugGPUAlbum(this.device, this.textureLayout, album, label);
      this.albumCache.set(album, gpuAlbum);
    }
    return gpuAlbum;
  }

  /** Upload any compiled `OpenSlugMeshData` to static GPU vertex/index buffers. */
  uploadMesh(mesh: OpenSlugMeshData, label?: string): OpenSlugGPUMesh {
    return new OpenSlugGPUMesh(this.device, mesh, label);
  }

  /**
   * High-level convenience API: layout rich/plain text and upload all per-font batches to the GPU.
   */
  createText(
    primaryFont: SlugFontData,
    text: string,
    options: TextLayoutOptions = {}
  ): OpenSlugTextObject {
    const layout = layoutText(primaryFont, text, options);
    const meshes = layout.batches.map((b, idx) => ({
      font: this.uploadFont(b.font),
      mesh: this.uploadMesh(b.mesh, `TextBatch#${idx}`),
    }));
    return new OpenSlugTextObject(layout, meshes);
  }

  /**
   * High-level convenience API: build & upload a picture from a `SlugAlbumData`.
   */
  createAlbumMesh(
    album: SlugAlbumData,
    options: BuildAlbumMeshOptions = {}
  ): { album: OpenSlugGPUAlbum; mesh: OpenSlugGPUMesh } {
    const gpuAlbum = this.uploadAlbum(album);
    const meshData = buildAlbumMesh(album, options);
    const mesh = this.uploadMesh(meshData, `AlbumPic#${options.pictureIndex ?? 0}`);
    return { album: gpuAlbum, mesh };
  }

  /**
   * Lazily compile and cache a WebGPU render pipeline specialized via WGSL `override` constants
   * for the exact `shaderFlags` bitmask!
   */
  private getPipeline(shaderFlags: number): GPURenderPipeline {
    const key = shaderFlags & 0xff;
    let pipe = this.pipelines.get(key);
    if (pipe) return pipe;

    const coverageBits = key & 0xc0;
    let coverageMode = 0;
    let blend: GPUBlendState;

    if (coverageBits === ShaderFlags.InverseCoverage) {
      coverageMode = 2;
      blend = {
        color: { srcFactor: 'one', dstFactor: 'one', operation: 'min' },
        alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
      };
    } else if (coverageBits === ShaderFlags.Premultiplied || coverageBits === ShaderFlags.Multicolor) {
      // Exact SlugVulkan.exe 0x14000B850 parity: both SLUG_COVERAGE (0x80) and SLUG_MULTICOLOR (0x40)
      // output premultiplied RGB and blend with (ONE, ONE_MINUS_SRC_ALPHA)!
      coverageMode = coverageBits === ShaderFlags.Premultiplied ? 1 : 0;
      blend = {
        color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
      };
    } else {
      coverageMode = 0;
      blend = {
        color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      };
    }

    const constants: Record<string, number> = {
      ENABLE_WEIGHT: key & ShaderFlags.Weight ? 1 : 0,
      ENABLE_SUPER: key & ShaderFlags.Super ? 1 : 0,
      ENABLE_LINEAR: key & ShaderFlags.Linear ? 1 : 0,
      ENABLE_STROKE: key & ShaderFlags.Stroke ? 1 : 0,
      ENABLE_GRADIENT: key & ShaderFlags.Gradient ? 1 : 0,
      ENABLE_EVENODD: key & ShaderFlags.EvenOdd ? 1 : 0,
      ENABLE_MULTICOLOR: coverageBits === ShaderFlags.Multicolor ? 1 : 0,
      COVERAGE_MODE: coverageMode,
      LINEAR_VERTEX_COLOR: this.linearVertexColor ? 1 : 0,
    };

    pipe = this.device.createRenderPipeline({
      label: `OpenSlug:pipeline(0x${key.toString(16).padStart(2, '0')})`,
      layout: this.pipelineLayout,
      vertex: {
        module: this.shaderModule,
        entryPoint: 'vs_main',
        constants: { LINEAR_VERTEX_COLOR: this.linearVertexColor ? 1 : 0 },
        buffers: [SLUG_VERTEX_BUFFER_LAYOUT],
      },
      fragment: {
        module: this.shaderModule,
        entryPoint: 'fs_main',
        constants,
        targets: [{ format: this.format, blend }],
      },
      primitive: {
        topology: 'triangle-list',
        cullMode: 'none', // Allows 3D back-facing / mirrored text cleanly
      },
      multisample: { count: this.sampleCount },
      depthStencil: this.depthFormat
        ? {
            format: this.depthFormat,
            depthWriteEnabled: this.depthWriteEnabled,
            depthCompare: this.depthCompare,
          }
        : undefined,
    });

    this.pipelines.set(key, pipe);
    return pipe;
  }

  private getWireframePipeline(): GPURenderPipeline {
    if (this.wirePipeline) return this.wirePipeline;
    this.wirePipeline = this.device.createRenderPipeline({
      label: 'OpenSlug:wireframePipeline',
      layout: this.wirePipelineLayout,
      vertex: {
        module: this.wireShaderModule,
        entryPoint: 'vs_wire',
        buffers: [SLUG_VERTEX_BUFFER_LAYOUT],
      },
      fragment: {
        module: this.wireShaderModule,
        entryPoint: 'fs_wire',
        targets: [
          {
            format: this.format,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: {
        topology: 'line-list',
        cullMode: 'none',
      },
      multisample: { count: this.sampleCount },
      depthStencil: this.depthFormat
        ? {
            format: this.depthFormat,
            depthWriteEnabled: false,
            depthCompare: this.depthCompare,
          }
        : undefined,
    });
    return this.wirePipeline;
  }

  /** Begin collecting draw calls for a new frame. */
  beginFrame(): void {
    this.drawQueue.length = 0;
    this.coalescedDraws = 0;
    this.uniformPool.reset();
    this.transientPool.reset();
  }

  /** Queue an `OpenSlugTextObject` for rendering in the current frame. */
  drawText(textObj: OpenSlugTextObject, options: DrawCallOptions): void {
    const extraFlags = options.shaderFlags ?? 0;
    const wire = options.wireframe ?? false;
    for (const batch of textObj.meshes) {
      this.drawMesh(batch.font.gpu, batch.mesh, {
        ...options,
        shaderFlags: batch.mesh.shaderFlags | extraFlags,
        wireframe: wire,
      });
    }
  }

  /** Queue a static retained GPU mesh bound to a GPU font/album texture pair. */
  drawMesh(
    textures: OpenSlugGPUTextures,
    mesh: OpenSlugGPUMesh,
    options: DrawCallOptions
  ): void {
    if (mesh.indexCount === 0) return;
    this.drawQueue.push({
      kind: 'static',
      textures,
      mesh,
      mvp: options.mvp ?? mat4Identity(),
      viewportWidth: options.viewportWidth,
      viewportHeight: options.viewportHeight,
      shaderFlags: (mesh.shaderFlags | (options.shaderFlags ?? 0)) & 0xff,
      wireframe: options.wireframe ?? false,
    });
  }

  /**
   * Queue CPU `OpenSlugMeshData` directly into the per-frame transient pool with ZERO
   * per-frame `GPUBuffer` allocation and automatic cross-object draw-call coalescing!
   */
  drawDynamicMesh(
    textures: OpenSlugGPUTextures,
    meshData: OpenSlugMeshData,
    options: DrawCallOptions
  ): void {
    if (meshData.indexCount === 0 || meshData.vertexCount === 0) return;
    const wire = options.wireframe ?? false;
    const mvp = options.mvp ?? mat4Identity();
    const flags = (meshData.shaderFlags | (options.shaderFlags ?? 0)) & 0xff;
    const span = this.transientPool.appendMesh(meshData, wire);
    if (span.indexCount === 0) return;

    const prev = this.drawQueue[this.drawQueue.length - 1];
    if (
      prev &&
      prev.kind === 'dynamic' &&
      prev.textures === textures &&
      prev.shaderFlags === flags &&
      prev.wireframe === wire &&
      prev.viewportWidth === options.viewportWidth &&
      prev.viewportHeight === options.viewportHeight &&
      prev.firstIndex + prev.indexCount === span.firstIndex &&
      (!wire || prev.firstWireIndex + prev.wireIndexCount === span.firstWireIndex) &&
      mat4Equal(prev.mvp, mvp)
    ) {
      prev.indexCount += span.indexCount;
      prev.wireIndexCount += span.wireIndexCount;
      prev.vertexCount += span.vertexCount;
      this.coalescedDraws++;
      return;
    }

    this.drawQueue.push({
      kind: 'dynamic',
      textures,
      firstIndex: span.firstIndex,
      indexCount: span.indexCount,
      firstWireIndex: span.firstWireIndex,
      wireIndexCount: span.wireIndexCount,
      vertexCount: span.vertexCount,
      mvp,
      viewportWidth: options.viewportWidth,
      viewportHeight: options.viewportHeight,
      shaderFlags: flags,
      wireframe: wire,
    });
  }

  /**
   * Layout and draw transient per-frame text (HUD counters, dynamic labels, animated UI)
   * with zero per-frame GPU buffer churn and automatic batch coalescing across sibling calls!
   */
  drawDynamicText(
    primaryFont: SlugFontData,
    text: string,
    layoutOptions: TextLayoutOptions,
    drawOptions: DrawCallOptions
  ): TextLayoutResult {
    const layout = layoutText(primaryFont, text, layoutOptions);
    const extraFlags = drawOptions.shaderFlags ?? 0;
    for (const batch of layout.batches) {
      const gpuFont = this.uploadFont(batch.font);
      this.drawDynamicMesh(gpuFont.gpu, batch.mesh, {
        ...drawOptions,
        shaderFlags: batch.mesh.shaderFlags | extraFlags,
      });
    }
    return layout;
  }

  /**
   * Flush all queued uniforms and transient geometry to the GPU and record all queued Slug draw
   * calls into an active `GPURenderPassEncoder`. Compatible with any external WebGPU engine's pass!
   */
  renderIntoPass(pass: GPURenderPassEncoder): OpenSlugFrameStats {
    const t0 = performance.now();

    // Allocate 256B dynamic uniform slots for all queued items
    const offsets = new Array<number>(this.drawQueue.length);
    for (let i = 0; i < this.drawQueue.length; i++) {
      const item = this.drawQueue[i];
      offsets[i] = this.uniformPool.allocate(item.mvp, item.viewportWidth, item.viewportHeight);
    }
    this.uniformPool.flush();
    this.transientPool.flush();

    let lastPipe: GPURenderPipeline | null = null;
    let lastTexBg: GPUBindGroup | null = null;
    let lastVb: GPUBuffer | null = null;
    let lastIb: GPUBuffer | null = null;
    let drawCalls = 0;
    let triangles = 0;
    let vertices = 0;

    for (let i = 0; i < this.drawQueue.length; i++) {
      const item = this.drawQueue[i];
      const pipe = this.getPipeline(item.shaderFlags);

      if (pipe !== lastPipe) {
        pass.setPipeline(pipe);
        lastPipe = pipe;
      }
      pass.setBindGroup(0, this.uniformPool.bindGroup, [offsets[i]]);
      if (item.textures.bindGroup !== lastTexBg) {
        pass.setBindGroup(1, item.textures.bindGroup);
        lastTexBg = item.textures.bindGroup;
      }

      if (item.kind === 'static') {
        if (item.mesh.vertexBuffer !== lastVb) {
          pass.setVertexBuffer(0, item.mesh.vertexBuffer);
          lastVb = item.mesh.vertexBuffer;
        }
        if (item.mesh.indexBuffer !== lastIb) {
          pass.setIndexBuffer(item.mesh.indexBuffer, item.mesh.indexFormat);
          lastIb = item.mesh.indexBuffer;
        }
        pass.drawIndexed(item.mesh.indexCount);
        triangles += item.mesh.indexCount / 3;
        vertices += item.mesh.vertexCount;
      } else {
        const vb = this.transientPool.vertexBuffer;
        const ib = this.transientPool.indexBuffer;
        if (vb !== lastVb) {
          pass.setVertexBuffer(0, vb);
          lastVb = vb;
        }
        if (ib !== lastIb) {
          pass.setIndexBuffer(ib, 'uint32');
          lastIb = ib;
        }
        pass.drawIndexed(item.indexCount, 1, item.firstIndex);
        triangles += item.indexCount / 3;
        vertices += item.vertexCount;
      }

      drawCalls++;
    }

    // Optional wireframe pass over dilated glyph bounding polygons (explicit edge line-list)
    let wireInitialized = false;
    let lastWireVb: GPUBuffer | null = null;
    let lastWireIb: GPUBuffer | null = null;
    for (let i = 0; i < this.drawQueue.length; i++) {
      const item = this.drawQueue[i];
      if (!item.wireframe) continue;
      if (!wireInitialized) {
        pass.setPipeline(this.getWireframePipeline());
        wireInitialized = true;
      }
      pass.setBindGroup(0, this.uniformPool.bindGroup, [offsets[i]]);

      if (item.kind === 'static') {
        const wire = item.mesh.getWireframeBuffer(this.device);
        if (item.mesh.vertexBuffer !== lastWireVb) {
          pass.setVertexBuffer(0, item.mesh.vertexBuffer);
          lastWireVb = item.mesh.vertexBuffer;
        }
        if (wire.buffer !== lastWireIb) {
          pass.setIndexBuffer(wire.buffer, wire.format);
          lastWireIb = wire.buffer;
        }
        pass.drawIndexed(wire.count);
      } else {
        const wireIb = this.transientPool.wireIndexBuffer;
        if (!wireIb || item.wireIndexCount === 0) continue;
        const vb = this.transientPool.vertexBuffer;
        if (vb !== lastWireVb) {
          pass.setVertexBuffer(0, vb);
          lastWireVb = vb;
        }
        if (wireIb !== lastWireIb) {
          pass.setIndexBuffer(wireIb, 'uint32');
          lastWireIb = wireIb;
        }
        pass.drawIndexed(item.wireIndexCount, 1, item.firstWireIndex);
      }
      drawCalls++;
    }

    this.lastStats = {
      drawCalls,
      triangles: Math.floor(triangles),
      vertices,
      pipelinesCached: this.pipelines.size,
      cpuSubmitMs: performance.now() - t0,
      coalescedDraws: this.coalescedDraws,
    };
    return this.lastStats;
  }

  /**
   * Convenience standalone render pass wrapper for a canvas context (`clear` + `renderIntoPass` + `submit`).
   */
  renderToCanvas(
    context: GPUCanvasContext,
    clearColor: ColorRGBA = { r: 0.96, g: 0.96, b: 0.97, a: 1 }
  ): OpenSlugFrameStats {
    const tex = context.getCurrentTexture();
    const view = tex.createView({ format: this.format });
    const encoder = this.device.createCommandEncoder({ label: 'OpenSlug:frame' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view,
          clearValue: clearColor,
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });
    const stats = this.renderIntoPass(pass);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    return stats;
  }

  getStats(): OpenSlugFrameStats {
    return this.lastStats;
  }

  destroy(): void {
    this.uniformPool.destroy();
    this.transientPool.destroy();
    this.pipelines.clear();
    this.wirePipeline = null;
  }
}
