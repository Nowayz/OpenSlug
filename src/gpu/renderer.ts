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
  type SlugTextureData,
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
  OpenSlugGPUTextures,
  TransientGeometryPool,
} from './resources';
import { layoutText, type TextLayoutResult } from '../layout/textLayout';

/**
 * Controls how `ShaderFlags.Weight` adjusts glyph coverage:
 * - `'uniform'` (default): classic Slug `sqrt(coverage)` for all colors (exact Slug v7.6 parity).
 * - `'adaptive'`: single-pass foreground-luminance optical weight (no backdrop copy needed).
 * - `'backdrop'`: per-pixel backdrop-aware perceptual linear blending reading the destination
 *   surface via `RenderPassOptions.backdrop` (`fs_main_backdrop`), falling back to `'adaptive'`
 *   if no backdrop view is provided.
 */
export type WeightMode = 'uniform' | 'adaptive' | 'backdrop';

export interface ConfigureSlugCanvasOptions {
  /** Prefer an `-srgb` view format for physically linear coverage blending (default: true). */
  preferSRGB?: boolean;
  /** Canvas compositing alpha mode (default: 'opaque'). */
  alphaMode?: GPUCanvasAlphaMode;
  /** Base swapchain format (defaults to `navigator.gpu.getPreferredCanvasFormat()`). */
  format?: GPUTextureFormat;
  /** Optional swapchain texture usage flags (default: `RENDER_ATTACHMENT | COPY_SRC` for backdrop blending). */
  usage?: GPUTextureUsageFlags;
}

export interface ConfiguredSlugCanvas {
  /** Base swapchain format passed to `context.configure()`. */
  baseFormat: GPUTextureFormat;
  /** Render-target view format (`*-srgb` when supported and requested, otherwise `baseFormat`). */
  format: GPUTextureFormat;
  /** True when `format` is a linear-blending `-srgb` view format. */
  isSRGB: boolean;
  /** View formats passed to `context.configure()` (contains `[format]` when `format !== baseFormat`). */
  viewFormats: GPUTextureFormat[];
  /** Applied canvas alpha mode. */
  alphaMode: GPUCanvasAlphaMode;
  /** Applied texture usage flags (includes `COPY_SRC` when supported). */
  usage?: GPUTextureUsageFlags;
}

/** Converts a single sRGB channel in `[0, 1]` to linear light. */
export function srgbChannelToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/** Converts an sRGB `ColorRGBA` (channels in `[0, 1]`) to linear RGB, preserving alpha. */
export function srgbToLinearColor(color: ColorRGBA): ColorRGBA {
  return {
    r: srgbChannelToLinear(color.r),
    g: srgbChannelToLinear(color.g),
    b: srgbChannelToLinear(color.b),
    a: color.a,
  };
}

/** Returns the `-srgb` view format counterpart for `bgra8unorm` / `rgba8unorm`, or `baseFormat` unchanged. */
export function resolveSRGBFormat(baseFormat: GPUTextureFormat): GPUTextureFormat {
  if (baseFormat === 'bgra8unorm') return 'bgra8unorm-srgb';
  if (baseFormat === 'rgba8unorm') return 'rgba8unorm-srgb';
  return baseFormat;
}

/**
 * Configures a WebGPU canvas context with `-srgb` viewFormats for physically linear coverage blending
 * when requested and supported, falling back cleanly to the base swapchain format otherwise.
 */
export function configureSlugCanvas(
  context: GPUCanvasContext,
  device: GPUDevice,
  options: ConfigureSlugCanvasOptions = {}
): ConfiguredSlugCanvas {
  const baseFormat = options.format ?? navigator.gpu.getPreferredCanvasFormat();
  const alphaMode = options.alphaMode ?? 'opaque';
  const wantSRGB = options.preferSRGB ?? true;
  const srgbFormat = wantSRGB ? resolveSRGBFormat(baseFormat) : baseFormat;
  const hasUsageEnum = typeof GPUTextureUsage !== 'undefined';
  const preferredUsage =
    options.usage !== undefined
      ? options.usage
      : hasUsageEnum
        ? GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC
        : undefined;
  const fallbackUsage =
    options.usage !== undefined
      ? options.usage
      : hasUsageEnum
        ? GPUTextureUsage.RENDER_ATTACHMENT
        : undefined;

  const tryConfigure = (viewFormats: GPUTextureFormat[], usage?: GPUTextureUsageFlags): boolean => {
    try {
      context.configure({
        device,
        format: baseFormat,
        alphaMode,
        ...(viewFormats.length ? { viewFormats } : {}),
        ...(usage !== undefined ? { usage } : {}),
      });
      return true;
    } catch {
      return false;
    }
  };

  if (srgbFormat !== baseFormat) {
    const vf: GPUTextureFormat[] = [srgbFormat];
    if (tryConfigure(vf, preferredUsage)) {
      return { baseFormat, format: srgbFormat, isSRGB: true, viewFormats: vf, alphaMode, usage: preferredUsage };
    }
    if (fallbackUsage !== preferredUsage && tryConfigure(vf, fallbackUsage)) {
      return { baseFormat, format: srgbFormat, isSRGB: true, viewFormats: vf, alphaMode, usage: fallbackUsage };
    }
  }
  if (tryConfigure([], preferredUsage)) {
    return {
      baseFormat,
      format: baseFormat,
      isSRGB: baseFormat.endsWith('-srgb'),
      viewFormats: [],
      alphaMode,
      usage: preferredUsage,
    };
  }
  context.configure({
    device,
    format: baseFormat,
    alphaMode,
    ...(fallbackUsage !== undefined ? { usage: fallbackUsage } : {}),
  });
  return {
    baseFormat,
    format: baseFormat,
    isSRGB: baseFormat.endsWith('-srgb'),
    viewFormats: [],
    alphaMode,
    usage: fallbackUsage,
  };
}

/**
 * Reusable backdrop snapshot texture for per-pixel backdrop-aware text blending (`weightMode: 'backdrop'`).
 * Allocates lazily to match the render target's underlying format and copies only the dirty text region.
 */
export class OpenSlugBackdrop {
  readonly device: GPUDevice;
  texture: GPUTexture | null = null;
  view: GPUTextureView | null = null;
  width = 0;
  height = 0;
  textureFormat: GPUTextureFormat | null = null;
  viewFormat: GPUTextureFormat | null = null;

  constructor(device: GPUDevice) {
    this.device = device;
  }

  /** Ensures a backdrop texture matching `srcFormat` (with optional `viewFormat`, e.g. `*-srgb`). */
  ensure(
    width: number,
    height: number,
    srcFormat: GPUTextureFormat,
    viewFormat: GPUTextureFormat = srcFormat
  ): GPUTextureView {
    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    if (
      !this.texture ||
      this.width !== w ||
      this.height !== h ||
      this.textureFormat !== srcFormat ||
      this.viewFormat !== viewFormat
    ) {
      this.texture?.destroy();
      const needViewFmt = viewFormat !== srcFormat;
      this.texture = this.device.createTexture({
        label: 'OpenSlug:backdrop',
        size: [w, h],
        format: srcFormat,
        ...(needViewFmt ? { viewFormats: [viewFormat] } : {}),
        usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.view = needViewFmt ? this.texture.createView({ format: viewFormat }) : this.texture.createView();
      this.width = w;
      this.height = h;
      this.textureFormat = srcFormat;
      this.viewFormat = viewFormat;
    }
    return this.view!;
  }

  /** Copies `[x, y, w, h]` from `srcTexture` into the same pixel coordinates of the backdrop texture. */
  copyRegion(
    encoder: GPUCommandEncoder,
    srcTexture: GPUTexture,
    x: number,
    y: number,
    w: number,
    h: number,
    viewFormat: GPUTextureFormat = srcTexture.format
  ): GPUTextureView {
    const view = this.ensure(srcTexture.width, srcTexture.height, srcTexture.format, viewFormat);
    const x0 = Math.max(0, Math.min(srcTexture.width, Math.floor(x)));
    const y0 = Math.max(0, Math.min(srcTexture.height, Math.floor(y)));
    const x1 = Math.max(x0, Math.min(srcTexture.width, Math.ceil(x + w)));
    const y1 = Math.max(y0, Math.min(srcTexture.height, Math.ceil(y + h)));
    if (x1 > x0 && y1 > y0) {
      encoder.copyTextureToTexture(
        { texture: srcTexture, origin: [x0, y0] },
        { texture: this.texture!, origin: [x0, y0] },
        [x1 - x0, y1 - y0]
      );
    }
    return view;
  }

  destroy(): void {
    this.texture?.destroy();
    this.texture = null;
    this.view = null;
    this.width = 0;
    this.height = 0;
    this.textureFormat = null;
    this.viewFormat = null;
  }
}

export interface OpenSlugRendererOptions {
  /** Target color attachment format (e.g. 'bgra8unorm-srgb' or 'bgra8unorm'). */
  format?: GPUTextureFormat;
  /** MSAA sample count (1 or 4). Default: 1 (Slug already provides analytic sub-pixel AA!). */
  sampleCount?: number;
  /** Optional depth-stencil attachment format when embedding in a 3D scene pass. */
  depthFormat?: GPUTextureFormat;
  /** Enable linear vertex color conversion (auto-enabled for *-srgb formats if omitted). */
  linearVertexColor?: boolean;
  /** How `ShaderFlags.Weight` adjusts coverage: `'uniform'` (default), `'adaptive'`, or `'backdrop'`. */
  weightMode?: WeightMode;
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
  /** Optional hardware scissor rectangle `[x, y, width, height]` in physical pixels. */
  scissorRect?: readonly [number, number, number, number];
}

export interface RenderPassOptions {
  /** Override color attachment format for this pass (defaults to renderer.format). */
  format?: GPUTextureFormat;
  /** Override vertex sRGB->linear conversion for this pass (defaults to renderer.linearVertexColor or format.endsWith('-srgb')). */
  linearVertexColor?: boolean;
  /** Override `ShaderFlags.Weight` mode for this pass (defaults to renderer.weightMode). */
  weightMode?: WeightMode;
  /**
   * Snapshot view of the destination render target (matching `format`, e.g. `bgra8unorm-srgb`)
   * for per-pixel backdrop-aware perceptual blending when `weightMode === 'backdrop'`.
   */
  backdrop?: GPUTextureView;
  /** Target viewport dimensions used to reset scissor rects after a scissored draw. */
  viewportWidth?: number;
  viewportHeight?: number;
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
      scissorRect?: readonly [number, number, number, number];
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
      scissorRect?: readonly [number, number, number, number];
    };

function mat4Equal(a: Mat4RowMajor, b: Mat4RowMajor): boolean {
  if (a === b) return true;
  for (let i = 0; i < 16; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function scissorEqual(
  a?: readonly [number, number, number, number],
  b?: readonly [number, number, number, number]
): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return a[0] === b[0] && a[1] === b[1] && a[2] === b[2] && a[3] === b[3];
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
  readonly weightMode: WeightMode;
  private readonly depthCompare: GPUCompareFunction;
  private readonly depthWriteEnabled: boolean;

  private readonly shaderModule: GPUShaderModule;
  private readonly wireShaderModule: GPUShaderModule;
  private readonly uniformLayout: GPUBindGroupLayout;
  private readonly textureLayout: GPUBindGroupLayout;
  private readonly backdropLayout: GPUBindGroupLayout;
  private readonly pipelineLayout: GPUPipelineLayout;
  private readonly backdropPipelineLayout: GPUPipelineLayout;
  private readonly wirePipelineLayout: GPUPipelineLayout;

  private readonly pipelines = new Map<string, GPURenderPipeline>();
  // Direct 256-entry O(1) cache for default `(this.format, this.linearVertexColor, non-backdrop)` pipelines
  private readonly defaultPipelines = new Array<GPURenderPipeline | undefined>(256);
  private readonly backdropBindGroups = new WeakMap<GPUTextureView, GPUBindGroup>();
  private canvasBackdrop: OpenSlugBackdrop | null = null;
  private readonly wirePipelines = new Map<string, GPURenderPipeline>();
  private readonly uniformPool: DynamicUniformPool;
  private readonly transientPool: TransientGeometryPool;

  private readonly fontCache = new WeakMap<SlugFontData, OpenSlugGPUFont>();
  private readonly albumCache = new WeakMap<SlugAlbumData, OpenSlugGPUAlbum>();

  private readonly drawQueue: QueuedDrawItem[] = [];
  private flushedOffsets = new Uint32Array(256);
  private readonly dynOffsetScratch: [number] = [0];
  private readonly spanScratch = {
    firstIndex: 0,
    indexCount: 0,
    firstWireIndex: 0,
    wireIndexCount: 0,
    vertexCount: 0,
  };
  private flushed = false;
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
    this.weightMode = options.weightMode ?? 'uniform';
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

    this.backdropLayout = device.createBindGroupLayout({
      label: 'OpenSlug:backdropLayout',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
      ],
    });

    this.pipelineLayout = device.createPipelineLayout({
      label: 'OpenSlug:pipelineLayout',
      bindGroupLayouts: [this.uniformLayout, this.textureLayout],
    });

    this.backdropPipelineLayout = device.createPipelineLayout({
      label: 'OpenSlug:backdropPipelineLayout',
      bindGroupLayouts: [this.uniformLayout, this.textureLayout, this.backdropLayout],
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
    options: Omit<OpenSlugRendererOptions, 'format'> & {
      preferSRGB?: boolean;
      alphaMode?: GPUCanvasAlphaMode;
      device?: GPUDevice;
    } = {}
  ): Promise<{
    renderer: OpenSlugRenderer;
    device: GPUDevice;
    context: GPUCanvasContext;
    format: GPUTextureFormat;
  }> {
    let device = options.device;
    if (!device) {
      if (!navigator.gpu) {
        throw new Error('WebGPU is not supported in this browser.');
      }
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) {
        throw new Error('Failed to acquire a WebGPU adapter.');
      }
      device = await adapter.requestDevice();
    }
    const context = canvas.getContext('webgpu');
    if (!context) {
      throw new Error('Failed to obtain WebGPU canvas context.');
    }

    const configured = configureSlugCanvas(context, device, {
      preferSRGB: options.preferSRGB,
      alphaMode: options.alphaMode,
    });

    const renderer = new OpenSlugRenderer(device, {
      ...options,
      format: configured.format,
    });
    return { renderer, device, context, format: configured.format };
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

  /** Upload raw `SlugTextureData` (e.g. a custom shape atlas) using this renderer's bind group layout. */
  createTextures(data: SlugTextureData, label = 'OpenSlug:custom'): OpenSlugGPUTextures {
    return new OpenSlugGPUTextures(this.device, this.textureLayout, data, label);
  }

  /** Number of draw items currently queued in this frame. */
  get queueLength(): number {
    return this.drawQueue.length;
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

  private getBackdropBindGroup(view: GPUTextureView): GPUBindGroup {
    let bg = this.backdropBindGroups.get(view);
    if (!bg) {
      bg = this.device.createBindGroup({
        label: 'OpenSlug:backdropBG',
        layout: this.backdropLayout,
        entries: [{ binding: 0, resource: view }],
      });
      this.backdropBindGroups.set(view, bg);
    }
    return bg;
  }

  /**
   * Lazily compile and cache a WebGPU render pipeline specialized via WGSL `override` constants
   * for the exact `(shaderFlags, targetFormat, linearVertexColor, weightMode, hasBackdrop)` tuple!
   */
  private getPipeline(
    shaderFlags: number,
    targetFormat: GPUTextureFormat = this.format,
    linearVertexColor?: boolean,
    weightMode?: WeightMode,
    hasBackdrop = false
  ): GPURenderPipeline {
    const key = shaderFlags & 0xff;
    const mode = weightMode ?? this.weightMode;
    const useBackdrop = Boolean(hasBackdrop && mode === 'backdrop' && (key & ShaderFlags.Weight));
    const isDefault =
      !useBackdrop &&
      targetFormat === this.format &&
      (linearVertexColor === undefined || linearVertexColor === this.linearVertexColor) &&
      mode === this.weightMode;
    if (isDefault) {
      const fast = this.defaultPipelines[key];
      if (fast) return fast;
    }
    const linear =
      linearVertexColor !== undefined
        ? linearVertexColor
        : targetFormat === this.format
          ? this.linearVertexColor
          : targetFormat.endsWith('-srgb');
    const adaptive = mode === 'adaptive' || mode === 'backdrop';
    const cacheKey = `${key}|${targetFormat}|${linear ? 1 : 0}|${adaptive ? 1 : 0}|${useBackdrop ? 1 : 0}`;
    let pipe = this.pipelines.get(cacheKey);
    if (pipe) {
      if (isDefault) this.defaultPipelines[key] = pipe;
      return pipe;
    }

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
      ADAPTIVE_WEIGHT: adaptive ? 1 : 0,
      ENABLE_SUPER: key & ShaderFlags.Super ? 1 : 0,
      ENABLE_LINEAR: key & ShaderFlags.Linear ? 1 : 0,
      ENABLE_STROKE: key & ShaderFlags.Stroke ? 1 : 0,
      ENABLE_GRADIENT: key & ShaderFlags.Gradient ? 1 : 0,
      ENABLE_EVENODD: key & ShaderFlags.EvenOdd ? 1 : 0,
      ENABLE_MULTICOLOR: coverageBits === ShaderFlags.Multicolor ? 1 : 0,
      COVERAGE_MODE: coverageMode,
      LINEAR_VERTEX_COLOR: linear ? 1 : 0,
    };

    pipe = this.device.createRenderPipeline({
      label: `OpenSlug:pipeline(0x${key.toString(16).padStart(2, '0')},${targetFormat}${useBackdrop ? ',backdrop' : ''})`,
      layout: useBackdrop ? this.backdropPipelineLayout : this.pipelineLayout,
      vertex: {
        module: this.shaderModule,
        entryPoint: 'vs_main',
        constants: { LINEAR_VERTEX_COLOR: linear ? 1 : 0 },
        buffers: [SLUG_VERTEX_BUFFER_LAYOUT],
      },
      fragment: {
        module: this.shaderModule,
        entryPoint: useBackdrop ? 'fs_main_backdrop' : 'fs_main',
        constants,
        targets: [{ format: targetFormat, blend }],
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

    this.pipelines.set(cacheKey, pipe);
    if (isDefault) this.defaultPipelines[key] = pipe;
    return pipe;
  }

  private getWireframePipeline(targetFormat: GPUTextureFormat = this.format): GPURenderPipeline {
    let pipe = this.wirePipelines.get(targetFormat);
    if (pipe) return pipe;
    pipe = this.device.createRenderPipeline({
      label: `OpenSlug:wireframePipeline(${targetFormat})`,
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
            format: targetFormat,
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
    this.wirePipelines.set(targetFormat, pipe);
    return pipe;
  }

  /** Begin collecting draw calls for a new frame. */
  beginFrame(): void {
    this.drawQueue.length = 0;
    this.flushed = false;
    this.coalescedDraws = 0;
    this.uniformPool.reset();
    this.transientPool.reset();
  }

  /** Queue an `OpenSlugTextObject` for rendering in the current frame. */
  drawText(textObj: OpenSlugTextObject, options: DrawCallOptions): void {
    const extraFlags = options.shaderFlags ?? 0;
    const wire = options.wireframe ?? false;
    const mvp = options.mvp ?? mat4Identity();
    const vw = options.viewportWidth;
    const vh = options.viewportHeight;
    const scissor = options.scissorRect;
    const meshes = textObj.meshes;
    for (let i = 0; i < meshes.length; i++) {
      const batch = meshes[i];
      if (batch.mesh.indexCount === 0) continue;
      this.drawQueue.push({
        kind: 'static',
        textures: batch.font.gpu,
        mesh: batch.mesh,
        mvp,
        viewportWidth: vw,
        viewportHeight: vh,
        shaderFlags: (batch.mesh.shaderFlags | extraFlags) & 0xff,
        wireframe: wire,
        scissorRect: scissor,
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
      scissorRect: options.scissorRect,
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
    this.transientPool.appendMeshInto(meshData, wire, this.spanScratch);
    this.enqueueDynamicSpan(textures, this.spanScratch, mvp, options, flags, wire);
  }

  /**
   * Queue a slice from caller-owned packed 68-byte vertex and index buffers directly into the
   * per-frame transient pool with zero intermediate buffer allocation.
   * When `coalesce` is false, forces a distinct queue entry so interleaved external draws
   * can render exact ranges with `renderRange()`.
   */
  drawSubMesh(
    textures: OpenSlugGPUTextures,
    vertices: Uint8Array,
    firstVertex: number,
    vertexCount: number,
    indices: Uint16Array | Uint32Array,
    firstIndex: number,
    indexCount: number,
    options: DrawCallOptions,
    indexBase = firstVertex,
    coalesce = true
  ): number {
    if (indexCount === 0 || vertexCount === 0) return -1;
    const wire = options.wireframe ?? false;
    const mvp = options.mvp ?? mat4Identity();
    const flags = (options.shaderFlags ?? 0) & 0xff;
    this.transientPool.appendSubMeshInto(
      vertices,
      firstVertex,
      vertexCount,
      indices,
      firstIndex,
      indexCount,
      indexBase,
      wire,
      this.spanScratch
    );
    return this.enqueueDynamicSpan(textures, this.spanScratch, mvp, options, flags, wire, coalesce);
  }

  private enqueueDynamicSpan(
    textures: OpenSlugGPUTextures,
    span: { firstIndex: number; indexCount: number; firstWireIndex: number; wireIndexCount: number; vertexCount: number },
    mvp: Mat4RowMajor,
    options: DrawCallOptions,
    flags: number,
    wire: boolean,
    coalesce = true
  ): number {
    if (span.indexCount === 0) return -1;
    const scissor = options.scissorRect;

    if (coalesce) {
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
        scissorEqual(prev.scissorRect, scissor) &&
        mat4Equal(prev.mvp, mvp)
      ) {
        prev.indexCount += span.indexCount;
        prev.wireIndexCount += span.wireIndexCount;
        prev.vertexCount += span.vertexCount;
        this.coalescedDraws++;
        return this.drawQueue.length - 1;
      }
    }

    const idx = this.drawQueue.length;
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
      scissorRect: scissor,
    });
    return idx;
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
    const wire = drawOptions.wireframe ?? false;
    const mvp = drawOptions.mvp ?? mat4Identity();
    const batches = layout.batches;
    for (let i = 0; i < batches.length; i++) {
      const batch = batches[i];
      const meshData = batch.mesh;
      if (meshData.indexCount === 0 || meshData.vertexCount === 0) continue;
      const gpuFont = this.uploadFont(batch.font);
      const flags = (meshData.shaderFlags | extraFlags) & 0xff;
      this.transientPool.appendMeshInto(meshData, wire, this.spanScratch);
      this.enqueueDynamicSpan(gpuFont.gpu, this.spanScratch, mvp, drawOptions, flags, wire);
    }
    return layout;
  }

  /**
   * Upload all queued uniforms and transient geometry for this frame once.
   * Call before interleaving multiple `renderRange()` calls across render passes.
   */
  flushFrame(): void {
    if (this.flushed) return;
    const qLen = this.drawQueue.length;
    if (qLen > this.flushedOffsets.length) {
      let next = this.flushedOffsets.length * 2;
      while (next < qLen) next *= 2;
      this.flushedOffsets = new Uint32Array(next);
    }
    const offsets = this.flushedOffsets;
    for (let i = 0; i < qLen; i++) {
      const item = this.drawQueue[i];
      offsets[i] = this.uniformPool.allocate(item.mvp, item.viewportWidth, item.viewportHeight);
    }
    this.uniformPool.flush();
    this.transientPool.flush();
    this.flushed = true;
  }

  /**
   * Record queued items `[startIndex, endIndex)` into an active `GPURenderPassEncoder`.
   * Enables interleaving OpenSlug batches with external pipelines inside a single render pass.
   */
  renderRange(
    pass: GPURenderPassEncoder,
    startIndex: number,
    endIndex: number,
    options: RenderPassOptions = {}
  ): OpenSlugFrameStats {
    const t0 = performance.now();
    if (!this.flushed) this.flushFrame();

    const targetFormat = options.format ?? this.format;
    const linearVertexColor = options.linearVertexColor;
    const weightMode = options.weightMode;
    const resolvedMode = weightMode ?? this.weightMode;
    const backdrop = options.backdrop;
    const backdropBg = backdrop && resolvedMode === 'backdrop' ? this.getBackdropBindGroup(backdrop) : null;
    const offsets = this.flushedOffsets;
    const lo = Math.max(0, startIndex);
    const hi = Math.min(this.drawQueue.length, endIndex);

    let lastPipe: GPURenderPipeline | null = null;
    let lastTexBg: GPUBindGroup | null = null;
    let lastBackdropBound = false;
    let lastVb: GPUBuffer | null = null;
    let lastIb: GPUBuffer | null = null;
    let lastScissor: readonly [number, number, number, number] | undefined = undefined;
    let scissorDirty = false;
    let resetW = options.viewportWidth ?? 0;
    let resetH = options.viewportHeight ?? 0;
    let drawCalls = 0;
    let triangles = 0;
    let vertices = 0;

    for (let i = lo; i < hi; i++) {
      const item = this.drawQueue[i];
      const itemBackdrop = Boolean(backdropBg && (item.shaderFlags & ShaderFlags.Weight));
      const pipe = this.getPipeline(item.shaderFlags, targetFormat, linearVertexColor, weightMode, itemBackdrop);
      if (resetW === 0) {
        resetW = item.viewportWidth;
        resetH = item.viewportHeight;
      }

      if (!scissorEqual(item.scissorRect, lastScissor)) {
        if (item.scissorRect) {
          pass.setScissorRect(item.scissorRect[0], item.scissorRect[1], item.scissorRect[2], item.scissorRect[3]);
          scissorDirty = true;
        } else if (scissorDirty) {
          pass.setScissorRect(0, 0, Math.max(1, Math.round(resetW)), Math.max(1, Math.round(resetH)));
          scissorDirty = false;
        }
        lastScissor = item.scissorRect;
      }

      if (pipe !== lastPipe) {
        pass.setPipeline(pipe);
        lastPipe = pipe;
        lastBackdropBound = false;
      }
      this.dynOffsetScratch[0] = offsets[i];
      pass.setBindGroup(0, this.uniformPool.bindGroup, this.dynOffsetScratch);
      if (item.textures.bindGroup !== lastTexBg) {
        pass.setBindGroup(1, item.textures.bindGroup);
        lastTexBg = item.textures.bindGroup;
      }
      if (itemBackdrop && !lastBackdropBound) {
        pass.setBindGroup(2, backdropBg!);
        lastBackdropBound = true;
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
    for (let i = lo; i < hi; i++) {
      const item = this.drawQueue[i];
      if (!item.wireframe) continue;
      if (!wireInitialized) {
        if (scissorDirty) {
          pass.setScissorRect(0, 0, Math.max(1, Math.round(resetW)), Math.max(1, Math.round(resetH)));
          scissorDirty = false;
          lastScissor = undefined;
        }
        pass.setPipeline(this.getWireframePipeline(targetFormat));
        wireInitialized = true;
      }
      this.dynOffsetScratch[0] = offsets[i];
      pass.setBindGroup(0, this.uniformPool.bindGroup, this.dynOffsetScratch);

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

    if (scissorDirty && resetW > 0 && resetH > 0) {
      pass.setScissorRect(0, 0, Math.max(1, Math.round(resetW)), Math.max(1, Math.round(resetH)));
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
   * Flush all queued uniforms and transient geometry to the GPU and record all queued Slug draw
   * calls into an active `GPURenderPassEncoder`. Compatible with any external WebGPU engine's pass!
   */
  renderIntoPass(pass: GPURenderPassEncoder, options: RenderPassOptions = {}): OpenSlugFrameStats {
    this.flushFrame();
    return this.renderRange(pass, 0, this.drawQueue.length, options);
  }

  /**
   * Convenience standalone render pass wrapper for a canvas context (`clear` + `renderIntoPass` + `submit`).
   */
  renderToCanvas(
    context: GPUCanvasContext,
    clearColor: ColorRGBA = { r: 0.96, g: 0.96, b: 0.97, a: 1 }
  ): OpenSlugFrameStats {
    const tex = context.getCurrentTexture();
    const view = this.format !== tex.format ? tex.createView({ format: this.format }) : tex.createView();
    const encoder = this.device.createCommandEncoder({ label: 'OpenSlug:frame' });
    this.flushFrame();

    const canBackdrop =
      this.weightMode === 'backdrop' &&
      typeof GPUTextureUsage !== 'undefined' &&
      (tex.usage & GPUTextureUsage.COPY_SRC) !== 0 &&
      this.drawQueue.some((item) => (item.shaderFlags & ShaderFlags.Weight) !== 0);

    if (!canBackdrop) {
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view, clearValue: clearColor, loadOp: 'clear', storeOp: 'store' }],
      });
      const stats = this.renderRange(pass, 0, this.drawQueue.length);
      pass.end();
      this.device.queue.submit([encoder.finish()]);
      return stats;
    }

    if (!this.canvasBackdrop) this.canvasBackdrop = new OpenSlugBackdrop(this.device);
    const t0 = performance.now();
    let totalDraws = 0, totalTris = 0, totalVerts = 0;
    let cleared = false;
    let i = 0;
    const n = this.drawQueue.length;
    while (i < n) {
      const start = i;
      const weighted = (this.drawQueue[i].shaderFlags & ShaderFlags.Weight) !== 0;
      while (i < n && ((this.drawQueue[i].shaderFlags & ShaderFlags.Weight) !== 0) === weighted) i++;

      let backdropView: GPUTextureView | undefined;
      if (weighted) {
        if (!cleared) {
          // Clear first so the backdrop snapshot reflects the actual clearColor.
          const clrPass = encoder.beginRenderPass({
            colorAttachments: [{ view, clearValue: clearColor, loadOp: 'clear', storeOp: 'store' }],
          });
          clrPass.end();
          cleared = true;
        }
        backdropView = this.canvasBackdrop.copyRegion(encoder, tex, 0, 0, tex.width, tex.height, this.format);
      }

      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view,
            clearValue: cleared ? undefined : clearColor,
            loadOp: cleared ? 'load' : 'clear',
            storeOp: 'store',
          },
        ],
      });
      cleared = true;
      const s = this.renderRange(pass, start, i, backdropView ? { backdrop: backdropView } : {});
      pass.end();
      totalDraws += s.drawCalls;
      totalTris += s.triangles;
      totalVerts += s.vertices;
    }

    this.device.queue.submit([encoder.finish()]);
    this.lastStats = {
      drawCalls: totalDraws,
      triangles: totalTris,
      vertices: totalVerts,
      pipelinesCached: this.pipelines.size,
      cpuSubmitMs: performance.now() - t0,
      coalescedDraws: this.coalescedDraws,
    };
    return this.lastStats;
  }

  getStats(): OpenSlugFrameStats {
    return this.lastStats;
  }

  destroy(): void {
    this.canvasBackdrop?.destroy();
    this.canvasBackdrop = null;
    this.uniformPool.destroy();
    this.transientPool.destroy();
    this.pipelines.clear();
    this.defaultPipelines.fill(undefined);
    this.wirePipelines.clear();
  }
}
