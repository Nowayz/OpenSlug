import { describe, it, expect } from 'vitest';
import {
  OpenSlugRenderer,
  OPENSLUG_WGSL,
  ShaderFlags,
  configureSlugCanvas,
  resolveSRGBFormat,
  srgbChannelToLinear,
  srgbToLinearColor,
  mat4Identity,
  SLUG_VERTEX_STRIDE,
} from '../src/index';

function makeMockDevice() {
  const pipelines: Array<any> = [];
  const device: any = {
    createShaderModule: (d: any) => ({ ...d }),
    createBindGroupLayout: (d: any) => ({ ...d }),
    createPipelineLayout: (d: any) => ({ ...d }),
    createBuffer: (d: any) => ({ ...d, destroy() {} }),
    createBindGroup: (d: any) => ({ ...d }),
    createRenderPipeline: (desc: any) => {
      const pipe = { desc };
      pipelines.push(desc);
      return pipe;
    },
    queue: {
      writeBuffer() {},
      submit() {},
    },
  };
  return { device: device as GPUDevice, pipelines };
}

describe('sRGB canvas configuration, color conversion, and adaptive optical weight', () => {
  it('converts sRGB channels and RGBA colors to linear light accurately', () => {
    expect(srgbChannelToLinear(0)).toBe(0);
    expect(srgbChannelToLinear(1)).toBeCloseTo(1, 6);
    expect(srgbChannelToLinear(0.04045)).toBeCloseTo(0.04045 / 12.92, 6);
    expect(srgbChannelToLinear(0.5)).toBeCloseTo(0.214041, 5);

    const lin = srgbToLinearColor({ r: 0.17, g: 0.5, b: 1, a: 0.75 });
    expect(lin.r).toBeCloseTo(Math.pow((0.17 + 0.055) / 1.055, 2.4), 6);
    expect(lin.g).toBeCloseTo(0.214041, 5);
    expect(lin.b).toBeCloseTo(1, 6);
    expect(lin.a).toBe(0.75);
  });

  it('resolves -srgb texture view formats for 8-bit swapchain formats', () => {
    expect(resolveSRGBFormat('bgra8unorm')).toBe('bgra8unorm-srgb');
    expect(resolveSRGBFormat('rgba8unorm')).toBe('rgba8unorm-srgb');
    expect(resolveSRGBFormat('bgra8unorm-srgb')).toBe('bgra8unorm-srgb');
    expect(resolveSRGBFormat('rgba16float')).toBe('rgba16float');
  });

  it('configures GPUCanvasContext with -srgb viewFormats and falls back cleanly on error', () => {
    const calls: any[] = [];
    const ctx: any = { configure: (cfg: any) => calls.push(cfg) };
    const { device } = makeMockDevice();

    const res = configureSlugCanvas(ctx, device, {
      format: 'bgra8unorm',
      alphaMode: 'premultiplied',
    });
    expect(res.baseFormat).toBe('bgra8unorm');
    expect(res.format).toBe('bgra8unorm-srgb');
    expect(res.isSRGB).toBe(true);
    expect(res.viewFormats).toEqual(['bgra8unorm-srgb']);
    expect(res.alphaMode).toBe('premultiplied');
    expect(calls[0]).toMatchObject({
      device,
      format: 'bgra8unorm',
      viewFormats: ['bgra8unorm-srgb'],
      alphaMode: 'premultiplied',
    });

    // Fallback when viewFormats throws
    const fallbackCalls: any[] = [];
    const strictCtx: any = {
      configure: (cfg: any) => {
        fallbackCalls.push(cfg);
        if (cfg.viewFormats) throw new Error('viewFormats unsupported');
      },
    };
    const fb = configureSlugCanvas(strictCtx, device, { format: 'rgba8unorm' });
    expect(fb.format).toBe('rgba8unorm');
    expect(fb.isSRGB).toBe(false);
    expect(fb.viewFormats).toEqual([]);
    expect(fallbackCalls.length).toBe(2);

    // Opt-out via preferSRGB: false
    const optOutCalls: any[] = [];
    const optOut = configureSlugCanvas({ configure: (c: any) => optOutCalls.push(c) } as any, device, {
      format: 'bgra8unorm',
      preferSRGB: false,
    });
    expect(optOut.format).toBe('bgra8unorm');
    expect(optOut.isSRGB).toBe(false);
    expect(optOutCalls[0].viewFormats).toBeUndefined();
  });

  it('exposes ADAPTIVE_WEIGHT override in OPENSLUG_WGSL and specializes pipelines per weightMode', () => {
    expect(OPENSLUG_WGSL).toContain('override ADAPTIVE_WEIGHT: bool = false;');
    expect(OPENSLUG_WGSL).toContain('fn apply_adaptive_weight(');

    const g = globalThis as any;
    const prevStage = g.GPUShaderStage;
    const prevBuf = g.GPUBufferUsage;
    g.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
    g.GPUBufferUsage = { UNIFORM: 0x40, VERTEX: 0x20, INDEX: 0x10, COPY_DST: 0x08 };
    try {
      const { device, pipelines } = makeMockDevice();
      const renderer = new OpenSlugRenderer(device, {
        format: 'bgra8unorm-srgb',
        weightMode: 'adaptive',
      });
      expect(renderer.linearVertexColor).toBe(true);
      expect(renderer.weightMode).toBe('adaptive');

      const dummyTextures: any = { bindGroup: {} };
      const verts = new Uint8Array(SLUG_VERTEX_STRIDE * 3);
      const idx = new Uint32Array([0, 1, 2]);
      const pass: any = {
        setPipeline() {},
        setBindGroup() {},
        setVertexBuffer() {},
        setIndexBuffer() {},
        drawIndexed() {},
        setScissorRect() {},
      };

      renderer.beginFrame();
      renderer.drawSubMesh(dummyTextures, verts, 0, 3, idx, 0, 3, {
        mvp: mat4Identity(),
        viewportWidth: 800,
        viewportHeight: 600,
        shaderFlags: ShaderFlags.Weight | ShaderFlags.Super,
      });
      renderer.flushFrame();

      // Default pass uses renderer.weightMode ('adaptive')
      renderer.renderRange(pass, 0, 1);
      expect(pipelines.length).toBe(1);
      expect(pipelines[0].fragment.constants).toMatchObject({
        ENABLE_WEIGHT: 1,
        ADAPTIVE_WEIGHT: 1,
        ENABLE_SUPER: 1,
        LINEAR_VERTEX_COLOR: 1,
      });

      // Per-pass override to 'uniform' compiles and caches a separate pipeline
      renderer.renderRange(pass, 0, 1, { weightMode: 'uniform' });
      expect(pipelines.length).toBe(2);
      expect(pipelines[1].fragment.constants).toMatchObject({
        ENABLE_WEIGHT: 1,
        ADAPTIVE_WEIGHT: 0,
        ENABLE_SUPER: 1,
        LINEAR_VERTEX_COLOR: 1,
      });

      // Re-rendering with 'adaptive' hits cache (zero extra pipeline compilations)
      renderer.renderRange(pass, 0, 1, { weightMode: 'adaptive' });
      expect(pipelines.length).toBe(2);
      renderer.destroy();
    } finally {
      g.GPUShaderStage = prevStage;
      g.GPUBufferUsage = prevBuf;
    }
  });
});
