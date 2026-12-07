import { describe, it, expect } from 'vitest';
import {
  OpenSlugRenderer,
  OpenSlugBackdrop,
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
  const bindGroups: Array<any> = [];
  const textures: Array<any> = [];
  const device: any = {
    createShaderModule: (d: any) => ({ ...d }),
    createBindGroupLayout: (d: any) => ({ ...d }),
    createPipelineLayout: (d: any) => ({ ...d }),
    createBuffer: (d: any) => ({ ...d, destroy() {} }),
    createBindGroup: (d: any) => {
      const bg = { ...d };
      bindGroups.push(bg);
      return bg;
    },
    createTexture: (d: any) => {
      const tex: any = {
        ...d,
        width: d.size[0],
        height: d.size[1],
        destroyed: false,
        createView: (vd?: any) => ({ tex, viewDesc: vd }),
        destroy() {
          this.destroyed = true;
        },
      };
      textures.push(tex);
      return tex;
    },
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
  return { device: device as GPUDevice, pipelines, bindGroups, textures };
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

  it('requests COPY_SRC usage in configureSlugCanvas when GPUTextureUsage is present and falls back if rejected', () => {
    const g = globalThis as any;
    const prevUsage = g.GPUTextureUsage;
    g.GPUTextureUsage = { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, RENDER_ATTACHMENT: 0x10 };
    try {
      const { device } = makeMockDevice();
      const calls: any[] = [];
      const res = configureSlugCanvas({ configure: (c: any) => calls.push(c) } as any, device, {
        format: 'bgra8unorm',
      });
      expect(res.format).toBe('bgra8unorm-srgb');
      expect(res.usage).toBe(0x11);
      expect(calls[0].usage).toBe(0x11);

      // Reject COPY_SRC -> falls back to RENDER_ATTACHMENT while keeping -srgb viewFormats
      const fbCalls: any[] = [];
      const fb = configureSlugCanvas(
        {
          configure: (c: any) => {
            fbCalls.push(c);
            if ((c.usage & 0x01) !== 0) throw new Error('COPY_SRC unsupported');
          },
        } as any,
        device,
        { format: 'bgra8unorm' }
      );
      expect(fb.format).toBe('bgra8unorm-srgb');
      expect(fb.usage).toBe(0x10);
      expect(fbCalls.length).toBe(2);
    } finally {
      g.GPUTextureUsage = prevUsage;
    }
  });

  it('manages OpenSlugBackdrop texture allocation, region clamping, and viewFormat', () => {
    const g = globalThis as any;
    const prevUsage = g.GPUTextureUsage;
    g.GPUTextureUsage = { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, RENDER_ATTACHMENT: 0x10 };
    try {
      const { device, textures } = makeMockDevice();
      const bd = new OpenSlugBackdrop(device);
      const copies: any[] = [];
      const encoder: any = {
        copyTextureToTexture: (src: any, dst: any, size: any) => copies.push({ src, dst, size }),
      };
      const srcTex: any = { width: 800, height: 600, format: 'bgra8unorm' };

      const v1 = bd.copyRegion(encoder, srcTex, -10, 20.2, 120.4, 50.1, 'bgra8unorm-srgb');
      expect(textures.length).toBe(1);
      expect(textures[0].format).toBe('bgra8unorm');
      expect(textures[0].viewFormats).toEqual(['bgra8unorm-srgb']);
      expect(textures[0].usage).toBe(0x02 | 0x04);
      expect((v1 as any).viewDesc).toEqual({ format: 'bgra8unorm-srgb' });
      expect(copies.length).toBe(1);
      expect(copies[0].src.origin).toEqual([0, 20]);
      expect(copies[0].dst.origin).toEqual([0, 20]);
      // x: -10 + 120.4 = 110.4 -> ceil 111; y: 20.2 + 50.1 = 70.3 -> ceil 71, 71 - 20 = 51
      expect(copies[0].size).toEqual([111, 51]);

      // Same dimensions/formats reuses texture without recreating
      const v2 = bd.copyRegion(encoder, srcTex, 750, 580, 100, 100, 'bgra8unorm-srgb');
      expect(v2).toBe(v1);
      expect(textures.length).toBe(1);
      expect(copies[1].src.origin).toEqual([750, 580]);
      expect(copies[1].size).toEqual([50, 20]);

      // Resize destroys previous texture and reallocates
      const resizedSrc: any = { width: 1024, height: 768, format: 'bgra8unorm' };
      const v3 = bd.copyRegion(encoder, resizedSrc, 0, 0, 10, 10, 'bgra8unorm-srgb');
      expect(v3).not.toBe(v1);
      expect(textures[0].destroyed).toBe(true);
      expect(textures.length).toBe(2);

      bd.destroy();
      expect(textures[1].destroyed).toBe(true);
    } finally {
      g.GPUTextureUsage = prevUsage;
    }
  });

  it('specializes fs_main_backdrop with Group 2 only for weighted draws when backdrop view is supplied', () => {
    expect(OPENSLUG_WGSL).toContain('fn apply_backdrop_weight(');
    expect(OPENSLUG_WGSL).toContain('fn fs_main_backdrop(');
    expect(OPENSLUG_WGSL).toContain('@group(2) @binding(0) var backdropTexture: texture_2d<f32>;');

    const g = globalThis as any;
    const prevStage = g.GPUShaderStage;
    const prevBuf = g.GPUBufferUsage;
    g.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
    g.GPUBufferUsage = { UNIFORM: 0x40, VERTEX: 0x20, INDEX: 0x10, COPY_DST: 0x08 };
    try {
      const { device, pipelines, bindGroups } = makeMockDevice();
      const renderer = new OpenSlugRenderer(device, {
        format: 'bgra8unorm-srgb',
        weightMode: 'backdrop',
      });
      const dummyTextures: any = { bindGroup: {} };
      const verts = new Uint8Array(SLUG_VERTEX_STRIDE * 3);
      const idx = new Uint32Array([0, 1, 2]);
      const boundGroups: Array<{ slot: number; bg: any }> = [];
      const pass: any = {
        setPipeline() {},
        setBindGroup(slot: number, bg: any) {
          boundGroups.push({ slot, bg });
        },
        setVertexBuffer() {},
        setIndexBuffer() {},
        drawIndexed() {},
        setScissorRect() {},
      };

      renderer.beginFrame();
      // Item 0: unweighted shape (must stay on fs_main, 2 bind groups)
      renderer.drawSubMesh(dummyTextures, verts, 0, 3, idx, 0, 3, {
        mvp: mat4Identity(),
        viewportWidth: 800,
        viewportHeight: 600,
        shaderFlags: ShaderFlags.None,
      }, 0, false);
      // Item 1: weighted glyph (uses fs_main_backdrop when backdrop view is supplied)
      renderer.drawSubMesh(dummyTextures, verts, 0, 3, idx, 0, 3, {
        mvp: mat4Identity(),
        viewportWidth: 800,
        viewportHeight: 600,
        shaderFlags: ShaderFlags.Weight | ShaderFlags.Super,
      }, 0, false);
      renderer.flushFrame();

      const fakeBackdropView: any = { id: 'bd-view-1' };
      const initialBgCount = bindGroups.length;
      renderer.renderRange(pass, 0, 2, { backdrop: fakeBackdropView });
      expect(pipelines.length).toBe(2);
      expect(pipelines[0].fragment.entryPoint).toBe('fs_main');
      expect(pipelines[0].layout.bindGroupLayouts.length).toBe(2);
      expect(pipelines[1].fragment.entryPoint).toBe('fs_main_backdrop');
      expect(pipelines[1].layout.bindGroupLayouts.length).toBe(3);
      expect(pipelines[1].fragment.constants).toMatchObject({
        ENABLE_WEIGHT: 1,
        ADAPTIVE_WEIGHT: 1,
        LINEAR_VERTEX_COLOR: 1,
      });
      // Group 2 bound exactly once for the weighted item
      expect(boundGroups.filter((b) => b.slot === 2).length).toBe(1);
      expect(bindGroups.length).toBe(initialBgCount + 1);

      // Re-rendering with same backdrop view reuses cached bind group and pipeline
      renderer.renderRange(pass, 1, 2, { backdrop: fakeBackdropView });
      expect(pipelines.length).toBe(2);
      expect(bindGroups.length).toBe(initialBgCount + 1);

      // Without backdrop view, falls back to fs_main with ADAPTIVE_WEIGHT = 1 (2 bind groups)
      renderer.renderRange(pass, 1, 2);
      expect(pipelines.length).toBe(3);
      expect(pipelines[2].fragment.entryPoint).toBe('fs_main');
      expect(pipelines[2].layout.bindGroupLayouts.length).toBe(2);
      expect(pipelines[2].fragment.constants).toMatchObject({
        ENABLE_WEIGHT: 1,
        ADAPTIVE_WEIGHT: 1,
      });

      renderer.destroy();
    } finally {
      g.GPUShaderStage = prevStage;
      g.GPUBufferUsage = prevBuf;
    }
  });
});
