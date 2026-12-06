# OpenSlug — GPU Vector Font & Graphics Renderer for WebGPU

**OpenSlug** is a zero-dependency TypeScript + WGSL reference implementation and full-featured WebGPU library for the public-domain **Slug** algorithm (created and dedicated to the public domain by Eric Lengyel in March 2026).

It renders resolution-independent vector typography, multicolor emoji, and complex vector graphics directly from quadratic Bézier curves on the GPU—with crisp analytic sub-pixel antialiasing at any zoom level or 3D perspective angle and zero pre-rasterized glyph atlases or SDF artifacts.

## Practical WebGPU Optimizations

Rather than a literal 1:1 Vulkan/D3D12 translation, OpenSlug adapts Slug specifically for WebGPU and browser platform constraints:

1. **WGSL Pipeline `override` Specialization (No 256 SPIR-V Binaries):** A single unified WGSL shader (`OPENSLUG_WGSL`) uses pipeline-overridable constants (`ENABLE_WEIGHT`, `ENABLE_SUPER`, `ENABLE_LINEAR`, `ENABLE_STROKE`, `ENABLE_GRADIENT`, `ENABLE_EVENODD`, `ENABLE_MULTICOLOR`, `COVERAGE_MODE`, `LINEAR_VERTEX_COLOR`). Pipelines are compiled lazily and cached per feature mask with zero runtime branching overhead.
2. **Zero Optional WebGPU Extensions Required:** Curve data (`rgba16float` or `rgba32float`) uses `sampleType: "unfilterable-float"` and band data (`rg16uint`) uses `sampleType: "uint"` via `textureLoad`—working natively across Chrome (Dawn), Firefox (wgpu), and Safari (Metal) without `float32-filterable` or `shader-f16`.
3. **256-Byte Dynamic Uniform Ring Buffer:** Replaces Vulkan push constants (`slug_matrix[4]`, `slug_viewport`) with a single dynamic-offset uniform buffer per frame (`hasDynamicOffset: true`), allowing hundreds of distinct 2D/3D text and album draws per frame with zero bind-group churn.
4. **Compact 68-Byte Vertices + Vertex-Stage sRGB→Linear:** Stores vertex colors in 4-byte `unorm8x4` (`pos + tex + jac + bnd + col = 68 bytes`), optionally converting sRGB to linear inside `vs_main` when rendering to `*-srgb` swapchains—preserving full 8-bit perceptual precision in dark tones without bloating vertices to 80 bytes.
5. **Tight Convex Bounding Polygons + Dynamic Half-Pixel Dilation:** Uses 3–6 vertex convex hulls with exact miter normals (`SlugDilate`), cutting fragment shader overdraw by 30–50% while guaranteeing zero clipped anti-aliased fringes at extreme 3D grazing angles.
6. **Single-Batch Analytic Decorations:** Underlines, strikethroughs, and highlights use a sentinel fast path (`glyph.z == 0xFFFF`) inside the exact same draw batch with analytic sub-pixel edge AA.
7. **Automatic 256-Byte Texture Row Padding & Strict WGSL Uniformity:** Handles `queue.writeTexture` row alignment automatically for narrow albums and computes `fwidth()` strictly in uniform control flow at fragment entry.
8. **WebGPU-Native Wireframe Visualization:** Lazily builds explicit edge `line-list` index buffers (since WebGPU omits `polygonMode: 'line'`).

## Full Library Capabilities

- **`.slug` v7.6 Binary Loader (`parseSlugFont`, `parseSlugAlbum`, `parseSlugFile`):** Built-in Terathon LZ77 decompressor (`COMP`), full Unicode charmaps, kerning, COLR/CPAL color emoji layers, ZWJ & skin-tone sequence tables, OpenType stylistic/figure/case alternates, base/mark diacritic anchors, linear/radial gradients, even-odd fill, and direct `SLUG_STROKE` meshes.
- **Runtime TrueType (`.ttf`) Compiler (`compileTTFFont`):** Zero-dependency browser-side SFNT parser (`glyf`, `loca`, `cmap` 4/12, `hmtx`, `OS/2`, `post`, `name`, `kern`) compiling fonts directly to Slug curve & band textures on the fly.
- **Runtime SVG Path & Stroke Builder (`OpenSlugVectorBuilder`):** Full SVG path parser (`M/L/H/V/C/S/Q/T/A/Z`), adaptive cubic→quadratic subdivision, geometric stroke tessellator (`flat`/`square`/`round`/`triangle` caps, `miter`/`bevel`/`round` joins, arbitrary dashing), linear & radial gradients, and nonzero/even-odd fills.
- **Rich-Text & BiDi Layout Engine (`layoutText`):** Full Slug `{#...}` markup tags, multi-font fallback chains, word wrap, alignment/justification, Arabic contextual cursive joining, BiDi visual reordering, cap-height pixel alignment, drop shadows, geometric outlines, and per-glyph transform callbacks.

## Quick Start

```ts
import {
  OpenSlugRenderer,
  parseSlugFont,
  compileTTFFont,
  OpenSlugVectorBuilder,
  mat4Ortho,
  ShaderFlags,
} from 'openslug';

// 1. Initialize WebGPU + OpenSlugRenderer
const { renderer, context } = await OpenSlugRenderer.createWithCanvas(canvas, {
  preferSRGB: true,
});

// 2. Load a precompiled .slug font OR compile any .ttf font at runtime
const slugFont = parseSlugFont(await (await fetch('/fonts/arial.slug')).arrayBuffer());
// const ttfFont = compileTTFFont(await (await fetch('/fonts/Inter.ttf')).arrayBuffer());

// 3. Layout rich text and upload to GPU once
const textObj = renderer.createText(
  slugFont,
  "{#size(36);color(30,100,220)}Hello OpenSlug!{#color(20,20,24)}\n{#size(18)}Crisp {#under(true)}WebGPU{#under(false)} Bézier text.",
  { maxWidth: 600, align: 'left' }
);

// 4. Render every frame (standalone or inside your own GPURenderPassEncoder via renderer.renderIntoPass(pass))
function frame() {
  const mvp = mat4Ortho(-400, 400, -300, 300);
  renderer.beginFrame();
  renderer.drawText(textObj, {
    mvp,
    viewportWidth: canvas.width,
    viewportHeight: canvas.height,
    shaderFlags: ShaderFlags.Weight,
  });
  renderer.renderToCanvas(context);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
```

## Scripts

```bash
npm install
npm run dev        # Launch interactive 13-page WebGPU SlugDemo showcase
npm run test       # Run automated Vitest test suite (validates all 28 .slug assets + compilers)
npm run typecheck  # Strict TypeScript type checking
npm run build      # Build showcase + verify types
npm run build:lib  # Compile standalone library dist/ + .d.ts declarations
```

## Credits & License

OpenSlug implements the **Slug** font and vector graphics rendering algorithm created by **Eric Lengyel** (Terathon Software) and dedicated to the public domain in March 2026, with WGSL shaders adapted from the MIT/Apache-2.0 reference shaders (`EricLengyel/Slug`). OpenSlug itself is released under the MIT License.
