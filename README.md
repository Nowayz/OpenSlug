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
9. **Per-Pixel Backdrop-Aware Perceptual Linear Blending (`weightMode: 'backdrop'`, `OpenSlugBackdrop`):** `configureSlugCanvas()` configures `*-srgb` view formats with `COPY_SRC` so coverage blends in linear light; `fs_main_backdrop` reads the linearized destination surface per fragment and applies a closed-form perceptual lightness match ($\tilde{c} = c + c(1-c)\max(\sqrt{Y_B}-\sqrt{Y_F},0)/(\sqrt{Y_B}+\sqrt{Y_F}+\epsilon)$) across arbitrary foreground/background colour pairs (falling back smoothly to single-pass `'adaptive'` weighting when no backdrop view is supplied).

## Full Library Capabilities

- **`.slug` v7.6 Binary Loader (`parseSlugFont`, `parseSlugAlbum`, `parseSlugFile`):** Built-in Terathon LZ77 decompressor (`COMP`), full Unicode charmaps, kerning, COLR/CPAL color emoji layers, ZWJ & skin-tone sequence tables, OpenType stylistic/figure/case alternates, base/mark diacritic anchors, linear/radial gradients, even-odd fill, and direct `SLUG_STROKE` meshes.
- **`.osf` (OpenSlug Format v1) Lossless Realtime Delivery Codec (`encodeOsf`, `decodeOsf`, `parseSlugOrOsf`):** Draco-inspired lossless container (~4.4× smaller than `.slug`, ~2.5× smaller than `.slug.gz`) combining band-texture elimination with fast on-the-fly band reconstruction, bit-exact predictive curve coding, SoA metadata transposition, and zero-dependency native `DecompressionStream('deflate-raw')`.
- **Ahead-of-Time `.slug` v7.6 Compilers & CLIs (`openslug-font`, `openslug-icon`):** Zero-dependency clean-room compilers producing binary-compatible `.slug` v7.6 font (`'fnt\0'`) and album/icon (`'alb\0'`) files verified directly against Terathon's `SlugVulkan.exe` runtime:
  - **`openslug-font` (`compileFontToSlug`):** Compiles TrueType (`.ttf`), OpenType CFF (`.otf` Type 2 CharStrings with exact inflection/curvature cubic→quadratic conversion), and TrueType Collections (`.ttc`) with full `GPOS` (`kern`/`vkrn`/`mark`/`mkmk`), `GSUB` (alternates, `ccmp` decompositions, ligatures, contextual lookahead/backtrack rules), `GDEF`/synthesized ligature carets, `COLR` v0 + `CPAL` v0/v1, live-glyph compaction, 3–6-gon hulls, `-outline`, `-contours`, and `'COMP'` LZ77 compression.
  - **`openslug-icon` (`compileSvgToSlug`):** Compiles single or multi-SVG documents in both Icon mode (`SLUG_MULTICOLOR` consecutive color merging with linear-RGB band headers) and Album/Picture mode (`-pict`, `[0, 1]` normalization, `SLUG_LINEAR`, `SLUG_EVENODD`, linear & radial gradients, direct-stroke ribbon meshes with Gauss-Legendre dashing, and `'HLF4'`/`'FLT4'` `-float`).
- **Runtime TrueType/OpenType & SVG Builders (`compileTTFFont`, `OpenSlugVectorBuilder`):** Browser-side compilers for dynamic vector paths, strokes, gradients, and on-the-fly font uploads.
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

// 1. Initialize WebGPU + OpenSlugRenderer (linear-light sRGB + per-pixel backdrop-aware perceptual weight)
const { renderer, context } = await OpenSlugRenderer.createWithCanvas(canvas, {
  preferSRGB: true,
  weightMode: 'backdrop',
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

## Ahead-of-Time CLI Compilers (`openslug-font` & `openslug-icon`)

Build the standalone zero-dependency Node CLIs once with `npm run build:cli`:

```bash
# Compile a TrueType (.ttf) or OpenType CFF (.otf) font to a .slug v7.6 or compact .osf binary
node dist-cli/openslug-font.mjs path/to/Font.otf -o font.slug -poly-vertex-count 6 -outline 0.04 -round -contours
node dist-cli/openslug-font.mjs path/to/Font.otf -o font.osf -poly-vertex-count 6

# Compile an SVG icon (SLUG_MULTICOLOR icon mode) or compact .osf album (-pict)
node dist-cli/openslug-icon.mjs icon.svg -o icon.slug
node dist-cli/openslug-icon.mjs diagram1.svg diagram2.svg -pict -float -o album.osf

# Transcode existing .slug files into compact lossless .osf binaries
node scripts/pack-osf.mjs input.slug output.osf
```

## Scripts

```bash
npm install
npm run dev          # Launch interactive 14-page WebGPU showcase
npm run test         # Run automated Vitest test suite (parsers, .osf codec, layout, shaders, CLIs)
npm run typecheck    # Strict TypeScript type checking
npm run build        # Build showcase + verify types
npm run build:pages  # Build static GitHub Pages bundle into dist-pages/
npm run build:lib    # Compile standalone browser library dist/ + .d.ts declarations
npm run build:cli    # Bundle standalone dist-cli/openslug-font.mjs & openslug-icon.mjs CLIs
npm run pack:osf     # Pack demo .slug assets into compact lossless .osf binaries
```

## Credits & License

OpenSlug implements the **Slug** font and vector graphics rendering algorithm created by **Eric Lengyel** (Terathon Software) and dedicated to the public domain in March 2026, with WGSL shaders adapted from the MIT/Apache-2.0 reference shaders (`EricLengyel/Slug`). OpenSlug itself is released under the MIT License.
