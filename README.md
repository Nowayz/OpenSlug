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

## Implementation Best Practices (GUI Toolkits & High-Density Apps)

Static scenes and documents can upload retained `OpenSlugTextObject` / `OpenSlugGPUMesh` buffers once and draw them with `drawText` / `drawMesh`. Interactive GUI toolkits, editors, and dashboards with hundreds of controls per frame get the best results by pairing `OpenSlugRenderer`'s `drawSubMesh()` + `TransientGeometryPool` with the following patterns (battle-tested in [gwen-webgpu](https://github.com/Nowayz/gwen-webgpu), cutting complex UI frames from ~200 draw calls down to 2–14):

### 1. Spatial Layer Batching (Avoid Tree-Order Ping-Pong)

Controls naturally emit geometry in tree order (`shape → font → shape → font`). Because `OpenSlugRenderer.drawSubMesh()` only coalesces *consecutive* spans sharing `(textures, shaderFlags, scissorRect, mvp)`, naive tree order breaks batching on every widget and burns hundreds of dynamic uniform slots and bind-group switches.

- **Keep tight device-pixel batch bounds during recording:** Only merge consecutive same-key draws at record time when they are adjacent on the same line or stacked without creating a hollow bounding box (merging distant labels at opposite corners of the screen would create a false overlap barrier across everything between them).
- **Schedule into minimal painter's-order layers before `drawSubMesh()`:** Assign each recorded batch a state key `(textures, shaderFlags, scissorRect)` and pad OpenSlug bounding boxes by **1 device pixel** on each side to account for `slug_dilate` half-pixel vertex dilation. Place each batch into the earliest depth layer `L` where:
  - every earlier overlapping batch with a *different* key lies in `< L`, and
  - every earlier overlapping batch with the *same* key lies in `≤ L`.
- **Emit by `(layer, key)` bin in ascending emission order:** Within each layer, same-key batches preserve exact original order and distinct keys are provably disjoint in screen space—so you can also order bins to match the previous/next layer's boundary key and coalesce across layers. Feed each bin consecutively to `drawSubMesh(..., coalesce = true)` so `TransientGeometryPool` packs them into a **single `drawIndexed` call** per distinct `(layer, texture, flags, scissor)`.
- **Respect pass & external-pipeline barriers:** Pass `coalesce = false` on the first `drawSubMesh()` after an interleaved external pipeline draw or at the start of a new `GPURenderPassEncoder` (such as an offscreen cache or backdrop pass) so `drawQueue` entries never span across pass boundaries.

```ts
// Typical frame flow for a batched UI renderer sharing a render pass with external pipelines:
slug.beginFrame();
for (const pass of scheduledPasses) {
  let prevWasSlug = false;
  for (const batch of pass.orderedBatches) {
    if (batch.kind !== 'slug') { prevWasSlug = false; continue; }
    batch.slugIdx = slug.drawSubMesh(
      batch.textures,
      vertsU8, batch.firstV, batch.vCount,
      indicesU32, batch.firstI, batch.iCount,
      { mvp: pass.mvp, viewportWidth: pass.w, viewportHeight: pass.h, shaderFlags: batch.flags, scissorRect: batch.scissor },
      batch.firstV,
      prevWasSlug // coalesces adjacent matching bins into one drawQueue entry
    );
    if (batch.slugIdx >= 0) prevWasSlug = true;
  }
}
slug.flushFrame(); // upload uniforms + transient geometry once for all passes
// Then inside each GPURenderPassEncoder, dispatch each contiguous Slug run in one call:
// slug.renderRange(passEncoder, startIdx, endIdx, { format, linearVertexColor, weightMode, backdrop });
```

### 2. Unify Vector UI Chrome into One Atlas & One Pipeline

- **Share one `SlugTextureAtlasBuilder('rgba32float')` for normalized UI shapes:** Cache normalized rounded rectangles, hollow borders, circles, rings, capsules, arcs, and short UI polylines/icons in one shared atlas (`maxBands: 16`, `polyVertexCount: 0`), uploading curve/band textures via `createTextures()` only when new shapes are compiled. Keep long animated polylines (plots, curves) in a separate small LRU cache of `OpenSlugVectorBuilder` `SLUG_STROKE` albums so per-frame curve updates never rebuild the static UI shape atlas.
- **Unify pipeline flags with `ShaderFlags.Linear`:** In `OPENSLUG_WGSL`, linear evaluation is gated per primitive (`let isLinear = ENABLE_LINEAR && ((in.glyph.w & 0x0100) != 0)`), and solid quads (`glyph.z == 0xFFFF`) return before checking `isLinear`. Setting `ShaderFlags.Linear` uniformly on all shape-atlas draws lets `SOLID_QUAD_SENTINEL` flat fills/1D gradients, curved rounded rects/circles, and all-line polygons share **one single pipeline and draw call** with zero visual difference.
- **Stitch closed contours bit-for-bit:** When building procedural shapes (`makeRectContour`, arcs, polygons), drop zero-length degenerate lines and snap `cur.p1 = prev.p3` exactly so floating-point trig rounding gaps never let horizontal/vertical winding rays slip through on exact symmetry axes.

### 3. Linear-Light sRGB & Minimal `OpenSlugBackdrop` Compositing

- **Configure `*-srgb` views with `COPY_SRC`:** Use `configureSlugCanvas(context, device, { preferSRGB: true })` (and when overlaying an external engine such as Three.js, wrap `context.configure` to preserve `viewFormats: [resolveSRGBFormat(baseFormat)]` and `GPUTextureUsage.COPY_SRC`). Pass `linearVertexColor: true` whenever rendering to an `*-srgb` target so vertex colors convert to linear in `vs_main` and geometric coverage blends in linear light without dark fringes or light-on-dark stem erosion.
- **Apply `ShaderFlags.Weight` only to monochrome text:** Keep `ShaderFlags.Weight` off for UI shapes, borders, drop shadows, and multicolor emoji.
- **Minimize backdrop copies with tight regions:** With `weightMode: 'backdrop'`, split each scheduled layer into non-weighted background bins and weighted text bins. Merge consecutive non-weighted layers into a single render pass, take **one** `OpenSlugBackdrop.copyRegion(encoder, targetTex, rx0, ry0, rw, rh, format)` covering only the tight union bounding box of that layer's text (padded ~2 px), then draw all weighted text bins of that layer in one pass. A typical dashboard renders in 1–2 backdrop copies instead of copying per control.

### 4. Zero-Allocation Hot Paths, Clipping & Subtree Replay

- **Shape once in scale-independent em units:** Cache shaped glyph IDs and kerned em-space pen positions per font face (reusable across font sizes, UI scales, and DPRs), precompute scale-independent Y-down glyph miter dilation normals and triangulations once per glyph, and bisect clip bounds so long clipped text lines emit only visible glyphs.
- **Clip axis-aligned geometry on the CPU to avoid scissor splits:** For axis-aligned glyphs and shapes straddling a clip rect, clamp quad vertices and em coordinates on the CPU and zero the clipped edge's `pos.zw` dilation normal (`0` on clipped edges, `±1` on unclipped edges). This keeps clipped widgets in the exact same unscissored batch. Reserve hardware `scissorRect` only for rotated shapes/strokes that straddle a clip edge, and normalize full-viewport scissors to `undefined`.
- **Snap UI coordinates in device pixels:** Snap text baselines/origins, 1 px axis-aligned lines, and border thicknesses in physical device pixels (`scale * devicePixelRatio`) so fractional UI scales and DPRs keep borders and corners crisp with zero 1 px seams.
- **Double-buffer caller vertex/index streams for subtree replay:** Recording each control's `[firstV, vCount, firstI, iCount]` slice in a double-buffered 68-byte vertex / `uint32` index stream lets unchanged controls copy (and shift `x/y` in place by whole device pixels while scrolling or dragging) directly into the next frame before `drawSubMesh()`. Remember to bump a cache/replay generation whenever `ShaderFlags.Weight`, `ShaderFlags.Super`, target linearity, or shape-atlas textures change.
- **Deliver `.osf` v1 assets in production:** Transcode `.slug` fonts and albums into lossless `.osf` v1 (`openslug-font` / `openslug-icon` / `pack-osf.mjs`, ~4× smaller with bit-exact curves) and decode with `parseSlugOrOsf()`.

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
