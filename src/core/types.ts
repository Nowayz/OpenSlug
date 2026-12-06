/**
 * Core types, enums, and binary asset structures for OpenSlug WebGPU.
 */

export const SLUG_LOG_BAND_TEXTURE_WIDTH = 12;
export const SLUG_BAND_TEXTURE_WIDTH = 1 << SLUG_LOG_BAND_TEXTURE_WIDTH; // 4096

/**
 * Fragment shader specialization flags (bitmask matching Slug 7.6 shader indices).
 * In OpenSlug for WebGPU these map cleanly to WGSL pipeline `override` constants
 * instead of 256 precompiled SPIR-V binaries.
 */
export const enum ShaderFlags {
  None = 0,
  /** Bit 0: Optical weight boost (`coverage = sqrt(coverage)`). */
  Weight = 1 << 0,
  /** Bit 1: Adaptive supersampling (up to 4x4 samples when < 16 px/em). */
  Super = 1 << 1,
  /** Bit 2: Fast linear-segment polygon path (`glyphFlags & 0x0100`). */
  Linear = 1 << 2,
  /** Bit 3: Direct-curve stroke path (`(glyphFlags >> 9) & 0x07`). */
  Stroke = 1 << 3,
  /** Bit 4: Per-shape linear & radial gradients (`(glyphFlags >> 13)`). */
  Gradient = 1 << 4,
  /** Bit 5: Even-odd fill rule (`glyphFlags & 0x1000`). */
  EvenOdd = 1 << 5,
  /** Bit 6: In-shader multi-layer color compositing. */
  Multicolor = 1 << 6,
  /** Bit 7: Premultiplied coverage output (`rgb * a, a * vertexAlpha`). */
  Premultiplied = 1 << 7,
  /** Bits 6+7: Inverse coverage output for MIN-blend knockout/darkening. */
  InverseCoverage = (1 << 6) | (1 << 7),
}

/**
 * Per-glyph / per-shape flags packed into the upper 16 bits of vertex attribute `tex.w`.
 */
export const enum GlyphShaderFlags {
  None = 0,
  /** All curves are straight lines (uses fast linear-edge solver). */
  Linear = 0x0100,
  /** Direct curve count mask (bits 9..11, 1..7 sequential curves in curveTexture). */
  StrokeCountMask = 0x0e00,
  StrokeCountShift = 9,
  /** Use even-odd fill rule instead of nonzero winding rule. */
  EvenOdd = 0x1000,
  /** Gradient type shift (bits 13..15: 0 = none, 1 = linear, 2 = radial). */
  GradientShift = 13,
  GradientLinear = 1 << 13,
  GradientRadial = 2 << 13,
}

/**
 * OpenType / Slug typographic feature bit flags (matching `.slug` v7.6 alternate & sequence tables).
 */
export const enum TextFeatureFlags {
  None = 0,
  Kerning = 1 << 0,
  Ligatures = 1 << 1,
  CombiningMarks = 1 << 2,
  SmallCaps = 1 << 3,
  CapsToSmallCaps = 1 << 4,
  CaseSensitive = 1 << 5,
  OldStyleFigures = 1 << 6,
  ProportionalFigures = 1 << 7,
  TabularFigures = 1 << 8,
  LiningFigures = 1 << 9,
  Superscript = 1 << 10,
  Subscript = 1 << 11,
  Ordinals = 1 << 12,
  Fractions = 1 << 13,
  SlashedZero = 1 << 14,
  Titling = 1 << 15,
  Historical = 1 << 16,
  Unicase = 1 << 17,
  Bidi = 1 << 18,
  CursiveJoining = 1 << 19,
  /** Dotless i/j alternate (`dtls`, mask `0x0400`). */
  Dotless = 1 << 20,
  /** Hyphen-minus alternate (`hmin`, mask `0x0100`). */
  HyphenMinus = 1 << 21,
  /** Canonical glyph decomposition (`decomp`, `font + 0x28` / `glyph + 0x54`). */
  Decomposition = 1 << 22,
  /** Right-to-left glyph mirroring (`rtlm`, mask `0x4000`, active on RTL runs). */
  RtlMirror = 1 << 23,
  /** Vertical layout rotated glyph forms (`vert`, mask `0x08000000`). */
  VerticalForms = 1 << 24,
  /** Multi-layer COLR/CPAL color glyph rendering (`lay`). */
  ColorLayers = 1 << 25,
  /** Required ligatures (`rlig`, seq bit `0x04`). */
  RequiredLigatures = 1 << 26,
  /** Discretionary ligatures (`dlig`, seq bit `0x08`). */
  DiscretionaryLigatures = 1 << 27,
  /** Historical ligatures (`hlig`, seq bit `0x10`). */
  HistoricalLigatures = 1 << 28,
  /** Required glyph composition/decomposition sequences (`comp`/`ccmp`, seq bit `0x01`). */
  Composition = 1 << 29,
  Default =
    Kerning |
    Ligatures |
    RequiredLigatures |
    Composition |
    CombiningMarks |
    Bidi |
    CursiveJoining |
    Decomposition |
    RtlMirror |
    ColorLayers,
}

export type CurveTextureFormat = 'rgba16float' | 'rgba32float';

export interface Vec2 {
  x: number;
  y: number;
}

export interface BoundingBox {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

export interface ColorRGBA {
  r: number; // 0..1
  g: number; // 0..1
  b: number; // 0..1
  a: number; // 0..1
}

export interface Affine2D {
  m00: number;
  m01: number;
  m10: number;
  m11: number;
  tx: number;
  ty: number;
}

/**
 * Quadratic Bézier curve defined by control points p1, p2, p3.
 * Straight lines are encoded with p2 == p3 (or p2 == midpoint) per Slug convention.
 */
export interface QuadraticCurve {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  x3: number;
  y3: number;
  isLine?: boolean;
}

/**
 * A closed contour composed of connected quadratic Bézier curves.
 */
export interface Contour {
  curves: QuadraticCurve[];
}

export interface GradientSpec {
  kind: 'linear' | 'radial';
  /** Linear: (x0, y0) -> (x1, y1); Radial: center (x0, y0), radius r */
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  radius?: number;
  color1: ColorRGBA;
  color2: ColorRGBA;
  /** True if color1/color2 are already in linear RGB; false (default) converts sRGB -> linear matching slugicon.exe. */
  linearColors?: boolean;
}

export type StrokeCap = 'flat' | 'square' | 'round' | 'triangle';
export type StrokeJoin = 'miter' | 'bevel' | 'round';

export interface StrokeStyle {
  width: number;
  cap?: StrokeCap;
  join?: StrokeJoin;
  miterLimit?: number;
  dashArray?: number[];
  dashOffset?: number;
  /** Emit pre-baked SLUG_STROKE direct-stroke ribbon mesh (default: true for solid strokes, matching slugicon.exe). */
  useDirectStroke?: boolean;
}

/**
 * Packed curve and band textures ready for WebGPU upload.
 */
export interface SlugTextureData {
  curveFormat: CurveTextureFormat;
  curveWidth: number;
  curveHeight: number;
  /** Raw bytes: Uint16Array (rgba16float) or Float32Array (rgba32float). */
  curveData: Uint16Array | Float32Array;
  bandWidth: number;
  bandHeight: number;
  /** Raw rg16uint bytes as Uint16Array (2 u16s per texel). */
  bandData: Uint16Array;
}

/**
 * Shared geometric shape descriptor used by both Font glyphs and Album shapes.
 */
export interface SlugShapeData {
  bounds: BoundingBox;
  /** Band texture coordinates (x, y). */
  bandLocX: number;
  bandLocY: number;
  /** Number of horizontal/vertical bands (shader uses bandMax = count - 1). */
  bandCountX: number;
  bandCountY: number;
  bandScaleX: number;
  bandScaleY: number;
  /** Pre-packed shader flags (Linear, EvenOdd, GradientLinear/Radial). */
  shaderFlags: number;
  /** Optional tight CCW convex bounding polygon vertices (3..6 points). Empty = use bounds rect. */
  polygon: Float32Array; // interleaved [x0, y0, x1, y1, ...]
  /** Optimal Terathon triangulation pattern code (0..15, matching `0x140073500` table). */
  polygonTriangulation?: number;
  /** Em-space curve origin offset (`glyph + 0x40, +0x44` in `.slug` fonts for fp16 curve precision). */
  emOriginX?: number;
  emOriginY?: number;
  /** True when this icon shape uses in-shader `SLUG_MULTICOLOR` (`shapeFlags & 0x0002`, header at `colorBandLocX/Y`). */
  isMulticolor?: boolean;
  /** Multicolor icon header location in bandTexture (`shape + 0x44, +0x46`). */
  colorBandLocX?: number;
  colorBandLocY?: number;
  /** Optional raw contour RLE table info (`glyph + 0x20, +0x24`, present when compiled with `-contours`). */
  contourCurveCount?: number;
  contourStartWord?: number;
}

export interface SlugColorLayer {
  glyphIndex: number;
  /** Packed RGBA8 (r in LSB, a in MSB, matching .slug ABGR u32 byte layout [r, g, b, a]). */
  color: ColorRGBA;
}

export interface SlugKernPair {
  rightGlyph: number;
  kerning: number;
}

export interface SlugAnchor {
  anchorClass: number;
  x: number;
  y: number;
}

export interface SlugAlternate {
  featureMask: number;
  glyphIndex: number;
}

export interface SlugSequenceRule {
  /** Sequence feature flag (`comp=0x1, slig=0x2, rlig=0x4, dlig=0x8, hlig=0x10, afrc=0x100`). */
  featureFlag: number;
  /** Following glyph indices (after the triggering first glyph; bit 31 = glyph class offset in `font + 0x20`). */
  matchGlyphs: number[];
  /** Preceding backtrack glyph indices (matched backwards before the triggering glyph; bit 31 = class offset). */
  backtrackGlyphs: number[];
  /** Trailing lookahead glyph indices (matched after `matchGlyphs`; bit 31 = class offset). */
  lookaheadGlyphs: number[];
  /** `0` = consume `1 + matchGlyphs.length` glyphs; `1` = contextual single-glyph replace (consume only triggering glyph). */
  actionCode: number;
  /** Output replacement glyph indices. */
  outputGlyphs: number[];
}

export interface SlugGlyphData extends SlugShapeData {
  glyphIndex: number;
  advanceWidth: number;
  verticalAdvance: number;
  leftSideBearing: number;
  /** Vertical origin Y in em units (`glyph + 0x50` in `.slug` v7.6; also mirrored to `topSideBearing`). */
  verticalOriginY: number;
  topSideBearing: number;
  /** Multi-layer color emoji / COLR layers (empty for monochrome glyphs). */
  colorLayers?: SlugColorLayer[];
  /** Canonical decomposition slice (`glyph + 0x54` -> `font + 0x28`). */
  decompStart?: number;
  decompCount?: number;
  /** Sorted horizontal kerning pairs where this glyph is on the left (`glyph + 0x64`). */
  kernStart: number;
  kernCount: number;
  /** Sorted vertical kerning pairs where this glyph is on top (`glyph + 0x68`). */
  vkernStart?: number;
  vkernCount?: number;
  /** Base & mark attachment anchors (`glyph + 0x5C, +0x60`). */
  baseAnchorStart: number;
  baseAnchorCount: number;
  markAnchorStart: number;
  markAnchorCount: number;
  /** Sequence / ligature / ZWJ rules triggered by this glyph (`glyph + 0x6C`). */
  sequenceStartWord: number;
  sequenceCount: number;
  /** OpenType stylistic/case/figure/contextual alternate entries (`glyph + 0x70`). */
  alternateStart: number;
  alternateCount: number;
  /** Ligature caret split positions (`glyph + 0x74` -> `font + 0x48`). */
  caretStart?: number;
  caretCount?: number;
}

export interface SlugFontMetrics {
  familyName: string;
  styleName: string;
  ascent: number;
  descent: number;
  lineGap: number;
  typoAscent: number;
  typoDescent: number;
  typoLineGap: number;
  capHeight: number;
  exHeight: number;
  mathAxisHeight: number;
  bounds: BoundingBox;
  underlineSize: number;
  underlinePosition: number;
  underlineBandLoc?: [number, number];
  strikethroughSize: number;
  strikethroughPosition: number;
  strikethroughBandLoc?: [number, number];
  /** Precompiled outline glyph metrics from `'OTLN'` property (if `outlineGlyphs` is present). */
  outlineSize?: number;
  outlineMiterLimit?: number;
  outlineJoin?: 'bevel' | 'round';
  /** Optimal bounding polygon settings from `'POLY'` property. */
  polyVertexCount?: number;
  polyEdgeFactor?: number;
  slantAngle: number;
  subScaleX: number;
  subScaleY: number;
  subOffsetX: number;
  subOffsetY: number;
  superScaleX: number;
  superScaleY: number;
  superOffsetX: number;
  superOffsetY: number;
  weightClass: number;
  widthClass: number;
  familyClass: number;
}

/**
 * Parsed or runtime-compiled OpenSlug Font asset.
 */
export interface SlugFontData {
  kind: 'font';
  version: number;
  metrics: SlugFontMetrics;
  textures: SlugTextureData;
  glyphs: SlugGlyphData[];
  /** Optional parallel precompiled geometric outline glyph table (`font + *(font + 0x1C)` or compiled via `offsetContours`). */
  outlineGlyphs?: SlugGlyphData[];
  /** Lookup Unicode code point -> glyph index (0 if missing). */
  getGlyphIndex(codePoint: number): number;
  /** Lookup horizontal kerning (in em units) between left & right glyph indices. */
  getKerning(leftGlyph: number, rightGlyph: number): number;
  /** Lookup color layers for a glyph (if COLR/CPAL multicolor emoji). */
  getColorLayers(glyphIndex: number): SlugColorLayer[] | null;
  /** Lookup base anchors for a glyph. */
  getBaseAnchors(glyphIndex: number): SlugAnchor[];
  /** Lookup mark anchors for a glyph. */
  getMarkAnchors(glyphIndex: number): SlugAnchor[];
  /** Lookup sequence / ligature / ZWJ rules starting with a glyph. */
  getSequenceRules(glyphIndex: number): SlugSequenceRule[];
  /** Lookup stylistic/typographic/contextual alternates for a glyph. */
  getAlternates(glyphIndex: number): SlugAlternate[];
  /** Lookup canonical glyph decomposition (`font + 0x28`), or null if none. */
  getDecomposition?(glyphIndex: number): number[] | null;
  /** Lookup vertical kerning (em units) between top & bottom glyph indices (`font + 0x3C`). */
  getVerticalKerning?(topGlyph: number, bottomGlyph: number): number;
  /** Check whether `glyphIndex` belongs to a sorted sequence glyph class at `wordOffset` (`font + 0x20`). */
  matchGlyphClass?(wordOffset: number, glyphIndex: number): boolean;
  /** Lookup em-space ligature caret X positions for a glyph (`font + 0x48`). */
  getLigatureCarets?(glyphIndex: number): number[];
  /** Decode embedded raw quadratic curves for a glyph when compiled with `-contours` (`font + 0x24`). */
  getContourCurves?(glyphIndex: number): QuadraticCurve[] | null;
}

/**
 * Pre-baked vertex in an Album direct mesh element (e.g. SLUG_STROKE curves).
 */
export interface AlbumMeshVertex {
  x: number;
  y: number;
  nx: number;
  ny: number;
  u: number;
  v: number;
  glyphLoc: number;
  bandMaxFlags: number;
  invScale: number;
  r: number;
  g: number;
  b: number;
  a: number;
}

export interface AlbumMeshRecord {
  firstVertex: number;
  vertexCount: number;
  firstTriangle: number;
  triangleCount: number;
}

export interface AlbumElement {
  /** >= 0: index into album.shapes; < 0: ~shapeIndex indexes picture.meshes. */
  shapeIndex: number;
  color: ColorRGBA;
  transform: Affine2D;
}

export interface AlbumPicture {
  /** Picture feature bitmask (`po + 0x00`: 0x1=Linear, 0x2=Stroke, 0x4=Gradient, 0x8=EvenOdd). */
  flags?: number;
  canvasBounds: BoundingBox;
  contentBounds: BoundingBox;
  elements: AlbumElement[];
  meshes: AlbumMeshRecord[];
}

/**
 * Parsed or runtime-compiled OpenSlug Vector Album asset.
 */
export interface SlugAlbumData {
  kind: 'album';
  version: number;
  textures: SlugTextureData;
  shapes: SlugShapeData[];
  pictures: AlbumPicture[];
  meshVertices: AlbumMeshVertex[];
  meshIndices: Uint16Array | Uint32Array;
  /** Union of shader feature flags required by shapes/meshes in this album. */
  requiredShaderFlags: number;
}

export type TextAlignment = 'left' | 'center' | 'right' | 'justify';

export interface GlyphTransformInput {
  glyphIndex: number;
  charIndex: number;
  codePoint: number;
  x: number;
  y: number;
  advance: number;
  fontSize: number;
  lineIndex: number;
  totalWidth: number;
}

export interface GlyphTransformOutput {
  /** Replacement affine transform (defaults to identity at x, y if omitted). */
  x?: number;
  y?: number;
  rotation?: number;
  scaleX?: number;
  scaleY?: number;
  skewX?: number;
  color?: ColorRGBA;
}

export interface TextEffectOptions {
  /** Hard drop shadow offset in em units (0 = disabled). */
  shadowOffsetX?: number;
  shadowOffsetY?: number;
  shadowColor?: ColorRGBA;
  /** Geometric outline thickness in em units (0 = disabled; uses font.outlineGlyphs when present!). */
  outlineWidth?: number;
  outlineOffsetX?: number;
  outlineOffsetY?: number;
  outlineColor?: ColorRGBA;
  /** Fallback directional sample count when font lacks precompiled `outlineGlyphs` (default 8). */
  outlineSamples?: number;
}

export interface TextLayoutOptions {
  /** Font size in world/layout units (e.g., pixels). Default: 32. */
  fontSize?: number;
  /** Exact target cap-height in CSS pixels (overrides `fontSize` via `capHeightPx / font.metrics.capHeight` as in SlugVulkan.exe). */
  capHeightPx?: number;
  /** Base text color (default white or black depending on theme). */
  color?: ColorRGBA;
  /** Secondary top gradient color (used when `useGradient` is true). */
  color2?: ColorRGBA;
  /** Em-space Y endpoints for vertical text color gradient (`gcoord(y0, y1)`). Default: `[0, 1]`. */
  gradY0?: number;
  gradY1?: number;
  /** Enable vertical gradient interpolation between `color` and `color2`. Default: false. */
  useGradient?: boolean;
  /** Modulate COLR/CPAL multicolor emoji layers by text fill color (`laymul`). Default: false. */
  laymul?: boolean;
  /** Monospace centered grid mode (`grid`): centers each glyph bbox on penX and advances solely by tracking. */
  gridMode?: boolean;
  /** Maximum line width before word-wrapping (0 or undefined = no wrap). */
  maxWidth?: number;
  /** Horizontal alignment. Default: 'left'. */
  align?: TextAlignment;
  /** Line height multiplier (leading). Default: 1.25. */
  lineHeight?: number;
  /** Extra tracking in em units added between consecutive glyphs. Default: 0. */
  tracking?: number;
  /** Horizontal stretch multiplier. Default: 1.0. */
  stretch?: number;
  /** Italic/oblique horizontal shear (tan(angle)). Default: 0.0. */
  skew?: number;
  /** Paragraph spacing multiplier on newline. Default: 1.0. */
  paragraphSpacing?: number;
  /** First-line paragraph indent in em units. Default: 0. */
  indent?: number;
  /** Parse `{#...}` Slug rich-text markup tags. Default: true. */
  richText?: boolean;
  /** OpenType/Slug typographic feature flags. Default: TextFeatureFlags.Default. */
  features?: number;
  /** Stylistic set index (0 = default, 1..20). */
  styleSet?: number;
  /** Unicode math alphabet set index (0 = default, 1..13, mutually exclusive with `styleSet`). */
  mathSet?: number;
  /** Enable vertical text layout (`vert` alternates + `verticalAdvance` + `verticalKerning`). */
  vertical?: boolean;
  /** Left and right paragraph margins inside `maxWidth` (in layout units). */
  leftMargin?: number;
  rightMargin?: number;
  /** Tab stop interval in layout units (default 64, matching SlugVulkan.exe). */
  tabInterval?: number;
  /** Minimum tab advance in em units (default 0). */
  minTabWidth?: number;
  /** Optional clip rectangle in layout/object space (clips glyph quads & masks dilation on clipped edges!). */
  clipBox?: BoundingBox;
  /** Render soft hyphen (U+00AD) at wrapped line breaks (default true). */
  enableSoftHyphen?: boolean;
  /** Pixel-snap baseline and cap-height for razor-sharp small UI text. Default: false. */
  pixelAlign?: boolean;
  /** Device pixel ratio used when pixelAlign is true. Default: 1. */
  dpiScale?: number;
  /** Named font map for `{#font('bold')}` / `{#font('ital')}` / fallback fonts! */
  fonts?: Record<string, SlugFontData>;
  /** Ordered fallback fonts for missing code points (e.g. CJK, Emoji). */
  fallbackFonts?: SlugFontData[];
  /** Drop shadow and geometric outline effects. */
  effects?: TextEffectOptions;
  /** Custom per-glyph transform & color callback (e.g. text along a circle/wave). */
  glyphTransform?: (info: GlyphTransformInput) => GlyphTransformOutput | void;
  /** Vertical origin anchor Y (baseline of first line). Default: 0. */
  originX?: number;
  originY?: number;
  /** Layout direction ('ltr' or 'rtl'). Default: 'ltr'. */
  direction?: 'ltr' | 'rtl';
  /** Invert Y for top-down screen coordinate layouts (default: false = Y-up Slug coordinates). */
  yDown?: boolean;
}

export interface OpenSlugMeshData {
  /** Packed 68-byte Slug vertices (17 floats/u32s per vertex). */
  vertices: ArrayBuffer;
  vertexCount: number;
  /** Triangle indices (Uint16Array or Uint32Array when vertexCount > 65535). */
  indices: Uint16Array | Uint32Array;
  indexCount: number;
  indexFormat: GPUIndexFormat;
  bounds: BoundingBox;
  /** Required fragment shader feature flags for this mesh. */
  shaderFlags: number;
}
