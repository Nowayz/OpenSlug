/**
 * OpenSlug — Public-Domain Slug Vector Font & Graphics Renderer for WebGPU.
 *
 * Complete API surface:
 * - `.slug` v7.6 binary parser (`parseSlugFont`, `parseSlugAlbum`, `parseSlugFile`)
 * - Runtime TrueType (`.ttf`) compiler (`compileTTFFont`)
 * - Runtime SVG path & stroke compiler (`OpenSlugVectorBuilder`, `parseSVGPath`, `strokeContours`)
 * - Full Slug curve/band texture atlas compiler (`SlugTextureAtlasBuilder`)
 * - Rich text shaping & layout engine (`layoutText`, `parseRichText`)
 * - WebGPU renderer, pipeline specialization cache, dynamic uniform pool (`OpenSlugRenderer`)
 */

// Core types & math
export * from './core/types';
export * from './core/math';
export { decompressSlugBlock } from './core/decompress';
export { compressSlugBlock } from './core/compress';
export {
  SlugTextureAtlasBuilder,
  type CompileShapeOptions,
  type MulticolorLayerInput,
} from './core/bandBuilder';

// Binary formats, ahead-of-time .slug compilers & runtime compilers
export { parseSlugFont, parseSlugAlbum, parseSlugFile } from './formats/slugParser';
export {
  MAGIC_OSF1,
  isOsfBuffer,
  readOsfHeader,
  encodeOsf,
  decodeOsf,
  parseSlugOrOsf,
  decodeOsfToSlugBytes,
  type OsfCodecOptions,
  type OsfHeaderInfo,
} from './formats/osfCodec';
export {
  encodeSlugFont,
  encodeSlugAlbum,
  type EncodeSlugOptions,
  type FontGlyphEncodeRecord,
  type SlugFontEncodeInput,
} from './formats/slugWriter';
export {
  compileFontToSlug,
  type CompileSlugFontOptions,
  type CompileSlugFontResult,
  type FontCompileStats,
} from './formats/fontCompiler';
export {
  compileSvgToSlug,
  type CompileSlugIconOptions,
  type CompileSlugIconResult,
  type IconCompileStats,
} from './formats/iconCompiler';
export { parseCffTable, type ParsedCffTable } from './formats/cffParser';
export {
  extractOpenTypeTables,
  type ExtractedOpenTypeTables,
  type OpenTypeExtractOptions,
} from './formats/opentypeTables';
export {
  parseSvgDocument,
  resolveSvgGradientToNorm,
  type ParsedSvgDocument,
  type SvgDrawnGeometry,
  type SvgFillStyle,
  type SvgStrokeStyle,
  type SvgGradientDef,
  type SvgGradientStop,
} from './formats/svgDocument';
export { compileTTFFont, type CompileTTFOptions } from './formats/ttfCompiler';
export { compileDirectStrokeMesh } from './formats/directStroke';
export {
  OpenSlugVectorBuilder,
  parseSVGPath,
  cubicToQuadratic,
  makeRectContour,
  makeEllipseContour,
  strokeContours,
  type ParsedSVGPath,
  type VectorFillOptions,
  type VectorStrokeOptions,
} from './formats/svgPath';

// Rich text markup, BiDi/Arabic shaping, and layout
export {
  parseRichText,
  cloneStyleState,
  createDefaultStyleState,
  type RichTextStyleState,
  type StyledTextRun,
} from './layout/markup';
export {
  shapeArabicCodePoints,
  reorderBidiLine,
  mirrorBidiBracket,
  computeArabicJoiningForms,
  arabicPresentationFormFallback,
  isRTLCodePoint,
  isTransparentMark,
} from './layout/bidi';
export {
  layoutText,
  type TextLayoutResult,
  type TextLayoutBatch,
  type PositionedGlyphInstance,
} from './layout/textLayout';

// WebGPU Shaders, Geometry, Resources & Renderer
export { OPENSLUG_WGSL, OPENSLUG_WIREFRAME_WGSL } from './gpu/shaders';
export {
  SlugMeshBuilder,
  buildAlbumMesh,
  SLUG_VERTEX_STRIDE,
  SLUG_VERTEX_WORDS,
  SLUG_VERTEX_BUFFER_LAYOUT,
  type BuildAlbumMeshOptions,
  type VerticalTextGradient,
} from './gpu/geometry';
export {
  OpenSlugGPUTextures,
  OpenSlugGPUFont,
  OpenSlugGPUAlbum,
  OpenSlugGPUMesh,
  DynamicUniformPool,
  TransientGeometryPool,
  type TransientMeshSpan,
} from './gpu/resources';
export {
  OpenSlugRenderer,
  OpenSlugBackdrop,
  OpenSlugTextObject,
  configureSlugCanvas,
  resolveSRGBFormat,
  srgbChannelToLinear,
  srgbToLinearColor,
  type WeightMode,
  type ConfigureSlugCanvasOptions,
  type ConfiguredSlugCanvas,
  type OpenSlugRendererOptions,
  type DrawCallOptions,
  type RenderPassOptions,
  type OpenSlugFrameStats,
  type QueuedDrawItem,
} from './gpu/renderer';
