/**
 * Full Ahead-of-Time SVG -> `.slug` v7.6 Icon & Vector Picture Album Compiler (`openslug-icon`).
 *
 * Clean-room TypeScript implementation of Terathon `slugicon.exe`:
 * - **Picture / Album Mode (`pictureMode: true`, `-pict`)**:
 *     - Supports 1 or many SVG inputs compiled into a multi-picture `.slug` album
 *     - Exact `[0, 1]` geometry normalization (`sub_140007500`) + inverse element transform
 *     - Fills -> optimal banded `ShapeData` (`SLUG_LINEAR`, `SLUG_EVENODD`, `SLUG_GRADIENT`, 3..6-gon hulls)
 *     - Strokes -> direct-stroke ribbon `AlbumMeshRecord` (`SLUG_STROKE`, 40B `AlbumMeshVertex` + u16 indices)
 *     - Exact `canvasBounds` & `contentBounds`
 * - **Icon / Multicolor Mode (`pictureMode: false`, default without `-pict`)**:
 *     - Compiles 1 or many SVG icons directly into `album.shapes` (`pictures.length === 0`)
 *     - Merges consecutive same-color fills; single color -> monochrome `ShapeData`,
 *       multi-color -> `SLUG_MULTICOLOR` (`shapeFlags |= 0x02`, `colorBandLocX/Y`, linear RGB band bytes)
 * - Supports `'HLF4'` (float16) & `'FLT4'` (`-float` float32) and `.slug` LZ77 `'COMP'` compression!
 */

import type {
  Affine2D,
  AlbumElement,
  AlbumMeshRecord,
  AlbumMeshVertex,
  AlbumPicture,
  BoundingBox,
  Contour,
  CurveTextureFormat,
  SlugAlbumData,
  SlugShapeData,
} from '../core/types';
import { SlugTextureAtlasBuilder, type MulticolorLayerInput } from '../core/bandBuilder';
import { multiplyAffine2D, quadAxisBounds } from '../core/math';
import { compileDirectStrokeMesh } from './directStroke';
import { parseSvgDocument, resolveSvgGradientToNorm } from './svgDocument';
import { closeContoursForFill, strokeContours } from './svgPath';
import { encodeSlugAlbum } from './slugWriter';
import { parseSlugAlbum } from './slugParser';

export interface CompileSlugIconOptions {
  /** Album/Picture mode (`-pict`, supports fills + strokes + gradients + multiple pictures). Default: `false` (Icon mode). */
  pictureMode?: boolean;
  /** Curve texture precision (`'rgba16float'` default, `'rgba32float'` with `-float`). */
  curveFormat?: CurveTextureFormat;
  /** Maximum bands per axis (`1..32`). Default: `32`. */
  maxBands?: number;
  /** Maximum bounding polygon vertices (`0..6`). Default: `4`. */
  polyVertexCount?: number;
  /** Polygon diagonal penalty multiplier (`>= 0`). Default: `1.0`. */
  polyEdgeFactor?: number;
  /** Flip SVG Y-down coordinates into Slug Y-up space (`y' = canvasMaxY - y`). Default: `true`. */
  flipY?: boolean;
  /** Compress curve & band texture payloads using `.slug` LZ77 `'COMP'`. Default: `true`. */
  compress?: boolean;
}

export interface IconCompileStats {
  mode: 'picture' | 'icon';
  shapeCount: number;
  pictureCount: number;
  meshVertexCount: number;
  meshTriangleCount: number;
  curveFormat: CurveTextureFormat;
  curveTexSize: [number, number];
  bandTexSize: [number, number];
  requiredShaderFlags: number;
  outputBytes: number;
}

export interface CompileSlugIconResult {
  bytes: Uint8Array;
  album: SlugAlbumData;
  stats: IconCompileStats;
}

function transformContours(contours: Contour[], m: Affine2D): Contour[] {
  return contours.map((c) => ({
    curves: c.curves.map((q) => {
      const x1 = m.m00 * q.x1 + m.m01 * q.y1 + m.tx;
      const y1 = m.m10 * q.x1 + m.m11 * q.y1 + m.ty;
      const x2 = m.m00 * q.x2 + m.m01 * q.y2 + m.tx;
      const y2 = m.m10 * q.x2 + m.m11 * q.y2 + m.ty;
      const x3 = m.m00 * q.x3 + m.m01 * q.y3 + m.tx;
      const y3 = m.m10 * q.x3 + m.m11 * q.y3 + m.ty;
      return { x1, y1, x2, y2, x3, y3, isLine: q.isLine };
    }),
  }));
}

function exactContoursBounds(contours: Contour[]): BoundingBox {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const c of contours) {
    for (const q of c.curves) {
      const [bx0, bx1] = q.isLine
        ? [Math.min(q.x1, q.x3), Math.max(q.x1, q.x3)]
        : quadAxisBounds(q.x1, q.x2, q.x3);
      const [by0, by1] = q.isLine
        ? [Math.min(q.y1, q.y3), Math.max(q.y1, q.y3)]
        : quadAxisBounds(q.y1, q.y2, q.y3);
      if (bx0 < minX) minX = bx0;
      if (bx1 > maxX) maxX = bx1;
      if (by0 < minY) minY = by0;
      if (by1 > maxY) maxY = by1;
    }
  }
  return Number.isFinite(minX)
    ? { minX, minY, maxX, maxY }
    : { minX: 0, minY: 0, maxX: 0, maxY: 0 };
}

function normalizeContours(contours: Contour[], invScale: number, offX: number, offY: number): Contour[] {
  return contours.map((c) => ({
    curves: c.curves.map((q) => ({
      x1: q.x1 * invScale + offX,
      y1: q.y1 * invScale + offY,
      x2: q.x2 * invScale + offX,
      y2: q.y2 * invScale + offY,
      x3: q.x3 * invScale + offX,
      y3: q.y3 * invScale + offY,
      isLine: q.isLine,
    })),
  }));
}

/**
 * Compile one or more SVG XML strings into a `.slug` v7.6 Icon or Vector Picture Album binary!
 */
export function compileSvgToSlug(
  svgSources: string | string[],
  options: CompileSlugIconOptions = {}
): CompileSlugIconResult {
  const inputs = Array.isArray(svgSources) ? svgSources : [svgSources];
  const pictureMode = options.pictureMode ?? false;
  // Exact slugicon.exe rule: icon mode always uses HLF4; -pict respects -float (FLT4)
  const curveFormat: CurveTextureFormat = pictureMode
    ? (options.curveFormat ?? 'rgba16float')
    : 'rgba16float';
  const maxBands = Math.max(1, Math.min(32, options.maxBands ?? 32));
  const polyVertexCount = Math.max(0, Math.min(6, options.polyVertexCount ?? 4));
  const polyEdgeFactor = Math.max(0, options.polyEdgeFactor ?? 1.0);
  const flipY = options.flipY ?? true;
  const compress = options.compress ?? true;

  const atlas = new SlugTextureAtlasBuilder(curveFormat);
  const shapes: SlugShapeData[] = [];
  const pictures: AlbumPicture[] = [];
  const allMeshVertices: AlbumMeshVertex[] = [];
  const allMeshIndices: number[] = [];

  if (pictureMode) {
    // =========================================================================
    // ALBUM / PICTURE MODE (`-pict`): fills + direct-stroke meshes + gradients
    // =========================================================================
    for (const svgXml of inputs) {
      const doc = parseSvgDocument(svgXml);
      const cb = doc.canvasBounds;
      const flipMat: Affine2D = flipY
        ? { m00: 1, m01: 0, m10: 0, m11: -1, tx: 0, ty: cb.minY + cb.maxY }
        : { m00: 1, m01: 0, m10: 0, m11: 1, tx: 0, ty: 0 };

      const elements: AlbumElement[] = [];
      const picMeshes: AlbumMeshRecord[] = [];
      let contentMinX = Infinity, contentMinY = Infinity;
      let contentMaxX = -Infinity, contentMaxY = -Infinity;

      for (const geom of doc.geometries) {
        const worldMat = multiplyAffine2D(flipMat, geom.worldTransform);
        const worldContours = transformContours(geom.contours, worldMat);
        const wb = exactContoursBounds(worldContours);
        const w = wb.maxX - wb.minX;
        const h = wb.maxY - wb.minY;
        const extent = Math.max(w, h);
        if (!(extent > 1e-7)) continue;

        if (wb.minX < contentMinX) contentMinX = wb.minX;
        if (wb.minY < contentMinY) contentMinY = wb.minY;
        if (wb.maxX > contentMaxX) contentMaxX = wb.maxX;
        if (wb.maxY > contentMaxY) contentMaxY = wb.maxY;

        // Exact slugicon.exe [0, 1] normalization (`sub_140007500`)
        const invScale = 1 / extent;
        const offX = -wb.minX * invScale;
        const offY = -wb.minY * invScale;
        const normContours = normalizeContours(worldContours, invScale, offX, offY);
        const elemTransform: Affine2D = {
          m00: extent, m01: 0, m10: 0, m11: extent, tx: wb.minX, ty: wb.minY,
        };

        // 1. Fill element (`shapeIndex >= 0`)
        if (geom.fill) {
          const fillContours = closeContoursForFill(normContours);
          if (fillContours.length > 0) {
            const gradSpec = geom.fill.gradient
              ? resolveSvgGradientToNorm(
                  geom.fill.gradient,
                  geom.localBounds,
                  worldMat,
                  invScale,
                  offX,
                  offY
                )
              : undefined;
            const shape = atlas.addShape(fillContours, {
              evenOdd: geom.fill.evenOdd,
              gradient: gradSpec,
              maxBands,
              tightPolygon: polyVertexCount > 0,
              polyVertexCount,
              polyEdgeFactor,
              dedupCurves: false, // slugicon.exe does intra-shape endpoint sharing, no cross-shape dedup
            });
            if (shape.bandCountX > 0 && shape.bandCountY > 0) {
              const shapeIdx = shapes.length;
              shapes.push(shape);
              elements.push({
                shapeIndex: shapeIdx,
                color: geom.fill.color,
                transform: elemTransform,
              });
            }
          }
        }

        // 2. Stroke element (gradient stroke -> filled outline shape; solid stroke -> direct-stroke ribbon mesh)
        if (geom.stroke) {
          // Account for average world transform scale on stroke width & dash lengths
          const worldScale = 0.5 * (
            Math.hypot(worldMat.m00, worldMat.m10) +
            Math.hypot(worldMat.m01, worldMat.m11)
          );

          if (geom.stroke.gradient) {
            const strokedWorld = strokeContours(worldContours, geom.closedFlags, {
              width: geom.stroke.width * worldScale,
              cap: geom.stroke.cap,
              join: geom.stroke.join,
              miterLimit: geom.stroke.miterLimit,
              dashArray: geom.stroke.dashArray?.map((d) => d * worldScale),
              dashOffset: geom.stroke.dashOffset * worldScale,
            });
            const swb = exactContoursBounds(strokedWorld);
            const sExtent = Math.max(swb.maxX - swb.minX, swb.maxY - swb.minY);
            if (strokedWorld.length > 0 && sExtent > 1e-7) {
              if (swb.minX < contentMinX) contentMinX = swb.minX;
              if (swb.minY < contentMinY) contentMinY = swb.minY;
              if (swb.maxX > contentMaxX) contentMaxX = swb.maxX;
              if (swb.maxY > contentMaxY) contentMaxY = swb.maxY;

              const sInvScale = 1 / sExtent;
              const sOffX = -swb.minX * sInvScale;
              const sOffY = -swb.minY * sInvScale;
              const sNorm = normalizeContours(strokedWorld, sInvScale, sOffX, sOffY);
              const sGradSpec = resolveSvgGradientToNorm(
                geom.stroke.gradient,
                geom.localBounds,
                worldMat,
                sInvScale,
                sOffX,
                sOffY
              );
              const shape = atlas.addShape(sNorm, {
                gradient: sGradSpec,
                maxBands,
                tightPolygon: polyVertexCount > 0,
                polyVertexCount,
                polyEdgeFactor,
                dedupCurves: false,
              });
              if (shape.bandCountX > 0 && shape.bandCountY > 0) {
                const shapeIdx = shapes.length;
                shapes.push(shape);
                elements.push({
                  shapeIndex: shapeIdx,
                  color: geom.stroke.color,
                  transform: { m00: sExtent, m01: 0, m10: 0, m11: sExtent, tx: swb.minX, ty: swb.minY },
                });
              }
            }
          } else {
            const normStrokeWidth = geom.stroke.width * worldScale * invScale;
            const normDash = geom.stroke.dashArray?.map((d) => d * worldScale * invScale);
            const normDashOffset = geom.stroke.dashOffset * worldScale * invScale;

            const meshRec = compileDirectStrokeMesh(
              atlas,
              normContours,
              geom.closedFlags,
              {
                width: normStrokeWidth,
                cap: geom.stroke.cap,
                join: geom.stroke.join,
                miterLimit: geom.stroke.miterLimit,
                dashArray: normDash,
                dashOffset: normDashOffset,
              },
              geom.stroke.color,
              allMeshVertices,
              allMeshIndices
            );
            if (meshRec) {
              const meshIdx = picMeshes.length;
              picMeshes.push(meshRec);
              elements.push({
                shapeIndex: ~meshIdx,
                // Vertex colors already carry `geom.stroke.color` (including alpha);
                // keep element alpha = 1 so `addAlbumMeshRecord` (`mv.a * tintA`) does not square opacity!
                color: { r: 1, g: 1, b: 1, a: 1 },
                transform: elemTransform,
              });
            }
          }
        }
      }

      const contentBounds: BoundingBox = Number.isFinite(contentMinX)
        ? { minX: contentMinX, minY: contentMinY, maxX: contentMaxX, maxY: contentMaxY }
        : { minX: 0, minY: 0, maxX: 0, maxY: 0 };

      pictures.push({
        canvasBounds: cb,
        contentBounds,
        elements,
        meshes: picMeshes,
      });
    }
  } else {
    // =========================================================================
    // ICON / MULTICOLOR MODE (default without `-pict`): fills only, SLUG_MULTICOLOR!
    // =========================================================================
    for (const svgXml of inputs) {
      const doc = parseSvgDocument(svgXml);
      const cb = doc.canvasBounds;
      const flipMat: Affine2D = flipY
        ? { m00: 1, m01: 0, m10: 0, m11: -1, tx: 0, ty: cb.minY + cb.maxY }
        : { m00: 1, m01: 0, m10: 0, m11: 1, tx: 0, ty: 0 };

      // Collect all filled geometries in document order & merge consecutive identical quantized sRGB colors
      // (exact slugicon.exe `sub_140014f0f` behavior!)
      const rawLayers: Array<{ contours: Contour[]; r: number; g: number; b: number; a: number; key: string; evenOdd: boolean }> = [];
      let allMinX = Infinity, allMinY = Infinity, allMaxX = -Infinity, allMaxY = -Infinity;

      for (const geom of doc.geometries) {
        if (!geom.fill) continue;
        const worldMat = multiplyAffine2D(flipMat, geom.worldTransform);
        const worldContours = closeContoursForFill(transformContours(geom.contours, worldMat));
        if (worldContours.length === 0) continue;
        const wb = exactContoursBounds(worldContours);
        if (!(wb.maxX > wb.minX || wb.maxY > wb.minY)) continue;

        if (wb.minX < allMinX) allMinX = wb.minX;
        if (wb.minY < allMinY) allMinY = wb.minY;
        if (wb.maxX > allMaxX) allMaxX = wb.maxX;
        if (wb.maxY > allMaxY) allMaxY = wb.maxY;

        const col = geom.fill.color;
        const rk = Math.round(col.r * 255);
        const gk = Math.round(col.g * 255);
        const bk = Math.round(col.b * 255);
        const ak = Math.round(col.a * 255);
        const key = `${rk},${gk},${bk},${ak}`;

        const prev = rawLayers.length > 0 ? rawLayers[rawLayers.length - 1] : null;
        if (prev && prev.key === key && prev.evenOdd === geom.fill.evenOdd) {
          for (const c of worldContours) prev.contours.push(c);
        } else {
          rawLayers.push({
            contours: worldContours,
            r: col.r, g: col.g, b: col.b, a: col.a,
            key,
            evenOdd: geom.fill.evenOdd,
          });
        }
      }

      if (rawLayers.length === 0 || !Number.isFinite(allMinX)) continue;

      // Normalize icon into unit em-box [0, 1] using canvas/content extent
      const spanX = cb.maxX - cb.minX > 0 ? cb.maxX - cb.minX : allMaxX - allMinX;
      const spanY = cb.maxY - cb.minY > 0 ? cb.maxY - cb.minY : allMaxY - allMinY;
      const extent = Math.max(spanX, spanY, 1e-6);
      const invScale = 1 / extent;
      const baseX = cb.maxX - cb.minX > 0 ? cb.minX : allMinX;
      const baseY = cb.maxY - cb.minY > 0 ? cb.minY : allMinY;
      const offX = -baseX * invScale;
      const offY = -baseY * invScale;

      const normLayers: MulticolorLayerInput[] = rawLayers.map((l) => ({
        contours: normalizeContours(l.contours, invScale, offX, offY),
        r: l.r,
        g: l.g,
        b: l.b,
        a: l.a,
      }));

      const shapeOpts = {
        evenOdd: rawLayers.some((l) => l.evenOdd),
        maxBands,
        tightPolygon: polyVertexCount > 0,
        polyVertexCount,
        polyEdgeFactor,
        dedupCurves: false,
      };

      const shape =
        normLayers.length > 1
          ? atlas.addMulticolorShape(normLayers, shapeOpts)
          : atlas.addShape(normLayers[0].contours, shapeOpts);
      shapes.push(shape);
    }
  }

  const textures = atlas.buildTextures();
  const draftAlbum: SlugAlbumData = {
    kind: 'album',
    version: 0x0760,
    textures,
    shapes,
    pictures,
    meshVertices: allMeshVertices,
    meshIndices:
      allMeshVertices.length <= 0xffff
        ? new Uint16Array(allMeshIndices)
        : new Uint32Array(allMeshIndices),
    requiredShaderFlags: 0,
  };

  const outBytes = encodeSlugAlbum(draftAlbum, { compress });
  const album = parseSlugAlbum(outBytes);

  return {
    bytes: outBytes,
    album,
    stats: {
      mode: pictureMode ? 'picture' : 'icon',
      shapeCount: album.shapes.length,
      pictureCount: album.pictures.length,
      meshVertexCount: album.meshVertices.length,
      meshTriangleCount: (album.meshIndices.length / 3) | 0,
      curveFormat: album.textures.curveFormat,
      curveTexSize: [album.textures.curveWidth, album.textures.curveHeight],
      bandTexSize: [album.textures.bandWidth, album.textures.bandHeight],
      requiredShaderFlags: album.requiredShaderFlags,
      outputBytes: outBytes.length,
    },
  };
}
