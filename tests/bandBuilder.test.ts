import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import {
  float16ToFloat32,
  float32ToFloat16,
  computeConvexBoundingPolygon,
  computeOptimalBoundingPolygon,
  computePolygonDilationNormals,
  computeTransformedMiterNormals,
  convertCubicToQuadratics,
  offsetContours,
  quadAxisBounds,
  SLUG_POLYGON_TRIANGULATIONS,
  SLUG_VERTEX_WORDS,
  SlugMeshBuilder,
  SlugTextureAtlasBuilder,
  OpenSlugVectorBuilder,
  parseSVGPath,
  makeEllipseContour,
  makeRectContour,
  compileTTFFont,
  buildAlbumMesh,
  ShaderFlags,
  GlyphShaderFlags,
} from '../src/index';

describe('Math, Band Builder, SVG Compiler & Runtime TTF Compiler', () => {
  it('round-trips IEEE-754 float16 accurately across normal, negative, and zero values', () => {
    const samples = [0, -0, 1, -1, 0.5, 0.25, 0.7158, -0.2051, 3.14, 128, -512, 0.0009765625];
    for (const v of samples) {
      const h = float32ToFloat16(v);
      const back = float16ToFloat32(h);
      expect(back).toBeCloseTo(v, 2);
    }
  });

  it('computes convex bounding polygons and outward miter normals', () => {
    const tri = computeConvexBoundingPolygon([
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 0.5, y: 1 },
      { x: 0.5, y: 0.2 }, // interior point
    ]);
    expect(tri.length).toBe(6); // 3 vertices * 2 floats

    const sq = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]);
    const normals = computePolygonDilationNormals(sq, 4);
    expect(normals[0]).toBeCloseTo(-1, 4);
    expect(normals[1]).toBeCloseTo(-1, 4);
    expect(normals[2]).toBeCloseTo(1, 4);
    expect(normals[3]).toBeCloseTo(-1, 4);
    expect(normals[4]).toBeCloseTo(1, 4);
    expect(normals[5]).toBeCloseTo(1, 4);
    expect(normals[6]).toBeCloseTo(-1, 4);
    expect(normals[7]).toBeCloseTo(1, 4);
  });

  it('compiles quadratic curves & gradients into valid Slug curve/band textures', () => {
    const atlas = new SlugTextureAtlasBuilder('rgba16float');
    const shape = atlas.addShape([makeEllipseContour(0.5, 0.5, 0.5)], {
      gradient: {
        kind: 'radial',
        x0: 0.5, y0: 0.5, x1: 1.0, y1: 0.5, radius: 0.5,
        color1: { r: 1, g: 1, b: 1, a: 1 },
        color2: { r: 0, g: 0.5, b: 1, a: 1 },
      },
    });
    expect(shape.bandCountX).toBeGreaterThanOrEqual(1);
    expect(shape.bandCountY).toBeGreaterThanOrEqual(1);
    expect(shape.shaderFlags & GlyphShaderFlags.GradientRadial).toBeTruthy();

    const tex = atlas.buildTextures();
    expect(tex.curveFormat).toBe('rgba16float');
    expect(tex.curveData.length).toBe(tex.curveWidth * tex.curveHeight * 4);
    expect(tex.bandData.length).toBe(tex.bandWidth * tex.bandHeight * 2);
  });

  it('parses SVG paths (M/L/H/V/C/S/Q/T/A/Z) and strokes all cap/join/dash modes', () => {
    const parsed = parseSVGPath('M 0 0 L 10 0 H 20 V 10 C 20 20 10 25 0 20 S -10 10 0 0 A 5 5 0 0 1 5 5 Z');
    expect(parsed.contours.length).toBe(1);
    expect(parsed.contours[0].curves.length).toBeGreaterThan(6);

    const vb = new OpenSlugVectorBuilder('rgba32float');
    for (const cap of ['flat', 'square', 'round', 'triangle'] as const) {
      vb.strokePolyline([{ x: 0, y: 0 }, { x: 50, y: 0 }, { x: 75, y: 40 }], {
        width: 8,
        cap,
        join: 'round',
        dashArray: [12, 6],
        color: { r: 0.2, g: 0.6, b: 0.9, a: 1 },
      });
    }
    vb.fillRect(0, 0, 100, 60, {
      radius: 10,
      evenOdd: true,
      gradient: {
        kind: 'linear',
        x0: 0, y0: 0, x1: 100, y1: 60,
        color1: { r: 1, g: 0, b: 0, a: 1 },
        color2: { r: 0, g: 0, b: 1, a: 1 },
      },
    });

    const album = vb.build();
    // Solid strokes now compile directly to SLUG_STROKE ribbon meshes (zero band lookups),
    // while the gradient-filled rounded rect compiles into `album.shapes`!
    expect(album.shapes.length).toBe(1);
    expect(album.pictures[0].meshes.length).toBe(4);
    expect(album.pictures[0].elements.length).toBe(5);
    expect(album.requiredShaderFlags & ShaderFlags.Stroke).toBeTruthy();
    expect(album.requiredShaderFlags & ShaderFlags.Gradient).toBeTruthy();
    expect(album.requiredShaderFlags & ShaderFlags.EvenOdd).toBeTruthy();
    const mesh = buildAlbumMesh(album);
    expect(mesh.vertexCount).toBeGreaterThan(16);
    expect(mesh.indexCount % 3).toBe(0);

    // Verify all direct-stroke vertices are finite and encode valid curve counts (3..5) in bandMaxFlags
    const f32 = new Float32Array(mesh.vertices);
    for (let v = 0; v < mesh.vertexCount; v++) {
      const base = v * SLUG_VERTEX_WORDS;
      for (let k = 0; k < 16; k++) {
        if (k === 6 || k === 7) continue;
        expect(Number.isFinite(f32[base + k])).toBe(true);
      }
    }
    for (const mv of album.meshVertices) {
      const curveCount = (mv.bandMaxFlags >>> 25) & 7;
      expect(curveCount).toBeGreaterThanOrEqual(3);
      expect(curveCount).toBeLessThanOrEqual(5);
    }

    // Also verify opt-out filled-contour stroke path (`useDirectStroke: false`) still works cleanly
    const vbFilled = new OpenSlugVectorBuilder('rgba32float');
    vbFilled.strokePolyline([{ x: 0, y: 0 }, { x: 40, y: 20 }], {
      width: 6,
      cap: 'round',
      useDirectStroke: false,
      color: { r: 1, g: 1, b: 1, a: 1 },
    });
    const filledAlbum = vbFilled.build();
    expect(filledAlbum.shapes.length).toBe(1);
    expect(filledAlbum.pictures[0].meshes.length).toBe(0);
  });

  it('computes Terathon optimal 3..6-vertex bounding polygons with valid 16-pattern triangulations', () => {
    const r = 0.5; // 1.0-em diameter circle matching real glyph scale in slugfont.exe
    const circle = makeEllipseContour(0, 0, r);
    // 12-arc circle (slugicon.exe precision)
    expect(circle.curves.length).toBe(12);
    // 16-curve rounded rect (slugicon.exe precision)
    expect(makeRectContour(0, 0, 10, 10, 2).curves.length).toBe(16);

    const aabbArea = (2 * r) * (2 * r); // [-0.5, 0.5] x [-0.5, 0.5] = 1.0
    const hex = computeOptimalBoundingPolygon([circle.curves], 6, 1.0);
    expect(hex.polygon.length).toBe(12); // 6 vertices
    expect(hex.triangulation).toBeGreaterThanOrEqual(8);
    expect(hex.triangulation).toBeLessThanOrEqual(15); // Non-fan hexagon triangulation!

    // Verify polygon area is strictly tighter than AABB (regular circumscribed hex ≈ 0.866 vs AABB 1.0)
    let area2 = 0;
    const n = hex.polygon.length / 2;
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      area2 += hex.polygon[i * 2] * hex.polygon[j * 2 + 1] - hex.polygon[j * 2] * hex.polygon[i * 2 + 1];
    }
    const polyArea = Math.abs(area2) * 0.5;
    expect(polyArea).toBeGreaterThan(Math.PI * r * r * 0.99);
    expect(polyArea).toBeLessThan(aabbArea * 0.92);

    // Every sample point on the circle must lie inside or on the bounding polygon (CCW half-planes)
    for (let a = 0; a < 64; a++) {
      const ang = (a / 64) * Math.PI * 2;
      const px = r * Math.cos(ang), py = r * Math.sin(ang);
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        const ex = hex.polygon[j * 2] - hex.polygon[i * 2];
        const ey = hex.polygon[j * 2 + 1] - hex.polygon[i * 2 + 1];
        const side = ex * (py - hex.polygon[i * 2 + 1]) - ey * (px - hex.polygon[i * 2]);
        expect(side).toBeGreaterThanOrEqual(-1e-3);
      }
    }

    // Verify triangulation indices are valid for every code in SLUG_POLYGON_TRIANGULATIONS
    expect(SLUG_POLYGON_TRIANGULATIONS.length).toBe(16);
    expect(SLUG_POLYGON_TRIANGULATIONS[hex.triangulation].length).toBe((n - 2) * 3);
  });

  it('computes exact CPU miter dilation normals under rotation, skew, scale, and Y-flip reflection', () => {
    const sq = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]);
    // 90° CCW rotation: [0, -1; 1, 0] -> corners map to (0,0), (0,1), (-1,1), (-1,0)
    const rotNormals = computeTransformedMiterNormals(sq, 4, 0, -1, 1, 0);
    expect(rotNormals[0]).toBeCloseTo(1, 4);
    expect(rotNormals[1]).toBeCloseTo(-1, 4);
    expect(rotNormals[2]).toBeCloseTo(1, 4);
    expect(rotNormals[3]).toBeCloseTo(1, 4);

    // Y-flip reflection (det < 0): [1, 0; 0, -1] -> corners map to (0,0), (1,0), (1,-1), (0,-1)
    const flipNormals = computeTransformedMiterNormals(sq, 4, 1, 0, 0, -1);
    expect(flipNormals[0]).toBeCloseTo(-1, 4);
    expect(flipNormals[1]).toBeCloseTo(1, 4);
    expect(flipNormals[2]).toBeCloseTo(1, 4);
    expect(flipNormals[3]).toBeCloseTo(1, 4);
    expect(flipNormals[4]).toBeCloseTo(1, 4);
    expect(flipNormals[5]).toBeCloseTo(-1, 4);
    expect(flipNormals[6]).toBeCloseTo(-1, 4);
    expect(flipNormals[7]).toBeCloseTo(-1, 4);
  });

  it('converts S-curve & loop cubics to quadratics within 1/1024 tolerance via inflection splitting', () => {
    // S-curve with inflection at t = 0.5: (0,0), (0,1), (1,-1), (1,0)
    const quads = convertCubicToQuadratics(0, 0, 0, 1, 1, -1, 1, 0, 1 / 1024);
    expect(quads.length).toBeGreaterThanOrEqual(2);
    expect(quads.length).toBeLessThanOrEqual(12);
    expect(quads[0].x1).toBeCloseTo(0, 5);
    expect(quads[0].y1).toBeCloseTo(0, 5);
    expect(quads[quads.length - 1].x3).toBeCloseTo(1, 5);
    expect(quads[quads.length - 1].y3).toBeCloseTo(0, 5);
    // C0 continuity across pieces
    for (let i = 1; i < quads.length; i++) {
      expect(quads[i].x1).toBeCloseTo(quads[i - 1].x3, 5);
      expect(quads[i].y1).toBeCloseTo(quads[i - 1].y3, 5);
    }

    // Exact quadratic degree-elevated to cubic should collapse into 1 quadratic curve!
    // Q = (0,0), (0.5,1), (1,0) -> C = (0,0), (1/3, 2/3), (2/3, 2/3), (1,0)
    const exact = convertCubicToQuadratics(0, 0, 1 / 3, 2 / 3, 2 / 3, 2 / 3, 1, 0, 1 / 1024);
    expect(exact.length).toBe(1);
    expect(exact[0].x2).toBeCloseTo(0.5, 4);
    expect(exact[0].y2).toBeCloseTo(1.0, 4);

    // Exact quadratic extremum bounds
    const [lo, hi] = quadAxisBounds(0, 1, 0);
    expect(lo).toBeCloseTo(0, 6);
    expect(hi).toBeCloseTo(0.5, 6);
  });

  it('deduplicates repeated curves across shapes and generates offset outline contours', () => {
    const circle = makeEllipseContour(0, 0, 1.0);
    const atlasDedup = new SlugTextureAtlasBuilder('rgba32float');
    atlasDedup.addShape([circle], { dedupCurves: true });
    atlasDedup.addShape([circle], { dedupCurves: true });
    const texDedup = atlasDedup.buildTextures();

    const atlasNoDedup = new SlugTextureAtlasBuilder('rgba32float');
    atlasNoDedup.addShape([circle], { dedupCurves: false });
    atlasNoDedup.addShape([circle], { dedupCurves: false });
    const texNoDedup = atlasNoDedup.buildTextures();

    expect(texDedup.curveData.length).toBeLessThan(texNoDedup.curveData.length);

    // Geometric contour offsetter expands square [0,1]^2 outward by 0.1 -> [-0.1, 1.1]^2
    const rect = makeRectContour(0, 0, 1, 1);
    const expanded = offsetContours([rect], 0.1, 4.0, 'bevel');
    expect(expanded.length).toBe(1);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const c of expanded[0].curves) {
      minX = Math.min(minX, c.x1, c.x2, c.x3);
      maxX = Math.max(maxX, c.x1, c.x2, c.x3);
      minY = Math.min(minY, c.y1, c.y2, c.y3);
      maxY = Math.max(maxY, c.y1, c.y2, c.y3);
    }
    expect(minX).toBeCloseTo(-0.1, 3);
    expect(maxX).toBeCloseTo(1.1, 3);
    expect(minY).toBeCloseTo(-0.1, 3);
    expect(maxY).toBeCloseTo(1.1, 3);
  });

  it('compiles curved direct strokes with acute round joins and closed Gauss-Legendre dashes cleanly', () => {
    const vb = new OpenSlugVectorBuilder('rgba32float');
    // Curved cubic S-path + acute hairpin round join + closed dashed circle (tests closing-join merge!)
    vb.strokeSVGPath('M 0 0 C 30 60 70 -60 100 0 L 95 2', {
      width: 12,
      cap: 'round',
      join: 'round',
      color: { r: 0.9, g: 0.3, b: 0.4, a: 1 },
    });
    vb.strokeCircle(50, 50, 40, 40, {
      width: 6,
      cap: 'round',
      join: 'bevel',
      dashArray: [15, 10],
      dashOffset: 0,
      color: { r: 0.2, g: 0.7, b: 0.5, a: 1 },
    });
    const album = vb.build();
    expect(album.pictures[0].meshes.length).toBe(2);
    expect(album.requiredShaderFlags & ShaderFlags.Stroke).toBeTruthy();
    const mesh = buildAlbumMesh(album);
    expect(mesh.vertexCount).toBeGreaterThan(40);
    expect(mesh.indexCount % 3).toBe(0);
    const f32 = new Float32Array(mesh.vertices);
    for (let v = 0; v < mesh.vertexCount; v++) {
      const base = v * SLUG_VERTEX_WORDS;
      for (let k = 0; k < 16; k++) {
        if (k === 6 || k === 7) continue;
        expect(Number.isFinite(f32[base + k])).toBe(true);
      }
    }
  });

  it('compiles a real system TrueType (.ttf) font at runtime (including outlineGlyphs) when available', () => {
    const winArial = 'C:\\Windows\\Fonts\\arial.ttf';
    if (!fs.existsSync(winArial)) return;
    const buf = fs.readFileSync(winArial);
    const ascii = Array.from({ length: 95 }, (_, i) => 32 + i);
    const font = compileTTFFont(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength), {
      codePoints: ascii,
      outlineSize: 0.04,
      polyVertexCount: 6,
    });
    expect(font.kind).toBe('font');
    expect(font.metrics.familyName.toLowerCase()).toContain('arial');
    expect(font.metrics.outlineSize).toBeCloseTo(0.04, 4);
    expect(font.outlineGlyphs?.length).toBe(font.glyphs.length);
    const gA = font.getGlyphIndex('A'.codePointAt(0)!);
    expect(gA).toBeGreaterThan(0);
    expect(font.glyphs[gA].bandCountX).toBeGreaterThan(0);
    expect(font.glyphs[gA].advanceWidth).toBeGreaterThan(0.4);
    expect(font.outlineGlyphs![gA].bounds.maxX).toBeGreaterThan(font.glyphs[gA].bounds.maxX);
  });

  it('supports SlugMeshBuilder.addSolidRectPacked(), reset(), and runtime enum exports', () => {
    const builder = new SlugMeshBuilder(8, 12);
    builder.addSolidRectPacked(10, 20, 50, 40, 0xff112233, 0xff445566, 0xff778899, 0xffaabbcc, false);
    const mesh = builder.build();
    expect(mesh.vertexCount).toBe(4);
    expect(mesh.indexCount).toBe(6);
    const u32 = new Uint32Array(mesh.vertices);
    expect(u32[7]).toBe(0x0000ffff); // SOLID_QUAD_SENTINEL
    expect(u32[16]).toBe(0xff112233);
    expect(u32[SLUG_VERTEX_WORDS + 16]).toBe(0xff445566);
    expect(u32[2 * SLUG_VERTEX_WORDS + 16]).toBe(0xffaabbcc);
    expect(u32[3 * SLUG_VERTEX_WORDS + 16]).toBe(0xff778899);
    builder.reset();
    expect(builder.vertexCount).toBe(0);
    expect(builder.indexCount).toBe(0);
    expect(ShaderFlags.Weight).toBe(1);
    expect(ShaderFlags.Stroke).toBe(8);
  });
});
