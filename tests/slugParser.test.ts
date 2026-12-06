import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import {
  parseSlugAlbum,
  parseSlugFile,
  parseSlugFont,
  buildAlbumMesh,
  ShaderFlags,
  SLUG_VERTEX_WORDS,
} from '../src/index';

const ASSETS_ROOT = path.resolve(__dirname, '../..');
const FONTS_DIR = path.join(ASSETS_ROOT, 'Fonts');
const ALBUMS_DIR = path.join(ASSETS_ROOT, 'Albums');

describe('Slug v7.6 Binary Parser (All 28 Official SlugDemo Assets)', () => {
  const fontFiles = fs.readdirSync(FONTS_DIR).filter((f) => f.endsWith('.slug')).sort();
  const albumFiles = fs.readdirSync(ALBUMS_DIR).filter((f) => f.endsWith('.slug')).sort();

  it('finds all 18 font files and 10 album files', () => {
    expect(fontFiles.length).toBe(18);
    expect(albumFiles.length).toBe(10);
  });

  it('decompresses and parses every .slug font cleanly', () => {
    for (const name of fontFiles) {
      const buf = fs.readFileSync(path.join(FONTS_DIR, name));
      const font = parseSlugFont(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));
      expect(font.kind).toBe('font');
      expect(font.version).toBe(0x0760);
      expect(font.glyphs.length).toBeGreaterThan(0);
      expect(font.textures.curveWidth).toBeGreaterThan(0);
      expect(font.textures.curveHeight).toBeGreaterThan(0);
      expect(font.textures.bandWidth).toBeGreaterThan(0);
      expect(font.textures.bandHeight).toBeGreaterThan(0);
      expect(font.metrics.ascent).toBeGreaterThan(0);
    }
  });

  it('decompresses, parses, and builds WebGPU meshes for every .slug album', () => {
    for (const name of albumFiles) {
      const buf = fs.readFileSync(path.join(ALBUMS_DIR, name));
      const album = parseSlugAlbum(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));
      expect(album.kind).toBe('album');
      expect(album.version).toBe(0x0760);
      expect(album.pictures.length).toBeGreaterThan(0);
      expect(album.shapes.length).toBeGreaterThan(0);

      for (let p = 0; p < album.pictures.length; p++) {
        const mesh = buildAlbumMesh(album, { pictureIndex: p });
        expect(mesh.vertexCount).toBeGreaterThan(0);
        expect(mesh.indexCount).toBeGreaterThan(0);
        expect(mesh.indexCount % 3).toBe(0);

        // Verify zero NaN/Infinity float attributes enter GPU buffers (including pga.slug & cga.slug)
        const f32 = new Float32Array(mesh.vertices);
        for (let v = 0; v < mesh.vertexCount; v++) {
          const base = v * SLUG_VERTEX_WORDS;
          for (let k = 0; k < 16; k++) {
            if (k === 6 || k === 7) continue; // u32 loc (glyphLoc, bandMaxFlags)
            expect(Number.isFinite(f32[base + k])).toBe(true);
          }
        }
      }
    }
  });

  it('extracts accurate Arial metrics, charmap, kerning, anchors, and alternates', () => {
    const buf = fs.readFileSync(path.join(FONTS_DIR, 'arial.slug'));
    const arial = parseSlugFont(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));
    expect(arial.metrics.familyName).toBe('Arial');
    expect(arial.metrics.styleName).toBe('Regular');
    expect(arial.metrics.capHeight).toBeCloseTo(1467 / 2048, 4);

    const gA = arial.getGlyphIndex('A'.codePointAt(0)!);
    const gT = arial.getGlyphIndex('T'.codePointAt(0)!);
    const gV = arial.getGlyphIndex('V'.codePointAt(0)!);
    expect(gA).toBe(34);
    expect(gT).toBe(53);
    expect(gV).toBe(55);

    // Verified binary-searched kerning pairs
    expect(arial.getKerning(gA, gT)).toBeCloseTo(-0.0742, 3);
    expect(arial.getKerning(gA, gV)).toBeCloseTo(-0.0742, 3);
    expect(arial.getKerning(gT, gA)).toBeCloseTo(-0.0742, 3);

    // Base anchors and stylistic alternates
    expect(arial.getBaseAnchors(gA).length).toBeGreaterThan(10);
    expect(arial.getAlternates(arial.getGlyphIndex('a'.codePointAt(0)!)).length).toBeGreaterThan(0);
  });

  it('extracts Twemoji multicolor emoji layers and ZWJ/skin-tone sequence rules', () => {
    const buf = fs.readFileSync(path.join(FONTS_DIR, 'twemoji.slug'));
    const tw = parseSlugFont(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));

    const gRocket = tw.getGlyphIndex(0x1f680);
    const layers = tw.getColorLayers(gRocket);
    expect(layers).not.toBeNull();
    expect(layers!.length).toBe(6);

    const gHand = tw.getGlyphIndex(0x1f590);
    const rules = tw.getSequenceRules(gHand);
    expect(rules.length).toBe(5); // 5 Fitzgerald skin-tone modifiers!
    expect(rules[0].matchGlyphs.length).toBe(1);
    expect(rules[0].outputGlyphs.length).toBe(1);
  });

  it('detects gradient, even-odd, linear, and direct-stroke flags in Albums', () => {
    const logo = parseSlugFile(fs.readFileSync(path.join(ALBUMS_DIR, 'logo.slug')));
    expect(logo.kind).toBe('album');
    if (logo.kind === 'album') {
      expect(logo.requiredShaderFlags & ShaderFlags.Stroke).toBeTruthy();
      expect(logo.meshVertices.length).toBeGreaterThan(0);
    }

    const cga = parseSlugFile(fs.readFileSync(path.join(ALBUMS_DIR, 'cga.slug')));
    expect(cga.kind).toBe('album');
    if (cga.kind === 'album') {
      expect(cga.requiredShaderFlags & ShaderFlags.Gradient).toBeTruthy();
      expect(cga.requiredShaderFlags & ShaderFlags.EvenOdd).toBeTruthy();
      expect(cga.requiredShaderFlags & ShaderFlags.Linear).toBeTruthy();
    }
  });

  it('parses precompiled outlineGlyphs, OTLN metrics, and non-fan hexagon triangulations in gillbd.slug', () => {
    const buf = fs.readFileSync(path.join(FONTS_DIR, 'gillbd.slug'));
    const gill = parseSlugFont(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));
    expect(gill.outlineGlyphs).toBeDefined();
    expect(gill.outlineGlyphs!.length).toBe(gill.glyphs.length);
    expect(gill.metrics.outlineSize).toBeCloseTo(0.04, 4);
    expect(gill.metrics.outlineMiterLimit).toBeCloseTo(1.75, 4);
    expect(gill.metrics.outlineJoin).toBe('bevel');

    const gO = gill.getGlyphIndex('O'.codePointAt(0)!);
    expect(gill.glyphs[gO].polygon.length).toBe(12); // 6-vertex optimal hexagon
    expect(gill.glyphs[gO].polygonTriangulation).toBeGreaterThanOrEqual(8);
    expect(gill.glyphs[gO].polygonTriangulation).toBeLessThanOrEqual(15);

    const outO = gill.outlineGlyphs![gO];
    expect(outO.bandCountX).toBeGreaterThan(0);
    expect(outO.bounds.maxX).toBeGreaterThan(gill.glyphs[gO].bounds.maxX);
    expect(outO.bounds.minX).toBeLessThan(gill.glyphs[gO].bounds.minX);
  });
});
