import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import {
  parseSlugFont,
  layoutText,
  parseRichText,
  createDefaultStyleState,
  shapeArabicCodePoints,
  reorderBidiLine,
  SLUG_VERTEX_STRIDE,
  SLUG_VERTEX_WORDS,
  TextFeatureFlags,
} from '../src/index';

const FONTS_DIR = path.resolve(__dirname, '../../Fonts');

describe('Rich Text Markup, BiDi/Arabic Shaping & Text Layout Engine', () => {
  const arial = parseSlugFont(fs.readFileSync(path.join(FONTS_DIR, 'arial.slug')));
  const timesbd = parseSlugFont(fs.readFileSync(path.join(FONTS_DIR, 'timesbd.slug')));
  const twemoji = parseSlugFont(fs.readFileSync(path.join(FONTS_DIR, 'twemoji.slug')));

  it('parses complex Slug {#...} rich-text markup tags accurately', () => {
    const runs = parseRichText(
      "Hello {#font('bold');size(40);color(255,0,128, 0,128,255);grad(true);gcoord(0.1,0.8);under(true);laymul(true);grid(true);dtls(true);hyphenminus(true)}World{#reset}!",
      createDefaultStyleState({ fontSize: 20 })
    );
    expect(runs.length).toBe(3);
    expect(runs[0].text).toBe('Hello ');
    expect(runs[1].text).toBe('World');
    expect(runs[1].style.fontKey).toBe('bold');
    expect(runs[1].style.fontSize).toBe(40);
    expect(runs[1].style.underline).toBe(true);
    expect(runs[1].style.color.r).toBeCloseTo(1, 3);
    expect(runs[1].style.color2.b).toBeCloseTo(1, 3);
    expect(runs[1].style.useGradient).toBe(true);
    expect(runs[1].style.gradY0).toBeCloseTo(0.1, 4);
    expect(runs[1].style.gradY1).toBeCloseTo(0.8, 4);
    expect(runs[1].style.laymul).toBe(true);
    expect(runs[1].style.gridMode).toBe(true);
    expect(runs[1].style.features & TextFeatureFlags.Dotless).toBeTruthy();
    expect(runs[1].style.features & TextFeatureFlags.HyphenMinus).toBeTruthy();
    expect(runs[2].text).toBe('!');
    expect(runs[2].style.fontKey).toBeNull();
    expect(runs[2].style.fontSize).toBe(20);
    expect(runs[2].style.underline).toBe(false);
    expect(runs[2].style.useGradient).toBe(false);
    expect(runs[2].style.gridMode).toBe(false);
  });

  it('shapes Arabic cursive joining and reorders mixed BiDi lines', () => {
    const arabic = Array.from('تقديم').map((c) => c.codePointAt(0)!);
    const shaped = shapeArabicCodePoints(arabic, true);
    expect(shaped.length).toBe(arabic.length);
    // Initial Teh -> U+FE97, Final Meem -> U+FEE2
    expect(shaped[0]).toBe(0xfe97);
    expect(shaped[shaped.length - 1]).toBe(0xfee2);

    const mixed = Array.from('أب GPU جد').map((c, idx) => ({
      item: c,
      codePoint: c.codePointAt(0)!,
      idx,
    }));
    const reordered = reorderBidiLine(mixed, 'rtl');
    const str = reordered.map((x) => x.item).join('');
    // Embedded 'GPU' stays left-to-right inside the RTL line!
    expect(str).toContain('GPU');
  });

  it('lays out multi-font rich text + emoji fallbacks + decorations into valid 68-byte GPU batches', () => {
    const res = layoutText(
      arial,
      "OpenSlug {#font('bold');under(true)}WebGPU{#font(0);under(false)} 🚀 👨‍🚀 🖐🏽",
      {
        fontSize: 32,
        fonts: { bold: timesbd },
        fallbackFonts: [twemoji],
        effects: { shadowOffsetX: 0.05, shadowOffsetY: -0.05, outlineWidth: 0.03 },
      }
    );

    // Expect 3 distinct font batches: arial, timesbd, twemoji!
    expect(res.batches.length).toBe(3);
    expect(res.glyphCount).toBeGreaterThan(10);

    for (const batch of res.batches) {
      expect(batch.mesh.vertices.byteLength).toBe(batch.mesh.vertexCount * SLUG_VERTEX_STRIDE);
      expect(batch.mesh.indexCount % 3).toBe(0);
      expect(batch.mesh.vertexCount).toBeGreaterThan(0);
    }

    // Verify underline solid quad sentinel (0xFFFF in glyph.z) was emitted in primary batch!
    const primaryBatch = res.batches.find((b) => b.font === arial)!;
    const u32 = new Uint32Array(primaryBatch.mesh.vertices);
    let foundSolidQuad = false;
    for (let v = 0; v < primaryBatch.mesh.vertexCount; v++) {
      if ((u32[v * 17 + 7] & 0xffff) === 0xffff) {
        foundSolidQuad = true;
        break;
      }
    }
    expect(foundSolidQuad).toBe(true);
  });

  it('wraps long paragraphs cleanly and respects maxWidth', () => {
    const res = layoutText(
      arial,
      'The quick brown fox jumps over the lazy dog while rendering razor-sharp vector text directly on the GPU.',
      { fontSize: 20, maxWidth: 260, align: 'justify' }
    );
    expect(res.lineCount).toBeGreaterThan(3);
    expect(res.bounds.maxX - res.bounds.minX).toBeLessThanOrEqual(290);
  });

  it('selects verified OpenType alternates in minion.slug (sup, inf, ord, frac, oldstyle, propfig, caseform)', () => {
    const minion = parseSlugFont(fs.readFileSync(path.join(FONTS_DIR, 'minion.slug')));

    // Subscript '3' descends below baseline; Superscript '5' rises above cap height
    const base3 = layoutText(minion, '3', { fontSize: 100 });
    const sub3 = layoutText(minion, '{#inf(true)}3', { fontSize: 100 });
    expect(sub3.bounds.minY).toBeLessThan(base3.bounds.minY - 5);
    expect(sub3.bounds.maxY).toBeLessThan(base3.bounds.maxY - 25);

    const base5 = layoutText(minion, '5', { fontSize: 100 });
    const sup5 = layoutText(minion, '{#sup(true)}5', { fontSize: 100 });
    expect(sup5.bounds.minY).toBeGreaterThan(base5.bounds.minY + 30);
    expect(sup5.bounds.maxY).toBeGreaterThan(base5.bounds.maxY + 8);

    // Proportional figures narrow '1' compared to tabular '1'
    const tab1 = layoutText(minion, '1111', { fontSize: 100 });
    const prop1 = layoutText(minion, '{#propfig(true)}1111', { fontSize: 100 });
    expect(prop1.bounds.maxX - prop1.bounds.minX).toBeLessThan(tab1.bounds.maxX - tab1.bounds.minX - 40);

    // Old-style '3' descends below baseline while lining '3' sits on baseline
    const old3 = layoutText(minion, '{#oldstyle(true)}3', { fontSize: 100 });
    expect(old3.bounds.minY).toBeLessThan(base3.bounds.minY - 10);

    // Case-sensitive '[' shifts upward relative to default '['
    const defBracket = layoutText(minion, '[', { fontSize: 100 });
    const caseBracket = layoutText(minion, '{#caseform(true)}[', { fontSize: 100 });
    expect(caseBracket.bounds.maxY).toBeGreaterThan(defBracket.bounds.maxY + 3);

    // Ordinals raise 'st' in '1st' without altering '1'
    const plainOrd = layoutText(minion, '1st', { fontSize: 100 });
    const raisedOrd = layoutText(minion, '{#ord(true)}1st', { fontSize: 100 });
    expect(raisedOrd.bounds.maxX - raisedOrd.bounds.minX).toBeLessThan(plainOrd.bounds.maxX - plainOrd.bounds.minX);

    // Fractions compress '123/456' width via numerator/slash/denominator alternates
    const plainFrac = layoutText(minion, '123/456', { fontSize: 100 });
    const trueFrac = layoutText(minion, '{#frac(true)}123/456', { fontSize: 100 });
    expect(trueFrac.bounds.maxX - trueFrac.bounds.minX).toBeLessThan(plainFrac.bounds.maxX - plainFrac.bounds.minX - 80);
  });

  it('uses precompiled 1-polygon outlineGlyphs, vertical text gradients, capHeightPx, and grid mode', () => {
    const gill = parseSlugFont(fs.readFileSync(path.join(FONTS_DIR, 'gillbd.slug')));

    // Precompiled 1-polygon outlines in gillbd.slug should emit ~2x verts (1 outline + 1 fill), NOT 13x!
    const plain = layoutText(gill, 'Outline', { fontSize: 40 });
    const outlined = layoutText(gill, 'Outline', {
      fontSize: 40,
      effects: { outlineWidth: 0.04, outlineColor: { r: 0, g: 0, b: 0, a: 1 } },
    });
    expect(outlined.batches[0].mesh.vertexCount).toBeLessThan(plain.batches[0].mesh.vertexCount * 2.5);
    expect(outlined.batches[0].mesh.vertexCount).toBeGreaterThan(plain.batches[0].mesh.vertexCount * 1.5);

    // Vertical text gradient interpolates vertex RGBA8 colors from bottom (red) to top (blue)
    const grad = layoutText(gill, '{#grad(true);gcoord(0,0.7);color(255,0,0, 0,0,255)}H', { fontSize: 50 });
    const f32 = new Float32Array(grad.batches[0].mesh.vertices);
    const u32 = new Uint32Array(grad.batches[0].mesh.vertices);
    let sawRedBottom = false;
    let sawBlueTop = false;
    for (let v = 0; v < grad.batches[0].mesh.vertexCount; v++) {
      const emY = f32[v * SLUG_VERTEX_WORDS + 5];
      const packed = u32[v * SLUG_VERTEX_WORDS + 16];
      const r = packed & 0xff;
      const b = (packed >>> 16) & 0xff;
      if (emY <= 0.1 && r > 200 && b < 50) sawRedBottom = true;
      if (emY >= 0.6 && b > 200 && r < 50) sawBlueTop = true;
    }
    expect(sawRedBottom).toBe(true);
    expect(sawBlueTop).toBe(true);

    // Exact capHeightPx scaling: cap-height of 'H' matches target capHeightPx
    const snapped = layoutText(arial, 'H', { capHeightPx: 10 });
    expect(snapped.bounds.maxY - snapped.bounds.minY).toBeCloseTo(10, 0);

    // Monospace centered gridMode advances uniformly by tracking regardless of glyph advanceWidth
    const grid = layoutText(arial, '{#grid(true);track(1.0)}III', { fontSize: 20 });
    const prop = layoutText(arial, 'III', { fontSize: 20 });
    expect(grid.bounds.maxX - grid.bounds.minX).toBeGreaterThan((prop.bounds.maxX - prop.bounds.minX) * 2);
  });
});
