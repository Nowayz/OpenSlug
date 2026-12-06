/**
 * Official SlugDemo Showcase Pages Rebuilt on OpenSlug WebGPU.
 *
 * Recreates the exact feature demonstrations reverse-engineered from SlugVulkan.exe
 * using the real `.slug` fonts & vector albums from `../Fonts/` and `../Albums/`,
 * plus runtime SVG/Stroke/Gradient vector builders and a live TTF/SVG sandbox!
 */

import {
  compileSvgToSlug,
  OpenSlugRenderer,
  OpenSlugTextObject,
  OpenSlugVectorBuilder,
  parseSlugOrOsf,
  ShaderFlags,
  type ColorRGBA,
  type OpenSlugGPUAlbum,
  type OpenSlugGPUMesh,
  type SlugAlbumData,
  type SlugFontData,
  type StrokeCap,
  type TextLayoutOptions,
} from '../index';
import mascotSvgRaw from '../../assets/openslug-mascot.svg?raw';

let cachedMascotResult: ReturnType<typeof compileSvgToSlug> | null = null;
function getCompiledMascot(): ReturnType<typeof compileSvgToSlug> {
  if (!cachedMascotResult) {
    cachedMascotResult = compileSvgToSlug(mascotSvgRaw, {
      pictureMode: true,
      curveFormat: 'rgba32float',
      polyVertexCount: 6,
    });
  }
  return cachedMascotResult;
}

export interface DemoAssets {
  fonts: Map<string, SlugFontData>;
  albums: Map<string, SlugAlbumData>;
  getFont(name: string): Promise<SlugFontData>;
  getAlbum(name: string): Promise<SlugAlbumData>;
}

export function createAssetLoader(): DemoAssets {
  const fonts = new Map<string, SlugFontData>();
  const albums = new Map<string, SlugAlbumData>();
  const pendingFonts = new Map<string, Promise<SlugFontData>>();
  const pendingAlbums = new Map<string, Promise<SlugAlbumData>>();

  const baseUrl = (import.meta.env.BASE_URL ?? './').replace(/\/?$/, '/');

  const fetchAssetBuf = async (rel: string): Promise<ArrayBuffer> => {
    const osfRel = rel.replace(/\.slug$/i, '.osf');
    const osfUrl = `${baseUrl}slug-assets/${osfRel}`;
    const res = await fetch(osfUrl);
    if (res.ok) return res.arrayBuffer();
    if (osfRel !== rel) {
      const slugUrl = `${baseUrl}slug-assets/${rel}`;
      const fallback = await fetch(slugUrl);
      if (fallback.ok) return fallback.arrayBuffer();
    }
    throw new Error(`Failed to fetch ${osfUrl} (${res.status})`);
  };

  return {
    fonts,
    albums,
    async getFont(name: string): Promise<SlugFontData> {
      // story.slug is byte-identical to arial.slug; share the cached asset to avoid duplicate download
      const canonical = name === 'story.slug' ? 'arial.slug' : name;
      const existing = fonts.get(canonical);
      if (existing) return existing;
      let inflight = pendingFonts.get(canonical);
      if (!inflight) {
        inflight = fetchAssetBuf(`Fonts/${canonical}`)
          .then(async (buf) => {
            const parsed = await parseSlugOrOsf(buf);
            if (parsed.kind !== 'font') {
              throw new Error(`Expected font asset for Fonts/${canonical}, got ${parsed.kind}`);
            }
            fonts.set(canonical, parsed);
            return parsed;
          })
          .finally(() => {
            pendingFonts.delete(canonical);
          });
        pendingFonts.set(canonical, inflight);
      }
      return inflight;
    },
    async getAlbum(name: string): Promise<SlugAlbumData> {
      const existing = albums.get(name);
      if (existing) return existing;
      let inflight = pendingAlbums.get(name);
      if (!inflight) {
        inflight = fetchAssetBuf(`Albums/${name}`)
          .then(async (buf) => {
            const parsed = await parseSlugOrOsf(buf);
            if (parsed.kind !== 'album') {
              throw new Error(`Expected album asset for Albums/${name}, got ${parsed.kind}`);
            }
            albums.set(name, parsed);
            return parsed;
          })
          .finally(() => {
            pendingAlbums.delete(name);
          });
        pendingAlbums.set(name, inflight);
      }
      return inflight;
    },
  };
}

export interface PageSceneItem {
  kind: 'text' | 'album';
  text?: OpenSlugTextObject;
  album?: { gpu: OpenSlugGPUAlbum; mesh: OpenSlugGPUMesh };
  /** World-space position offset */
  x?: number;
  y?: number;
  scale?: number;
  extraShaderFlags?: number;
  /** Disable optical SLUG_WEIGHT boost (matches SlugVulkan.exe on shadows/outlines/emoji). */
  disableWeight?: boolean;
}

export interface BuiltPage {
  title: string;
  items: PageSceneItem[];
  /** Default camera bounds (scene width/height centered at 0,0) */
  sceneWidth: number;
  sceneHeight: number;
  /** Lock camera for pixel-aligned small text page if desired */
  isPixelAligned?: boolean;
  destroy(): void;
}

export interface DemoPageDescriptor {
  id: string;
  title: string;
  build(
    renderer: OpenSlugRenderer,
    assets: DemoAssets,
    darkTheme: boolean,
    extras?: {
      albumName?: string;
      sandboxText?: string;
      sandboxSvg?: string;
      sandboxCap?: StrokeCap;
      customFont?: SlugFontData | null;
      customAlbum?: SlugAlbumData | null;
      viewportW?: number;
      viewportH?: number;
      dpiScale?: number;
    }
  ): Promise<BuiltPage>;
}

export const ALL_ALBUM_FILES = [
  'openslug',
  'buttons.slug',
  'figure.slug',
  'slug.slug',
  'c4.slug',
  'transvoxel.slug',
  'openddl.slug',
  'binary.slug',
  'pga.slug',
  'cga.slug',
] as const;

function themeColors(dark: boolean) {
  return dark
    ? {
        ink: { r: 0.93, g: 0.95, b: 0.98, a: 1 } as ColorRGBA,
        heading: { r: 0.65, g: 0.72, b: 0.82, a: 1 } as ColorRGBA,
        sub: { r: 0.55, g: 0.62, b: 0.72, a: 1 } as ColorRGBA,
        accent: { r: 0.36, g: 0.74, b: 0.98, a: 1 } as ColorRGBA,
        rule: { r: 0.25, g: 0.3, b: 0.38, a: 1 } as ColorRGBA,
        shadow: { r: 0.0, g: 0.0, b: 0.0, a: 0.6 } as ColorRGBA,
        outline: { r: 0.24, g: 0.63, b: 0.89, a: 1 } as ColorRGBA,
      }
    : {
        ink: { r: 0.08, g: 0.1, b: 0.14, a: 1 } as ColorRGBA,
        heading: { r: 0.25, g: 0.25, b: 0.25, a: 1 } as ColorRGBA,
        sub: { r: 0.35, g: 0.38, b: 0.44, a: 1 } as ColorRGBA,
        accent: { r: 0.24, g: 0.63, b: 0.89, a: 1 } as ColorRGBA,
        rule: { r: 0.8, g: 0.83, b: 0.88, a: 1 } as ColorRGBA,
        shadow: { r: 0.0, g: 0.0, b: 0.0, a: 0.38 } as ColorRGBA,
        outline: { r: 0.24, g: 0.63, b: 0.89, a: 1 } as ColorRGBA,
      };
}

function makeDestroyer(items: PageSceneItem[]): () => void {
  return () => {
    for (const it of items) {
      if (it.text) it.text.destroy();
      if (it.album) it.album.mesh.destroy();
    }
  };
}

/** Helper to place the standard OpenSlug feature-page header + OpenSlug mascot mark! */
async function addFeatureHeader(
  renderer: OpenSlugRenderer,
  assets: DemoAssets,
  items: PageSceneItem[],
  pageNum: number,
  totalPages: number,
  subtitle: string,
  dark: boolean
): Promise<void> {
  const [arial, gill] = await Promise.all([
    assets.getFont('arial.slug'),
    assets.getFont('gillbd.slug'),
  ]);
  const tc = themeColors(dark);

  // Place OpenSlug mascot top-left (aligned beside the two-line header)
  const mascot = getCompiledMascot().album;
  const cb = mascot.pictures[0].contentBounds;
  const bw = Math.max(1, cb.maxX - cb.minX);
  const bh = Math.max(1, cb.maxY - cb.minY);
  const scale = Math.min(126 / bw, 78 / bh);
  const logoMesh = renderer.createAlbumMesh(mascot, {
    pictureIndex: 0,
    x: -378 - (cb.minX + bw * 0.5) * scale,
    y: 256 - (cb.minY + bh * 0.5) * scale,
    scaleX: scale,
    scaleY: scale,
  });
  items.push({ kind: 'album', album: { gpu: logoMesh.album, mesh: logoMesh.mesh }, disableWeight: true });

  const hdr = renderer.createText(
    gill,
    `OpenSlug WebGPU — ${subtitle}{#lead(1.15)}\n{#font('body');size(12);color(${Math.round(tc.sub.r * 255)},${Math.round(tc.sub.g * 255)},${Math.round(tc.sub.b * 255)})}(Page ${pageNum} of ${totalPages} — Press Space to advance · Drag to pan · Scroll to zoom infinitely · Right-drag for 3D)`,
    {
      fontSize: 22,
      color: tc.ink,
      originX: -295,
      originY: 262,
      fonts: { body: arial },
    }
  );
  items.push({ kind: 'text', text: hdr });
}

/** Helper to draw a labeled 2-column feature card (title + description + sample(s)). */
function addCard(
  renderer: OpenSlugRenderer,
  items: PageSceneItem[],
  headingFont: SlugFontData,
  bodyFont: SlugFontData,
  x: number,
  y: number,
  title: string,
  desc: string,
  samples: Array<{
    text: string;
    font?: SlugFontData;
    options?: TextLayoutOptions;
    dy: number;
    extraShaderFlags?: number;
    disableWeight?: boolean;
  }>,
  dark: boolean
): void {
  const tc = themeColors(dark);
  const hCol = `${Math.round(tc.heading.r * 255)},${Math.round(tc.heading.g * 255)},${Math.round(tc.heading.b * 255)}`;
  const sCol = `${Math.round(tc.sub.r * 255)},${Math.round(tc.sub.g * 255)},${Math.round(tc.sub.b * 255)}`;

  const headerObj = renderer.createText(
    headingFont,
    `{#color(${hCol})}${title}{#lead(1.05)}\n{#font('body');size(11.5);color(${sCol})}${desc}`,
    {
      fontSize: 16,
      maxWidth: 400,
      originX: x,
      originY: y,
      fonts: { body: bodyFont },
    }
  );
  items.push({ kind: 'text', text: headerObj });

  for (const s of samples) {
    const obj = renderer.createText(s.font ?? bodyFont, s.text, {
      fontSize: 24,
      color: tc.ink,
      originX: x,
      originY: y - s.dy,
      ...s.options,
    });
    items.push({
      kind: 'text',
      text: obj,
      extraShaderFlags: s.extraShaderFlags,
      disableWeight: s.disableWeight,
    });
  }
}

export const DEMO_PAGES: DemoPageDescriptor[] = [
  // =========================================================================
  // PAGE 1: Rendering & Typographic Features I
  // =========================================================================
  {
    id: 'features-1',
    title: '1. Features I — Styles, Transforms, Decorations & Emoji',
    async build(renderer, assets, dark) {
      const items: PageSceneItem[] = [];
      const [arial, gill, times, timesi, timesbd, consola, twemoji] = await Promise.all([
        assets.getFont('arial.slug'),
        assets.getFont('gillbd.slug'),
        assets.getFont('times.slug'),
        assets.getFont('timesi.slug'),
        assets.getFont('timesbd.slug'),
        assets.getFont('consola.slug'),
        assets.getFont('twemoji.slug'),
      ]);
      await addFeatureHeader(renderer, assets, items, 1, DEMO_PAGES.length, 'Rendering & Typographic Features', dark);

      const fontMap = { ital: timesi, bold: timesbd, code: consola };
      const fb = [twemoji];

      addCard(
        renderer, items, gill, arial, -440, 175,
        'Font Styles & Automatic Fallbacks',
        'Flexible mapping lets font type codes switch primary fonts and automatically resolve multicolor emoji fallbacks.',
        [{ text: "Regular {#font('ital')}italics {#font('bold')}bold {#font('code');size(20)}{code} 🐉 🥧 🥳", font: times, options: { fonts: fontMap, fallbackFonts: fb }, dy: 68 }],
        dark
      );

      addCard(
        renderer, items, gill, arial, 20, 175,
        'Stretch and Skew',
        'Glyphs can be transformed with arbitrary non-uniform stretch and oblique skew at the character level.',
        [
          { text: 'Text {#stretch(1.5)}stretched', dy: 64 },
          { text: 'Text {#skew(0.28)}skewed', dy: 102 },
        ],
        dark
      );

      addCard(
        renderer, items, gill, arial, -440, 15,
        'Text Decorations',
        'Analytic anti-aliased underline and strikethrough decorations rendered in the exact same GPU batch.',
        [
          { text: 'Text {#under(true)}underline{#under(false)} span', dy: 64 },
          { text: 'Text {#strike(true)}strikethrough{#strike(false)} span', dy: 102 },
        ],
        dark
      );

      addCard(
        renderer, items, gill, arial, 20, 15,
        'Tracking',
        'Tracking specifies extra space added or subtracted between consecutive glyphs in em units.',
        [
          { text: '{#track(-0.05)}Tight{#size(11);color(61,160,226);offset(0,0.2);track(0)}   (tracking -0.05)', dy: 64 },
          { text: '{#track(0.08)}Loose{#size(11);color(61,160,226);offset(0,0.2);track(0)}   (tracking +0.08)', dy: 102 },
        ],
        dark
      );

      addCard(
        renderer, items, gill, arial, -440, -145,
        'Multicolor Emoji & ZWJ Sequences',
        'Glyphs having multiple color layers and ZWJ compositions are rendered identically to ordinary vector glyphs.',
        [{ text: '👨‍🚀 🍕 🎄 😎 🐉 🏳️‍🌈 ❤️‍🔥', font: twemoji, options: { fontSize: 32, tracking: 0.14 }, dy: 76, disableWeight: true }],
        dark
      );

      addCard(
        renderer, items, gill, arial, 20, -145,
        'Skin Tone Modifiers',
        'OpenType sequence rules transform base human emoji + Fitzgerald modifiers into color-layered composites.',
        [
          { text: '{#track(0.14)}🖐🖐🏻🖐🏼🖐🏽🖐🏾🖐🏿', font: twemoji, options: { fontSize: 28 }, dy: 66, disableWeight: true },
          { text: '{#track(0.14)}👩‍🔬👩🏻‍🔬👩🏼‍🔬👩🏽‍🔬👩🏾‍🔬👩🏿‍🔬', font: twemoji, options: { fontSize: 28 }, dy: 106, disableWeight: true },
        ],
        dark
      );

      return { title: 'Features I', items, sceneWidth: 960, sceneHeight: 620, destroy: makeDestroyer(items) };
    },
  },

  // =========================================================================
  // PAGE 2: Advanced Typography (Kerning, Ligatures, Marks, Small Caps, Styles)
  // =========================================================================
  {
    id: 'features-2',
    title: '2. Features II — Kerning, Ligatures, Marks & Alternates',
    async build(renderer, assets, dark) {
      const items: PageSceneItem[] = [];
      const [arial, gill, minion, times] = await Promise.all([
        assets.getFont('arial.slug'),
        assets.getFont('gillbd.slug'),
        assets.getFont('minion.slug'),
        assets.getFont('times.slug'),
      ]);
      await addFeatureHeader(renderer, assets, items, 2, DEMO_PAGES.length, 'Advanced OpenType Shaping', dark);

      addCard(
        renderer, items, gill, arial, -440, 175,
        'Kerning',
        'Binary-searched kerning pairs from the .slug font adjust spacing between specific pairs like To, Wa, Av.',
        [
          { text: '{#kern(false)}“Too Wavy. AVATAR” {#size(11);color(61,160,226);offset(0,0.2)}(disabled)', font: times, dy: 64 },
          { text: '{#kern(true)}“Too Wavy. AVATAR” {#size(11);color(61,160,226);offset(0,0.2)}(enabled)', font: times, dy: 102 },
        ],
        dark
      );

      addCard(
        renderer, items, gill, arial, 20, 175,
        'Ligatures',
        'Specific sequences of glyphs (fi, fl, ff, ffi) are replaced with dedicated typographic substitutes.',
        [
          { text: '{#seq(false)}The firefly craft. {#size(11);color(61,160,226);offset(0,0.2)}(disabled)', font: minion, dy: 64 },
          { text: '{#seq(true)}The firefly craft. {#size(11);color(61,160,226);offset(0,0.2)}(enabled)', font: minion, dy: 102 },
        ],
        dark
      );

      addCard(
        renderer, items, gill, arial, -440, 15,
        'Combining Diacritic Marks',
        'Combining marks attach accurately to base glyphs using .slug Base and Mark Anchor tables.',
        [
          { text: '{#mark(false)}S◌̧◌̄◌́l◌̊u◌̠◌̌◌̈g◌̃◌̻ {#size(11);color(61,160,226);offset(0,0.2)}(unattached)', font: arial, dy: 64 },
          { text: '{#mark(true)}Ş̄́l̊ǔ̠̈g̻̃ {#size(11);color(61,160,226);offset(0,0.2)}(anchored)', font: arial, dy: 104 },
        ],
        dark
      );

      addCard(
        renderer, items, gill, arial, 20, 15,
        'Small Caps',
        'Dedicated small capital glyph alternates provide optically balanced proportions.',
        [
          { text: 'Small Caps {#size(11);color(61,160,226);offset(0,0.2)}(disabled)', font: minion, dy: 64 },
          { text: '{#smallcap(true)}Small Caps {#smallcap(false);size(11);color(61,160,226);offset(0,0.2)}(enabled)', font: minion, dy: 102 },
        ],
        dark
      );

      addCard(
        renderer, items, gill, arial, -440, -145,
        'Stylistic Variants',
        'Alternate stylistic sets encoded inside the font can be activated dynamically per span.',
        [
          { text: '{#size(22)}Arial Ijqy69 {#size(11);color(61,160,226);offset(0,0.2)}(default)', font: arial, dy: 64 },
          { text: '{#size(22);style(3)}Arial Ijqy69 {#style(0);size(11);color(61,160,226);offset(0,0.2)}(style 3)', font: arial, dy: 102 },
        ],
        dark
      );

      addCard(
        renderer, items, gill, arial, 20, -145,
        'Case-Sensitive Forms',
        'Punctuation brackets and hyphens shift vertically to optically align with ALL-CAPS text.',
        [
          { text: '[(ALL-CAPS)] {#size(11);color(61,160,226);offset(0,0.2)}(disabled)', font: minion, dy: 64 },
          { text: '{#caseform(true)}[(ALL-CAPS)] {#caseform(false);size(11);color(61,160,226);offset(0,0.2)}(enabled)', font: minion, dy: 102 },
        ],
        dark
      );

      return { title: 'Features II', items, sceneWidth: 960, sceneHeight: 620, destroy: makeDestroyer(items) };
    },
  },

  // =========================================================================
  // PAGE 3: Scripts, Ordinals, Fractions & Figure Styles
  // =========================================================================
  {
    id: 'features-3',
    title: '3. Features III — Scripts, Ordinals, Fractions & Figures',
    async build(renderer, assets, dark) {
      const items: PageSceneItem[] = [];
      const [arial, gill, minion] = await Promise.all([
        assets.getFont('arial.slug'),
        assets.getFont('gillbd.slug'),
        assets.getFont('minion.slug'),
      ]);
      await addFeatureHeader(renderer, assets, items, 3, DEMO_PAGES.length, 'Mathematical Scripts & Figures', dark);

      addCard(
        renderer, items, gill, arial, -440, 175,
        'Subscripts & Superscripts',
        'Special OpenType subscript and superscript glyph alternates for chemical and footnote notation.',
        [
          { text: 'CH{#inf(true)}3{#inf(false)}CH{#inf(true)}2{#inf(false)}CH{#inf(true)}3{#inf(false)}', font: minion, dy: 64 },
          { text: 'Footnote{#sup(true)}5{#sup(false)}   E = mc{#sup(true)}2{#sup(false)}', font: minion, dy: 102 },
        ],
        dark
      );

      addCard(
        renderer, items, gill, arial, 20, 175,
        'Multi-Level Script Transforms',
        'Transform-based subscripts and superscripts stack cleanly multiple levels deep on any glyph.',
        [
          { text: 'Text{#script(-1)}Sub1{#script(-2)}Sub2{#script(-3)}Sub3', dy: 64 },
          { text: 'Text{#script(1)}Sup1{#script(2)}Sup2{#script(3)}Sup3', dy: 104 },
        ],
        dark
      );

      addCard(
        renderer, items, gill, arial, -440, 15,
        'Ordinals',
        'Raised typographic ordinal abbreviations substituted automatically after numeric digits.',
        [
          { text: '{#ord(false);propfig(true)}1st 2nd 3rd 4th {#size(11);color(61,160,226);offset(0,0.2)}(disabled)', font: minion, dy: 64 },
          { text: '{#ord(true);propfig(true)}1st 2nd 3rd 4th {#ord(false);size(11);color(61,160,226);offset(0,0.2)}(enabled)', font: minion, dy: 102 },
        ],
        dark
      );

      addCard(
        renderer, items, gill, arial, 20, 15,
        'Fractions',
        'Numerator, fraction slash, and denominator glyph substitutions form arbitrary stacked fractions.',
        [
          { text: '123/456  7/8 {#size(11);color(61,160,226);offset(0,0.2)}(disabled)', font: minion, dy: 64 },
          { text: '{#frac(true)}123/456  7/8 {#frac(false);size(11);color(61,160,226);offset(0,0.2)}(enabled)', font: minion, dy: 102 },
        ],
        dark
      );

      addCard(
        renderer, items, gill, arial, -440, -145,
        'Lining vs Old-Style Figures',
        'Select full-height lining numerals or descender/ascender old-style figures from the font.',
        [
          { text: '0123456789 {#size(11);color(61,160,226);offset(0,0.2)}(lining)', font: minion, dy: 64 },
          { text: '{#oldstyle(true)}0123456789 {#oldstyle(false);size(11);color(61,160,226);offset(0,0.2)}(old-style)', font: minion, dy: 102 },
        ],
        dark
      );

      addCard(
        renderer, items, gill, arial, 20, -145,
        'Tabular vs Proportional Figures',
        'Choose equal-width tabular numerals for tables or optically spaced proportional figures.',
        [
          { text: '0123456789 {#size(11);color(61,160,226);offset(0,0.2)}(tabular)', font: minion, dy: 64 },
          { text: '{#propfig(true)}0123456789 {#propfig(false);size(11);color(61,160,226);offset(0,0.2)}(proportional)', font: minion, dy: 102 },
        ],
        dark
      );

      return { title: 'Features III', items, sceneWidth: 960, sceneHeight: 620, destroy: makeDestroyer(items) };
    },
  },

  // =========================================================================
  // PAGE 4: Unicode, RTL, Cursive Joining & Bidirectional Layout
  // =========================================================================
  {
    id: 'features-4',
    title: '4. Features IV — Unicode, RTL, Arabic Joining & BiDi',
    async build(renderer, assets, dark) {
      const items: PageSceneItem[] = [];
      const [arial, gill, notocjk] = await Promise.all([
        assets.getFont('arial.slug'),
        assets.getFont('gillbd.slug'),
        assets.getFont('notocjk.slug'),
      ]);
      await addFeatureHeader(renderer, assets, items, 4, DEMO_PAGES.length, 'International & Bidirectional Text', dark);

      addCard(
        renderer, items, gill, arial, -440, 175,
        'Full Unicode Support (Greek, Cyrillic, CJK)',
        'Automatic multi-plane Unicode mapping and CJK fallback font batching.',
        [
          { text: 'Σύνθετη απόδοση γραμματοσειράς', options: { fontSize: 19 }, dy: 60 },
          { text: 'Улучшенный отрисовщик шрифтов', options: { fontSize: 19 }, dy: 90 },
          { text: '高级字体渲染和文本布局', options: { fontSize: 22, fallbackFonts: [notocjk] }, dy: 124 },
        ],
        dark
      );

      // On light background, use SlugVulkan.exe's exact SLUG_INVERSE_COVERAGE + MIN blend trick
      // (white vertex color -> min(dst, 1 - cov) = 1 - max(cov1, cov2)) for seam-free cursive overlap!
      const invCovFlags = !dark ? ShaderFlags.InverseCoverage : 0;
      const cursiveColor: ColorRGBA | undefined = !dark ? { r: 1, g: 1, b: 1, a: 1 } : undefined;

      addCard(
        renderer, items, gill, arial, 20, 175,
        'Right-to-Left Languages (Arabic & Hebrew)',
        'Automatic RTL visual ordering with seam-free Inverse-Coverage MIN blending on cursive strokes.',
        [
          {
            text: 'متقدمة تقديم الخط وتخطيط النص',
            options: { fontSize: 23, direction: 'rtl', align: 'right', maxWidth: 380, ...(cursiveColor ? { color: cursiveColor } : {}) },
            extraShaderFlags: invCovFlags,
            dy: 68,
          },
          {
            text: 'עיבוד גופן מתקדם ופריסת טקסט',
            options: { fontSize: 23, direction: 'rtl', align: 'right', maxWidth: 380, ...(cursiveColor ? { color: cursiveColor } : {}) },
            extraShaderFlags: invCovFlags,
            dy: 108,
          },
        ],
        dark
      );

      addCard(
        renderer, items, gill, arial, -440, -25,
        'Arabic Cursive Joining',
        'Contextual isolated/initial/medial/final forms & Lam-Alef ligatures with Inverse-Coverage overlap blending.',
        [
          { text: 'ت\u200cق\u200cد\u200cي\u200cم ا\u200cل\u200cخ\u200cط', options: { fontSize: 25 }, dy: 66 },
          {
            text: 'تقديم الخط',
            options: { fontSize: 25, ...(cursiveColor ? { color: cursiveColor } : {}) },
            extraShaderFlags: invCovFlags,
            dy: 108,
          },
        ],
        dark
      );

      addCard(
        renderer, items, gill, arial, 20, -25,
        'Bidirectional Layout',
        'Mixed RTL Arabic runs with embedded LTR Latin & technical terms (GPU, Bézier) on the same line.',
        [
          {
            text: 'تقديم الخط على GPU مباشرة من نقاط التحكم Bézier',
            options: { fontSize: 21, direction: 'rtl', align: 'right', maxWidth: 390, ...(cursiveColor ? { color: cursiveColor } : {}) },
            extraShaderFlags: invCovFlags,
            dy: 80,
          },
        ],
        dark
      );

      return { title: 'Features IV', items, sceneWidth: 960, sceneHeight: 620, destroy: makeDestroyer(items) };
    },
  },

  // =========================================================================
  // PAGE 5: Glyph Effects (Shadow/Outline) & Per-Glyph Circle Transforms
  // =========================================================================
  {
    id: 'features-5',
    title: '5. Features V — Glyph Effects & Text on a Circle',
    async build(renderer, assets, dark) {
      const items: PageSceneItem[] = [];
      const [arial, gill, timesbd] = await Promise.all([
        assets.getFont('arial.slug'),
        assets.getFont('gillbd.slug'),
        assets.getFont('timesbd.slug'),
      ]);
      await addFeatureHeader(renderer, assets, items, 5, DEMO_PAGES.length, 'Glyph Effects & Per-Glyph Transforms', dark);
      const tc = themeColors(dark);

      // Left column: Hard Shadow, Precompiled 1-Polygon Outline (`gillbd.slug` OTLN table), Both & Vertical Gradient!
      addCard(
        renderer, items, gill, arial, -440, 175,
        'Glyph Effects & Text Gradients',
        'Hard shadows, precompiled 1-polygon .slug outlines (OTLN table), combined effects, and linear vertical gradients.',
        [
          {
            text: 'Shadow',
            font: gill,
            options: {
              fontSize: 40,
              color: { r: 0.92, g: 0.34, b: 0.34, a: 1 },
              effects: { shadowOffsetX: 0.06, shadowOffsetY: -0.06, shadowColor: tc.shadow },
            },
            disableWeight: true,
            dy: 84,
          },
          {
            text: 'Outline',
            font: gill,
            options: {
              fontSize: 40,
              color: { r: 0.98, g: 0.85, b: 0.28, a: 1 },
              effects: { outlineWidth: 0.04, outlineColor: { r: 0.12, g: 0.2, b: 0.42, a: 1 } },
            },
            disableWeight: true,
            dy: 148,
          },
          {
            text: 'Both',
            font: gill,
            options: {
              fontSize: 40,
              color: { r: 0.32, g: 0.78, b: 0.96, a: 1 },
              effects: {
                shadowOffsetX: 0.075,
                shadowOffsetY: -0.075,
                shadowColor: tc.shadow,
                outlineWidth: 0.04,
                outlineColor: { r: 0.08, g: 0.12, b: 0.24, a: 1 },
              },
            },
            disableWeight: true,
            dy: 212,
          },
          {
            text: '{#grad(true);gcoord(0.0,0.68);color(28,96,238, 244,68,136)}Gradient',
            font: gill,
            options: {
              fontSize: 40,
              effects: { outlineWidth: 0.04, outlineColor: dark ? { r: 0.95, g: 0.97, b: 1, a: 0.9 } : { r: 0.1, g: 0.14, b: 0.28, a: 1 } },
            },
            disableWeight: true,
            dy: 278,
          },
        ],
        dark
      );

      // Right column: Text laid out on a circle with custom per-glyph transforms & vibrant HSV colors!
      addCard(
        renderer, items, gill, arial, 20, 175,
        'Per-Glyph Transforms',
        'Text laid out along a circle with custom per-glyph rotations and colors while preserving kerning.',
        [],
        dark
      );

      const circleText = 'Text laid out on a circle with custom per-glyph transforms.  •  ';
      const radius = 128;
      const cx = 215;
      const cy = -42;

      const circleObj = renderer.createText(timesbd, circleText, {
        fontSize: 20,
        color: tc.ink,
        glyphTransform(info) {
          const frac = info.totalWidth > 0 ? (info.x + info.advance * 0.5) / info.totalWidth : 0;
          const angle = Math.PI * 0.5 - frac * Math.PI * 2;
          const hue = (frac * 360) % 360;
          // Crisp HSV -> RGB color ramp
          const h6 = hue / 60;
          const x = 1 - Math.abs((h6 % 2) - 1);
          let r = 0, g = 0, b = 0;
          if (h6 < 1) { r = 1; g = x; }
          else if (h6 < 2) { r = x; g = 1; }
          else if (h6 < 3) { g = 1; b = x; }
          else if (h6 < 4) { g = x; b = 1; }
          else if (h6 < 5) { r = x; b = 1; }
          else { r = 1; b = x; }

          return {
            x: cx + Math.cos(angle) * radius - Math.cos(angle - Math.PI * 0.5) * (info.advance * 0.5),
            y: cy + Math.sin(angle) * radius - Math.sin(angle - Math.PI * 0.5) * (info.advance * 0.5),
            rotation: angle - Math.PI * 0.5,
            color: {
              r: dark ? 0.35 + r * 0.65 : r * 0.78,
              g: dark ? 0.35 + g * 0.65 : g * 0.68,
              b: dark ? 0.35 + b * 0.65 : b * 0.85,
              a: 1,
            },
          };
        },
      });
      items.push({ kind: 'text', text: circleObj });

      // Decorative ring guide via OpenSlugVectorBuilder!
      const ringBuilder = new OpenSlugVectorBuilder('rgba32float');
      ringBuilder.strokeSVGPath(
        `M ${cx - radius + 12} ${cy} A ${radius - 12} ${radius - 12} 0 1 0 ${cx + radius - 12} ${cy} A ${radius - 12} ${radius - 12} 0 1 0 ${cx - radius + 12} ${cy} Z`,
        { width: 2.0, dashArray: [8, 6], cap: 'round', color: tc.rule }
      );
      const ringAlbum = ringBuilder.build();
      const ringGpu = renderer.createAlbumMesh(ringAlbum);
      items.push({ kind: 'album', album: { gpu: ringGpu.album, mesh: ringGpu.mesh } });

      return { title: 'Features V', items, sceneWidth: 960, sceneHeight: 620, destroy: makeDestroyer(items) };
    },
  },

  // =========================================================================
  // PAGE 6: Vector Strokes (Caps, Joins, Dashing) & Fill Gradients (Linear & Radial)
  // =========================================================================
  {
    id: 'features-6',
    title: '6. Features VI — Stroke Caps, Joins, Dashing & Gradients',
    async build(renderer, assets, dark) {
      const items: PageSceneItem[] = [];
      const [arial, gill] = await Promise.all([
        assets.getFont('arial.slug'),
        assets.getFont('gillbd.slug'),
      ]);
      await addFeatureHeader(renderer, assets, items, 6, DEMO_PAGES.length, 'Runtime Vector Strokes & Gradients', dark);

      addCard(renderer, items, gill, arial, -440, 175, 'Direct-Stroke Caps (SLUG_STROKE)', 'Flat, square, round, and triangle caps compiled to direct 3–5 curve ribbon quads (zero band lookups).', [], dark);
      addCard(renderer, items, gill, arial, 20, 175, 'Direct-Stroke Joins', 'Exact miter, bevel, and tangent-clipped round joins with outward-bowed seam closure.', [], dark);
      addCard(renderer, items, gill, arial, -440, -45, 'Gauss-Legendre Dashing', '16-interval 2-point Gauss-Legendre arc-length dashing with exact quadratic blossom sub-curves.', [], dark);
      addCard(renderer, items, gill, arial, 20, -45, 'Linear-RGB Gradients & Even-Odd', 'Hardware GPU linear & radial gradients (linear RGB stops) plus even-odd self-intersecting star fills.', [], dark);

      const vb = new OpenSlugVectorBuilder('rgba32float');
      const accent = { r: 0.24, g: 0.63, b: 0.89, a: 1 };
      const coral = { r: 0.92, g: 0.36, b: 0.38, a: 1 };
      const emerald = { r: 0.18, g: 0.72, b: 0.52, a: 1 };
      const violet = { r: 0.54, g: 0.42, b: 0.94, a: 1 };

      // 1. Stroke Caps: Flat, Square, Round, Triangle
      const caps: Array<{ cap: StrokeCap; label: string; y: number; col: ColorRGBA }> = [
        { cap: 'flat', label: 'Flat', y: 112, col: accent },
        { cap: 'square', label: 'Square', y: 80, col: emerald },
        { cap: 'round', label: 'Round', y: 48, col: coral },
        { cap: 'triangle', label: 'Triangle', y: 16, col: violet },
      ];
      for (const c of caps) {
        vb.strokePolyline([{ x: -425, y: c.y }, { x: -165, y: c.y }], {
          width: 14,
          cap: c.cap,
          color: c.col,
        });
        items.push({
          kind: 'text',
          text: renderer.createText(arial, c.label, {
            fontSize: 12,
            color: themeColors(dark).accent,
            originX: -140,
            originY: c.y - 4,
          }),
        });
      }

      // 2. Stroke Joins: Miter, Bevel, Round
      const joins: Array<{ join: 'miter' | 'bevel' | 'round'; label: string; x: number; col: ColorRGBA }> = [
        { join: 'miter', label: 'Miter', x: 55, col: accent },
        { join: 'bevel', label: 'Bevel', x: 190, col: coral },
        { join: 'round', label: 'Round', x: 325, col: emerald },
      ];
      for (const j of joins) {
        vb.strokePolyline(
          [{ x: j.x - 28, y: 20 }, { x: j.x + 12, y: 115 }, { x: j.x + 55, y: 20 }],
          { width: 16, join: j.join, cap: 'flat', miterLimit: 8, color: j.col }
        );
        items.push({
          kind: 'text',
          text: renderer.createText(arial, j.label, {
            fontSize: 12,
            color: themeColors(dark).accent,
            originX: j.x,
            originY: 0,
          }),
        });
      }

      // 3. Stroke Dashing (curved wave + sharp zigzag)
      vb.strokeSVGPath('M -430 -130 C -360 -80 -280 -180 -210 -130 S -110 -80 -75 -130', {
        width: 10,
        cap: 'round',
        dashArray: [22, 14, 6, 14],
        color: coral,
      });
      vb.strokePolyline(
        [{ x: -430, y: -195 }, { x: -330, y: -165 }, { x: -230, y: -210 }, { x: -130, y: -165 }, { x: -75, y: -195 }],
        { width: 8, cap: 'triangle', join: 'round', dashArray: [18, 12], color: accent }
      );

      // 4. Fill Gradients (Linear rounded rect, Radial sphere, Even-Odd 5-point Star with linear gradient!)
      vb.fillRect(30, -210, 120, 95, {
        radius: 16,
        gradient: {
          kind: 'linear',
          x0: 30, y0: -210, x1: 150, y1: -115,
          color1: { r: 0.14, g: 0.45, b: 0.96, a: 1 },
          color2: { r: 0.96, g: 0.34, b: 0.62, a: 1 },
        },
      });
      vb.fillCircle(230, -162, 50, 50, {
        gradient: {
          kind: 'radial',
          x0: 214, y0: -144, x1: 230, y1: -162, radius: 68,
          color1: { r: 1.0, g: 0.98, b: 0.82, a: 1 },
          color2: { r: 0.12, g: 0.56, b: 0.88, a: 1 },
        },
      });
      // Self-intersecting 5-point star using EVENODD fill rule + linear gradient!
      const starPts: string[] = [];
      for (let k = 0; k < 5; k++) {
        const idx = (k * 2) % 5;
        const ang = Math.PI * 0.5 + (idx / 5) * Math.PI * 2;
        const px = 360 + Math.cos(ang) * 52;
        const py = -162 + Math.sin(ang) * 52;
        starPts.push(`${k === 0 ? 'M' : 'L'} ${px.toFixed(2)} ${py.toFixed(2)}`);
      }
      vb.fillSVGPath(starPts.join(' ') + ' Z', {
        evenOdd: true,
        gradient: {
          kind: 'linear',
          x0: 310, y0: -210, x1: 410, y1: -110,
          color1: { r: 1.0, g: 0.82, b: 0.14, a: 1 },
          color2: { r: 0.94, g: 0.28, b: 0.18, a: 1 },
        },
      });

      const album = vb.build();
      const gpuAlbum = renderer.createAlbumMesh(album);
      items.push({ kind: 'album', album: { gpu: gpuAlbum.album, mesh: gpuAlbum.mesh } });

      return { title: 'Features VI', items, sceneWidth: 960, sceneHeight: 620, destroy: makeDestroyer(items) };
    },
  },

  // =========================================================================
  // PAGE 7: Technical Vector Diagram (`figure.slug`) + Rich Typeset Caption
  // =========================================================================
  {
    id: 'figure-8-8',
    title: '7. Figure 8.8 — Technical Diagram + Math Typesetting',
    async build(renderer, assets, dark) {
      const items: PageSceneItem[] = [];
      const [times, timesbd, timesi, math5b, twemoji, figAlbum] = await Promise.all([
        assets.getFont('times.slug'),
        assets.getFont('timesbd.slug'),
        assets.getFont('timesi.slug'),
        assets.getFont('math5b.slug'),
        assets.getFont('twemoji.slug'),
        assets.getAlbum('figure.slug'),
      ]);
      const tc = themeColors(dark);

      // Center `figure.slug` content bounds cleanly above the caption!
      const cb = figAlbum.pictures[0].contentBounds;
      const figW = cb.maxX - cb.minX;
      const scale = 1.45;
      const figMesh = renderer.createAlbumMesh(figAlbum, {
        pictureIndex: 0,
        x: -cb.minX * scale - (figW * scale) * 0.5,
        y: -cb.minY * scale - 25,
        scaleX: scale,
        scaleY: scale,
      });
      items.push({ kind: 'album', album: { gpu: figMesh.album, mesh: figMesh.mesh } });

      const caption =
        "{#font('bold')}Figure 8.8.{#font(0)} In a view frustum with an oblique near clipping plane {#font('bold')}k{#font(0)} and far plane {#font('bold')}f{#font(0)}, the depth bounds [{#font('ital')}z{#font(0);script(-1)}min{#script(0)}, {#font('ital')}z{#font(0);script(-1)}max{#script(0)}] for a point light of radius {#font('ital')}r{#font(0)} centered at the position {#font('math')}l{#font(0)} in camera space are determined by finding planes of constant depth that are tangent to the light’s bounding sphere. The heavy gray line is the culling boundary inside which {#font('math')}l{#font(0)} is assumed to be located. The red circle represents a cylinder of radius {#font('ital')}r{#font(0)} centered on the line where {#font('bold')}k{#font(0)} intersects the {#font('ital')}x{#font(0)}-{#font('ital')}y{#font(0)} plane. When {#font('math')}l{#font(0)} is inside this cylinder, there are no solutions because the discriminant {#font('ital')}d{#font(0)} of the polynomial in Equation (8.40) is negative. 😎🎉";

      const captionObj = renderer.createText(times, caption, {
        fontSize: 15.5,
        lineHeight: 1.32,
        maxWidth: 740,
        align: 'justify',
        color: tc.ink,
        originX: -370,
        originY: -68,
        fonts: { bold: timesbd, ital: timesi, math: math5b },
        fallbackFonts: [twemoji],
      });
      items.push({ kind: 'text', text: captionObj });

      return { title: 'Figure 8.8', items, sceneWidth: 940, sceneHeight: 640, destroy: makeDestroyer(items) };
    },
  },

  // =========================================================================
  // PAGE 8: Extreme Complexity Decorative Fonts
  // =========================================================================
  {
    id: 'decorative-fonts',
    title: '8. Extreme Complexity Fonts — Chalk, Jokerman, Wildwood',
    async build(renderer, assets, dark) {
      const items: PageSceneItem[] = [];
      const [gill, chalk, jokerman, royal, scratch, webs, wildwood] = await Promise.all([
        assets.getFont('gillbd.slug'),
        assets.getFont('chalk.slug'),
        assets.getFont('jokerman.slug'),
        assets.getFont('royal.slug'),
        assets.getFont('scratch.slug'),
        assets.getFont('webs.slug'),
        assets.getFont('wildwood.slug'),
      ]);
      const tc = themeColors(dark);

      const rows: Array<{ name: string; font: SlugFontData; y: number; color: ColorRGBA; size: number }> = [
        { name: 'Chalk', font: chalk, y: 220, color: dark ? { r: 0.96, g: 0.82, b: 0.42, a: 1 } : { r: 0.16, g: 0.2, b: 0.3, a: 1 }, size: 32 },
        { name: 'Jokerman', font: jokerman, y: 126, color: { r: 0.88, g: 0.32, b: 0.48, a: 1 }, size: 30 },
        { name: 'Royal', font: royal, y: 32, color: { r: 0.36, g: 0.48, b: 0.92, a: 1 }, size: 30 },
        { name: 'Scratch', font: scratch, y: -62, color: { r: 0.16, g: 0.68, b: 0.56, a: 1 }, size: 32 },
        { name: 'Webs', font: webs, y: -156, color: tc.ink, size: 32 },
        { name: 'Wildwood', font: wildwood, y: -250, color: { r: 0.72, g: 0.42, b: 0.18, a: 1 }, size: 32 },
      ];

      for (const r of rows) {
        // Render font name label in Gill Sans Bold so uppercase-only decorative fonts never emit .notdef boxes
        items.push({
          kind: 'text',
          text: renderer.createText(gill, r.name, {
            fontSize: 13,
            color: tc.heading,
            originX: -440,
            originY: r.y + 34,
          }),
        });
        items.push({
          kind: 'text',
          text: renderer.createText(r.font, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', {
            fontSize: r.size,
            color: r.color,
            originX: -440,
            originY: r.y - 4,
          }),
        });
      }

      return { title: 'Decorative Fonts', items, sceneWidth: 980, sceneHeight: 620, destroy: makeDestroyer(items) };
    },
  },

  // =========================================================================
  // PAGE 9: Multicolor Emoji ZWJ Showcase (Twemoji + Segoe UI Emoji)
  // =========================================================================
  {
    id: 'emoji-showcase',
    title: '9. Color Emoji Wall — Twemoji & Segoe UI Emoji (ZWJ)',
    async build(renderer, assets, dark) {
      const items: PageSceneItem[] = [];
      const [gill, twemoji, seguiemj] = await Promise.all([
        assets.getFont('gillbd.slug'),
        assets.getFont('twemoji.slug'),
        assets.getFont('seguiemj.slug'),
      ]);
      const tc = themeColors(dark);

      const line1 = '👨‍🎓 👩‍🎓 👨‍⚖ 👩‍⚖ 👨‍🌾 👩‍🌾 👨‍🍳 👩‍🍳 👨‍🔧 👩‍🔧 👨‍🏭 👩‍🏭 👨‍💼 👩‍💼 👨‍⚕ 👩‍⚕ 👨‍🔬 👩‍🔬 👨‍💻 👩‍💻 👨‍🎤 👩‍🎤';
      const line2 = '👨‍🎨 👩‍🎨 👨‍✈ 👩‍✈ 👨‍🚀 👩‍🚀 👨‍🚒 👩‍🚒 👨‍🏫 👩‍🏫 😵‍💫 😶‍🌫 😮‍💨 ❤️‍🔥 ❤️‍🩹 🐻‍❄ 🏳️‍🌈 🏴‍☠';

      items.push({
        kind: 'text',
        text: renderer.createText(gill, 'Twemoji (11,740 vector glyphs · COLR/CPAL + ZWJ)', {
          fontSize: 18, color: tc.heading, originX: -460, originY: 220,
        }),
      });
      items.push({
        kind: 'text',
        text: renderer.createText(twemoji, `${line1}\n${line2}`, {
          fontSize: 28, lineHeight: 1.55, originX: -460, originY: 162,
        }),
        disableWeight: true,
      });

      items.push({
        kind: 'text',
        text: renderer.createText(gill, 'Segoe UI Emoji (27,645 vector glyphs · Zoom 100x to inspect crisp curves!)', {
          fontSize: 18, color: tc.heading, originX: -460, originY: -15,
        }),
      });
      items.push({
        kind: 'text',
        text: renderer.createText(seguiemj, `${line1}\n${line2}`, {
          fontSize: 24.5, lineHeight: 1.55, originX: -460, originY: -72,
        }),
        disableWeight: true,
      });

      return { title: 'Color Emoji', items, sceneWidth: 1000, sceneHeight: 600, destroy: makeDestroyer(items) };
    },
  },

  // =========================================================================
  // PAGE 10: Vector Albums Gallery (All 10 Official `.slug` Albums!)
  // =========================================================================
  {
    id: 'albums',
    title: '10. Vector Albums — OpenSlug, Slug Algorithm, C4, Transvoxel, PGA, CGA',
    async build(renderer, assets, _dark, extras) {
      const items: PageSceneItem[] = [];
      const albumName = extras?.albumName ?? 'slug.slug';
      const album = albumName === 'openslug'
        ? getCompiledMascot().album
        : await assets.getAlbum(albumName);

      if (albumName === 'buttons.slug') {
        // Render all 4 icons in buttons.slug side by side!
        for (let p = 0; p < album.pictures.length; p++) {
          const m = renderer.createAlbumMesh(album, {
            pictureIndex: p,
            x: -320 + p * 180,
            y: -60,
            scaleX: 1.9,
            scaleY: 1.9,
          });
          items.push({ kind: 'album', album: { gpu: m.album, mesh: m.mesh } });
        }
        return { title: `Album: ${albumName}`, items, sceneWidth: 880, sceneHeight: 420, destroy: makeDestroyer(items) };
      }

      const pic = album.pictures[0];
      const cb = pic.contentBounds;
      const w = Math.max(cb.maxX - cb.minX, 1);
      const h = Math.max(cb.maxY - cb.minY, 1);
      const targetH = 480;
      const targetW = 840;
      const scale = Math.min(targetW / w, targetH / h);

      const m = renderer.createAlbumMesh(album, {
        pictureIndex: 0,
        x: -((cb.minX + cb.maxX) * 0.5) * scale,
        y: -((cb.minY + cb.maxY) * 0.5) * scale - 24,
        scaleX: scale,
        scaleY: scale,
      });
      items.push({ kind: 'album', album: { gpu: m.album, mesh: m.mesh } });

      return {
        title: `Album: ${albumName}`,
        items,
        sceneWidth: Math.max(w * scale * 1.15, 640),
        sceneHeight: Math.max(h * scale * 1.24, 580),
        destroy: makeDestroyer(items),
      };
    },
  },

  // =========================================================================
  // PAGE 11: Pixel-Aligned Small UI Text (Arial 12..8, Times 12..8)
  // =========================================================================
  {
    id: 'pixel-aligned',
    title: '11. Pixel-Aligned Small UI Text (8px – 12px)',
    async build(renderer, assets, dark, extras) {
      const items: PageSceneItem[] = [];
      const [arial, times] = await Promise.all([
        assets.getFont('arial.slug'),
        assets.getFont('times.slug'),
      ]);
      const tc = themeColors(dark);
      const dpi = extras?.dpiScale ?? (window.devicePixelRatio || 1);

      items.push({
        kind: 'text',
        text: renderer.createText(
          arial,
          'Baseline and cap height are snapped directly via fontSize = capPx / capHeight (exact SlugVulkan.exe formula).\nOptical Weight (SLUG_WEIGHT = sqrt coverage) is ON by default — press W to compare!',
          { capHeightPx: 11 / dpi, lineHeight: 1.55, color: tc.heading, originX: -360, originY: 215, pixelAlign: true, dpiScale: dpi }
        ),
      });

      const capHeights = [12, 11, 10, 9, 8, 7, 6];
      let y = 140;
      for (const capPx of capHeights) {
        items.push({
          kind: 'text',
          text: renderer.createText(
            arial,
            `Arial cap ${capPx}px  •  ABCDEFGHIJKLMNOPQRSTUVWXYZ  abcdefghijklmnopqrstuvwxyz  0123456789`,
            { capHeightPx: capPx / dpi, color: tc.ink, originX: -360, originY: y, pixelAlign: true, dpiScale: dpi }
          ),
        });
        y -= Math.round((capPx * 1.45 + 9) * dpi) / dpi;
      }

      y -= 18;
      for (const capPx of capHeights) {
        items.push({
          kind: 'text',
          text: renderer.createText(
            times,
            `Times cap ${capPx}px  •  ABCDEFGHIJKLMNOPQRSTUVWXYZ  abcdefghijklmnopqrstuvwxyz  0123456789`,
            { capHeightPx: capPx / dpi, color: tc.ink, originX: -360, originY: y, pixelAlign: true, dpiScale: dpi }
          ),
        });
        y -= Math.round((capPx * 1.45 + 9) * dpi) / dpi;
      }

      return {
        title: 'Pixel-Aligned UI Text',
        items,
        sceneWidth: (extras?.viewportW ?? 1280) / dpi,
        sceneHeight: (extras?.viewportH ?? 720) / dpi,
        isPixelAligned: true,
        destroy: makeDestroyer(items),
      };
    },
  },

  // =========================================================================
  // PAGE 12: Rich Formatted Story (`story.slug`)
  // =========================================================================
  {
    id: 'story',
    title: '12. Justified Long-Form Story — Gus Graves',
    async build(renderer, assets, dark) {
      const items: PageSceneItem[] = [];
      const [storyFont, gill] = await Promise.all([
        assets.getFont('story.slug'),
        assets.getFont('gillbd.slug'),
      ]);
      const tc = themeColors(dark);

      items.push({
        kind: 'text',
        text: renderer.createText(gill, 'Timber Valley — Long-Form Justified Typesetting', {
          fontSize: 22, color: tc.heading, originX: -370, originY: 235,
        }),
      });

      const story =
        'Your name is Gus Graves, and you’re a firefighter in the small town of Timber Valley, where the largest employer is the mysterious research division of the MGL Corporation, a powerful and notoriously secretive player in the military-industrial complex. It’s sunset on Halloween, and just as you’re getting ready for a stream of trick-or-treaters at home, your chief calls you into the station. There’s a massive blaze at the MGL building on the edge of town. You jump off the fire engine as it rolls up to the inferno and gasp not only at the incredible size of the fire but at the strange beams of light brilliantly flashing through holes in the building’s crumbling walls. As you approach the structure for a closer look, the wall and floor of the building collapse to expose a vast underground chamber where all kinds of debris are being pulled into a blinding light at the center of a giant metallic ring. The ground begins to fall beneath your feet, and you try to scurry up the steepening slope to escape, but it’s too late. You’re pulled into the device alongside some mangled equipment and the bodies of lab technicians who didn’t survive the accident. You see your fire engine gravitating toward you as you accelerate into a tunnel of light.\nAfter a few seconds, you slam to the ground in a grassy meadow. It’s raining debris and corpses through a portal not far above you. You see the fire engine falling toward you and roll out of the way just in time to avoid being crushed. You pull yourself up off the ground and take a look around. You’re not in Timber Valley any more. You can see only dense forest in every direction, but there are some dirt paths leading into the woods indicating some kind of recent activity by local inhabitants. The portal soon closes, leaving only a bunch of smoldering junk, your wrecked fire engine, and the remains of some unfortunate MGL workers behind. {#under(true)}You’re on your own.';

      items.push({
        kind: 'text',
        text: renderer.createText(storyFont, story, {
          fontSize: 16,
          lineHeight: 1.42,
          paragraphSpacing: 1.5,
          indent: 2.0,
          maxWidth: 740,
          align: 'justify',
          color: tc.ink,
          originX: -370,
          originY: 185,
        }),
      });

      return { title: 'Formatted Story', items, sceneWidth: 920, sceneHeight: 620, destroy: makeDestroyer(items) };
    },
  },

  // =========================================================================
  // PAGE 13: Interactive Live Compiler Studio (Markup + SVG + Drag-Drop .ttf/.slug)
  // =========================================================================
  {
    id: 'sandbox',
    title: '13. Live Studio — Markup, SVG Paths & Runtime TTF Compiler',
    async build(renderer, assets, dark, extras) {
      const items: PageSceneItem[] = [];
      const [arial, timesbd, timesi, twemoji] = await Promise.all([
        assets.getFont('arial.slug'),
        assets.getFont('timesbd.slug'),
        assets.getFont('timesi.slug'),
        assets.getFont('twemoji.slug'),
      ]);
      const primary = extras?.customFont ?? arial;
      const tc = themeColors(dark);

      const text = extras?.sandboxText ?? 'OpenSlug WebGPU Live Studio';
      items.push({
        kind: 'text',
        text: renderer.createText(primary, text, {
          fontSize: 24,
          lineHeight: 1.38,
          maxWidth: 480,
          color: tc.ink,
          originX: -450,
          originY: 185,
          fonts: { bold: timesbd, ital: timesi },
          fallbackFonts: [twemoji],
        }),
      });

      if (extras?.customAlbum) {
        const alb = extras.customAlbum;
        if (alb.pictures.length > 0) {
          const cb = alb.pictures[0].contentBounds;
          const bw = Math.max(1e-3, cb.maxX - cb.minX);
          const bh = Math.max(1e-3, cb.maxY - cb.minY);
          const s = Math.min(340 / bw, 230 / bh);
          const m = renderer.createAlbumMesh(alb, {
            pictureIndex: 0,
            x: -240 - (cb.minX + bw * 0.5) * s,
            y: -140 - (cb.minY + bh * 0.5) * s,
            scaleX: s,
            scaleY: s,
          });
          items.push({ kind: 'album', album: { gpu: m.album, mesh: m.mesh }, disableWeight: true });
        } else if (alb.shapes.length > 0) {
          const sb = alb.shapes[0].bounds;
          const bw = Math.max(1e-3, sb.maxX - sb.minX);
          const bh = Math.max(1e-3, sb.maxY - sb.minY);
          const s = Math.min(200 / bw, 200 / bh);
          const m = renderer.createAlbumMesh(alb, {
            shapeIndex: 0,
            x: -240 - (sb.minX + bw * 0.5) * s,
            y: -140 - (sb.minY + bh * 0.5) * s,
            scaleX: s,
            scaleY: s,
          });
          items.push({ kind: 'album', album: { gpu: m.album, mesh: m.mesh }, disableWeight: true });
        }
      } else {
        const svgPath = extras?.sandboxSvg?.trim();
        if (svgPath) {
          try {
            const vb = new OpenSlugVectorBuilder('rgba32float');
            vb.strokeSVGPath(svgPath, {
              width: 14,
              cap: extras?.sandboxCap ?? 'round',
              join: 'round',
              color: { r: 1, g: 1, b: 1, a: 1 },
              gradient: {
                kind: 'linear',
                x0: 0, y0: -50, x1: 240, y1: 50,
                color1: { r: 0.22, g: 0.65, b: 0.96, a: 1 },
                color2: { r: 0.94, g: 0.34, b: 0.56, a: 1 },
              },
            });
            const album = vb.build();
            const m = renderer.createAlbumMesh(album, { x: -420, y: -120, scaleX: 1.7, scaleY: 1.7 });
            items.push({ kind: 'album', album: { gpu: m.album, mesh: m.mesh } });
          } catch {
            // Ignore malformed SVG while user is typing
          }
        }
      }

      return {
        title: 'Live Studio',
        items,
        sceneWidth: 960,
        sceneHeight: 600,
        extraShaderFlags: ShaderFlags.Gradient,
        destroy: makeDestroyer(items),
      } as BuiltPage;
    },
  },

  // =========================================================================
  // PAGE 14: OpenSlug Vector Mascot ("Sluggy" — Curves, Gradients & Direct Strokes)
  // =========================================================================
  {
    id: 'mascot',
    title: '14. OpenSlug Mascot — Vector Curves & Gradients',
    async build(renderer, assets, dark) {
      const items: PageSceneItem[] = [];
      const [gill, arial] = await Promise.all([
        assets.getFont('gillbd.slug'),
        assets.getFont('arial.slug'),
      ]);
      const tc = themeColors(dark);

      const compiled = getCompiledMascot();
      const cb = compiled.album.pictures[0].contentBounds;
      const bw = Math.max(1, cb.maxX - cb.minX);
      const bh = Math.max(1, cb.maxY - cb.minY);
      const scale = Math.min(680 / bw, 395 / bh);
      const mascotMesh = renderer.createAlbumMesh(compiled.album, {
        pictureIndex: 0,
        x: -(cb.minX + bw * 0.5) * scale,
        y: 44 - (cb.minY + bh * 0.5) * scale,
        scaleX: scale,
        scaleY: scale,
      });
      items.push({
        kind: 'album',
        album: { gpu: mascotMesh.album, mesh: mascotMesh.mesh },
        disableWeight: true,
      });

      items.push({
        kind: 'text',
        text: renderer.createText(gill, 'Meet Sluggy — OpenSlug WebGPU Mascot', {
          fontSize: 28,
          align: 'center',
          color: tc.heading,
          originX: 0,
          originY: -224,
        }),
      });

      const st = compiled.stats;
      items.push({
        kind: 'text',
        text: renderer.createText(
          arial,
          `Compiled live from openslug-mascot.svg → .slug v7.6 (${(st.outputBytes / 1024).toFixed(1)} KiB) · ${st.shapeCount} shapes · ${st.meshTriangleCount} stroke tris · 19 gradients · Press F (wireframe) or T (theme)`,
          {
            fontSize: 12.5,
            align: 'center',
            color: tc.sub,
            originX: 0,
            originY: -254,
          }
        ),
      });

      return {
        title: 'OpenSlug Mascot',
        items,
        sceneWidth: 960,
        sceneHeight: 620,
        destroy: makeDestroyer(items),
      };
    },
  },
];
