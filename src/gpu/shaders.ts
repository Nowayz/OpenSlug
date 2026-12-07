/**
 * OpenSlug WebGPU Shaders (WGSL).
 *
 * Adapted from the public-domain Slug algorithm (Eric Lengyel, MIT/Apache-2.0 reference shaders)
 * and engineered natively for WebGPU:
 * - Single unified WGSL shader module specialized via pipeline `override` constants
 *   (replacing 256 precompiled SPIR-V binaries with zero-overhead dead-code elimination).
 * - Uses `textureLoad` on `texture_2d<f32>` (`rgba16float` or `rgba32float`, `unfilterable-float`)
 *   and `texture_2d<u32>` (`rg16uint`, `uint`) — requires ZERO optional WebGPU extensions!
 * - `fwidth()` placed strictly in uniform control flow for full Dawn / Naga / WebKit validation.
 * - Optional vertex-stage sRGB->Linear conversion (`LINEAR_VERTEX_COLOR`) preserves full
 *   perceptual precision while keeping vertices at a compact 68-byte stride (`unorm8x4` color).
 * - Built-in analytic anti-aliased solid quad path (`glyph.z == 0xFFFF`) for underlines,
 *   strikethroughs, highlights, and cursors inside the exact same draw batch.
 */

export const OPENSLUG_WGSL = /* wgsl */ `
override ENABLE_WEIGHT: bool = false;
// When true alongside ENABLE_WEIGHT, smoothly scales the sqrt(cov) weight boost by ink luminance
// so dark ink on light backgrounds keeps full optical weight while light ink on dark stays linear.
override ADAPTIVE_WEIGHT: bool = false;
override ENABLE_SUPER: bool = false;
override ENABLE_LINEAR: bool = false;
override ENABLE_STROKE: bool = false;
override ENABLE_GRADIENT: bool = false;
override ENABLE_EVENODD: bool = false;
override ENABLE_MULTICOLOR: bool = false;
// 0 = standard alpha (rgb, a * vA), 1 = premultiplied (rgb * a, a * vA), 2 = inverse (rgb * (1-a), a * vA)
override COVERAGE_MODE: u32 = 0u;
// Convert unorm8x4 sRGB vertex color to linear in vertex stage when rendering to *-srgb targets
override LINEAR_VERTEX_COLOR: bool = false;

const LOG_BAND_TEXTURE_WIDTH: u32 = 12u;
const BAND_TEXTURE_MASK: i32 = (1 << 12u) - 1;
const SOLID_QUAD_SENTINEL: i32 = 0xFFFF;

struct SlugUniforms {
  m0: vec4<f32>,
  m1: vec4<f32>,
  m2: vec4<f32>,
  m3: vec4<f32>,
  viewport: vec2<f32>,
  _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> params: SlugUniforms;
@group(1) @binding(0) var curveTexture: texture_2d<f32>;
@group(1) @binding(1) var bandTexture: texture_2d<u32>;
// Bound only by fs_main_backdrop pipelines (Group 2 is omitted from standard fs_main pipeline layouts).
@group(2) @binding(0) var backdropTexture: texture_2d<f32>;

struct VertexInput {
  @location(0) pos: vec4<f32>, // xy = object pos, zw = outward miter dilation normal
  @location(1) tex: vec2<f32>, // em coords
  @location(2) loc: vec2<u32>, // x = glyphLoc, y = bandMaxFlags (raw uint32x2 — immune to float denormal FTZ)
  @location(3) jac: vec4<f32>, // inverse 2x2 Jacobian (j00, j01, j10, j11)
  @location(4) bnd: vec4<f32>, // (bandScaleX, bandScaleY, bandOffsetX, bandOffsetY)
  @location(5) col: vec4<f32>, // RGBA color (unorm8x4)
};

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) texcoord: vec2<f32>,
  @location(2) @interpolate(flat) banding: vec4<f32>,
  @location(3) @interpolate(flat) glyph: vec4<i32>,
};

fn srgb_channel_to_linear(c: f32) -> f32 {
  if (c <= 0.04045) {
    return c / 12.92;
  }
  return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    srgb_channel_to_linear(rgb.x),
    srgb_channel_to_linear(rgb.y),
    srgb_channel_to_linear(rgb.z)
  );
}

fn slug_dilate(
  pos: vec4<f32>,
  tex: vec2<f32>,
  jac: vec4<f32>,
  m0: vec4<f32>,
  m1: vec4<f32>,
  m3: vec4<f32>,
  dim: vec2<f32>,
  vpos: ptr<function, vec2<f32>>
) -> vec2<f32> {
  let nLenSq = dot(pos.zw, pos.zw);
  if (nLenSq < 1e-12) {
    *vpos = pos.xy;
    return tex;
  }
  let n = pos.zw * inverseSqrt(nLenSq);
  let s = dot(m3.xy, pos.xy) + m3.w;
  let t = dot(m3.xy, n);

  let u = (s * dot(m0.xy, n) - t * (dot(m0.xy, pos.xy) + m0.w)) * dim.x;
  let v = (s * dot(m1.xy, n) - t * (dot(m1.xy, pos.xy) + m1.w)) * dim.y;

  let s2 = s * s;
  let st = s * t;
  let uv = u * u + v * v;
  let denom = uv - st * st;

  var d = vec2<f32>(0.0);
  if (abs(denom) > 1e-12) {
    d = pos.zw * (s2 * (st + sqrt(max(uv, 0.0))) / denom);
  }

  *vpos = pos.xy + d;
  return vec2<f32>(tex.x + dot(d, jac.xy), tex.y + dot(d, jac.zw));
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
  var out: VertexOutput;
  var p: vec2<f32>;

  out.texcoord = slug_dilate(
    in.pos,
    in.tex,
    in.jac,
    params.m0,
    params.m1,
    params.m3,
    params.viewport,
    &p
  );

  out.position = vec4<f32>(
    p.x * params.m0.x + p.y * params.m0.y + params.m0.w,
    p.x * params.m1.x + p.y * params.m1.y + params.m1.w,
    p.x * params.m2.x + p.y * params.m2.y + params.m2.w,
    p.x * params.m3.x + p.y * params.m3.y + params.m3.w
  );

  let gx = in.loc.x;
  let gy = in.loc.y;
  out.glyph = vec4<i32>(
    i32(gx & 0xFFFFu),
    i32(gx >> 16u),
    i32(gy & 0xFFFFu),
    i32(gy >> 16u)
  );
  out.banding = in.bnd;

  if (LINEAR_VERTEX_COLOR) {
    out.color = vec4<f32>(srgb_to_linear(in.col.rgb), in.col.a);
  } else {
    out.color = in.col;
  }
  return out;
}

fn calc_root_code(y1: f32, y2: f32, y3: f32) -> u32 {
  let i1 = bitcast<u32>(y1) >> 31u;
  let i2 = bitcast<u32>(y2) >> 30u;
  let i3 = bitcast<u32>(y3) >> 29u;
  var shift = (i2 & 2u) | (i1 & ~2u);
  shift = (i3 & 4u) | (shift & ~4u);
  return (0x2E74u >> shift) & 0x0101u;
}

fn solve_horiz_poly(p12: vec4<f32>, p3: vec2<f32>) -> vec2<f32> {
  let a = p12.xy - p12.zw * 2.0 + p3;
  let b = p12.xy - p12.zw;
  let d = sqrt(max(b.y * b.y - a.y * p12.y, 0.0));

  var t1: f32;
  var t2: f32;
  if (abs(a.y) < (1.0 / 65536.0)) {
    let rb = 0.5 / select(b.y, 1.0, abs(b.y) < 1e-12);
    t1 = p12.y * rb;
    t2 = t1;
  } else {
    let ra = 1.0 / a.y;
    t1 = (b.y - d) * ra;
    t2 = (b.y + d) * ra;
  }
  return vec2<f32>(
    (a.x * t1 - b.x * 2.0) * t1 + p12.x,
    (a.x * t2 - b.x * 2.0) * t2 + p12.x
  );
}

fn solve_vert_poly(p12: vec4<f32>, p3: vec2<f32>) -> vec2<f32> {
  let a = p12.xy - p12.zw * 2.0 + p3;
  let b = p12.xy - p12.zw;
  let d = sqrt(max(b.x * b.x - a.x * p12.x, 0.0));

  var t1: f32;
  var t2: f32;
  if (abs(a.x) < (1.0 / 65536.0)) {
    let rb = 0.5 / select(b.x, 1.0, abs(b.x) < 1e-12);
    t1 = p12.x * rb;
    t2 = t1;
  } else {
    let ra = 1.0 / a.x;
    t1 = (b.x - d) * ra;
    t2 = (b.x + d) * ra;
  }
  return vec2<f32>(
    (a.y * t1 - b.y * 2.0) * t1 + p12.y,
    (a.y * t2 - b.y * 2.0) * t2 + p12.y
  );
}

fn calc_band_loc(glyphLoc: vec2<i32>, offset: u32) -> vec2<i32> {
  var loc = vec2<i32>(glyphLoc.x + i32(offset), glyphLoc.y);
  loc.y += loc.x >> LOG_BAND_TEXTURE_WIDTH;
  loc.x &= BAND_TEXTURE_MASK;
  return loc;
}

fn calc_coverage(xcov: f32, ycov: f32, xwgt: f32, ywgt: f32, flags: i32) -> f32 {
  var coverage = max(
    abs(xcov * xwgt + ycov * ywgt) / max(xwgt + ywgt, 1.0 / 65536.0),
    min(abs(xcov), abs(ycov))
  );

  if (ENABLE_EVENODD && ((flags & 0x1000) != 0)) {
    coverage = 1.0 - abs(1.0 - fract(coverage * 0.5) * 2.0);
  } else {
    coverage = saturate(coverage);
  }

  if (ENABLE_WEIGHT && !ADAPTIVE_WEIGHT) {
    coverage = sqrt(coverage);
  }
  return coverage;
}

fn apply_adaptive_weight(cov: f32, colorRgb: vec3<f32>) -> f32 {
  var lin = colorRgb;
  if (!LINEAR_VERTEX_COLOR) {
    lin = srgb_to_linear(colorRgb);
  }
  let luma = dot(lin, vec3<f32>(0.2126, 0.7152, 0.0722));
  let factor = 1.0 - smoothstep(0.05, 0.40, luma);
  return mix(cov, sqrt(cov), factor);
}

fn apply_backdrop_weight(cov: f32, colorRgb: vec3<f32>, colorAlpha: f32, bg: vec4<f32>) -> f32 {
  var fgLin = colorRgb;
  var bgLin = bg.rgb;
  if (!LINEAR_VERTEX_COLOR) {
    fgLin = srgb_to_linear(colorRgb);
    bgLin = srgb_to_linear(bg.rgb);
  }
  let bgA = saturate(bg.a);
  let bgUnpremul = select(vec3<f32>(0.0), bgLin / max(bgA, 1e-5), bgA > 1e-4);
  let fgEff = mix(bgUnpremul, fgLin, colorAlpha);
  let yF = max(dot(fgEff, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
  let yB = max(dot(bgUnpremul, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
  let f = sqrt(yF);
  let b = sqrt(yB);
  // Closed-form one-sided perceptual coverage adjustment along the linear RGB blend segment:
  // dark-on-light (b > f) matches P(Y)=sqrt(Y) perceptual midpoint with bounded slope <= 2 at cov=0;
  // light-on-dark and isoluminant pairs (f >= b) stay at exact physical coverage cov.
  let covBackdrop = cov + cov * (1.0 - cov) * max(b - f, 0.0) / (b + f + 1e-5);
  if (bgA >= 0.999) {
    return covBackdrop;
  }
  return mix(apply_adaptive_weight(cov, colorRgb), covBackdrop, bgA);
}

fn apply_layer_color(layerData: vec2<u32>, coverage: f32, finalColor: vec4<f32>) -> vec4<f32> {
  // Exact spirv/slug.frag parity: slugicon.exe stores SLUG_MULTICOLOR band-texture bytes
  // already converted to linear RGB (LUT 0x1400be8c0), and outputs premultiplied finalColor.
  let layerColor = vec3<f32>(
    f32(layerData.x & 0xFFu),
    f32(layerData.x >> 8u),
    f32(layerData.y & 0xFFu)
  ) * (1.0 / 255.0);
  return vec4<f32>(mix(finalColor.rgb, layerColor, coverage), saturate(finalColor.a + coverage));
}

fn eval_quadratic_bands(
  glyphLoc: vec2<i32>,
  pixelPos: vec2<f32>,
  emsPerPixel: vec2<f32>,
  pixelsPerEm: vec2<f32>,
  bandTransform: vec4<f32>,
  bandMax: vec2<i32>,
  flags: i32
) -> f32 {
  var xcov: f32 = 0.0;
  var xwgt: f32 = 0.0;
  var ycov: f32 = 0.0;
  var ywgt: f32 = 0.0;

  if (ENABLE_SUPER) {
    let sampleCount = clamp(vec2<i32>(emsPerPixel * 16.0 + 1.0), vec2<i32>(1), vec2<i32>(4));
    var rc = vec2<f32>(
      pixelPos.x,
      pixelPos.y - emsPerPixel.y * (f32(sampleCount.y - 1) / f32(sampleCount.y * 2))
    );
    let stepY = emsPerPixel.y / f32(sampleCount.y);

    for (var s: i32 = 0; s < sampleCount.y; s++) {
      let by = clamp(i32(rc.y * bandTransform.y + bandTransform.w), 0, bandMax.y);
      let hbandData = textureLoad(bandTexture, vec2<i32>(glyphLoc.x + by, glyphLoc.y), 0).xy;
      let hbandLoc = calc_band_loc(glyphLoc, hbandData.y);
      let hCount = i32(hbandData.x);

      for (var ci: i32 = 0; ci < hCount; ci++) {
        let curveLoc = vec2<i32>(textureLoad(bandTexture, vec2<i32>(hbandLoc.x + ci, hbandLoc.y), 0).xy);
        let p12 = textureLoad(curveTexture, curveLoc, 0) - vec4<f32>(rc, rc);
        let p3 = textureLoad(curveTexture, vec2<i32>(curveLoc.x + 1, curveLoc.y), 0).xy - rc;
        if (max(max(p12.x, p12.z), p3.x) * pixelsPerEm.x < -0.5) { break; }
        let code = calc_root_code(p12.y, p12.w, p3.y);
        if (code != 0u) {
          let r = solve_horiz_poly(p12, p3) * pixelsPerEm.x;
          if ((code & 1u) != 0u) {
            xcov += saturate(r.x + 0.5);
            xwgt = max(xwgt, saturate(1.0 - abs(r.x) * 2.0));
          }
          if (code > 1u) {
            xcov -= saturate(r.y + 0.5);
            xwgt = max(xwgt, saturate(1.0 - abs(r.y) * 2.0));
          }
        }
      }
      rc.y += stepY;
    }

    rc = vec2<f32>(
      pixelPos.x - emsPerPixel.x * (f32(sampleCount.x - 1) / f32(sampleCount.x * 2)),
      pixelPos.y
    );
    let stepX = emsPerPixel.x / f32(sampleCount.x);

    for (var s: i32 = 0; s < sampleCount.x; s++) {
      let bx = clamp(i32(rc.x * bandTransform.x + bandTransform.z), 0, bandMax.x);
      let vbandData = textureLoad(bandTexture, vec2<i32>(glyphLoc.x + bandMax.y + 1 + bx, glyphLoc.y), 0).xy;
      let vbandLoc = calc_band_loc(glyphLoc, vbandData.y);
      let vCount = i32(vbandData.x);

      for (var ci: i32 = 0; ci < vCount; ci++) {
        let curveLoc = vec2<i32>(textureLoad(bandTexture, vec2<i32>(vbandLoc.x + ci, vbandLoc.y), 0).xy);
        let p12 = textureLoad(curveTexture, curveLoc, 0) - vec4<f32>(rc, rc);
        let p3 = textureLoad(curveTexture, vec2<i32>(curveLoc.x + 1, curveLoc.y), 0).xy - rc;
        if (max(max(p12.y, p12.w), p3.y) * pixelsPerEm.y < -0.5) { break; }
        let code = calc_root_code(p12.x, p12.z, p3.x);
        if (code != 0u) {
          let r = solve_vert_poly(p12, p3) * pixelsPerEm.y;
          if ((code & 1u) != 0u) {
            ycov -= saturate(r.x + 0.5);
            ywgt = max(ywgt, saturate(1.0 - abs(r.x) * 2.0));
          }
          if (code > 1u) {
            ycov += saturate(r.y + 0.5);
            ywgt = max(ywgt, saturate(1.0 - abs(r.y) * 2.0));
          }
        }
      }
      rc.x += stepX;
    }

    xcov /= f32(sampleCount.y);
    ycov /= f32(sampleCount.x);
  } else {
    let bandIndex = clamp(vec2<i32>(pixelPos * bandTransform.xy + bandTransform.zw), vec2<i32>(0), bandMax);

    let hbandData = textureLoad(bandTexture, vec2<i32>(glyphLoc.x + bandIndex.y, glyphLoc.y), 0).xy;
    let hbandLoc = calc_band_loc(glyphLoc, hbandData.y);
    let hCount = i32(hbandData.x);

    for (var ci: i32 = 0; ci < hCount; ci++) {
      let curveLoc = vec2<i32>(textureLoad(bandTexture, vec2<i32>(hbandLoc.x + ci, hbandLoc.y), 0).xy);
      let p12 = textureLoad(curveTexture, curveLoc, 0) - vec4<f32>(pixelPos, pixelPos);
      let p3 = textureLoad(curveTexture, vec2<i32>(curveLoc.x + 1, curveLoc.y), 0).xy - pixelPos;
      if (max(max(p12.x, p12.z), p3.x) * pixelsPerEm.x < -0.5) { break; }
      let code = calc_root_code(p12.y, p12.w, p3.y);
      if (code != 0u) {
        let r = solve_horiz_poly(p12, p3) * pixelsPerEm.x;
        if ((code & 1u) != 0u) {
          xcov += saturate(r.x + 0.5);
          xwgt = max(xwgt, saturate(1.0 - abs(r.x) * 2.0));
        }
        if (code > 1u) {
          xcov -= saturate(r.y + 0.5);
          xwgt = max(xwgt, saturate(1.0 - abs(r.y) * 2.0));
        }
      }
    }

    let vbandData = textureLoad(bandTexture, vec2<i32>(glyphLoc.x + bandMax.y + 1 + bandIndex.x, glyphLoc.y), 0).xy;
    let vbandLoc = calc_band_loc(glyphLoc, vbandData.y);
    let vCount = i32(vbandData.x);

    for (var ci: i32 = 0; ci < vCount; ci++) {
      let curveLoc = vec2<i32>(textureLoad(bandTexture, vec2<i32>(vbandLoc.x + ci, vbandLoc.y), 0).xy);
      let p12 = textureLoad(curveTexture, curveLoc, 0) - vec4<f32>(pixelPos, pixelPos);
      let p3 = textureLoad(curveTexture, vec2<i32>(curveLoc.x + 1, curveLoc.y), 0).xy - pixelPos;
      if (max(max(p12.y, p12.w), p3.y) * pixelsPerEm.y < -0.5) { break; }
      let code = calc_root_code(p12.x, p12.z, p3.x);
      if (code != 0u) {
        let r = solve_vert_poly(p12, p3) * pixelsPerEm.y;
        if ((code & 1u) != 0u) {
          ycov -= saturate(r.x + 0.5);
          ywgt = max(ywgt, saturate(1.0 - abs(r.x) * 2.0));
        }
        if (code > 1u) {
          ycov += saturate(r.y + 0.5);
          ywgt = max(ywgt, saturate(1.0 - abs(r.y) * 2.0));
        }
      }
    }
  }

  return calc_coverage(xcov, ycov, xwgt, ywgt, flags);
}

fn eval_linear_bands(
  glyphLoc: vec2<i32>,
  pixelPos: vec2<f32>,
  emsPerPixel: vec2<f32>,
  pixelsPerEm: vec2<f32>,
  bandTransform: vec4<f32>,
  bandMax: vec2<i32>,
  flags: i32
) -> f32 {
  var xcov: f32 = 0.0;
  var xwgt: f32 = 0.0;
  var ycov: f32 = 0.0;
  var ywgt: f32 = 0.0;

  if (ENABLE_SUPER) {
    let sampleCount = clamp(vec2<i32>(emsPerPixel * 16.0 + 1.0), vec2<i32>(1), vec2<i32>(4));
    var rc = vec2<f32>(
      pixelPos.x,
      pixelPos.y - emsPerPixel.y * (f32(sampleCount.y - 1) / f32(sampleCount.y * 2))
    );
    let stepY = emsPerPixel.y / f32(sampleCount.y);

    for (var s: i32 = 0; s < sampleCount.y; s++) {
      let by = clamp(i32(rc.y * bandTransform.y + bandTransform.w), 0, bandMax.y);
      let hbandData = textureLoad(bandTexture, vec2<i32>(glyphLoc.x + by, glyphLoc.y), 0).xy;
      let hbandLoc = calc_band_loc(glyphLoc, hbandData.y);
      let hCount = i32(hbandData.x);

      for (var ci: i32 = 0; ci < hCount; ci++) {
        let curveLoc = vec2<i32>(textureLoad(bandTexture, vec2<i32>(hbandLoc.x + ci, hbandLoc.y), 0).xy);
        let p12 = textureLoad(curveTexture, curveLoc, 0) - vec4<f32>(rc, rc);
        if (max(p12.x, p12.z) * pixelsPerEm.x < -0.5) { break; }
        if ((bitcast<i32>(p12.y) ^ bitcast<i32>(p12.w)) < 0) {
          let r = (p12.x - p12.y * (p12.z - p12.x) / (p12.w - p12.y)) * pixelsPerEm.x;
          let sVal = saturate(r + 0.5);
          xcov += select(sVal, -sVal, p12.y < 0.0);
          xwgt = max(xwgt, saturate(1.0 - abs(r) * 2.0));
        }
      }
      rc.y += stepY;
    }

    rc = vec2<f32>(
      pixelPos.x - emsPerPixel.x * (f32(sampleCount.x - 1) / f32(sampleCount.x * 2)),
      pixelPos.y
    );
    let stepX = emsPerPixel.x / f32(sampleCount.x);

    for (var s: i32 = 0; s < sampleCount.x; s++) {
      let bx = clamp(i32(rc.x * bandTransform.x + bandTransform.z), 0, bandMax.x);
      let vbandData = textureLoad(bandTexture, vec2<i32>(glyphLoc.x + bandMax.y + 1 + bx, glyphLoc.y), 0).xy;
      let vbandLoc = calc_band_loc(glyphLoc, vbandData.y);
      let vCount = i32(vbandData.x);

      for (var ci: i32 = 0; ci < vCount; ci++) {
        let curveLoc = vec2<i32>(textureLoad(bandTexture, vec2<i32>(vbandLoc.x + ci, vbandLoc.y), 0).xy);
        let p12 = textureLoad(curveTexture, curveLoc, 0) - vec4<f32>(rc, rc);
        if (max(p12.y, p12.w) * pixelsPerEm.y < -0.5) { break; }
        if ((bitcast<i32>(p12.x) ^ bitcast<i32>(p12.z)) < 0) {
          let r = (p12.y - p12.x * (p12.w - p12.y) / (p12.z - p12.x)) * pixelsPerEm.y;
          let sVal = saturate(r + 0.5);
          ycov += select(sVal, -sVal, p12.z < 0.0);
          ywgt = max(ywgt, saturate(1.0 - abs(r) * 2.0));
        }
      }
      rc.x += stepX;
    }

    xcov /= f32(sampleCount.y);
    ycov /= f32(sampleCount.x);
  } else {
    let bandIndex = clamp(vec2<i32>(pixelPos * bandTransform.xy + bandTransform.zw), vec2<i32>(0), bandMax);

    let hbandData = textureLoad(bandTexture, vec2<i32>(glyphLoc.x + bandIndex.y, glyphLoc.y), 0).xy;
    let hbandLoc = calc_band_loc(glyphLoc, hbandData.y);
    let hCount = i32(hbandData.x);

    for (var ci: i32 = 0; ci < hCount; ci++) {
      let curveLoc = vec2<i32>(textureLoad(bandTexture, vec2<i32>(hbandLoc.x + ci, hbandLoc.y), 0).xy);
      let p12 = textureLoad(curveTexture, curveLoc, 0) - vec4<f32>(pixelPos, pixelPos);
      if (max(p12.x, p12.z) * pixelsPerEm.x < -0.5) { break; }
      if ((bitcast<i32>(p12.y) ^ bitcast<i32>(p12.w)) < 0) {
        let r = (p12.x - p12.y * (p12.z - p12.x) / (p12.w - p12.y)) * pixelsPerEm.x;
        let s = saturate(r + 0.5);
        xcov += select(s, -s, p12.y < 0.0);
        xwgt = max(xwgt, saturate(1.0 - abs(r) * 2.0));
      }
    }

    let vbandData = textureLoad(bandTexture, vec2<i32>(glyphLoc.x + bandMax.y + 1 + bandIndex.x, glyphLoc.y), 0).xy;
    let vbandLoc = calc_band_loc(glyphLoc, vbandData.y);
    let vCount = i32(vbandData.x);

    for (var ci: i32 = 0; ci < vCount; ci++) {
      let curveLoc = vec2<i32>(textureLoad(bandTexture, vec2<i32>(vbandLoc.x + ci, vbandLoc.y), 0).xy);
      let p12 = textureLoad(curveTexture, curveLoc, 0) - vec4<f32>(pixelPos, pixelPos);
      if (max(p12.y, p12.w) * pixelsPerEm.y < -0.5) { break; }
      if ((bitcast<i32>(p12.x) ^ bitcast<i32>(p12.z)) < 0) {
        let r = (p12.y - p12.x * (p12.w - p12.y) / (p12.z - p12.x)) * pixelsPerEm.y;
        let s = saturate(r + 0.5);
        ycov += select(s, -s, p12.z < 0.0);
        ywgt = max(ywgt, saturate(1.0 - abs(r) * 2.0));
      }
    }
  }

  return calc_coverage(xcov, ycov, xwgt, ywgt, flags);
}

fn eval_direct_stroke(
  glyphData: vec4<i32>,
  curveCount: i32,
  pixelPos: vec2<f32>,
  pixelsPerEm: vec2<f32>
) -> f32 {
  let endX = glyphData.x + curveCount;

  var xcov: f32 = 0.0;
  var xwgt: f32 = 0.0;
  var p12 = textureLoad(curveTexture, glyphData.xy, 0) - vec4<f32>(pixelPos, pixelPos);
  for (var ci: i32 = glyphData.x + 1; ci <= endX; ci++) {
    let p3 = textureLoad(curveTexture, vec2<i32>(ci, glyphData.y), 0) - vec4<f32>(pixelPos, pixelPos);
    let code = calc_root_code(p12.y, p12.w, p3.y);
    if (code != 0u) {
      let r = solve_horiz_poly(p12, p3.xy) * pixelsPerEm.x;
      if ((code & 1u) != 0u) {
        xcov += saturate(r.x + 0.5);
        xwgt = max(xwgt, saturate(1.0 - abs(r.x) * 2.0));
      }
      if (code > 1u) {
        xcov -= saturate(r.y + 0.5);
        xwgt = max(xwgt, saturate(1.0 - abs(r.y) * 2.0));
      }
    }
    p12 = p3;
  }

  var ycov: f32 = 0.0;
  var ywgt: f32 = 0.0;
  p12 = textureLoad(curveTexture, glyphData.xy, 0) - vec4<f32>(pixelPos, pixelPos);
  for (var ci: i32 = glyphData.x + 1; ci <= endX; ci++) {
    let p3 = textureLoad(curveTexture, vec2<i32>(ci, glyphData.y), 0) - vec4<f32>(pixelPos, pixelPos);
    let code = calc_root_code(p12.x, p12.z, p3.x);
    if (code != 0u) {
      let r = solve_vert_poly(p12, p3.xy) * pixelsPerEm.y;
      if ((code & 1u) != 0u) {
        ycov -= saturate(r.x + 0.5);
        ywgt = max(ywgt, saturate(1.0 - abs(r.x) * 2.0));
      }
      if (code > 1u) {
        ycov += saturate(r.y + 0.5);
        ywgt = max(ywgt, saturate(1.0 - abs(r.y) * 2.0));
      }
    }
    p12 = p3;
  }

  return calc_coverage(xcov, ycov, xwgt, ywgt, glyphData.w);
}

fn eval_slug_fragment(
  in: VertexOutput,
  renderCoord: vec2<f32>,
  emsPerPixel: vec2<f32>,
  pixelsPerEm: vec2<f32>,
  useBackdrop: bool,
  bg: vec4<f32>
) -> vec4<f32> {
  // Analytic anti-aliased solid quad fast path (underlines, strikethroughs, highlights)
  if (in.glyph.z == SOLID_QUAD_SENTINEL) {
    let lo = clamp(renderCoord - 0.5 * emsPerPixel, vec2<f32>(0.0), vec2<f32>(1.0));
    let hi = clamp(renderCoord + 0.5 * emsPerPixel, vec2<f32>(0.0), vec2<f32>(1.0));
    let aa = (hi - lo) * pixelsPerEm;
    var cov = aa.x * aa.y;
    if (ENABLE_WEIGHT) {
      if (useBackdrop) {
        cov = apply_backdrop_weight(cov, in.color.rgb, in.color.a, bg);
      } else if (ADAPTIVE_WEIGHT) {
        cov = apply_adaptive_weight(cov, in.color.rgb);
      } else {
        cov = sqrt(cov);
      }
    }
    let outA = cov * in.color.a;
    if (COVERAGE_MODE == 1u) {
      return vec4<f32>(in.color.rgb * cov, outA);
    }
    if (COVERAGE_MODE == 2u) {
      return vec4<f32>(in.color.rgb * (1.0 - cov), outA);
    }
    return vec4<f32>(in.color.rgb, outA);
  }

  let bandMax = vec2<i32>(in.glyph.z, in.glyph.w & 0x00FF);
  var color: vec4<f32>;

  let strokeCount = (in.glyph.w >> 9u) & 0x07;
  if (ENABLE_STROKE && strokeCount != 0) {
    let cov = eval_direct_stroke(in.glyph, strokeCount, renderCoord, pixelsPerEm);
    color = vec4<f32>(in.color.rgb, cov);
  } else {
    let isLinear = ENABLE_LINEAR && ((in.glyph.w & 0x0100) != 0);

    if (ENABLE_MULTICOLOR) {
      var finalColor = vec4<f32>(0.0);
      var colorLoc = in.glyph.xy;
      let layerCount = i32(textureLoad(bandTexture, colorLoc, 0).x);
      colorLoc.x += 1;
      for (var layer: i32 = 0; layer < layerCount; layer++) {
        let gLoc = vec2<i32>(textureLoad(bandTexture, colorLoc, 0).xy);
        let lData = textureLoad(bandTexture, vec2<i32>(colorLoc.x + 1, colorLoc.y), 0).xy;
        colorLoc.x += 2;
        var cov: f32;
        if (isLinear) {
          cov = eval_linear_bands(gLoc, renderCoord, emsPerPixel, pixelsPerEm, in.banding, bandMax, in.glyph.w);
        } else {
          cov = eval_quadratic_bands(gLoc, renderCoord, emsPerPixel, pixelsPerEm, in.banding, bandMax, in.glyph.w);
        }
        finalColor = apply_layer_color(lData, cov, finalColor);
      }
      color = finalColor;
    } else {
      var cov: f32;
      if (isLinear) {
        cov = eval_linear_bands(in.glyph.xy, renderCoord, emsPerPixel, pixelsPerEm, in.banding, bandMax, in.glyph.w);
      } else {
        cov = eval_quadratic_bands(in.glyph.xy, renderCoord, emsPerPixel, pixelsPerEm, in.banding, bandMax, in.glyph.w);
      }
      color = vec4<f32>(in.color.rgb, cov);
    }
  }

  var gradAlpha: f32 = 1.0;
  if (ENABLE_GRADIENT) {
    let gradType = in.glyph.w >> 13u;
    if (gradType != 0) {
      let gradLoc = vec2<i32>(textureLoad(bandTexture, vec2<i32>(in.glyph.x - 1, in.glyph.y), 0).xy);
      let gradGeom = textureLoad(curveTexture, gradLoc, 0).xyz;
      let gradColor1 = textureLoad(curveTexture, vec2<i32>(gradLoc.x + 1, gradLoc.y), 0);
      let gradColor2 = textureLoad(curveTexture, vec2<i32>(gradLoc.x + 2, gradLoc.y), 0);

      var t: f32;
      if (gradType == 1) {
        t = saturate(gradGeom.x * renderCoord.x + gradGeom.y * renderCoord.y + gradGeom.z);
      } else {
        t = min(length(vec2<f32>(renderCoord.x * gradGeom.z - gradGeom.x, renderCoord.y * gradGeom.z - gradGeom.y)), 1.0);
      }
      let gCol = mix(gradColor1, gradColor2, t);
      color = vec4<f32>(color.rgb * gCol.rgb, color.a);
      gradAlpha = gCol.a;
    }
  }

  if (ENABLE_WEIGHT && !ENABLE_MULTICOLOR) {
    if (useBackdrop) {
      color.a = apply_backdrop_weight(color.a, color.rgb, gradAlpha * in.color.a, bg);
    } else if (ADAPTIVE_WEIGHT) {
      color.a = apply_adaptive_weight(color.a, color.rgb);
    }
  }
  color.a *= gradAlpha;

  let finalAlpha = color.a * in.color.a;
  if (COVERAGE_MODE == 1u) {
    return vec4<f32>(color.rgb * color.a, finalAlpha);
  }
  if (COVERAGE_MODE == 2u) {
    return vec4<f32>(color.rgb * (1.0 - color.a), finalAlpha);
  }
  return vec4<f32>(color.rgb, finalAlpha);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
  // Derivatives MUST be evaluated in uniform control flow at entry!
  let renderCoord = in.texcoord;
  let emsPerPixel = max(fwidth(renderCoord), vec2<f32>(1e-6));
  let pixelsPerEm = 1.0 / emsPerPixel;
  return eval_slug_fragment(in, renderCoord, emsPerPixel, pixelsPerEm, false, vec4<f32>(0.0));
}

@fragment
fn fs_main_backdrop(in: VertexOutput) -> @location(0) vec4<f32> {
  // Derivatives MUST be evaluated in uniform control flow at entry!
  let renderCoord = in.texcoord;
  let emsPerPixel = max(fwidth(renderCoord), vec2<f32>(1e-6));
  let pixelsPerEm = 1.0 / emsPerPixel;
  let dims = vec2<i32>(textureDimensions(backdropTexture, 0));
  let coord = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max(dims - vec2<i32>(1), vec2<i32>(0)));
  let bg = textureLoad(backdropTexture, coord, 0);
  return eval_slug_fragment(in, renderCoord, emsPerPixel, pixelsPerEm, true, bg);
}
`;

/**
 * Debug wireframe shader (uses exact same vertex buffer & dilation math as OPENSLUG_WGSL
 * to visualize tight 3..6-vertex convex bounding polygons and dynamic half-pixel dilation!).
 */
export const OPENSLUG_WIREFRAME_WGSL = /* wgsl */ `
struct SlugUniforms {
  m0: vec4<f32>,
  m1: vec4<f32>,
  m2: vec4<f32>,
  m3: vec4<f32>,
  viewport: vec2<f32>,
  _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> params: SlugUniforms;

struct VertexInput {
  @location(0) pos: vec4<f32>,
  @location(1) tex: vec2<f32>,
  @location(2) loc: vec2<u32>,
  @location(3) jac: vec4<f32>,
  @location(4) bnd: vec4<f32>,
  @location(5) col: vec4<f32>,
};

fn slug_dilate_pos(
  pos: vec4<f32>,
  m0: vec4<f32>,
  m1: vec4<f32>,
  m3: vec4<f32>,
  dim: vec2<f32>
) -> vec2<f32> {
  let nLenSq = dot(pos.zw, pos.zw);
  if (nLenSq < 1e-12) {
    return pos.xy;
  }
  let n = pos.zw * inverseSqrt(nLenSq);
  let s = dot(m3.xy, pos.xy) + m3.w;
  let t = dot(m3.xy, n);
  let u = (s * dot(m0.xy, n) - t * (dot(m0.xy, pos.xy) + m0.w)) * dim.x;
  let v = (s * dot(m1.xy, n) - t * (dot(m1.xy, pos.xy) + m1.w)) * dim.y;
  let s2 = s * s;
  let st = s * t;
  let uv = u * u + v * v;
  let denom = uv - st * st;
  var d = vec2<f32>(0.0);
  if (abs(denom) > 1e-12) {
    d = pos.zw * (s2 * (st + sqrt(max(uv, 0.0))) / denom);
  }
  return pos.xy + d;
}

@vertex
fn vs_wire(in: VertexInput) -> @builtin(position) vec4<f32> {
  let p = slug_dilate_pos(in.pos, params.m0, params.m1, params.m3, params.viewport);
  return vec4<f32>(
    p.x * params.m0.x + p.y * params.m0.y + params.m0.w,
    p.x * params.m1.x + p.y * params.m1.y + params.m1.w,
    p.x * params.m2.x + p.y * params.m2.y + params.m2.w,
    p.x * params.m3.x + p.y * params.m3.y + params.m3.w
  );
}

@fragment
fn fs_wire() -> @location(0) vec4<f32> {
  return vec4<f32>(0.15, 0.85, 0.45, 0.85);
}
`;
