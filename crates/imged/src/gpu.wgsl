// GPU compositing for the canvas (see renderer_gpu.rs).
//
// Layers are composited into a premultiplied Rgba16Float canvas with
// "over" blending, which gives the same result as the CPU compositor's
// straight-alpha `over`. Filter layers read the result so far and write the
// filtered version into the other of two canvas textures. The display pass
// applies the view exposure / sRGB encoding and writes premultiplied 8-bit
// values, exactly like the CPU renderer's Color32 tiles.
//
// Live previews (imged_core::ops::transform::LiveEffect) are drawn from
// the layer textures: `fs_fx` adjusts a layer (or cuts the selection out of
// it), `fs_warp` maps it through a homography. Thumbnails are built by
// halving layers (`fs_down`, like mipmap levels) and drawing the small
// versions (`fs_small`).

struct Params {
    // x, y, w, h of the layer (canvas pixels)
    rect: vec4<f32>,
    // canvas width, height, layer opacity, mode (0 pixels, 1 filter everywhere, 2 filter masked by the layer's alpha)
    canvas: vec4<f32>,
    // exposure, brightness, contrast, gamma  (display pass: gain, sRGB encode)
    adj0: vec4<f32>,
    // hue, saturation, alpha offset, flags (1 adjust, 2 invert, 4 levels, 8 swap)
    adj1: vec4<f32>,
    // levels low, high, swap channel a, swap channel b
    extra: vec4<f32>,
    // Rows of the inverse homography (canvas -> canvas) of a warp.
    inv0: vec4<f32>,
    inv1: vec4<f32>,
    inv2: vec4<f32>,
    // x, y, w, h of the warped layer (canvas pixels)
    src: vec4<f32>,
    // x, y, w, h of the selection mask (canvas pixels)
    mask_rect: vec4<f32>,
    // fs_fx: mode (0 adjust, 1 cut out the selection), mask on, -, clamp to 0..1
    // fs_warp: -, mask on, bilinear
    // fs_down: premultiply the source, factor (1 or 2)
    fx: vec4<f32>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(1) @binding(0) var layer_tex: texture_2d<f32>;
@group(2) @binding(0) var acc_tex: texture_2d<f32>;
@group(2) @binding(1) var mask_tex: texture_2d<f32>;
@group(3) @binding(0) var mip_src: texture_2d<f32>;
@group(3) @binding(1) var mip_sampler: sampler;

struct VOut {
    @builtin(position) pos: vec4<f32>,
};

// A quad over the layer's rectangle.
@vertex
fn vs_quad(@builtin(vertex_index) i: u32) -> VOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let px = P.rect.xy + corners[i] * P.rect.zw;
    var o: VOut;
    o.pos = vec4<f32>(px.x / P.canvas.x * 2.0 - 1.0, 1.0 - px.y / P.canvas.y * 2.0, 0.0, 1.0);
    return o;
}

// A triangle covering the whole target.
@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> VOut {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: VOut;
    o.pos = vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0);
    return o;
}

fn inside(p: vec2<i32>, dims: vec2<i32>) -> bool {
    return p.x >= 0 && p.y >= 0 && p.x < dims.x && p.y < dims.y;
}

@fragment
fn fs_layer(v: VOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(v.pos.xy - P.rect.xy));
    if !inside(p, vec2<i32>(textureDimensions(layer_tex))) {
        discard;
    }
    let s = textureLoad(layer_tex, p, 0);
    let a = clamp(s.a * P.canvas.z, 0.0, 1.0);
    if a <= 0.0 {
        discard;
    }
    return vec4<f32>(s.rgb * a, a);
}

fn unpremultiply(c: vec4<f32>) -> vec4<f32> {
    if c.a <= 1e-8 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(c.rgb / c.a, c.a);
}

fn rem_euclid(a: f32, b: f32) -> f32 {
    return a - b * floor(a / b);
}

fn rgb_to_hsv(c: vec3<f32>) -> vec3<f32> {
    let mx = max(c.r, max(c.g, c.b));
    let mn = min(c.r, min(c.g, c.b));
    let d = mx - mn;
    var h = 0.0;
    if d > 1e-9 {
        if mx == c.r {
            h = 60.0 * rem_euclid((c.g - c.b) / d, 6.0);
        } else if mx == c.g {
            h = 60.0 * ((c.b - c.r) / d + 2.0);
        } else {
            h = 60.0 * ((c.r - c.g) / d + 4.0);
        }
    }
    var s = 0.0;
    if mx > 1e-9 {
        s = d / mx;
    }
    return vec3<f32>(h, s, mx);
}

fn hsv_to_rgb(hue: f32, s: f32, v: f32) -> vec3<f32> {
    let h = rem_euclid(hue, 360.0) / 60.0;
    let c = v * s;
    let x = c * (1.0 - abs((h % 2.0) - 1.0));
    var rgb = vec3<f32>(c, 0.0, x);
    switch i32(h) {
        case 0: { rgb = vec3<f32>(c, x, 0.0); }
        case 1: { rgb = vec3<f32>(x, c, 0.0); }
        case 2: { rgb = vec3<f32>(0.0, c, x); }
        case 3: { rgb = vec3<f32>(0.0, x, c); }
        case 4: { rgb = vec3<f32>(x, 0.0, c); }
        default: {}
    }
    return rgb + vec3<f32>(v - c);
}

fn pow_signed(v: f32, e: f32) -> f32 {
    if v >= 0.0 {
        return pow(v, e);
    }
    return -pow(-v, e);
}

// LayerFilter::apply_px: levels, adjustments, invert, channel swap.
fn apply_filter(p_in: vec4<f32>) -> vec4<f32> {
    var p = p_in;
    let flags = u32(P.adj1.w);
    if (flags & 4u) != 0u {
        let lo = P.extra.x;
        let hi = P.extra.y;
        var scale = 1.0;
        if hi - lo > 1e-9 {
            scale = 1.0 / (hi - lo);
        }
        p = vec4<f32>((p.rgb - vec3<f32>(lo)) * scale, p.a);
    }
    if (flags & 1u) != 0u {
        var c = p.rgb;
        if P.adj0.x != 0.0 {
            c = c * exp2(P.adj0.x);
        }
        if P.adj1.x != 0.0 || P.adj1.y != 1.0 {
            let hsv = rgb_to_hsv(c);
            c = hsv_to_rgb(hsv.x + P.adj1.x, max(hsv.y * P.adj1.y, 0.0), hsv.z);
        }
        let inv_g = 1.0 / max(P.adj0.w, 1e-4);
        if P.adj0.w != 1.0 {
            c = vec3<f32>(pow_signed(c.r, inv_g), pow_signed(c.g, inv_g), pow_signed(c.b, inv_g));
        }
        c = (c - vec3<f32>(0.5)) * P.adj0.z + vec3<f32>(0.5 + P.adj0.y);
        p = vec4<f32>(c, clamp(p.a + P.adj1.z, 0.0, 1.0));
    }
    if (flags & 2u) != 0u {
        p = vec4<f32>(vec3<f32>(1.0) - p.rgb, p.a);
    }
    if (flags & 8u) != 0u {
        let a = i32(P.extra.z);
        let b = i32(P.extra.w);
        let va = p[a];
        p[a] = p[b];
        p[b] = va;
    }
    return p;
}

@fragment
fn fs_filter(v: VOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(v.pos.xy));
    let d = unpremultiply(textureLoad(acc_tex, p, 0));
    var m = 1.0;
    if P.canvas.w > 1.5 {
        let lp = p - vec2<i32>(P.rect.xy);
        if inside(lp, vec2<i32>(textureDimensions(layer_tex))) {
            m = textureLoad(layer_tex, lp, 0).a;
        } else {
            m = 0.0;
        }
    }
    let k = min(P.canvas.z, 1.0) * m;
    var r = d;
    if k > 0.0 {
        r = d + (apply_filter(d) - d) * k;
    }
    return vec4<f32>(r.rgb * r.a, r.a);
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

// To 8-bit premultiplied, like Color32::from_rgba_unmultiplied of the CPU renderer.
@fragment
fn fs_display(v: VOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(v.pos.xy));
    let c = unpremultiply(textureLoad(acc_tex, p, 0));
    var rgb = clamp(c.rgb * P.adj0.x, vec3<f32>(0.0), vec3<f32>(1.0));
    if P.adj0.y > 0.5 {
        rgb = linear_to_srgb(rgb);
    }
    let a = clamp(c.a, 0.0, 1.0);
    return vec4<f32>(rgb * a, a);
}

// Mipmap level from the level above: the average of each 2x2 block.
@fragment
fn fs_mip(v: VOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(mip_src));
    let uv = (floor(v.pos.xy) * 2.0 + vec2<f32>(1.0)) / dims;
    return textureSampleLevel(mip_src, mip_sampler, uv, 0.0);
}

// ----- live previews -------------------------------------------------------

// Selection coverage at a canvas pixel (1 without a selection).
fn mask_at(p: vec2<i32>) -> f32 {
    if P.fx.y < 0.5 {
        return 1.0;
    }
    let q = p - vec2<i32>(P.mask_rect.xy);
    if !inside(q, vec2<i32>(P.mask_rect.zw)) {
        return 0.0;
    }
    return textureLoad(mask_tex, q, 0).r;
}

// A layer adjusted (blended in by the selection), or with the selection cut out.
@fragment
fn fs_fx(v: VOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(v.pos.xy));
    let lp = p - vec2<i32>(P.rect.xy);
    if !inside(lp, vec2<i32>(textureDimensions(layer_tex))) {
        discard;
    }
    var s = textureLoad(layer_tex, lp, 0);
    let m = mask_at(p);
    if P.fx.x < 0.5 {
        if m > 0.0 {
            var f = apply_filter(s);
            if P.fx.w > 0.5 {
                f = clamp(f, vec4<f32>(0.0), vec4<f32>(1.0));
            }
            s = s + (f - s) * m;
        }
    } else {
        s.a = s.a * (1.0 - m);
    }
    let a = clamp(s.a * P.canvas.z, 0.0, 1.0);
    if a <= 0.0 {
        discard;
    }
    return vec4<f32>(s.rgb * a, a);
}

// Premultiplied layer texel (times the selection), transparent outside.
fn texel_pm(i: vec2<i32>) -> vec4<f32> {
    if !inside(i, vec2<i32>(textureDimensions(layer_tex))) {
        return vec4<f32>(0.0);
    }
    let s = textureLoad(layer_tex, i, 0);
    let a = s.a * mask_at(i + vec2<i32>(P.src.xy));
    return vec4<f32>(s.rgb * a, a);
}

// imged_core::ops::transform::warp_inverse with Buffer::sample_bilinear /
// sample_nearest: each output pixel center maps back into the layer.
@fragment
fn fs_warp(v: VOut) -> @location(0) vec4<f32> {
    let h = vec3<f32>(v.pos.xy, 1.0);
    let w = dot(P.inv2.xyz, h);
    if abs(w) < 1e-12 {
        discard;
    }
    let lp = vec2<f32>(dot(P.inv0.xyz, h), dot(P.inv1.xyz, h)) / w - P.src.xy;
    var o: vec4<f32>;
    if P.fx.z > 0.5 {
        let f = lp - vec2<f32>(0.5);
        let f0 = floor(f);
        let t = f - f0;
        let i = vec2<i32>(f0);
        let top = mix(texel_pm(i), texel_pm(i + vec2<i32>(1, 0)), t.x);
        let bot = mix(texel_pm(i + vec2<i32>(0, 1)), texel_pm(i + vec2<i32>(1, 1)), t.x);
        o = mix(top, bot, t.y);
    } else {
        o = texel_pm(vec2<i32>(floor(lp)));
    }
    o = o * clamp(P.canvas.z, 0.0, 1.0);
    if o.a <= 0.0 {
        discard;
    }
    return o;
}

// ----- thumbnails ------------------------------------------------------------

// One level down: the (premultiplied) average of each factor x factor block.
@fragment
fn fs_down(v: VOut) -> @location(0) vec4<f32> {
    let q = vec2<i32>(floor(v.pos.xy));
    let f = i32(P.fx.y);
    let dims = vec2<i32>(textureDimensions(layer_tex));
    var acc = vec4<f32>(0.0);
    var n = 0.0;
    for (var dy = 0; dy < f; dy++) {
        for (var dx = 0; dx < f; dx++) {
            let p = q * f + vec2<i32>(dx, dy);
            if inside(p, dims) {
                var s = textureLoad(layer_tex, p, 0);
                if P.fx.x > 0.5 {
                    s = vec4<f32>(s.rgb * s.a, s.a);
                }
                acc += s;
                n += 1.0;
            }
        }
    }
    if n == 0.0 {
        return vec4<f32>(0.0);
    }
    return acc / n;
}

// A small (premultiplied) layer stretched over `rect`.
@fragment
fn fs_small(v: VOut) -> @location(0) vec4<f32> {
    let uv = (v.pos.xy - P.rect.xy) / P.rect.zw;
    return textureSampleLevel(mip_src, mip_sampler, uv, 0.0);
}
