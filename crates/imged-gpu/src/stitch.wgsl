// Photo stitching on the GPU (see stitch.rs and imged_core::accel):
//
// `warp` (StitchWarp): for each output pixel (fixed-layer coordinates,
// pixel centers at integers), p += flow(p); m = hinv(p - field(p)); the
// moving layer is sampled bilinearly (premultiplied) at m. With a fixed
// layer, its pixel is drawn over that, or inside the overlap blended with
// it. The math follows imged_core::ops::stitch::render_cpu.
//
// `analyze` (StitchAnalyze): per 2x2 block of the overlap, the reflectance
// (darkest channel / background) of both layers, as in analyze_cpu.
//
// The result is written as u32 words in the output depth, like
// filters.wgsl: 8-bit RGBA = 1 word, 16-bit = 2 words, float = 4 words.

struct Uniforms {
    rect: vec4<i32>,       // x, y of this band; w, h of this band
    sizes: vec4<i32>,      // moving w, h; fixed w, h
    flags: vec4<u32>,      // depth (0 u8, 1 u16, 2 f32), has fixed, has flow, quads (1 moving, 2 fixed)
    h0: vec4<f32>,         // rows of hinv (xyz)
    h1: vec4<f32>,
    h2: vec4<f32>,
    field: vec4<f32>,      // origin x, y, cell
    flow: vec4<f32>,       // origin x, y, cell
    grids: vec4<i32>,      // field w, h; flow w, h
    qm01: vec4<f32>,       // quad on the moving layer: corners 0, 1
    qm23: vec4<f32>,       // corners 2, 3
    qf01: vec4<f32>,       // quad on the fixed layer
    qf23: vec4<f32>,
    crop: vec4<i32>,       // the overlap (blend / analysis rect): x, y, w, h
    bg_a: vec4<f32>,       // fixed background grid: origin x, y, cell
    bg_b: vec4<f32>,       // moving background grid
    wgt: vec4<f32>,        // blend weights grid
    gsz: vec4<i32>,        // bg_a w, h; bg_b w, h
    misc: vec4<i32>,       // weights w, h; blend on; analysis: first half row of the band
};

@group(0) @binding(0) var moving_tex: texture_2d<f32>;
@group(1) @binding(0) var fixed_tex: texture_2d<f32>;
@group(2) @binding(0) var<uniform> U: Uniforms;
@group(2) @binding(1) var<storage, read> field: array<vec2<f32>>;
@group(2) @binding(2) var<storage, read> flow: array<vec2<f32>>;
@group(2) @binding(3) var<storage, read_write> dst: array<u32>;
@group(2) @binding(4) var<storage, read> bga: array<vec4<f32>>;
@group(2) @binding(5) var<storage, read> bgb: array<vec4<f32>>;
@group(2) @binding(6) var<storage, read> wgt: array<vec4<f32>>;

fn bilerp2(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, d: vec2<f32>, t: vec2<f32>) -> vec2<f32> {
    let top = a + (b - a) * t.x;
    let bot = c + (d - c) * t.x;
    return top + (bot - top) * t.y;
}

// Field::sample: bilinear, clamped to the edge nodes.
fn sample_field(p: vec2<f32>) -> vec2<f32> {
    let n = U.grids.xy;
    if n.x <= 0 || n.y <= 0 {
        return vec2<f32>(0.0);
    }
    let f = clamp((p - U.field.xy) / U.field.z, vec2<f32>(0.0), vec2<f32>(n - 1));
    let i0 = vec2<i32>(floor(f));
    let i1 = min(i0 + 1, n - 1);
    let t = f - vec2<f32>(i0);
    return bilerp2(field[i0.y * n.x + i0.x], field[i0.y * n.x + i1.x], field[i1.y * n.x + i0.x], field[i1.y * n.x + i1.x], t);
}

fn sample_flow(p: vec2<f32>) -> vec2<f32> {
    let n = U.grids.zw;
    if n.x <= 0 || n.y <= 0 {
        return vec2<f32>(0.0);
    }
    let f = clamp((p - U.flow.xy) / U.flow.z, vec2<f32>(0.0), vec2<f32>(n - 1));
    let i0 = vec2<i32>(floor(f));
    let i1 = min(i0 + 1, n - 1);
    let t = f - vec2<f32>(i0);
    return bilerp2(flow[i0.y * n.x + i0.x], flow[i0.y * n.x + i1.x], flow[i1.y * n.x + i0.x], flow[i1.y * n.x + i1.x], t);
}

// Grid4::sample on each of the three small grids.
fn bilerp4(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>, t: vec2<f32>) -> vec4<f32> {
    let top = a + (b - a) * t.x;
    let bot = c + (d - c) * t.x;
    return top + (bot - top) * t.y;
}

fn sample_bga(p: vec2<f32>) -> vec4<f32> {
    let n = U.gsz.xy;
    let f = clamp((p - U.bg_a.xy) / U.bg_a.z, vec2<f32>(0.0), vec2<f32>(n - 1));
    let i0 = vec2<i32>(floor(f));
    let i1 = min(i0 + 1, n - 1);
    return bilerp4(bga[i0.y * n.x + i0.x], bga[i0.y * n.x + i1.x], bga[i1.y * n.x + i0.x], bga[i1.y * n.x + i1.x], f - vec2<f32>(i0));
}

fn sample_bgb(p: vec2<f32>) -> vec4<f32> {
    let n = U.gsz.zw;
    let f = clamp((p - U.bg_b.xy) / U.bg_b.z, vec2<f32>(0.0), vec2<f32>(n - 1));
    let i0 = vec2<i32>(floor(f));
    let i1 = min(i0 + 1, n - 1);
    return bilerp4(bgb[i0.y * n.x + i0.x], bgb[i0.y * n.x + i1.x], bgb[i1.y * n.x + i0.x], bgb[i1.y * n.x + i1.x], f - vec2<f32>(i0));
}

fn sample_wgt(p: vec2<f32>) -> vec4<f32> {
    let n = U.misc.xy;
    let f = clamp((p - U.wgt.xy) / U.wgt.z, vec2<f32>(0.0), vec2<f32>(n - 1));
    let i0 = vec2<i32>(floor(f));
    let i1 = min(i0 + 1, n - 1);
    return bilerp4(wgt[i0.y * n.x + i0.x], wgt[i0.y * n.x + i1.x], wgt[i1.y * n.x + i0.x], wgt[i1.y * n.x + i1.x], f - vec2<f32>(i0));
}

fn in_crop(x: i32, y: i32) -> bool {
    return x >= U.crop.x && y >= U.crop.y && x < U.crop.x + U.crop.z && y < U.crop.y + U.crop.w;
}

// Blend::mix: the overlap blend of two opaque pixels.
fn mix_overlap(p: vec2<f32>, a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let w = sample_wgt(p);
    let wr = w.z + (1.0 - w.y) * w.x;
    let ba = max(sample_bga(p).rgb, vec3<f32>(1e-3));
    let bb = max(sample_bgb(p).rgb, vec3<f32>(1e-3));
    let bg = wr * ba + (1.0 - wr) * bb;
    let r = wr * max(a.rgb / ba, vec3<f32>(0.0)) + (1.0 - wr) * max(b.rgb / bb, vec3<f32>(0.0));
    return vec4<f32>(bg * r, 1.0);
}

// in_quad: point in a convex quadrilateral, either winding.
fn in_quad(q01: vec4<f32>, q23: vec4<f32>, p: vec2<f32>) -> bool {
    var q = array<vec2<f32>, 4>(q01.xy, q01.zw, q23.xy, q23.zw);
    var side = 0.0;
    for (var i = 0; i < 4; i++) {
        let a = q[i];
        let b = q[(i + 1) % 4];
        let c = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
        if c != 0.0 {
            if side == 0.0 {
                side = sign(c);
            } else if sign(c) != side {
                return false;
            }
        }
    }
    return true;
}

// Buffer::get_or_clear, premultiplied.
fn load_moving(x: i32, y: i32) -> vec4<f32> {
    if x < 0 || y < 0 || x >= U.sizes.x || y >= U.sizes.y {
        return vec4<f32>(0.0);
    }
    let p = textureLoad(moving_tex, vec2<i32>(x, y), 0);
    return vec4<f32>(p.rgb * p.a, p.a);
}

fn unpremultiply(p: vec4<f32>) -> vec4<f32> {
    if p.a <= 1e-8 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(p.rgb / p.a, p.a);
}

// Mapping::to_moving + Buffer::sample_bilinear (straight alpha).
fn sample_moving(p0: vec2<f32>) -> vec4<f32> {
    var p = p0;
    if U.flags.z != 0u {
        p += sample_flow(p);
    }
    let r = p - sample_field(p);
    let w = U.h2.x * r.x + U.h2.y * r.y + U.h2.z;
    if w <= 1e-9 {
        return vec4<f32>(0.0);
    }
    let m = vec2<f32>(U.h0.x * r.x + U.h0.y * r.y + U.h0.z, U.h1.x * r.x + U.h1.y * r.y + U.h1.z) / w;
    if (U.flags.w & 1u) != 0u && !in_quad(U.qm01, U.qm23, m) {
        return vec4<f32>(0.0);
    }
    let f0 = floor(m);
    let t = m - f0;
    let i = vec2<i32>(f0);
    let p00 = load_moving(i.x, i.y);
    let p10 = load_moving(i.x + 1, i.y);
    let p01 = load_moving(i.x, i.y + 1);
    let p11 = load_moving(i.x + 1, i.y + 1);
    let top = p00 + (p10 - p00) * t.x;
    let bot = p01 + (p11 - p01) * t.x;
    return unpremultiply(top + (bot - top) * t.y);
}

// Straight-alpha "a over b".
fn over(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let ao = a.a + b.a * (1.0 - a.a);
    if ao <= 0.0 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>((a.rgb * a.a + b.rgb * b.a * (1.0 - a.a)) / ao, ao);
}

// Channel::from_f32, like filters.wgsl.
fn store(i: u32, p: vec4<f32>) {
    switch U.flags.x {
        case 0u: {
            let q = vec4<u32>(clamp(p, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0 + 0.5);
            dst[i] = q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);
        }
        case 1u: {
            let q = vec4<u32>(clamp(p, vec4<f32>(0.0), vec4<f32>(1.0)) * 65535.0 + 0.5);
            dst[2u * i] = q.x | (q.y << 16u);
            dst[2u * i + 1u] = q.z | (q.w << 16u);
        }
        default: {
            let f = select(p, vec4<f32>(0.0), p != p);
            dst[4u * i] = bitcast<u32>(f.x);
            dst[4u * i + 1u] = bitcast<u32>(f.y);
            dst[4u * i + 2u] = bitcast<u32>(f.z);
            dst[4u * i + 3u] = bitcast<u32>(f.w);
        }
    }
}

@compute @workgroup_size(16, 16)
fn warp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(U.rect.z);
    let h = u32(U.rect.w);
    if gid.x >= w || gid.y >= h {
        return;
    }
    let x = U.rect.x + i32(gid.x);
    let y = U.rect.y + i32(gid.y);
    let p = vec2<f32>(f32(x), f32(y));
    let a = load_fixed(x, y);
    var out = a;
    if U.misc.z != 0 && in_crop(x, y) && a.a >= 0.99 {
        let b = sample_moving(p);
        if b.a >= 0.99 {
            out = mix_overlap(p, a, b);
        } else {
            out = over(a, b);
        }
    } else if a.a < 1.0 {
        out = over(a, sample_moving(p));
    }
    store(gid.y * w + gid.x, out);
}

// The fixed layer's pixel (straight), transparent outside it or its quad.
fn load_fixed(x: i32, y: i32) -> vec4<f32> {
    if U.flags.y != 0u && x >= 0 && y >= 0 && x < U.sizes.z && y < U.sizes.w {
        if (U.flags.w & 2u) == 0u || in_quad(U.qf01, U.qf23, vec2<f32>(f32(x), f32(y))) {
            return textureLoad(fixed_tex, vec2<i32>(x, y), 0);
        }
    }
    return vec4<f32>(0.0);
}

fn reflectance(p: vec4<f32>, bg: vec4<f32>) -> f32 {
    if p.a < 0.99 {
        return 1.0;
    }
    let r = clamp(p.rgb / max(bg.rgb, vec3<f32>(1e-3)), vec3<f32>(0.0), vec3<f32>(1.0));
    return min(min(r.x, r.y), r.z);
}

// One invocation per 2x2 block of the overlap (U.crop); this band starts at
// half row U.misc.w. Writes two words per block: fixed, then moving, each
// avg | min << 8 | valid << 16.
@compute @workgroup_size(16, 16)
fn analyze(@builtin(global_invocation_id) gid: vec3<u32>) {
    let hw = (U.crop.z + 1) / 2;
    let hh = (U.crop.w + 1) / 2;
    let i = i32(gid.x);
    let j = U.misc.w + i32(gid.y);
    if i >= hw || j >= hh || i32(gid.y) >= U.rect.w {
        return;
    }
    var sa = 0.0;
    var sb = 0.0;
    var ma = 1.0;
    var mb = 1.0;
    var va = 1u;
    var vb = 1u;
    var n = 0.0;
    for (var dy = 0; dy < 2; dy++) {
        for (var dx = 0; dx < 2; dx++) {
            let lx = 2 * i + dx;
            let ly = 2 * j + dy;
            if lx >= U.crop.z || ly >= U.crop.w {
                continue;
            }
            let x = U.crop.x + lx;
            let y = U.crop.y + ly;
            let p = vec2<f32>(f32(x), f32(y));
            let a = load_fixed(x, y);
            let b = sample_moving(p);
            let ra = reflectance(a, sample_bga(p));
            let rb = reflectance(b, sample_bgb(p));
            sa += ra;
            sb += rb;
            ma = min(ma, ra);
            mb = min(mb, rb);
            va = va & u32(a.a >= 0.99);
            vb = vb & u32(b.a >= 0.99);
            n += 1.0;
        }
    }
    let k = (u32(gid.y) * u32(hw) + gid.x) * 2u;
    dst[k] = u32(sa / n * 255.0) | (u32(ma * 255.0) << 8u) | (va << 16u);
    dst[k + 1u] = u32(sb / n * 255.0) | (u32(mb * 255.0) << 8u) | (vb << 16u);
}
