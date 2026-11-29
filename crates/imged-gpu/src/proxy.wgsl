// Proxies (see store.rs): a layer halved level by level, like mipmap
// levels, in premultiplied alpha. Matches imged_core::ops::proxy::proxy_cpu.

struct Down {
    // premultiply the source (first level), factor (2 halves, 1 copies)
    fx: vec4<f32>,
};

@group(0) @binding(0) var<uniform> D: Down;
@group(1) @binding(0) var src: texture_2d<f32>;

struct VOut {
    @builtin(position) pos: vec4<f32>,
};

// One triangle covering the target.
@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> VOut {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return VOut(vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0));
}

// The average of each factor x factor block (only the pixels inside).
@fragment
fn fs_down(v: VOut) -> @location(0) vec4<f32> {
    let q = vec2<i32>(floor(v.pos.xy));
    let f = i32(D.fx.y);
    let dims = vec2<i32>(textureDimensions(src));
    var acc = vec4<f32>(0.0);
    var n = 0.0;
    for (var dy = 0; dy < f; dy++) {
        for (var dx = 0; dx < f; dx++) {
            let p = q * f + vec2<i32>(dx, dy);
            if p.x < dims.x && p.y < dims.y {
                var s = textureLoad(src, p, 0);
                if D.fx.x > 0.5 {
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
