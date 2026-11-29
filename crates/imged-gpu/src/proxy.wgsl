// Proxies (see store.rs): a layer halved level by level, like mipmap
// levels, in premultiplied alpha and full float precision (cs_down into
// rgba32float levels); the last level is then written back in straight
// alpha in the proxy's own format (cs_final). Matches
// imged_core::ops::proxy::proxy_cpu.
//
// FORMAT and CLAMP are filled in per target format by store.rs.

struct Down {
    // premultiply the source (first level), factor (2 halves, 1 copies)
    fx: vec4<f32>,
};

@group(0) @binding(0) var<uniform> D: Down;
@group(1) @binding(0) var src: texture_2d<f32>;
@group(1) @binding(1) var dst: texture_storage_2d<FORMAT, write>;

// The average of each factor x factor block (only the pixels inside).
@compute @workgroup_size(8, 8)
fn cs_down(@builtin(global_invocation_id) g: vec3<u32>) {
    let size = textureDimensions(dst);
    if g.x >= size.x || g.y >= size.y {
        return;
    }
    let q = vec2<i32>(g.xy);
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
    if n > 0.0 {
        acc = acc / n;
    }
    textureStore(dst, q, acc);
}

// The last level back to straight alpha (transparent pixels become zero).
@compute @workgroup_size(8, 8)
fn cs_final(@builtin(global_invocation_id) g: vec3<u32>) {
    let size = textureDimensions(dst);
    if g.x >= size.x || g.y >= size.y {
        return;
    }
    let p = textureLoad(src, vec2<i32>(g.xy), 0);
    var o = vec4<f32>(0.0);
    if p.a > 1e-8 {
        o = vec4<f32>(p.rgb / p.a, p.a);
    }
    textureStore(dst, vec2<i32>(g.xy), CLAMP);
}
