// Raymarch the derived volume with emission-absorption compositing.
//
// Modes:
//   0  vortex cores: glow where the Q-criterion is positive, colored by which
//      way the fluid spins about the flow axis (blue one way, orange the other)
//   1  wake: glow where the flow is slower than the inlet, magma colormap
//   2  slice: an opaque cut through the middle of the tunnel showing speed,
//      with the vorticity volume faint behind it

struct View {
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    // nx, ny, nz, mode
    dims: vec4<f32>,
    // Q scale, opacity, inlet speed, step size
    tune: vec4<f32>,
};

@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var vol: texture_3d<f32>;
@group(0) @binding(2) var samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    // One triangle covering the screen.
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    var o: VsOut;
    o.pos = vec4<f32>(xy, 0.0, 1.0);
    o.ndc = xy;
    return o;
}

fn sample_at(p: vec3<f32>) -> vec4<f32> {
    return textureSampleLevel(vol, samp, p / V.dims.xyz, 0.0);
}

fn magma(t: f32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0);
    let a = vec3<f32>(0.02, 0.02, 0.06);
    let b = vec3<f32>(0.32, 0.07, 0.43);
    let c = vec3<f32>(0.80, 0.23, 0.36);
    let d = vec3<f32>(0.99, 0.60, 0.30);
    let e = vec3<f32>(0.99, 0.95, 0.75);
    if (x < 0.3) { return mix(a, b, x / 0.3); }
    if (x < 0.6) { return mix(b, c, (x - 0.3) / 0.3); }
    if (x < 0.85) { return mix(c, d, (x - 0.6) / 0.25); }
    return mix(d, e, (x - 0.85) / 0.15);
}

fn spin_color(s: f32) -> vec3<f32> {
    // s in [-1, 1]: streamwise vorticity as a fraction of the total.
    let cold = vec3<f32>(0.25, 0.60, 1.00);
    let neutral = vec3<f32>(0.85, 0.86, 0.92);
    let warm = vec3<f32>(1.00, 0.50, 0.15);
    if (s < 0.0) { return mix(neutral, cold, min(-s * 1.6, 1.0)); }
    return mix(neutral, warm, min(s * 1.6, 1.0));
}

fn surface(p: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let h = 1.0;
    let n = -normalize(vec3<f32>(
        sample_at(p + vec3<f32>(h, 0.0, 0.0)).a - sample_at(p - vec3<f32>(h, 0.0, 0.0)).a,
        sample_at(p + vec3<f32>(0.0, h, 0.0)).a - sample_at(p - vec3<f32>(0.0, h, 0.0)).a,
        sample_at(p + vec3<f32>(0.0, 0.0, h)).a - sample_at(p - vec3<f32>(0.0, 0.0, h)).a,
    ) + vec3<f32>(1e-6));
    let light = normalize(vec3<f32>(-0.4, 0.8, 0.5));
    let diffuse = max(dot(n, light), 0.0);
    let rim = pow(1.0 - max(dot(n, -dir), 0.0), 3.0);
    return vec3<f32>(0.78, 0.78, 0.82) * (0.25 + 0.75 * diffuse) + 0.2 * rim;
}

fn background(dir: vec3<f32>) -> vec3<f32> {
    let t = 0.5 + 0.5 * dir.y;
    return mix(vec3<f32>(0.015, 0.017, 0.025), vec3<f32>(0.05, 0.06, 0.08), t);
}

// Near an edge of the box (two coordinates on a face boundary)?
fn edge_glow(p: vec3<f32>) -> f32 {
    let d = min(p, V.dims.xyz - p);
    let near = vec3<f32>(d < vec3<f32>(0.9));
    return select(0.0, 1.0, near.x + near.y + near.z >= 2.0);
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let near = V.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
    let far = V.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let origin = V.cam_pos.xyz;
    let dir = normalize(far.xyz / far.w - near.xyz / near.w);

    // Ray-box intersection with [0, dims].
    let inv = 1.0 / dir;
    let t0s = (vec3<f32>(0.0) - origin) * inv;
    let t1s = (V.dims.xyz - origin) * inv;
    let tmin = max(max(min(t0s.x, t1s.x), min(t0s.y, t1s.y)), min(t0s.z, t1s.z));
    let tmax = min(min(max(t0s.x, t1s.x), max(t0s.y, t1s.y)), max(t0s.z, t1s.z));
    let bg = background(dir);
    if (tmax <= max(tmin, 0.0)) { return vec4<f32>(bg, 1.0); }

    let mode = u32(V.dims.w);
    let w_scale = V.tune.x;
    let opacity = V.tune.y;
    let u_in = V.tune.z;
    let dt = V.tune.w;

    var t = max(tmin, 0.0);
    var color = vec3<f32>(0.0);
    var alpha = 0.0;

    // Box edges where the ray enters.
    let entry = origin + dir * t;
    let glow_in = edge_glow(entry) * 0.25;
    color += vec3<f32>(0.5, 0.55, 0.65) * glow_in;
    alpha += glow_in;

    // Slice plane through the middle of z.
    let z_mid = 0.5 * V.dims.z;
    let t_slice = (z_mid - origin.z) / dir.z;

    // Jitter the start to hide banding.
    let jitter = fract(sin(dot(in.ndc, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    t += jitter * dt;

    loop {
        if (t > tmax || alpha > 0.985) { break; }
        let p = origin + dir * t;
        let s = sample_at(p);

        if (mode == 2u && t_slice > t - dt && t_slice <= t && t_slice > 0.0) {
            let ps = origin + dir * t_slice;
            let ss = sample_at(ps);
            var c = magma(ss.b / (1.3 * u_in));
            if (ss.a > 0.5) { c = vec3<f32>(0.78, 0.78, 0.82); }
            color += (1.0 - alpha) * c;
            alpha = 1.0;
            break;
        }

        if (s.a > 0.5) {
            color += (1.0 - alpha) * surface(p, dir);
            alpha = 1.0;
            break;
        }

        var a = 0.0;
        var c = vec3<f32>(0.0);
        if (mode == 1u) {
            let deficit = clamp((u_in - s.b) / u_in, 0.0, 1.5);
            a = smoothstep(0.08, 0.9, deficit) * opacity * 0.6;
            c = magma(0.25 + 0.6 * deficit);
        } else {
            let w = s.r / w_scale;
            a = smoothstep(0.5, 2.5, w) * opacity;
            if (mode == 2u) { a *= 0.35; }
            c = spin_color(s.g) * (0.55 + 0.25 * min(w, 4.0));
        }
        let a_step = 1.0 - pow(1.0 - clamp(a, 0.0, 1.0), dt);
        color += (1.0 - alpha) * a_step * c;
        alpha += (1.0 - alpha) * a_step;
        t += dt;
    }

    let exit = origin + dir * tmax;
    let glow_out = edge_glow(exit) * 0.18 * (1.0 - alpha);
    color += vec3<f32>(0.5, 0.55, 0.65) * glow_out;
    alpha += glow_out;

    return vec4<f32>(color + (1.0 - alpha) * bg, 1.0);
}
