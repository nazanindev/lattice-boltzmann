// Turn the solver's per-cell (rho, ux, uy, uz) into a filterable 3D texture:
//   r = Q-criterion in units of (U/D)^2 (half floats can't hold raw
//       lattice values of 1e-6), Q = (|Omega|^2 - |S|^2) / 2 = -tr(G^2) / 2 with
//       G = grad u. Positive where rotation beats strain: vortex cores, not
//       the shear layers that dominate raw vorticity.
//   g = streamwise vorticity as a fraction of |curl u|, in [-1, 1]
//   b = speed |u|
//   a = 1 for solid cells, 0 for fluid

struct Dims { n: vec4<u32>, scale: vec4<f32> };

@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<storage, read> fields: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> flags: array<u32>;
@group(0) @binding(3) var vol: texture_storage_3d<rgba16float, write>;

fn idx(p: vec3<i32>) -> u32 {
    let c = clamp(p, vec3<i32>(0), vec3<i32>(D.n.xyz) - vec3<i32>(1));
    return (u32(c.z) * D.n.y + u32(c.y)) * D.n.x + u32(c.x);
}

fn vel(p: vec3<i32>) -> vec3<f32> {
    let i = idx(p);
    if ((flags[i] & 1u) != 0u) { return vec3<f32>(0.0); }
    return fields[i].yzw;
}

@compute @workgroup_size(8, 8, 4)
fn derive(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid >= D.n.xyz)) { return; }
    let p = vec3<i32>(gid);
    let i = idx(p);
    let solid = (flags[i] & 1u) != 0u;
    let dx = 0.5 * (vel(p + vec3<i32>(1, 0, 0)) - vel(p - vec3<i32>(1, 0, 0)));
    let dy = 0.5 * (vel(p + vec3<i32>(0, 1, 0)) - vel(p - vec3<i32>(0, 1, 0)));
    let dz = 0.5 * (vel(p + vec3<i32>(0, 0, 1)) - vel(p - vec3<i32>(0, 0, 1)));
    // Columns of G: dx = d u / d x, and so on. G_ij = d_j[i].
    let curl = vec3<f32>(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
    let tr_g2 = dx.x * dx.x + dy.y * dy.y + dz.z * dz.z
        + 2.0 * (dy.x * dx.y + dz.x * dx.z + dz.y * dy.z);
    let q = -0.5 * tr_g2 * D.scale.x;
    let spin = curl.x / max(length(curl), 1e-12);
    let u = select(fields[i].yzw, vec3<f32>(0.0), solid);
    textureStore(vol, gid, vec4<f32>(q, spin, length(u), select(0.0, 1.0, solid)));
}
