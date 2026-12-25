// D3Q19 BGK step on the GPU: shared declarations and the edge path.
// The `step` entry point is generated in kernel.rs with every direction
// unrolled, and appended to this file. Mirrors lbm::lattice3d::Lattice3::step.
//
// Populations are stored shifted, g = f - w, in single precision, laid out
// structure-of-arrays: g[q * cells + cell]. Shifting keeps the stored numbers
// small, so the velocity signal isn't lost to roundoff against the rest weight.
//
// Edge resolution order is z, then y, then x, matching the CPU reference.

struct Params {
    // nx, ny, nz, cells
    dims: vec4<u32>,
    // omega, fx, fy, fz
    omega_force: vec4<f32>,
    // edge kind for the low side of x, y, z; w = write macroscopic fields (0/1)
    kind_lo: vec4<u32>,
    // edge kind for the high side of x, y, z; w = row stride of the dispatch in threads
    kind_hi: vec4<u32>,
    // per side (axis * 2 + side): velocity xyz, density w
    edge_val: array<vec4<f32>, 6>,
};

const KIND_PERIODIC: u32 = 0u;
const KIND_WALL: u32 = 1u;
const KIND_FREESLIP: u32 = 2u;
const KIND_INLET: u32 = 3u;
const KIND_PRESSURE: u32 = 4u;

const Q: u32 = 19u;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> g_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> g_dst: array<f32>;
@group(0) @binding(3) var<storage, read> flags: array<u32>;
@group(0) @binding(4) var<storage, read> sponge: array<f32>;
@group(0) @binding(5) var<storage, read_write> fields: array<vec4<f32>>;

const E: array<vec3<i32>, 19> = array<vec3<i32>, 19>(
    vec3<i32>(0, 0, 0),
    vec3<i32>(1, 0, 0), vec3<i32>(-1, 0, 0),
    vec3<i32>(0, 1, 0), vec3<i32>(0, -1, 0),
    vec3<i32>(0, 0, 1), vec3<i32>(0, 0, -1),
    vec3<i32>(1, 1, 0), vec3<i32>(-1, -1, 0),
    vec3<i32>(1, -1, 0), vec3<i32>(-1, 1, 0),
    vec3<i32>(1, 0, 1), vec3<i32>(-1, 0, -1),
    vec3<i32>(1, 0, -1), vec3<i32>(-1, 0, 1),
    vec3<i32>(0, 1, 1), vec3<i32>(0, -1, -1),
    vec3<i32>(0, 1, -1), vec3<i32>(0, -1, 1),
);

const W: array<f32, 19> = array<f32, 19>(
    1.0 / 3.0,
    1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
);

fn opp(q: u32) -> u32 {
    if (q == 0u) { return 0u; }
    // Pairs (1,2), (3,4), ...: odd -> +1, even -> -1.
    return select(q - 1u, q + 1u, (q & 1u) == 1u);
}

fn mirror(q: u32, axis: u32) -> u32 {
    var t = E[q];
    t[axis] = -t[axis];
    for (var k = 0u; k < Q; k++) {
        if (all(E[k] == t)) { return k; }
    }
    return q;
}

// Shifted equilibrium: feq - w.
fn geq(q: u32, rho: f32, u: vec3<f32>) -> f32 {
    let e = vec3<f32>(E[q]);
    let eu = 3.0 * dot(e, u);
    let usq = 1.5 * dot(u, u);
    return W[q] * (rho - 1.0) + W[q] * rho * (eu + 0.5 * eu * eu - usq);
}

fn cell_index(p: vec3<i32>) -> u32 {
    return (u32(p.z) * P.dims.y + u32(p.y)) * P.dims.x + u32(p.x);
}

// Ghost population by non-equilibrium extrapolation from edge cell `c`.
fn ghost(c: u32, q: u32, side_idx: u32, override_density: bool) -> f32 {
    let cells = P.dims.w;
    var drho = 0.0;
    var m = vec3<f32>(0.0);
    for (var k = 0u; k < Q; k++) {
        let g = g_src[k * cells + c];
        drho += g;
        m += g * vec3<f32>(E[k]);
    }
    let rho = 1.0 + drho;
    let u_edge = m / rho;
    let v = P.edge_val[side_idx];
    var rho_g = rho;
    var u_g = u_edge;
    if (override_density) { rho_g = v.w; } else { u_g = v.xyz; }
    return geq(q, rho_g, u_g) + (g_src[q * cells + c] - geq(q, rho, u_edge));
}

// Population q arriving at `pos` from outside the interior: resolve edges in
// the order z, y, x, then fall back to the neighbor (or bounce-back off it).
fn stream_edge(q: u32, pos: vec3<i32>, here: u32) -> f32 {
    let cells = P.dims.w;
    let dims = vec3<i32>(P.dims.xyz);
    var s = pos - E[q];
    var qs = q;
    for (var ai = 0; ai < 3; ai++) {
        let axis = u32(2 - ai);
        if (s[axis] >= 0 && s[axis] < dims[axis]) { continue; }
        let side = select(0u, 1u, s[axis] >= dims[axis]);
        let kind = select(P.kind_lo[axis], P.kind_hi[axis], side == 1u);
        let side_idx = axis * 2u + side;
        if (kind == KIND_PERIODIC) {
            s[axis] = (s[axis] + dims[axis]) % dims[axis];
        } else if (kind == KIND_WALL) {
            let vw = P.edge_val[side_idx].xyz;
            return g_src[opp(q) * cells + here] + 6.0 * W[q] * dot(vec3<f32>(E[q]), vw);
        } else if (kind == KIND_INLET) {
            return ghost(here, q, side_idx, false);
        } else if (kind == KIND_PRESSURE) {
            return ghost(here, q, side_idx, true);
        } else {
            // Free slip: reflect.
            s[axis] = pos[axis];
            qs = mirror(qs, axis);
        }
    }
    let src = cell_index(s);
    if ((flags[src] & 1u) != 0u) {
        return g_src[opp(q) * cells + here];
    }
    return g_src[qs * cells + src];
}
