//! Generates the `step` entry point with all 19 directions unrolled into
//! scalar variables. A loop over a `fin[19]` array leaves the shader compiler
//! a dynamically indexed array, which it spills to thread memory; scalars stay
//! in registers. The direction tables come from `lbm::d3q19`, so the GPU can't
//! drift from the CPU reference.

use lbm::d3q19::{E, OPP, Q, W};
use std::fmt::Write;

pub fn source(workgroup: u32) -> String {
    let mut s = String::from(include_str!("step.wgsl"));
    s.push_str(&step_entry(workgroup));
    s
}

fn lit(x: f64) -> String {
    format!("{:.9}", x as f32)
}

/// `e_q . v` for a vec3 expression, dropping zero terms.
fn dot_e(q: usize, v: &str) -> String {
    let comps = ["x", "y", "z"];
    let mut terms = Vec::new();
    for a in 0..3 {
        match E[q][a] {
            1 => terms.push(format!("{v}.{}", comps[a])),
            -1 => terms.push(format!("-{v}.{}", comps[a])),
            _ => {}
        }
    }
    if terms.is_empty() { "0.0".into() } else { terms.join(" + ").replace("+ -", "- ") }
}

fn step_entry(workgroup: u32) -> String {
    let mut s = String::new();
    let w = |s: &mut String, line: String| {
        s.push_str(&line);
        s.push('\n');
    };
    w(&mut s, format!("\n@compute @workgroup_size({workgroup})"));
    w(&mut s, "fn step(@builtin(global_invocation_id) gid: vec3<u32>) {".into());
    w(&mut s, "    let here = gid.x + gid.y * P.kind_hi.w;".into());
    w(&mut s, "    let cells = P.dims.w;".into());
    w(&mut s, "    if (here >= cells) { return; }".into());
    w(&mut s, "    let nx = P.dims.x;".into());
    w(&mut s, "    let ny = P.dims.y;".into());
    w(&mut s, "    let pos = vec3<i32>(i32(here % nx), i32((here / nx) % ny), i32(here / (nx * ny)));".into());
    w(&mut s, "    let dims = vec3<i32>(P.dims.xyz);".into());
    w(&mut s, "    let nb = flags[here];".into());
    w(&mut s, "    if ((nb & 1u) != 0u) {".into());
    for q in 0..Q {
        w(&mut s, format!("        g_dst[{q}u * cells + here] = g_src[{q}u * cells + here];"));
    }
    w(&mut s, "        if (P.kind_lo.w != 0u) { fields[here] = vec4<f32>(1.0, 0.0, 0.0, 0.0); }".into());
    w(&mut s, "        return;".into());
    w(&mut s, "    }".into());

    // Stream.
    for q in 0..Q {
        w(&mut s, format!("    var p{q}: f32;"));
    }
    w(&mut s, "    if (all(pos >= vec3<i32>(1)) && all(pos < dims - vec3<i32>(1))) {".into());
    w(&mut s, "        let sy = i32(nx);".into());
    w(&mut s, "        let sz = i32(nx * ny);".into());
    for q in 0..Q {
        if q == 0 {
            w(&mut s, "        p0 = g_src[here];".into());
            continue;
        }
        let mut off = Vec::new();
        for (a, stride) in ["1", "sy", "sz"].iter().enumerate() {
            match E[q][a] {
                1 => off.push(format!("+ {stride}")),
                -1 => off.push(format!("- {stride}")),
                _ => {}
            }
        }
        // src = here - e_q . stride
        let neg: String = off.iter().map(|t| if let Some(r) = t.strip_prefix("+ ") { format!(" - {r}") } else { format!(" + {}", &t[2..]) }).collect();
        w(&mut s, format!("        if (((nb >> {q}u) & 1u) != 0u) {{ p{q} = g_src[{}u * cells + here]; }}", OPP[q]));
        w(&mut s, format!("        else {{ p{q} = g_src[{q}u * cells + u32(i32(here){neg})]; }}"));
    }
    w(&mut s, "    } else {".into());
    for q in 0..Q {
        w(&mut s, format!("        p{q} = stream_edge({q}u, pos, here);"));
    }
    w(&mut s, "    }".into());

    // Moments.
    let all: Vec<String> = (0..Q).map(|q| format!("p{q}")).collect();
    w(&mut s, format!("    let rho = 1.0 + ({});", all.join(" + ")));
    let comps = ["x", "y", "z"];
    for a in 0..3 {
        let mut expr = String::new();
        for q in 0..Q {
            match E[q][a] {
                1 => write!(expr, " + p{q}").unwrap(),
                -1 => write!(expr, " - p{q}").unwrap(),
                _ => {}
            }
        }
        w(&mut s, format!("    let m{} = {};", comps[a], expr.trim_start_matches(" + ")));
    }
    w(&mut s, "    let force = P.omega_force.yzw;".into());
    w(&mut s, "    let u = (vec3<f32>(mx, my, mz) + 0.5 * force) / rho;".into());
    w(&mut s, "    if (P.kind_lo.w != 0u) { fields[here] = vec4<f32>(rho, u); }".into());

    // Collide.
    w(&mut s, "    let omega = P.omega_force.x;".into());
    w(&mut s, "    let usq = 1.5 * dot(u, u);".into());
    w(&mut s, "    let has_force = any(force != vec3<f32>(0.0));".into());
    w(&mut s, "    let src_coeff = 1.0 - 0.5 * omega;".into());
    w(&mut s, "    let sp = sponge[here];".into());
    w(&mut s, "    let uf = dot(u, force);".into());
    for q in 0..Q {
        let wq = lit(W[q]);
        let eu = dot_e(q, "u");
        let ef = dot_e(q, "force");
        w(&mut s, format!("    {{"));
        w(&mut s, format!("        let eu = 3.0 * ({eu});"));
        w(&mut s, format!("        let poly = eu + 0.5 * eu * eu - usq;"));
        w(&mut s, format!("        var v = p{q} - omega * (p{q} - ({wq} * (rho - 1.0) + {wq} * rho * poly));"));
        // Guo: w [3 (e - u) + 9 (e.u) e] . F = w [3 e.F - 3 u.F + 3 eu e.F]   (eu already has the factor 3)
        w(&mut s, format!("        if (has_force) {{ let ef = {ef}; v += src_coeff * {wq} * (3.0 * ef - 3.0 * uf + 3.0 * eu * ef); }}"));
        w(&mut s, format!("        if (sp > 0.0) {{ v -= sp * (v - {wq} * poly); }}"));
        w(&mut s, format!("        g_dst[{q}u * cells + here] = v;"));
        w(&mut s, format!("    }}"));
    }
    w(&mut s, "}".into());
    s
}
