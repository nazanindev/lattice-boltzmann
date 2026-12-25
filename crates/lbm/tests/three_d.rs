//! Validation of the D3Q19 solver against exact solutions.
//!
//! 1. Shear-wave decay: a sinusoidal shear wave in a periodic box decays as
//!    exp(-nu k^2 t). Measured in all six (velocity axis, variation axis)
//!    orientations, which also checks the lattice is isotropic.
//! 2. Plane Poiseuille between two walls: second-order convergence.
//! 3. Square-duct Poiseuille against the Fourier-series solution (White,
//!    Viscous Fluid Flow, eq. 3-48): second-order convergence. This is the
//!    first case where the flow is genuinely two-dimensional in cross-section,
//!    so it exercises the edge directions of D3Q19.

use lbm::{Edge3, Edges3, Lattice3};
use std::f64::consts::PI;

#[test]
fn shear_wave_decays_at_the_viscous_rate_in_every_orientation() {
    let l = 32usize;
    let tau = 0.8;
    let k = 2.0 * PI / l as f64;
    for a in 0..3 {
        for b in 0..3 {
            if a == b {
                continue;
            }
            let mut n = [4usize; 3];
            n[b] = l;
            let mut lat = Lattice3::new(n, tau, Edges3::periodic());
            let amp0 = 1e-3;
            lat.set_populations(|x, y, z| {
                let pos = [x, y, z][b] as f64 + 0.5;
                let mut u = [0.0; 3];
                u[a] = amp0 * (k * pos).sin();
                Some((1.0, u))
            });
            let amplitude = |lat: &Lattice3| -> f64 {
                let (mut s, mut c) = (0.0, 0.0);
                for i in 0..lat.cells() {
                    let [nx, ny, _] = lat.dims();
                    let p = [i % nx, (i / nx) % ny, i / (nx * ny)];
                    let pos = p[b] as f64 + 0.5;
                    s += lat.velocity()[i][a] * (k * pos).sin();
                    c += 1.0;
                }
                2.0 * s / c
            };
            lat.run(100);
            let a1 = amplitude(&lat);
            let t = 1000;
            lat.run(t);
            let a2 = amplitude(&lat);
            let nu_measured = -(a2 / a1).ln() / (k * k * t as f64);
            let nu = lat.viscosity();
            let rel = (nu_measured - nu) / nu;
            println!("velocity axis {a}, wave axis {b}: nu measured {nu_measured:.6}, expected {nu:.6} ({:+.3}%)", 100.0 * rel);
            assert!(rel.abs() < 0.01, "orientation ({a},{b}): {rel:+.4}");
        }
    }
}

/// Run until the velocity field stops changing.
fn converge(lat: &mut Lattice3, scale: f64) {
    let snapshot = |lat: &Lattice3| -> Vec<f64> { lat.velocity().iter().map(|u| u[0]).collect() };
    let mut prev = snapshot(lat);
    loop {
        lat.run(200);
        let now = snapshot(lat);
        let change = now.iter().zip(&prev).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        prev = now;
        if change < 1e-12 * scale {
            break;
        }
        assert!(lat.steps() < 3_000_000, "did not converge");
    }
}

fn plane_poiseuille_error(nz: usize) -> f64 {
    let tau = 0.8;
    let wall = Edge3::Wall { velocity: [0.0; 3] };
    let edges = Edges3([[Edge3::Periodic; 2], [Edge3::Periodic; 2], [wall; 2]]);
    let mut lat = Lattice3::new([2, 2, nz], tau, edges);
    let nu = lat.viscosity();
    let h = nz as f64;
    let u_max = 0.01;
    let g = 8.0 * nu * u_max / (h * h);
    lat.set_force([g, 0.0, 0.0]);
    converge(&mut lat, u_max);
    let (mut num, mut den) = (0.0, 0.0);
    for z in 0..nz {
        let zz = z as f64 + 0.5;
        let exact = g / (2.0 * nu) * zz * (h - zz);
        let got = lat.velocity()[lat.idx(0, 0, z)][0];
        num += (got - exact).powi(2);
        den += exact * exact;
    }
    (num / den).sqrt()
}

#[test]
fn plane_poiseuille_converges_at_second_order() {
    let sizes = [8usize, 16, 32];
    let errs: Vec<f64> = sizes.iter().map(|&n| plane_poiseuille_error(n)).collect();
    for i in 0..sizes.len() {
        let order = if i == 0 { String::new() } else { format!("{:.3}", (errs[i - 1] / errs[i]).log2()) };
        println!("nz={:>3}  err {:.4e}  {order}", sizes[i], errs[i]);
    }
    for i in 1..errs.len() {
        let order = (errs[i - 1] / errs[i]).log2();
        assert!((1.9..2.1).contains(&order), "order {order}");
    }
}

/// Exact velocity in a square duct |y| < a, |z| < a driven by acceleration g.
fn duct_exact(y: f64, z: f64, a: f64, g: f64, nu: f64) -> f64 {
    let mut sum = 0.0;
    for i in (1..200).step_by(2) {
        let fi = i as f64;
        let sign = if (i - 1) / 2 % 2 == 0 { 1.0 } else { -1.0 };
        let arg = fi * PI / (2.0 * a);
        // 1 - cosh(arg z)/cosh(arg a), written to avoid overflow.
        let ratio = ((arg * (z.abs() - a)).exp() + (-arg * (z.abs() + a)).exp()) / (1.0 + (-2.0 * arg * a).exp());
        sum += sign * (1.0 - ratio) * (arg * y).cos() / fi.powi(3);
    }
    16.0 * a * a * g / (nu * PI.powi(3)) * sum
}

fn duct_error(n: usize) -> f64 {
    let tau = 0.8;
    let wall = Edge3::Wall { velocity: [0.0; 3] };
    let edges = Edges3([[Edge3::Periodic; 2], [wall; 2], [wall; 2]]);
    let mut lat = Lattice3::new([2, n, n], tau, edges);
    let nu = lat.viscosity();
    let a = n as f64 / 2.0;
    let g = 1e-6 * 64.0 / (n * n) as f64;
    lat.set_force([g, 0.0, 0.0]);
    let u_center = duct_exact(0.0, 0.0, a, g, nu);
    converge(&mut lat, u_center);
    let (mut num, mut den) = (0.0, 0.0);
    for z in 0..n {
        for y in 0..n {
            let (yy, zz) = (y as f64 + 0.5 - a, z as f64 + 0.5 - a);
            let exact = duct_exact(yy, zz, a, g, nu);
            let got = lat.velocity()[lat.idx(0, y, z)][0];
            num += (got - exact).powi(2);
            den += exact * exact;
        }
    }
    (num / den).sqrt()
}

#[test]
fn square_duct_matches_series_solution_at_second_order() {
    let sizes = [8usize, 16, 32];
    let errs: Vec<f64> = sizes.iter().map(|&n| duct_error(n)).collect();
    for i in 0..sizes.len() {
        let order = if i == 0 { String::new() } else { format!("{:.3}", (errs[i - 1] / errs[i]).log2()) };
        println!("duct n={:>3}  err {:.4e}  {order}", sizes[i], errs[i]);
    }
    assert!(errs[2] < 2e-3, "error at n=32: {:.3e}", errs[2]);
    for i in 1..errs.len() {
        let order = (errs[i - 1] / errs[i]).log2();
        assert!((1.8..2.2).contains(&order), "order {order}");
    }
}
