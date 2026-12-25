//! Body-force-driven Poiseuille flow between two stationary walls.
//!
//! The analytic solution is a parabola, u(y) = g / (2 nu) * y (H - y), with y
//! measured from the wall. Half-way bounce-back puts each wall half a cell
//! outside the last fluid node, so for `ny` fluid rows H = ny and node j sits
//! at y = j + 1/2.
//!
//! Two checks:
//! 1. At a fixed resolution the profile matches the parabola closely.
//! 2. Under grid refinement (fixed tau, fixed peak speed) the error falls at
//!    second order, which is what the method promises.

use lbm::{Edge, Edges, Lattice};

const TAU: f64 = 0.8;
const U_MAX: f64 = 0.01;

/// Run to steady state; return the relative L2 error against the parabola.
fn poiseuille_error(ny: usize) -> f64 {
    let wall = Edge::Wall { velocity: [0.0, 0.0] };
    let edges = Edges { left: Edge::Periodic, right: Edge::Periodic, bottom: wall, top: wall };
    let mut lat = Lattice::new(4, ny, TAU, edges);
    let nu = lat.viscosity();
    let h = ny as f64;
    let g = 8.0 * nu * U_MAX / (h * h);
    lat.set_force([g, 0.0]);

    let exact: Vec<f64> = (0..ny)
        .map(|j| {
            let y = j as f64 + 0.5;
            g / (2.0 * nu) * y * (h - y)
        })
        .collect();
    let column = |lat: &Lattice| -> Vec<f64> { (0..ny).map(|j| lat.velocity_x()[lat.idx(0, j)]).collect() };

    // Converge: the slowest mode decays on the viscous time H^2 / nu.
    let mut prev = column(&lat);
    let max_steps = (60.0 * h * h / nu) as u64;
    loop {
        lat.run(200);
        let now = column(&lat);
        let change = now.iter().zip(&prev).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        prev = now;
        if change < 1e-15 * U_MAX * 1e3 || lat.steps() > max_steps {
            break;
        }
    }
    assert!(lat.steps() <= max_steps, "ny={ny} did not converge in {max_steps} steps");

    let num: f64 = prev.iter().zip(&exact).map(|(a, e)| (a - e).powi(2)).sum();
    let den: f64 = exact.iter().map(|e| e * e).sum();
    (num / den).sqrt()
}

#[test]
fn matches_parabola() {
    let err = poiseuille_error(32);
    println!("ny=32 relative L2 error {err:.3e}");
    assert!(err < 2e-3, "error {err:.3e}");
}

#[test]
fn converges_at_second_order() {
    let sizes = [8usize, 16, 32, 64];
    let errs: Vec<f64> = sizes.iter().map(|&n| poiseuille_error(n)).collect();
    println!("{:>4}  {:>11}  {:>6}", "ny", "rel L2 err", "order");
    for (i, (&n, &e)) in sizes.iter().zip(&errs).enumerate() {
        let order = if i == 0 { String::new() } else { format!("{:.3}", (errs[i - 1] / e).log2()) };
        println!("{n:>4}  {e:>11.4e}  {order:>6}");
    }
    for i in 1..errs.len() {
        let order = (errs[i - 1] / errs[i]).log2();
        assert!((1.9..2.1).contains(&order), "observed order {order:.3} between ny={} and ny={}", sizes[i - 1], sizes[i]);
    }
}
