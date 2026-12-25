//! Lid-driven cavity against Ghia, Ghia & Shin (1982).
//!
//! A square box, three stationary walls, the top wall sliding right at U.
//! The reference is Table I of Ghia et al., J. Comput. Phys. 48:387-411:
//! u/U along the vertical line through the cavity center. Values transcribed
//! from https://gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219
//! (file ghiau.txt).
//!
//! With half-way bounce-back the walls sit half a cell outside the boundary
//! nodes, so an n x n lattice spans a cavity of side n and node j sits at
//! y = (j + 1/2) / n.

use lbm::units::LatticeFlow;
use lbm::{Edge, Edges, Lattice};

const GHIA_Y: [f64; 17] = [
    1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000, 0.4531, 0.2813, 0.1719, 0.1016,
    0.0703, 0.0625, 0.0547, 0.0000,
];
const GHIA_U_RE100: [f64; 17] = [
    1.00000, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581, -0.21090, -0.15662,
    -0.10150, -0.06434, -0.04775, -0.04192, -0.03717, 0.00000,
];
const GHIA_U_RE1000: [f64; 17] = [
    1.00000, 0.65928, 0.57492, 0.51117, 0.46604, 0.33304, 0.18719, 0.05702, -0.06080, -0.10648, -0.27805,
    -0.38289, -0.29730, -0.22220, -0.20196, -0.18109, 0.00000,
];

/// Run the cavity to steady state; return u/U along the vertical centerline
/// at node heights, as (y, u) pairs.
fn cavity_centerline(re: f64, n: usize, u_lid: f64) -> Vec<(f64, f64)> {
    let flow = LatticeFlow::new(re, n as f64, u_lid);
    let wall = Edge::Wall { velocity: [0.0, 0.0] };
    let lid = Edge::Wall { velocity: [u_lid, 0.0] };
    let mut lat = Lattice::new(n, n, flow.tau(), Edges { left: wall, right: wall, bottom: wall, top: lid });

    // n is even, so the centerline falls between columns n/2 - 1 and n/2.
    let centerline = |lat: &Lattice| -> Vec<f64> {
        let ux = lat.velocity_x();
        (0..n).map(|j| 0.5 * (ux[lat.idx(n / 2 - 1, j)] + ux[lat.idx(n / 2, j)]) / u_lid).collect()
    };

    let check_every = (flow.steps_per_unit_time() as usize).max(100);
    let max_steps = 2_000_000u64;
    let mut prev = centerline(&lat);
    loop {
        lat.run(check_every);
        let now = centerline(&lat);
        let change = now.iter().zip(&prev).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        prev = now;
        if change < 1e-7 {
            break;
        }
        assert!(lat.steps() < max_steps, "cavity Re={re} did not reach steady state");
    }
    println!("Re={re}: n={n}, tau={:.4}, steady after {} steps", flow.tau(), lat.steps());

    let mut profile = vec![(0.0, 0.0)];
    profile.extend((0..n).map(|j| ((j as f64 + 0.5) / n as f64, prev[j])));
    profile.push((1.0, 1.0));
    profile
}

fn interpolate(profile: &[(f64, f64)], y: f64) -> f64 {
    let k = profile.windows(2).position(|w| y >= w[0].0 && y <= w[1].0).expect("y in range");
    let ((y0, u0), (y1, u1)) = (profile[k], profile[k + 1]);
    u0 + (u1 - u0) * (y - y0) / (y1 - y0)
}

fn compare(re: f64, profile: &[(f64, f64)], reference: &[f64; 17]) -> f64 {
    println!("{:>7}  {:>9}  {:>9}  {:>8}", "y", "Ghia", "lbm", "diff");
    let mut worst: f64 = 0.0;
    for (&y, &u_ref) in GHIA_Y.iter().zip(reference) {
        let u = interpolate(profile, y);
        worst = worst.max((u - u_ref).abs());
        println!("{y:>7.4}  {u_ref:>9.5}  {u:>9.5}  {:>8.5}", u - u_ref);
    }
    println!("Re={re}: worst |diff| = {worst:.4} (in units of U)");
    worst
}

#[test]
fn re100_matches_ghia() {
    let profile = cavity_centerline(100.0, 128, 0.1);
    let worst = compare(100.0, &profile, &GHIA_U_RE100);
    assert!(worst < 0.01, "worst deviation {worst:.4} U");
}

/// About a minute in release mode; run with `cargo test -- --ignored`.
#[test]
#[ignore]
fn re1000_matches_ghia() {
    let profile = cavity_centerline(1000.0, 256, 0.1);
    let worst = compare(1000.0, &profile, &GHIA_U_RE1000);
    assert!(worst < 0.02, "worst deviation {worst:.4} U");
}
