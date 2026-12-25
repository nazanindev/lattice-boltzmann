//! Vortex shedding behind a circular cylinder at Re = 100.
//!
//! Above Re ~ 47 the wake behind a cylinder goes unstable and sheds vortices
//! alternately from each side (the von Karman street). The shedding frequency
//! f, made dimensionless as the Strouhal number St = f D / U, is a measured
//! function of Re. Williamson's fit for the laminar regime
//! (Annu. Rev. Fluid Mech. 28:477-539, 1996; originally Williamson 1988),
//! St = -3.3265/Re + 0.1816 + 1.6e-4 Re, gives St = 0.164 at Re = 100.
//!
//! Setup: a wind tunnel 40 D long and 20 D tall, velocity inlet on the left,
//! fixed-pressure outlet on the right, free-slip top and bottom so the walls
//! don't grow boundary layers. The cylinder sits 15 D downstream of the inlet.
//! A small initial transverse kick breaks the symmetry so shedding starts
//! sooner; the frequency itself doesn't depend on it.
//!
//! What the geometry costs (measured with the `cylinder_probe` example, D = 20
//! unless noted, Mach 0.087):
//!
//! | inlet upstream | height | St     |
//! |----------------|--------|--------|
//! | 5 D            | 10 D   | 0.176  |
//! | 5 D            | 20 D   | 0.174  |
//! | 5 D            | 40 D   | 0.173  |
//! | 10 D           | 20 D   | 0.167  |
//! | 15 D           | 20 D   | 0.166  |
//! | 15 D (D = 16)  | 20 D   | 0.164  |
//!
//! A uniform inlet close to the cylinder is the dominant error, then
//! blockage. Halving the Mach number moved St by under 1%. An earlier
//! zero-gradient outlet reflected pressure waves and made the taller
//! tunnels go haywire; the pressure outlet fixed that.

use lbm::d2q9::{equilibrium, Q};
use lbm::units::LatticeFlow;
use lbm::{Edge, Edges, Lattice};

fn williamson_strouhal(re: f64) -> f64 {
    -3.3265 / re + 0.1816 + 1.6e-4 * re
}

fn measure_strouhal(re: f64, d: usize, u: f64, upstream_d: usize, length_d: usize, height_d: usize) -> f64 {
    let flow = LatticeFlow::new(re, d as f64, u);
    let (nx, ny) = (length_d * d, height_d * d);
    let edges = Edges {
        left: Edge::Inlet { velocity: [u, 0.0] },
        right: Edge::Pressure { density: 1.0 },
        bottom: Edge::FreeSlip,
        top: Edge::FreeSlip,
    };
    let mut lat = Lattice::new(nx, ny, flow.tau(), edges);

    let (cx, cy, r) = ((upstream_d * d) as f64, ny as f64 / 2.0, d as f64 / 2.0);
    for y in 0..ny {
        for x in 0..nx {
            let (dx, dy) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
            if dx * dx + dy * dy <= r * r {
                lat.set_solid(x, y, true);
            }
        }
    }
    lat.fill_equilibrium(1.0, [u, 0.0]);
    // Symmetry-breaking kick: a short band of transverse velocity behind the cylinder.
    let mut feq = [0.0; Q];
    equilibrium(1.0, [u, 0.1 * u], &mut feq);
    lat.set_populations_in(|x, y| {
        let (x, y) = (x as f64, y as f64);
        (x > cx + r && x < cx + 3.0 * r && y > cy && y < cy + r).then_some(feq)
    });

    // Probe the transverse velocity two diameters behind the cylinder, on the axis.
    let probe = lat.idx((cx + 2.0 * d as f64) as usize, ny / 2);
    let per_time = flow.steps_per_unit_time();
    let transient = (80.0 * per_time) as usize;
    let window = (70.0 * per_time) as usize;
    lat.run(transient);

    // Times of upward zero crossings, linearly interpolated between steps.
    let mut crossings = Vec::new();
    let mut prev = lat.velocity_y()[probe];
    for step in 0..window {
        lat.step();
        let v = lat.velocity_y()[probe];
        if prev < 0.0 && v >= 0.0 {
            crossings.push(step as f64 - 1.0 + prev / (prev - v));
        }
        prev = v;
    }
    assert!(crossings.len() >= 10, "only {} shedding cycles observed; wake never went unsteady?", crossings.len());

    let periods = (crossings.len() - 1) as f64;
    let period = (crossings.last().unwrap() - crossings[0]) / periods;
    let st = d as f64 / (period * u);
    println!(
        "Re={re}: D={d}, upstream {upstream_d}D, H={height_d}D, tau={:.4}, Mach={:.3}, {} cycles, period {:.1} steps, St={st:.4}",
        flow.tau(),
        flow.mach(),
        crossings.len() - 1,
        period
    );
    st
}

#[test]
fn re100_strouhal_matches_williamson() {
    let re = 100.0;
    let st = measure_strouhal(re, 16, 0.05, 15, 40, 20);
    let reference = williamson_strouhal(re);
    let rel = (st - reference) / reference;
    println!("reference St={reference:.4}, relative difference {:+.2}%", 100.0 * rel);
    assert!(rel.abs() < 0.03, "St={st:.4} vs {reference:.4}");
}

/// Diagnostic sweep over tunnel height and resolution. Slow; run explicitly.
#[test]
#[ignore]
fn strouhal_sweep() {
    for (d, up, len, h) in [(16, 15, 40, 20), (20, 15, 40, 20), (20, 10, 35, 20), (20, 15, 40, 40)] {
        measure_strouhal(100.0, d, 0.05, up, len, h);
    }
}
