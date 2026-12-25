//! Diagnostic: dump the wake probe signal, total mass and mean outlet velocity
//! for the cylinder case as CSV.
//! Usage: cylinder_probe <D> <H in D> <convective times> [upstream in D] [u*1000] [length in D]
use lbm::d2q9::{equilibrium, Q};
use lbm::units::LatticeFlow;
use lbm::{Edge, Edges, Lattice};

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    let (d, h, times) = (a[0], a[1], a[2]);
    let up = a.get(3).copied().unwrap_or(5) as f64;
    let u = a.get(4).copied().unwrap_or(50) as f64 / 1000.0;
    let len = a.get(5).copied().unwrap_or(25);
    let steps = (times as f64 * d as f64 / u) as usize;
    let every = ((d as f64 / u) / 40.0).max(1.0) as usize;
    let flow = LatticeFlow::new(100.0, d as f64, u);
    let (nx, ny) = (len * d, h * d);
    let edges = Edges { left: Edge::Inlet { velocity: [u, 0.0] }, right: Edge::Pressure { density: 1.0 }, bottom: Edge::FreeSlip, top: Edge::FreeSlip };
    let mut lat = Lattice::new(nx, ny, flow.tau(), edges);
    let (cx, cy, r) = (up * d as f64, ny as f64 / 2.0, d as f64 / 2.0);
    for y in 0..ny { for x in 0..nx {
        let (dx, dy) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
        if dx * dx + dy * dy <= r * r { lat.set_solid(x, y, true); }
    }}
    lat.fill_equilibrium(1.0, [u, 0.0]);
    let mut feq = [0.0; Q];
    equilibrium(1.0, [u, 0.1 * u], &mut feq);
    lat.set_populations_in(|x, y| { let (x, y) = (x as f64, y as f64); (x > cx + r && x < cx + 3.0 * r && y > cy && y < cy + r).then_some(feq) });
    let probe = lat.idx((cx + 2.0 * d as f64) as usize, ny / 2);
    eprintln!("tau={:.4} steps={steps} every={every}", flow.tau());
    println!("step,uy_probe,mass_per_cell,u_outlet,rho_probe");
    let fluid = lat.solids().iter().filter(|s| !**s).count() as f64;
    for s in 0..steps {
        lat.step();
        if s % every == 0 {
            let uo: f64 = (0..ny).map(|y| lat.velocity_x()[lat.idx(nx - 1, y)]).sum::<f64>() / ny as f64;
            println!("{s},{:.6e},{:.8},{:.6e},{:.8}", lat.velocity_y()[probe], lat.total_mass() / fluid, uo, lat.density()[probe]);
        }
    }
}
