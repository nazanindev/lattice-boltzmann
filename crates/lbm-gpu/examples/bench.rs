//! Throughput benchmark: million lattice updates per second (MLUPS).
//! Usage: bench [nx ny nz] [steps]
use lbm::{Edge3, Edges3, Lattice3};
use lbm_gpu::{Gpu, GpuLattice};
use std::time::Instant;

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    let n = if a.len() >= 3 { [a[0], a[1], a[2]] } else { [256, 128, 128] };
    let steps = a.get(3).copied().unwrap_or(500);
    let gpu = Gpu::headless().expect("no GPU");
    let edges = Edges3([
        [Edge3::Inlet { velocity: [0.05, 0.0, 0.0] }, Edge3::Pressure { density: 1.0 }],
        [Edge3::FreeSlip; 2],
        [Edge3::FreeSlip; 2],
    ]);
    let mut cpu = Lattice3::new(n, 0.52, edges);
    cpu.fill_equilibrium(1.0, [0.05, 0.0, 0.0]);
    let mut g = GpuLattice::from_cpu(&gpu, &cpu);
    g.run(20);
    g.wait();
    let t = Instant::now();
    g.run(steps);
    g.wait();
    let secs = t.elapsed().as_secs_f64();
    let cells = g.cells() as f64;
    let mlups = cells * steps as f64 / secs / 1e6;
    // Each update reads and writes 19 f32 populations.
    let gbps = mlups * 1e6 * 19.0 * 4.0 * 2.0 / 1e9;
    println!(
        "{} | {}x{}x{} = {:.2}M cells | {steps} steps in {secs:.2}s | {mlups:.0} MLUPS | ~{gbps:.0} GB/s population traffic | {:.0} MB on GPU",
        gpu.adapter_name, n[0], n[1], n[2], cells / 1e6, g.memory_bytes() as f64 / 1e6
    );
}
