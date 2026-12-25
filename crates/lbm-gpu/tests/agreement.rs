//! The GPU backend against the CPU reference.
//!
//! The CPU runs in f64, the GPU in f32 with shifted populations, so agreement
//! is to single-precision roundoff, not bit-for-bit. Every boundary type is in
//! play in the first test so a mismatch in any rule shows up.
//!
//! Tests skip (pass with a message) if no GPU adapter is available.

use lbm::{Edge3, Edges3, Lattice3};
use lbm_gpu::{Gpu, GpuLattice};
use std::f64::consts::PI;

fn gpu() -> Option<Gpu> {
    let g = Gpu::headless();
    if g.is_none() {
        eprintln!("no GPU adapter; skipping");
    }
    g
}

/// Max |u_gpu - u_cpu| over fluid cells, relative to the max CPU speed.
fn velocity_mismatch(cpu: &Lattice3, gpu: &GpuLattice) -> f64 {
    let fields = gpu.read_fields();
    let mut worst: f64 = 0.0;
    let mut vmax: f64 = 0.0;
    for (i, (u, f)) in cpu.velocity().iter().zip(&fields).enumerate() {
        if cpu.solids()[i] {
            continue;
        }
        for a in 0..3 {
            worst = worst.max((u[a] - f[1 + a] as f64).abs());
            vmax = vmax.max(u[a].abs());
        }
    }
    worst / vmax
}

#[test]
fn every_boundary_type_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let n = [40, 24, 20];
    let u_in = 0.05;
    let edges = Edges3([
        [Edge3::Inlet { velocity: [u_in, 0.0, 0.0] }, Edge3::Pressure { density: 1.0 }],
        [Edge3::FreeSlip, Edge3::Wall { velocity: [0.02, 0.0, 0.01] }],
        [Edge3::Periodic, Edge3::Periodic],
    ]);
    let mut cpu = Lattice3::new(n, 0.56, edges);
    // A sphere, slightly off-center so the flow isn't symmetric.
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let d = [x as f64 - 12.3, y as f64 - 11.6, z as f64 - 9.8];
                if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < 16.0 {
                    cpu.set_solid(x, y, z, true);
                }
            }
        }
    }
    let mut sponge = vec![0.0; cpu.cells()];
    for (i, s) in sponge.iter_mut().enumerate() {
        let x = i % n[0];
        if x >= n[0] - 6 {
            *s = 0.05 * (x - (n[0] - 6)) as f64;
        }
    }
    cpu.set_sponge(Some(sponge));
    cpu.set_force([1e-6, -2e-6, 5e-7]);
    cpu.fill_equilibrium(1.0, [u_in, 0.0, 0.0]);

    let mut gpu_lat = GpuLattice::from_cpu(&gpu, &cpu);
    for chunk in [1usize, 9, 40, 150] {
        cpu.run(chunk);
        gpu_lat.run(chunk);
        let mismatch = velocity_mismatch(&cpu, &gpu_lat);
        println!("after {:>3} steps: max velocity mismatch {:.2e} of max speed", cpu.steps(), mismatch);
        assert!(mismatch < 1e-4, "GPU and CPU diverged: {mismatch:.3e}");
    }
    let f_cpu = cpu.populations();
    let f_gpu = gpu_lat.read_populations();
    let worst = f_cpu.iter().zip(&f_gpu).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    println!("max population mismatch {worst:.2e}");
    assert!(worst < 1e-5);
}

#[test]
fn gpu_shear_wave_decays_at_the_viscous_rate() {
    let Some(gpu) = gpu() else { return };
    let l = 64usize;
    let tau = 0.8;
    let k = 2.0 * PI / l as f64;
    let mut cpu = Lattice3::new([8, l, 8], tau, Edges3::periodic());
    cpu.set_populations(|_, y, _| Some((1.0, [1e-3 * (k * (y as f64 + 0.5)).sin(), 0.0, 0.0])));
    let mut g = GpuLattice::from_cpu(&gpu, &cpu);
    let amplitude = |g: &GpuLattice| -> f64 {
        let f = g.read_fields();
        let mut s = 0.0;
        for (i, v) in f.iter().enumerate() {
            let y = (i / 8) % l;
            s += v[1] as f64 * (k * (y as f64 + 0.5)).sin();
        }
        2.0 * s / f.len() as f64
    };
    g.run(100);
    let a1 = amplitude(&g);
    let t = 4000;
    g.run(t);
    let a2 = amplitude(&g);
    let nu_measured = -(a2 / a1).ln() / (k * k * t as f64);
    let nu = (tau - 0.5) / 3.0;
    let rel = (nu_measured - nu) / nu;
    println!("GPU shear wave: nu {nu_measured:.6} vs {nu:.6} ({:+.3}%)", 100.0 * rel);
    assert!(rel.abs() < 0.01);
}

#[test]
fn gpu_duct_flow_matches_the_cpu_steady_state() {
    let Some(gpu) = gpu() else { return };
    let n = 24;
    let wall = Edge3::Wall { velocity: [0.0; 3] };
    let edges = Edges3([[Edge3::Periodic; 2], [wall; 2], [wall; 2]]);
    let mut cpu = Lattice3::new([2, n, n], 0.8, edges);
    cpu.set_force([1e-6, 0.0, 0.0]);
    let mut g = GpuLattice::from_cpu(&gpu, &cpu);
    // Several viscous times n^2 / nu.
    let steps = (8.0 * (n * n) as f64 / cpu.viscosity()) as usize;
    cpu.run(steps);
    g.run(steps);
    let mismatch = velocity_mismatch(&cpu, &g);
    println!("duct after {steps} steps: relative mismatch {mismatch:.2e}");
    assert!(mismatch < 1e-4);
}
