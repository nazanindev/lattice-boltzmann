//! The solver: a D2Q9 BGK lattice with Guo forcing, solid obstacles and
//! configurable domain edges.
//!
//! Each step is one fused pass per cell: pull the populations streaming in
//! from the neighbors (applying boundary rules where a neighbor is outside the
//! domain or solid), compute density and velocity, collide, and store the
//! post-collision populations in the second buffer. Rows are processed in
//! parallel with rayon; buffers are swapped after the pass.

use crate::d2q9::{equilibrium, E, MIRROR_X, MIRROR_Y, OPP, Q, W};
use rayon::prelude::*;

/// What happens to populations that would stream in from outside the domain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Edge {
    /// Wrap around to the opposite side.
    Periodic,
    /// No-slip wall at the half-way position (half a cell outside the last
    /// fluid node), moving with the given velocity. Zero velocity is a plain
    /// stationary wall; a tangential velocity drives a lid.
    Wall { velocity: [f64; 2] },
    /// Free-slip wall: populations reflect specularly, so there is no
    /// tangential friction. Useful for wind-tunnel side boundaries.
    FreeSlip,
    /// Prescribed inflow velocity, imposed on a ghost layer just outside the
    /// domain by non-equilibrium extrapolation (Guo, Zheng & Shi 2002): the
    /// ghost takes the equilibrium at the prescribed velocity and the edge
    /// cell's density, plus the edge cell's non-equilibrium part.
    Inlet { velocity: [f64; 2] },
    /// Zero-gradient outflow: incoming populations are copied from the edge
    /// column itself. Simple, but it reflects pressure waves.
    Outflow,
    /// Fixed-density (pressure) outlet by non-equilibrium extrapolation: the
    /// ghost takes the given density and the edge cell's velocity.
    Pressure { density: f64 },
}

#[derive(Clone, Copy, Debug)]
pub struct Edges {
    pub left: Edge,
    pub right: Edge,
    pub bottom: Edge,
    pub top: Edge,
}

impl Edges {
    pub fn periodic() -> Self {
        Edges { left: Edge::Periodic, right: Edge::Periodic, bottom: Edge::Periodic, top: Edge::Periodic }
    }
}

pub struct Lattice {
    nx: usize,
    ny: usize,
    /// Post-collision populations, array-of-structs: f[(y * nx + x) * Q + q].
    f: Vec<f64>,
    f_next: Vec<f64>,
    solid: Vec<bool>,
    rho: Vec<f64>,
    ux: Vec<f64>,
    uy: Vec<f64>,
    tau: f64,
    /// Uniform body force per unit volume, in lattice units.
    force: [f64; 2],
    edges: Edges,
    steps: u64,
    sponge: Option<Sponge>,
}

/// An absorbing layer: inside it, populations are relaxed toward an
/// equilibrium with a per-cell strength in [0, 1]. Pressure waves entering the
/// layer die out instead of reflecting off the boundary. The flow inside the
/// layer is not physical; keep it away from anything you measure.
///
/// With `velocity: None` the target is the cell's own velocity at the target
/// density, so the layer damps pressure only and lets vortices pass through.
#[derive(Clone, Debug)]
pub struct Sponge {
    pub strength: Vec<f64>,
    pub density: f64,
    pub velocity: Option<[f64; 2]>,
}

impl Sponge {
    /// Layers along the left and right edges, strength rising quadratically
    /// from zero to `max` over `width` cells.
    pub fn left_right(nx: usize, ny: usize, width: usize, max: f64, density: f64, velocity: Option<[f64; 2]>) -> Self {
        let mut strength = vec![0.0; nx * ny];
        for x in 0..nx {
            let depth = width.saturating_sub(x.min(nx - 1 - x)) as f64 / width as f64;
            let s = max * depth * depth;
            for y in 0..ny {
                strength[y * nx + x] = s;
            }
        }
        Sponge { strength, density, velocity }
    }
}

/// Where a pulled population comes from.
enum Source {
    /// Post-collision population `q` of cell `idx`, plus an additive term
    /// (nonzero for moving walls).
    Cell { idx: usize, q: usize, add: f64 },
    /// A value computed directly (ghost layers of open boundaries).
    Value(f64),
}

impl Lattice {
    /// A lattice at rest with density 1 everywhere.
    pub fn new(nx: usize, ny: usize, tau: f64, edges: Edges) -> Self {
        assert!(nx >= 2 && ny >= 2, "lattice must be at least 2x2");
        assert!(tau > 0.5, "tau must exceed 0.5 (viscosity must be positive), got {tau}");
        let n = nx * ny;
        let mut lat = Lattice {
            nx,
            ny,
            f: vec![0.0; n * Q],
            f_next: vec![0.0; n * Q],
            solid: vec![false; n],
            rho: vec![1.0; n],
            ux: vec![0.0; n],
            uy: vec![0.0; n],
            tau,
            force: [0.0; 2],
            edges,
            steps: 0,
            sponge: None,
        };
        lat.fill_equilibrium(1.0, [0.0, 0.0]);
        lat
    }

    pub fn nx(&self) -> usize { self.nx }
    pub fn ny(&self) -> usize { self.ny }
    pub fn tau(&self) -> f64 { self.tau }
    pub fn steps(&self) -> u64 { self.steps }
    pub fn edges(&self) -> Edges { self.edges }

    /// Kinematic viscosity in lattice units, nu = c_s^2 (tau - 1/2).
    pub fn viscosity(&self) -> f64 { (self.tau - 0.5) / 3.0 }

    pub fn set_tau(&mut self, tau: f64) {
        assert!(tau > 0.5, "tau must exceed 0.5, got {tau}");
        self.tau = tau;
    }

    pub fn set_viscosity(&mut self, nu: f64) { self.set_tau(3.0 * nu + 0.5); }

    pub fn set_force(&mut self, force: [f64; 2]) { self.force = force; }

    pub fn set_edges(&mut self, edges: Edges) { self.edges = edges; }

    pub fn set_sponge(&mut self, sponge: Option<Sponge>) {
        if let Some(sp) = &sponge {
            assert_eq!(sp.strength.len(), self.nx * self.ny, "sponge must cover the lattice");
        }
        self.sponge = sponge;
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize) -> usize { y * self.nx + x }

    pub fn is_solid(&self, x: usize, y: usize) -> bool { self.solid[self.idx(x, y)] }

    /// Mark or clear a solid cell. A cell that becomes fluid is reset to rest.
    pub fn set_solid(&mut self, x: usize, y: usize, solid: bool) {
        let i = self.idx(x, y);
        if self.solid[i] == solid {
            return;
        }
        self.solid[i] = solid;
        let mut feq = [0.0; Q];
        equilibrium(1.0, [0.0, 0.0], &mut feq);
        self.f[i * Q..(i + 1) * Q].copy_from_slice(&feq);
        self.rho[i] = 1.0;
        self.ux[i] = 0.0;
        self.uy[i] = 0.0;
    }

    pub fn clear_solids(&mut self) {
        for y in 0..self.ny {
            for x in 0..self.nx {
                self.set_solid(x, y, false);
            }
        }
    }

    /// Set every fluid cell to equilibrium at the given density and velocity.
    pub fn fill_equilibrium(&mut self, rho: f64, u: [f64; 2]) {
        let mut feq = [0.0; Q];
        equilibrium(rho, u, &mut feq);
        for i in 0..self.nx * self.ny {
            self.f[i * Q..(i + 1) * Q].copy_from_slice(&feq);
            let fluid = !self.solid[i];
            self.rho[i] = if fluid { rho } else { 1.0 };
            self.ux[i] = if fluid { u[0] } else { 0.0 };
            self.uy[i] = if fluid { u[1] } else { 0.0 };
        }
    }

    /// Overwrite the populations of fluid cells for which `pick` returns
    /// `Some`. Used to seed perturbations and custom initial conditions.
    pub fn set_populations_in(&mut self, mut pick: impl FnMut(usize, usize) -> Option<[f64; Q]>) {
        for y in 0..self.ny {
            for x in 0..self.nx {
                let i = self.idx(x, y);
                if self.solid[i] {
                    continue;
                }
                if let Some(f) = pick(x, y) {
                    self.f[i * Q..(i + 1) * Q].copy_from_slice(&f);
                }
            }
        }
    }

    /// Density field from the most recent step (row-major, y * nx + x).
    pub fn density(&self) -> &[f64] { &self.rho }
    /// x velocity field from the most recent step. Zero in solid cells.
    pub fn velocity_x(&self) -> &[f64] { &self.ux }
    /// y velocity field from the most recent step. Zero in solid cells.
    pub fn velocity_y(&self) -> &[f64] { &self.uy }
    pub fn solids(&self) -> &[bool] { &self.solid }

    /// Total mass over fluid cells.
    pub fn total_mass(&self) -> f64 {
        (0..self.nx * self.ny).filter(|&i| !self.solid[i]).map(|i| self.rho[i]).sum()
    }

    /// Vorticity (curl of velocity) by central differences, zero on the
    /// domain border and next to solids.
    pub fn vorticity(&self, out: &mut Vec<f64>) {
        let (nx, ny) = (self.nx, self.ny);
        out.clear();
        out.resize(nx * ny, 0.0);
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let i = y * nx + x;
                let (l, r, d, u) = (i - 1, i + 1, i - nx, i + nx);
                if self.solid[i] || self.solid[l] || self.solid[r] || self.solid[d] || self.solid[u] {
                    continue;
                }
                out[i] = 0.5 * ((self.uy[r] - self.uy[l]) - (self.ux[u] - self.ux[d]));
            }
        }
    }

    pub fn run(&mut self, steps: usize) {
        for _ in 0..steps {
            self.step();
        }
    }

    /// Advance one time step.
    pub fn step(&mut self) {
        let nx = self.nx;
        let ctx = StepCtx {
            nx,
            ny: self.ny,
            f: &self.f,
            solid: &self.solid,
            omega: 1.0 / self.tau,
            force: self.force,
            edges: self.edges,
            sponge: self.sponge.as_ref().map(|sp| (sp.strength.as_slice(), sp.density, sp.velocity)),
        };
        self.f_next
            .par_chunks_mut(nx * Q)
            .zip(self.rho.par_chunks_mut(nx))
            .zip(self.ux.par_chunks_mut(nx))
            .zip(self.uy.par_chunks_mut(nx))
            .enumerate()
            .for_each(|(y, (((frow, rrow), uxrow), uyrow))| {
                ctx.update_row(y, frow, rrow, uxrow, uyrow);
            });
        std::mem::swap(&mut self.f, &mut self.f_next);
        self.steps += 1;
    }
}

struct StepCtx<'a> {
    nx: usize,
    ny: usize,
    f: &'a [f64],
    solid: &'a [bool],
    omega: f64,
    force: [f64; 2],
    edges: Edges,
    sponge: Option<(&'a [f64], f64, Option<[f64; 2]>)>,
}

impl StepCtx<'_> {
    fn update_row(&self, y: usize, frow: &mut [f64], rrow: &mut [f64], uxrow: &mut [f64], uyrow: &mut [f64]) {
        let nx = self.nx;
        let mut fin = [0.0; Q];
        let mut feq = [0.0; Q];
        let [fx, fy] = self.force;
        let has_force = fx != 0.0 || fy != 0.0;
        let src_coeff = 1.0 - 0.5 * self.omega;

        for x in 0..nx {
            let here = y * nx + x;
            let out = &mut frow[x * Q..(x + 1) * Q];
            if self.solid[here] {
                // Solid cells keep whatever they hold; nothing reads them.
                out.copy_from_slice(&self.f[here * Q..(here + 1) * Q]);
                rrow[x] = 1.0;
                uxrow[x] = 0.0;
                uyrow[x] = 0.0;
                continue;
            }

            // Stream: pull each population from where it came from.
            for q in 0..Q {
                fin[q] = match self.source(x, y, q) {
                    Source::Cell { idx, q: qs, add } => self.f[idx * Q + qs] + add,
                    Source::Value(v) => v,
                };
            }

            // Moments. With Guo forcing the physical velocity includes half the force.
            let mut rho = 0.0;
            let mut mx = 0.0;
            let mut my = 0.0;
            for q in 0..Q {
                rho += fin[q];
                mx += fin[q] * E[q][0] as f64;
                my += fin[q] * E[q][1] as f64;
            }
            let ux = (mx + 0.5 * fx) / rho;
            let uy = (my + 0.5 * fy) / rho;
            rrow[x] = rho;
            uxrow[x] = ux;
            uyrow[x] = uy;

            // BGK collision with Guo's forcing term.
            equilibrium(rho, [ux, uy], &mut feq);
            for q in 0..Q {
                let mut v = fin[q] - self.omega * (fin[q] - feq[q]);
                if has_force {
                    let (ex, ey) = (E[q][0] as f64, E[q][1] as f64);
                    let eu = ex * ux + ey * uy;
                    let term = 3.0 * ((ex - ux) * fx + (ey - uy) * fy) + 9.0 * eu * (ex * fx + ey * fy);
                    v += src_coeff * W[q] * term;
                }
                out[q] = v;
            }
            if let Some((strength, density, velocity)) = self.sponge {
                let s = strength[here];
                if s > 0.0 {
                    let mut target = [0.0; Q];
                    equilibrium(density, velocity.unwrap_or([ux, uy]), &mut target);
                    for q in 0..Q {
                        out[q] -= s * (out[q] - target[q]);
                    }
                }
            }
        }
    }

    /// Resolve where population `q` arriving at (x, y) streams in from.
    #[inline(always)]
    fn source(&self, x: usize, y: usize, q: usize) -> Source {
        let (nx, ny) = (self.nx as i64, self.ny as i64);
        let here = (y as i64 * nx + x as i64) as usize;
        let mut xn = x as i64 - E[q][0] as i64;
        let mut yn = y as i64 - E[q][1] as i64;
        let mut qs = q;

        // Bounce-back off a wall moving with `v` (half-way rule, rho_wall ~ 1).
        let bounce = |v: [f64; 2]| {
            let add = 6.0 * W[q] * (E[q][0] as f64 * v[0] + E[q][1] as f64 * v[1]);
            Source::Cell { idx: here, q: OPP[q], add }
        };

        if yn < 0 || yn >= ny {
            let edge = if yn < 0 { self.edges.bottom } else { self.edges.top };
            match edge {
                Edge::Periodic => yn = yn.rem_euclid(ny),
                Edge::Wall { velocity } => return bounce(velocity),
                Edge::Inlet { velocity } => return Source::Value(self.ghost(here, q, None, Some(velocity))),
                Edge::Pressure { density } => return Source::Value(self.ghost(here, q, Some(density), None)),
                Edge::FreeSlip => {
                    yn = y as i64;
                    qs = MIRROR_Y[qs];
                }
                Edge::Outflow => yn = yn.clamp(0, ny - 1),
            }
        }
        if xn < 0 || xn >= nx {
            let edge = if xn < 0 { self.edges.left } else { self.edges.right };
            match edge {
                Edge::Periodic => xn = xn.rem_euclid(nx),
                Edge::Wall { velocity } => return bounce(velocity),
                Edge::Inlet { velocity } => return Source::Value(self.ghost(here, q, None, Some(velocity))),
                Edge::Pressure { density } => return Source::Value(self.ghost(here, q, Some(density), None)),
                Edge::FreeSlip => {
                    xn = x as i64;
                    qs = MIRROR_X[qs];
                }
                Edge::Outflow => xn = xn.clamp(0, nx - 1),
            }
        }

        let src = (yn * nx + xn) as usize;
        if self.solid[src] {
            return bounce([0.0, 0.0]);
        }
        Source::Cell { idx: src, q: qs, add: 0.0 }
    }

    /// Population `q` of a ghost cell next to edge cell `edge_idx`, by
    /// non-equilibrium extrapolation. The ghost's density and velocity are the
    /// edge cell's, except where overridden.
    fn ghost(&self, edge_idx: usize, q: usize, density: Option<f64>, velocity: Option<[f64; 2]>) -> f64 {
        let fe = &self.f[edge_idx * Q..(edge_idx + 1) * Q];
        let (mut rho, mut mx, mut my) = (0.0, 0.0, 0.0);
        for k in 0..Q {
            rho += fe[k];
            mx += fe[k] * E[k][0] as f64;
            my += fe[k] * E[k][1] as f64;
        }
        let u_edge = [mx / rho, my / rho];
        let mut feq_edge = [0.0; Q];
        let mut feq_ghost = [0.0; Q];
        equilibrium(rho, u_edge, &mut feq_edge);
        equilibrium(density.unwrap_or(rho), velocity.unwrap_or(u_edge), &mut feq_ghost);
        feq_ghost[q] + (fe[q] - feq_edge[q])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rest_state_stays_at_rest() {
        let mut lat = Lattice::new(16, 12, 0.8, Edges::periodic());
        lat.run(50);
        for i in 0..16 * 12 {
            assert!((lat.density()[i] - 1.0).abs() < 1e-14);
            assert!(lat.velocity_x()[i].abs() < 1e-14);
        }
    }

    #[test]
    fn periodic_box_conserves_mass_and_momentum() {
        let mut lat = Lattice::new(20, 20, 0.7, Edges::periodic());
        // A shear wave: momentum sums to zero, mass to 400.
        let mut feq = [0.0; Q];
        for y in 0..20 {
            let u = 0.05 * (2.0 * std::f64::consts::PI * y as f64 / 20.0).sin();
            equilibrium(1.0, [u, 0.0], &mut feq);
            for x in 0..20 {
                let i = lat.idx(x, y);
                lat.f[i * Q..(i + 1) * Q].copy_from_slice(&feq);
            }
        }
        lat.run(200);
        let mass = lat.total_mass();
        let px: f64 = lat.velocity_x().iter().zip(lat.density()).map(|(u, r)| u * r).sum();
        assert!((mass - 400.0).abs() < 1e-10, "mass drifted to {mass}");
        assert!(px.abs() < 1e-12, "momentum drifted to {px}");
    }

    #[test]
    fn closed_box_with_obstacle_conserves_mass() {
        let wall = Edge::Wall { velocity: [0.0, 0.0] };
        let mut lat = Lattice::new(30, 20, 0.6, Edges { left: wall, right: wall, bottom: wall, top: wall });
        for y in 8..12 {
            for x in 12..16 {
                lat.set_solid(x, y, true);
            }
        }
        lat.set_force([1e-5, 0.0]);
        let before = lat.total_mass();
        lat.run(500);
        let after = lat.total_mass();
        assert!((after - before).abs() < 1e-9, "mass {before} -> {after}");
    }
}
