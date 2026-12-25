//! D3Q19 BGK solver on the CPU in double precision.
//!
//! This is the reference implementation: the GPU backend implements the same
//! step, and the cross-backend tests compare the two. Keep the boundary rules
//! here and in the WGSL kernel identical, including the order in which edges
//! are resolved (z, then y, then x).

use crate::d3q19::{equilibrium, E, MIRROR, OPP, Q, W};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Edge3 {
    Periodic,
    /// Half-way bounce-back wall moving with the given velocity.
    Wall { velocity: [f64; 3] },
    FreeSlip,
    /// Prescribed velocity by non-equilibrium extrapolation onto a ghost layer.
    Inlet { velocity: [f64; 3] },
    /// Prescribed density by non-equilibrium extrapolation onto a ghost layer.
    Pressure { density: f64 },
}

/// Boundary on the low and high side of each axis: `[[x_lo, x_hi], [y_lo, y_hi], [z_lo, z_hi]]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edges3(pub [[Edge3; 2]; 3]);

impl Edges3 {
    pub fn periodic() -> Self {
        Edges3([[Edge3::Periodic; 2]; 3])
    }
}

pub struct Lattice3 {
    pub(crate) n: [usize; 3],
    /// Post-collision populations, f[cell * Q + q], cell = (z * ny + y) * nx + x.
    f: Vec<f64>,
    f_next: Vec<f64>,
    solid: Vec<bool>,
    rho: Vec<f64>,
    u: Vec<[f64; 3]>,
    tau: f64,
    force: [f64; 3],
    edges: Edges3,
    sponge: Option<Vec<f64>>,
    steps: u64,
}

enum Src {
    Cell { idx: usize, q: usize, add: f64 },
    Value(f64),
}

impl Lattice3 {
    pub fn new(n: [usize; 3], tau: f64, edges: Edges3) -> Self {
        assert!(n.iter().all(|&k| k >= 2), "lattice must be at least 2 cells on each axis");
        assert!(tau > 0.5, "tau must exceed 0.5, got {tau}");
        let cells = n[0] * n[1] * n[2];
        let mut lat = Lattice3 {
            n,
            f: vec![0.0; cells * Q],
            f_next: vec![0.0; cells * Q],
            solid: vec![false; cells],
            rho: vec![1.0; cells],
            u: vec![[0.0; 3]; cells],
            tau,
            force: [0.0; 3],
            edges,
            sponge: None,
            steps: 0,
        };
        lat.fill_equilibrium(1.0, [0.0; 3]);
        lat
    }

    pub fn dims(&self) -> [usize; 3] { self.n }
    pub fn cells(&self) -> usize { self.n[0] * self.n[1] * self.n[2] }
    pub fn tau(&self) -> f64 { self.tau }
    pub fn viscosity(&self) -> f64 { (self.tau - 0.5) / 3.0 }
    pub fn steps(&self) -> u64 { self.steps }
    pub fn edges(&self) -> Edges3 { self.edges }
    pub fn force(&self) -> [f64; 3] { self.force }
    pub fn set_force(&mut self, force: [f64; 3]) { self.force = force; }
    pub fn set_tau(&mut self, tau: f64) {
        assert!(tau > 0.5);
        self.tau = tau;
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize, z: usize) -> usize { (z * self.n[1] + y) * self.n[0] + x }

    pub fn solids(&self) -> &[bool] { &self.solid }
    pub fn density(&self) -> &[f64] { &self.rho }
    pub fn velocity(&self) -> &[[f64; 3]] { &self.u }
    pub fn populations(&self) -> &[f64] { &self.f }
    pub fn sponge(&self) -> Option<&[f64]> { self.sponge.as_deref() }

    /// Pressure-only absorbing layer (relaxes density to 1, keeps local velocity).
    pub fn set_sponge(&mut self, strength: Option<Vec<f64>>) {
        if let Some(s) = &strength {
            assert_eq!(s.len(), self.cells());
        }
        self.sponge = strength;
    }

    pub fn set_solid(&mut self, x: usize, y: usize, z: usize, solid: bool) {
        let i = self.idx(x, y, z);
        self.solid[i] = solid;
        let mut feq = [0.0; Q];
        equilibrium(1.0, [0.0; 3], &mut feq);
        self.f[i * Q..(i + 1) * Q].copy_from_slice(&feq);
        self.rho[i] = 1.0;
        self.u[i] = [0.0; 3];
    }

    pub fn fill_equilibrium(&mut self, rho: f64, u: [f64; 3]) {
        self.set_populations(|_, _, _| Some((rho, u)));
    }

    /// Set fluid cells to equilibrium at the (density, velocity) `pick` returns.
    pub fn set_populations(&mut self, mut pick: impl FnMut(usize, usize, usize) -> Option<(f64, [f64; 3])>) {
        let mut feq = [0.0; Q];
        let [nx, ny, nz] = self.n;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = self.idx(x, y, z);
                    if self.solid[i] {
                        continue;
                    }
                    if let Some((rho, u)) = pick(x, y, z) {
                        equilibrium(rho, u, &mut feq);
                        self.f[i * Q..(i + 1) * Q].copy_from_slice(&feq);
                        self.rho[i] = rho;
                        self.u[i] = u;
                    }
                }
            }
        }
    }

    pub fn total_mass(&self) -> f64 {
        (0..self.cells()).filter(|&i| !self.solid[i]).map(|i| self.rho[i]).sum()
    }

    pub fn run(&mut self, steps: usize) {
        for _ in 0..steps {
            self.step();
        }
    }

    pub fn step(&mut self) {
        let nx = self.n[0];
        let ctx = Ctx {
            n: self.n,
            f: &self.f,
            solid: &self.solid,
            omega: 1.0 / self.tau,
            force: self.force,
            edges: self.edges,
            sponge: self.sponge.as_deref(),
        };
        self.f_next
            .par_chunks_mut(nx * Q)
            .zip(self.rho.par_chunks_mut(nx))
            .zip(self.u.par_chunks_mut(nx))
            .enumerate()
            .for_each(|(row, ((frow, rrow), urow))| ctx.row(row, frow, rrow, urow));
        std::mem::swap(&mut self.f, &mut self.f_next);
        self.steps += 1;
    }
}

struct Ctx<'a> {
    n: [usize; 3],
    f: &'a [f64],
    solid: &'a [bool],
    omega: f64,
    force: [f64; 3],
    edges: Edges3,
    sponge: Option<&'a [f64]>,
}

impl Ctx<'_> {
    fn row(&self, row: usize, frow: &mut [f64], rrow: &mut [f64], urow: &mut [[f64; 3]]) {
        let [nx, ny, _] = self.n;
        let (y, z) = (row % ny, row / ny);
        let mut fin = [0.0; Q];
        let mut feq = [0.0; Q];
        let fv = self.force;
        let has_force = fv != [0.0; 3];
        let src_coeff = 1.0 - 0.5 * self.omega;
        for x in 0..nx {
            let here = row * nx + x;
            let out = &mut frow[x * Q..(x + 1) * Q];
            if self.solid[here] {
                out.copy_from_slice(&self.f[here * Q..(here + 1) * Q]);
                rrow[x] = 1.0;
                urow[x] = [0.0; 3];
                continue;
            }
            for q in 0..Q {
                fin[q] = match self.source([x, y, z], here, q) {
                    Src::Cell { idx, q: qs, add } => self.f[idx * Q + qs] + add,
                    Src::Value(v) => v,
                };
            }
            let mut rho = 0.0;
            let mut m = [0.0; 3];
            for q in 0..Q {
                rho += fin[q];
                for a in 0..3 {
                    m[a] += fin[q] * E[q][a] as f64;
                }
            }
            let u = [(m[0] + 0.5 * fv[0]) / rho, (m[1] + 0.5 * fv[1]) / rho, (m[2] + 0.5 * fv[2]) / rho];
            rrow[x] = rho;
            urow[x] = u;
            equilibrium(rho, u, &mut feq);
            for q in 0..Q {
                let mut v = fin[q] - self.omega * (fin[q] - feq[q]);
                if has_force {
                    let e = [E[q][0] as f64, E[q][1] as f64, E[q][2] as f64];
                    let eu = e[0] * u[0] + e[1] * u[1] + e[2] * u[2];
                    let mut term = 0.0;
                    for a in 0..3 {
                        term += (3.0 * (e[a] - u[a]) + 9.0 * eu * e[a]) * fv[a];
                    }
                    v += src_coeff * W[q] * term;
                }
                out[q] = v;
            }
            if let Some(strength) = self.sponge {
                let s = strength[here];
                if s > 0.0 {
                    let mut target = [0.0; Q];
                    equilibrium(1.0, u, &mut target);
                    for q in 0..Q {
                        out[q] -= s * (out[q] - target[q]);
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn source(&self, p: [usize; 3], here: usize, q: usize) -> Src {
        let mut s = [p[0] as i64 - E[q][0] as i64, p[1] as i64 - E[q][1] as i64, p[2] as i64 - E[q][2] as i64];
        let mut qs = q;
        let bounce = |v: [f64; 3]| {
            let add = 6.0 * W[q] * (E[q][0] as f64 * v[0] + E[q][1] as f64 * v[1] + E[q][2] as f64 * v[2]);
            Src::Cell { idx: here, q: OPP[q], add }
        };
        for axis in [2usize, 1, 0] {
            let nk = self.n[axis] as i64;
            if s[axis] >= 0 && s[axis] < nk {
                continue;
            }
            let side = usize::from(s[axis] >= nk);
            match self.edges.0[axis][side] {
                Edge3::Periodic => s[axis] = s[axis].rem_euclid(nk),
                Edge3::Wall { velocity } => return bounce(velocity),
                Edge3::Inlet { velocity } => return Src::Value(self.ghost(here, q, None, Some(velocity))),
                Edge3::Pressure { density } => return Src::Value(self.ghost(here, q, Some(density), None)),
                Edge3::FreeSlip => {
                    s[axis] = p[axis] as i64;
                    qs = MIRROR[axis][qs];
                }
            }
        }
        let [nx, ny, _] = self.n;
        let src = ((s[2] as usize * ny) + s[1] as usize) * nx + s[0] as usize;
        if self.solid[src] {
            return bounce([0.0; 3]);
        }
        Src::Cell { idx: src, q: qs, add: 0.0 }
    }

    fn ghost(&self, edge: usize, q: usize, density: Option<f64>, velocity: Option<[f64; 3]>) -> f64 {
        let fe = &self.f[edge * Q..(edge + 1) * Q];
        let mut rho = 0.0;
        let mut m = [0.0; 3];
        for k in 0..Q {
            rho += fe[k];
            for a in 0..3 {
                m[a] += fe[k] * E[k][a] as f64;
            }
        }
        let u_edge = [m[0] / rho, m[1] / rho, m[2] / rho];
        let (mut fe_eq, mut fg_eq) = ([0.0; Q], [0.0; Q]);
        equilibrium(rho, u_edge, &mut fe_eq);
        equilibrium(density.unwrap_or(rho), velocity.unwrap_or(u_edge), &mut fg_eq);
        fg_eq[q] + (fe[q] - fe_eq[q])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_box_conserves_mass() {
        let wall = Edge3::Wall { velocity: [0.0; 3] };
        let mut lat = Lattice3::new([12, 10, 8], 0.6, Edges3([[wall; 2]; 3]));
        lat.set_solid(5, 5, 4, true);
        lat.set_force([1e-5, 2e-6, 0.0]);
        let before = lat.total_mass();
        lat.run(200);
        assert!((lat.total_mass() - before).abs() < 1e-9);
    }
}
