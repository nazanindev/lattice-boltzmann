//! Converting a physical flow into lattice parameters.
//!
//! A flow is set by its Reynolds number Re = U L / nu. On the lattice we pick
//! how many cells span the characteristic length (`cells`) and how fast the
//! characteristic speed is in lattice units (`u_lattice`). Those two choices
//! fix the lattice viscosity, and the viscosity fixes the relaxation time tau.
//!
//! Two limits matter:
//! - `u_lattice` must stay well below the lattice speed of sound (0.577);
//!   the method is weakly compressible and the error grows with Mach^2.
//! - tau must stay above 0.5, and BGK becomes unstable as it approaches 0.5.
//!   High Reynolds numbers therefore need more cells, not just a faster flow.

use crate::d2q9::CS2;

#[derive(Clone, Copy, Debug)]
pub struct LatticeFlow {
    pub reynolds: f64,
    /// Cells across the characteristic length.
    pub cells: f64,
    /// Characteristic speed in lattice units.
    pub u_lattice: f64,
}

impl LatticeFlow {
    pub fn new(reynolds: f64, cells: f64, u_lattice: f64) -> Self {
        LatticeFlow { reynolds, cells, u_lattice }
    }

    /// Lattice kinematic viscosity.
    pub fn viscosity(&self) -> f64 {
        self.u_lattice * self.cells / self.reynolds
    }

    /// BGK relaxation time.
    pub fn tau(&self) -> f64 {
        self.viscosity() / CS2 + 0.5
    }

    /// Mach number of the characteristic speed.
    pub fn mach(&self) -> f64 {
        self.u_lattice / CS2.sqrt()
    }

    /// Steps per characteristic time L / U.
    pub fn steps_per_unit_time(&self) -> f64 {
        self.cells / self.u_lattice
    }

    /// Physical size of one cell and one step, given the physical length (m)
    /// and speed (m/s) the lattice stands in for.
    pub fn physical_spacing(&self, length: f64, speed: f64) -> (f64, f64) {
        let dx = length / self.cells;
        let dt = self.u_lattice * dx / speed;
        (dx, dt)
    }
}

/// Reynolds number of the current lattice state.
pub fn reynolds(u_lattice: f64, cells: f64, viscosity: f64) -> f64 {
    u_lattice * cells / viscosity
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let flow = LatticeFlow::new(100.0, 20.0, 0.05);
        assert!((flow.viscosity() - 0.01).abs() < 1e-15);
        assert!((flow.tau() - 0.53).abs() < 1e-12);
        assert!((reynolds(0.05, 20.0, flow.viscosity()) - 100.0).abs() < 1e-9);
    }

    #[test]
    fn physical_spacing_matches_reynolds() {
        // Water past a 1 cm cylinder at 1 cm/s: Re = 0.01 * 0.01 / 1e-6 = 100.
        let flow = LatticeFlow::new(100.0, 20.0, 0.05);
        let (dx, dt) = flow.physical_spacing(0.01, 0.01);
        let nu_phys = flow.viscosity() * dx * dx / dt;
        assert!((nu_phys - 1e-6).abs() < 1e-18);
    }
}
