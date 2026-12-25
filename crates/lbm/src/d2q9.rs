//! The D2Q9 velocity set: nine discrete velocities per cell on a square lattice.
//!
//! Index layout:
//!
//! ```text
//!   6   2   5
//!     \ | /
//!   3 - 0 - 1
//!     / | \
//!   7   4   8
//! ```

pub const Q: usize = 9;

/// Lattice velocities e_q.
pub const E: [[i32; 2]; Q] = [
    [0, 0],
    [1, 0],
    [0, 1],
    [-1, 0],
    [0, -1],
    [1, 1],
    [-1, 1],
    [-1, -1],
    [1, -1],
];

/// Quadrature weights w_q.
pub const W: [f64; Q] = [
    4.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

/// Index of the opposite direction, used for bounce-back.
pub const OPP: [usize; Q] = [0, 3, 4, 1, 2, 7, 8, 5, 6];

/// Direction with the y component flipped (specular reflection off a horizontal wall).
pub const MIRROR_Y: [usize; Q] = [0, 1, 4, 3, 2, 8, 7, 6, 5];

/// Direction with the x component flipped (specular reflection off a vertical wall).
pub const MIRROR_X: [usize; Q] = [0, 3, 2, 1, 4, 6, 5, 8, 7];

/// Lattice speed of sound squared, c_s^2 = 1/3 in lattice units.
pub const CS2: f64 = 1.0 / 3.0;

/// Second-order equilibrium distribution.
#[inline(always)]
pub fn equilibrium(rho: f64, u: [f64; 2], out: &mut [f64; Q]) {
    let usq = 1.5 * (u[0] * u[0] + u[1] * u[1]);
    for q in 0..Q {
        let eu = 3.0 * (E[q][0] as f64 * u[0] + E[q][1] as f64 * u[1]);
        out[q] = W[q] * rho * (1.0 + eu + 0.5 * eu * eu - usq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_sum_to_one() {
        assert!((W.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    }

    #[test]
    fn tables_are_consistent() {
        for q in 0..Q {
            let o = OPP[q];
            assert_eq!(E[o], [-E[q][0], -E[q][1]]);
            assert_eq!(E[MIRROR_Y[q]], [E[q][0], -E[q][1]]);
            assert_eq!(E[MIRROR_X[q]], [-E[q][0], E[q][1]]);
        }
    }

    #[test]
    fn equilibrium_reproduces_moments() {
        let (rho, u) = (1.07, [0.04, -0.03]);
        let mut f = [0.0; Q];
        equilibrium(rho, u, &mut f);
        let m0: f64 = f.iter().sum();
        let mx: f64 = (0..Q).map(|q| f[q] * E[q][0] as f64).sum();
        let my: f64 = (0..Q).map(|q| f[q] * E[q][1] as f64).sum();
        assert!((m0 - rho).abs() < 1e-14);
        assert!((mx - rho * u[0]).abs() < 1e-14);
        assert!((my - rho * u[1]).abs() < 1e-14);
    }
}
