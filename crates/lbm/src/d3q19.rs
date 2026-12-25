//! The D3Q19 velocity set: rest, 6 face neighbors, 12 edge neighbors.
//!
//! Directions are ordered so each one is followed by its opposite
//! (1 and 2, 3 and 4, ...), which keeps the bounce-back table trivial and is
//! shared with the GPU kernel.

pub const Q: usize = 19;

pub const E: [[i32; 3]; Q] = [
    [0, 0, 0],
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
    [1, 1, 0],
    [-1, -1, 0],
    [1, -1, 0],
    [-1, 1, 0],
    [1, 0, 1],
    [-1, 0, -1],
    [1, 0, -1],
    [-1, 0, 1],
    [0, 1, 1],
    [0, -1, -1],
    [0, 1, -1],
    [0, -1, 1],
];

const W0: f64 = 1.0 / 3.0;
const W1: f64 = 1.0 / 18.0;
const W2: f64 = 1.0 / 36.0;

pub const W: [f64; Q] = [W0, W1, W1, W1, W1, W1, W1, W2, W2, W2, W2, W2, W2, W2, W2, W2, W2, W2, W2];

pub const OPP: [usize; Q] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17];

/// Index of the direction with component `axis` flipped (specular reflection).
pub const fn mirror(q: usize, axis: usize) -> usize {
    let mut target = E[q];
    target[axis] = -target[axis];
    let mut k = 0;
    while k < Q {
        if E[k][0] == target[0] && E[k][1] == target[1] && E[k][2] == target[2] {
            return k;
        }
        k += 1;
    }
    panic!("velocity set is not closed under reflection");
}

pub const MIRROR: [[usize; Q]; 3] = {
    let mut m = [[0; Q]; 3];
    let mut axis = 0;
    while axis < 3 {
        let mut q = 0;
        while q < Q {
            m[axis][q] = mirror(q, axis);
            q += 1;
        }
        axis += 1;
    }
    m
};

#[inline(always)]
pub fn equilibrium(rho: f64, u: [f64; 3], out: &mut [f64; Q]) {
    let usq = 1.5 * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    for q in 0..Q {
        let eu = 3.0 * (E[q][0] as f64 * u[0] + E[q][1] as f64 * u[1] + E[q][2] as f64 * u[2]);
        out[q] = W[q] * rho * (1.0 + eu + 0.5 * eu * eu - usq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_and_tables() {
        assert!((W.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        for q in 0..Q {
            let o = OPP[q];
            assert_eq!(E[o], [-E[q][0], -E[q][1], -E[q][2]]);
            for axis in 0..3 {
                let m = MIRROR[axis][q];
                for a in 0..3 {
                    let expect = if a == axis { -E[q][a] } else { E[q][a] };
                    assert_eq!(E[m][a], expect);
                }
            }
        }
    }

    #[test]
    fn isotropy_moments() {
        // Second moment sum w e_a e_b = c_s^2 delta_ab, fourth moment isotropic.
        for a in 0..3 {
            for b in 0..3 {
                let m: f64 = (0..Q).map(|q| W[q] * (E[q][a] * E[q][b]) as f64).sum();
                let expect = if a == b { 1.0 / 3.0 } else { 0.0 };
                assert!((m - expect).abs() < 1e-15);
            }
        }
        let m4xxyy: f64 = (0..Q).map(|q| W[q] * (E[q][0] * E[q][0] * E[q][1] * E[q][1]) as f64).sum();
        let m4xxxx: f64 = (0..Q).map(|q| W[q] * (E[q][0].pow(4)) as f64).sum();
        assert!((m4xxyy - 1.0 / 9.0).abs() < 1e-15);
        assert!((m4xxxx - 3.0 / 9.0).abs() < 1e-15);
    }

    #[test]
    fn equilibrium_moments() {
        let (rho, u) = (0.97, [0.03, -0.02, 0.05]);
        let mut f = [0.0; Q];
        equilibrium(rho, u, &mut f);
        let m0: f64 = f.iter().sum();
        assert!((m0 - rho).abs() < 1e-14);
        for a in 0..3 {
            let m: f64 = (0..Q).map(|q| f[q] * E[q][a] as f64).sum();
            assert!((m - rho * u[a]).abs() < 1e-14);
        }
    }
}
