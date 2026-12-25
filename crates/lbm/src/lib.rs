//! A 2D lattice Boltzmann fluid solver (D2Q9, BGK collisions).
//!
//! The solver works in lattice units: one cell is length 1, one step is time 1,
//! and the speed of sound is 1/sqrt(3). [`units`] converts between those and a
//! physical problem described by a length, a speed and a Reynolds number.

pub mod d2q9;
pub mod d3q19;
pub mod lattice;
pub mod lattice3d;
pub mod units;

pub use lattice::{Edge, Edges, Lattice, Sponge};
pub use lattice3d::{Edge3, Edges3, Lattice3};
