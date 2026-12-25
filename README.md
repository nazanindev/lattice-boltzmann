# lattice-boltzmann

Lattice Boltzmann fluid solvers in Rust: a 2D CPU solver with a wind tunnel
you can draw obstacles into, and a 3D solver on the GPU with a live
raymarched view of the vortices. Both are checked against exact solutions and
published results.

![hairpin vortices behind a sphere at Re 600, 3D GPU solver](docs/sphere-re600-3d.png)

## 3D, on the GPU

```
cargo run --release -p viewer3d
```

| input | does |
|---|---|
| drag / scroll | orbit / zoom |
| 1 2 3 4 | sphere, cube, ring, tilted plate |
| up / down | Reynolds number |
| [ / ] | steps per frame |
| v | view: vortex cores, wake, mid-plane slice |
| , / . | opacity |
| - / = | vortex threshold |
| space / r | pause, reset |

D3Q19 lattice, 288×96×96 cells (2.65 million), BGK with the same boundary set
as the 2D solver. The step runs as a WGSL compute shader through wgpu (Metal on
a Mac). Populations stay on the GPU; each frame a second compute pass turns
velocity into a 3D texture, and a fragment shader raymarches it. Vortex cores
are drawn with the Q-criterion (rotation minus strain), colored by which way
they spin about the flow axis. The blue and orange tubes in the picture are
counter-rotating pairs.

Measured on an M4 Max: about 2.5 billion cell updates per second on a
4.2-million-cell grid (`cargo run --release -p lbm-gpu --example bench`),
roughly 380 GB/s of population traffic. It drops toward 1.7 billion under
sustained load.

What made it fast:

- **Precision.** The GPU stores populations in f32 minus their rest weight (f - w), so the small velocity signal isn't lost against a number that's mostly 1/3 or 1/18.
- **Layout.** Structure-of-arrays (all of direction 0, then all of direction 1, ...) so neighboring threads read neighboring memory.
- **Unrolling.** The first kernel looped over a 19-element array, which the shader compiler spilled out of registers: 1.5 billion updates/s. Generating the kernel from Rust with every direction as its own scalar (`crates/lbm-gpu/src/kernel.rs`) took it to 2.5. An interior fast path and a precomputed solid-neighbor bitmask barely mattered.

![ring facing the flow, Re 600](docs/ring-re600-3d.png)

## 2D

```
cargo run --release -p viewer
```

![vortex street behind a cylinder at Re 150](docs/cylinder-re150.png)

| input | does |
|---|---|
| left drag / right drag | draw / erase obstacles |
| 1 2 3 4 | cylinder, flat plate, NACA 0012 airfoil, tandem cylinders |
| up / down | Reynolds number |
| [ / ] | steps per frame |
| v | cycle view: vorticity, speed, pressure |
| t | tracers on/off |
| c / r / space | clear obstacles, reset flow, pause |

The window title shows the Reynolds number, tau and throughput. If the flow goes
unstable (push Re high enough and it will), the viewer drops Re and restarts.

`viewer --snapshot <steps> <out.ppm> [preset] [v|s|p] [Re]` renders one frame
headless.

## The 2D method

D2Q9 lattice, BGK collision, Guo forcing. Each step is one fused pass per cell:
pull the incoming populations from the neighbors, compute density and velocity,
collide, write to the second buffer. Rows run in parallel with rayon. About 375
million cell updates per second on a 16-core laptop.

Boundaries:

- **Walls**: half-way bounce-back, optionally moving (that's how the cavity lid works).
- **Free-slip**: specular reflection, for wind-tunnel sides.
- **Inlet**: prescribed velocity on a ghost layer by non-equilibrium extrapolation (Guo, Zheng & Shi 2002).
- **Pressure outlet**: fixed density, same extrapolation.
- **Sponge**: an optional absorbing layer that relaxes density toward 1 while keeping the local velocity, so sound waves die out and vortices pass through.

`lbm::units::LatticeFlow` turns a Reynolds number, a resolution and a lattice
speed into tau, and back into physical spacing.

## Validation

`cargo test --release` runs these. `cargo test --release -- --ignored` adds the
slow ones.

### 3D

The 3D CPU solver (`lbm::Lattice3`, f64) is the reference; the GPU backend is
tested against it.

- **Shear-wave decay** in all six orientations: viscosity recovered to +0.21% at 32 cells per wavelength, identical in every orientation (the lattice is isotropic). On the GPU at 64 cells: +0.05%.
- **Plane Poiseuille**: second order, same numbers as 2D.
- **Square duct** against the Fourier-series solution (White, *Viscous Fluid Flow*): observed order 2.004 and 2.001.
- **GPU vs CPU** with every boundary type active at once (inlet, pressure outlet, free slip, moving wall, periodic, a sphere, the sponge, a body force): velocities agree to 1.4e-6 of the max speed after 200 steps, populations to 2e-8. That's single-precision roundoff, and it doesn't grow.

### 2D

**Poiseuille flow.** Body-force-driven channel flow against the analytic
parabola, at four resolutions with tau fixed:

| ny | relative L2 error | observed order |
|---:|---:|---:|
| 8 | 1.11e-2 | |
| 16 | 2.78e-3 | 2.000 |
| 32 | 6.95e-4 | 2.000 |
| 64 | 1.74e-4 | 2.000 |

**Lid-driven cavity** against Ghia, Ghia & Shin (1982), Table I, u along the
vertical centerline. Worst deviation over the 17 reference points:

| Re | grid | worst \|u - u_Ghia\| / U |
|---:|---:|---:|
| 100 | 128² | 0.0052 |
| 1000 | 256² (ignored by default) | 0.0055 |

Reference values were transcribed from
[this gist](https://gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219).

**Cylinder wake, Re 100.** Shedding frequency from the transverse velocity two
diameters behind the cylinder, against Williamson's laminar fit (St = 0.1643 at
Re 100). The test gets St = 0.1646 with D = 16; D = 20 gives 0.1663, so call
it within about 1%. Getting there took two fixes, both documented in
`crates/lbm/tests/cylinder.rs`:

- A zero-gradient outlet reflected pressure waves, and tall tunnels went haywire. The pressure outlet fixed that.
- With the inlet 5 D upstream, St came out 6% high. A uniform inlet that close blocks the flow from adjusting around the cylinder. At 15 D it converges.

![NACA 0012 at 12 degrees, Re 150](docs/airfoil-re150.png)

![mid-plane speed slice with vortex cores](docs/sphere-slice-3d.png)

## Layout

```
crates/lbm        CPU solvers (2D and 3D reference), validation tests, cylinder_probe example
crates/lbm-gpu    3D GPU solver, generated WGSL kernel, CPU agreement tests, bench example
crates/viewer     2D window (minifb)
crates/viewer3d   3D window (winit + wgpu): derive pass, raymarcher, --snapshot mode
```

## Not yet

- A collision operator that stays stable at high Re (TRT, MRT or regularized). BGK gives out at tau near 0.5.
- Curved-boundary interpolation instead of staircase bounce-back. The faint checkerboard at a sharp 2D leading edge, the faceted 3D sphere and the striped plate all come from this.
- Force on obstacles (drag and lift coefficients) by momentum exchange.
- A 3D validation case with an obstacle in it (sphere drag needs the force calculation above).
