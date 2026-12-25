//! Real-time wind tunnel on top of the `lbm` solver.
//!
//! Controls are listed in `HELP` and printed at startup.

use lbm::{Edge, Edges, Lattice, Sponge};
use minifb::{Key, KeyRepeat, MouseButton, MouseMode, Scale, Window, WindowOptions};
use std::time::Instant;

const NX: usize = 480;
const NY: usize = 180;
const PIXEL: usize = 3;
const W: usize = NX * PIXEL;
const H: usize = NY * PIXEL;

/// Inlet speed in lattice units (Mach 0.10).
const U_IN: f64 = 0.06;
/// Characteristic obstacle size in cells; Reynolds numbers are quoted against it.
const D: f64 = 24.0;
/// BGK goes unstable as tau approaches 0.5; refuse to go below this.
const TAU_MIN: f64 = 0.503;
const TRACERS: usize = 4000;

const HELP: &str = "\
lattice-boltzmann wind tunnel
  left drag     draw obstacle        right drag   erase
  1 2 3 4       cylinder / plate / airfoil / tandem cylinders
  up / down     Reynolds number      [ / ]        steps per frame
  v             cycle view (vorticity, speed, pressure)
  t             toggle tracers       c            clear obstacles
  space         pause                r            reset flow
  esc           quit";

#[derive(Clone, Copy, PartialEq)]
enum View {
    Vorticity,
    Speed,
    Pressure,
}

impl View {
    fn next(self) -> Self {
        match self {
            View::Vorticity => View::Speed,
            View::Speed => View::Pressure,
            View::Pressure => View::Vorticity,
        }
    }
    fn name(self) -> &'static str {
        match self {
            View::Vorticity => "vorticity",
            View::Speed => "speed",
            View::Pressure => "pressure",
        }
    }
}

fn edges() -> Edges {
    Edges {
        left: Edge::Inlet { velocity: [U_IN, 0.0] },
        right: Edge::Pressure { density: 1.0 },
        bottom: Edge::FreeSlip,
        top: Edge::FreeSlip,
    }
}

fn tau_for(re: f64) -> f64 {
    (3.0 * U_IN * D / re + 0.5).max(TAU_MIN)
}

fn re_for(tau: f64) -> f64 {
    3.0 * U_IN * D / (tau - 0.5)
}

/// Obstacle presets. Each fills `mask` (row-major, y up).
fn preset(n: u8, mask: &mut [bool]) {
    mask.fill(false);
    let cy = NY as f64 / 2.0;
    let disc = |cx: f64, cy: f64, r: f64, mask: &mut [bool]| {
        for y in 0..NY {
            for x in 0..NX {
                let (dx, dy) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
                if dx * dx + dy * dy <= r * r {
                    mask[y * NX + x] = true;
                }
            }
        }
    };
    match n {
        1 => disc(NX as f64 * 0.2, cy + 0.5, D / 2.0, mask),
        2 => {
            // Flat plate at 30 degrees.
            let (cx, a) = (NX as f64 * 0.22, 30f64.to_radians());
            for y in 0..NY {
                for x in 0..NX {
                    let (dx, dy) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
                    let along = dx * a.cos() - dy * a.sin();
                    let across = dx * a.sin() + dy * a.cos();
                    if along.abs() <= D * 0.75 && across.abs() <= 1.5 {
                        mask[y * NX + x] = true;
                    }
                }
            }
        }
        3 => {
            // NACA 0012, chord 4D, 12 degrees angle of attack.
            let (chord, a) = (4.0 * D, 12f64.to_radians());
            let (lx, ly) = (NX as f64 * 0.18, cy + chord * 0.1);
            for y in 0..NY {
                for x in 0..NX {
                    let (dx, dy) = (x as f64 + 0.5 - lx, y as f64 + 0.5 - ly);
                    // Rotate into the airfoil frame (nose up = positive angle of attack).
                    let xa = dx * a.cos() - dy * a.sin();
                    let ya = dx * a.sin() + dy * a.cos();
                    let t = xa / chord;
                    if (0.0..=1.0).contains(&t) {
                        let half = 5.0 * 0.12 * chord
                            * (0.2969 * t.sqrt() - 0.1260 * t - 0.3516 * t * t + 0.2843 * t.powi(3) - 0.1015 * t.powi(4));
                        if ya.abs() <= half {
                            mask[y * NX + x] = true;
                        }
                    }
                }
            }
        }
        4 => {
            disc(NX as f64 * 0.15, cy + 0.5, D / 2.0, mask);
            disc(NX as f64 * 0.15 + 3.0 * D, cy + 0.5, D / 2.0, mask);
        }
        _ => {}
    }
}

struct Sim {
    lat: Lattice,
    re: f64,
    obstacle: Vec<bool>,
}

impl Sim {
    fn new(re: f64, preset_n: u8) -> Self {
        let mut obstacle = vec![false; NX * NY];
        preset(preset_n, &mut obstacle);
        let mut sim = Sim { lat: Lattice::new(NX, NY, tau_for(re), edges()), re, obstacle };
        sim.reset_flow();
        sim
    }

    /// Restart the flow from uniform inflow, keeping the obstacles.
    fn reset_flow(&mut self) {
        self.lat = Lattice::new(NX, NY, tau_for(self.re), edges());
        for y in 0..NY {
            for x in 0..NX {
                if self.obstacle[y * NX + x] {
                    self.lat.set_solid(x, y, true);
                }
            }
        }
        self.lat.fill_equilibrium(1.0, [U_IN, 0.0]);
        // Absorb pressure waves at both ends so they don't ring around the tunnel.
        self.lat.set_sponge(Some(Sponge::left_right(NX, NY, 30, 0.1, 1.0, None)));
        // Nudge the symmetry just behind the obstacle so shedding starts promptly.
        let mut feq = [0.0; 9];
        lbm::d2q9::equilibrium(1.0, [U_IN, 0.3 * U_IN], &mut feq);
        let obstacle = &self.obstacle;
        let x_back = (0..NX).rev().find(|&x| (0..NY).any(|y| obstacle[y * NX + x])).unwrap_or(NX / 4);
        self.lat.set_populations_in(|x, y| (x > x_back && x < x_back + 15 && y > NY / 2 && y < NY / 2 + 8).then_some(feq));
    }

    fn set_re(&mut self, re: f64) {
        let tau = tau_for(re);
        self.re = re_for(tau);
        self.lat.set_tau(tau);
    }

    fn paint(&mut self, cx: usize, cy: usize, radius: i64, solid: bool) {
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy > radius * radius {
                    continue;
                }
                let (x, y) = (cx as i64 + dx, cy as i64 + dy);
                // Keep the inlet and outlet columns fluid.
                if x < 2 || y < 0 || x >= NX as i64 - 2 || y >= NY as i64 {
                    continue;
                }
                let (x, y) = (x as usize, y as usize);
                self.obstacle[y * NX + x] = solid;
                self.lat.set_solid(x, y, solid);
            }
        }
    }

    fn blew_up(&self) -> bool {
        let rho = self.lat.density();
        rho.iter().step_by(97).any(|r| !r.is_finite() || *r < 0.3 || *r > 3.0)
    }
}

/// Smooth colormap by linear interpolation between control points.
fn ramp(stops: &[(f64, [f64; 3])], t: f64) -> u32 {
    let t = t.clamp(0.0, 1.0);
    let k = stops.windows(2).position(|w| t <= w[1].0).unwrap_or(stops.len() - 2);
    let ((t0, c0), (t1, c1)) = (stops[k], stops[k + 1]);
    let s = if t1 > t0 { (t - t0) / (t1 - t0) } else { 0.0 };
    let c = |i: usize| ((c0[i] + (c1[i] - c0[i]) * s) * 255.0) as u32;
    (c(0) << 16) | (c(1) << 8) | c(2)
}

/// Diverging: cold blue through near-black to warm orange.
const DIVERGING: [(f64, [f64; 3]); 5] = [
    (0.0, [0.55, 0.85, 1.0]),
    (0.25, [0.10, 0.40, 0.85]),
    (0.5, [0.04, 0.05, 0.08]),
    (0.75, [0.90, 0.35, 0.08]),
    (1.0, [1.0, 0.88, 0.55]),
];

/// Sequential, dark to bright (magma-like).
const SEQUENTIAL: [(f64, [f64; 3]); 5] = [
    (0.0, [0.02, 0.02, 0.06]),
    (0.3, [0.32, 0.07, 0.43]),
    (0.6, [0.80, 0.23, 0.36]),
    (0.85, [0.99, 0.60, 0.30]),
    (1.0, [0.99, 0.95, 0.75]),
];

const SOLID: u32 = 0xC8C8CE;

struct Tracers {
    pos: Vec<[f64; 2]>,
    seed: u64,
}

impl Tracers {
    fn new() -> Self {
        let mut t = Tracers { pos: Vec::with_capacity(TRACERS), seed: 0x9E3779B97F4A7C15 };
        for _ in 0..TRACERS {
            let p = [t.rand() * NX as f64, t.rand() * NY as f64];
            t.pos.push(p);
        }
        t
    }

    fn rand(&mut self) -> f64 {
        // xorshift64*
        self.seed ^= self.seed >> 12;
        self.seed ^= self.seed << 25;
        self.seed ^= self.seed >> 27;
        (self.seed.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Move every tracer `steps` time steps through the current velocity field.
    fn advect(&mut self, lat: &Lattice, steps: usize) {
        let (ux, uy, solid) = (lat.velocity_x(), lat.velocity_y(), lat.solids());
        let sample = |f: &[f64], x: f64, y: f64| -> f64 {
            let (x, y) = ((x - 0.5).clamp(0.0, NX as f64 - 1.001), (y - 0.5).clamp(0.0, NY as f64 - 1.001));
            let (i, j) = (x as usize, y as usize);
            let (fx, fy) = (x - i as f64, y - j as f64);
            let at = |i: usize, j: usize| f[j * NX + i];
            (1.0 - fy) * ((1.0 - fx) * at(i, j) + fx * at(i + 1, j)) + fy * ((1.0 - fx) * at(i, j + 1) + fx * at(i + 1, j + 1))
        };
        let sub = 4;
        let dt = steps as f64 / sub as f64;
        for k in 0..self.pos.len() {
            let [mut x, mut y] = self.pos[k];
            for _ in 0..sub {
                x += sample(ux, x, y) * dt;
                y += sample(uy, x, y) * dt;
            }
            let (ci, cj) = (x as i64, y as i64);
            let gone = ci < 0 || cj < 0 || ci >= NX as i64 || cj >= NY as i64 || solid[cj as usize * NX + ci as usize];
            if gone {
                x = self.rand() * 2.0;
                y = self.rand() * NY as f64;
            }
            self.pos[k] = [x, y];
        }
    }

    fn draw(&self, buf: &mut [u32]) {
        for &[x, y] in &self.pos {
            let px = (x * PIXEL as f64) as usize;
            let py = H - 1 - ((y * PIXEL as f64) as usize).min(H - 1);
            if px + 1 >= W || py + 1 >= H {
                continue;
            }
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let p = &mut buf[(py + dy) * W + px + dx];
                // Blend 60% toward white.
                let c = *p;
                let mix = |s: u32| ((s & 0xFF) * 2 / 5 + 153) & 0xFF;
                *p = (mix(c >> 16) << 16) | (mix(c >> 8) << 8) | mix(c);
            }
        }
    }
}

fn render(sim: &Sim, view: View, field: &mut Vec<f64>, colors: &mut [u32], scale: &mut f64) {
    let lat = &sim.lat;
    let solid = lat.solids();
    match view {
        View::Vorticity => lat.vorticity(field),
        View::Speed => {
            field.clear();
            field.extend(lat.velocity_x().iter().zip(lat.velocity_y()).map(|(u, v)| (u * u + v * v).sqrt()));
        }
        View::Pressure => {
            // p - p0 = c_s^2 (rho - 1)
            field.clear();
            field.extend(lat.density().iter().map(|r| (r - 1.0) / 3.0));
        }
    }

    // Auto-scale on a smoothed robust magnitude so the picture doesn't flicker.
    let fluid: Vec<f64> = field.iter().zip(solid).filter(|(_, s)| !**s).map(|(v, _)| v.abs()).collect();
    let mean_abs = fluid.iter().sum::<f64>() / fluid.len().max(1) as f64;
    let target = match view {
        View::Vorticity => 6.0 * mean_abs,
        View::Speed => 1.8 * U_IN,
        View::Pressure => 5.0 * mean_abs,
    }
    .max(1e-9);
    *scale = if *scale == 0.0 { target } else { 0.95 * *scale + 0.05 * target };

    for i in 0..NX * NY {
        colors[i] = if solid[i] {
            SOLID
        } else {
            match view {
                View::Vorticity | View::Pressure => ramp(&DIVERGING, 0.5 + 0.5 * (field[i] / *scale).tanh()),
                View::Speed => ramp(&SEQUENTIAL, field[i] / *scale),
            }
        };
    }
}

fn blit(colors: &[u32], buf: &mut [u32]) {
    for y in 0..NY {
        let row = &colors[y * NX..(y + 1) * NX];
        for py in 0..PIXEL {
            let out_row = (H - 1 - (y * PIXEL + py)) * W;
            for (x, &c) in row.iter().enumerate() {
                let o = out_row + x * PIXEL;
                buf[o..o + PIXEL].fill(c);
            }
        }
    }
}

/// Headless: run `steps`, render one frame with tracers, write a binary PPM.
/// `viewer --snapshot <steps> <out.ppm> [preset 1-4] [view v|s|p] [Re]`
fn snapshot(args: &[String]) {
    let steps: usize = args[0].parse().expect("steps");
    let out = &args[1];
    let preset_n: u8 = args.get(2).map_or(1, |s| s.parse().expect("preset"));
    let view = match args.get(3).map(String::as_str) {
        Some("s") => View::Speed,
        Some("p") => View::Pressure,
        _ => View::Vorticity,
    };
    let re: f64 = args.get(4).map_or(150.0, |s| s.parse().expect("Re"));
    let mut sim = Sim::new(re, preset_n);
    let mut tracers = Tracers::new();
    let chunk = 24;
    for _ in 0..steps / chunk {
        sim.lat.run(chunk);
        tracers.advect(&sim.lat, chunk);
    }
    assert!(!sim.blew_up(), "simulation went unstable");
    let (mut field, mut colors, mut buf, mut scale) = (Vec::new(), vec![0u32; NX * NY], vec![0u32; W * H], 0.0);
    render(&sim, view, &mut field, &mut colors, &mut scale);
    blit(&colors, &mut buf);
    tracers.draw(&mut buf);
    let mut bytes = format!("P6\n{W} {H}\n255\n").into_bytes();
    for c in buf {
        bytes.extend([(c >> 16) as u8, (c >> 8) as u8, c as u8]);
    }
    std::fs::write(out, bytes).expect("write snapshot");
    println!("wrote {out}: preset {preset_n}, {}, Re {:.0}, {} steps", view.name(), sim.re, sim.lat.steps());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--snapshot") {
        snapshot(&args[1..]);
        return;
    }
    println!("{HELP}");
    let mut window = Window::new(
        "lattice-boltzmann",
        W,
        H,
        WindowOptions { scale: Scale::X1, ..WindowOptions::default() },
    )
    .expect("could not open a window");
    window.set_target_fps(60);

    let mut current_preset = 1u8;
    let mut sim = Sim::new(150.0, current_preset);
    let mut view = View::Vorticity;
    let mut steps_per_frame = 24usize;
    let mut paused = false;
    let mut show_tracers = true;
    let mut tracers = Tracers::new();
    let mut note: Option<(String, Instant)> = None;

    let mut field = Vec::new();
    let mut colors = vec![0u32; NX * NY];
    let mut buf = vec![0u32; W * H];
    let mut scale = 0.0;
    let (mut perf_cells, mut perf_t) = (0u64, Instant::now());
    let mut last_title = Instant::now();

    while window.is_open() && !window.is_key_down(Key::Escape) {
        for key in window.get_keys_pressed(KeyRepeat::Yes) {
            match key {
                Key::Up => sim.set_re(sim.re * 1.1),
                Key::Down => sim.set_re(sim.re / 1.1),
                Key::LeftBracket => steps_per_frame = (steps_per_frame * 4 / 5).max(1),
                Key::RightBracket => steps_per_frame = (steps_per_frame * 5 / 4 + 1).min(400),
                Key::V => {
                    view = view.next();
                    scale = 0.0;
                }
                Key::T => show_tracers = !show_tracers,
                Key::Space => paused = !paused,
                Key::R => sim.reset_flow(),
                Key::C => {
                    sim.obstacle.fill(false);
                    sim.lat.clear_solids();
                }
                Key::Key1 | Key::Key2 | Key::Key3 | Key::Key4 => {
                    current_preset = match key {
                        Key::Key1 => 1,
                        Key::Key2 => 2,
                        Key::Key3 => 3,
                        _ => 4,
                    };
                    preset(current_preset, &mut sim.obstacle);
                    sim.reset_flow();
                    tracers = Tracers::new();
                }
                _ => {}
            }
        }

        if let Some((mx, my)) = window.get_mouse_pos(MouseMode::Discard) {
            let (x, y) = ((mx as usize) / PIXEL, NY.saturating_sub(1 + my as usize / PIXEL));
            if window.get_mouse_down(MouseButton::Left) {
                sim.paint(x, y, 3, true);
            } else if window.get_mouse_down(MouseButton::Right) {
                sim.paint(x, y, 5, false);
            }
        }

        if !paused {
            sim.lat.run(steps_per_frame);
            perf_cells += (steps_per_frame * NX * NY) as u64;
            if sim.blew_up() {
                // Back off and restart rather than drawing NaNs.
                sim.set_re(sim.re * 0.7);
                sim.reset_flow();
                note = Some((format!("went unstable, dropped Re to {:.0}", sim.re), Instant::now()));
            }
            if show_tracers {
                tracers.advect(&sim.lat, steps_per_frame);
            }
        }

        render(&sim, view, &mut field, &mut colors, &mut scale);
        blit(&colors, &mut buf);
        if show_tracers {
            tracers.draw(&mut buf);
        }

        if last_title.elapsed().as_secs_f64() > 0.5 {
            let secs = perf_t.elapsed().as_secs_f64();
            let mlups = perf_cells as f64 / secs / 1e6;
            perf_cells = 0;
            perf_t = Instant::now();
            last_title = Instant::now();
            let mut title = format!(
                "lattice-boltzmann  |  {}  |  Re {:.0}  tau {:.4}  |  {} steps/frame  {:.0} MLUPS  |  t = {}{}",
                view.name(),
                sim.re,
                sim.lat.tau(),
                steps_per_frame,
                mlups,
                sim.lat.steps(),
                if paused { "  |  paused" } else { "" }
            );
            if let Some((msg, at)) = &note {
                if at.elapsed().as_secs() < 4 {
                    title.push_str(&format!("  |  {msg}"));
                } else {
                    note = None;
                }
            }
            window.set_title(&title);
        }
        window.update_with_buffer(&buf, W, H).expect("window update failed");
    }
}
