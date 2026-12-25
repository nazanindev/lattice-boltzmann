//! Real-time 3D wind tunnel: the GPU solver plus a raymarched volume view.
//!
//! Everything stays on the GPU. Each frame: N solver steps, one pass that
//! turns velocity into a vorticity/speed/solid 3D texture, one full-screen
//! raymarch.

use glam::{Mat4, Vec3};
use lbm::{Edge3, Edges3};
use lbm_gpu::{Gpu, GpuLattice};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

const DIMS: [usize; 3] = [288, 96, 96];
const U_IN: f64 = 0.06;
/// Obstacle size in cells; Reynolds numbers are quoted against it.
const D: f64 = 24.0;
const TAU_MIN: f64 = 0.503;

const HELP: &str = "\
lattice-boltzmann 3D wind tunnel (GPU)
  drag          orbit             scroll        zoom
  1 2 3 4       sphere / cube / ring / tilted plate
  up / down     Reynolds number   [ / ]         steps per frame
  v             view: vorticity, wake, slice
  , / .         opacity           - / =         vorticity threshold
  space         pause             r             reset flow
  esc           quit";

fn tau_for(re: f64) -> f64 {
    (3.0 * U_IN * D / re + 0.5).max(TAU_MIN)
}
fn re_for(tau: f64) -> f64 {
    3.0 * U_IN * D / (tau - 0.5)
}

fn edges() -> Edges3 {
    Edges3([
        [Edge3::Inlet { velocity: [U_IN, 0.0, 0.0] }, Edge3::Pressure { density: 1.0 }],
        [Edge3::FreeSlip; 2],
        [Edge3::FreeSlip; 2],
    ])
}

/// Solid mask for a preset; flow is +x, y is up.
fn preset_mask(preset: u8) -> Vec<bool> {
    let [nx, ny, nz] = DIMS;
    let mut m = vec![false; nx * ny * nz];
    let c = Vec3::new(nx as f32 * 0.22, ny as f32 * 0.5 + 0.3, nz as f32 * 0.5 - 0.2);
    let r = D as f32 / 2.0;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let p = Vec3::new(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5) - c;
                let inside = match preset {
                    1 => p.length() <= r,
                    2 => p.abs().max_element() <= r * 0.85,
                    3 => {
                        // Ring facing the flow: axis along x.
                        let radial = (p.y * p.y + p.z * p.z).sqrt();
                        let q = Vec3::new(p.x, radial - r * 1.2, 0.0);
                        q.length() <= r * 0.35
                    }
                    4 => {
                        // Square plate pitched 30 degrees nose-up about z.
                        let a = 30f32.to_radians();
                        let along = p.x * a.cos() + p.y * a.sin();
                        let across = -p.x * a.sin() + p.y * a.cos();
                        along.abs() <= r * 1.5 && across.abs() <= 1.6 && p.z.abs() <= r * 1.5
                    }
                    _ => false,
                };
                m[(z * ny + y) * nx + x] = inside;
            }
        }
    }
    m
}

fn sponge() -> Vec<f32> {
    let [nx, ny, nz] = DIMS;
    let width = 24usize;
    let mut s = vec![0f32; nx * ny * nz];
    for (i, v) in s.iter_mut().enumerate() {
        let x = i % nx;
        let depth = width.saturating_sub(x.min(nx - 1 - x)) as f32 / width as f32;
        *v = 0.1 * depth * depth;
    }
    s
}

struct Sim {
    lat: GpuLattice,
    preset: u8,
    re: f64,
}

impl Sim {
    fn new(gpu: &Gpu, preset: u8, re: f64) -> Sim {
        let tau = tau_for(re);
        let solid = preset_mask(preset);
        let sponge = sponge();
        let [nx, ny, nz] = DIMS;
        // Find the back of the obstacle and kick the flow there to break symmetry.
        let x_back = (0..nx).rev().find(|&x| (0..ny * nz).any(|yz| solid[yz * nx + x])).unwrap_or(nx / 4);
        let kick = [U_IN, 0.15 * U_IN, 0.1 * U_IN];
        let lat = GpuLattice::new(gpu, DIMS, tau, edges(), &solid, Some(&sponge), |x, y, z| {
            let behind = x > x_back && x < x_back + 20 && y > ny / 2 && y < ny / 2 + 10 && z > nz / 2;
            (1.0, if behind { kick } else { [U_IN, 0.0, 0.0] })
        });
        Sim { lat, preset, re: re_for(tau) }
    }

    fn set_re(&mut self, re: f64) {
        let tau = tau_for(re);
        self.re = re_for(tau);
        self.lat.set_tau(tau);
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewUniform {
    inv_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    dims: [f32; 4],
    tune: [f32; 4],
}

struct Camera {
    yaw: f32,
    pitch: f32,
    distance: f32,
}

impl Camera {
    fn eye_and_matrix(&self, aspect: f32) -> (Vec3, Mat4) {
        let target = Vec3::new(DIMS[0] as f32 * 0.5, DIMS[1] as f32 * 0.5, DIMS[2] as f32 * 0.5);
        let dir = Vec3::new(self.pitch.cos() * self.yaw.cos(), self.pitch.sin(), self.pitch.cos() * self.yaw.sin());
        let eye = target + dir * self.distance;
        let view = Mat4::look_at_rh(eye, target, Vec3::Y);
        let proj = Mat4::perspective_rh(38f32.to_radians(), aspect, 1.0, 5000.0);
        (eye, proj * view)
    }
}

struct Visual {
    mode: u32,
    opacity: f32,
    w_scale: f32,
}

/// Pipelines and resources that turn the solver state into a picture.
struct Renderer {
    derive: wgpu::ComputePipeline,
    derive_bind: wgpu::BindGroup,
    render: wgpu::RenderPipeline,
    render_bind: wgpu::BindGroup,
    view_buf: wgpu::Buffer,
}

impl Renderer {
    fn new(gpu: &Gpu, lat: &GpuLattice, format: wgpu::TextureFormat) -> Renderer {
        let device = &gpu.device;
        use wgpu::util::DeviceExt;
        let [nx, ny, nz] = DIMS;
        let volume = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("volume"),
            size: wgpu::Extent3d { width: nx as u32, height: ny as u32, depth_or_array_layers: nz as u32 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let volume_view = volume.create_view(&Default::default());
        let dims_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dims"),
            contents: bytemuck::cast_slice(&[
                nx as u32,
                ny as u32,
                nz as u32,
                0,
                // Q is stored in units of (U/D)^2.
                (((D / U_IN) * (D / U_IN)) as f32).to_bits(),
                0,
                0,
                0,
            ]),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let derive_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("derive.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("derive.wgsl").into()),
        });
        let derive = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("derive"),
            layout: None,
            module: &derive_mod,
            entry_point: Some("derive"),
            compilation_options: Default::default(),
            cache: None,
        });
        let derive_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("derive"),
            layout: &derive.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lat.fields_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: lat.flags_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&volume_view) },
            ],
        });

        let view_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view"),
            size: std::mem::size_of::<ViewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let render_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("render.wgsl").into()),
        });
        let render = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raymarch"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &render_mod,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_mod,
                entry_point: Some("fs"),
                targets: &[Some(format.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let render_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raymarch"),
            layout: &render.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: view_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&volume_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        Renderer { derive, derive_bind, render, render_bind, view_buf }
    }

    /// Record the derive pass and the raymarch into `encoder`, drawing to `target`.
    fn encode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        size: (u32, u32),
        camera: &Camera,
        visual: &Visual,
    ) {
        let (eye, vp) = camera.eye_and_matrix(size.0 as f32 / size.1 as f32);
        let uniform = ViewUniform {
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            cam_pos: [eye.x, eye.y, eye.z, 1.0],
            dims: [DIMS[0] as f32, DIMS[1] as f32, DIMS[2] as f32, visual.mode as f32],
            tune: [visual.w_scale, visual.opacity, U_IN as f32, 0.6],
        };
        gpu.queue.write_buffer(&self.view_buf, 0, bytemuck::bytes_of(&uniform));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("derive"), timestamp_writes: None });
            pass.set_pipeline(&self.derive);
            pass.set_bind_group(0, &self.derive_bind, &[]);
            pass.dispatch_workgroups((DIMS[0] as u32).div_ceil(8), (DIMS[1] as u32).div_ceil(8), (DIMS[2] as u32).div_ceil(4));
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raymarch"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.render);
        pass.set_bind_group(0, &self.render_bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Sample a few cells' density to catch a blow-up before it paints NaNs.
fn blew_up(gpu: &Gpu, lat: &GpuLattice) -> bool {
    let samples = 64u64;
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe"),
        size: samples * 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    let cells = lat.cells() as u64;
    for k in 0..samples {
        let cell = (k * 2654435761) % cells;
        enc.copy_buffer_to_buffer(lat.fields_buffer(), cell * 16, &staging, k * 16, 16);
    }
    gpu.queue.submit([enc.finish()]);
    staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    lat.wait();
    let bad = {
        let data = staging.slice(..).get_mapped_range();
        let v: &[f32] = bytemuck::cast_slice(&data);
        v.chunks(4).any(|c| !c[0].is_finite() || c[0] < 0.3 || c[0] > 3.0)
    };
    staging.unmap();
    bad
}

struct State {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Gpu,
    sim: Sim,
    renderer: Renderer,
    camera: Camera,
    visual: Visual,
    steps_per_frame: usize,
    paused: bool,
    dragging: bool,
    last_cursor: Option<PhysicalPosition<f64>>,
    frame: u64,
    perf: (u64, Instant, u32),
    title_at: Instant,
    note: Option<(String, Instant)>,
}

impl State {
    fn new(window: Arc<Window>) -> State {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let surface = instance.create_surface(window.clone()).expect("surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("no GPU adapter");
        let gpu = Gpu::from_adapter(&adapter);
        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats.iter().copied().find(|f| !f.is_srgb()).unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&gpu.device, &config);
        let sim = Sim::new(&gpu, 1, 600.0);
        let renderer = Renderer::new(&gpu, &sim.lat, format);
        println!("{HELP}\nGPU: {}  |  {}x{}x{} cells", gpu.adapter_name, DIMS[0], DIMS[1], DIMS[2]);
        State {
            window,
            surface,
            config,
            gpu,
            sim,
            renderer,
            camera: Camera { yaw: 2.1, pitch: 0.38, distance: 400.0 },
            visual: Visual { mode: 0, opacity: 0.7, w_scale: 0.3 },
            steps_per_frame: 16,
            paused: false,
            dragging: false,
            last_cursor: None,
            frame: 0,
            perf: (0, Instant::now(), 0),
            title_at: Instant::now(),
            note: None,
        }
    }

    fn load_preset(&mut self, preset: u8) {
        self.sim = Sim::new(&self.gpu, preset, self.sim.re);
        self.renderer = Renderer::new(&self.gpu, &self.sim.lat, self.config.format);
    }

    fn key(&mut self, code: KeyCode) {
        match code {
            KeyCode::ArrowUp => self.sim.set_re(self.sim.re * 1.1),
            KeyCode::ArrowDown => self.sim.set_re(self.sim.re / 1.1),
            KeyCode::BracketLeft => self.steps_per_frame = (self.steps_per_frame * 4 / 5).max(1),
            KeyCode::BracketRight => self.steps_per_frame = (self.steps_per_frame * 5 / 4 + 1).min(200),
            KeyCode::KeyV => self.visual.mode = (self.visual.mode + 1) % 3,
            KeyCode::Comma => self.visual.opacity = (self.visual.opacity / 1.25).max(0.02),
            KeyCode::Period => self.visual.opacity = (self.visual.opacity * 1.25).min(4.0),
            KeyCode::Minus => self.visual.w_scale /= 1.25,
            KeyCode::Equal => self.visual.w_scale *= 1.25,
            KeyCode::Space => self.paused = !self.paused,
            KeyCode::KeyR => self.load_preset(self.sim.preset),
            KeyCode::Digit1 => self.load_preset(1),
            KeyCode::Digit2 => self.load_preset(2),
            KeyCode::Digit3 => self.load_preset(3),
            KeyCode::Digit4 => self.load_preset(4),
            _ => {}
        }
    }

    fn redraw(&mut self) {
        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(_) => {
                self.surface.configure(&self.gpu.device, &self.config);
                return;
            }
        };
        let target = frame.texture.create_view(&Default::default());
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        if !self.paused {
            self.sim.lat.encode_steps(&mut enc, self.steps_per_frame);
            self.perf.0 += (self.steps_per_frame * self.sim.lat.cells()) as u64;
        }
        self.renderer.encode(&self.gpu, &mut enc, &target, (self.config.width, self.config.height), &self.camera, &self.visual);
        self.gpu.queue.submit([enc.finish()]);
        frame.present();
        self.frame += 1;
        self.perf.2 += 1;

        if !self.paused && self.frame % 120 == 0 && blew_up(&self.gpu, &self.sim.lat) {
            let re = self.sim.re * 0.7;
            self.sim = Sim::new(&self.gpu, self.sim.preset, re);
            self.renderer = Renderer::new(&self.gpu, &self.sim.lat, self.config.format);
            self.note = Some((format!("went unstable, dropped Re to {:.0}", self.sim.re), Instant::now()));
        }

        if self.title_at.elapsed().as_secs_f64() > 0.5 {
            let secs = self.perf.1.elapsed().as_secs_f64();
            let mlups = self.perf.0 as f64 / secs / 1e6;
            let fps = self.perf.2 as f64 / secs;
            self.perf = (0, Instant::now(), 0);
            self.title_at = Instant::now();
            let mode = ["vorticity", "wake", "slice"][self.visual.mode as usize];
            let mut title = format!(
                "lattice-boltzmann 3D  |  {mode}  |  Re {:.0}  tau {:.4}  |  {} steps/frame  {:.0} fps  {:.0} MLUPS  |  t = {}{}",
                self.sim.re,
                self.sim.lat.tau(),
                self.steps_per_frame,
                fps,
                mlups,
                self.sim.lat.steps(),
                if self.paused { "  |  paused" } else { "" }
            );
            if let Some((msg, at)) = &self.note {
                if at.elapsed().as_secs() < 4 {
                    title.push_str(&format!("  |  {msg}"));
                } else {
                    self.note = None;
                }
            }
            self.window.set_title(&title);
        }
    }
}

#[derive(Default)]
struct App {
    state: Option<State>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_title("lattice-boltzmann 3D").with_inner_size(LogicalSize::new(1400, 800)))
                .expect("window"),
        );
        self.state = Some(State::new(window));
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(st) = self.state.as_mut() else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                st.config.width = size.width.max(1);
                st.config.height = size.height.max(1);
                st.surface.configure(&st.gpu.device, &st.config);
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if code == KeyCode::Escape {
                        event_loop.exit();
                    } else {
                        st.key(code);
                    }
                }
            }
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => {
                st.dragging = state == ElementState::Pressed;
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let (true, Some(last)) = (st.dragging, st.last_cursor) {
                    st.camera.yaw += (position.x - last.x) as f32 * 0.006;
                    st.camera.pitch = (st.camera.pitch + (position.y - last.y) as f32 * 0.006).clamp(-1.45, 1.45);
                }
                st.last_cursor = Some(position);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let amount = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y * 0.1,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.002,
                };
                st.camera.distance = (st.camera.distance * (1.0 - amount)).clamp(60.0, 2000.0);
            }
            WindowEvent::RedrawRequested => st.redraw(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(st) = &self.state {
            st.window.request_redraw();
        }
    }
}

/// Headless: run, render one frame, write a PPM.
/// `viewer3d --snapshot <steps> <out.ppm> [preset] [mode] [Re] [yaw] [pitch] [distance]`
fn snapshot(args: &[String]) {
    let steps: usize = args[0].parse().expect("steps");
    let out = &args[1];
    let num = |i: usize, default: f64| args.get(i).map_or(default, |s| s.parse().expect("number"));
    let preset = num(2, 1.0) as u8;
    let mode = num(3, 0.0) as u32;
    let re = num(4, 600.0);
    let camera = Camera { yaw: num(5, 2.1) as f32, pitch: num(6, 0.38) as f32, distance: num(7, 400.0) as f32 };
    let gpu = Gpu::headless().expect("no GPU");
    let mut sim = Sim::new(&gpu, preset, re);
    let t = Instant::now();
    for _ in 0..steps / 100 {
        sim.lat.run(100);
    }
    sim.lat.run(steps % 100 + 1);
    sim.lat.wait();
    let secs = t.elapsed().as_secs_f64();
    assert!(!blew_up(&gpu, &sim.lat), "simulation went unstable");
    if std::env::var("Q_STATS").is_ok() {
        q_stats(&sim.lat);
    }

    let (w, h) = (1600u32, 900u32);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let renderer = Renderer::new(&gpu, &sim.lat, format);
    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("snapshot"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("snapshot readback"),
        size: (w * h * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    let visual = Visual { mode, opacity: num(8, 0.7) as f32, w_scale: num(9, 0.3) as f32 };
    renderer.encode(&gpu, &mut enc, &tex.create_view(&Default::default()), (w, h), &camera, &visual);
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    gpu.queue.submit([enc.finish()]);
    staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    sim.lat.wait();
    let data = staging.slice(..).get_mapped_range();
    let mut bytes = format!("P6\n{w} {h}\n255\n").into_bytes();
    for px in data.chunks(4) {
        bytes.extend_from_slice(&px[..3]);
    }
    std::fs::write(out, bytes).expect("write");
    println!(
        "wrote {out}: preset {preset}, mode {mode}, Re {:.0}, {} steps in {secs:.1}s ({:.0} MLUPS)",
        sim.re,
        sim.lat.steps(),
        sim.lat.steps() as f64 * sim.lat.cells() as f64 / secs / 1e6
    );
}

/// Print the distribution of positive Q, to set the visual scale from data.
fn q_stats(lat: &GpuLattice) {
    let f = lat.read_fields();
    let [nx, ny, nz] = DIMS;
    let at = |x: usize, y: usize, z: usize| -> [f64; 3] {
        let v = f[(z * ny + y) * nx + x];
        [v[1] as f64, v[2] as f64, v[3] as f64]
    };
    let mut qs = Vec::new();
    for z in 1..nz - 1 {
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let d = |a: [f64; 3], b: [f64; 3]| [0.5 * (a[0] - b[0]), 0.5 * (a[1] - b[1]), 0.5 * (a[2] - b[2])];
                let dx = d(at(x + 1, y, z), at(x - 1, y, z));
                let dy = d(at(x, y + 1, z), at(x, y - 1, z));
                let dz = d(at(x, y, z + 1), at(x, y, z - 1));
                let tr = dx[0] * dx[0] + dy[1] * dy[1] + dz[2] * dz[2] + 2.0 * (dy[0] * dx[1] + dz[0] * dx[2] + dz[1] * dy[2]);
                let q = -0.5 * tr;
                if q > 0.0 {
                    qs.push(q);
                }
            }
        }
    }
    qs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| qs[((qs.len() - 1) as f64 * p) as usize];
    println!(
        "Q>0 in {} cells; percentiles 50% {:.2e}  90% {:.2e}  99% {:.2e}  99.9% {:.2e}  max {:.2e}",
        qs.len(), pct(0.5), pct(0.9), pct(0.99), pct(0.999), qs[qs.len() - 1]
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--snapshot") {
        snapshot(&args[1..]);
        return;
    }
    let event_loop = EventLoop::new().expect("event loop");
    let mut app = App::default();
    event_loop.run_app(&mut app).expect("event loop failed");
}
