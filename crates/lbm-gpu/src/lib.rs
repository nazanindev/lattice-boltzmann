//! D3Q19 lattice Boltzmann on the GPU with wgpu.
//!
//! The step kernel (`step.wgsl`) implements the same scheme as
//! [`lbm::Lattice3`]; [`GpuLattice::from_cpu`] uploads a CPU lattice so the two
//! can be compared step for step. Populations stay on the GPU; only the
//! macroscopic fields (density and velocity, one `vec4<f32>` per cell) are
//! written out, and only on steps that ask for them.

use bytemuck::{Pod, Zeroable};
use lbm::d3q19::{Q, W};
use lbm::{Edge3, Edges3, Lattice3};
use wgpu::util::DeviceExt;

mod kernel;
pub use kernel::source as kernel_source;

pub const WORKGROUP: u32 = 128;
const MAX_GROUPS_X: u32 = 32768;

/// A device and queue, either created headless or shared with a window.
#[derive(Clone)]
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
}

impl Gpu {
    /// Create a headless device with the adapter's full limits (the
    /// population buffers exceed the default 128 MiB binding limit quickly).
    pub fn headless() -> Option<Gpu> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok()?;
        Some(Self::from_adapter(&adapter))
    }

    pub fn from_adapter(adapter: &wgpu::Adapter) -> Gpu {
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("lbm"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .expect("could not create a GPU device");
        Gpu { device, queue, adapter_name: adapter.get_info().name }
    }
}

/// Bit 0: the cell is solid. Bit q (1..19): the cell's upstream neighbor in
/// direction q (at x - e_q) is solid, for interior cells. Boundary cells
/// resolve neighbors through the edge rules and read bit 0 of the neighbor.
pub fn solid_flags(dims: [usize; 3], solid: &[bool]) -> Vec<u32> {
    use lbm::d3q19::E;
    let [nx, ny, nz] = dims;
    let mut flags = vec![0u32; solid.len()];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = (z * ny + y) * nx + x;
                let mut f = u32::from(solid[i]);
                let interior = x >= 1 && y >= 1 && z >= 1 && x + 1 < nx && y + 1 < ny && z + 1 < nz;
                if interior {
                    for q in 1..Q {
                        let s = [x as i64 - E[q][0] as i64, y as i64 - E[q][1] as i64, z as i64 - E[q][2] as i64];
                        let j = ((s[2] as usize * ny) + s[1] as usize) * nx + s[0] as usize;
                        if solid[j] {
                            f |= 1 << q;
                        }
                    }
                }
                flags[i] = f;
            }
        }
    }
    flags
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    dims: [u32; 4],
    omega_force: [f32; 4],
    kind_lo: [u32; 4],
    kind_hi: [u32; 4],
    edge_val: [[f32; 4]; 6],
}

fn edge_code(e: Edge3) -> (u32, [f32; 4]) {
    match e {
        Edge3::Periodic => (0, [0.0; 4]),
        Edge3::Wall { velocity: v } => (1, [v[0] as f32, v[1] as f32, v[2] as f32, 1.0]),
        Edge3::FreeSlip => (2, [0.0; 4]),
        Edge3::Inlet { velocity: v } => (3, [v[0] as f32, v[1] as f32, v[2] as f32, 1.0]),
        Edge3::Pressure { density } => (4, [0.0, 0.0, 0.0, density as f32]),
    }
}

pub struct GpuLattice {
    gpu: Gpu,
    dims: [usize; 3],
    cells: usize,
    params: Params,
    params_buf: wgpu::Buffer,
    pop: [wgpu::Buffer; 2],
    flags: wgpu::Buffer,
    sponge: wgpu::Buffer,
    fields: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind: [wgpu::BindGroup; 2],
    groups: (u32, u32),
    /// Which population buffer holds the current state.
    current: usize,
    steps: u64,
    tau: f64,
}

impl GpuLattice {
    /// Upload a CPU lattice: populations, solids, sponge, edges, tau and force.
    pub fn from_cpu(gpu: &Gpu, lat: &Lattice3) -> Self {
        let cells = lat.cells();
        // Populations: AoS f64 on the CPU -> SoA shifted f32 on the GPU.
        let f = lat.populations();
        let mut g = vec![0f32; Q * cells];
        for c in 0..cells {
            for q in 0..Q {
                g[q * cells + c] = (f[c * Q + q] - W[q]) as f32;
            }
        }
        let fields: Vec<[f32; 4]> = lat
            .density()
            .iter()
            .zip(lat.velocity())
            .map(|(&r, u)| [r as f32, u[0] as f32, u[1] as f32, u[2] as f32])
            .collect();
        let sponge: Vec<f32> = match lat.sponge() {
            Some(s) => s.iter().map(|&v| v as f32).collect(),
            None => vec![0.0; cells],
        };
        let mut out = Self::build(gpu, lat.dims(), &g, lat.solids(), &sponge, &fields, lat.edges(), lat.tau(), lat.force());
        out.steps = lat.steps();
        out
    }

    /// Build a lattice directly on the GPU, every fluid cell at equilibrium
    /// with the (density, velocity) `init` gives for its (x, y, z).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu: &Gpu,
        dims: [usize; 3],
        tau: f64,
        edges: Edges3,
        solid: &[bool],
        sponge: Option<&[f32]>,
        init: impl Fn(usize, usize, usize) -> (f64, [f64; 3]),
    ) -> Self {
        let [nx, ny, nz] = dims;
        let cells = nx * ny * nz;
        assert_eq!(solid.len(), cells);
        let mut g = vec![0f32; Q * cells];
        let mut fields = vec![[1.0f32, 0.0, 0.0, 0.0]; cells];
        let mut feq = [0.0; Q];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let c = (z * ny + y) * nx + x;
                    let (rho, u) = if solid[c] { (1.0, [0.0; 3]) } else { init(x, y, z) };
                    lbm::d3q19::equilibrium(rho, u, &mut feq);
                    for q in 0..Q {
                        g[q * cells + c] = (feq[q] - W[q]) as f32;
                    }
                    fields[c] = [rho as f32, u[0] as f32, u[1] as f32, u[2] as f32];
                }
            }
        }
        let zero;
        let sponge = match sponge {
            Some(s) => s,
            None => {
                zero = vec![0.0f32; cells];
                &zero
            }
        };
        Self::build(gpu, dims, &g, solid, sponge, &fields, edges, tau, [0.0; 3])
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        gpu: &Gpu,
        dims: [usize; 3],
        g: &[f32],
        solid: &[bool],
        sponge_data: &[f32],
        field_data: &[[f32; 4]],
        edges: Edges3,
        tau: f64,
        force: [f64; 3],
    ) -> Self {
        let cells = dims[0] * dims[1] * dims[2];
        let device = &gpu.device;
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let pop = [0, 1].map(|k| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(if k == 0 { "populations a" } else { "populations b" }),
                contents: bytemuck::cast_slice(g),
                usage: storage,
            })
        });
        let flag_data = solid_flags(dims, solid);
        let flags = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("flags"),
            contents: bytemuck::cast_slice(&flag_data),
            usage: storage,
        });
        let sponge = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sponge"),
            contents: bytemuck::cast_slice(sponge_data),
            usage: storage,
        });
        let fields = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fields"),
            contents: bytemuck::cast_slice(field_data),
            usage: storage,
        });

        let total_groups = (cells as u32).div_ceil(WORKGROUP);
        let groups = if total_groups <= MAX_GROUPS_X {
            (total_groups, 1)
        } else {
            (MAX_GROUPS_X, total_groups.div_ceil(MAX_GROUPS_X))
        };

        let mut params = Params {
            dims: [dims[0] as u32, dims[1] as u32, dims[2] as u32, cells as u32],
            omega_force: [0.0; 4],
            kind_lo: [0; 4],
            kind_hi: [0, 0, 0, groups.0 * WORKGROUP],
            edge_val: [[0.0; 4]; 6],
        };
        Self::write_edges(&mut params, edges);
        params.omega_force = [(1.0 / tau) as f32, force[0] as f32, force[1] as f32, force[2] as f32];
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("step.wgsl"),
            source: wgpu::ShaderSource::Wgsl(kernel::source(WORKGROUP).into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("step"),
            layout: None,
            module: &module,
            entry_point: Some("step"),
            compilation_options: Default::default(),
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        let bind = [0usize, 1].map(|k| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("step bindings"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: pop[k].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: pop[1 - k].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: flags.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: sponge.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: fields.as_entire_binding() },
                ],
            })
        });

        GpuLattice {
            gpu: gpu.clone(),
            dims,
            cells,
            params,
            params_buf,
            pop,
            flags,
            sponge,
            fields,
            pipeline,
            bind,
            groups,
            current: 0,
            steps: 0,
            tau,
        }
    }

    fn write_edges(params: &mut Params, edges: Edges3) {
        for axis in 0..3 {
            for side in 0..2 {
                let (code, val) = edge_code(edges.0[axis][side]);
                if side == 0 {
                    params.kind_lo[axis] = code;
                } else {
                    params.kind_hi[axis] = code;
                }
                params.edge_val[axis * 2 + side] = val;
            }
        }
    }

    pub fn gpu(&self) -> &Gpu { &self.gpu }
    pub fn dims(&self) -> [usize; 3] { self.dims }
    pub fn cells(&self) -> usize { self.cells }
    pub fn steps(&self) -> u64 { self.steps }
    pub fn tau(&self) -> f64 { self.tau }
    /// Per-cell `vec4<f32>(rho, ux, uy, uz)` from the last step that wrote fields.
    pub fn fields_buffer(&self) -> &wgpu::Buffer { &self.fields }
    /// Per-cell `u32` flags; bit 0 = solid, bit q = upstream neighbor in direction q is solid.
    pub fn flags_buffer(&self) -> &wgpu::Buffer { &self.flags }

    pub fn set_tau(&mut self, tau: f64) {
        assert!(tau > 0.5);
        self.tau = tau;
        self.params.omega_force[0] = (1.0 / tau) as f32;
    }

    /// Record `steps` time steps into `encoder`. The macroscopic fields are
    /// written on the last one only.
    pub fn encode_steps(&mut self, encoder: &mut wgpu::CommandEncoder, steps: usize) {
        if steps == 0 {
            return;
        }
        // Two parameter variants: fields off, then fields on for the final step.
        let mut quiet = self.params;
        quiet.kind_lo[3] = 0;
        let mut loud = self.params;
        loud.kind_lo[3] = 1;
        let q = &self.gpu.queue;
        if steps > 1 {
            q.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&quiet));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("lbm"), timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            for _ in 0..steps - 1 {
                pass.set_bind_group(0, &self.bind[self.current], &[]);
                pass.dispatch_workgroups(self.groups.0, self.groups.1, 1);
                self.current = 1 - self.current;
            }
        }
        // write_buffer is ordered before the whole submission, so the final
        // step needs its own submission to see different parameters.
        let finished = std::mem::replace(encoder, self.gpu.device.create_command_encoder(&Default::default()));
        q.submit([finished.finish()]);
        q.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&loud));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("lbm last"), timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind[self.current], &[]);
            pass.dispatch_workgroups(self.groups.0, self.groups.1, 1);
            self.current = 1 - self.current;
        }
        self.steps += steps as u64;
    }

    /// Run `steps` time steps and submit.
    pub fn run(&mut self, steps: usize) {
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.encode_steps(&mut encoder, steps);
        self.gpu.queue.submit([encoder.finish()]);
    }

    /// Block until all submitted work is done.
    pub fn wait(&self) {
        let _ = self.gpu.device.poll(wgpu::PollType::Wait);
    }

    fn read_buffer(&self, buf: &wgpu::Buffer, size: u64) -> Vec<u8> {
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
        self.gpu.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("map failed"));
        self.wait();
        let data = slice.get_mapped_range().to_vec();
        staging.unmap();
        data
    }

    /// Density and velocity per cell, from the last step.
    pub fn read_fields(&self) -> Vec<[f32; 4]> {
        let bytes = self.read_buffer(&self.fields, (self.cells * 16) as u64);
        bytemuck::cast_slice(&bytes).to_vec()
    }

    /// Unshifted populations in the CPU layout, f[cell * Q + q].
    pub fn read_populations(&self) -> Vec<f64> {
        let bytes = self.read_buffer(&self.pop[self.current], (self.cells * Q * 4) as u64);
        let g: &[f32] = bytemuck::cast_slice(&bytes);
        let mut f = vec![0.0; self.cells * Q];
        for c in 0..self.cells {
            for q in 0..Q {
                f[c * Q + q] = g[q * self.cells + c] as f64 + W[q];
            }
        }
        f
    }

    /// Total population buffer size in bytes (both copies).
    pub fn memory_bytes(&self) -> u64 {
        2 * self.pop[0].size() + self.flags.size() + self.sponge.size() + self.fields.size()
    }
}
