//! Windowed GPU frame-time benchmark: dense `Texture3D` vs bevy-tvol.
//!
//! Runs the real cloud compute pass on the real GPU, alternating the detail
//! noise source, and reports wall-clock frame times per mode. No numbers are
//! synthesized: everything printed comes from [`Time::delta_secs`] on this run.
//!
//! ```sh
//! cargo run --release --example bench_gpu_clouds
//! ```
//!
//! Optional environment variables:
//! - `CLOUD_BENCH_ADAPTER`: substring of the adapter name (for example `9070`).
//! - `CLOUD_BENCH_BACKEND`: `vulkan`, `dx12`, `metal` or `gl`.
use bevy::{
    prelude::*,
    render::{
        RenderPlugin,
        settings::{Backends, PowerPreference, RenderCreation, WgpuSettings},
    },
    window::{PresentMode, WindowResolution},
};
use bevy_volumetric_clouds::{CloudsPlugin, compression::CloudDetailMode, config::CloudsConfig};

/// Frames rendered before each measured block.
const WARMUP_FRAMES: u32 = 90;
/// Frames measured in each block.
const MEASURE_FRAMES: u32 = 240;

/// The on-the-fly sampler is orders of magnitude slower, so its blocks are
/// shortened to keep the benchmark from stalling.
fn scaled_frames(mode: CloudDetailMode, frames: u32) -> u32 {
    match mode {
        CloudDetailMode::OnTheFly => (frames / 4).max(10),
        _ => frames,
    }
}

#[derive(Clone, Copy)]
struct Phase {
    mode: CloudDetailMode,
    warmup: bool,
    frames: u32,
}

#[derive(Resource)]
struct Bench {
    phases: Vec<Phase>,
    phase: usize,
    frame_in_phase: u32,
    sum: f64,
    min: f32,
    max: f32,
    measured: Vec<(CloudDetailMode, f64, f32, f32)>,
    done: bool,
}

impl Default for Bench {
    fn default() -> Self {
        let modes = [
            CloudDetailMode::Dense,
            CloudDetailMode::StreamingCache,
            CloudDetailMode::OnTheFly,
        ];
        let mut phases = Vec::new();
        // Warm every pipeline (shader compilation, first-frame uploads).
        for mode in modes {
            phases.push(Phase {
                mode,
                warmup: true,
                frames: scaled_frames(mode, WARMUP_FRAMES),
            });
        }
        // Two measured blocks per mode, in alternating order.
        for _ in 0..2 {
            for mode in modes {
                phases.push(Phase {
                    mode,
                    warmup: true,
                    frames: scaled_frames(mode, WARMUP_FRAMES / 2),
                });
                phases.push(Phase {
                    mode,
                    warmup: false,
                    frames: scaled_frames(mode, MEASURE_FRAMES),
                });
            }
        }
        Self {
            phases,
            phase: 0,
            frame_in_phase: 0,
            sum: 0.0,
            min: f32::MAX,
            max: 0.0,
            measured: Vec::new(),
            done: false,
        }
    }
}

fn main() {
    let mut wgpu = WgpuSettings {
        power_preference: PowerPreference::HighPerformance,
        ..default()
    };
    if let Ok(name) = std::env::var("CLOUD_BENCH_ADAPTER") {
        wgpu.adapter_name = Some(name);
    }
    if let Ok(backend) = std::env::var("CLOUD_BENCH_BACKEND") {
        wgpu.backends = Some(match backend.to_ascii_lowercase().as_str() {
            "vulkan" => Backends::VULKAN,
            "dx12" => Backends::DX12,
            "metal" => Backends::METAL,
            "gl" => Backends::GL,
            other => panic!("unknown CLOUD_BENCH_BACKEND {other}"),
        });
    }

    App::new()
        .add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "bevy-tvol clouds GPU benchmark".into(),
                        resolution: WindowResolution::new(1280, 720),
                        present_mode: PresentMode::AutoNoVsync,
                        ..default()
                    }),
                    ..default()
                })
                .set(RenderPlugin {
                    render_creation: RenderCreation::Automatic(Box::new(wgpu)),
                    ..default()
                }),
        )
        .add_plugins(CloudsPlugin)
        .init_resource::<Bench>()
        .add_systems(Startup, setup)
        .add_systems(Update, run_bench)
        .run();
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        Camera3d::default(),
        bevy::camera::Hdr,
        Transform::from_translation(Vec3::new(0.0, 3.0, 0.0)).looking_to(Vec3::X, Vec3::Y),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::new(Vec3::Y, Vec2::splat(1e4)))),
        MeshMaterial3d(materials.add(Color::srgb_u8(124, 144, 255))),
    ));
}

fn run_bench(
    mut bench: ResMut<Bench>,
    mut config: ResMut<CloudsConfig>,
    time: Res<Time>,
    mut exit: MessageWriter<AppExit>,
) {
    if bench.done {
        return;
    }

    let delta = time.delta_secs();
    let phase = bench.phases[bench.phase];
    config.detail_mode = phase.mode;

    // Skip the switch frame itself: it still contains the previous mode's work.
    if !phase.warmup && bench.frame_in_phase > 0 {
        bench.sum += delta as f64;
        bench.min = bench.min.min(delta);
        bench.max = bench.max.max(delta);
    }
    bench.frame_in_phase += 1;

    if bench.frame_in_phase >= phase.frames {
        if !phase.warmup {
            let samples = (phase.frames - 1) as f64;
            let mean = bench.sum / samples;
            let (min, max) = (bench.min, bench.max);
            bench.measured.push((phase.mode, mean, min, max));
        }
        bench.phase += 1;
        bench.frame_in_phase = 0;
        bench.sum = 0.0;
        bench.min = f32::MAX;
        bench.max = 0.0;
        if bench.phase >= bench.phases.len() {
            bench.done = true;
            report(&bench);
            exit.write(AppExit::Success);
        }
    }
}

fn report(bench: &Bench) {
    println!("\n=== GPU frame time (wall clock, vsync off) ===");
    println!(
        "{:>24} {:>10} {:>10} {:>10} {:>10}",
        "mode", "mean ms", "FPS", "min ms", "max ms"
    );
    for mode in [
        CloudDetailMode::Dense,
        CloudDetailMode::StreamingCache,
        CloudDetailMode::OnTheFly,
    ] {
        let runs: Vec<_> = bench.measured.iter().filter(|(m, ..)| *m == mode).collect();
        if runs.is_empty() {
            continue;
        }
        let mean_seconds = runs.iter().map(|(_, s, ..)| s).sum::<f64>() / runs.len() as f64;
        let min = runs.iter().map(|(_, _, m, _)| *m).fold(f32::MAX, f32::min);
        let max = runs.iter().map(|(_, _, _, m)| *m).fold(0.0, f32::max);
        println!(
            "{:>24} {:>10.3} {:>10.1} {:>10.3} {:>10.3}",
            mode.label(),
            mean_seconds * 1000.0,
            1.0 / mean_seconds,
            min * 1000.0,
            max * 1000.0
        );
    }
    println!(
        "caveat: frame time is end-to-end wall clock (present + compute), not an isolated GPU pass timer."
    );
}
