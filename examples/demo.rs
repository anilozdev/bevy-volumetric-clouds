//! A demo example featuring clouds and a ground plane.
//!
//! - Enable the `fly_camera` feature to be able to control the camera with keyboard and mouse.
//! - Enable the `debug` feature to be able to control the clouds settings using an `egui` UI.
//!
//! # Automated capture / benchmark mode
//!
//! Setting `CLOUDS_CAPTURE_DIR` runs a deterministic, fixed-camera capture of
//! every detail mode, benchmarks each one and writes full-resolution PNGs plus
//! `benchmark_results.txt` into that directory:
//!
//! ```powershell
//! $env:CLOUDS_CAPTURE_DIR = "$PWD\captures"
//! cargo run --release --example demo --features debug
//! ```
//!
//! Cloud animation time and wind are frozen, so every mode renders the exact
//! same cloud frame. `T` still cycles Dense / v0.5 Streaming Cache / v0.4
//! On-the-fly when not capturing.
use std::path::{Path, PathBuf};

use bevy::camera::Hdr;
use bevy::prelude::*;
use bevy::render::view::screenshot::{Screenshot, save_to_disk};
use bevy::window::{PresentMode, WindowResolution};
#[cfg(feature = "debug")]
use bevy_egui::EguiPlugin;
#[cfg(feature = "fly_camera")]
use bevy_volumetric_clouds::fly_camera::{FlyCam, FlyCameraPlugin};
use bevy_volumetric_clouds::{
    CloudsPlugin,
    compression::{
        CloudDetailCompression, CloudDetailMode, CloudDetailPreset, CloudDetailVariant,
        STREAMING_CACHE_BYTES, WORLEY_DIM,
    },
    config::{CaptureStats, CloudsConfig},
};

/// Environment variable that enables the automated capture mode.
const CAPTURE_DIR_ENV: &str = "CLOUDS_CAPTURE_DIR";

fn close_on_esc(
    mut commands: Commands,
    focused_windows: Query<(Entity, &Window)>,
    input: Res<ButtonInput<KeyCode>>,
) {
    for (window, focus) in focused_windows.iter() {
        if focus.focused && input.just_pressed(KeyCode::Escape) {
            commands.entity(window).despawn();
        }
    }
}

fn main() {
    let capture_dir = std::env::var_os(CAPTURE_DIR_ENV).map(PathBuf::from);
    let mut app = App::new();

    // Capture mode forces Vulkan (this machine is an RX 9070 XT), a 1920x1080
    // window with vsync off, and a 1.0 scale factor so the PNGs are full-res.
    let window = match &capture_dir {
        Some(_) => Window {
            title: "bevy-volumetric-clouds capture".into(),
            resolution: WindowResolution::new(1920, 1080).with_scale_factor_override(1.0),
            present_mode: PresentMode::AutoNoVsync,
            ..default()
        },
        None => Window::default(),
    };
    let default_plugins = DefaultPlugins.set(WindowPlugin {
        primary_window: Some(window),
        ..default()
    });
    #[cfg(not(target_arch = "wasm32"))]
    let default_plugins = if capture_dir.is_some() {
        use bevy::render::{
            RenderPlugin,
            settings::{Backends, PowerPreference, RenderCreation, WgpuSettings},
        };
        default_plugins.set(RenderPlugin {
            render_creation: RenderCreation::Automatic(Box::new(WgpuSettings {
                backends: Some(Backends::VULKAN),
                power_preference: PowerPreference::HighPerformance,
                ..default()
            })),
            ..default()
        })
    } else {
        default_plugins
    };

    app.add_plugins((
        default_plugins,
        CloudsPlugin,
        #[cfg(feature = "fly_camera")]
        FlyCameraPlugin,
        #[cfg(feature = "debug")]
        EguiPlugin::default(),
    ))
    .add_systems(Startup, setup)
    .add_systems(Update, close_on_esc);

    if let Some(dir) = capture_dir {
        app.insert_resource(Capture::new(dir))
            .insert_resource(CaptureStats::default())
            .add_systems(Startup, setup_capture)
            .add_systems(Update, (run_capture, update_capture_stats));
    }

    app.run();
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut std_materials: ResMut<Assets<StandardMaterial>>,
    capture: Option<Res<Capture>>,
) {
    let transform = if capture.is_some() {
        // Fixed capture framing: slightly above the horizon so the cloud
        // deck fills the upper half of the image.
        Transform::from_translation(Vec3::new(0.0, 3.0, 0.0))
            .looking_to(Vec3::new(1.0, 0.35, 0.2), Vec3::Y)
    } else {
        Transform::from_translation(Vec3::new(0.0, 3.0, 0.0)).looking_to(Vec3::X, Vec3::Y)
    };
    commands.spawn((
        Camera3d::default(),
        Hdr,
        #[cfg(feature = "fly_camera")]
        FlyCam,
        transform,
    ));

    // Spawn ground plane
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::new(Vec3::Y, Vec2::splat(1e4)))),
        MeshMaterial3d(std_materials.add(Color::srgb_u8(124, 144, 255))),
    ));
}

// ---------------------------------------------------------------------------
// Automated capture / benchmark
// ---------------------------------------------------------------------------

/// One benchmark phase: a mode/preset pair rendered for `warmup` frames, then
/// `measure` frames whose wall-clock delta is averaged.
struct Phase {
    mode: CloudDetailMode,
    preset: CloudDetailPreset,
    warmup: u32,
    measure: u32,
    screenshot: Option<&'static str>,
}

/// Averaged result of one phase.
struct PhaseResult {
    mode: CloudDetailMode,
    preset: CloudDetailPreset,
    samples: u32,
    mean_ms: f64,
    fps: f64,
}

struct PendingScreenshot {
    path: PathBuf,
    frames_waited: u32,
}

/// Deterministic capture state machine.
#[derive(Resource)]
struct Capture {
    dir: PathBuf,
    phases: Vec<Phase>,
    phase: usize,
    frame: u32,
    sum_secs: f64,
    samples: u32,
    results: Vec<PhaseResult>,
    screenshot: Option<PendingScreenshot>,
    written: bool,
}

impl Capture {
    fn new(dir: PathBuf) -> Self {
        std::fs::create_dir_all(&dir).expect("create capture directory");
        let phases = vec![
            // Dense baseline: fully warmed pipeline, 240 measured frames.
            Phase {
                mode: CloudDetailMode::Dense,
                preset: CloudDetailPreset::TensorTrain16F16,
                warmup: 180,
                measure: 240,
                screenshot: Some("dense.png"),
            },
            // v0.5 streaming cache, TT 16x16 f16 (default compressed mode).
            Phase {
                mode: CloudDetailMode::StreamingCache,
                preset: CloudDetailPreset::TensorTrain16F16,
                warmup: 180,
                measure: 240,
                screenshot: Some("streaming_cache.png"),
            },
            // v0.5 streaming cache, TT 8x8 f16 (smaller preset).
            Phase {
                mode: CloudDetailMode::StreamingCache,
                preset: CloudDetailPreset::TensorTrain8F16,
                warmup: 120,
                measure: 240,
                screenshot: None,
            },
            // v0.4 on-the-fly is far slower; a shorter block avoids stalling.
            Phase {
                mode: CloudDetailMode::OnTheFly,
                preset: CloudDetailPreset::TensorTrain16F16,
                warmup: 45,
                measure: 90,
                screenshot: Some("on_the_fly.png"),
            },
        ];
        Self {
            dir,
            phases,
            phase: 0,
            frame: 0,
            sum_secs: 0.0,
            samples: 0,
            results: Vec::new(),
            screenshot: None,
            written: false,
        }
    }

    fn finish_phase(&mut self) {
        let phase = &self.phases[self.phase];
        let samples = self.samples.max(1);
        let mean_secs = self.sum_secs / samples as f64;
        self.results.push(PhaseResult {
            mode: phase.mode,
            preset: phase.preset,
            samples,
            mean_ms: mean_secs * 1000.0,
            fps: if mean_secs > 0.0 {
                1.0 / mean_secs
            } else {
                0.0
            },
        });
        self.phase += 1;
        self.frame = 0;
        self.sum_secs = 0.0;
        self.samples = 0;
    }
}

/// Freeze the cloud animation and hide the big configuration window so only
/// the compact stats overlay is visible.
fn setup_capture(mut config: ResMut<CloudsConfig>) {
    config.ui_visible = false;
    // Frozen clock + zero wind: every mode renders the exact same frame.
    config.frozen_time = Some(0.0);
    config.wind_velocity = Vec3::ZERO;
    config.reprojection_strength = 0.0;
}

#[allow(clippy::too_many_arguments)]
fn run_capture(
    mut capture: ResMut<Capture>,
    mut config: ResMut<CloudsConfig>,
    compression: Option<Res<CloudDetailCompression>>,
    time: Res<Time>,
    mut commands: Commands,
    mut exit: MessageWriter<AppExit>,
) {
    if capture.written {
        return;
    }

    // A screenshot is in flight: wait until the PNG is completely on disk
    // before switching mode or exiting.
    if capture.screenshot.is_some() {
        let ready = {
            let pending = capture.screenshot.as_mut().expect("checked above");
            pending.frames_waited += 1;
            pending.frames_waited > 1 && png_complete(&pending.path)
        };
        if ready {
            let pending = capture.screenshot.take().expect("checked above");
            info!("capture: wrote {}", pending.path.display());
            capture.finish_phase();
        }
        return;
    }

    let Some(phase) = capture.phases.get(capture.phase) else {
        if let Some(compression) = compression.as_deref() {
            write_benchmark_results(&capture, compression);
        }
        capture.written = true;
        exit.write(AppExit::Success);
        return;
    };
    let (mode, preset, warmup, measure, screenshot) = (
        phase.mode,
        phase.preset,
        phase.warmup,
        phase.measure,
        phase.screenshot,
    );
    config.detail_mode = mode;
    config.detail_preset = preset;

    let frame = capture.frame;
    capture.frame += 1;
    if frame >= warmup {
        capture.sum_secs += time.delta_secs() as f64;
        capture.samples += 1;
    }
    if capture.frame >= warmup + measure {
        if let Some(name) = screenshot {
            let path = capture.dir.join(name);
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(path.clone()));
            capture.screenshot = Some(PendingScreenshot {
                path,
                frames_waited: 0,
            });
        } else {
            capture.finish_phase();
        }
    }
}

/// Update the compact egui overlay with the live mode, preset and FPS.
fn update_capture_stats(capture: Res<Capture>, time: Res<Time>, mut stats: ResMut<CaptureStats>) {
    stats.active = true;
    let dt = time.delta_secs();
    if dt > 0.0 {
        let fps = 1.0 / dt;
        let ms = dt * 1000.0;
        stats.fps = if stats.fps == 0.0 {
            fps
        } else {
            stats.fps * 0.9 + fps * 0.1
        };
        stats.frame_ms = if stats.frame_ms == 0.0 {
            ms
        } else {
            stats.frame_ms * 0.9 + ms * 0.1
        };
    }
    let Some(phase) = capture.phases.get(capture.phase) else {
        stats.phase = "done".into();
        return;
    };
    stats.mode = phase.mode.label().into();
    stats.preset = phase.preset.label().into();
    stats.phase = if capture.screenshot.is_some() {
        "screenshot".into()
    } else {
        let stage = if capture.frame < phase.warmup {
            "warmup"
        } else {
            "measure"
        };
        format!("{stage} {}/{}", capture.frame, phase.warmup + phase.measure)
    };
}

/// A PNG is complete when it has the signature and the trailing `IEND` chunk.
fn png_complete(path: &Path) -> bool {
    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    const MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];
    bytes.len() > 20 && bytes.starts_with(&MAGIC) && bytes[bytes.len() - 8..].starts_with(b"IEND")
}

/// Resident VRAM of the detail representation used by one phase.
fn phase_vram(mode: CloudDetailMode, tvol_bytes: usize, dense_bytes: usize) -> usize {
    match mode {
        CloudDetailMode::Dense => dense_bytes,
        CloudDetailMode::StreamingCache => tvol_bytes + STREAMING_CACHE_BYTES,
        CloudDetailMode::OnTheFly => tvol_bytes,
    }
}

fn mode_slug(mode: CloudDetailMode) -> &'static str {
    match mode {
        CloudDetailMode::Dense => "dense",
        CloudDetailMode::StreamingCache => "streaming_cache",
        CloudDetailMode::OnTheFly => "on_the_fly",
    }
}

fn write_benchmark_results(capture: &Capture, compression: &CloudDetailCompression) {
    let dense_bytes = compression.dense_rgba_bytes();
    let gpu = std::env::var("CLOUDS_GPU_LABEL")
        .unwrap_or_else(|_| "AMD Radeon RX 9070 XT (Vulkan)".into());
    let mut out = String::new();
    out.push_str("# bevy-volumetric-clouds automated capture benchmark\n");
    out.push_str(&format!("gpu={gpu}\n"));
    out.push_str("backend=vulkan\n");
    out.push_str("window=1920x1080\n");
    out.push_str("camera=fixed pos=(0,3,0) dir=(1,0.35,0.2)\n");
    out.push_str("frozen_time=0.0 wind=0 reprojection=0\n");
    out.push_str(&format!("dense_texture_bytes={dense_bytes}\n"));
    out.push_str(&format!(
        "dense_texture_unique_channel_bytes={}\n",
        compression.dense_channel_bytes()
    ));
    out.push_str(&format!("worley_dim={WORLEY_DIM}\n"));
    out.push_str(&format!(
        "streaming_cache_texture_bytes={STREAMING_CACHE_BYTES}\n"
    ));
    out.push_str("\n# per-mode steady-state results\n");
    for result in &capture.results {
        let variant = compression.variant(result.preset);
        let tvol_bytes = variant.map(CloudDetailVariant::vram_bytes).unwrap_or(0);
        let vram = phase_vram(result.mode, tvol_bytes, dense_bytes);
        let cache = match result.mode {
            CloudDetailMode::StreamingCache => STREAMING_CACHE_BYTES,
            _ => 0,
        };
        let ratio = dense_bytes as f64 / vram as f64;
        out.push_str(&format!(
            "mode={} mode_name=\"{}\" preset={} preset_name=\"{}\" frames={} fps={:.2} frame_ms={:.3} dense_bytes={} tvol_bytes={} cache_bytes={} vram_bytes={} compression_ratio={:.3}\n",
            mode_slug(result.mode),
            result.mode.label(),
            result.preset.slug(),
            result.preset.label(),
            result.samples,
            result.fps,
            result.mean_ms,
            dense_bytes,
            tvol_bytes,
            cache,
            vram,
            ratio,
        ));
    }
    out.push_str("\n# compression quality of the captured preset (CPU reconstruction, includes payload quantization)\n");
    for preset in CloudDetailPreset::ALL {
        if let Some(variant) = compression.variant(preset) {
            out.push_str(&format!(
                "preset={} psnr_db={:.4} rmse={:.6} max_abs={:.6} payload_bytes={} vram_bytes={}\n",
                preset.slug(),
                variant.metrics.psnr_db,
                variant.metrics.rmse,
                variant.metrics.max_abs,
                variant.payload_bytes(),
                variant.vram_bytes(),
            ));
        }
    }
    let path = capture.dir.join("benchmark_results.txt");
    std::fs::write(&path, out).expect("write benchmark_results.txt");
    info!("capture: wrote {}", path.display());
}
