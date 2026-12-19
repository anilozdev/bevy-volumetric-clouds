use bevy::prelude::*;
use bevy_egui::{
    EguiContexts,
    egui::{self, Color32, Pos2, Ui},
};

use super::{
    compression::{
        CloudDetailCompression, CloudDetailMode, CloudDetailPreset, STREAMING_CACHE_BYTES,
    },
    config::{CaptureStats, CloudsConfig},
};

#[expect(dead_code)]
fn color_picker(title: &str, color: &mut Vec4, ui: &mut Ui) {
    let mut col = Color32::from_rgb(
        (color[0] * 255.0) as u8,
        (color[1] * 255.0) as u8,
        (color[2] * 255.0) as u8,
    );
    ui.add(egui::Label::new(title));
    ui.end_row();
    if egui::color_picker::color_picker_color32(ui, &mut col, egui::color_picker::Alpha::Opaque) {
        color[0] = col[0] as f32 / 255.0;
        color[1] = col[1] as f32 / 255.0;
        color[2] = col[2] as f32 / 255.0;
    }
    ui.end_row();
}

fn compression_ui(
    config: &mut CloudsConfig,
    compression: Option<&CloudDetailCompression>,
    ui: &mut Ui,
) {
    egui::ComboBox::from_id_salt("detail_mode")
        .selected_text(config.detail_mode.label())
        .show_ui(ui, |ui| {
            for mode in [
                CloudDetailMode::Dense,
                CloudDetailMode::StreamingCache,
                CloudDetailMode::OnTheFly,
            ] {
                ui.selectable_value(&mut config.detail_mode, mode, mode.label());
            }
        });
    ui.end_row();

    egui::ComboBox::from_id_salt("detail_preset")
        .selected_text(config.detail_preset.label())
        .show_ui(ui, |ui| {
            for preset in CloudDetailPreset::ALL {
                ui.selectable_value(&mut config.detail_preset, preset, preset.label());
            }
        });
    ui.end_row();

    if let Some(compression) = compression {
        let dense = compression.dense_rgba_bytes();
        ui.label(format!("Dense Texture3D: {dense} B ({} KiB)", dense / 1024));
        ui.end_row();
        if let Some(variant) = compression.variant(config.detail_preset) {
            let vram = variant.vram_bytes();
            ui.label(format!(
                ".tvol {}: {} B ({:.2}x, {:.1} KiB)",
                variant.label(),
                vram,
                dense as f64 / vram as f64,
                vram as f64 / 1024.0
            ));
            ui.end_row();
            ui.label(format!(
                "Streaming cache Texture3D: {STREAMING_CACHE_BYTES} B ({:.1} KiB, R32Float 33^3)",
                STREAMING_CACHE_BYTES as f64 / 1024.0
            ));
            ui.end_row();
            ui.label(format!(
                "PSNR {:.2} dB, RMSE {:.5}",
                variant.metrics.psnr_db, variant.metrics.rmse
            ));
            ui.end_row();
        }
    }
}

/// Compact stats overlay used by the automated capture driver: mode, preset,
/// live FPS and phase in the top-left corner so the clouds stay visible.
fn capture_overlay(stats: &CaptureStats, ui: &mut Ui) {
    ui.label(format!("Mode:   {}", stats.mode));
    ui.label(format!("Preset: {}", stats.preset));
    ui.label(format!(
        "FPS:    {:.1}  ({:.2} ms)",
        stats.fps, stats.frame_ms
    ));
    ui.label(format!("Phase:  {}", stats.phase));
}

pub fn clouds_ui(
    config: &mut CloudsConfig,
    compression: Option<&CloudDetailCompression>,
    ui: &mut Ui,
) {
    ui.add(egui::Slider::new(&mut config.clouds_raymarch_steps_count, 1..=100).text("March steps"));
    ui.end_row();
    ui.add(
        egui::Slider::new(&mut config.clouds_shadow_raymarch_steps_count, 1..=50)
            .text("Self shadow steps"),
    );
    ui.end_row();
    ui.add(egui::Slider::new(&mut config.planet_radius, 5e4..=1e7).text("Planet radius"));
    ui.end_row();
    ui.add(
        egui::Slider::new(&mut config.clouds_bottom_height, 1.0..=5e3).text("clouds_bottom_height"),
    );
    ui.end_row();
    ui.add(egui::Slider::new(&mut config.clouds_top_height, 1.0..=5e3).text("clouds_top_height"));
    ui.end_row();
    ui.add(egui::Slider::new(&mut config.clouds_coverage, 0.0..=1.0).text("clouds_coverage"));
    ui.end_row();
    ui.add(
        egui::Slider::new(&mut config.clouds_detail_strength, 0.0..=1.0)
            .text("clouds_detail_strength"),
    );
    ui.end_row();
    ui.add(
        egui::Slider::new(&mut config.clouds_base_edge_softness, 0.0..=1.0)
            .text("clouds_base_edge_softness"),
    );
    ui.end_row();
    ui.add(
        egui::Slider::new(&mut config.clouds_bottom_softness, 0.01..=10.0)
            .text("clouds_bottom_softness"),
    );
    ui.end_row();
    ui.add(egui::Slider::new(&mut config.clouds_density, 0.001..=1.0).text("clouds_density"));
    ui.end_row();
    ui.add(
        egui::Slider::new(&mut config.clouds_shadow_raymarch_step_size, 1.0..=100.0)
            .text("clouds_shadow_raymarch_step_size"),
    );
    ui.end_row();
    ui.add(
        egui::Slider::new(&mut config.clouds_shadow_raymarch_step_multiply, 0.1..=10.0)
            .text("clouds_shadow_raymarch_step_multiply"),
    );
    ui.end_row();
    ui.add(
        egui::Slider::new(&mut config.forward_scattering_g, -10.0..=10.0)
            .text("forward_scattering_g"),
    );
    ui.end_row();
    ui.add(
        egui::Slider::new(&mut config.backward_scattering_g, -10.0..=10.0)
            .text("backward_scattering_g"),
    );
    ui.end_row();
    ui.add(egui::Slider::new(&mut config.scattering_lerp, 0.01..=100.0).text("Scattering lerp"));
    ui.end_row();
    ui.add(
        egui::Slider::new(&mut config.clouds_min_transmittance, 0.01..=100.0)
            .text("Min transmittance"),
    );
    ui.end_row();
    ui.add(egui::Slider::new(&mut config.clouds_base_scale, 0.1..=100.0).text("Base scale"));
    ui.end_row();
    ui.add(egui::Slider::new(&mut config.clouds_detail_scale, 1.0..=100.0).text("Detail scale"));
    // ui.end_row();
    // ui.add(egui::Slider::new(&mut config.debug, 0.0001..=100.0).text("debug"));
    ui.end_row();
    ui.add(
        egui::Slider::new(&mut config.reprojection_strength, 0.0..=1.0)
            .text("reprojection_strength"),
    );
    ui.end_row();
    ui.add(egui::Label::new("wind_velocity"));
    ui.end_row();
    ui.add(egui::Slider::new(&mut config.wind_velocity.x, -100.0..=100.0).text("x"));
    ui.end_row();
    ui.add(egui::Slider::new(&mut config.wind_velocity.y, -100.0..=100.0).text("y"));
    ui.end_row();
    ui.add(egui::Slider::new(&mut config.wind_velocity.z, -100.0..=100.0).text("z"));
    ui.end_row();

    compression_ui(config, compression, ui);

    // These colors are HDR and have values higher than 255 which are clamped to 255 by the ui picker
    // TODO: find a way to let the UI not clamp them.
    // color_picker("clouds_ambient_color_top", &mut config.clouds_ambient_color_top, ui);
    // color_picker("clouds_ambient_color_bottom", &mut config.clouds_ambient_color_bottom, ui);
    // color_picker("sun_color", &mut config.sun_color, ui);

    if ui.button("Reset to defaults").clicked() {
        *config = CloudsConfig::default();
    };
}

/// Add an [`egui::Window`] that
pub fn ui_system(
    mut clouds_config: ResMut<CloudsConfig>,
    compression: Option<Res<CloudDetailCompression>>,
    capture: Option<Res<CaptureStats>>,
    mut contexts: EguiContexts,
    keys: Res<ButtonInput<KeyCode>>,
) {
    if keys.just_pressed(KeyCode::KeyY) {
        clouds_config.ui_visible = !clouds_config.ui_visible;
    }

    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };

    if clouds_config.ui_visible {
        egui::Window::new("Clouds configuration")
            .current_pos(Pos2 { x: 10.0, y: 320.0 })
            .show(ctx, |ui| {
                egui::Grid::new("3dworld_grid")
                    .num_columns(2)
                    .spacing([40.0, 4.0])
                    .striped(true)
                    .show(ui, |ui| {
                        clouds_ui(clouds_config.as_mut(), compression.as_deref(), ui);
                    });
            });
    }

    if let Some(capture) = capture
        && capture.active
    {
        egui::Window::new("capture")
            .current_pos(Pos2 { x: 10.0, y: 10.0 })
            .resizable(false)
            .collapsible(false)
            .show(ctx, |ui| capture_overlay(&capture, ui));
    }
}
