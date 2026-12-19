#![doc = include_str!("../README.md")]

/// Tucker / Tensor-Train compression of the 3D cloud detail noise.
pub mod compression;
mod compute;
/// Controls the compute shader which renders the volumetric clouds.
pub mod config;
/// A utility plugin to control the camera using keyboard and mouse.
#[cfg(feature = "fly_camera")]
pub mod fly_camera;
mod images;
mod render;
mod skybox;
#[cfg(feature = "debug")]
mod ui;
mod uniforms;
use bevy::prelude::*;

#[cfg(feature = "debug")]
use self::ui::ui_system;
#[cfg(feature = "debug")]
use bevy_egui::EguiPrimaryContextPass;

use crate::{
    compression::{CloudDetailCompression, StreamingCacheImages},
    compute::CameraMatrices,
    config::CloudsConfig,
    images::build_images,
    render::{CloudsMaterial, CloudsShaderPlugin},
    skybox::{SkyboxMaterials, init_skybox_mesh, setup_daylight, update_skybox_transform},
    uniforms::CloudsImage,
};
use bevy_tvol::{TvolAsset, TvolStreamingCache};

use self::compute::CloudsComputePlugin;

/// A plugin for rendering clouds.
///
/// The configuration of the clouds can be changed using the [`CloudsConfig`] resource.
pub struct CloudsPlugin;

impl Plugin for CloudsPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(CloudsConfig::default())
            .add_plugins((
                CloudsComputePlugin,
                CloudsShaderPlugin,
                // `TvolPlugin` registers `.tvol` assets/loaders, the shared
                // WESL sampler and `TvolCachePlugin` (the v0.5 streaming
                // Texture3D cache compute passes).
                bevy_tvol::TvolPlugin,
            ))
            .add_systems(
                Startup,
                (clouds_setup, setup_daylight, setup_cloud_detail_compression),
            )
            .add_systems(
                Update,
                (toggle_compressed_detail, sync_streaming_cache_images),
            )
            .add_systems(
                PostUpdate,
                (update_skybox_transform, update_camera_matrices)
                    .after(TransformSystems::Propagate),
            );
        #[cfg(feature = "debug")]
        app.add_systems(EguiPrimaryContextPass, ui_system);
    }
}

/// Entities that own one [`TvolStreamingCache`] per quality preset.
#[derive(Resource, Clone, Debug)]
struct StreamingCacheEntities(Vec<(usize, Entity)>);

fn setup_cloud_detail_compression(
    mut commands: Commands,
    mut tvol_assets: ResMut<Assets<TvolAsset>>,
) {
    let compression = CloudDetailCompression::generate();

    // bevy-tvol v0.5 keeps the .tvol payload resident and decompresses one
    // frame into a reusable R32Float Texture3D. The cloud Worley texture is
    // RGBA with the same scalar in every channel and the shader reads `.r`, so
    // one single-channel cache per preset represents the whole texture.
    let mut entities = Vec::new();
    for (index, variant) in compression.variants().iter().enumerate() {
        let handle = tvol_assets.add(TvolAsset::new(variant.asset.clone()));
        let entity = commands.spawn(TvolStreamingCache::new(handle)).id();
        entities.push((index, entity));
    }
    commands.insert_resource(StreamingCacheImages::new(compression.variants().len()));
    commands.insert_resource(StreamingCacheEntities(entities));
    commands.insert_resource(compression);
}

/// Copy the cache `Texture3D` handles into a render-world-extractable resource
/// once `TvolCachePlugin` has allocated them.
fn sync_streaming_cache_images(
    entities: Res<StreamingCacheEntities>,
    caches: Query<&TvolStreamingCache>,
    mut images: ResMut<StreamingCacheImages>,
) {
    for &(index, entity) in &entities.0 {
        if images.images.get(index).is_some_and(Option::is_some) {
            continue;
        }
        let Ok(cache) = caches.get(entity) else {
            continue;
        };
        let Some(image) = cache.image() else {
            continue;
        };
        if let Some(slot) = images.images.get_mut(index) {
            *slot = Some(image.clone());
        }
    }
}

/// `T` cycles the 3D detail noise between the dense `Texture3D`, the bevy-tvol
/// v0.5 streaming cache and the legacy v0.4 on-the-fly sampler at runtime.
fn toggle_compressed_detail(keys: Res<ButtonInput<KeyCode>>, mut config: ResMut<CloudsConfig>) {
    if keys.just_pressed(KeyCode::KeyT) {
        config.detail_mode = config.detail_mode.next();
    }
}

fn clouds_setup(
    mut commands: Commands,
    images: ResMut<Assets<Image>>,
    meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<CloudsMaterial>>,
) {
    let (cloud_render_image, cloud_atlas_image, cloud_worley_image, sky_image) =
        build_images(images);

    let material = materials.add(CloudsMaterial {
        cloud_render_image: cloud_render_image.clone(),
        cloud_atlas_image: cloud_atlas_image.clone(),
        cloud_worley_image: cloud_worley_image.clone(),
        sky_image: sky_image.clone(),
    });
    init_skybox_mesh(
        &mut commands,
        meshes,
        SkyboxMaterials::from_one_material(MeshMaterial3d(material.clone())),
    );
    commands.insert_resource(CloudsImage {
        cloud_render_image,
        cloud_atlas_image,
        cloud_worley_image,
        sky_image,
    });
    commands.insert_resource(CameraMatrices {
        translation: Vec3::ZERO,
        inverse_camera_projection: Mat4::IDENTITY,
        inverse_camera_view: Mat4::IDENTITY,
    });
}

fn update_camera_matrices(
    cam_query: Single<(&GlobalTransform, &Camera)>,
    mut config: ResMut<CameraMatrices>,
) {
    let (camera_transform, camera) = *cam_query;
    config.translation = camera_transform.translation();
    config.inverse_camera_view = camera_transform.to_matrix();
    config.inverse_camera_projection = camera.computed.clip_from_view.inverse();
}
