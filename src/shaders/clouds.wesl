import bevy_pbr::render::forward_io::VertexOutput;
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::utils::coords_to_viewport_uv;

@group(3) @binding(100) var clouds_render_texture: texture_2d<f32>;
@group(3) @binding(101) var clouds_render_sampler: sampler;

@group(3) @binding(106) var sky_texture: texture_2d<f32>;
@group(3) @binding(107) var sky_sampler: sampler;

@fragment
fn fragment(mesh: VertexOutput) -> @location(0) vec4<f32> {
    let viewport_uv = coords_to_viewport_uv(mesh.position.xy, view.viewport);
    let clouds = textureSampleLevel(clouds_render_texture, clouds_render_sampler, vec2(viewport_uv), 0.0);
    let sky = textureSampleLevel(sky_texture, sky_sampler, vec2(viewport_uv), 0.0);

    return vec4(clouds.rgb + sky.rgb * clouds.a, 1.0);
}
