// Placeholder for bevy_tvol's demo material (`TvolMaterial`).
//
// `TvolPlugin` registers `TvolMaterial`, and Bevy's material plugin resolves
// that material's shader path at startup even though this project never spawns
// a `TvolMaterial` (the compressed cloud detail is sampled by the compute
// shader in `src/shaders/clouds_compute.wesl` instead). This trivial shader
// keeps the asset lookup quiet; it draws a fullscreen magenta triangle if a
// `TvolMaterial` is ever spawned.
import bevy_pbr::render::forward_io::VertexOutput;

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> VertexOutput {
    var out: VertexOutput;
    let p = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u)) * 2.0 - 1.0;
    out.position = vec4<f32>(p, 0.0, 1.0);
    out.world_position = vec4<f32>(p, 0.0, 1.0);
    out.world_normal = vec3<f32>(0.0, 0.0, 1.0);
    return out;
}

@fragment
fn fragment(_in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 1.0, 1.0);
}
