<h1 align="center">
    Bevy Volumetric Clouds
</h1>

<p align="center">
  <a href="https://crates.io/crates/bevy-volumetric-clouds"
    ><img
      src="https://img.shields.io/crates/v/bevy-volumetric-clouds"
      alt="crate on crates.io"
  /></a>
  <a href="https://docs.rs/bevy-volumetric-clouds"
    ><img
      src="https://img.shields.io/docsrs/bevy-volumetric-clouds"
      alt="docs on docs.rs"
  /></a>
  <a href="https://github.com/evroon/bevy-volumetric-clouds/actions"
    ><img
      src="https://img.shields.io/github/actions/workflow/status/evroon/bevy-volumetric-clouds/ci.yml"
      alt="build status"
  /></a>
</p>

![clouds](https://github.com/evroon/bevy-volumetric-clouds/raw/master/.github/screenshots/clouds.png)

> **This is a fork.** It is based on
> [evroon/bevy-volumetric-clouds](https://github.com/evroon/bevy-volumetric-clouds)
> and is maintained by [anilozdev](https://github.com/anilozdev). It showcases
> [anilozdev/bevy-tvol](https://github.com/anilozdev/bevy-tvol) v0.4.0: the 3D
> cloud detail noise is Tucker / Tensor-Train compressed and sampled directly
> from GPU storage buffers with bevy-tvol's exact factor-space trilinear WGSL
> sampler, with a live toggle against the original dense `Texture3D`.

This is a plugin for [Bevy](https://github.com/bevyengine/bevy) that renders volumetric clouds
using the method of Horizon Zero Dawn by Guerilla Games (see [credits](#credits)).

## bevy-tvol integration (this fork)

The `cloud_worley_image` volume (`32 x 32 x 32`, RGBA32F) is the only 3D noise
texture in the renderer. All four of its channels store the same scalar, so the
fork compresses that channel once (the shader reads `.r`) and reconstructs it in
the shader with `bevy_tvol::shaders::tvol_sample` v0.4. The compressed volume is
built as a periodic extension (`33^3`, slice 32 duplicates slice 0), so
trilinear sampling on `[0, 32)` preserves the original repeat-wrapped UV
semantics exactly across the texture seam.

- Dense path: `textureLoad` of the `Texture3D` (unchanged).
- bevy-tvol path: header uniform + packed factor storage buffer, sampled in
  factor space by the compute shader.
- Both paths are live-switchable; the dense `Texture3D` stays allocated so the
  toggle is instant.

### Run the demo

```sh
cargo run --release --example demo --features fly_camera,debug
```

- Press `T` (or use the checkbox in the egui window) to switch between
  **Dense `Texture3D` (Original)** and **bevy-tvol Compressed**.
- The UI also selects the method (Tensor-Train / Tucker) and storage precision
  (f16 / f32), and displays the exact VRAM bytes, compression ratio, PSNR and
  RMSE of both modes.
- `Y` hides the UI, `Escape` quits.

### Reproduce the benchmarks

```sh
cargo run --release --example bench_clouds       # compression, PSNR/RMSE, rank sweep
cargo run --release --example bench_gpu_clouds    # GPU frame time, dense vs bevy-tvol
```

`bench_gpu_clouds` accepts `CLOUD_BENCH_ADAPTER` (adapter name substring, e.g.
`9070`) and `CLOUD_BENCH_BACKEND` (`vulkan`, `dx12`, ...).

### Measured compression (real generated Worley volume)

Texture: `32 x 32 x 32` RGBA32F, all four channels identical, dense = **524,288 B**
(512 KiB; a single channel is 131,072 B). PSNR uses peak = 1.0 over the `[0, 1]`
signal and includes the exact f16/f32 payload quantization. VRAM includes the
80-byte header uniform.

| Method | Rank | Precision | Payload | VRAM | Ratio vs dense RGBA | PSNR | RMSE | Max abs |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tensor-Train | 8x8 | f16 | 5,280 B | 5,360 B | 97.81x | 28.01 dB | 0.03976 | 0.16380 |
| Tensor-Train | 12x12 | f16 | 11,088 B | 11,168 B | 46.95x | 29.87 dB | 0.03209 | 0.13050 |
| **Tensor-Train** | **16x16** | **f16** | **19,008 B** | **19,088 B** | **27.47x** | **31.64 dB** | **0.02617** | **0.12668** |
| Tensor-Train | 16x16 | f32 | 38,016 B | 38,096 B | 13.76x | 31.64 dB | 0.02617 | 0.12661 |
| Tensor-Train | 24x24 | f16 | 41,184 B | 41,264 B | 12.71x | 35.67 dB | 0.01646 | 0.07063 |
| Tucker | 16x16x16 | f16 | 11,360 B | 11,440 B | 45.83x | 30.51 dB | 0.02982 | 0.16065 |
| Tucker | 20x20x20 | f16 | 19,960 B | 20,040 B | 26.16x | 32.19 dB | 0.02459 | 0.11025 |
| Tucker | 24x24x24 | f16 | 32,400 B | 32,480 B | 16.14x | 34.24 dB | 0.01940 | 0.08920 |

Default: **Tensor-Train 16x16, f16** - the best quality per GPU sample among the
small variants. f16 storage is essentially free in quality (identical PSNR to
two decimals at half the payload). Tensor-Train is much cheaper to evaluate on
the GPU than Tucker at the same rank.

### Measured GPU frame time

AMD Radeon RX 9070 XT, Vulkan, AMD proprietary driver 26.12.1 (LLPC), Ryzen 9
9950X, Windows 11. Window 1280x720, vsync off, cloud compute fixed at 1920x1080
with the default 12 march / 6 shadow steps. Wall-clock frame time, not an
isolated GPU pass timer.

| Detail source | Mean frame | FPS | Min | Max |
| --- | ---: | ---: | ---: | ---: |
| Dense `Texture3D` | 2.678 ms | 373.4 | 2.204 ms | 3.256 ms |
| bevy-tvol Tensor-Train 8x8 f16 | 35.936 ms | 27.8 | 35.165 ms | 36.845 ms |
| bevy-tvol Tensor-Train 16x16 f16 | 71.613 ms | 14.0 | 70.497 ms | 72.980 ms |

Rows come from separate runs; frame times vary by a few percent between runs.

### Honest caveats

- Worley noise is high-frequency and hits the tensor **rank wall**: at useful
  ranks the reconstruction is 28-36 dB with max-abs errors up to ~0.13 in
  `[0, 1]`. It is a lossy approximation, most visible in the cloud erosion
  detail. This is not a replacement for f16 dense storage either: RGBA16F would
  be 262,144 B with near-lossless quality, while bevy-tvol trades quality for a
  10-100x smaller footprint.
- The compressed sampler is **much slower** than a hardware-filtered texture
  fetch (measured 72 ms vs 2.8 ms frame time). The VRAM savings are real, and so
  is the runtime cost. The demo therefore defaults to the dense path.
- The 1920x1920 cloud atlas is a 2D texture and is not compressed; bevy-tvol
  targets 3D/4D volumes.

## Usage

Run `cargo add bevy-volumetric-clouds` and simply add `CloudsPlugin` to your Bevy App like this:

```rust ignore
use bevy_volumetric_clouds::CloudsPlugin;

app.add_plugins(CloudsPlugin);
```

Look at [the minimal example](examples/minimal.rs) for a working example.

The [the demo example](examples/demo.rs) features a usable demo where you can move the camera around
and use a UI to change the configuration of the cloud rendering
(if you run it with the `fly_camera` and `debug` features):

```sh
cargo run --example demo --features fly_camera,debug
```

The configuration of the clouds rendering can be changed using the `CloudsConfig` resource.
See [its docs](https://docs.rs/bevy-volumetric-clouds/latest/bevy_volumetric_clouds/config/struct.CloudsConfig.html) for more information.

## Limitations

A few limitations apply for now and hopefully get fixed in the future:

- There is no integration with Bevy's internal atmosphere rendering yet, this plugin uses a simple
  sky rendering function.
- The clouds are drawn on a skybox that does not take the depth buffer into account yet. Therefore,
  it's not yet possible to "fly" into the clouds, the clouds are only visible from ground-level.
- For now the clouds render resolution is set to 1920x1080 and can't be changed.
  Usually clouds are rendered at a lower resolution than screen resolution so you likely won't need
  a higher resolution anyway but changing the resolution should be possible in the future.

## Crate features

There are a few features:

- `debug`: enables an `egui` UI that allows you to tweak shader uniforms (parameters) in-game.
- `fly_camera`: adds a `fly_camera` module that controls the camera using keyboard and mouse.

## Bevy version compatibility

| bevy | bevy-volumetric-clouds |
|------|------------------------|
| 0.20 | master (this fork)     |
| 0.18 | 0.2.*                  |
| 0.17 | 0.1.*                  |

## Credits

1. "The real-time volumetric cloudscapes of Horizon Zero Dawn" by Andrew Schneider and Nathan Vos ([article](https://www.guerrilla-games.com/read/the-real-time-volumetric-cloudscapes-of-horizon-zero-dawn))
2. "Physically Based Sky, Atmosphere and Cloud Rendering in Frostbite" by Sébastien Hillaire ([pdf](https://media.contentapi.ea.com/content/dam/eacom/frostbite/files/s2016-pbs-frostbite-sky-clouds-new.pdf))

## License

Licensed under [MIT](https://choosealicense.com/licenses/mit/), see [LICENSE](./LICENSE).
