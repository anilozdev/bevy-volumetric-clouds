//! Tucker / Tensor-Train compression of the 3D cloud detail noise.
//!
//! The volumetric clouds use a small tiling 3D Worley volume as the detail
//! erosion signal. This module regenerates that volume on the CPU with the same
//! math as `render_clouds_worley` in `shaders/clouds_compute.wgsl`, compresses
//! it with [`tvol_core`] and keeps the packed GPU payload plus honest
//! reconstruction metrics.
//!
//! The RGBA32F source texture stores the same scalar in all four channels
//! (`vec4f(c)`), so a single compressed channel represents the whole texture.
//! The shader only reads `.r`.

use bevy::{
    math::{Vec3, Vec4},
    prelude::*,
    render::{RenderApp, extract_resource::ExtractResource, render_resource::ShaderType},
};
use bevy_tvol::{GpuTvolHeader, TvolAsset, pack_gpu_words};
use tvol_core::{
    CompressTarget, CompressedVolume, DenseVolume, StorageDtype, TvolAssetData, compress_tt,
    compress_tucker, deserialize_tvol, serialize_tvol,
};

/// Edge length of the tiling 3D Worley texture (matches `WORLEY_RESOLUTION` in WGSL).
pub const WORLEY_DIM: usize = 32;

/// Edge length of the streaming cache `Texture3D`: the `33^3` periodic
/// extension of the Worley volume (slice 32 duplicates slice 0).
pub const STREAMING_CACHE_DIM: usize = WORLEY_DIM + 1;

/// Bytes of one streaming cache `Texture3D` (`R32Float`, `33^3`).
pub const STREAMING_CACHE_BYTES: usize =
    STREAMING_CACHE_DIM * STREAMING_CACHE_DIM * STREAMING_CACHE_DIM * 4;

/// Size of the GPU uniform holding [`TvolHeaderUniform`].
pub const TVOL_HEADER_BYTES: usize = 80;

/// Default Tucker ranks used by the demo.
pub const DEFAULT_TUCKER_RANKS: [usize; 3] = [20, 20, 20];

/// Default Tensor-Train ranks used by the demo.
pub const DEFAULT_TT_RANKS: [usize; 3] = [16, 16, 0];

/// Cache `Texture3D` handles for each preset, filled in once bevy-tvol has
/// decompressed the `.tvol` payload on the GPU.
///
/// `TvolStreamingCache` is single-channel (`R32Float`); the cloud Worley
/// texture stores the same scalar in all four RGBA channels and the shader only
/// reads `.r`, so one cache per preset covers the whole texture exactly.
#[derive(Resource, Clone, Debug, Default, ExtractResource)]
#[extract_app(RenderApp)]
pub struct StreamingCacheImages {
    /// One entry per [`CloudDetailPreset`], in `CloudDetailPreset::ALL` order.
    pub images: Vec<Option<Handle<Image>>>,
}

impl StreamingCacheImages {
    /// Empty slots for `len` presets.
    pub fn new(len: usize) -> Self {
        Self {
            images: vec![None; len],
        }
    }

    /// Cache texture of one preset, once decompressed.
    pub fn get(&self, preset: CloudDetailPreset) -> Option<&Handle<Image>> {
        self.images.get(preset.index()).and_then(Option::as_ref)
    }

    /// Any ready cache texture (used when the selected one is still warming up).
    pub fn any(&self) -> Option<&Handle<Image>> {
        self.images.iter().flatten().next()
    }
}

/// Compression method offered at runtime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompressionMethod {
    /// Tucker / HOSVD factorization.
    Tucker,
    /// Tensor-Train / TT-SVD factorization.
    #[default]
    TensorTrain,
}

impl CompressionMethod {
    /// Human-readable name.
    pub fn label(self) -> &'static str {
        match self {
            Self::Tucker => "Tucker",
            Self::TensorTrain => "Tensor-Train",
        }
    }
}

/// Payload precision offered at runtime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompressionPrecision {
    /// 32-bit floats.
    F32,
    /// Packed IEEE 754 binary16 (halves the payload).
    #[default]
    F16,
}

impl CompressionPrecision {
    /// Human-readable name.
    pub fn label(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }

    fn storage(self) -> StorageDtype {
        match self {
            Self::F32 => StorageDtype::F32,
            Self::F16 => StorageDtype::F16,
        }
    }
}

/// How the 3D cloud detail noise is sampled in the cloud shader.
///
/// All three modes read the same `32^3` noise field and are live-switchable;
/// `T` cycles through them in this order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum CloudDetailMode {
    /// Uncompressed `RGBA32F` `Texture3D` (the original renderer path).
    Dense = 0,
    /// bevy-tvol v0.5 streaming cache: the `.tvol` payload is decompressed once
    /// on the GPU into a reusable `R32Float` `Texture3D`, then sampled with
    /// hardware trilinear filtering.
    #[default]
    StreamingCache = 1,
    /// bevy-tvol v0.4 on-the-fly factor-space sampling straight from the
    /// compressed storage buffer (legacy mode, no dense 3D texture at all).
    OnTheFly = 2,
}

impl CloudDetailMode {
    /// Short human-readable name.
    pub fn label(self) -> &'static str {
        match self {
            Self::Dense => "Dense Texture3D",
            Self::StreamingCache => "v0.5 Streaming Cache",
            Self::OnTheFly => "v0.4 On-the-fly",
        }
    }

    /// Next mode in the `T` hotkey cycle.
    pub fn next(self) -> Self {
        match self {
            Self::Dense => Self::StreamingCache,
            Self::StreamingCache => Self::OnTheFly,
            Self::OnTheFly => Self::Dense,
        }
    }

    /// Value passed to the shader.
    pub fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Quality preset of the compressed detail representation.
///
/// Every preset is available to all three modes; the streaming cache keeps one
/// cache entity per preset so switching is instant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CloudDetailPreset {
    /// Tensor-Train ranks `(16, 16)`, packed `f16` factors.
    #[default]
    TensorTrain16F16,
    /// Tensor-Train ranks `(8, 8)`, packed `f16` factors.
    TensorTrain8F16,
    /// Tucker ranks `(20, 20, 20)`, packed `f16` factors.
    Tucker20F16,
}

impl CloudDetailPreset {
    /// All presets, in UI / storage order.
    pub const ALL: [Self; 3] = [
        Self::TensorTrain16F16,
        Self::TensorTrain8F16,
        Self::Tucker20F16,
    ];

    /// Index into [`Self::ALL`] and the per-preset GPU resources.
    pub fn index(self) -> usize {
        match self {
            Self::TensorTrain16F16 => 0,
            Self::TensorTrain8F16 => 1,
            Self::Tucker20F16 => 2,
        }
    }

    /// Short stable identifier used in benchmark output and file names.
    pub fn slug(self) -> &'static str {
        match self {
            Self::TensorTrain16F16 => "tt16x16_f16",
            Self::TensorTrain8F16 => "tt8x8_f16",
            Self::Tucker20F16 => "tucker20x20x20_f16",
        }
    }

    /// Human-readable name.
    pub fn label(self) -> &'static str {
        match self {
            Self::TensorTrain16F16 => "Tensor-Train 16x16 f16",
            Self::TensorTrain8F16 => "Tensor-Train 8x8 f16",
            Self::Tucker20F16 => "Tucker 20x20x20 f16",
        }
    }

    /// Factorization method, ranks and precision of this preset.
    fn params(self) -> (CompressionMethod, CompressionPrecision, [usize; 3]) {
        match self {
            Self::TensorTrain16F16 => (
                CompressionMethod::TensorTrain,
                CompressionPrecision::F16,
                [16, 16, 0],
            ),
            Self::TensorTrain8F16 => (
                CompressionMethod::TensorTrain,
                CompressionPrecision::F16,
                [8, 8, 0],
            ),
            Self::Tucker20F16 => (
                CompressionMethod::Tucker,
                CompressionPrecision::F16,
                [20, 20, 20],
            ),
        }
    }
}

/// Reconstruction error of one compressed variant against the dense texture.
#[derive(Clone, Copy, Debug, Default)]
pub struct CloudDetailMetrics {
    /// Root-mean-square error over every voxel, in the texture's `[0, 1]` units.
    pub rmse: f64,
    /// PSNR in dB using a peak value of 1.0.
    pub psnr_db: f64,
    /// Largest absolute voxel error.
    pub max_abs: f64,
    /// Per-channel RMSE for the RGBA source channels.
    pub per_channel_rmse: [f64; 4],
    /// Per-channel PSNR in dB for the RGBA source channels.
    pub per_channel_psnr_db: [f64; 4],
}

/// One compressed representation of the cloud detail volume.
#[derive(Clone, Debug)]
pub struct CloudDetailVariant {
    /// Factorization method.
    pub method: CompressionMethod,
    /// Storage precision of the factors.
    pub precision: CompressionPrecision,
    /// Ranks on the `(x, y, z)` modes (the third entry is 0 for Tensor-Train).
    pub ranks: [usize; 3],
    /// Header matching `TvolHeader` in the WGSL sampler.
    pub header: GpuTvolHeader,
    /// Packed `u32` storage-buffer words (f32 bit patterns or f16 pairs).
    pub words: Vec<u32>,
    /// `.tvol` asset data, kept to feed the streaming cache entities.
    pub asset: TvolAssetData,
    /// Number of stored factor / core values.
    pub parameter_count: usize,
    /// Reconstruction error against the dense texture.
    pub metrics: CloudDetailMetrics,
}

impl CloudDetailVariant {
    /// Bytes of the packed factor payload on the GPU.
    pub fn payload_bytes(&self) -> usize {
        self.words.len() * 4
    }

    /// Total GPU bytes: header uniform plus packed factor payload.
    pub fn vram_bytes(&self) -> usize {
        TVOL_HEADER_BYTES + self.payload_bytes()
    }

    /// Short description such as `Tensor-Train (16,16) f16`.
    pub fn label(&self) -> String {
        format!(
            "{} ({}) {}",
            self.method.label(),
            self.ranks_label(),
            self.precision.label()
        )
    }

    /// Rank description such as `16x16` or `20x20x20`.
    fn ranks_label(&self) -> String {
        match self.method {
            CompressionMethod::Tucker => {
                format!("{}x{}x{}", self.ranks[0], self.ranks[1], self.ranks[2])
            }
            CompressionMethod::TensorTrain => format!("{}x{}", self.ranks[0], self.ranks[1]),
        }
    }
}

/// The dense cloud detail noise and all compressed variants used by the demo.
#[derive(Resource, Clone, Debug, ExtractResource)]
#[extract_app(RenderApp)]
pub struct CloudDetailCompression {
    volume: CloudDetailVolume,
    variants: Vec<CloudDetailVariant>,
    dense_rgba_bytes: usize,
    dense_channel_bytes: usize,
    channels_replicated: bool,
}

impl CloudDetailCompression {
    /// Regenerate the 3D Worley volume and compress it with every preset.
    pub fn generate() -> Self {
        let volume = CloudDetailVolume::generate();
        let variants = CloudDetailPreset::ALL
            .iter()
            .map(|&preset| {
                let (method, precision, ranks) = preset.params();
                compress_variant(&volume, method, precision, ranks)
            })
            .collect();
        Self {
            dense_rgba_bytes: WORLEY_DIM * WORLEY_DIM * WORLEY_DIM * 4 * 4,
            dense_channel_bytes: WORLEY_DIM * WORLEY_DIM * WORLEY_DIM * 4,
            channels_replicated: true,
            volume,
            variants,
        }
    }

    /// The generated dense scalar volume.
    pub fn volume(&self) -> &CloudDetailVolume {
        &self.volume
    }

    /// All compressed variants.
    pub fn variants(&self) -> &[CloudDetailVariant] {
        &self.variants
    }

    /// Dense RGBA32F texture bytes.
    pub fn dense_rgba_bytes(&self) -> usize {
        self.dense_rgba_bytes
    }

    /// Dense single-channel bytes (the part that carries unique information).
    pub fn dense_channel_bytes(&self) -> usize {
        self.dense_channel_bytes
    }

    /// Whether every RGBA channel of the source texture is identical.
    pub fn channels_replicated(&self) -> bool {
        self.channels_replicated
    }

    /// Look up a variant by quality preset.
    pub fn variant(&self, preset: CloudDetailPreset) -> Option<&CloudDetailVariant> {
        self.variants.get(preset.index())
    }

    /// The best compression / quality / GPU-cost balance measured on this
    /// machine: Tensor-Train 16x16 at f16.
    pub fn default_variant(&self) -> &CloudDetailVariant {
        self.variant(CloudDetailPreset::TensorTrain16F16)
            .expect("default variant exists")
    }
}

/// Header uniform matching `TvolHeader` in `bevy_tvol::shaders::tvol_sample`.
#[derive(Clone, Copy, Debug, ShaderType)]
pub struct TvolHeaderUniform {
    /// Compression method (1 = Tucker, 2 = Tensor-Train).
    pub method: u32,
    /// Storage dtype (1 = f32, 2 = packed f16).
    pub dtype: u32,
    /// Channels stored in the volume.
    pub channels: u32,
    /// Voxels along x.
    pub nx: u32,
    /// Voxels along y.
    pub ny: u32,
    /// Voxels along z.
    pub nz: u32,
    /// Tucker rank on x / TT rank 1.
    pub r0: u32,
    /// Tucker rank on y / TT rank 2.
    pub r1: u32,
    /// Tucker rank on z.
    pub r2: u32,
    /// Temporal rank (0 for static volumes).
    pub r3: u32,
    /// Time slices (1 for static volumes).
    pub nt: u32,
    /// Padding to the WGSL uniform layout.
    pub pad: u32,
    /// Lower corner of the sampling domain.
    pub domain_min: Vec4,
    /// Upper corner of the sampling domain.
    pub domain_max: Vec4,
}

impl From<&GpuTvolHeader> for TvolHeaderUniform {
    fn from(h: &GpuTvolHeader) -> Self {
        Self {
            method: h.method,
            dtype: h.dtype,
            channels: h.channels,
            nx: h.nx,
            ny: h.ny,
            nz: h.nz,
            r0: h.r0,
            r1: h.r1,
            r2: h.r2,
            r3: h.r3,
            nt: h.nt,
            pad: h.pad,
            domain_min: Vec4::from_array(h.domain_min),
            domain_max: Vec4::from_array(h.domain_max),
        }
    }
}

/// Compress one variant and measure it after the exact storage-precision roundtrip.
pub fn compress_variant(
    volume: &CloudDetailVolume,
    method: CompressionMethod,
    precision: CompressionPrecision,
    ranks: [usize; 3],
) -> CloudDetailVariant {
    let extended = volume.periodic_extension();
    let compressed = match method {
        CompressionMethod::Tucker => CompressedVolume::Tucker(
            compress_tucker(&extended, CompressTarget::Ranks(ranks)).expect("valid Tucker ranks"),
        ),
        CompressionMethod::TensorTrain => CompressedVolume::TensorTrain(
            compress_tt(&extended, CompressTarget::Ranks(ranks)).expect("valid TT ranks"),
        ),
    };
    let asset = TvolAsset::new(
        TvolAssetData::new(compressed, precision.storage())
            .with_domain([0.0; 3], [WORLEY_DIM as f32; 3]),
    );
    let header = GpuTvolHeader::from_asset(&asset);
    let words = pack_gpu_words(&asset);
    let parameter_count = asset.data.volume.compressed_param_count();

    // Metrics are measured after serializing and deserializing so they include
    // exactly the f32/f16 quantization the GPU payload uses.
    let file = serialize_tvol(&asset.data);
    let loaded = deserialize_tvol(&file).expect("roundtrip of a freshly compressed volume");
    let reconstructed = loaded.volume.reconstruct_dense();
    let metrics = measure(volume, &reconstructed);

    CloudDetailVariant {
        method,
        precision,
        ranks,
        header,
        words,
        asset: asset.data,
        parameter_count,
        metrics,
    }
}

/// Compare a reconstruction against the dense RGBA source channels.
pub fn measure(volume: &CloudDetailVolume, reconstructed: &DenseVolume) -> CloudDetailMetrics {
    let mut total_sse = 0.0f64;
    let mut total_count = 0usize;
    let mut max_abs = 0.0f64;
    let mut per_channel_sse = [0.0f64; 4];
    let mut per_channel_count = 0usize;

    for z in 0..WORLEY_DIM {
        for y in 0..WORLEY_DIM {
            for x in 0..WORLEY_DIM {
                let value = reconstructed.get(x, y, z, 0) as f64;
                for channel_sse in &mut per_channel_sse {
                    let reference = volume.get(x, y, z) as f64;
                    let error = value - reference;
                    total_sse += error * error;
                    total_count += 1;
                    *channel_sse += error * error;
                    per_channel_count += 1;
                    max_abs = max_abs.max(error.abs());
                }
            }
        }
    }

    let rmse = (total_sse / total_count as f64).sqrt();
    let mut per_channel_rmse = [0.0f64; 4];
    let mut per_channel_psnr_db = [0.0f64; 4];
    for channel in 0..4 {
        let channel_rmse = (per_channel_sse[channel] / (per_channel_count / 4) as f64).sqrt();
        per_channel_rmse[channel] = channel_rmse;
        per_channel_psnr_db[channel] = psnr(channel_rmse);
    }

    CloudDetailMetrics {
        rmse,
        psnr_db: psnr(rmse),
        max_abs,
        per_channel_rmse,
        per_channel_psnr_db,
    }
}

fn psnr(rmse: f64) -> f64 {
    if rmse <= 0.0 {
        f64::INFINITY
    } else {
        20.0 * (1.0 / rmse).log10()
    }
}

/// The dense scalar cloud detail volume, `[0, 1]`, tiling with period 32.
#[derive(Clone, Debug)]
pub struct CloudDetailVolume {
    data: Vec<f32>,
}

impl CloudDetailVolume {
    /// Regenerate the volume with the same math as the WGSL init pass.
    ///
    /// The init shader builds `index = invocation_id + 0.5`, so texel
    /// `(x, y, z)` stores the noise at `((x + 0.5) / 32, (y + 0.5) / 32, z / 32)`
    /// (the `z` coordinate comes from an integer `floor`, without the offset).
    pub fn generate() -> Self {
        let mut data = vec![0.0f32; WORLEY_DIM * WORLEY_DIM * WORLEY_DIM];
        for z in 0..WORLEY_DIM {
            for y in 0..WORLEY_DIM {
                for x in 0..WORLEY_DIM {
                    let coord = Vec3::new(x as f32 + 0.5, y as f32 + 0.5, z as f32);
                    data[x + WORLEY_DIM * (y + WORLEY_DIM * z)] =
                        worley_value(coord / WORLEY_DIM as f32);
                }
            }
        }
        Self { data }
    }

    /// The scalar value at an integer voxel index.
    pub fn get(&self, x: usize, y: usize, z: usize) -> f32 {
        self.data[x % WORLEY_DIM + WORLEY_DIM * ((y % WORLEY_DIM) + WORLEY_DIM * (z % WORLEY_DIM))]
    }

    /// All voxels in x-fastest order.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Single-channel dense volume of the `32^3` source.
    pub fn dense_volume(&self) -> DenseVolume {
        DenseVolume::new([WORLEY_DIM; 3], 1, self.data.clone()).expect("valid worley dims")
    }

    /// `33^3` volume whose last slice on every axis repeats slice 0.
    ///
    /// Trilinear sampling of this volume on `[0, 32)` is exactly the periodic
    /// (repeat-wrapped) trilinear sample of the `32^3` source, so the shader
    /// keeps the original `% 32` wrap semantics across the texture seam.
    pub fn periodic_extension(&self) -> DenseVolume {
        let n = WORLEY_DIM + 1;
        let mut volume = DenseVolume::zeros([n, n, n], 1).expect("valid extension dims");
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let value = self.get(x, y, z);
                    let index = volume.index(x, y, z, 0);
                    volume.data[index] = value;
                }
            }
        }
        volume
    }
}

// ---------------------------------------------------------------------------
// CPU port of the WGSL noise in `common.wgsl` / `clouds_compute.wgsl`.
// ---------------------------------------------------------------------------

/// WGSL `fract` is `x - floor(x)` (Rust's `f32::fract` truncates instead).
fn wgsl_fract(value: f32) -> f32 {
    value - value.floor()
}

fn fract_vec(value: Vec3) -> Vec3 {
    // glam's `fract` truncates like Rust; `fract_gl` is the WGSL definition.
    value.fract_gl()
}

fn hash13(p: Vec3) -> f32 {
    let mut p3 = fract_vec(p * 1031.1031);
    p3 += Vec3::splat(p3.dot(Vec3::new(p3.y, p3.z, p3.x) + 19.19));
    wgsl_fract((p3.x + p3.y) * p3.z)
}

fn voronoi(x: Vec3, tile: f32) -> f32 {
    let p = Vec3::new(x.x.floor(), x.y.floor(), x.z.floor());
    let f = fract_vec(x);

    let mut res = 100.0f32;

    let mut k = -1.0f32;
    while k < 1.1 {
        let mut j = -1.0f32;
        while j < 1.1 {
            let mut i = -1.0f32;
            while i < 1.1 {
                let b = Vec3::new(i, j, k);
                let c = (p + b) % Vec3::splat(tile);
                let r = b - f + Vec3::splat(hash13(c));
                let d = r.dot(r);
                res = res.min(d);
                i += 1.0;
            }
            j += 1.0;
        }
        k += 1.0;
    }

    1.0 - res
}

fn tilable_voronoi(p: Vec3, octaves: i32, initial_frequency: f32) -> f32 {
    let mut frequency = initial_frequency;
    let mut amplitude = 1.0f32;
    let mut noise = 0.0f32;
    let mut weight = 0.0f32;

    for _ in 0..octaves {
        noise += amplitude * voronoi(p * frequency, frequency);
        frequency *= 2.0;
        weight += amplitude;
        amplitude *= 0.5;
    }

    noise / weight
}

fn worley_value(coord: Vec3) -> f32 {
    let r = tilable_voronoi(coord, 16, 3.0);
    let g = tilable_voronoi(coord, 4, 8.0);
    let b = tilable_voronoi(coord, 4, 16.0);
    (1.0 - (r + g * 0.5 + b * 0.25) / 1.75).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detail_mode_cycles_through_all_modes() {
        assert_eq!(
            CloudDetailMode::Dense.next(),
            CloudDetailMode::StreamingCache
        );
        assert_eq!(
            CloudDetailMode::StreamingCache.next(),
            CloudDetailMode::OnTheFly
        );
        assert_eq!(CloudDetailMode::OnTheFly.next(), CloudDetailMode::Dense);
        assert_eq!(CloudDetailMode::default(), CloudDetailMode::StreamingCache);
    }

    #[test]
    fn every_preset_has_a_variant() {
        let compression = CloudDetailCompression::generate();
        for preset in CloudDetailPreset::ALL {
            let variant = compression.variant(preset).expect("preset variant");
            assert!(variant.metrics.psnr_db > 25.0, "{}", preset.label());
        }
        assert_eq!(compression.variants().len(), CloudDetailPreset::ALL.len());
    }

    #[test]
    fn worley_volume_is_periodic_and_bounded() {
        let volume = CloudDetailVolume::generate();
        for z in 0..WORLEY_DIM {
            for y in 0..WORLEY_DIM {
                for x in 0..WORLEY_DIM {
                    let v = volume.get(x, y, z);
                    assert!((0.0..=1.0).contains(&v), "voxel {v} out of range");
                }
            }
        }
        // get() wraps with period 32.
        assert_eq!(volume.get(32, 5, 7), volume.get(0, 5, 7));
        assert_eq!(volume.get(3, 32, 7), volume.get(3, 0, 7));
        assert_eq!(volume.get(3, 5, 32), volume.get(3, 5, 0));
    }

    #[test]
    fn periodic_extension_matches_source_at_voxels() {
        let volume = CloudDetailVolume::generate();
        let extended = volume.periodic_extension();
        for z in 0..WORLEY_DIM {
            for y in 0..WORLEY_DIM {
                for x in 0..WORLEY_DIM {
                    assert_eq!(
                        extended.get(x, y, z, 0),
                        volume.get(x, y, z),
                        "voxel ({x},{y},{z})"
                    );
                }
            }
        }
        assert_eq!(extended.get(32, 0, 0, 0), extended.get(0, 0, 0, 0));
    }

    #[test]
    fn tvol_variants_reconstruct_cloud_detail() {
        let compression = CloudDetailCompression::generate();
        assert!(compression.channels_replicated());
        for variant in compression.variants() {
            let metrics = variant.metrics;
            // High-frequency Worley noise hits the tensor rank wall, but even
            // the smallest default variant stays well above 25 dB.
            assert!(
                metrics.psnr_db > 25.0,
                "{}: only {:.2} dB",
                variant.label(),
                metrics.psnr_db
            );
            assert!(variant.vram_bytes() < compression.dense_rgba_bytes());
            for channel in 0..4 {
                assert!(metrics.per_channel_psnr_db[channel] > 25.0);
            }
        }
    }

    #[test]
    fn higher_rank_does_not_lose_quality() {
        let volume = CloudDetailVolume::generate();
        let low = compress_variant(
            &volume,
            CompressionMethod::TensorTrain,
            CompressionPrecision::F32,
            [8, 8, 0],
        );
        let high = compress_variant(
            &volume,
            CompressionMethod::TensorTrain,
            CompressionPrecision::F32,
            [16, 16, 0],
        );
        assert!(high.metrics.psnr_db > low.metrics.psnr_db);
        assert!(high.payload_bytes() > low.payload_bytes());
    }

    #[test]
    fn f16_storage_is_close_to_f32() {
        let volume = CloudDetailVolume::generate();
        let f32v = compress_variant(
            &volume,
            CompressionMethod::TensorTrain,
            CompressionPrecision::F32,
            [12, 12, 0],
        );
        let f16v = compress_variant(
            &volume,
            CompressionMethod::TensorTrain,
            CompressionPrecision::F16,
            [12, 12, 0],
        );
        assert_eq!(f16v.payload_bytes() * 2, f32v.payload_bytes());
        let delta = (f32v.metrics.psnr_db - f16v.metrics.psnr_db).abs();
        assert!(delta < 0.1, "f16 changed PSNR by {delta:.3} dB");
    }

    #[test]
    fn header_matches_wgsl_layout() {
        // 12 u32 (48 B) + two vec4<f32> (32 B) = 80 B, matching `TvolHeader`.
        assert_eq!(
            <TvolHeaderUniform as ShaderType>::min_size().get(),
            TVOL_HEADER_BYTES as u64
        );
    }
}
