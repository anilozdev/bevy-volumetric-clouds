//! Honest compression benchmark for the 3D cloud detail noise.
//!
//! Regenerates the exact `32^3` Worley volume used by the cloud shader,
//! compresses it with Tucker and Tensor-Train at several ranks and both
//! storage precisions, and prints VRAM bytes, compression ratio, RMSE, PSNR
//! and max-abs error measured on the real volume.
//!
//! Run with:
//!
//! ```sh
//! cargo run --release --example bench_clouds
//! ```
use std::time::Instant;

use bevy_volumetric_clouds::compression::{
    CloudDetailVolume, CompressionMethod, CompressionPrecision, WORLEY_DIM, compress_variant,
};

/// Rank sweep (the same value is used on every spatial mode).
const RANKS: [usize; 9] = [4, 6, 8, 10, 12, 16, 20, 24, 32];

fn main() {
    println!("=== bevy-tvol cloud detail benchmark ===");
    println!(
        "source: {}x{}x{} RGBA32F (all four channels identical), dense = {} B ({} KiB)",
        WORLEY_DIM,
        WORLEY_DIM,
        WORLEY_DIM,
        WORLEY_DIM * WORLEY_DIM * WORLEY_DIM * 4 * 4,
        WORLEY_DIM * WORLEY_DIM * WORLEY_DIM * 4 * 4 / 1024
    );
    println!(
        "note: the compressed volume stores the one distinct channel; dense RGBA16F would be {} B",
        WORLEY_DIM * WORLEY_DIM * WORLEY_DIM * 4 * 2
    );
    println!(
        "PSNR uses peak = 1.0 over the [0, 1] signal; metrics include the exact f16/f32 payload quantization.\n"
    );

    let start = Instant::now();
    let volume = CloudDetailVolume::generate();
    println!("generated dense volume in {:?}", start.elapsed());

    let dense_rgba = (WORLEY_DIM * WORLEY_DIM * WORLEY_DIM * 4 * 4) as f64;

    println!(
        "\n{:>13} {:>5} {:>4} {:>8} {:>10} {:>10} {:>9} {:>9} {:>9} {:>9}",
        "method",
        "rank",
        "prec",
        "params",
        "payload B",
        "VRAM B",
        "ratio",
        "PSNR dB",
        "RMSE",
        "max abs"
    );
    println!("{}", "-".repeat(98));

    for method in [CompressionMethod::Tucker, CompressionMethod::TensorTrain] {
        for rank in RANKS {
            for precision in [CompressionPrecision::F16, CompressionPrecision::F32] {
                let ranks = match method {
                    CompressionMethod::Tucker => [rank, rank, rank],
                    CompressionMethod::TensorTrain => [rank, rank, 0],
                };
                let start = Instant::now();
                let variant = compress_variant(&volume, method, precision, ranks);
                let elapsed = start.elapsed();
                let m = variant.metrics;
                println!(
                    "{:>13} {:>5} {:>4} {:>8} {:>10} {:>10} {:>8.2}x {:>9.2} {:>9.5} {:>9.5}  ({:?})",
                    variant.method.label(),
                    rank,
                    variant.precision.label(),
                    variant.parameter_count,
                    variant.payload_bytes(),
                    variant.vram_bytes(),
                    dense_rgba / variant.vram_bytes() as f64,
                    m.psnr_db,
                    m.rmse,
                    m.max_abs,
                    elapsed
                );
            }
        }
    }

    println!("\nper-channel PSNR of the shipped defaults (all channels are identical):");
    for variant in [
        compress_variant(
            &volume,
            CompressionMethod::TensorTrain,
            CompressionPrecision::F16,
            [16, 16, 0],
        ),
        compress_variant(
            &volume,
            CompressionMethod::Tucker,
            CompressionPrecision::F16,
            [20, 20, 20],
        ),
    ] {
        println!(
            "  {}: R {:.2} dB, G {:.2} dB, B {:.2} dB, A {:.2} dB",
            variant.label(),
            variant.metrics.per_channel_psnr_db[0],
            variant.metrics.per_channel_psnr_db[1],
            variant.metrics.per_channel_psnr_db[2],
            variant.metrics.per_channel_psnr_db[3],
        );
    }
}
