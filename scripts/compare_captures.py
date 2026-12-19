#!/usr/bin/env python3
"""Compare capture PNGs, append PSNR/MAE metrics and build a side-by-side image.

Usage:
    python scripts/compare_captures.py captures

Reads ``dense.png``, ``streaming_cache.png`` and (when present)
``on_the_fly.png`` from the capture directory, appends the metrics to
``benchmark_results.txt`` and writes ``comparison_side_by_side.png`` with the
dense baseline on the left and the v0.5 streaming cache on the right.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# egui capture overlay in the top-left corner; excluded from the cloud region.
HUD_RECT = (0, 0, 380, 130)
# Everything below the horizon is the ground plane, not clouds.
CLOUD_BOTTOM = 980


def load_rgb(path: Path) -> np.ndarray:
    """Load an image as float64 RGB in [0, 1]."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0


def region_metrics(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None) -> dict:
    """PSNR (peak = 1.0) and MAE over a region."""
    if mask is None:
        values_a = a.reshape(-1)
        values_b = b.reshape(-1)
    else:
        values_a = a[mask]
        values_b = b[mask]
    mae = float(np.mean(np.abs(values_a - values_b)))
    mse = float(np.mean((values_a - values_b) ** 2))
    psnr = float("inf") if mse == 0.0 else 10.0 * np.log10(1.0 / mse)
    return {"psnr_db": psnr, "mae": mae, "mse": mse, "pixels": int(values_a.size)}


def cloud_mask(height: int, width: int) -> np.ndarray:
    """Pixels that belong to the cloud region: no HUD, above the horizon."""
    mask = np.ones((height, width), dtype=bool)
    x0, y0, x1, y1 = HUD_RECT
    mask[y0:min(y1, height), x0:min(x1, width)] = False
    mask[min(CLOUD_BOTTOM, height):] = False
    return mask


def no_hud_mask(height: int, width: int) -> np.ndarray:
    mask = np.ones((height, width), dtype=bool)
    x0, y0, x1, y1 = HUD_RECT
    mask[y0:min(y1, height), x0:min(x1, width)] = False
    return mask


def stats_block(name: str, a: np.ndarray, b: np.ndarray) -> list[str]:
    height, width = a.shape[:2]
    full = region_metrics(a, b, None)
    no_hud = region_metrics(a, b, no_hud_mask(height, width))
    clouds = region_metrics(a, b, cloud_mask(height, width))
    lines = [f"# {name}"]
    for label, values in (("full", full), ("no_hud", no_hud), ("clouds", clouds)):
        lines.append(
            f"{label}_psnr_db={values['psnr_db']:.4f} "
            f"{label}_mae={values['mae']:.6f} "
            f"{label}_mse={values['mse']:.8f} "
            f"{label}_pixels={values['pixels']}"
        )
    return lines


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def side_by_side(left_path: Path, right_path: Path, out_path: Path) -> None:
    left = Image.open(left_path).convert("RGB")
    right = Image.open(right_path).convert("RGB")
    width, height = left.size
    banner = 56
    canvas = Image.new("RGB", (width * 2, height + banner), (16, 16, 16))
    canvas.paste(left, (0, banner))
    canvas.paste(right, (width, banner))
    draw = ImageDraw.Draw(canvas)
    font = load_font(34)
    draw.text((16, 10), "Dense Texture3D (baseline)", fill=(255, 255, 255), font=font)
    draw.text(
        (width + 16, 10),
        "bevy-tvol v0.5 Streaming Cache (TT 16x16 f16)",
        fill=(255, 255, 255),
        font=font,
    )
    draw.line([(width, 0), (width, height + banner)], fill=(255, 255, 255), width=2)
    canvas.save(out_path)


def main() -> int:
    captures = Path(sys.argv[1] if len(sys.argv) > 1 else "captures")
    dense_path = captures / "dense.png"
    streaming_path = captures / "streaming_cache.png"
    on_the_fly_path = captures / "on_the_fly.png"

    for path in (dense_path, streaming_path):
        if not path.is_file():
            print(f"missing {path}", file=sys.stderr)
            return 1

    dense = load_rgb(dense_path)
    streaming = load_rgb(streaming_path)

    # Sanity: a black or uniform capture means the screenshot failed.
    for name, image in (("dense", dense), ("streaming_cache", streaming)):
        mean = float(image.mean())
        std = float(image.std())
        print(f"{name}: {image.shape[1]}x{image.shape[0]} mean={mean:.4f} std={std:.4f}")
        if mean < 1.0 / 255.0 or std < 1.0 / 255.0:
            print(f"{name}.png looks black or uniform", file=sys.stderr)
            return 1

    lines = ["", "# image comparison (dense.png vs streaming_cache.png)"]
    lines += stats_block("dense_vs_streaming_cache", dense, streaming)

    if on_the_fly_path.is_file():
        on_the_fly = load_rgb(on_the_fly_path)
        lines += [""] + stats_block(
            "streaming_cache_vs_on_the_fly (same .tvol payload, fidelity check)",
            streaming,
            on_the_fly,
        )

    out_path = captures / "comparison_side_by_side.png"
    side_by_side(dense_path, streaming_path, out_path)
    lines.append(f"comparison_side_by_side={out_path}")

    results_path = captures / "benchmark_results.txt"
    with results_path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
