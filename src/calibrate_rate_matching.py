
import argparse
import csv
import io
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from compressai.zoo import bmshj2018_hyperprior
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "kodak"
OUTPUT_DIR = PROJECT_ROOT / "results" / "rate_matching"

LEARNED_QUALITIES = list(range(1, 9))
JPEG_QUALITIES = [20, 30, 40, 50, 60, 70, 80, 90]
JPEG2000_RATIOS = [16, 24, 32, 48, 64, 96]

CSV_COLUMNS = [
    "image",
    "codec",
    "setting",
    "bpp",
    "psnr",
    "encoded_bytes",
]


def calculate_psnr(original, reconstructed):
    """Calculate PSNR in dB for two RGB uint8 images."""
    mse = np.mean(
        (original.astype(np.float64) -
         reconstructed.astype(np.float64)) ** 2
    )

    if mse == 0:
        return float("inf")

    return 10 * np.log10((255 ** 2) / mse)


def compress_learned(model, img):
    """Compress and decompress an image using CompressAI."""
    x = (
        torch.from_numpy(img.copy())
        .permute(2, 0, 1)
        .float() / 255
    )
    x = x.unsqueeze(0)

    height, width = x.shape[2:]

    # Pad dimensions to a multiple of 64.
    x = F.pad(
        x,
        (0, (-width) % 64, 0, (-height) % 64),
        mode="replicate",
    )

    with torch.no_grad():
        encoded = model.compress(x)
        output = model.decompress(
            encoded["strings"],
            encoded["shape"],
        )

    reconstructed = (
        output["x_hat"]
        .clamp(0, 1)[:, :, :height, :width]
    )

    decoded = (
        reconstructed[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy() * 255
    ).round().astype(np.uint8)

    # Same learned-codec payload-byte convention as the
    # existing baseline benchmark.
    encoded_bytes = sum(
        len(stream)
        for strings in encoded["strings"]
        for stream in strings
    )

    bpp = encoded_bytes * 8 / (height * width)

    return decoded, bpp, encoded_bytes


def compress_pil(img, file_format, **options):
    """Compress and decompress an image using Pillow."""
    buffer = io.BytesIO()

    Image.fromarray(img).save(
        buffer,
        format=file_format,
        **options,
    )

    encoded_bytes = buffer.tell()
    buffer.seek(0)

    decoded = np.array(
        Image.open(buffer).convert("RGB")
    )

    height, width = img.shape[:2]
    bpp = encoded_bytes * 8 / (height * width)

    return decoded, bpp, encoded_bytes


def load_kodak_images(requested_images=None):
    """Load the Kodak dataset and validate its contents."""
    image_paths = sorted(DATA_DIR.glob("kodim*.png"))

    if len(image_paths) != 24:
        raise RuntimeError(
            f"Expected 24 Kodak images, found {len(image_paths)}"
        )

    if requested_images:
        requested = set(requested_images)
        available = {path.stem for path in image_paths}

        missing = requested - available
        if missing:
            raise ValueError(
                f"Images not found: {sorted(missing)}"
            )

        image_paths = [
            path for path in image_paths
            if path.stem in requested
        ]

    images = {}

    for path in image_paths:
        images[path.stem] = np.array(
            Image.open(path).convert("RGB")
        )

    return images


def save_rows(rows):
    """Save individual experiment records."""
    output_path = OUTPUT_DIR / "calibration.csv"

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=CSV_COLUMNS,
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved detailed results: {output_path}")


def save_summary(rows):
    """Aggregate results by codec and compression setting."""
    grouped = {}

    for row in rows:
        key = (row["codec"], row["setting"])
        grouped.setdefault(key, []).append(row)

    summary_columns = [
        "codec",
        "setting",
        "image_count",
        "mean_bpp",
        "std_bpp",
        "mean_psnr",
        "std_psnr",
    ]

    output_path = OUTPUT_DIR / "calibration_summary.csv"

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=summary_columns,
        )
        writer.writeheader()

        for (codec, setting), group in sorted(grouped.items()):
            bpp_values = np.array(
                [float(row["bpp"]) for row in group]
            )
            psnr_values = np.array(
                [float(row["psnr"]) for row in group]
            )

            writer.writerow({
                "codec": codec,
                "setting": setting,
                "image_count": len(group),
                "mean_bpp": round(float(np.mean(bpp_values)), 6),
                "std_bpp": round(float(np.std(bpp_values)), 6),
                "mean_psnr": round(float(np.mean(psnr_values)), 4),
                "std_psnr": round(float(np.std(psnr_values)), 4),
            })

    print(f"Saved calibration summary: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Clean-image rate calibration for compression codecs"
    )

    parser.add_argument(
        "--images",
        nargs="+",
        default=None,
        help="Optional Kodak image names, e.g. kodim01 kodim02",
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("RATE-MATCHING CALIBRATION")
    print("=" * 65)

    images = load_kodak_images(args.images)

    print(f"Images: {len(images)}")
    print(f"Learned qualities: {LEARNED_QUALITIES}")
    print(f"JPEG qualities: {JPEG_QUALITIES}")
    print(f"JPEG2000 ratios: {JPEG2000_RATIOS}")

    total_settings = (
        len(LEARNED_QUALITIES)
        + len(JPEG_QUALITIES)
        + len(JPEG2000_RATIOS)
    )

    print(
        f"Expected evaluations: "
        f"{len(images)} x {total_settings} = "
        f"{len(images) * total_settings}"
    )

    rows = []

    # --------------------------------------------------
    # 1. Learned compression: quality levels 1 to 8
    # --------------------------------------------------
    for quality in LEARNED_QUALITIES:
        print(f"\nLoading learned codec, quality={quality}...")

        model = bmshj2018_hyperprior(
            quality=quality,
            pretrained=True,
        ).eval()

        model.update(force=True)

        for image_name, clean in images.items():
            decoded, bpp, encoded_bytes = compress_learned(
                model,
                clean,
            )

            psnr = calculate_psnr(clean, decoded)

            rows.append({
                "image": image_name,
                "codec": "learned",
                "setting": quality,
                "bpp": round(bpp, 6),
                "psnr": round(psnr, 4),
                "encoded_bytes": encoded_bytes,
            })

            print(
                f"{image_name} | learned q={quality} | "
                f"BPP={bpp:.3f} | PSNR={psnr:.2f}"
            )

        del model

    # --------------------------------------------------
    # 2. JPEG: quality levels 20 to 90
    # --------------------------------------------------
    for quality in JPEG_QUALITIES:
        print(f"\nEvaluating JPEG quality={quality}...")

        for image_name, clean in images.items():
            decoded, bpp, encoded_bytes = compress_pil(
                clean,
                "JPEG",
                quality=quality,
            )

            psnr = calculate_psnr(clean, decoded)

            rows.append({
                "image": image_name,
                "codec": "jpeg",
                "setting": quality,
                "bpp": round(bpp, 6),
                "psnr": round(psnr, 4),
                "encoded_bytes": encoded_bytes,
            })

            print(
                f"{image_name} | JPEG q={quality} | "
                f"BPP={bpp:.3f} | PSNR={psnr:.2f}"
            )

    # --------------------------------------------------
    # 3. JPEG2000: compression ratios
    # --------------------------------------------------
    for ratio in JPEG2000_RATIOS:
        print(f"\nEvaluating JPEG2000 ratio={ratio}...")

        for image_name, clean in images.items():
            decoded, bpp, encoded_bytes = compress_pil(
                clean,
                "JPEG2000",
                quality_mode="rates",
                quality_layers=[ratio],
                irreversible=True,
            )

            psnr = calculate_psnr(clean, decoded)

            rows.append({
                "image": image_name,
                "codec": "jpeg2000",
                "setting": ratio,
                "bpp": round(bpp, 6),
                "psnr": round(psnr, 4),
                "encoded_bytes": encoded_bytes,
            })

            print(
                f"{image_name} | JPEG2000 ratio={ratio} | "
                f"BPP={bpp:.3f} | PSNR={psnr:.2f}"
            )

    # --------------------------------------------------
    # 4. Save results
    # --------------------------------------------------
    expected_rows = len(images) * total_settings

    if len(rows) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} records, got {len(rows)}"
        )

    save_rows(rows)
    save_summary(rows)

    print("\n" + "=" * 65)
    print("CALIBRATION COMPLETED SUCCESSFULLY")
    print(f"Total records: {len(rows)}")
    print("=" * 65)


if __name__ == "__main__":
    main()
