
import argparse
import csv
from pathlib import Path
import io

import numpy as np
import torch
import torch.nn.functional as F
from compressai.zoo import bmshj2018_hyperprior
from imagecorruptions import corrupt
from PIL import Image

from seed import set_seed


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "kodak"

CORRUPTIONS = [
    "gaussian_noise",
    "defocus_blur",
    "elastic_transform",
]

ALL_SEVERITIES = [1, 2, 3, 4, 5]

SEED = 42
QUALITY = 3
JPEG_QUALITY = 50

CSV_COLUMNS = [
    "image",
    "corruption",
    "severity",
    "codec",
    "bpp",
    "psnr_vs_codec_input",
    "psnr_vs_clean",
    "corruption_psnr",
    "clean_bpp",
    "rate_ratio",
]


# --------------------------------------------------
# Metrics
# --------------------------------------------------

def calculate_psnr(original, reconstructed):
    """Calculate PSNR between two RGB images."""

    mse = np.mean(
        (original.astype(np.float64) -
         reconstructed.astype(np.float64)) ** 2
    )

    if mse == 0:
        return float("inf")

    return 10 * np.log10((255 ** 2) / mse)


# --------------------------------------------------
# Compression functions
# --------------------------------------------------

def compress_learned(model, img):
    """Compress and decompress an image using CompressAI."""

    device = next(model.parameters()).device

    x = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255
    x = x.unsqueeze(0)

    height, width = x.shape[2], x.shape[3]

    # Pad dimensions to multiples of 64.
    x = F.pad(
        x,
        (0, (-width) % 64, 0, (-height) % 64),
        mode="replicate",
    )

    # Keep input and model on the same device.
    x = x.to(device)

    with torch.no_grad():
        encoded = model.compress(x)

        decoded_output = model.decompress(
            encoded["strings"],
            encoded["shape"],
        )

    # Move reconstruction to CPU before NumPy conversion.
    x_hat = decoded_output["x_hat"]
    x_hat = x_hat.clamp(0, 1)[:, :, :height, :width]
    x_hat = x_hat.cpu()

    decoded = (
        x_hat[0]
        .permute(1, 2, 0)
        .numpy() * 255
    ).round().astype(np.uint8)

    number_of_bytes = sum(
        len(stream)
        for strings in encoded["strings"]
        for stream in strings
    )

    bpp = number_of_bytes * 8 / (height * width)

    return decoded, bpp


def compress_pil(img, file_format, **options):
    """Compress and decompress using Pillow."""

    buffer = io.BytesIO()

    Image.fromarray(img).save(
        buffer,
        format=file_format,
        **options,
    )

    number_of_bytes = buffer.tell()

    buffer.seek(0)

    decoded = np.array(
        Image.open(buffer).convert("RGB")
    )

    height, width = img.shape[:2]

    bpp = number_of_bytes * 8 / (height * width)

    return decoded, bpp


# --------------------------------------------------
# Model initialization
# --------------------------------------------------

def load_model():
    """Load the pretrained learned compression model."""

    print("Loading pretrained CompressAI model...")

    model = bmshj2018_hyperprior(
        quality=QUALITY,
        pretrained=True,
    ).eval()

    model.update(force=True)

    print("Model loaded successfully.")

    return model


# --------------------------------------------------
# Corruption generation
# --------------------------------------------------

def generate_conditions(clean, severities):
    """Generate clean and corrupted image conditions."""

    conditions = [("clean", 0, clean)]

    for corruption_name in CORRUPTIONS:

        for severity in severities:

            set_seed(SEED)

            corrupted = corrupt(
                clean,
                corruption_name=corruption_name,
                severity=severity,
            )

            corrupted = np.uint8(
                np.clip(corrupted, 0, 255)
            )

            conditions.append(
                (corruption_name, severity, corrupted)
            )

    return conditions


# --------------------------------------------------
# Benchmark execution
# --------------------------------------------------

def evaluate_image(model, image_path, writer, severities):

    image_name = image_path.stem

    print(f"\nProcessing {image_name}...")

    clean = np.array(
        Image.open(image_path).convert("RGB")
    )

    conditions = generate_conditions(clean, severities)

    # Store the clean bitrate separately for each codec.
    clean_bpp = {}

    for corruption_name, severity, image in conditions:

        if corruption_name == "clean":
            corruption_psnr = None
        else:
            corruption_psnr = calculate_psnr(clean, image)

        results = {
            "learned": compress_learned(
                model, image
            ),

            "jpeg": compress_pil(
                image,
                "JPEG",
                quality=JPEG_QUALITY,
            ),

            "jpeg2000": compress_pil(
                image,
                "JPEG2000",
                quality_mode="rates",
                quality_layers=[24],
                irreversible=True,
            ),
        }

        for codec, (decoded, bpp) in results.items():

            if corruption_name == "clean":
                clean_bpp[codec] = bpp

            ratio = bpp / clean_bpp[codec]

            # Reconstruction quality relative to codec input.
            psnr_input = calculate_psnr(image, decoded)

            # End-to-end quality relative to the original clean image.
            psnr_clean = calculate_psnr(clean, decoded)

            row = {
                "image": image_name,
                "corruption": corruption_name,
                "severity": severity,
                "codec": codec,
                "bpp": round(bpp, 6),
                "psnr_vs_codec_input": round(psnr_input, 4),
                "psnr_vs_clean": round(psnr_clean, 4),
                "corruption_psnr": (
                    round(corruption_psnr, 4)
                    if corruption_psnr is not None
                    else ""
                ),
                "clean_bpp": round(clean_bpp[codec], 6),
                "rate_ratio": round(ratio, 6),
            }

            writer.writerow(row)

            print(
                f"{image_name} | "
                f"{corruption_name:18} | "
                f"Severity {severity} | "
                f"{codec:9} | "
                f"bpp={bpp:.3f} | "
                f"PSNR={psnr_input:.2f} | "
                f"Ratio={ratio:.2f}"
            )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Kodak image compression robustness benchmark"
    )

    parser.add_argument(
        "--images",
        nargs="+",
        default=None,
        help="Image names without extension, e.g. kodim01",
    )

    parser.add_argument(
        "--severities",
        nargs="+",
        type=int,
        default=ALL_SEVERITIES,
        choices=ALL_SEVERITIES,
    )

    parser.add_argument(
        "--output",
        default="results/benchmark/full_benchmark.csv",
    )

    args = parser.parse_args()

    image_paths = sorted(DATA_DIR.glob("kodim*.png"))

    if len(image_paths) != 24:
        raise RuntimeError(
            f"Expected 24 Kodak images, found {len(image_paths)}"
        )

    if args.images:
        requested = set(args.images)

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

    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)

    print("=" * 65)
    print("IMAGE COMPRESSION ROBUSTNESS BENCHMARK")
    print("=" * 65)

    print(f"Images: {len(image_paths)}")
    print(f"Corruptions: {CORRUPTIONS}")
    print(f"Severities: {args.severities}")
    print(f"Seed: {SEED}")
    print(f"Output: {output_path}")

    model = load_model()

    total_conditions = 1 + len(CORRUPTIONS) * len(args.severities)

    total_evaluations = (
        len(image_paths) * total_conditions * 3
    )

    print(f"Total codec evaluations: {total_evaluations}")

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

        for image_path in image_paths:
            evaluate_image(
                model,
                image_path,
                writer,
                args.severities,
            )

            csv_file.flush()

    print("\n" + "=" * 65)
    print("BENCHMARK COMPLETED SUCCESSFULLY")
    print(f"Results saved to: {output_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
