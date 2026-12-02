import argparse
import csv
from pathlib import Path

from calibrate_rate_matching import (
    CSV_COLUMNS,
    OUTPUT_DIR,
    calculate_psnr,
    compress_pil,
    load_kodak_images,
)

JPEG_EXTENDED_QUALITIES = [5, 10, 15]
JPEG2000_EXTENDED_RATIOS = [18, 20, 22]

OUTPUT_FILE = OUTPUT_DIR / "calibration_extended.csv"
LOG_FILE = OUTPUT_DIR / "calibration_extended.log"


def main():
    parser = argparse.ArgumentParser(
        description="Run additional clean-image rate calibration settings."
    )
    parser.add_argument(
        "--images",
        nargs="*",
        default=None,
        help="Optional Kodak image names, e.g. kodim01 kodim02",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    images = load_kodak_images(args.images)

    expected_rows = len(images) * (
        len(JPEG_EXTENDED_QUALITIES)
        + len(JPEG2000_EXTENDED_RATIOS)
    )

    print("=" * 65)
    print("EXTENDED RATE-MATCHING CALIBRATION")
    print("=" * 65)
    print(f"Images: {len(images)}")
    print(f"JPEG qualities: {JPEG_EXTENDED_QUALITIES}")
    print(f"JPEG2000 ratios: {JPEG2000_EXTENDED_RATIOS}")
    print(f"Expected evaluations: {expected_rows}")

    rows = []

    # JPEG additional quality levels
    for quality in JPEG_EXTENDED_QUALITIES:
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

    # JPEG2000 additional compression ratios
    for ratio in JPEG2000_EXTENDED_RATIOS:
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

    if len(rows) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} records, got {len(rows)}"
        )

    # Validate unique image/codec/setting combinations
    keys = [
        (row["image"], row["codec"], row["setting"])
        for row in rows
    ]

    if len(keys) != len(set(keys)):
        raise RuntimeError("Duplicate calibration records detected.")

    with OUTPUT_FILE.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 65)
    print("EXTENDED CALIBRATION COMPLETED")
    print(f"Records: {len(rows)}")
    print(f"Output: {OUTPUT_FILE}")
    print("=" * 65)


if __name__ == "__main__":
    main()
