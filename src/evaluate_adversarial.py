import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from compressai.zoo import bmshj2018_hyperprior

from run_benchmark import (
    PROJECT_ROOT,
    DATA_DIR,
    QUALITY,
    calculate_psnr,
    compress_learned,
    compress_pil,
)


OUTPUT_DIR = PROJECT_ROOT / "results" / "adversarial"
OUTPUT_FILE = OUTPUT_DIR / "first_fgsm_evaluation.csv"

CODECS = ["learned", "jpeg", "jpeg2000"]

CSV_COLUMNS = [
    "image",
    "attack",
    "epsilon",
    "codec",
    "condition",
    "bpp",
    "psnr_vs_codec_input",
    "psnr_vs_clean",
    "mse_vs_clean",
]


def compress_image(codec, image, model):
    if codec == "learned":
        return compress_learned(model, image)

    if codec == "jpeg":
        return compress_pil(image, "JPEG", quality=50)

    if codec == "jpeg2000":
        return compress_pil(
            image,
            "JPEG2000",
            quality_mode="rates",
            quality_layers=[24],
            irreversible=True,
        )

    raise ValueError(f"Unknown codec: {codec}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--image", default="kodim01")
    parser.add_argument("--epsilon", type=float, default=2 / 255)

    args = parser.parse_args()

    clean_path = DATA_DIR / f"{args.image}.png"
    adversarial_path = (
        OUTPUT_DIR
        / "attack_examples"
        / f"{args.image}_fgsm_eps{args.epsilon * 255:g}.png"
    )

    if not clean_path.exists():
        raise FileNotFoundError(clean_path)

    if not adversarial_path.exists():
        raise FileNotFoundError(adversarial_path)

    clean = np.array(Image.open(clean_path).convert("RGB"))
    adversarial = np.array(
        Image.open(adversarial_path).convert("RGB")
    )

    if clean.shape != adversarial.shape:
        raise ValueError("Clean and adversarial image dimensions differ.")

    print("Loading pretrained learned compression model...")

    model = bmshj2018_hyperprior(
        quality=QUALITY,
        pretrained=True,
    ).eval()

    model.update(force=True)

    conditions = {
        "clean": clean,
        "adversarial": adversarial,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    for codec in CODECS:
        print(f"\nEvaluating {codec}...")

        for condition_name, image in conditions.items():
            reconstructed, bpp = compress_image(
                codec, image, model
            )

            psnr_input = calculate_psnr(image, reconstructed)
            psnr_clean = calculate_psnr(clean, reconstructed)

            mse_clean = float(
                np.mean(
                    (
                        clean.astype(np.float64)
                        - reconstructed.astype(np.float64)
                    ) ** 2
                )
            )

            row = {
                "image": args.image,
                "attack": "FGSM",
                "epsilon": args.epsilon,
                "codec": codec,
                "condition": condition_name,
                "bpp": round(bpp, 6),
                "psnr_vs_codec_input": round(psnr_input, 4),
                "psnr_vs_clean": round(psnr_clean, 4),
                "mse_vs_clean": round(mse_clean, 6),
            }

            rows.append(row)

            print(
                f"{condition_name:12} | "
                f"BPP={bpp:.4f} | "
                f"PSNR(input)={psnr_input:.3f} dB | "
                f"PSNR(clean)={psnr_clean:.3f} dB"
            )

    with OUTPUT_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=CSV_COLUMNS,
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n===== EVALUATION COMPLETED =====")
    print("Records:", len(rows))
    print("Output:", OUTPUT_FILE)

    print("\n===== ADVERSARIAL IMPACT =====")

    for codec in CODECS:
        clean_row = next(
            r for r in rows
            if r["codec"] == codec and r["condition"] == "clean"
        )
        adv_row = next(
            r for r in rows
            if r["codec"] == codec and r["condition"] == "adversarial"
        )

        print(
            f"{codec:10} | "
            f"Change in PSNR vs clean = "
            f"{adv_row['psnr_vs_clean'] - clean_row['psnr_vs_clean']:+.4f} dB | "
            f"Change in BPP = "
            f"{adv_row['bpp'] - clean_row['bpp']:+.4f}"
        )


if __name__ == "__main__":
    main()
