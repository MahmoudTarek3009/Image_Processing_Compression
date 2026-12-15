import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from compressai.zoo import bmshj2018_hyperprior

from run_benchmark import (
    PROJECT_ROOT,
    DATA_DIR,
    calculate_psnr,
    compress_learned,
    compress_pil,
)


SETTINGS_FILE = (
    PROJECT_ROOT
    / "results"
    / "rate_matching"
    / "selected_settings_extended.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "adversarial"
    / "rate_matched_fgsm_evaluation.csv"
)

ATTACK_DIR = (
    PROJECT_ROOT
    / "results"
    / "adversarial"
    / "attack_examples"
)

CSV_COLUMNS = [
    "image",
    "attack",
    "epsilon",
    "target_bpp",
    "codec",
    "setting",
    "condition",
    "bpp",
    "clean_calibration_bpp",
    "psnr_vs_codec_input",
    "psnr_vs_clean",
    "mse_vs_clean",
]


def load_selected_settings(image_name, target_bpp):
    df = pd.read_csv(SETTINGS_FILE)

    selected = df[
        (df["image"] == image_name)
        & np.isclose(df["target_bpp"], target_bpp)
    ]

    expected_codecs = {"learned", "jpeg", "jpeg2000"}

    if set(selected["codec"]) != expected_codecs or len(selected) != 3:
        raise ValueError(
            f"Expected exactly one selection per codec for "
            f"{image_name} at {target_bpp} BPP."
        )

    return {
        row.codec: {
            "setting": int(row.setting),
            "clean_bpp": float(row.clean_bpp),
        }
        for row in selected.itertuples(index=False)
    }


def load_learned_model(quality):
    model = bmshj2018_hyperprior(
        quality=int(quality),
        pretrained=True,
    ).eval()

    model.update(force=True)
    return model


def compress_with_setting(codec, setting, image, models):
    if codec == "learned":
        return compress_learned(models[int(setting)], image)

    if codec == "jpeg":
        return compress_pil(
            image,
            "JPEG",
            quality=int(setting),
        )

    if codec == "jpeg2000":
        return compress_pil(
            image,
            "JPEG2000",
            quality_mode="rates",
            quality_layers=[int(setting)],
            irreversible=True,
        )

    raise ValueError(f"Unsupported codec: {codec}")


def main():
    parser = argparse.ArgumentParser(
        description="Rate-matched FGSM evaluation."
    )
    parser.add_argument("--image", default="kodim01")
    parser.add_argument("--epsilon", type=float, default=2 / 255)
    parser.add_argument("--target-bpp", type=float, default=0.50)
    args = parser.parse_args()

    clean_path = DATA_DIR / f"{args.image}.png"
    adversarial_path = (
        ATTACK_DIR
        / f"{args.image}_fgsm_eps{args.epsilon * 255:g}.png"
    )

    for path in (clean_path, adversarial_path, SETTINGS_FILE):
        if not path.exists():
            raise FileNotFoundError(path)

    clean = np.array(Image.open(clean_path).convert("RGB"))
    adversarial = np.array(
        Image.open(adversarial_path).convert("RGB")
    )

    if clean.shape != adversarial.shape:
        raise ValueError("Clean and adversarial image dimensions differ.")

    settings = load_selected_settings(args.image, args.target_bpp)

    print("Selected settings:")
    for codec, values in settings.items():
        print(
            f"  {codec:10} setting={values['setting']} "
            f"calibration_bpp={values['clean_bpp']:.6f}"
        )

    qualities = {
        values["setting"]
        for codec, values in settings.items()
        if codec == "learned"
    }
    models = {
        quality: load_learned_model(quality)
        for quality in qualities
    }

    conditions = {
        "clean": clean,
        "adversarial": adversarial,
    }

    rows = []

    for codec, values in settings.items():
        setting = values["setting"]
        calibration_bpp = values["clean_bpp"]

        print(f"\nEvaluating {codec} with setting {setting}...")

        for condition, image in conditions.items():
            reconstructed, bpp = compress_with_setting(
                codec, setting, image, models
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
                "target_bpp": args.target_bpp,
                "codec": codec,
                "setting": setting,
                "condition": condition,
                "bpp": round(bpp, 6),
                "clean_calibration_bpp": round(calibration_bpp, 6),
                "psnr_vs_codec_input": round(psnr_input, 4),
                "psnr_vs_clean": round(psnr_clean, 4),
                "mse_vs_clean": round(mse_clean, 6),
            }
            rows.append(row)

            print(
                f"{condition:12} | BPP={bpp:.4f} | "
                f"PSNR(input)={psnr_input:.3f} dB | "
                f"PSNR(clean)={psnr_clean:.3f} dB"
            )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    write_header = not OUTPUT_FILE.exists()
    with OUTPUT_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)

        if write_header:
            writer.writeheader()

        writer.writerows(rows)

    print("\n===== RATE-MATCHED EVALUATION COMPLETE =====")
    print("Records appended:", len(rows))
    print("Output:", OUTPUT_FILE)

    print("\n===== ADVERSARIAL IMPACT =====")
    for codec in settings:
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
            f"PSNR change={adv_row['psnr_vs_clean'] - clean_row['psnr_vs_clean']:+.4f} dB | "
            f"BPP change={adv_row['bpp'] - clean_row['bpp']:+.4f}"
        )


if __name__ == "__main__":
    main()
