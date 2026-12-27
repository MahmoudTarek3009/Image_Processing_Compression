import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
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
    / "results/rate_matching/selected_settings_extended.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results/adversarial"
IMAGE_OUTPUT_DIR = OUTPUT_DIR / "attack_examples"

OUTPUT_CSV = OUTPUT_DIR / "fgsm_rate_matched_050.csv"

EPSILONS = [1 / 255, 2 / 255, 4 / 255]
TARGET_BPP = 0.50
SEED = 42

CODECS = ["learned", "jpeg", "jpeg2000"]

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


def set_reproducible_seed(seed):
    torch.manual_seed(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def load_settings():
    df = pd.read_csv(SETTINGS_FILE)

    df = df[np.isclose(df["target_bpp"], TARGET_BPP)]

    expected = {
        (image, codec)
        for image in [f"kodim{i:02d}" for i in range(1, 25)]
        for codec in CODECS
    }

    actual = set(zip(df["image"], df["codec"]))

    if len(df) != 72 or actual != expected:
        raise ValueError(
            "Expected exactly 72 settings: 24 images × 3 codecs."
        )

    if df.duplicated(["image", "codec"]).any():
        raise ValueError("Duplicate image/codec selections.")

    settings = {}

    for row in df.itertuples(index=False):
        settings[(row.image, row.codec)] = {
            "setting": int(row.setting),
            "clean_bpp": float(row.clean_bpp),
        }

    return settings


def load_models(settings, device):
    qualities = sorted({
        values["setting"]
        for (image, codec), values in settings.items()
        if codec == "learned"
    })

    models = {}

    for quality in qualities:
        print(f"Loading learned model quality={quality}...")

        model = bmshj2018_hyperprior(
            quality=quality,
            pretrained=True,
        ).to(device)

        model.update(force=True)
        model.eval()

        for parameter in model.parameters():
            parameter.requires_grad_(False)

        models[quality] = model

    return models


def differentiable_forward(model, x):
    y = model.g_a(x)
    z = model.h_a(torch.abs(y))

    z_hat, _ = model.entropy_bottleneck(
        z, training=True
    )

    scales_hat = model.h_s(z_hat)

    y_hat, _ = model.gaussian_conditional(
        y, scales_hat, training=True
    )

    return model.g_s(y_hat)


def generate_fgsm(model, clean, epsilon, seed):
    set_reproducible_seed(seed)

    x = clean.detach().clone().requires_grad_(True)

    height, width = x.shape[-2:]

    padded = F.pad(
        x,
        (0, (-width) % 64, 0, (-height) % 64),
        mode="replicate",
    )

    reconstruction = differentiable_forward(model, padded)
    reconstruction = reconstruction[:, :, :height, :width]
    reconstruction = reconstruction.clamp(0, 1)

    loss = F.mse_loss(reconstruction, clean)

    gradient = torch.autograd.grad(loss, x)[0]

    if not torch.isfinite(gradient).all():
        raise RuntimeError("Non-finite FGSM gradient.")

    if gradient.abs().max().item() == 0:
        raise RuntimeError("Zero FGSM gradient.")

    # Keep a small numerical safety margin below epsilon.
    effective_epsilon = max(0.0, epsilon - 1e-6)

    adversarial = (
        clean + effective_epsilon * gradient.sign()
    ).clamp(0, 1).detach()

    perturbation = (adversarial - clean).abs().max().item()

    if perturbation > epsilon:
        raise RuntimeError(
            f"Perturbation {perturbation} exceeds epsilon {epsilon}."
        )

    return adversarial, loss.item(), gradient


def compress_with_setting(codec, setting, image, models):
    if codec == "learned":
        return compress_learned(
            models[int(setting)], image
        )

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


def evaluate_condition(
    image_name,
    epsilon,
    codec,
    setting_info,
    condition,
    image,
    clean,
    models,
):
    reconstructed, bpp = compress_with_setting(
        codec,
        setting_info["setting"],
        image,
        models,
    )

    psnr_input = calculate_psnr(image, reconstructed)
    psnr_clean = calculate_psnr(clean, reconstructed)

    mse_clean = float(np.mean(
        (
            clean.astype(np.float64)
            - reconstructed.astype(np.float64)
        ) ** 2
    ))

    return {
        "image": image_name,
        "attack": "FGSM",
        "epsilon": epsilon,
        "target_bpp": TARGET_BPP,
        "codec": codec,
        "setting": setting_info["setting"],
        "condition": condition,
        "bpp": round(bpp, 6),
        "clean_calibration_bpp": round(
            setting_info["clean_bpp"], 6
        ),
        "psnr_vs_codec_input": round(psnr_input, 4),
        "psnr_vs_clean": round(psnr_clean, 4),
        "mse_vs_clean": round(mse_clean, 6),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--images",
        nargs="+",
        default=None,
        help="Optional Kodak image names, e.g. kodim01 kodim02.",
    )

    parser.add_argument(
        "--epsilons",
        nargs="+",
        type=float,
        default=EPSILONS,
    )

    parser.add_argument(
        "--output",
        default=str(OUTPUT_CSV.relative_to(PROJECT_ROOT)),
    )

    args = parser.parse_args()

    for epsilon in args.epsilons:
        if not 0 < epsilon <= 8 / 255:
            raise ValueError(f"Invalid epsilon: {epsilon}")

    settings = load_settings()

    image_paths = sorted(DATA_DIR.glob("kodim*.png"))

    if len(image_paths) != 24:
        raise RuntimeError(
            f"Expected 24 Kodak images, found {len(image_paths)}."
        )

    if args.images:
        requested = set(args.images)
        available = {p.stem for p in image_paths}

        missing = requested - available

        if missing:
            raise ValueError(f"Unknown images: {sorted(missing)}")

        image_paths = [
            p for p in image_paths if p.stem in requested
        ]

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    models = load_models(settings, device)

    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        raise FileExistsError(
            f"Output already exists: {output_path}\n"
            "Choose another --output path or move the old file."
        )

    IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_records = 0

    print("\n" + "=" * 65)
    print("FULL RATE-MATCHED FGSM EXPERIMENT")
    print("=" * 65)
    print("Images:", len(image_paths))
    print("Epsilons:", args.epsilons)
    print("Target BPP:", TARGET_BPP)
    print("Device:", device)

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=CSV_COLUMNS,
        )
        writer.writeheader()

        for image_index, image_path in enumerate(image_paths):
            image_name = image_path.stem

            print(f"\nProcessing {image_name}...")

            original_array = np.array(
                Image.open(image_path).convert("RGB")
            )

            clean = (
                torch.from_numpy(original_array.copy())
                .permute(2, 0, 1)
                .float()
                .unsqueeze(0)
                .to(device)
                / 255.0
            )

            learned_quality = settings[
                (image_name, "learned")
            ]["setting"]

            attack_model = models[learned_quality]

            for epsilon_index, epsilon in enumerate(args.epsilons):

                seed = SEED + image_index * 100 + epsilon_index

                adversarial, loss, gradient = generate_fgsm(
                    attack_model,
                    clean,
                    epsilon,
                    seed,
                )

                adversarial_array = (
                    adversarial[0]
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                    * 255
                ).round().astype(np.uint8)

                saved_delta = (
                    adversarial_array.astype(np.int16)
                    - original_array.astype(np.int16)
                )

                max_saved_delta = int(
                    np.abs(saved_delta).max()
                )

                if max_saved_delta > np.ceil(epsilon * 255):
                    raise RuntimeError(
                        f"Saved perturbation exceeds budget: "
                        f"{image_name}, epsilon={epsilon}"
                    )

                epsilon_label = f"{epsilon * 255:g}"

                adversarial_path = (
                    IMAGE_OUTPUT_DIR
                    / f"{image_name}_fgsm_eps{epsilon_label}.png"
                )

                Image.fromarray(adversarial_array).save(
                    adversarial_path
                )

                metadata = {
                    "image": image_name,
                    "attack": "FGSM",
                    "epsilon": epsilon,
                    "epsilon_pixel_units": epsilon * 255,
                    "model": "bmshj2018_hyperprior",
                    "quality": learned_quality,
                    "seed": seed,
                    "device": str(device),
                    "surrogate_reconstruction_mse": loss,
                    "gradient_max_abs": gradient.abs().max().item(),
                    "gradient_mean_abs": gradient.abs().mean().item(),
                    "max_perturbation_normalized": (
                        adversarial - clean
                    ).abs().max().item(),
                    "max_saved_pixel_difference": max_saved_delta,
                }

                adversarial_path.with_suffix(".json").write_text(
                    json.dumps(metadata, indent=4),
                    encoding="utf-8",
                )

                print(
                    f"  FGSM epsilon={epsilon_label}/255 "
                    f"quality={learned_quality} "
                    f"max_pixel_delta={max_saved_delta}"
                )

                adversarial_conditions = {
                    "clean": original_array,
                    "adversarial": adversarial_array,
                }

                for codec in CODECS:
                    setting_info = settings[
                        (image_name, codec)
                    ]

                    for condition, image in adversarial_conditions.items():
                        row = evaluate_condition(
                            image_name,
                            epsilon,
                            codec,
                            setting_info,
                            condition,
                            image,
                            original_array,
                            models,
                        )

                        writer.writerow(row)
                        total_records += 1

                csv_file.flush()

    print("\n" + "=" * 65)
    print("FGSM EXPERIMENT COMPLETED")
    print("Total records:", total_records)
    print("Expected records:",
          len(image_paths) * len(args.epsilons) * 3 * 2)
    print("CSV:", output_path)
    print("=" * 65)


if __name__ == "__main__":
    main()
