import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from run_full_fgsm_experiment import (
    PROJECT_ROOT,
    DATA_DIR,
    OUTPUT_DIR,
    EPSILONS,
    TARGET_BPP,
    SEED,
    CODECS,
    CSV_COLUMNS,
    load_settings,
    load_models,
    differentiable_forward,
    evaluate_condition,
)


ITERATIONS = 10
STEP_SIZE_FACTOR = 0.25

IMAGE_OUTPUT_DIR = OUTPUT_DIR / "pgd_examples"

DEFAULT_OUTPUT = OUTPUT_DIR / "pgd_rate_matched_050.csv"


def generate_pgd(model, clean, epsilon, seed, iterations=ITERATIONS):
    """Generate a random-start L-infinity PGD adversarial image."""

    if iterations <= 0:
        raise ValueError("PGD iterations must be positive.")

    generator = torch.Generator(device=clean.device)
    generator.manual_seed(seed)

    # Random initialization inside the L-infinity epsilon ball.
    random_delta = torch.empty_like(clean).uniform_(
        -epsilon,
        epsilon,
        generator=generator,
    )

    adversarial = (
        clean + random_delta
    ).clamp(0, 1).detach()

    step_size = epsilon * STEP_SIZE_FACTOR

    height, width = clean.shape[-2:]

    final_loss = None
    final_gradient = None

    for iteration in range(iterations):
        adversarial = adversarial.detach().requires_grad_(True)

        padded = F.pad(
            adversarial,
            (0, (-width) % 64, 0, (-height) % 64),
            mode="replicate",
        )

        reconstruction = differentiable_forward(model, padded)
        reconstruction = reconstruction[:, :, :height, :width]
        reconstruction = reconstruction.clamp(0, 1)

        loss = F.mse_loss(reconstruction, clean)

        gradient = torch.autograd.grad(loss, adversarial)[0]

        if not torch.isfinite(gradient).all():
            raise RuntimeError(
                f"Non-finite gradient at PGD iteration {iteration + 1}."
            )

        if gradient.abs().max().item() == 0:
            raise RuntimeError(
                f"Zero gradient at PGD iteration {iteration + 1}."
            )

        # Gradient ascent: maximize reconstruction MSE.
        updated = (
            adversarial.detach()
            + step_size * gradient.sign()
        )

        # Project back into the epsilon ball around the clean image.
        delta = torch.clamp(
            updated - clean,
            min=-epsilon,
            max=epsilon,
        )

        # Enforce valid image range.
        adversarial = (
            clean + delta
        ).clamp(0, 1).detach()

        final_loss = loss.item()
        final_gradient = gradient.detach()

    perturbation = (adversarial - clean).abs().max().item()

    if perturbation > epsilon + 1e-7:
        raise RuntimeError(
            f"PGD perturbation {perturbation} exceeds epsilon {epsilon}."
        )

    return adversarial, final_loss, final_gradient


def main():
    parser = argparse.ArgumentParser(
        description="Full rate-matched PGD adversarial experiment."
    )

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
        "--iterations",
        type=int,
        default=ITERATIONS,
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT.relative_to(PROJECT_ROOT)),
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        raise ValueError("--iterations must be positive.")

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
        available = {path.stem for path in image_paths}

        missing = requested - available

        if missing:
            raise ValueError(
                f"Unknown images: {sorted(missing)}"
            )

        image_paths = [
            path for path in image_paths
            if path.stem in requested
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
            "Choose another --output path."
        )

    IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_records = 0

    print("\n" + "=" * 65)
    print("FULL RATE-MATCHED PGD EXPERIMENT")
    print("=" * 65)
    print("Images:", len(image_paths))
    print("Epsilons:", args.epsilons)
    print("Iterations:", args.iterations)
    print("Step size factor:", STEP_SIZE_FACTOR)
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

                adversarial, loss, gradient = generate_pgd(
                    attack_model,
                    clean,
                    epsilon,
                    seed,
                    iterations=args.iterations,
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
                    / f"{image_name}_pgd_eps{epsilon_label}.png"
                )

                Image.fromarray(adversarial_array).save(
                    adversarial_path
                )

                metadata = {
                    "image": image_name,
                    "attack": "PGD",
                    "epsilon": epsilon,
                    "epsilon_pixel_units": epsilon * 255,
                    "iterations": args.iterations,
                    "step_size": epsilon * STEP_SIZE_FACTOR,
                    "initialization": "uniform_random_within_epsilon_ball",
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
                    f"  PGD epsilon={epsilon_label}/255 "
                    f"quality={learned_quality} "
                    f"iterations={args.iterations} "
                    f"max_pixel_delta={max_saved_delta}"
                )

                conditions = {
                    "clean": original_array,
                    "adversarial": adversarial_array,
                }

                for codec in CODECS:
                    setting_info = settings[
                        (image_name, codec)
                    ]

                    for condition, image in conditions.items():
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

                        # Record the actual attack name.
                        row["attack"] = "PGD"

                        writer.writerow(row)
                        total_records += 1

                csv_file.flush()

    expected_records = (
        len(image_paths)
        * len(args.epsilons)
        * len(CODECS)
        * 2
    )

    print("\n" + "=" * 65)
    print("PGD EXPERIMENT COMPLETED")
    print("Total records:", total_records)
    print("Expected records:", expected_records)
    print("CSV:", output_path)
    print("=" * 65)

    if total_records != expected_records:
        raise RuntimeError("Unexpected PGD record count.")


if __name__ == "__main__":
    main()
