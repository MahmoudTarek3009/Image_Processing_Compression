import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from compressai.zoo import bmshj2018_hyperprior


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "kodak"
OUTPUT_DIR = PROJECT_ROOT / "results" / "adversarial" / "attack_examples"

QUALITY = 3
SEED = 42


def differentiable_forward(model, x):
    """Hyperprior forward pass with differentiable noise quantization."""
    y = model.g_a(x)
    z = model.h_a(torch.abs(y))

    z_hat, _ = model.entropy_bottleneck(z, training=True)
    scales_hat = model.h_s(z_hat)

    y_hat, _ = model.gaussian_conditional(
        y, scales_hat, training=True
    )

    return model.g_s(y_hat)


def generate_fgsm(model, clean, epsilon):
    """
    Generate an FGSM adversarial image.

    clean: original RGB tensor in [0, 1], shape (1, 3, H, W).
    epsilon: maximum L-infinity perturbation in normalized pixels.
    """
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
        raise RuntimeError("Non-finite input gradient.")

    if gradient.abs().max().item() == 0:
        raise RuntimeError("Input gradient is zero.")

    # Small numerical margin ensures the measured perturbation
    # stays strictly within the requested epsilon.
    effective_epsilon = max(0.0, epsilon - 1e-6)

    adversarial = (
        clean + effective_epsilon * gradient.sign()
    ).clamp(0, 1).detach()

    return adversarial, loss.item(), gradient


def main():
    parser = argparse.ArgumentParser(
        description="Generate an FGSM adversarial Kodak image."
    )

    parser.add_argument(
        "--image",
        default="kodim01",
        help="Kodak image name without extension.",
    )

    parser.add_argument(
        "--epsilon",
        type=float,
        default=2 / 255,
        help="L-infinity perturbation budget in [0, 1].",
    )

    parser.add_argument(
        "--quality",
        type=int,
        default=QUALITY,
        choices=range(1, 9),
        help="Pretrained CompressAI quality level.",
    )

    args = parser.parse_args()

    if not 0 < args.epsilon <= 8 / 255:
        raise ValueError("Epsilon must be greater than 0 and at most 8/255.")

    image_path = DATA_DIR / f"{args.image}.png"

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    torch.manual_seed(SEED)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(SEED)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("=" * 60)
    print("FGSM ADVERSARIAL IMAGE GENERATION")
    print("=" * 60)
    print("Image:", args.image)
    print("Epsilon:", args.epsilon)
    print("Epsilon in 8-bit pixel units:", args.epsilon * 255)
    print("Device:", device)

    # Load model and freeze all model parameters.
    model = bmshj2018_hyperprior(
        quality=args.quality,
        pretrained=True,
    ).to(device)

    model.update(force=True)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    # Load the original RGB image.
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

    # Generate adversarial image.
    adversarial, loss, gradient = generate_fgsm(
        model, clean, args.epsilon
    )

    perturbation = adversarial - clean

    max_perturbation = perturbation.abs().max().item()
    mean_perturbation = perturbation.abs().mean().item()

    # Validate constraints before saving.
    if adversarial.min().item() < 0 or adversarial.max().item() > 1:
        raise RuntimeError("Adversarial pixels are outside [0, 1].")

    if max_perturbation > args.epsilon + 1e-7:
        raise RuntimeError("Perturbation exceeds epsilon.")

    if max_perturbation == 0:
        raise RuntimeError("Generated perturbation is zero.")

    # Convert to 8-bit RGB and save.
    adversarial_array = (
        adversarial[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        * 255
    ).round().astype(np.uint8)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / (
        f"{args.image}_fgsm_eps{args.epsilon * 255:g}.png"
    )

    Image.fromarray(adversarial_array).save(output_path)

    # Measure the perturbation after 8-bit image quantization too.
    saved_delta = (
        adversarial_array.astype(np.int16)
        - original_array.astype(np.int16)
    )

    metadata = {
        "image": args.image,
        "attack": "FGSM",
        "epsilon": args.epsilon,
        "epsilon_pixel_units": args.epsilon * 255,
        "model": "bmshj2018_hyperprior",
        "quality": args.quality,
        "seed": SEED,
        "device": str(device),
        "surrogate_reconstruction_mse": loss,
        "gradient_max_abs": gradient.abs().max().item(),
        "gradient_mean_abs": gradient.abs().mean().item(),
        "max_perturbation_normalized": max_perturbation,
        "mean_perturbation_normalized": mean_perturbation,
        "max_saved_pixel_difference": int(np.abs(saved_delta).max()),
        "output": str(output_path.relative_to(PROJECT_ROOT)),
    }

    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    print("\n===== VALIDATION =====")
    print("Gradient finite:", torch.isfinite(gradient).all().item())
    print("Learned codec quality:", args.quality)
    print("Maximum perturbation:", max_perturbation)
    print("Allowed perturbation:", args.epsilon)
    print("Mean perturbation:", mean_perturbation)
    print("Adversarial pixel range:",
          adversarial.min().item(), "to", adversarial.max().item())
    print("Maximum saved 8-bit pixel difference:",
          int(np.abs(saved_delta).max()))

    print("\nSaved image:", output_path)
    print("Saved metadata:", metadata_path)
    print("\nFGSM GENERATION PASSED")


if __name__ == "__main__":
    main()
