from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from compressai.zoo import bmshj2018_hyperprior


PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_PATH = PROJECT_ROOT / "data" / "kodak" / "kodim01.png"
QUALITY = 3


def differentiable_forward(model, x):
    """
    Run the Hyperprior forward pass with differentiable
    additive-noise quantization in the two entropy modules.
    """
    y = model.g_a(x)
    z = model.h_a(torch.abs(y))

    z_hat, _ = model.entropy_bottleneck(z, training=True)

    scales_hat = model.h_s(z_hat)
    y_hat, _ = model.gaussian_conditional(
        y, scales_hat, training=True
    )

    x_hat = model.g_s(y_hat)

    return x_hat


def main():
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(IMAGE_PATH)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("Device:", device)
    print("Image:", IMAGE_PATH.name)

    # Load the pretrained model.
    model = bmshj2018_hyperprior(
        quality=QUALITY,
        pretrained=True,
    ).to(device)

    model.update(force=True)
    model.eval()

    # Freeze model weights. We only want gradients for the input.
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    # Load image as an RGB tensor in [0, 1].
    image = np.array(
        Image.open(IMAGE_PATH).convert("RGB")
    )

    x = (
        torch.from_numpy(image.copy())
        .permute(2, 0, 1)
        .float()
        .unsqueeze(0)
        / 255.0
    ).to(device)

    height, width = x.shape[-2:]

    # Match the padding used by the existing benchmark.
    x = F.pad(
        x,
        (0, (-width) % 64, 0, (-height) % 64),
        mode="replicate",
    )

    x = x.detach().requires_grad_(True)

    # Differentiable reconstruction.
    x_hat = differentiable_forward(model, x)

    # Crop padding and calculate distortion against the clean image.
    x_hat = x_hat[:, :, :height, :width]
    clean = x[:, :, :height, :width].detach()

    loss = F.mse_loss(x_hat, clean)

    print("\nForward pass completed.")
    print("Reconstruction shape:", tuple(x_hat.shape))
    print("MSE loss:", loss.item())

    # Calculate gradient with respect to the input.
    loss.backward()

    gradient = x.grad

    if gradient is None:
        raise RuntimeError("Input gradient is None.")

    finite = torch.isfinite(gradient).all().item()
    max_gradient = gradient.abs().max().item()
    mean_gradient = gradient.abs().mean().item()
    gradient_norm = gradient.norm().item()

    print("\n===== GRADIENT CHECK =====")
    print("Gradient exists:", gradient is not None)
    print("All gradients finite:", finite)
    print("Maximum absolute gradient:", max_gradient)
    print("Mean absolute gradient:", mean_gradient)
    print("Gradient L2 norm:", gradient_norm)

    trainable_parameters = sum(
        p.requires_grad for p in model.parameters()
    )

    print("Trainable model parameters:", trainable_parameters)

    if not finite:
        raise RuntimeError("Gradient contains NaN or Inf.")

    if max_gradient == 0:
        raise RuntimeError("Gradient is zero.")

    if trainable_parameters != 0:
        raise RuntimeError("Model parameters were not fully frozen.")

    print("\nGRADIENT SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
