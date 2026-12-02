
import io
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from compressai.zoo import bmshj2018_hyperprior
from imagecorruptions import corrupt
from PIL import Image, ImageDraw

from seed import set_seed


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "kodak"
OUTPUT_DIR = ROOT / "results" / "visual_examples"

SEED = 42
QUALITY = 3
JPEG_QUALITY = 50

EXAMPLES = {
    "gaussian_noise": ("kodim07", 5),
    "defocus_blur": ("kodim16", 5),
    "elastic_transform": ("kodim20", 5),
}


def calculate_psnr(original, reconstructed):
    mse = np.mean(
        (original.astype(np.float64) -
         reconstructed.astype(np.float64)) ** 2
    )
    if mse == 0:
        return float("inf")
    return 10 * np.log10(255 ** 2 / mse)


def compress_learned(model, img):
    x = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255
    x = x.unsqueeze(0)

    height, width = x.shape[2:]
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

    x_hat = output["x_hat"].clamp(0, 1)[:, :, :height, :width]

    decoded = (
        x_hat[0].permute(1, 2, 0).numpy() * 255
    ).round().astype(np.uint8)

    n_bytes = sum(
        len(stream)
        for strings in encoded["strings"]
        for stream in strings
    )

    bpp = n_bytes * 8 / (height * width)
    return decoded, bpp


def compress_pil(img, file_format, **options):
    buffer = io.BytesIO()
    Image.fromarray(img).save(
        buffer,
        format=file_format,
        **options,
    )

    n_bytes = buffer.tell()
    buffer.seek(0)

    decoded = np.array(
        Image.open(buffer).convert("RGB")
    )

    height, width = img.shape[:2]
    bpp = n_bytes * 8 / (height * width)

    return decoded, bpp


def create_comparison_panel(images, labels, output_path):
    image_height, image_width = images[0].shape[:2]

    label_height = 65
    panel = Image.new(
        "RGB",
        (image_width * len(images), image_height + label_height),
        "white",
    )

    draw = ImageDraw.Draw(panel)

    for index, (image, label) in enumerate(zip(images, labels)):
        x = index * image_width

        draw.text(
            (x + 10, 10),
            label,
            fill="black",
        )

        panel.paste(
            Image.fromarray(image),
            (x, label_height),
        )

    panel.save(output_path)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading learned compression model...")
    model = bmshj2018_hyperprior(
        quality=QUALITY,
        pretrained=True,
    ).eval()
    model.update(force=True)

    for corruption_name, (image_name, severity) in EXAMPLES.items():
        print(f"\nGenerating {corruption_name} example: {image_name}")

        clean = np.array(
            Image.open(
                DATA_DIR / f"{image_name}.png"
            ).convert("RGB")
        )

        set_seed(SEED)
        corrupted = corrupt(
            clean,
            corruption_name=corruption_name,
            severity=severity,
        )
        corrupted = np.uint8(np.clip(corrupted, 0, 255))

        results = {
            "learned": compress_learned(model, corrupted),
            "jpeg": compress_pil(
                corrupted,
                "JPEG",
                quality=JPEG_QUALITY,
            ),
            "jpeg2000": compress_pil(
                corrupted,
                "JPEG2000",
                quality_mode="rates",
                quality_layers=[24],
                irreversible=True,
            ),
        }

        images = [clean, corrupted]
        labels = ["Original clean", "Corrupted input"]

        print("Codec results:")

        for codec, (decoded, bpp) in results.items():
            psnr_input = calculate_psnr(corrupted, decoded)
            psnr_clean = calculate_psnr(clean, decoded)

            images.append(decoded)
            labels.append(
                f"{codec}\n"
                f"BPP: {bpp:.3f}\n"
                f"PSNR: {psnr_input:.2f} dB"
            )

            print(
                f"{codec:10} | "
                f"BPP: {bpp:.3f} | "
                f"PSNR input: {psnr_input:.2f} dB | "
                f"PSNR clean: {psnr_clean:.2f} dB"
            )

            # Save each full-resolution reconstruction.
            Image.fromarray(decoded).save(
                OUTPUT_DIR /
                f"{image_name}_{corruption_name}_{codec}.png"
            )

        Image.fromarray(clean).save(
            OUTPUT_DIR / f"{image_name}_original.png"
        )
        Image.fromarray(corrupted).save(
            OUTPUT_DIR / f"{image_name}_{corruption_name}_corrupted.png"
        )

        panel_path = (
            OUTPUT_DIR /
            f"{image_name}_{corruption_name}_comparison.png"
        )

        create_comparison_panel(
            images,
            labels,
            panel_path,
        )

        print(f"Saved comparison: {panel_path.name}")

    print("\nAll visual examples generated successfully.")


if __name__ == "__main__":
    main()
