import argparse
import csv
from pathlib import Path

import pandas as pd
from compressai.zoo import bmshj2018_hyperprior
from PIL import Image

from run_benchmark import (
    PROJECT_ROOT,
    DATA_DIR,
    CORRUPTIONS,
    ALL_SEVERITIES,
    SEED,
    calculate_psnr,
    compress_learned,
    compress_pil,
    generate_conditions,
)
from seed import set_seed


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SETTINGS_FILE = (
    PROJECT_ROOT
    / "results"
    / "rate_matching"
    / "selected_settings_extended.csv"
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "rate_matching"
    / "rate_matched_benchmark.csv"
)

TARGET_BITRATES = [0.50, 0.75, 1.00, 1.25]

EXPECTED_CODECS = {"learned", "jpeg", "jpeg2000"}

CSV_COLUMNS = [
    "image",
    "target_bpp",
    "corruption",
    "severity",
    "codec",
    "setting",
    "bpp",
    "psnr_vs_codec_input",
    "psnr_vs_clean",
    "corruption_psnr",
    "clean_bpp",
    "rate_ratio",
]


# --------------------------------------------------
# Load and validate selected settings
# --------------------------------------------------

def load_selected_settings(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Selected settings file not found: {path}"
        )

    df = pd.read_csv(path)

    required_columns = {
        "image",
        "target_bpp",
        "codec",
        "setting",
        "clean_bpp",
        "clean_psnr",
        "rate_error_pct",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Selected settings CSV is missing columns: {sorted(missing)}"
        )

    if df[list(required_columns)].isnull().any().any():
        raise ValueError("Selected settings contain missing values.")

    if len(df) != 288:
        raise ValueError(
            f"Expected 288 selected settings, found {len(df)}"
        )

    if df["image"].nunique() != 24:
        raise ValueError("Expected settings for exactly 24 images.")

    if set(df["codec"].unique()) != EXPECTED_CODECS:
        raise ValueError("Unexpected codec set in selected settings.")

    if set(df["target_bpp"].unique()) != set(TARGET_BITRATES):
        raise ValueError("Unexpected target bitrate values.")

    if df.duplicated(
        subset=["image", "target_bpp", "codec"]
    ).any():
        raise ValueError("Duplicate image/target/codec selections found.")

    expected = {
        (image, target, codec)
        for image in df["image"].unique()
        for target in TARGET_BITRATES
        for codec in EXPECTED_CODECS
    }

    actual = set(
        zip(df["image"], df["target_bpp"], df["codec"])
    )

    if actual != expected:
        raise ValueError("Selected settings have missing combinations.")

    df["setting"] = df["setting"].astype(int)

    settings = {}

    for row in df.itertuples(index=False):
        key = (row.image, float(row.target_bpp), row.codec)
        settings[key] = int(row.setting)

    print("Selected settings loaded and validated.")
    print(f"Selection records: {len(df)}")
    print(f"Images: {df['image'].nunique()}")
    print(f"Target bitrates: {TARGET_BITRATES}")
    print(f"Codecs: {sorted(EXPECTED_CODECS)}")

    return df, settings


# --------------------------------------------------
# Load learned models
# --------------------------------------------------

def load_learned_models(selected_df):
    qualities = sorted(
        selected_df[
            selected_df["codec"] == "learned"
        ]["setting"].unique()
    )

    models = {}

    print("\nLoading required learned models...")

    for quality in qualities:
        print(f"Loading learned model quality={quality}...")

        model = bmshj2018_hyperprior(
            quality=int(quality),
            pretrained=True,
        ).eval()

        model.update(force=True)

        models[int(quality)] = model

    print(f"Loaded {len(models)} unique learned models.")

    return models


# --------------------------------------------------
# Compression using selected settings
# --------------------------------------------------

def compress_with_selected_setting(
    codec,
    setting,
    image,
    models,
):
    if codec == "learned":
        model = models[int(setting)]

        return compress_learned(model, image)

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


# --------------------------------------------------
# Evaluate one image
# --------------------------------------------------

def evaluate_image(
    image_path,
    writer,
    settings,
    models,
    severities,
):
    image_name = image_path.stem

    print(f"\nProcessing {image_name}...")

    clean = Image.open(image_path).convert("RGB")
    clean = __import__("numpy").array(clean)

    # Generate each corruption only once per image.
    conditions = generate_conditions(clean, severities)

    for target_bpp in TARGET_BITRATES:

        print(f"\nTarget bitrate: {target_bpp:.2f} BPP")

        clean_bpp = {}

        for corruption_name, severity, image in conditions:

            if corruption_name == "clean":
                corruption_psnr = None
            else:
                corruption_psnr = calculate_psnr(clean, image)

            for codec in sorted(EXPECTED_CODECS):

                key = (image_name, target_bpp, codec)

                if key not in settings:
                    raise ValueError(
                        f"Missing setting for {key}"
                    )

                selected_setting = settings[key]

                decoded, bpp = compress_with_selected_setting(
                    codec,
                    selected_setting,
                    image,
                    models,
                )

                if corruption_name == "clean":
                    clean_bpp[codec] = bpp

                if codec not in clean_bpp:
                    raise RuntimeError(
                        f"Clean BPP not initialized for {codec}"
                    )

                ratio = bpp / clean_bpp[codec]

                psnr_input = calculate_psnr(image, decoded)
                psnr_clean = calculate_psnr(clean, decoded)

                row = {
                    "image": image_name,
                    "target_bpp": target_bpp,
                    "corruption": corruption_name,
                    "severity": severity,
                    "codec": codec,
                    "setting": selected_setting,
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
                    f"Target={target_bpp:.2f} | "
                    f"{corruption_name:18} | "
                    f"Severity {severity} | "
                    f"{codec:9} | "
                    f"setting={selected_setting} | "
                    f"BPP={bpp:.3f} | "
                    f"PSNR={psnr_input:.2f} | "
                    f"Ratio={ratio:.2f}"
                )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Per-image rate-matched compression robustness benchmark"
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
        "--settings",
        default=str(SETTINGS_FILE),
        help="Path to selected settings CSV",
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Path to output CSV",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing output file",
    )

    args = parser.parse_args()

    selected_path = Path(args.settings)
    output_path = Path(args.output)

    if not selected_path.is_absolute():
        selected_path = PROJECT_ROOT / selected_path

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}\n"
            "Choose another output path or use --overwrite."
        )

    selected_df, settings = load_selected_settings(selected_path)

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

    selected_images = set(selected_df["image"].unique())

    if not {path.stem for path in image_paths}.issubset(selected_images):
        raise ValueError(
            "Some requested images are missing selected settings."
        )

    set_seed(SEED)

    images_to_process = {path.stem for path in image_paths}

    selected_df_for_run = selected_df[
        selected_df["image"].isin(images_to_process)
    ].copy()

    models = load_learned_models(selected_df_for_run)
    total_conditions = (
        1 + len(CORRUPTIONS) * len(args.severities)
    )

    total_evaluations = (
        len(image_paths)
        * len(TARGET_BITRATES)
        * total_conditions
        * len(EXPECTED_CODECS)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("PER-IMAGE RATE-MATCHED ROBUSTNESS BENCHMARK")
    print("=" * 70)
    print(f"Images: {len(image_paths)}")
    print(f"Target bitrates: {TARGET_BITRATES}")
    print(f"Corruptions: {CORRUPTIONS}")
    print(f"Severities: {args.severities}")
    print(f"Seed: {SEED}")
    print(f"Total conditions per image: {total_conditions}")
    print(f"Total codec evaluations: {total_evaluations}")
    print(f"Output: {output_path}")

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
                image_path,
                writer,
                settings,
                models,
                args.severities,
            )

            csv_file.flush()

    print("\n" + "=" * 70)
    print("RATE-MATCHED BENCHMARK COMPLETED SUCCESSFULLY")
    print(f"Results saved to: {output_path}")
    print(f"Total evaluations: {total_evaluations}")
    print("=" * 70)


if __name__ == "__main__":
    main()
