from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

CALIBRATION_FILE = Path("results/rate_matching/calibration_combined.csv")
OUTPUT_FILE = Path("results/rate_matching/selected_settings_extended.csv")

TARGET_BITRATES = [0.50, 0.75, 1.00, 1.25]

EXPECTED_CODECS = {"learned", "jpeg", "jpeg2000"}
EXPECTED_IMAGES = 24
EXPECTED_ROWS = EXPECTED_IMAGES * len(TARGET_BITRATES) * len(EXPECTED_CODECS)


# ---------------------------------------------------------
# Load and validate calibration data
# ---------------------------------------------------------

def load_calibration() -> pd.DataFrame:
    if not CALIBRATION_FILE.exists():
        raise FileNotFoundError(
            f"Calibration file not found: {CALIBRATION_FILE}"
        )

    df = pd.read_csv(CALIBRATION_FILE)

    required_columns = {
        "image",
        "codec",
        "setting",
        "bpp",
        "psnr",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Calibration CSV is missing columns: {sorted(missing_columns)}"
        )

    if df[list(required_columns)].isnull().any().any():
        raise ValueError("Calibration CSV contains missing required values.")

    if not np.isfinite(df["bpp"]).all() or (df["bpp"] <= 0).any():
        raise ValueError("Calibration CSV contains invalid BPP values.")

    if not np.isfinite(df["psnr"]).all():
        raise ValueError("Calibration CSV contains invalid PSNR values.")

    codecs = set(df["codec"].unique())

    if codecs != EXPECTED_CODECS:
        raise ValueError(
            f"Unexpected codecs. Expected {EXPECTED_CODECS}, found {codecs}"
        )

    image_count = df["image"].nunique()

    if image_count != EXPECTED_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_IMAGES} images, found {image_count}"
        )

    # Each image, codec, and setting must have one calibration record.
    duplicate_mask = df.duplicated(
        subset=["image", "codec", "setting"],
        keep=False,
    )

    if duplicate_mask.any():
        duplicates = df.loc[
            duplicate_mask, ["image", "codec", "setting"]
        ]
        raise ValueError(
            "Duplicate calibration combinations found:\n"
            f"{duplicates.to_string(index=False)}"
        )

    print("Calibration data loaded successfully.")
    print(f"Images: {image_count}")
    print(f"Codecs: {sorted(codecs)}")
    print(f"Calibration records: {len(df)}")

    return df


# ---------------------------------------------------------
# Select the closest setting for each image and target
# ---------------------------------------------------------

def select_settings(df: pd.DataFrame) -> pd.DataFrame:
    selections = []

    for image in sorted(df["image"].unique()):
        image_data = df[df["image"] == image]

        for codec in sorted(EXPECTED_CODECS):
            codec_data = image_data[image_data["codec"] == codec]

            if codec_data.empty:
                raise ValueError(
                    f"Missing calibration data for {image}, {codec}"
                )

            for target_bpp in TARGET_BITRATES:
                candidates = codec_data.copy()

                candidates["relative_error"] = (
                    (candidates["bpp"] - target_bpp).abs() / target_bpp
                )

                # Primary criterion: lowest relative BPP error.
                # Tie-breaker: highest PSNR.
                # Final tie-breaker: deterministic setting order.
                candidates["_setting_sort"] = (
                    candidates["setting"].astype(str)
                )

                candidates = candidates.sort_values(
                    by=[
                        "relative_error",
                        "psnr",
                        "_setting_sort",
                    ],
                    ascending=[True, False, True],
                    kind="stable",
                )

                best = candidates.iloc[0]

                selections.append({
                    "image": image,
                    "target_bpp": target_bpp,
                    "codec": codec,
                    "setting": best["setting"],
                    "clean_bpp": best["bpp"],
                    "clean_psnr": best["psnr"],
                    "rate_error_pct": best["relative_error"] * 100,
                })

    result = pd.DataFrame(selections)

    return result


# ---------------------------------------------------------
# Validate selected settings
# ---------------------------------------------------------

def validate_selections(
    calibration: pd.DataFrame,
    selected: pd.DataFrame,
) -> None:

    if len(selected) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} selections, found {len(selected)}"
        )

    if selected.duplicated(
        subset=["image", "target_bpp", "codec"]
    ).any():
        raise ValueError("Duplicate image/target/codec selections found.")

    # Every image must have 12 selections.
    per_image = selected.groupby("image").size()

    if not (per_image == 12).all():
        raise ValueError("Some images do not have exactly 12 selections.")

    # Every target/codec combination must have 24 selections.
    per_target_codec = selected.groupby(
        ["target_bpp", "codec"]
    ).size()

    if not (per_target_codec == EXPECTED_IMAGES).all():
        raise ValueError(
            "Some target/codec combinations do not have 24 selections."
        )

    expected_combinations = {
        (image, target, codec)
        for image in calibration["image"].unique()
        for target in TARGET_BITRATES
        for codec in EXPECTED_CODECS
    }

    actual_combinations = set(
        zip(
            selected["image"],
            selected["target_bpp"],
            selected["codec"],
        )
    )

    if actual_combinations != expected_combinations:
        raise ValueError("Missing or unexpected selection combinations.")

    # Independently verify that every selected setting has the minimum
    # relative BPP error among that image's calibration candidates.
    for row in selected.itertuples(index=False):
        candidates = calibration[
            (calibration["image"] == row.image)
            & (calibration["codec"] == row.codec)
        ]

        errors = (
            (candidates["bpp"] - row.target_bpp).abs()
            / row.target_bpp
        )

        minimum_error = errors.min()

        if not np.isclose(
            row.rate_error_pct / 100,
            minimum_error,
            rtol=1e-9,
            atol=1e-12,
        ):
            raise ValueError(
                f"Selection is not optimal for {row.image}, "
                f"{row.codec}, target {row.target_bpp}"
            )

    print("\nAll selection validations passed.")


# ---------------------------------------------------------
# Print summary and save
# ---------------------------------------------------------

def print_summary(selected: pd.DataFrame) -> None:
    summary = (
        selected.groupby(["target_bpp", "codec"])
        .agg(
            selections=("image", "count"),
            mean_actual_bpp=("clean_bpp", "mean"),
            mean_abs_error_pct=("rate_error_pct", "mean"),
            min_error_pct=("rate_error_pct", "min"),
            max_error_pct=("rate_error_pct", "max"),
        )
        .reset_index()
    )

    print("\nRate-matching selection summary:")
    print(
        summary.to_string(
            index=False,
            formatters={
                "mean_actual_bpp": "{:.4f}".format,
                "mean_abs_error_pct": "{:.2f}".format,
                "min_error_pct": "{:.2f}".format,
                "max_error_pct": "{:.2f}".format,
            },
        )
    )


def main() -> None:
    calibration = load_calibration()

    selected = select_settings(calibration)

    validate_selections(calibration, selected)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(OUTPUT_FILE, index=False)

    print_summary(selected)

    print(f"\nSaved selected settings to: {OUTPUT_FILE}")
    print(f"Total selections: {len(selected)}")


if __name__ == "__main__":
    main()
