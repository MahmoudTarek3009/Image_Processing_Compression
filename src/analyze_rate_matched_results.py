from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT / "results/rate_matching/rate_matched_benchmark.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results/rate_matching/analysis"
FIGURES_DIR = OUTPUT_DIR / "figures"

CODEC_ORDER = ["learned", "jpeg", "jpeg2000"]
TARGET_BITRATES = [0.50, 0.75, 1.00, 1.25]
SEVERITIES = [1, 2, 3, 4, 5]

CORRUPTIONS = [
    "gaussian_noise",
    "defocus_blur",
    "elastic_transform",
]

METRICS = {
    "bpp": {
        "title": "Average Bits Per Pixel",
        "ylabel": "Bits per pixel (BPP)",
        "filename": "average_bpp.png",
    },
    "rate_ratio": {
        "title": "Bitrate Ratio Relative to Clean Input",
        "ylabel": "Corrupted BPP / Clean BPP",
        "filename": "rate_ratio.png",
    },
    "psnr_vs_codec_input": {
        "title": "PSNR Against the Codec Input",
        "ylabel": "PSNR (dB)",
        "filename": "psnr_vs_codec_input.png",
    },
    "psnr_vs_clean": {
        "title": "PSNR Against the Original Clean Image",
        "ylabel": "PSNR (dB)",
        "filename": "psnr_vs_clean.png",
    },
}

NUMERIC_COLUMNS = [
    "target_bpp",
    "severity",
    "setting",
    "bpp",
    "psnr_vs_codec_input",
    "psnr_vs_clean",
    "corruption_psnr",
    "clean_bpp",
    "rate_ratio",
]


def load_results():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Benchmark results not found: {INPUT_FILE}"
        )

    print("Loading rate-matched benchmark results...")
    df = pd.read_csv(INPUT_FILE)

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # All metrics except corruption_psnr must be present.
    required_columns = [
        column for column in NUMERIC_COLUMNS
        if column != "corruption_psnr"
    ]

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Missing or non-numeric values found in required metrics."
        )

    # corruption_psnr is intentionally undefined for clean rows.
    clean_mask = df["corruption"] == "clean"
    corrupted_mask = ~clean_mask

    if df.loc[clean_mask, "corruption_psnr"].notna().any():
        raise ValueError(
            "Clean rows should not contain corruption_psnr."
        )

    if df.loc[corrupted_mask, "corruption_psnr"].isna().any():
        raise ValueError(
            "Corrupted rows must contain corruption_psnr."
        )

    if not np.isfinite(df[required_columns].to_numpy()).all():
        raise ValueError("Infinite values found in required metrics.")

    if not np.isfinite(
        df.loc[corrupted_mask, "corruption_psnr"].to_numpy()
    ).all():
        raise ValueError("Invalid corruption_psnr values found.")

    print(f"Loaded {len(df)} records.")
    return df


def validate_results(df):
    expected_rows = 24 * len(TARGET_BITRATES) * 16 * len(CODEC_ORDER)

    if len(df) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows, found {len(df)}."
        )

    if df["image"].nunique() != 24:
        raise ValueError("Expected exactly 24 Kodak images.")

    if set(df["codec"].unique()) != set(CODEC_ORDER):
        raise ValueError("Unexpected codec set.")

    if set(df["target_bpp"].unique()) != set(TARGET_BITRATES):
        raise ValueError("Unexpected target bitrate values.")

    expected_corruptions = {"clean", *CORRUPTIONS}
    if set(df["corruption"].unique()) != expected_corruptions:
        raise ValueError("Unexpected corruption conditions.")

    key = [
        "image",
        "target_bpp",
        "corruption",
        "severity",
        "codec",
    ]

    if df.duplicated(key).any():
        raise ValueError("Duplicate benchmark evaluations found.")

    if (df["bpp"] <= 0).any() or (df["clean_bpp"] <= 0).any():
        raise ValueError("Non-positive bitrate values found.")

    clean = df[df["corruption"] == "clean"]

    if len(clean) != 24 * len(TARGET_BITRATES) * len(CODEC_ORDER):
        raise ValueError("Unexpected number of clean evaluations.")

    if not np.allclose(clean["rate_ratio"], 1.0):
        raise ValueError("Clean evaluation rate ratios must equal 1.")

    # Check that every image/target/codec uses one fixed setting.
    setting_counts = (
        df.groupby(["image", "target_bpp", "codec"])["setting"]
        .nunique()
    )

    if setting_counts.max() != 1:
        raise ValueError("Codec settings change across corruption conditions.")

    print("Dataset validation passed.")


def save_aggregate_summaries(df):
    # Summarize how closely each codec matched the target bitrate.
    rate_matching = df[df["corruption"] == "clean"].copy()

    rate_matching["absolute_error_pct"] = (
        (rate_matching["bpp"] - rate_matching["target_bpp"]).abs()
        / rate_matching["target_bpp"]
        * 100
    )

    rate_matching_summary = (
        rate_matching
        .groupby(["target_bpp", "codec"], as_index=False)
        .agg(
            selections=("image", "count"),
            mean_actual_bpp=("bpp", "mean"),
            mean_abs_error_pct=("absolute_error_pct", "mean"),
            max_error_pct=("absolute_error_pct", "max"),
            min_error_pct=("absolute_error_pct", "min"),
        )
    )

    rate_matching_summary.to_csv(
        OUTPUT_DIR / "rate_matching_summary.csv",
        index=False,
    )

    print("\nRate-matching summary:")
    print(rate_matching_summary.to_string(index=False))


def create_figures(df):
    corrupted = df[df["corruption"] != "clean"].copy()

    for metric, settings in METRICS.items():
        # Four rows = four target bitrates.
        # Three columns = three corruption types.
        fig, axes = plt.subplots(
            len(TARGET_BITRATES),
            len(CORRUPTIONS),
            figsize=(18, 18),
            sharex=True,
        )

        for row_index, target in enumerate(TARGET_BITRATES):
            for col_index, corruption in enumerate(CORRUPTIONS):
                ax = axes[row_index, col_index]

                subset = corrupted[
                    (corrupted["target_bpp"] == target)
                    & (corrupted["corruption"] == corruption)
                ]

                for codec in CODEC_ORDER:
                    codec_data = (
                        subset[subset["codec"] == codec]
                        .groupby("severity")[metric]
                        .agg(["mean", "std"])
                        .reindex(SEVERITIES)
                    )

                    ax.errorbar(
                        codec_data.index,
                        codec_data["mean"],
                        yerr=codec_data["std"],
                        marker="o",
                        capsize=3,
                        linewidth=1.8,
                        label=codec,
                    )

                ax.set_title(
                    f"Target {target:.2f} BPP — "
                    f"{corruption.replace('_', ' ').title()}"
                )
                ax.set_xticks(SEVERITIES)
                ax.set_xlabel("Corruption Severity")
                ax.grid(True, alpha=0.3)

                if col_index == 0:
                    ax.set_ylabel(settings["ylabel"])

                if row_index == 0 and col_index == 0:
                    ax.legend(title="Codec")

        fig.suptitle(settings["title"], fontsize=16)
        fig.tight_layout(rect=[0, 0, 1, 0.98])

        output_path = FIGURES_DIR / settings["filename"]
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved figure: {output_path.relative_to(PROJECT_ROOT)}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_results()
    validate_results(df)

    save_aggregate_summaries(df)
    create_figures(df)

    print("\nRate-matched analysis completed successfully.")
    print(f"CSV summaries: {OUTPUT_DIR.relative_to(PROJECT_ROOT)}")
    print(f"Figures: {FIGURES_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
