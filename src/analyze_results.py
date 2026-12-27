from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "results/benchmark/full_benchmark.csv"

OUTPUT_DIR = PROJECT_ROOT / "results/analysis"
FIGURES_DIR = PROJECT_ROOT / "results/figures"

CODEC_ORDER = ["learned", "jpeg", "jpeg2000"]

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
        "title": "Compression Rate Increase Relative to Clean Input",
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


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading benchmark results...")
    df = pd.read_csv(INPUT_FILE)

    # Convert metric columns to numeric values.
    numeric_columns = [
        "severity",
        "bpp",
        "psnr_vs_codec_input",
        "psnr_vs_clean",
        "corruption_psnr",
        "clean_bpp",
        "rate_ratio",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    print(f"Loaded {len(df)} experiment records.")

    # ---------------------------------------------------------
    # 1. Aggregate results across all 24 Kodak images.
    # ---------------------------------------------------------
    metrics_to_aggregate = [
        "bpp",
        "rate_ratio",
        "psnr_vs_codec_input",
        "psnr_vs_clean",
        "corruption_psnr",
    ]

    summary = (
        df.groupby(
            ["corruption", "severity", "codec"],
            as_index=False,
        )[metrics_to_aggregate]
        .agg(["mean", "std"])
    )

    summary.columns = [
        "_".join(str(part) for part in column if part)
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]

    summary.to_csv(
        OUTPUT_DIR / "summary_by_condition.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # 2. Save clean-image baseline results separately.
    # ---------------------------------------------------------
    clean_df = df[df["corruption"] == "clean"]

    clean_summary = (
        clean_df.groupby("codec")
        .agg(
            image_count=("image", "nunique"),
            mean_bpp=("bpp", "mean"),
            std_bpp=("bpp", "std"),
            mean_psnr=("psnr_vs_codec_input", "mean"),
            std_psnr=("psnr_vs_codec_input", "std"),
        )
        .reindex(CODEC_ORDER)
        .reset_index()
    )

    clean_summary.to_csv(
        OUTPUT_DIR / "clean_baseline_summary.csv",
        index=False,
    )

    print("\nClean baseline summary:")
    print(clean_summary.to_string(index=False))

    # ---------------------------------------------------------
    # 3. Create one figure per metric.
    #    Each figure contains one panel per corruption.
    # ---------------------------------------------------------
    corrupted_df = df[df["corruption"] != "clean"]

    for metric, settings in METRICS.items():
        fig, axes = plt.subplots(
            1,
            3,
            figsize=(18, 5),
            sharex=True,
        )

        for ax, corruption in zip(axes, CORRUPTIONS):
            subset = corrupted_df[
                corrupted_df["corruption"] == corruption
            ]

            for codec in CODEC_ORDER:
                codec_data = (
                    subset[subset["codec"] == codec]
                    .groupby("severity")[metric]
                    .agg(["mean", "std"])
                    .reindex([1, 2, 3, 4, 5])
                )

                ax.errorbar(
                    codec_data.index,
                    codec_data["mean"],
                    yerr=codec_data["std"],
                    marker="o",
                    capsize=4,
                    linewidth=2,
                    label=codec,
                )

            ax.set_title(corruption.replace("_", " ").title())
            ax.set_xlabel("Corruption Severity")
            ax.set_xticks([1, 2, 3, 4, 5])
            ax.grid(True, alpha=0.3)

        axes[0].set_ylabel(settings["ylabel"])
        axes[-1].legend(title="Codec")

        fig.suptitle(settings["title"], fontsize=14)
        fig.tight_layout()

        output_path = FIGURES_DIR / settings["filename"]
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved figure: {output_path.relative_to(PROJECT_ROOT)}")

    print("\nAnalysis completed successfully.")
    print(f"Summary files: {OUTPUT_DIR.relative_to(PROJECT_ROOT)}")
    print(f"Figures: {FIGURES_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()