from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("results/adversarial")

FGSM_FILE = BASE / "fgsm_rate_matched_050.csv"
PGD_FILE = BASE / "pgd_rate_matched_050.csv"

PAIRED_OUTPUT = BASE / "fgsm_pgd_paired_comparison.csv"
SUMMARY_OUTPUT = BASE / "fgsm_pgd_summary.csv"

KEYS = ["image", "epsilon", "codec"]
METRICS = ["bpp", "psnr_vs_clean", "mse_vs_clean"]


def load_and_pair(path, expected_attack):
    df = pd.read_csv(path)

    assert len(df) == 432, f"Unexpected record count: {len(df)}"
    assert set(df["attack"]) == {expected_attack}
    assert df["image"].nunique() == 24
    assert df["codec"].nunique() == 3
    assert df["epsilon"].nunique() == 3
    assert df["condition"].nunique() == 2

    paired = df.pivot(
        index=KEYS,
        columns="condition",
        values=METRICS,
    ).reset_index()

    paired.columns = [
        "_".join(str(part) for part in col if part)
        if isinstance(col, tuple) else col
        for col in paired.columns
    ]

    paired["psnr_degradation_db"] = (
        paired["psnr_vs_clean_clean"]
        - paired["psnr_vs_clean_adversarial"]
    )

    paired["bpp_change"] = (
        paired["bpp_adversarial"]
        - paired["bpp_clean"]
    )

    paired["bpp_change_percent"] = (
        paired["bpp_change"]
        / paired["bpp_clean"] * 100
    )

    paired["mse_increase"] = (
        paired["mse_vs_clean_adversarial"]
        - paired["mse_vs_clean_clean"]
    )

    paired["attack"] = expected_attack

    assert len(paired) == 216
    assert not paired.isnull().any().any()

    return paired


# Load and pair each attack independently.
fgsm = load_and_pair(FGSM_FILE, "FGSM")
pgd = load_and_pair(PGD_FILE, "PGD")

# Match the two attacks on the exact same image, epsilon and codec.
comparison = fgsm.merge(
    pgd,
    on=KEYS,
    suffixes=("_fgsm", "_pgd"),
    validate="one_to_one",
)

assert len(comparison) == 216

# Positive PSNR degradation difference means PGD is more damaging.
comparison["pgd_minus_fgsm_psnr_degradation"] = (
    comparison["psnr_degradation_db_pgd"]
    - comparison["psnr_degradation_db_fgsm"]
)

comparison["pgd_minus_fgsm_bpp_change"] = (
    comparison["bpp_change_pgd"]
    - comparison["bpp_change_fgsm"]
)

comparison["pgd_minus_fgsm_mse_increase"] = (
    comparison["mse_increase_pgd"]
    - comparison["mse_increase_fgsm"]
)

comparison["pgd_more_degrading"] = (
    comparison["pgd_minus_fgsm_psnr_degradation"] > 0
)

# Save image-level paired comparison.
comparison.to_csv(PAIRED_OUTPUT, index=False)

# Aggregate across all 24 images.
summary = comparison.groupby(
    ["codec", "epsilon"]
).agg(
    fgsm_mean_psnr_degradation=(
        "psnr_degradation_db_fgsm", "mean"
    ),
    pgd_mean_psnr_degradation=(
        "psnr_degradation_db_pgd", "mean"
    ),
    fgsm_std_psnr_degradation=(
        "psnr_degradation_db_fgsm", "std"
    ),
    pgd_std_psnr_degradation=(
        "psnr_degradation_db_pgd", "std"
    ),
    mean_pgd_minus_fgsm_degradation=(
        "pgd_minus_fgsm_psnr_degradation", "mean"
    ),
    fgsm_mean_bpp_change_percent=(
        "bpp_change_percent_fgsm", "mean"
    ),
    pgd_mean_bpp_change_percent=(
        "bpp_change_percent_pgd", "mean"
    ),
    mean_pgd_minus_fgsm_mse=(
        "pgd_minus_fgsm_mse_increase", "mean"
    ),
    fraction_pgd_more_degrading=(
        "pgd_more_degrading", "mean"
    ),
).reset_index()

summary["fraction_pgd_more_degrading"] *= 100

summary.to_csv(SUMMARY_OUTPUT, index=False)

# Final validation.
numeric = comparison.select_dtypes(include="number")
assert np.isfinite(numeric.to_numpy()).all()

print("\n========== FULL FGSM VS PGD COMPARISON ==========")
print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}",
    )
)

print("\nImage-level comparison records:", len(comparison))
print("Summary rows:", len(summary))
print("Saved paired comparison:", PAIRED_OUTPUT)
print("Saved summary:", SUMMARY_OUTPUT)

print("\nFULL FGSM VS PGD ANALYSIS PASSED")
