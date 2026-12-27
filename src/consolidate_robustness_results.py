from pathlib import Path

import numpy as np
import pandas as pd

CORRUPTION_FILE = "results/rate_matching/rate_matched_benchmark.csv"
FGSM_FILE = "results/adversarial/fgsm_rate_matched_050.csv"
PGD_FILE = "results/adversarial/pgd_rate_matched_050.csv"

OUTPUT_DIR = Path("results/consolidated")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_BPP = 0.50
EXPECTED_IMAGES = 24
EXPECTED_CODECS = {"learned", "jpeg", "jpeg2000"}


def validate_common(df, name):
    assert df["image"].nunique() == EXPECTED_IMAGES, (
        f"{name}: unexpected image count"
    )
    assert set(df["codec"].unique()) == EXPECTED_CODECS, (
        f"{name}: unexpected codecs"
    )
    assert np.isfinite(df["bpp"]).all(), f"{name}: invalid BPP"
    assert np.isfinite(df["psnr_vs_clean"]).all(), (
        f"{name}: invalid PSNR"
    )


def load_corruption_results():
    df = pd.read_csv(CORRUPTION_FILE)
    df = df[np.isclose(df["target_bpp"], TARGET_BPP)].copy()

    validate_common(df, "Corruption")

    keys = ["image", "codec"]
    clean = df[df["corruption"] == "clean"].copy()
    corrupted = df[df["corruption"] != "clean"].copy()

    assert len(clean) == EXPECTED_IMAGES * len(EXPECTED_CODECS)
    assert not clean.duplicated(keys).any()

    baseline = clean[
        keys + ["bpp", "psnr_vs_clean"]
    ].rename(columns={
        "bpp": "baseline_bpp",
        "psnr_vs_clean": "clean_baseline_psnr",
    })

    result = corrupted.merge(
        baseline,
        on=keys,
        how="left",
        validate="many_to_one",
    )
    # Use the clean baseline BPP explicitly.
    result["clean_bpp"] = result["baseline_bpp"]
    result.drop(columns=["baseline_bpp"], inplace=True)

    assert result["clean_baseline_psnr"].notna().all()

    result["condition_type"] = "corruption"
    result["perturbation"] = result["corruption"]
    result["level"] = result["severity"].astype(float)
    result["level_label"] = result["severity"].map(
        lambda x: f"severity_{int(x)}"
    )

    return result[
        keys + [
            "condition_type", "perturbation", "level", "level_label",
            "severity", "bpp", "clean_bpp",
            "clean_baseline_psnr", "psnr_vs_clean",
        ]
    ].rename(columns={"psnr_vs_clean": "condition_psnr"})


def load_adversarial_results(path, attack_name):
    df = pd.read_csv(path)
    df = df[np.isclose(df["target_bpp"], TARGET_BPP)].copy()

    validate_common(df, attack_name)

    keys = ["image", "codec", "epsilon"]

    clean = df[df["condition"] == "clean"].copy()
    adversarial = df[df["condition"] == "adversarial"].copy()

    assert len(clean) == EXPECTED_IMAGES * len(EXPECTED_CODECS) * 3
    assert len(adversarial) == EXPECTED_IMAGES * len(EXPECTED_CODECS) * 3
    assert not clean.duplicated(keys).any()
    assert not adversarial.duplicated(keys).any()

    baseline = clean[
        keys + ["bpp", "psnr_vs_clean"]
    ].rename(columns={
        "bpp": "clean_bpp",
        "psnr_vs_clean": "clean_baseline_psnr",
    })

    result = adversarial.merge(
        baseline,
        on=keys,
        how="left",
        validate="many_to_one",
    )

    assert result["clean_baseline_psnr"].notna().all()

    result["condition_type"] = "adversarial"
    result["perturbation"] = attack_name
    result["level"] = result["epsilon"].astype(float)
    result["level_label"] = result["epsilon"].map(
        lambda x: f"{int(round(x * 255))}/255"
    )
    result["severity"] = np.nan

    return result[
        ["image", "codec", "condition_type", "perturbation",
         "level", "level_label", "severity", "bpp", "clean_bpp",
         "clean_baseline_psnr", "psnr_vs_clean"]
    ].rename(columns={"psnr_vs_clean": "condition_psnr"})


# Load all three experiment tracks.
corruption = load_corruption_results()
fgsm = load_adversarial_results(FGSM_FILE, "FGSM")
pgd = load_adversarial_results(PGD_FILE, "PGD")

# Combine row-level results.
combined = pd.concat(
    [corruption, fgsm, pgd],
    ignore_index=True,
)

# Positive degradation means the perturbed reconstruction
# has lower PSNR than the corresponding clean reconstruction.
combined["psnr_degradation_db"] = (
    combined["clean_baseline_psnr"] - combined["condition_psnr"]
)

combined["bpp_change_percent"] = np.where(
    combined["clean_bpp"] > 0,
    (combined["bpp"] - combined["clean_bpp"])
    / combined["clean_bpp"] * 100,
    np.nan,
)

assert len(combined) == 1512, (
    f"Expected 1512 condition records, got {len(combined)}"
)
assert combined["psnr_degradation_db"].notna().all()
assert combined["bpp_change_percent"].notna().all()

# Save row-level data.
row_path = OUTPUT_DIR / "consolidated_robustness_results.csv"
combined.to_csv(row_path, index=False)

# Aggregate by experiment type, perturbation level, and codec.
summary = (
    combined.groupby(
        ["condition_type", "perturbation", "level", "level_label", "codec"],
        as_index=False,
    )
    .agg(
        n_images=("image", "nunique"),
        mean_psnr_degradation_db=("psnr_degradation_db", "mean"),
        std_psnr_degradation_db=("psnr_degradation_db", "std"),
        median_psnr_degradation_db=("psnr_degradation_db", "median"),
        mean_bpp=("bpp", "mean"),
        mean_clean_bpp=("clean_bpp", "mean"),
        mean_bpp_change_percent=("bpp_change_percent", "mean"),
    )
)

assert summary["n_images"].eq(EXPECTED_IMAGES).all()

summary_path = OUTPUT_DIR / "consolidated_robustness_summary.csv"
summary.to_csv(summary_path, index=False)

print("\nCONSOLIDATION COMPLETED")
print("=" * 75)
print("Row-level records:", len(combined))
print("Corruption records:", len(corruption))
print("FGSM records:", len(fgsm))
print("PGD records:", len(pgd))
print("Summary groups:", len(summary))

print("\nMean PSNR degradation by experiment:")
print(
    summary[
        [
            "condition_type", "perturbation", "level_label",
            "codec", "n_images", "mean_psnr_degradation_db",
            "mean_bpp_change_percent",
        ]
    ].to_string(index=False)
)

print(f"\nSaved: {row_path}")
print(f"Saved: {summary_path}")
