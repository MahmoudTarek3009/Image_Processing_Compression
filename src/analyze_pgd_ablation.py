from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "results" / "ablation"
OUTPUT_DIR = INPUT_DIR
FIGURE_DIR = ROOT / "results" / "figures"

ITERATIONS = [1, 5, 10]
EXPECTED_IMAGES = 24
EXPECTED_ROWS = 144
EPSILON = 4 / 255

all_results = []
paired_results = []

for iteration in ITERATIONS:
    path = INPUT_DIR / f"pgd_iterations_{iteration}.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    assert len(df) == EXPECTED_ROWS, (
        f"{path.name}: expected {EXPECTED_ROWS} rows, got {len(df)}"
    )

    assert df["image"].nunique() == EXPECTED_IMAGES
    assert set(df["codec"]) == {"learned", "jpeg", "jpeg2000"}
    assert set(df["condition"]) == {"clean", "adversarial"}
    assert np.allclose(df["epsilon"], EPSILON)

    for codec in ["learned", "jpeg", "jpeg2000"]:
        subset = df[df["codec"] == codec]

        clean = (
            subset[subset["condition"] == "clean"]
            .set_index("image")
            .sort_index()
        )

        adv = (
            subset[subset["condition"] == "adversarial"]
            .set_index("image")
            .sort_index()
        )

        assert len(clean) == EXPECTED_IMAGES
        assert len(adv) == EXPECTED_IMAGES
        assert clean.index.equals(adv.index)

        paired = pd.DataFrame(index=clean.index)
        paired["image"] = paired.index
        paired["iterations"] = iteration
        paired["codec"] = codec

        paired["psnr_degradation_db"] = (
            clean["psnr_vs_clean"] - adv["psnr_vs_clean"]
        )

        paired["bpp_change_percent"] = (
            (adv["bpp"] - clean["bpp"]) / clean["bpp"] * 100
        )

        paired_results.append(paired.reset_index(drop=True))

        all_results.append({
            "iterations": iteration,
            "codec": codec,
            "n_images": len(paired),
            "mean_psnr_degradation_db":
                paired["psnr_degradation_db"].mean(),
            "std_psnr_degradation_db":
                paired["psnr_degradation_db"].std(ddof=1),
            "median_psnr_degradation_db":
                paired["psnr_degradation_db"].median(),
            "mean_bpp_change_percent":
                paired["bpp_change_percent"].mean(),
            "std_bpp_change_percent":
                paired["bpp_change_percent"].std(ddof=1),
        })

summary = pd.DataFrame(all_results)
paired_df = pd.concat(paired_results, ignore_index=True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

summary_path = OUTPUT_DIR / "pgd_ablation_summary.csv"
paired_path = OUTPUT_DIR / "pgd_ablation_per_image.csv"

summary.to_csv(summary_path, index=False)
paired_df.to_csv(paired_path, index=False)

print("\n========== ABLATION SUMMARY ==========")
print(summary.round(4).to_string(index=False))

print("\n========== LEARNED CODEC: ITERATION EFFECT ==========")
learned = summary[summary["codec"] == "learned"].sort_values("iterations")
print(learned.round(4).to_string(index=False))

# Plot mean PSNR degradation for each codec.
fig, ax = plt.subplots(figsize=(8, 5))

for codec in ["learned", "jpeg", "jpeg2000"]:
    data = summary[summary["codec"] == codec].sort_values("iterations")
    ax.plot(
        data["iterations"],
        data["mean_psnr_degradation_db"],
        marker="o",
        label=codec,
    )

ax.set_xlabel("PGD iterations")
ax.set_ylabel("Mean PSNR degradation (dB)")
ax.set_title("PGD Iteration Ablation — Epsilon = 4/255")
ax.set_xticks(ITERATIONS)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()

figure_path = FIGURE_DIR / "pgd_iteration_ablation.png"
fig.savefig(figure_path, dpi=300, bbox_inches="tight")
plt.close(fig)

# Final structural and numerical validation.
assert len(summary) == 9
assert len(paired_df) == 216
assert np.isfinite(
    summary.select_dtypes(include=[np.number]).to_numpy()
).all()

print("\nVALIDATION PASSED")
print("Input CSVs: 3")
print("Total input records:", 3 * EXPECTED_ROWS)
print("Summary groups:", len(summary))
print("Paired image-level records:", len(paired_df))
print("Summary:", summary_path)
print("Per-image results:", paired_path)
print("Figure:", figure_path)
