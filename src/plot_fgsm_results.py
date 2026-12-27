from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

INPUT = Path("results/adversarial/fgsm_paired_comparison.csv")
OUTPUT_DIR = Path("results/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

# Aggregate across the 24 images.
summary = df.groupby(["codec", "epsilon"]).agg(
    mean_psnr_degradation=("psnr_degradation_db", "mean"),
    std_psnr_degradation=("psnr_degradation_db", "std"),
    mean_bpp_change_percent=("bpp_change_percent", "mean"),
    mean_mse_increase=("mse_increase", "mean"),
).reset_index()

summary["epsilon_label"] = summary["epsilon"].map({
    1 / 255: "1/255",
    2 / 255: "2/255",
    4 / 255: "4/255",
})

codec_order = ["learned", "jpeg", "jpeg2000"]

# Figure 1: PSNR degradation.
fig, ax = plt.subplots(figsize=(9, 5.5))

for codec in codec_order:
    data = summary[summary["codec"] == codec].sort_values("epsilon")

    ax.errorbar(
        data["epsilon_label"],
        data["mean_psnr_degradation"],
        yerr=data["std_psnr_degradation"],
        marker="o",
        capsize=4,
        label=codec,
    )

ax.set_title("FGSM Impact on Reconstruction Quality")
ax.set_xlabel("Perturbation Budget (epsilon)")
ax.set_ylabel("Mean PSNR Degradation (dB)")
ax.grid(True, alpha=0.3)
ax.legend(title="Codec")
fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "fgsm_psnr_degradation.png",
    dpi=300,
)
plt.close(fig)

# Figure 2: Percentage BPP change.
fig, ax = plt.subplots(figsize=(9, 5.5))

for codec in codec_order:
    data = summary[summary["codec"] == codec].sort_values("epsilon")

    ax.plot(
        data["epsilon_label"],
        data["mean_bpp_change_percent"],
        marker="o",
        label=codec,
    )

ax.axhline(0, linewidth=1)
ax.set_title("FGSM Impact on Actual Bitrate")
ax.set_xlabel("Perturbation Budget (epsilon)")
ax.set_ylabel("Mean BPP Change (%)")
ax.grid(True, alpha=0.3)
ax.legend(title="Codec")
fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "fgsm_bpp_change.png",
    dpi=300,
)
plt.close(fig)

# Figure 3: MSE increase.
fig, ax = plt.subplots(figsize=(9, 5.5))

for codec in codec_order:
    data = summary[summary["codec"] == codec].sort_values("epsilon")

    ax.plot(
        data["epsilon_label"],
        data["mean_mse_increase"],
        marker="o",
        label=codec,
    )

ax.set_title("FGSM Impact on Reconstruction MSE")
ax.set_xlabel("Perturbation Budget (epsilon)")
ax.set_ylabel("Mean MSE Increase")
ax.grid(True, alpha=0.3)
ax.legend(title="Codec")
fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "fgsm_mse_increase.png",
    dpi=300,
)
plt.close(fig)

print("FGSM figures generated successfully:")
for filename in [
    "fgsm_psnr_degradation.png",
    "fgsm_bpp_change.png",
    "fgsm_mse_increase.png",
]:
    print(OUTPUT_DIR / filename)





