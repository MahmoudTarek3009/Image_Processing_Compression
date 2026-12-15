from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

INPUT = "results/consolidated/consolidated_robustness_summary.csv"
OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

codecs = ["learned", "jpeg", "jpeg2000"]
codec_labels = {
    "learned": "Learned",
    "jpeg": "JPEG",
    "jpeg2000": "JPEG2000",
}

# --------------------------------------------------
# 1. Corruption PSNR degradation
# --------------------------------------------------
corruptions = [
    "gaussian_noise",
    "defocus_blur",
    "elastic_transform",
]

fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)

for ax, corruption in zip(axes, corruptions):
    subset = df[
        (df["condition_type"] == "corruption")
        & (df["perturbation"] == corruption)
    ]

    for codec in codecs:
        data = subset[subset["codec"] == codec].sort_values("level")
        ax.errorbar(
            data["level"],
            data["mean_psnr_degradation_db"],
            yerr=data["std_psnr_degradation_db"],
            marker="o",
            capsize=3,
            label=codec_labels[codec],
        )

    ax.set_title(corruption.replace("_", " ").title())
    ax.set_xlabel("Corruption severity")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Mean PSNR degradation (dB)")
axes[-1].legend()
fig.suptitle("Codec Robustness Under Image Corruptions")
fig.tight_layout()
fig.savefig(OUT / "corruption_robustness_psnr.png", dpi=300)
plt.close(fig)

# --------------------------------------------------
# 2. Adversarial PSNR degradation
# --------------------------------------------------
attacks = ["FGSM", "PGD"]
epsilon_order = ["1/255", "2/255", "4/255"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for ax, attack in zip(axes, attacks):
    subset = df[
        (df["condition_type"] == "adversarial")
        & (df["perturbation"] == attack)
    ].copy()

    subset["level_label"] = pd.Categorical(
        subset["level_label"],
        categories=epsilon_order,
        ordered=True,
    )

    for codec in codecs:
        data = subset[subset["codec"] == codec].sort_values("level")
        ax.errorbar(
            data["level_label"].astype(str),
            data["mean_psnr_degradation_db"],
            yerr=data["std_psnr_degradation_db"],
            marker="o",
            capsize=3,
            label=codec_labels[codec],
        )

    ax.set_title(attack)
    ax.set_xlabel("L-infinity perturbation budget")
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Mean PSNR degradation (dB)")
axes[-1].legend()
fig.suptitle("Codec Robustness Under Adversarial Attacks")
fig.tight_layout()
fig.savefig(OUT / "adversarial_robustness_psnr.png", dpi=300)
plt.close(fig)

# --------------------------------------------------
# 3. Corruption BPP change
# --------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)

for ax, corruption in zip(axes, corruptions):
    subset = df[
        (df["condition_type"] == "corruption")
        & (df["perturbation"] == corruption)
    ]

    for codec in codecs:
        data = subset[subset["codec"] == codec].sort_values("level")
        ax.plot(
            data["level"],
            data["mean_bpp_change_percent"],
            marker="o",
            label=codec_labels[codec],
        )

    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_title(corruption.replace("_", " ").title())
    ax.set_xlabel("Corruption severity")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Mean BPP change (%)")
axes[-1].legend()
fig.suptitle("Bitrate Changes Under Image Corruptions")
fig.tight_layout()
fig.savefig(OUT / "corruption_robustness_bpp.png", dpi=300)
plt.close(fig)

# --------------------------------------------------
# 4. Adversarial BPP change
# --------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for ax, attack in zip(axes, attacks):
    subset = df[
        (df["condition_type"] == "adversarial")
        & (df["perturbation"] == attack)
    ].copy()

    subset["level_label"] = pd.Categorical(
        subset["level_label"],
        categories=epsilon_order,
        ordered=True,
    )

    for codec in codecs:
        data = subset[subset["codec"] == codec].sort_values("level")
        ax.plot(
            data["level_label"].astype(str),
            data["mean_bpp_change_percent"],
            marker="o",
            label=codec_labels[codec],
        )

    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_title(attack)
    ax.set_xlabel("L-infinity perturbation budget")
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Mean BPP change (%)")
axes[-1].legend()
fig.suptitle("Bitrate Changes Under Adversarial Attacks")
fig.tight_layout()
fig.savefig(OUT / "adversarial_robustness_bpp.png", dpi=300)
plt.close(fig)

print("All consolidated figures generated:")
for name in [
    "corruption_robustness_psnr.png",
    "adversarial_robustness_psnr.png",
    "corruption_robustness_bpp.png",
    "adversarial_robustness_bpp.png",
]:
    print(OUT / name)
