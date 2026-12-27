from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

BASE = Path("results/adversarial")
FIGURES = Path("results/figures")
FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(BASE / "fgsm_pgd_summary.csv")

codec_order = ["learned", "jpeg", "jpeg2000"]
epsilons = sorted(df["epsilon"].unique())

epsilon_labels = {
    epsilons[0]: "1/255",
    epsilons[1]: "2/255",
    epsilons[2]: "4/255",
}

# Figure 1: FGSM versus PGD PSNR degradation.
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, codec in zip(axes, codec_order):
    data = df[df["codec"] == codec].sort_values("epsilon")

    x = range(len(data))

    ax.errorbar(
        x,
        data["fgsm_mean_psnr_degradation"],
        yerr=data["fgsm_std_psnr_degradation"],
        marker="o",
        capsize=4,
        label="FGSM",
    )

    ax.errorbar(
        x,
        data["pgd_mean_psnr_degradation"],
        yerr=data["pgd_std_psnr_degradation"],
        marker="s",
        capsize=4,
        label="PGD-10",
    )

    ax.set_xticks(list(x))
    ax.set_xticklabels(
        [epsilon_labels[e] for e in data["epsilon"]]
    )
    ax.set_title(codec.upper())
    ax.set_xlabel("Perturbation budget")
    ax.set_ylabel("Mean PSNR degradation (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.suptitle("FGSM vs PGD: Reconstruction Quality Degradation")
fig.tight_layout()
fig.savefig(
    FIGURES / "fgsm_vs_pgd_psnr_degradation.png",
    dpi=300,
)
plt.close(fig)


# Figure 2: Additional degradation from PGD.
fig, ax = plt.subplots(figsize=(9, 5.5))

for codec in codec_order:
    data = df[df["codec"] == codec].sort_values("epsilon")

    ax.plot(
        [epsilon_labels[e] for e in data["epsilon"]],
        data["mean_pgd_minus_fgsm_degradation"],
        marker="o",
        label=codec,
    )

ax.axhline(0, linewidth=1)
ax.set_title("Additional PSNR Degradation from PGD")
ax.set_xlabel("Perturbation budget")
ax.set_ylabel("PGD degradation - FGSM degradation (dB)")
ax.grid(True, alpha=0.3)
ax.legend(title="Codec")

fig.tight_layout()
fig.savefig(
    FIGURES / "pgd_additional_degradation.png",
    dpi=300,
)
plt.close(fig)


# Figure 3: BPP change.
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, codec in zip(axes, codec_order):
    data = df[df["codec"] == codec].sort_values("epsilon")

    x = range(len(data))

    ax.plot(
        x,
        data["fgsm_mean_bpp_change_percent"],
        marker="o",
        label="FGSM",
    )

    ax.plot(
        x,
        data["pgd_mean_bpp_change_percent"],
        marker="s",
        label="PGD-10",
    )

    ax.axhline(0, linewidth=1)
    ax.set_xticks(list(x))
    ax.set_xticklabels(
        [epsilon_labels[e] for e in data["epsilon"]]
    )
    ax.set_title(codec.upper())
    ax.set_xlabel("Perturbation budget")
    ax.set_ylabel("Mean BPP change (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.suptitle("FGSM vs PGD: Actual Bitrate Changes")
fig.tight_layout()
fig.savefig(
    FIGURES / "fgsm_vs_pgd_bpp_change.png",
    dpi=300,
)
plt.close(fig)

print("Comparison figures generated:")
for filename in [
    "fgsm_vs_pgd_psnr_degradation.png",
    "pgd_additional_degradation.png",
    "fgsm_vs_pgd_bpp_change.png",
]:
    print(FIGURES / filename)
