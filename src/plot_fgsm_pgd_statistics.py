import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

INPUT = "results/adversarial/fgsm_pgd_statistical_tests.csv"
OUTPUT = "results/figures/fgsm_pgd_statistical_comparison.png"

df = pd.read_csv(INPUT)
df = df.sort_values(["codec", "epsilon"]).reset_index(drop=True)

labels = [
    f"{row.codec.upper()} | {int(round(row.epsilon * 255))}/255"
    for row in df.itertuples()
]

y = np.arange(len(df))
means = df["mean_pgd_minus_fgsm_db"].to_numpy()
lower = means - df["ci95_mean_low"].to_numpy()
upper = df["ci95_mean_high"].to_numpy() - means

fig, ax = plt.subplots(figsize=(10, 6))

ax.errorbar(
    means,
    y,
    xerr=np.vstack([lower, upper]),
    fmt="o",
    capsize=4,
)

ax.axvline(0, linestyle="--", linewidth=1)
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.set_xlabel("Mean PSNR degradation difference (PGD − FGSM), dB")
ax.set_title("Paired FGSM vs PGD Comparison with 95% Bootstrap CIs")
ax.grid(axis="x", alpha=0.3)
ax.invert_yaxis()

for i, row in df.iterrows():
    marker = "*" if row["significant_after_holm_0_05"] else ""
    ax.annotate(
        marker,
        (means[i], y[i]),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
    )

fig.tight_layout()
fig.savefig(OUTPUT, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Figure generated: {OUTPUT}")
print("* indicates Holm-adjusted p < 0.05")
